// splash-rust: new file, after kernels/shared/normalization.metal of paperniuk/splash tag 1.9.1-m1.1 (353ce8f3).
// Apache-2.0; see NOTICE.
//
// The norms of a model whose residual stream is fp32 (Muse Glimmer's), with F32 weights, and that of its draft's bf16
// rows, with bf16 weights: the register path of that file alone, for rows of whole 64-column spans.
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/rms_epsilon.h"

// A norm holds its row in registers, kNormChunk columns at a time: 256 threads of kNormColumns columns each, one
// chunk for every hidden size in use. The first chunk's input and weight loads are all issued before the reduction,
// so the (cold) weights arrive in one round trip.
constant constexpr uint kNormColumns = 32;
constant constexpr uint kNormThreads = 256;
constant constexpr uint kNormChunk = kNormThreads * kNormColumns;

// Columns begin + tid + 256 i of a row, zero past its end. With Clamped every load is issued, at a column clamped
// into the row, and the zero is selected after it.
template <class T, bool Clamped = false>
inline void load_norm_chunk(device const T *row, uint width, uint begin,
                            uint tid, thread T (&x)[kNormColumns]) {
  for (uint i = 0; i < kNormColumns; ++i) {
    const uint column = begin + tid + kNormThreads * i;
    if (Clamped) {
      const T value = row[min(column, width - 1)];
      x[i] = column < width ? value : T(0.0f);
    } else {
      x[i] = column < width ? row[column] : T(0.0f);
    }
  }
}

// The thread's squares in column order, as rms_inverse adds them (zeros past the row's end add nothing).
template <class T>
inline float add_squares(thread const T (&x)[kNormColumns], float sum) {
#pragma clang fp reassociate(off)
  for (uint i = 0; i < kNormColumns; ++i) {
    const float value = float(x[i]);
    sum += value * value;
  }
  return sum;
}

// The row's inverse RMS from its first chunk (in registers) and the rest.
template <class Epsilon, class T>
inline float rms_inverse_of(thread const T (&first)[kNormColumns],
                            device const T *row, uint width,
                            threadgroup float *reductions, uint tid, uint lane,
                            uint sg) {
  float sum = add_squares(first, 0.0f);
  for (uint begin = kNormChunk; begin < width; begin += kNormChunk) {
    T x[kNormColumns];
    load_norm_chunk(row, width, begin, tid, x);
    sum = add_squares(x, sum);
  }
  return rms_inverse_of_sums<Epsilon>(sum, width, reductions, tid, lane, sg);
}

// Rows of In, a stream's or a draft's, normed into rows of Out: bf16 ones for the next projection, or fp32 ones in
// place.
template <class In, class Weight, class Out, class Epsilon>
inline void norm_rms_row(device const In *input, device const Weight *weight,
                         device Out *output, uint width, uint row,
                         uint thread_index, uint lane, uint simd_group,
                         threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  device const In *row_input = input + row * width;
  In x[kNormColumns];
  Weight w[kNormColumns];
  load_norm_chunk(row_input, width, 0, thread_index, x);
  load_norm_chunk(weight, width, 0, thread_index, w);
  const float inverse_rms = rms_inverse_of<Epsilon>(x, row_input, width, reductions,
                                                    thread_index, lane, simd_group);
  for (uint begin = 0; begin < width; begin += kNormChunk) {
    if (begin) {
      load_norm_chunk(row_input, width, begin, thread_index, x);
      load_norm_chunk(weight, width, begin, thread_index, w);
    }
    for (uint i = 0; i < kNormColumns; ++i) {
      const uint column = begin + thread_index + kNormThreads * i;
      if (column < width)
        output[row * width + column] = Out((float(x[i]) * inverse_rms) * float(w[i]));
    }
  }
}
#define NORM_RMS(Name, In, Weight, Out, Epsilon) \
  kernel void Name(device const In *input [[buffer(0)]], \
      device const Weight *weight [[buffer(1)]], device Out *output [[buffer(2)]], \
      constant uint &width [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float reductions[8]; \
    norm_rms_row<In, Weight, Out, Epsilon>(input, weight, output, width, row, tid, lane, sg, reductions); \
  }
NORM_RMS(norm_rms_f32_input_e5_f32, float, float, bfloat, RmsEpsilonE5)
NORM_RMS(norm_rms_f32_rows_e5_f32, float, float, float, RmsEpsilonE5)
NORM_RMS(norm_rms_e5, bfloat, bfloat, bfloat, RmsEpsilonE5)
#undef NORM_RMS

// A row's normed values, as norm_rms_row's, into its output and the register tile's table (gguf_sg::Table16F) from
// the same rounded bfloat values. The table takes a simdgroup per 64-column span, so the first chunk's span pairs
// are loaded alongside the reduction's columns.
template <class Epsilon>
inline void norm_rms_table(device const float *input, device const float *weight,
                           device bfloat *output, device float *table, device float *sums,
                           uint width, uint row, uint tid, uint lane, uint sg,
                           threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  using Table = gguf_sg::Table16F;
  constexpr uint Spans = kNormChunk / 64 / 8;  // per simdgroup and chunk
  device const float *row_input = input + row * width;
  float x[kNormColumns];
  load_norm_chunk<float, true>(row_input, width, 0, tid, x);
  float2 in[Spans];
  float2 w[Spans];
  const auto load_spans = [&](uint begin) {
    for (uint j = 0; j < Spans; ++j) {
      // As load_norm_chunk's: the pair is loaded at a clamped column.
      const uint k = begin + (sg + 8 * j) * 64 + lane * 2;
      const uint at = min(k, width - 2);
      const float2 iv(row_input[at], row_input[at + 1]);
      const float2 wv(weight[at], weight[at + 1]);
      in[j] = k < width ? iv : float2(0.0f);
      w[j] = k < width ? wv : float2(0.0f);
    }
  };
  load_spans(0);
  const float inverse = rms_inverse_of<Epsilon>(x, row_input, width, reductions, tid, lane, sg);
  for (uint begin = 0; begin < width; begin += kNormChunk) {
    if (begin)
      load_spans(begin);
    for (uint j = 0; j < Spans; ++j) {
      const uint k = begin + (sg + 8 * j) * 64 + lane * 2;
      if (k >= width)
        break;
      const bfloat a = bfloat((in[j].x * inverse) * w[j].x);
      const bfloat b = bfloat((in[j].y * inverse) * w[j].y);
      output[row * width + k] = a;
      output[row * width + k + 1] = b;
      Table::write(table + ulong(row / 8) * width * 8,
                   sums + ulong(row / 8) * Table::sums_per_tile(width), width, k / 64, row % 8, lane,
                   a, b);
    }
  }
}
kernel void norm_rms_table16f_decode_f32_input_e5_f32(
    device const float *input [[buffer(0)]], device const float *weight [[buffer(1)]],
    device bfloat *output [[buffer(2)]], device float *table [[buffer(3)]], device float *sums [[buffer(4)]],
    constant uint &width [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  norm_rms_table<RmsEpsilonE5>(input, weight, output, table, sums, width, row, tid, lane, sg, reductions);
}

// The norm that ends a sublayer on its residual: a row of `rows`, a projection's bf16 output, normed and weighted,
// added to its row of `stream`, the fp32 residual stream, in place: the stream is never rounded. A thread holds its
// columns of a chunk of the row, of the weights and of the stream before the reduction and stores those columns
// alone, so each value a thread reads of the stream is one that no thread has written. Returns the thread's squares
// of the stream's new values in norm_rms_row's order, whose last chunk `r` holds: the fused norm's
// (norm_rms_residual_rms_row).
template <class Epsilon>
inline float add_norm_to_stream(device const bfloat *row_values, device const float *weight, device float *row_stream,
                                uint width, uint thread_index, uint lane, uint simd_group,
                                threadgroup float *reductions, thread float (&r)[kNormColumns]) {
#pragma clang fp reassociate(off)
  bfloat x[kNormColumns];
  float w[kNormColumns];
  load_norm_chunk(row_values, width, 0, thread_index, x);
  load_norm_chunk(weight, width, 0, thread_index, w);
  load_norm_chunk(row_stream, width, 0, thread_index, r);
  const float inverse_rms = rms_inverse_of<Epsilon>(x, row_values, width, reductions,
                                                    thread_index, lane, simd_group);
  float sum = 0.0f;
  for (uint begin = 0; begin < width; begin += kNormChunk) {
    if (begin) {
      load_norm_chunk(row_values, width, begin, thread_index, x);
      load_norm_chunk(weight, width, begin, thread_index, w);
      load_norm_chunk(row_stream, width, begin, thread_index, r);
    }
    // Past the row's end every operand is zero, and so is the sum.
    for (uint i = 0; i < kNormColumns; ++i) {
      r[i] = r[i] + (float(x[i]) * inverse_rms) * w[i];
      const uint column = begin + thread_index + kNormThreads * i;
      if (column < width)
        row_stream[column] = r[i];
    }
    sum = add_squares(r, sum);
  }
  return sum;
}
kernel void norm_rms_residual_e8_f32(
    device const bfloat *rows [[buffer(0)]], device const float *weight [[buffer(1)]],
    device float *stream [[buffer(2)]], constant uint &width [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  float r[kNormColumns];
  static_cast<void>(add_norm_to_stream<RmsEpsilonE8>(rows + row * width, weight, stream + row * width, width,
                                                     tid, lane, sg, reductions, r));
}

// The norm that ends a sublayer on the fp32 stream and the norm the next sublayer reads of it, in one dispatch that
// reads the row once: the row's post norm (Post) added to the stream in place, then the stream's weighted RMS norm
// (Next) into bf16 rows, from the same registers, or with Tabulated into the register tile's table too: by pairs of
// each simdgroup's 64-column spans, which read back the stream the threadgroup wrote once a device barrier of the
// threadgroup orders it. A chunk past the first is read again from the stream.
template <bool Tabulated, class Post, class Next>
inline void norm_rms_residual_rms_row(device const bfloat *rows, device const float *post, device float *stream,
                                      device const float *next, device bfloat *output, device float *table,
                                      device float *sums, uint width, uint row, uint tid, uint lane, uint sg,
                                      threadgroup float *reductions) {
#pragma clang fp reassociate(off)
  device float *row_stream = stream + ulong(row) * width;
  float r[kNormColumns];
  const float sum = add_norm_to_stream<Post>(rows + ulong(row) * width, post, row_stream, width, tid, lane, sg,
                                             reductions, r);
  const float inverse_next = rms_inverse_of_sums<Next>(sum, width, reductions + 8, tid, lane, sg);
  if constexpr (Tabulated) {
    using Table = gguf_sg::Table16F;
    threadgroup_barrier(mem_flags::mem_device);
    for (uint g = sg; g < width / 64; g += 8) {
      const uint k = g * 64 + lane * 2;
      const bfloat a = bfloat((row_stream[k] * inverse_next) * next[k]);
      const bfloat b = bfloat((row_stream[k + 1] * inverse_next) * next[k + 1]);
      output[row * width + k] = a;
      output[row * width + k + 1] = b;
      Table::write(table + ulong(row / 8) * width * 8,
                   sums + ulong(row / 8) * Table::sums_per_tile(width),
                   width, g, row % 8, lane, a, b);
    }
  } else {
    float w[kNormColumns];
    for (uint begin = 0; begin < width; begin += kNormChunk) {
      if (width > kNormChunk)
        load_norm_chunk(row_stream, width, begin, tid, r);
      load_norm_chunk(next, width, begin, tid, w);
      for (uint i = 0; i < kNormColumns; ++i) {
        const uint column = begin + tid + kNormThreads * i;
        if (column < width)
          output[row * width + column] = bfloat((r[i] * inverse_next) * w[i]);
      }
    }
  }
}
kernel void norm_rms_residual_e8_rms_e5_f32(
    device const bfloat *rows [[buffer(0)]], device const float *post [[buffer(1)]],
    device float *stream [[buffer(2)]], device const float *next [[buffer(3)]],
    device bfloat *output [[buffer(4)]], constant uint &width [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[16];
  norm_rms_residual_rms_row<false, RmsEpsilonE8, RmsEpsilonE5>(rows, post, stream, next, output, nullptr, nullptr,
                                                               width, row, tid, lane, sg, reductions);
}
kernel void norm_rms_residual_e8_rms_table16f_decode_e5_f32(
    device const bfloat *rows [[buffer(0)]], device const float *post [[buffer(1)]],
    device float *stream [[buffer(2)]], device const float *next [[buffer(3)]],
    device bfloat *output [[buffer(4)]], device float *table [[buffer(5)]], device float *sums [[buffer(6)]],
    constant uint &width [[buffer(7)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[16];
  norm_rms_residual_rms_row<true, RmsEpsilonE8, RmsEpsilonE5>(rows, post, stream, next, output, table, sums, width,
                                                              row, tid, lane, sg, reductions);
}
