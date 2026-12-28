// splash-rust: new file, after kernels/decode/linear_gguf_sgmatrix.metal of paperniuk/splash tag 1.8.2-m1 (9fbac1ee).
// Apache-2.0; see NOTICE.
//
// The decode projection of Q4_K weights whose blocks have one scale and one minimum for all their 256 weights, as the
// loader checks, in the tiles of kernels/decode/linear_gguf_wide.metal: 64 columns by eight rows, four fragments a
// simdgroup, and threadgroups of its own for every lane of eight rows, so that a row's bits do not depend on how many
// there are. A block joins the total once, by the coefficients of its header, where the register tile
// (gguf_decode_sgf_q4k_*) takes eight pairs of them through threadgroup memory; the bindings, the table, the splits and
// the partials are that tile's. On an M1 Max a projection takes a quarter less time, at 93% of the peak rate of its
// MMAs: two fragments a simdgroup were 8% slower, eight no faster, and coefficients unpacked ahead saved only 1%.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/quant_formats.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>
using namespace metal;

namespace wide_q4k {

constant constexpr uint kFragments = 4;
constant constexpr uint kLane = 8;
// A block's inputs, its groups of 32, and the bytes of a row's group of codes and of its header.
constant constexpr uint kInputs = 256;
constant constexpr uint kGroups = kInputs / 32;
constant constexpr uint kCodes = 16;
constant constexpr uint kHeader = 16;

// Pair j of a chunk of eight codes, each code * 2^-24, an fp16 subnormal: a mask and at most a shift. The table's odd
// pairs are a sixteenth, so these are sixteen times theirs, as they lie.
inline half2 pair(uint chunk, uint j) {
  const uint at = j < 2 ? chunk : chunk >> 8;
  return as_type<half2>(at & (j & 1 ? 0x00F000F0u : 0x000F000Fu));
}

// What the products of a block's pairs and the sum of its inputs are multiplied by, from the first of the header's eight
// equal scales and minima.
inline float2 coefficients(device uchar *header) {
  const uint3 h = uint3(*reinterpret_cast<device packed_uint3 *>(header));
  const float2 units = float2(as_type<half2>(h.x));
  return float2(0x1p24f * units.x * float(h.y & 63u), -units.y * float(h.z & 63u));
}

// The sums over the blocks [first, end) of the simdgroup's columns from `column`: a lane gets, for fragment f, column
// 8 f + fm of rows fn and fn + 1. `sums` holds each row's sums of 32 inputs. Offsets of 64 bits, and a loop of its own
// for the sums, take 4% of the time off.
inline void project(device const float *table, device const float *sums, device uchar *plane, device uchar *meta,
                    uint inputs, uint column, uint first, uint end, uint lane, thread float2 (&acc)[kFragments]) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint chunk = l.fn / 2, row = column % QUANT_TILE_ROWS + l.fm;
  const ulong block = (ulong(column / QUANT_TILE_ROWS) * (inputs / kInputs) + first) * QUANT_TILE_ROWS;
  device uchar *w = plane + (block * kGroups + row) * kCodes + chunk * sizeof(uint);
  device uchar *m = meta + (block + row) * kHeader;
  device const float *x = table + ulong(first) * kInputs * kLane + (l.fm * 4 + chunk) * 8;
  device const float *s = sums + ulong(first) * kGroups * kLane + l.fn;
#pragma unroll
  for (uint f = 0; f < kFragments; ++f) acc[f] = float2(0.0f);
  for (uint b = first; b < end; ++b) {
    float2 dots[kFragments], sum = float2(0.0f);
#pragma unroll
    for (uint f = 0; f < kFragments; ++f) dots[f] = float2(0.0f);
#pragma unroll
    for (uint g = 0; g < kGroups; ++g) {
      uint codes[kFragments];
#pragma unroll
      for (uint f = 0; f < kFragments; ++f)
        codes[f] = *reinterpret_cast<device uint *>(w + ulong(g) * (QUANT_TILE_ROWS * kCodes) + f * (8 * kCodes));
      const vec<float, 8> values = *reinterpret_cast<device const vec<float, 8> *>(x + ulong(g) * (32 * kLane));
#pragma unroll
      for (uint j = 0; j < 4; ++j)
#pragma unroll
        for (uint f = 0; f < kFragments; ++f)
          sgmatrix::mma_mixed(dots[f], pair(codes[f], j), float2(values[2 * j], values[2 * j + 1]));
    }
#pragma unroll
    for (uint g = 0; g < kGroups; ++g) sum += *reinterpret_cast<device const float2 *>(s + g * kLane);
#pragma unroll
    for (uint f = 0; f < kFragments; ++f) {
      const float2 by = coefficients(m + f * 8 * kHeader);
      acc[f] = fma(dots[f], by.x, acc[f]);
      acc[f] = fma(sum, by.y, acc[f]);
    }
    w += kGroups * QUANT_TILE_ROWS * kCodes;
    m += QUANT_TILE_ROWS * kHeader;
    x += kInputs * kLane;
    s += kGroups * kLane;
  }
}

} // namespace wide_q4k

// Threadgroup (x, split, lane), two simdgroups. `table` and `sums` hold the lanes' inputs one after the other; a split
// takes whole blocks, as many as the others or one more or less.
template <GgufEpilogue Ep, typename Out>
kernel void gguf_decode_wide_q4k(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],
                                 device uchar *plane [[buffer(2)]], device uchar *meta [[buffer(4)]],
                                 device Out *out [[buffer(5)]], device coherent(device) float *partials [[buffer(6)]],
                                 device atomic_uint *counters [[buffer(7)]], device const bfloat *aux [[buffer(8)]],
                                 constant GgufDecodeParams &p [[buffer(9)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace wide_q4k;
  threadgroup uint arrival[1];
  const uint column = group.x * GGUF_TILE_COLUMNS + sg * 8 * kFragments;
  const uint blocks = p.input_size / kInputs;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[kFragments];
  project(table + ulong(group.z) * p.input_size * kLane,
          sums + ulong(group.z) * table16_sums_per_tile(p.input_size) + table16_sums32_offset(p.input_size), plane, meta,
          p.input_size, column, group.y * blocks / p.splits, (group.y + 1) * blocks / p.splits, lane, acc);
  if (p.splits > 1) {
    const uint tile = (group.z * p.out_stride + p.out_offset) / GGUF_TILE_COLUMNS + group.x;
    const auto at = [&](uint split, uint f) {
      return partials + ((ulong(group.z) * p.splits + split) * kLane + l.fn) * p.out_stride + p.out_offset + column +
             f * 8 + l.fm;
    };
#pragma unroll
    for (uint f = 0; f < kFragments; ++f) {
      device coherent(device) float *own = at(group.y, f);
      own[0] = acc[f].x;
      own[p.out_stride] = acc[f].y;
    }
    device atomic_uint *counter = counters + tile;
    if (!split_arrive_last(counter, p.splits, tid, arrival)) return;
#pragma unroll
    for (uint f = 0; f < kFragments; ++f)
      acc[f] = split_sum(acc[f], group.y, p.splits, [&](uint s) {
        const device coherent(device) float *other = at(s, f);
        return float2(other[0], other[p.out_stride]);
      });
    split_release(counter, tid);
  }
  const ulong at = (ulong(group.z) * kLane + l.fn) * p.out_stride + p.out_offset + column + l.fm;
#pragma unroll
  for (uint f = 0; f < kFragments; ++f) {
    const ulong first = at + 8 * f, second = first + p.out_stride;
    out[first] = gguf_epilogue<Ep, Out>(acc[f].x, aux, first);
    out[second] = gguf_epilogue<Ep, Out>(acc[f].y, aux, second);
  }
}
#define WIDE_Q4K(Ep, Out, ending)                                                                                      \
  typedef decltype(gguf_decode_wide_q4k<Ep, Out>) WideQ4K_##ending;                                                    \
  template [[host_name("gguf_decode_wide_q4k_" #ending)]] kernel WideQ4K_##ending gguf_decode_wide_q4k<Ep, Out>;
WIDE_Q4K(EpNone, bfloat, a)
WIDE_Q4K(EpNone, float, a_f32)
WIDE_Q4K(EpUpWithGate, bfloat, g)
