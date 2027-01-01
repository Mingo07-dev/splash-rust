// splash-rust: new file, after kernels/decode/linear_gguf_sgmatrix.metal of paperniuk/splash tag 1.8.2-m1 (9fbac1ee).
// Apache-2.0; see NOTICE.
//
// The decode projection of weights in blocks of 256, in the tiles of kernels/decode/linear_gguf_wide.metal: 64 columns
// by eight rows, four fragments a simdgroup, and threadgroups of its own for every lane of eight rows, so that a row's
// bits do not depend on how many there are. The bindings, the table, the splits and the partials are those of the
// register tile (gguf_decode_sgf_*).
//
// Q4_K where a block has one scale and one minimum for all its weights, as the loader checks: a block joins the total
// once, by the coefficients of its header, where the register tile takes eight pairs of them through threadgroup
// memory. On an M1 Max a projection takes a quarter less time, at 93% of the peak rate of its MMAs: two fragments a
// simdgroup were 8% slower, eight no faster, and coefficients unpacked ahead saved only 1%.
//
// NVFP4: 16 weights share a scale, so the products of two pairs at a time join their block's sum, and the block the
// total by the tensor's scale. On an M1 Max a projection takes 8% less time than on the register tile: still a third
// more than Q4_K's here, of which the sums by the scales are at least 40% and the codes, unpacked without a table, at
// least 20%. Codes by a table were 11% slower, and weights scaled ahead, which need no sums of their own, 4%.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/quant_formats.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>
using namespace metal;

namespace wide_blocks {

constant constexpr uint kFragments = 4;
constant constexpr uint kLane = 8;
// A block's inputs, its groups of 32, and the bytes of a row's group of 4-bit codes.
constant constexpr uint kInputs = 256;
constant constexpr uint kGroups = kInputs / 32;
constant constexpr uint kCodes = 16;

typedef vec<float, 8> Inputs;

// The lane's chunks of group g for every fragment, and the inputs they meet.
inline void load(device uchar *w, uint g, thread uint (&codes)[kFragments]) {
#pragma unroll
  for (uint f = 0; f < kFragments; ++f)
    codes[f] = *reinterpret_cast<device uint *>(w + ulong(g) * (QUANT_TILE_ROWS * kCodes) + f * (8 * kCodes));
}
inline Inputs inputs_of(device const float *x, uint g) {
  return *reinterpret_cast<device const Inputs *>(x + ulong(g) * (32 * kLane));
}

// A format adds the products of a block to each fragment's sums: of the codes at `w`, by the metadata at `m`, with the
// inputs at `x`, whose sums of 32 are at `s`.
struct Q4K {
  enum : uint { Meta = 16 };

  // Pair j of a chunk of eight codes, each code * 2^-24, an fp16 subnormal: a mask and at most a shift. The table's odd
  // pairs are a sixteenth, so these are sixteen times theirs, as they lie.
  static half2 pair(uint chunk, uint j) {
    const uint at = j < 2 ? chunk : chunk >> 8;
    return as_type<half2>(at & (j & 1 ? 0x00F000F0u : 0x000F000Fu));
  }

  // What the products of a block's pairs and the sum of its inputs are multiplied by, from the first of the header's
  // eight equal scales and minima.
  static float2 coefficients(device uchar *header) {
    const uint3 h = uint3(*reinterpret_cast<device packed_uint3 *>(header));
    const float2 units = float2(as_type<half2>(h.x));
    return float2(0x1p24f * units.x * float(h.y & 63u), -units.y * float(h.z & 63u));
  }

  // A loop of its own for the sums takes some of the time off.
  static void add(device uchar *w, device uchar *m, device const float *x, device const float *s,
                  thread float2 (&acc)[kFragments]) {
    float2 dots[kFragments], sum = float2(0.0f);
#pragma unroll
    for (uint f = 0; f < kFragments; ++f) dots[f] = float2(0.0f);
#pragma unroll
    for (uint g = 0; g < kGroups; ++g) {
      uint codes[kFragments];
      load(w, g, codes);
      const Inputs values = inputs_of(x, g);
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
      const float2 by = coefficients(m + f * 8 * Meta);
      acc[f] = fma(dots[f], by.x, acc[f]);
      acc[f] = fma(sum, by.y, acc[f]);
    }
  }
};

struct NVFP4 {
  enum : uint { Meta = 20 };

  // Two halves, each of sign and magnitude bits side by side below the sign's place: the sum carries the sign there,
  // and the mask takes away what the sum leaves between. E2M1 codes come as 2^-14 times their values, E4M3 scales as
  // 2^-8 times theirs.
  static half2 codes_at(uint placed) { return as_type<half2>((placed + 0x70007000u) & 0x8E008E00u); }
  static half2 scales_at(uint placed) { return as_type<half2>(((placed & 0x7F807F80u) + 0x40004000u) & 0xBFFFBFFFu); }

  // Pairs 0 to 3 of a chunk of eight codes, pair p in byte p.
  static void unpack(uint chunk, thread half2 (&pairs)[4]) {
    const uint low = chunk & 0x0F0F0F0Fu, high = chunk & 0xF0F0F0F0u;
    const half2 first[2] = {codes_at(low << 9), codes_at(low << 1)};
    const half2 second[2] = {codes_at(high << 5), codes_at(high >> 3)};
#pragma unroll
    for (uint p = 0; p < 4; ++p) pairs[p] = half2(first[p & 1][p / 2], second[p & 1][p / 2]);
  }

  // Written otherwise, with the same operations, it was 9% slower: measure a change.
  static void add(device uchar *w, device uchar *m, device const float *x, device const float *,
                  thread float2 (&acc)[kFragments]) {
    uint4 bytes[kFragments];
    float2 block[kFragments];
#pragma unroll
    for (uint f = 0; f < kFragments; ++f) {
      block[f] = float2(0.0f);
      bytes[f] = uint4(*reinterpret_cast<device packed_uint4 *>(m + f * 8 * Meta));
    }
#pragma unroll
    for (uint q = 0; q < kGroups / 2; ++q) {
      // Of the two groups' 16 first weights and of their 16 last.
      half2 by[kFragments][2];
#pragma unroll
      for (uint f = 0; f < kFragments; ++f) {
        by[f][0] = scales_at(bytes[f][q] << 7);
        by[f][1] = scales_at(bytes[f][q] >> 1);
      }
#pragma unroll
      for (uint r = 0; r < 2; ++r) {
        uint codes[kFragments];
        half2 pairs[kFragments][4];
        load(w, 2 * q + r, codes);
#pragma unroll
        for (uint f = 0; f < kFragments; ++f) unpack(codes[f], pairs[f]);
        const Inputs values = inputs_of(x, 2 * q + r);
        float2 dots[kFragments][2];
#pragma unroll
        for (uint f = 0; f < kFragments; ++f) dots[f][0] = dots[f][1] = float2(0.0f);
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
          float2 in = float2(values[2 * j], values[2 * j + 1]);
          // The table's odd pairs are a sixteenth.
          if (j & 1) in *= 16.0f;
#pragma unroll
          for (uint f = 0; f < kFragments; ++f) sgmatrix::mma_mixed(dots[f][j / 2], pairs[f][j], in);
          if (j & 1)
#pragma unroll
            for (uint f = 0; f < kFragments; ++f) block[f] = fma(dots[f][j / 2], float(by[f][j / 2][r]), block[f]);
        }
      }
    }
#pragma unroll
    for (uint f = 0; f < kFragments; ++f)
      acc[f] = fma(block[f], 0x1p22f * *reinterpret_cast<device float *>(m + f * 8 * Meta + 16), acc[f]);
  }
};

// The sums over the blocks [first, end) of the simdgroup's columns from `column`: a lane gets, for fragment f, column
// 8 f + fm of rows fn and fn + 1. `sums` holds each row's sums of 32 inputs. Offsets of 64 bits take some of the time
// off.
template <class F>
inline void project(device const float *table, device const float *sums, device uchar *plane, device uchar *meta,
                    uint inputs, uint column, uint first, uint end, uint lane, thread float2 (&acc)[kFragments]) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint chunk = l.fn / 2, row = column % QUANT_TILE_ROWS + l.fm;
  const ulong block = (ulong(column / QUANT_TILE_ROWS) * (inputs / kInputs) + first) * QUANT_TILE_ROWS;
  device uchar *w = plane + (block * kGroups + row) * kCodes + chunk * sizeof(uint);
  device uchar *m = meta + (block + row) * F::Meta;
  device const float *x = table + ulong(first) * kInputs * kLane + (l.fm * 4 + chunk) * 8;
  device const float *s = sums + ulong(first) * kGroups * kLane + l.fn;
#pragma unroll
  for (uint f = 0; f < kFragments; ++f) acc[f] = float2(0.0f);
  for (uint b = first; b < end; ++b) {
    F::add(w, m, x, s, acc);
    w += kGroups * QUANT_TILE_ROWS * kCodes;
    m += QUANT_TILE_ROWS * F::Meta;
    x += kInputs * kLane;
    s += kGroups * kLane;
  }
}

} // namespace wide_blocks

// Threadgroup (x, split, lane), two simdgroups. `table` and `sums` hold the lanes' inputs one after the other; a split
// takes whole blocks, as many as the others or one more or less.
template <class F, GgufEpilogue Ep, typename Out>
kernel void gguf_decode_wide_blocks(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],
                                    device uchar *plane [[buffer(2)]], device uchar *meta [[buffer(4)]],
                                    device Out *out [[buffer(5)]],
                                    device coherent(device) float *partials [[buffer(6)]],
                                    device atomic_uint *counters [[buffer(7)]], device const bfloat *aux [[buffer(8)]],
                                    constant GgufDecodeParams &p [[buffer(9)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace wide_blocks;
  threadgroup uint arrival[1];
  const uint column = group.x * GGUF_TILE_COLUMNS + sg * 8 * kFragments;
  const uint blocks = p.input_size / kInputs;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[kFragments];
  project<F>(table + ulong(group.z) * p.input_size * kLane,
             sums + ulong(group.z) * table16_sums_per_tile(p.input_size) + table16_sums32_offset(p.input_size), plane,
             meta, p.input_size, column, group.y * blocks / p.splits, (group.y + 1) * blocks / p.splits, lane, acc);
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

#define WIDE(F, f, Ep, Out, ending)                                                                                    \
  typedef decltype(gguf_decode_wide_blocks<wide_blocks::F, Ep, Out>) Wide##F##_##ending;                               \
  template [[host_name("gguf_decode_wide_" #f "_" #ending)]] kernel Wide##F##_##ending                                 \
      gguf_decode_wide_blocks<wide_blocks::F, Ep, Out>;
#define WIDE_ENDINGS(F, f)                                                                                             \
  WIDE(F, f, EpNone, bfloat, a) WIDE(F, f, EpNone, float, a_f32) WIDE(F, f, EpUpWithGate, bfloat, g)
WIDE_ENDINGS(Q4K, q4k)
WIDE_ENDINGS(NVFP4, nvfp4)
