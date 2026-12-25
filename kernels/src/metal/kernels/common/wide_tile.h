// splash-rust: new file, after kernels/common/gguf_sgmatrix.h and kernels/decode/linear_gguf_sgmatrix.metal of
// paperniuk/splash tag 1.8.2-m1 (9fbac1ee). Apache-2.0; see NOTICE.
#pragma once
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/quant_formats.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>
using namespace metal;

// Q8_0 or F16 weights times the eight rows of an F32 table tile (gguf_sg::Table16F) by 8x8 simdgroup MMAs. A simdgroup
// takes several fragments of eight columns, which share the rows' loads: on Apple7 this reads the weights a third
// sooner than a fragment or two in more simdgroups (gguf_decode_sgf_*). Loading groups ahead gained nothing.
// Includers set `#pragma clang fp reassociate(off)` first.
namespace wide {

// Where the table holds input `k` of row `row` of its tile, and what it multiplies the input by.
inline uint table_at(uint k, uint row) {
  const uint2 l = gguf_sg::klogical(k % 64);
  return k / 64 * GGUF_TABLE16_SPAN_VALUES + gguf_sg::xt_offset(l.x, l.y, row);
}
inline float table_scale(uint k) { return k & 2 ? 0.0625f : 1.0f; }

// A lane's quarter of a row's group of 32 weights, and its pairs. The table's odd pairs are a sixteenth, so the
// weights' are sixteen times theirs, which is exact.
struct Q80 {
  enum : uint { Bytes = 32, MetaBytes = 2 };
  typedef uint2 Chunk;
  static half2 pair(Chunk w, uint j) {
    const half2 v = half2(as_type<char2>(ushort((j < 2 ? w.x : w.y) >> (16 * (j & 1)))));
    return j & 1 ? v * 16.0h : v;
  }
  // The sum of a group's products joins the total by the group's scale.
  static float2 close(float2 dot, device uchar *meta, float2 total) {
    return fma(dot, float(*reinterpret_cast<device half *>(meta)), total);
  }
};
struct F16 {
  enum : uint { Bytes = 64, MetaBytes = 0 };
  typedef uint4 Chunk;
  static half2 pair(Chunk w, uint j) {
    const half2 v = as_type<half2>(w[j]);
    return j & 1 ? v * 16.0h : v;
  }
  static float2 close(float2 dot, device uchar *, float2 total) { return total + dot; }
};

// The sums over the groups of 32 inputs [first, end) of the simdgroup's 8 NF columns from `column`: a lane gets, for
// fragment i, column 8 i + fm of rows fn and fn + 1.
template <class F, uint NF>
inline void sums(device const float *table, device uchar *plane, device uchar *meta, uint inputs, uint column,
                 uint first, uint end, uint lane, thread float2 (&acc)[NF]) {
  typedef typename F::Chunk Chunk;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint c = l.fn / 2, n = end - first;
  const ulong unit = (ulong(column / QUANT_TILE_ROWS) * (inputs / 32) + first) * QUANT_TILE_ROWS +
                     column % QUANT_TILE_ROWS + l.fm;
  device uchar *w = plane + unit * F::Bytes + c * sizeof(Chunk);
  device uchar *m = meta + unit * F::MetaBytes;
  device const float *x = table + ulong(first) * 256 + (l.fm * 4 + c) * 8;
#pragma unroll
  for (uint f = 0; f < NF; ++f) acc[f] = float2(0.0f);
  for (uint i = 0; i < n; ++i) {
    Chunk weights[NF];
    float2 dots[NF];
#pragma unroll
    for (uint f = 0; f < NF; ++f) {
      weights[f] = *reinterpret_cast<device Chunk *>(w + ulong(i) * (QUANT_TILE_ROWS * F::Bytes) + f * 8 * F::Bytes);
      dots[f] = float2(0.0f);
    }
    const vec<float, 8> row = *reinterpret_cast<device const vec<float, 8> *>(x + ulong(i) * 256);
#pragma unroll
    for (uint j = 0; j < 4; ++j)
#pragma unroll
      for (uint f = 0; f < NF; ++f)
        sgmatrix::mma_mixed(dots[f], F::pair(weights[f], j), float2(row[2 * j], row[2 * j + 1]));
#pragma unroll
    for (uint f = 0; f < NF; ++f)
      acc[f] = F::close(dots[f], m + ulong(i) * (QUANT_TILE_ROWS * F::MetaBytes) + f * 8 * F::MetaBytes, acc[f]);
  }
}

} // namespace wide
