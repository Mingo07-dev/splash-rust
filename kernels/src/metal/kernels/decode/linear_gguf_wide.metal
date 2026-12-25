// splash-rust: new file, after kernels/decode/linear_gguf_sgmatrix.metal of paperniuk/splash tag 1.8.2-m1 (9fbac1ee).
// Apache-2.0; see NOTICE.
//
// The decode projection of Q8_0 and F16 weights in tiles of 64 columns and eight rows, four fragments a simdgroup
// (kernels/common/wide_tile.h). Every lane of eight rows has threadgroups of its own, so a row's bits do not depend on
// how many there are. A destination's rows are a multiple of 64 columns apart where a projection is split.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/split_reduce.h"
#include "metal/kernels/common/wide_tile.h"

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kFragments = 4;
constant constexpr uint kLane = 8;

// Threadgroup (x, split, lane), two simdgroups. `table` holds the lanes' inputs one after the other.
template <class F, typename Out>
kernel void gguf_decode_wide(device const float *table [[buffer(0)]], device uchar *plane [[buffer(1)]],
                             device uchar *meta [[buffer(2)]], device Out *out [[buffer(3)]],
                             device coherent(device) float *partials [[buffer(4)]],
                             device atomic_uint *counters [[buffer(5)]], constant GgufDecodeParams &p [[buffer(6)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint arrival[1];
  const uint column = group.x * GGUF_TILE_COLUMNS + sg * 8 * kFragments;
  const uint groups = p.input_size / 32 / p.splits, first = group.y * groups;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[kFragments];
  wide::sums<F>(table + ulong(group.z) * p.input_size * kLane, plane, meta, p.input_size, column, first,
                first + groups, lane, acc);
  if (p.splits > 1) {
    const uint tile = (group.z * p.out_stride + p.out_offset) / GGUF_TILE_COLUMNS + group.x;
    // As far apart as the register tile's (linear_gguf_sgmatrix.metal), which takes a projection's narrow segments.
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
  device Out *row = out + (ulong(group.z) * kLane + l.fn) * p.out_stride + p.out_offset + column + l.fm;
#pragma unroll
  for (uint f = 0; f < kFragments; ++f) {
    row[8 * f] = Out(acc[f].x);
    row[p.out_stride + 8 * f] = Out(acc[f].y);
  }
}
#define WIDE(F, f, Out, ending)                                                                                        \
  typedef decltype(gguf_decode_wide<wide::F, Out>) Wide##F##Out;                                                       \
  template [[host_name("gguf_decode_wide_" #f "_" #ending)]] kernel Wide##F##Out gguf_decode_wide<wide::F, Out>;
WIDE(Q80, q80, bfloat, a)
WIDE(Q80, q80, float, a_f32)
WIDE(F16, f16, bfloat, a)
WIDE(F16, f16, float, a_f32)
