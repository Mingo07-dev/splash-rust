// splash-rust: new file, after kernels/shared/hyper_connection.metal of paperniuk/splash tag 1.8.2-m1 (9fbac1ee).
// Apache-2.0; see NOTICE.
//
// A hyper-connection mix (hyper_connection.metal) in three dispatches in place of six, for a decode step's rows and
// Q8_0 projections: each hands the next its input as the F32 table the projection reads, tiles of eight rows. The
// down projection of the normalized streams activates its outputs, and the up projection goes on to the mean. A row's
// bits do not depend on the rows beside it.
#pragma clang fp reassociate(off) contract(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/split_reduce.h"
#include "metal/kernels/common/wide_tile.h"

#include <metal_stdlib>
using namespace metal;

constant constexpr uint kHidden = 2048;
constant constexpr uint kWidth = kStreams * kHidden;
constant constexpr uint kRank = 256;
constant constexpr uint kLane = 8;
// Splits of the down projection's inputs.
constant constexpr uint kDownSplits = 16;
constant constexpr uint kDownGroups = kWidth / 32 / kDownSplits;
constant constexpr uint kProjectionThreads = 128;

// Threadgroup (s, row): stream s of a row plus the last branch (kCombines), normalized into the down projection's
// table, and its part of the row's injection weights.
template <bool kCombines>
kernel void hyper_fused_norm(device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                             device const float *inject [[buffer(2)]], device float *table [[buffer(3)]],
                             device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],
                             device coherent(device) float *partials [[buffer(6)]],
                             device atomic_uint *counters [[buffer(7)]],
                             constant HyperConnectionParams &p [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kSimdgroups * kStreams];
  threadgroup uint arrival[1];
  constexpr uint kValues = kHidden / kRowThreads;
  const uint s = group.x, row = group.y, first = s * kHidden + tid;
  device float *x = streams + ulong(row) * kWidth + first;
  float xs[kValues], ns[kValues], ws[kStreams][kValues], b[kValues];
  for (uint i = 0; i < kValues; ++i) xs[i] = x[i * kRowThreads];
  for (uint i = 0; i < kValues; ++i) ns[i] = norm[first + i * kRowThreads];
  if (p.inject)
    for (uint j = 0; j < kStreams; ++j)
      for (uint i = 0; i < kValues; ++i) ws[j][i] = inject[j * kWidth + first + i * kRowThreads];
  if (kCombines) {
    for (uint i = 0; i < kValues; ++i) b[i] = float(branch[ulong(row) * kHidden + tid + i * kRowThreads]);
    const float w = weights[row * kStreams + s];
    // hyper_combined's bits, which the compiler contracts.
    for (uint i = 0; i < kValues; ++i) xs[i] = fma(b[i], w, xs[i]);
    for (uint i = 0; i < kValues; ++i) x[i * kRowThreads] = xs[i];
  }
  float sum = 0.0f;
  for (uint i = 0; i < kValues; ++i) sum += xs[i] * xs[i];
  sum = simd_sum(sum);
  if (lane == 0) scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g];
  const float scale = rsqrt(total / kHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device float *tile = table + ulong(row / kLane) * kWidth * kLane;
  for (uint i = 0; i < kValues; ++i) {
    const float v = xs[i] * scale * ns[i];
    const uint k = first + i * kRowThreads;
    tile[wide::table_at(k, row % kLane)] = float(bfloat(v)) * wide::table_scale(k);
    if (p.inject)
      for (uint j = 0; j < kStreams; ++j) dots[j] += ws[j][i] * v;
  }
  if (!p.inject) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < kStreams; ++j) {
    const float d = simd_sum(dots[j]);
    if (lane == 0) scratch[sg * kStreams + j] = d;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float own = 0.0f;
  if (tid < kStreams)
    for (uint g = 0; g < kSimdgroups; ++g) own += scratch[g * kStreams + tid];
  device coherent(device) float *parts = partials + ulong(row) * kStreams * kStreams;
  if (tid < kStreams) parts[s * kStreams + tid] = own;
  if (!split_arrive_last(counters + row, kStreams, tid, arrival)) return;
  if (tid < kStreams) {
    const float dot = split_sum(own, s, kStreams, [&](uint t) { return parts[t * kStreams + tid]; });
    weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dot / kStreams);
  }
  split_release(counters + row, tid);
}
typedef decltype(hyper_fused_norm<true>) HyperFusedNorm;
template [[host_name("hyper_fused_norm")]] kernel HyperFusedNorm hyper_fused_norm<false>;
template [[host_name("hyper_fused_combine_norm")]] kernel HyperFusedNorm hyper_fused_norm<true>;

// Threadgroup (x, split, tile): 64 of the low rank's columns over one split of the inputs. The last split to arrive
// writes silu(low / streams) into the up projection's table.
kernel void hyper_fused_down(device const float *table [[buffer(0)]], device uchar *plane [[buffer(1)]],
                             device uchar *meta [[buffer(2)]], device float *low [[buffer(3)]],
                             device coherent(device) float *partials [[buffer(4)]],
                             device atomic_uint *counters [[buffer(5)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NF = 2;
  threadgroup uint arrival[1];
  const uint column = group.x * GGUF_TILE_COLUMNS + sg * 8 * NF, first = group.y * kDownGroups;
  const ulong tile = group.z;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[NF];
  wide::sums<wide::Q80>(table + tile * kWidth * kLane, plane, meta, kWidth, column, first, first + kDownGroups, lane,
                        acc);
  const auto at = [&](uint split, uint f) {
    return reinterpret_cast<device coherent(device) packed_float2 *>(
               partials + ((tile * kDownSplits + split) * kRank + column + 8 * f + l.fm) * kLane + l.fn);
  };
#pragma unroll
  for (uint f = 0; f < NF; ++f) *at(group.y, f) = acc[f];
  device atomic_uint *counter = counters + tile * (kRank / GGUF_TILE_COLUMNS) + group.x;
  if (!split_arrive_last(counter, kDownSplits, tid, arrival)) return;
#pragma unroll
  for (uint f = 0; f < NF; ++f) {
    const float2 v = split_sum(acc[f], group.y, kDownSplits, [&](uint s) { return float2(*at(s, f)); });
    const uint k = column + 8 * f + l.fm;
    device float *out = low + tile * kRank * kLane + wide::table_at(k, l.fn);
#pragma unroll
    for (uint r = 0; r < 2; ++r)
      out[r] = float(bfloat(splash_silu(float(bfloat(v[r])) / kStreams))) * wide::table_scale(k);
  }
  split_release(counter, tid);
}

// Threadgroup (x, tile): 16 hidden values of eight rows, a simdgroup for each stream's gates. `next` is the table of
// the projection that reads the mean (kTables).
template <bool kTables>
kernel void hyper_fused_up(device const float *low [[buffer(0)]], device uchar *plane [[buffer(1)]],
                           device uchar *meta [[buffer(2)]], device const float *normalized [[buffer(3)]],
                           device bfloat *mixed [[buffer(4)]], device float *next [[buffer(5)]],
                           constant HyperConnectionParams &p [[buffer(6)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NF = 2, kValues = 8 * NF;
  threadgroup float gated[kStreams][kValues][kLane];
  const uint hidden = group.x * kValues, column = sg * kHidden + hidden;
  const ulong tile = group.y;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  float2 acc[NF];
  wide::sums<wide::Q80>(low + tile * kRank * kLane, plane, meta, kRank, column, 0, kRank / 32, lane, acc);
#pragma unroll
  for (uint f = 0; f < NF; ++f) {
    const uint k = column + 8 * f + l.fm;
    device const float *x = normalized + tile * kWidth * kLane + wide::table_at(k, l.fn);
#pragma unroll
    for (uint r = 0; r < 2; ++r)
      gated[sg][8 * f + l.fm][l.fn + r] =
          x[r] * (k & 2 ? 16.0f : 1.0f) * splash_sigmoid(float(bfloat(acc[f][r])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint value = tid % kValues, in_tile = tid / kValues, row = tile * kLane + in_tile;
  if (row >= p.rows) return;
  float sum = 0.0f;
  for (uint s = 0; s < kStreams; ++s) sum += gated[s][value][in_tile];
  const bfloat mean = bfloat(sum / kStreams);
  mixed[ulong(row) * kHidden + hidden + value] = mean;
  if (kTables)
    next[tile * kHidden * kLane + wide::table_at(hidden + value, in_tile)] =
        float(mean) * wide::table_scale(hidden + value);
}
static_assert(kProjectionThreads == 32 * kStreams && kProjectionThreads == 16 * kLane, "a thread for each mean");
typedef decltype(hyper_fused_up<true>) HyperFusedUp;
template [[host_name("hyper_fused_up")]] kernel HyperFusedUp hyper_fused_up<false>;
template [[host_name("hyper_fused_up_table")]] kernel HyperFusedUp hyper_fused_up<true>;
