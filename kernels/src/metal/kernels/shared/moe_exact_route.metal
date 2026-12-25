// splash-rust: new file, after kernels/shared/{moe,gguf_float}.metal of paperniuk/splash tag 1.8.2-m1 (9fbac1ee).
// Apache-2.0; see NOTICE.
//
// A decode step's routing (gguf_float_*_f32, moe_route_select_f32 and moe_group_routes) in one dispatch: a threadgroup
// scores eight experts for eight rows, and the last one to arrive selects every row's experts and sorts the routes
// into tiles. A row's scores, choice and weights do not depend on the rows beside it.
#pragma clang fp reassociate(off)
#include "metal/abi/MoE.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"
#include <metal_stdlib>
using namespace metal;
// Laid out as the host's (ops/moe.rs), which keeps to the limits below.
struct MoeExactRouteParams {
  uint rows;
  uint input_size;
  uint experts;
  uint top_k;
  uint gate_up_columns;
  uint down_columns;
};
constant constexpr uint kExperts = SPLASH_MOE_EXPERT_SLOTS;
constant constexpr uint kMostRows = 32;
constant constexpr uint kMostTopK = 8;
constant constexpr uint kLane = 8;
constant constexpr uint kSimdgroups = 8;
constant constexpr uint kThreads = 32 * kSimdgroups;
constant constexpr uint kMostRoutes = kMostRows * (kMostTopK + 1);
static_assert(kExperts == kThreads, "a thread for each expert");
static_assert(kSimdgroups == kLane, "a simdgroup for each row of a lane");
// The scores of experts [8 group.x, + 8) for the lane's rows, a simdgroup taking an eighth of the inputs 64 at a time
// (gguf_float::project).
template <typename W>
inline void moe_exact_scores(device const bfloat *input, device const W *router, device coherent(device) float *scores,
                             constant MoeExactRouteParams &p, uint2 group, uint sg, uint lane,
                             threadgroup float2 *parts) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint column = group.x * 8 + l.fn, row = group.y * kLane + l.fm, steps = p.input_size / 64;
  const bool live = row < p.rows;
  device const W *w = router + ulong(column) * p.input_size + l.fm * 8;
  device const bfloat *x = input + ulong(live ? row : 0) * p.input_size + l.fn * 8;
  float2 acc[2] = {float2(0.0f), float2(0.0f)};
  for (uint step = sg * steps / kSimdgroups; step < (sg + 1) * steps / kSimdgroups; ++step) {
    const vec<W, 8> b0 = *reinterpret_cast<device const vec<W, 8> *>(w + step * 64);
    const vec<W, 8> b1 = *reinterpret_cast<device const vec<W, 8> *>(w + step * 64 + p.input_size);
    const vec<bfloat, 8> a0 = *reinterpret_cast<device const vec<bfloat, 8> *>(x + step * 64);
    const vec<bfloat, 8> a1 = *reinterpret_cast<device const vec<bfloat, 8> *>(x + step * 64 + 8);
#pragma unroll
    for (uint j = 0; j < 8; ++j)
      sgmatrix::mma_acc<float>(acc[j % 2], float2(float(a0[j]), float(a1[j])), float2(float(b0[j]), float(b1[j])));
  }
  parts[sg * 32 + lane] = acc[0] + acc[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || !live) return;
  float2 total = float2(0.0f);
  for (uint s = 0; s < kSimdgroups; ++s) total += parts[s * 32 + lane];
  device coherent(device) float *out = scores + ulong(row) * kExperts + column;
  out[0] = total.x;
  out[1] = total.y;
}
// Row `row`'s routes by its simdgroup: its top_k experts by falling score, then rising id, weighed by the softmax of
// their scores, and the shared one by its gate's sigmoid (moe_route_selection).
inline void moe_exact_select(device coherent(device) const float *scores, device const bfloat *input,
                             device const float *shared_gate, device uint *selected, device float *weights,
                             constant MoeExactRouteParams &p, uint row, uint lane, threadgroup uint *routes) {
  const ulong first = ulong(row) * (p.top_k + 1);
  device const bfloat *x = input + ulong(row) * p.input_size;
  float gate = 0.0f;
  for (uint k = lane * 8; k < p.input_size; k += 256) {
    const vec<bfloat, 8> values = *reinterpret_cast<device const vec<bfloat, 8> *>(x + k);
    const vec<float, 8> gates = *reinterpret_cast<device const vec<float, 8> *>(shared_gate + k);
#pragma unroll
    for (uint i = 0; i < 8; ++i) gate += float(values[i]) * gates[i];
  }
  gate = simd_sum(gate);
  constexpr uint kSlots = kExperts / 32;
  float left[kSlots], ordered[kMostTopK];
  for (uint slot = 0; slot < kSlots; ++slot) left[slot] = scores[ulong(row) * kExperts + lane + 32 * slot];
  for (uint rank = 0; rank < p.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < kSlots; ++slot)
      if (left[slot] > best) {
        best = left[slot];
        best_slot = slot;
      }
    ordered[rank] = simd_max(best);
    const uint candidate = best == ordered[rank] ? lane + 32 * best_slot : ~0u;
    const uint winner = simd_min(candidate);
    if (candidate == winner) left[best_slot] = -numeric_limits<float>::infinity();
    if (lane == 0) selected[first + rank] = routes[first + rank] = winner;
  }
  if (lane < p.top_k) {
    const auto odds = [&](uint rank) { return fast::exp2((ordered[rank] - ordered[0]) * 1.44269504089f); };
    float total = 0.0f;
    for (uint rank = 0; rank < p.top_k; ++rank) total += odds(rank);
    weights[first + lane] = odds(lane) / total;
  }
  if (lane == 0) {
    selected[first + p.top_k] = routes[first + p.top_k] = p.experts;
    weights[first + p.top_k] = splash_sigmoid(gate);
  }
}
// Grid (experts / 8, ceil(rows / 8)).
template <typename W>
kernel void moe_exact_route(device const bfloat *input [[buffer(0)]], device const W *router [[buffer(1)]],
                            device const float *shared_gate [[buffer(2)]],
                            device coherent(device) float *scores [[buffer(3)]],
                            device atomic_uint *counter [[buffer(4)]], device uint *selected [[buffer(5)]],
                            device float *weights [[buffer(6)]], device MoeTileDescriptor *tiles [[buffer(7)]],
                            device MoeTileCount *tile_count [[buffer(8)]],
                            device uint *grouped_routes [[buffer(9)]], device uint *route_rows [[buffer(10)]],
                            constant MoeExactRouteParams &p [[buffer(11)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 grid [[threadgroups_per_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float2 parts[kThreads];
  threadgroup uint arrival[1], routes[kMostRoutes], first_rows[kExperts];
  threadgroup atomic_uint counts[kExperts], cursors[kExperts];
  threadgroup uint2 totals[kSimdgroups];
  moe_exact_scores(input, router, scores, p, group, sg, lane, parts);
  if (!split_arrive_last(counter, grid.x * grid.y, tid, arrival)) return;
  for (uint row = sg; row < p.rows; row += kSimdgroups)
    moe_exact_select(scores, input, shared_gate, selected, weights, p, row, lane, routes);
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&cursors[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The grouping (moe_group_routes): thread e owns expert e's tiles; the shared expert's, every row in order, follow.
  const uint width = p.top_k + 1, count = p.rows * width;
  for (uint route = tid; route < count; route += kThreads)
    if (route % width != p.top_k) atomic_fetch_add_explicit(&counts[routes[route]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rows = atomic_load_explicit(&counts[tid], memory_order_relaxed);
  const uint2 own = uint2((rows + kLane - 1) / kLane, rows);
  uint2 before = simd_prefix_exclusive_sum(own);
  if (lane == 31) totals[sg] = before + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 total = 0;
  for (uint s = 0; s < kSimdgroups; ++s) {
    if (s < sg) before += totals[s];
    total += totals[s];
  }
  first_rows[tid] = before.y;
  for (uint t = 0; t < own.x; ++t)
    tiles[before.x + t] = MoeTileDescriptor{tid, min(kLane, rows - t * kLane), before.y + t * kLane};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = tid; route < count; route += kThreads) {
    const bool shared = route % width == p.top_k;
    const uint expert = shared ? 0 : routes[route];
    const uint row = shared ? total.y + route / width
                            : first_rows[expert] +
                                  atomic_fetch_add_explicit(&cursors[expert], 1u, memory_order_relaxed);
    grouped_routes[row] = route;
    route_rows[route] = row;
  }
  const uint shared_tiles = (p.rows + kLane - 1) / kLane, live = total.x + shared_tiles;
  if (tid < shared_tiles)
    tiles[total.x + tid] =
        MoeTileDescriptor{p.experts, min(kLane, p.rows - tid * kLane), total.y + tid * kLane};
  if (tid == 0) {
    const uint up = p.gate_up_columns, down = p.down_columns;
    *tile_count = MoeTileCount{live, live, {up, live, 1}, {down, live, 1}, {up, live, 1}, {down, live, 1},
                               {up, 0, 1}, {down, 0, 1}, {live * (up + down), 1, 1}};
  }
  split_release(counter, tid);
}
typedef decltype(moe_exact_route<bfloat>) MoeExactRouteBf16;
typedef decltype(moe_exact_route<float>) MoeExactRouteF32;
template [[host_name("moe_exact_route_bf16")]] kernel MoeExactRouteBf16 moe_exact_route<bfloat>;
template [[host_name("moe_exact_route_f32")]] kernel MoeExactRouteF32 moe_exact_route<float>;
