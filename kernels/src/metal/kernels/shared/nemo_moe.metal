// splash-rust: new file, after kernels/shared/{moe,moe_gguf_mma}.metal of iansltx/splash (bb82b06f) and
// kernels/shared/moe_gguf_exact.metal here. Apache-2.0; see NOTICE.
//
// NemoChonk's mixture of 512 experts without a gate: the biased selection of each row's experts, the grouping of the
// routes into tiles of one expert, and the experts' two passes. The experts read their rows in place, and a row's
// output does not depend on the rows that share its tile: the chain tile (gguf_chain_tile.h) and the MMAs of any
// height give it the same bits.
#pragma clang fp reassociate(off)
#include "metal/abi/MoE.h"
#include "metal/abi/NemoMoe.h"
#include "metal/kernels/common/gguf_chain_tile.h"
#include "metal/kernels/common/gguf_mma_tile.h"
#include "metal/kernels/common/gguf_tile.h"

using namespace gguf_mma;

constant constexpr uint kExperts = SPLASH_MOE_WIDE_EXPERT_SLOTS;

inline float nemo_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

// Threadgroup r: row r's top_k experts of the highest sigmoid(score) + bias, the lowest id first among equals. Their
// weights are the sigmoids alone, over their sum, times the scale. Lane l of the first simdgroup holds experts l,
// l + 32, ...
kernel void nemo_moe_route(device const float *scores [[buffer(0)]], device const float *bias [[buffer(1)]],
                           device uint *selected [[buffer(2)]], device float *weights [[buffer(3)]],
                           constant NemoMoeRouteParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float ranked[kExperts];
  device const float *own = scores + ulong(row) * kExperts;
  ranked[thread_index] = nemo_sigmoid(own[thread_index]) + bias[thread_index];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group != 0) return;

  constexpr uint slots = kExperts / 32;
  // Only constant indices, so that they stay in registers: a slot found at run time would put them in memory.
  float mine[slots];
#pragma unroll
  for (uint slot = 0; slot < slots; ++slot) mine[slot] = ranked[lane + 32 * slot];
  float weight[32];
  float total = 0.0f;
  for (uint rank = 0; rank < p.top_k; ++rank) {
    float best = -INFINITY;
    uint best_slot = 0;
#pragma unroll
    for (uint slot = 0; slot < slots; ++slot) {
      const bool better = mine[slot] > best;
      best = select(best, mine[slot], better);
      best_slot = select(best_slot, slot, better);
    }
    const uint candidate = best == simd_max(best) ? lane + 32 * best_slot : ~0u;
    const uint winner = simd_min(candidate);
#pragma unroll
    for (uint slot = 0; slot < slots; ++slot)
      mine[slot] = select(mine[slot], -INFINITY, candidate == winner && slot == best_slot);
    weight[rank] = nemo_sigmoid(own[winner]);
    total += weight[rank];
    if (lane == 0) selected[ulong(row) * p.top_k + rank] = winner;
  }
  if (lane == 0)
    for (uint rank = 0; rank < p.top_k; ++rank)
      weights[ulong(row) * p.top_k + rank] = weight[rank] / total * p.scale;
}

// Sorts the routes by expert into tiles of at most tile_rows, a grouped row a route, each tile's rows following those
// of the tile before it. One threadgroup, whose thread e owns expert e.
kernel void nemo_moe_group(device const uint *selected [[buffer(0)]], device MoeTileDescriptor *tiles [[buffer(1)]],
                           device NemoMoeGrids *grids [[buffer(2)]], device uint *grouped_routes [[buffer(3)]],
                           device uint *route_rows [[buffer(4)]], constant NemoMoeGroupParams &p [[buffer(5)]],
                           uint expert [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[kExperts], cursors[kExperts];
  threadgroup uint first_rows[kExperts];
  threadgroup uint2 totals[kExperts / 32];
  atomic_store_explicit(&counts[expert], 0u, memory_order_relaxed);
  atomic_store_explicit(&cursors[expert], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = expert; route < p.routes; route += kExperts)
    atomic_fetch_add_explicit(&counts[selected[route]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = atomic_load_explicit(&counts[expert], memory_order_relaxed);
  // The tiles and the rows of the experts before this one.
  const uint2 own = uint2((count + p.tile_rows - 1) / p.tile_rows, count);
  uint2 before = simd_prefix_exclusive_sum(own);
  if (lane == 31) totals[simd_group] = before + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint live = 0;
  for (uint group = 0; group < kExperts / 32; ++group) {
    if (group < simd_group) before += totals[group];
    live += totals[group].x;
  }
  first_rows[expert] = before.y;
  for (uint tile = 0; tile < own.x; ++tile)
    tiles[before.x + tile] = MoeTileDescriptor{expert, min(p.tile_rows, count - tile * p.tile_rows),
                                               before.y + tile * p.tile_rows};
  if (expert == 0) *grids = NemoMoeGrids{{p.up_columns, live, 1}, {p.down_columns, live, 1}};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = expert; route < p.routes; route += kExperts) {
    const uint chosen = selected[route];
    const uint row = first_rows[chosen] + atomic_fetch_add_explicit(&cursors[chosen], 1u, memory_order_relaxed);
    grouped_routes[row] = route;
    route_rows[route] = row;
  }
}

namespace gguf_mma {
// The rows a lane multiplies, wherever they lie.
template <uint FM> struct ScatteredRows {
  device const bfloat *rows[FM][2];
};
template <uint FM>
inline void load_inputs(ScatteredRows<FM> x, uint, uint k0, sgmatrix::Lane l, thread uint2 (&v)[FM][2]) {
  const uint k = k0 + 4 * (l.fm >> 1) + 16 * (l.fm & 1);
#pragma unroll
  for (uint r = 0; r < FM; ++r)
#pragma unroll
    for (uint e = 0; e < 2; ++e) v[r][e] = *reinterpret_cast<device const uint2 *>(x.rows[r][e] + k);
}
} // namespace gguf_mma

constant uint kNemoExpertFormat [[function_constant(0)]];

// Rows up to which the chain tile is the faster one.
constant constexpr uint kNemoChainRows = 2;

inline bfloat nemo_clamped_square(float v) {
  const float r = max(0.0f, 16.0f * precise::tanh(v * (1.0f / 16.0f)));
  return bfloat(r * r);
}

// Threadgroup (x, y): 64 columns of tile y, two simdgroups of 32 for each part of the inputs. Up reads each row through
// its route and squares its clamped positive part. Down reads and writes the grouped rows; its few columns leave lanes
// idle, so two parts of its inputs are summed side by side, whatever the tile's rows, and the second is added last.
template <ushort Rows, bool Up>
kernel void nemo_moe_expert(device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                            device const uint *grouped_routes [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                            device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                            device bfloat *output [[buffer(6)]], constant NemoMoeExpertParams &p [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Parts = Up ? 1 : 2;
  threadgroup half stage[Parts * GGUF_TILE_COLUMNS * kStride];
  threadgroup float second[Up ? 1 : Rows * GGUF_TILE_COLUMNS];
  threadgroup half2 table[kQuantPairTableEntries];
  const MoeTileDescriptor tile = tiles[group.y];
  const uint K = p.input_size, N = p.output_size, rows = tile.rows;
  constant QuantFormat &f = kQuantFormats[kNemoExpertFormat];
  const ulong units = ulong(tile.expert) * N * (K / 32);
  device uchar *e0 = w0 + units * f.plane0_bytes, *e1 = w1 + units * f.plane1_bytes,
               *em = meta + units / f.meta_groups * f.meta_bytes;
  const auto row_at = [&](uint row) {
    const uint grouped = tile.first_row + min(row, rows - 1);
    return input + ulong(Up ? grouped_routes[grouped] / p.routes_per_row : grouped) * K;
  };
  device bfloat *out = output + ulong(tile.first_row) * N;
  const uint side = simd_group % 2 * kColumns, part = simd_group / 2;
  const uint origin = group.x * GGUF_TILE_COLUMNS + side, thread_index = simd_group * 32 + lane;
  const uint steps = K / kStep / Parts;
  // Stores the sums that `each` gives a function of a row, a column and a sum.
  const auto finish = [&](auto each) {
    if constexpr (Parts > 1) {
      if (part == 1)
        each([&](uint row, uint column, float v) {
          if (row < rows) second[row * GGUF_TILE_COLUMNS + side + column] = v;
        });
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (part == 1) return;
    }
    each([&](uint row, uint column, float v) {
      if (row >= rows) return;
      if constexpr (Parts > 1) v = v + second[row * GGUF_TILE_COLUMNS + side + column];
      out[ulong(row) * N + origin + column] = Up ? nemo_clamped_square(v) : bfloat(v);
    });
  };
  quant_format_switch(kNemoExpertFormat, [&](auto format) {
    typedef decltype(format) F;
    quant_pair_table<F>(table, thread_index, Parts * GGUF_STAGED_THREADS);
    if (rows <= kNemoChainRows) {
      float sums[kNemoChainRows];
      device const bfloat *at[kNemoChainRows] = {row_at(0), row_at(1)};
      chain_rows<F, kNemoChainRows>([&](uint r) { return at[r]; }, rows, K, e0, e1, em, origin + lane, table, sums,
                                    part * steps, (part + 1) * steps);
      finish([&](auto store) {
        for (uint row = 0; row < rows; ++row) store(row, lane, sums[row]);
      });
      return;
    }
    const sgmatrix::Lane l = sgmatrix::lane_map(lane);
    const auto product = [&](auto fragments) {
      constexpr uint FM = decltype(fragments)::value;
      ScatteredRows<FM> x;
      for (uint r = 0; r < FM; ++r)
        for (uint e = 0; e < 2; ++e) x.rows[r][e] = row_at(8 * r + l.fn + e);
      float2 acc[FN][FM];
      zero(acc);
      accumulate<F, FM>(x, e0, e1, em, K, origin, stage + simd_group * kSimdgroupStage, table, lane, part * steps,
                        (part + 1) * steps, acc);
      finish([&](auto store) { elements(acc, l, store); });
    };
    if constexpr (Rows > 8) {
      if (rows > 16) return product(integral_constant<uint, 4>{});
      if (rows > 8) return product(integral_constant<uint, 2>{});
    }
    product(integral_constant<uint, 1>{});
  });
}
typedef decltype(nemo_moe_expert<8, true>) NemoMoeExpertKernel;
template [[host_name("nemo_moe_expert_m8_up")]] kernel NemoMoeExpertKernel nemo_moe_expert<8, true>;
template [[host_name("nemo_moe_expert_m8_down")]] kernel NemoMoeExpertKernel nemo_moe_expert<8, false>;
template [[host_name("nemo_moe_expert_m32_up")]] kernel NemoMoeExpertKernel nemo_moe_expert<32, true>;
template [[host_name("nemo_moe_expert_m32_down")]] kernel NemoMoeExpertKernel nemo_moe_expert<32, false>;
