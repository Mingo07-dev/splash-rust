// splash-rust: new file, after kernels/shared/moe_gguf_mma.metal of paperniuk/splash tag 1.8.2-m1 (9fbac1ee).
// Apache-2.0; see NOTICE.
//
// The expert passes of moe_gguf_mma.metal (bindings, grids and outputs of its 8-row passes), with a row's bits
// independent of the rows that share its tile: a tile of few rows takes the chain tile (gguf_chain_tile.h) and
// another the 8-row MMA, and both give a row the same bits. The gate and up read their rows in place, through the
// grouped routes.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_chain_tile.h"
#include "metal/kernels/common/gguf_mma_tile.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

using namespace gguf_mma;

namespace gguf_mma {
// The two rows a lane multiplies, wherever they lie.
struct RowPair {
  device const bfloat *rows[2];
};
template <uint FM>
inline void load_inputs(RowPair x, uint, uint k0, sgmatrix::Lane l, thread uint2 (&v)[FM][2]) {
  static_assert(FM == 1, "a tile of eight rows");
  const uint k = k0 + 4 * (l.fm >> 1) + 16 * (l.fm & 1);
#pragma unroll
  for (uint e = 0; e < 2; ++e) v[0][e] = *reinterpret_cast<device const uint2 *>(x.rows[e] + k);
}
} // namespace gguf_mma

// The formats of a pass: the routed then the shared experts' (down: 0 and 1; gate and up: 0-3), each once in ascending
// order, the last repeated.
constant uint kExactFormat0 [[function_constant(0)]];
constant uint kExactFormat1 [[function_constant(1)]];
constant uint kExactFormat2 [[function_constant(2)]];
constant uint kExactFormat3 [[function_constant(3)]];

// Rows up to which the chain tile is the faster one.
constant constexpr uint kChainRows = 2;

template <uint Count, class Body> inline void exact_format(uint format, Body body) {
  if constexpr (Count > 3)
    if (kExactFormat3 != kExactFormat2 && format == kExactFormat3) return quant_format_switch(kExactFormat3, body);
  if constexpr (Count > 2)
    if (kExactFormat2 != kExactFormat1 && format == kExactFormat2) return quant_format_switch(kExactFormat2, body);
  if (kExactFormat1 != kExactFormat0 && format == kExactFormat1) return quant_format_switch(kExactFormat1, body);
  quant_format_switch(kExactFormat0, body);
}

// The sums of one column of `segment` over a tile's one or two rows.
template <class F, class RowAt>
inline void exact_chain(RowAt row_at, uint rows, uint K, MoeGgufSegment segment, uint column,
                        threadgroup half2 *table, thread float (&sums)[kChainRows]) {
  if (rows == 1) {
    float one[1];
    chain_rows<F, 1>(row_at, 1, K, segment.w0, segment.w1, segment.meta, column, table, one);
    sums[0] = one[0];
  } else {
    chain_rows<F, kChainRows>(row_at, rows, K, segment.w0, segment.w1, segment.meta, column, table, sums);
  }
}

// Threadgroup (x, y): 64 columns of tile y, two simdgroups of 32.
kernel void moe_expert_gguf_exact_down(device bfloat *input [[buffer(0)]],
                                       device const MoeTileDescriptor *tiles [[buffer(1)]],
                                       device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                       device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                       device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                       device const float *expert_scales [[buffer(8)]],
                                       constant MoeGgufExpertParams &p [[buffer(9)]],
                                       constant ulong *chunks [[buffer(10)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 table[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format, slots,
                          chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  const uint K = p.input_size, N = p.output_size, rows = tile.rows;
  device const bfloat *x = input + ulong(tile.first_row) * K;
  device bfloat *out = output + ulong(tile.first_row) * N;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns, thread_index = simd_group * 32 + lane;
  exact_format<2>(s.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(table, thread_index, GGUF_STAGED_THREADS);
    if (rows <= kChainRows) {
      float sums[kChainRows];
      exact_chain<F>([&](uint r) { return x + ulong(r) * K; }, rows, K, s, origin + lane, table, sums);
      for (uint row = 0; row < rows; ++row) out[ulong(row) * N + origin + lane] = bfloat(sums[row] * scale);
      return;
    }
    float2 acc[FN][1];
    zero(acc);
    accumulate<F, 1>(x, s.w0, s.w1, s.meta, K, origin, stage + simd_group * kSimdgroupStage, table, lane, 0, K / kStep,
                     acc);
    elements(acc, sgmatrix::lane_map(lane), [&](uint row, uint column, float v) {
      if (row < rows) out[ulong(row) * N + origin + column] = bfloat(v * scale);
    });
  });
}

// up(x) * silu(gate(x)). Threadgroup (x, y): a gate and an up simdgroup on the same 32 columns of tile y. The gate
// parks its bf16 sums in its stage, which it no longer reads, for the up's products.
template <ushort Tables>
kernel void moe_expert_gguf_exact_gate_up(
    device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]], device uchar *gsw1 [[buffer(4)]],
    device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]], device const uint *grouped_routes [[buffer(12)]],
    constant MoeGgufGateUpParams &p [[buffer(13)]], constant ulong *chunks [[buffer(14)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 pairs[Tables * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gate =
      moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size, p.gate_routed_format,
                          p.gate_shared_format, slots, chunks, p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment up =
      moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size, p.up_routed_format, p.up_shared_format,
                          slots, chunks, p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint K = p.input_size, N = p.output_size, rows = tile.rows;
  const auto row_at = [&](uint row) {
    return input + ulong(grouped_routes[tile.first_row + min(row, rows - 1)] / p.routes_per_row) * K;
  };
  device bfloat *out = output + ulong(tile.first_row) * N;
  const uint origin = group.x * kColumns, thread_index = simd_group * 32 + lane;
  const bool ups = simd_group == 1;
  const MoeGgufSegment s = ups ? up : gate;
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, ups ? 1 : 0);
  threadgroup bfloat *parked = reinterpret_cast<threadgroup bfloat *>(stage);
  static_assert(8 * kColumns * sizeof(bfloat) <= kSimdgroupStage * sizeof(half), "the gate fits a stage");
  const auto product = [](float v, bfloat g) { return bfloat(float(bfloat(v)) * splash_silu(float(g))); };

  // Every thread fills the pair tables before one barrier, the up's in the second table where the formats differ.
  bool filled = false;
  exact_format<4>(gate.format, [&](auto f) {
    filled |= quant_pair_entries<decltype(f)>(pairs, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    exact_format<4>(up.format, [&](auto f) {
      filled |= quant_pair_entries<decltype(f)>(pairs + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (filled) threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup half2 *table = pairs + (Tables == 2 && ups ? kQuantPairTableEntries : 0);

  if (rows <= kChainRows) {
    float sums[kChainRows];
    device const bfloat *at[kChainRows] = {row_at(0), row_at(1)};
    exact_format<4>(s.format, [&](auto f) {
      exact_chain<decltype(f)>([&](uint r) { return at[r]; }, rows, K, s, origin + lane, table, sums);
    });
    if (!ups)
      for (uint row = 0; row < rows; ++row) parked[row * kColumns + lane] = bfloat(sums[row] * scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ups)
      for (uint row = 0; row < rows; ++row)
        out[ulong(row) * N + origin + lane] = product(sums[row] * scale, parked[row * kColumns + lane]);
    return;
  }
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const RowPair x = {{row_at(l.fn), row_at(l.fn + 1)}};
  float2 acc[FN][1];
  zero(acc);
  exact_format<4>(s.format, [&](auto f) {
    accumulate<decltype(f), 1>(x, s.w0, s.w1, s.meta, K, origin, stage + simd_group * kSimdgroupStage, table, lane, 0,
                               K / kStep, acc);
  });
  if (!ups)
    elements(acc, l, [&](uint row, uint column, float v) { parked[row * kColumns + column] = bfloat(v * scale); });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ups)
    elements(acc, l, [&](uint row, uint column, float v) {
      if (row < rows) out[ulong(row) * N + origin + column] = product(v * scale, parked[row * kColumns + column]);
    });
}
typedef decltype(moe_expert_gguf_exact_gate_up<1>) MoeExpertGgufExactGateUpKernel;
template [[host_name("moe_expert_gguf_exact_gate_up")]] kernel MoeExpertGgufExactGateUpKernel
    moe_expert_gguf_exact_gate_up<1>;
template [[host_name("moe_expert_gguf_exact_gate_up_mixed")]] kernel MoeExpertGgufExactGateUpKernel
    moe_expert_gguf_exact_gate_up<2>;
