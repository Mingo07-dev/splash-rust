// splash-rust: new file, after kernels/common/attention_qkv_prepare.h and kernels/shared/{attention_qkv,
// paged_attention,kv_path_commit}.metal of paperniuk/splash tag 1.9.1-m1.1 (353ce8f3). Apache-2.0; see NOTICE.
//
// Muse Glimmer's attention: 32 query heads of 128 dimensions with a gate each, 2 KV heads, F32 head norms of
// epsilon 1e-5, bf16 pages. Three layers of four rotate their heads and see a window of 2,047 tokens before a
// row; the fourth does neither.
#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/kv_path_commit.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/paged_attention_sgf.h"
#include "metal/kernels/common/paged_attention_tile.h"
#include "metal/kernels/common/rms_epsilon.h"

constant constexpr uint kKvHeads = 2;
constant constexpr uint kGroup = 16;
constant constexpr uint kHeadDim = 128;
constant constexpr uint kQueryHeads = kKvHeads * kGroup;
constant constexpr uint kWindow = 2047;

#define PAGE_TABLES(First)                                       \
  device const SplashKvPage *page_table0 [[buffer(First)]],      \
  device const SplashKvPage *page_table1 [[buffer(First + 1)]],  \
  device const SplashKvPage *page_table2 [[buffer(First + 2)]],  \
  device const SplashKvPage *page_table3 [[buffer(First + 3)]],  \
  device const SplashKvPage *page_table4 [[buffer(First + 4)]],  \
  device const SplashKvPage *page_table5 [[buffer(First + 5)]],  \
  device const SplashKvPage *page_table6 [[buffer(First + 6)]],  \
  device const SplashKvPage *page_table7 [[buffer(First + 7)]]
#define PAGE_TABLE(Sequence)                                                                             \
  SPLASH_LANE_BINDING(Sequence, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, \
                      page_table6, page_table7)

// full_qkv_storage_phase (attention_qkv_prepare.h) of these heads, with the norms' epsilon: a threadgroup
// normalizes a head of a row and, Rotated, turns its pairs (i, i + 64) by the packed row's RoPE table row. Group
// (head, row, sequence): a query head goes to its sequence's staging rows, a K head with the V head of its index to
// the row's page slot.
template <bool Rotated>
inline void prepare_head(
    device const bfloat *qkv, device const float *q_norm, device const float *k_norm, device const float *rope_cos,
    device const float *rope_sin, device bfloat *queries, device const SplashKvPage *page_table,
    device const SplashLaneRows *layout, constant SplashAttentionParams &params, threadgroup float *reductions,
    threadgroup bfloat *normalized, threadgroup float *maxima, uint3 group, uint thread_index, uint lane,
    uint simd_group) {
  // A query head's queries, then its gate.
  constexpr uint QStride = 2 * kHeadDim;
  constexpr uint QWidth = kQueryHeads * QStride, KWidth = kKvHeads * kHeadDim;
  constexpr uint PackedStride = QWidth + 2 * KWidth;
  constexpr uint Pairs = kHeadDim / 2;
  const uint sequence_row = group.y;
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const bool query = group.x < kQueryHeads;
  const bool stores =
      !query && splash_attention_rows_valid(params, sequence) && sequence_row < sequence.row_bound;
  const SplashKvPage page = stores ? splash_store_page(page_table, sequence, sequence_row) : SPLASH_KV_PAGE_ABSENT;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (sequence_row >= rows.rows || (!query && !stores))
    return;
  const uint head_index = query ? group.x : group.x - kQueryHeads;
  const ulong packed = ulong(rows.first) + sequence_row;
  device const bfloat *source =
      qkv + packed * PackedStride + (query ? head_index * QStride : QWidth + head_index * kHeadDim);
  device const float *weight = query ? q_norm : k_norm;

  const float element = float(source[thread_index]);
  const bfloat value = query ? bfloat(0.0f) : source[KWidth + thread_index];
  const float inverse = rms_inverse_of_sums<RmsEpsilonE5, kHeadDim / 32>(element * element, kHeadDim, reductions,
                                                                         thread_index, lane, simd_group);
  normalized[thread_index] = bfloat(element * inverse * weight[thread_index]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bfloat result = normalized[thread_index];
  if constexpr (Rotated) {
    const uint pair = thread_index % Pairs;
    const float first = float(normalized[pair]), second = float(normalized[pair + Pairs]);
    const float cosine = rope_cos[packed * Pairs + pair];
    const float sine = rope_sin[packed * Pairs + pair];
    result = thread_index < Pairs ? bfloat(first * cosine - second * sine)
                                  : bfloat(second * cosine + first * sine);
  }
  if (query) {
    const uint kv_head = head_index / kGroup, local_head = head_index % kGroup;
    queries[((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + sequence_row) * kGroup +
             local_head) * kHeadDim + thread_index] = result;
    return;
  }
  splash_store_kv_slot<kKvHeads, kHeadDim, bfloat, false>(page, sequence, params.kv, maxima, head_index, sequence_row,
                                                         result, value, thread_index, lane, simd_group);
}

kernel void attention_bf16_qkv_kv2_g16_d128_e5_f32(
    device const bfloat *qkv [[buffer(0)]], device const float *q_norm [[buffer(1)]],
    device const float *k_norm [[buffer(2)]], device const float *rope_cos [[buffer(3)]],
    device const float *rope_sin [[buffer(4)]], device bfloat *queries [[buffer(5)]], PAGE_TABLES(6),
    device const SplashLaneRows *layout [[buffer(14)]], constant SplashAttentionParams &params [[buffer(15)]],
    uint3 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[kHeadDim / 32];
  threadgroup bfloat normalized[kHeadDim];
  SPLASH_STORE_MAXIMA_bfloat(kHeadDim)
  prepare_head<true>(qkv, q_norm, k_norm, rope_cos, rope_sin, queries, PAGE_TABLE(group.z), layout, params, reductions,
                     normalized, maxima, group, thread_index, lane, simd_group);
}

kernel void attention_bf16_qkv_kv2_g16_d128_nope_e5_f32(
    device const bfloat *qkv [[buffer(0)]], device const float *q_norm [[buffer(1)]],
    device const float *k_norm [[buffer(2)]], device bfloat *queries [[buffer(3)]], PAGE_TABLES(4),
    device const SplashLaneRows *layout [[buffer(12)]], constant SplashAttentionParams &params [[buffer(13)]],
    uint3 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[kHeadDim / 32];
  threadgroup bfloat normalized[kHeadDim];
  SPLASH_STORE_MAXIMA_bfloat(kHeadDim)
  prepare_head<false>(qkv, q_norm, k_norm, nullptr, nullptr, queries, PAGE_TABLE(group.z), layout, params, reductions,
                      normalized, maxima, group, thread_index, lane, simd_group);
}

// The register tile (paged_attention_sgf.h) over the pages of a split, a simdgroup per eight fused rows of a tile's
// part. Grid {KV heads x parts, tiles, splits}.
constant constexpr uint kParts = SPLASH_ATTENTION_TILE_PARTS(kGroup);
constant constexpr uint kSimdgroups = kGroup / kParts;
#define GLIMMER_SPLIT(Name, Window)                                                                            \
  kernel void Name(                                                                                           \
      device bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],                             \
      device float *statistics [[buffer(2)]], PAGE_TABLES(3), device const SplashTreeRow *tree [[buffer(11)]], \
      device const SplashLaneRows *layout [[buffer(12)]], constant SplashAttentionParams &params [[buffer(13)]], \
      uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],               \
      uint lane [[thread_index_in_simdgroup]]) {                                                              \
    threadgroup uint query_stage[kSimdgroups * 32 * (kHeadDim / 8)];                                          \
    const uint split = group.z, kv_head = group.x / kParts;                                                   \
    const uint s = splash_attention_sequence_of_tile(params, group.y);                                        \
    constant SplashAttentionSequence &sequence = params.sequence[s];                                          \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s);                                \
    const SplashAttentionTile tile =                                                                          \
        splash_attention_tile_part<kGroup, SPLASH_ATTENTION_TILE_ROWS, kParts, kHeadDim>(                     \
            splash_attention_tile<kKvHeads, kGroup, kHeadDim>(params, sequence, rows, kv_head,                \
                                                              group.y - sequence.first_tile),                 \
            group.x % kParts, sequence.split_count);                                                          \
    if (!tile.active || split >= tile.splits || sg >= kSimdgroups)                                            \
      return;                                                                                                 \
    q8sgf::tile<kKvHeads, kGroup, bfloat, SPLASH_ATTENTION_TILE_ROWS / kParts, kHeadDim, Window>(             \
        queries + tile.offset, PAGE_TABLE(s), params.kv, kv_head, tile.first_position, tile.active_rows,      \
        tile.splits, split, partials, statistics, tile.first_slot + split,                                    \
        splash_attention_tree(params, sequence, rows, tree, tile.first_position), sg, lane, query_stage);     \
  }
GLIMMER_SPLIT(attention_bf16_split_sgf_kv2_g16_d128, 0)
GLIMMER_SPLIT(attention_bf16_split_sgf_kv2_g16_d128_w2047, kWindow)
#undef GLIMMER_SPLIT

// splash_attention_reduce_phase (paged_attention.metal) of these heads: a threadgroup per fused row of a tile adds
// up its splits and writes the row, gated, as the output projection's input, with Table into the projection's table
// too. Grid {KV heads, fused rows, tiles}.
template <uint Window, uint Table>
inline void reduce_tile(
    device const float *partials, device const float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device bfloat *table, device float *sums, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, uint3 group, uint thread_index, threadgroup float *weights,
    threadgroup float *group_values, threadgroup bfloat *pairs) {
  constexpr ushort M = SPLASH_ATTENTION_TILE_ROWS * kGroup;
  const uint fused_row = group.y;
  const uint s = splash_attention_sequence_of_tile(params, group.z);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile = splash_attention_tile<kKvHeads, kGroup, kHeadDim>(
      params, sequence, rows, group.x, group.z - sequence.first_tile);
  if (!tile.active || fused_row >= M)
    return;
  const bfloat value =
      splash_attention_reduce_row<kGroup, SPLASH_ATTENTION_TILE_ROWS, kParts, kHeadDim, Window>(
          partials, statistics, tile, sequence.split_count, params.trees != 0, sequence.committed_tokens, fused_row,
          thread_index, weights, group_values);
  const SplashAttentionOutput place = splash_attention_output(
      params, s, rows, tile.first_position - sequence.committed_tokens + fused_row / kGroup);
  splash_attention_output_row<kQueryHeads, kKvHeads, kHeadDim, true, Table>(
      value, packed_qkv, hidden, table, sums, place.packed, place.output, group.x * kGroup + fused_row % kGroup,
      thread_index, place.writes, pairs);
}
#define GLIMMER_REDUCE(Name, Window, Table)                                                                    \
  kernel void Name(                                                                                           \
      device const float *partials [[buffer(0)]], device const float *statistics [[buffer(1)]],               \
      device const bfloat *packed_qkv [[buffer(2)]], device bfloat *hidden [[buffer(3)]],                     \
      device bfloat *table [[buffer(4)]], device float *sums [[buffer(5)]],                                   \
      device const SplashLaneRows *layout [[buffer(6)]], constant SplashAttentionParams &params [[buffer(7)]], \
      uint3 group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) {      \
    threadgroup float weights[SplashAttentionMaximumSplits];                                                  \
    threadgroup float group_values[kHeadDim / 32];                                                            \
    threadgroup bfloat pairs[kHeadDim];                                                                       \
    reduce_tile<Window, Table>(partials, statistics, packed_qkv, hidden, table, sums, layout, params, group,  \
                               thread_index, weights, group_values, pairs);                                   \
  }
GLIMMER_REDUCE(attention_reduce_kv2_g16_d128, 0, 0)
GLIMMER_REDUCE(attention_reduce_kv2_g16_d128_table16f, 0, SplashAttentionTable16F)
GLIMMER_REDUCE(attention_reduce_kv2_g16_d128_w2047, kWindow, 0)
GLIMMER_REDUCE(attention_reduce_kv2_g16_d128_w2047_table16f, kWindow, SplashAttentionTable16F)
#undef GLIMMER_REDUCE

PAGED_ATTENTION_PATH_COMMIT(attention_bf16_commit_kv2_d128, 2, 128, bfloat, false)
#undef PAGED_ATTENTION_PATH_COMMIT
