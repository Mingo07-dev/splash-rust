// splash-rust: new file, after kernels/common/sparse_attention_sgf.h and the register splits of
// kernels/shared/sparse_attention.metal of paperniuk/splash tag 1.8.2-m1 (9fbac1ee). Apache-2.0; see NOTICE.
//
// The BF16 register split of sparse_attention.metal for tiles of one row. That tile gives each of its eight rows a
// SIMD group and, for a row alone, runs seven more that repeat it; here a SIMD group is a threadgroup of its own and
// takes a split. The row gets the same bits: the splits, their entries' order, the 32 tokens of a step and the order
// each sum adds in are that tile's (on Apple7/8 an 8x8 MMA is eight multiply-adds in ascending order, each rounded
// once, so a product and its transpose agree). PV runs as O = P V instead of O^T = V^T P^T: V is then read as the
// cache stores it, token-major, and needs no stage in threadgroup memory and no barrier.
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/sparse_attention_sgf.h"
#include "metal/kernels/common/sparse_attention_tile.h"
#include "metal/kernels/common/verify_tree.h"
using namespace q8sgf;

// The lane that holds elements (fm, fn) and (fm, fn + 1) of a fragment, fn even: lane_map's inverse.
inline ushort fragment_lane(uint fm, uint fn) {
  return ushort((fm & 4) << 2 | (fm & 3) << 1 | (fn & 4) << 1 | (fn & 2) >> 1);
}

// Bindings and grid of attention_bf16_sparse_sgf_kv2_g8_vt with 32 threads a threadgroup; the row masks (15), which
// rows apart do not have, are not read. A sequence's first position is its row's own: what the row reads of its block
// are the tokens of its path, each from the slot of its row. A tile writes the first eight fused rows of its slots,
// the ones the reduce reads of one row.
kernel void attention_bf16_sparse_row_kv2_g8_vt(
    device bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],
    device float *statistics [[buffer(2)]], device const SplashKvPage *page_table0 [[buffer(3)]],
    device const SplashKvPage *page_table1 [[buffer(4)]], device const SplashKvPage *page_table2 [[buffer(5)]],
    device const SplashKvPage *page_table3 [[buffer(6)]], device const SplashKvPage *page_table4 [[buffer(7)]],
    device const SplashKvPage *page_table5 [[buffer(8)]], device const SplashKvPage *page_table6 [[buffer(9)]],
    device const SplashKvPage *page_table7 [[buffer(10)]], device const SplashTreeRow *tree [[buffer(11)]],
    device const SplashLaneRows *layout [[buffer(12)]],
    device const uint *lists [[buffer(13)]], device const uint *counts [[buffer(14)]],
    constant SplashAttentionParams &params [[buffer(16)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint KVHeads = 2, Heads = 8, D = SPLASH_KV_HEAD_DIMENSION;
  constexpr uint TileFusedRows = SPLASH_ATTENTION_TILE_ROWS * Heads;
  constexpr uint BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  static_assert(D == 256 && BlockTokens == 4, "the fragment maps' dimensions, and two blocks a lane");

  const uint s = splash_attention_sequence_of_tile(params, group.y);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint kv_head = group.x % KVHeads, split = group.x / KVHeads, tile_index = group.y - sequence.first_tile;
  const SplashAttentionTile tile = splash_attention_tile<KVHeads, Heads, D>(
      params, sequence, splash_attention_rows(layout, params, s), kv_head, tile_index);
  if (!tile.active || tile.active_rows != 1 || split >= tile.splits) return;

  const SplashTreeRow row = tree[layout[params.first_sequence + s].first];
  const uint path = row.ancestors, block_begin = tile.first_position - row.depth;
  const uint causal_end = tile.first_position + 1;
  const uint history = splash_sparse_history_blocks(tile.first_position, 1);
  const uint stride = sequence.block_stride, list_index = sequence.block_list + tile_index;
  device const uint *list = lists + ulong(list_index) * stride;
  const uint count = stride ? min(counts[list_index], stride) : history;
  const uint per_split = splash_sparse_split_entries(count, tile.splits);
  const uint begin = split * per_split;
  if (begin >= count) return;
  const uint end = min(count, begin + per_split);

  device const SplashKvPage *page_table =
      SPLASH_LANE_BINDING(s, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, page_table6,
                          page_table7);
  const SplashKvAddressing<KVHeads, D, bfloat> addressing(params.kv, kv_head);
  const Lane l = lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  // Scores and probabilities are fragments of [token][query head]. PV takes the probabilities as [query head][token]:
  // a lane's two are in these lanes, in element fm & 1 of their pairs.
  const ushort first_lane = fragment_lane(fn, fm & ~1u), second_lane = fragment_lane(fn + 1, fm & ~1u);
  const bool odd = fm & 1;
  device const ushort *q0 = reinterpret_cast<device const ushort *>(queries + tile.offset) + fn * D;
  device const ushort *q1 = q0 + D;
  // Of query head fm: output 8 b + t holds dimensions 64 b + block_dimension(fn, t) and those of fn + 1.
  float2 output[32];
#pragma unroll
  for (uint d = 0; d < 32; ++d) output[d] = float2(0.0f);
  float2 row_max(-INFINITY), row_sum(0.0f);

  for (uint step = begin; step < end; step += kSparseSgfBlocks) {
    // This lane's four tokens page_token(fm, i): two of each of two blocks.
    device const bfloat *keys[4] = {nullptr, nullptr, nullptr, nullptr};
    device const bfloat *values[4] = {nullptr, nullptr, nullptr, nullptr};
    bool allowed[4] = {false, false, false, false};
#pragma unroll
    for (uint h = 0; h < 2; ++h) {
      const uint index = step + page_token(fm, 2 * h) / BlockTokens;
      if (index >= end) continue;
      const uint entry = stride ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | 1u;
      const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
      if (!(entry & 1u) || block >= history) continue;
#pragma unroll
      for (uint i = 2 * h; i < 2 * h + 2; ++i) {
        const uint position = block * BlockTokens + page_token(fm, i) % BlockTokens;
        allowed[i] = position < causal_end;
        const bool of_block = allowed[i] && position >= block_begin;
        const uint slot = of_block ? block_begin + splash_path_row(path, position - block_begin) : position;
        const SplashKvPageTensors<bfloat> page = addressing.page(page_table[slot / SplashKvPageTokens]);
        const ulong at = ulong(slot % SplashKvPageTokens) * D;
        keys[i] = page.keys + at;
        values[i] = page.values + at;
      }
    }

    float2 scores[4];
#pragma unroll
    for (uint i = 0; i < 4; ++i) scores[i] = float2(0.0f);
#pragma unroll
    for (uint b = 0; b < 4; ++b) {
      // Loaded again each step: held across the loop they cost registers (sparse_attention_sgf.h).
      uint query[8];
#pragma unroll
      for (uint t = 0; t < 8; t += 2) {
        const uint d = 64 * b + block_dimension(fm, t);
        const uint x = *reinterpret_cast<device const uint *>(q0 + d);
        const uint y = *reinterpret_cast<device const uint *>(q1 + d);
        query[t] = (x & 0xFFFFu) | (y << 16);
        query[t + 1] = (x >> 16) | (y & 0xFFFF0000u);
      }
#pragma unroll
      for (uint i = 0; i < 4; ++i) {
        KeyRun<bfloat> run{};
        if (keys[i]) run.load(keys[i] + 64 * b + 8 * fn);
#pragma unroll
        for (uint t = 0; t < 8; ++t) mma(scores[i], run.step(t), bfloat_pair(query[t]));
      }
    }

    float2 local_max(-INFINITY);
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
      scores[i] = allowed[i] ? scores[i] * 0.0625f : float2(-INFINITY);
      local_max = max(local_max, scores[i]);
    }
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
    local_max = max(local_max, simd_shuffle_xor(local_max, 4));
    local_max = max(local_max, simd_shuffle_xor(local_max, 16));
    const float2 next_max = max(row_max, local_max);
    float2 local_sum(0.0f);
    uint4 packed;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
      const float2 probability = allowed[i] ? fast::exp(scores[i] - next_max) : float2(0.0f);
      local_sum += probability;
      packed[i] = as_type<uint>(bfloat2(probability));
    }
    local_sum += simd_shuffle_xor(local_sum, 2);
    local_sum += simd_shuffle_xor(local_sum, 4);
    local_sum += simd_shuffle_xor(local_sum, 16);
    const float2 scale(next_max.x == -INFINITY || next_max.x == row_max.x ? 1.0f : fast::exp(row_max.x - next_max.x),
                       next_max.y == -INFINITY || next_max.y == row_max.y ? 1.0f : fast::exp(row_max.y - next_max.y));
    row_sum = row_sum * scale + local_sum;
    row_max = next_max;
    if (simd_any(scale.x != 1.0f || scale.y != 1.0f)) {
      const float own = simd_shuffle(scale, first_lane)[odd];
#pragma unroll
      for (uint d = 0; d < 32; ++d) output[d] *= own;
    }

    const uint4 first = simd_shuffle(packed, first_lane), second = simd_shuffle(packed, second_lane);
#pragma unroll
    for (uint b = 0; b < 4; ++b) {
#pragma unroll
      for (uint i = 0; i < 4; ++i) {
        KeyRun<bfloat> run{};
        if (values[i]) run.load(values[i] + 64 * b + 8 * fn);
        const float2 weights = bfloat_halves(first[i], second[i], odd);
#pragma unroll
        for (uint t = 0; t < 8; ++t) mma(output[8 * b + t], weights, run.step(t));
      }
    }
  }

  const ulong slot = tile.first_slot + split;
  device float *target = partials + (slot * TileFusedRows + fm) * D;
#pragma unroll
  for (uint d = 0; d < 32; ++d) {
    const uint first = 64 * (d / 8);
    target[first + block_dimension(fn, d % 8)] = output[d].x;
    target[first + block_dimension(fn + 1, d % 8)] = output[d].y;
  }
  if (fm == 0) {
    device float *stat = statistics + (slot * TileFusedRows + fn) * 2;
    stat[0] = row_max.x;
    stat[1] = row_sum.x;
    stat[2] = row_max.y;
    stat[3] = row_sum.y;
  }
}
