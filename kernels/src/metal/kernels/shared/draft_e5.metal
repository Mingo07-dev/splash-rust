// splash-rust: new file, after kernels/decode/draft.metal, kernels/prefill/draft_context.metal and
// kernels/common/draft_context_kv.h of paperniuk/splash tag 1.9.1-m1.1 (353ce8f3). Apache-2.0; see NOTICE.
//
// The kernels that compute the q/k norms of a draft whose epsilon is 1e-5 (Muse Glimmer's), of 32 query heads over
// 8 KV heads; draft.metal's others take it as they are.
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/rms_epsilon.h"

using Epsilon = RmsEpsilonE5;
constant constexpr uint QHeads = SPLASH_DRAFT_QUERY_HEADS;
constant constexpr uint KVHeads = SPLASH_DRAFT_KV_HEADS;
constant constexpr uint HeadDim = SPLASH_DRAFT_HEAD_DIMENSION;
constant constexpr uint QWidth = draft_attention_width(QHeads);
constant constexpr uint KWidth = KVHeads * HeadDim;

// One head, normalized by `weight` and rotated by its RoPE row into `destination`.
inline void normed_rotated_head(device const bfloat *source, device const bfloat *weight, device const float *rope_cos,
                                device const float *rope_sin, device bfloat *destination,
                                threadgroup float *reductions, threadgroup bfloat *head, uint thread_index, uint lane,
                                uint simd_group) {
  const float value = thread_index < HeadDim ? float(source[thread_index]) : 0.0f;
  const float inverse = rms_inverse_of_sums<Epsilon>(value * value, HeadDim, reductions, thread_index, lane,
                                                     simd_group);
  if (thread_index < HeadDim)
    head[thread_index] = bfloat(value * inverse * float(weight[thread_index]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < HeadDim / 2) {
    const float first = float(head[thread_index]);
    const float second = float(head[thread_index + HeadDim / 2]);
    const float cosine = rope_cos[thread_index];
    const float sine = rope_sin[thread_index];
    destination[thread_index] = bfloat(first * cosine - second * sine);
    destination[thread_index + HeadDim / 2] = bfloat(second * cosine + first * sine);
  }
}

// draft_attention_qkv of one lane: a threadgroup a head of the block's rows, the queries' before the keys'; the
// first ones also transpose the values.
kernel void draft_attention_qkv_e5(
    device const bfloat *proposal_qkv [[buffer(0)]], device bfloat *queries [[buffer(1)]],
    device const bfloat *q_norm [[buffer(2)]], device const bfloat *k_norm [[buffer(3)]],
    device const float *rope_cos [[buffer(4)]], device const float *rope_sin [[buffer(5)]],
    device bfloat *query_keys [[buffer(6)]], device bfloat *query_values [[buffer(7)]],
    uint task [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  threadgroup bfloat head[HeadDim];
  constexpr uint Rows = SPLASH_DRAFT_QUERY_ROWS;
  constexpr uint Packed = draft_qkv_width(QHeads, KVHeads);
  const uint element = task * 256 + thread_index;
  if (element < Rows * KWidth) {
    const uint row = element / KWidth;
    const uint column = element % KWidth;
    query_values[column * Rows + row] = proposal_qkv[row * Packed + QWidth + KWidth + column];
  }

  constexpr uint QueryTasks = Rows * QHeads;
  const bool query = task < QueryTasks;
  const uint local_task = query ? task : task - QueryTasks;
  const uint heads = query ? QHeads : KVHeads;
  const uint row = local_task / heads;
  const uint attention_head = local_task % heads;
  normed_rotated_head(proposal_qkv + row * Packed + (query ? 0 : QWidth) + attention_head * HeadDim,
                      query ? q_norm : k_norm, rope_cos + row * SPLASH_DRAFT_ROPE_PAIRS,
                      rope_sin + row * SPLASH_DRAFT_ROPE_PAIRS,
                      (query ? queries : query_keys) + (attention_head * Rows + row) * HeadDim, reductions, head,
                      thread_index, lane, simd_group);
}

// prefill_draft_context_kv: a grid of (row, KV head) tasks, each a head's keys and values into the ring slot of the
// row's position.
kernel void prefill_draft_context_kv_e5(
    device const bfloat *context_kv [[buffer(0)]], device const bfloat *k_norm [[buffer(1)]],
    device const float *rope_cos [[buffer(2)]], device const float *rope_sin [[buffer(3)]],
    device bfloat *keys [[buffer(4)]], device bfloat *values [[buffer(5)]],
    constant DraftContextParams &params [[buffer(6)]], uint task [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  threadgroup bfloat head[HeadDim];
  constexpr uint Window = SPLASH_DRAFT_SLIDING_WINDOW;
  const uint row = task / KVHeads;
  const uint kv_head = task % KVHeads;
  if (row >= params.tokens)
    return;
  const uint slot = (params.start_position + row) % Window;
  device const bfloat *source = context_kv + ulong(row) * 2 * KWidth + kv_head * HeadDim;
  if (thread_index < HeadDim)
    values[(ulong(kv_head) * HeadDim + thread_index) * Window + slot] = source[KWidth + thread_index];
  normed_rotated_head(source, k_norm, rope_cos + ulong(row) * SPLASH_DRAFT_ROPE_PAIRS,
                      rope_sin + ulong(row) * SPLASH_DRAFT_ROPE_PAIRS,
                      keys + (ulong(kv_head) * Window + slot) * HeadDim, reductions, head, thread_index, lane,
                      simd_group);
}
