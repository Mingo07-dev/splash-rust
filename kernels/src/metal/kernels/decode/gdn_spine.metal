// splash-rust: new file, after kernels/common/gdn_decode.h of paperniuk/splash tag 1.8.2-m1 (9fbac1ee), whose
// `gdn_decode_batch_phase` and chain scan it adapts. Apache-2.0; see NOTICE.
//
// The GDN decode step of a block whose rows are a spine with leaves: each row follows the row before it or, beside
// it, that row's parent, so only the last row at a depth has rows after it. A chain is a spine without leaves. The
// upstream kernel reads a tree's rows from the state before the block through transformed queries, whose rounding is
// not a chain's; here the state goes down the spine and a leaf reads it one token ahead without leaving it there, so
// a row gets the bits it has in a chain of its path's tokens.
#include "metal/kernels/common/gdn_decode.h"

// SIMD groups of a threadgroup: twice upstream's, so that each has eight of the head's state rows and advances them
// together. On an M1 Max the layers of an 8-row step take 2.2 ms instead of 2.8.
constant uint kSpineSimdgroups = 16;

// gdn_decode_scan over a spine with leaves, its state rows in fours. The pending rows advance the state to the
// committed one, which goes to state_out. A block row's output reads the state after its token, which stays only when
// the row after it follows it. The operations and their order are gdn_fold_rows' and gdn_decode_scan's.
template <uint HeadDim, uint Rows, uint Simdgroups>
inline void gdn_spine_scan(device const float *state_in, device float *state_out,
                           threadgroup GdnDecodeShared<HeadDim, Rows> &shared, uint pending, uint rows,
                           uint value_head, uint lane, uint simd_group) {
#pragma clang fp reassociate(off) contract(off)
  constexpr uint Fours = HeadDim / Simdgroups / 4;
  static_assert(Fours * 4 * Simdgroups == HeadDim, "a SIMD group's state rows are whole fours");
  const auto cells = [&](uint four, uint r) {
    const uint value_dim = (4 * four + r) * Simdgroups + simd_group;
    return (ulong(value_head) * HeadDim + value_dim) * HeadDim + lane * 4;
  };
  const auto values = [&](threadgroup const bfloat *of, uint four, uint stride) {
    of += (4 * four * Simdgroups + simd_group) * stride;
    stride *= Simdgroups;
    return float4(of[0], of[stride], of[2 * stride], of[3 * stride]);
  };
  const auto columns = [&](threadgroup const bfloat *of, uint token) {
    return float4(*reinterpret_cast<threadgroup const bfloat4 *>(of + token * HeadDim + lane * 4));
  };

  // By column, then state row.
  float4x4 state[Fours];
  for (uint f = 0; f < Fours; ++f) {
    float4x4 loaded;
    for (uint r = 0; r < 4; ++r)
      loaded[r] = *reinterpret_cast<device const float4 *>(state_in + cells(f, r));
    state[f] = transpose(loaded);
  }

  for (uint token = 0; token < pending; ++token) {
    const float d = shared.pending.decay[token], b = float(shared.pending.beta[token]);
    const float4 key = columns(shared.pending.keys, token);
    float4 memory[Fours];
    for (uint f = 0; f < Fours; ++f) {
      memory[f] = 0.0f;
      for (uint i = 0; i < 4; ++i) {
        state[f][i] *= d;
        memory[f] = fma(state[f][i], float4(key[i]), memory[f]);
      }
      memory[f] = simd_sum(memory[f]);
    }
    for (uint f = 0; f < Fours; ++f) {
      const float4 delta = (values(shared.pending.values + token * HeadDim, f, 1) - memory[f]) * b;
      for (uint i = 0; i < 4; ++i)
        state[f][i] = fma(float4(key[i]), delta, state[f][i]);
    }
  }
  for (uint f = 0; f < Fours; ++f) {
    const float4x4 stored = transpose(state[f]);
    for (uint r = 0; r < 4; ++r)
      *reinterpret_cast<device float4 *>(state_out + cells(f, r)) = stored[r];
  }

  // The rows the next one follows, a bit each: read once, not in the rows' loop.
  uint followed = 0;
  for (uint token = 0; token + 1 < rows; ++token)
    followed |= shared.paths[token + 1] & 1u << token;
  for (uint token = 0; token < rows; ++token) {
    const bool stays = followed >> token & 1;
    const float d = shared.decay[token], b = float(shared.beta[token]);
    const float4 key = columns(shared.keys, token), query = columns(shared.queries, token);
    float4 memory[Fours], result[Fours];
    for (uint f = 0; f < Fours; ++f) {
      memory[f] = 0.0f;
      for (uint i = 0; i < 4; ++i)
        memory[f] = fma(state[f][i] * d, float4(key[i]), memory[f]);
      memory[f] = simd_sum(memory[f]);
    }
    for (uint f = 0; f < Fours; ++f) {
      const float4 delta = (values(shared.values + token, f, Rows) - memory[f]) * b;
      result[f] = 0.0f;
      for (uint i = 0; i < 4; ++i) {
        const float4 after = fma(float4(key[i]), delta, state[f][i] * d);
        result[f] = fma(after, float4(query[i]), result[f]);
        state[f][i] = select(state[f][i], after, bool4(stays));
      }
      result[f] = simd_sum(result[f]);
    }
    if (lane == 0) {
      for (uint f = 0; f < Fours; ++f)
        for (uint r = 0; r < 4; ++r)
          shared.rows[token * HeadDim + (4 * f + r) * Simdgroups + simd_group] = bfloat(result[f][r]);
    }
  }
}

// gdn_decode_batch_phase with the scan above. Grid {value heads, lanes}, Simdgroups SIMD groups a threadgroup.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth, uint Rows, class Table,
          uint Simdgroups>
inline void gdn_spine_phase(device const bfloat *packed, device const bfloat *conv_weights,
                            device const uchar *current, device uchar *next, device uchar *tape,
                            device const float *a_scale, device const bfloat *dt_bias,
                            device const float *norm_weight, device bfloat *hidden, device const SplashTreeRow *tree,
                            SplashLaneRows block, constant GDNDecodeBatchParams &params, uint2 group, uint lane,
                            uint simd_group, threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
                            device typename Table::Elem *table, device float *sums) {
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  const uint value_head = group.x, batch = group.y, rows = block.rows;
  packed += ulong(block.first) * PackedWidth;
  hidden += ulong(block.first) * ValueWidth;
  const ulong convolution = ulong(params.layer) * params.conv_layer_bytes;
  const ulong recurrent = params.convolution_state_bytes + ulong(params.layer) * params.recurrent_layer_bytes;

  const uint pending_path = params.pending_path[batch], pending = popcount(pending_path);
  const GdnTape pending_tape =
      gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(tape, params.pending_tape[batch]);
  const GdnTape step_tape = gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(tape, params.step_tape[batch]);
  const GdnConvHistory history =
      gdn_conv_history(reinterpret_cast<device const bfloat *>(current + convolution), pending_tape.inputs, ConvDim,
                       ConvDim, pending, pending_path);
  gdn_decode_prologue<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Simdgroups>(
      packed, conv_weights, history, pending_path, reinterpret_cast<device bfloat *>(next + convolution),
      pending_tape, step_tape, tree + block.first, rows, a_scale, dt_bias, shared, value_head, lane, simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gdn_spine_scan<HeadDim, Rows, Simdgroups>(reinterpret_cast<device const float *>(current + recurrent),
                                            reinterpret_cast<device float *>(next + recurrent), shared, pending,
                                            rows, value_head, lane, simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool tiled = (params.flags & GDN_TILED_HEADS) != 0, sigmoid_gate = (params.flags & GDN_SIGMOID_GATE) != 0;
  for (uint token = simd_group; token < rows; token += Simdgroups) {
    gdn_decode_gate<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows>(
        shared, packed, norm_weight, hidden, tiled, sigmoid_gate, value_head, lane, token);
    if (table) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint head = gdn_output_head<KeyHeads, ValueHeads>(value_head, tiled);
      const uint row = block.first + token, tile = row / gguf_sg::kRows;
      for (uint g = 0; g < HeadDim / 64; ++g) {
        const uint column = head * HeadDim + g * 64 + 2 * lane;
        const uint local = token * HeadDim + g * 64 + 2 * lane;
        Table::write(table + ulong(tile) * ValueWidth * gguf_sg::kRows,
                     sums + ulong(tile) * Table::sums_per_tile(ValueWidth), ValueWidth, column / 64,
                     row % gguf_sg::kRows, lane, shared.rows[local], shared.rows[local + 1]);
      }
    }
  }
}

// Bindings and grid of upstream's verify_gdn_fused kernels of the same shape: 32 value heads, fp32 states and norms;
// with a table, Apple7/8's.
#define GDN_SPINE_BODY(Rows, table, sums) \
  threadgroup GdnDecodeShared<128, Rows> shared; \
  const uint batch = group.y; \
  gdn_spine_phase<16, 32, 128, 8192, 12544, Rows, gguf_sg::Table16F, kSpineSimdgroups>( \
      packed, conv_weights, \
      SPLASH_LANE_BINDING(batch, current0, current1, current2, current3, current4, current5, current6, current7), \
      SPLASH_LANE_BINDING(batch, next0, next1, next2, next3, next4, next5, next6, next7), tape, a_scale, dt_bias, \
      gdn_norm_weight, gdn_hidden, tree, lane_rows[batch], params, group, lane, simd_group, shared, table, sums);
#define GDN_SPINE_KERNELS(Suffix, Rows) \
  kernel void verify_gdn_spine_vh32_f32##Suffix( \
      GDN_DECODE_BUFFERS(float), constant GDNDecodeBatchParams &params [[buffer(25)]], GDN_DECODE_THREADS) { \
    GDN_SPINE_BODY(Rows, nullptr, nullptr) \
  } \
  kernel void verify_gdn_spine_table16f_vh32_f32##Suffix( \
      GDN_DECODE_BUFFERS(float), device float *table [[buffer(25)]], device float *sums [[buffer(26)]], \
      constant GDNDecodeBatchParams &params [[buffer(27)]], GDN_DECODE_THREADS) { \
    GDN_SPINE_BODY(Rows, table, sums) \
  }
GDN_SPINE_KERNELS(, SPLASH_GDN_NARROW_ROWS)
GDN_SPINE_KERNELS(_r16, SPLASH_TARGET_VERIFY_ROWS)
#undef GDN_SPINE_KERNELS
#undef GDN_SPINE_BODY
