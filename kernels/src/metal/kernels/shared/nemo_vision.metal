// splash-rust: new file, after kernels/shared/muse_glimmer_vision.metal of paperniuk/splash tag 1.9.1-m1.1 (353ce8f3).
// Apache-2.0; see NOTICE.
//
// What NemoChonk's vision tower (Pixtral's ViT) does apart from its projections, norms and attention, which are the
// other towers' and the fp32 stream's: patches, the rotation of queries and keys, the gated MLP's product, the
// merger's rows and those of the breaks. The patches are row by row over the whole picture. 256 threads a
// threadgroup, one row each.
#include "metal/abi/Vision.h"
#include <metal_stdlib>

using namespace metal;

constant uint kNemoThreads = 256;
constant uint kNemoHidden = 2048;
constant uint kNemoHead = 128;
constant uint kNemoMlp = 6144;
constant uint kNemoOutput = 3072;
constant uint kNemoPatch = 14;
constant uint kNemoMerge = 2;
// A patch's values [channel, patch-row, patch-col], padded with zeros to what the projections take.
constant uint kNemoPatchValues = 3 * kNemoPatch * kNemoPatch;
constant uint kNemoPatchColumns = 640;
// What the projector's file states of its pixels, from 0 to 1.
constant float3 kNemoMean = float3(0.48145467f, 0.45782751f, 0.40821072f);
constant float3 kNemoDeviation = float3(0.26862955f, 0.26130259f, 0.27577710f);

// fp32 RGB pixels (H, W, 3) from 0 to 255 into bf16 patch rows.
kernel void nemo_vision_patchify(
    device const float *pixels [[buffer(0)]], device bfloat *patches [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]], uint patch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint top = patch / params.grid_width * kNemoPatch, left = patch % params.grid_width * kNemoPatch;
  const uint width = params.grid_width * kNemoPatch;
  device bfloat *row = patches + ulong(patch) * kNemoPatchColumns;
  for (uint value = tid; value < kNemoPatchColumns; value += kNemoThreads) {
    if (value >= kNemoPatchValues) {
      row[value] = bfloat(0.0f);
      continue;
    }
    const uint channel = value / (kNemoPatch * kNemoPatch), within = value % (kNemoPatch * kNemoPatch);
    const uint y = top + within / kNemoPatch, x = left + within % kNemoPatch;
    const float pixel = pixels[(ulong(y) * width + x) * 3 + channel] / 255.0f;
    row[value] = bfloat((pixel - kNemoMean[channel]) / kNemoDeviation[channel]);
  }
}

// A patch's queries and keys as zeros, to which their projection adds.
kernel void nemo_vision_clear(
    device float *query_key [[buffer(0)]], uint patch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  device float *row = query_key + ulong(patch) * 2 * kNemoHidden;
  for (uint i = tid; i < 2 * kNemoHidden; i += kNemoThreads)
    row[i] = 0.0f;
}

// Turns a patch's queries and keys in place, its row of 4096 the queries' heads and then the keys': each adjacent
// pair (x, y) to (x cos - y sin, y cos + x sin). `turns` has the cosines and sines of a head's pairs for each
// place along a side: the first half of them for a row of the picture, the others for a column.
kernel void nemo_vision_rope(
    device float *query_key [[buffer(0)]], device const float2 *turns [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]], uint patch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint Pairs = kNemoHead / 2;
  const uint2 place(patch / params.grid_width, patch % params.grid_width);
  device float *row = query_key + ulong(patch) * 2 * kNemoHidden;
  for (uint pair = tid; pair < kNemoHidden; pair += kNemoThreads) {
    const uint of_head = pair % Pairs;
    const float2 turn = turns[place[of_head / (Pairs / 2)] * Pairs + of_head];
    const float x = row[2 * pair], y = row[2 * pair + 1];
    row[2 * pair] = x * turn.x - y * turn.y;
    row[2 * pair + 1] = y * turn.x + x * turn.y;
  }
}

// A row's two halves, the gate's values and the others, into the product of the first ones' SiLU by the second.
kernel void nemo_vision_gate(
    device const bfloat *halves [[buffer(0)]], device bfloat *product [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  device const bfloat *gate = halves + ulong(row) * 2 * kNemoMlp;
  device bfloat *out = product + ulong(row) * kNemoMlp;
  for (uint column = tid; column < kNemoMlp; column += kNemoThreads) {
    const float x = float(gate[column]);
    out[column] = bfloat(x / (1.0f + precise::exp(-x)) * float(gate[kNemoMlp + column]));
  }
}

// The merger's input: of each square of patches one row, value c * 4 + s the channel c of its patch s, row by row.
kernel void nemo_vision_merge(
    device const bfloat *patches [[buffer(0)]], device bfloat *merged [[buffer(1)]],
    constant VisionGridParams &params [[buffer(2)]], uint square [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint Patches = kNemoMerge * kNemoMerge;
  const uint wide = params.grid_width / kNemoMerge;
  const uint top = square / wide * kNemoMerge, left = square % wide * kNemoMerge;
  device bfloat *out = merged + ulong(square) * Patches * kNemoHidden;
  for (uint s = 0; s < Patches; ++s) {
    const uint patch = (top + s / kNemoMerge) * params.grid_width + left + s % kNemoMerge;
    device const bfloat *row = patches + ulong(patch) * kNemoHidden;
    for (uint channel = tid; channel < kNemoHidden; channel += kNemoThreads)
      out[channel * Patches + s] = row[channel];
  }
}

// The rows of the picture's squares with the learned `line_break` after each row of squares but the last.
kernel void nemo_vision_breaks(
    device const bfloat *squares [[buffer(0)]], device const bfloat *line_break [[buffer(1)]],
    device bfloat *output [[buffer(2)]], constant VisionGridParams &params [[buffer(3)]],
    uint at [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint wide = params.grid_width / kNemoMerge;
  const uint line = at / (wide + 1), column = at % (wide + 1);
  device const bfloat *row = column == wide ? line_break : squares + ulong(line * wide + column) * kNemoOutput;
  device bfloat *out = output + ulong(at) * kNemoOutput;
  for (uint i = tid; i < kNemoOutput; i += kNemoThreads)
    out[i] = row[i];
}
