// splash-rust: new file, after kernels/common/gguf_column_tile.h and gguf_mma_tile.h of paperniuk/splash tag 1.8.2-m1
// (9fbac1ee). Apache-2.0; see NOTICE.
#pragma once
#include "metal/kernels/common/gguf_staged.h"

#include <metal_stdlib>
using namespace metal;

// The chain tile: a column tile (gguf_column_tile.h: a lane sums one output column over a few rows, in registers)
// that adds a row's K products in the order of the simdgroup MMA tile (gguf_mma_tile.h). On Apple7/8 an 8x8 MMA is
// eight multiply-adds in ascending order, each rounded once, so a row gets the MMA tile's bits, and a pass may take
// either tile by its rows without a row's bits telling which. Includers set `#pragma clang fp reassociate(off)` first.
//
// A step of the MMA order is a group of 32 inputs in four parts: part j takes element j of the group's eight vectors
// of four, those of its low 16 inputs and of its high 16 in turn.

// The sums of rows [0, rows) of up to Rows, whose K inputs lie at row_at(r), over output column `column` and the inputs
// of groups [first, end), all by default. A part begins with a meta unit.
template <class F, ushort Rows, class RowAt>
inline void chain_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                       device uchar *meta, uint column, threadgroup half2 *tl, thread float (&sums)[Rows],
                       uint first = 0, uint end = ~0u) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  end = min(end, groups);
  typename F::Payload w =
      F::load(tw0 + ulong(first) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(first) * QUANT_TILE_ROWS * F::P1);
  typename F::Meta m = F::loadMeta(tmeta + ulong(first / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  for (uint g = first; g < end; ++g) {
    half4 low[4], high[4];
    dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), tl,
                        [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                          low[c] = lo;
                          high[c] = hi;
                        });
    // The next group's weights load while this one's products add up.
    if (g + 1 < end) {
      w = F::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const uint4 *x = reinterpret_cast<device const uint4 *>(row_at(r) + g * 32);
      float4 xl[4], xh[4];
#pragma unroll
      for (ushort i = 0; i < 2; ++i) {
        const uint4 l = x[i], h = x[2 + i];
        xl[2 * i] = float4(as_type<bfloat4>(l.xy));
        xl[2 * i + 1] = float4(as_type<bfloat4>(l.zw));
        xh[2 * i] = float4(as_type<bfloat4>(h.xy));
        xh[2 * i + 1] = float4(as_type<bfloat4>(h.zw));
      }
      // A half weight times a bf16 input is exact in fp32: fused or not, a step rounds once.
      float sum = sums[r];
#pragma unroll
      for (ushort j = 0; j < 4; ++j)
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          sum = sum + float(low[c][j]) * xl[c][j];
          sum = sum + float(high[c][j]) * xh[c][j];
        }
      sums[r] = sum;
    }
  }
}
