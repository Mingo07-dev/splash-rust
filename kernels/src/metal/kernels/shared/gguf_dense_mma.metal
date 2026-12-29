// splash-rust: new file; the bindings and epilogues of the dense kernels of
// gguf_linear.metal over the prefill tile of gguf_mma_tile.h, both of
// paperniuk/splash (Apache-2.0; see NOTICE).
// Projections with a bias of a vision tower's quantized weights on simdgroup MMAs, for Apple7/8 (M1/M2): tiles of 64
// rows, of which only the rows of the picture are stored.
#pragma clang fp reassociate(off)
#include "metal/abi/DenseLinear.h"
#include "metal/kernels/common/dense_epilogue.h"
#include "metal/kernels/common/gguf_mma_tile.h"

using namespace gguf_mma;

#define GGUF_DENSE_MMA(F, f, ep, Epilogue, Output)                                                                 \
  kernel void gguf_dense_mma_##f##ep(                                                                              \
      device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],          \
      device uchar *meta [[buffer(3)]], device Output *output [[buffer(4)]],                                       \
      device const bfloat *bias [[buffer(5)]], constant DenseQuantizedParams &p [[buffer(6)]],                     \
      uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                  \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                        \
    threadgroup half2 tl[1];                                                                                       \
    threadgroup half stage[2 * kPrefillStage];                                                                     \
    const uint first = p.first_row + group.x * kPrefillRows, rows = p.rows > first ? p.rows - first : 0;           \
    device Output *out = output + ulong(first) * p.output_size;                                                    \
    const uint origin = group.y * GGUF_TILE_COLUMNS;                                                               \
    prefill_tile<F>(input + ulong(first) * p.input_size, w0, w1, meta, p.input_size, origin, rows, stage, tl,      \
                    simd_lane, simd_group, [&](uint row, uint column, float v) {                                   \
                      const uint at = origin + column;                                                             \
                      dense_epilogue_store<Epilogue>(v, bias, bias, out + ulong(row) * p.output_size + at, at);    \
                    });                                                                                            \
  }
#define GGUF_DENSE_MMA_FORMAT(F, f)                                                                                \
  GGUF_DENSE_MMA(F, f, , DenseNone, bfloat)                                                                        \
  GGUF_DENSE_MMA(F, f, _gelu_erf, DenseGeluErf, bfloat)                                                            \
  GGUF_DENSE_MMA(F, f, _residual, DenseResidual, float)
GGUF_DENSE_MMA_FORMAT(FmtQ80, q80)
GGUF_DENSE_MMA_FORMAT(FmtQ41, q41)
#undef GGUF_DENSE_MMA_FORMAT
#undef GGUF_DENSE_MMA
