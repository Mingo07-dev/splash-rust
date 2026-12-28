// splash-rust: new file, after kernels/shared/row_copy.metal of paperniuk/splash tag 1.9.1-m1.1 (353ce8f3).
// Apache-2.0; see NOTICE.
#include "metal/abi/KernelABI.h"

// copy_rows_bf16 from the rows of an fp32 residual stream, each value rounded once.
kernel void copy_rows_f32_bf16(device const float *source [[buffer(0)]],
                               device bfloat *destination [[buffer(1)]],
                               constant RowCopyParams &p [[buffer(2)]],
                               uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride + p.destination_column + column] =
      bfloat(source[ulong(p.source_row + row) * p.source_stride + p.source_column + column]);
}

// Into the rows of an fp32 residual stream, each value as it is.
kernel void copy_rows_bf16_f32(device const bfloat *source [[buffer(0)]],
                               device float *destination [[buffer(1)]],
                               constant RowCopyParams &p [[buffer(2)]],
                               uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride + p.destination_column + column] =
      float(source[ulong(p.source_row + row) * p.source_stride + p.source_column + column]);
}
