// splash-rust: changed from iansltx/splash (bb82b06f),
// runtime/metal/kernels/common/rms_inverse.h. Apache-2.0; see NOTICE.
// Changes: only its rms_inverse_of_sums, whose epsilon is given at run time, as
// an overload beside the one of rms_inverse.h.
#pragma once

#include "metal/kernels/common/rms_inverse.h"

// rms_inverse_of_sums with the epsilon of a layer's parameters.
template <ushort Simdgroups = 8>
inline float rms_inverse_of_sums(float sum, uint width, threadgroup float *reductions,
                                 uint thread_index, uint lane, uint simd_group,
                                 float epsilon) {
#pragma clang fp reassociate(off)
  sum = simd_sum(sum);
  if (lane == 0)
    reductions[simd_group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    float total = 0.0f;
    for (uint i = 0; i < Simdgroups; ++i)
      total += reductions[i];
    reductions[0] = rsqrt(total / width + epsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return reductions[0];
}
