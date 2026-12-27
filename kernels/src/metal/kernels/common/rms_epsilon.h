// splash-rust: new file, after kernels/common/rms_inverse.h of paperniuk/splash tag 1.9.1-m1.1 (353ce8f3).
// Apache-2.0; see NOTICE.
#pragma once

#include "metal/kernels/common/rms_inverse.h"

// The epsilons of Muse Glimmer's norms, each a type that a kernel's template takes: 1e-5, and 1e-8 for the norms
// that end a sublayer.
struct RmsEpsilonE5 {
  static constexpr constant float value = 1e-5f;
};
struct RmsEpsilonE8 {
  static constexpr constant float value = 1e-8f;
};

// rms_inverse.h's, with Epsilon in place of kRmsEpsilon.
template <class Epsilon, ushort Simdgroups = 8>
inline float rms_inverse_of_sums(float sum, uint width, threadgroup float *reductions,
                                 uint thread_index, uint lane, uint simd_group) {
#pragma clang fp reassociate(off)
  sum = simd_sum(sum);
  if (lane == 0)
    reductions[simd_group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    float total = 0.0f;
    for (uint i = 0; i < Simdgroups; ++i)
      total += reductions[i];
    reductions[0] = rsqrt(total / width + Epsilon::value);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return reductions[0];
}
