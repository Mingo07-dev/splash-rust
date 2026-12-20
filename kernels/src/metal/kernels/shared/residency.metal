// splash-rust: copied unchanged from paperniuk/splash tag 1.8.2-m1
// (9fbac1ee), runtime/metal/kernels/shared/residency.metal. Apache-2.0; see NOTICE.
#include <metal_stdlib>

using namespace metal;

// Metal applies a residency set's endResidency at its next GPU operation.
// When the keep-alive lapses, the backend dispatches this kernel as
// that operation (metal/Residency.hpp): its pipeline is built with the
// library, so ending residency compiles nothing.
kernel void residency_kick(device uint *target [[buffer(0)]]) {
  target[0] = 0;
}
