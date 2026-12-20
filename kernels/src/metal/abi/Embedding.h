// splash-rust: copied unchanged from paperniuk/splash tag 1.8.2-m1
// (9fbac1ee), runtime/metal/abi/Embedding.h. Apache-2.0; see NOTICE.
#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct DraftMaskRowsParams {
  uint32_t width;
};

static_assert(sizeof(DraftMaskRowsParams) == 4,
              "Draft mask row parameters are 4 bytes on both sides");
