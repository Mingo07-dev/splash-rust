// splash-rust: copied unchanged from paperniuk/splash tag 1.8.2-m1
// (9fbac1ee), runtime/metal/abi/InklingLora.h. Apache-2.0; see NOTICE.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct InklingLoraParams {
  uint32_t input_width;
  uint32_t output_width;
  uint32_t output_stride;
  uint32_t output_column;
  uint32_t rank;
  float scale;
};
static_assert(sizeof(InklingLoraParams) == 24);
