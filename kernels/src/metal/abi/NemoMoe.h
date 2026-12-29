// splash-rust: new file. Apache-2.0; see NOTICE.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct NemoMoeRouteParams {
  uint32_t top_k;
  float scale;
};

struct NemoMoeGroupParams {
  uint32_t routes;
  uint32_t tile_rows;
  uint32_t up_columns;
  uint32_t down_columns;
};

// The grids of the experts' passes: threadgroups of columns, then the tiles.
struct NemoMoeGrids {
  uint32_t up[3];
  uint32_t down[3];
};

struct NemoMoeExpertParams {
  uint32_t input_size;
  uint32_t output_size;
  uint32_t routes_per_row;
};
