# Third-party notices

Reused third-party parts (for example llama.cpp quantization tables or
kernels, MIT licence) are listed here, with their full licence text, when they
are first copied into this repository.

## llama.cpp (https://github.com/ggml-org/llama.cpp)

The IQ4_NL values (`KVALUES_IQ4NL`, ggml's `kvalues_iq4nl` in
`ggml/src/ggml-common.h`), the grids of the IQ2 and IQ3 types in
`crates/splash-gguf/src/grids.rs` (its `iq2xxs_grid`, `iq2xs_grid`,
`iq2s_grid`, `iq3xxs_grid` and `iq3s_grid`) and the block layouts decoded in
`crates/splash-gguf/src/dequant.rs` follow ggml's `dequantize_row_*`
(`ggml/src/ggml-quants.c`).

The Metal kernels in `kernels/src/metal/`, copied from paperniuk/splash
1.8.2-m1, carry the same material: the IQ4_NL and MXFP4 values and the IQ1,
IQ2 and IQ3 grids in `kernels/src/metal/abi/QuantTables.h` are ggml's
`kvalues_iq4nl`, `kvalues_mxfp4`, `iq1s_grid_gpu`, `iq2xxs_grid`,
`iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid` and `iq3s_grid`
(`ggml/src/ggml-common.h`), and the GGUF decoding in
`kernels/src/metal/kernels/common/quant_formats.h` and the GGUF kernels built
on it follow ggml's Metal `dequantize.h` and `mul_mm.metal`.

NemoChonk's resize of a picture (`crates/splash-image/src/cubic.rs`) follows
`resize_bicubic_opencv` of `tools/mtmd/mtmd-image.cpp` at `e805ea6e`, and its
vision tower (`crates/splash-model/src/vision/nemochonk/`) the graph of
`tools/mtmd/models/pixtral.cpp` there.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## oMLX (https://github.com/jundot/omlx)

The fragment schedule of the int8-activation prefill in
`kernels/src/metal/kernels/prefill/gguf_prefill_int8.metal` (copied from
paperniuk/splash) is adapted from oMLX's oQ A8 NAX kernel,
`omlx/custom_kernels/qwen35_prefill/csrc/qwen35_oq_a8_nax.metal`.

Copyright 2025 oMLX contributors. Licensed under the Apache License, Version
2.0, the licence of this project (`LICENSE`).

## Looped Qwen (https://github.com/jasontitus/loopedqwen-next)

The loop adapter's entry and mixers in
`kernels/src/metal/kernels/shared/loop_adapter.metal` (copied from
paperniuk/splash) follow the open-channel recurrence of
`looped_qwen_next/loop_math.py` (`FourStreamWorkspaceEntry`,
`GroupedCrossPassMixer`).

```text
MIT License

Copyright (c) 2026 Jason Titus

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## FITQ 1.0 format specification (https://github.com/Morrowmake/fitq)

Copyright 2026 Morrowmake. Creative Commons Attribution 4.0 International
(CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

The phase constants and code parameters in
`kernels/src/metal/kernels/common/trellis.h` (copied from paperniuk/splash)
come from sections 6.1-6.3 of the specification
(https://github.com/Morrowmake/fitq/blob/794c838a678cc720d5cd69ebc80cf7ae52c1b2d7/FORMAT.md),
adapted to Metal for Splash.

## libjpeg and libjpeg-turbo (https://ijg.org, https://github.com/libjpeg-turbo/libjpeg-turbo)

The JPEG decoder in `crates/splash-image/src/jpeg/` follows algorithms of the
Independent JPEG Group's software as libjpeg-turbo runs it on arm64, rewritten
in Rust: the entropy decoding (`jdhuff.c`, `jdphuff.c`), the integer inverse
DCT with the 16-bit arithmetic of its NEON version (`jidctint.c`,
`simd/arm/jidctint-neon.c`), the upsampling (`jdsample.c`) and the colour
conversion (`jdcolor.c`). This software is based in part on the work of the
Independent JPEG Group.

```text
This software is copyright (C) 1991-2020, Thomas G. Lane, Guido Vollbeding.
All Rights Reserved except as specified below.

Permission is hereby granted to use, copy, modify, and distribute this
software (or portions thereof) for any purpose, without fee, subject to these
conditions:
(1) If any part of the source code for this software is distributed, then this
README file must be included, with this copyright and no-warranty notice
unaltered; and any additions, deletions, or changes to the original files
must be clearly indicated in accompanying documentation.
(2) If only executable code is distributed, then the accompanying
documentation must state that "this software is based in part on the work of
the Independent JPEG Group".
(3) Permission for use of this software is granted only if the user accepts
full responsibility for any undesirable consequences; the authors accept
NO LIABILITY for damages of any kind.

These conditions apply to any software derived from or based on the IJG code,
not just to the unmodified library.  If you use our work, you ought to
acknowledge us.

Permission is NOT granted for the use of any IJG author's name or company name
in advertising or publicity relating to this software or products derived from
it.  This software may be referred to only as "the Independent JPEG Group's
software".

We specifically permit and encourage the use of this software as the basis of
commercial products, provided that all warranty or liability claims are
assumed by the product vendor.
```

The NEON arithmetic of libjpeg-turbo is under the zlib licence:

```text
Copyright (C) 2020, Arm Limited.
Copyright (C) 2020, 2024-2025, D. R. Commander.

This software is provided 'as-is', without any express or implied
warranty.  In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not
   claim that you wrote the original software. If you use this software
   in a product, an acknowledgment in the product documentation would be
   appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be
   misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
```
