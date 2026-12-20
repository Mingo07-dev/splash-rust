# Third-party notices

Reused third-party parts (for example llama.cpp quantization tables or
kernels, MIT licence) are listed here, with their full licence text, when they
are first copied into this repository.

## llama.cpp (https://github.com/ggml-org/llama.cpp)

The IQ4_NL values (`KVALUES_IQ4NL`, ggml's `kvalues_iq4nl` in
`ggml/src/ggml-common.h`) and the block layouts decoded in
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
