# Metal kernels

- `src/metal/` holds paperniuk/splash 1.8.2-m1's production kernels
  (`kernels/{prefill,decode,shared}`), their shared templates (`kernels/common`)
  and the host/shader contract (`abi/`), in upstream's relative layout. Each file
  carries a change notice. They are copied unchanged by
  `scripts/import-kernels.sh` (needs `reference/` from `scripts/fetch-reference.sh`);
  rerun it only when deliberately syncing to a new pin.
- Muse Glimmer's vision tower has upstream's kernels too, those of 1.9.1-m1.1: the
  script copies `abi/Vision.h` and `shared/{muse_glimmer_vision,vision_mma}.metal`
  from there (Qwen4's uses `shared/vision.metal`, 1.8.2-m1's), and
  `shared/gguf_linear.metal` is 1.8.2-m1's with the dense kernels of Q4_1 added. The
  text models use nothing that differs in them.
- The MMA tile of prompts and experts (`common/gguf_mma_tile.h`) is 1.9.1-m1.1's too:
  the same sums with fewer registers, so more threadgroups at once.
  `shared/gguf_linear_mma.metal` is that pin's, on the parameters of the ABI here.
- NemoChonk's vision tower has its own kernels in `shared/nemo_vision.metal` (new
  file) and an attention of 128 values a head in `shared/vision_mma.metal`.
- `shared/gguf_dense_mma.metal` (new file) runs the quantized dense layers of the
  vision tower on the MMA tile of prompts, faster on an M1 Max than upstream's.
- `crates/splash-metal/build.rs` compiles every `.metal` file of the three phase
  directories with splash-m1's production flags (`-std=metal4.0 -O3 -Wall -Wextra
  -Werror -mmacosx-version-min=26.4`, include root `src/`) and links
  `splash.metallib` into the crate's `OUT_DIR` (gitignored), exported to the crate
  as `SPLASH_METALLIB`. A clean build takes about 1.5 min.
- Not built: upstream's `host_step.metal` (Metal internals pragma, only used by
  ANE host steps, out of scope).
- Kernels are rewritten only where a measurement justifies it; a rewritten file
  says so in its notice. Our own files (notice "new file") sit beside upstream's.
  `import-kernels.sh` leaves both as they are.
- Muse Glimmer's kernels (`shared/{stream_norm,row_convert,glimmer_attention}.metal`,
  `common/rms_epsilon.h`) and those of its draft that M6's lacks
  (`shared/draft_e5.metal`) are such files, written after those of 1.9.1-m1.1 on the
  1.8.2-m1 headers here: the newer headers would change M6's.
- NemoChonk's kernels come from iansltx/splash (bb82b06f), a fork of upstream, or are
  written after its: `abi/NemoChonk.h` as it is; `shared/{gdp,dsa_attention,wide_residual}.metal`
  with the changes their notices name; `shared/nemo_moe.metal`, `abi/NemoMoe.h` and
  `common/rms_inverse_at.h` new.
- Requires the Xcode Metal toolchain (`xcrun -sdk macosx metal --version`).
