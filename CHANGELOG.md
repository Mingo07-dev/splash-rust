# Changelog

## Unreleased

- `splash serve --mmproj` takes pictures with Qwen4-35B-A3B and NemoChonk Nano too.
- Up to 524,288 tokens of context with Muse Glimmer too (131,072 before). Its logits are
  those of Splash's M1 fork to 163,840 tokens, past which there is nothing to compare them
  with; past that, a fact was found in 256K and in 512K tokens.
- Up to 524,288 tokens with NemoChonk Nano too (131,072 before). Past 131,072 it misses our
  check against its engine, 17 other best tokens in 514 where 14 may be; a fact was found in
  256K and in 512K tokens.
- `scripts/package.sh` makes a zip of the program with its kernels, which needs neither Rust
  nor Xcode to run; `scripts/install.sh` installs it for the user.
- Split GGUF files are read: give the first part.
- Published files that now run as they are: unsloth's Qwen4-35B-A3B UD-Q4_K_XL (two
  parts), ISTA-DASLab's NemoChonk Nano GSQ-RCO IQ3_XXS, whose tensors are of many types,
  and Meta's Muse Glimmer NVFP4 (a safetensors folder) with its NVFP4 draft.

Known limits: on an M1, Muse Glimmer's NVFP4 is slower than its INT4 file (26.5 tok/s
against 32 with a draft), and NemoChonk's GSQ-RCO a little slower than the LiberShift file
(49 against 52). With Qwen4 a nearly black 16-bit grey picture reaches the model almost
white, as in Splash's M1 fork.

## 0.1.0

First version, experimental: tested on one machine, a MacBook Pro M1 Max with 64 GB. The
command line and the crates' interfaces may change at any time.

- `splash generate` and `splash serve` for Qwen4-35B-A3B, Muse Glimmer 1.5 30B and
  NemoChonk Nano 95B-A7B GGUF files.
- Speculative decoding with DFlash2 drafts: about 93, 32 and 52 tok/s on short prompts,
  against 42, 8.8 and 32 without.
- Up to 524,288 tokens of context with Qwen4, 131,072 with the others.
- OpenAI-compatible server: chat and text completions, streaming, tool calls, reasoning,
  and pictures with Muse Glimmer.
- `scripts/convert-nemochonk.py` makes the NemoChonk file that runs from a published one.

Known limits: one request at a time; not every quantisation loads, nor any split GGUF; no
published Qwen4 file has been tried; NemoChonk's answer quality has been
measured on a small sample only.
