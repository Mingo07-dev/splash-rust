# Changelog

## Unreleased

- `splash serve --mmproj` takes pictures with Qwen4-35B-A3B and NemoChonk Nano too.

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
