# splash-rust

Runs three large language models on an Apple silicon Mac, on the GPU, from the
command line or behind an OpenAI-compatible API. Host code in Rust, kernels in Metal.

It is an **unofficial** port of [Splash](https://github.com/incoai/splash) by incoai and
of its [M1 fork](https://github.com/paperniuk/splash) by paperniuk, and is not affiliated
with either.

**Experimental.** It is written for and tested on one machine, a MacBook Pro M1 Max with
64 GB. Other Macs may work; nobody has tried. [Help is welcome](#help-wanted).

## What works

- Three model families: Qwen4-35B-A3B, Muse Glimmer 1.5 30B and NemoChonk Nano 95B-A7B.
- Speculative decoding with a DFlash2 draft: about 1.6 to 3.6 times faster, with the same
  greedy output.
- `splash serve`: chat and text completions, whole or streamed, tool calls, reasoning, and
  pictures.
- Long context: up to 524,288 tokens; past 131,072 see [Limits](#limits).
- A prompt that goes on from the one before it is not read again from the start.

Each family is checked against the engine it was ported from (Splash's M1 fork;
[iansltx's fork](https://github.com/iansltx/splash) for NemoChonk): logits, greedy output
and long prompts.

## Speed

On an M1 Max with 64 GB and 24 GPU cores. Tokens per second, greedy, mean of 20 short
prompts; "reference" is the engine each family is checked against, on the same prompts.

| Model | With draft | Without | Reference | Memory |
|---|---|---|---|---|
| Qwen4-35B-A3B (our Q8_0 mix) | 93 | 42 | 90 | 27 GB, 33 with pictures |
| Qwen4-35B-A3B (UD-Q4_K_XL) | 95 | 44 | 92 | 27 GB |
| Muse Glimmer 1.5 30B (INT4 as Q4_K) | 32 | 8.8 | 24.5 | 19 GB, 22 with pictures |
| Muse Glimmer 1.5 30B (NVFP4) | 26.5 | 9.1 | 24.5, with the INT4 draft | 18 GB |
| NemoChonk Nano 95B-A7B (LiberShift IQ3_XXS) | 52 | 32 | 31 (no draft) | 38 GiB at 128K tokens; 42 for the server with pictures |
| NemoChonk Nano 95B-A7B (GSQ-RCO IQ3_XXS) | 49 | 29 | does not read it | 36 GiB at 128K tokens |

Longer prompts are slower: with 8K tokens of prompt, 47, 28 and 35 tok/s. On 12 longer
prompts like real use (4K to 16K tokens: code, agents, documents, chat) Splash's M1 fork
1.9.1-m1.1 is still ahead with Qwen4, 92 tok/s against 89. Prompts of 8K tokens are read
at about 750 tok/s with Qwen4 and 118 with Muse Glimmer. Muse Glimmer slows down with
length: 69 tok/s over 256K tokens and 37 over those from 172K to 512K, so a prompt of 512K
takes an estimated three hours; with that context and its draft it takes 26 GB.

## Which model?

Muse Glimmer (NVFP4) and NemoChonk (GSQ-RCO IQ3_XXS) as published, each with its draft,
in our server, thinking, with the settings of its card, on the same M1 Max. One run each,
on 1 January 2027.

| | NemoChonk | Muse Glimmer |
|---|---|---|
| Coding problems | 24 of 24 | 24 of 24 |
| Maths | 26 of 26 | 26 of 26 |
| Tool calls | 20 of 20 | 19 of 20 |
| Instructions in Italian | 9 of 10 | 10 of 10 |
| Small projects worked on as an agent | 10 of 12 | 12 of 12 |
| Time per project solved | 5 min 17 s | 10 min 15 s |
| Memory of the server | 37 GiB | 21 GiB |

Their answers are equal within noise: the first four sets are too easy to tell them
apart, and 12 against 10 projects can be chance. NemoChonk was the faster one on every
project, mostly because it writes twice as fast. So: NemoChonk if it fits in memory, Muse Glimmer if
it does not. Qwen4 was not in this comparison; it writes the fastest.

## Requirements

- An Apple silicon Mac with macOS 26.4 or later, and memory for the model (table above).
- Xcode 26 or later with its Metal toolchain. If `xcrun metal --version` fails:
  `xcodebuild -downloadComponent MetalToolchain`. Tested with Xcode 27.3 only.
- [Rust](https://rustup.rs); `rust-toolchain.toml` picks the version.

## Build

```sh
git clone https://github.com/Mingo07-dev/splash-rust.git
cd splash-rust
cargo build --release
```

The first build compiles the kernels too, in a few minutes. The program is
`target/release/splash`; `splash --help` lists every option. `scripts/install.sh`
installs it as `~/.local/bin/splash-rust`.

## Models

splash-rust downloads nothing: get the files yourself, and mind each model's own licence.
A model is a GGUF file (of a split one, give the first part and keep the others beside
it) or Muse Glimmer's NVFP4 folder; a draft is a folder with its `config.json` and
`model.safetensors`. Not every quantisation loads; these are the files we run:

| Family | Model | Draft |
|---|---|---|
| Muse Glimmer | `Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf` of [nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF), an uncensored build | [meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) |
| Muse Glimmer | The folder of [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4); slower than the one above | [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), or the one above |
| NemoChonk | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` of [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF), as it is | [tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2) |
| NemoChonk | `NemoChonk-Nano-95B-A7B-Preview-LiberShift-IQ3_XXS.gguf` of [akumaburn/NemoChonk-Nano-95B-A7B-Preview-LiberShift-MACaQ-GGUF](https://huggingface.co/akumaburn/NemoChonk-Nano-95B-A7B-Preview-LiberShift-MACaQ-GGUF), an uncensored build, **converted** as below | [tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2) |
| Qwen4 | `Qwen4-35B-A3B-UD-Q4_K_XL` (two parts) of [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) |
| Qwen4 | Our own mix of Q8_0, Q5_K and Q4_K, not published | [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) |

**Muse Glimmer is the easiest to start with.** Meta's own
[Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
has a file of the same type and size, which we have not tried.

Of Qwen4's other published files none has been tried; the n-gram table must be in IQ4_NL.
Tell us which ones load.

NemoChonk's LiberShift file has a few tensors in types the kernels do not take. This makes
one that runs, next to the original (40 GB more on disk):

```sh
scripts/fetch-oracle-tools.sh   # a Python environment with gguf and numpy, from PyPI
.venv-oracle/bin/python -I scripts/convert-nemochonk.py <published>.gguf <converted>.gguf
```

## Use

Have one large model in memory at a time.

```sh
target/release/splash generate --model <GGUF> --draft <folder> --prompt "The sea is"
```

`generate` continues a text as it is. To chat, start the server and point any OpenAI
client at `http://127.0.0.1:8080/v1`:

```sh
target/release/splash serve --model-dir <GGUF> --draft-model <folder> \
  --served-model-name local --port 8080
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Hello!"}]}'
```

`--mmproj <GGUF>` adds pictures, sent as data URLs (PNG, JPEG, GIF, WebP); web addresses
are refused. Each family takes its own projector file:

| Family | Projector |
|---|---|
| Muse Glimmer | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, from the page of the model |
| NemoChonk | `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` of [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) |
| Qwen4 | `mmproj-BF16.gguf` of [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

The largest picture takes 16 s to the first token with Qwen4, 23 s with NemoChonk; a
photo of 640 by 480 less than 1 s with Qwen4. With Qwen4, 13 of 24 answers about test
pictures are those of Splash's M1 fork, whole or up to a near tie; the other 11 part from
them at a clearer choice. NemoChonk's were compared with no other engine, as none here shows it pictures.

## Limits

- One request at a time; the others wait.
- The server is meant for your own machine. It listens on loopback unless `--host` says
  otherwise, speaks plain HTTP, and slow clients can keep others out. `--api-key` asks
  clients for a key.
- Against the engine each family comes from, answer quality was measured in full for Qwen4
  only (coding, maths, tool calls: equal within noise), and on fewer answers for Muse
  Glimmer and NemoChonk.
- No other engine here reads NemoChonk's GSQ-RCO file or Muse Glimmer's NVFP4 draft: the
  first was checked layer by layer against a CPU reference, the second by its weights and
  by the same greedy output with and without it.
- Past 163,840 tokens Muse Glimmer (INT4 file) was checked only by its attention against
  a CPU reference and by a fact found in 256K and in 512K tokens: its engine's logits are
  not at hand for longer prompts.
- **Past 131,072 tokens NemoChonk does not pass our own check.** At 256K and 512K tokens its
  best next token was not its engine's in 17 of 514 places, where we allow 14. The engine
  differs from itself in 12 to 22 of them when it reads the same prompt in other pieces, and
  a fact hidden in 256K and in 512K tokens was found, so we offer it; we found no fault, but
  did not look into every one of those places.

## Help wanted

- **Other Macs.** Does it build, run and give sensible text on an M2, M3, M4 or M5, and
  how fast? The kernels are the ones chosen for M1 and M2.
- **Speed**, above all Muse Glimmer without a draft, NemoChonk, and long prompts.
- **Models**: which published files load, and new families.
- **Maintainers.** New models and upstream versions come out every few days, more than one
  person can follow. If you want to look after a part of this (a family, a generation of
  Macs, the server), open an issue and say so.

[CONTRIBUTING.md](CONTRIBUTING.md) says how to start.

## Licence

Apache-2.0: see [LICENSE](LICENSE), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The models have their own licences;
NemoChonk's limits commercial use.
