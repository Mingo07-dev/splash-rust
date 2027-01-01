#!/usr/bin/env python3
"""The references of NemoChonk Nano, from iansltx's engine, the only one that runs it.

Run it with the engine's own Python, which has Mistral's tokenizer (mistral_common):

    $SPLASH_RUST_NEMO_ENGINE/.venv/bin/python3 -I scripts/oracle/dump_nemo.py PART

Two variables name the files: ``SPLASH_RUST_NEMO_ENGINE`` (the engine's folder, built) and
``SPLASH_RUST_NEMO_GGUF`` (the model, with its ``tekken.json`` beside it). The parts, into
gitignored ``testdata/oracle/nemo/``:

``tokens``  ids of the fixed texts and rendered chats (``tokenizer/expected.json``) and of the
            long text of ``fetch-long-text.sh`` (``long/ids.u32``). No model in memory.
``decode``  greedy streams of ``decode_prompts.json`` (``decode/streams.json``) and the best
            logits of their rows (``decode/teacher/``), in one pass. After ``build-nemo-logits.sh``,
            with no other model in memory; about 5 minutes.
``long``    the same for the rows before each END of ``--ends`` in the long text
            (``long/teacher/``), those tokens forced one by one.
``pictures`` the prompts of the conversations with pictures (``vision/prompts.json``), after
            ``dump_vision.py pixels --family nemochonk``. No model in memory: the engine takes
            no pictures, but Mistral's tokenizer writes their tokens.

The files have the fields that ``dump_teacher_logits.py`` writes for the other families.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dump_vision import conversations, file_url, named_pictures, picture_part
from family import ORACLE, ROOT, require_no_model

HERE = Path(__file__).resolve().parent
OUTPUT = ORACLE / "nemo"
TOOL = OUTPUT / "bin" / "nemo-logits"
HAYSTACK = ORACLE / "long" / "haystack.txt"
VISION = OUTPUT / "vision"
BOS = 1
IMG, IMG_BREAK, IMG_END = 10, 12, 13
# The answer to the first question of a conversation that goes on.
SAID = "5"
# The rows of a window are a multiple of this, as in the other families' files.
CYCLE_ROWS = 8


def _path(variable: str) -> Path:
    value = os.environ.get(variable)
    if not value or not Path(value).exists():
        raise SystemExit(f"error: set {variable} to a path that exists")
    return Path(value).resolve()


def _tekken():
    """The engine's own tokenizer and chat renderer."""
    sys.path.insert(0, str(_path("SPLASH_RUST_NEMO_ENGINE")))
    from server.tekken import Tekken

    return Tekken(_path("SPLASH_RUST_NEMO_GGUF").with_name("tekken.json"))


def _with_reasoning(message: dict) -> dict:
    """``message`` with its reasoning as Mistral's thinking chunk, which the engine drops."""
    if not message.get("reasoning_content"):
        return message
    chunks = [{"type": "thinking", "thinking": message["reasoning_content"]}]
    if message.get("content"):
        chunks.append({"type": "text", "text": message["content"]})
    rest = {key: value for key, value in message.items() if key != "reasoning_content"}
    return {**rest, "content": chunks}


def _render(tekken, case: dict) -> tuple[str, list[int]]:
    prompt = SimpleNamespace(
        messages=[_with_reasoning(message) for message in case["messages"]],
        tools=case.get("tools"),
        template_effort=case.get("reasoning_effort"),
        reasoning_effort="high",
        enable_thinking=case["enable_thinking"],
    )
    rendered = tekken.render(prompt, math.inf, (), case.get("add_generation_prompt", True), [])
    return rendered.text, rendered.tokens


def _write(path: Path, value: object, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=indent))
    print(f"-> {path.relative_to(ROOT)}")


def _repetitive_texts(count: int) -> list[str]:
    """Runs of few characters, where several merges of the same token compete.

    Mistral ranks a merge by the token it gives, the GGUF by its two parts."""
    alphabets = ("a", "ab", "aeo", "-=", "_", "/*", " \n", ".", "=> ", "ha", "01 ", "{}()", "\t ", "lo", "ñé", "的一")
    chance = random.Random(0)
    return [
        "".join(chance.choices(chance.choice(alphabets), k=chance.randint(2, 60)))
        for _ in range(count)
    ]


def tokens(_: argparse.Namespace) -> None:
    tekken = _tekken()
    prompts = json.loads((HERE / "tokenizer_prompts.json").read_text())
    for kind, cases in json.loads((HERE / "tokenizer_prompts_nemo.json").read_text()).items():
        prompts[kind] += cases
    texts = [
        {"text": text, "tokens": tekken.encode(text, add_special_tokens=False)}
        for text in prompts["texts"] + _repetitive_texts(5000)
    ]
    chats = []
    for case in prompts["chats"]:
        if case["messages"][-1]["role"] == "assistant":
            # Mistral's encoder wants an answer still to come.
            print(f"{case['name']}: left out, it ends with an answer")
            continue
        prompt, ids = _render(tekken, case)
        chats.append({**case, "prompt": prompt, "tokens": ids})
    _write(OUTPUT / "tokenizer" / "expected.json", {"texts": texts, "chats": chats}, indent=1)

    if not HAYSTACK.exists():
        raise SystemExit("error: no long text, run fetch-long-text.sh")
    ids = [BOS, *tekken.encode(HAYSTACK.read_text(), add_special_tokens=False)]
    path = OUTPUT / "long" / "ids.u32"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack(f"<{len(ids)}I", *ids))
    print(f"{len(texts)} texts, {len(chats)} chats, {len(ids)} ids of the long text")


def _run(jobs: list[dict], context: int, args: argparse.Namespace) -> list[dict]:
    """The tool's results for ``jobs``, in their order."""
    require_no_model()
    if not TOOL.exists():
        raise SystemExit("error: no tool, run build-nemo-logits.sh")
    metallib = _path("SPLASH_RUST_NEMO_ENGINE") / "build" / "splash.metallib"
    with tempfile.TemporaryDirectory(prefix="nemo-") as directory:
        folder = Path(directory)
        jobs_path = folder / "jobs.input"
        jobs_path.write_text(json.dumps({"context": context, "top": args.top, "jobs": jobs}))
        command = [TOOL, metallib, _path("SPLASH_RUST_NEMO_GGUF"), jobs_path, folder]
        subprocess.run([str(part) for part in command], check=True)
        return [json.loads((folder / f"{job['name']}.json").read_text()) for job in jobs]


def _teacher(folder: Path, kind: str, prompt: list[int], result: dict) -> None:
    """Writes the window of a result: the rows before each of its tokens, a multiple of
    ``CYCLE_ROWS`` and one."""
    rows = (len(result["tokens"]) - 1) // CYCLE_ROWS * CYCLE_ROWS
    if rows < CYCLE_ROWS:
        print(f"{result['name']}: only {len(result['tokens'])} tokens, no window")
        return
    records = result["rows_data"][: rows + 1]
    window = {
        "name": result["name"],
        "kind": kind,
        "prompt_len": len(prompt),
        "end": len(prompt) + rows,
        "rows": rows,
        "vocab": 262144,
        "tool": {key: result[key] for key in ("prefill_s", "decode_s", "decode_gpu_s", "chunk_rows")},
        "nll": sum(record["nll"] for record in records) / len(records),
        "top1_true": sum(record["rank"] == 0 for record in records) / len(records),
        "ids": prompt + result["tokens"][: rows + 1],
        "rows_data": records,
    }
    _write(folder / f"{result['name']}.json", window)


def decode(args: argparse.Namespace) -> None:
    tekken = _tekken()
    prompts = json.loads((HERE / "decode_prompts.json").read_text())
    cases = []
    for case in prompts["chats"]:
        text, ids = _render(tekken, case)
        cases.append({"name": case["name"], "kind": "chat", "prompt": text, "prompt_tokens": ids})
    for case in prompts["texts"]:
        ids = [BOS, *tekken.encode(case["text"], add_special_tokens=False)]
        cases.append({**case, "kind": "text", "prompt": case.pop("text"), "prompt_tokens": ids})
    jobs = [
        # Every row is a step of its own, so one job of each kind is enough to see it repeat.
        {"name": case["name"], "prompt": case["prompt_tokens"], "generate": args.max_tokens,
         "repeat": case["name"] in ("chat_story_en", "text_quicksort")}
        for case in cases
    ]
    results = _run(jobs, args.context, args)
    folder = OUTPUT / "decode"
    for case, result in zip(cases, results, strict=True):
        ended = result["tokens"][-1] == tekken.eos_token_id
        case |= {
            "text": tekken.decode(result["tokens"]),
            "tokens": result["tokens"],
            "completion_tokens": len(result["tokens"]),
            "finish_reason": "stop" if ended else "length",
            "repeats": result.get("repeats"),
        }
        _teacher(folder / "teacher", case["kind"], case["prompt_tokens"], result)
    _write(folder / "streams.json", {"max_tokens": args.max_tokens, "streams": cases}, indent=1)


def long(args: argparse.Namespace) -> None:
    raw = (OUTPUT / "long" / "ids.u32").read_bytes()
    ids = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    if len(ids) <= max(args.ends):
        raise SystemExit(f"error: the long text has {len(ids)} ids")
    jobs = [
        {"name": f"end_{end}", "prompt": ids[: end - args.rows], "forced": ids[end - args.rows : end + 1]}
        for end in args.ends
    ]
    for job, result in zip(jobs, _run(jobs, max(args.ends) + 512, args), strict=True):
        _teacher(OUTPUT / "long" / "teacher", "long", job["prompt"], result)


def _spans(ids: list[int], names: list[str]) -> list[dict]:
    """Where the tokens of the pictures ``names`` stand, without the one that ends each."""
    spans, start = [], None
    for place, token in enumerate(ids):
        if start is None and token == IMG:
            start = place
        elif start is not None and token == IMG_END:
            spans.append({"picture": names[len(spans)], "offset": start, "tokens": place - start})
            start = None
        elif start is not None and token not in (IMG, IMG_BREAK):
            raise SystemExit(f"error: {token} among the tokens of a picture")
    if len(spans) != len(names):
        raise SystemExit(f"error: {len(spans)} of the pictures {names} in the prompt")
    return spans


def pictures(_: argparse.Namespace) -> None:
    import numpy
    from mistral_common.tokens.tokenizers import image
    from PIL import ImageOps

    # Turned as its file says, which Mistral's tokenizer does since d5f71d06, after this version.
    read = image.image_from_chunk
    image.image_from_chunk = lambda chunk: ImageOps.exif_transpose(read(chunk))
    # The prompt alone is wanted, and the engine's Python has no OpenCV for the pixels.
    image.transform_image = lambda _, size: numpy.zeros((3, *size[::-1]), numpy.float32)
    tekken = _tekken()
    known = json.loads((VISION / "cases.json").read_text())["pictures"]
    urls = {case["name"]: file_url(VISION / case["file"]) for case in known}

    def with_urls(message: dict) -> dict:
        if not isinstance(message["content"], list):
            return message
        parts = [picture_part(urls[part["picture"]]) if "picture" in part else part
                 for part in message["content"]]
        return {**message, "content": parts}

    prompts = []

    def add(case: dict) -> None:
        messages = [with_urls(message) for message in case["messages"]]
        text, ids = _render(tekken, {**case, "messages": messages, "enable_thinking": False})
        spans = _spans(ids, named_pictures(case))
        prompts.append({**case, "prompt": text, "ids": ids, "spans": spans})

    for case in conversations(json.loads((VISION / "pictures.json").read_text())):
        later = case.pop("later", [])
        add(case)
        for turn, question in enumerate(later, start=2):
            more = [{"role": "assistant", "content": SAID}, {"role": "user", "content": question}]
            add({"name": f"{case['name']}_{turn}", "messages": [*case["messages"], *more]})
    _write(VISION / "prompts.json", prompts, indent=1)
    print(f"{len(prompts)} prompts")


PARTS = {"tokens": tokens, "decode": decode, "long": long, "pictures": pictures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--max-tokens", type=int, default=257)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--top", type=int, default=32)
    parser.add_argument("--ends", type=lambda text: [int(end) for end in text.split(",")],
                        default=[4096, 8192, 32768, 131072])
    args = parser.parse_args()
    if args.rows < CYCLE_ROWS or args.rows % CYCLE_ROWS or min(args.ends) <= args.rows:
        parser.error(f"--rows must be a multiple of {CYCLE_ROWS}, below every end")
    PARTS[args.part](args)


if __name__ == "__main__":
    main()
