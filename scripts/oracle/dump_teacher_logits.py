#!/usr/bin/env python3
"""Run teacher-logits on the streams of ``streams.json``, keeping each row's top logits.

Run ``dump_decode.py`` first, and build the tool with
``scripts/oracle/build-teacher-logits.sh``. LLMBar's model must be down (stop it in LLM
Control, or wait for its idle stop): splash-m1 and the tool do not fit in 64 GB together.
Each stream is one cold window that prefills the prompt and teacher-forces up to ``--rows``
generated ids in 8-row cycles. The raw logits (about 255 MB per stream) are read from a
temporary directory and deleted. Outputs are gitignored: they derive from the model.

With ``--long`` it instead reads ``testdata/oracle/long/ids.u32`` (``dump_long.py``) and
runs one cold window per END in ``--ends``: ids[0 : END+1], the last ``--rows`` rows
(a multiple of 16) teacher-forced, into ``testdata/oracle/long/teacher/end_<END>.json``.

With ``--draft`` it reads the same ids and keeps what the draft of splash-m1's model root
sees and says after ids[0 : START], for each START in ``--starts`` (at most 2048): the
target's rows it takes in, ``testdata/oracle/draft/start_<START>.captures.bf16``, and the
lattice it proposes from the anchor ids[START], ``start_<START>.json``.

With ``--family glimmer`` all of it is about Muse Glimmer: the tool of the 1.9.1-m1.1 pin, the
model root its server made (``family.py``: run ``dump_decode.py --family glimmer`` first) and
the folders under ``testdata/oracle/glimmer/``. Without ``--ends``, its windows end at 131072.

Usage: .venv-oracle/bin/python -I scripts/oracle/dump_teacher_logits.py [--family m6|glimmer] [--only NAME]
       [--rows 256] [--top 32]
       .venv-oracle/bin/python -I scripts/oracle/dump_teacher_logits.py --long
       [--ends 4096,8192,32768,131072,262144,524288] [--rows 256] [--top 32]
       .venv-oracle/bin/python -I scripts/oracle/dump_teacher_logits.py --draft
       [--starts 100,700,2040]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import family as families
from family import ROOT, Family

FLAGS = [
    "--kv-format", "bf16",
    "--state-format", "fp32",
    "--activations", "bf16",
    "--weights", "original",
]
DRAFT_FLAGS = ["--captures", "yes", "--draft", "yes"]
TIMEOUT_S = 3600
LONG_TIMEOUT_S = 4 * 3600
# Rows of a verify step, the fewest a window forces.
CYCLE_ROWS = 8
LONG_ENDS = {
    "m6": "4096,8192,32768,131072,262144,524288",
    "qwen4": "4096,8192,32768,131072",
    "glimmer": "4096,8192,32768,131072",
}


def _model_root(family: Family, gguf: Path) -> Path:
    target = gguf.resolve()
    best: Path | None = None
    best_mtime = -1.0
    for manifest in sorted((family.data / "models" / ".resolved").glob("*/model.json")):
        if Path(json.loads(manifest.read_text())["model"]).resolve() != target:
            continue
        mtime = manifest.stat().st_mtime
        if mtime > best_mtime:
            best = manifest.parent
            best_mtime = mtime
    if best is None:
        raise SystemExit(f"error: no splash-m1 model root for {gguf.name}")
    return best


def _window(
    prompt: list[int], generated: list[int], rows_max: int
) -> tuple[list[int], int, int] | None:
    rows = min(rows_max, (len(generated) - 1) // 8 * 8)
    if rows < 8:
        return None
    ids = prompt + generated[: rows + 1]
    return (ids, len(prompt) + rows, rows)


def _run_tool(
    args: argparse.Namespace,
    root: Path,
    ids: list[int],
    end: int,
    rows: int,
    work: Path,
    timeout_s: int = TIMEOUT_S,
    extra: Sequence[str] = (),
) -> dict[str, str]:
    np.asarray(ids, dtype="<u4").tofile(work / "ids.u32")
    command = [
        str(args.tool),
        str(args.metallib),
        str(root),
        str(work / "ids.u32"),
        str(work / "logits"),
        "--window",
        f"{end}:{rows}",
        *FLAGS,
        *extra,
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout_s, check=False
    )
    if result.returncode:
        tail = [line.strip() for line in result.stderr.splitlines() if line.strip()][-3:]
        raise RuntimeError(" | ".join(tail) if tail else f"exit {result.returncode}")
    line = next(
        (out for out in result.stdout.splitlines() if out.startswith("window ")), None
    )
    if line is None:
        raise RuntimeError(f"no window line on stdout: {result.stdout.strip()[-300:]}")
    return dict(re.findall(r"(\w+)=(\S+)", line))


def _rows(
    path: Path, targets: list[int], top: int
) -> tuple[list[dict], int, float, float]:
    flat = np.fromfile(path, dtype="<f4")
    if flat.size % len(targets):
        raise RuntimeError(
            f"{path.name}: {flat.size} logits, not a multiple of {len(targets)} rows"
        )
    logits = flat.reshape(len(targets), -1)
    vocab = int(logits.shape[1])
    order = np.argsort(-logits, axis=1, kind="stable")[:, :top]
    records: list[dict] = []
    total_nll = 0.0
    top1_true = 0
    for r in range(len(targets)):
        row = logits[r].astype(np.float64)
        if not np.isfinite(row).all():
            raise RuntimeError(f"{path.name}: row {r} holds non-finite logits")
        t = targets[r]
        shift = row.max()
        lse = float(shift + np.log(np.exp(row - shift).sum()))
        nll = lse - float(logits[r, t])
        rank = int((logits[r] > logits[r, t]).sum())
        total_nll += nll
        top1_true += int(rank == 0)
        records.append(
            {
                "target": t,
                "target_logit": float(logits[r, t]),
                "rank": rank,
                "nll": float(nll),
                "top": [[int(i), float(logits[r, i])] for i in order[r]],
            }
        )
    return records, vocab, total_nll / len(targets), top1_true / len(targets)


def _long_windows(args: argparse.Namespace, root: Path, directory: Path) -> None:
    ids_all = np.fromfile(directory / "ids.u32", dtype="<u4").astype(np.int64).tolist()
    output = directory / "teacher"
    output.mkdir(parents=True, exist_ok=True)
    ends = [end for end in args.ends if not args.only or f"end_{end}" in args.only]
    # Windows of earlier runs that this one leaves out keep their entries.
    earlier = output / "summary.json"
    summary: list[dict] = []
    if earlier.exists():
        rerun = {f"end_{end}" for end in ends}
        summary = [
            entry for entry in json.loads(earlier.read_text())["windows"]
            if entry["name"] not in rerun
        ]
    for end in ends:
        name = f"end_{end}"
        ids = ids_all[: end + 1]
        try:
            with tempfile.TemporaryDirectory(prefix="teacher-") as scratch:
                work = Path(scratch)
                stats = _run_tool(args, root, ids, end, args.rows, work, LONG_TIMEOUT_S)
                records, vocab, nll, top1 = _rows(
                    work / f"logits-{end}.f32", ids[end - args.rows : end + 1], args.top
                )
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            summary.append({"name": name, "ok": False, "error": str(error)})
            print(f"{name}: FAILED: {error}")
            continue
        first = next((r for r, rec in enumerate(records) if rec["rank"] > 0), None)
        (output / f"{name}.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "kind": "long",
                    "prompt_len": end - args.rows,
                    "end": end,
                    "rows": args.rows,
                    "vocab": vocab,
                    "flags": FLAGS,
                    "tool": stats,
                    "nll": nll,
                    "top1_true": top1,
                    "first_nongreedy": first,
                    "ids": ids,
                    "rows_data": records,
                },
                indent=None,
                separators=(",", ":"),
            )
        )
        summary.append(
            {
                "name": name,
                "ok": True,
                "end": end,
                "rows": args.rows,
                "nll": nll,
                "top1_true": top1,
                "first_nongreedy": first,
                "prefill_s": stats.get("prefill_s"),
                "decode_s": stats.get("decode_s"),
            }
        )
        print(
            f"{name}: rows {args.rows}, nll {nll:.4f} (tool {stats.get('nll')}), "
            f"top1_true {top1:.4f} (tool {stats.get('top1_true')}), "
            f"first non-greedy row {first}, "
            f"prefill {stats.get('prefill_s')} s, decode {stats.get('decode_s')} s"
        )
    (output / "summary.json").write_text(
        json.dumps(
            {
                "model_root": root.name,
                "metallib": args.metallib.name,
                "flags": FLAGS,
                "rows": args.rows,
                "top": args.top,
                "windows": summary,
            },
            indent=1,
        )
    )
    ok = sum(1 for entry in summary if entry["ok"])
    print(f"{ok} of {len(summary)} windows written -> {output.relative_to(ROOT)}")


def _drafts(args: argparse.Namespace, root: Path, family: Family) -> None:
    ids = np.fromfile(family.directory / "long" / "ids.u32", dtype="<u4").astype(np.int64).tolist()
    output = family.directory / "draft"
    output.mkdir(parents=True, exist_ok=True)
    for start in args.starts:
        end = start + CYCLE_ROWS
        with tempfile.TemporaryDirectory(prefix="teacher-") as directory:
            work = Path(directory)
            _run_tool(args, root, ids[: end + 1], end, CYCLE_ROWS, work, extra=DRAFT_FLAGS)
            lattice = json.loads((work / f"logits-{end}.draft.json").read_text())
            captures = np.fromfile(work / f"logits-{end}.captures.f32", dtype="<u4")
        # Each value is a widened bf16.
        if (captures & 0xFFFF).any():
            raise RuntimeError(f"start {start}: captures that are not bf16")
        (captures >> 16).astype("<u2").tofile(output / f"start_{start}.captures.bf16")
        (output / f"start_{start}.json").write_text(json.dumps(lattice))
        print(f"start {start}: {captures.size // start} values a row, anchor {lattice['anchor']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=sorted(families.FAMILIES), default="m6")
    parser.add_argument("--tool", type=Path, help="default: the family's")
    parser.add_argument("--metallib", type=Path, help="default: the family's")
    parser.add_argument("--gguf", type=Path, help="default: the family's variable")
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--top", type=int, default=32)
    parser.add_argument("--only", type=str, action="append")
    parser.add_argument("--long", action="store_true", help="windows of the long text")
    parser.add_argument("--draft", action="store_true", help="the draft's context and lattice")
    parser.add_argument("--starts", type=str, default="100,700,2040")
    parser.add_argument("--ends", type=str, help="default: the family's")
    args = parser.parse_args()
    family = families.FAMILIES[args.family]
    if args.gguf is None:
        if not os.environ.get(family.gguf_variable):
            parser.error(f"--gguf is required, or set {family.gguf_variable}")
        args.gguf = Path(os.environ[family.gguf_variable])
    args.tool = args.tool or family.tool
    args.metallib = args.metallib or family.metallib
    args.ends = args.ends or LONG_ENDS[family.name]
    unit = 16 if args.long else 8
    if args.rows < unit or args.rows % unit:
        parser.error(f"--rows must be a positive multiple of {unit}")
    if args.top < 1:
        parser.error("--top must be at least 1")
    for label, path in (("--tool", args.tool), ("--metallib", args.metallib)):
        if not path.exists():
            parser.error(f"{label} does not exist: {path}")
    families.require_no_model()
    root = args.model_root or _model_root(family, args.gguf)
    if args.draft:
        args.starts = [int(part) for part in args.starts.split(",") if part]
        if not args.starts or min(args.starts) < 1 or max(args.starts) > 2048:
            parser.error("--starts must be a list of integers from 1 to 2048")
        _drafts(args, root, family)
        return
    if args.long:
        args.ends = [int(part) for part in args.ends.split(",") if part]
        if not args.ends or min(args.ends) <= args.rows:
            parser.error("--ends must be a list of integers greater than --rows")
        ids_path = family.directory / "long" / "ids.u32"
        if not ids_path.exists():
            parser.error(f"no ids file, run dump_long.py first: {ids_path}")
        if ids_path.stat().st_size // 4 < max(args.ends) + 1:
            parser.error("--ends exceed the ids of the long text")
        _long_windows(args, root, ids_path.parent)
        return
    streams_path = family.directory / "decode" / "streams.json"
    if not streams_path.exists():
        parser.error(f"no streams file, run dump_decode.py first: {streams_path}")

    streams = json.loads(streams_path.read_text())["streams"]
    output = streams_path.parent / "teacher"
    output.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []
    for stream in streams:
        name = stream["name"]
        if args.only and name not in args.only:
            continue
        prompt = stream["prompt_tokens"]
        window = _window(prompt, stream["tokens"], args.rows)
        if window is None:
            entry = {"name": name, "ok": False, "error": "fewer than 9 generated ids"}
            summary.append(entry)
            print(entry)
            continue
        ids, end, rows = window
        try:
            with tempfile.TemporaryDirectory(prefix="teacher-") as directory:
                work = Path(directory)
                stats = _run_tool(args, root, ids, end, rows, work)
                records, vocab, nll, top1 = _rows(
                    work / f"logits-{end}.f32",
                    ids[end - rows : end + 1],
                    args.top,
                )
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            summary.append({"name": name, "ok": False, "error": str(error)})
            print(f"{name}: FAILED: {error}")
            continue
        first = next((r for r, rec in enumerate(records) if rec["rank"] > 0), None)
        (output / f"{name}.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "kind": stream["kind"],
                    "prompt_len": len(prompt),
                    "end": end,
                    "rows": rows,
                    "vocab": vocab,
                    "flags": FLAGS,
                    "tool": stats,
                    "nll": nll,
                    "top1_true": top1,
                    "first_nongreedy": first,
                    "ids": ids,
                    "rows_data": records,
                },
                indent=None,
                separators=(",", ":"),
            )
        )
        summary.append(
            {
                "name": name,
                "ok": True,
                "end": end,
                "rows": rows,
                "nll": nll,
                "top1_true": top1,
                "first_nongreedy": first,
                "prefill_s": stats.get("prefill_s"),
                "decode_s": stats.get("decode_s"),
            }
        )
        print(
            f"{name}: end {end}, rows {rows}, nll {nll:.4f} (tool {stats.get('nll')}), "
            f"top1_true {top1:.4f} (tool {stats.get('top1_true')}), "
            f"first non-greedy row {first}, "
            f"prefill {stats.get('prefill_s')} s, decode {stats.get('decode_s')} s"
        )

    (output / "summary.json").write_text(
        json.dumps(
            {
                "model_root": root.name,
                "metallib": args.metallib.name,
                "flags": FLAGS,
                "rows": args.rows,
                "top": args.top,
                "windows": summary,
            },
            indent=1,
        )
    )
    ok = sum(1 for entry in summary if entry["ok"])
    print(f"{ok} of {len(summary)} windows written -> {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
