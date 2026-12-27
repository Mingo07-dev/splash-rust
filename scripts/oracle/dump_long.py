#!/usr/bin/env python3
"""Tokenize the long oracle text and ask splash-m1 (on loopback) for free streams.

Run ``fetch-long-text.sh`` first. Writes into gitignored ``testdata/oracle/long/``:
``ids.u32`` (the haystack's ids, little-endian u32) with ``ids.json`` (meta), and
``streams.json`` (same fields as ``decode/streams.json``, ``prompt`` is null) with one
temperature-0 stream per ``--lengths`` entry whose prompt is the first LENGTH ids. Each
runs ``--runs`` times with a fresh ``cache_salt`` to check it repeats; the first run's text
is re-tokenized with ``/tokenize``. The LLMBar API key is read from its settings at run
time and never printed or stored. Needs only the standard library.

With ``--family glimmer`` it starts splash-m1 1.9.1-m1.1 on Muse Glimmer itself (``family.py``)
and writes into ``testdata/oracle/glimmer/long/``, from the same text.

Usage: python3 -I scripts/oracle/dump_long.py [--family m6|glimmer] [--port PORT] [--model NAME]
       [--lengths 4096,8192] [--max-tokens 257] [--runs 2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import family as families
from family import ORACLE, ROOT

HAYSTACK = ORACLE / "long" / "haystack.txt"
MIN_IDS = 131072 + 512
TIMEOUT_S = 3600


def _post(port: int, key: str, path: str, body: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        body_text = error.read().decode(errors="replace")[:500]
        raise SystemExit(f"error: POST {path}: HTTP {error.code}: {body_text}")


def _tokenize(port: int, key: str, text: str) -> list[int]:
    return _post(port, key, "/tokenize", {"content": text})["tokens"]


def _complete(
    port: int, key: str, model: str, tokens: list[int], max_tokens: int
) -> tuple[str, str | None, int | None]:
    body = {
        "model": model,
        "prompt": tokens,
        "max_tokens": max_tokens,
        "temperature": 0,
        "cache_salt": secrets.token_hex(16),
    }
    response = _post(port, key, "/v1/completions", body)
    choice = response["choices"][0]
    return (
        choice["text"],
        choice.get("finish_reason"),
        response.get("usage", {}).get("completion_tokens"),
    )


def _write_ids(directory: Path, port: int, key: str, model: str) -> list[int]:
    raw = HAYSTACK.read_bytes()
    ids = _tokenize(port, key, raw.decode("utf-8"))
    if len(ids) < MIN_IDS:
        raise SystemExit(f"error: {len(ids)} ids, need at least {MIN_IDS}")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "ids.u32").write_bytes(struct.pack(f"<{len(ids)}I", *ids))
    (directory / "ids.json").write_text(
        json.dumps(
            {
                "haystack_sha256": hashlib.sha256(raw).hexdigest(),
                "haystack_chars": len(raw.decode("utf-8")),
                "ids": len(ids),
                "model": model,
            },
            indent=1,
        )
    )
    print(f"{len(ids)} ids -> {(directory / 'ids.u32').relative_to(ROOT)}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    families.add_arguments(parser)
    parser.add_argument("--lengths", type=str, default="4096,8192")
    parser.add_argument("--max-tokens", type=int, default=257)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    lengths = [int(part) for part in args.lengths.split(",") if part]
    if not lengths or min(lengths) < 1:
        parser.error("--lengths must be a comma-separated list of positive integers")
    if not HAYSTACK.exists():
        parser.error(f"no haystack, run fetch-long-text.sh first: {HAYSTACK}")
    family = families.resolve(args)
    with families.serve(family, args) as key:
        _dump(args, key, family.directory / "long", lengths)


def _dump(args: argparse.Namespace, key: str, directory: Path, lengths: list[int]) -> None:
    ids = _write_ids(directory, args.port, key, args.model)
    if max(lengths) > len(ids):
        raise SystemExit(f"error: --lengths exceed the {len(ids)} ids of the haystack")

    entries: list[dict] = []
    for length in lengths:
        prompt_tokens = ids[:length]
        runs = [
            _complete(args.port, key, args.model, prompt_tokens, args.max_tokens)
            for _ in range(args.runs)
        ]
        text, finish, count = runs[0]
        repeats = all(run[0] == text for run in runs)
        tokens = _tokenize(args.port, key, text)
        entries.append(
            {
                "name": f"long_{length}",
                "kind": "text",
                "prompt": None,
                "prompt_tokens": prompt_tokens,
                "text": text,
                "tokens": tokens,
                "completion_tokens": count,
                "finish_reason": finish,
                "repeats": repeats,
            }
        )
        line = (
            f"long_{length}: completion {count}, retokenized {len(tokens)}, "
            f"{finish}, repeats {repeats}"
        )
        if count != len(tokens) or not repeats:
            line += "  WARNING"
        print(line)

    output = directory / "streams.json"
    output.write_text(
        json.dumps(
            {
                "model": args.model,
                "max_tokens": args.max_tokens,
                "runs": args.runs,
                "streams": entries,
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    print(f"{len(entries)} streams -> {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
