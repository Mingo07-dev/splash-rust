#!/usr/bin/env python3
"""Time splash-m1's cold prefill (LLMBar, on loopback) on the long oracle text.

Sends the first 2048, 8192, 32768 and 131072 ids of ``dump_long.py``, each run with a fresh
``cache_salt``, and asks for one token, so a time is the prefill plus the request. A short
request goes first: it starts the model. The ``m6_prefill`` test times ours on the same ids.
The LLMBar API key is read from its settings at run time and never printed or stored. Needs
only the standard library.

Usage: python3 -I scripts/oracle/time_prefill.py [--port 8080] [--model local/qwen4-m6]
"""

from __future__ import annotations

import argparse
import json
import secrets
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IDS = ROOT / "testdata" / "oracle" / "long" / "ids.u32"
SETTINGS = Path.home() / "Library" / "Application Support" / "LLMBar" / "settings.json"
RUNS = {2048: 5, 8192: 3, 32768: 2, 131072: 1}
TIMEOUT_S = 3600


def _seconds(port: int, key: str, model: str, tokens: list[int]) -> float:
    body = {
        "model": model,
        "prompt": tokens,
        "max_tokens": 1,
        "temperature": 0,
        "cache_salt": secrets.token_hex(16),
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            used = json.loads(response.read())["usage"]["prompt_tokens"]
    except urllib.error.HTTPError as error:
        text = error.read().decode(errors="replace")[:500]
        raise SystemExit(f"error: HTTP {error.code}: {text}")
    if used != len(tokens):
        raise SystemExit(f"error: {used} prompt tokens, {len(tokens)} sent")
    return time.monotonic() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", type=str, default="local/qwen4-m6")
    args = parser.parse_args()
    if not IDS.exists():
        parser.error(f"no ids, run dump_long.py first: {IDS}")
    ids = [id for (id,) in struct.iter_unpack("<I", IDS.read_bytes())]
    key = json.loads(SETTINGS.read_text())["apiKey"]
    _seconds(args.port, key, args.model, ids[:64])
    for length, runs in RUNS.items():
        rates = [
            length / _seconds(args.port, key, args.model, ids[:length])
            for _ in range(runs)
        ]
        print(f"{length} tokens: {', '.join(f'{r:.0f}' for r in rates)} tok/s", flush=True)


if __name__ == "__main__":
    main()
