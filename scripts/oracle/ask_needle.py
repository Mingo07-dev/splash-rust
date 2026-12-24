#!/usr/bin/env python3
"""Ask splash-m1 (LLMBar, on loopback) for the fact in the needle prompts.

Run the ``m6_needle`` test first: it leaves its prompts in gitignored
``testdata/oracle/long/needle.json``. Each prompt goes out as ids, at temperature 0 and with
a fresh ``cache_salt``. The LLMBar API key is read from its settings at run time and never
printed or stored. Needs only the standard library.

Usage: python3 -I scripts/oracle/ask_needle.py [--port 8080] [--model local/qwen4-m6]
"""

from __future__ import annotations

import argparse
import json
import secrets
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "testdata" / "oracle" / "long" / "needle.json"
SETTINGS = Path.home() / "Library" / "Application Support" / "LLMBar" / "settings.json"
ANSWER_TOKENS = 32
TIMEOUT_S = 3600


def _complete(port: int, key: str, model: str, tokens: list[int]) -> str:
    body = {
        "model": model,
        "prompt": tokens,
        "max_tokens": ANSWER_TOKENS,
        "temperature": 0,
        "cache_salt": secrets.token_hex(16),
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.loads(response.read())["choices"][0]["text"]
    except urllib.error.HTTPError as error:
        text = error.read().decode(errors="replace")[:500]
        raise SystemExit(f"error: HTTP {error.code}: {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", type=str, default="local/qwen4-m6")
    args = parser.parse_args()
    if not PROMPTS.exists():
        parser.error(f"no prompts, run the m6_needle test first: {PROMPTS}")
    key = json.loads(SETTINGS.read_text())["apiKey"]
    missed = 0
    for prompt in json.loads(PROMPTS.read_text()):
        start = time.monotonic()
        answer = _complete(args.port, key, args.model, prompt["ids"])
        found = prompt["code"] in answer
        missed += not found
        print(
            f"{prompt['context']} tokens of context, depth {prompt['depth']} %: "
            f"{len(prompt['ids'])} tokens, {answer!r}, "
            f"{'found' if found else 'MISSED'} in {time.monotonic() - start:.0f} s"
        )
    if missed:
        raise SystemExit(f"error: {missed} missed")


if __name__ == "__main__":
    main()
