#!/usr/bin/env python3
"""Ask splash-m1 (LLMBar, on loopback) for temperature-0 streams of ``decode_prompts.json``.

Writes ``testdata/oracle/decode/streams.json`` (gitignored: it derives from the model).
Each prompt runs ``--runs`` times, each with a fresh ``cache_salt`` so no cached state is
reused, to check that the output repeats. No endpoint returns generated ids, so the first
run's text is re-tokenized with ``/tokenize``. The LLMBar API key is read from its settings
at run time and never printed or stored. Needs only the standard library.

Usage: python3 -I scripts/oracle/dump_decode.py [--port 8080] [--model local/qwen4-m6]
       [--max-tokens 257] [--runs 2]
"""

from __future__ import annotations

import argparse
import json
import secrets
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = Path(__file__).resolve().with_name("decode_prompts.json")
OUTPUT = ROOT / "testdata" / "oracle" / "decode" / "streams.json"
SETTINGS = Path.home() / "Library" / "Application Support" / "LLMBar" / "settings.json"


def _api_key() -> str:
    return json.loads(SETTINGS.read_text())["apiKey"]


def _post(port: int, key: str, path: str, body: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        body_text = error.read().decode(errors="replace")[:500]
        raise SystemExit(f"error: POST {path}: HTTP {error.code}: {body_text}")


def _prompt(port: int, key: str, case: dict) -> str:
    if "messages" not in case:
        return case["text"]
    body = {
        "messages": case["messages"],
        "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": case["enable_thinking"]},
    }
    if "tools" in case:
        body["tools"] = case["tools"]
    return _post(port, key, "/apply-template", body)["prompt"]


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


def dump(args: argparse.Namespace, cases: list[dict], output: Path) -> None:
    """Asks for the stream of each case and writes them all to ``output``."""
    key = _api_key()
    entries: list[dict] = []
    for case in cases:
        prompt = _prompt(args.port, key, case)
        prompt_tokens = _tokenize(args.port, key, prompt)
        runs = [
            _complete(args.port, key, args.model, prompt_tokens, args.max_tokens)
            for _ in range(args.runs)
        ]
        text, finish, count = runs[0]
        repeats = all(run[0] == text for run in runs)
        tokens = _tokenize(args.port, key, text)
        entries.append(
            {
                "name": case["name"],
                "kind": case["kind"],
                "prompt": prompt,
                "prompt_tokens": prompt_tokens,
                "text": text,
                "tokens": tokens,
                "completion_tokens": count,
                "finish_reason": finish,
                "repeats": repeats,
            }
        )
        line = (
            f"{case['name']}: prompt {len(prompt_tokens)}, completion {count}, "
            f"retokenized {len(tokens)}, {finish}, repeats {repeats}"
        )
        if count != len(tokens) or not repeats:
            line += "  WARNING"
        print(line)

    repeating = sum(1 for entry in entries if entry["repeats"])
    matching = sum(
        1 for entry in entries if entry["completion_tokens"] == len(entry["tokens"])
    )
    output.parent.mkdir(parents=True, exist_ok=True)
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
    print(
        f"{len(entries)} streams, {repeating} repeat, "
        f"{matching} retokenize to the server's count -> {output.relative_to(ROOT)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", type=str, default="local/qwen4-m6")
    parser.add_argument("--max-tokens", type=int, default=257)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    prompts = json.loads(PROMPTS.read_text())
    cases: list[dict] = (
        [{"kind": "chat", **case} for case in prompts["chats"]]
        + [{"kind": "text", **case} for case in prompts["texts"]]
    )
    dump(args, cases, OUTPUT)


if __name__ == "__main__":
    main()
