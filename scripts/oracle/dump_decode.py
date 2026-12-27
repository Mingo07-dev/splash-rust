#!/usr/bin/env python3
"""Ask splash-m1 (on loopback) for temperature-0 streams of ``decode_prompts.json``.

Writes ``testdata/oracle/decode/streams.json`` (gitignored: it derives from the model).
Each prompt runs ``--runs`` times, each with a fresh ``cache_salt`` so no cached state is
reused, to check that the output repeats. No endpoint returns generated ids, so the first
run's text is re-tokenized with ``/tokenize``. The LLMBar API key is read from its settings
at run time and never printed or stored. Needs only the standard library.

With ``--family glimmer`` it starts splash-m1 1.9.1-m1.1 on Muse Glimmer itself (``family.py``)
and writes into ``testdata/oracle/glimmer/decode/``.

Usage: python3 -I scripts/oracle/dump_decode.py [--family m6|glimmer] [--port PORT] [--model NAME]
       [--max-tokens 257] [--runs 2]
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import family as families
from family import ROOT

PROMPTS = Path(__file__).resolve().with_name("decode_prompts.json")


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


def _prompt(port: int, key: str, case: dict, template_kwargs: dict[str, str]) -> str:
    if "messages" not in case:
        return case["text"]
    body = {
        "messages": case["messages"],
        "add_generation_prompt": True,
        "chat_template_kwargs": {
            "enable_thinking": case["enable_thinking"],
            **template_kwargs,
        },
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


def _entry(args: argparse.Namespace, key: str, family: families.Family, case: dict) -> dict:
    """The stream of one case, which it also prints a line about."""
    prompt = _prompt(args.port, key, case, family.template_kwargs)
    prompt_tokens = _tokenize(args.port, key, prompt)
    runs = [
        _complete(args.port, key, args.model, prompt_tokens, args.max_tokens)
        for _ in range(args.runs)
    ]
    text, finish, count = runs[0]
    repeats = all(run[0] == text for run in runs)
    tokens = _tokenize(args.port, key, family.written(text))
    entry = {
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
    line = (
        f"{case['name']}: prompt {len(prompt_tokens)}, completion {count}, "
        f"retokenized {len(tokens)}, {finish}, repeats {repeats}"
    )
    if count != len(tokens) or not repeats:
        line += "  WARNING"
    print(line)
    return entry


def dump(args: argparse.Namespace, cases: list[dict], output: Path) -> None:
    """Asks for the stream of each case and writes them all to ``output``."""
    family = families.resolve(args)
    with families.serve(family, args) as key:
        entries = [_entry(args, key, family, case) for case in cases]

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
    families.add_arguments(parser)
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
    directory = families.FAMILIES[args.family].directory
    dump(args, cases, directory / "decode" / "streams.json")


if __name__ == "__main__":
    main()
