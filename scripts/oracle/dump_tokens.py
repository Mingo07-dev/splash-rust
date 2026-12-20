#!/usr/bin/env python3
"""Ask splash-m1 (served by LLMBar on loopback) for the reference tokens and chat
prompts of the fixed prompt set in ``tokenizer_prompts.json``.

Writes ``testdata/oracle/tokenizer/expected.json`` (gitignored: it derives from the
model). The LLMBar API key is read from its settings at run time and never printed
or stored. Needs only the standard library.

Usage: python3 -I scripts/oracle/dump_tokens.py [--port 8080]
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = Path(__file__).resolve().with_name("tokenizer_prompts.json")
OUTPUT = ROOT / "testdata" / "oracle" / "tokenizer" / "expected.json"
SETTINGS = Path.home() / "Library" / "Application Support" / "LLMBar" / "settings.json"


def _api_key() -> str:
    return json.loads(SETTINGS.read_text())["apiKey"]


def _post(port: int, key: str, path: str, body: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    key = _api_key()
    prompts = json.loads(PROMPTS.read_text())

    def tokenize(text: str) -> list[int]:
        return _post(args.port, key, "/tokenize", {"content": text})["tokens"]

    texts = [{"text": text, "tokens": tokenize(text)} for text in prompts["texts"]]
    chats = []
    for case in prompts["chats"]:
        body = {
            "messages": case["messages"],
            "add_generation_prompt": case["add_generation_prompt"],
            "chat_template_kwargs": {"enable_thinking": case["enable_thinking"]},
        }
        if "tools" in case:
            body["tools"] = case["tools"]
        prompt = _post(args.port, key, "/apply-template", body)["prompt"]
        chats.append({**case, "prompt": prompt, "tokens": tokenize(prompt)})

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps({"texts": texts, "chats": chats}, ensure_ascii=False, indent=1)
    )
    total = sum(len(t["tokens"]) for t in texts) + sum(len(c["tokens"]) for c in chats)
    print(f"{len(texts)} texts, {len(chats)} chats, {total} tokens -> {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
