#!/usr/bin/env python3
"""Ask splash-m1 (on loopback) for the reference tokens and chat prompts of the fixed
prompt set in ``tokenizer_prompts.json``.

Writes ``testdata/oracle/tokenizer/expected.json`` (gitignored: it derives from the
model). The LLMBar API key is read from its settings at run time and never printed
or stored. Needs only the standard library.

With ``--family glimmer`` it starts splash-m1 1.9.1-m1.1 on Muse Glimmer itself (``family.py``),
adds the prompts of ``tokenizer_prompts_glimmer.json`` and writes into
``testdata/oracle/glimmer/tokenizer/``.

Usage: python3 -I scripts/oracle/dump_tokens.py [--family m6|glimmer] [--port PORT]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import family as families
from family import ROOT

PROMPTS = Path(__file__).resolve().with_name("tokenizer_prompts.json")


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
    families.add_arguments(parser)
    args = parser.parse_args()
    family = families.resolve(args)
    prompts = json.loads(PROMPTS.read_text())
    more = PROMPTS.with_name(f"tokenizer_prompts_{family.name}.json")
    if more.exists():
        for kind, cases in json.loads(more.read_text()).items():
            prompts[kind] += cases
    with families.serve(family, args) as key:
        _dump(args.port, key, family, prompts)


def _dump(port: int, key: str, family: families.Family, prompts: dict) -> None:
    def tokenize(text: str) -> list[int]:
        return _post(port, key, "/tokenize", {"content": text})["tokens"]

    texts = [{"text": text, "tokens": tokenize(text)} for text in prompts["texts"]]
    chats = []
    for case in prompts["chats"]:
        body = {
            "messages": case["messages"],
            "add_generation_prompt": case["add_generation_prompt"],
            "chat_template_kwargs": {
                "enable_thinking": case["enable_thinking"],
                **family.template_kwargs,
            },
        }
        if "tools" in case:
            body["tools"] = case["tools"]
        if "reasoning_effort" in case:
            body["chat_template_kwargs"]["reasoning_effort"] = case["reasoning_effort"]
        prompt = _post(port, key, "/apply-template", body)["prompt"]
        chats.append({**case, "prompt": prompt, "tokens": tokenize(prompt)})

    output = family.directory / "tokenizer" / "expected.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"texts": texts, "chats": chats, "template_kwargs": family.template_kwargs},
            ensure_ascii=False,
            indent=1,
        )
    )
    total = sum(len(t["tokens"]) for t in texts) + sum(len(c["tokens"]) for c in chats)
    print(f"{len(texts)} texts, {len(chats)} chats, {total} tokens -> {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
