#!/usr/bin/env python3
"""Ask splash-m1 (on loopback) for streams after long prompts like those of real use.

Twelve conversations of about 4K to 16K tokens: code to change, explain, test and review, an
agent's file reads, documents, a long chat, a book. Their texts are this repository's files at a
pinned commit, the reference clones' documents, the long oracle text (``fetch-long-text.sh``) and
splash-m1's answers to the quality briefs, so all of them must be there. Writes
``testdata/oracle/use/streams.json`` (gitignored) with the fields of ``decode/streams.json``.
Needs only the standard library.

With ``--family glimmer`` it asks splash-m1 1.9.1-m1.1, which it starts itself (``family.py``),
and writes into ``testdata/oracle/glimmer/use/``.

Usage: python3 -I scripts/oracle/dump_use.py [--family m6|glimmer] [--port PORT] [--model NAME]
       [--max-tokens 257] [--runs 1]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import family as families
from dump_decode import dump
from family import ORACLE, ROOT

DOCS = ROOT / "reference" / "paperniuk-splash-1.8.2-m1" / "docs"
COMMIT = "044220f"
HOLMES = "I. A SCANDAL IN BOHEMIA"
READ = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file of the project.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path from the root"}},
            "required": ["path"],
        },
    },
}
EDIT = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Replace a text that occurs once in a file of the project.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path from the root"},
                "old": {"type": "string", "description": "The text to replace, exactly"},
                "new": {"type": "string", "description": "The text to put in its place"},
            },
            "required": ["path", "old", "new"],
        },
    },
}


def _code(path: str) -> str:
    shown = ["git", "-C", str(ROOT), "show", f"{COMMIT}:{path}"]
    return subprocess.run(shown, check=True, capture_output=True, text=True).stdout


def _files(*paths: str) -> str:
    return "\n\n".join(f"`{path}`:\n```\n{_code(path)}```" for path in paths)


def _document(name: str, chars: int) -> str:
    """The start of a document, up to a line's end."""
    return (DOCS / name).read_text(encoding="utf-8")[:chars].rpartition("\n")[0]


def _book(chars: int) -> str:
    """The start of the first Holmes story, up to a paragraph's end."""
    text = (ORACLE / "long" / "haystack.txt").read_text(encoding="utf-8")
    start = text.rindex(HOLMES)
    return text[start : start + chars].rpartition("\n\n")[0]


def _asked(name: str, text: str, thinking: bool = False) -> dict:
    messages = [{"role": "user", "content": text}]
    return {"name": name, "kind": "chat", "messages": messages, "enable_thinking": thinking}


def _agent(name: str, task: str, paths: list[str]) -> dict:
    """An agent that has read ``paths``, one call each, and is about to go on."""
    system = "You are a coding agent. Work on the project with the tools; keep your words short."
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    for index, path in enumerate(paths):
        call = {"name": "read_file", "arguments": json.dumps({"path": path})}
        calls = [{"id": f"call_{index}", "type": "function", "function": call}]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        messages.append({"role": "tool", "tool_call_id": f"call_{index}", "content": _code(path)})
    case = {"name": name, "kind": "chat", "messages": messages, "enable_thinking": False}
    return {**case, "tools": [READ, EDIT]}


def _chat(name: str, last: str) -> dict:
    """The quality briefs as one conversation, each with splash-m1's first answer."""
    lines = (ORACLE / "quality" / "m1" / "briefs.jsonl").read_text(encoding="utf-8").splitlines()
    answers: dict[str, str] = {}
    for answer in map(json.loads, lines):
        if answer["text"]:
            answers.setdefault(answer["id"], answer["text"])
    messages = []
    for brief in json.loads((ORACLE / "quality" / "briefs.json").read_text(encoding="utf-8")):
        if brief["id"] in answers:
            messages.append({"role": "user", "content": brief["prompt"]})
            messages.append({"role": "assistant", "content": answers[brief["id"]]})
    messages.append({"role": "user", "content": last})
    return {"name": name, "kind": "chat", "messages": messages, "enable_thinking": False}


def _cases() -> list[dict]:
    engine, model = "crates/splash-engine/src", "crates/splash-model/src"
    server, kernels = "crates/splash-server/src", "kernels/src/metal/kernels"
    return [
        _asked(
            "use_code_change",
            _files(f"{model}/qwen4/kv.rs") + "\n\nAdd a method that reports how many bytes the "
            "cache takes and how many of them are in use, with its doc comment and a unit test. "
            "Show the new code only.",
        ),
        _asked(
            "use_code_explain",
            _files(f"{engine}/decode.rs", f"{engine}/speculation.rs")
            + "\n\nExplain step by step what happens from a prompt to the first ten tokens, "
            "naming the functions involved.",
        ),
        _asked(
            "use_code_tests",
            _files(f"{engine}/sampler.rs") + "\n\nWrite more unit tests for this file: the cases "
            "at the edges that the present ones miss. Rust code only.",
        ),
        _asked(
            "use_code_review",
            _files(f"{kernels}/shared/sparse_attention.metal")
            + "\n\nReview this kernel: correctness first, then speed.",
            thinking=True,
        ),
        _agent(
            "use_agent_edit",
            "The server's log should also say how long a request waited before it started. "
            "Find where the line is written and change it.",
            [f"{server}/log.rs", f"{server}/server/generation.rs", f"{server}/answer/tally.rs"],
        ),
        _agent(
            "use_agent_long",
            "`splash generate` should be able to write its answer to a file with `--output`. "
            "Read what you need, then make the change.",
            [
                "crates/splash/src/generate.rs",
                "crates/splash/src/main.rs",
                "crates/splash/src/load.rs",
                "crates/splash/src/serve/options.rs",
                "crates/splash/src/serve/worker.rs",
            ],
        ),
        _asked(
            "use_doc_summary",
            _document("server.md", 34_000)
            + "\n\nSummarise this document for a new colleague in about 300 words.",
        ),
        _asked(
            "use_doc_italian",
            _document("models.md", 16_000)
            + "\n\nSpiegami in italiano quali modelli sono supportati, con quali formati, e che "
            "cosa mi conviene scegliere con 64 GB di memoria.",
        ),
        _asked(
            "use_doc_json",
            _document("api.md", 34_000)
            + "\n\nList every HTTP endpoint named above as a JSON array of objects with `method`, "
            "`path`, `purpose` and `public` (true or false). JSON only.",
        ),
        _chat(
            "use_chat_turns",
            "Thanks. Now write a message to the whole team that sums up what we went through "
            "in this conversation, topic by topic, two sentences each.",
        ),
        _asked(
            "use_book_summary",
            _book(60_000) + "\n\nTell me the plot so far and describe each character.",
        ),
        _asked(
            "use_book_italian",
            _book(16_000) + "\n\nTraduci in italiano questo testo, dall'inizio.",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    families.add_arguments(parser)
    parser.add_argument("--max-tokens", type=int, default=257)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    dump(args, _cases(), families.FAMILIES[args.family].directory / "use" / "streams.json")


if __name__ == "__main__":
    main()
