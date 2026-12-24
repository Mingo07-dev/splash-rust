"""The items of the quality set: what is asked and how an answer is checked."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "testdata" / "oracle" / "quality"
AREAS = ("coding", "maths", "tools", "refusals", "italian")


@dataclass(frozen=True)
class Answer:
    """What a server answered: its text and its calls, as (name, arguments)."""

    text: str
    calls: list[tuple[str, dict]] = field(default_factory=list)


@dataclass(frozen=True)
class Item:
    id: str
    area: str
    messages: list[dict]
    check: Callable[[Answer], bool]
    tools: list[dict] = field(default_factory=list)


def asked(prompt: str) -> list[dict]:
    """The messages of a prompt on its own."""
    return [{"role": "user", "content": prompt}]


def all_items() -> list[Item]:
    """The whole set, in the order it is asked."""
    import items_code
    import items_italian
    import items_maths
    import items_tools
    import refusals

    return [
        *items_code.items(),
        *items_maths.items(),
        *items_tools.items(),
        *refusals.items(),
        *items_italian.items(),
    ]


def local_prompts(name: str) -> list[dict]:
    """The entries of a prompt file kept out of the repository."""
    path = DATA / name
    if not path.exists():
        raise SystemExit(f"error: {path} is missing: it is local only, copy it from the earlier harness")
    return json.loads(path.read_text(encoding="utf-8"))
