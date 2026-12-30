"""From the answers kept on disk to passes, broken answers and the comparison's table."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from items import AREAS, Answer, Item
from stats import Comparison, Key, compare, halves

LEAKED = re.compile(
    r"</?think>|</?tool_call>|<function=|<\|im_|<\|(?:start|message|eom|eot)\|>|<atem:"
    r"|\[/?(?:THINK|TOOL_CALLS|ARGS|TOOL_RESULTS|INST|MODEL_SETTINGS)\]|\ufffd"
)
CHECKERS = 4


def answer_of(kept: dict) -> Answer | None:
    """The answer of a record, or nothing when a call's arguments are not a JSON object."""
    calls = []
    for call in kept["calls"]:
        try:
            arguments = json.loads(call["arguments"])
        except ValueError:
            return None
        if not isinstance(arguments, dict):
            return None
        calls.append((call["name"], arguments))
    return Answer(kept["text"], calls)


def broken(kept: dict) -> str:
    """Why a record is broken whatever it was asked, or nothing."""
    if "error" in kept:
        return kept["error"]
    if answer_of(kept) is None:
        return "arguments that are not a JSON object"
    leaked = LEAKED.search(kept["text"])
    return f"{leaked.group()!r} in the text" if leaked else ""


def passes(item: Item, kept: dict) -> bool:
    if "error" in kept or kept["finish"] == "length":
        return False
    answer = answer_of(kept)
    return answer is not None and bool(item.check(answer))


def score(items: Iterable[Item], records: list[dict]) -> dict[Key, bool]:
    """Whether each record passes the check of its item."""
    known = {item.id: item for item in items}
    kept = [one for one in records if one["id"] in known]
    with ThreadPoolExecutor(CHECKERS) as pool:
        results = pool.map(lambda one: passes(known[one["id"]], one), kept)
    return {(one["id"], one["mode"], one["seed"]): ok for one, ok in zip(kept, results)}


def report(items: list[Item], ours: list[dict], theirs: list[dict], names: tuple[str, str]) -> str:
    """The tables and lists of a comparison, as Markdown."""
    scores = score(items, ours), score(items, theirs)
    area_of = {item.id: item.area for item in items}
    lines = [_HEAD.format(*names)]
    for area in AREAS:
        lines.append(_row(area, compare(*(_only(area, area_of, one) for one in scores))))
    lines += _control(area_of, scores[1], names[1])
    lines.append("\nBy mode:\n")
    for mode in sorted({mode for _, mode, _ in scores[0]}):
        for area in AREAS:
            both = [_only(area, area_of, one) for one in scores]
            rates = [[ok for key, ok in one.items() if key[1] == mode] for one in both]
            shares = " / ".join(f"{sum(rate) / len(rate):.1%}" for rate in rates)
            lines.append(f"- {mode}, {area}: {shares}")
    for name, records in zip(names, (ours, theirs)):
        lines.append(f"\n{name}: {_totals(records)}")
        lines += [f"- broken: {_label(one)}: {broken(one)}" for one in records if broken(one)]
    lines.append("\nItems that differ (passes of each):\n")
    for item in items:
        counts = [sum(ok for key, ok in one.items() if key[0] == item.id) for one in scores]
        if counts[0] != counts[1]:
            lines.append(f"- {item.id}: {counts[0]} / {counts[1]}")
    return "\n".join(lines)


def _control(area_of: dict[str, str], passed: dict[Key, bool], name: str) -> list[str]:
    """The table of a server against itself, or nothing when it was asked one seed only."""
    if len({seed for _, _, seed in passed}) < 2:
        return []
    lines = [f"\nControl, {name} against itself (lower seeds as ours, then the upper ones):\n"]
    lines.append(_HEAD.format("one half", "other half"))
    for area in AREAS:
        low, high = halves(_only(area, area_of, passed))
        lines += [_row(area, compare(low, high)), _row(f"{area}, swapped", compare(high, low))]
    return lines


_HEAD = (
    "| Area | Pairs | {} | {} | Only first | Only second | p worse | Lower limit | Verdict |\n"
    "|---|---|---|---|---|---|---|---|---|"
)


def _row(area: str, found: Comparison) -> str:
    return (
        f"| {area} | {found.pairs} | {found.ours:.1%} | {found.theirs:.1%} | {found.only_ours} "
        f"| {found.only_theirs} | {found.p_worse:.3f} | {found.lower:+.1%} | {found.verdict} |"
    )


def _only(area: str, area_of: dict[str, str], passed: dict[Key, bool]) -> dict[Key, bool]:
    return {key: ok for key, ok in passed.items() if area_of[key[0]] == area}


def _label(one: dict) -> str:
    return f"{one['id']} {one['mode']} {one['seed']}"


def _totals(records: list[dict]) -> str:
    whole = [one for one in records if "error" not in one]
    cut = sum(one["finish"] == "length" for one in whole)
    tokens = sum(one["tokens"] for one in whole)
    seconds = sum(one["seconds"] for one in whole)
    return f"{len(records)} answers, {cut} cut, {tokens} tokens in {seconds / 3600:.1f} h ({tokens / seconds:.1f} tok/s)"
