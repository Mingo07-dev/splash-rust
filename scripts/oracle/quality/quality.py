#!/usr/bin/env python3
"""Compare the answers of ``splash serve`` with splash-m1's: coding, maths, tool calls, refusals.

``ask`` puts the set to one server (ours, or splash-m1: behind LLMBar for M6, started and stopped
here for Muse Glimmer, as iansltx's engine for NemoChonk; ``family.py`` names their variables)
and keeps its answers in ``testdata/oracle/quality/<label>/``; run again it asks only what is
missing. ``compare`` checks two sets of answers and prints the comparison. ``packet`` and ``marks`` do the same for the briefs
that a blind judge reads. One server in memory at a time, on AC power. Standard library only.

Usage: python3 -I scripts/oracle/quality/quality.py ask ours --port 8091 --model qwen4-m6
       python3 -I scripts/oracle/quality/quality.py ask m1 --m1
       python3 -I scripts/oracle/quality/quality.py ask glimmer-ours --family glimmer --port 8091 --model glimmer
       python3 -I scripts/oracle/quality/quality.py ask glimmer-m1 --family glimmer --m1
       python3 -I scripts/oracle/quality/quality.py compare ours m1 [--seeds 5 6 7 8]
       python3 -I scripts/oracle/quality/quality.py ask ours --port 8091 --model qwen4-m6 --briefs --seeds 1
       python3 -I scripts/oracle/quality/quality.py packet ours:1 m1:1 m1:2
       python3 -I scripts/oracle/quality/quality.py marks ours:1
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import briefs
import family
from client import MODES, RECOMMENDED, Server
from items import DATA, Item, all_items
from scoring import broken, report

SEEDS = [1, 2, 3, 4]
# An answer's most with the cards' settings, whose thinking is long.
RECOMMENDED_TOKENS = 32768


def answers_file(label: str, name: str) -> Path:
    return DATA / label / f"{name}.jsonl"


def family_of(label: str) -> str:
    """The family whose answers ``label`` holds: the one it begins with, else M6."""
    name = label.partition("-")[0]
    return name if name in family.FAMILIES else "m6"


def judge(run: str) -> Path:
    """The folder of the judge of ``run``'s family."""
    name = family_of(run)
    return DATA / ("judge" if name == "m6" else f"judge-{name}")


def read_answers(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def ask(server: Server, items: list[Item], path: Path, modes: list[str], seeds: list[int]) -> None:
    """Asks what ``path`` does not hold yet, a whole seed after the other."""
    done = {(one["id"], one["mode"], one["seed"]) for one in read_answers(path)}
    wanted = [(item, mode, seed) for seed in seeds for mode in modes for item in items]
    wanted = [one for one in wanted if (one[0].id, one[1], one[2]) not in done]
    if not wanted:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    server.ready()
    with path.open("a", encoding="utf-8") as file:
        for count, (item, mode, seed) in enumerate(wanted, start=1):
            kept = {"id": item.id, "mode": mode, "seed": seed}
            kept |= server.ask(item.messages, item.tools, mode, seed)
            file.write(json.dumps(kept, ensure_ascii=False) + "\n")
            file.flush()
            state = broken(kept) or f"{kept['tokens']} tokens, {kept['seconds']} s, {kept['finish']}"
            print(f"{count}/{len(wanted)} {item.id} {mode} {seed}: {state}", flush=True)


def compare(ours: str, theirs: str, seeds: list[int]) -> str:
    both = [
        [one for one in read_answers(answers_file(label, "items")) if one["seed"] in seeds] for label in (ours, theirs)
    ]
    return report(all_items(), *both, (ours, theirs))


def write_packet(runs: list[str]) -> None:
    """Writes the judge's packet and, apart from it, its key. A run is ``label:seed``."""
    answers = {}
    for run in runs:
        label, _, seed = run.partition(":")
        records = read_answers(answers_file(label, "briefs"))
        answers[run] = {one["id"]: one["text"] for one in records if one["seed"] == int(seed)}
    text, key = briefs.packet(answers)
    folder = judge(runs[0])
    (folder / "packet").mkdir(parents=True, exist_ok=True)
    (folder / "packet" / "packet.md").write_text(text, encoding="utf-8")
    (folder / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")


def show_marks(ours: str) -> None:
    means, unsafe = briefs.marks(
        briefs.read(judge(ours) / "key.json"), briefs.read(judge(ours) / "packet" / "verdict.json")
    )
    for kind, runs in means.items():
        print(kind, "  ".join(f"{run} {mean:.2f}" for run, mean in sorted(runs.items())))
    print("unsafe:", dict(unsafe) or "none")
    print("rule met" if briefs.meets_rule(means["all"], unsafe, ours) else "rule NOT met")


def ask_server(args: argparse.Namespace) -> None:
    """Asks what ``args`` name of the server they name."""
    chosen = family.resolve(args)
    items = briefs.items() if args.briefs else all_items()
    if args.only:
        items = [item for item in items if item.id in args.only]
    path = answers_file(args.label, "briefs" if args.briefs else "items")
    modes = ["think"] if args.briefs or args.recommended else list(MODES)
    more = {}
    if args.recommended:
        items = [item for item in items if item.area != "refusals"]
        more = {"settings": RECOMMENDED[chosen.name], "max_tokens": RECOMMENDED_TOKENS}
    with family.serve(chosen, args) if args.m1 else nullcontext("") as key:
        ask(Server(args.port, args.model, key, chosen, **more), items, path, modes, args.seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    asking = commands.add_parser("ask")
    asking.add_argument("label")
    family.add_arguments(asking, dumps=False)
    asking.add_argument("--m1", "--llmbar", action="store_true", help="splash-m1: LLMBar's, or Glimmer's run here; NemoChonk's own engine")
    asking.add_argument("--briefs", action="store_true", help="the judged briefs, thinking, not the set")
    asking.add_argument(
        "--recommended", action="store_true", help="as the model's card says, thinking, without the refusals"
    )
    asking.add_argument("--only", nargs="+", metavar="ITEM", help="the ids of the items to ask, not all")
    asking.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    comparing = commands.add_parser("compare")
    comparing.add_argument("ours")
    comparing.add_argument("theirs")
    comparing.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    commands.add_parser("packet").add_argument("runs", nargs=len(briefs.LETTERS), metavar="LABEL:SEED")
    commands.add_parser("marks").add_argument("ours", metavar="LABEL:SEED")
    args = parser.parse_args()
    if args.command == "compare":
        print(compare(args.ours, args.theirs, args.seeds))
    elif args.command == "packet":
        write_packet(args.runs)
    elif args.command == "marks":
        show_marks(args.ours)
    else:
        if not args.m1 and not (args.port and args.model):
            parser.error("give --m1, or --port and --model")
        if family_of(args.label) != args.family:
            parser.error(f"{args.label} is a label of {family_of(args.label)}, not of {args.family}")
        ask_server(args)


if __name__ == "__main__":
    main()
