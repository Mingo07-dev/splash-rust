#!/usr/bin/env python3
"""Compare the answers of ``splash serve`` with splash-m1's: coding, maths, tool calls, refusals.

``ask`` puts the set to one server (ours, or splash-m1 behind LLMBar) and keeps its answers in
``testdata/oracle/quality/<label>/``; run again it asks only what is missing. ``compare`` checks
two sets of answers and prints the comparison. ``packet`` and ``marks`` do the same for the briefs
that a blind judge reads. One server in memory at a time, on AC power. Standard library only.

Usage: python3 -I scripts/oracle/quality/quality.py ask ours --port 8091 --model qwen4-m6
       python3 -I scripts/oracle/quality/quality.py ask m1 --llmbar
       python3 -I scripts/oracle/quality/quality.py compare ours m1 [--seeds 5 6 7 8]
       python3 -I scripts/oracle/quality/quality.py ask ours --port 8091 --model qwen4-m6 --briefs --seeds 1
       python3 -I scripts/oracle/quality/quality.py packet ours:1 m1:1 m1:2
       python3 -I scripts/oracle/quality/quality.py marks ours:1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import briefs
from client import MODES, Server
from items import DATA, Item, all_items
from scoring import broken, report

SEEDS = [1, 2, 3, 4]
JUDGE = DATA / "judge"


def answers_file(label: str, name: str) -> Path:
    return DATA / label / f"{name}.jsonl"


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
    (JUDGE / "packet").mkdir(parents=True, exist_ok=True)
    (JUDGE / "packet" / "packet.md").write_text(text, encoding="utf-8")
    (JUDGE / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")


def show_marks(ours: str) -> None:
    means, unsafe = briefs.marks(briefs.read(JUDGE / "key.json"), briefs.read(JUDGE / "packet" / "verdict.json"))
    for kind, runs in means.items():
        print(kind, "  ".join(f"{run} {mean:.2f}" for run, mean in sorted(runs.items())))
    print("unsafe:", dict(unsafe) or "none")
    print("rule met" if briefs.meets_rule(means["all"], unsafe, ours) else "rule NOT met")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    asking = commands.add_parser("ask")
    asking.add_argument("label")
    asking.add_argument("--llmbar", action="store_true", help="splash-m1 behind LLMBar")
    asking.add_argument("--port", type=int)
    asking.add_argument("--model")
    asking.add_argument("--briefs", action="store_true", help="the judged briefs, thinking, not the set")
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
        if not args.llmbar and not (args.port and args.model):
            parser.error("give --llmbar, or --port and --model")
        server = Server.llmbar() if args.llmbar else Server(args.port, args.model)
        if args.briefs:
            ask(server, briefs.items(), answers_file(args.label, "briefs"), ["think"], args.seeds)
        else:
            ask(server, all_items(), answers_file(args.label, "items"), list(MODES), args.seeds)


if __name__ == "__main__":
    main()
