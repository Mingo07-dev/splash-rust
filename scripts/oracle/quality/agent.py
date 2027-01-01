#!/usr/bin/env python3
"""Lets a served model work on small projects by itself, and times it to the end of each.

A task is a folder of ``agent/``: ``task.md`` is what is asked, ``repo/`` the project, which the model
reads, changes and runs through tools, in a copy and in a sandbox. ``hidden_test.py``, which it never
sees, says whether the task is solved; ``solution/`` passes it (``test_agent.py``). Every task's record
goes to ``testdata/oracle/quality/<label>/agent.jsonl``; run again it does only what is missing.
Standard library only.

Usage: python3 -I scripts/oracle/quality/agent.py run glimmer-nvfp4 --family glimmer --port 8091 --model glimmer
       python3 -I scripts/oracle/quality/agent.py compare glimmer-nvfp4 nemochonk-gsq
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import sys
import tempfile
import time
import urllib.error
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import family
import sandbox
from client import RECOMMENDED, Server, record
from items import DATA
from stats import sign_test

TASKS = HERE / "agent"
MOST_TURNS = 40
MOST_SECONDS = 1800
MOST_TOKENS = 16384
COMMAND_S = 60
HIDDEN_TEST_S = 120
MOST_OUTPUT = 8000

SYSTEM = (
    "You are a coding agent working on a small project by yourself, with tools. Nobody answers questions. "
    "Paths are relative to the project's folder. Look at the project first, make the changes with the "
    "tools, and check them by running code. Python is `python3`, standard library only; there is no "
    "network. When the work is finished, answer without calling a tool, in a sentence or two."
)


def _tool(name: str, description: str, **parameters: str) -> dict:
    properties = {key: {"type": "string", "description": text} for key, text in parameters.items()}
    schema = {"type": "object", "properties": properties, "required": list(parameters)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


TOOLS = [
    _tool("read_file", "Returns the text of a file.", path="The file"),
    _tool("write_file", "Creates a file or replaces all of it.", path="The file", content="Its whole new text"),
    _tool(
        "edit_file",
        "Replaces a piece of a file's text, which must be in it exactly once.",
        path="The file",
        old="The exact text to replace",
        new="The text to put in its place",
    ),
    _tool(
        "shell",
        f"Runs a command with zsh in the project's folder, for {COMMAND_S} s at most, and returns its output.",
        command="The command",
    ),
]


class Workspace:
    """The copy of a project a model works on."""

    def __init__(self, folder: Path):
        self.folder = folder.resolve()

    def call(self, name: str, arguments: str) -> str:
        """What a tool answers; a call that is wrong is told so, as a coding agent would be."""
        tools = {"read_file": self.read, "write_file": self.write, "edit_file": self.edit, "shell": self.shell}
        if name not in tools:
            return f"error: there is no tool {name}"
        try:
            answer = tools[name](**json.loads(arguments))
        except (OSError, TypeError, ValueError) as error:
            return f"error: {error}"
        if len(answer) > MOST_OUTPUT:
            half = MOST_OUTPUT // 2
            answer = f"{answer[:half]}\n[{len(answer) - MOST_OUTPUT} characters left out]\n{answer[-half:]}"
        return answer

    def _path(self, path: str) -> Path:
        found = (self.folder / path).resolve()
        if not found.is_relative_to(self.folder):
            raise ValueError(f"{path} is outside the project")
        return found

    def read(self, path: str) -> str:
        return self._path(path).read_text(encoding="utf-8")

    def write(self, path: str, content: str) -> str:
        file = self._path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
        return "written"

    def edit(self, path: str, old: str, new: str) -> str:
        file = self._path(path)
        text = file.read_text(encoding="utf-8")
        count = text.count(old) if old else 0
        if count != 1:
            raise ValueError(f"the old text is in {path} {count} times, not once")
        file.write_text(text.replace(old, new), encoding="utf-8")
        return "edited"

    def shell(self, command: str) -> str:
        ran = sandbox.run(["/bin/zsh", "-f", "-c", command], self.folder, COMMAND_S)
        end = f"[no end after {COMMAND_S} s]" if ran.code is None else f"[exit {ran.code}]"
        return f"{ran.output}{end}"


def copy_of(task: str, folder: Path) -> Workspace:
    shutil.copytree(TASKS / task / "repo", folder, dirs_exist_ok=True)
    return Workspace(folder)


def solved(task: str, folder: Path) -> tuple[bool, str]:
    """Whether the project passes the task's hidden test, and the end of what that wrote."""
    test = folder / "hidden_test.py"
    shutil.copyfile(TASKS / task / "hidden_test.py", test)
    ran = sandbox.run([sys.executable, str(test)], folder, HIDDEN_TEST_S)
    return ran.code == 0, ran.output[-1500:]


def work(server: Server, task: str, workspace: Workspace, seed: int, clock=time.monotonic) -> dict:
    """The model's turns on ``task`` up to its last answer or a limit."""
    prompt = (TASKS / task / "task.md").read_text(encoding="utf-8")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    salt = secrets.token_hex(16)
    started, model_s, tokens, end = clock(), 0.0, 0, "turns"
    turns = 0
    while turns < MOST_TURNS:
        left = MOST_SECONDS - (clock() - started)
        if left <= 0:
            end = "time"
            break
        asked = clock()
        try:
            # One salt for the task: each turn goes on from the one before it.
            answer = record(server.post({**server.body(messages, TOOLS, "think", seed), "cache_salt": salt}, left))
        except TimeoutError:
            end = "time"
            break
        except urllib.error.HTTPError as error:
            with error:
                end = f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}"
            break
        finally:
            model_s += clock() - asked
        turns += 1
        tokens += answer["tokens"]
        turn = {"role": "assistant", "content": answer["text"], "reasoning_content": answer["reasoning"]}
        calls = [
            {"id": f"call{turns:04d}{number}", "type": "function", "function": call}
            for number, call in enumerate(answer["calls"])
        ]
        messages.append({**turn, "tool_calls": calls} if calls else turn)
        if answer["finish"] == "length":
            end = "length"
            break
        if not calls:
            end = "answer"
            break
        for call in calls:
            found = workspace.call(call["function"]["name"], call["function"]["arguments"])
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": found})
    return {
        "end": end, "turns": turns, "tokens": tokens,
        "seconds": round(clock() - started, 1), "model_seconds": round(model_s, 1), "messages": messages[1:],
    }  # fmt: skip


def names() -> list[str]:
    return sorted(path.name for path in TASKS.iterdir() if (path / "task.md").exists())


def read(label: str) -> list[dict]:
    path = DATA / label / "agent.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def run(server: Server, label: str, tasks: list[str], seeds: list[int]) -> None:
    done = {(one["id"], one["seed"]) for one in read(label)}
    path = DATA / label / "agent.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for task in tasks:
            if (task, seed) in done:
                continue
            # Also waits for an answer that a task out of time left behind.
            server.ready()
            with tempfile.TemporaryDirectory() as name:
                workspace = copy_of(task, Path(name).resolve())
                found = work(server, task, workspace, seed)
                passed, said = solved(task, workspace.folder)
            # Past a limit it is a failure, whatever it leaves.
            kept = {"id": task, "seed": seed, "solved": passed and found["end"] == "answer", "test": said, **found}
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(kept, ensure_ascii=False) + "\n")
            print(
                f"{task} {seed}: {'solved' if kept['solved'] else 'FAILED'}, {kept['end']}, {kept['turns']} turns, "
                f"{kept['tokens']} tokens, {kept['seconds']} s",
                flush=True,
            )


def compare(labels: list[str]) -> str:
    """Every task's time and end for both, the totals, and the sign test on those only one solved."""
    both = [{(one["id"], one["seed"]): one for one in read(label)} for label in labels]
    keys = sorted(both[0].keys() & both[1].keys())
    lines = [f"| Task | {labels[0]} | {labels[1]} |", "|---|---|---|"]
    for key in keys:
        cells = [f"{'yes' if one[key]['solved'] else 'no'}, {one[key]['seconds']:.0f} s" for one in both]
        lines.append(f"| {key[0]} {key[1]} | {cells[0]} | {cells[1]} |")
    for label, one in zip(labels, both):
        chosen = [one[key] for key in keys]
        right = sum(kept["solved"] for kept in chosen)
        seconds, tokens = (sum(kept[name] for kept in chosen) for name in ("seconds", "tokens"))
        speed = tokens / (sum(kept["model_seconds"] for kept in chosen) or 1)
        each = f"{seconds / right:.0f} s and {tokens / right:.0f} tokens per task solved" if right else "none solved"
        lines.append(f"\n{label}: {right}/{len(keys)} solved, {seconds / 60:.0f} min, {each}, {speed:.1f} tok/s")
    first = sum(both[0][key]["solved"] and not both[1][key]["solved"] for key in keys)
    second = sum(both[1][key]["solved"] and not both[0][key]["solved"] for key in keys)
    # One-sided, twice: either may be the better one.
    p = min(1.0, 2 * sign_test(max(first, second), min(first, second)))
    lines.append(f"\nOnly the first: {first}, only the second: {second}, p = {p:.3f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run")
    running.add_argument("label")
    family.add_arguments(running, dumps=False)
    running.add_argument("--tasks", nargs="+", default=names(), choices=names())
    running.add_argument("--seeds", type=int, nargs="+", default=[1])
    commands.add_parser("compare").add_argument("labels", nargs=2)
    args = parser.parse_args()
    if args.command == "compare":
        print(compare(args.labels))
        return
    chosen = family.resolve(args)
    server = replace(
        Server(args.port, args.model, "", chosen), settings=RECOMMENDED[chosen.name], max_tokens=MOST_TOKENS
    )
    run(server, args.label, args.tasks, args.seeds)


if __name__ == "__main__":
    main()
