#!/usr/bin/env python3
"""Tests of the agent tasks: each fails as it is given and passes with its solution, and the loop's rules.

Usage: python3 -I scripts/oracle/quality/test_agent.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import agent
import client
import family
import sandbox


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()


class Tasks(Folder):
    def test_there_are_twelve(self):
        self.assertEqual(len(agent.names()), 12)

    def test_each_fails_as_given_and_passes_with_its_solution(self):
        for task in agent.names():
            with self.subTest(task):
                given, done = self.folder / task / "given", self.folder / task / "done"
                with mock.patch.object(agent, "HIDDEN_TEST_S", 15):
                    self.assertFalse(agent.solved(task, agent.copy_of(task, given).folder)[0])
                agent.copy_of(task, done)
                shutil.copytree(agent.TASKS / task / "solution", done, dirs_exist_ok=True)
                passed, said = agent.solved(task, done)
                self.assertTrue(passed, said)


class Sandbox(Folder):
    def shell(self, command: str) -> sandbox.Ran:
        return sandbox.run(["/bin/zsh", "-f", "-c", command], self.folder, 5)

    def test_it_runs_and_writes_in_its_folder(self):
        self.assertEqual(self.shell("echo hi > a && cat a && python3 -c 'print(1+1)'"), sandbox.Ran(0, "hi\n2\n"))
        self.assertEqual(self.shell("cat <<E\nhere\nE\nls -A"), sandbox.Ran(0, "here\na\n"))

    def test_it_keeps_out_of_everything_else(self):
        outside = self.folder.parent / f"{self.folder.name}-outside"
        for command in (
            f"echo x > {outside}",
            f"ls {Path.home()}",
            f"cat {agent.TASKS / 'toc' / 'hidden_test.py'}",
            "python3 -c \"import socket; socket.create_connection(('127.0.0.1', 80))\"",
            "open -a Calculator",
        ):
            self.assertNotEqual(self.shell(command).code, 0, command)
        self.assertFalse(outside.exists())

    def test_what_does_not_end_is_stopped(self):
        with mock.patch.object(agent, "COMMAND_S", 0.3):
            self.assertIn("no end", agent.Workspace(self.folder).shell("echo so; sleep 60"))


class Tools(Folder):
    def call(self, name: str, **arguments) -> str:
        return agent.Workspace(self.folder).call(name, json.dumps(arguments))

    def test_files_are_written_read_and_edited(self):
        self.call("write_file", path="a/b.txt", content="one two one")
        self.assertEqual(self.call("read_file", path="a/b.txt"), "one two one")
        self.assertIn("2 times", self.call("edit_file", path="a/b.txt", old="one", new="1"))
        self.assertEqual(self.call("edit_file", path="a/b.txt", old="two", new="2"), "edited")
        self.assertEqual(self.call("read_file", path="a/b.txt"), "one 2 one")

    def test_a_wrong_call_is_answered_with_an_error(self):
        for name, arguments in (("fly", {}), ("read_file", {"path": "../x"}), ("read_file", {"path": "no"}), ("shell", {"cmd": "ls"})):
            self.assertTrue(self.call(name, **arguments).startswith("error: "), name)
        self.assertTrue(agent.Workspace(self.folder).call("shell", "{").startswith("error: "))

    def test_long_output_is_cut_in_the_middle(self):
        found = self.call("shell", command="python3 -c \"print('a' * 9000 + 'b' * 9000)\"")
        self.assertLess(len(found), agent.MOST_OUTPUT + 100)
        self.assertTrue(found.startswith("a") and found.endswith("b\n[exit 0]"))


class FakeModel:
    """Answers with what it is given, in order."""

    def __init__(self, *answers: dict):
        self.answers, self.asked = list(answers), []
        self.body = client.Server(1, "m", family=family.FAMILIES["glimmer"]).body

    def ready(self):
        pass

    def post(self, body: dict, _seconds: float) -> dict:
        self.asked.append(json.loads(json.dumps(body)))
        answer = self.answers.pop(0)
        message = {"content": answer.get("text", ""), "reasoning_content": "hm"}
        if "call" in answer:
            name, arguments = answer["call"]
            message["tool_calls"] = [{"function": {"name": name, "arguments": json.dumps(arguments)}}]
        choice = {"message": message, "finish_reason": answer.get("finish", "stop")}
        return {"choices": [choice], "usage": {"completion_tokens": 5}}


class Loop(Folder):
    def test_a_task_is_worked_on_kept_and_not_done_twice(self):
        fixed = (agent.TASKS / "ttl-cache" / "solution" / "cache.py").read_text()
        model = FakeModel({"call": ("write_file", {"path": "cache.py", "content": fixed})}, {"text": "done"})
        with mock.patch.object(agent, "DATA", self.folder), mock.patch("builtins.print"):
            agent.run(model, "glimmer-x", ["ttl-cache"], [1])
            agent.run(model, "glimmer-x", ["ttl-cache"], [1])
            (kept,) = agent.read("glimmer-x")
            self.assertIn("1/1 solved", agent.compare(["glimmer-x", "glimmer-x"]))
        self.assertEqual((kept["solved"], kept["end"], kept["turns"], kept["tokens"]), (True, "answer", 2, 10))
        first, second = model.asked
        self.assertEqual(first["cache_salt"], second["cache_salt"])
        turn, result = second["messages"][2:]
        self.assertEqual((turn["reasoning_content"], result["content"]), ("hm", "written"))
        self.assertEqual(turn["tool_calls"][0]["id"], result["tool_call_id"])

    def test_the_limits_end_a_task(self):
        listing = {"call": ("shell", {"command": "true"})}
        workspace = agent.Workspace(self.folder)
        with mock.patch.object(agent, "MOST_TURNS", 3):
            self.assertEqual(agent.work(FakeModel(*[listing] * 3), "toc", workspace, 1)["end"], "turns")
        cut = {"text": "x", "finish": "length"}
        self.assertEqual(agent.work(FakeModel(cut), "toc", workspace, 1)["end"], "length")
        times = iter(range(0, 100_000, 700))
        late = agent.work(FakeModel(*[listing] * 9), "toc", workspace, 1, clock=lambda: next(times))
        self.assertEqual(late["end"], "time")

    def test_the_cards_settings_take_the_place_of_the_others(self):
        chosen = client.RECOMMENDED["nemochonk"]
        server = client.Server(1, "m", family=family.FAMILIES["nemochonk"], settings=chosen, max_tokens=9)
        body = server.body([], [], "think", 1)
        self.assertEqual((body["min_p"], body["top_p"], body["max_tokens"]), (0.005, 1.0, 9))
        self.assertNotIn("top_k", body)


if __name__ == "__main__":
    unittest.main()
