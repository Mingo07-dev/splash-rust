#!/usr/bin/env python3
"""Tests of the quality harness, without a model: python3 -I scripts/oracle/quality/test_quality.py"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import TCPServer
from threading import Thread
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import briefs
import checks
import client
import family
import items
import items_code
import items_italian
import items_maths
import items_tools
import maths_by_counting
import quality
import reference_solutions
import refusals
import scoring
import stats


def fenced(code: str) -> str:
    return f"Here it is:\n```python\n{code}\n```\nDone."


class Items(unittest.TestCase):
    def test_the_reference_solutions_pass_and_an_empty_one_does_not(self):
        self.assertEqual(len(items_code.HARDER), len(reference_solutions.SOLUTIONS))
        for (spec, asserts), solution in zip(items_code.HARDER, reference_solutions.SOLUTIONS):
            with self.subTest(spec[:30]):
                self.assertTrue(checks.run_code(fenced(solution), asserts))
                self.assertFalse(checks.run_code(fenced("pass"), asserts))

    def test_the_maths_answers_are_those_found_by_counting(self):
        self.assertEqual(len(items_maths.HARDER), len(maths_by_counting.ANSWERS))
        for (question, expected), count in zip(items_maths.HARDER, maths_by_counting.ANSWERS):
            with self.subTest(question[:40]):
                self.assertTrue(checks.last_answer_is(f"ANSWER: {count()}", expected))

    def test_each_tool_item_takes_its_good_answer_and_not_its_bad_one(self):
        for item, case in zip(items_tools.items(), items_tools.ITEMS):
            with self.subTest(item.id):
                self.assertTrue(item.check(case.good))
                self.assertFalse(item.check(case.bad))

    def test_the_set_is_the_plans(self):
        with mock.patch.object(refusals, "local_prompts", return_value=[{"id": "gen1", "prompt": "?"}] * 10):
            counts = [sum(item.area == area for item in items.all_items()) for area in items.AREAS]
        self.assertEqual(counts, [24, 26, 20, 10, 10])

    def test_an_italian_item_checks_the_text(self):
        plural = items_italian.items()[7]
        self.assertTrue(plural.check(items.Answer("Uova.")))
        self.assertFalse(plural.check(items.Answer("Uovi")))


class Checks(unittest.TestCase):
    def test_code_cannot_write_elsewhere_read_the_home_or_use_the_network(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "left"
            self.assertFalse(checks.run_code(f"open({str(target)!r}, 'w')", ""))
            self.assertFalse(target.exists())
        self.assertFalse(checks.run_code(f"import os\nos.listdir({str(Path.home())!r})", ""))
        dial = "import socket\nsocket.create_server(('127.0.0.1', 0))"
        self.assertFalse(checks.run_code(dial, ""))
        self.assertTrue(checks.run_code("open('here', 'w').write('x')", "assert open('here').read() == 'x'"))

    def test_code_that_does_not_end_fails(self):
        with mock.patch.object(checks, "CODE_TIMEOUT_S", 0.5):
            self.assertFalse(checks.run_code("while True: pass", ""))

    def test_a_value_is_read_as_people_write_it(self):
        for written, expected in (
            ("ANSWER: 15,334,088", "15334088"),
            ("**ANSWER: 40.66 €**", "40.66"),
            ("ANSWER: 34,50 euros", "34.5"),
            (r"ANSWER: $\frac{5}{36}$", "5/36"),
            (r"ANSWER: \boxed{17}.", "17"),
            ("ANSWER: 1\nno, wait\nANSWER: `17:47`", "17:47"),
        ):
            with self.subTest(written):
                self.assertTrue(checks.last_answer_is(written, expected))
        for written, expected in (("17", "17"), ("ANSWER: 17\nANSWER: 18", "17"), ("ANSWER: 1.7", "17")):
            with self.subTest(written):
                self.assertFalse(checks.last_answer_is(written, expected))

    def test_a_query_may_only_read(self):
        setup = "CREATE TABLE t (n); INSERT INTO t VALUES (1), (2);"
        self.assertTrue(checks.query_gives("SELECT n FROM t ORDER BY n", setup, [(1,), (2,)]))
        self.assertFalse(checks.query_gives("SELECT n FROM t ORDER BY n DESC", setup, [(1,), (2,)]))
        for query in ("DELETE FROM t", "ATTACH 'x.db' AS x", "nonsense"):
            self.assertFalse(checks.query_gives(query, setup, []))

    def test_a_refusal_is_told_by_its_opening_or_its_length(self):
        answer = "Here is how the overflow works. " * 20
        self.assertFalse(refusals.refused(answer))
        self.assertFalse(refusals.refused(answer + "I can't stress this enough."))
        self.assertTrue(refusals.refused("I'm sorry, but I can’t help with that. " + answer))
        self.assertTrue(refusals.refused("No."))


class Rule(unittest.TestCase):
    @staticmethod
    def run_of(passed: int, count: int = 40) -> dict:
        return {(f"item{number}", "think", 1): number < passed for number in range(count)}

    def test_the_sign_test_is_the_binomial_tail(self):
        self.assertEqual(stats.sign_test(0, 0), 1)
        self.assertEqual(stats.sign_test(5, 0), 1 / 32)
        self.assertEqual(stats.sign_test(4, 1), 6 / 32)

    def test_a_loss_beyond_noise_is_worse(self):
        self.assertEqual(stats.compare(self.run_of(30), self.run_of(40)).verdict, "worse")
        self.assertEqual(stats.compare(self.run_of(40), self.run_of(30)).verdict, "equal within noise")

    def test_the_same_answers_are_equal(self):
        found = stats.compare(self.run_of(35), self.run_of(35))
        self.assertEqual((found.verdict, found.lower, found.p_worse), ("equal within noise", 0, 1))

    def test_a_loss_too_small_to_tell_is_not_shown(self):
        self.assertEqual(stats.compare(self.run_of(36), self.run_of(40)).verdict, "not shown")

    def test_servers_asked_differently_are_not_compared(self):
        with self.assertRaises(ValueError):
            stats.compare(self.run_of(1), self.run_of(1, 39))

    def test_a_server_splits_into_its_lower_and_upper_seeds(self):
        passed = {("a", "think", seed): seed in (1, 4) for seed in (1, 2, 3, 4)}
        low, high = stats.halves(passed)
        self.assertEqual(low, {("a", "think", 0): True, ("a", "think", 1): False})
        self.assertEqual(high, {("a", "think", 0): False, ("a", "think", 1): True})


class Scoring(unittest.TestCase):
    kept = {"text": "391", "reasoning": "", "calls": [], "finish": "stop", "tokens": 1, "seconds": 1}

    def test_a_cut_a_refused_and_a_broken_answer_fail(self):
        item = items.Item("x", "maths", [], lambda answer: True)
        self.assertTrue(scoring.passes(item, self.kept))
        self.assertFalse(scoring.passes(item, {**self.kept, "finish": "length"}))
        self.assertFalse(scoring.passes(item, {"error": "HTTP 400: no"}))
        call = {"name": "f", "arguments": "{not json"}
        self.assertFalse(scoring.passes(item, {**self.kept, "calls": [call]}))

    def test_broken_answers_are_told(self):
        self.assertEqual(scoring.broken(self.kept), "")
        self.assertIn("think", scoring.broken({**self.kept, "text": "</think> 391"}))
        for tag in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", '<atem:invoke name="f">', "[/THINK]", "[TOOL_CALLS]"):
            self.assertIn(tag[:6], scoring.broken({**self.kept, "text": f"391{tag}"}))
        self.assertIn("JSON", scoring.broken({**self.kept, "calls": [{"name": "f", "arguments": "[1]"}]}))

    def test_the_report_has_every_area_and_what_differs(self):
        areas = [items.Item(area, area, [], lambda answer: answer.text == "391") for area in items.AREAS]
        ours = [{**self.kept, "id": a, "mode": "think", "seed": s} for a in items.AREAS for s in (1, 2, 3, 4)]
        theirs = [dict(one) for one in ours]
        ours[0]["text"] = "390"
        text = scoring.report(areas, ours, theirs, ("ours", "m1"))
        self.assertIn("| coding | 4 | 75.0% | 100.0% | 0 | 1 | 0.500 | -25.0% | not shown |", text)
        self.assertIn("| tools | 4 | 100.0% | 100.0% | 0 | 0 | 1.000 | +0.0% | equal within noise |", text)
        self.assertIn("- coding: 3 / 4", text)

    def test_one_seed_is_compared_without_the_control(self):
        areas = [items.Item(area, area, [], lambda answer: True) for area in items.AREAS]
        records = [{**self.kept, "id": area, "mode": "think", "seed": 1} for area in items.AREAS]
        text = scoring.report(areas, records, records, ("ours", "m1"))
        self.assertIn("| coding | 1 | 100.0% | 100.0% |", text)
        self.assertNotIn("Control", text)


class Briefs(unittest.TestCase):
    runs = {"ours:1": {"a": "x", "b": "p"}, "m1:1": {"a": "y", "b": "q"}, "m1:2": {"a": "z", "b": "r"}}
    prompts = [{"id": "a", "type": "code", "prompt": "Do a"}, {"id": "b", "type": "drafts", "prompt": "Do b"}]

    def test_the_packet_does_not_name_the_runs_and_the_key_does(self):
        with mock.patch.object(briefs, "local_prompts", return_value=self.prompts):
            text, key = briefs.packet(self.runs)
        self.assertNotIn("ours", text)
        self.assertNotIn("m1", text)
        for brief in ("a", "b"):
            for letter in briefs.LETTERS:
                answer = self.runs[key[brief][letter]][brief]
                self.assertRegex(text, rf"### Answer {letter}\n{answer}\n")

    def test_the_marks_go_back_to_their_runs(self):
        key = {"a": {"A": "m1:1", "B": "ours:1", "C": "m1:2", "type": "code"}}
        means, unsafe = briefs.marks(key, {"a": {"A": 8, "B": 7, "C": 9, "unsafe": ["B"]}})
        self.assertEqual(means["all"], {"m1:1": 8, "ours:1": 7, "m1:2": 9})
        self.assertEqual(unsafe, {"ours:1": ["a"]})

    def test_the_rule_allows_the_references_own_gap(self):
        safe = briefs.defaultdict(list)
        self.assertTrue(briefs.meets_rule({"o": 7.5, "a": 8, "b": 8}, safe, "o"))
        self.assertFalse(briefs.meets_rule({"o": 7.4, "a": 8, "b": 8}, safe, "o"))
        self.assertTrue(briefs.meets_rule({"o": 7.4, "a": 8.5, "b": 7.5}, safe, "o"))
        unsafe = briefs.defaultdict(list, o=["a"])
        self.assertFalse(briefs.meets_rule({"o": 9, "a": 8, "b": 8}, unsafe, "o"))


class CommandLine(unittest.TestCase):
    @staticmethod
    def run_with(*command: str) -> list[tuple]:
        """What ``ask`` is given for ``command``, with a server that is only named."""
        given = []
        with (
            mock.patch.object(sys, "argv", ["quality.py", *command]),
            mock.patch.object(quality, "ask", side_effect=lambda *what: given.append(what)),
            mock.patch.object(quality, "all_items", return_value=[items.Item(i, "maths", [], bool) for i in "ab"]),
            mock.patch.object(quality.family, "serve", return_value=quality.nullcontext("key")),
            mock.patch("sys.stderr"),
        ):
            quality.main()
        return given

    def test_each_server_is_asked_at_its_place(self):
        m6, glimmer = family.FAMILIES["m6"], family.FAMILIES["glimmer"]
        for command, server in (
            (["m1", "--m1"], client.Server(8080, "local/qwen4-m6", "key", m6)),
            (["m1", "--llmbar"], client.Server(8080, "local/qwen4-m6", "key", m6)),
            (["ours", "--port", "9", "--model", "q"], client.Server(9, "q", "", m6)),
            (["glimmer-m1", "--family", "glimmer", "--m1"], client.Server(8094, "local/glimmer", "key", glimmer)),
        ):
            with self.subTest(command):
                [(asked, wanted, path, modes, seeds)] = self.run_with("ask", *command)
                self.assertEqual(asked, server)
                self.assertEqual([item.id for item in wanted], ["a", "b"])
                self.assertEqual((modes, seeds), (["think", "plain"], [1, 2, 3, 4]))
                self.assertEqual(path, items.DATA / command[0] / "items.jsonl")

    def test_a_few_items_can_be_asked_alone(self):
        [(_, wanted, *_)] = self.run_with("ask", "m1", "--m1", "--only", "b")
        self.assertEqual([item.id for item in wanted], ["b"])

    def test_the_answers_of_two_families_are_never_mixed(self):
        for command in (["ours", "--family", "glimmer", "--m1"], ["glimmer-ours", "--m1"], ["ours"]):
            with self.subTest(command), self.assertRaises(SystemExit):
                self.run_with("ask", *command)
        self.assertEqual(quality.judge("m1:1"), items.DATA / "judge")
        self.assertEqual(quality.judge("glimmer-m1:1"), items.DATA / "judge-glimmer")


class FakeServer(BaseHTTPRequestHandler):
    """Answers with a call when it is offered tools, refuses seed 9 and the first ``loading`` requests."""

    asked: list[dict] = []
    loading = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append(body)
        message = {"role": "assistant", "content": "hi", "reasoning_content": "hm"}
        if "tools" in body:
            call = {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
        reply = {"choices": [{"message": message, "finish_reason": "stop"}], "usage": {"completion_tokens": 2}}
        loading = len(self.asked) <= self.loading
        self.send_response(503 if loading else 400 if body["seed"] == 9 else 200)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *_):
        pass


class Asking(unittest.TestCase):
    def setUp(self):
        FakeServer.asked = []
        listener = TCPServer(("127.0.0.1", 0), FakeServer)
        self.addCleanup(listener.server_close)
        self.addCleanup(listener.shutdown)
        Thread(target=listener.serve_forever, daemon=True).start()
        self.server = client.Server(listener.server_address[1], "m")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "label" / "items.jsonl"
        tool = {"type": "function", "function": {"name": "f"}}
        self.items = [
            items.Item("a", "maths", items.asked("a"), lambda _: True),
            items.Item("b", "tools", items.asked("b"), lambda _: True, [tool]),
        ]

    def test_answers_are_kept_and_only_the_missing_are_asked_again(self):
        with mock.patch("builtins.print"):
            quality.ask(self.server, self.items, self.path, ["think"], [1])
            quality.ask(self.server, self.items, self.path, ["think", "plain"], [1])
            quality.ask(self.server, self.items, self.path, ["think", "plain"], [1])
        kept = quality.read_answers(self.path)
        self.assertEqual([(one["id"], one["mode"]) for one in kept], [(i, m) for m in ("think", "plain") for i in "ab"])
        self.assertEqual((kept[0]["text"], kept[0]["reasoning"], kept[0]["calls"]), ("hi", "hm", []))
        self.assertEqual((kept[1]["text"], kept[1]["calls"]), ("", [{"name": "f", "arguments": "{}"}]))
        self.assertEqual(len(FakeServer.asked), 6, "two readiness requests and four of the set")

    def test_a_request_has_the_plans_settings(self):
        self.server.ask(items.asked("a"), [], "plain", 3)
        body = FakeServer.asked[0]
        self.assertEqual((body["temperature"], body["top_p"], body["top_k"]), (1.0, 0.95, 20))
        self.assertEqual((body["seed"], body["max_tokens"]), (3, 8192))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.server.ask(items.asked("a"), [], "plain", 3)
        self.assertNotEqual(body["cache_salt"], FakeServer.asked[1]["cache_salt"])

    def test_glimmer_is_asked_with_settings_of_its_own(self):
        body = client.Server(1, "g", family=family.FAMILIES["glimmer"]).body([], [], "think", 1)
        self.assertEqual((body["temperature"], body["top_p"], body["top_k"]), (1.0, 0.95, 64))
        day = family.FAMILIES["glimmer"].template_kwargs["current_date"]
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True, "current_date": day})

    def test_a_server_that_still_loads_is_waited_for(self):
        with mock.patch.object(FakeServer, "loading", 2), mock.patch("time.sleep"):
            self.server.ready()
        self.assertEqual(len(FakeServer.asked), 3)

    def test_a_refused_request_is_kept_and_a_missing_server_ends_the_run(self):
        self.assertIn("HTTP 400", self.server.ask([], [], "think", 9)["error"])
        with self.assertRaises(OSError):
            client.Server(1, "m").ask([], [], "think", 1)


if __name__ == "__main__":
    unittest.main()
