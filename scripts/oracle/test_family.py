#!/usr/bin/env python3
"""Tests of the families module, without a model: python3 -I scripts/oracle/test_family.py"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import family


def _arguments(*command: str, dumps: bool = True) -> argparse.Namespace:
    parser = argparse.ArgumentParser(exit_on_error=False)
    family.add_arguments(parser, dumps)
    return parser.parse_args(command)


class FamilyTest(unittest.TestCase):
    def test_m6_is_the_default_and_keeps_its_places(self) -> None:
        args = _arguments()
        chosen = family.resolve(args)
        self.assertEqual((args.port, args.model), (8080, "local/qwen4-m6"))
        self.assertEqual(chosen.directory, family.ROOT / "testdata" / "oracle")
        self.assertIn("paperniuk-splash-1.8.2-m1", chosen.tool.parts)

    def test_glimmer_has_places_of_its_own(self) -> None:
        args = _arguments("--family", "glimmer")
        chosen = family.resolve(args)
        self.assertEqual((args.port, args.model), (8094, "local/glimmer"))
        self.assertEqual(chosen.directory, family.ROOT / "testdata" / "oracle" / "glimmer")
        self.assertIn("paperniuk-splash-1.9.1-m1.1", chosen.tool.parts)

    def test_another_qwen4_is_served_by_one_release_and_checked_by_the_other(self) -> None:
        chosen = family.resolve(_arguments("--family", "qwen4"))
        self.assertEqual(chosen.directory, family.ROOT / "testdata" / "oracle" / "qwen4")
        self.assertIn("paperniuk-splash-1.8.2-m1", chosen.tool.parts)
        self.assertEqual(chosen.metallib, family.FAMILIES["m6"].metallib)
        with mock.patch.object(family, "_variable", lambda name: Path("/r")):
            self.assertEqual(chosen.data, family.FAMILIES["glimmer"].data)

    def test_a_model_draws_among_as_many_tokens_as_it_was_made_for(self) -> None:
        self.assertEqual([family.FAMILIES[name].top_k for name in ("m6", "glimmer", "nemochonk")], [20, 64, 0])

    def test_nemochonk_is_served_by_the_engine_of_its_own(self) -> None:
        started = []

        def start(command: list[str], **_: object) -> mock.Mock:
            started.extend(command)
            return mock.Mock()

        args = _arguments("--family", "nemochonk", dumps=False)
        chosen = family.resolve(args)
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(family, "_variable", lambda name: Path(folder)),
            mock.patch.object(family, "require_no_model"),
            mock.patch.object(family, "_wait_until_ready"),
            mock.patch.object(family, "_stop"),
            mock.patch.object(family.subprocess, "Popen", side_effect=start),
            family.serve(dataclasses.replace(chosen, directory=Path(folder)), args),
        ):
            self.assertEqual(started[0], f"{folder}/.venv/bin/python3")
            self.assertIn("--language-only", started)
            self.assertNotIn("--draft-model", started)

    def test_no_dump_of_the_others_writes_over_nemochonks(self) -> None:
        with self.assertRaises(argparse.ArgumentError):
            _arguments("--family", "nemochonk")

    def test_the_key_of_llmbar_is_read_and_its_server_left_alone(self) -> None:
        settings = mock.Mock(read_text=lambda: '{"apiKey": "a-dummy"}')
        with (
            mock.patch.object(family, "SETTINGS", settings),
            mock.patch.object(family.subprocess, "Popen", side_effect=AssertionError),
            family.serve(family.FAMILIES["m6"], _arguments()) as key,
        ):
            self.assertEqual(key, "a-dummy")

    def test_given_port_and_model_stay(self) -> None:
        args = _arguments("--port", "9000", "--model", "other")
        family.resolve(args)
        self.assertEqual((args.port, args.model), (9000, "other"))

    def test_glimmer_gets_the_tag_of_its_reasoning_header_back(self) -> None:
        glimmer = family.FAMILIES["glimmer"]
        whole = " to=self<|message|>We need"
        self.assertEqual(glimmer.written(" to=selfWe need"), whole)
        self.assertEqual(glimmer.written(whole), whole)
        self.assertEqual(glimmer.written("Say to=self"), "Say to=self")

    def test_m6_text_stays_as_it_is(self) -> None:
        self.assertEqual(family.FAMILIES["m6"].written(" to=selfWe"), " to=selfWe")


class HoldsModelTest(unittest.TestCase):
    def test_programs_that_hold_a_model(self) -> None:
        for command in (
            "/r/python/bin/python3 -u /r/install/launcher.py serve --model m",
            "target/release/splash serve --port 1",
            "/r/engine-tests/teacher-logits --root r",
            "llama-server -m x.gguf",
            "/r/nemo/bin/nemo-logits a.metallib x.gguf jobs.input out",
        ):
            self.assertTrue(family._holds_model(command), command)

    def test_programs_that_only_name_one(self) -> None:
        for command in (
            "/bin/zsh -c pgrep llama-server",
            "vim teacher-logits.md",
            "target/release/splash gguf-info x.gguf",
        ):
            self.assertFalse(family._holds_model(command), command)

    def test_a_model_in_memory_is_refused(self) -> None:
        listed = mock.Mock(stdout="/bin/zsh\nllama-server -m x.gguf\n")
        with mock.patch.object(family.subprocess, "run", return_value=listed):
            self.assertRaises(SystemExit, family.require_no_model)


if __name__ == "__main__":
    unittest.main()
