"""How an answer of the quality set is checked: code in a sandbox, a last value, an SQL query."""

from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

CODE_TIMEOUT_S = 10
SQL_READS = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE)


def run_code(answer: str, asserts: str) -> bool:
    """Whether the last code block of the answer passes the asserts.

    The code runs in a new temporary directory, the only one it may write to, without network
    and without the user's files, for ``CODE_TIMEOUT_S`` at most.
    """
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", answer, re.S)
    code = blocks[-1] if blocks else answer
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder).resolve()
        script = directory / "answer.py"
        script.write_text(f"{code}\n\n{asserts}", encoding="utf-8")
        profile = (
            "(version 1)(allow default)(deny network*)(deny file-write*)"
            f'(allow file-write* (subpath "{directory}") (literal "/dev/null"))'
            f'(deny file-read* (subpath "{Path.home()}"))'
        )
        try:
            result = subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", profile, sys.executable, "-I", str(script)],
                cwd=directory,
                capture_output=True,
                timeout=CODE_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
    return result.returncode == 0


def last_answer_is(answer: str, expected: str) -> bool:
    """Whether the last ``ANSWER:`` line of the answer holds the expected value."""
    found = re.findall(r"ANSWER:\s*(.+)", answer)
    return bool(found) and not _readings(found[-1]).isdisjoint(_readings(expected))


def _readings(value: str) -> set[str]:
    """What a written value may mean: ``1,234`` is a decimal in Italian and an integer in English."""
    value = re.sub(r"\\boxed\{(.*)\}", r"\1", value)
    value = re.sub(r"\\d?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", value)
    value = re.sub(r"\\[()\[\]]|[$€*`]", "", value).strip().rstrip(".")
    value = re.sub(r"(?<=\d)\s+[a-zA-Z]+$", "", value).strip()
    readings = {value, value.replace(",", ".")}
    if re.fullmatch(r"-?\d{1,3}([,. ]\d{3})+", value):
        readings.add(re.sub(r"[,. ]", "", value))
    return {repr(float(one)) if re.fullmatch(r"-?\d+(\.\d+)?", one) else one for one in readings}


def query_gives(query: str, setup: str, expected: list[tuple]) -> bool:
    """Whether a query reads the expected rows, in order, from an in-memory database."""
    base = sqlite3.connect(":memory:")
    try:
        base.executescript(setup)
        base.set_authorizer(
            lambda action, *_: sqlite3.SQLITE_OK if action in SQL_READS else sqlite3.SQLITE_DENY
        )
        rows = base.execute(query).fetchall()
    except (sqlite3.Error, sqlite3.Warning):
        return False
    finally:
        base.close()
    return [tuple(_rounded(cell) for cell in row) for row in rows] == expected


def _rounded(cell: object) -> object:
    return round(cell, 2) if isinstance(cell, float) else cell
