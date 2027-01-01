"""Runs what a model wrote: without network, the user's files or a way to write outside one folder."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Ran:
    """How a command ended; no code when it ran out of time."""

    code: int | None
    output: str


def profile(folder: Path) -> str:
    return (
        "(version 1)(allow default)(deny network*)(deny mach-lookup)(deny appleevent-send)"
        "(deny signal)(allow signal (target same-sandbox))"
        f'(deny file-write*)(allow file-write* (subpath "{folder}") (literal "/dev/null"))'
        f'(deny file-read* (subpath "{Path.home()}"))'
    )


def run(command: list[str], folder: Path, seconds: float) -> Ran:
    """Runs ``command`` in ``folder``, the only one it may write to; stdout and stderr come together."""
    folder = folder.resolve()
    env = {
        "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
        "HOME": str(folder),
        "TMPDIR": str(folder),
        # Where zsh writes a here-document, otherwise in /tmp.
        "TMPPREFIX": str(folder / ".zsh"),
        "LANG": "en_US.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(
            ["/usr/bin/sandbox-exec", "-p", profile(folder), *command],
            cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True,
        )  # fmt: skip
        try:
            code = process.wait(seconds)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            # Also what it left in the background.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            process.wait()
        output.seek(0)
        return Ran(code, output.read().decode("utf-8", errors="replace"))
