"""The model families the oracle dumps know: where each one's engine and references are.

M6 is asked through LLMBar, whose model must be up, and keeps splash-m1 1.8.2-m1's tool. Muse
Glimmer has no place in LLMBar: ``serve`` starts splash-m1 1.9.1-m1.1 for it with a home of
its own and stops it at the end. So it does for Qwen4 files but M6's texts (``qwen4``), with
``SPLASH_RUST_M6_GGUF``, ``SPLASH_RUST_DRAFT`` and ``SPLASH_RUST_M6_MMPROJ``. Glimmer's files
are named by three variables:
``SPLASH_RUST_GLIMMER_GGUF``, ``SPLASH_RUST_GLIMMER_DRAFT`` (a folder) and
``SPLASH_RUST_M1_191``, the folder that holds the unpacked 1.9.1-m1.1 release (its ``home``
is made there); a fourth, ``SPLASH_RUST_GLIMMER_MMPROJ``, names the vision projector, for the
dumps that send pictures. NemoChonk is run by iansltx's engine alone: its folder, built, is in
``SPLASH_RUST_NEMO_ENGINE`` and the model in ``SPLASH_RUST_NEMO_GGUF``; ``serve`` starts it too,
while its references are ``dump_nemo.py``'s.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Of another file of a family than the usual one, a folder of their own.
ORACLE = Path(os.environ.get("SPLASH_RUST_ORACLE") or ROOT / "testdata" / "oracle").absolute()
SUPPORT = Path("Library") / "Application Support"
SETTINGS = Path.home() / SUPPORT / "LLMBar" / "settings.json"
PIN_182 = "1.8.2-m1"
RELEASE_191 = "splash-1.9.1-m1.1-arm64-macos26"
START_TIMEOUT_S = 600
STOP_TIMEOUT_S = 60


@dataclass(frozen=True)
class Family:
    """What differs between the families in the dumps."""

    name: str
    # Folder of its references; the haystack of the long ones is shared.
    directory: Path
    # The pin its teacher-logits tool is built from, if it has one.
    pin: str | None
    port: int
    model: str
    gguf_variable: str
    # Of the model's sampling defaults, the one the families do not share.
    top_k: int
    # Template variables sent with every chat, besides the case's own.
    template_kwargs: dict[str, str] = field(default_factory=dict)
    # What a reasoning answer begins with: its text, then the tag that ends it, which the
    # server leaves out of a completion's text.
    reasoning_header: tuple[str, str] | None = None
    # What names its draft and its vision projector, if ``serve`` starts splash-m1 for it.
    draft_variable: str = ""
    mmproj_variable: str = ""

    def written(self, text: str) -> str:
        """``text`` of a completion with the header's tag back where the model wrote it."""
        if self.reasoning_header is None:
            return text
        opening, tag = self.reasoning_header
        if not text.startswith(opening) or text.startswith(opening + tag):
            return text
        return opening + tag + text[len(opening) :]

    @property
    def tool(self) -> Path:
        clone = ROOT / "reference" / f"paperniuk-splash-{self.pin}"
        return clone / "build" / "engine-tests" / "teacher-logits"

    @property
    def metallib(self) -> Path:
        if self.pin == PIN_182:
            engine = Path.home() / SUPPORT / "Splash-M1" / "current" / "engine"
        else:
            engine = _folder_191() / RELEASE_191 / "engine"
        return engine / "splash.metallib"

    @property
    def data(self) -> Path:
        """Splash's data folder, which holds the model roots."""
        if self.name == "m6":
            return Path(os.environ.get("SPLASH_DATA_DIR") or Path.home() / SUPPORT / "Splash")
        return _folder_191() / "home" / SUPPORT / "Splash"


FAMILIES = {
    "m6": Family("m6", ORACLE, PIN_182, 8080, "local/qwen4-m6", "SPLASH_RUST_M6_GGUF", 20),
    "glimmer": Family(
        "glimmer",
        ORACLE / "glimmer",
        "1.9.1-m1.1",
        8094,
        "local/glimmer",
        "SPLASH_RUST_GLIMMER_GGUF",
        64,
        # Its template writes the day's date otherwise.
        {"current_date": "2026-12-27"},
        (" to=self", "<|message|>"),
        "SPLASH_RUST_GLIMMER_DRAFT",
        "SPLASH_RUST_GLIMMER_MMPROJ",
    ),
    # Any file of the family; M6's texts are ``m6``'s. Served by 1.9.1-m1.1, but its logits are
    # 1.8.2-m1's, which our kernels follow: 1.9.1 rounds this graph otherwise.
    "qwen4": Family(
        "qwen4",
        ORACLE / "qwen4",
        PIN_182,
        8096,
        "local/qwen4",
        "SPLASH_RUST_M6_GGUF",
        20,
        draft_variable="SPLASH_RUST_DRAFT",
        mmproj_variable="SPLASH_RUST_M6_MMPROJ",
    ),
    "nemochonk": Family(
        "nemochonk", ORACLE / "nemo", None, 8095, "local/nemochonk", "SPLASH_RUST_NEMO_GGUF", 0
    ),
}


def add_arguments(parser: argparse.ArgumentParser, dumps: bool = True) -> None:
    """The options that say which server is asked.

    One that ``dumps`` references is not for a family with a dump of its own."""
    known = [name for name, family in FAMILIES.items() if family.pin or not dumps]
    parser.add_argument("--family", choices=sorted(known), default="m6")
    parser.add_argument("--port", type=int, help="default: the family's")
    parser.add_argument("--model", type=str, help="default: the family's")


def resolve(args: argparse.Namespace) -> Family:
    """The family of ``args``, whose port and model it fills in."""
    family = FAMILIES[args.family]
    args.port = args.port or family.port
    args.model = args.model or family.model
    return family


def _variable(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"error: set {name}")
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"error: {name} does not exist: {path}")
    return path


def _folder_191() -> Path:
    return _variable("SPLASH_RUST_M1_191")


def _holds_model(command: str) -> bool:
    """Whether a process's command line is a program that holds a model."""
    program, *arguments = command.split()
    name = Path(program).name
    if name.startswith("python"):
        return any(part.endswith("install/launcher.py") for part in arguments[:4])
    if name == "splash":
        return bool({"serve", "generate"} & set(arguments[:1]))
    return name in {"llama-server", "nemo-logits", "teacher-logits"}


def require_no_model() -> None:
    """Refuses to go on while another program holds a model: two do not fit in memory."""
    listed = subprocess.run(
        ["ps", "-axo", "args="], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    found = [line[:200] for line in listed if line.strip() and _holds_model(line)]
    if found:
        raise SystemExit("error: another model is in memory, stop it first:\n" + "\n".join(found))


@contextmanager
def serve(family: Family, args: argparse.Namespace, pictures: bool = False) -> Iterator[str]:
    """The API key of the family's server, which runs while the block does.

    With ``pictures``, splash-m1's takes them too."""
    if family.name == "m6":
        yield json.loads(SETTINGS.read_text())["apiKey"]
        return
    require_no_model()
    if family.name == "nemochonk":
        folder = _variable("SPLASH_RUST_NEMO_ENGINE")
        launcher = [folder / ".venv" / "bin" / "python3", "-u", folder / "install" / "launcher.py"]
        # As ours when a request names no effort; the engine would think at the least.
        parts = ["--language-only", "--default-reasoning-effort", "high"]
    else:
        folder = _folder_191()
        release = folder / RELEASE_191
        launcher = [release / "python" / "bin" / "python3", "-u", release / "install" / "launcher.py"]
        eyes = ["--mmproj", _variable(family.mmproj_variable)] if pictures else ["--language-only"]
        parts = ["--draft-model", _variable(family.draft_variable), *eyes]
    home = folder / "home"
    home.mkdir(exist_ok=True)
    command = [
        *launcher, "serve", "--model", family.model, "--served-model-name", args.model,
        "--model-dir", _variable(family.gguf_variable), *parts,
        "--offline", "--disable-ane", "--max-context", "128K",
        "--max-cache-disk", "0", "--verify-rows", "all", "--kv-format", "bf16",
        "--port", str(args.port),
    ]  # fmt: skip
    env = dict(os.environ, HOME=str(home), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    family.directory.mkdir(parents=True, exist_ok=True)
    log_path = family.directory / "server.log"
    with log_path.open("w") as log:
        server = subprocess.Popen(
            [str(part) for part in command],
            stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )  # fmt: skip
        try:
            _wait_until_ready(server, args.port, log_path)
            # Started without a key, it ignores the one it is sent.
            yield "none"
        finally:
            _stop(server)


def _wait_until_ready(server: subprocess.Popen, port: int, log: Path) -> None:
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"error: the server exited, see {log.relative_to(ROOT)}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2).close()
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(1)
    raise SystemExit(f"error: the server is not ready after {START_TIMEOUT_S} s")


def _stop(server: subprocess.Popen) -> None:
    if server.poll() is None:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass
    try:
        # What is left of its own process group.
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
