#!/usr/bin/env python3
"""References of a family's image input, from splash-m1 1.9.1-m1.1: Muse Glimmer's, or with
``--family qwen4`` that of Qwen4-35B-A3B, asked of M6. ``--family nemochonk`` has ``pixels``
alone: splash-m1 does not know the model, so ``nemo_pictures.py`` prepares its pictures.

``pixels`` prepares every picture of ``make_pictures.py`` (its ``--out`` is the family's folder)
with the release's own ``server/images.py`` and writes, beside the pictures:

- ``cases.json``: each case's grid, tokens and digest, or its error text;
- ``pixels/<name>.bin``: the RGB bytes of each accepted picture, NemoChonk's in fp32;
- ``decoded/<name>.bin``: those of the generated JPEGs before any resize;
- ``shapes.json``: the grid of a sweep of shapes, under several budgets.

Run with the release's own Python, which holds its Pillow:
``$SPLASH_RUST_M1_191/<release>/python/bin/python3 -I -B scripts/oracle/dump_vision.py pixels``.

``answers`` starts splash-m1 1.9.1-m1.1 with the projector (``family.py``; no other model in
memory) and asks it the questions about the pictures, at temperature 0. It writes

- ``prompts.json``: each case's messages, its prompt's text and its ids, with the pictures'
  spans, their pads as many as the server counts;
- ``answers.json``: each case's answer, its ids and whether a second run gave it too;
- ``errors.json``: the status and message of each request the server refuses.

``times`` asks for the first token after pictures of 77 to 4,096 tokens, a new prompt each time,
and prints how long it took: of splash-m1, or of the running server that ``--port`` and
``--model`` name.

A message of ``prompts.json`` names a picture as ``{"picture": <name>}`` among its parts.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
import secrets
import struct
import sys
import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import family
import nemo_pictures


@dataclass(frozen=True)
class Eyes:
    """How a family's pictures are prepared and stand in a prompt."""

    # What makes a prepared picture of the release's ``server.images`` and a file.
    prepare: Callable
    # Rows and columns of tokens for a height, a width and a pixel cap; None if refused.
    grid: Callable
    # Of splash-m1's prompts, which NemoChonk has none of.
    pad: int
    # The ids before and after a picture's pads that the template does not write itself.
    around: tuple[list[int], list[int]]


def grid_of_glimmer(images, height: int, width: int, budget: int):
    return images.nearest_grid(height, width, images.MUSE_FACTOR, images.max_patches(budget) // 4)


def grid_of_qwen4(images, height: int, width: int, budget: int):
    try:
        size = images.smart_resize(height, width, budget)
    except images.ImageError:
        return None
    return tuple(side // images.FACTOR for side in size)


EYES = {
    "glimmer": Eyes(
        lambda images, file: images.prepare_muse(file), grid_of_glimmer, 200092, ([200080], [200081])
    ),
    "qwen4": Eyes(lambda images, file: images.prepare(file), grid_of_qwen4, 248056, ([], [])),
    "nemochonk": Eyes(
        nemo_pictures.prepare, lambda _, *shape: nemo_pictures.grid(*shape), 10, ([], [13])
    ),
}
# Of the family that is asked for; ``main`` sets them.
FAMILY = family.FAMILIES["glimmer"]
SIGHT = EYES["glimmer"]
OUT = FAMILY.directory / "vision"
SHAPES = 5000
TIMED = ["", "grey", "photo420", "over"]
BUDGETS = [65_536, 262_144, 1_048_576, 4_194_304]


def upstream_images():
    """The release's ``server.images``."""
    release = family._folder_191() / family.RELEASE_191
    sys.path.insert(0, str(release))
    from server import images

    return images


def payload_url(case: dict) -> str:
    """The URL of a refused case that has no file."""
    if "url" in case:
        return case["url"]
    text = base64.b64encode(bytes(case["zeros"])).decode() if "zeros" in case else (
        "A" * case["letters"])  # fmt: skip
    return "data:image/png;base64," + text


def outcome(images, payload: bytes):
    try:
        return SIGHT.prepare(images, payload)
    except images.ImageError as error:
        return str(error)


def prepare_case(images, case: dict) -> dict:
    """What upstream makes of one picture, its pixels written beside."""
    if "file" in case:
        prepared = outcome(images, (OUT / case["file"]).read_bytes())
    else:
        try:
            prepared = outcome(images, images.decode_data_url(payload_url(case)))
        except images.ImageError as error:
            prepared = str(error)
    if isinstance(prepared, str):
        return case | {"error": prepared}
    path = f"pixels/{case['name']}.bin"
    (OUT / path).write_bytes(prepared.pixels)
    grid = [prepared.grid_height, prepared.grid_width]
    return case | {
        "grid": grid,
        "tokens": prepared.tokens,
        "digest": struct.pack("<QQ", prepared.digest_lo, prepared.digest_hi).hex(),
        "pixels": path,
    }


def write_decoded(case: dict) -> None:
    """A JPEG's samples as its decoder gives them, in RGB."""
    from PIL import Image

    decoded = Image.open(io.BytesIO((OUT / case["file"]).read_bytes())).convert("RGB")
    (OUT / "decoded" / f"{case['name']}.bin").write_bytes(decoded.tobytes())


def shapes(images) -> list[list]:
    """``[height, width, budget, rows, columns]``, the last two null for a refused strip."""
    rng = random.Random(99)
    sizes = [(10, 10), (42, 42), (301, 205), (280, 196), (40, 2800), (2800, 40), (2000, 2400),
             (3000, 3000), (1, 57344), (57344, 1), (1, 57345), (1, 200000), (1, 1)]  # fmt: skip
    while len(sizes) < SHAPES:
        kind = rng.random()
        if kind < 0.4:
            sizes.append((rng.randrange(1, 400), rng.randrange(1, 400)))
        elif kind < 0.6:
            side = rng.randrange(1, 4000)
            sizes.append((side, side))
        elif kind < 0.9:
            sizes.append((rng.randrange(1, 6000), rng.randrange(1, 6000)))
        else:
            sizes.append((rng.randrange(1, 60), rng.randrange(1000, 250000))[:: rng.choice([1, -1])])
    found = []
    for at, (height, width) in enumerate(sizes):
        budget = BUDGETS[-1] if at % 3 else rng.choice(BUDGETS)
        grid = SIGHT.grid(images, height, width, budget)
        found.append([height, width, budget, *(grid or (None, None))])
    return found


def dump_pixels() -> None:
    images = upstream_images()
    listed = json.loads((OUT / "pictures.json").read_text())
    for folder in ("pixels", "decoded"):
        (OUT / folder).mkdir(exist_ok=True)
    cases = {
        key: [prepare_case(images, case) for case in listed[key]]
        for key in ("pictures", "sweep", "refused")
    }
    for case in listed["sweep"]:
        write_decoded(case)
    (OUT / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    (OUT / "shapes.json").write_text(json.dumps(shapes(images), separators=(",", ":")) + "\n")
    everything = [case for group in cases.values() for case in group]
    summary = hashlib.sha256(json.dumps(everything, sort_keys=True).encode()).hexdigest()
    accepted = sum("error" not in case for case in everything)
    print(f"{len(everything)} cases, {accepted} accepted, digest of all {summary[:16]}")


MIMES = {".png": "png", ".jpg": "jpeg", ".webp": "webp", ".gif": "gif", ".bmp": "bmp", ".tiff": "tiff"}
LOOK = {
    "type": "function",
    "function": {
        "name": "take_picture",
        "description": "Takes a picture of the table.",
        "parameters": {"type": "object", "properties": {}},
    },
}


def file_url(file: Path) -> str:
    return f"data:image/{MIMES[file.suffix]};base64," + base64.b64encode(file.read_bytes()).decode()


def picture_part(url) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


class Asker:
    """What the dump asks of the running server."""

    def __init__(self, port: int, model: str, key: str) -> None:
        self.port, self.model, self.key = port, model, key

    def post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())

    def chat(self, case: dict, files: dict[str, str]) -> dict:
        """The body of ``case``'s chat, its named pictures filled in."""
        messages = []
        for message in case["messages"]:
            content = message.get("content")
            if isinstance(content, list):
                content = [
                    picture_part(file_url(OUT / files[part["picture"]])) if "picture" in part else part
                    for part in content
                ]
            messages.append(message | {"content": content})
        thinks = {"enable_thinking": False, **FAMILY.template_kwargs}
        body = {"messages": messages, "chat_template_kwargs": thinks}
        return body | ({"tools": case["tools"]} if "tools" in case else {})

    def answer(self, body: dict, count: int = 128) -> dict:
        asked = body | {
            "model": self.model,
            "max_tokens": count,
            "temperature": 0,
            "cache_salt": secrets.token_hex(16),
        }
        return self.post("/v1/chat/completions", asked)

    def tokens(self, text: str) -> list[int]:
        return self.post("/tokenize", {"content": text})["tokens"]


def question(pictures: list[str], text: str) -> dict:
    parts = [{"picture": name} for name in pictures]
    return {"role": "user", "content": [*parts, {"type": "text", "text": text}]}


def named_pictures(case: dict) -> list[str]:
    """Its pictures as the prompt holds them."""
    contents = [message.get("content") for message in case["messages"]]
    parts = [part for content in contents if isinstance(content, list) for part in content]
    return [part["picture"] for part in parts if "picture" in part]


def widen(tokens: list[int], pictures: list[str], counts: dict[str, int]) -> tuple[list[int], list[dict]]:
    """The ids with each picture's pad as often as it has tokens, and where those are."""
    ids, spans, names = [], [], iter(pictures)
    for token in tokens:
        if token != SIGHT.pad:
            ids.append(token)
            continue
        name = next(names)
        opening, closing = SIGHT.around
        spans.append({"picture": name, "offset": len(ids) + len(opening), "tokens": counts[name]})
        ids += [*opening, *[SIGHT.pad] * counts[name], *closing]
    if next(names, None) is not None:
        raise SystemExit(f"error: a picture of {pictures} has no pad in its prompt")
    return ids, spans


def conversations(listed: dict) -> list[dict]:
    """The cases, those that go on without the answer that comes first."""
    cases = [
        {"name": one["name"], "messages": [question([one["name"]], one["question"])]}
        for one in listed["pictures"]
        if "question" in one
    ]
    for one in listed["conversations"]:
        first, *later = one["questions"]
        case = {"name": one["name"], "messages": [question(one["pictures"], first)]}
        cases.append(case | ({"later": later} if later else {}))
    call = {"id": "call_1", "type": "function", "function": {"name": "take_picture", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "Take a picture of the table and tell me what lies on it."},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": [{"picture": "exact"}]},
    ]
    return [*cases, {"name": "tool_picture", "messages": messages, "tools": [LOOK]}]


def ask_case(asker: Asker, case: dict, files: dict[str, str], counts: dict[str, int]) -> tuple[dict, dict]:
    """The prompt and the answer of one case."""
    body = asker.chat(case, files)
    prompt = asker.post("/apply-template", body | {"add_generation_prompt": True})["prompt"]
    ids, spans = widen(asker.tokens(prompt), named_pictures(case), counts)
    runs = [asker.answer(body) for _ in range(2)]
    messages = [run["choices"][0]["message"] for run in runs]
    if runs[0]["usage"]["prompt_tokens"] != len(ids):
        raise SystemExit(f"error: {case['name']}: {len(ids)} ids, the server counts {runs[0]['usage']}")
    text = messages[0]["content"] or ""
    answer = {
        "name": case["name"],
        "message": messages[0],
        "tokens": asker.tokens(text),
        "completion_tokens": runs[0]["usage"]["completion_tokens"],
        "finish_reason": runs[0]["choices"][0]["finish_reason"],
        "repeats": all(message.get("content") == text for message in messages),
    }
    print(f"{case['name']}: prompt {len(ids)}, repeats {answer['repeats']}: {text[:90]!r}", flush=True)
    return case | {"prompt": prompt, "ids": ids, "spans": spans}, answer


def refused_bodies(refused: list[dict]) -> Iterator[tuple[str, list[dict]]]:
    """Requests the server refuses, each with its name."""
    ask = {"type": "text", "text": "What is this?"}

    def user(*parts) -> list[dict]:
        return [{"role": "user", "content": [*parts, ask]}]

    for case in refused:
        url = file_url(OUT / case["file"]) if "file" in case else payload_url(case)
        yield case["name"], user(picture_part(url))
    tiny = picture_part(file_url(OUT / "pictures/tiny.png"))
    full = picture_part(file_url(OUT / "pictures/over.png"))
    yield "system_picture", [{"role": "system", "content": [tiny]}, *user()]
    yield "assistant_picture", [*user(), {"role": "assistant", "content": [tiny]}, *user()]
    yield "url_not_text", user(picture_part(7))
    yield "no_url", user({"type": "image_url"})
    yield "unknown_part", user({"type": "picture", "picture": "x"})
    yield "sound_part", user({"type": "input_audio", "input_audio": {"data": ""}})
    yield "part_not_object", user("picture")
    yield "too_many", user(*[tiny] * 1025)
    yield "fill_the_context", user(*[full] * 32)


def refusal(asker: Asker, name: str, messages: list[dict]) -> dict:
    try:
        asker.answer({"messages": messages})
    except urllib.error.HTTPError as error:
        return {"name": name, "status": error.code, "body": json.loads(error.read())}
    raise SystemExit(f"error: the server took {name}, which it was to refuse")


def dump_answers() -> None:
    listed = json.loads((OUT / "pictures.json").read_text())
    prepared = json.loads((OUT / "cases.json").read_text())
    known = prepared["pictures"]
    # One of the damaged pictures is read all the same.
    refused = [case for case in prepared["refused"] if "error" in case]
    files = {case["name"]: case["file"] for case in known}
    counts = {case["name"]: case["tokens"] for case in known}
    args = argparse.Namespace(port=FAMILY.port, model=FAMILY.model)
    prompts, answers = [], []
    with family.serve(FAMILY, args, pictures=True) as key:
        asker = Asker(args.port, args.model, key)
        errors = [refusal(asker, *one) for one in refused_bodies(refused)]
        for case in conversations(listed):
            later = case.pop("later", [])
            prompt, answer = ask_case(asker, case, files, counts)
            prompts.append(prompt), answers.append(answer)
            for turn, text in enumerate(later, start=2):
                said = {"role": "assistant", "content": answer["message"]["content"]}
                asked = {"role": "user", "content": text}
                case = {"name": f"{case['name']}_{turn}", "messages": [*case["messages"], said, asked]}
                prompt, answer = ask_case(asker, case, files, counts)
                prompts.append(prompt), answers.append(answer)
    for name, found in {"prompts": prompts, "answers": answers, "errors": errors}.items():
        (OUT / f"{name}.json").write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(answers)} answers, {sum(one['repeats'] for one in answers)} repeat; {len(errors)} errors")


def time_first_tokens(asker: Asker) -> None:
    known = json.loads((OUT / "cases.json").read_text())["pictures"]
    files = {case["name"]: case["file"] for case in known}
    # The first is not counted: a server's first answer takes longer.
    for name in ["grey", *TIMED, *TIMED]:
        asked = question([name] if name else [], "What is this?")
        body = asker.chat({"messages": [asked]}, files)
        begun = time.monotonic()
        usage = asker.answer(body, 1)["usage"]
        taken = time.monotonic() - begun
        print(f"{name or 'no picture'}: prompt {usage['prompt_tokens']}, {taken:.2f} s", flush=True)


def dump_times(args: argparse.Namespace) -> None:
    if args.port:
        return time_first_tokens(Asker(args.port, args.model, "none"))
    args = argparse.Namespace(port=FAMILY.port, model=FAMILY.model)
    with family.serve(FAMILY, args, pictures=True) as key:
        time_first_tokens(Asker(args.port, args.model, key))


PARTS = {
    "pixels": lambda _: dump_pixels(),
    "answers": lambda _: dump_answers(),
    "times": dump_times,
}


def main() -> None:
    global FAMILY, SIGHT, OUT
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--family", choices=EYES, default="glimmer")
    parser.add_argument("--port", type=int, help="of a running server, for times")
    parser.add_argument("--model", help="its model's name")
    args = parser.parse_args()
    FAMILY, SIGHT = family.FAMILIES[args.family], EYES[args.family]
    OUT = FAMILY.directory / "vision"
    if args.family == "nemochonk" and args.part == "answers":
        parser.error("splash-m1 does not know NemoChonk; its prompts: dump_nemo.py pictures")
    # Pillow warns of large pictures that the cases hold on purpose.
    warnings.simplefilter("ignore")
    PARTS[args.part](args)


if __name__ == "__main__":
    main()
