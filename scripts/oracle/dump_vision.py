#!/usr/bin/env python3
"""References of Muse Glimmer's image input, from splash-m1 1.9.1-m1.1.

``pixels`` prepares every picture of ``make_pictures.py`` with the release's own
``prepare_muse`` and writes, beside the pictures:

- ``cases.json``: each case's grid, tokens and digest, or its error text;
- ``pixels/<name>.bin``: the RGB bytes of each accepted picture;
- ``decoded/<name>.bin``: those of the generated JPEGs before any resize;
- ``shapes.json``: the grid of a sweep of shapes, under several budgets.

Run with the release's own Python, which holds its Pillow:
``$SPLASH_RUST_M1_191/<release>/python/bin/python3 -I -B scripts/oracle/dump_vision.py pixels``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
import struct
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import family  # noqa: E402

GLIMMER = family.FAMILIES["glimmer"]
OUT = GLIMMER.directory / "vision"
SHAPES = 5000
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
        return images.prepare_muse(payload)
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
        tokens = images.max_patches(budget) // 4
        grid = images.nearest_grid(height, width, images.MUSE_FACTOR, tokens)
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


def not_yet() -> None:
    raise SystemExit("error: this part is not written yet")


PARTS = {"pixels": dump_pixels, "prompts": not_yet, "answers": not_yet}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("part", choices=PARTS)
    part = parser.parse_args().part
    # Pillow warns of large pictures that the cases hold on purpose.
    warnings.simplefilter("ignore")
    PARTS[part]()


if __name__ == "__main__":
    main()
