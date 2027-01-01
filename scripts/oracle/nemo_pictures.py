"""NemoChonk's preparation of a picture, written apart from the crate's as its reference.

No engine here runs the model with pictures, so this follows Mistral's documented steps (its
longest side, whole 28-pixel tokens, OpenCV's cubic on fp32, as mistral_common 1.13.1 and llama.cpp have
it) in numpy, with the weights as OpenCV
writes them. Files are opened, turned and laid on white by the ``server/images.py`` of splash-m1
that ``dump_vision.py`` hands over.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from fractions import Fraction

LONGEST = 1540
SIDE = 28


@dataclass(frozen=True)
class Prepared:
    grid_height: int
    grid_width: int
    pixels: bytes
    digest_lo: int
    digest_hi: int

    @property
    def tokens(self) -> int:
        """Those of the picture and one after each row but the last."""
        rows, columns = self.grid_height // 2, self.grid_width // 2
        return rows * columns + rows - 1


def grid(height: int, width: int, budget: int) -> tuple[int, int]:
    """Rows and columns of tokens; ``budget`` caps the pixels, which upstream has no option for."""
    ratio = max(1.0, max(height, width) / LONGEST, math.sqrt(height * width / budget))
    rows, columns = (
        math.ceil(Fraction(max(1, round(side / ratio)), SIDE)) for side in (height, width)
    )
    while rows * columns * SIDE * SIDE > budget:
        if rows >= columns and rows > 1:
            rows -= 1
        else:
            columns -= 1
    return rows, columns


def weights(source: int, target: int):
    """The matrix that takes ``source`` samples to ``target``: ``interpolateCubic`` of OpenCV."""
    import numpy as np

    a = np.float32(-0.75)
    at = np.float32((np.arange(target) + 0.5) * (source / target) - 0.5)
    base = np.floor(at)
    x = at - base
    first = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a
    second = ((a + 2) * x - (a + 3)) * x * x + 1
    third = ((a + 2) * (1 - x) - (a + 3)) * (1 - x) * (1 - x) + 1
    matrix = np.zeros((target, source))
    for step, weight in enumerate((first, second, third, 1 - first - second - third), -1):
        columns = np.clip(base.astype(int) + step, 0, source - 1)
        np.add.at(matrix, (np.arange(target), columns), weight)
    return matrix


def prepare(images, payload: bytes) -> Prepared:
    import numpy as np
    from PIL import Image

    def size(height: int, width: int) -> tuple[int, int]:
        rows, columns = grid(height, width, images.MAX_PIXELS)
        return rows * SIDE, columns * SIDE

    try:
        decoded, (height, width) = images._open(payload, size)
        with decoded:
            if images._upright(decoded):
                height, width = width, height
            image = decoded.convert("RGB")
            if decoded.has_transparency_data:
                rgba = decoded.convert("RGBA")
                image = Image.new("RGB", rgba.size, (255, 255, 255))
                image.paste(rgba, mask=rgba)
            values = np.asarray(image, np.float64)
    except images.ImageError:
        raise
    except Exception as error:
        raise images.ImageError(images.UNPROCESSABLE) from error
    if values.shape[:2] != (height, width):
        down, across = weights(values.shape[0], height), weights(values.shape[1], width)
        channels = [down @ values[:, :, channel] @ across.T for channel in range(3)]
        values = np.stack(channels, axis=-1)
    pixels = values.astype("<f4").tobytes()
    rows, columns = height // SIDE * 2, width // SIDE * 2
    head = hashlib.sha256(struct.pack("<II", rows, columns) + pixels).digest()
    return Prepared(rows, columns, pixels, *struct.unpack("<QQ", head[:16]))
