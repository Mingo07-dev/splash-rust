#!/usr/bin/env python3
"""Draw the pictures of the image oracles, and the files that are refused.

Run with the Python of the splash-m1 1.9.1-m1.1 release, whose Pillow writes the JPEG,
WebP and GIF files. Shapes, digits and letters are drawn here (no font file); every seed
is fixed. ``pictures.json`` lists what was written:

- ``pictures``: one entry a file, with the question the answers part asks about it;
- ``conversations``: questions that take more than one picture or turn;
- ``sweep``: generated JPEGs over sizes, qualities, samplings, scans and restarts;
- ``refused``: files and URLs that the server does not take.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import struct
import zlib
from pathlib import Path

from PIL import Image, ImageDraw

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "testdata/oracle/glimmer/vision"
SWEEP = 200
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (220, 30, 30)
GREEN = (30, 160, 60)
BLUE = (30, 60, 200)
YELLOW = (240, 210, 20)

# Rows of five bits, the top one first.
GLYPHS = {
    "0": (14, 17, 19, 21, 25, 17, 14), "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31), "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14), "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14), "9": (14, 17, 17, 15, 1, 2, 12),
    "H": (17, 17, 17, 31, 17, 17, 17), "O": (14, 17, 17, 17, 17, 17, 14),
    "U": (17, 17, 17, 17, 17, 17, 14), "S": (15, 16, 16, 14, 1, 1, 30),
    "E": (31, 16, 16, 30, 16, 16, 31),
}  # fmt: skip


def write_text(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, scale: int, fill) -> None:
    for at, character in enumerate(text):
        for row, bits in enumerate(GLYPHS[character]):
            for column in range(5):
                if bits >> (4 - column) & 1:
                    left = x + (at * 6 + column) * scale
                    top = y + row * scale
                    draw.rectangle([left, top, left + scale - 1, top + scale - 1], fill=fill)


def canvas(width: int, height: int, fill=WHITE, mode: str = "RGB") -> tuple:
    image = Image.new(mode, (width, height), fill)
    return image, ImageDraw.Draw(image)


def arrow(draw: ImageDraw.ImageDraw, width: int, height: int, fill=BLACK) -> None:
    """An arrow that points right."""
    cx, cy, u = width // 2, height // 2, min(width, height) // 8
    draw.rectangle([cx - 3 * u, cy - u // 2, cx + u, cy + u // 2], fill=fill)
    draw.polygon([(cx + u, cy - 2 * u), (cx + 3 * u, cy), (cx + u, cy + 2 * u)], fill=fill)


def shapes_picture() -> Image.Image:
    image, draw = canvas(196, 280)
    draw.ellipse([20, 20, 90, 90], fill=RED)
    draw.rectangle([110, 110, 180, 180], fill=BLUE)
    draw.polygon([(40, 260), (90, 190), (140, 260)], fill=GREEN)
    return image


def circles_picture() -> Image.Image:
    image, draw = canvas(205, 301)
    for x, y, colour in [(20, 20, RED), (110, 70, BLUE), (40, 150, GREEN), (120, 220, BLACK),
                         (20, 230, YELLOW)]:  # fmt: skip
        draw.ellipse([x, y, x + 60, y + 60], fill=colour)
    draw.rectangle([140, 140, 190, 190], fill=RED)
    draw.rectangle([120, 5, 160, 45], fill=GREEN)
    return image


def halves_picture() -> Image.Image:
    image, draw = canvas(42, 42, (210, 210, 210))
    draw.rectangle([0, 0, 20, 41], fill=(40, 40, 40))
    return image


def stripes_picture(width: int, height: int) -> Image.Image:
    image, draw = canvas(width, height)
    colours = [RED, YELLOW, GREEN, BLUE, BLACK]
    for at, colour in enumerate(colours):
        if width > height:
            draw.rectangle([at * width // 5, 0, (at + 1) * width // 5, height], fill=colour)
        else:
            draw.rectangle([0, at * height // 5, width, (at + 1) * height // 5], fill=colour)
    return image


def number_picture(width: int, height: int, number: str, scale: int) -> Image.Image:
    image, draw = canvas(width, height)
    x = (width - (len(number) * 6 - 1) * scale) // 2
    write_text(draw, number, x, (height - 7 * scale) // 2, scale, BLACK)
    return image


def star_picture() -> Image.Image:
    image, draw = canvas(3000, 3000, (200, 220, 240))
    points = [(2600, 100), (2680, 350), (2940, 350), (2730, 510), (2810, 760), (2600, 610),
              (2390, 760), (2470, 510), (2260, 350), (2520, 350)]  # fmt: skip
    draw.polygon(points, fill=RED)
    draw.ellipse([200, 2300, 700, 2800], fill=GREEN)
    return image


def transparent_picture() -> Image.Image:
    """A house whose sky is transparent over colours it still stores."""
    image = Image.new("RGBA", (280, 280), (40, 90, 200, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle([80, 140, 200, 250], fill=(180, 100, 50, 255))
    draw.polygon([(60, 140), (140, 60), (220, 140)], fill=(200, 30, 30, 255))
    draw.rectangle([120, 190, 160, 250], fill=(60, 40, 20, 128))
    return image


def photo(width: int, height: int, seed: int) -> Image.Image:
    """Smooth noise with shapes over it."""
    rng = random.Random(seed)
    coarse = Image.frombytes("RGB", (12, 9), rng.randbytes(12 * 9 * 3))
    image = coarse.resize((width, height), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(image)
    for _ in range(9):
        x, y = rng.randrange(width), rng.randrange(height)
        side = rng.randrange(8, max(9, min(width, height) // 3))
        colour = tuple(rng.randbytes(3))
        shape = draw.ellipse if rng.random() < 0.5 else draw.rectangle
        shape([x, y, x + side, y + side], fill=colour)
    return image


def noise(width: int, height: int, mode: str, seed: int) -> Image.Image:
    count = len(mode)
    return Image.frombytes(mode, (width, height), random.Random(seed).randbytes(
        width * height * count))  # fmt: skip


# PNG files written by hand, for the kinds Pillow cannot write.

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2),
         (0, 1, 1, 2)]  # fmt: skip


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def pack_row(samples: list[int], depth: int) -> bytes:
    if depth == 8:
        return bytes(samples)
    if depth == 16:
        return b"".join(struct.pack(">H", value) for value in samples)
    row = bytearray((len(samples) * depth + 7) // 8)
    for at, value in enumerate(samples):
        row[at * depth // 8] |= value << (8 - depth - at * depth % 8)
    return bytes(row)


def paeth(left: int, up: int, corner: int) -> int:
    estimate = left + up - corner
    distances = (abs(estimate - left), abs(estimate - up), abs(estimate - corner))
    return (left, up, corner)[distances.index(min(distances))]


def filter_rows(rows: list[bytes], step: int) -> bytes:
    """Rows with the five filters in turn."""
    out = bytearray()
    previous = bytes(len(rows[0])) if rows else b""
    for y, row in enumerate(rows):
        kind = y % 5
        out.append(kind)
        for x, value in enumerate(row):
            left = row[x - step] if x >= step else 0
            corner = previous[x - step] if x >= step else 0
            up = previous[x]
            guess = [0, left, up, (left + up) // 2, paeth(left, up, corner)][kind]
            out.append((value - guess) & 255)
        previous = row
    return bytes(out)


def png(width: int, height: int, colour: int, depth: int, sample, *, interlace: bool = False,
        before: bytes = b"", after: bytes = b"") -> bytes:  # fmt: skip
    """A PNG whose pixel at (x, y) holds ``sample(x, y)``, a tuple of its channels."""
    step = max(1, CHANNELS[colour] * depth // 8)
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]
    raw = b""
    for x0, y0, dx, dy in passes:
        columns = range(x0, width, dx)
        if not columns:
            continue
        rows = [
            pack_row([value for x in columns for value in sample(x, y)], depth)
            for y in range(y0, height, dy)
        ]
        raw += filter_rows(rows, step)
    header = struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, int(interlace))
    return (PNG_SIGNATURE + chunk(b"IHDR", header) + before + chunk(b"IDAT", zlib.compress(raw))
            + after + chunk(b"IEND", b""))  # fmt: skip


def gradient(colour: int, depth: int):
    """Samples that differ by place and channel; alpha is zero in a corner."""
    top = (1 << depth) - 1
    step = 257 if depth == 16 else 1

    def sample(x: int, y: int) -> tuple:
        values = [((x * 7 + y * 3 + at * 91) * step + x * y) & top for at in range(CHANNELS[colour])]
        if colour in (4, 6) and x < 5 and y < 5:
            values[-1] = 0
        return tuple(values)

    return sample


def palette_chunk(entries: int, seed: int = 7) -> bytes:
    return chunk(b"PLTE", random.Random(seed).randbytes(3 * entries))


# GIF files written by hand, for frames Pillow does not write.


def lzw_literals(indices: bytes, bits: int) -> bytes:
    """An LZW stream of literal codes, cleared before the code width grows."""
    clear, width = 1 << bits, bits + 1
    codes = [clear]
    run = (1 << bits) - 2
    for at, value in enumerate(indices):
        if at and at % run == 0:
            codes.append(clear)
        codes.append(value)
    codes.append(clear + 1)
    stream = 0
    for at, code in enumerate(codes):
        stream |= code << (at * width)
    data = stream.to_bytes((len(codes) * width + 7) // 8, "little")
    blocks = b"".join(
        bytes([len(data[at : at + 255])]) + data[at : at + 255] for at in range(0, len(data), 255)
    )
    return bytes([bits]) + blocks + b"\0"


def gif(screen: tuple, frame: tuple, indices: bytes, *, palette: bytes | None, local: bytes | None
        = None, transparent: int | None = None, background: int = 0) -> bytes:  # fmt: skip
    """A one-frame GIF; ``frame`` is its left, top, width and height."""
    flags = 0
    if palette:
        flags = 0x80 | (len(palette) // 3).bit_length() - 2
    out = b"GIF89a" + struct.pack("<HHBBB", *screen, flags, background, 0) + (palette or b"")
    if transparent is not None:
        out += b"\x21\xf9\x04" + struct.pack("<BHB", 1, 0, transparent) + b"\0"
    local_flags = 0
    if local:
        local_flags = 0x80 | (len(local) // 3).bit_length() - 2
    out += b"," + struct.pack("<HHHHB", *frame, local_flags) + (local or b"")
    return out + lzw_literals(indices, 8) + b";"


def gif_indices(width: int, height: int, transparent: int) -> bytes:
    """A disc over a transparent ground."""
    return bytes(
        1 if (2 * x - width) ** 2 * height**2 + (2 * y - height) ** 2 * width**2
        < (width * height * 3 // 4) ** 2 else transparent
        for y in range(height) for x in range(width)
    )  # fmt: skip


def gif_palette(entries: int = 256) -> bytes:
    colours = [(250, 250, 250), (30, 60, 200), (220, 30, 30), (30, 160, 60)]
    colours += [((i * 37) % 256, (i * 91) % 256, (i * 13) % 256) for i in range(4, entries)]
    return bytes(value for colour in colours[:entries] for value in colour)


def saved(image: Image.Image, kind: str, **options) -> bytes:
    out = io.BytesIO()
    image.save(out, kind, **options)
    return out.getvalue()


def exif(orientation: int) -> bytes:
    data = Image.Exif()
    data[274] = orientation
    return data.tobytes()


def xmp(orientation: int, element: bool = False) -> bytes:
    body = (f"<tiff:Orientation>{orientation}</tiff:Orientation>" if element
            else f'<rdf:Description tiff:Orientation="{orientation}"/>')  # fmt: skip
    return f'<x:xmpmeta xmlns:x="adobe:ns:meta/">{body}</x:xmpmeta>'.encode()


def arrow_image(width: int, height: int, turns: int = 0) -> Image.Image:
    image, draw = canvas(width, height)
    arrow(draw, width, height)
    draw.rectangle([4, 4, width // 6, height // 6], fill=RED)
    return image


def word_picture() -> Image.Image:
    image, draw = canvas(500, 333, (230, 230, 200))
    write_text(draw, "HOUSE", 70, 110, 12, BLUE)
    return image


def pictures_of_plan() -> list[tuple[str, str, bytes, str]]:
    """Name, file, bytes and question of the pictures the answers are asked on."""
    grey = Image.linear_gradient("L").resize((300, 200))
    stripes = ImageDraw.Draw(grey)
    for x in range(0, 300, 40):
        stripes.rectangle([x, 0, x + 19, 199], fill=30)
    palette = Image.new("P", (224, 224), 0)
    palette.putpalette(bytes(RED + GREEN + BLUE + YELLOW))
    draw = ImageDraw.Draw(palette)
    for at in (1, 2, 3):
        draw.rectangle([at * 56, 0, at * 56 + 55, 223], fill=at)
    keyed_square = png(112, 112, 2, 8,
                       lambda x, y: (30, 60, 200) if 20 <= x < 90 and 20 <= y < 90 else (9, 9, 9),
                       before=chunk(b"tRNS", struct.pack(">HHH", 9, 9, 9)))  # fmt: skip
    ellipse, ellipse_draw = canvas(320, 240, (200, 230, 255))
    ellipse_draw.ellipse([60, 60, 260, 180], fill=YELLOW)
    ellipse_draw.line([20, 220, 300, 220], fill=BLACK, width=6)
    return [
        ("tiny", "png", saved(Image.new("RGB", (10, 10), RED), "PNG"),
         "What colour is this picture? One word."),
        ("exact", "png", saved(shapes_picture(), "PNG"),
         "Which shapes are there, and in which colours?"),
        ("uneven", "png", saved(circles_picture(), "PNG"),
         "How many circles are there? Answer with a number."),
        ("tie", "png", saved(halves_picture(), "PNG"), "Which half is darker, left or right?"),
        ("wide", "png", saved(stripes_picture(2800, 40), "PNG"),
         "List the colours from left to right."),
        ("tall", "png", saved(stripes_picture(40, 2800), "PNG"),
         "List the colours from top to bottom."),
        ("nearly_full", "png", saved(number_picture(2400, 2000, "4827", 60), "PNG"),
         "Read the number in the middle."),
        ("over", "png", saved(star_picture(), "PNG"), "Which corner holds the star?"),
        ("transparent", "png", saved(transparent_picture(), "PNG"),
         "What does this picture show?"),
        ("keyed", "png", keyed_square, "What colour is the square?"),
        ("grey", "png", saved(grey, "PNG"), "Describe the pattern."),
        ("grey16", "png", png(128, 128, 0, 16, lambda x, y: (x * 9 + y * 2,)),
         "Is this picture mostly light or dark?"),
        ("palette", "png", saved(palette, "PNG"), "How many colours are there?"),
        ("photo420", "jpg", saved(photo(640, 480, 1), "JPEG", quality=85, subsampling=2),
         "Describe the picture in one sentence."),
        ("photo444", "jpg",
         saved(word_picture(), "JPEG", quality=90, subsampling=0, progressive=True),
         "Read the word in the picture."),
        ("jpeg_grey", "jpg",
         saved(arrow_image(333, 500).convert("L"), "JPEG", quality=80),
         "Which way does the arrow point?"),
        # Stored turned: upright it is 300 wide and 400 high, its arrow down.
        ("rotated", "jpg", saved(arrow_image(400, 300), "JPEG", quality=90, exif=exif(6)),
         "Which way does the arrow point?"),
        ("mirrored", "jpg",
         saved(number_picture(205, 301, "63", 14).transpose(Image.Transpose.TRANSPOSE),
               "JPEG", quality=92, exif=exif(5)), "Read the number."),
        ("webp", "webp", saved(ellipse, "WEBP", quality=80), "What is drawn here?"),
        ("gif", "gif",
         gif((100, 100), (20, 10, 60, 70), gif_indices(60, 70, 2), palette=gif_palette(),
             transparent=2), "What is drawn here?"),
    ]  # fmt: skip


def png_variants() -> list[tuple[str, str, bytes]]:
    """Every colour type and depth, plain and interlaced, with and without keys."""
    found = []
    depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
    for colour, choices in depths.items():
        for depth in choices:
            for interlace in (False, True):
                before = palette_chunk(1 << depth) if colour == 3 else b""
                data = png(37, 23, colour, depth, gradient(colour, depth), interlace=interlace,
                           before=before)  # fmt: skip
                suffix = "_interlaced" if interlace else ""
                found.append((f"png_c{colour}_d{depth}{suffix}", "png", data))
    colour_of = {0: 3, 2: 9, 3: 1}
    for name, colour, depth, key in [("grey", 0, 8, struct.pack(">H", 91)),
                                     ("grey1", 0, 1, struct.pack(">H", 1)),
                                     ("grey4", 0, 4, struct.pack(">H", 5)),
                                     ("grey16", 0, 16, struct.pack(">H", 2570)),
                                     ("rgb", 2, 8, struct.pack(">HHH", 0, 91, 182)),
                                     ("rgb16", 2, 16, struct.pack(">HHH", 0, 0, 0)),
                                     ("palette", 3, 4, bytes([255, 0, 128, 7])),
                                     ("palette_one", 3, 8, bytes([255, 0]))]:  # fmt: skip
        before = palette_chunk(1 << depth, colour_of[3]) if colour == 3 else b""
        data = png(37, 23, colour, depth, gradient(colour, depth), before=before + chunk(b"tRNS", key))
        found.append((f"png_keyed_{name}", "png", data))
    sample = gradient(2, 8)
    found += [
        ("png_short_palette", "png",
         png(37, 23, 3, 8, lambda x, y: ((x + y) % 40,), before=palette_chunk(17))),
        ("png_gamma", "png",
         png(37, 23, 2, 8, sample, before=chunk(b"gAMA", struct.pack(">I", 20000)))),
        ("png_srgb", "png", png(37, 23, 2, 8, sample, before=chunk(b"sRGB", b"\0"))),
        ("png_chromaticities", "png",
         png(37, 23, 2, 8, sample,
             before=chunk(b"cHRM", struct.pack(">8I", 31270, 32900, 70000, 29000, 17000, 79000,
                                               13000, 4000)))),
        ("png_icc", "png", saved(circles_picture(), "PNG", icc_profile=linear_profile())),
        ("png_animated", "png",
         saved(shapes_picture(), "PNG", save_all=True, append_images=[halves_picture()])),
        ("png_noise_rgba", "png", saved(noise(131, 77, "RGBA", 3), "PNG")),
        ("png_noise_rgb", "png", saved(noise(77, 131, "RGB", 4), "PNG")),
    ]  # fmt: skip
    return found


def linear_profile() -> bytes:
    """A display profile whose curves are linear, so that applying it would show."""
    from PIL import ImageCms

    profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    count = struct.unpack_from(">I", profile, 128)[0]
    for at in range(count):
        tag, offset, size = struct.unpack_from(">4sII", profile, 132 + 12 * at)
        if tag in (b"rTRC", b"gTRC", b"bTRC"):
            profile[offset : offset + size] = (b"curv" + bytes(4) + bytes(4)).ljust(size, b"\0")
    # Its date is the only part that changes from a run to the next.
    profile[24:36] = bytes(12)
    profile[84:100] = bytes(16)
    return bytes(profile)


def other_variants() -> list[tuple[str, str, bytes]]:
    """WebP, GIF and JPEG kinds, and every place an orientation is read from."""
    small = noise(45, 31, "RGB", 5)
    rgba = noise(45, 31, "RGBA", 6)
    frames = [noise(45, 31, "RGB", 8), noise(45, 31, "RGB", 9)]
    colours = gif_palette()
    found = [
        ("webp_lossy", "webp", saved(photo(131, 97, 2), "WEBP", quality=70)),
        ("webp_lossy_odd", "webp", saved(noise(33, 17, "RGB", 10), "WEBP", quality=90)),
        ("webp_lossless", "webp", saved(small, "WEBP", lossless=True)),
        ("webp_alpha", "webp", saved(rgba, "WEBP", quality=80)),
        ("webp_alpha_lossless", "webp", saved(rgba, "WEBP", lossless=True, exact=True)),
        ("webp_icc", "webp", saved(small, "WEBP", lossless=True, icc_profile=linear_profile())),
        ("webp_animated", "webp",
         saved(frames[0], "WEBP", save_all=True, append_images=frames[1:], lossless=True)),
        ("webp_animated_alpha", "webp",
         saved(rgba, "WEBP", save_all=True, append_images=[noise(45, 31, "RGBA", 11)],
               quality=80)),
        ("gif_opaque", "gif", saved(circles_picture(), "GIF")),
        ("gif_interlaced", "gif", saved(noise(45, 31, "L", 12), "GIF", interlace=1)),
        ("gif_plain", "gif", saved(noise(45, 31, "L", 13), "GIF", interlace=0)),
        ("gif_animated", "gif",
         saved(frames[0], "GIF", save_all=True, append_images=frames[1:])),
        ("gif_transparent", "gif",
         gif((40, 30), (0, 0, 40, 30), gif_indices(40, 30, 2), palette=colours, transparent=2)),
        ("gif_small_keyed", "gif",
         gif((50, 40), (7, 9, 20, 13), gif_indices(20, 13, 3), palette=colours, transparent=3)),
        ("gif_small_opaque", "gif",
         gif((50, 40), (7, 9, 20, 13), gif_indices(20, 13, 3), palette=colours, background=2)),
        ("gif_beyond_screen", "gif",
         gif((30, 20), (17, 9, 20, 16), gif_indices(20, 16, 2), palette=colours)),
        ("gif_local_palette", "gif",
         gif((20, 16), (0, 0, 20, 16), gif_indices(20, 16, 2), palette=None, local=colours)),
        ("gif_local_over_global", "gif",
         gif((20, 16), (2, 2, 12, 12), gif_indices(12, 12, 2), palette=colours,
             local=bytes(reversed(colours)), transparent=2)),
        ("gif_no_palette", "gif",
         gif((20, 16), (2, 2, 12, 12), bytes(range(144)), palette=None)),
        ("gif_grey_palette", "gif",
         gif((20, 16), (2, 2, 12, 12), bytes(range(144)),
             palette=bytes(value for i in range(256) for value in (i, i, i)), transparent=7)),
        ("gif_short_palette", "gif",
         gif((20, 16), (0, 0, 20, 16), bytes(i % 9 for i in range(320)),
             palette=gif_palette(4), transparent=1)),
    ]  # fmt: skip
    turned = photo(61, 43, 14)
    for orientation in range(1, 9):
        found += [
            (f"jpeg_exif{orientation}", "jpg",
             saved(turned, "JPEG", quality=90, exif=exif(orientation))),
            (f"png_exif{orientation}", "png", saved(turned, "PNG", exif=exif(orientation))),
        ]  # fmt: skip
    sample = gradient(2, 8)
    text = exif(6)
    raw_profile = f"\nexif\n{len(text):8}\n{text.hex()}\n".encode()
    xmp_chunk = lambda data: chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + data)  # noqa: E731
    found += [
        ("webp_exif8", "webp", saved(turned, "WEBP", quality=80, exif=exif(8))),
        ("webp_xmp5", "webp", saved(turned, "WEBP", quality=80, xmp=xmp(5))),
        ("jpeg_xmp3", "jpg", saved(turned, "JPEG", xmp=xmp(3))),
        ("jpeg_xmp_element", "jpg", saved(turned, "JPEG", xmp=xmp(8, element=True))),
        ("jpeg_exif_over_xmp", "jpg", saved(turned, "JPEG", exif=exif(3), xmp=xmp(6))),
        ("png_exif_after_data", "png",
         png(37, 23, 2, 8, sample, after=chunk(b"eXIf", exif(6)[6:]))),
        ("png_exif_text", "png",
         png(37, 23, 2, 8, sample,
             before=chunk(b"zTXt", b"Raw profile type exif\0\0" + zlib.compress(raw_profile)))),
        ("png_xmp", "png", png(37, 23, 2, 8, sample, before=xmp_chunk(xmp(6)))),
        ("png_xmp_after_data", "png", png(37, 23, 2, 8, sample, after=xmp_chunk(xmp(8)))),
        ("png_xmp_in_text", "png",
         png(37, 23, 2, 8, sample, before=chunk(b"tEXt", b"XML:com.adobe.xmp\0" + xmp(5)))),
        ("png_exif_broken", "png",
         png(37, 23, 2, 8, sample, before=chunk(b"eXIf", b"MM\0*\0\0\0\x08\xff\xff"))),
        ("jpeg_cmyk_like_name", "jpg", saved(turned.convert("L"), "JPEG", progressive=True)),
    ]  # fmt: skip
    return found


def sweep() -> list[tuple[str, str, bytes]]:
    """Random JPEGs over the ranges upstream's decoder was measured on."""
    rng = random.Random(1234)
    found = []
    for at in range(SWEEP):
        width, height = rng.randrange(1, 71), rng.randrange(1, 71)
        sampling = rng.choice(["grey", 0, 1, 2])
        image = (noise(width, height, "RGB", at) if rng.random() < 0.3
                 else photo(width, height, at))  # fmt: skip
        options = {"quality": rng.randrange(30, 96), "progressive": rng.random() < 0.4,
                   "optimize": rng.random() < 0.3}  # fmt: skip
        if sampling == "grey":
            image = image.convert("L")
        else:
            options["subsampling"] = sampling
        if rng.random() < 0.3:
            options["restart_marker_blocks"] = rng.randrange(1, 9)
        found.append((f"sweep{at:03}", "jpg", saved(image, "JPEG", **options)))
    return found


def png_of_size(width: int, height: int) -> bytes:
    """A PNG whose header says a size that its data does not hold."""
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (PNG_SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(64)))
            + chunk(b"IEND", b""))  # fmt: skip


def jpeg_of_size(width: int, height: int) -> bytes:
    data = bytearray(saved(Image.new("L", (8, 8), 128), "JPEG"))
    at = data.index(b"\xff\xc0")
    data[at + 5 : at + 9] = struct.pack(">HH", height, width)
    return bytes(data)


def many_scans(scans: int) -> bytes:
    data = saved(Image.new("L", (8, 8), 128), "JPEG")
    start = data.index(b"\xff\xda")
    return data[:start] + data[start:-2] * scans + b"\xff\xd9"


def refused() -> list[tuple[str, str, bytes]]:
    good_png = saved(circles_picture(), "PNG")
    good_jpeg = saved(photo(120, 90, 3), "JPEG")
    good_gif = saved(circles_picture(), "GIF")
    good_webp = saved(photo(120, 90, 4), "WEBP")
    bad_header = bytearray(good_png)
    bad_header[29] ^= 1
    bad_data = bytearray(png(37, 23, 2, 8, gradient(2, 8)))
    bad_data[bad_data.index(b"IDAT") + 12] ^= 0x55
    return [
        ("cut_png", "png", good_png[: len(good_png) // 2]),
        ("cut_png_header", "png", good_png[:20]),
        ("cut_jpeg", "jpg", good_jpeg[: len(good_jpeg) // 2]),
        ("cut_gif", "gif", good_gif[: len(good_gif) // 2]),
        ("cut_webp", "webp", good_webp[: len(good_webp) // 2]),
        ("bad_png_checksum", "png", bytes(bad_header)),
        ("bad_png_data", "png", bytes(bad_data)),
        ("text_as_png", "png", b"This is a text file, not a picture.\n"),
        ("empty", "png", b""),
        ("bmp", "bmp", saved(halves_picture(), "BMP")),
        ("tiff", "tiff", saved(halves_picture(), "TIFF")),
        ("png_huge", "png", png_of_size(40000, 40000)),
        ("png_over_limit", "png", png_of_size(6000, 6000)),
        ("png_over_warning", "png", png_of_size(10000, 10000)),
        ("png_no_width", "png", png_of_size(0, 7)),
        ("jpeg_over_limit", "jpg", jpeg_of_size(9000, 9000)),
        ("jpeg_over_decompression", "jpg", jpeg_of_size(20000, 20000)),
        ("jpeg_scans", "jpg", many_scans(101)),
        ("strip", "png", saved(Image.new("RGB", (1, 200000), RED), "PNG")),
        ("strip_wide", "png", saved(Image.new("RGB", (200000, 1), RED), "PNG")),
    ]  # fmt: skip


def urls() -> list[dict]:
    """Payloads that are refused before any picture is read."""
    return [
        {"name": "https", "url": "https://example.invalid/picture.png"},
        {"name": "file", "url": "file:///etc/hosts"},
        {"name": "not_base64", "url": "data:image/png,abcd"},
        {"name": "bad_base64", "url": "data:image/png;base64,@@@@"},
        {"name": "bad_base64_length", "url": "data:image/png;base64,QUJDR"},
        {"name": "payload_too_big", "zeros": 32 * 1024 * 1024 + 1},
        {"name": "text_too_long", "letters": 48 * 1024 * 1024},
    ]


def write(out: Path, entries: list[tuple], folder: str) -> list[dict]:
    (out / folder).mkdir(parents=True, exist_ok=True)
    listed = []
    for name, suffix, data, *question in entries:
        path = f"{folder}/{name}.{suffix}"
        (out / path).write_bytes(data)
        listed.append({"name": name, "file": path} | ({"question": question[0]} if question else {}))
    return listed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out
    listed = {
        "pictures": write(out, pictures_of_plan(), "pictures")
        + write(out, png_variants() + other_variants(), "pictures"),
        "conversations": [
            {"name": "two", "pictures": ["exact", "uneven"],
             "questions": ["Which picture has more circles, the first or the second?"]},
            {"name": "second_turn", "pictures": ["uneven"],
             "questions": ["How many circles are there? Answer with a number.",
                           "And how many squares?"]},
        ],
        "sweep": write(out, sweep(), "sweep"),
        "refused": write(out, refused(), "refused") + urls(),
    }  # fmt: skip
    (out / "pictures.json").write_text(json.dumps(listed, indent=1) + "\n")
    print({key: len(value) for key, value in listed.items()})


if __name__ == "__main__":
    main()
