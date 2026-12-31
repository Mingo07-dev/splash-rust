import re
import sys
from pathlib import Path

OPEN, CLOSE = "<!-- toc -->", "<!-- /toc -->"


def words(text):
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"\s+#+\s*$", "", text).strip())
    text = text.replace("`", "").replace("*", "")
    return re.sub(r"(?<!\w)_+|_+(?!\w)", "", text)


def headings(lines):
    fence, counts = None, {}
    for number, line in enumerate(lines):
        mark = re.match(r"(`{3,}|~{3,})(.*)", line)
        if fence:
            if mark and mark[1].startswith(fence) and not mark[2].strip():
                fence = None
            continue
        if mark:
            fence = mark[1]
            continue
        found = re.match(r"(#{1,6}) (.*)", line.rstrip("\r\n"))
        if not found:
            continue
        text = words(found[2])
        slug = re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")
        seen = counts.get(slug, 0)
        counts[slug] = seen + 1
        yield number, len(found[1]), text, f"{slug}-{seen}" if seen else slug


def main(name):
    path = Path(name)
    lines = path.read_bytes().decode("utf-8").splitlines(keepends=True)
    plain = [line.strip() for line in lines]
    if OPEN not in plain or CLOSE not in plain[plain.index(OPEN) :]:
        sys.exit("error: the markers are missing")
    start = plain.index(OPEN)
    end = plain.index(CLOSE, start)
    listed = [
        f"{'  ' * (level - 2)}- [{text}](#{slug})\n"
        for number, level, text, slug in headings(lines[: start + 1] + ["\n"] * (end - start - 1) + lines[end:])
        if number > end and level in (2, 3)
    ]
    path.write_bytes("".join([*lines[: start + 1], "\n", *listed, "\n", *lines[end:]]).encode("utf-8"))


main(sys.argv[1])
