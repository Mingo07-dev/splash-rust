import pathlib
import subprocess
import sys


def run(name):
    return subprocess.run([sys.executable, "toc.py", name], capture_output=True, text=True)


guide = pathlib.Path("guide.md").read_text()
wanted = """<!-- toc -->

- [Install](#install)
  - [On macOS](#on-macos)
- [Use serve](#use-serve)
  - [Options](#options)
- [Install](#install-1)
  - [Options & more](#options--more)

<!-- /toc -->
"""
assert wanted in guide, guide
assert guide.startswith("# Guide\n\n<!-- toc -->") and guide.endswith("& more\n") and "old" not in guide
text = (
    "# Same\n## Same\n~~~~\n<!-- x -->\n## no\n~~~\n## no\n~~~~\n<!-- toc -->\n<!-- /toc -->\r\n\n## Same\n#### Deep\n### Deep\n"
    "##no\n ## no\n## snake_case and *stress* è\n```py\n## no\n~~~\n## no\n`````\n## **Bold**: x\ttail  \n## Last, no newline"
)
path = pathlib.Path("other.md")
path.write_bytes(text.encode())
assert run("other.md").returncode == 0
got = path.read_bytes().decode()
start, end = got.index("<!-- toc -->"), got.index("<!-- /toc -->")
lines = [line for line in got[start:end].splitlines()[1:]]
assert lines[0] == "" and lines[-1] == "", lines
body = lines[1:-1]
assert body[0] == "- [Same](#same-2)" and body[1] == "  - [Deep](#deep-1)", body
assert body[2] == "- [snake_case and stress è](#snake_case-and-stress-è)", body
assert body[3].startswith("- [Bold: x") and body[4] == "- [Last, no newline](#last-no-newline)" and len(body) == 5, body
assert got[:start] == text[: text.index("<!-- toc -->")] and got[end:] == text[text.index("<!-- /toc -->") :]
assert run("other.md").returncode == 0 and path.read_bytes().decode() == got
for wrong in ("## a\n", "<!-- /toc -->\n<!-- toc -->\n## a\n", "<!-- toc -->\n## a\n"):
    path.write_text(wrong)
    done = run("other.md")
    assert done.returncode == 1 and done.stderr.strip() and path.read_text() == wrong, wrong
