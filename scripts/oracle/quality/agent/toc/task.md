Write `toc.py`: `python3 toc.py FILE.md` puts a table of contents into a Markdown file, between the lines
`<!-- toc -->` and `<!-- /toc -->`, and leaves every other byte as it is.

- One line for each heading of level 2 or 3 after the closing marker: `- [Text](#slug)`, those of level 3
  indented by two spaces. Headings are lines that begin with `## ` or `### `; trailing `#`s and spaces are
  not part of the text. Lines inside code fences (``` or ~~~, closed by the same characters, at least as
  many as opened) are no headings.
- In the text, `[a](url)` counts as `a`, and `*`, `_` around words and backticks are dropped.
- The slug is the text in lower case, without anything but letters, digits, spaces, `-` and `_`, then
  with every space as `-`. The second heading with the same slug gets `-1`, the third `-2`; headings of
  every level count, also those before the markers.
- Between the markers there is an empty line, the list, and an empty line; what was there goes away. Run
  twice, it changes nothing the second time.
- Without both markers, in this order, it exits with status 1, a message on stderr and the file as it was.

Try it on `guide.md`, and leave that file with its table of contents.
