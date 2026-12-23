#!/usr/bin/env bash
# Builds the gitignored long oracle text testdata/oracle/long/haystack.txt from public-domain
# Project Gutenberg books, each pinned by SHA-256 (download from gutenberg.org happens only
# here). The Gutenberg header and footer are cut, line endings become \n, and the books are
# joined in a fixed order, separated by a blank line. Idempotent: an existing haystack with
# the pinned hash is kept. Used by dump_long.py and dump_teacher_logits.py --long.
set -euo pipefail

# id:sha256 of the raw pg<id>.txt, in haystack order (id: title, language).
BOOKS=(
  "1232:33496a305f7a4b933784fb5aec95f920fbc3d4687794817e4cc444aa6578d2e4"  # The Prince (essay, en)
  "1513:5a2037a19e60cccb67b3f5fc93a12cb65c58694ce6a1dc61d0d67d0d2502b3b4"  # Romeo and Juliet (play, en)
  "1012:568035b4af7bda4f69f8ed5dea160f59bcf5b9371c7f2a62a97f94b826c0c1c6"  # La Divina Commedia (poem, it)
  "1661:922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0"  # Adventures of Sherlock Holmes (stories, en)
  "1342:db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883"  # Pride and Prejudice (novel, en)
)
HAYSTACK_SHA256="6585d029dcc2f1136aeee68d75ae443b7672e4b882a075369c10ebf7b90454d5"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="$root/testdata/oracle/long"
haystack="$out/haystack.txt"

sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

if [ -f "$haystack" ] && [ "$(sha256 "$haystack")" = "$HAYSTACK_SHA256" ]; then
  echo "ok (already built): $haystack"
  exit 0
fi

mkdir -p "$out"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

: >"$work/haystack.txt"
first=1
for entry in "${BOOKS[@]}"; do
  id="${entry%%:*}"
  want="${entry##*:}"
  raw="$work/pg$id.txt"
  curl -fsSL -o "$raw" "https://www.gutenberg.org/cache/epub/$id/pg$id.txt"
  got="$(sha256 "$raw")"
  if [ "$got" != "$want" ]; then
    echo "error: pg$id.txt sha256 $got, expected $want" >&2
    exit 1
  fi
  [ "$first" = 1 ] || printf '\n' >>"$work/haystack.txt"
  first=0
  # Keep the lines between the START and END markers; drop the BOM and carriage returns.
  sed -e '1s/^\xEF\xBB\xBF//' -e 's/\r$//' "$raw" |
    awk '/^\*\*\* END OF/ {on = 0} on {print} /^\*\*\* START OF/ {on = 1}' \
      >>"$work/haystack.txt"
done

got="$(sha256 "$work/haystack.txt")"
if [ "$got" != "$HAYSTACK_SHA256" ]; then
  echo "error: haystack sha256 $got, expected $HAYSTACK_SHA256" >&2
  exit 1
fi
mv "$work/haystack.txt" "$haystack"

cat >"$out/SOURCES.md" <<'DOC'
# Long oracle text sources

`haystack.txt` joins these public-domain Project Gutenberg books (header and footer cut,
`\n` line endings), in this order, separated by a blank line. Built by
`scripts/oracle/fetch-long-text.sh`, which pins each download by SHA-256.

| Id | Title | Kind | URL |
|---|---|---|---|
| 1232 | The Prince | essay (English) | https://www.gutenberg.org/cache/epub/1232/pg1232.txt |
| 1513 | Romeo and Juliet | play (English) | https://www.gutenberg.org/cache/epub/1513/pg1513.txt |
| 1012 | La Divina Commedia di Dante | poem (Italian) | https://www.gutenberg.org/cache/epub/1012/pg1012.txt |
| 1661 | The Adventures of Sherlock Holmes | stories (English) | https://www.gutenberg.org/cache/epub/1661/pg1661.txt |
| 1342 | Pride and Prejudice | novel (English) | https://www.gutenberg.org/cache/epub/1342/pg1342.txt |
DOC
echo "wrote $haystack ($(wc -c <"$haystack" | tr -d ' ') bytes)"
