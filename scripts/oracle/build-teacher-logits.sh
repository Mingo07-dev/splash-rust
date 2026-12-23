#!/usr/bin/env bash
# Builds upstream's teacher-logits oracle tool (paperniuk/splash 1.8.2-m1) in the
# read-only clone made by scripts/fetch-reference.sh, into its gitignored build/.
# Only the binary's file target is built: the Makefile's phony teacher-logits
# target would also run the tool and needs upstream's Python .venv. No network.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ref="$root/reference/paperniuk-splash-1.8.2-m1"
target="build/engine-tests/teacher-logits"

if [ ! -d "$ref/.git" ]; then
  echo "error: $ref is missing: run scripts/fetch-reference.sh" >&2
  exit 1
fi

make -C "$ref" -j"$(sysctl -n hw.ncpu)" "$target"
echo "teacher-logits from $(git -C "$ref" rev-parse HEAD): $ref/$target"
