#!/usr/bin/env bash
# Builds upstream's teacher-logits oracle tool (paperniuk/splash) in a read-only
# clone made by scripts/fetch-reference.sh, into its gitignored build/: 1.8.2-m1
# for M6 (the default), 1.9.1-m1.1 for Muse Glimmer.
# Only the binary's file target is built: the Makefile's phony teacher-logits
# target would also run the tool and needs upstream's Python .venv. No network.
#
# Usage: scripts/oracle/build-teacher-logits.sh [1.8.2-m1|1.9.1-m1.1]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
version="${1:-1.8.2-m1}"
target="build/engine-tests/teacher-logits"

case "$version" in
  1.8.2-m1 | 1.9.1-m1.1) ;;
  *)
    echo "error: no pin of version $version (1.8.2-m1 or 1.9.1-m1.1)" >&2
    exit 1
    ;;
esac
ref="$root/reference/paperniuk-splash-$version"

if [ ! -d "$ref/.git" ]; then
  echo "error: $ref is missing: run scripts/fetch-reference.sh" >&2
  exit 1
fi

make -C "$ref" -j"$(sysctl -n hw.ncpu)" "$target"
echo "teacher-logits from $(git -C "$ref" rev-parse HEAD): $ref/$target"
