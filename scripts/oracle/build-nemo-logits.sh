#!/usr/bin/env bash
# Builds nemo_logits.mm against the library of iansltx's engine, the oracle of NemoChonk Nano,
# into gitignored testdata/oracle/nemo/bin/. The engine's folder, already built (`make`), is only
# read. No network.
#
# Usage: SPLASH_RUST_NEMO_ENGINE=<folder> scripts/oracle/build-nemo-logits.sh
set -euo pipefail

pin="bb82b06f"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
engine="${SPLASH_RUST_NEMO_ENGINE:?set it to the folder of the engine}"
library="$engine/build/engine/libsplash.a"
out="$root/testdata/oracle/nemo/bin"

if [ ! -f "$library" ]; then
  echo "error: $library is missing: build the engine first" >&2
  exit 1
fi
head="$(git -C "$engine" rev-parse HEAD)"
case "$head" in
  "$pin"*) ;;
  *)
    echo "error: the engine is at $head, not at the pin $pin" >&2
    exit 1
    ;;
esac

mkdir -p "$out"
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$engine/runtime" \
  -mmacosx-version-min=26.4 -fobjc-arc "$root/scripts/oracle/nemo_logits.mm" "$library" \
  -framework Foundation -framework Metal -framework IOKit -framework IOSurface \
  -o "$out/nemo-logits"
echo "nemo-logits from $head: $out/nemo-logits"
