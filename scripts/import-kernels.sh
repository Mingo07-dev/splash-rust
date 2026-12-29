#!/usr/bin/env bash
# Copies the pinned paperniuk/splash production Metal kernels and their ABI
# headers into kernels/src/, keeping upstream's relative layout (the sources
# include "metal/abi/..." and "metal/kernels/common/..."), and prepends a change
# notice to each file: those of 1.8.2-m1, but for the few that Muse Glimmer's
# vision tower takes from 1.9.1-m1.1, and the faster MMA tile of it. Needs reference/ from
# scripts/fetch-reference.sh.
# Re-running replaces only the files it copied: those rewritten here and our own
# stay as they are.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/kernels/src"
dirs=(metal/abi metal/kernels/common metal/kernels/prefill metal/kernels/decode metal/kernels/shared)
newer=(
  metal/abi/Vision.h
  metal/kernels/common/gguf_mma_tile.h
  metal/kernels/shared/muse_glimmer_vision.metal
  metal/kernels/shared/vision_mma.metal
)

# Goes to the runtime folder of the clone of tag $1, which must be at commit $2.
enter_pin() {
  local ref="$root/reference/paperniuk-splash-$1" actual
  actual="$(git -C "$ref" rev-parse HEAD)"
  if [[ "$actual" != "$2" ]]; then
    echo "error: $ref is at $actual, expected $2" >&2
    exit 1
  fi
  cd "$ref/runtime"
}

# Copies the files named on stdin from the pin of tag $1 and commit $2, but for
# those that are here already.
copy_from() {
  local file
  while read -r file; do
    if [[ -e "$dest/$file" ]]; then
      echo "kept $file: $(head -1 "$dest/$file" | cut -d' ' -f3-)"
      continue
    fi
    mkdir -p "$dest/$(dirname "$file")"
    {
      printf '// splash-rust: copied unchanged from paperniuk/splash tag %s\n' "$1"
      printf '// (%s), runtime/%s. Apache-2.0; see NOTICE.\n' "${2:0:8}" "$file"
      cat "$file"
    } > "$dest/$file"
  done
}

mkdir -p "$dest/metal"
find "$dest/metal" -type f | while read -r file; do
  if head -1 "$file" | grep -q '^// splash-rust: copied unchanged'; then
    rm "$file"
  fi
done

pin=(1.9.1-m1.1 353ce8f38de175534a11f151dcdd633411feaa04)
enter_pin "${pin[@]}"
printf '%s\n' "${newer[@]}" | copy_from "${pin[@]}"

pin=(1.8.2-m1 9fbac1eeda90a5836629f0e8c01a4c333bb0d211)
enter_pin "${pin[@]}"
find "${dirs[@]}" -type f \( -name '*.metal' -o -name '*.h' \) | sort | copy_from "${pin[@]}"

echo "kernels/src/metal has $(find "$dest/metal" -type f | wc -l | tr -d ' ') files"
