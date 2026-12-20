#!/usr/bin/env bash
# Copies the pinned paperniuk/splash production Metal kernels and their ABI
# headers into kernels/src/, keeping upstream's relative layout (the sources
# include "metal/abi/..." and "metal/kernels/common/..."), and prepends a change
# notice to each file. Needs reference/ from scripts/fetch-reference.sh.
# Re-running replaces kernels/src/metal/ wholesale.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
ref="$root/reference/paperniuk-splash-1.8.2-m1"
commit="9fbac1eeda90a5836629f0e8c01a4c333bb0d211"
dest="$root/kernels/src"
dirs=(metal/abi metal/kernels/common metal/kernels/prefill metal/kernels/decode metal/kernels/shared)

actual="$(git -C "$ref" rev-parse HEAD)"
if [[ "$actual" != "$commit" ]]; then
  echo "error: $ref is at $actual, expected $commit" >&2
  exit 1
fi

rm -rf "$dest/metal"
cd "$ref/runtime"
find "${dirs[@]}" -type f \( -name '*.metal' -o -name '*.h' \) | sort | while read -r file; do
  mkdir -p "$dest/$(dirname "$file")"
  {
    printf '// splash-rust: copied unchanged from paperniuk/splash tag 1.8.2-m1\n'
    printf '// (%s), runtime/%s. Apache-2.0; see NOTICE.\n' "${commit:0:8}" "$file"
    cat "$file"
  } > "$dest/$file"
done
echo "copied $(find "$dest/metal" -type f | wc -l | tr -d ' ') files into kernels/src/metal"
