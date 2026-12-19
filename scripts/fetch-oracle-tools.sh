#!/usr/bin/env bash
# Creates the gitignored .venv-oracle/ with pinned Python tools used only to
# produce reference outputs for tests (gguf-py dequantisation). Downloads from
# PyPI happen only here. Idempotent: an existing venv with the pins is kept.
set -euo pipefail

GGUF_VERSION="0.19.0"
NUMPY_VERSION="2.5.5"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$root/.venv-oracle"
py="$venv/bin/python"

installed() {
  "$py" -I -m pip show "$1" 2>/dev/null | awk '/^Version:/ {print $2}'
}

if [ -x "$py" ] && [ "$(installed gguf)" = "$GGUF_VERSION" ] && [ "$(installed numpy)" = "$NUMPY_VERSION" ]; then
  echo "ok (already pinned): gguf $GGUF_VERSION, numpy $NUMPY_VERSION"
  exit 0
fi

python3 -m venv --clear "$venv"
"$py" -I -m pip install --quiet --disable-pip-version-check --only-binary=:all: \
  "numpy==$NUMPY_VERSION" "gguf==$GGUF_VERSION"
"$py" -I -c "import gguf, gguf.quants, numpy; print('gguf', '$GGUF_VERSION', 'numpy', numpy.__version__)"
"$py" -I -m pip freeze --all >"$venv/PINS.txt"
echo "wrote $venv/PINS.txt"
