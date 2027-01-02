#!/bin/sh
# Makes the program others can run without building it: a zip of `splash`, its
# kernels (`splash.metallib`, which the program looks for beside itself) and
# the licences, in target/package/.
#
#   scripts/package.sh            signed for this Mac only; others must allow it
#   SPLASH_SIGN_IDENTITY="Developer ID Application: NAME (TEAM)" \
#   SPLASH_NOTARY_PROFILE=<name> scripts/package.sh
#                                 signed and notarised by Apple
#
# The profile is made once, by hand: `xcrun notarytool store-credentials <name>`
# asks for the Apple ID, the team and an app-specific password and keeps them
# in the keychain. This script reads none of them. It publishes nothing.
set -eu

cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
name="splash-rust-$version-macos-arm64"
out="$PWD/target/package"
folder="$out/$name"
# Out of the home folder: the program keeps the path its kernels were built at.
build=/private/tmp/splash-rust-package

CARGO_TARGET_DIR="$build" RUSTFLAGS="--remap-path-prefix=$HOME=/home" \
    cargo build --release --locked -p splash
metallib=$(ls -t "$build"/release/build/splash-metal/*/out/splash.metallib | head -n 1)

mkdir -p "$folder"
cp "$build/release/splash" "$metallib" LICENSE NOTICE THIRD_PARTY_NOTICES.md README.md "$folder/"
strip -x "$folder/splash"
cargo metadata --format-version 1 --locked --filter-platform aarch64-apple-darwin |
    python3 -I scripts/crate-licences.py >"$folder/CRATES.txt"

for file in "$folder"/*; do
    if LC_ALL=C grep -q -a -F "$HOME" "$file"; then
        echo "$file names your home folder: not packaged" >&2
        exit 1
    fi
done

if [ -n "${SPLASH_SIGN_IDENTITY:-}" ]; then
    codesign --force --options runtime --timestamp --sign "$SPLASH_SIGN_IDENTITY" "$folder/splash"
else
    codesign --force --sign - "$folder/splash"
fi
codesign --verify --strict "$folder/splash"

ditto -c -k --norsrc --keepParent "$folder" "$out/$name.zip"
if [ -n "${SPLASH_NOTARY_PROFILE:-}" ]; then
    xcrun notarytool submit "$out/$name.zip" --keychain-profile "$SPLASH_NOTARY_PROFILE" --wait
fi
(cd "$out" && shasum -a 256 "$name.zip" | tee "$name.zip.sha256")
