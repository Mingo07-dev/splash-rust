#!/bin/sh
# Packages `splash` and installs it for this user: the files in
# ~/.local/share/splash-rust, the command as ~/.local/bin/splash-rust.
# A server that runs the old one goes on with it until it is started again.
set -eu

cd "$(dirname "$0")/.."
scripts/package.sh
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
share="$HOME/.local/share/splash-rust"
mkdir -p "$share" "$HOME/.local/bin"
# Copied beside and then renamed: a running program keeps its own files.
for file in "target/package/splash-rust-$version-macos-arm64"/*; do
    name=$(basename "$file")
    cp "$file" "$share/.$name.new"
    mv -f "$share/.$name.new" "$share/$name"
done
ln -sf "$share/splash" "$HOME/.local/bin/splash-rust"
"$HOME/.local/bin/splash-rust" --help >/dev/null
echo "installed: $HOME/.local/bin/splash-rust"
