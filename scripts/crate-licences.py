"""Writes the licences of the crates linked into `splash`, from `cargo metadata` on stdin.

Fails when a crate ships no licence text, which then has to be added by hand.
"""

import json
import pathlib
import sys

# The licence text of repositories whose crates ship none, kept beside this script.
# objc2: LICENSE-MIT.txt of https://github.com/madsmtm/objc2 at ee9a7ada2131.
KEPT = {"https://github.com/madsmtm/objc2": "licence-objc2.txt"}


def texts(package):
    folder = pathlib.Path(package["manifest_path"]).parent
    names = ("LICENSE", "LICENCE", "COPYING", "UNLICENSE", "NOTICE")
    found = sorted(f for f in folder.iterdir() if f.is_file() and f.name.upper().startswith(names))
    kept = KEPT.get(package["repository"])
    return found or ([pathlib.Path(__file__).with_name(kept)] if kept else [])


def linked(metadata):
    """The packages `splash` needs at run time, its own workspace left out."""
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    packages = {package["id"]: package for package in metadata["packages"]}
    waiting = [i for i in metadata["workspace_members"] if packages[i]["name"] == "splash"]
    seen = set()
    while waiting:
        package = waiting.pop()
        if package in seen:
            continue
        seen.add(package)
        waiting += [
            dep["pkg"] for dep in nodes[package]["deps"]
            if any(kind["kind"] is None for kind in dep["dep_kinds"])
        ]
    members = set(metadata["workspace_members"])
    return sorted((packages[i] for i in seen - members), key=lambda p: (p["name"], p["version"]))


def main():
    packages = linked(json.load(sys.stdin))
    missing = []
    print("The Rust crates linked into splash, and their licences.")
    for package in packages:
        found = texts(package)
        if not found:
            missing.append(f"{package['name']} {package['version']} ({package['license']}, {package['repository']})")
        print(f"\n{'=' * 78}\n{package['name']} {package['version']}: {package['license']}")
        for file in found:
            print(f"\n--- {file.name}\n\n{file.read_text(errors='replace').strip()}")
    if missing:
        sys.exit("no licence text in: " + ", ".join(missing))


if __name__ == "__main__":
    main()
