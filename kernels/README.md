# Metal kernels

Build plan (nothing is built yet).

- Sources: `.metal` files copied from the pinned upstream and paperniuk
  references (see `scripts/fetch-reference.sh`) go in `kernels/src/`, each with
  a change notice naming the upstream file.
- Compile each file: `xcrun -sdk macosx metal -std=metal4.0 -c src/<name>.metal -o <name>.air`.
- Link: `xcrun -sdk macosx metallib *.air -o splash.metallib` (the metallib is
  gitignored). A future `build.rs` in `splash-metal` runs both steps.
- Apple7/8 simdgroup paths (M1) come first; the Apple9 path is kept compiling.
- Kernels are rewritten only where a measurement justifies it.
- Requires the Xcode Metal toolchain (`xcrun -sdk macosx metal --version`).
