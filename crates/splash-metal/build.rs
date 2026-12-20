//! Compiles the production Metal kernels in `kernels/src/metal/kernels/{prefill,decode,shared}`
//! into `splash.metallib` in `OUT_DIR`, with splash-m1's production flags (paperniuk/splash
//! 1.8.2-m1 Makefile, `PROD_METALFLAGS`), and exports its path as `SPLASH_METALLIB`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::thread;

const PHASE_DIRS: [&str; 3] = ["prefill", "decode", "shared"];
const MACOS_MIN_VERSION: &str = "26.4";

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let include_root = manifest.join("../../kernels/src");
    let kernel_root = include_root.join("metal/kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let air_dir = out_dir.join("air");
    let metallib = out_dir.join("splash.metallib");

    println!("cargo:rerun-if-changed={}", include_root.display());
    println!("cargo:rustc-env=SPLASH_METALLIB={}", metallib.display());

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let sources = kernel_sources(&kernel_root);
    fs::create_dir_all(&air_dir).expect("create air dir");
    let airs = compile_all(&sources, &kernel_root, &include_root, &air_dir);
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .args(&airs)
        .arg("-o")
        .arg(&metallib));
}

/// Every `.metal` file of the production phase directories, sorted.
fn kernel_sources(kernel_root: &Path) -> Vec<PathBuf> {
    let mut sources = Vec::new();
    for dir in PHASE_DIRS {
        for entry in fs::read_dir(kernel_root.join(dir)).expect("read kernel dir") {
            let path = entry.expect("kernel dir entry").path();
            if path.extension().is_some_and(|ext| ext == "metal") {
                sources.push(path);
            }
        }
    }
    sources.sort();
    sources
}

/// Compiles `sources` to `.air` files in parallel; returns their paths in source order.
fn compile_all(
    sources: &[PathBuf],
    kernel_root: &Path,
    include_root: &Path,
    air_dir: &Path,
) -> Vec<PathBuf> {
    let airs: Vec<PathBuf> = sources
        .iter()
        .map(|source| air_dir.join(air_name(source, kernel_root)))
        .collect();
    let jobs: Mutex<Vec<(&PathBuf, &PathBuf)>> = Mutex::new(sources.iter().zip(&airs).collect());
    let workers = thread::available_parallelism().map_or(4, |n| n.get());
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let Some((source, air)) = next_job(&jobs) {
                    compile(source, air, include_root);
                }
            });
        }
    });
    airs
}

fn next_job<'a>(
    jobs: &Mutex<Vec<(&'a PathBuf, &'a PathBuf)>>,
) -> Option<(&'a PathBuf, &'a PathBuf)> {
    jobs.lock().expect("job queue").pop()
}

/// `shared/row_copy.metal` -> `shared_row_copy.air`.
fn air_name(source: &Path, kernel_root: &Path) -> String {
    let relative = source
        .strip_prefix(kernel_root)
        .expect("source under kernel root");
    relative
        .with_extension("air")
        .to_string_lossy()
        .replace('/', "_")
}

fn compile(source: &Path, air: &Path, include_root: &Path) {
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-std=metal4.0", "-O3"])
        .args(["-Wall", "-Wextra", "-Werror"])
        .arg(format!("-mmacosx-version-min={MACOS_MIN_VERSION}"))
        .arg("-I")
        .arg(include_root)
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(air));
}

fn run(command: &mut Command) {
    let output = command.output().unwrap_or_else(|err| {
        panic!("cannot run {command:?}: {err}; the Xcode Metal toolchain is required (xcrun metal)")
    });
    if !output.status.success() {
        panic!(
            "{command:?} failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
