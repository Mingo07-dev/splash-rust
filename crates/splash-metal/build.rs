//! Compiles the production Metal kernels in `kernels/src/metal/kernels/{prefill,decode,shared}`
//! into `splash.metallib` in `OUT_DIR`, with splash-m1's production flags (paperniuk/splash
//! 1.8.2-m1 Makefile, `PROD_METALFLAGS`), and exports its path as `SPLASH_METALLIB`.
//! The experts' MMA passes are compiled once more into `staged_experts.metallib`
//! (`SPLASH_STAGED_EXPERTS_METALLIB`), as upstream's tests build them: there a
//! row's bits do not depend on the rows that share its tile.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::thread;

const PHASE_DIRS: [&str; 3] = ["prefill", "decode", "shared"];
const MACOS_MIN_VERSION: &str = "26.4";
/// The experts' MMA passes, and what makes them declare function constant 6.
const EXPERTS: &str = "shared/moe_gguf_mma.metal";
const STAGED_TILES: &str = "-DSPLASH_MMA_STAGED_TILES";

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let include_root = manifest.join("../../kernels/src");
    let kernel_root = include_root.join("metal/kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let air_dir = out_dir.join("air");
    let metallib = out_dir.join("splash.metallib");
    let staged = out_dir.join("staged_experts.metallib");

    println!("cargo:rerun-if-changed={}", include_root.display());
    println!("cargo:rustc-env=SPLASH_METALLIB={}", metallib.display());
    println!(
        "cargo:rustc-env=SPLASH_STAGED_EXPERTS_METALLIB={}",
        staged.display()
    );

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let sources = kernel_sources(&kernel_root);
    fs::create_dir_all(&air_dir).expect("create air dir");
    let mut jobs: Vec<Job> = sources
        .iter()
        .map(|source| Job {
            source: source.clone(),
            air: air_dir.join(air_name(source, &kernel_root)),
            define: None,
        })
        .collect();
    let staged_air = air_dir.join("staged_experts.air");
    jobs.push(Job {
        source: kernel_root.join(EXPERTS),
        air: staged_air.clone(),
        define: Some(STAGED_TILES),
    });
    compile_all(&jobs, &include_root);
    let airs: Vec<&Path> = jobs[..sources.len()].iter().map(|j| &*j.air).collect();
    link(&airs, &metallib);
    link(&[&staged_air], &staged);
}

/// A kernel source to compile to `air`.
struct Job {
    source: PathBuf,
    air: PathBuf,
    define: Option<&'static str>,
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

/// Compiles all `jobs` in parallel.
fn compile_all(jobs: &[Job], include_root: &Path) {
    let queue = Mutex::new(jobs.iter().collect::<Vec<_>>());
    let workers = thread::available_parallelism().map_or(4, |n| n.get());
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let Some(job) = next_job(&queue) {
                    compile(job, include_root);
                }
            });
        }
    });
}

fn next_job<'a>(queue: &Mutex<Vec<&'a Job>>) -> Option<&'a Job> {
    queue.lock().expect("job queue").pop()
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

fn compile(job: &Job, include_root: &Path) {
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-std=metal4.0", "-O3"])
        .args(["-Wall", "-Wextra", "-Werror"])
        .arg(format!("-mmacosx-version-min={MACOS_MIN_VERSION}"))
        .args(job.define)
        .arg("-I")
        .arg(include_root)
        .arg("-c")
        .arg(&job.source)
        .arg("-o")
        .arg(&job.air));
}

fn link(airs: &[&Path], metallib: &Path) {
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .args(airs)
        .arg("-o")
        .arg(metallib));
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
