//! Compiles the production Metal kernels in `kernels/src/metal/kernels/{prefill,decode,shared}`
//! into `splash.metallib` in `OUT_DIR`, with splash-m1's production flags (paperniuk/splash
//! 1.8.2-m1 Makefile, `PROD_METALFLAGS`), and exports its path as `SPLASH_METALLIB`.
//! A kernel is compiled again only once a file it includes, or this one, is newer.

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
    let jobs: Vec<Job> = sources
        .iter()
        .map(|source| Job {
            source: source.clone(),
            air: air_dir.join(air_name(source, &kernel_root)),
        })
        .collect();
    let build_script = manifest.join("build.rs");
    let stale = jobs.iter().filter(|job| !job.is_fresh(&build_script));
    compile_all(stale.collect(), &include_root);
    link(&jobs, &metallib);
}

/// A kernel source to compile to `air`.
struct Job {
    source: PathBuf,
    air: PathBuf,
}

impl Job {
    /// Where the compiler lists the files that `air` was made of, as a make rule.
    fn dependencies(&self) -> PathBuf {
        self.air.with_extension("d")
    }

    /// Whether `air` is newer than `build_script` and all it was made of.
    fn is_fresh(&self, build_script: &Path) -> bool {
        let modified = |path: &Path| fs::metadata(path).and_then(|m| m.modified()).ok();
        let Some(built) = modified(&self.air) else {
            return false;
        };
        let Ok(rule) = fs::read_to_string(self.dependencies()) else {
            return false;
        };
        let older = |path: &Path| modified(path).is_some_and(|time| time < built);
        let Some((_, files)) = rule.split_once(": ") else {
            return false;
        };
        // A path with a space is cut, found nowhere and so never fresh.
        let mut files = files.split_whitespace().filter(|&part| part != "\\");
        older(build_script) && files.all(|file| older(Path::new(file)))
    }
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
fn compile_all(jobs: Vec<&Job>, include_root: &Path) {
    let queue = Mutex::new(jobs);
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
        .arg("-I")
        .arg(include_root)
        .args(["-MMD", "-MF"])
        .arg(job.dependencies())
        .arg("-c")
        .arg(&job.source)
        .arg("-o")
        .arg(&job.air));
}

fn link(jobs: &[Job], metallib: &Path) {
    run(Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .args(jobs.iter().map(|job| &job.air))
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
