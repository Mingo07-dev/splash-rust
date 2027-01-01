//! Files of the oracle, mutated: no panic, no more memory than the bound, and
//! each answered within a second. Run with `--release -- --ignored`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use splash_image::{Budget, Processor, prepare};

/// The most this crate may hold at once on these files.
const BOUND: usize = 512 << 20;
/// Files of each format.
const COUNT: usize = 10_000;

static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: every call is passed on to the system's allocator, which keeps the
// contract; the counters do not touch the memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(held, Ordering::Relaxed);
        // SAFETY: the caller's layout is passed on.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the pointer came from `alloc` with this layout.
        unsafe { System.dealloc(pointer, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// A xorshift generator: the same files at every run.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound.max(1) as u64) as usize
    }
}

/// One to eight changes of a file: bytes set, bits flipped, cuts, repeats,
/// pieces of another file and numbers made large.
fn mutate(file: &mut Vec<u8>, other: &[u8], random: &mut Random) {
    for _ in 0..1 + random.below(8) {
        if file.is_empty() {
            return;
        }
        let at = random.below(file.len());
        let length = 1 + random.below(64);
        let end = (at + length).min(file.len());
        match random.below(8) {
            0 => file[at] = random.below(256) as u8,
            1 => file[at] ^= 1 << random.below(8),
            2 => file.truncate(at),
            3 => drop(file.drain(at..end)),
            4 => {
                let piece = file[at..end].to_vec();
                let to = random.below(file.len());
                file.splice(to..to, piece);
            }
            5 => {
                let from = random.below(other.len());
                let piece = &other[from..(from + length).min(other.len())];
                file.splice(at..at, piece.iter().copied());
            }
            6 => file[at..end].fill(0xff),
            // Headers lie in the first bytes: change those more often.
            _ => {
                let at = random.below(file.len().min(200));
                file[at] = [0, 1, 2, 0x7f, 0x80, 0xfe, 0xff][random.below(7)];
            }
        }
    }
}

/// The oracle's files of one kind.
fn seeds(extension: &str) -> Vec<Vec<u8>> {
    let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/oracle/glimmer/vision");
    let mut paths: Vec<_> = ["pictures", "sweep", "refused"]
        .iter()
        .flat_map(|folder| std::fs::read_dir(oracle.join(folder)).expect(folder))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|found| found == extension))
        .collect();
    paths.sort();
    paths
        .iter()
        .map(|path| std::fs::read(path).unwrap())
        // The large ones only make each round slower.
        .filter(|file| !file.is_empty() && file.len() < 100_000)
        .collect()
}

#[test]
#[ignore = "needs testdata/oracle/glimmer/vision"]
fn mutated_files_are_answered_within_the_bounds() {
    for extension in ["jpg", "png", "gif", "webp"] {
        let seeds = seeds(extension);
        assert!(!seeds.is_empty(), "no {extension} seed");
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let (mut accepted, mut slowest) = (0, Duration::ZERO);
        PEAK.store(0, Ordering::Relaxed);
        for round in 0..COUNT {
            let mut file = seeds[random.below(seeds.len())].clone();
            let other = &seeds[random.below(seeds.len())];
            mutate(&mut file, other, &mut random);
            let start = Instant::now();
            let processor = [Processor::Glimmer, Processor::Qwen4][round % 2];
            accepted += usize::from(prepare(&file, processor, Budget::default()).is_ok());
            let taken = start.elapsed();
            slowest = slowest.max(taken);
            assert!(
                taken < Duration::from_secs(1),
                "{extension} {round}: {taken:?}"
            );
        }
        let peak = PEAK.load(Ordering::Relaxed);
        println!(
            "{extension}: {COUNT} files from {} seeds, {accepted} accepted, slowest {slowest:?}, peak {} MiB",
            seeds.len(),
            peak >> 20
        );
        assert!(peak <= BOUND, "{extension}: {peak}");
    }
}
