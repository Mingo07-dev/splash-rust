//! One sequence used again on NemoChonk, against a new one for each prompt,
//! also where it goes on from a copy of its states.
//!
//! Run: `SPLASH_RUST_NEMO_GGUF=<path> SPLASH_RUST_NEMO_DRAFT=<folder> cargo
//! test -p splash-engine --release --test nemo_resume -- --ignored
//! --nocapture`, with the files of `scripts/oracle/dump_nemo.py` (`tokens` and
//! `decode`) in `testdata/oracle/nemo`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::resume::{Prompts, SEED, other_prompts, prompts_that_begin_alike};
use splash_engine::decode::Sequence;
use splash_metal::Device;

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs NemoChonk's GGUF and its draft (SPLASH_RUST_NEMO_GGUF, SPLASH_RUST_NEMO_DRAFT)"]
fn a_used_sequence_chooses_a_new_ones_tokens() {
    let file = common::nemo();
    let device = Device::new().unwrap();
    let model = common::load_nemo(&device, &file);
    let draft = common::nemo_draft(&device, &file, &model);
    let ids = common::long_ids("nemo/long");
    let long = [4096, 8192].map(|length| ids[..length].to_vec());
    let prompts = Prompts::with_long("nemo/", long, 2500, [4, 18]);

    for drafted in [false, true] {
        println!("draft {drafted}");
        let new = |room: usize, sampling| {
            let empty = Sequence::new(&device, &model, room as u32).unwrap();
            let empty = empty.with_sampling(sampling, SEED).unwrap();
            match drafted {
                true => empty.with_draft(&draft).unwrap(),
                false => empty,
            }
        };
        other_prompts(&prompts, &new);
        // Its draws tell a draft that has lost something, too.
        if drafted {
            prompts_that_begin_alike(&prompts, &new);
        }
    }
}
