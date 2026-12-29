//! One sequence used again on M6, against a new one for each prompt, also
//! where it goes on from a copy of its states.
//!
//! Run: `SPLASH_RUST_M6_GGUF=<path> SPLASH_RUST_DRAFT=<folder> cargo test
//! -p splash-engine --release --test m6_resume -- --ignored --nocapture`,
//! with the files of `scripts/oracle/dump_teacher_logits.py` in
//! `testdata/oracle/decode/teacher` and those of `scripts/oracle/dump_long.py`
//! in `testdata/oracle/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::resume::{Prompts, SEED, other_prompts, prompts_that_begin_alike};
use splash_engine::decode::Sequence;
use splash_metal::Device;

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs the M6 GGUF and its draft (SPLASH_RUST_M6_GGUF, SPLASH_RUST_DRAFT)"]
fn a_used_sequence_chooses_a_new_ones_tokens() {
    let file = common::m6();
    let device = Device::new().unwrap();
    let (model, draft) = common::load(&device, &file);
    let prompts = Prompts::read("", 2500, [4, 18]);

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
