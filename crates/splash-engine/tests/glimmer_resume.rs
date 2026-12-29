//! One sequence used again on Muse Glimmer, against a new one for each prompt,
//! also where it goes on from a copy of its states.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> SPLASH_RUST_GLIMMER_DRAFT=<folder>
//! cargo test -p splash-engine --release --test glimmer_resume -- --ignored
//! --nocapture`, with the files of `scripts/oracle/dump_teacher_logits.py
//! --family glimmer` in `testdata/oracle/glimmer/decode/teacher` and those of
//! `scripts/oracle/dump_long.py --family glimmer` in
//! `testdata/oracle/glimmer/long`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use common::resume::{Prompts, SEED, other_prompts, prompts_that_begin_alike};
use splash_engine::decode::Sequence;
use splash_metal::Device;

/// Tokens after a copy: more than the sliding layers' ring holds, so that they
/// write over all that the copy is of.
const REST: usize = 5300;

/// All in one test: two would load the model twice at once.
#[test]
#[ignore = "needs Glimmer's GGUF and its draft (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_DRAFT)"]
fn a_used_sequence_chooses_a_new_ones_tokens() {
    let file = common::glimmer();
    let device = Device::new().unwrap();
    let model = common::load_glimmer(&device, &file);
    let draft = common::glimmer_draft(&device, &file, &model);
    let prompts = Prompts::read("glimmer/", REST, [8, 80]);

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
