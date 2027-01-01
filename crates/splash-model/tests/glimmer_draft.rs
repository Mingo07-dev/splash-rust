//! Muse Glimmer's draft after the target's rows, against what upstream's
//! proposed. Of the target it takes the embedding and the head alone.
//!
//! Run: `SPLASH_RUST_GLIMMER_DRAFT=<folder> SPLASH_RUST_GLIMMER_GGUF=<path>
//! cargo test -p splash-model --release --test glimmer_draft -- --ignored
//! --nocapture`, with what `scripts/oracle/dump_teacher_logits.py --family
//! glimmer --draft` writes.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::path::PathBuf;

use common::draft::{STARTS, Upstream, assert_agrees, propose};
use common::glimmer::{Glimmer, HIDDEN};
use common::ids_of;
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::Result;
use splash_model::draft::Draft;
use splash_model::glimmer::dimensions::{GLIMMER_30B, inverse_frequencies};
use splash_model::glimmer::weights::{EmbeddingWeights, HeadWeights, TokenRows};
use splash_model::ops::{MAX_PROMPT_ROWS, embed_rows};
use splash_model::planes::Planes;
use splash_model::selection::RowMode;
use splash_model::target::{DraftTarget, TargetSizes};

/// Error of the best candidates' logits, and of their edges, on the tiles that
/// the draft takes by itself (0.165 at most when measured); upstream's leave its
/// bits.
const LOGIT_ERROR: f32 = 0.3;

/// What the draft shares with its target, without the layers between.
struct Ends<'a> {
    embedding: EmbeddingWeights<'a>,
    head: HeadWeights,
}

impl DraftTarget for Ends<'_> {
    fn sizes(&self) -> TargetSizes {
        GLIMMER_30B.sizes()
    }

    fn embed_tokens(
        &self,
        graph: &mut CommandGraph,
        device: &Device,
        tokens: &[u32],
        output: &Buffer,
    ) -> Result<()> {
        let TokenRows { table, places } = &self.embedding.rows(device, tokens)?;
        let hidden = GLIMMER_30B.hidden;
        embed_rows(graph, places, table, output, table.count, hidden);
        Ok(())
    }

    fn inverse_frequencies(&self, theta: f32, pairs: u32) -> Vec<f32> {
        inverse_frequencies(theta, pairs)
    }

    fn vocabulary_head(&self) -> &Planes {
        &self.head.output
    }
}

#[test]
#[ignore = "needs the draft (SPLASH_RUST_GLIMMER_DRAFT) and Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn the_draft_proposes_upstreams_tokens() {
    let glimmer = Glimmer::open();
    let device = &glimmer.device;
    let folder = std::env::var("SPLASH_RUST_GLIMMER_DRAFT").expect("set SPLASH_RUST_GLIMMER_DRAFT");
    let loader = glimmer.loader();
    let target = Ends {
        embedding: EmbeddingWeights::open(device, &glimmer.file, &GLIMMER_30B).unwrap(),
        head: loader.head().unwrap(),
    };
    let folder = PathBuf::from(folder);
    let mut draft = Draft::with_heads(device, &folder, &target, Vec::new()).unwrap();
    let scratch = draft.scratch(device, MAX_PROMPT_ROWS).unwrap();
    let ids = ids_of("glimmer/long", STARTS[2] + 1);
    let width = draft.dims.captured_layers.len() * HIDDEN;
    // Upstream's tiles first: theirs are the check that holds on any file.
    for (mode, bound) in [(RowMode::Shared, 0.0), (RowMode::Independent, LOGIT_ERROR)] {
        draft.linear.mode = mode;
        for start in STARTS {
            let upstream = Upstream::read("glimmer/", start);
            assert_eq!(upstream.captured.len(), start * width);
            assert_eq!(upstream.anchor, ids[start]);
            let captured = device.buffer_with(&upstream.captured).unwrap();
            let (both, tokens) = ((&target, &draft), &ids[..start]);
            let proposed = propose(device, both, &captured, tokens, upstream.anchor, &scratch);
            let label = format!("after {start}, {mode:?}");
            assert_agrees(&label, &proposed, &upstream.lattice, bound);
        }
    }
}
