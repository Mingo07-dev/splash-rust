//! The candidates of a draft's proposal and what each pair of tokens that may
//! follow each other scores.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/DraftSelector.cpp (Apache-2.0; see NOTICE). Changes: one lane;
//! the CPU walks the table the kernels leave, where upstream's next kernel
//! grows a tree from it.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{DRAFT_ROWS, GROUP_THREADS, MAX_LANES, dispatch};
use crate::Result;
use crate::qwen4::weights::Floats;

/// Tokens a proposal adds to its first row's.
pub const PROPOSED: u32 = DRAFT_ROWS - 1;
/// Tokens each of them is chosen from.
pub const CANDIDATES: u32 = 16;
/// Width of the rows of the codebooks.
pub const SELECTOR_RANK: u32 = 256;

/// Parts of a logits row, one a threadgroup, and the most the kernels take:
/// the table lies past the room of those.
const SHARDS: u32 = 8;
const MOST_SHARDS: u32 = 32;

/// `SelectorBatchParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SelectorParams {
    anchor: [u32; MAX_LANES],
    lanes: u32,
    vocabulary: u32,
    columns: u32,
    stride: u32,
    leading: u32,
    trailing: u32,
    shards: u32,
}

/// The tokens a logits row has a column for: the first ones, then the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Columns {
    /// How many of the first tokens.
    pub leading: u32,
    /// The token of the column after theirs.
    pub trailing: u32,
    pub count: u32,
}

impl Columns {
    /// Of a whole vocabulary.
    pub fn all(tokens: u32) -> Self {
        Self {
            leading: tokens,
            trailing: tokens,
            count: tokens,
        }
    }

    pub fn has(&self, token: u32) -> bool {
        let last = self.trailing + (self.count - self.leading);
        token < self.leading || (self.trailing..last).contains(&token)
    }
}

/// Where the kernels leave a proposal's candidates.
#[derive(Clone, Debug)]
pub struct SelectorScratch {
    partial_ids: Buffer,
    /// The shards' best logits, then the scores of the pairs.
    partial_values: Buffer,
    candidates: Buffer,
    unary: Buffer,
}

/// The candidates of each proposed token, best logit first.
#[derive(Clone, Debug, PartialEq)]
pub struct Lattice {
    /// By position and candidate.
    pub tokens: Vec<u32>,
    pub logits: Vec<f32>,
    /// By position, the candidate before (the first stands for the block's
    /// first token at position 0) and candidate.
    pub edges: Vec<f32>,
}

impl SelectorScratch {
    pub fn new(device: &Device) -> Result<Self> {
        let shared = |values: u32| device.buffer(values as usize * 4, Storage::Shared);
        let partials = PROPOSED * MOST_SHARDS * CANDIDATES;
        let entries = PROPOSED * CANDIDATES;
        Ok(Self {
            partial_ids: shared(partials)?,
            partial_values: shared(partials + entries * CANDIDATES)?,
            candidates: shared(entries)?,
            unary: shared(entries)?,
        })
    }

    /// What the last [`draft_select`] left; its graph must have run.
    pub fn read(&self) -> Result<Lattice> {
        let table = (PROPOSED * MOST_SHARDS * CANDIDATES) as usize;
        Ok(Lattice {
            tokens: self.candidates.read::<u32>()?,
            logits: self.unary.read::<f32>()?,
            edges: self.partial_values.read::<f32>()?.split_off(table),
        })
    }
}

/// Scores the candidates that follow `anchor`, the token of the block's first
/// row, by the f32 `logits` of its rows, those of the tokens `columns`, and
/// their projected `hidden` ones. A pair's codebooks have a row for each token
/// before, and for each after.
pub fn draft_select(
    graph: &mut CommandGraph,
    (logits, columns): (&Buffer, Columns),
    hidden: &Buffer,
    [predecessor, successor]: [&Floats; 2],
    anchor: u32,
    scratch: &SelectorScratch,
) {
    let mut anchors = [0; MAX_LANES];
    anchors[0] = anchor;
    let params = SelectorParams {
        anchor: anchors,
        lanes: 1,
        vocabulary: successor.rows,
        columns: columns.count,
        stride: columns.count,
        leading: columns.leading,
        trailing: columns.trailing,
        shards: SHARDS,
    };
    let SelectorScratch {
        partial_ids,
        partial_values,
        candidates,
        unary,
    } = scratch;
    graph.push(dispatch(
        PipelineKey::new("draft_select_top16_sharded"),
        [logits, partial_ids, partial_values]
            .map(Buffer::clone)
            .to_vec(),
        &params,
        Size3::linear(PROPOSED * SHARDS),
        GROUP_THREADS,
    ));
    graph.push(dispatch(
        PipelineKey::new("draft_select_edges"),
        [
            partial_ids,
            partial_values,
            candidates,
            unary,
            hidden,
            &predecessor.buffer,
            &successor.buffer,
        ]
        .map(Buffer::clone)
        .to_vec(),
        &params,
        Size3::linear(PROPOSED),
        GROUP_THREADS,
    ));
}
