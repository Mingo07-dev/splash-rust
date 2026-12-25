//! Choosing the token after each row of logits.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/Sampling.cpp and runtime/metal/abi/Sampling.h (Apache-2.0; see
//! NOTICE). Changes: no constraint masks and no excluded tokens; a draft's drawn
//! tokens are a chain, which the CPU drew.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::block::MAX_BLOCK_ROWS;
use super::tree::{Tree, chain_path, row_words};
use super::{CANDIDATES, GROUP_THREADS, PROPOSED, dispatch};
use crate::sampling::{Sampling, TREE_CHILDREN, UNIFORMS, VERIFY_ROWS};
use crate::{ModelError, Result};

/// The most lanes of one dispatch.
pub const MAX_LANES: usize = 8;
/// Parts of a logits row searched by a threadgroup each.
const SHARDS: u32 = 16;
const REDUCE_THREADS: u32 = 32;
/// Threads of the groups that search and draw from a row, and the groups and
/// ranges of the vocabulary a draw takes.
const VOCABULARY_THREADS: u32 = 1024;
const VOCABULARY_GROUPS: u32 = 8;
const VOCABULARY_RANGES: u32 = 256;
/// Bytes of `TargetShardMass` and `TargetVocabularyRow`, and of
/// `TargetVocabularyRange`.
const MASS_BYTES: u32 = 12;
const RANGE_BYTES: u32 = 8;

/// The bit of a token's penalty word that tells it is in the prompt.
pub const PENALTY_PROMPT: u32 = 0x8000_0000;
/// The bits that count how often it is in the output.
pub const PENALTY_COUNT: u32 = 0x7fff_ffff;
/// What a row without a logit to choose by selects, and where one that tests
/// no token finds what its draft drew.
const NO_TOKEN: u32 = 0xFFFF_FFFF;
/// `kNoDraw`: no further token to test.
const NO_DRAW: u8 = 0xFF;

/// The logits rows of one lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneRows {
    pub first: u32,
    pub rows: u32,
}

/// A token that a draft drew to follow a row, and what it drew it from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drawn {
    pub candidates: [u32; CANDIDATES as usize],
    /// How likely it was to draw each.
    pub shares: [f32; CANDIDATES as usize],
    /// The one drawn, by its place among them.
    pub place: usize,
}

impl Drawn {
    pub fn token(&self) -> u32 {
        self.candidates[self.place]
    }
}

/// What a lane's rows follow when a draft guessed all of it but the first.
#[derive(Clone, Copy, Debug)]
pub struct Guesses<'a> {
    /// The token of each row.
    pub tokens: &'a [u32],
    /// The rows that each follows.
    pub tree: &'a Tree,
    /// What the draft drew after each row of a chain, or after the first of
    /// them; nothing of another tree. A row that samples tests it, and selects
    /// it as often as leaves the row's distribution as it is.
    pub drawn: &'a [Drawn],
}

/// `TargetSamplingParams`; a lane of zeros takes the likeliest token.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SamplingParams {
    vocabulary: u32,
    mask_words: u32,
    mask_row: u32,
    top_k: [u32; MAX_LANES],
    temperature: [f32; MAX_LANES],
    top_p: [f32; MAX_LANES],
    min_p: [f32; MAX_LANES],
    sampling_mask: u32,
    constrained_mask: u32,
    exclude_stop_mask: u32,
    stop_tokens: [u32; 4],
    trees: u32,
}

const _: () = assert!(size_of::<SamplingParams>() == 172);

/// `SamplingPenaltyParams`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PenaltyParams {
    vocabulary: u32,
    entries: u32,
    lane: [u32; MAX_LANES],
    table_row: [u32; MAX_LANES],
    repetition: [f32; MAX_LANES],
    repetition_inverse: [f32; MAX_LANES],
    presence: [f32; MAX_LANES],
    frequency: [f32; MAX_LANES],
}

const _: () = assert!(size_of::<PenaltyParams>() == 200);

/// What a selection reads besides the logits, what it leaves, and its
/// intermediate results.
#[derive(Clone, Debug)]
pub struct SamplingScratch {
    vocabulary: u32,
    lanes: u32,
    rows: u32,
    /// `UNIFORMS` f32 a lane, which its rows are drawn with; read for the lanes
    /// that sample.
    pub uniforms: Buffer,
    /// A u32 word for each token of the vocabulary a lane ([`PENALTY_PROMPT`],
    /// [`PENALTY_COUNT`]), at first zero; read for the lanes that penalize.
    pub penalties: Buffer,
    /// The u32 token of each logits row.
    tokens: Buffer,
    /// Every shard's best value and index.
    values: Buffer,
    indices: Buffer,
    /// Every shard's share of a row's mass.
    masses: Buffer,
    /// Where the tokens a row keeps end.
    ends: Buffer,
    ranges: Buffer,
    /// The groups of a row's draw that are done; every draw leaves zero.
    arrivals: Buffer,
}

impl SamplingScratch {
    /// Scratch for `lanes` lanes with logits rows below `rows`.
    pub fn new(device: &Device, vocabulary: u32, lanes: u32, rows: u32) -> Result<Self> {
        let private = |bytes: u32| device.buffer((rows * bytes) as usize, Storage::Private);
        let words = vec![0u32; (lanes * vocabulary) as usize];
        Ok(Self {
            vocabulary,
            lanes,
            rows,
            uniforms: device.buffer_with(&vec![0f32; lanes as usize * UNIFORMS])?,
            penalties: device.buffer_with(&words)?,
            tokens: device.buffer_with(&vec![NO_TOKEN; rows as usize])?,
            values: private(SHARDS * 4)?,
            indices: private(SHARDS * 4)?,
            masses: private(SHARDS * MASS_BYTES)?,
            ends: private(MASS_BYTES)?,
            ranges: private(VOCABULARY_RANGES * RANGE_BYTES)?,
            arrivals: device.buffer_with(&vec![0u32; rows as usize])?,
        })
    }

    /// The token selected for logits row `row`.
    pub fn token(&self, row: u32) -> Result<u32> {
        match self.tokens.view(row as usize * 4, 4)?.read()?[0] {
            NO_TOKEN => Err(ModelError::NoToken(row)),
            token => Ok(token),
        }
    }
}

/// Selects a token for each of the lanes' rows of f32 `logits`, as its lane's
/// sampling asks. The rows of a lane that penalizes change.
pub fn select(
    graph: &mut CommandGraph,
    device: &Device,
    logits: &Buffer,
    lanes: &[(LaneRows, Sampling)],
    scratch: &SamplingScratch,
) -> Result<()> {
    verify(graph, device, logits, lanes, &[], scratch)
}

/// [`select`], of lanes whose rows follow the tokens of `guesses`, one a lane.
pub fn verify(
    graph: &mut CommandGraph,
    device: &Device,
    logits: &Buffer,
    lanes: &[(LaneRows, Sampling)],
    guesses: &[Guesses<'_>],
    scratch: &SamplingScratch,
) -> Result<()> {
    let fits = |&(lane, _): &(LaneRows, Sampling)| {
        (1..=MAX_BLOCK_ROWS).contains(&lane.rows) && lane.first + lane.rows <= scratch.rows
    };
    let most_lanes = MAX_LANES.min(scratch.lanes as usize);
    if !(1..=most_lanes).contains(&lanes.len()) || !lanes.iter().all(fits) {
        let rows: Vec<_> = lanes.iter().map(|l| l.0).collect();
        return Err(ModelError::Unsupported(format!("a selection of {rows:?}")));
    }
    let rows: Vec<u32> = lanes.iter().flat_map(|l| [l.0.first, l.0.rows]).collect();
    let selection = Selection {
        logits,
        lane_rows: device.buffer_with(&rows)?,
        lanes: lanes.len() as u32,
        most: lanes.iter().map(|l| l.0.rows).max().unwrap_or(0),
        params: sampling_params(lanes, scratch.vocabulary),
        trees: Trees::new(device, lanes, guesses, scratch.rows)?,
        scratch,
    };
    if lanes.iter().any(|l| l.1.penalizes()) {
        selection.penalize(graph, &penalty_params(lanes, scratch.vocabulary));
    }
    if lanes.iter().any(|l| !l.1.samples()) {
        selection.argmax(graph);
    }
    if lanes.iter().any(|l| l.1.samples()) {
        selection.draw(graph);
    }
    Ok(())
}

/// What the rows of a selection follow and test. Without guesses each follows
/// the one of its lane before it.
struct Trees {
    /// `SplashTreeRow` and u32 token, a logits row.
    tree: Buffer,
    tokens: Buffer,
    /// By logits row, the row of its lane whose draw it tests, or `NO_TOKEN`.
    sources: Buffer,
    /// What was drawn: the u32 candidates by lane and position; their f32
    /// shares, and the u8 places of the tokens to test, by lane and row.
    candidates: Buffer,
    shares: Buffer,
    places: Buffer,
}

impl Trees {
    fn new(
        device: &Device,
        lanes: &[(LaneRows, Sampling)],
        guesses: &[Guesses<'_>],
        rows: u32,
    ) -> Result<Self> {
        let width = CANDIDATES as usize;
        let mut tree = vec![[0; 2]; rows as usize];
        let mut tokens = vec![NO_TOKEN; rows as usize];
        let mut sources = tokens.clone();
        // A lane's at least, so that no buffer is empty.
        let held = guesses.len().max(1);
        let mut candidates = vec![0u32; held * PROPOSED as usize * width];
        let mut shares = vec![0f32; held * VERIFY_ROWS * width];
        let mut places = vec![NO_DRAW; held * VERIFY_ROWS * TREE_CHILDREN];
        for &(lane, _) in lanes {
            for row in 0..lane.rows {
                tree[(lane.first + row) as usize] = row_words(chain_path(row));
            }
        }
        for (lane, (&(rows, _), guesses)) in lanes.iter().zip(guesses).enumerate() {
            let (first, count) = (rows.first as usize, rows.rows as usize);
            let most = count.min(PROPOSED as usize);
            let drawn = guesses.drawn.len();
            let fits = guesses.tokens.len() == count && guesses.tree.rows() == rows.rows;
            if !fits || drawn > most || drawn > 0 && !guesses.tree.is_chain() {
                let why = format!("{drawn} draws after {count} rows");
                return Err(ModelError::Unsupported(why));
            }
            for (row, &path) in tree[first..].iter_mut().zip(guesses.tree.paths()) {
                *row = row_words(path);
            }
            tokens[first..][..count].copy_from_slice(guesses.tokens);
            for (row, drawn) in guesses.drawn.iter().enumerate() {
                sources[first + row] = row as u32;
                let position = lane * PROPOSED as usize + row;
                candidates[position * width..][..width].copy_from_slice(&drawn.candidates);
                let row = lane * VERIFY_ROWS + row;
                shares[row * width..][..width].copy_from_slice(&drawn.shares);
                places[row * TREE_CHILDREN] = drawn.place as u8;
            }
        }
        Ok(Self {
            tree: device.buffer_with(tree.as_flattened())?,
            tokens: device.buffer_with(&tokens)?,
            sources: device.buffer_with(&sources)?,
            candidates: device.buffer_with(&candidates)?,
            shares: device.buffer_with(&shares)?,
            places: device.buffer_with(&places)?,
        })
    }
}

fn sampling_params(lanes: &[(LaneRows, Sampling)], vocabulary: u32) -> SamplingParams {
    let mut params = SamplingParams {
        vocabulary,
        trees: 1,
        ..Default::default()
    };
    let sampled = lanes.iter().enumerate().filter(|(_, l)| l.1.samples());
    for (lane, (_, sampling)) in sampled {
        params.sampling_mask |= 1 << lane;
        params.top_k[lane] = match sampling.top_k {
            0 => vocabulary,
            k => k.min(vocabulary),
        };
        params.temperature[lane] = sampling.temperature;
        params.top_p[lane] = sampling.top_p;
        params.min_p[lane] = sampling.min_p;
    }
    params
}

fn penalty_params(lanes: &[(LaneRows, Sampling)], vocabulary: u32) -> PenaltyParams {
    let mut params = PenaltyParams {
        vocabulary,
        ..Default::default()
    };
    let penalized = lanes.iter().enumerate().filter(|(_, l)| l.1.penalizes());
    for (entry, (lane, (_, sampling))) in penalized.enumerate() {
        params.entries += 1;
        params.lane[entry] = lane as u32;
        params.table_row[entry] = lane as u32;
        params.repetition[entry] = sampling.repetition;
        params.repetition_inverse[entry] = sampling.repetition.recip().min(f32::MAX);
        params.presence[entry] = sampling.presence;
        params.frequency[entry] = sampling.frequency;
    }
    params
}

/// The dispatches of one selection: grids of a lane's rows by the lanes, whose
/// groups past a lane's rows, or of a lane they are not for, do nothing.
struct Selection<'a> {
    logits: &'a Buffer,
    /// `SplashLaneRows` a lane.
    lane_rows: Buffer,
    lanes: u32,
    /// Rows of the largest lane.
    most: u32,
    params: SamplingParams,
    trees: Trees,
    scratch: &'a SamplingScratch,
}

impl Selection<'_> {
    fn penalize(&self, graph: &mut CommandGraph, params: &PenaltyParams) {
        graph.push(dispatch(
            PipelineKey::new("decode_sample_penalize"),
            vec![
                self.logits.clone(),
                self.scratch.penalties.clone(),
                self.trees.tokens.clone(),
                self.trees.tree.clone(),
                self.lane_rows.clone(),
            ],
            params,
            Size3::new(params.vocabulary.div_ceil(GROUP_THREADS), params.entries, 1),
            GROUP_THREADS,
        ));
    }

    /// The highest logit's token, the lowest on a tie.
    fn argmax(&self, graph: &mut CommandGraph) {
        let (values, indices) = (&self.scratch.values, &self.scratch.indices);
        self.push(
            graph,
            "decode_sample_argmax_sharded",
            &[self.logits, self.mask(), values, indices, &self.lane_rows],
            (SHARDS, GROUP_THREADS),
        );
        self.push(
            graph,
            "decode_sample_argmax_reduce",
            &[values, indices, &self.scratch.tokens, &self.lane_rows],
            (1, REDUCE_THREADS),
        );
    }

    fn draw(&self, graph: &mut CommandGraph) {
        let (logits, mask, lane_rows) = (self.logits, self.mask(), &self.lane_rows);
        let (masses, ends) = (&self.scratch.masses, &self.scratch.ends);
        self.push(
            graph,
            "decode_sample_mass_sharded",
            &[logits, mask, masses, lane_rows],
            (SHARDS, GROUP_THREADS),
        );
        self.push(
            graph,
            "decode_sample_vocabulary_search",
            &[logits, mask, masses, ends, lane_rows],
            (1, VOCABULARY_THREADS),
        );
        self.push(
            graph,
            "decode_sample_vocabulary_draw",
            &[
                logits,
                mask,
                ends,
                &self.scratch.uniforms,
                &self.scratch.tokens,
                &self.scratch.ranges,
                &self.scratch.arrivals,
                lane_rows,
                &self.trees.tree,
                &self.trees.sources,
                &self.trees.candidates,
                &self.trees.places,
                &self.trees.shares,
            ],
            (VOCABULARY_GROUPS, VOCABULARY_THREADS),
        );
    }

    /// What stands for the constraint masks, which no constrained lane reads.
    fn mask(&self) -> &Buffer {
        &self.lane_rows
    }

    /// A dispatch of so many groups a row, of so many threads.
    fn push(
        &self,
        graph: &mut CommandGraph,
        kernel: &str,
        buffers: &[&Buffer],
        (groups, threads): (u32, u32),
    ) {
        graph.push(dispatch(
            PipelineKey::new(kernel),
            buffers.iter().copied().cloned().collect(),
            &self.params,
            Size3::new(self.most * groups, self.lanes, 1),
            threads,
        ));
    }
}
