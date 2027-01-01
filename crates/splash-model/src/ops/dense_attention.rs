//! The gated attention of Muse Glimmer: over all tokens before a row, or over
//! a window of them.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/PagedAttention.{cpp,hpp} and runtime/ops/AttentionPlanning.hpp
//! (Apache-2.0; see NOTICE). Changes: only the register tile, bf16 pages, the
//! shape of 32 query and two KV heads, and the splits of 32 GPU cores.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::attention::{
    MAX_SPLITS, PAGES_PER_SPLIT, Params, PathCommitParams, SHARED_SPLITS, Sequence, TILE_ROWS,
    chunk_stride,
};
use super::{
    GROUP_THREADS, MAX_BLOCK_ROWS, MAX_LANES, MAX_PROMPT_ROWS, ProjectionInput, dispatch,
    lane_bindings,
};
use crate::glimmer::kv::{KvStep, LayerKind};
use crate::qwen4::kv::PAGE_TOKENS;
use crate::{ModelError, Result};

/// The one shape compiled here.
const QUERY_HEADS: u32 = 32;
const KV_HEADS: u32 = 2;
const HEAD: u32 = 128;
/// Query heads that read a KV head.
const GROUP: u32 = QUERY_HEADS / KV_HEADS;
const HIDDEN_WIDTH: u32 = QUERY_HEADS * HEAD;
/// Columns of a packed row: queries and gate head by head, keys, values.
pub const DENSE_ATTENTION_PACKED: u32 = 2 * HIDDEN_WIDTH + 2 * KV_HEADS * HEAD;

/// Threadgroups that share a tile's split.
const TILE_PARTS: u32 = 2;
/// The most splits of all tiles of a sequence of several.
const SEQUENCE_SPLITS: u32 = 256;
/// Rows times tokens they see that one dispatch computes of a prompt: macOS
/// aborts a command that keeps the display waiting.
const PIECE_PAIRS: u64 = 1 << 23;
/// Such dispatches in a row before their command buffer ends, for the same
/// reason.
const BUFFER_PIECES: usize = 4;

/// Splits of each of the `tiles` tiles that a dispatch computes of a sequence
/// of `tokens` tokens, its rows with them.
fn tile_splits(kind: LayerKind, tokens: u32, tiles: u32) -> u32 {
    if tiles > 1 {
        return (SEQUENCE_SPLITS / tiles).clamp(1, SHARED_SPLITS);
    }
    match kind {
        LayerKind::Full => tokens
            .div_ceil(PAGE_TOKENS)
            .div_ceil(PAGES_PER_SPLIT)
            .clamp(SHARED_SPLITS, MAX_SPLITS),
        // The pages of a window need no more.
        LayerKind::Sliding => SHARED_SPLITS,
    }
}

/// Tiles that a dispatch computes of a prompt's `rows` rows after `committed`
/// tokens. Rows of a window never see enough tokens to need more dispatches.
fn piece_tiles(kind: LayerKind, committed: u32, rows: u32) -> u32 {
    let mut piece = MAX_PROMPT_ROWS;
    let pairs = |piece| u64::from(piece) * u64::from(committed + piece);
    while kind == LayerKind::Full && piece > TILE_ROWS && pairs(piece) > PIECE_PAIRS {
        piece /= 2;
    }
    rows.min(piece).div_ceil(TILE_ROWS)
}

/// How a step's rows are cut into tiles and splits.
struct Plan {
    kind: LayerKind,
    /// Of all rows.
    params: Params,
    /// Tiles a dispatch computes: of a prompt's perhaps not all.
    piece_tiles: u32,
    /// The most splits of a tile.
    splits: u32,
    /// Partials of a dispatch: one a tile, split and KV head.
    slots: u32,
    /// Rows of staged queries, of all KV heads.
    staged: u32,
}

impl Plan {
    fn new(step: &KvStep, layer: u32) -> Option<Self> {
        let (kind, kv) = step.layer(layer)?;
        let mut sequence = [Sequence::default(); MAX_LANES];
        let (mut tiles, mut piece_tiles, mut slots, mut splits, mut staged) = (0, 0, 0, 0, 0);
        for (entry, of_rows) in sequence.iter_mut().zip(&step.block.sequences) {
            let rows = of_rows.rows;
            let committed = step.lanes[of_rows.lane].committed + of_rows.depth;
            let of_sequence = rows.div_ceil(TILE_ROWS);
            let of_piece = if step.block.is_prompt() {
                self::piece_tiles(kind, committed, rows)
            } else {
                of_sequence
            };
            // One count for all pieces, a smaller last one too.
            let of_tile = tile_splits(kind, committed + rows, of_piece);
            let stride = chunk_stride(rows);
            *entry = Sequence {
                committed_tokens: committed,
                row_bound: rows,
                stage_row: staged,
                chunk_stride: stride,
                page_table_entries: step.lane_pages,
                split_count: of_tile,
                first_tile: tiles,
                first_slot: slots,
                ..Sequence::default()
            };
            staged += KV_HEADS * stride;
            tiles += of_sequence;
            piece_tiles += of_piece;
            slots += of_piece * KV_HEADS * of_tile;
            splits = splits.max(of_tile);
        }
        Some(Self {
            kind,
            params: Params {
                sequences: step.block.sequences.len() as u32,
                first_sequence: 0,
                rows: step.block.rows(),
                tiles,
                trees: u32::from(step.block.by_tree),
                last_rows: 0,
                kv,
                sequence,
            },
            piece_tiles,
            splits,
            slots,
            staged,
        })
    }

    /// What each dispatch of the splits and of the reduction computes: the next
    /// tiles, as rows after those of the ones before.
    fn pieces(&self) -> impl Iterator<Item = Params> {
        let tiles = self.params.tiles;
        let firsts = (0..tiles).step_by(self.piece_tiles as usize);
        firsts.map(move |first| {
            let mut piece = self.params;
            piece.tiles = self.piece_tiles.min(tiles - first);
            // Only a prompt, of one sequence, has a second piece.
            let sequence = &mut piece.sequence[0];
            let rows = first * TILE_ROWS;
            sequence.committed_tokens += rows;
            sequence.row_bound -= rows;
            sequence.layout_row += rows;
            sequence.stage_row += rows;
            piece
        })
    }
}

/// What the attention dispatches of one command graph share.
#[derive(Clone, Debug)]
pub struct DenseAttentionScratch {
    /// Staged queries, `[sequence][KV head][row][query head of its group]`.
    queries: Buffer,
    /// Each split's weighted values, and their scores' maximum and sum.
    partials: Buffer,
    statistics: Buffer,
    size: DenseAttentionSize,
}

/// What a [`DenseAttentionScratch`] has room for.
#[derive(Clone, Copy, Debug)]
pub struct DenseAttentionSize {
    slots: u32,
    staged: u32,
}

impl DenseAttentionSize {
    /// For steps of up to `lanes` lanes of up to `tokens` tokens, or of as many
    /// rows apart as they take, and prompts of up to `rows` rows.
    pub fn new(lanes: usize, rows: u32, tokens: u32) -> Self {
        let lanes = lanes as u32;
        let apart = MAX_LANES as u32;
        let splits = SEQUENCE_SPLITS
            .max(lanes * MAX_BLOCK_ROWS.div_ceil(TILE_ROWS) * SHARED_SPLITS)
            .max(apart * tile_splits(LayerKind::Full, tokens, 1));
        let slots = KV_HEADS * splits;
        let staged = (lanes * chunk_stride(MAX_BLOCK_ROWS))
            .max(apart * chunk_stride(1))
            .max(chunk_stride(rows));
        let staged = KV_HEADS * staged;
        Self { slots, staged }
    }

    /// The lengths of the scratch's buffers.
    pub fn bytes(self) -> [usize; 3] {
        let slot_rows = (self.slots * TILE_ROWS * GROUP) as usize;
        let queries = (self.staged * GROUP * HEAD) as usize;
        [
            queries * size_of::<u16>(),
            slot_rows * HEAD as usize * size_of::<f32>(),
            slot_rows * 2 * size_of::<f32>(),
        ]
    }
}

impl DenseAttentionScratch {
    /// Of the `size` for as many lanes, rows and tokens.
    pub fn new(device: &Device, lanes: usize, rows: u32, tokens: u32) -> Result<Self> {
        let size = DenseAttentionSize::new(lanes, rows, tokens);
        let [queries, partials, statistics] = size
            .bytes()
            .map(|bytes| device.buffer(bytes, Storage::Private));
        Ok(Self::over(size, [queries?, partials?, statistics?]))
    }

    /// Over buffers of [`DenseAttentionSize::bytes`].
    pub fn over(size: DenseAttentionSize, buffers: [Buffer; 3]) -> Self {
        let [queries, partials, statistics] = buffers;
        Self {
            queries,
            partials,
            statistics,
            size,
        }
    }
}

/// Runs a layer's attention over the step's rows: from bf16 `packed` rows of
/// [`DENSE_ATTENTION_PACKED`] columns, whose keys and values it stores in the
/// lanes' pages, to the output projection's rows. `norms`: the f32 weights of a
/// query head's norm and of a key head's.
pub fn dense_attention(
    graph: &mut CommandGraph,
    step: &KvStep,
    layer: u32,
    norms: [&Buffer; 2],
    packed: &Buffer,
    output: ProjectionInput<'_>,
    scratch: &DenseAttentionScratch,
) -> Result<()> {
    let refused = || ModelError::Unsupported(format!("attention layer {layer}"));
    let plan = Plan::new(step, layer).ok_or_else(refused)?;
    let rows = step.block.rows() as usize;
    // A row apart takes the slots before its own for the tokens before it.
    let mut sequences = step.block.sequences.iter();
    let fits = sequences.all(|s| s.skipped == s.depth)
        && norms.iter().all(|n| n.len() == HEAD as usize * 4)
        && plan.staged <= scratch.size.staged
        && plan.slots <= scratch.size.slots
        && packed.len() >= rows * DENSE_ATTENTION_PACKED as usize * 2
        && output.rows.len() >= rows * HIDDEN_WIDTH as usize * 2;
    if !fits {
        return Err(refused());
    }
    push(graph, step, &plan, norms, packed, output, scratch);
    Ok(())
}

fn push(
    graph: &mut CommandGraph,
    step: &KvStep,
    plan: &Plan,
    norms: [&Buffer; 2],
    packed: &Buffer,
    output: ProjectionInput<'_>,
    scratch: &DenseAttentionScratch,
) {
    let (qkv, window) = match plan.kind {
        LayerKind::Sliding => ("attention_bf16_qkv_kv2_g16_d128_e5_f32", "_w2047"),
        LayerKind::Full => ("attention_bf16_qkv_kv2_g16_d128_nope_e5_f32", ""),
    };
    let group = step.group(plan.kind);
    group.reach(graph);
    let sequences = step.block.sequences.iter();
    let tables: Vec<Buffer> = sequences
        .map(|s| group.tables[step.lanes[s.lane].lane].clone())
        .collect();
    let tables = lane_bindings(&tables);
    let sequence_rows = &step.block.sequence_rows;
    let DenseAttentionScratch {
        queries,
        partials,
        statistics,
        ..
    } = scratch;

    let mut buffers = vec![packed.clone()];
    buffers.extend(norms.map(Buffer::clone));
    if plan.kind == LayerKind::Sliding {
        buffers.extend([step.rope.cosine.clone(), step.rope.sine.clone()]);
    }
    buffers.push(queries.clone());
    buffers.extend(tables.clone());
    buffers.push(sequence_rows.clone());
    graph.push(dispatch(
        PipelineKey::new(qkv),
        buffers,
        &plan.params,
        Size3::new(
            QUERY_HEADS + KV_HEADS,
            step.block.sequence_most_rows(),
            plan.params.sequences,
        ),
        HEAD,
    ));

    let mut split = vec![queries.clone(), partials.clone(), statistics.clone()];
    split.extend(tables);
    split.extend([step.block.tree.clone(), sequence_rows.clone()]);
    let (to_table, [table, sums]) = match output.table {
        Some(table) => ("_table16f", table),
        None => ("", [output.rows; 2]),
    };
    let reduce = [
        partials,
        statistics,
        packed,
        output.rows,
        table,
        sums,
        sequence_rows,
    ];
    let reduce = reduce.map(Buffer::clone).to_vec();
    for (number, piece) in plan.pieces().enumerate() {
        if number > 0 && number.is_multiple_of(BUFFER_PIECES) {
            graph.cut();
        }
        graph.push(dispatch(
            PipelineKey::new(format!("attention_bf16_split_sgf_kv2_g16_d128{window}")),
            split.clone(),
            &piece,
            Size3::new(KV_HEADS * TILE_PARTS, piece.tiles, plan.splits),
            GROUP_THREADS,
        ));
        graph.push(dispatch(
            PipelineKey::new(format!("attention_reduce_kv2_g16_d128{window}{to_table}")),
            reduce.clone(),
            &piece,
            Size3::new(KV_HEADS, TILE_ROWS * GROUP, piece.tiles),
            HEAD,
        ));
    }
}

/// Moves every layer's keys and values of each lane's accepted path (a u32 mask
/// of its rows) to the slots of their positions.
pub(crate) fn dense_attention_commit(graph: &mut CommandGraph, step: &KvStep, paths: &Buffer) {
    let mut committed_tokens = [0; MAX_LANES];
    for (tokens, lane) in committed_tokens.iter_mut().zip(&step.lanes) {
        *tokens = lane.committed;
    }
    for group in step.groups() {
        let tables = step.lanes.iter().map(|l| group.tables[l.lane].clone());
        let mut buffers = lane_bindings(&tables.collect::<Vec<_>>()).to_vec();
        buffers.push(paths.clone());
        group.reach(graph);
        graph.push(dispatch(
            PipelineKey::new("attention_bf16_commit_kv2_d128"),
            buffers,
            &PathCommitParams {
                extent_pages: group.extent_pages,
                layers: group.layers,
                committed_tokens,
            },
            Size3::new(KV_HEADS * group.layers, step.lanes.len() as u32, 1),
            HEAD,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::kv::MOST_TOKENS;

    #[test]
    fn a_tile_splits_by_its_history_up_to_its_share() {
        use LayerKind::{Full, Sliding};
        assert_eq!([1, 16_384].map(|t| tile_splits(Full, t, 1)), [32; 2]);
        assert_eq!(tile_splits(Full, 16_385, 1), 33);
        assert_eq!(
            [65_536, MOST_TOKENS].map(|t| tile_splits(Full, t, 1)),
            [128; 2]
        );
        assert_eq!(tile_splits(Sliding, 131_072, 1), 32);
        for kind in [Full, Sliding] {
            let of_tiles = |tiles| tile_splits(kind, 131_072, tiles);
            assert_eq!([2, 8, 13, 128, 256].map(of_tiles), [32, 32, 19, 2, 1]);
        }
    }

    #[test]
    fn a_long_history_cuts_a_full_layers_prompt() {
        let full = |committed, rows| piece_tiles(LayerKind::Full, committed, rows);
        assert_eq!([0, 2048, 2049].map(|c| full(c, 2048)), [256, 256, 128]);
        assert_eq!([0, 2049, 129_024].map(|c| full(c, 100)), [13, 13, 8]);
        assert_eq!(full(129_024, 2048), 8);
        assert_eq!([262_144, MOST_TOKENS - 2048].map(|c| full(c, 2048)), [2; 2]);
        assert_eq!(piece_tiles(LayerKind::Sliding, 129_024, 2048), 256);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    mod gpu {
        use super::*;
        use crate::float::bf16_bits;
        use crate::glimmer::kv::{KvStates, RING_PAGES};
        use crate::ops::{Block, Tree};

        const KINDS: [LayerKind; 2] = [LayerKind::Sliding, LayerKind::Full];
        /// Pages of a ring that holds all of a lane.
        const ALL: u32 = u32::MAX;

        /// `count` bf16 values of no regular pattern in about [-3, 3].
        fn noise(count: usize, seed: u64) -> Vec<u16> {
            let mut state = seed;
            let value = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                bf16_bits((state >> 40) as f32 / (1 << 23) as f32 * 3.0 - 3.0)
            };
            std::iter::repeat_with(value).take(count).collect()
        }

        /// A lane that takes rows of noise.
        struct Lane<'a> {
            device: &'a Device,
            states: KvStates,
            scratch: DenseAttentionScratch,
            norm: Buffer,
        }

        impl<'a> Lane<'a> {
            fn new(device: &'a Device, tokens: u32, ring: u32) -> Self {
                let frequencies = [0.01; 64];
                let states =
                    KvStates::with_ring(device, &KINDS, &frequencies, 1, tokens, ring).unwrap();
                Self {
                    device,
                    states,
                    scratch: DenseAttentionScratch::new(device, 1, 2048, tokens).unwrap(),
                    norm: device.buffer_with(&[1.5f32; HEAD as usize]).unwrap(),
                }
            }

            /// The rows that each layer leaves of `step`, whose noise is that of
            /// their position.
            fn attend(&self, step: &KvStep) -> Vec<u16> {
                let (graph, hidden) = self.graph(step);
                self.device.run(&graph).unwrap();
                let read = hidden.iter().map(|rows| rows.read::<u16>().unwrap());
                read.collect::<Vec<_>>().concat()
            }

            /// What [`Self::attend`] runs, and where it leaves the rows.
            fn graph(&self, step: &KvStep) -> (CommandGraph, [Buffer; 2]) {
                let rows = step.block.rows();
                let first = u64::from(step.lanes[0].committed);
                let packed = noise((rows * DENSE_ATTENTION_PACKED) as usize, first);
                let packed = self.device.buffer_with(&packed).unwrap();
                let bytes = (rows * HIDDEN_WIDTH) as usize * 2;
                let mut graph = CommandGraph::new();
                step.rope_tables(&mut graph);
                let hidden = KINDS.map(|_| self.device.buffer(bytes, Storage::Shared).unwrap());
                for (layer, rows) in (0..).zip(&hidden) {
                    let output = ProjectionInput { rows, table: None };
                    let norms = [&self.norm; 2];
                    let scratch = &self.scratch;
                    dense_attention(&mut graph, step, layer, norms, &packed, output, scratch)
                        .unwrap();
                }
                (graph, hidden)
            }

            fn prompt(&mut self, rows: u32) -> Vec<u16> {
                let block = Block::prompt(self.device, rows).unwrap();
                let step = self.states.prefill(self.device, 0, block).unwrap();
                let left = self.attend(&step);
                self.states.keep_prefill(&step);
                left
            }

            fn step(&mut self, tree: &Tree) -> KvStep {
                let block = Block::rows_apart(self.device, std::slice::from_ref(tree)).unwrap();
                self.states.step(self.device, &[0], block).unwrap()
            }

            /// A step of eight rows, of which it keeps the last one's path in `tree`.
            fn decode(&mut self, tree: &Tree) -> Vec<u16> {
                let step = self.step(&Tree::chain(8).unwrap());
                let left = self.attend(&step);
                // The attention takes only chains, but its slots may be any tree's.
                let step = self.step(tree);
                let mut graph = CommandGraph::new();
                let path = tree.path(tree.rows() - 1);
                self.states
                    .accept(self.device, &mut graph, &step, &[path])
                    .unwrap();
                self.device.run(&graph).unwrap();
                left
            }
        }

        #[test]
        fn a_ring_leaves_the_rows_of_all_pages() {
            let device = Device::new().unwrap();
            let left = |ring, prompts: &[u32]| {
                let mut lane = Lane::new(&device, 16_384, ring);
                let mut left: Vec<Vec<u16>> = prompts.iter().map(|&p| lane.prompt(p)).collect();
                // To past the ring's end, some of them moving what they keep.
                let trees = [Tree::chain(8), Tree::after(&[0, 0, 2, 2, 4, 4, 6])];
                for tree in trees.iter().cycle().take(8) {
                    left.push(lane.decode(tree.as_ref().unwrap()));
                }
                left.push(lane.prompt(2048));
                left
            };
            for prompts in [&[100][..], &[2048], &[2048; 4], &[100, 2048, 2048, 900]] {
                let all = left(ALL, prompts);
                assert!(left(RING_PAGES, prompts) == all, "after {prompts:?}");
            }
            // A ring too small for a step would be seen.
            let prompts = [100, 2048, 2048, 900];
            assert!(left(96, &prompts) != left(ALL, &prompts));
        }

        /// From a copy, as many tokens as write over all the ring.
        #[test]
        fn a_lane_goes_on_from_a_checkpoint_as_without_it() {
            let device = Device::new().unwrap();
            let mut lane = Lane::new(&device, 16_384, RING_PAGES);
            lane.prompt(2048);
            lane.prompt(2048);
            lane.prompt(1111);
            let checkpoint = lane.states.checkpoint(0).unwrap();
            let mut go_on = || {
                let mut left = vec![lane.decode(&Tree::chain(8).unwrap())];
                left.extend([2048, 2048, 2048].map(|rows| lane.prompt(rows)));
                (left, lane.states.restore(0, &checkpoint).unwrap()).0
            };
            let want = go_on();
            assert!(go_on() == want);
        }

        #[test]
        fn a_long_history_ends_command_buffers_between_pieces() {
            let device = Device::new().unwrap();
            let mut lane = Lane::new(&device, 34_816, RING_PAGES);
            let block = || Block::prompt(&device, 2048).unwrap();
            for _ in 0..16 {
                let step = lane.states.prefill(&device, 0, block()).unwrap();
                lane.states.keep_prefill(&step);
            }
            let step = lane.states.prefill(&device, 0, block()).unwrap();
            let (graph, _) = lane.graph(&step);
            // Pieces of 128 rows of the full layer, the sliding one whole.
            assert_eq!(
                device.run(&graph).unwrap().command_buffers,
                16 / BUFFER_PIECES
            );
        }

        /// Rows after three steps of a prompt, whole and in pieces.
        #[test]
        fn a_prompt_in_pieces_equals_the_whole() {
            let device = Device::new().unwrap();
            let steps = [2048, 2048, 1000, 2048];
            let mut states = KvStates::new(&device, &KINDS, &[0.01; 64], 1, 8192).unwrap();
            // Of so many tokens that all tiles' splits fit at once.
            let scratch = DenseAttentionScratch::new(&device, 1, 2048, 65_536).unwrap();
            let norm = device.buffer_with(&[1.5f32; HEAD as usize]).unwrap();
            let layer = 1;
            for (index, rows) in (0..).zip(steps) {
                let packed = noise((rows * DENSE_ATTENTION_PACKED) as usize, index);
                let packed = device.buffer_with(&packed).unwrap();
                let block = Block::prompt(&device, rows).unwrap();
                let step = states.prefill(&device, 0, block).unwrap();
                states.keep_prefill(&step);
                let run = |plan: &Plan| {
                    assert!(plan.slots <= scratch.size.slots);
                    let bytes = (rows * HIDDEN_WIDTH) as usize * 2;
                    let hidden = device.buffer(bytes, Storage::Shared).unwrap();
                    let output = ProjectionInput {
                        rows: &hidden,
                        table: None,
                    };
                    let mut graph = CommandGraph::new();
                    push(
                        &mut graph, &step, plan, [&norm; 2], &packed, output, &scratch,
                    );
                    device.run(&graph).unwrap();
                    hidden.read::<u16>().unwrap()
                };
                let mut plan = Plan::new(&step, layer).unwrap();
                let of_step = run(&plan);
                assert!(of_step.iter().any(|&x| x != 0));
                let pieces = plan.pieces().count();
                assert_eq!(pieces, [1, 1, 1, 2][index as usize]);
                // The same splits a tile, all tiles at once.
                plan.slots *= plan.params.tiles.div_ceil(plan.piece_tiles);
                plan.piece_tiles = plan.params.tiles;
                assert_eq!(plan.pieces().count(), 1);
                assert!(run(&plan) == of_step, "step {index} in {pieces} pieces");
                // Ones of three tiles, whose last is smaller.
                plan.piece_tiles = 3;
                assert!(run(&plan) == of_step, "step {index} in pieces of 3 tiles");
            }
        }

        #[test]
        fn the_scratch_holds_the_steps_it_is_made_for() {
            let device = Device::new().unwrap();
            for tokens in [64, 4096, 16_400, MOST_TOKENS] {
                let lanes = [0, 1, 2];
                let mut states = KvStates::new(&device, &KINDS, &[0.01; 64], 3, tokens).unwrap();
                let rows = tokens.min(2048);
                let scratch = DenseAttentionScratch::new(&device, 3, rows, tokens).unwrap();
                let fits = |step: &KvStep| {
                    let plans = [0, 1].map(|layer| Plan::new(step, layer).unwrap());
                    let mut plans = plans.iter();
                    plans.all(|p| p.slots <= scratch.size.slots && p.staged <= scratch.size.staged)
                };
                while states.committed(0) + rows <= tokens - 16 {
                    for lane in lanes {
                        let block = Block::prompt(&device, rows).unwrap();
                        let step = states.prefill(&device, lane, block).unwrap();
                        assert!(fits(&step), "a prompt to {tokens} tokens");
                        states.keep_prefill(&step);
                    }
                }
                for block in [[16; 3], [8; 3], [1; 3]] {
                    let block = Block::chains(&device, &block).unwrap();
                    let step = states.step(&device, &lanes, block).unwrap();
                    assert!(fits(&step), "a step to {tokens} tokens");
                }
                let trees = [3, 3, 2].map(|rows| crate::ops::Tree::chain(rows).unwrap());
                let block = Block::rows_apart(&device, &trees).unwrap();
                let step = states.step(&device, &lanes, block).unwrap();
                assert!(fits(&step), "rows apart to {tokens} tokens");
            }
        }
    }
}
