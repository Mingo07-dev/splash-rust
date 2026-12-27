//! What Muse Glimmer's attention layers carry from step to step: the lanes'
//! keys and values in pages.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/metal/abi/KvExtent.h and runtime/ops/PagedKv.hpp (Apache-2.0; see
//! NOTICE). Changes: equal extents of bf16 pages for the layers of a kind, all
//! there from the start, of which each lane owns a run.
//!
//! A step writes its rows' keys and values in the slots after the lane's tokens
//! before it attends, a row after another. Those of a chain's rows are their
//! positions' slots; where the rows a lane accepts are not its first ones, they
//! move there. The next step overwrites the others.

use splash_metal::{Buffer, CommandGraph, Device, Storage};

use crate::ops::{
    Block, DRAFT_PAIRS, KvLayer, MAX_BLOCK_ROWS, MAX_LANES, dense_attention_commit,
    draft_rope_tables,
};
use crate::qwen4::kv::{ADDRESS_ALIGNMENT, EXTENT_PAGES, PAGE_TOKENS, most_extent_pages};
use crate::{ModelError, Result};

/// A page of a layer's keys, or of its values: of two heads of 128 bf16.
const PAGE_BYTES: usize = PAGE_TOKENS as usize * 2 * 128 * 2;
/// The most tokens of a lane. The model's own window is longer, but nothing
/// past these is checked.
pub const MOST_TOKENS: u32 = 1 << 17;

/// Tokens before a row that a sliding layer's kernels let it see.
pub const WINDOW: u32 = 2047;

/// What the rows of a layer see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Themselves and the [`WINDOW`] tokens before them, by rotary positions.
    Sliding,
    /// All tokens before them, without positions.
    Full,
}

/// The pages of the layers of a kind. An extent has each layer's keys, then its
/// values, a page after another.
#[derive(Clone, Debug)]
pub(crate) struct Group {
    pub layers: u32,
    pub extent_pages: u32,
    extents: Vec<Buffer>,
    /// Where each lane's pages are: an entry for every page of its tokens.
    pub tables: Vec<Buffer>,
}

impl Group {
    /// `lanes` lanes of `lane_pages` pages, which fill the extents in turn.
    fn new(device: &Device, layers: u32, lanes: u32, lane_pages: u32) -> Result<Self> {
        let (extents, extent_pages) = extents_of(layers, lanes * lane_pages);
        let bytes = (2 * layers * extent_pages) as usize * PAGE_BYTES;
        // Shared storage starts zeroed.
        let extents = (0..extents).map(|_| device.buffer(bytes, Storage::Shared));
        let extents: Vec<Buffer> = extents.collect::<std::result::Result<_, _>>()?;
        let addresses: Vec<u64> = extents.iter().map(Buffer::gpu_address).collect();
        if addresses
            .iter()
            .any(|a| !a.is_multiple_of(ADDRESS_ALIGNMENT))
        {
            return Err(ModelError::Unsupported(format!(
                "extents at {addresses:x?}"
            )));
        }
        let entry =
            |page: u32| addresses[(page / extent_pages) as usize] | u64::from(page % extent_pages);
        let table = |lane: u32| {
            let pages = lane * lane_pages..(lane + 1) * lane_pages;
            device.buffer_with(&pages.map(entry).collect::<Vec<u64>>())
        };
        Ok(Self {
            layers,
            extent_pages,
            tables: (0..lanes)
                .map(table)
                .collect::<std::result::Result<_, _>>()?,
            extents,
        })
    }

    /// Declares the pages, which the kernels reach through the tables.
    pub fn reach(&self, graph: &mut CommandGraph) {
        for extent in &self.extents {
            graph.reach(extent);
        }
    }

    /// Where the group's `layer`-th layer is in an extent.
    fn kv_layer(&self, layer: u32) -> KvLayer {
        KvLayer {
            extent_pages: self.extent_pages,
            offset: 2 * layer * self.extent_pages * PAGE_BYTES as u32,
        }
    }

    /// The keys and the values of a page of the group's `layer`-th layer.
    fn page(&self, lane: usize, layer: u32, page: u32) -> Result<[Buffer; 2]> {
        let lane_pages = (self.tables[lane].len() / size_of::<u64>()) as u32;
        let page = lane as u32 * lane_pages + page;
        let extent = &self.extents[(page / self.extent_pages) as usize];
        let keys =
            self.kv_layer(layer).offset as usize + (page % self.extent_pages) as usize * PAGE_BYTES;
        let values = keys + self.extent_pages as usize * PAGE_BYTES;
        Ok([
            extent.view(keys, PAGE_BYTES)?,
            extent.view(values, PAGE_BYTES)?,
        ])
    }
}

/// How many extents hold `pages` pages of as many layers, and of how many pages
/// each.
fn extents_of(layers: u32, pages: u32) -> (u32, u32) {
    let extents = pages.div_ceil(most_extent_pages(layers, PAGE_BYTES));
    let extent_pages = pages.div_ceil(extents).next_multiple_of(EXTENT_PAGES);
    (extents, extent_pages)
}

/// The attention layers, those of a kind in pages apart from the others'.
#[derive(Clone, Debug)]
struct Layers {
    kinds: Vec<LayerKind>,
    /// By [`LayerKind`].
    groups: [Group; 2],
}

impl Layers {
    /// A layer's kind, and how many of it are before the layer.
    fn find(&self, layer: u32) -> Option<(LayerKind, u32)> {
        let (before, from) = self.kinds.split_at_checked(layer as usize)?;
        let kind = *from.first()?;
        Some((kind, count(before, kind)))
    }

    fn group(&self, kind: LayerKind) -> &Group {
        &self.groups[kind as usize]
    }
}

fn count(kinds: &[LayerKind], kind: LayerKind) -> u32 {
    kinds.iter().filter(|&&k| k == kind).count() as u32
}

/// One lane's part of a step.
#[derive(Clone, Debug)]
pub struct KvLaneStep {
    pub lane: usize,
    /// Tokens before the step's rows, and so the first one's position.
    pub committed: u32,
}

/// A step of some lanes, which every attention layer of its graph takes part
/// in.
#[derive(Clone, Debug)]
pub struct KvStep {
    layers: Layers,
    pub(crate) lane_pages: u32,
    pub block: Block,
    pub lanes: Vec<KvLaneStep>,
    positions: Buffer,
    inverse_frequencies: Buffer,
    /// The rows' rotary tables, which [`Self::rope_tables`] fills.
    pub(crate) rope: RopeRows,
}

/// The f32 cosines and sines of a step's rows.
#[derive(Clone, Debug)]
pub(crate) struct RopeRows {
    pub cosine: Buffer,
    pub sine: Buffer,
}

impl RopeRows {
    fn new(device: &Device, rows: u32) -> Result<Self> {
        let bytes = (rows * DRAFT_PAIRS) as usize * size_of::<f32>();
        Ok(Self {
            cosine: device.buffer(bytes, Storage::Private)?,
            sine: device.buffer(bytes, Storage::Private)?,
        })
    }
}

impl KvStep {
    /// Fills the tables all sliding layers of the graph read; before the first
    /// one. Their heads have as many pairs as the draft's.
    pub fn rope_tables(&self, graph: &mut CommandGraph) {
        draft_rope_tables(
            graph,
            &self.positions,
            &self.inverse_frequencies,
            &self.rope.cosine,
            &self.rope.sine,
            self.block.rows(),
        );
    }

    /// What a layer's rows see, and where it is in its group's extents.
    pub(crate) fn layer(&self, layer: u32) -> Option<(LayerKind, KvLayer)> {
        let (kind, layer) = self.layers.find(layer)?;
        Some((kind, self.group(kind).kv_layer(layer)))
    }

    pub(crate) fn group(&self, kind: LayerKind) -> &Group {
        self.layers.group(kind)
    }

    pub(crate) fn groups(&self) -> &[Group] {
        &self.layers.groups
    }
}

#[derive(Clone, Debug, Default)]
struct Lane {
    committed: u32,
    /// Rows of the last step, until some are accepted.
    stepped: u32,
}

/// The keys and values of a number of lanes, empty at first.
#[derive(Debug)]
pub struct KvStates {
    layers: Layers,
    lane_pages: u32,
    lanes: Vec<Lane>,
    inverse_frequencies: Buffer,
    /// What the rows of all decode steps share.
    rope: RopeRows,
}

/// What brings a lane back to the tokens it had.
#[derive(Clone, Debug)]
pub struct KvCheckpoint {
    tokens: u32,
}

impl KvStates {
    /// Lanes of up to `tokens` tokens each, for layers of these kinds, some of
    /// each. The frequencies are of the pairs of a sliding layer's heads.
    pub fn new(
        device: &Device,
        kinds: &[LayerKind],
        inverse_frequencies: &[f32],
        lanes: usize,
        tokens: u32,
    ) -> Result<Self> {
        let [sliding, full] = [LayerKind::Sliding, LayerKind::Full].map(|kind| count(kinds, kind));
        let holds = (1..=MOST_TOKENS).contains(&tokens)
            && (1..=MAX_LANES).contains(&lanes)
            && sliding.min(full) > 0
            && inverse_frequencies.len() == DRAFT_PAIRS as usize;
        if !holds {
            return Err(ModelError::Unsupported(format!(
                "{lanes} lanes of {tokens} tokens in {sliding} sliding and {full} full layers"
            )));
        }
        let lane_pages = tokens.div_ceil(PAGE_TOKENS);
        let group = |layers| Group::new(device, layers, lanes as u32, lane_pages);
        Ok(Self {
            layers: Layers {
                kinds: kinds.to_vec(),
                groups: [group(sliding)?, group(full)?],
            },
            lane_pages,
            lanes: vec![Lane::default(); lanes],
            inverse_frequencies: device.buffer_with(inverse_frequencies)?,
            rope: RopeRows::new(device, lanes as u32 * MAX_BLOCK_ROWS)?,
        })
    }

    /// Empties the lanes, in the room they have. What they held stays there
    /// unread: rows read only the tokens before them and their own.
    pub fn reset(&mut self) {
        self.lanes.fill(Lane::default());
    }

    /// What brings the lane back to its tokens with [`Self::restore`], as long
    /// as their rows are not written over. No step may be running.
    pub fn checkpoint(&self, lane: usize) -> Result<KvCheckpoint> {
        Ok(KvCheckpoint {
            tokens: self.lanes[lane].committed,
        })
    }

    /// Goes back to a [`Self::checkpoint`] of the lane, which since then has
    /// written only rows after it. No step may be running.
    pub fn restore(&mut self, lane: usize, checkpoint: &KvCheckpoint) -> Result<()> {
        self.lanes[lane] = Lane {
            committed: checkpoint.tokens,
            stepped: 0,
        };
        Ok(())
    }

    /// Tokens the lane has accepted.
    pub fn committed(&self, lane: usize) -> u32 {
        self.lanes[lane].committed
    }

    /// Whether the lane takes a [`Self::prefill`]: not while a step of it waits
    /// for [`Self::accept`].
    pub fn takes_prefill(&self, lane: usize) -> bool {
        self.lanes[lane].stepped == 0
    }

    /// The bf16 keys `[head][token][dimension]` and values
    /// `[head][dimension][token]` of a layer's `page`-th page of a lane.
    pub fn page(&self, lane: usize, layer: u32, page: u32) -> Result<[Buffer; 2]> {
        let found = self.layers.find(layer);
        let (kind, layer) = found
            .filter(|_| lane < self.lanes.len() && page < self.lane_pages)
            .ok_or_else(|| {
                ModelError::Unsupported(format!("page {page} of layer {layer}, lane {lane}"))
            })?;
        self.layers.group(kind).page(lane, layer, page)
    }

    /// The next step of `lanes`, whose rows are the block's in turn. Until
    /// [`Self::accept`], another step of a lane replaces this one. All steps
    /// share the buffers of their rows' tables.
    pub fn step(&mut self, device: &Device, lanes: &[usize], block: Block) -> Result<KvStep> {
        let step = self.rows_after(device, lanes, block, self.rope.clone())?;
        for (&index, rows) in lanes.iter().zip(step.block.lanes()) {
            self.lanes[index].stepped = rows.rows;
        }
        Ok(step)
    }

    /// The next rows of a lane's prompt, those of a [`Block::prompt`], which
    /// [`Self::keep_prefill`] keeps.
    pub fn prefill(&mut self, device: &Device, lane: usize, block: Block) -> Result<KvStep> {
        let rope = RopeRows::new(device, block.rows())?;
        let step = self.rows_after(device, &[lane], block, rope)?;
        self.lanes[lane].stepped = 0;
        Ok(step)
    }

    /// Goes on from the rows of the last [`Self::prefill`].
    pub fn keep_prefill(&mut self, step: &KvStep) {
        for (of_step, rows) in step.lanes.iter().zip(step.block.lanes()) {
            self.lanes[of_step.lane].committed = of_step.committed + rows.rows;
        }
    }

    /// Rows of `lanes` after their tokens, with their tables in `rope`.
    fn rows_after(
        &self,
        device: &Device,
        lanes: &[usize],
        block: Block,
        rope: RopeRows,
    ) -> Result<KvStep> {
        let distinct = (1..lanes.len()).all(|i| !lanes[..i].contains(&lanes[i]));
        let known = lanes.iter().all(|&l| l < self.lanes.len());
        if !distinct || !known || lanes.len() != block.lanes().len() {
            return Err(ModelError::Unsupported(format!(
                "a step of lanes {lanes:?}"
            )));
        }
        let held = self.lane_pages * PAGE_TOKENS;
        let mut steps = Vec::with_capacity(lanes.len());
        let mut positions = Vec::with_capacity(block.rows() as usize);
        for (at, (&lane, rows)) in lanes.iter().zip(block.lanes()).enumerate() {
            let committed = self.lanes[lane].committed;
            if committed + rows.rows > held {
                return Err(ModelError::Unsupported(format!(
                    "{} rows after {committed} tokens in a lane of {held}",
                    rows.rows
                )));
            }
            let tree = block.trees().get(at);
            let depth = |row| tree.map_or(row, |tree| tree.depth(row));
            positions.extend((0..rows.rows).map(|row| committed + depth(row)));
            steps.push(KvLaneStep { lane, committed });
        }
        Ok(KvStep {
            layers: self.layers.clone(),
            lane_pages: self.lane_pages,
            block,
            lanes: steps,
            positions: device.buffer_with(&positions)?,
            inverse_frequencies: self.inverse_frequencies.clone(),
            rope,
        })
    }

    /// Keeps rows of each lane of the last step, a bit each: the path to one of
    /// them. What they left moves to its place when `graph` runs, which must be
    /// after the step's own graph and before the next step's layers.
    pub fn accept(
        &mut self,
        device: &Device,
        graph: &mut CommandGraph,
        step: &KvStep,
        paths: &[u32],
    ) -> Result<()> {
        let refused = || ModelError::Unsupported(format!("paths {paths:x?} of the step"));
        if paths.len() != step.lanes.len() {
            return Err(refused());
        }
        let trees = step.block.trees();
        for (at, (of_step, &path)) in step.lanes.iter().zip(paths).enumerate() {
            let lane = self.lanes.get(of_step.lane).ok_or_else(refused)?;
            let held = trees.get(at).is_some_and(|tree| tree.holds(path));
            let current = lane.committed == of_step.committed;
            if !held || !current || path >> lane.stepped != 0 {
                return Err(refused());
            }
        }
        if paths.iter().any(|path| path & (path + 1) != 0) {
            dense_attention_commit(graph, step, &device.buffer_with(paths)?);
        }
        for (of_step, path) in step.lanes.iter().zip(paths) {
            let lane = &mut self.lanes[of_step.lane];
            lane.committed += path.count_ones();
            lane.stepped = 0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::LayerKind::{Full, Sliding};
    use super::*;

    #[test]
    fn a_groups_extents_end_where_a_layers_offset_does_not_fit() {
        let pages = MOST_TOKENS / PAGE_TOKENS;
        // The last of 39 layers starts after 76 regions of 16 KiB pages.
        assert_eq!(extents_of(39, 3424), (1, 3424));
        assert_eq!(extents_of(39, 3425), (2, 1728));
        assert_eq!(extents_of(39, pages), (2, 2048));
        assert_eq!(extents_of(13, pages), (1, 4096));
        assert_eq!(extents_of(1, 3), (1, 32));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    mod gpu {
        use super::*;
        use crate::ops::Tree;

        const KINDS: [LayerKind; 3] = [Sliding, Full, Sliding];

        fn states(device: &Device, lanes: usize, tokens: u32) -> KvStates {
            KvStates::new(device, &KINDS, &[1.0; 64], lanes, tokens).unwrap()
        }

        fn prefill(device: &Device, states: &mut KvStates, lane: usize, rows: u32) -> Result<()> {
            let block = Block::prompt(device, rows).unwrap();
            let step = states.prefill(device, lane, block)?;
            states.keep_prefill(&step);
            Ok(())
        }

        fn accept(device: &Device, states: &mut KvStates, step: &KvStep, paths: &[u32]) {
            let mut graph = CommandGraph::new();
            states.accept(device, &mut graph, step, paths).unwrap();
            device.run(&graph).unwrap();
        }

        #[test]
        fn an_accepted_path_moves_to_its_positions() {
            let device = Device::new().unwrap();
            let mut states = states(&device, 2, 64);
            prefill(&device, &mut states, 0, 3).unwrap();
            prefill(&device, &mut states, 1, 31).unwrap();
            let places = || (0..2).flat_map(|lane| (0..3).map(move |layer| (lane, layer)));
            // Every value of a layer's two pages is another one.
            let mut wanted = Vec::new();
            for (at, (lane, layer)) in (0u16..).zip(places()) {
                for page in 0..2 {
                    for (tensor, buffer) in (0..).zip(states.page(lane, layer, page).unwrap()) {
                        let first = at * 5_461 + page as u16 * 8192 + tensor * 16_384;
                        let values: Vec<u16> = (0..8192).map(|i| first.wrapping_add(i)).collect();
                        buffer.write(&values).unwrap();
                        wanted.push(values);
                    }
                }
            }
            // Lane 1 keeps rows 0, 2 and 3, over the end of its first page.
            let trees = [Tree::after(&[0, 0, 2]).unwrap(), Tree::chain(2).unwrap()];
            let block = Block::rows_apart(&device, &trees).unwrap();
            let step = states.step(&device, &[1, 0], block).unwrap();
            assert_eq!(
                step.positions.read::<u32>().unwrap(),
                [31, 32, 32, 33, 3, 4]
            );
            accept(&device, &mut states, &step, &[0b1101, 0b1]);
            assert_eq!([0, 1].map(|lane| states.committed(lane)), [4, 34]);

            // Slots 33 and 34, tokens 1 and 2 of its second page, go one back.
            for layer in 0..3 {
                let page = (3 + layer) * 4 + 2;
                for token in [0, 1] {
                    for (head, dimension) in (0..2).flat_map(|h| (0..128).map(move |d| (h, d))) {
                        let key = (head * 32 + token) * 128 + dimension;
                        wanted[page][key] = wanted[page][key + 128];
                        let value = (head * 128 + dimension) * 32 + token;
                        wanted[page + 1][value] = wanted[page + 1][value + 1];
                    }
                }
            }
            let mut wanted = wanted.iter();
            for (lane, layer) in places() {
                for page in 0..2 {
                    for buffer in states.page(lane, layer, page).unwrap() {
                        let held: Vec<u16> = buffer.read().unwrap();
                        assert!(&held == wanted.next().unwrap(), "{lane}, {layer}, {page}");
                    }
                }
            }
        }

        #[test]
        fn a_lane_takes_only_what_it_stepped_and_holds() {
            let device = Device::new().unwrap();
            let mut states = states(&device, 1, 32);
            let block = |rows: u32| Block::chains(&device, &[rows]).unwrap();
            assert!(states.takes_prefill(0));
            let step = states.step(&device, &[0], block(16)).unwrap();
            assert!(!states.takes_prefill(0), "a step waits");
            let mut graph = CommandGraph::new();
            for path in [0, 0b10, 0b101, 0x1FFFF] {
                let refused = states.accept(&device, &mut graph, &step, &[path]);
                assert!(refused.is_err(), "{path:#b}");
            }
            accept(&device, &mut states, &step, &[0xFFFF]);
            assert!(states.takes_prefill(0));
            let again = states.accept(&device, &mut graph, &step, &[1]);
            assert!(again.is_err(), "a step accepted before");
            assert!(states.step(&device, &[0, 0], block(1)).is_err());
            assert!(states.step(&device, &[1], block(1)).is_err());
            assert!(states.page(0, 3, 0).is_err() && states.page(0, 0, 1).is_err());
            let step = states.step(&device, &[0], block(1)).unwrap();
            accept(&device, &mut states, &step, &[1]);
            let full = states.step(&device, &[0], block(16));
            assert!(full.is_err(), "a full lane");
        }

        #[test]
        fn a_lane_goes_back_to_a_checkpoint_and_to_nothing() {
            let device = Device::new().unwrap();
            let mut states = states(&device, 2, 64);
            prefill(&device, &mut states, 1, 40).unwrap();
            let checkpoint = states.checkpoint(1).unwrap();
            prefill(&device, &mut states, 1, 24).unwrap();
            assert!(prefill(&device, &mut states, 1, 1).is_err(), "a full lane");
            states.restore(1, &checkpoint).unwrap();
            assert_eq!([0, 1].map(|lane| states.committed(lane)), [0, 40]);
            states.reset();
            assert_eq!(states.committed(1), 0);
            prefill(&device, &mut states, 1, 64).unwrap();
        }

        #[test]
        fn states_nothing_is_checked_for_are_refused() {
            let device = Device::new().unwrap();
            let refused = |kinds: &[LayerKind], pairs, lanes, tokens| {
                KvStates::new(&device, kinds, &vec![1.0; pairs], lanes, tokens).is_err()
            };
            assert!(!refused(&KINDS, 64, 8, 32));
            assert!(refused(&KINDS, 64, 1, 0) && refused(&KINDS, 64, 1, MOST_TOKENS + 1));
            assert!(refused(&KINDS, 64, 0, 32) && refused(&KINDS, 64, 9, 32));
            assert!(refused(&KINDS, 32, 1, 32));
            assert!(refused(&[Full], 64, 1, 32) && refused(&[Sliding], 64, 1, 32));
        }
    }
}
