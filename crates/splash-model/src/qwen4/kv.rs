//! What the attention layers carry from step to step: the lanes' keys and
//! values in pages, and the indexer's keys.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/abi/KvExtent.h, runtime/ops/PageStorage.cpp and
//! runtime/ops/BlockIndexer.cpp (Apache-2.0; see NOTICE). Changes: equal
//! extents of bf16 pages, all there from the start, of which each lane owns a
//! run.
//!
//! A step writes its rows' keys and values in the slots after the lane's tokens
//! before it attends, a row after another. Those of a chain's rows are their
//! positions' slots; where the rows a lane accepts are not its first ones, they
//! move there. The next step overwrites the others.

use splash_metal::{Buffer, CommandGraph, Device, Storage};

use super::Dimensions;
use super::places::Places;
use crate::ops::{
    Block, KvLayer, MAX_BLOCK_ROWS, MAX_LANES, TARGET_PAIRS, Tree, attention_commit,
    indexer_commit, target_rope_tables,
};
use crate::target::PictureRows;
use crate::{ModelError, Result};

/// Tokens of a page (`SPLASH_TARGET_KV_BLOCK_TOKENS`).
pub const PAGE_TOKENS: u32 = 32;
/// An extent holds a multiple of these, which keeps every layer's part of it
/// aligned.
pub(crate) const EXTENT_PAGES: u32 = 32;
/// Alignment of the addresses in a page table, whose low bits hold the page.
pub(crate) const ADDRESS_ALIGNMENT: u64 = 16 * 1024;
/// The most pages of an extent, whose index the low bits of an entry hold
/// (`SPLASH_KV_PAGE_INDEX_BITS`).
const MAX_EXTENT_PAGES: u32 = 1 << 14;
/// The most tokens of a lane. The model's own window is twice as long, but
/// nothing past these was ever checked.
pub const MOST_TOKENS: u32 = 1 << 19;
const BF16: usize = 2;

/// Where the pages of the attention layers are in their extent, in bytes: each
/// layer's keys, then its values, `[page][head][token][dimension]`; after all
/// layers' the indexer's keys, `[layer][page][block][dimension]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLayout {
    pub layers: u32,
    /// Extents of as many pages, which the lanes' pages fill in turn.
    pub extents: u32,
    pub extent_pages: u32,
    /// A page of keys, or of values, of a layer.
    pub page_bytes: usize,
    /// A page of the indexer's keys of a layer.
    pub index_page_bytes: usize,
    /// The raw indexer keys of a layer's open block, all tokens but the last.
    pub pending_bytes: usize,
    pub block_tokens: u32,
    /// Bytes of an indexer key.
    pub index_key: usize,
}

impl KvLayout {
    /// For at least `pages` pages, in as few extents as reach them.
    pub fn new(dims: &Dimensions, pages: u32) -> Self {
        let index_key = dims.indexer_head as usize * BF16;
        let layers = dims.attention_layers();
        let page_bytes = (PAGE_TOKENS * dims.kv_width()) as usize * BF16;
        let extents = pages.div_ceil(most_extent_pages(layers, page_bytes)).max(1);
        Self {
            layers,
            extents,
            extent_pages: pages.div_ceil(extents).next_multiple_of(EXTENT_PAGES),
            page_bytes,
            index_page_bytes: (PAGE_TOKENS / dims.block_tokens) as usize * index_key,
            pending_bytes: (dims.block_tokens - 1) as usize * index_key,
            block_tokens: dims.block_tokens,
            index_key,
        }
    }

    fn region(&self) -> usize {
        self.extent_pages as usize * self.page_bytes
    }

    pub fn keys(&self, layer: u32, page: u32) -> usize {
        2 * layer as usize * self.region() + page as usize * self.page_bytes
    }

    pub fn values(&self, layer: u32, page: u32) -> usize {
        self.region() + self.keys(layer, page)
    }

    /// Where the indexer's plane starts.
    pub fn index_plane(&self) -> usize {
        self.keys(self.layers, 0)
    }

    /// The indexer's keys of a layer.
    pub fn index_layer_bytes(&self) -> usize {
        self.extent_pages as usize * self.index_page_bytes
    }

    pub fn index(&self, layer: u32, page: u32) -> usize {
        self.index_plane()
            + layer as usize * self.index_layer_bytes()
            + page as usize * self.index_page_bytes
    }

    /// The extent that holds a page of the lanes', and which of its pages it is.
    pub fn place(&self, page: u32) -> (usize, u32) {
        let extent = page / self.extent_pages;
        (extent as usize, page % self.extent_pages)
    }

    fn extent_bytes(&self) -> usize {
        self.index(self.layers, 0)
    }

    pub(crate) fn kv_layer(&self, layer: u32) -> KvLayer {
        KvLayer {
            extent_pages: self.extent_pages,
            offset: self.keys(layer, 0) as u32,
        }
    }
}

/// The most pages of an extent whose every page the kernels reach: they take a
/// layer's offset in 32 bits, and a page's index in the low bits of its entry.
pub(crate) fn most_extent_pages(layers: u32, page_bytes: usize) -> u32 {
    let before_last = 2 * (layers as usize - 1) * page_bytes;
    let pages = (u32::MAX as usize)
        .checked_div(before_last)
        .map_or(MAX_EXTENT_PAGES, |most| {
            most.min(MAX_EXTENT_PAGES as usize) as u32
        });
    pages / EXTENT_PAGES * EXTENT_PAGES
}

/// One lane's part of a step.
#[derive(Clone, Debug)]
pub struct KvLaneStep {
    pub lane: usize,
    /// Tokens before the step's rows, and so the first one's position.
    pub committed: u32,
    /// The lane's pages: an entry each, for keys and values and for the index.
    pub pages: Buffer,
    pub index_pages: Buffer,
    /// The open blocks' raw indexer keys, a layer after another: before the
    /// step, and where accepting its rows writes them.
    pub pending: Buffer,
    pub next_pending: Buffer,
    /// What a prompt's rows leave.
    places: Places,
}

/// A step of some lanes, which every attention layer of its graph takes part
/// in.
#[derive(Clone, Debug)]
pub struct KvStep {
    pub layout: KvLayout,
    pub extents: Vec<Buffer>,
    pub lane_pages: u32,
    pub block: Block,
    pub lanes: Vec<KvLaneStep>,
    /// Rows from one layer's part of `raw_keys` and `block_keys` to the next's.
    pub layer_rows: u32,
    /// The rows' raw indexer keys, and the keys of the blocks they complete.
    pub raw_keys: Buffer,
    pub block_keys: Buffer,
    /// `BlockIndexerBlock` of the blocks each lane's rows may complete, in a
    /// decode step [`Self::LANE_BLOCKS`] a lane.
    pub blocks: Buffer,
    pub inverse_frequencies: Buffer,
    /// The rows' rotary tables, which [`Self::rope_tables`] fills.
    pub cosine: Buffer,
    pub sine: Buffer,
    positions: Buffer,
}

impl KvStep {
    /// Blocks a lane's rows of a decode step may end in.
    pub const LANE_BLOCKS: u32 = MAX_BLOCK_ROWS / 4 + 1;

    /// Fills the tables all layers of the graph read; before the first one.
    pub fn rope_tables(&self, graph: &mut CommandGraph) {
        target_rope_tables(
            graph,
            &self.positions,
            &self.inverse_frequencies,
            &self.cosine,
            &self.sine,
            self.block.rows(),
        );
    }

    /// Declares the pages, which the kernels reach through the lanes' tables.
    pub(crate) fn reach_pages(&self, graph: &mut CommandGraph) {
        for extent in &self.extents {
            graph.reach(extent);
        }
    }

    /// Tokens of the longest lane, the step's rows with them.
    pub fn most_tokens(&self) -> u32 {
        let lanes = self.lanes.iter().zip(self.block.lanes());
        let tokens = lanes.map(|(lane, rows)| lane.committed + rows.rows);
        tokens.max().unwrap_or(0)
    }

    /// A layer's part of the raw keys or block keys.
    pub(crate) fn layer_keys(&self, keys: &Buffer, layer: u32) -> Result<Buffer> {
        let bytes = self.layer_rows as usize * self.layout.index_key;
        Ok(keys.view(layer as usize * bytes, bytes)?)
    }
}

#[derive(Debug)]
struct Lane {
    pages: Buffer,
    index_pages: Buffer,
    pending: [Buffer; 2],
    /// Which pending keys the next step reads; accepting writes the others.
    turn: usize,
    committed: u32,
    /// Rows of the last step, until some are accepted.
    stepped: u32,
    places: Places,
}

/// The attention states of a number of lanes, empty at first.
#[derive(Debug)]
pub struct KvStates {
    layout: KvLayout,
    extents: Vec<Buffer>,
    lane_pages: u32,
    lanes: Vec<Lane>,
    inverse_frequencies: Buffer,
    /// What the rows of all decode steps share.
    rows: RowBuffers,
}

impl Lane {
    /// Goes on after `tokens` tokens that left `places`, with the first pending
    /// keys.
    fn begin(&mut self, tokens: u32, places: Places) {
        self.turn = 0;
        self.committed = tokens;
        self.stepped = 0;
        self.places = places;
    }
}

/// What a lane carries on after its tokens, but for their rows.
#[derive(Clone, Debug)]
pub struct KvCheckpoint {
    tokens: u32,
    places: Places,
    /// The keys of its unfinished block.
    pending: Vec<u8>,
}

/// What the layers compute for a step's rows.
#[derive(Clone, Debug)]
struct RowBuffers {
    /// Rows a layer's part of the keys holds.
    rows: u32,
    raw_keys: Buffer,
    block_keys: Buffer,
    cosine: Buffer,
    sine: Buffer,
}

impl RowBuffers {
    fn new(device: &Device, layout: &KvLayout, rows: u32) -> Result<Self> {
        let shared = |bytes: usize| device.buffer(bytes, Storage::Shared);
        let keys = || shared((layout.layers * rows) as usize * layout.index_key);
        let rope = || shared((rows * TARGET_PAIRS) as usize * size_of::<f32>());
        Ok(Self {
            rows,
            raw_keys: keys()?,
            block_keys: keys()?,
            cosine: rope()?,
            sine: rope()?,
        })
    }
}

impl KvStates {
    /// Lanes of up to `tokens` tokens each.
    pub fn new(device: &Device, dims: &Dimensions, lanes: usize, tokens: u32) -> Result<Self> {
        let refused = || {
            ModelError::Unsupported(format!(
                "attention states of {lanes} lanes of {tokens} tokens"
            ))
        };
        let holds = (1..=MOST_TOKENS).contains(&tokens) && (1..=MAX_LANES).contains(&lanes);
        if dims.block_tokens != 4 || !holds {
            return Err(refused());
        }
        let lane_pages = tokens.div_ceil(PAGE_TOKENS);
        let layout = KvLayout::new(dims, lane_pages * lanes as u32);
        // Shared storage starts zeroed.
        let shared = |bytes: usize| device.buffer(bytes, Storage::Shared);
        let extents = (0..layout.extents).map(|_| shared(layout.extent_bytes()));
        let extents: Vec<Buffer> = extents.collect::<std::result::Result<_, _>>()?;
        let addresses: Vec<u64> = extents.iter().map(Buffer::gpu_address).collect();
        if let Some(address) = addresses
            .iter()
            .find(|a| !a.is_multiple_of(ADDRESS_ALIGNMENT))
        {
            return Err(ModelError::Unsupported(format!(
                "an extent at {address:#x}"
            )));
        }
        let table = |lane: usize, plane: usize| {
            let first = lane as u32 * lane_pages;
            let entry = |page: u32| {
                let (extent, page) = layout.place(page);
                (addresses[extent] + plane as u64) | u64::from(page)
            };
            let entries: Vec<u64> = (first..first + lane_pages).map(entry).collect();
            device.buffer_with(&entries)
        };
        let pending = || shared(layout.layers as usize * layout.pending_bytes);
        let lane = |lane: usize| -> Result<Lane> {
            Ok(Lane {
                pages: table(lane, 0)?,
                index_pages: table(lane, layout.index_plane())?,
                pending: [pending()?, pending()?],
                turn: 0,
                committed: 0,
                stepped: 0,
                places: Places::default(),
            })
        };
        Ok(Self {
            layout,
            lane_pages,
            lanes: (0..lanes).map(lane).collect::<Result<_>>()?,
            inverse_frequencies: device.buffer_with(&dims.inverse_frequencies())?,
            rows: RowBuffers::new(device, &layout, lanes as u32 * MAX_BLOCK_ROWS)?,
            extents,
        })
    }

    /// Empties the lanes, in the room they have. What they held stays there
    /// unread: rows read only the tokens before them and their own.
    pub fn reset(&mut self) {
        for lane in &mut self.lanes {
            lane.begin(0, Places::default());
        }
    }

    /// What brings the lane back to its tokens with [`Self::restore`], as long
    /// as their rows are not written over. No step may be running.
    pub fn checkpoint(&self, lane: usize) -> Result<KvCheckpoint> {
        let lane = &self.lanes[lane];
        Ok(KvCheckpoint {
            tokens: lane.committed,
            places: lane.places,
            pending: lane.pending[lane.turn].read()?,
        })
    }

    /// Goes back to a [`Self::checkpoint`] of the lane, which since then has
    /// written only rows after it. No step may be running.
    pub fn restore(&mut self, lane: usize, checkpoint: &KvCheckpoint) -> Result<()> {
        let lane = &mut self.lanes[lane];
        lane.pending[0].write(&checkpoint.pending)?;
        lane.begin(checkpoint.tokens, checkpoint.places);
        Ok(())
    }

    /// Tokens the lane has accepted.
    pub fn committed(&self, lane: usize) -> u32 {
        self.lanes[lane].committed
    }

    /// The next step of `lanes`, whose rows are the block's in turn. Until
    /// [`Self::accept`], another step of a lane replaces this one. All steps
    /// share the buffers of their rows' keys and tables.
    pub fn step(&mut self, device: &Device, lanes: &[usize], block: Block) -> Result<KvStep> {
        let step = self.rows_after(device, lanes, block, &[], self.rows.clone())?;
        for (&index, rows) in lanes.iter().zip(step.block.lanes()) {
            self.lanes[index].stepped = rows.rows;
        }
        Ok(step)
    }

    /// The next rows of a lane's prompt, those of a [`Block::prompt`], some of
    /// which stand for `pictures`. Its layers write what the lane carries on; [`Self::keep_prefill`] keeps it.
    pub fn prefill(
        &mut self,
        device: &Device,
        lane: usize,
        block: Block,
        pictures: &[PictureRows],
    ) -> Result<KvStep> {
        let rows = RowBuffers::new(device, &self.layout, block.rows())?;
        let step = self.rows_after(device, &[lane], block, pictures, rows)?;
        self.lanes[lane].stepped = 0;
        Ok(step)
    }

    /// Goes on from the rows of the last [`Self::prefill`].
    pub fn keep_prefill(&mut self, step: &KvStep) {
        for (of_step, rows) in step.lanes.iter().zip(step.block.lanes()) {
            let lane = &mut self.lanes[of_step.lane];
            lane.committed = of_step.committed + rows.rows;
            lane.places = of_step.places;
            lane.turn = 1 - lane.turn;
        }
    }

    /// Rows of `lanes` after their tokens, computed in `buffers`: of a prompt
    /// with `pictures`, or of texts.
    fn rows_after(
        &self,
        device: &Device,
        lanes: &[usize],
        block: Block,
        pictures: &[PictureRows],
        buffers: RowBuffers,
    ) -> Result<KvStep> {
        let distinct = (1..lanes.len()).all(|i| !lanes[..i].contains(&lanes[i]));
        let known = lanes.iter().all(|&l| l < self.lanes.len());
        if !distinct || !known || lanes.len() != block.lanes().len() {
            return Err(ModelError::Unsupported(format!(
                "a step of lanes {lanes:?}"
            )));
        }
        let held = self.lane_pages * PAGE_TOKENS;
        let lane_blocks = if block.is_prompt() {
            block.rows() / self.layout.block_tokens + 1
        } else {
            KvStep::LANE_BLOCKS
        };
        let mut steps = Vec::with_capacity(lanes.len());
        let (mut positions, mut blocks) = (Vec::new(), Vec::new());
        for (at, (&index, rows)) in lanes.iter().zip(block.lanes()).enumerate() {
            let lane = &self.lanes[index];
            let committed = lane.committed;
            if committed + rows.rows > held {
                return Err(ModelError::Unsupported(format!(
                    "{} rows after {committed} tokens in a lane of {held}",
                    rows.rows
                )));
            }
            let block_tokens = self.layout.block_tokens;
            // The rows of a tree are a text's, and so are those of its blocks.
            let (of_rows, of_blocks, after) = match block.trees().get(at) {
                Some(tree) => {
                    let place = |row| lane.places.text(committed + tree.depth(row));
                    let of_rows = (0..rows.rows).map(place).collect();
                    (of_rows, Vec::new(), lane.places)
                }
                None => {
                    let next = lane.places;
                    let (of_rows, after) =
                        next.prompt(committed, rows.rows, pictures, block_tokens);
                    (of_rows.clone(), of_rows, after)
                }
            };
            positions.extend(of_rows.into_iter().flatten());
            // A block's record: its first token's position and rotary places.
            let open = committed / block_tokens;
            let of_lane = open..open + lane_blocks;
            blocks.extend(of_lane.flat_map(|b| {
                let first = b * block_tokens;
                let [time, down, across] = lane.places.first_of_block(first, committed, &of_blocks);
                [first, time, down, across]
            }));
            steps.push(KvLaneStep {
                lane: index,
                committed,
                pages: lane.pages.clone(),
                index_pages: lane.index_pages.clone(),
                pending: lane.pending[lane.turn].clone(),
                next_pending: lane.pending[1 - lane.turn].clone(),
                places: after,
            });
        }
        Ok(KvStep {
            layout: self.layout,
            extents: self.extents.clone(),
            lane_pages: self.lane_pages,
            lanes: steps,
            layer_rows: buffers.rows,
            raw_keys: buffers.raw_keys,
            block_keys: buffers.block_keys,
            blocks: device.buffer_with(&blocks)?,
            inverse_frequencies: self.inverse_frequencies.clone(),
            cosine: buffers.cosine,
            sine: buffers.sine,
            positions: device.buffer_with(&positions)?,
            block,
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
            let held = trees.get(at).is_some_and(|tree: &Tree| tree.holds(path));
            let current = lane.committed == of_step.committed;
            if !held || !current || path >> lane.stepped != 0 {
                return Err(refused());
            }
        }
        let moved = paths.iter().any(|path| path & (path + 1) != 0);
        let paths_buffer = device.buffer_with(paths)?;
        indexer_commit(graph, step, &paths_buffer);
        if moved {
            attention_commit(graph, step, &paths_buffer);
        }
        for (of_step, path) in step.lanes.iter().zip(paths) {
            let lane = &mut self.lanes[of_step.lane];
            let (committed, rows) = (lane.committed, path.count_ones());
            let block_tokens = self.layout.block_tokens;
            lane.places = lane.places.after_text(committed, rows, block_tokens);
            lane.committed += rows;
            lane.turn = 1 - lane.turn;
            lane.stepped = 0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::MAX_PROMPT_ROWS;
    use crate::qwen4::dimensions::QWEN4_35B;

    #[test]
    fn the_layers_parts_follow_each_other() {
        let layout = KvLayout::new(&QWEN4_35B, 3);
        assert_eq!((layout.layers, layout.extents), (10, 1));
        assert_eq!(layout.extent_pages, 32);
        assert_eq!(layout.page_bytes, 2 * 32 * 256 * 2);
        assert_eq!(layout.values(0, 0), 32 * 32768);
        assert_eq!(layout.keys(1, 2), 32 * 65536 + 2 * 32768);
        assert_eq!(layout.index_plane(), 10 * 32 * 65536);
        assert_eq!(layout.index(1, 1), layout.index_plane() + 33 * 2048);
        assert_eq!(layout.pending_bytes, 3 * 256);
    }

    /// `splash_kv_offset` of upstream's `KvExtent.h`, for pages without scales.
    fn upstream_offset(pages: u64, page_bytes: u64, layer: u64, tensor: u64, index: u64) -> u64 {
        let region = layer * pages * 2 * page_bytes;
        let before = tensor.div_ceil(2) * page_bytes;
        region + pages * before + index * page_bytes
    }

    #[test]
    fn a_long_extents_pages_are_where_the_kernels_look() {
        const KEYS: u64 = 0;
        const VALUES: u64 = 2;
        let layout = KvLayout::new(&QWEN4_35B, 131_072 / PAGE_TOKENS);
        assert_eq!((layout.extents, layout.extent_pages), (1, 4096));
        for layer in 0..layout.layers {
            let want = |tensor, page| upstream_offset(4096, 32768, layer.into(), tensor, page);
            assert_eq!(u64::from(layout.kv_layer(layer).offset), want(KEYS, 0));
            for page in [0, 1, 4095] {
                assert_eq!(layout.keys(layer, page) as u64, want(KEYS, page.into()));
                assert_eq!(layout.values(layer, page) as u64, want(VALUES, page.into()));
            }
        }
    }

    #[test]
    fn an_extent_ends_where_a_layers_offset_does_not_fit() {
        let extents = |dims: &Dimensions, pages: u32| {
            let layout = KvLayout::new(dims, pages);
            assert!(layout.extents * layout.extent_pages >= pages);
            assert!(u32::try_from(layout.keys(layout.layers - 1, 0)).is_ok());
            (layout.extents, layout.extent_pages)
        };
        // The last layer's keys start after 18 regions of 32 KiB pages.
        assert_eq!(extents(&QWEN4_35B, 7264), (1, 7264));
        assert_eq!(extents(&QWEN4_35B, 7265), (2, 3648));
        assert_eq!(extents(&QWEN4_35B, MOST_TOKENS / PAGE_TOKENS), (3, 5472));
        // With fewer layers, where a page's index does not.
        for layers in [4, 8] {
            let short = Dimensions {
                layers,
                ..QWEN4_35B
            };
            assert_eq!(extents(&short, 1 << 14), (1, 1 << 14));
            assert_eq!(extents(&short, (1 << 14) + 1), (2, (1 << 13) + 32));
        }
    }

    #[test]
    fn a_page_is_in_one_extent() {
        let layout = KvLayout::new(&QWEN4_35B, MOST_TOKENS / PAGE_TOKENS);
        let places = [0, 5471, 5472, 10_944, 16_383].map(|page| layout.place(page));
        assert_eq!(places, [(0, 0), (0, 5471), (1, 0), (2, 0), (2, 5439)]);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    mod gpu {
        use super::*;

        const KEY: usize = 128;

        fn accept(device: &Device, states: &mut KvStates, step: &KvStep, paths: &[u32]) {
            let mut graph = CommandGraph::new();
            states.accept(device, &mut graph, step, paths).unwrap();
            device.run(&graph).unwrap();
        }

        /// The first value of each key in a buffer.
        fn firsts(buffer: &Buffer) -> Vec<u16> {
            let values: Vec<u16> = buffer.read().unwrap();
            values.iter().step_by(KEY).copied().collect()
        }

        #[test]
        fn accepted_rows_fill_the_index_and_the_open_block() {
            let device = Device::new().unwrap();
            let mut states = KvStates::new(&device, &QWEN4_35B, 2, 64).unwrap();
            let layer = 3;
            // Row r's raw key is r + 1, the key of a block it ends 100 + r.
            let mark = |states: &KvStates, from: u16| {
                let row = |r: usize| vec![from + r as u16; KEY];
                let rows: Vec<u16> = (0..32).flat_map(row).collect();
                let bytes = rows.len() * 2;
                let keys = if from < 100 {
                    &states.rows.raw_keys
                } else {
                    &states.rows.block_keys
                };
                let part = keys.view(layer * bytes, bytes).unwrap();
                part.write(&rows).unwrap();
            };
            mark(&states, 1);
            mark(&states, 100);
            let block = |rows: &[u32]| Block::chains(&device, rows).unwrap();

            // Lane 1 first: six of its seven rows, then lane 0's only one.
            let step = states.step(&device, &[1, 0], block(&[7, 1])).unwrap();
            accept(&device, &mut states, &step, &[0b11_1111, 0b1]);
            assert_eq!([0, 1].map(|l| states.committed(l)), [1, 6]);
            let pending = |step: &KvStep, lane: usize| {
                let bytes = step.layout.pending_bytes;
                let pending = &step.lanes[lane].pending;
                firsts(&pending.view(layer * bytes, bytes).unwrap())
            };
            let step = states.step(&device, &[1, 0], block(&[3, 1])).unwrap();
            assert_eq!(pending(&step, 0), [5, 6, 0]);
            assert_eq!(pending(&step, 1), [8, 0, 0]);

            // Rows 0 and 1 end lane 1's second block, whose key is row 1's.
            accept(&device, &mut states, &step, &[0b111, 0b1]);
            let index = |page: u32| {
                let layout = &step.layout;
                let at = layout.index(layer as u32, page);
                let page = step.extents[0].view(at, layout.index_page_bytes);
                firsts(&page.unwrap())
            };
            // Lane 1's pages come after lane 0's two.
            assert_eq!(index(2), [103, 101, 0, 0, 0, 0, 0, 0]);
            assert_eq!(index(0), [0; 8]);
            let step = states.step(&device, &[1, 0], block(&[1, 1])).unwrap();
            assert_eq!(pending(&step, 0), [3, 0, 0]);
            assert_eq!(pending(&step, 1), [8, 4, 0]);
        }

        #[test]
        fn a_prompt_is_kept_whole() {
            let device = Device::new().unwrap();
            let mut states = KvStates::new(&device, &QWEN4_35B, 2, 64).unwrap();
            let block = Block::prompt(&device, 42).unwrap();
            let step = states.prefill(&device, 1, block, &[]).unwrap();
            assert_eq!(step.layer_rows, 42);
            let mut graph = CommandGraph::new();
            let refused = states.accept(&device, &mut graph, &step, &[1]);
            assert!(refused.is_err(), "a prompt has no path");
            states.keep_prefill(&step);
            assert_eq!([0, 1].map(|l| states.committed(l)), [0, 42]);

            // What the prompt left open is what the next rows read.
            let block = Block::chains(&device, &[1]).unwrap();
            let next = states.step(&device, &[1], block).unwrap();
            assert_eq!(next.lanes[0].committed, 42);
            step.lanes[0].next_pending.write(&[7u16]).unwrap();
            assert_eq!(firsts(&next.lanes[0].pending)[0], 7);
            let block = Block::prompt(&device, 23).unwrap();
            assert!(
                states.prefill(&device, 1, block, &[]).is_err(),
                "a full lane"
            );
            assert!(Block::prompt(&device, 0).is_err());
            assert!(Block::prompt(&device, MAX_PROMPT_ROWS + 1).is_err());
        }

        #[test]
        fn a_lane_takes_only_what_it_stepped_and_holds() {
            let device = Device::new().unwrap();
            let mut states = KvStates::new(&device, &QWEN4_35B, 1, 32).unwrap();
            let block = |rows: u32| Block::chains(&device, &[rows]).unwrap();
            let step = states.step(&device, &[0], block(16)).unwrap();
            let mut graph = CommandGraph::new();
            for path in [0, 0b10, 0b101, 0x1FFFF] {
                let refused = states.accept(&device, &mut graph, &step, &[path]);
                assert!(refused.is_err(), "{path:#b}");
            }
            accept(&device, &mut states, &step, &[0xFFFF]);
            assert!(
                states.accept(&device, &mut graph, &step, &[1]).is_err(),
                "a step accepted before"
            );
            let step = states.step(&device, &[0], block(1)).unwrap();
            accept(&device, &mut states, &step, &[1]);
            assert!(
                states.step(&device, &[0], block(16)).is_err(),
                "a full lane"
            );
        }

        #[test]
        fn a_reset_lane_has_all_its_room_again() {
            let device = Device::new().unwrap();
            let mut states = KvStates::new(&device, &QWEN4_35B, 1, 32).unwrap();
            let block = |rows: u32| Block::prompt(&device, rows).unwrap();
            let first = states.prefill(&device, 0, block(32), &[]).unwrap();
            states.keep_prefill(&first);
            assert!(
                states.prefill(&device, 0, block(1), &[]).is_err(),
                "a full lane"
            );
            states.reset();
            assert_eq!(states.committed(0), 0);
            let again = states.prefill(&device, 0, block(32), &[]).unwrap();
            let (first, again) = (&first.lanes[0], &again.lanes[0]);
            assert_eq!(again.committed, 0);
            assert!(again.pages.same_allocation(&first.pages));
            assert!(again.pending.same_allocation(&first.pending));
        }

        #[test]
        fn a_long_context_has_a_page_entry_every_32_tokens() {
            let device = Device::new().unwrap();
            let states = KvStates::new(&device, &QWEN4_35B, 1, MOST_TOKENS).unwrap();
            let plane = states.layout.index_plane() as u64;
            let lane = &states.lanes[0];
            for (table, plane) in [(&lane.pages, 0), (&lane.index_pages, plane)] {
                let entries: Vec<u64> = table.read().unwrap();
                assert_eq!(entries.len(), 16_384);
                for (page, extent, of_extent) in [(5471, 0, 5471), (5472, 1, 0), (16_383, 2, 5439)]
                {
                    let address = states.extents[extent].gpu_address() + plane;
                    assert_eq!(entries[page], address + of_extent, "page {page}");
                }
            }
            for extent in &states.extents {
                assert_eq!(extent.len(), 5472 * (10 * 65536 + 10 * 2048));
            }
            for (lanes, tokens) in [(1, 0), (0, 32), (1, MOST_TOKENS + 1), (1, u32::MAX)] {
                let refused = KvStates::new(&device, &QWEN4_35B, lanes, tokens);
                assert!(refused.is_err(), "{lanes} lanes of {tokens} tokens");
            }
        }
    }
}
