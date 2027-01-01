//! The sparse selection on constructed rows and indexes, which need no model:
//! the indexer's queries, the blocks' scores, the rows' masks and the tiles'
//! lists, each against the CPU reference.

mod common;

use common::{BF16_ERROR, assert_close, read_bf16, relative_error, sample, to_bf16};
use splash_gguf::TensorType;
use splash_metal::{CommandGraph, Device};
use splash_model::ops::{
    Block, BlockLists, MAX_PROMPT_ROWS, SelectionScratch, attention_block_lists, indexer_project,
    indexer_select, indexer_select_rows,
};
use splash_model::planes::Floats;
use splash_model::qwen4::dimensions::{Dimensions, QWEN4_35B};
use splash_model::qwen4::kv::{KvStates, KvStep};
use splash_model::reference::{Attention, block_list, block_scores, select_blocks};

const HEADS: usize = 4;
const WIDTH: usize = 128;
const TOP: u32 = 512;
/// Capacity of a lane, and of the masks.
const TOKENS: u32 = 12_000;
/// The layer and the lane the selection reads, neither the first.
const LAYER: u32 = 3;
const LANE: usize = 1;

/// What lanes and masks hold, and the attention layer read.
struct Capacity {
    dims: Dimensions,
    tokens: u32,
    layer: u32,
}

const SHORT: Capacity = Capacity {
    dims: QWEN4_35B,
    tokens: TOKENS,
    layer: LAYER,
};
/// Of two attention layers, to take less memory. The second of three lanes
/// has its pages in two extents, the first 100,032 tokens in one.
const LONG: Capacity = Capacity {
    dims: Dimensions {
        layers: 8,
        ..QWEN4_35B
    },
    tokens: 200_000,
    layer: 1,
};

/// What the masks hold before a selection.
const UNWRITTEN: u32 = 0xDEAD_BEEF;

fn run(device: &Device, build: impl FnOnce(&mut CommandGraph)) {
    let mut graph = CommandGraph::new();
    build(&mut graph);
    device.run(&graph).unwrap();
}

/// Lanes that hold `committed` tokens each, their pages empty.
fn lanes_after(device: &Device, capacity: &Capacity, committed: &[u32]) -> KvStates {
    let Capacity { dims, tokens, .. } = capacity;
    let mut states = KvStates::new(device, dims, committed.len(), *tokens).unwrap();
    for (lane, &tokens) in committed.iter().enumerate() {
        for first in (0..tokens).step_by(MAX_PROMPT_ROWS as usize) {
            let rows = MAX_PROMPT_ROWS.min(tokens - first);
            let block = Block::prompt(device, rows).unwrap();
            let step = states.prefill(device, lane, block, &[]).unwrap();
            states.keep_prefill(&step);
        }
    }
    states
}

/// `rows` rows of a prompt after `first` tokens of the lane.
fn prompt_step(device: &Device, capacity: &Capacity, first: u32, rows: u32) -> KvStep {
    let mut states = lanes_after(device, capacity, &[0, first, 0]);
    let block = Block::prompt(device, rows).unwrap();
    states.prefill(device, LANE, block, &[]).unwrap()
}

/// Puts one key a block in a lane's index, from its first block on.
fn write_index(step: &KvStep, layer: u32, lane: usize, keys: &[f32]) {
    let layout = &step.layout;
    let first = lane as u32 * step.lane_pages;
    let keys = to_bf16(keys);
    for (page, keys) in keys.chunks(layout.index_page_bytes / 2).enumerate() {
        let (extent, page) = layout.place(first + page as u32);
        let at = layout.index(layer, page);
        let index = step.extents[extent].view(at, keys.len() * 2).unwrap();
        index.write(keys).unwrap();
    }
}

struct Selected {
    scores: Vec<f32>,
    masks: Vec<u32>,
    mask_words: usize,
}

/// Selects for `rows` rows after `first` tokens, `score_rows` at a time, from
/// one key a complete block.
fn select(
    device: &Device,
    capacity: &Capacity,
    (first, rows): (u32, u32),
    score_rows: u32,
    queries: &[f32],
    keys: &[f32],
) -> Selected {
    let &Capacity { tokens, layer, .. } = capacity;
    let step = prompt_step(device, capacity, first, rows);
    write_index(&step, layer, LANE, keys);
    let scratch = SelectionScratch::new(device, tokens, rows, score_rows).unwrap();
    scratch.queries.write(&to_bf16(queries)).unwrap();
    let mask_words = scratch.mask_words() as usize;
    let unwritten = vec![UNWRITTEN; rows as usize * mask_words];
    scratch.masks.write(&unwritten).unwrap();
    run(device, |g| {
        indexer_select(g, layer, TOP, &step, &scratch).unwrap()
    });
    Selected {
        scores: scratch.scores.read().unwrap(),
        masks: scratch.masks.read().unwrap(),
        mask_words,
    }
}

fn complete(first: u32, row: usize) -> usize {
    (first as usize + row + 1) / 4
}

/// A row's mask words of the blocks, as the kernel leaves them: it clears
/// two blocks past the open one and writes no later word.
fn mask(blocks: &[u32], complete: usize, words: usize) -> Vec<u32> {
    let mut mask = vec![UNWRITTEN; words];
    mask[..((complete + 2) / 32 + 1).min(words)].fill(0);
    for block in blocks {
        mask[*block as usize / 32] |= 1 << (block % 32);
    }
    mask
}

/// Checks a selection's scores, and its masks against what the reference
/// selects by the kernel's own scores and by its own.
fn check(
    device: &Device,
    capacity: &Capacity,
    (first, rows): (u32, u32),
    queries: &[f32],
    keys: &[f32],
    exact: bool,
) {
    let label = format!("{rows} rows after {first}");
    let got = select(device, capacity, (first, rows), rows, queries, keys);
    let stride = got.scores.len() / rows as usize;
    for row in 0..rows as usize {
        let complete = complete(first, row);
        let label = format!("{label}, row {row}");
        let query = &queries[row * HEADS * WIDTH..][..HEADS * WIDTH];
        let want = block_scores(query, &keys[..complete * WIDTH], WIDTH);
        let mut selected = select_blocks(&want, TOP as usize);
        if complete > TOP as usize {
            let scores = &got.scores[row * stride..][..complete];
            assert_close(&label, scores, &want, 1e-5, 1e-5);
            let by_kernel = select_blocks(scores, TOP as usize);
            assert!(!exact || by_kernel == selected, "{label}: other ties");
            assert_eq!(by_kernel.len(), TOP as usize + 1, "{label}");
            selected = by_kernel;
        }
        let words = &got.masks[row * got.mask_words..][..got.mask_words];
        let want = mask(&selected, complete, got.mask_words);
        assert!(words == want, "{label}: mask");
    }

    // In turns of fewer rows than there are.
    let turns = select(device, capacity, (first, rows), 8, queries, keys);
    assert!(turns.masks == got.masks, "{label}: masks in turns");
}

/// Makes one key a block, of so many blocks.
type Keys = fn(usize) -> Vec<f32>;

/// Small whole numbers, whose products' sums fp32 holds exactly.
fn whole_row(row: usize) -> [f32; WIDTH] {
    let of = |c: usize| (row as u64 * 131 + c as u64 + 1) * 2_654_435_761 % 7;
    std::array::from_fn(|c| of(c) as f32 - 3.0)
}

fn whole(rows: usize, period: usize) -> Vec<f32> {
    (0..rows).flat_map(|r| whole_row(r % period)).collect()
}

/// Keys whose every score comes many times.
fn repeated(blocks: usize) -> Vec<f32> {
    whole(blocks, 37)
}

/// Keys that all score zero but a few.
fn mostly_zero(blocks: usize) -> Vec<f32> {
    let step = blocks.div_ceil(40);
    let scores = |b: usize| b >= 1500 && (b - 1500).is_multiple_of(step);
    let key = |b| {
        if scores(b) {
            whole_row(b)
        } else {
            [0.0; WIDTH]
        }
    };
    (0..blocks).flat_map(key).collect()
}

fn sampled(blocks: usize) -> Vec<f32> {
    sample(blocks + 1, WIDTH, 1.5)[WIDTH..].to_vec()
}

#[test]
fn queries_are_normalized_and_rotated_by_their_positions() {
    let device = Device::new().unwrap();
    let mut states = lanes_after(&device, &SHORT, &[5, 9001]);
    let lanes = [(5, 3), (9001, 11)];
    let block = Block::chains(&device, &lanes.map(|l| l.1)).unwrap();
    let step = states.step(&device, &[0, 1], block).unwrap();
    let rows = step.block.rows();

    let spread = |values: Vec<f32>| -> Vec<f32> {
        let values = values.into_iter().enumerate();
        // Not bf16 any more.
        values
            .map(|(i, x)| x * (1.0 + i as f32 * 1e-6) + 1e-3)
            .collect()
    };
    let query = spread(sample(rows as usize, HEADS * WIDTH, 4.0));
    let key = spread(sample(rows as usize + 1, WIDTH, 2.0)[WIDTH..].to_vec());
    let norm: Vec<f32> = (0..WIDTH).map(|i| 0.5 + i as f32 / 100.0).collect();
    let query_norm = Floats {
        dtype: TensorType::F32,
        rows: 1,
        columns: WIDTH as u32,
        buffer: device.buffer_with(&norm).unwrap(),
    };
    let scratch = SelectionScratch::new(&device, TOKENS, rows, rows).unwrap();
    let raw = [&query, &key].map(|v| device.buffer_with(v).unwrap());
    run(&device, |g| {
        step.rope_tables(g);
        indexer_project(g, &query_norm, LAYER, &raw[0], &raw[1], &step, &scratch).unwrap()
    });

    let reference = Attention {
        dims: &QWEN4_35B,
        query_norm: Vec::new(),
        key_norm: Vec::new(),
        indexer_query_norm: norm,
        indexer_key_norm: Vec::new(),
    };
    let positions = lanes.iter().flat_map(|&(first, rows)| first..first + rows);
    let raw = query.as_chunks::<{ HEADS * WIDTH }>().0.iter();
    let want: Vec<f32> = raw
        .zip(positions)
        .flat_map(|(q, p)| reference.block_queries(q, p))
        .collect();
    let error = relative_error(&read_bf16(&scratch.queries), &want, WIDTH);
    println!("queries {error:e}");
    assert!(error <= BF16_ERROR, "queries {error}");

    let from = (LAYER * step.layer_rows) as usize * step.layout.index_key;
    let bytes = rows as usize * step.layout.index_key;
    let keys: Vec<u16> = step.raw_keys.view(from, bytes).unwrap().read().unwrap();
    assert!(keys == to_bf16(&key), "raw keys");
}

/// Selects for decode rows, each of `lanes` some rows after its first tokens,
/// and checks their scores, masks and row masks. A lane's index holds the
/// blocks before its rows, and the step's block keys those its rows end. With
/// `exact` the keys are whole numbers.
fn check_decode(
    device: &Device,
    capacity: &Capacity,
    lanes: &[(u32, u32)],
    make_keys: Keys,
    exact: bool,
) {
    let &Capacity { tokens, layer, .. } = capacity;
    let committed: Vec<u32> = lanes.iter().map(|l| l.0).collect();
    let mut states = lanes_after(device, capacity, &committed);
    let block = Block::chains(device, &lanes.iter().map(|l| l.1).collect::<Vec<_>>()).unwrap();
    let of_step: Vec<usize> = (0..lanes.len()).collect();
    let step = states.step(device, &of_step, block).unwrap();
    let rows = step.block.rows() as usize;
    let queries = if exact { repeated } else { sampled }(rows * HEADS);

    // The rows that end no block leave keys that would score highest.
    let mut block_keys = vec![100.0; rows * WIDTH];
    let mut keys = Vec::new();
    let mut first_row = 0;
    for (lane, &(first, of_lane)) in lanes.iter().enumerate() {
        let of_blocks = make_keys((first + of_lane) as usize / 4);
        let (history, own) = of_blocks.split_at(first as usize / 4 * WIDTH);
        write_index(&step, layer, lane, history);
        let ends = (0..of_lane as usize).filter(|r| (first as usize + r + 1).is_multiple_of(4));
        for (row, key) in ends.zip(own.as_chunks::<WIDTH>().0) {
            block_keys[(first_row + row) * WIDTH..][..WIDTH].copy_from_slice(key);
        }
        first_row += of_lane as usize;
        keys.push(of_blocks);
    }
    let from = (layer * step.layer_rows) as usize * step.layout.index_key;
    let of_layer = step.block_keys.view(from, rows * WIDTH * 2).unwrap();
    of_layer.write(&to_bf16(&block_keys)).unwrap();

    let scratch = SelectionScratch::new(device, tokens, rows as u32, rows as u32).unwrap();
    let words = scratch.mask_words() as usize;
    scratch.queries.write(&to_bf16(&queries)).unwrap();
    scratch.masks.write(&vec![UNWRITTEN; rows * words]).unwrap();
    run(device, |g| {
        indexer_select_rows(g, layer, TOP, &step, &scratch).unwrap()
    });

    let scores: Vec<f32> = scratch.scores.read().unwrap();
    let masks: Vec<u32> = scratch.masks.read().unwrap();
    let row_masks: Vec<u32> = scratch.row_masks.read().unwrap();
    let mut row = 0;
    for (&(first, of_lane), keys) in lanes.iter().zip(&keys) {
        for of_row in 0..of_lane as usize {
            let label = format!("row {of_row} of {of_lane} after {first}");
            let complete = complete(first, of_row);
            let query = &queries[row * HEADS * WIDTH..][..HEADS * WIDTH];
            let want = block_scores(query, &keys[..complete * WIDTH], WIDTH);
            let mut selected = select_blocks(&want, TOP as usize);
            if complete > TOP as usize {
                let scores = &scores[row * words * 32..][..complete];
                assert_close(&label, scores, &want, 1e-5, 1e-5);
                let by_kernel = select_blocks(scores, TOP as usize);
                assert!(!exact || by_kernel == selected, "{label}: other ties");
                selected = by_kernel;
            }
            // An open block without tokens has no slot to name it.
            if (first as usize + of_row + 1).is_multiple_of(4) {
                assert_eq!(selected.pop(), Some(complete as u32));
            }
            let want = mask(&selected, complete, words);
            assert!(masks[row * words..][..words] == want, "{label}: mask");
            let path = (0..=of_row).filter(|&r| selected.contains(&((first + r as u32) / 4)));
            let want = path.fold(0, |mask, r| mask | 1 << r);
            assert_eq!(row_masks[row], want, "{label}: row mask");
            row += 1;
        }
    }
}

#[test]
fn decode_rows_select_from_their_index_and_the_blocks_they_end() {
    let device = Device::new().unwrap();
    let keys: [(Keys, bool); 2] = [(sampled, false), (repeated, true)];
    for (keys, exact) in keys {
        let check = |lanes: &[(u32, u32)]| check_decode(&device, &SHORT, lanes, keys, exact);
        // The second row is the first with more than 512 blocks.
        check(&[(2050, 1)]);
        check(&[(2050, 16)]);
        check(&[(11_003, 1)]);
        // Beside lanes that keep every block, one of them empty.
        check(&[(9001, 11), (100, 3), (2041, 16), (0, 5), (11_002, 2)]);
    }
}

/// Past 131,072 tokens many groups share the selection of a row.
#[test]
fn decode_rows_select_from_long_histories() {
    let device = Device::new().unwrap();
    let keys: [(Keys, bool); 3] = [(sampled, false), (repeated, true), (mostly_zero, true)];
    for (keys, exact) in keys {
        let check = |lanes: &[(u32, u32)]| check_decode(&device, &LONG, lanes, keys, exact);
        check(&[(131_076, 1)]);
        check(&[(199_001, 16)]);
        // Beside lanes with few blocks, the middle one over two extents.
        check(&[(2041, 16), (180_002, 5), (9, 3)]);
    }
}

#[test]
fn rows_select_the_highest_scores() {
    let device = Device::new().unwrap();
    // Over the first rows with more than 512 blocks, then far past them.
    for (first, rows) in [(2036, 29), (11_001, 43)] {
        let blocks = (first + rows) as usize / 4;
        let queries = sample(rows as usize * HEADS, WIDTH, 2.0);
        let keys = sampled(blocks);
        check(&device, &SHORT, (first, rows), &queries, &keys, false);
    }
}

#[test]
fn rows_select_from_two_extents() {
    let device = Device::new().unwrap();
    let (first, rows) = (190_001, 29);
    let blocks = (first + rows) as usize / 4;
    let queries = whole(rows as usize * HEADS, usize::MAX);
    for keys in [repeated, mostly_zero] {
        check(&device, &LONG, (first, rows), &queries, &keys(blocks), true);
    }
}

#[test]
fn the_earlier_of_equal_scores_are_selected() {
    let device = Device::new().unwrap();
    let (first, rows) = (9000, 20);
    let blocks = (first + rows) as usize / 4;
    let queries = whole(rows as usize * HEADS, usize::MAX);
    for keys in [repeated, mostly_zero] {
        check(
            &device,
            &SHORT,
            (first, rows),
            &queries,
            &keys(blocks),
            true,
        );
    }
}

#[test]
fn rows_of_short_histories_take_every_block() {
    let device = Device::new().unwrap();
    for (first, rows) in [(0, 9), (1000, 40), (2040, 11)] {
        let blocks = (first + rows) as usize / 4;
        let queries = whole(rows as usize * HEADS, usize::MAX);
        let keys = whole(blocks, usize::MAX);
        check(&device, &SHORT, (first, rows), &queries, &keys, true);
    }
}

/// Lists the masks of made-up selections of each lane's rows.
fn check_lists(device: &Device, step: &KvStep) {
    let rows = step.block.rows();
    let scratch = SelectionScratch::new(device, TOKENS, rows, rows).unwrap();
    let words = scratch.mask_words() as usize;
    let (mut masks, mut want) = (Vec::new(), Vec::new());
    for (lane, of_lane) in step.lanes.iter().zip(step.block.lanes()) {
        let first = lane.committed;
        let selections: Vec<Vec<u32>> = (0..of_lane.rows as usize)
            .map(|row| {
                // Rows share most blocks, as neighbours do.
                let score = |b: usize| ((b * 7919 + row / 3 * (b % 5)) % 1009) as f32;
                let scores: Vec<f32> = (0..complete(first, row)).map(score).collect();
                select_blocks(&scores, TOP as usize)
            })
            .collect();
        for (row, blocks) in selections.iter().enumerate() {
            masks.extend(mask(blocks, complete(first, row), words));
        }
        for (tile, selections) in selections.chunks(8).enumerate() {
            let end = first as usize + tile * 8 + selections.len();
            want.push(block_list(selections, end as u32));
        }
    }
    scratch.masks.write(&masks).unwrap();
    let lists = BlockLists::new(device, TOP, want.len() as u32).unwrap();
    run(device, |g| {
        attention_block_lists(g, step, &scratch, &lists).unwrap()
    });

    let counts: Vec<u32> = lists.counts.read().unwrap();
    let lengths: Vec<u32> = want.iter().map(|l| l.len() as u32).collect();
    assert_eq!(counts, lengths);
    let entries: Vec<u32> = lists.entries.read().unwrap();
    for (tile, want) in want.iter().enumerate() {
        let got = &entries[tile * lists.stride() as usize..][..want.len()];
        assert!(got == want, "tile {tile}");
    }
}

#[test]
fn a_tiles_list_names_the_rows_of_its_blocks() {
    let device = Device::new().unwrap();
    // The last row leaves its block open, then ends it.
    for (first, rows) in [(9001, 42), (9001, 47), (3, 5)] {
        check_lists(&device, &prompt_step(&device, &SHORT, first, rows));
    }
    let mut states = lanes_after(&device, &SHORT, &[7001, 10_002, 0]);
    let block = Block::chains(&device, &[11, 3, 16]).unwrap();
    let step = states.step(&device, &[0, 1, 2], block).unwrap();
    check_lists(&device, &step);
}

#[test]
fn selections_past_the_scratch_are_refused() {
    let device = Device::new().unwrap();
    let step = prompt_step(&device, &SHORT, 9000, 8);
    let mut graph = CommandGraph::new();
    for (tokens, rows, layer) in [(8000, 8, LAYER), (TOKENS, 7, LAYER), (TOKENS, 8, 10)] {
        let scratch = SelectionScratch::new(&device, tokens, rows, 8).unwrap();
        assert!(indexer_select(&mut graph, layer, TOP, &step, &scratch).is_err());
    }
    let scratch = SelectionScratch::new(&device, TOKENS, 8, 8).unwrap();
    assert!(indexer_select_rows(&mut graph, LAYER, TOP, &step, &scratch).is_err());
    let mut states = lanes_after(&device, &SHORT, &[9000]);
    let block = Block::chains(&device, &[9]).unwrap();
    let decode = states.step(&device, &[0], block).unwrap();
    // Decode rows are scored all at once.
    for (rows, score_rows, layer) in [(8, 8, LAYER), (9, 8, LAYER), (9, 9, 10)] {
        let scratch = SelectionScratch::new(&device, TOKENS, rows, score_rows).unwrap();
        assert!(indexer_select_rows(&mut graph, layer, TOP, &decode, &scratch).is_err());
        assert!(indexer_select(&mut graph, layer, TOP, &decode, &scratch).is_err());
    }
    let step = prompt_step(&device, &SHORT, 9000, 9);
    let lists = BlockLists::new(&device, TOP, 1).unwrap();
    assert!(attention_block_lists(&mut graph, &step, &scratch, &lists).is_err());
    assert!(graph.is_empty());
}
