//! The n-gram embedding's table rows and what its convolution carries.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/Qwen4Steps.cpp (`qwen4PleRows`) and
//! runtime/model/Qwen4Exp.cpp (Apache-2.0; see NOTICE). Changes: the rows a
//! step needs are copied from the mapped file, never the table; histories of
//! two cells a lane.

use splash_gguf::header::Metadata;
use splash_gguf::{GgufFile, prefetch};
use splash_metal::{Buffer, CommandGraph, Device, Storage};

use super::Dimensions;
use crate::metadata::mismatch;
use crate::ops::{Block, MAX_BLOCK_ROWS, MAX_LANES, StoredRows, Tree, ngram_commit, path_rows};
use crate::planes::unloadable;
use crate::quant::QuantFormat;
use crate::{ModelError, Result};

/// Which rows of the table a token takes: one a head, by the hashes of the
/// n-grams it ends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleHash {
    /// By how far back a token is.
    multipliers: Vec<u64>,
    /// The rows of each head in the table; the heads of the shortest n-gram
    /// first.
    offsets: Vec<u64>,
    sizes: Vec<u64>,
    /// Stands for every token before a text's start.
    end: u32,
}

impl PleHash {
    /// The hash of a GGUF whose table has `table_rows` rows.
    pub fn from_metadata(metadata: &Metadata, dims: &Dimensions, table_rows: u64) -> Result<Self> {
        let list = |name: &str, count: u32| -> Result<Vec<u64>> {
            let key = format!("qwen4exp.ple.{name}");
            let found = metadata.get(&key).and_then(|v| v.as_array());
            let values: Option<Vec<u64>> = found
                .filter(|v| v.len() >= count as usize)
                .and_then(|v| v[..count as usize].iter().map(|v| v.as_u64()).collect());
            values.ok_or_else(|| {
                let length = found.map(<[_]>::len);
                mismatch(&key, format!("{count} integers"), length)
            })
        };
        let heads = (dims.ple_ngram - 1) * dims.ple_heads_per_ngram;
        let end_key = "qwen4exp.ple.eos_token_id";
        let end = metadata.get_u64(end_key)?;
        let end = end
            .filter(|&t| t < dims.vocabulary.into())
            .ok_or_else(|| mismatch(end_key, "a token", end))?;
        let hash = Self {
            multipliers: list("layer_multipliers", dims.ple_ngram)?,
            offsets: list("head_offsets", heads)?,
            sizes: list("head_vocab_sizes", heads)?,
            end: end as u32,
        };
        hash.check(dims, table_rows)?;
        Ok(hash)
    }

    /// Products stay below 2^63 and rows inside the table.
    fn check(&self, dims: &Dimensions, table_rows: u64) -> Result<()> {
        let most = i64::MAX as u64 / u64::from(dims.vocabulary);
        if let Some(multiplier) = self.multipliers.iter().find(|&&m| m > most) {
            let key = "qwen4exp.ple.layer_multipliers";
            return Err(mismatch(key, format!("at most {most}"), multiplier));
        }
        for (&offset, &size) in self.offsets.iter().zip(&self.sizes) {
            let end = offset.checked_add(size);
            if size == 0 || end.is_none_or(|end| end > table_rows) {
                let key = "qwen4exp.ple.head_vocab_sizes";
                let rows = format!("rows of a table of {table_rows}");
                return Err(mismatch(key, rows, (offset, size)));
            }
        }
        Ok(())
    }

    /// Tokens before a row that its hashes read.
    fn context(&self) -> usize {
        self.multipliers.len() - 1
    }

    /// The table rows of each of `tokens`, a head after another; `before` are
    /// the last tokens ahead of them, all there are when fewer than the
    /// hashes read.
    pub fn rows(&self, before: &[u32], tokens: &[u32]) -> Vec<u64> {
        let heads_per_ngram = self.sizes.len() / self.context();
        let text = [before, tokens].concat();
        let mut rows = Vec::with_capacity(tokens.len() * self.sizes.len());
        for at in before.len()..text.len() {
            let mut mixed = u64::from(text[at]).wrapping_mul(self.multipliers[0]);
            let mut cut = false;
            for (back, multiplier) in self.multipliers.iter().enumerate().skip(1) {
                let previous = at.checked_sub(back).map(|i| text[i]);
                cut |= previous.is_none_or(|t| t == self.end);
                let token = if cut { self.end } else { text[at - back] };
                mixed ^= u64::from(token).wrapping_mul(*multiplier);
                let first = (back - 1) * heads_per_ngram;
                let heads = first..first + heads_per_ngram;
                rows.extend(heads.map(|h| mixed % self.sizes[h] + self.offsets[h]));
            }
        }
        rows
    }

    /// The same of tokens each of which follows its path in `tree` alone.
    fn tree_rows(&self, before: &[u32], tokens: &[u32], tree: &Tree) -> Vec<u64> {
        let of_row = |(&token, &path): (&u32, &u32)| {
            let mut text = [before, &on_path(tokens, path)].concat();
            text.pop();
            self.rows(&text, &[token])
        };
        tokens.iter().zip(tree.paths()).flat_map(of_row).collect()
    }
}

/// The tokens of a path's rows.
fn on_path(tokens: &[u32], path: u32) -> Vec<u32> {
    path_rows(path).map(|row| tokens[row as usize]).collect()
}

/// The embedding's table, left in the mapped file.
#[derive(Clone, Debug)]
pub struct PleTable<'a> {
    pub hash: PleHash,
    format: &'static QuantFormat,
    bytes: &'a [u8],
    row_bytes: usize,
}

impl<'a> PleTable<'a> {
    pub fn open(file: &'a GgufFile, dims: &Dimensions) -> Result<Self> {
        let name = "per_layer_token_embd.weight";
        let tensor = file
            .tensor(name)
            .ok_or_else(|| ModelError::MissingTensor(name.into()))?;
        let format =
            QuantFormat::of(tensor.dtype).ok_or_else(|| unloadable(&tensor, "table rows"))?;
        let width = u64::from(dims.ple_head);
        let rows = match tensor.dims {
            [columns, rows, rest @ ..] if *columns == width && rest.iter().all(|&d| d == 1) => {
                *rows
            }
            found => {
                return Err(ModelError::Unsupported(format!("{name} of {found:?}")));
            }
        };
        Ok(Self {
            hash: PleHash::from_metadata(&file.header().metadata, dims, rows)?,
            format,
            row_bytes: tensor.bytes.len() / rows as usize,
            bytes: tensor.bytes,
        })
    }

    /// The table's `rows` one after another, as stored. They lie far apart in
    /// a table mostly still on the disk, so they are all asked for first.
    fn gather(&self, rows: &[u64]) -> Vec<u8> {
        let row = |&row: &u64| &self.bytes[row as usize * self.row_bytes..][..self.row_bytes];
        rows.iter().map(row).for_each(prefetch);
        rows.iter().flat_map(row).copied().collect()
    }
}

/// One lane's part of a step.
#[derive(Clone, Debug)]
pub struct PleLaneStep {
    pub lane: usize,
    /// The convolution inputs of the last rows, the oldest first: before the
    /// step, and where accepting its rows writes them.
    pub history: Buffer,
    pub next_history: Buffer,
    tokens: Vec<u32>,
}

/// The n-gram embedding's part of a step of some lanes.
#[derive(Clone, Debug)]
pub struct PleStep {
    pub block: Block,
    pub lanes: Vec<PleLaneStep>,
    /// The table rows of every row's heads, as stored, and their places.
    pub table_rows: StoredRows,
    pub slots: Buffer,
    /// The rows' normalized gated values, which accepting reads.
    pub convolution_input: Buffer,
}

#[derive(Debug)]
struct Lane {
    history: [Buffer; 2],
    /// Which history the next step reads; accepting writes the other.
    turn: usize,
    /// The last tokens accepted, as many as the hashes read.
    before: Vec<u32>,
    /// Rows of the last step, until some are accepted.
    stepped: usize,
}

impl Lane {
    /// Goes on after the tokens `before`, with the first history. The other
    /// one is written before it is read.
    fn begin(&mut self, before: Vec<u32>) {
        self.turn = 0;
        self.before = before;
        self.stepped = 0;
    }
}

/// What a lane carries on after its tokens.
#[derive(Clone, Debug)]
pub struct PleCheckpoint {
    before: Vec<u32>,
    history: Vec<u8>,
}

/// The n-gram embedding's states of a number of lanes, empty at first.
#[derive(Debug)]
pub struct PleStates {
    dims: Dimensions,
    lanes: Vec<Lane>,
    convolution_input: Buffer,
}

impl PleStates {
    pub fn new(device: &Device, dims: &Dimensions, lanes: usize) -> Result<Self> {
        if !(1..=MAX_LANES).contains(&lanes) {
            return Err(ModelError::Unsupported(format!("{lanes} n-gram lanes")));
        }
        // Shared storage starts zeroed.
        let rows = |rows: usize| {
            let bytes = rows * dims.stream_width() as usize * 2;
            device.buffer(bytes, Storage::Shared)
        };
        let history = || rows(dims.ple_history_rows() as usize);
        let lane = |_| -> Result<Lane> {
            Ok(Lane {
                history: [history()?, history()?],
                turn: 0,
                before: Vec::new(),
                stepped: 0,
            })
        };
        Ok(Self {
            lanes: (0..lanes).map(lane).collect::<Result<_>>()?,
            convolution_input: rows(lanes * MAX_BLOCK_ROWS as usize)?,
            dims: dims.clone(),
        })
    }

    /// Empties the lanes. No step may be running.
    pub fn reset(&mut self) -> Result<()> {
        for lane in &mut self.lanes {
            lane.history[0].clear()?;
            lane.begin(Vec::new());
        }
        Ok(())
    }

    /// A copy of what the lane carries on, for [`Self::restore`]. No step may
    /// be running.
    pub fn checkpoint(&self, lane: usize) -> Result<PleCheckpoint> {
        let lane = &self.lanes[lane];
        Ok(PleCheckpoint {
            before: lane.before.clone(),
            history: lane.history[lane.turn].read()?,
        })
    }

    /// Goes back to a [`Self::checkpoint`]. No step may be running.
    pub fn restore(&mut self, lane: usize, checkpoint: &PleCheckpoint) -> Result<()> {
        let lane = &mut self.lanes[lane];
        lane.history[0].write(&checkpoint.history)?;
        lane.begin(checkpoint.before.clone());
        Ok(())
    }

    /// The next step of `lanes`, whose rows are the block's in turn and hold
    /// `tokens`. Until [`Self::accept`], another step of a lane replaces this
    /// one. All steps share the buffer of their convolution inputs.
    pub fn step(
        &mut self,
        device: &Device,
        table: &PleTable<'_>,
        lanes: &[usize],
        tokens: &[u32],
        block: Block,
    ) -> Result<PleStep> {
        let inputs = self.convolution_input.clone();
        let step = self.rows_after(device, table, lanes, tokens, block, inputs)?;
        for of_step in &step.lanes {
            self.lanes[of_step.lane].stepped = of_step.tokens.len();
        }
        Ok(step)
    }

    /// The next rows of a lane's prompt, those of a [`Block::prompt`], which
    /// hold `tokens`. Its layer writes the next history;
    /// [`Self::keep_prefill`] keeps it.
    pub fn prefill(
        &mut self,
        device: &Device,
        table: &PleTable<'_>,
        lane: usize,
        tokens: &[u32],
        block: Block,
    ) -> Result<PleStep> {
        let bytes = tokens.len() * self.dims.stream_width() as usize * 2;
        let inputs = device.buffer(bytes, Storage::Private)?;
        let step = self.rows_after(device, table, &[lane], tokens, block, inputs)?;
        self.lanes[lane].stepped = 0;
        Ok(step)
    }

    /// Goes on from the rows of the last [`Self::prefill`].
    pub fn keep_prefill(&mut self, step: &PleStep) {
        for of_step in &step.lanes {
            self.go_on(of_step.lane, &of_step.tokens);
        }
    }

    /// Rows of `lanes` after their tokens, whose convolution reads `inputs`.
    fn rows_after(
        &self,
        device: &Device,
        table: &PleTable<'_>,
        lanes: &[usize],
        tokens: &[u32],
        block: Block,
        inputs: Buffer,
    ) -> Result<PleStep> {
        let distinct = (1..lanes.len()).all(|i| !lanes[..i].contains(&lanes[i]));
        let known = lanes.iter().all(|&l| l < self.lanes.len());
        let matched = lanes.len() == block.lanes().len() && tokens.len() == block.rows() as usize;
        if !distinct || !known || !matched {
            return Err(ModelError::Unsupported(format!(
                "a step of lanes {lanes:?}"
            )));
        }
        let mut rows = Vec::new();
        let mut steps = Vec::with_capacity(lanes.len());
        for (at, (&index, of_lane)) in lanes.iter().zip(block.lanes()).enumerate() {
            let lane = &self.lanes[index];
            let tokens = &tokens[of_lane.first as usize..][..of_lane.rows as usize];
            match block.trees().get(at) {
                Some(tree) => rows.extend(table.hash.tree_rows(&lane.before, tokens, tree)),
                None => rows.extend(table.hash.rows(&lane.before, tokens)),
            }
            steps.push(PleLaneStep {
                lane: index,
                history: lane.history[lane.turn].clone(),
                next_history: lane.history[1 - lane.turn].clone(),
                tokens: tokens.to_vec(),
            });
        }
        let slots: Vec<u32> = (0..rows.len() as u32).collect();
        Ok(PleStep {
            block,
            table_rows: StoredRows {
                format: table.format,
                buffer: device.buffer_with(&table.gather(&rows))?,
                count: rows.len() as u32,
            },
            slots: device.buffer_with(&slots)?,
            convolution_input: inputs,
            lanes: steps,
        })
    }

    /// Keeps rows of each lane of the last step, a bit each: the path to one of
    /// them. The histories move when `graph` runs, which must be after
    /// the step's own graph and before the next step's.
    pub fn accept(
        &mut self,
        device: &Device,
        graph: &mut CommandGraph,
        step: &PleStep,
        paths: &[u32],
    ) -> Result<()> {
        let trees = step.block.trees();
        let held = |((of_step, &path), tree): ((&PleLaneStep, &u32), &Tree)| {
            let stepped = self.lanes.get(of_step.lane).map_or(0, |l| l.stepped);
            tree.holds(path) && stepped == of_step.tokens.len()
        };
        let counts = [paths.len(), trees.len()] == [step.lanes.len(); 2];
        if !counts || !step.lanes.iter().zip(paths).zip(trees).all(held) {
            return Err(ModelError::Unsupported(format!(
                "paths {paths:x?} of the step"
            )));
        }
        ngram_commit(graph, &self.dims, step, &device.buffer_with(paths)?);
        for (of_step, &path) in step.lanes.iter().zip(paths) {
            self.go_on(of_step.lane, &on_path(&of_step.tokens, path));
        }
        Ok(())
    }

    /// Turns a lane to its next history, after `tokens` more.
    fn go_on(&mut self, lane: usize, tokens: &[u32]) {
        let context = self.dims.ple_ngram as usize - 1;
        let lane = &mut self.lanes[lane];
        lane.before.extend(tokens);
        let old = lane.before.len().saturating_sub(context);
        lane.before.drain(..old);
        lane.turn = 1 - lane.turn;
        lane.stepped = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::dimensions::QWEN4_35B;

    const END: u32 = 9;

    /// Two heads an n-gram, each pair's second in a range of its own.
    fn hash() -> PleHash {
        PleHash {
            multipliers: vec![1, 16, 256],
            offsets: vec![0, 10_000, 20_000, 30_000],
            sizes: vec![10_000, 7, 10_000, 7],
            end: END,
        }
    }

    /// The rows of the n-grams `[token, one back, two back]`.
    fn rows_of([token, back, second]: [u64; 3]) -> Vec<u64> {
        let two = token ^ (back * 16);
        let three = two ^ (second * 256);
        vec![two, 10_000 + two % 7, 20_000 + three, 30_000 + three % 7]
    }

    #[test]
    fn a_row_hashes_the_tokens_it_ends() {
        let end = u64::from(END);
        let rows = hash().rows(&[], &[1, 2, 3]);
        let want = [[1, end, end], [2, 1, end], [3, 2, 1]].map(rows_of);
        assert_eq!(rows, want.concat());
        assert_eq!(hash().rows(&[1, 2], &[3]), rows_of([3, 2, 1]));
    }

    #[test]
    fn an_end_token_hides_what_is_before_it() {
        let end = u64::from(END);
        let rows = hash().rows(&[4, END], &[5, 6]);
        let want = [[5, end, end], [6, 5, end]].map(rows_of);
        assert_eq!(rows, want.concat());
        // The end token itself still reads those before it.
        assert_eq!(hash().rows(&[3, 4], &[END]), rows_of([end, 4, 3]));
    }

    #[test]
    fn a_trees_row_hashes_the_tokens_of_its_path() {
        // 3 and 4 after 2, 5 after 4.
        let tree = Tree::after(&[0, 0, 2]).unwrap();
        let rows = hash().tree_rows(&[6, 1], &[2, 3, 4, 5], &tree);
        let want = [[2, 1, 6], [3, 2, 1], [4, 2, 1], [5, 4, 2]].map(rows_of);
        assert_eq!(rows, want.concat());
    }

    #[test]
    fn rows_outside_the_table_are_refused() {
        assert!(hash().check(&QWEN4_35B, 30_007).is_ok());
        assert!(hash().check(&QWEN4_35B, 30_006).is_err());
        let mut large = hash();
        large.multipliers[2] = u64::MAX / 4;
        assert!(large.check(&QWEN4_35B, 30_007).is_err());
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    mod gpu {
        use super::*;

        const WIDTH: usize = 8192;

        fn table(bytes: &[u8]) -> PleTable<'_> {
            PleTable {
                hash: PleHash {
                    sizes: vec![1; 16],
                    offsets: vec![0; 16],
                    ..hash()
                },
                format: QuantFormat::of(splash_gguf::TensorType::IQ4_NL).unwrap(),
                bytes,
                row_bytes: 72,
            }
        }

        #[test]
        fn accepted_rows_move_the_history_and_the_context() {
            let device = Device::new().unwrap();
            let bytes = [0; 72];
            let table = table(&bytes);
            let mut states = PleStates::new(&device, &QWEN4_35B, 2).unwrap();
            // Row r's input is r + 1.
            let row = |r: usize| vec![r as u16 + 1; WIDTH];
            let inputs: Vec<u16> = (0..32).flat_map(row).collect();
            states.convolution_input.write(&inputs).unwrap();
            let mut advance = |lanes: &[usize], rows: &[u32], paths: &[u32]| {
                let tokens: Vec<u32> = (0..rows.iter().sum()).map(|t| t + 100).collect();
                let block = Block::chains(&device, rows).unwrap();
                let step = states.step(&device, &table, lanes, &tokens, block);
                let step = step.unwrap();
                let mut graph = CommandGraph::new();
                states
                    .accept(&device, &mut graph, &step, paths)
                    .map(|()| device.run(&graph).unwrap())?;
                let firsts = |l: &PleLaneStep| -> Vec<u16> {
                    let history: Vec<u16> = l.next_history.read().unwrap();
                    history.iter().step_by(WIDTH).copied().collect()
                };
                let histories: Vec<_> = step.lanes.iter().map(firsts).collect();
                let before = lanes.iter().map(|&l| states.lanes[l].before.clone());
                Ok::<_, ModelError>((histories, before.collect::<Vec<_>>()))
            };
            let (histories, before) = advance(&[1, 0], &[7, 1], &[0b1_1111, 1]).unwrap();
            assert_eq!(histories[0], [0, 0, 0, 0, 1, 2, 3, 4, 5]);
            assert_eq!(histories[1], [0, 0, 0, 0, 0, 0, 0, 0, 8]);
            assert_eq!(before, [vec![103, 104], vec![107]]);
            let (histories, before) = advance(&[1], &[6], &[0b11_1111]).unwrap();
            assert_eq!(histories[0], [3, 4, 5, 1, 2, 3, 4, 5, 6]);
            assert_eq!(before, [[104, 105]]);
            for path in [0, 0b10, 0b101, 0b111] {
                assert!(advance(&[0], &[2], &[path]).is_err(), "{path:#b}");
            }
        }

        #[test]
        fn a_prompt_is_kept_whole() {
            let device = Device::new().unwrap();
            let bytes = [0; 72];
            let table = table(&bytes);
            let mut states = PleStates::new(&device, &QWEN4_35B, 1).unwrap();
            let tokens: Vec<u32> = (100..140).collect();
            let block = Block::prompt(&device, 40).unwrap();
            let step = states.prefill(&device, &table, 0, &tokens, block).unwrap();
            let mut graph = CommandGraph::new();
            let refused = states.accept(&device, &mut graph, &step, &[1]);
            assert!(refused.is_err(), "a prompt has no path");
            states.keep_prefill(&step);
            assert_eq!(states.lanes[0].before, [138, 139]);
            assert_eq!(states.lanes[0].turn, 1);
        }

        #[test]
        fn a_reset_lane_has_nothing_before_it() {
            let device = Device::new().unwrap();
            let bytes = [0; 72];
            let table = table(&bytes);
            let mut states = PleStates::new(&device, &QWEN4_35B, 1).unwrap();
            for prompts in 1..3 {
                for _ in 0..prompts {
                    let block = Block::prompt(&device, 4).unwrap();
                    let step = states.prefill(&device, &table, 0, &[1, 2, 3, 4], block);
                    let step = step.unwrap();
                    step.lanes[0].history.write(&[1u16; WIDTH]).unwrap();
                    step.lanes[0].next_history.write(&[1u16; WIDTH]).unwrap();
                    states.keep_prefill(&step);
                }
                states.reset().unwrap();
                let lane = &states.lanes[0];
                assert!(lane.before.is_empty());
                let history: Vec<u16> = lane.history[lane.turn].read().unwrap();
                assert!(history.iter().all(|&value| value == 0), "{prompts} prompts");
            }
        }
    }
}
