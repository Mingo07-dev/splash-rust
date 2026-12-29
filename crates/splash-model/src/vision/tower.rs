//! The tower's pass over a picture: from its pixels to the rows that stand for
//! it in the text model's prompt.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/MuseGlimmerVision.cpp (Apache-2.0; see NOTICE). Changes:
//! pictures alone, no video; the graph ends a command buffer by the work it
//! holds, for which the heads that attend a large picture run in turn; the
//! scratch is the picture's and not the tower's.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, CommandReport, Device, Storage, SubmitOptions};

use super::dimensions::PATCH_COLUMNS;
use super::weights::{BlockWeights, DenseWeights, LayerNormWeights, TowerWeights};
use super::{Dimensions, PatchGrid, Window};
use crate::ops::{
    DenseOps, Epilogue, HeadRows, RowsAt, StreamRows, attend_heads, dense_rows, layer_norm,
    layer_norm_stream, merge_patches, patch_positions, patch_rows, turn_heads,
};
use crate::{ModelError, Result};

/// Rows of an MLP at a time, by which its scratch stays small.
const MLP_ROWS: u32 = 4096;
/// Products of a command buffer at most: a long one keeps the display waiting.
const BUFFER_PRODUCTS: u64 = 100_000_000_000;

/// The tower and its weights.
pub struct VisionTower {
    dims: Dimensions,
    weights: TowerWeights,
}

impl VisionTower {
    /// The tower of a projector's GGUF; an error says what in it is not the
    /// tower's.
    pub fn load(device: &Device, file: &GgufFile) -> Result<Self> {
        let dims = Dimensions::from_metadata(&file.header().metadata)?;
        let weights = TowerWeights::load(device, file, &dims)?;
        Ok(Self { dims, weights })
    }

    /// The bf16 rows of a picture, one of `Dimensions::output` columns for each
    /// of the grid's tokens, before the text model's norm of its embeddings.
    /// `pixels` are the red, green and blue of the picture's rows from the top.
    pub fn encode(&self, device: &Device, pixels: &[u8], grid: PatchGrid) -> Result<Buffer> {
        Ok(self.encode_reported(device, pixels, grid)?.0)
    }

    /// [`Self::encode`], given up when it is `cancelled`: `None` then.
    pub fn encode_unless(
        &self,
        device: &Device,
        pixels: &[u8],
        grid: PatchGrid,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Buffer>> {
        let (graph, rows) = self.pass(device, pixels, grid)?;
        let running = device.start_unless(graph, SubmitOptions::default(), cancelled)?;
        let Some(running) = running else {
            return Ok(None);
        };
        running.wait()?;
        Ok(Some(rows))
    }

    /// [`Self::encode`], and what it took of the GPU.
    pub fn encode_reported(
        &self,
        device: &Device,
        pixels: &[u8],
        grid: PatchGrid,
    ) -> Result<(Buffer, CommandReport)> {
        let (graph, rows) = self.pass(device, pixels, grid)?;
        let report = device.run(&graph)?;
        Ok((rows, report))
    }

    /// The graph that encodes a picture, and where it leaves the rows.
    fn pass(
        &self,
        device: &Device,
        pixels: &[u8],
        grid: PatchGrid,
    ) -> Result<(CommandGraph, Buffer)> {
        if pixels.len() != grid.pixel_bytes() {
            return Err(ModelError::Unsupported(format!(
                "{} bytes for a picture of {} x {} patches, which takes {}",
                pixels.len(),
                grid.height(),
                grid.width(),
                grid.pixel_bytes()
            )));
        }
        let pixels = device.buffer_with(pixels)?;
        let rows = bf16_rows(device, grid.tokens(), self.dims.output)?;
        let mut pass = Pass {
            dims: &self.dims,
            grid,
            scratch: Scratch::new(device, &self.dims, grid)?,
            work: Work {
                dense: DenseOps::new(device),
                graph: CommandGraph::new(),
                products: 0,
            },
        };
        pass.start(&self.weights, &pixels)?;
        for (block, weights) in (0..).zip(&self.weights.blocks) {
            pass.attention(weights, self.dims.attends_whole_image(block))?;
            pass.mlp(weights)?;
        }
        pass.finish(&self.weights, &rows)?;
        Ok((pass.work.graph, rows))
    }
}

/// Zeros at first: the rows that a kernel reads after the last one must be
/// finite.
fn bf16_rows(device: &Device, rows: u32, columns: u32) -> Result<Buffer> {
    let bytes = rows as usize * columns as usize * size_of::<u16>();
    Ok(device.buffer(bytes, Storage::Shared)?)
}

fn f32_rows(device: &Device, rows: u32, columns: u32) -> Result<Buffer> {
    let bytes = rows as usize * columns as usize * size_of::<f32>();
    Ok(device.buffer(bytes, Storage::Shared)?)
}

/// The rows of a picture between the tower's operations.
struct Scratch {
    /// The patches' pixels, and then what the heads of a block read.
    patches: Buffer,
    /// The cosines and sines that turn a patch's heads, fp32.
    rotations: [Buffer; 2],
    /// The residual stream, fp32.
    hidden: Buffer,
    normalized: Buffer,
    /// A patch's queries and then its keys.
    query_key: Buffer,
    /// A block's values, and then the projector's first rows.
    values: Buffer,
    /// An MLP's rows, and then the merged squares and the projector's second
    /// rows.
    intermediate: Buffer,
}

impl Scratch {
    fn new(device: &Device, dims: &Dimensions, grid: PatchGrid) -> Result<Self> {
        // Room for the rows a projection reads and for those an attention does.
        let rows = dense_rows(grid.patches());
        let merged = dense_rows(grid.tokens());
        let turns = || f32_rows(device, grid.patches(), dims.head);
        // For either of two uses.
        let either = |uses: [[u32; 2]; 2]| {
            let [one, other] = uses.map(|[rows, columns]| rows * columns);
            bf16_rows(device, 1, one.max(other))
        };
        Ok(Self {
            patches: bf16_rows(device, rows, PATCH_COLUMNS.max(dims.hidden))?,
            rotations: [turns()?, turns()?],
            hidden: f32_rows(device, rows, dims.hidden)?,
            normalized: bf16_rows(device, rows, dims.hidden)?,
            query_key: bf16_rows(device, rows, 2 * dims.hidden)?,
            values: either([[rows, dims.hidden], [merged, dims.projector]])?,
            intermediate: either([
                [rows.min(MLP_ROWS), dims.mlp],
                [merged, dims.merged().max(dims.projector)],
            ])?,
        })
    }
}

/// The graph of a pass, which ends a command buffer where it holds enough.
struct Work {
    dense: DenseOps,
    graph: CommandGraph,
    /// Those of the command buffer so far.
    products: u64,
}

impl Work {
    /// Makes room for an operation of `products`.
    fn spend(&mut self, products: u64) {
        if self.products + products > BUFFER_PRODUCTS {
            self.graph.cut();
            self.products = 0;
        }
        self.products += products;
    }

    fn project(
        &mut self,
        weights: &DenseWeights,
        [input, output]: [&Buffer; 2],
        rows: u32,
        epilogue: Epilogue,
    ) -> Result<()> {
        self.spend(u64::from(rows) * u64::from(weights.rows) * u64::from(weights.columns));
        let graph = &mut self.graph;
        self.dense
            .project(graph, weights, input, output, rows, epilogue)
    }

    /// Lets `rows` rows read each other, as many heads at a time as a
    /// command buffer has room for.
    fn attend(&mut self, dims: &Dimensions, at: HeadRows<'_>, rows: u32) -> Result<()> {
        // Of its queries by the keys, and of its probabilities by the values.
        let of_head = 2 * u64::from(rows).pow(2) * u64::from(dims.head);
        let together = (BUFFER_PRODUCTS / of_head).clamp(1, u64::from(dims.heads)) as u32;
        for first in (0..dims.heads).step_by(together as usize) {
            let heads = first..dims.heads.min(first + together);
            self.spend(of_head * heads.len() as u64);
            attend_heads(&mut self.graph, at, rows, heads)?;
        }
        Ok(())
    }
}

/// The pass over one picture as it is put together.
struct Pass<'a> {
    dims: &'a Dimensions,
    grid: PatchGrid,
    scratch: Scratch,
    work: Work,
}

impl Pass<'_> {
    /// From the pixels to the stream that the first block takes.
    fn start(&mut self, weights: &TowerWeights, pixels: &Buffer) -> Result<()> {
        let (scratch, work) = (&self.scratch, &mut self.work);
        let (patches, hidden) = (&scratch.patches, &scratch.hidden);
        let rotations = scratch.rotations.each_ref();
        let (positions, rows) = (&weights.positions, self.grid.patches());
        patch_rows(&mut work.graph, self.grid, pixels, patches);
        patch_positions(&mut work.graph, self.grid, positions, hidden, rotations);
        work.project(&weights.patch, [patches, hidden], rows, Epilogue::Residual)?;
        let stream = StreamRows {
            buffer: hidden,
            width: self.dims.hidden,
            rows,
        };
        let epsilon = self.dims.norm_epsilon;
        layer_norm_stream(&mut work.graph, stream, &weights.input_norm, epsilon);
        Ok(())
    }

    /// Adds to each patch what it reads of its window, or of the `whole`
    /// picture.
    fn attention(&mut self, weights: &BlockWeights, whole: bool) -> Result<()> {
        self.normalize(&weights.attention_norm);
        let (dims, rows) = (self.dims, self.grid.patches());
        let (scratch, work) = (&self.scratch, &mut self.work);
        let (query_key, values, read) = (&scratch.query_key, &scratch.values, &scratch.patches);
        let from = &scratch.normalized;
        work.project(&weights.query_key, [from, query_key], rows, Epilogue::None)?;
        work.project(&weights.value, [from, values], rows, Epilogue::None)?;
        turn_heads(
            &mut work.graph,
            rows,
            query_key,
            scratch.rotations.each_ref(),
        );
        let windows = if whole {
            vec![Window { first: 0, rows }]
        } else {
            self.grid.windows().collect()
        };
        for Window { first, rows } in windows {
            let at = |buffer, stride, column| RowsAt {
                buffer,
                row: first,
                stride,
                column,
            };
            let at = HeadRows {
                queries: at(query_key, 2 * dims.hidden, 0),
                keys: at(query_key, 2 * dims.hidden, dims.hidden),
                values: at(values, dims.hidden, 0),
                output: at(read, dims.hidden, 0),
            };
            work.attend(dims, at, rows)?;
        }
        work.project(
            &weights.output,
            [read, &scratch.hidden],
            rows,
            Epilogue::Residual,
        )
    }

    fn mlp(&mut self, weights: &BlockWeights) -> Result<()> {
        self.normalize(&weights.mlp_norm);
        let (scratch, work) = (&self.scratch, &mut self.work);
        let hidden = self.dims.hidden as usize;
        let from = |buffer: &Buffer, row: u32, value: usize| {
            let at = row as usize * hidden * value;
            buffer.view(at, buffer.len() - at)
        };
        let patches = self.grid.patches();
        for first in (0..patches).step_by(MLP_ROWS as usize) {
            let rows = MLP_ROWS.min(patches - first);
            let normalized = &from(&scratch.normalized, first, size_of::<u16>())?;
            let hidden = &from(&scratch.hidden, first, size_of::<f32>())?;
            let active = &scratch.intermediate;
            work.project(&weights.up, [normalized, active], rows, Epilogue::Gelu)?;
            work.project(&weights.down, [active, hidden], rows, Epilogue::Residual)?;
        }
        Ok(())
    }

    /// From the stream that the last block left to the text model's `output`.
    fn finish(&mut self, weights: &TowerWeights, output: &Buffer) -> Result<()> {
        self.normalize(&weights.output_norm);
        let (scratch, work) = (&self.scratch, &mut self.work);
        let (one, other) = (&scratch.intermediate, &scratch.values);
        merge_patches(&mut work.graph, self.grid, &scratch.normalized, one);
        let [up, middle, down] = &weights.projector;
        let rows = self.grid.tokens();
        work.project(up, [one, other], rows, Epilogue::Gelu)?;
        work.project(middle, [other, one], rows, Epilogue::Gelu)?;
        work.project(down, [one, output], rows, Epilogue::None)
    }

    /// Leaves the stream's rows in `normalized`.
    fn normalize(&mut self, norm: &LayerNormWeights) {
        let epsilon = self.dims.norm_epsilon;
        let stream = StreamRows {
            buffer: &self.scratch.hidden,
            width: self.dims.hidden,
            rows: self.grid.patches(),
        };
        let normalized = &self.scratch.normalized;
        layer_norm(&mut self.work.graph, stream, norm, epsilon, normalized);
    }
}
