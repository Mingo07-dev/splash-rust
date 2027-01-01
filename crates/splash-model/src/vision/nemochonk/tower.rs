//! The tower's pass over a picture.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use super::Dimensions;
use super::dimensions::PATCH_COLUMNS;
use super::weights::{BlockWeights, TowerWeights};
use crate::Result;
use crate::ops::{
    Epilogue, HeadRows, ProjectionInput, RowsAt, StreamRows, TURN_PAIRS, break_rows, clear_heads,
    dense_rows, gate_rows, norm_stream, norm_tokens, raster_merge, raster_patch_rows,
    raster_turn_heads,
};
use crate::vision::PatchGrid;
use crate::vision::tower::{MLP_ROWS, Tower, Work, bf16_rows, f32_rows};

/// The tower and its weights.
pub struct NemoChonk {
    dims: Dimensions,
    weights: TowerWeights,
}

impl NemoChonk {
    pub fn load(device: &Device, file: &GgufFile) -> Result<Self> {
        let dims = Dimensions::from_metadata(&file.header().metadata)?;
        let weights = TowerWeights::load(device, file, &dims)?;
        Ok(Self { dims, weights })
    }
}

impl Tower for NemoChonk {
    fn output(&self) -> u32 {
        self.dims.output
    }

    /// The pixels are fp32.
    fn pixel_bytes(&self, grid: PatchGrid) -> usize {
        grid.pixel_bytes(self.dims.patch) * size_of::<f32>()
    }

    fn breaks_rows(&self) -> bool {
        true
    }

    fn pass(
        &self,
        device: &Device,
        pixels: &Buffer,
        grid: PatchGrid,
        rows: &Buffer,
    ) -> Result<CommandGraph> {
        let mut pass = Pass {
            grid,
            dims: &self.dims,
            scratch: Scratch::new(device, &self.dims, grid)?,
            work: Work::new(device),
        };
        pass.start(&self.weights, pixels)?;
        for weights in &self.weights.blocks {
            pass.attention(weights)?;
            pass.mlp(weights)?;
        }
        pass.finish(&self.weights, rows)?;
        Ok(pass.work.graph)
    }
}

/// The cosine and sine that each pair of a head turns by at each of `places`
/// along a side: for a row of the picture by the first half of the pairs and
/// for a column by the others, whose frequencies lie between those of the rows.
pub fn turns(places: u32, theta: f32) -> Vec<[f32; 2]> {
    let half = TURN_PAIRS / 2;
    let turns = (0..places).flat_map(|place| {
        (0..TURN_PAIRS).map(move |pair| {
            let frequency = 2 * (pair % half) + pair / half;
            let exponent = frequency as f64 / TURN_PAIRS as f64;
            let angle = f64::from(place) * f64::from(theta).powf(-exponent);
            [angle.cos() as f32, angle.sin() as f32]
        })
    });
    turns.collect()
}

/// The rows of a picture between the tower's operations.
struct Scratch {
    patches: Buffer,
    /// [`turns`].
    turns: Buffer,
    /// The residual stream, fp32.
    hidden: Buffer,
    normalized: Buffer,
    /// A patch's queries and then its keys, fp32: rounded to bf16 they move some
    /// of the model's rows far. The merger's bf16 rows after the blocks.
    query_key: Buffer,
    values: Buffer,
    /// What the heads of a block read.
    read: Buffer,
    /// An MLP's rows: the gate with what it lets through, and their product.
    halves: Buffer,
    active: Buffer,
}

impl Scratch {
    fn new(device: &Device, dims: &Dimensions, grid: PatchGrid) -> Result<Self> {
        // Room for the rows a projection reads after the last one, of patches
        // and of merged squares.
        let rows = dense_rows(grid.patches());
        let merged = dense_rows(grid.squares()) * dims.merged();
        let places = grid.height().max(grid.width());
        let turns = turns(places, dims.rope_theta);
        let hidden = |columns: u32| bf16_rows(device, 1, merged.max(rows * columns));
        let mlp = |columns: u32| bf16_rows(device, rows.min(MLP_ROWS), columns);
        Ok(Self {
            patches: bf16_rows(device, rows, PATCH_COLUMNS)?,
            turns: device.buffer_with(turns.as_flattened())?,
            hidden: f32_rows(device, rows, dims.hidden)?,
            normalized: bf16_rows(device, rows, dims.hidden)?,
            query_key: f32_rows(device, 1, merged.max(rows * 2 * dims.hidden))?,
            values: hidden(dims.hidden)?,
            read: hidden(dims.hidden)?,
            halves: mlp(2 * dims.mlp)?,
            active: mlp(dims.mlp)?,
        })
    }

    fn stream(&self, dims: &Dimensions, grid: PatchGrid) -> StreamRows<'_> {
        StreamRows {
            buffer: &self.hidden,
            width: dims.hidden,
            rows: grid.patches(),
        }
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
        raster_patch_rows(&mut work.graph, self.grid, pixels, patches);
        // The stream is zeros until then.
        work.project(
            &weights.patch,
            [patches, hidden],
            self.grid.patches(),
            Epilogue::Residual,
        )?;
        let stream = scratch.stream(self.dims, self.grid);
        norm_tokens(&mut work.graph, stream, &weights.input_norm);
        Ok(())
    }

    /// Adds to each patch what it reads of the whole picture.
    fn attention(&mut self, weights: &BlockWeights) -> Result<()> {
        self.normalize(&weights.attention_norm);
        let (dims, rows) = (self.dims, self.grid.patches());
        let (scratch, work) = (&self.scratch, &mut self.work);
        let Scratch {
            normalized,
            query_key,
            values,
            read,
            ..
        } = scratch;
        clear_heads(&mut work.graph, rows, query_key);
        // fp32 is what a projection adds to.
        work.project(
            &weights.query_key,
            [normalized, query_key],
            rows,
            Epilogue::Residual,
        )?;
        work.project(&weights.value, [normalized, values], rows, Epilogue::None)?;
        raster_turn_heads(&mut work.graph, self.grid, query_key, &scratch.turns);
        let at = |buffer, stride, column| RowsAt {
            buffer,
            row: 0,
            stride,
            column,
        };
        let heads = HeadRows {
            head: dims.head,
            head_strides: [dims.head; 4],
            queries: at(query_key, 2 * dims.hidden, 0),
            keys: at(query_key, 2 * dims.hidden, dims.hidden),
            values: at(values, dims.hidden, 0),
            output: at(read, dims.hidden, 0),
        };
        work.attend(heads, rows, dims.heads)?;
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
        let (halves, active) = (&scratch.halves, &scratch.active);
        let ends = [&scratch.normalized, &scratch.hidden];
        let width = self.dims.hidden;
        work.in_parts(ends, width, self.grid.patches(), |work, ends, rows| {
            let [normalized, stream] = ends;
            work.project(&weights.gate_up, [normalized, halves], rows, Epilogue::None)?;
            gate_rows(&mut work.graph, rows, halves, active);
            work.project(&weights.down, [active, stream], rows, Epilogue::Residual)
        })
    }

    /// From the stream that the last block left to the text model's `output`.
    fn finish(&mut self, weights: &TowerWeights, output: &Buffer) -> Result<()> {
        self.normalize(&weights.merger_norm);
        let (scratch, work) = (&self.scratch, &mut self.work);
        let (one, other) = (&scratch.query_key, &scratch.values);
        raster_merge(&mut work.graph, self.grid, &scratch.normalized, one);
        let [merge, up, down] = &weights.projector;
        let rows = self.grid.squares();
        work.project(merge, [one, other], rows, Epilogue::None)?;
        work.project(up, [other, one], rows, Epilogue::Gelu)?;
        work.project(down, [one, other], rows, Epilogue::None)?;
        let line_break = &weights.line_break;
        break_rows(&mut work.graph, self.grid, other, line_break, output);
        Ok(())
    }

    /// Leaves the stream's rows in `normalized`.
    fn normalize(&mut self, weight: &Buffer) {
        let output = ProjectionInput {
            rows: &self.scratch.normalized,
            table: None,
        };
        let stream = self.scratch.stream(self.dims, self.grid);
        norm_stream(&mut self.work.graph, stream, weight, output);
    }
}
