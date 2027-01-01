//! The tower's pass over a picture.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/MuseGlimmerVision.cpp (Apache-2.0; see NOTICE). Changes:
//! pictures alone, no video; the graph ends a command buffer by the work it
//! holds, for which the heads that attend a large picture run in turn; the
//! scratch is the picture's and not the tower's.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use super::Dimensions;
use super::dimensions::PATCH_COLUMNS;
use super::weights::{BlockWeights, TowerWeights};
use crate::Result;
use crate::ops::{
    Epilogue, HeadRows, RowsAt, StreamRows, dense_rows, layer_norm, layer_norm_stream,
    merge_patches, patch_positions, patch_rows, turn_heads,
};
use crate::vision::tower::{MLP_ROWS, Tower, Work, bf16_rows, f32_rows};
use crate::vision::weights::LayerNormWeights;
use crate::vision::{PatchGrid, Window};

/// The tower and its weights.
pub struct Glimmer {
    dims: Dimensions,
    weights: TowerWeights,
}

impl Glimmer {
    pub fn load(device: &Device, file: &GgufFile) -> Result<Self> {
        let dims = Dimensions::from_metadata(&file.header().metadata)?;
        let weights = TowerWeights::load(device, file, &dims)?;
        Ok(Self { dims, weights })
    }
}

impl Tower for Glimmer {
    fn output(&self) -> u32 {
        self.dims.output
    }

    fn pixel_bytes(&self, grid: PatchGrid) -> usize {
        grid.pixel_bytes(self.dims.patch)
    }

    fn pass(
        &self,
        device: &Device,
        pixels: &Buffer,
        grid: PatchGrid,
        rows: &Buffer,
    ) -> Result<CommandGraph> {
        let mut pass = Pass {
            dims: &self.dims,
            grid,
            scratch: Scratch::new(device, &self.dims, grid)?,
            work: Work::new(device),
        };
        pass.start(&self.weights, pixels)?;
        for (block, weights) in (0..).zip(&self.weights.blocks) {
            pass.attention(weights, self.dims.attends_whole_image(block))?;
            pass.mlp(weights)?;
        }
        pass.finish(&self.weights, rows)?;
        Ok(pass.work.graph)
    }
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
        let merged = dense_rows(grid.squares());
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
                head: dims.head,
                head_strides: [dims.head; 4],
                queries: at(query_key, 2 * dims.hidden, 0),
                keys: at(query_key, 2 * dims.hidden, dims.hidden),
                values: at(values, dims.hidden, 0),
                output: at(read, dims.hidden, 0),
            };
            work.attend(at, rows, dims.heads)?;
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
        work.mlp(
            [&weights.up, &weights.down],
            [&scratch.normalized, &scratch.intermediate, &scratch.hidden],
            self.grid.patches(),
            Epilogue::Gelu,
        )
    }

    /// From the stream that the last block left to the text model's `output`.
    fn finish(&mut self, weights: &TowerWeights, output: &Buffer) -> Result<()> {
        self.normalize(&weights.output_norm);
        let (scratch, work) = (&self.scratch, &mut self.work);
        let (one, other) = (&scratch.intermediate, &scratch.values);
        merge_patches(&mut work.graph, self.grid, &scratch.normalized, one);
        let [up, middle, down] = &weights.projector;
        let rows = self.grid.squares();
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
