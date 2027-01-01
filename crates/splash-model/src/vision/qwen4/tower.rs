//! The tower's pass over a picture.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! runtime/ops/Vision.cpp (Apache-2.0; see NOTICE). Changes: the graph ends a
//! command buffer by the work it holds, for which the heads that attend a large
//! picture run in turn; the scratch is the picture's and not the tower's.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};

use super::Dimensions;
use super::dimensions::MLP_COLUMNS;
use super::weights::{BlockWeights, TowerWeights};
use crate::Result;
use crate::ops::{
    Epilogue, HeadRows, QUERY_COLUMNS, RowsAt, StreamRows, dense_rows, layer_norm, plane_rows,
    split_heads, square_patch_positions, square_patch_rows,
};
use crate::vision::PatchGrid;
use crate::vision::tower::{MLP_ROWS, Tower, Work, bf16_rows, f32_rows};
use crate::vision::weights::LayerNormWeights;

/// The tower and its weights.
pub struct Qwen4 {
    dims: Dimensions,
    weights: TowerWeights,
}

impl Qwen4 {
    pub fn load(device: &Device, file: &GgufFile) -> Result<Self> {
        let dims = Dimensions::from_metadata(&file.header().metadata)?;
        let weights = TowerWeights::load(device, file, &dims)?;
        Ok(Self { dims, weights })
    }
}

impl Tower for Qwen4 {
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
        for weights in &self.weights.blocks {
            pass.attention(weights)?;
            pass.mlp(weights)?;
        }
        pass.finish(&self.weights, rows)?;
        Ok(pass.work.graph)
    }
}

/// The rows of a picture between the tower's operations.
struct Scratch {
    patches: Buffer,
    /// The cosines and sines that turn a patch's heads, fp32.
    rotations: [Buffer; 2],
    /// The residual stream, fp32.
    hidden: Buffer,
    normalized: Buffer,
    /// A block's queries, keys and values, and then the merger's rows.
    query_key_value: Buffer,
    /// The same, each head's in a plane of its own.
    planes: [Buffer; 3],
    /// What the heads of a block read.
    read: Buffer,
    /// An MLP's rows.
    intermediate: Buffer,
}

impl Scratch {
    fn new(device: &Device, dims: &Dimensions, grid: PatchGrid) -> Result<Self> {
        // Room for the rows a projection reads after the last one, of patches
        // and of merged squares.
        let rows = dense_rows(grid.patches());
        let merged = dense_rows(grid.squares()) * dims.merged();
        let turns = || f32_rows(device, grid.patches(), dims.head);
        let plane = |columns: u32| {
            let rows = plane_rows(grid.patches());
            bf16_rows(device, dims.heads * rows, columns)
        };
        Ok(Self {
            patches: bf16_rows(device, rows, dims.patch_values())?,
            rotations: [turns()?, turns()?],
            hidden: f32_rows(device, rows, dims.hidden)?,
            normalized: bf16_rows(device, 1, merged.max(rows * dims.hidden))?,
            query_key_value: bf16_rows(device, 1, merged.max(rows * 3 * dims.hidden))?,
            planes: [
                plane(QUERY_COLUMNS)?,
                plane(QUERY_COLUMNS)?,
                plane(dims.head)?,
            ],
            read: bf16_rows(device, rows, dims.hidden)?,
            intermediate: bf16_rows(device, rows.min(MLP_ROWS), MLP_COLUMNS)?,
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
        square_patch_rows(&mut work.graph, self.grid, pixels, patches);
        square_patch_positions(&mut work.graph, self.grid, positions, hidden, rotations);
        work.project(&weights.patch, [patches, hidden], rows, Epilogue::Residual)
    }

    /// Adds to each patch what it reads of the whole picture.
    fn attention(&mut self, weights: &BlockWeights) -> Result<()> {
        self.normalize(&weights.attention_norm);
        let (dims, rows) = (self.dims, self.grid.patches());
        let (scratch, work) = (&self.scratch, &mut self.work);
        let all = &scratch.query_key_value;
        work.project(
            &weights.query_key_value,
            [&scratch.normalized, all],
            rows,
            Epilogue::None,
        )?;
        let planes = scratch.planes.each_ref();
        let rotations = scratch.rotations.each_ref();
        split_heads(&mut work.graph, rows, all, rotations, planes);
        let at = |buffer, stride| RowsAt {
            buffer,
            row: 0,
            stride,
            column: 0,
        };
        let plane = |columns| plane_rows(rows) * columns;
        let [queries, keys, values] = planes;
        let heads = HeadRows {
            head: dims.head,
            head_strides: [
                plane(QUERY_COLUMNS),
                plane(QUERY_COLUMNS),
                plane(dims.head),
                dims.head,
            ],
            queries: at(queries, QUERY_COLUMNS),
            keys: at(keys, QUERY_COLUMNS),
            values: at(values, dims.head),
            output: at(&scratch.read, dims.hidden),
        };
        work.attend(heads, rows, dims.heads)?;
        work.project(
            &weights.output,
            [&scratch.read, &scratch.hidden],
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
            Epilogue::GeluTanh,
        )
    }

    /// From the stream that the last block left to the text model's `output`:
    /// the four patches of a square are one row as they lie.
    fn finish(&mut self, weights: &TowerWeights, output: &Buffer) -> Result<()> {
        self.normalize(&weights.output_norm);
        let (scratch, work) = (&self.scratch, &mut self.work);
        let [up, down] = &weights.projector;
        let (rows, active) = (self.grid.squares(), &scratch.query_key_value);
        work.project(up, [&scratch.normalized, active], rows, Epilogue::Gelu)?;
        work.project(down, [active, output], rows, Epilogue::None)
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
