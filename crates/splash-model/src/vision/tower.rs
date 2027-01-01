//! A tower's pass over a picture: from its pixels to the rows that stand for
//! it in the text model's prompt.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, CommandReport, Device, Storage, SubmitOptions};

use super::metadata::projector_type;
use super::weights::DenseWeights;
use super::{PatchGrid, glimmer, nemochonk, qwen4};
use crate::metadata::mismatch;
use crate::ops::{DenseOps, Epilogue, HeadRows, attend_heads};
use crate::{ModelError, Result};

/// Rows of an MLP at a time, by which its scratch stays small.
pub(super) const MLP_ROWS: u32 = 4096;
/// Products of a command buffer at most: a long one keeps the display waiting.
const BUFFER_PRODUCTS: u64 = 100_000_000_000;

/// The projector types with a tower here.
const KNOWN: &str = "muse-glimmer-1.5, qwen3vl_merger or pixtral";

/// The tower of a family, its weights with it.
pub(super) trait Tower: Send + Sync {
    /// Columns of the text model's rows.
    fn output(&self) -> u32;

    /// Bytes of a picture as [`Self::pass`] takes it.
    fn pixel_bytes(&self, grid: PatchGrid) -> usize;

    /// Whether a row of its own stands between the picture's.
    fn breaks_rows(&self) -> bool {
        false
    }

    /// The graph that encodes a picture and leaves its bf16 rows in `rows`.
    fn pass(
        &self,
        device: &Device,
        pixels: &Buffer,
        grid: PatchGrid,
        rows: &Buffer,
    ) -> Result<CommandGraph>;
}

/// What encodes pictures for a text model.
pub struct VisionTower(Box<dyn Tower>);

impl VisionTower {
    /// The tower of a projector's GGUF; an error says what in it is not a
    /// tower's.
    pub fn load(device: &Device, file: &GgufFile) -> Result<Self> {
        let (key, found) = projector_type(&file.header().metadata)?;
        Ok(Self(match found {
            Some(glimmer::PROJECTOR_TYPE) => Box::new(glimmer::Glimmer::load(device, file)?),
            Some(qwen4::PROJECTOR_TYPE) => Box::new(qwen4::Qwen4::load(device, file)?),
            Some(nemochonk::PROJECTOR_TYPE) => Box::new(nemochonk::NemoChonk::load(device, file)?),
            _ => return Err(mismatch(key, KNOWN, found)),
        }))
    }

    /// Columns of the rows it gives: the hidden width of its text model.
    pub fn output(&self) -> u32 {
        self.0.output()
    }

    /// A picture of `height` x `width` patches as it stands for the tower.
    pub fn grid(&self, height: u32, width: u32) -> Result<PatchGrid> {
        let grid = PatchGrid::new(height, width)?;
        Ok(if self.0.breaks_rows() {
            grid.with_breaks()
        } else {
            grid
        })
    }

    /// Bytes of a picture of `grid` as [`Self::encode`] takes it.
    pub fn pixel_bytes(&self, grid: PatchGrid) -> usize {
        self.0.pixel_bytes(grid)
    }

    /// The bf16 rows of a picture, one of [`Self::output`] columns for each of
    /// the grid's tokens, before the text model's norm of its embeddings.
    /// `pixels` are what `splash-image` makes of the picture for its family.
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
        let wanted = self.pixel_bytes(grid);
        if pixels.len() != wanted {
            return Err(ModelError::Unsupported(format!(
                "{} bytes for a picture of {} x {} patches, which takes {wanted}",
                pixels.len(),
                grid.height(),
                grid.width(),
            )));
        }
        if grid.breaks() != self.0.breaks_rows() {
            let refused = "a picture whose rows another family's prompt has";
            return Err(ModelError::Unsupported(refused.into()));
        }
        let pixels = device.buffer_with(pixels)?;
        let rows = bf16_rows(device, grid.tokens(), self.output())?;
        let graph = self.0.pass(device, &pixels, grid, &rows)?;
        Ok((graph, rows))
    }
}

/// Zeros at first: the rows that a kernel reads after the last one must be
/// finite.
pub(super) fn bf16_rows(device: &Device, rows: u32, columns: u32) -> Result<Buffer> {
    let bytes = rows as usize * columns as usize * size_of::<u16>();
    Ok(device.buffer(bytes, Storage::Shared)?)
}

pub(super) fn f32_rows(device: &Device, rows: u32, columns: u32) -> Result<Buffer> {
    let bytes = rows as usize * columns as usize * size_of::<f32>();
    Ok(device.buffer(bytes, Storage::Shared)?)
}

/// The graph of a pass, which ends a command buffer where it holds enough.
pub(super) struct Work {
    dense: DenseOps,
    pub graph: CommandGraph,
    /// Those of the command buffer so far.
    products: u64,
}

impl Work {
    pub fn new(device: &Device) -> Self {
        Self {
            dense: DenseOps::new(device),
            graph: CommandGraph::new(),
            products: 0,
        }
    }

    /// Makes room for an operation of `products`.
    fn spend(&mut self, products: u64) {
        if self.products + products > BUFFER_PRODUCTS {
            self.graph.cut();
            self.products = 0;
        }
        self.products += products;
    }

    pub fn project(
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

    /// Adds to `rows` rows of the stream, fp32, what an MLP makes of the
    /// normalized ones, by its rows `active` between its two projections.
    pub fn mlp(
        &mut self,
        [up, down]: [&DenseWeights; 2],
        [normalized, active, stream]: [&Buffer; 3],
        rows: u32,
        activation: Epilogue,
    ) -> Result<()> {
        self.in_parts(
            [normalized, stream],
            up.columns,
            rows,
            |work, ends, rows| {
                let [normalized, stream] = ends;
                work.project(up, [normalized, active], rows, activation)?;
                work.project(down, [active, stream], rows, Epilogue::Residual)
            },
        )
    }

    /// Runs an `mlp` on [`MLP_ROWS`] of `rows` rows of `width` values at a
    /// time: on the normalized ones, bf16, and those of the stream, fp32.
    pub fn in_parts(
        &mut self,
        [normalized, stream]: [&Buffer; 2],
        width: u32,
        rows: u32,
        mlp: impl Fn(&mut Self, [&Buffer; 2], u32) -> Result<()>,
    ) -> Result<()> {
        let from = |buffer: &Buffer, row: u32, value: usize| {
            let at = row as usize * width as usize * value;
            buffer.view(at, buffer.len() - at)
        };
        for first in (0..rows).step_by(MLP_ROWS as usize) {
            let normalized = &from(normalized, first, size_of::<u16>())?;
            let stream = &from(stream, first, size_of::<f32>())?;
            mlp(self, [normalized, stream], MLP_ROWS.min(rows - first))?;
        }
        Ok(())
    }

    /// Lets `rows` rows read each other by `heads` heads, as many at a time as
    /// a command buffer has room for.
    pub fn attend(&mut self, at: HeadRows<'_>, rows: u32, heads: u32) -> Result<()> {
        // Of its queries by the keys, and of its probabilities by the values.
        let of_head = 2 * u64::from(rows).pow(2) * u64::from(at.head);
        let together = (BUFFER_PRODUCTS / of_head).clamp(1, u64::from(heads)) as u32;
        for first in (0..heads).step_by(together as usize) {
            let part = first..heads.min(first + together);
            self.spend(of_head * part.len() as u64);
            attend_heads(&mut self.graph, at, rows, part)?;
        }
        Ok(())
    }
}
