//! Tensors of a GGUF in GPU buffers, whatever the family: quantized rows
//! repacked into planes, float rows as the kernels read them.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/model/GgufImage.cpp and GgufPreparation.cpp, and the paired heads
//! from the GgufPreparation.cpp of 1.9.1-m1.1 (353ce8f3; Apache-2.0; see
//! NOTICE). Changes: only fused tensors, each loaded into a buffer of its own
//! instead of a planned layer image.

use std::ops::Range;

use splash_gguf::{GgufFile, TensorType, TensorView, dequantize_to_vec};
use splash_metal::{Buffer, CommandGraph, Device, Dispatch, Grid, PipelineKey, Size3, Storage};

use crate::float::{bf16_bits, bf16_exact};
use crate::quant::{GROUP, QuantFormat, TILE_ROWS, UNIFORM_Q4_K, is_uniform_q4_k};
use crate::{ModelError, Result};

/// Alignment of an image's sections.
const SECTION: usize = 16 * 1024;
const REPACK_THREADS: u32 = 64;
/// Bytes of rows that wait at a time for the GPU to repack them.
const STAGED: usize = 64 << 20;
/// Rows of a projection made at a time where they are not stored as the kernels
/// repack them: the system's allocator keeps the memory of a whole one for the
/// process after it is freed.
const RUN: u32 = 8 * TILE_ROWS;

/// A projection of `columns` inputs to `rows` outputs in the planes of its
/// format.
#[derive(Clone, Debug)]
pub struct Planes {
    pub format: &'static QuantFormat,
    pub rows: u32,
    pub columns: u32,
    pub plane0: Buffer,
    pub plane1: Option<Buffer>,
    pub meta: Buffer,
}

impl Planes {
    /// Weights to [`Self::fill`], `rows` of them, in the planes of `format`.
    pub(crate) fn empty(
        device: &Device,
        format: &'static QuantFormat,
        rows: u32,
        columns: u32,
    ) -> Result<Self> {
        let layout = format.layout(rows, columns);
        let plane1_at = layout.plane0.next_multiple_of(SECTION);
        let meta_at = plane1_at + layout.plane1.next_multiple_of(SECTION);
        let whole = rows.is_multiple_of(TILE_ROWS)
            && columns.is_multiple_of(format.meta_groups * GROUP)
            && u32::try_from(meta_at).is_ok();
        if !whole {
            return Err(ModelError::Unsupported(format!(
                "{rows} x {columns} weights do not fill {} tiles of up to 4 GiB",
                format.name
            )));
        }
        let image = device.buffer(meta_at + layout.meta, Storage::Private)?;
        Ok(Self {
            format,
            rows,
            columns,
            plane0: image.view(0, layout.plane0)?,
            plane1: (layout.plane1 > 0)
                .then(|| image.view(plane1_at, layout.plane1))
                .transpose()?,
            meta: image.view(meta_at, layout.meta)?,
        })
    }

    /// The rows of `parts` one after another, each part of whole tiles, in the
    /// blocks that `native` makes of a run of a tensor's rows.
    pub(crate) fn of_runs(
        device: &Device,
        format: &'static QuantFormat,
        parts: &[RowRange<'_>],
        columns: u32,
        native: impl Fn(&RowRange<'_>) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let rows = parts.iter().map(|part| part.rows).sum();
        let planes = Self::empty(device, format, rows, columns)?;
        let mut filled = 0;
        for part in parts {
            for run in part.runs() {
                let place = planes.rows_in(filled..filled + run.rows)?;
                place.fill(device, &native(&run)?)?;
                filled += run.rows;
            }
        }
        Ok(planes)
    }

    /// Fills the planes, all of one allocation, with the `native` bytes of
    /// their rows as stored.
    pub(crate) fn fill(&self, device: &Device, native: &[u8]) -> Result<()> {
        let staging = device.buffer_with(native)?;
        self.repack(device, &staging, native.len() / self.rows as usize)
    }

    /// Weights as stored, `rows` of them from anywhere in `native`, about
    /// `staged` bytes at a time: [`UNIFORM_Q4_K`] where they are Q4_K and such.
    pub(crate) fn of_rows<'a>(
        device: &Device,
        format: &'static QuantFormat,
        rows: u32,
        columns: u32,
        native: impl Iterator<Item = &'a [u8]>,
        staged: usize,
    ) -> Result<Self> {
        let mut planes = Self::empty(device, format, rows, columns)?;
        let mut native = native.peekable();
        let row_bytes = native.peek().map_or(0, |row| row.len());
        let tiles = (staged / (row_bytes * TILE_ROWS as usize)).max(1);
        let step = rows.min(tiles as u32 * TILE_ROWS);
        let staging = device.buffer(step as usize * row_bytes, Storage::Shared)?;
        let mut uniform = format.dtype == Some(TensorType::Q4_K);
        for first in (0..rows).step_by(step as usize) {
            let held = step.min(rows - first);
            for (at, row) in (0..held as usize).zip(&mut native) {
                staging.view(at * row_bytes, row_bytes)?.write(row)?;
                uniform = uniform && is_uniform_q4_k(row);
            }
            planes
                .rows_in(first..first + held)?
                .repack(device, &staging, row_bytes)?;
        }
        if uniform {
            planes.format = &UNIFORM_Q4_K;
        }
        Ok(planes)
    }

    /// Fills the planes, all of one allocation, from the rows in `native`.
    fn repack(&self, device: &Device, native: &Buffer, row_bytes: usize) -> Result<()> {
        let from = self.plane0.offset();
        let params = RepackParams {
            rows: self.rows,
            input_size: self.columns,
            fmt: self.format.id,
            src_row_bytes: row_bytes as u32,
            dst_plane1: (self.plane1_slot().offset() - from) as u32,
            dst_meta: (self.meta.offset() - from) as u32,
        };
        let mut graph = CommandGraph::new();
        graph.push(Dispatch {
            pipeline: PipelineKey::new("gguf_repack_apple7_8"),
            buffers: vec![native.clone(), self.plane0.clone()],
            params: Some(Dispatch::params_bytes(&params)),
            addressed: Vec::new(),
            grid: Grid::Threadgroups(Size3::linear(
                (self.rows * (self.columns / GROUP)).div_ceil(REPACK_THREADS),
            )),
            threads_per_group: Size3::linear(REPACK_THREADS),
        });
        device.run(&graph)?;
        Ok(())
    }

    /// The weights of the outputs in `kept`: whole tiles.
    pub fn rows_in(&self, kept: Range<u32>) -> Result<Self> {
        let Range { start, end } = kept;
        let whole = start.is_multiple_of(TILE_ROWS) && end.is_multiple_of(TILE_ROWS);
        if !whole || start >= end || end > self.rows {
            return Err(ModelError::Unsupported(format!(
                "outputs {start} to {end} of {}",
                self.rows
            )));
        }
        // Each plane holds the tiles in turn, all of one size.
        let rows = end - start;
        let at = self.format.layout(start, self.columns);
        let held = self.format.layout(rows, self.columns);
        let plane1 = self.plane1.as_ref();
        Ok(Self {
            format: self.format,
            rows,
            columns: self.columns,
            plane0: self.plane0.view(at.plane0, held.plane0)?,
            plane1: plane1
                .map(|plane| plane.view(at.plane1, held.plane1))
                .transpose()?,
            meta: self.meta.view(at.meta, held.meta)?,
        })
    }

    /// What binds as plane1: formats without one bind plane0 again.
    pub fn plane1_slot(&self) -> Buffer {
        self.plane1.as_ref().unwrap_or(&self.plane0).clone()
    }
}

/// `rows` x `columns` values of a float type.
#[derive(Clone, Debug)]
pub struct Floats {
    /// F32 or BF16.
    pub dtype: TensorType,
    pub rows: u32,
    pub columns: u32,
    pub buffer: Buffer,
}

impl Floats {
    /// One row of F32 `values`.
    pub fn row(device: &Device, values: &[f32]) -> Result<Self> {
        Ok(Self {
            dtype: TensorType::F32,
            rows: 1,
            columns: values.len() as u32,
            buffer: device.buffer_with(values)?,
        })
    }
}

/// A gated MLP; the routed experts' rows follow each other in one projection.
#[derive(Clone, Debug)]
pub struct MlpWeights {
    pub gate: Planes,
    pub up: Planes,
    pub down: Planes,
}

/// The order a tensor's rows are read in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    Stored,
    /// Rows from `from` on belong to value heads of `head_rows` rows, stored
    /// as one repeat of all `key_heads` after another and read grouped by key
    /// head.
    ValueHeads {
        from: u32,
        head_rows: u32,
        key_heads: u32,
    },
    /// Heads of `head_rows` rows stored with the two of each rotated pair side
    /// by side, and read with every pair's first before the seconds.
    PairedHeads {
        head_rows: u32,
    },
}

/// Rows `[first, first + rows)` of a tensor of `tensor_rows`.
pub(crate) struct RowRange<'a> {
    pub tensor: &'a str,
    pub tensor_rows: u32,
    first: u32,
    rows: u32,
    order: Order,
}

impl<'a> RowRange<'a> {
    pub fn whole(tensor: &'a str, rows: u32) -> Self {
        Self {
            tensor,
            tensor_rows: rows,
            first: 0,
            rows,
            order: Order::Stored,
        }
    }

    pub fn part(tensor: &'a str, tensor_rows: u32, first: u32, rows: u32) -> Self {
        Self {
            tensor,
            tensor_rows,
            first,
            rows,
            order: Order::Stored,
        }
    }

    pub fn ordered(mut self, order: Order) -> Self {
        self.order = order;
        self
    }

    /// Up to [`RUN`] of its rows after another, as they are stored.
    fn runs(&self) -> impl Iterator<Item = Self> {
        let end = self.first + self.rows;
        let firsts = (self.first..end).step_by(RUN as usize);
        firsts.map(move |first| {
            Self::part(self.tensor, self.tensor_rows, first, RUN.min(end - first))
        })
    }

    /// Its rows in the `bytes` of its whole tensor, or of what goes with it row
    /// by row.
    pub fn of<'b>(&self, bytes: &'b [u8]) -> &'b [u8] {
        let row_bytes = bytes.len() / self.tensor_rows as usize;
        &bytes[self.first as usize * row_bytes..][..self.rows as usize * row_bytes]
    }
}

/// How a float tensor reaches its kernel.
#[derive(Clone, Copy)]
pub(crate) enum FloatAs {
    /// Widened (a quantized tensor dequantized) to F32.
    F32,
    /// BF16; an error where that rounds a value.
    Bf16,
    /// BF16 where that is exact, else F32.
    Narrowest,
}

/// Loads tensors of a file by the shape a family gives them.
#[derive(Clone, Copy)]
pub(crate) struct TensorLoader<'a> {
    pub device: &'a Device,
    pub file: &'a GgufFile,
}

impl<'a> TensorLoader<'a> {
    pub fn norm(&self, name: &str, width: u32) -> Result<Floats> {
        self.float_rows(RowRange::whole(name, 1), width, FloatAs::F32)
    }

    pub fn planes(&self, name: &str, rows: u32, columns: u32) -> Result<Planes> {
        self.plane_rows(RowRange::whole(name, rows), columns)
    }

    pub fn plane_rows(&self, range: RowRange<'_>, columns: u32) -> Result<Planes> {
        self.plane_parts(&[range], columns)
    }

    /// The rows of `parts` one after another, repacked into one projection.
    pub fn plane_parts(&self, parts: &[RowRange<'_>], columns: u32) -> Result<Planes> {
        self.plane_parts_and_zeros(parts, columns, 0)
    }

    /// The rows of `parts` one after another, as a projection for each run of
    /// parts of one type.
    pub fn plane_runs(&self, parts: &[RowRange<'_>], columns: u32) -> Result<Vec<Planes>> {
        let dtype = |part: &RowRange<'_>| {
            let tensor = self.tensor(part.tensor, part.tensor_rows, columns)?;
            Ok(tensor.dtype)
        };
        let dtypes = parts.iter().map(dtype).collect::<Result<Vec<_>>>()?;
        let mut at = 0;
        let runs = dtypes.chunk_by(|a, b| a == b).map(|run| {
            let first = at;
            at += run.len();
            self.plane_parts(&parts[first..at], columns)
        });
        runs.collect()
    }

    /// [`Self::plane_parts`], then as many outputs that are zero as fill the
    /// last tile.
    pub fn padded_plane_parts(&self, parts: &[RowRange<'_>], columns: u32) -> Result<Planes> {
        let rows: u32 = parts.iter().map(|p| p.rows).sum();
        let zeros = rows.next_multiple_of(TILE_ROWS) - rows;
        self.plane_parts_and_zeros(parts, columns, zeros)
    }

    fn plane_parts_and_zeros(
        &self,
        parts: &[RowRange<'_>],
        columns: u32,
        zeros: u32,
    ) -> Result<Planes> {
        let first = self.tensor(parts[0].tensor, parts[0].tensor_rows, columns)?;
        let format =
            QuantFormat::of(first.dtype).ok_or_else(|| unloadable(&first, "a projection"))?;
        let tensor = |part: &RowRange<'_>| {
            let tensor = self.tensor(part.tensor, part.tensor_rows, columns)?;
            if tensor.dtype != first.dtype {
                return Err(unloadable(&tensor, first.dtype.name()));
            }
            Ok(tensor)
        };
        let tensors = parts.iter().map(tensor).collect::<Result<Vec<_>>>()?;
        let native = tensors
            .iter()
            .zip(parts)
            .flat_map(|(t, p)| stored_rows(t, p));
        // Every block of zero bytes holds zeros.
        let zero = vec![0; first.bytes.len() / parts[0].tensor_rows as usize];
        let native = native.chain((0..zeros).map(|_| &zero[..]));
        let rows = parts.iter().map(|p| p.rows).sum::<u32>() + zeros;
        Planes::of_rows(self.device, format, rows, columns, native, STAGED)
    }

    pub fn float_rows(&self, range: RowRange<'_>, columns: u32, load: FloatAs) -> Result<Floats> {
        let values = self.values(&range, columns)?;
        let exact = || values.iter().all(|&v| bf16_exact(v));
        let narrow = match load {
            FloatAs::F32 => false,
            FloatAs::Narrowest => exact(),
            FloatAs::Bf16 if exact() => true,
            FloatAs::Bf16 => return Err(ModelError::InexactBf16(range.tensor.to_owned())),
        };
        let (dtype, buffer) = if narrow {
            let bits: Vec<u16> = values.iter().map(|&v| bf16_bits(v)).collect();
            (TensorType::BF16, self.device.buffer_with(&bits)?)
        } else {
            (TensorType::F32, self.device.buffer_with(&values)?)
        };
        Ok(Floats {
            dtype,
            rows: range.rows,
            columns,
            buffer,
        })
    }

    /// The values of a range's rows, dequantized where they are quantized.
    pub fn values(&self, range: &RowRange<'_>, columns: u32) -> Result<Vec<f32>> {
        let tensor = self.tensor(range.tensor, range.tensor_rows, columns)?;
        let native: Vec<&[u8]> = stored_rows(&tensor, range).collect();
        Ok(dequantize_to_vec(tensor.dtype, &native.concat())?)
    }

    /// [`tensor_of`] the file.
    pub fn tensor(&self, name: &str, rows: u32, columns: u32) -> Result<TensorView<'a>> {
        tensor_of(self.file, name, rows, columns)
    }
}

/// The tensor `name` of `file`, which holds `rows` rows of `columns` values.
pub(crate) fn tensor_of<'a>(
    file: &'a GgufFile,
    name: &str,
    rows: u32,
    columns: u32,
) -> Result<TensorView<'a>> {
    let tensor = file
        .tensor(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
    let elements: u64 = tensor.dims.iter().product();
    // A block spans the first dimension, so blocks only divide into rows of
    // that length.
    let whole_rows = tensor.dtype.block_size() == 1 || tensor.dims[0] == u64::from(columns);
    if elements != u64::from(rows) * u64::from(columns) || !whole_rows {
        return Err(ModelError::Shape {
            name: name.to_owned(),
            expected: format!("{rows} x {columns}"),
            found: format!("{:?}", tensor.dims),
        });
    }
    Ok(tensor)
}

/// `GgufRepackParams` (abi/GgufRepack.h).
#[repr(C)]
#[derive(Clone, Copy)]
struct RepackParams {
    rows: u32,
    input_size: u32,
    fmt: u32,
    src_row_bytes: u32,
    dst_plane1: u32,
    dst_meta: u32,
}

pub(crate) fn unloadable(tensor: &TensorView<'_>, wanted: &'static str) -> ModelError {
    ModelError::TensorType {
        name: tensor.name.to_owned(),
        dtype: tensor.dtype.name(),
        wanted,
    }
}

/// The bytes of a range's rows, in its order.
fn stored_rows<'a>(
    tensor: &TensorView<'a>,
    range: &RowRange<'_>,
) -> impl Iterator<Item = &'a [u8]> + use<'a> {
    let bytes = tensor.bytes;
    let row_bytes = bytes.len() / range.tensor_rows as usize;
    let RowRange {
        first, rows, order, ..
    } = *range;
    (0..rows).map(move |row| {
        let at = (first + source_row(order, rows, row)) as usize * row_bytes;
        &bytes[at..at + row_bytes]
    })
}

/// The stored row of row `row` of a range of `rows`.
fn source_row(order: Order, rows: u32, row: u32) -> u32 {
    match order {
        Order::ValueHeads {
            from,
            head_rows,
            key_heads,
        } if row >= from => {
            let repeats = (rows - from) / head_rows / key_heads;
            let head = (row - from) / head_rows;
            // The kernels read head `key * repeats + repeat`; the file stores
            // it at `repeat * key_heads + key`.
            let stored = head % repeats * key_heads + head / repeats;
            from + stored * head_rows + (row - from) % head_rows
        }
        Order::PairedHeads { head_rows } => {
            let (within, pairs) = (row % head_rows, head_rows / 2);
            row - within + within % pairs * 2 + within / pairs
        }
        _ => row,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    use crate::ops::{RowsAt, copy_rows};

    #[test]
    fn value_heads_are_read_grouped_by_key_head() {
        let order = Order::ValueHeads {
            from: 0,
            head_rows: 1,
            key_heads: 16,
        };
        let read: Vec<u32> = (0..32).map(|r| source_row(order, 32, r)).collect();
        assert_eq!(read[..4], [0, 16, 1, 17]);
        let mut all = read.clone();
        all.sort_unstable();
        assert_eq!(all, (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn rows_before_the_value_heads_stay_in_place() {
        let order = Order::ValueHeads {
            from: 4096,
            head_rows: 128,
            key_heads: 16,
        };
        let at = |row| source_row(order, 8192, row);
        assert_eq!((at(0), at(4095), at(4096 + 5)), (0, 4095, 4096 + 5));
        // Head 1 is key head 0's second repeat, stored as head 16.
        assert_eq!(at(4096 + 128 + 5), 4096 + 16 * 128 + 5);
        assert_eq!(at(8191), 8191);
    }

    #[test]
    fn paired_heads_are_read_firsts_before_seconds() {
        let order = Order::PairedHeads { head_rows: 128 };
        let read: Vec<u32> = (0..256).map(|r| source_row(order, 256, r)).collect();
        let head = |from: u32| {
            let firsts = (0..64).map(move |pair| from + 2 * pair);
            firsts.chain((0..64).map(move |pair| from + 2 * pair + 1))
        };
        assert_eq!(read, head(0).chain(head(128)).collect::<Vec<_>>());
    }

    /// The bits of a private buffer.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn bits(device: &Device, plane: &Buffer) -> Vec<u16> {
        let copy = device.buffer(plane.len(), Storage::Shared).unwrap();
        let [from, to] = [plane, &copy].map(|buffer| RowsAt {
            buffer,
            row: 0,
            stride: GROUP,
            column: 0,
        });
        let mut graph = CommandGraph::new();
        copy_rows(&mut graph, from, to, plane.len() as u32 / 2 / GROUP, GROUP);
        device.run(&graph).unwrap();
        copy.read().unwrap()
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn rows_repacked_in_pieces_fill_the_same_planes() {
        const ROWS: u32 = 5 * TILE_ROWS;
        const COLUMNS: u32 = 1024;
        let device = Device::new().unwrap();
        for dtype in [
            TensorType::Q4_1,
            TensorType::Q4_K,
            TensorType::Q6_K,
            TensorType::Q8_0,
        ] {
            let format = QuantFormat::of(dtype).unwrap();
            let row_bytes = (u64::from(COLUMNS) / dtype.block_size() * dtype.type_size()) as usize;
            let bytes = (0..ROWS * row_bytes as u32).map(|at| at.wrapping_mul(2_654_435_761));
            let native: Vec<u8> = bytes.map(|word| (word >> 24) as u8).collect();
            let planes = |staged| {
                let rows = native.chunks_exact(row_bytes);
                let planes = Planes::of_rows(&device, format, ROWS, COLUMNS, rows, staged).unwrap();
                [&planes.plane0, &planes.plane1_slot(), &planes.meta].map(|p| bits(&device, p))
            };
            let whole = planes(native.len());
            assert!(whole.iter().all(|plane| plane.iter().any(|&b| b != 0)));
            // Two tiles at a time, and one, however little is staged.
            assert!(planes(2 * TILE_ROWS as usize * row_bytes) == whole);
            assert!(planes(1) == whole);

            let filled = Planes::empty(&device, format, ROWS, COLUMNS).unwrap();
            for rows in [0..2 * TILE_ROWS, 2 * TILE_ROWS..ROWS] {
                let bytes = rows.start as usize * row_bytes..rows.end as usize * row_bytes;
                let run = filled.rows_in(rows).unwrap();
                run.fill(&device, &native[bytes]).unwrap();
            }
            let filled = [&filled.plane0, &filled.plane1_slot(), &filled.meta];
            assert!(filled.map(|plane| bits(&device, plane)) == whole);
        }
    }
}
