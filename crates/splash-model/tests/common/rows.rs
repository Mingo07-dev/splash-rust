//! Constructed rows of a step, and where its kernels leave a projection's.

use splash_metal::{Buffer, CommandGraph, Device, Dispatch, Grid, PipelineKey, Size3};
use splash_model::ops::ProjectionInput;

use super::read_bf16;

pub fn run(device: &Device, build: impl FnOnce(&mut CommandGraph)) {
    let mut graph = CommandGraph::new();
    build(&mut graph);
    device.run(&graph).unwrap();
}

/// Values of no regular pattern in about [-scale, scale].
pub fn noise(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let value = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale
    };
    std::iter::repeat_with(value).take(count).collect()
}

/// A projection's input rows, zero at first, and the register tile's table of
/// them.
pub struct ProjectionRows {
    width: usize,
    pub rows: Buffer,
    table: Buffer,
    sums: Buffer,
}

impl ProjectionRows {
    pub fn new(device: &Device, width: usize, rows: usize) -> Self {
        let lanes = rows.next_multiple_of(8);
        let zeros = |count: usize| device.buffer_with(&vec![0f32; count]).unwrap();
        Self {
            width,
            rows: device.buffer_with(&vec![0u16; lanes * width]).unwrap(),
            table: zeros(lanes * width),
            sums: zeros(lanes * (width / 16 + width / 32)),
        }
    }

    pub fn plain(&self) -> ProjectionInput<'_> {
        ProjectionInput {
            rows: &self.rows,
            table: None,
        }
    }

    pub fn tabulated(&self) -> ProjectionInput<'_> {
        ProjectionInput {
            rows: &self.rows,
            table: Some([&self.table, &self.sums]),
        }
    }

    /// The first `rows` rows.
    pub fn values(&self, rows: usize) -> Vec<f32> {
        read_bf16(&self.rows)[..rows * self.width].to_vec()
    }

    /// Whether the table is the one a projection's own kernel makes of the rows.
    pub fn table_is_of_rows(&self, device: &Device) -> bool {
        let lanes = self.rows.len() / 2 / self.width;
        let prepared = Self::new(device, self.width, lanes);
        run(device, |graph| {
            graph.push(Dispatch {
                pipeline: PipelineKey::new("decode_linear_gguf_prepare_f"),
                buffers: [&self.rows, &prepared.table, &prepared.sums]
                    .map(Buffer::clone)
                    .to_vec(),
                params: Some(Dispatch::params_bytes(&(self.width as u32))),
                addressed: Vec::new(),
                grid: Grid::Threadgroups(Size3::new(self.width as u32 / 32, lanes as u32 / 8, 1)),
                threads_per_group: Size3::linear(128),
            });
        });
        let equal = |a: &Buffer, b: &Buffer| a.read::<f32>().unwrap() == b.read::<f32>().unwrap();
        equal(&self.table, &prepared.table) && equal(&self.sums, &prepared.sums)
    }
}
