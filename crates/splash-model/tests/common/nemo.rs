//! NemoChonk's file and what its tests share.

use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::nemochonk::dimensions::NEMO_95B;
use splash_model::nemochonk::weights::{LayerWeights, WeightLoader};
use splash_model::ops::{Input, LinearOps, LinearScratch, Target};
use splash_model::planes::Planes;
use splash_model::selection::RowMode;

use super::{read_bf16, sample, stored, to_bf16};

pub const HIDDEN: usize = 3072;

pub struct Nemo {
    pub device: Device,
    pub file: GgufFile,
}

impl Nemo {
    pub fn open() -> Self {
        let path = std::env::var("SPLASH_RUST_NEMO_GGUF").expect("set SPLASH_RUST_NEMO_GGUF");
        Self {
            device: Device::new().unwrap(),
            file: GgufFile::open(&path).expect("the NemoChonk GGUF opens"),
        }
    }

    pub fn layer(&self, layer: u32) -> LayerWeights {
        let loader = WeightLoader::new(&self.device, &self.file, &NEMO_95B);
        let kind = NEMO_95B.layer_kinds()[layer as usize];
        loader.layer(layer, kind).unwrap()
    }

    /// Every stored row of a tensor of `layer`, `columns` wide.
    pub fn tensor(&self, layer: u32, name: &str, columns: usize) -> Vec<f32> {
        let name = format!("blk.{layer}.{name}");
        let dims = &self.file.tensor(&name).expect(&name).dims;
        let rows = dims.iter().product::<u64>() as usize / columns;
        stored(&self.file, &name, columns, 0..rows)
    }

    pub fn run(&self, build: impl FnOnce(&mut CommandGraph)) {
        let mut graph = CommandGraph::new();
        build(&mut graph);
        self.device.run(&graph).unwrap();
    }

    pub fn bf16(&self, values: &[f32]) -> Buffer {
        self.device.buffer_with(&to_bf16(values)).unwrap()
    }

    /// Room for `count` bf16 values, NaN until written.
    pub fn room(&self, count: usize) -> Buffer {
        self.device.buffer_with(&vec![0x7FC0u16; count]).unwrap()
    }

    /// `rows` hidden rows through the `segments` of a projection, in a buffer of whole lanes:
    /// up to eight each to the bits it has alone.
    pub fn project(&self, segments: &[Planes], input: &[f32], rows: usize) -> Buffer {
        let ops = LinearOps {
            cores: self.device.capabilities().gpu_cores,
            mode: if rows <= 8 {
                RowMode::Independent
            } else {
                RowMode::Shared
            },
        };
        let segments: Vec<_> = segments.iter().collect();
        let columns = segments[0].columns as usize;
        let outputs = segments.iter().map(|s| s.rows).sum();
        let lanes = rows.next_multiple_of(64);
        let mut input = input.to_vec();
        input.resize(lanes * columns, 0.0);
        let input = self.bf16(&input);
        let output = self.room(lanes * outputs as usize);
        let size = ops.scratch_size(&segments, outputs, rows as u32).unwrap();
        let scratch = LinearScratch::new(&self.device, size).unwrap();
        let target = Target::bf16(&output, outputs);
        self.run(|g| {
            ops.project(
                g,
                &segments,
                Input::Rows(&input),
                target,
                rows as u32,
                &scratch,
            )
            .unwrap();
        });
        output
    }

    pub fn hidden_rows(&self, rows: usize) -> Vec<f32> {
        sample(rows, HIDDEN, 1.0)
    }
}

/// The first `rows` rows of `columns` bf16 values.
pub fn rows_of(buffer: &Buffer, rows: usize, columns: usize) -> Vec<f32> {
    read_bf16(&buffer.view(0, rows * columns * 2).unwrap())
}
