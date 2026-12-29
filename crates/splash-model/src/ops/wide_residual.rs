//! NemoChonk's residual streams: three fp32 rows a row, which every block reads
//! as one normalized row and writes back mixed with its output.
//!
//! Translated in part from iansltx/splash (bb82b06f),
//! runtime/ops/ResidentOps.cpp, and with the parameters of
//! runtime/metal/abi/NemoChonk.h (Apache-2.0; see NOTICE).

use splash_metal::{Buffer, CommandGraph, Dispatch, PipelineKey, Size3};

use super::{GROUP_THREADS, dispatch};
use crate::nemochonk::Dimensions;
use crate::nemochonk::weights::{ReadWeights, WriteWeights};

/// Values a threadgroup of the activation squares.
const SQUARED_VALUES: u32 = 1024;
const CLAMP: f32 = 16.0;

/// `NemoWideReadParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ReadParams {
    rows: u32,
    hidden: u32,
    epsilon: f32,
    has_second: u32,
    has_sum: u32,
}

/// `NemoWideWriteParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct WriteParams {
    rows: u32,
    hidden: u32,
}

/// `NemoClampedRelu2Params`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SquareParams {
    count: u64,
    scale: f32,
    inverse_scale: f32,
}

/// The fp32 streams of a step's rows.
#[derive(Clone, Copy, Debug)]
pub struct WideRows<'a> {
    pub dims: &'a Dimensions,
    pub streams: &'a Buffer,
    pub rows: u32,
}

/// What a block reads of the streams: a normalized bf16 row a row.
#[derive(Clone, Copy, Debug)]
pub struct WideRead<'a> {
    pub weights: &'a ReadWeights,
    pub output: &'a Buffer,
}

/// A block's bf16 output, in one part or as the sum of two.
#[derive(Clone, Copy, Debug)]
pub struct WideWrite<'a> {
    pub weights: &'a WriteWeights,
    pub update: &'a Buffer,
    pub plus: Option<&'a Buffer>,
}

impl WideRows<'_> {
    /// Fills every stream with the rows of `embedded`, then reads them.
    pub fn start(
        &self,
        graph: &mut CommandGraph,
        embedded: &Buffer,
        read: WideRead<'_>,
        second: Option<WideRead<'_>>,
    ) {
        let mut buffers = vec![embedded.clone(), self.streams.clone()];
        buffers.extend(read_buffers(read, second));
        let name = "nemo_wide_residual_init_read_rms";
        graph.push(self.reading(name, buffers, second.is_some(), false));
    }

    /// Reads the streams, once or by two blocks' weights.
    pub fn read(&self, graph: &mut CommandGraph, read: WideRead<'_>, second: Option<WideRead<'_>>) {
        let mut buffers = vec![self.streams.clone()];
        buffers.extend(read_buffers(read, second));
        let name = "nemo_wide_residual_read_rms";
        graph.push(self.reading(name, buffers, second.is_some(), false));
    }

    /// Takes a block's output into the streams.
    pub fn write(&self, graph: &mut CommandGraph, weights: &WriteWeights, update: &Buffer) {
        graph.push(dispatch(
            PipelineKey::new("nemo_wide_residual_write"),
            vec![
                self.streams.clone(),
                update.clone(),
                weights.mix.buffer.clone(),
                weights.streams.buffer.clone(),
            ],
            &WriteParams {
                rows: self.rows,
                hidden: self.dims.hidden,
            },
            Size3::linear(self.rows),
            GROUP_THREADS,
        ));
    }

    /// [`Self::write`], then [`Self::read`].
    pub fn write_read(
        &self,
        graph: &mut CommandGraph,
        write: WideWrite<'_>,
        read: WideRead<'_>,
        second: Option<WideRead<'_>>,
    ) {
        let mut buffers = vec![
            self.streams.clone(),
            write.update.clone(),
            write.plus.unwrap_or(write.update).clone(),
            write.weights.mix.buffer.clone(),
            write.weights.streams.buffer.clone(),
        ];
        buffers.extend(read_buffers(read, second));
        let name = "nemo_wide_residual_write_read_rms";
        graph.push(self.reading(name, buffers, second.is_some(), write.plus.is_some()));
    }

    fn reading(
        &self,
        name: &'static str,
        buffers: Vec<Buffer>,
        has_second: bool,
        has_sum: bool,
    ) -> Dispatch {
        dispatch(
            PipelineKey::new(name),
            buffers,
            &ReadParams {
                rows: self.rows,
                hidden: self.dims.hidden,
                epsilon: self.dims.norm_epsilon,
                has_second: has_second.into(),
                has_sum: has_sum.into(),
            },
            Size3::linear(self.rows),
            GROUP_THREADS,
        )
    }
}

/// The bindings of a read and of its second, which repeats the first where
/// there is none.
fn read_buffers(read: WideRead<'_>, second: Option<WideRead<'_>>) -> Vec<Buffer> {
    let reads = [read, second.unwrap_or(read)].into_iter();
    let buffers = reads.flat_map(|r| [&r.weights.streams.buffer, &r.weights.norm.buffer, r.output]);
    buffers.cloned().collect()
}

/// Squares, in place, the positive part of `count` bf16 values, which a tanh
/// keeps under 16.
pub fn clamped_square(graph: &mut CommandGraph, values: &Buffer, count: u32) {
    graph.push(dispatch(
        PipelineKey::new("nemo_clamped_relu2_bf16"),
        vec![values.clone()],
        &SquareParams {
            count: count.into(),
            scale: CLAMP,
            inverse_scale: 1.0 / CLAMP,
        },
        Size3::linear(count.div_ceil(SQUARED_VALUES)),
        GROUP_THREADS,
    ));
}
