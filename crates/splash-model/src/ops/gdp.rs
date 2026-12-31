//! NemoChonk's gated delta products over a step's rows.
//!
//! Translated in part from iansltx/splash (bb82b06f),
//! runtime/ops/ResidentOps.cpp (`addGdpDecodeFused`, `addGdpPrefill`) and with
//! the parameters of runtime/metal/abi/NemoChonk.h (Apache-2.0; see NOTICE).
//! Changes: the state goes from one cell to another, and a decode step has up
//! to eight rows.

use splash_metal::{Buffer, CommandGraph, Device, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, dispatch};
use crate::nemochonk::Dimensions;
use crate::nemochonk::state::GdpStep;
use crate::nemochonk::weights::{GdpWeights, outputs};
use crate::{ModelError, Result};

/// Value rows of a head one threadgroup of the scan carries.
const SCAN_ROWS: u32 = 16;
const SCAN_THREADS: u32 = 128;

/// Rows up to which a step is a decode step: each leaves the bits it would have
/// left alone. `kGdpDecodeRows` of the kernels.
pub const GDP_DECODE_ROWS: u32 = 8;

/// `NemoGdpParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    rows: u32,
    heads: u32,
    key: u32,
    value: u32,
    writes: u32,
    taps: u32,
    mixed: u32,
    qkvg_stride: u32,
    beta_alpha_stride: u32,
    epsilon: f32,
}

impl Params {
    fn new(dims: &Dimensions, weights: &GdpWeights, rows: u32) -> Self {
        Self {
            rows,
            heads: dims.gdp_heads,
            key: dims.gdp_key,
            value: dims.gdp_value,
            writes: dims.gdp_writes,
            taps: dims.conv_taps,
            mixed: dims.gdp_mixed(),
            qkvg_stride: outputs(&weights.qkvg),
            beta_alpha_stride: weights.beta_alpha.rows,
            epsilon: dims.norm_epsilon,
        }
    }
}

/// What lies between the dispatches of a prompt's rows.
#[derive(Clone, Debug)]
pub struct GdpScratch {
    rows: u32,
    mixed: Buffer,
    beta: Buffer,
    decay: Buffer,
    read: Buffer,
}

impl GdpScratch {
    /// Scratch for steps of up to `rows` rows.
    pub fn new(device: &Device, dims: &Dimensions, rows: u32) -> Result<Self> {
        // A decode step needs none.
        let held = if rows > GDP_DECODE_ROWS { rows } else { 0 };
        let floats = |columns: u32| {
            let bytes = held as usize * columns as usize * size_of::<f32>();
            device.buffer(bytes.max(16), Storage::Private)
        };
        Ok(Self {
            rows,
            mixed: floats(dims.gdp_mixed())?,
            beta: floats(dims.gdp_writes * dims.gdp_heads)?,
            decay: floats(dims.gdp_heads)?,
            read: floats(dims.gdp_width())?,
        })
    }
}

/// Runs the `index`-th GDP layer over the step's rows, from the bf16 rows of
/// its projections, to bf16 `output` rows.
#[allow(clippy::too_many_arguments)]
pub fn gdp(
    graph: &mut CommandGraph,
    dims: &Dimensions,
    weights: &GdpWeights,
    index: usize,
    step: &GdpStep,
    [qkvg, beta_alpha]: [&Buffer; 2],
    output: &Buffer,
    scratch: &GdpScratch,
) -> Result<()> {
    let rows = step.rows;
    if rows == 0 || rows > scratch.rows {
        return Err(ModelError::Unsupported(format!(
            "a GDP step of {rows} rows"
        )));
    }
    if rows <= GDP_DECODE_ROWS {
        return gdp_decode(
            graph,
            dims,
            weights,
            index,
            step,
            [qkvg, beta_alpha],
            output,
        );
    }
    let params = Params::new(dims, weights, rows);
    let [history, memory] = step.layout.parts(&step.current, index)?;
    let [next_history, next_memory] = step.layout.parts(&step.next, index)?;
    let [convolution, a, dt_bias, norm] = weights.floats();
    let mut push = |kernel: &str, buffers: &[&Buffer], groups, threads| {
        let buffers = buffers.iter().map(|&buffer| buffer.clone()).collect();
        let pipeline = PipelineKey::new(format!("nemo_gdp_{kernel}"));
        graph.push(dispatch(pipeline, buffers, &params, groups, threads));
    };
    let GdpScratch {
        mixed,
        beta,
        decay,
        read,
        ..
    } = scratch;
    push(
        "conv_silu",
        &[qkvg, convolution, &history, &next_history, mixed],
        Size3::linear(params.mixed.div_ceil(GROUP_THREADS)),
        GROUP_THREADS,
    );
    let each_head = Size3::new(dims.gdp_heads, rows, 1);
    push(
        "prep_qk_gb",
        &[mixed, beta_alpha, a, dt_bias, beta, decay],
        each_head,
        SCAN_THREADS,
    );
    push(
        "scan",
        &[mixed, beta, decay, &memory, &next_memory, read],
        Size3::new(dims.gdp_heads, dims.gdp_value / SCAN_ROWS, 1),
        SCAN_THREADS,
    );
    push(
        "gate_norm",
        &[read, qkvg, norm, output],
        each_head,
        dims.gdp_value,
    );
    Ok(())
}

/// [`gdp`] over a decode step's rows.
pub fn gdp_decode(
    graph: &mut CommandGraph,
    dims: &Dimensions,
    weights: &GdpWeights,
    index: usize,
    step: &GdpStep,
    [qkvg, beta_alpha]: [&Buffer; 2],
    output: &Buffer,
) -> Result<()> {
    let [history, memory] = step.layout.parts(&step.current, index)?;
    let [next_history, next_memory] = step.layout.parts(&step.next, index)?;
    let [convolution, a, dt_bias, norm] = weights.floats();
    let buffers = [
        qkvg,
        beta_alpha,
        convolution,
        a,
        dt_bias,
        norm,
        &history,
        &next_history,
        &memory,
        &next_memory,
        output,
    ];
    // The kernel for more rows takes threadgroup memory for all of them.
    let kernel = if step.rows == 1 {
        "nemo_gdp_decode_fused"
    } else {
        "nemo_gdp_decode_fused_rows"
    };
    graph.push(dispatch(
        PipelineKey::new(kernel),
        buffers.map(Buffer::clone).to_vec(),
        &Params::new(dims, weights, step.rows),
        Size3::linear(dims.gdp_heads),
        GROUP_THREADS,
    ));
    Ok(())
}
