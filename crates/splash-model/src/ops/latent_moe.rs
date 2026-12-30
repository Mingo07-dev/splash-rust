//! NemoChonk's mixture of experts: each row's experts selected with a bias,
//! their two passes over tiles of one expert, and the outputs summed by weight
//! and normalized.
//!
//! The last step is translated from iansltx/splash (bb82b06f),
//! runtime/ops/ResidentOps.cpp (Apache-2.0; see NOTICE).

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, Dispatch, Grid, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, Target, dispatch, float_projection};
use crate::nemochonk::Dimensions;
use crate::nemochonk::weights::MoeWeights;
use crate::planes::Planes;
use crate::quant::TILE_ROWS;
use crate::selection::expert_tile_rows;
use crate::{ModelError, Result};

/// Of the up pass, and of the down pass, which sums two parts of its inputs side
/// by side.
const EXPERT_THREADS: [u32; 2] = [64, 128];
/// Bytes of a `MoeTileDescriptor`, and of the two grids of `NemoMoeGrids`.
const TILE_BYTES: usize = 12;
const GRID_BYTES: usize = 12;

/// `NemoMoeRouteParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RouteParams {
    top_k: u32,
    scale: f32,
}

/// `NemoMoeGroupParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GroupParams {
    routes: u32,
    tile_rows: u32,
    up_columns: u32,
    down_columns: u32,
}

/// `NemoMoeExpertParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertParams {
    input_size: u32,
    output_size: u32,
    routes_per_row: u32,
}

/// `NemoMoeCombineNormParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CombineParams {
    rows: u32,
    width: u32,
    routes_per_row: u32,
    epsilon: f32,
}

/// What the blocks of one command graph share.
#[derive(Clone, Debug)]
pub struct LatentMoeScratch {
    rows: u32,
    /// The experts of each row by falling rank, and their weights.
    pub selected: Buffer,
    pub weights: Buffer,
    /// The row of the experts' outputs that holds each route's.
    pub route_rows: Buffer,
    pub expert_output: Buffer,
    scores: Buffer,
    grouped_routes: Buffer,
    tiles: Buffer,
    grids: Buffer,
    squares: Buffer,
}

impl LatentMoeScratch {
    /// Scratch for steps of up to `rows` rows.
    pub fn new(device: &Device, dims: &Dimensions, rows: u32) -> Result<Self> {
        let routes = (rows * dims.experts_used) as usize;
        let private = |bytes: usize| device.buffer(bytes, Storage::Private);
        // Shared, so that tests can read them.
        let shared = |bytes: usize| device.buffer(bytes, Storage::Shared);
        let bf16 = size_of::<u16>();
        Ok(Self {
            rows,
            selected: shared(routes * size_of::<u32>())?,
            weights: shared(routes * size_of::<f32>())?,
            route_rows: shared(routes * size_of::<u32>())?,
            expert_output: shared(routes * dims.latent as usize * bf16)?,
            scores: private(rows as usize * dims.experts as usize * size_of::<f32>())?,
            grouped_routes: private(routes * size_of::<u32>())?,
            tiles: private(routes * TILE_BYTES)?,
            grids: private(2 * GRID_BYTES)?,
            squares: private(routes * dims.expert_width as usize * bf16)?,
        })
    }
}

/// The routed experts of one layer over `rows` rows.
#[derive(Clone, Copy, Debug)]
pub struct LatentMoe<'a> {
    pub dims: &'a Dimensions,
    pub weights: &'a MoeWeights,
    pub rows: u32,
    pub scratch: &'a LatentMoeScratch,
}

impl LatentMoe<'_> {
    /// Selects each row's experts from its hidden row and groups the routes.
    pub fn route(&self, graph: &mut CommandGraph, input: &Buffer) -> Result<()> {
        let (d, s) = (self.dims, self.scratch);
        if self.rows > s.rows {
            let message = "a MoE step over its scratch".into();
            return Err(ModelError::Unsupported(message));
        }
        let scores = Target {
            buffer: &s.scores,
            dtype: TensorType::F32,
            columns: d.experts,
        };
        float_projection(graph, &self.weights.router, input, scores, self.rows)?;
        graph.push(dispatch(
            PipelineKey::new("nemo_moe_route"),
            [
                &s.scores,
                &self.weights.bias.buffer,
                &s.selected,
                &s.weights,
            ]
            .map(Buffer::clone)
            .to_vec(),
            &RouteParams {
                top_k: d.experts_used,
                scale: d.routed_scale,
            },
            Size3::linear(self.rows),
            d.experts,
        ));
        graph.push(dispatch(
            PipelineKey::new("nemo_moe_group"),
            [
                &s.selected,
                &s.tiles,
                &s.grids,
                &s.grouped_routes,
                &s.route_rows,
            ]
            .map(Buffer::clone)
            .to_vec(),
            &GroupParams {
                routes: self.routes(),
                tile_rows: self.tile_rows(),
                up_columns: d.expert_width / TILE_ROWS,
                down_columns: d.latent / TILE_ROWS,
            },
            Size3::linear(1),
            d.experts,
        ));
        Ok(())
    }

    /// Every selected expert's output for the latent rows that chose it.
    pub fn experts(&self, graph: &mut CommandGraph, latent: &Buffer) {
        let (experts, s) = (&self.weights.experts, self.scratch);
        graph.push(self.pass("up", &experts.up, [latent, &s.squares], 0));
        graph.push(self.pass("down", &experts.down, [&s.squares, &s.expert_output], 1));
    }

    /// `output`: each row's expert outputs by their weights, summed and
    /// normalized, bf16.
    pub fn combine(&self, graph: &mut CommandGraph, output: &Buffer) {
        let (d, s) = (self.dims, self.scratch);
        graph.push(dispatch(
            PipelineKey::new("nemo_moe_combine_rmsnorm"),
            [
                &s.expert_output,
                &s.route_rows,
                &s.weights,
                &self.weights.routed_norm.buffer,
                output,
            ]
            .map(Buffer::clone)
            .to_vec(),
            &CombineParams {
                rows: self.rows,
                width: d.latent,
                routes_per_row: d.experts_used,
                epsilon: d.norm_epsilon,
            },
            Size3::linear(self.rows),
            GROUP_THREADS,
        ));
    }

    fn routes(&self) -> u32 {
        self.rows * self.dims.experts_used
    }

    fn tile_rows(&self) -> u32 {
        expert_tile_rows(self.routes(), self.dims.experts)
    }

    /// A pass over the tiles, on the `grid`-th grid the grouping left.
    fn pass(&self, name: &str, planes: &Planes, rows: [&Buffer; 2], grid: usize) -> Dispatch {
        let s = self.scratch;
        let name = format!("nemo_moe_expert_m{}_{name}", self.tile_rows());
        Dispatch {
            pipeline: PipelineKey::with_constants(name, vec![planes.format.id]),
            buffers: vec![
                rows[0].clone(),
                s.tiles.clone(),
                s.grouped_routes.clone(),
                planes.plane0.clone(),
                planes.plane1_slot(),
                planes.meta.clone(),
                rows[1].clone(),
            ],
            params: Some(Dispatch::params_bytes(&ExpertParams {
                input_size: planes.columns,
                output_size: planes.rows / self.dims.experts,
                routes_per_row: self.dims.experts_used,
            })),
            addressed: Vec::new(),
            grid: Grid::Indirect {
                buffer: s.grids.clone(),
                offset: grid * GRID_BYTES,
            },
            threads_per_group: Size3::linear(EXPERT_THREADS[grid]),
        }
    }
}
