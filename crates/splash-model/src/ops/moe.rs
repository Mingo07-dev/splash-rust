//! The mixture of experts: each row's experts selected, its input gathered
//! under them, the experts' passes over the tiles, and the routes' outputs
//! summed by weight.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/ops/MoE.cpp, and with the parameter structs of
//! runtime/metal/abi/MoE.h (Apache-2.0; see NOTICE). Changes: only the MMA
//! passes, of a softmax router over experts that all stay in memory, with one
//! gated shared expert, no residual and no expert scales.

use splash_gguf::TensorType;
use splash_metal::{Buffer, CommandGraph, Device, Dispatch, Grid, PipelineKey, Size3, Storage};

use super::{GROUP_THREADS, Target, dispatch, float_projection};
use crate::planes::{MlpWeights, Planes};
use crate::quant::{QuantFormat, TILE_ROWS};
use crate::qwen4::Dimensions;
use crate::qwen4::weights::MoeWeights;
use crate::selection::{LANE_ROWS, RowMode, expert_tile_rows};
use crate::{ModelError, Result};

/// The shared expert, the last route of a row.
const SHARED: u32 = 1;
/// Columns a gate/up threadgroup computes.
const GATE_UP_COLUMNS: u32 = 32;
/// How many times its columns a gate/up grid holds when K is split.
const COLUMN_SPLITS: u32 = 2;
const EXPERT_THREADS: u32 = 64;
/// The exact route's experts, a thread each, and the experts of a row and the
/// rows it takes at most.
const EXACT_EXPERTS: u32 = 256;
const EXACT_TOP_K: u32 = 8;
const EXACT_ROWS: u32 = 32;
/// Experts one of its threadgroups scores.
const SCORED_EXPERTS: u32 = 8;
/// Rows from which the combine runs a simdgroup for 256 columns.
const VECTOR_COMBINE_ROWS: u32 = 64;
const VECTOR_COMBINE_THREADS: u32 = 32;
/// Columns a gather or combine threadgroup copies.
const COPY_COLUMNS: u32 = 256;
/// Bytes of a `MoeTileDescriptor` and a `MoeTileCount`, and where the latter
/// holds the grids of the gate/up and down passes.
const TILE_BYTES: usize = 12;
const TILE_COUNT_BYTES: usize = 92;
const GATE_UP_GRID: usize = 8;
const DOWN_GRID: usize = 20;

/// `MoeRouteParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RouteParams {
    rows: u32,
    input_size: u32,
    experts: u32,
    top_k: u32,
}

/// `MoeExactRouteParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ExactRouteParams {
    rows: u32,
    input_size: u32,
    experts: u32,
    top_k: u32,
    gate_up_columns: u32,
    down_columns: u32,
}

/// `MoeGroupParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GroupParams {
    rows: u32,
    top_k: u32,
    tile_rows: u32,
    experts: u32,
    gate_up_columns: u32,
    down_columns: u32,
    streamed: u32,
    lanes: u32,
    chained: u32,
}

/// `MoeGatherParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GatherParams {
    input_size: u32,
    routes_per_row: u32,
}

/// `MoeGgufGateUpParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GateUpParams {
    input_size: u32,
    output_size: u32,
    experts: u32,
    gate_routed_format: u32,
    gate_shared_format: u32,
    up_routed_format: u32,
    up_shared_format: u32,
    floor_slots: u32,
    chunk_slots: u32,
    tiles: u32,
    input_rows: u32,
    routes_per_row: u32,
}

/// `MoeGgufExpertParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DownParams {
    input_size: u32,
    output_size: u32,
    experts: u32,
    routed_format: u32,
    shared_format: u32,
    floor_slots: u32,
    chunk_slots: u32,
    tiles: u32,
}

/// `MoeCombineParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CombineParams {
    rows: u32,
    hidden_size: u32,
    routes_per_row: u32,
}

/// The sizes of a step of `rows` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoePlan {
    pub rows: u32,
    /// Rows of the expert passes' tiles.
    pub tile_rows: u32,
    hidden: u32,
    expert_width: u32,
    experts: u32,
    top_k: u32,
    mode: RowMode,
}

impl MoePlan {
    pub fn new(dims: &Dimensions, rows: u32, mode: RowMode) -> Self {
        Self {
            rows,
            tile_rows: expert_tile_rows(rows * dims.experts_used, dims.experts),
            hidden: dims.hidden,
            expert_width: dims.expert_width,
            experts: dims.experts,
            top_k: dims.experts_used,
            mode,
        }
    }

    /// Whether the exact kernels run its passes. They have tiles of eight rows
    /// only and read their rows in place.
    fn exact(&self) -> bool {
        self.mode == RowMode::Independent && self.tile_rows == LANE_ROWS
    }

    /// Whether one kernel scores, selects and groups its routes.
    fn routes_at_once(&self) -> bool {
        self.exact()
            && self.experts == EXACT_EXPERTS
            && self.top_k <= EXACT_TOP_K
            && self.rows <= EXACT_ROWS
    }

    /// Routes of a row: its experts, then the shared one.
    pub fn routes_per_row(&self) -> u32 {
        self.top_k + SHARED
    }

    fn routes(&self) -> u32 {
        self.rows * self.routes_per_row()
    }

    /// Tiles the routes fill at most: the full ones and a partial one an
    /// expert, then the shared expert's.
    fn most_tiles(&self) -> u32 {
        let routed = self.rows * self.top_k;
        (routed / self.tile_rows + self.experts).min(routed) + self.rows.div_ceil(self.tile_rows)
    }

    /// Rows the tiles may touch, the last one's padding included.
    fn tiled_rows(&self) -> u32 {
        self.routes() + self.tile_rows - 1
    }
}

/// What the MoE blocks of one command graph share.
#[derive(Clone, Debug)]
pub struct MoeScratch {
    rows: u32,
    /// The experts of each row by falling score, then the shared one (whose id
    /// is the number of experts), and the weights of these routes.
    pub selected: Buffer,
    pub weights: Buffer,
    /// The row of the experts' outputs that holds each route's.
    pub route_rows: Buffer,
    pub expert_output: Buffer,
    grouped_routes: Buffer,
    tiles: Buffer,
    tile_count: Buffer,
    expert_slots: Buffer,
    /// The router's scores, until a gather writes the experts' inputs over
    /// them.
    grouped_input: Buffer,
    intermediate: Buffer,
    /// Zero between dispatches: the threadgroups of the exact route count up
    /// and reset.
    route_counter: Buffer,
    /// The slot of each expert: its own id, since all stay in memory.
    slot_table: Buffer,
    /// A factor for each expert's gate, up and down: 1, M6 stores none.
    scales: Buffer,
    /// The rows the combine adds to.
    zeros: Buffer,
}

impl MoeScratch {
    /// Scratch for steps of up to `rows` rows.
    pub fn new(device: &Device, dims: &Dimensions, rows: u32) -> Result<Self> {
        // Tiles grow at some row count, so that fewer rows may need more.
        let most = |size: fn(&MoePlan) -> u32| {
            let sizes = (1..=rows).map(|rows| size(&MoePlan::new(dims, rows, RowMode::Shared)));
            sizes.max().unwrap_or(0) as usize
        };
        let (routes, tiled) = (most(MoePlan::routes), most(MoePlan::tiled_rows));
        let (hidden, experts) = (dims.hidden as usize, dims.experts as usize);
        let private = |bytes: usize| device.buffer(bytes.max(16), Storage::Private);
        // Shared, so that tests can read them.
        let shared = |bytes: usize| device.buffer(bytes.max(16), Storage::Shared);
        let identity: Vec<u32> = (0..dims.experts).collect();
        let row_bytes = hidden * size_of::<u16>();
        let scores = rows as usize * experts * size_of::<f32>();
        Ok(Self {
            rows,
            selected: shared(routes * size_of::<u32>())?,
            weights: shared(routes * size_of::<f32>())?,
            route_rows: shared(routes * size_of::<u32>())?,
            expert_output: shared(routes * row_bytes)?,
            grouped_routes: private(routes * size_of::<u32>())?,
            tiles: private(most(MoePlan::most_tiles) * TILE_BYTES)?,
            tile_count: private(TILE_COUNT_BYTES)?,
            expert_slots: private(experts * size_of::<u32>())?,
            grouped_input: private((tiled * row_bytes).max(scores))?,
            intermediate: private(tiled * dims.expert_width as usize * size_of::<u16>())?,
            route_counter: device.buffer_with(&[0u32; 4])?,
            slot_table: device.buffer_with(&identity)?,
            scales: device.buffer_with(&vec![1f32; 3 * experts])?,
            zeros: device.buffer_with(&vec![0u16; rows as usize * hidden])?,
        })
    }

    fn check(&self, plan: &MoePlan) -> Result<()> {
        if plan.rows > self.rows {
            return Err(ModelError::Unsupported(
                "a MoE step over its scratch".into(),
            ));
        }
        Ok(())
    }
}

/// Selects each row's experts and weighs them, the shared one too.
pub fn moe_route(
    graph: &mut CommandGraph,
    plan: &MoePlan,
    weights: &MoeWeights,
    input: &Buffer,
    scratch: &MoeScratch,
) -> Result<()> {
    scratch.check(plan)?;
    if weights.shared_gate.dtype != TensorType::F32 {
        return Err(ModelError::Unsupported("a shared gate not in F32".into()));
    }
    if plan.routes_at_once() {
        graph.push(exact_route(plan, weights, input, scratch)?);
        return Ok(());
    }
    let scores = Target {
        buffer: &scratch.grouped_input,
        dtype: TensorType::F32,
        columns: plan.experts,
    };
    float_projection(graph, &weights.router, input, scores, plan.rows)?;
    graph.push(dispatch(
        PipelineKey::new("moe_route_select_f32"),
        vec![
            scratch.grouped_input.clone(),
            input.clone(),
            weights.shared_gate.buffer.clone(),
            scratch.selected.clone(),
            scratch.weights.clone(),
        ],
        &RouteParams {
            rows: plan.rows,
            input_size: plan.hidden,
            experts: plan.experts,
            top_k: plan.top_k,
        },
        Size3::linear(plan.rows),
        GROUP_THREADS,
    ));
    Ok(())
}

/// The routes of a step of exact passes, scored, selected and grouped.
fn exact_route(
    plan: &MoePlan,
    weights: &MoeWeights,
    input: &Buffer,
    scratch: &MoeScratch,
) -> Result<Dispatch> {
    let router = &weights.router;
    let from = match router.dtype {
        TensorType::F32 => "f32",
        TensorType::BF16 => "bf16",
        other => {
            let message = format!("a router in {}", other.name());
            return Err(ModelError::Unsupported(message));
        }
    };
    Ok(dispatch(
        PipelineKey::new(format!("moe_exact_route_{from}")),
        [
            input,
            &router.buffer,
            &weights.shared_gate.buffer,
            &scratch.grouped_input,
            &scratch.route_counter,
            &scratch.selected,
            &scratch.weights,
            &scratch.tiles,
            &scratch.tile_count,
            &scratch.grouped_routes,
            &scratch.route_rows,
        ]
        .map(Buffer::clone)
        .to_vec(),
        &ExactRouteParams {
            rows: plan.rows,
            input_size: plan.hidden,
            experts: plan.experts,
            top_k: plan.top_k,
            gate_up_columns: plan.expert_width / GATE_UP_COLUMNS,
            down_columns: plan.hidden / TILE_ROWS,
        },
        Size3::new(
            plan.experts / SCORED_EXPERTS,
            plan.rows.div_ceil(LANE_ROWS),
            1,
        ),
        EXACT_EXPERTS,
    ))
}

/// Every selected expert's output for the rows that chose it.
pub fn moe_experts(
    graph: &mut CommandGraph,
    plan: &MoePlan,
    weights: &MoeWeights,
    input: &Buffer,
    scratch: &MoeScratch,
) -> Result<()> {
    scratch.check(plan)?;
    if !plan.routes_at_once() {
        group(graph, plan, weights, scratch);
    }
    if !plan.exact() {
        gather(graph, plan, input, scratch);
    }
    gate_up(graph, plan, weights, input, scratch);
    down(graph, plan, weights, scratch);
    Ok(())
}

/// Sorts the routes by expert into tiles and sizes the experts' passes.
fn group(graph: &mut CommandGraph, plan: &MoePlan, weights: &MoeWeights, scratch: &MoeScratch) {
    // The exact kernels take whole columns.
    let split = plan.mode == RowMode::Shared
        && gate_up_formats(weights)
            .iter()
            .all(|f| f.splits_expert_columns(plan.tile_rows));
    let splits = if split { COLUMN_SPLITS } else { 1 };
    graph.push(dispatch(
        PipelineKey::new("moe_group_routes"),
        vec![
            scratch.selected.clone(),
            scratch.tiles.clone(),
            scratch.tile_count.clone(),
            scratch.grouped_routes.clone(),
            scratch.route_rows.clone(),
            scratch.slot_table.clone(),
            scratch.expert_slots.clone(),
        ],
        &GroupParams {
            rows: plan.rows,
            top_k: plan.top_k,
            tile_rows: plan.tile_rows,
            experts: plan.experts,
            gate_up_columns: plan.expert_width / GATE_UP_COLUMNS * splits,
            down_columns: plan.hidden / TILE_ROWS,
            streamed: 0,
            lanes: 0,
            chained: 0,
        },
        Size3::linear(1),
        GROUP_THREADS,
    ));
}

/// Copies each route's input row to its place in the tiles.
fn gather(graph: &mut CommandGraph, plan: &MoePlan, input: &Buffer, scratch: &MoeScratch) {
    graph.push(dispatch(
        PipelineKey::new("moe_gather_rows"),
        vec![
            input.clone(),
            scratch.grouped_routes.clone(),
            scratch.tiles.clone(),
            scratch.tile_count.clone(),
            scratch.grouped_input.clone(),
        ],
        &GatherParams {
            input_size: plan.hidden,
            routes_per_row: plan.routes_per_row(),
        },
        Size3::new(plan.most_tiles(), plan.hidden / COPY_COLUMNS, 1),
        GROUP_THREADS,
    ));
}

/// `up(x) * silu(gate(x))`, bf16.
fn gate_up(
    graph: &mut CommandGraph,
    plan: &MoePlan,
    weights: &MoeWeights,
    input: &Buffer,
    scratch: &MoeScratch,
) {
    let in_place = plan.exact();
    let formats = gate_up_formats(weights);
    let [gate_routed, gate_shared, up_routed, up_shared] = formats.map(|f| f.id);
    let mixed = (gate_routed, gate_shared) != (up_routed, up_shared);
    let suffix = if mixed { "_mixed" } else { "" };
    let rows = if in_place {
        input
    } else {
        &scratch.grouped_input
    };
    let mut buffers = vec![
        rows.clone(),
        scratch.tiles.clone(),
        scratch.tile_count.clone(),
    ];
    buffers.extend(bindings(&weights.shared.gate));
    buffers.extend(bindings(&weights.shared.up));
    buffers.extend([
        scratch.intermediate.clone(),
        scratch.slot_table.clone(),
        scratch.scales.clone(),
    ]);
    if in_place {
        buffers.push(scratch.grouped_routes.clone());
    }
    graph.push(expert_pass(
        format!("{}_gate_up{suffix}", kernels(plan)),
        &formats,
        buffers,
        &GateUpParams {
            input_size: plan.hidden,
            output_size: plan.expert_width,
            experts: plan.experts,
            gate_routed_format: gate_routed,
            gate_shared_format: gate_shared,
            up_routed_format: up_routed,
            up_shared_format: up_shared,
            floor_slots: plan.experts,
            chunk_slots: plan.experts,
            tiles: 0,
            input_rows: 0,
            routes_per_row: plan.routes_per_row(),
        },
        &weights.experts,
        scratch,
        GATE_UP_GRID,
    ));
}

/// The experts' outputs, bf16, in the order of the tiles' rows.
fn down(graph: &mut CommandGraph, plan: &MoePlan, weights: &MoeWeights, scratch: &MoeScratch) {
    let formats = [weights.experts.down.format, weights.shared.down.format];
    let mut buffers = vec![
        scratch.intermediate.clone(),
        scratch.tiles.clone(),
        scratch.tile_count.clone(),
    ];
    buffers.extend(bindings(&weights.shared.down));
    buffers.extend([
        scratch.expert_output.clone(),
        scratch.slot_table.clone(),
        scratch.scales.clone(),
    ]);
    graph.push(expert_pass(
        format!("{}_down", kernels(plan)),
        &formats,
        buffers,
        &DownParams {
            input_size: plan.expert_width,
            output_size: plan.hidden,
            experts: plan.experts,
            routed_format: formats[0].id,
            shared_format: formats[1].id,
            floor_slots: plan.experts,
            chunk_slots: plan.experts,
            tiles: 0,
        },
        &weights.experts,
        scratch,
        DOWN_GRID,
    ));
}

/// `output`: each row's expert outputs by their weights, summed.
pub fn moe_combine(
    graph: &mut CommandGraph,
    plan: &MoePlan,
    output: &Buffer,
    scratch: &MoeScratch,
) -> Result<()> {
    scratch.check(plan)?;
    let (name, threads) = if plan.rows >= VECTOR_COMBINE_ROWS {
        ("moe_combine_vec", VECTOR_COMBINE_THREADS)
    } else {
        ("moe_combine", GROUP_THREADS)
    };
    graph.push(dispatch(
        PipelineKey::new(name),
        vec![
            scratch.expert_output.clone(),
            scratch.route_rows.clone(),
            scratch.weights.clone(),
            scratch.zeros.clone(),
            output.clone(),
        ],
        &CombineParams {
            rows: plan.rows,
            hidden_size: plan.hidden,
            routes_per_row: plan.routes_per_row(),
        },
        Size3::new(plan.rows, plan.hidden / COPY_COLUMNS, 1),
        threads,
    ));
    Ok(())
}

/// A pass over the tiles of `experts` that the grouping counted: its grid lies
/// at `grid` in the tile count.
fn expert_pass<P: Copy>(
    name: String,
    formats: &[&QuantFormat],
    buffers: Vec<Buffer>,
    params: &P,
    experts: &MlpWeights,
    scratch: &MoeScratch,
    grid: usize,
) -> Dispatch {
    let parts = [&experts.gate, &experts.up, &experts.down];
    Dispatch {
        pipeline: PipelineKey::with_constants(name, pass_formats(formats)),
        buffers,
        params: Some(Dispatch::params_bytes(params)),
        addressed: parts.into_iter().flat_map(addressed).collect(),
        grid: Grid::Indirect {
            buffer: scratch.tile_count.clone(),
            offset: grid,
        },
        threads_per_group: Size3::linear(EXPERT_THREADS),
    }
}

/// The kernels of a plan's passes, by the start of their names. All run an
/// expert's last tile of one or two rows on a tile of its own; only the exact
/// ones, whose tiles have eight rows, give it the bits of a full one.
fn kernels(plan: &MoePlan) -> String {
    if plan.exact() {
        "moe_expert_gguf_exact".into()
    } else {
        format!("moe_expert_gguf_mma_m{}", plan.tile_rows)
    }
}

/// The formats of the gate then the up pass, the experts' before the shared one's.
fn gate_up_formats(weights: &MoeWeights) -> [&'static QuantFormat; 4] {
    let (experts, shared) = (&weights.experts, &weights.shared);
    [&experts.gate, &shared.gate, &experts.up, &shared.up].map(|p| p.format)
}

/// A pass's function constants: its formats, each once in ascending order, the
/// last one repeated.
fn pass_formats(formats: &[&QuantFormat]) -> Vec<u32> {
    let mut ids: Vec<u32> = formats.iter().map(|f| f.id).collect();
    ids.sort_unstable();
    ids.dedup();
    let last = ids[ids.len() - 1];
    ids.resize(formats.len(), last);
    ids
}

fn bindings(planes: &Planes) -> [Buffer; 3] {
    [
        planes.plane0.clone(),
        planes.plane1_slot(),
        planes.meta.clone(),
    ]
}

/// What a chunk of the experts' address table lists of a projection; the
/// metadata stands in for a second plane it lacks.
fn addressed(planes: &Planes) -> [Buffer; 3] {
    let plane1 = planes.plane1.as_ref().unwrap_or(&planes.meta);
    [planes.plane0.clone(), plane1.clone(), planes.meta.clone()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::dimensions::QWEN4_35B;

    #[test]
    fn pass_constants_are_the_distinct_formats_in_order() {
        let of = |types: &[TensorType]| {
            let formats: Vec<_> = types.iter().map(|&t| QuantFormat::of(t).unwrap()).collect();
            pass_formats(&formats)
        };
        use TensorType::{Q4_K, Q5_K, Q8_0};
        assert_eq!(of(&[Q4_K, Q8_0, Q4_K, Q8_0]), [0, 6, 6, 6]);
        assert_eq!(of(&[Q8_0, Q5_K]), [3, 6]);
        assert_eq!(of(&[Q8_0, Q8_0]), [6, 6]);
    }

    #[test]
    fn a_plan_bounds_the_tiles_of_its_routes() {
        // One row: eight experts of one row each and the shared one.
        let one = MoePlan::new(&QWEN4_35B, 1, RowMode::Shared);
        assert_eq!((one.tile_rows, one.routes(), one.most_tiles()), (8, 9, 9));
        // 64 rows: 16 full tiles, a partial one an expert, two shared ones.
        let many = MoePlan::new(&QWEN4_35B, 64, RowMode::Shared);
        assert_eq!((many.tile_rows, many.most_tiles()), (32, 16 + 256 + 2));
        assert_eq!(many.tiled_rows(), 64 * 9 + 31);
    }
}
