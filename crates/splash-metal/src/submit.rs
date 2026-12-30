//! Encoding a command graph into Metal command buffers, submitting it and waiting.

use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDispatchType, MTLResourceUsage, MTLSize,
};

use crate::buffer::Buffer;
use crate::device::{Device, Pipeline};
use crate::error::{MetalError, Result};
use crate::graph::{CommandGraph, Dispatch, Grid, Size3, values_bytes};

/// Metal's limit of buffer bind points per stage.
const MAX_BIND_INDEX: usize = 31;
/// Addresses in the 4 KiB that Metal copies inline.
const MAX_ADDRESSES: usize = 4096 / size_of::<u64>();
/// Parts of a command that may still be given up that the GPU has at a time:
/// enough for it not to wait for the next.
const PARTS_AHEAD: usize = 3;
/// Bytes of an indirect threadgroup grid (three u32).
const INDIRECT_GRID_BYTES: usize = 12;

/// How a command is split and supervised.
#[derive(Clone, Copy, Debug)]
pub struct SubmitOptions {
    /// The most dispatches of a Metal command buffer, which
    /// [`CommandGraph::cut`] may end before. Each part is committed as soon as it is
    /// encoded, so the GPU starts while the rest is encoded, and no single command
    /// buffer outgrows what a bounded part of the model's work needs.
    pub dispatches_per_buffer: usize,
    /// A command that has not completed after being waited for this long fails
    /// (splash-m1's `supervision::kCommandTimeout`).
    pub timeout: Duration,
}

impl Default for SubmitOptions {
    fn default() -> Self {
        Self {
            dispatches_per_buffer: 256,
            timeout: Duration::from_secs(120),
        }
    }
}

/// What a completed command took.
#[derive(Clone, Copy, Debug, Default)]
pub struct CommandReport {
    pub command_buffers: usize,
    /// Sum over its command buffers of GPU end minus GPU start.
    pub gpu_time: Duration,
    /// The longest single command buffer on the GPU.
    pub longest_buffer: Duration,
    /// From before the first commit until it was waited for, on the host clock.
    pub wall_time: Duration,
}

/// A command buffer the GPU has been given.
struct Part {
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    completion: Completion,
}

impl Device {
    /// Runs `graph` with the default options and waits for it.
    pub fn run(&self, graph: &CommandGraph) -> Result<CommandReport> {
        self.submit(graph, SubmitOptions::default())
    }

    /// Encodes `graph`, commits it in parts of up to
    /// `options.dispatches_per_buffer` dispatches, cut where the graph is, and
    /// waits for the last part; fails if any part failed or the command timed
    /// out. Buffers stay alive until the GPU is done with them.
    pub fn submit(&self, graph: &CommandGraph, options: SubmitOptions) -> Result<CommandReport> {
        let mut command = Committed::new(options);
        self.commit(graph, options, &mut command, |_| Ok(true))?;
        command.wait()
    }

    /// Like [`Self::submit`], without waiting: a command started while another
    /// runs is ready when that one ends. They run in the order of their starts.
    pub fn start(&self, graph: CommandGraph, options: SubmitOptions) -> Result<Running> {
        let mut command = Committed::new(options);
        self.commit(&graph, options, &mut command, |_| Ok(true))?;
        Ok(Running::new(command, graph))
    }

    /// As [`Self::start`], for a command that takes long: the GPU gets its parts
    /// only shortly before it is ready for them, and this returns with the last
    /// one's commit. Once one finds the command `cancelled`, it and those after
    /// it never run, and `None` is returned when the GPU is done with the others.
    pub fn start_unless(
        &self,
        graph: CommandGraph,
        options: SubmitOptions,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Running>> {
        let mut command = Committed::new(options);
        let whole = self.commit(&graph, options, &mut command, |command| {
            command.wait_until_few_run()?;
            Ok(!cancelled())
        });
        let running = Running::new(command, graph);
        // Dropping it otherwise waits for the parts that run.
        Ok(whole?.then_some(running))
    }

    /// Encodes `graph` and commits it part by part into `command`, as long as
    /// `goes_on` says so before each; returns whether that was to the end.
    fn commit(
        &self,
        graph: &CommandGraph,
        options: SubmitOptions,
        command: &mut Committed,
        goes_on: impl Fn(&Committed) -> Result<bool>,
    ) -> Result<bool> {
        let pipelines = self.prepare(graph)?;
        for part in graph.parts(options.dispatches_per_buffer.max(1)) {
            if !goes_on(command)? {
                return Ok(false);
            }
            self.residency().used();
            let committed = autoreleasepool(|_| self.encode(graph, part, &pipelines))?;
            command.parts.push(committed);
        }
        Ok(true)
    }

    /// Checks every dispatch and resolves its pipeline before anything is encoded.
    pub(crate) fn prepare(&self, graph: &CommandGraph) -> Result<Vec<Pipeline>> {
        graph
            .dispatches()
            .iter()
            .enumerate()
            .map(|(index, dispatch)| {
                let pipeline = self.pipeline(&dispatch.pipeline, group_threads(dispatch))?;
                check_dispatch(dispatch, &pipeline).map_err(|message| {
                    MetalError::InvalidDispatch {
                        index,
                        name: dispatch.pipeline.name.clone(),
                        message,
                    }
                })?;
                Ok(pipeline)
            })
            .collect()
    }

    /// Encodes the dispatches of `part`, of the graph's `pipelines`, into one
    /// command buffer, for which it makes the reached buffers resident, and
    /// commits it.
    fn encode(
        &self,
        graph: &CommandGraph,
        part: Range<usize>,
        pipelines: &[Pipeline],
    ) -> Result<Part> {
        let command = self.queue.commandBuffer().ok_or(MetalError::Encoding)?;
        let dispatches = &graph.dispatches()[part.clone()];
        // Metal itself orders the dispatches of a serial encoder.
        let concurrent = part.clone().any(|index| graph.runs_beside(index));
        let encoder = if concurrent {
            command.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        } else {
            command.computeCommandEncoder()
        };
        let encoder = encoder.ok_or(MetalError::Encoding)?;
        let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
        let addressed = dispatches.iter().flat_map(|d| &d.addressed);
        for buffer in graph.reached().iter().chain(addressed) {
            encoder.useResource_usage(ProtocolObject::from_ref(buffer.raw()), usage);
        }
        for (index, dispatch) in part.zip(dispatches) {
            if concurrent && !graph.runs_beside(index) {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            encode_dispatch(&encoder, dispatch, &pipelines[index]);
        }
        encoder.endEncoding();
        let completion = Completion::new();
        completion.attach(&command);
        command.commit();
        Ok(Part {
            command,
            completion,
        })
    }
}

/// The parts of a graph committed so far.
struct Committed {
    parts: Vec<Part>,
    started: Instant,
    timeout: Duration,
}

impl Committed {
    fn new(options: SubmitOptions) -> Self {
        Self {
            parts: Vec::new(),
            started: Instant::now(),
            timeout: options.timeout,
        }
    }

    /// Waits until the GPU has fewer than [`PARTS_AHEAD`] of them left.
    fn wait_until_few_run(&self) -> Result<()> {
        let Some(last) = self.parts.len().checked_sub(PARTS_AHEAD) else {
            return Ok(());
        };
        self.parts[last].completion.wait(self.timeout)
    }

    fn wait(self) -> Result<CommandReport> {
        let Some(last) = self.parts.last() else {
            return Ok(CommandReport::default());
        };
        last.completion.wait(self.timeout)?;
        report(&self.parts, self.started.elapsed())
    }
}

/// A command the GPU has been given by [`Device::start`]. Dropping it waits for
/// it too, but leaves out whether it failed.
#[must_use = "only waiting tells whether the command failed"]
pub struct Running {
    /// Until it is waited for.
    command: Option<Committed>,
    /// Keeps the buffers alive while the command runs.
    _graph: CommandGraph,
}

impl Running {
    fn new(command: Committed, graph: CommandGraph) -> Self {
        Self {
            command: Some(command),
            _graph: graph,
        }
    }

    /// Waits for the command; fails if it did, or if it takes longer than its
    /// options allow.
    pub fn wait(mut self) -> Result<CommandReport> {
        let command = self.command.take();
        command.map_or_else(|| Ok(CommandReport::default()), Committed::wait)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if let Some(command) = self.command.take() {
            let _ = command.wait();
        }
    }
}

/// Threads of one of the dispatch's groups.
fn group_threads(dispatch: &Dispatch) -> usize {
    let threads = &dispatch.threads_per_group;
    threads.x as usize * threads.y as usize * threads.z as usize
}

fn check_dispatch(
    dispatch: &Dispatch,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
) -> std::result::Result<(), String> {
    let slots = dispatch.buffers.len()
        + usize::from(dispatch.params.is_some())
        + usize::from(!dispatch.addressed.is_empty());
    if slots > MAX_BIND_INDEX {
        return Err(format!("{slots} bind slots, at most {MAX_BIND_INDEX}"));
    }
    let addresses = dispatch.addressed.len();
    if addresses > MAX_ADDRESSES {
        return Err(format!("{addresses} addresses, at most {MAX_ADDRESSES}"));
    }
    let total = group_threads(dispatch);
    let limit = pipeline.maxTotalThreadsPerThreadgroup();
    if total == 0 || total > limit {
        return Err(format!(
            "{total} threads per threadgroup, pipeline allows 1..={limit}"
        ));
    }
    if let Grid::Indirect { buffer, offset } = &dispatch.grid
        && (!offset.is_multiple_of(4) || offset + INDIRECT_GRID_BYTES > buffer.len())
    {
        return Err(format!(
            "indirect grid at {offset} needs 12 aligned bytes in a {}-byte view",
            buffer.len()
        ));
    }
    Ok(())
}

pub(crate) fn encode_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    dispatch: &Dispatch,
    pipeline: &Pipeline,
) {
    encoder.setComputePipelineState(pipeline);
    for (index, buffer) in dispatch.buffers.iter().enumerate() {
        // SAFETY: the view lies within its allocation, which the command buffer retains
        // (retained references) until it completes; index < 31 (checked).
        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer.raw()), buffer.offset(), index) };
    }
    let mut index = dispatch.buffers.len();
    if let Some(params) = &dispatch.params {
        set_bytes(encoder, params, index);
        index += 1;
    }
    if !dispatch.addressed.is_empty() {
        let addresses: Vec<u64> = dispatch.addressed.iter().map(Buffer::gpu_address).collect();
        set_bytes(encoder, &values_bytes(&addresses), index);
    }
    let threads = mtl_size(dispatch.threads_per_group);
    match &dispatch.grid {
        Grid::Threadgroups(groups) => {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(mtl_size(*groups), threads);
        }
        Grid::Indirect { buffer, offset } => {
            // SAFETY: 12 aligned bytes at `offset` lie within the view (checked).
            unsafe {
                encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    buffer.raw(),
                    buffer.offset() + offset,
                    threads,
                );
            }
        }
    }
}

/// Binds a copy of `bytes` at `index`, which [`check_dispatch`] keeps under 31.
fn set_bytes(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, bytes: &[u8], index: usize) {
    let start = NonNull::new(bytes.as_ptr().cast_mut())
        .unwrap_or(NonNull::dangling())
        .cast();
    // SAFETY: Metal copies the bytes during the call; index < 31 (checked).
    unsafe { encoder.setBytes_length_atIndex(start, bytes.len(), index) };
}

fn mtl_size(size: Size3) -> MTLSize {
    MTLSize {
        width: size.x as usize,
        height: size.y as usize,
        depth: size.z as usize,
    }
}

/// A flag the GPU raises when a command buffer completes.
struct Completion(Arc<(Mutex<bool>, Condvar)>);

impl Completion {
    fn new() -> Self {
        Self(Arc::new((Mutex::new(false), Condvar::new())))
    }

    /// Raises the flag when `command` completes; call before it is committed.
    fn attach(&self, command: &ProtocolObject<dyn MTLCommandBuffer>) {
        let signal = Arc::clone(&self.0);
        let handler = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            let (finished, condvar) = &*signal;
            *finished.lock().expect("completion flag poisoned") = true;
            condvar.notify_all();
        });
        // SAFETY: Metal copies the block; it is added before commit as Metal requires.
        unsafe { command.addCompletedHandler(RcBlock::as_ptr(&handler)) };
    }

    /// Waits until the flag is raised or `timeout` passes.
    fn wait(&self, timeout: Duration) -> Result<()> {
        let (finished, condvar) = &*self.0;
        let guard = finished.lock().expect("completion flag poisoned");
        let (_guard, result) = condvar
            .wait_timeout_while(guard, timeout, |finished| !*finished)
            .expect("completion flag poisoned");
        if result.timed_out() {
            return Err(MetalError::Timeout(timeout));
        }
        Ok(())
    }
}

fn report(parts: &[Part], wall_time: Duration) -> Result<CommandReport> {
    let mut gpu_time = Duration::ZERO;
    let mut longest_buffer = Duration::ZERO;
    for Part { command, .. } in parts {
        // Earlier parts ran before the last on the same queue, but their completion
        // handlers may lag: wait for each (immediate when done).
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let message = command
                .error()
                .map(|error| error.localizedDescription().to_string())
                .unwrap_or_else(|| format!("status {:?}", command.status()));
            return Err(MetalError::Command(message));
        }
        let seconds = (command.GPUEndTime() - command.GPUStartTime()).max(0.0);
        let elapsed = Duration::from_secs_f64(seconds);
        gpu_time += elapsed;
        longest_buffer = longest_buffer.max(elapsed);
    }
    Ok(CommandReport {
        command_buffers: parts.len(),
        gpu_time,
        longest_buffer,
        wall_time,
    })
}
