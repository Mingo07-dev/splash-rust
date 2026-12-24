//! How long each dispatch of a graph holds the GPU.

use std::time::Duration;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePassDescriptor, MTLCounterSampleBuffer, MTLCounterSampleBufferDescriptor,
    MTLCounterSamplingPoint, MTLCounterSet, MTLDevice, MTLResourceUsage, MTLStorageMode,
};

use crate::device::{Device, Pipeline};
use crate::error::{MetalError, Result};
use crate::graph::CommandGraph;
use crate::submit::encode_dispatch;

/// Dispatches of a command buffer: Metal's 32 KiB of samples hold 2048 pairs.
const PROFILED_DISPATCHES: usize = 1024;

type Samples = Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>;

impl Device {
    /// Runs `graph` with an encoder a dispatch, and returns what each took on
    /// the GPU. The encoders themselves add to the whole, which so takes longer
    /// than [`Device::run`]'s.
    pub fn profile(&self, graph: &CommandGraph) -> Result<Vec<Duration>> {
        let pipelines = self.prepare(graph)?;
        let mut times = Vec::with_capacity(graph.len());
        for first in (0..graph.len()).step_by(PROFILED_DISPATCHES) {
            let last = graph.len().min(first + PROFILED_DISPATCHES);
            let part = autoreleasepool(|_| self.profile_part(graph, &pipelines, first..last))?;
            times.extend(part);
        }
        Ok(times)
    }

    fn profile_part(
        &self,
        graph: &CommandGraph,
        pipelines: &[Pipeline],
        part: std::ops::Range<usize>,
    ) -> Result<Vec<Duration>> {
        let samples = self.timestamps(2 * part.len())?;
        let command = self.queue.commandBuffer().ok_or(MetalError::Encoding)?;
        let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
        for (slot, index) in part.clone().enumerate() {
            let pass = MTLComputePassDescriptor::computePassDescriptor();
            // SAFETY: the pass has an attachment 0, and `samples` two samples a dispatch.
            unsafe {
                let attachment = pass.sampleBufferAttachments().objectAtIndexedSubscript(0);
                attachment.setSampleBuffer(Some(&samples));
                attachment.setStartOfEncoderSampleIndex(2 * slot);
                attachment.setEndOfEncoderSampleIndex(2 * slot + 1);
            }
            let encoder = command.computeCommandEncoderWithDescriptor(&pass);
            let encoder = encoder.ok_or(MetalError::Encoding)?;
            let dispatch = &graph.dispatches()[index];
            for buffer in graph.reached().iter().chain(&dispatch.addressed) {
                encoder.useResource_usage(ProtocolObject::from_ref(buffer.raw()), usage);
            }
            encode_dispatch(&encoder, dispatch, &pipelines[index]);
            encoder.endEncoding();
        }
        command.commit();
        command.waitUntilCompleted();
        if let Some(error) = command.error() {
            return Err(MetalError::Command(
                error.localizedDescription().to_string(),
            ));
        }
        // SAFETY: the range is the whole of `samples`.
        let bytes = unsafe { samples.resolveCounterRange(NSRange::new(0, 2 * part.len())) };
        let bytes = bytes.ok_or(MetalError::Encoding)?.to_vec();
        let stamps: Vec<u64> = bytes
            .as_chunks()
            .0
            .iter()
            .map(|&stamp| u64::from_ne_bytes(stamp))
            .collect();
        // Apple's GPUs count nanoseconds.
        let pairs = stamps.as_chunks::<2>().0;
        let time = |[start, end]: &[u64; 2]| Duration::from_nanos(end.saturating_sub(*start));
        Ok(pairs.iter().map(time).collect())
    }

    /// Room for `count` GPU timestamps.
    fn timestamps(&self, count: usize) -> Result<Samples> {
        let unsupported = |message: &str| MetalError::Command(message.into());
        let device = self.raw();
        if !device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
            return Err(unsupported("the GPU tells no times of encoders"));
        }
        let sets = device.counterSets().map(|sets| sets.to_vec());
        let set = sets
            .into_iter()
            .flatten()
            .find(|set| set.name().to_string() == "timestamp");
        let set = set.ok_or_else(|| unsupported("the GPU has no timestamps"))?;
        let descriptor = MTLCounterSampleBufferDescriptor::new();
        descriptor.setCounterSet(Some(&set));
        descriptor.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: at most 2 * PROFILED_DISPATCHES, which Metal's limit holds.
        unsafe { descriptor.setSampleCount(count) };
        let samples = device.newCounterSampleBufferWithDescriptor_error(&descriptor);
        samples.map_err(|error| unsupported(&error.localizedDescription().to_string()))
    }
}
