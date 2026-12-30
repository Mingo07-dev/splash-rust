//! Keeping a device's buffers wired between its commands. Without this macOS
//! lets go of them within seconds, or sooner when memory is short, and the
//! next command waits until they are wired again.
//!
//! After paperniuk/splash tag 1.9.1-m1.1 (353ce8f3), runtime/metal/Residency.hpp
//! (Apache-2.0; see NOTICE). Changes: rewritten in Rust with a thread of its
//! own; small buffers stay out of the set; memory pressure is not asked for.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLDevice, MTLLibrary, MTLResidencySet, MTLResidencySetDescriptor, MTLResourceOptions, MTLSize,
};

use crate::device::Pipeline;
use crate::error::{MetalError, Result};

/// The kernel [`Kick`] runs.
const KICK_KERNEL: &str = "residency_kick";

/// Smaller buffers, such as those a step makes for itself, are wired in no time.
const LEAST_BYTES: usize = 1 << 20;
/// How often residency is asked for: a request holds for about two seconds.
const BEAT: Duration = Duration::from_millis(500);
/// How long the buffers stay wired after the last command.
const KEEP_ALIVE: Duration = Duration::from_secs(600);
/// Near the working set's limit the beats rest for this long after a command:
/// asking for everything would take from it what it needs.
const QUIET: Duration = Duration::from_secs(1);
/// Free bytes of the working set at which it is near its limit, if at least
/// three quarters are taken.
const LEAST_FREE: u64 = 8 << 30;

/// The set of a device's large buffers, resident from its first command until
/// [`KEEP_ALIVE`] after its last one.
pub(crate) struct Residency {
    shared: Arc<Shared>,
    beats: Option<JoinHandle<()>>,
}

/// What the buffers and the beats' thread have of it.
pub(crate) struct Shared {
    set: Mutex<Set>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    kick: Kick,
    keep_alive: Duration,
    state: Mutex<State>,
    changed: Condvar,
}

struct Set(Retained<ProtocolObject<dyn MTLResidencySet>>);

// SAFETY: a residency set may be used from any thread; the mutex around it
// keeps two from using it at once.
unsafe impl Send for Set {}

// SAFETY: devices, queues, pipelines and buffers may be used from any thread;
// the set has a mutex.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

struct State {
    used: Instant,
    held: bool,
    stopped: bool,
}

/// The GPU operation at which Metal applies the end of residency.
struct Kick {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Pipeline,
    target: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Residency {
    pub fn new(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        library: &ProtocolObject<dyn MTLLibrary>,
    ) -> Result<Self> {
        Self::keeping(device, library, KEEP_ALIVE)
    }

    fn keeping(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        library: &ProtocolObject<dyn MTLLibrary>,
        keep_alive: Duration,
    ) -> Result<Self> {
        let failed = |message: String| MetalError::Residency(message);
        let set = device
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .map_err(|error| failed(error.localizedDescription().to_string()))?;
        let shared = Arc::new(Shared {
            set: Mutex::new(Set(set)),
            device: device.clone(),
            kick: Kick::new(device, library)?,
            keep_alive,
            state: Mutex::new(State {
                used: Instant::now(),
                held: false,
                stopped: false,
            }),
            changed: Condvar::new(),
        });
        let beating = Arc::clone(&shared);
        let beats = std::thread::Builder::new()
            .name("splash-residency".into())
            .spawn(move || beating.beat())
            .map_err(|error| failed(error.to_string()))?;
        Ok(Self {
            shared,
            beats: Some(beats),
        })
    }

    /// Marks a command's start or end: from now on the buffers are held.
    pub fn used(&self) {
        let mut state = self.shared.state();
        state.used = Instant::now();
        if !state.held {
            state.held = true;
            self.shared.changed.notify_all();
        }
    }

    /// The set, if a buffer of `bytes` bytes belongs in it.
    pub fn set_for(&self, bytes: usize) -> Option<&Arc<Shared>> {
        (bytes >= LEAST_BYTES).then_some(&self.shared)
    }
}

impl Drop for Residency {
    fn drop(&mut self) {
        self.shared.state().stopped = true;
        self.shared.changed.notify_all();
        if let Some(beats) = self.beats.take() {
            let _ = beats.join();
        }
    }
}

impl Shared {
    pub fn add(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        let set = self.set();
        set.0.addAllocation(ProtocolObject::from_ref(buffer));
        set.0.commit();
    }

    pub fn remove(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        let set = self.set();
        set.0.removeAllocation(ProtocolObject::from_ref(buffer));
        set.0.commit();
    }

    fn set(&self) -> MutexGuard<'_, Set> {
        self.set.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Asks for residency every [`BEAT`] while the buffers are held; until the
    /// device is dropped.
    fn beat(&self) {
        let mut state = self.state();
        while !state.stopped {
            if !state.held {
                let woken = self.changed.wait(state);
                state = woken.unwrap_or_else(PoisonError::into_inner);
                // At once, whatever is left: a command is about to run.
                if state.held {
                    drop(state);
                    self.request();
                    state = self.state();
                }
                continue;
            }
            let waited = self.changed.wait_timeout(state, BEAT.min(self.keep_alive));
            state = waited.unwrap_or_else(PoisonError::into_inner).0;
            if state.stopped {
                break;
            }
            let idle = state.used.elapsed();
            state.held = idle < self.keep_alive;
            let held = state.held;
            drop(state);
            if !held {
                self.end();
            } else if idle >= QUIET || !self.near_limit() {
                self.request();
            }
            state = self.state();
        }
        let held = state.held;
        drop(state);
        if held {
            // Metal applies it at the process's next command, or frees the
            // set at its exit.
            self.set().0.endResidency();
        }
    }

    fn request(&self) {
        autoreleasepool(|_| self.set().0.requestResidency());
    }

    fn end(&self) {
        autoreleasepool(|_| {
            self.set().0.endResidency();
            self.kick.run();
        });
    }

    fn near_limit(&self) -> bool {
        near_limit(
            self.device.currentAllocatedSize() as u64,
            self.device.recommendedMaxWorkingSetSize(),
        )
    }
}

fn near_limit(allocated: u64, working_set: u64) -> bool {
    working_set.saturating_sub(allocated) <= LEAST_FREE && allocated >= working_set / 4 * 3
}

impl Kick {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
    ) -> Result<Self> {
        let bytes = size_of::<u32>();
        let function = library
            .newFunctionWithName(&NSString::from_str(KICK_KERNEL))
            .ok_or_else(|| MetalError::Function {
                name: KICK_KERNEL.into(),
                message: "not in the library".into(),
            })?;
        Ok(Self {
            queue: device.newCommandQueue().ok_or(MetalError::NoCommandQueue)?,
            pipeline: device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|error| MetalError::Pipeline {
                    name: KICK_KERNEL.into(),
                    message: error.localizedDescription().to_string(),
                })?,
            target: device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
                .ok_or(MetalError::Allocation { bytes })?,
        })
    }

    /// Without waiting. A command that cannot be made leaves the end to the
    /// next one.
    fn run(&self) {
        let Some(command) = self.queue.commandBuffer() else {
            return;
        };
        let Some(encoder) = command.computeCommandEncoder() else {
            return;
        };
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: the kernel writes one word, which the buffer holds.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&self.target), 0, 0) };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(one, one);
        encoder.endEncoding();
        command.commit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Storage};

    fn residency(device: &Device, keep_alive: Duration) -> Residency {
        Residency::keeping(device.raw(), device.library(), keep_alive).unwrap()
    }

    fn held(residency: &Residency) -> bool {
        residency.shared.state().held
    }

    #[test]
    fn large_buffers_are_in_the_devices_set_while_they_live() {
        let device = Device::new().unwrap();
        let count = || device.residency().shared.set().0.allocationCount();
        let before = count();
        let small = device.buffer(LEAST_BYTES - 1, Storage::Shared).unwrap();
        assert_eq!(count(), before);
        let large = device.buffer(LEAST_BYTES, Storage::Private).unwrap();
        let view = large.view(16, 16).unwrap();
        assert_eq!(count(), before + 1);
        drop((small, large));
        assert_eq!(count(), before + 1, "a view keeps it");
        drop(view);
        assert_eq!(count(), before);
    }

    #[test]
    fn a_buffer_outlives_its_device() {
        let device = Device::new().unwrap();
        let large = device.buffer(LEAST_BYTES, Storage::Shared).unwrap();
        drop(device);
        large.write(&[1u32]).unwrap();
        drop(large);
    }

    #[test]
    fn residency_ends_after_the_last_use_and_starts_with_the_next() {
        let device = Device::new().unwrap();
        let residency = residency(&device, Duration::from_millis(40));
        assert!(!held(&residency));
        for _ in 0..2 {
            residency.used();
            assert!(held(&residency));
            let started = Instant::now();
            while held(&residency) {
                assert!(started.elapsed() < Duration::from_secs(10), "never ended");
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(started.elapsed() >= Duration::from_millis(30));
        }
    }

    #[test]
    fn near_the_limit_is_little_free_of_a_mostly_taken_set() {
        const GIB: u64 = 1 << 30;
        assert!(!near_limit(38 * GIB, 52 * GIB));
        assert!(near_limit(44 * GIB, 52 * GIB));
        // Little is free, but most of it is not ours.
        assert!(!near_limit(6 * GIB, 12 * GIB));
        assert!(near_limit(60 * GIB, 52 * GIB));
    }
}
