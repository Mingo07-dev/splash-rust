//! The Metal device, its command queue, the kernel library and the pipeline cache.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString, NSURL};
use objc2_metal::{
    MTLCommandQueue, MTLComputePipelineDescriptor, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunction, MTLFunctionConstantValues,
    MTLGPUFamily, MTLLibrary, MTLPipelineOption,
};

use crate::buffer::{Buffer, Plain, Storage};
use crate::error::{MetalError, Result};
use crate::gpu_cores::gpu_cores;
use crate::graph::PipelineKey;

/// The metallib `build.rs` compiled from `kernels/src`.
pub const BUILT_METALLIB: &str = env!("SPLASH_METALLIB");
/// The experts' MMA passes built to run every tile staged ([`PipelineKey::staged`]).
const STAGED_EXPERTS_METALLIB: &str = env!("SPLASH_STAGED_EXPERTS_METALLIB");
/// `kMoeStagedOnly`, of that build.
const STAGED_CONSTANT: usize = 6;

pub(crate) type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// What the device offers, as the kernels' dispatch choices need it.
#[derive(Clone, Debug)]
pub struct Capabilities {
    pub name: String,
    /// Apple7 (M1) or Apple8 (M2): the simdgroup paths of the paperniuk fork.
    pub apple7: bool,
    pub apple8: bool,
    /// Apple9 (M3 and later).
    pub apple9: bool,
    pub metal4: bool,
    pub unified_memory: bool,
    /// The working set Metal recommends staying under, in bytes.
    pub recommended_working_set: u64,
    pub max_buffer_length: usize,
    /// GPU cores, 0 if the system does not tell.
    pub gpu_cores: u32,
}

/// The default Metal device with one command queue and the kernel library.
pub struct Device {
    raw: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    staged_experts: Retained<ProtocolObject<dyn MTLLibrary>>,
    library_path: PathBuf,
    pipelines: Mutex<HashMap<PipelineKey, Pipeline>>,
    capabilities: Capabilities,
}

impl Device {
    /// The system's default device with the metallib built by this crate.
    pub fn new() -> Result<Self> {
        Self::with_library(Path::new(BUILT_METALLIB))
    }

    /// The system's default device with the metallib at `path`.
    pub fn with_library(path: &Path) -> Result<Self> {
        let raw = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let queue = raw.newCommandQueue().ok_or(MetalError::NoCommandQueue)?;
        let library = load_library(&raw, path)?;
        let staged_experts = load_library(&raw, Path::new(STAGED_EXPERTS_METALLIB))?;
        let capabilities = capabilities_of(&raw);
        Ok(Self {
            raw,
            queue,
            library,
            staged_experts,
            library_path: path.to_path_buf(),
            pipelines: Mutex::new(HashMap::new()),
            capabilities,
        })
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.raw
    }

    pub fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    pub fn library_path(&self) -> &Path {
        &self.library_path
    }

    /// Bytes the device has allocated in all.
    pub fn allocated_size(&self) -> usize {
        self.raw.currentAllocatedSize()
    }

    /// Names of every kernel function in the library.
    pub fn function_names(&self) -> Vec<String> {
        self.library
            .functionNames()
            .iter()
            .map(|name| name.to_string())
            .collect()
    }

    /// A new buffer of `bytes` bytes, zeroed for shared storage.
    pub fn buffer(&self, bytes: usize, storage: Storage) -> Result<Buffer> {
        Buffer::allocate(&self.raw, bytes, storage)
    }

    /// A new shared buffer holding `values`.
    pub fn buffer_with<T: Plain>(&self, values: &[T]) -> Result<Buffer> {
        let buffer = self.buffer(std::mem::size_of_val(values), Storage::Shared)?;
        buffer.write(values)?;
        Ok(buffer)
    }

    /// The pipeline for `key` that takes groups of `threads` threads if the
    /// device can run them, built once and cached.
    pub(crate) fn pipeline(&self, key: &PipelineKey, threads: usize) -> Result<Pipeline> {
        let mut pipelines = self.pipelines.lock().expect("pipeline cache poisoned");
        let takes = |pipeline: &Pipeline| pipeline.maxTotalThreadsPerThreadgroup() >= threads;
        if let Some(pipeline) = pipelines.get(key).filter(|p| takes(p)) {
            return Ok(pipeline.clone());
        }
        let function = self.function(key)?;
        let failed = |error: Retained<NSError>| MetalError::Pipeline {
            name: key.name.clone(),
            message: error.localizedDescription().to_string(),
        };
        let mut pipeline = self
            .raw
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(failed)?;
        // The compiler may give a thread so many registers that fewer threads
        // fit in a group (576 of a sampling kernel's 1024 on an M1 Max).
        if !takes(&pipeline) && threads <= self.raw.maxThreadsPerThreadgroup().width {
            let descriptor = MTLComputePipelineDescriptor::new();
            descriptor.setComputeFunction(Some(&function));
            descriptor.setMaxTotalThreadsPerThreadgroup(threads);
            pipeline = self
                .raw
                .newComputePipelineStateWithDescriptor_options_reflection_error(
                    &descriptor,
                    MTLPipelineOption::None,
                    None,
                )
                .map_err(failed)?;
        }
        pipelines.insert(key.clone(), pipeline.clone());
        Ok(pipeline)
    }

    /// Number of pipelines built so far.
    pub fn cached_pipelines(&self) -> usize {
        self.pipelines
            .lock()
            .expect("pipeline cache poisoned")
            .len()
    }

    fn function(&self, key: &PipelineKey) -> Result<Retained<ProtocolObject<dyn MTLFunction>>> {
        let name = NSString::from_str(&key.name);
        let library = if key.staged {
            &self.staged_experts
        } else {
            &self.library
        };
        if key.constants.is_empty() {
            return library
                .newFunctionWithName(&name)
                .ok_or_else(|| MetalError::Function {
                    name: key.name.clone(),
                    message: "not in the library".into(),
                });
        }
        let values = MTLFunctionConstantValues::new();
        for (index, value) in key.constants.iter().enumerate() {
            // SAFETY: `value` points to a live u32, matching MTLDataType::UInt.
            unsafe {
                values.setConstantValue_type_atIndex(
                    NonNull::from(value).cast(),
                    MTLDataType::UInt,
                    index,
                );
            }
        }
        if key.staged {
            let on = true;
            // SAFETY: `on` is a live bool, matching MTLDataType::Bool.
            unsafe {
                values.setConstantValue_type_atIndex(
                    NonNull::from(&on).cast(),
                    MTLDataType::Bool,
                    STAGED_CONSTANT,
                );
            }
        }
        library
            .newFunctionWithName_constantValues_error(&name, &values)
            .map_err(|error| MetalError::Function {
                name: key.name.clone(),
                message: error.localizedDescription().to_string(),
            })
    }
}

fn load_library(
    device: &ProtocolObject<dyn MTLDevice>,
    path: &Path,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    let load_error = |message: String| MetalError::LibraryLoad {
        path: path.display().to_string(),
        message,
    };
    let url = NSURL::from_file_path(path).ok_or_else(|| load_error("invalid path".into()))?;
    device
        .newLibraryWithURL_error(&url)
        .map_err(|error| load_error(error.localizedDescription().to_string()))
}

fn capabilities_of(device: &ProtocolObject<dyn MTLDevice>) -> Capabilities {
    Capabilities {
        name: device.name().to_string(),
        apple7: device.supportsFamily(MTLGPUFamily::Apple7),
        apple8: device.supportsFamily(MTLGPUFamily::Apple8),
        apple9: device.supportsFamily(MTLGPUFamily::Apple9),
        metal4: device.supportsFamily(MTLGPUFamily::Metal4),
        unified_memory: device.hasUnifiedMemory(),
        recommended_working_set: device.recommendedMaxWorkingSetSize(),
        max_buffer_length: device.maxBufferLength(),
        gpu_cores: gpu_cores(device.registryID()).unwrap_or(0),
    }
}
