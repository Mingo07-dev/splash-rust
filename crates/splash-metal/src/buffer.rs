//! Device buffers and views of them.

use std::ptr::NonNull;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResource, MTLResourceOptions};

use crate::error::{MetalError, Result};
use crate::residency::{Residency, Shared};

/// Where a buffer's memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// CPU and GPU both reach it (unified memory).
    Shared,
    /// Only the GPU reaches it.
    Private,
}

impl Storage {
    fn options(self) -> MTLResourceOptions {
        match self {
            Storage::Shared => MTLResourceOptions::StorageModeShared,
            Storage::Private => MTLResourceOptions::StorageModePrivate,
        }
    }
}

/// Plain values a buffer can be read and written as: any bit pattern is valid.
///
/// # Safety
///
/// Implementors must have no padding and accept every bit pattern.
pub unsafe trait Plain: Copy + Default + 'static {}

// SAFETY: primitive numbers have no padding and accept every bit pattern.
unsafe impl Plain for u8 {}
// SAFETY: as above.
unsafe impl Plain for u16 {}
// SAFETY: as above.
unsafe impl Plain for u32 {}
// SAFETY: as above.
unsafe impl Plain for u64 {}
// SAFETY: as above.
unsafe impl Plain for i8 {}
// SAFETY: as above.
unsafe impl Plain for i32 {}
// SAFETY: as above.
unsafe impl Plain for f32 {}

struct Allocation {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    storage: Storage,
    /// The residency set it is in.
    resident: Option<Arc<Shared>>,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(set) = &self.resident {
            set.remove(&self.raw);
        }
    }
}

// SAFETY: MTLBuffer objects are thread-safe to retain, release and query
// from any thread; access to their contents goes through `write`/`read`,
// whose ordering against GPU work is the caller's job, as in Metal itself.
unsafe impl Send for Allocation {}
// SAFETY: as above.
unsafe impl Sync for Allocation {}

/// A cheap, cloneable view `[offset, offset + length)` of a device allocation.
///
/// Views keep their allocation alive; the memory returns with the last one.
#[derive(Clone)]
pub struct Buffer {
    allocation: Arc<Allocation>,
    offset: usize,
    length: usize,
}

impl Buffer {
    pub(crate) fn allocate(
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
        storage: Storage,
        residency: &Residency,
    ) -> Result<Self> {
        // Metal refuses zero-length buffers; a zero-length view of one byte is equivalent.
        let raw = device
            .newBufferWithLength_options(bytes.max(1), storage.options())
            .ok_or(MetalError::Allocation { bytes })?;
        let resident = residency.set_for(bytes).cloned();
        if let Some(set) = &resident {
            set.add(&raw);
        }
        Ok(Self {
            allocation: Arc::new(Allocation {
                raw,
                storage,
                resident,
            }),
            offset: 0,
            length: bytes,
        })
    }

    /// The view's length in bytes.
    pub fn len(&self) -> usize {
        self.length
    }

    /// Whether the view is empty.
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// The view's byte offset into its allocation.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The storage of the allocation.
    pub fn storage(&self) -> Storage {
        self.allocation.storage
    }

    /// The allocation's size as the driver counts it (rounded up to pages).
    pub fn allocated_size(&self) -> usize {
        self.allocation.raw.allocatedSize()
    }

    /// GPU address of the view's first byte.
    pub fn gpu_address(&self) -> u64 {
        self.allocation.raw.gpuAddress() + self.offset as u64
    }

    /// A view of bytes `[offset, offset + length)` of this view.
    pub fn view(&self, offset: usize, length: usize) -> Result<Self> {
        let end = offset.checked_add(length);
        if end.is_none_or(|end| end > self.length) {
            return Err(MetalError::ViewOutOfRange {
                offset,
                length,
                available: self.length,
            });
        }
        Ok(Self {
            allocation: Arc::clone(&self.allocation),
            offset: self.offset + offset,
            length,
        })
    }

    /// Whether both views are of the same allocation.
    pub fn same_allocation(&self, other: &Buffer) -> bool {
        Arc::ptr_eq(&self.allocation, &other.allocation)
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.allocation.raw
    }

    /// Copies `values` into the start of the view.
    ///
    /// The caller must not write while a submitted command uses the buffer.
    pub fn write<T: Plain>(&self, values: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(values);
        self.check_fits(bytes)?;
        let target = self.cpu_pointer()?;
        // SAFETY: the view has `bytes` bytes at `target` (checked above), shared storage
        // is CPU-visible, and `values` does not overlap device memory.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), target.as_ptr(), bytes);
        }
        Ok(())
    }

    /// Makes every byte of the view zero, as shared storage starts.
    ///
    /// The caller must not clear while a submitted command uses the buffer.
    pub fn clear(&self) -> Result<()> {
        let target = self.cpu_pointer()?;
        // SAFETY: the view's `length` bytes lie within the allocation, whose shared
        // storage is CPU-visible.
        unsafe { target.write_bytes(0, self.length) };
        Ok(())
    }

    /// Reads the whole view as values of `T`.
    ///
    /// The caller must not read while a submitted command writes the buffer.
    pub fn read<T: Plain>(&self) -> Result<Vec<T>> {
        let element = std::mem::size_of::<T>();
        if !self.length.is_multiple_of(element) {
            return Err(MetalError::ElementMismatch {
                length: self.length,
                element,
            });
        }
        let source = self.cpu_pointer()?;
        let mut values = vec![T::default(); self.length / element];
        // SAFETY: the view holds `length` CPU-visible bytes, `values` has room for them,
        // and `T: Plain` accepts any bit pattern.
        unsafe {
            std::ptr::copy_nonoverlapping(
                source.as_ptr(),
                values.as_mut_ptr().cast::<u8>(),
                self.length,
            );
        }
        Ok(values)
    }

    fn check_fits(&self, bytes: usize) -> Result<()> {
        if bytes > self.length {
            return Err(MetalError::ViewOutOfRange {
                offset: 0,
                length: bytes,
                available: self.length,
            });
        }
        Ok(())
    }

    fn cpu_pointer(&self) -> Result<NonNull<u8>> {
        if self.allocation.storage == Storage::Private {
            return Err(MetalError::PrivateBuffer);
        }
        let base = self.allocation.raw.contents().cast::<u8>();
        // SAFETY: `offset` lies within the allocation (views are range-checked).
        Ok(unsafe { base.add(self.offset) })
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("storage", &self.allocation.storage)
            .field("offset", &self.offset)
            .field("length", &self.length)
            .finish()
    }
}
