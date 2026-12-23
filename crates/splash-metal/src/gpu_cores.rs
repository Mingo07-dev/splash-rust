//! The GPU's core count, which Metal does not tell but the IORegistry does.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! runtime/metal/MetalBackend.mm (Apache-2.0; see NOTICE). Changes: without the
//! fallback to any accelerator, which could be another device's.

use std::ffi::{c_char, c_void};

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_foundation::{NSNumber, NSString};

type IoObject = u32;

const DEFAULT_PORT: u32 = 0;
/// Entries looked at: the device's own and its ancestors.
const LEVELS: usize = 5;
const PLAUSIBLE: std::ops::RangeInclusive<i64> = 1..=4096;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IORegistryEntryIDMatching(id: u64) -> *mut c_void;
    fn IOServiceGetMatchingService(port: u32, matching: *mut c_void) -> IoObject;
    fn IORegistryEntryCreateCFProperty(
        entry: IoObject,
        key: *const c_void,
        allocator: *const c_void,
        options: u32,
    ) -> *mut AnyObject;
    fn IORegistryEntryGetParentEntry(
        entry: IoObject,
        plane: *const c_char,
        parent: *mut IoObject,
    ) -> i32;
    fn IOObjectRelease(object: IoObject) -> i32;
}

/// A registry entry, released when dropped.
struct Entry(IoObject);

impl Entry {
    fn new(object: IoObject) -> Option<Self> {
        (object != 0).then_some(Self(object))
    }

    fn with_id(id: u64) -> Option<Self> {
        // SAFETY: the matching dictionary may be null, which matches nothing, and
        // the lookup consumes it.
        Self::new(unsafe {
            IOServiceGetMatchingService(DEFAULT_PORT, IORegistryEntryIDMatching(id))
        })
    }

    fn parent(&self) -> Option<Self> {
        let mut parent = 0;
        // SAFETY: the entry is live, the plane is a C string and `parent` is written
        // only on success.
        let status =
            unsafe { IORegistryEntryGetParentEntry(self.0, c"IOService".as_ptr(), &mut parent) };
        (status == 0).then(|| Self::new(parent)).flatten()
    }

    fn core_count(&self) -> Option<u32> {
        let key = NSString::from_str("gpu-core-count");
        // SAFETY: NSString is toll-free bridged to the CFString the call wants; it
        // returns null or an object this function owns.
        let property = unsafe {
            Retained::from_raw(IORegistryEntryCreateCFProperty(
                self.0,
                Retained::as_ptr(&key).cast(),
                std::ptr::null(),
                0,
            ))
        }?;
        let count = property.downcast::<NSNumber>().ok()?.as_i64();
        PLAUSIBLE.contains(&count).then_some(count as u32)
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        // SAFETY: the entry owns one reference.
        unsafe { IOObjectRelease(self.0) };
    }
}

/// The cores of the GPU with this registry id, if the registry tells.
pub(crate) fn gpu_cores(registry_id: u64) -> Option<u32> {
    std::iter::successors(Entry::with_id(registry_id), Entry::parent)
        .take(LEVELS)
        .find_map(|entry| entry.core_count())
}
