//! Buffers a command graph reaches by address.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use splash_metal::{CommandGraph, Device, Storage};

#[test]
fn an_allocation_is_declared_once() {
    let device = Device::new().unwrap();
    let [a, b] = [32, 64].map(|bytes| device.buffer(bytes, Storage::Shared).unwrap());
    let mut graph = CommandGraph::new();
    graph.reach(&a).reach(&b).reach(&a.view(16, 16).unwrap());
    assert_eq!(graph.reached().len(), 2);
    assert!(graph.reached()[0].same_allocation(&a));
}
