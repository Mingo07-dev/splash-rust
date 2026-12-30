//! Round trips through the GPU with production kernels of the built metallib.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::cell::Cell;

use splash_metal::{
    Buffer, CommandGraph, Device, Dispatch, Grid, MetalError, PipelineKey, Size3, Storage,
    SubmitOptions,
};

/// `RowCopyParams` of `kernels/src/metal/abi/RowCopy.h` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct RowCopyParams {
    rows: u32,
    width: u32,
    source_row: u32,
    source_stride: u32,
    source_column: u32,
    destination_row: u32,
    destination_stride: u32,
    destination_column: u32,
}

const THREADS: u32 = 64;

fn copy_rows(source: &Buffer, destination: &Buffer, params: RowCopyParams) -> Dispatch {
    let values = params.rows * params.width;
    Dispatch {
        pipeline: PipelineKey::new("copy_rows_bf16"),
        buffers: vec![source.clone(), destination.clone()],
        params: Some(Dispatch::params_bytes(&params)),
        addressed: Vec::new(),
        grid: Grid::Threadgroups(Size3::linear(values.div_ceil(THREADS))),
        threads_per_group: Size3::linear(THREADS),
    }
}

/// Whole rows of `width` values, stride `width`.
fn whole_rows(rows: u32, width: u32) -> RowCopyParams {
    RowCopyParams {
        rows,
        width,
        source_row: 0,
        source_stride: width,
        source_column: 0,
        destination_row: 0,
        destination_stride: width,
        destination_column: 0,
    }
}

fn pattern(count: usize) -> Vec<u16> {
    (0..count).map(|i| (i * 7 + 3) as u16).collect()
}

#[test]
fn device_is_apple_silicon_with_the_kernels() {
    let device = Device::new().unwrap();
    let caps = device.capabilities();
    assert!(caps.unified_memory);
    assert!(caps.apple7, "{caps:?}");
    assert!(caps.recommended_working_set > 0);
    let names = device.function_names();
    assert!(names.iter().any(|name| name == "copy_rows_bf16"));
    assert!(names.len() > 100, "{} functions", names.len());
}

#[test]
fn strided_row_copy_moves_exactly_the_selected_values() {
    let device = Device::new().unwrap();
    // Source: 6 rows of stride 10; copy rows 2..5, columns 3..8 to destination rows 1..4
    // of stride 8 at column 1.
    let source_values = pattern(60);
    let source = device.buffer_with(&source_values).unwrap();
    let destination = device.buffer_with(&[0xFFFFu16; 48]).unwrap();
    let params = RowCopyParams {
        rows: 3,
        width: 5,
        source_row: 2,
        source_stride: 10,
        source_column: 3,
        destination_row: 1,
        destination_stride: 8,
        destination_column: 1,
    };
    let mut graph = CommandGraph::new();
    graph.push(copy_rows(&source, &destination, params));
    let report = device.run(&graph).unwrap();
    assert_eq!(report.command_buffers, 1);

    let mut expected = vec![0xFFFFu16; 48];
    for row in 0..3 {
        for column in 0..5 {
            expected[(1 + row) * 8 + 1 + column] = source_values[(2 + row) * 10 + 3 + column];
        }
    }
    assert_eq!(destination.read::<u16>().unwrap(), expected);
}

#[test]
fn views_bind_at_their_offset() {
    let device = Device::new().unwrap();
    let source = device.buffer_with(&pattern(64)).unwrap();
    let destination = device.buffer_with(&[0u16; 64]).unwrap();
    let source_view = source.view(32, 32).unwrap();
    let destination_view = destination.view(64, 32).unwrap();
    let mut graph = CommandGraph::new();
    graph.push(copy_rows(
        &source_view,
        &destination_view,
        whole_rows(1, 16),
    ));
    device.run(&graph).unwrap();
    let out = destination.read::<u16>().unwrap();
    assert_eq!(&out[32..48], &pattern(64)[16..32]);
    assert!(out[..32].iter().chain(&out[48..]).all(|&v| v == 0));
}

#[test]
fn clearing_a_view_leaves_what_is_around_it() {
    let device = Device::new().unwrap();
    let whole = device.buffer_with(&[1u16, 2, 3, 4]).unwrap();
    whole.view(2, 4).unwrap().clear().unwrap();
    assert_eq!(whole.read::<u16>().unwrap(), [1, 0, 0, 4]);
    let private = device.buffer(64, Storage::Private).unwrap();
    assert!(matches!(private.clear(), Err(MetalError::PrivateBuffer)));
}

#[test]
fn chained_dispatches_split_over_command_buffers_keep_order() {
    let device = Device::new().unwrap();
    let values = pattern(256);
    let a = device.buffer_with(&values).unwrap();
    let b = device.buffer(512, Storage::Private).unwrap();
    let c = device.buffer_with(&[0u16; 256]).unwrap();
    // a -> b -> a' (via private b) ... 9 hops ending in c; each reads the previous write.
    let mut graph = CommandGraph::new();
    let rows = whole_rows(4, 64);
    graph.push(copy_rows(&a, &b, rows));
    for _ in 0..4 {
        graph.push(copy_rows(&b, &a, rows));
        graph.push(copy_rows(&a, &b, rows));
    }
    graph.push(copy_rows(&b, &c, rows));
    let options = SubmitOptions {
        dispatches_per_buffer: 3,
        ..SubmitOptions::default()
    };
    let report = device.submit(&graph, options).unwrap();
    assert_eq!(report.command_buffers, 4);
    assert!(report.longest_buffer <= report.gpu_time);
    assert_eq!(c.read::<u16>().unwrap(), values);
    assert_eq!(device.cached_pipelines(), 1);
}

#[test]
fn started_commands_run_in_order() {
    let device = Device::new().unwrap();
    let values = pattern(256);
    let a = device.buffer_with(&values).unwrap();
    let b = device.buffer(512, Storage::Private).unwrap();
    let c = device.buffer_with(&[0u16; 256]).unwrap();
    let start = |source: &Buffer, destination: &Buffer| {
        let mut graph = CommandGraph::new();
        graph.push(copy_rows(source, destination, whole_rows(4, 64)));
        device.start(graph, SubmitOptions::default()).unwrap()
    };
    let first = start(&a, &b);
    let second = start(&b, &c);
    assert_eq!(first.wait().unwrap().command_buffers, 1);
    assert_eq!(second.wait().unwrap().command_buffers, 1);
    assert_eq!(c.read::<u16>().unwrap(), values);

    // One that is dropped has run too.
    c.write(&[0u16; 256]).unwrap();
    drop(start(&a, &c));
    assert_eq!(c.read::<u16>().unwrap(), values);

    let empty = device.start(CommandGraph::new(), SubmitOptions::default());
    assert_eq!(empty.unwrap().wait().unwrap().command_buffers, 0);
}

#[test]
fn a_cancelled_command_runs_no_further() {
    let device = Device::new().unwrap();
    let values = pattern(256);
    let source = device.buffer_with(&values).unwrap();
    let zeros = [0u16; 256];
    // Asked before each part, `cancelled` from the one `last` on.
    let start = |last: usize| {
        let copies: Vec<Buffer> = (0..8)
            .map(|_| device.buffer_with(&zeros).unwrap())
            .collect();
        let mut graph = CommandGraph::new();
        for copy in &copies {
            graph
                .push(copy_rows(&source, copy, whole_rows(4, 64)))
                .cut();
        }
        let asked = Cell::new(0);
        let cancelled = || asked.replace(asked.get() + 1) >= last;
        let running = device.start_unless(graph, SubmitOptions::default(), &cancelled);
        (copies, running.unwrap())
    };
    for last in [0, 1, 5] {
        let (copies, running) = start(last);
        assert!(running.is_none());
        // Without a wait: what had begun is over.
        for (index, copy) in copies.iter().enumerate() {
            let want = if index < last { &values[..] } else { &zeros };
            assert_eq!(copy.read::<u16>().unwrap(), want, "{index} of {last}");
        }
    }
    let (copies, running) = start(8);
    assert_eq!(running.unwrap().wait().unwrap().command_buffers, 8);
    for copy in copies {
        assert_eq!(copy.read::<u16>().unwrap(), values);
    }
}

#[test]
fn indirect_grid_runs_the_counts_in_the_buffer() {
    let device = Device::new().unwrap();
    let source = device.buffer_with(&pattern(256)).unwrap();
    let destination = device.buffer_with(&[0u16; 256]).unwrap();
    // Only 2 of the 4 threadgroups the copy would need: half the values arrive.
    let grid = device.buffer_with(&[0u32, 2, 1, 1]).unwrap();
    let mut dispatch = copy_rows(&source, &destination, whole_rows(4, 64));
    dispatch.grid = Grid::Indirect {
        buffer: grid,
        offset: 4,
    };
    let mut graph = CommandGraph::new();
    graph.push(dispatch);
    device.run(&graph).unwrap();
    let out = destination.read::<u16>().unwrap();
    assert_eq!(&out[..128], &pattern(256)[..128]);
    assert!(out[128..].iter().all(|&v| v == 0));
}

#[test]
fn invalid_requests_are_refused_with_typed_errors() {
    let device = Device::new().unwrap();
    let buffer = device.buffer(64, Storage::Shared).unwrap();
    let private = device.buffer(64, Storage::Private).unwrap();
    assert!(matches!(
        buffer.view(60, 8),
        Err(MetalError::ViewOutOfRange { .. })
    ));
    assert!(matches!(
        private.read::<u8>(),
        Err(MetalError::PrivateBuffer)
    ));

    let mut graph = CommandGraph::new();
    let mut dispatch = copy_rows(&buffer, &buffer, whole_rows(1, 8));
    dispatch.pipeline = PipelineKey::new("no_such_kernel");
    graph.push(dispatch);
    assert!(matches!(
        device.run(&graph),
        Err(MetalError::Function { .. })
    ));

    let mut graph = CommandGraph::new();
    let mut dispatch = copy_rows(&buffer, &buffer, whole_rows(1, 8));
    dispatch.threads_per_group = Size3::linear(4096);
    graph.push(dispatch);
    assert!(matches!(
        device.run(&graph),
        Err(MetalError::InvalidDispatch { index: 0, .. })
    ));

    // One address over the 4 KiB that bind inline.
    let mut graph = CommandGraph::new();
    let mut dispatch = copy_rows(&buffer, &buffer, whole_rows(1, 8));
    dispatch.addressed = vec![buffer.clone(); 513];
    graph.push(dispatch);
    assert!(matches!(
        device.run(&graph),
        Err(MetalError::InvalidDispatch { index: 0, .. })
    ));
}

/// What `system_profiler` reports for the built-in GPU.
#[test]
fn the_core_count_is_the_systems() {
    let report = std::process::Command::new("system_profiler")
        .arg("SPDisplaysDataType")
        .output()
        .unwrap();
    let report = String::from_utf8(report.stdout).unwrap();
    let cores = report
        .lines()
        .find_map(|line| line.trim().strip_prefix("Total Number of Cores: "))
        .expect("the report has the core count");
    let device = Device::new().unwrap();
    assert_eq!(device.capabilities().gpu_cores.to_string(), cores);
}

#[test]
fn a_profile_times_every_dispatch() {
    let device = Device::new().unwrap();
    let source = device.buffer_with(&pattern(1 << 20)).unwrap();
    let destination = device.buffer(2 << 20, Storage::Shared).unwrap();
    let mut graph = CommandGraph::new();
    for _ in 0..3 {
        graph.push(copy_rows(
            &source,
            &destination,
            whole_rows(1 << 10, 1 << 10),
        ));
    }
    let times = device.profile(&graph).unwrap();
    assert_eq!(times.len(), 3);
    assert!(times.iter().all(|time| !time.is_zero()), "{times:?}");
    assert_eq!(destination.read::<u16>().unwrap(), pattern(1 << 20));
}

/// Each chain copies rows on and on, so that a dispatch that did not wait for
/// the one before it in its chain would copy what is not there yet.
#[test]
fn chains_side_by_side_keep_their_own_order() {
    const ROWS: u32 = 64;
    const WIDTH: u32 = 4096;
    const COPIES: usize = 40;
    let device = Device::new().unwrap();
    let values = pattern((ROWS * WIDTH) as usize);
    let chain = || {
        let mut from = device.buffer_with(&values).unwrap();
        let mut graph = CommandGraph::new();
        for _ in 0..COPIES {
            let to = device.buffer_with(&vec![0u16; values.len()]).unwrap();
            graph.push(copy_rows(&from, &to, whole_rows(ROWS, WIDTH)));
            from = to;
        }
        (graph, from)
    };
    let [(first, one), (mut second, other)] = [chain(), chain()];
    let copied = device.buffer_with(&vec![0u16; values.len()]).unwrap();
    second.push(copy_rows(&other, &copied, whole_rows(ROWS, WIDTH)));
    let mut graph = CommandGraph::new();
    graph.side_by_side([first, second]);
    device.run(&graph).unwrap();
    for last in [one, copied] {
        assert_eq!(last.read::<u16>().unwrap(), values);
    }
}
