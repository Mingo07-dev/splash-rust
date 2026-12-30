//! An ordered list of compute dispatches for one GPU command.

use std::ops::Range;

use crate::buffer::{Buffer, Plain};

/// A kernel specialisation: function name and the values of its `uint` function
/// constants at indices 0 up (a pipeline per name and values).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub name: String,
    pub constants: Vec<u32>,
}

impl PipelineKey {
    /// A function without function constants.
    pub fn new(name: impl Into<String>) -> Self {
        Self::with_constants(name, Vec::new())
    }

    /// A function specialised by `constants` at indices 0 up.
    pub fn with_constants(name: impl Into<String>, constants: Vec<u32>) -> Self {
        Self {
            name: name.into(),
            constants,
        }
    }
}

/// Width, height and depth of a grid or threadgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Size3 {
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// `x` by 1 by 1.
    pub const fn linear(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }
}

/// How many threadgroups a dispatch runs.
#[derive(Clone, Debug)]
pub enum Grid {
    /// A grid fixed at encode time.
    Threadgroups(Size3),
    /// Three `u32` threadgroup counts the GPU reads from `buffer` at `offset` bytes as
    /// the dispatch starts (MTLDispatchThreadgroupsIndirectArguments), so an earlier
    /// dispatch of the same command may write them. `offset` is a multiple of 4.
    Indirect { buffer: Buffer, offset: usize },
}

/// One compute dispatch: buffers bind at indices `0..n`, the optional parameter
/// struct at the next index, then the GPU addresses of `addressed`, if any.
#[derive(Clone, Debug)]
pub struct Dispatch {
    pub pipeline: PipelineKey,
    pub buffers: Vec<Buffer>,
    pub params: Option<Vec<u8>>,
    /// Buffers bound as one `constant ulong *` table of their addresses, which the
    /// kernel reads or writes through.
    pub addressed: Vec<Buffer>,
    pub grid: Grid,
    pub threads_per_group: Size3,
}

impl Dispatch {
    /// The parameter struct as bytes; `T` must be `#[repr(C)]` with the kernel's layout.
    pub fn params_bytes<T: Copy>(params: &T) -> Vec<u8> {
        let size = std::mem::size_of::<T>();
        // SAFETY: `params` is a valid `T` of `size` bytes; callers pass `repr(C)` structs
        // without padding (the ABI headers static_assert their sizes).
        unsafe { std::slice::from_raw_parts((params as *const T).cast::<u8>(), size) }.to_vec()
    }
}

/// The dispatches of one command, run in order: each sees the writes of those
/// before it, but for the ones that run beside it.
#[derive(Clone, Debug, Default)]
pub struct CommandGraph {
    dispatches: Vec<Dispatch>,
    /// Dispatches before each cut, in order.
    cuts: Vec<usize>,
    /// The dispatches that run beside the one before them, in order.
    beside: Vec<usize>,
    reached: Vec<Buffer>,
}

impl CommandGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, dispatch: Dispatch) -> &mut Self {
        self.dispatches.push(dispatch);
        self
    }

    /// Runs two chains of dispatches side by side: the first of each at the same
    /// time, then the second of each, and so on. Neither may write what the other
    /// reads or writes, and neither is cut.
    ///
    /// # Panics
    ///
    /// If one is cut or has dispatches side by side itself.
    pub fn side_by_side(&mut self, chains: [Self; 2]) -> &mut Self {
        for chain in &chains {
            let plain = chain.cuts.is_empty() && chain.beside.is_empty();
            assert!(plain, "a chain is cut or not one");
            for buffer in &chain.reached {
                self.reach(buffer);
            }
        }
        let [first, second] = chains.map(|chain| chain.dispatches);
        let (mut first, mut second) = (first.into_iter(), second.into_iter());
        loop {
            let both = [first.next(), second.next()];
            if both.iter().all(Option::is_none) {
                return self;
            }
            if both.iter().all(Option::is_some) {
                self.beside.push(self.len() + 1);
            }
            self.dispatches.extend(both.into_iter().flatten());
        }
    }

    /// Whether the dispatch at `index` runs beside the one before it.
    pub(crate) fn runs_beside(&self, index: usize) -> bool {
        self.beside.binary_search(&index).is_ok()
    }

    pub fn dispatches(&self) -> &[Dispatch] {
        &self.dispatches
    }

    /// Ends a Metal command buffer after the dispatches so far, to bound how
    /// long each holds the GPU.
    pub fn cut(&mut self) -> &mut Self {
        if self.cuts.last().copied().unwrap_or(0) < self.len() {
            self.cuts.push(self.len());
        }
        self
    }

    /// The dispatches of each Metal command buffer, `most` at most.
    pub(crate) fn parts(&self, most: usize) -> Vec<Range<usize>> {
        let ends = self.cuts.iter().copied().chain([self.len()]);
        let mut parts = Vec::new();
        let mut first = 0;
        for end in ends {
            while first < end {
                let next = end.min(first + most);
                parts.push(first..next);
                first = next;
            }
        }
        parts
    }

    /// Declares a buffer whose GPU address kernels read from another one and then
    /// read or write through: Metal keeps only bound buffers resident by itself.
    pub fn reach(&mut self, buffer: &Buffer) -> &mut Self {
        if !self.reached.iter().any(|b| b.same_allocation(buffer)) {
            self.reached.push(buffer.clone());
        }
        self
    }

    /// The buffers declared by [`Self::reach`], one an allocation.
    pub fn reached(&self) -> &[Buffer] {
        &self.reached
    }

    pub fn len(&self) -> usize {
        self.dispatches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dispatches.is_empty()
    }
}

/// Parameter bytes of a slice of plain values (e.g. a `u32` array argument).
pub fn values_bytes<T: Plain>(values: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(values);
    // SAFETY: `T: Plain` has no padding; the slice is valid for `size` bytes.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size) }.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Params {
        a: u32,
        b: u32,
    }

    #[test]
    fn params_bytes_are_little_endian_fields_in_order() {
        let bytes = Dispatch::params_bytes(&Params {
            a: 1,
            b: 0x0102_0304,
        });
        assert_eq!(bytes, [1, 0, 0, 0, 4, 3, 2, 1]);
    }

    #[test]
    fn cuts_and_the_most_dispatches_end_a_part() {
        let push = |graph: &mut CommandGraph, count| {
            for _ in 0..count {
                graph.push(Dispatch {
                    pipeline: PipelineKey::new("k"),
                    buffers: Vec::new(),
                    params: None,
                    addressed: Vec::new(),
                    grid: Grid::Threadgroups(Size3::linear(1)),
                    threads_per_group: Size3::linear(1),
                });
            }
        };
        let mut graph = CommandGraph::new();
        assert_eq!(graph.cut().parts(3), []);
        push(&mut graph, 2);
        graph.cut().cut();
        push(&mut graph, 4);
        assert_eq!(graph.parts(3), [0..2, 2..5, 5..6]);
        assert_eq!(graph.cut().parts(9), [0..2, 2..6]);
    }

    #[test]
    fn chains_side_by_side_take_turns() {
        let chain = |names: &[&str]| {
            let mut graph = CommandGraph::new();
            for name in names {
                graph.push(Dispatch {
                    pipeline: PipelineKey::new(*name),
                    buffers: Vec::new(),
                    params: None,
                    addressed: Vec::new(),
                    grid: Grid::Threadgroups(Size3::linear(1)),
                    threads_per_group: Size3::linear(1),
                });
            }
            graph
        };
        let mut graph = chain(&["before"]);
        graph.side_by_side([chain(&["a", "b", "c"]), chain(&["x", "y"])]);
        let names = graph.dispatches().iter().map(|d| d.pipeline.name.as_str());
        let names: Vec<&str> = names.collect();
        assert_eq!(names, ["before", "a", "x", "b", "y", "c"]);
        let beside: Vec<usize> = (0..graph.len()).filter(|&i| graph.runs_beside(i)).collect();
        assert_eq!(beside, [2, 4]);
    }

    #[test]
    fn values_bytes_concatenates_elements() {
        assert_eq!(values_bytes(&[1u16, 2]), [1, 0, 2, 0]);
    }

    #[test]
    fn pipeline_keys_differ_by_constants() {
        assert_ne!(
            PipelineKey::new("k"),
            PipelineKey::with_constants("k", vec![1])
        );
    }
}
