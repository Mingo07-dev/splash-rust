//! GGUF headers for the tests of metadata and tensor checks.

use splash_gguf::{Metadata, TensorType, parse_header};

/// A value of a test header.
#[derive(Clone, Debug)]
pub(crate) enum Entry {
    U32(u32),
    F32(f32),
    Bool(bool),
    Text(&'static str),
    Floats(Vec<f32>),
    Bools(Vec<bool>),
    Counts(Vec<i32>),
}

impl Entry {
    /// Its type's id in the format, and its bytes.
    fn stored(&self) -> (u32, Vec<u8>) {
        match self {
            Self::U32(value) => (4, value.to_le_bytes().to_vec()),
            Self::F32(value) => (6, value.to_le_bytes().to_vec()),
            Self::Bool(value) => (7, vec![u8::from(*value)]),
            Self::Text(value) => (8, text(value)),
            Self::Floats(values) => {
                let bytes = values.iter().flat_map(|value| value.to_le_bytes());
                (9, array(6, values.len(), bytes))
            }
            Self::Bools(values) => {
                let bytes = values.iter().map(|&value| u8::from(value));
                (9, array(7, values.len(), bytes))
            }
            Self::Counts(values) => {
                let bytes = values.iter().flat_map(|value| value.to_le_bytes());
                (9, array(5, values.len(), bytes))
            }
        }
    }
}

fn text(value: &str) -> Vec<u8> {
    [&(value.len() as u64).to_le_bytes(), value.as_bytes()].concat()
}

fn array(id: u32, count: usize, values: impl Iterator<Item = u8>) -> Vec<u8> {
    let mut array = id.to_le_bytes().to_vec();
    array.extend((count as u64).to_le_bytes());
    array.extend(values);
    array
}

/// A tensor of a test header: its name, dimensions and type.
pub(crate) type Stored = (String, Vec<u64>, TensorType);

/// The header of a GGUF and its table of tensors, their data one after another
/// from the next multiple of 32 bytes on, and the length of the whole file.
pub(crate) fn header(entries: &[(&str, Entry)], tensors: &[Stored]) -> (Vec<u8>, u64) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend((entries.len() as u64).to_le_bytes());
    for (key, entry) in entries {
        let (id, value) = entry.stored();
        bytes.extend(text(key));
        bytes.extend(id.to_le_bytes());
        bytes.extend(value);
    }
    let mut offset = 0u64;
    for (name, dims, dtype) in tensors {
        bytes.extend(text(name));
        bytes.extend((dims.len() as u32).to_le_bytes());
        bytes.extend(dims.iter().flat_map(|dim| dim.to_le_bytes()));
        bytes.extend((*dtype as u32).to_le_bytes());
        bytes.extend(offset.to_le_bytes());
        let elements: u64 = dims.iter().product();
        let stored = elements / dtype.block_size() * dtype.type_size();
        offset = (offset + stored).next_multiple_of(32);
    }
    let length = (bytes.len() as u64).next_multiple_of(32) + offset;
    (bytes, length)
}

pub(crate) fn metadata(entries: &[(&str, Entry)]) -> Metadata {
    parse_header(&header(entries, &[]).0).unwrap().metadata
}
