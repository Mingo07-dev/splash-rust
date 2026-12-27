//! Tensors of a safetensors file, the format drafts come in.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde_json::Value;

use crate::{ModelError, Result};

/// Bytes of the header's length, before the header.
const LENGTH_BYTES: usize = 8;

/// The types a draft's tensors are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
    U8,
}

impl Dtype {
    fn of(name: &str) -> Option<Self> {
        let all = [Self::F32, Self::F16, Self::Bf16, Self::U8];
        all.into_iter().find(|dtype| dtype.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::U8 => "U8",
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::U8 => 1,
        }
    }
}

/// One tensor's shape, outermost dimension first, and its bytes in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    /// Counted from the end of the header.
    start: usize,
    end: usize,
}

/// A tensor as stored, little-endian, row after row.
#[derive(Clone, Copy, Debug)]
pub struct StoredTensor<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

/// A mapped safetensors file.
pub struct SafetensorsFile {
    map: Mmap,
    data: usize,
    tensors: HashMap<String, Entry>,
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let unreadable =
            |error| ModelError::Safetensors(format!("cannot read {}: {error}", path.display()));
        let file = File::open(path).map_err(unreadable)?;
        // SAFETY: the file is only read; as with the GGUF, whoever changes a
        // model file under a running engine changes what it reads.
        let map = unsafe { Mmap::map(&file) }.map_err(unreadable)?;
        let (data, tensors) = parse(&map)?;
        Ok(Self { map, data, tensors })
    }

    /// The tensor of that name, whose shape must be `shape`.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<StoredTensor<'_>> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
        if entry.shape != shape {
            return Err(ModelError::Shape {
                name: name.to_owned(),
                expected: format!("{shape:?}"),
                found: format!("{:?}", entry.shape),
            });
        }
        Ok(StoredTensor {
            dtype: entry.dtype,
            shape: &entry.shape,
            bytes: &self.map[self.data + entry.start..self.data + entry.end],
        })
    }
}

/// Where the tensors' bytes start in the file, and every tensor.
fn parse(file: &[u8]) -> Result<(usize, HashMap<String, Entry>)> {
    let bad = |what: &str| ModelError::Safetensors(what.to_owned());
    let length = file
        .first_chunk::<LENGTH_BYTES>()
        .ok_or_else(|| bad("the file has no header"))?;
    let data = usize::try_from(u64::from_le_bytes(*length))
        .ok()
        .and_then(|length| length.checked_add(LENGTH_BYTES))
        .filter(|&data| data <= file.len())
        .ok_or_else(|| bad("the header does not fit in the file"))?;
    let header: HashMap<String, Value> = serde_json::from_slice(&file[LENGTH_BYTES..data])
        .map_err(|error| bad(&format!("the header is not a JSON object: {error}")))?;
    let tensors = header
        .into_iter()
        .filter(|(name, _)| name != "__metadata__")
        .map(|(name, fields)| {
            let entry = entry(&fields, file.len() - data)
                .ok_or_else(|| bad(&format!("tensor {name} is malformed: {fields}")))?;
            Ok((name, entry))
        })
        .collect::<Result<_>>()?;
    Ok((data, tensors))
}

/// The tensor of a header's `fields`, if its bytes are among the `stored` ones
/// and as many as its shape takes.
fn entry(fields: &Value, stored: usize) -> Option<Entry> {
    let dtype = Dtype::of(fields["dtype"].as_str()?)?;
    let sizes = |field: &str| -> Option<Vec<usize>> {
        let sizes = fields[field].as_array()?.iter();
        sizes.map(|size| size.as_u64()?.try_into().ok()).collect()
    };
    let shape = sizes("shape")?;
    let &[start, end] = sizes("data_offsets")?.as_slice() else {
        return None;
    };
    let bytes = shape
        .iter()
        .try_fold(dtype.bytes(), |all, &n| all.checked_mul(n))?;
    let fits = end <= stored && end.checked_sub(start) == Some(bytes);
    fits.then_some(Entry {
        dtype,
        shape,
        start,
        end,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let length = (header.len() as u64).to_le_bytes();
        [&length, header.as_bytes(), data].concat()
    }

    fn one(fields: &str) -> Result<(usize, HashMap<String, Entry>)> {
        parse(&file(&format!(r#"{{"a": {fields}}}"#), &[0; 12]))
    }

    #[test]
    fn a_tensor_is_where_its_offsets_say() {
        let header = r#"{"__metadata__": {"format": "pt"},
            "norm": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
            "codes": {"dtype": "U8", "shape": [3, 1], "data_offsets": [9, 12]},
            "fc": {"dtype": "F32", "shape": [2, 1], "data_offsets": [4, 12]}}"#;
        let (data, tensors) = parse(&file(header, &[0; 12])).unwrap();
        assert_eq!(data, LENGTH_BYTES + header.len());
        assert_eq!(tensors.len(), 3);
        let want = Entry {
            dtype: Dtype::F32,
            shape: vec![2, 1],
            start: 4,
            end: 12,
        };
        assert_eq!(tensors["fc"], want);
        assert_eq!(tensors["norm"].dtype, Dtype::Bf16);
    }

    #[test]
    fn a_tensor_that_does_not_add_up_is_refused() {
        assert!(one(r#"{"dtype": "BF16", "shape": [6], "data_offsets": [0, 12]}"#).is_ok());
        for fields in [
            r#"{"dtype": "BF16", "shape": [6], "data_offsets": [0, 10]}"#,
            r#"{"dtype": "BF16", "shape": [6], "data_offsets": [12, 0]}"#,
            r#"{"dtype": "BF16", "shape": [7], "data_offsets": [0, 14]}"#,
            r#"{"dtype": "BF16", "shape": [-6], "data_offsets": [0, 12]}"#,
            r#"{"dtype": "BF16", "shape": [6], "data_offsets": [0]}"#,
            r#"{"dtype": "BF16", "shape": [9223372036854775807, 9], "data_offsets": [0, 12]}"#,
            r#"{"dtype": "I64", "shape": [1], "data_offsets": [0, 8]}"#,
            r#"{"shape": [6], "data_offsets": [0, 12]}"#,
            "[]",
        ] {
            assert!(one(fields).is_err(), "{fields}");
        }
    }

    #[test]
    fn a_file_without_a_whole_header_is_refused() {
        let cut = &file("{}", &[])[..LENGTH_BYTES + 1];
        for bytes in [&[][..], &[0; 7], &[0xff; 8], cut, &file("[]", &[])] {
            assert!(parse(bytes).is_err(), "{bytes:?}");
        }
    }
}
