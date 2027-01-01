//! Tensors of safetensors files, the format drafts and some
//! models come in.

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::ops::Range;
use std::path::{Component, Path};

use memmap2::Mmap;
use serde_json::Value;

use crate::{ModelError, Result};

/// Bytes of the header's length, before the header.
const LENGTH_BYTES: usize = 8;

/// The types their tensors are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
    U8,
    F8E4M3,
}

impl Dtype {
    fn of(name: &str) -> Option<Self> {
        let all = [Self::F32, Self::F16, Self::Bf16, Self::U8, Self::F8E4M3];
        all.into_iter().find(|dtype| dtype.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::U8 => "U8",
            Self::F8E4M3 => "F8_E4M3",
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::U8 | Self::F8E4M3 => 1,
        }
    }
}

/// One tensor's shape, outermost dimension first, and its bytes in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    /// Its place in the file.
    bytes: Range<usize>,
}

/// A tensor as stored, little-endian, row after row.
#[derive(Clone, Copy, Debug)]
pub struct StoredTensor<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

/// The mapped safetensors files of a model.
pub struct Safetensors {
    files: Vec<Mmap>,
    /// Each with the file it is in.
    tensors: HashMap<String, (usize, Entry)>,
}

impl Safetensors {
    /// The weights in `folder`: `model.safetensors`, or the files its index
    /// names.
    pub fn open(folder: &Path) -> Result<Self> {
        let index = folder.join(INDEX);
        let names = if index.exists() {
            let text = fs::read_to_string(&index).map_err(|error| unreadable(&index, &error))?;
            indexed_files(&text)?
        } else {
            BTreeSet::from(["model.safetensors".to_owned()])
        };
        let mut all = Self {
            files: Vec::new(),
            tensors: HashMap::new(),
        };
        for name in names {
            let path = folder.join(name);
            let file = File::open(&path).map_err(|error| unreadable(&path, &error))?;
            // SAFETY: the file is only read; as with the GGUF, whoever changes a
            // model file under a running engine changes what it reads.
            let map = unsafe { Mmap::map(&file) }.map_err(|error| unreadable(&path, &error))?;
            for (name, entry) in parse(&map)? {
                if all.tensors.contains_key(&name) {
                    let twice = format!("tensor {name} is in two files");
                    return Err(ModelError::Safetensors(twice));
                }
                all.tensors.insert(name, (all.files.len(), entry));
            }
            all.files.push(map);
        }
        Ok(all)
    }

    /// The tensor of that name, whose shape must be `shape`.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<StoredTensor<'_>> {
        let (file, entry) = self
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
            bytes: &self.files[*file][entry.bytes.clone()],
        })
    }

    /// The bytes of the tensor of that name, whose type and shape must be these.
    pub fn bytes(&self, name: &str, shape: &[u32], dtype: Dtype) -> Result<&[u8]> {
        let shape: Vec<usize> = shape.iter().map(|&n| n as usize).collect();
        let tensor = self.tensor(name, &shape)?;
        if tensor.dtype != dtype {
            return Err(ModelError::TensorType {
                name: name.to_owned(),
                dtype: tensor.dtype.name(),
                wanted: dtype.name(),
            });
        }
        Ok(tensor.bytes)
    }

    /// The one F32 number of that name.
    pub fn number(&self, name: &str) -> Result<f32> {
        let bytes = self
            .bytes(name, &[], Dtype::F32)
            .or_else(|_| self.bytes(name, &[1], Dtype::F32))?;
        let bytes = bytes.try_into().expect("an F32 has four bytes");
        Ok(f32::from_le_bytes(bytes))
    }
}

/// Lists the files of weights that one does not hold.
const INDEX: &str = "model.safetensors.index.json";

fn unreadable(path: &Path, error: &std::io::Error) -> ModelError {
    ModelError::Safetensors(format!("cannot read {}: {error}", path.display()))
}

/// The files an index names, all beside it.
fn indexed_files(index: &str) -> Result<BTreeSet<String>> {
    let bad = |what: String| ModelError::Safetensors(format!("{INDEX}: {what}"));
    let index: Value = serde_json::from_str(index).map_err(|error| bad(error.to_string()))?;
    let files = index["weight_map"].as_object();
    let files = files.ok_or_else(|| bad("no weight_map".to_owned()))?;
    let plain = |file: &Value| {
        let name = file.as_str()?;
        let mut parts = Path::new(name).components();
        let one = matches!(
            (parts.next(), parts.next()),
            (Some(Component::Normal(_)), None)
        );
        one.then(|| name.to_owned())
    };
    let named = |file| plain(file).ok_or_else(|| bad(format!("{file} is not a file beside it")));
    files.values().map(named).collect()
}

/// Every tensor of a file.
fn parse(file: &[u8]) -> Result<HashMap<String, Entry>> {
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
    header
        .into_iter()
        .filter(|(name, _)| name != "__metadata__")
        .map(|(name, fields)| {
            let entry = entry(&fields, data..file.len())
                .ok_or_else(|| bad(&format!("tensor {name} is malformed: {fields}")))?;
            Ok((name, entry))
        })
        .collect()
}

/// The tensor of a header's `fields`, if its bytes are among those `stored`
/// after the header and as many as its shape takes.
fn entry(fields: &Value, stored: Range<usize>) -> Option<Entry> {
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
    let fits = end <= stored.len() && end.checked_sub(start) == Some(bytes);
    fits.then_some(Entry {
        dtype,
        shape,
        bytes: stored.start + start..stored.start + end,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let length = (header.len() as u64).to_le_bytes();
        [&length, header.as_bytes(), data].concat()
    }

    fn one(fields: &str) -> Result<HashMap<String, Entry>> {
        parse(&file(&format!(r#"{{"a": {fields}}}"#), &[0; 12]))
    }

    #[test]
    fn a_tensor_is_where_its_offsets_say() {
        let header = r#"{"__metadata__": {"format": "pt"},
            "norm": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
            "codes": {"dtype": "U8", "shape": [3, 1], "data_offsets": [9, 12]},
            "fc": {"dtype": "F32", "shape": [2, 1], "data_offsets": [4, 12]}}"#;
        let tensors = parse(&file(header, &[0; 12])).unwrap();
        assert_eq!(tensors.len(), 3);
        let data = LENGTH_BYTES + header.len();
        let want = Entry {
            dtype: Dtype::F32,
            shape: vec![2, 1],
            bytes: data + 4..data + 12,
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
    fn an_index_names_files_beside_it() {
        let index = |file: &str| {
            let map = format!(r#"{{"a": "m-1.safetensors", "b": "{file}", "c": "{file}"}}"#);
            indexed_files(&format!(r#"{{"weight_map": {map}}}"#))
        };
        let want = ["m-1.safetensors", "m-2.safetensors"].map(str::to_owned);
        assert_eq!(index("m-2.safetensors").unwrap(), BTreeSet::from(want));
        for file in ["", ".", "..", "../m", "/m", "a/m"] {
            assert!(index(file).is_err(), "{file}");
        }
        assert!(indexed_files("{}").is_err());
    }

    #[test]
    fn a_file_without_a_whole_header_is_refused() {
        let cut = &file("{}", &[])[..LENGTH_BYTES + 1];
        for bytes in [&[][..], &[0; 7], &[0xff; 8], cut, &file("[]", &[])] {
            assert!(parse(bytes).is_err(), "{bytes:?}");
        }
    }
}
