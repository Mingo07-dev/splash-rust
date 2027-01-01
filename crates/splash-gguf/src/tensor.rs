//! Tensor-info table parsing and lookup.

use std::collections::HashMap;

use crate::error::{GgufError, Result};
use crate::header::Header;
use crate::reader::Reader;
use crate::tensor_type::TensorType;

/// Maximum number of dimensions a ggml tensor may declare.
const MAX_DIMS: u32 = 4;

/// Upper bound on the number of entries reserved from the file's tensor count.
const MAX_PREALLOCATED_TENSORS: u64 = 4096;

/// One entry of the tensor-info table.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// Tensor name, as stored in the file.
    pub name: String,
    /// ggml type of the tensor data.
    pub dtype: TensorType,
    /// Dimensions as stored in the file, fastest-varying first (ggml order).
    pub dims: Vec<u64>,
    /// Offset of the data, relative to the data section of its part.
    pub offset: u64,
    /// Size of the data in bytes.
    pub n_bytes: u64,
    /// The part of a split file that holds the data; 0 of a whole one.
    pub part: usize,
}

impl TensorInfo {
    /// Number of elements of the tensor: the product of its dimensions.
    ///
    /// The product is checked not to overflow while the table is parsed.
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().copied().product()
    }
}

/// The tensor-info table of a GGUF file, in file order, with name lookup.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorIndex {
    /// Absolute file offset of the tensor data section, in the first part.
    data_offset: u64,
    /// Tensor infos, in file order.
    tensors: Vec<TensorInfo>,
    /// Maps each tensor name to its position in `tensors`.
    by_name: HashMap<String, usize>,
}

impl TensorIndex {
    /// Absolute file offset of the tensor data section, in the first part of a
    /// split file.
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Takes the tensors of a split file's next `part` after its own.
    pub(crate) fn append(&mut self, other: TensorIndex, part: usize) -> Result<()> {
        for tensor in other.tensors {
            let index = self.tensors.len();
            if self.by_name.insert(tensor.name.clone(), index).is_some() {
                return Err(GgufError::DuplicateTensor(tensor.name));
            }
            self.tensors.push(TensorInfo { part, ..tensor });
        }
        Ok(())
    }

    /// Returns the tensor named `name`.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&index| &self.tensors[index])
    }

    /// Iterates over the tensors in file order.
    pub fn iter(&self) -> std::slice::Iter<'_, TensorInfo> {
        self.tensors.iter()
    }

    /// Number of tensors in the table.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the file declares no tensor at all.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Parses `header.tensor_count` tensor infos starting at
/// `header.tensor_infos_offset` of `buf`, and checks every tensor against a
/// file of `file_len` bytes.
///
/// `header.alignment` must be non-zero, as [`parse_header`](crate::parse_header)
/// guarantees.
pub fn parse_tensor_infos(buf: &[u8], header: &Header, file_len: u64) -> Result<TensorIndex> {
    let mut reader = Reader::new(buf);
    let skip = u64::try_from(header.tensor_infos_offset).unwrap_or(u64::MAX);
    reader.bytes(skip)?;

    // The count comes from the file: reserve at most a few thousand entries.
    let reserve = header.tensor_count.min(MAX_PREALLOCATED_TENSORS);
    let mut tensors = Vec::with_capacity(reserve as usize);
    let mut by_name = HashMap::new();
    for _ in 0..header.tensor_count {
        let tensor = read_entry(&mut reader)?;
        if by_name.contains_key(&tensor.name) {
            return Err(GgufError::DuplicateTensor(tensor.name));
        }
        by_name.insert(tensor.name.clone(), tensors.len());
        tensors.push(tensor);
    }

    let table_end = u64::try_from(reader.pos()).unwrap_or(u64::MAX);
    // Rounding up can only overflow for an absurd general.alignment.
    let data_offset =
        align_up(table_end, header.alignment).ok_or(GgufError::BadAlignment(header.alignment))?;

    check_bounds(&tensors, data_offset, header.alignment, file_len)?;
    check_overlaps(&tensors)?;

    Ok(TensorIndex {
        data_offset,
        tensors,
        by_name,
    })
}

/// Reads one tensor-info entry: name, dimensions, type and offset.
fn read_entry(reader: &mut Reader<'_>) -> Result<TensorInfo> {
    let name = reader.string()?;
    let n_dims = reader.u32()?;
    if n_dims == 0 || n_dims > MAX_DIMS {
        return Err(GgufError::TooManyDims { name, n_dims });
    }

    let mut dims = Vec::with_capacity(n_dims as usize);
    for _ in 0..n_dims {
        dims.push(reader.u64()?);
    }

    let n_elements =
        dims.iter().try_fold(
            1_u64,
            |acc, &dim| if dim == 0 { None } else { acc.checked_mul(dim) },
        );
    let Some(n_elements) = n_elements else {
        return Err(GgufError::BadShape { name });
    };

    let type_id = reader.u32()?;
    let Some(dtype) = TensorType::from_u32(type_id) else {
        return Err(GgufError::UnknownTensorType { name, type_id });
    };
    if dims[0] % dtype.block_size() != 0 {
        return Err(GgufError::BadShape { name });
    }
    let Some(n_bytes) = dtype.row_bytes(n_elements) else {
        return Err(GgufError::BadShape { name });
    };
    let offset = reader.u64()?;

    Ok(TensorInfo {
        name,
        dtype,
        dims,
        offset,
        n_bytes,
        part: 0,
    })
}

/// Checks the alignment and the file bounds of every tensor, in file order.
fn check_bounds(
    tensors: &[TensorInfo],
    data_offset: u64,
    alignment: u64,
    file_len: u64,
) -> Result<()> {
    for tensor in tensors {
        if tensor.offset % alignment != 0 {
            return Err(GgufError::MisalignedTensor {
                name: tensor.name.clone(),
                offset: tensor.offset,
                alignment,
            });
        }
        let end = data_offset
            .checked_add(tensor.offset)
            .and_then(|sum| sum.checked_add(tensor.n_bytes));
        // An overflowed end is out of bounds as much as a past-the-end one.
        if !end.is_some_and(|end| end <= file_len) {
            return Err(GgufError::TensorOutOfBounds {
                name: tensor.name.clone(),
                file_len,
            });
        }
    }
    Ok(())
}

/// Reports two tensors whose byte ranges share at least one byte.
fn check_overlaps(tensors: &[TensorInfo]) -> Result<()> {
    let mut spans: Vec<(u64, u64, usize)> = tensors
        .iter()
        .enumerate()
        .map(|(index, tensor)| (tensor.offset, tensor.n_bytes, index))
        .collect();
    spans.sort_unstable_by_key(|span| span.0);

    for window in spans.windows(2) {
        let (prev_offset, prev_bytes, prev_index) = window[0];
        let (next_offset, _, next_index) = window[1];
        if prev_offset
            .checked_add(prev_bytes)
            .is_none_or(|end| end > next_offset)
        {
            return Err(GgufError::TensorOverlap {
                first: tensors[prev_index].name.clone(),
                second: tensors[next_index].name.clone(),
            });
        }
    }
    Ok(())
}

/// Rounds `pos` up to a multiple of `alignment`, which is never zero.
fn align_up(pos: u64, alignment: u64) -> Option<u64> {
    let remainder = pos % alignment;
    if remainder == 0 {
        return Some(pos);
    }
    pos.checked_add(alignment - remainder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::GgufError;
    use crate::header::parse_header;
    use crate::test_support::Writer;

    /// Builds a GGUF file holding one entry per tensor and no metadata, so the
    /// alignment stays at its default of 32.
    fn gguf(tensors: &[(&str, &[u64], u32, u64)]) -> Vec<u8> {
        let mut writer = Writer::default();
        writer
            .bytes(b"GGUF")
            .u32(3)
            .u64(tensors.len() as u64)
            .u64(0);
        for &(name, dims, type_id, offset) in tensors {
            writer.string(name).u32(dims.len() as u32);
            for &dim in dims {
                writer.u64(dim);
            }
            writer.u32(type_id).u64(offset);
        }
        writer.finish()
    }

    /// Parses the tensor infos of a file of `file_len` bytes.
    fn index_of(buf: &[u8], file_len: u64) -> Result<TensorIndex> {
        let header = parse_header(buf)?;
        parse_tensor_infos(buf, &header, file_len)
    }

    /// Parses `buf` and returns the error it fails with.
    fn error_of(buf: &[u8], file_len: u64) -> GgufError {
        index_of(buf, file_len).expect_err("a malformed table must fail")
    }

    #[test]
    fn parses_a_table_of_two_tensors() {
        let buf = gguf(&[("a", &[64u64], 8, 0), ("b", &[4u64, 2], 0, 96)]);
        let data_offset = buf.len().next_multiple_of(32) as u64;
        let index = index_of(&buf, data_offset + 128).expect("a valid table");

        assert_eq!(index.data_offset(), data_offset);
        assert!(index.data_offset() >= buf.len() as u64);
        assert_eq!(index.data_offset() % 32, 0);
        assert_eq!(index.len(), 2);
        assert!(!index.is_empty());
        assert_eq!(index.get("a").expect("tensor a").n_bytes, 68);
        assert_eq!(index.get("b").expect("tensor b").n_bytes, 32);
        assert_eq!(index.get("b").expect("tensor b").n_elements(), 8);
        assert_eq!(index.get("c"), None);
        assert_eq!(
            index.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
    }

    #[test]
    fn a_misaligned_tensor_is_rejected() {
        let buf = gguf(&[("a", &[64u64], 8, 16)]);
        assert_eq!(
            error_of(&buf, u64::MAX),
            GgufError::MisalignedTensor {
                name: "a".to_owned(),
                offset: 16,
                alignment: 32
            }
        );
    }

    #[test]
    fn a_tensor_beyond_the_file_is_rejected() {
        let buf = gguf(&[("a", &[64u64], 8, 0)]);
        let data_offset = index_of(&buf, u64::MAX)
            .expect("the file is long enough")
            .data_offset();
        assert!(matches!(
            index_of(&buf, data_offset + 67),
            Err(GgufError::TensorOutOfBounds { .. })
        ));
        assert!(index_of(&buf, data_offset + 68).is_ok());
    }

    #[test]
    fn overlapping_tensors_are_rejected() {
        let buf = gguf(&[("a", &[64u64], 8, 0), ("b", &[32u64], 0, 64)]);
        assert_eq!(
            error_of(&buf, u64::MAX),
            GgufError::TensorOverlap {
                first: "a".to_owned(),
                second: "b".to_owned()
            }
        );
    }

    #[test]
    fn a_duplicate_name_is_rejected() {
        let buf = gguf(&[("a", &[64u64], 8, 0), ("a", &[64u64], 8, 0)]);
        assert_eq!(
            error_of(&buf, u64::MAX),
            GgufError::DuplicateTensor("a".to_owned())
        );
    }

    #[test]
    fn an_unknown_type_id_is_rejected() {
        let buf = gguf(&[("a", &[64u64], 31, 0)]);
        assert_eq!(
            error_of(&buf, u64::MAX),
            GgufError::UnknownTensorType {
                name: "a".to_owned(),
                type_id: 31
            }
        );
    }

    #[test]
    fn the_dimension_count_is_checked() {
        assert_eq!(
            error_of(&gguf(&[("a", &[], 0, 0)]), u64::MAX),
            GgufError::TooManyDims {
                name: "a".to_owned(),
                n_dims: 0
            }
        );
        assert_eq!(
            error_of(&gguf(&[("a", &[1u64, 2, 3, 4, 5], 0, 0)]), u64::MAX),
            GgufError::TooManyDims {
                name: "a".to_owned(),
                n_dims: 5
            }
        );
    }

    #[test]
    fn a_shape_that_does_not_fit_its_type_is_rejected() {
        // 33 elements are not a multiple of the Q8_0 block size.
        assert_eq!(
            error_of(&gguf(&[("a", &[33u64], 8, 0)]), u64::MAX),
            GgufError::BadShape {
                name: "a".to_owned()
            }
        );
        // A zero dimension would give a zero-element tensor.
        assert_eq!(
            error_of(&gguf(&[("a", &[0u64], 0, 0)]), u64::MAX),
            GgufError::BadShape {
                name: "a".to_owned()
            }
        );
    }

    #[test]
    fn a_truncated_table_is_reported_as_truncated() {
        let buf = gguf(&[("a", &[64u64], 8, 0), ("b", &[4u64, 2], 0, 96)]);
        let cut = buf.len() - 3;
        assert!(matches!(
            index_of(&buf[..cut], u64::MAX),
            Err(GgufError::Truncated { .. })
        ));
    }
}
