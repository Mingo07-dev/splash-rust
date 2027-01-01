//! A GGUF file, whole or split, mapped into memory, with zero-copy views of its
//! tensors.

use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::{GgufError, Result};
use crate::header::{Header, parse_header};
use crate::tensor::{TensorIndex, parse_tensor_infos};
use crate::tensor_type::TensorType;

/// A GGUF file mapped into memory, with its parsed header and tensor index.
pub struct GgufFile {
    /// The whole file, or the parts it is split into.
    parts: Vec<Part>,
    /// Metadata and layout parsed from the header, of the first part if split:
    /// the others have only their place in the split.
    header: Header,
    /// Tensor-info tables parsed after the headers, one after another.
    index: TensorIndex,
}

/// One file on the disk.
struct Part {
    /// Read-only mapping of all of it.
    mmap: Mmap,
    /// Offset of its tensor data section.
    data_offset: u64,
}

/// Zero-copy view of one tensor's data inside a mapped GGUF file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorView<'a> {
    /// Tensor name, as stored in the file.
    pub name: &'a str,
    /// ggml type of the tensor data.
    pub dtype: TensorType,
    /// Dimensions as stored in the file, fastest-varying first (ggml order).
    pub dims: &'a [u64],
    /// The tensor bytes, exactly as mapped, without any copy.
    pub bytes: &'a [u8],
}

impl GgufFile {
    /// Maps `path` into memory, then parses its header and tensor-info table.
    /// If it is the first part of a split file, the others are opened too, from
    /// the same folder.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let (part, header, mut index) = map(path)?;
        let mut parts = vec![part];
        let split = Split::of(&header)?;
        if split.no != 0 {
            let part = format!(
                "{} is part {}: open the first",
                path.display(),
                split.no + 1
            );
            return Err(GgufError::Split(part));
        }
        for no in 1..split.count {
            let path = part_path(path, no, split.count)?;
            let (part, header, tensors) = map(&path)?;
            let found = Split::of(&header)?;
            if (found.no, found.count) != (no, split.count) {
                let place = format!(
                    "{} is not part {} of {}",
                    path.display(),
                    no + 1,
                    split.count
                );
                return Err(GgufError::Split(place));
            }
            index.append(tensors, parts.len())?;
            parts.push(part);
        }
        if let Some(tensors) = split.tensors.filter(|&count| count != index.len() as u64) {
            let found = index.len();
            let count = format!("{found} tensors in all parts, not {tensors}");
            return Err(GgufError::Split(count));
        }
        Ok(Self {
            parts,
            header,
            index,
        })
    }

    /// The metadata and layout parsed from the file header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// The tensor-info table of the file, in file order, that of every part.
    pub fn tensors(&self) -> &TensorIndex {
        &self.index
    }

    /// Length of the mapped file, in bytes, all parts together.
    pub fn file_len(&self) -> u64 {
        self.parts.iter().map(|part| part.mmap.len() as u64).sum()
    }

    /// Returns a view of the data of the tensor named `name`, or [`None`].
    ///
    /// The bytes are the mapped ones: no copy is made, and the mapping must
    /// outlive the view.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let info = self.index.get(name)?;
        let part = self.parts.get(info.part)?;
        let start = part.data_offset.checked_add(info.offset)?;
        let end = start.checked_add(info.n_bytes)?;
        let start = usize::try_from(start).ok()?;
        let end = usize::try_from(end).ok()?;
        Some(TensorView {
            name: info.name.as_str(),
            dtype: info.dtype,
            dims: &info.dims,
            bytes: &part.mmap[start..end],
        })
    }
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The mapping itself would print every byte of the file.
        f.debug_struct("GgufFile")
            .field("file_len", &self.file_len())
            .field("version", &self.header.version)
            .field("tensor_count", &self.index.len())
            .finish()
    }
}

/// Maps one file and parses what precedes its tensor data.
fn map(path: &Path) -> Result<(Part, Header, TensorIndex)> {
    let file = std::fs::File::open(path).map_err(|err| io_error(path, err))?;
    // SAFETY: the mapping is read-only. The file must not be truncated or
    // modified while it is mapped, which callers of this crate do not do.
    let mmap = unsafe { Mmap::map(&file) }.map_err(|err| io_error(path, err))?;
    let header = parse_header(&mmap)?;
    let index = parse_tensor_infos(&mmap, &header, mmap.len() as u64)?;
    let data_offset = index.data_offset();
    Ok((Part { mmap, data_offset }, header, index))
}

/// The place of a file in a split, as llama.cpp's gguf-split writes it.
struct Split {
    /// From 0.
    no: u64,
    /// 1 of a whole file.
    count: u64,
    /// Of all parts.
    tensors: Option<u64>,
}

impl Split {
    fn of(header: &Header) -> Result<Self> {
        let metadata = &header.metadata;
        Ok(Self {
            no: metadata.get_u64("split.no")?.unwrap_or(0),
            count: metadata.get_u64("split.count")?.unwrap_or(1),
            tensors: metadata.get_u64("split.tensors.count")?,
        })
    }
}

/// The path of part `no`, from 0, of the `count` whose first is at `first`.
fn part_path(first: &Path, no: u64, count: u64) -> Result<PathBuf> {
    let ending = |no: u64| format!("-{:05}-of-{count:05}.gguf", no + 1);
    let name = first.file_name().and_then(|name| name.to_str());
    let stem = name.and_then(|name| name.strip_suffix(&ending(0)));
    let stem = stem.ok_or_else(|| {
        let named = format!("{} does not end in {}", first.display(), ending(0));
        GgufError::Split(named)
    })?;
    Ok(first.with_file_name(format!("{stem}{}", ending(no))))
}

/// Asks the system to read `bytes` of a mapped file from the disk, without
/// waiting for them: many far apart come together, not one after another as
/// they are touched. Only a hint: a refusal is ignored.
pub fn prefetch(bytes: &[u8]) {
    // SAFETY: `MADV_WILLNEED` changes neither the memory's contents nor its
    // access, and the range is that of a live slice.
    unsafe {
        let start = bytes.as_ptr().cast_mut().cast();
        libc::madvise(start, bytes.len(), libc::MADV_WILLNEED);
    }
}

/// Maps a failure to read or map `path` to a crate error.
fn io_error(path: &Path, err: std::io::Error) -> GgufError {
    GgufError::Io(format!("{}: {err}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::Writer;

    /// The 16 little-endian bytes of `[1.0, 2.0, 3.0, 4.0]`.
    fn f32_data() -> Vec<u8> {
        let mut data = Vec::new();
        for value in [1.0f32, 2.0, 3.0, 4.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        data
    }

    /// Header of a file holding one 4-element F32 tensor named `w`, padded to
    /// the 32-byte alignment, then `data`. The table ends at byte 57, so the
    /// tensor data starts at byte 64.
    fn file_bytes(data: &[u8]) -> Vec<u8> {
        let mut writer = Writer::default();
        writer.bytes(b"GGUF").u32(3).u64(1).u64(0);
        writer.string("w").u32(1).u64(4).u32(0).u64(0);
        let mut buf = writer.finish();
        buf.resize(buf.len().next_multiple_of(32), 0);
        buf.extend_from_slice(data);
        buf
    }

    /// Writes the fixture of `tag` to the temporary directory and returns its
    /// path; the test that wrote it removes the file when it is done.
    fn fixture(tag: &str, data: &[u8]) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("splash-gguf-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&path, file_bytes(data)).expect("the fixture is written");
        path
    }

    #[test]
    fn a_tensor_is_viewed_in_place() {
        let data = f32_data();
        let path = fixture("view", &data);
        let file = GgufFile::open(&path).expect("the fixture maps");

        assert_eq!(file.file_len(), 64 + data.len() as u64);
        assert_eq!(file.tensors().len(), 1);
        assert_eq!(file.tensors().data_offset(), 64);
        assert_eq!(file.header().version, 3);

        let view = file.tensor("w").expect("tensor w is in the file");
        assert_eq!(view.name, "w");
        assert_eq!(view.dtype, TensorType::F32);
        assert_eq!(view.dims, [4u64].as_slice());
        assert_eq!(view.bytes.len(), 16);
        assert_eq!(view.bytes, data.as_slice());

        std::fs::remove_file(&path).expect("the fixture is removed");
    }

    #[test]
    fn a_name_outside_the_table_has_no_view() {
        let path = fixture("unknown", &f32_data());
        let file = GgufFile::open(&path).expect("the fixture maps");

        assert_eq!(file.tensor("x"), None);
        assert_eq!(file.tensors().len(), 1);

        std::fs::remove_file(&path).expect("the fixture is removed");
    }

    #[test]
    fn a_file_shorter_than_its_tensors_is_rejected() {
        let data = f32_data();
        let path = fixture("cut", &data[..data.len() - 4]);

        assert!(matches!(
            GgufFile::open(&path),
            Err(GgufError::TensorOutOfBounds { .. })
        ));

        std::fs::remove_file(&path).expect("the fixture is removed");
    }

    /// A part that holds one F32 tensor of these values.
    fn part_bytes(split: Option<[u16; 2]>, tensor: &str, values: [f32; 4]) -> Vec<u8> {
        let mut writer = Writer::default();
        writer.bytes(b"GGUF").u32(3).u64(1);
        writer.u64(3 * u64::from(split.is_some()));
        if let Some([no, count]) = split {
            writer.string("split.no").u32(2).u16(no);
            writer.string("split.count").u32(2).u16(count);
            writer.string("split.tensors.count").u32(5).i32(2);
        }
        writer.string(tensor).u32(1).u64(4).u32(0).u64(0);
        let mut buf = writer.finish();
        buf.resize(buf.len().next_multiple_of(32), 0);
        buf.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        buf
    }

    /// Opens the file split into `parts`, written to a folder of their own,
    /// from its part `from`.
    fn open_split(tag: &str, parts: &[Vec<u8>], from: usize) -> Result<GgufFile> {
        let folder = std::env::temp_dir().join(format!("splash-gguf-{}-{tag}", std::process::id()));
        std::fs::create_dir(&folder).expect("the folder is new");
        let paths: Vec<_> = (1..=parts.len())
            .map(|no| folder.join(format!("m-{no:05}-of-00002.gguf")))
            .collect();
        for (path, bytes) in paths.iter().zip(parts) {
            std::fs::write(path, bytes).expect("the part is written");
        }
        let opened = GgufFile::open(&paths[from]);
        for path in &paths {
            std::fs::remove_file(path).expect("the part is removed");
        }
        std::fs::remove_dir(&folder).expect("the folder is empty");
        opened
    }

    fn parts(second: &str, place: [u16; 2]) -> [Vec<u8>; 2] {
        [
            part_bytes(Some([0, 2]), "a", [1.0; 4]),
            part_bytes(Some(place), second, [2.0; 4]),
        ]
    }

    #[test]
    fn a_split_file_has_the_tensors_of_every_part() {
        let file = open_split("whole", &parts("longer_name", [1, 2]), 0).unwrap();
        let names: Vec<_> = file.tensors().iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a", "longer_name"]);
        let values = |name| {
            let view = file.tensor(name).expect(name);
            crate::dequantize_to_vec(view.dtype, view.bytes).unwrap()
        };
        assert_eq!(values("a"), [1.0; 4]);
        assert_eq!(values("longer_name"), [2.0; 4]);
    }

    #[test]
    fn parts_that_do_not_make_one_file_are_refused() {
        let refused = |tag, parts: &[Vec<u8>], from| open_split(tag, parts, from).unwrap_err();
        let whole = parts("b", [1, 2]);
        assert!(matches!(refused("second", &whole, 1), GgufError::Split(_)));
        assert!(matches!(refused("lost", &whole[..1], 0), GgufError::Io(_)));
        let other = parts("b", [1, 3]);
        assert!(matches!(refused("other", &other, 0), GgufError::Split(_)));
        let twice = parts("a", [1, 2]);
        let error = refused("twice", &twice, 0);
        assert_eq!(error, GgufError::DuplicateTensor("a".to_owned()));
        let mut short = parts("b", [1, 2]);
        let first = part_bytes(Some([0, 2]), "a", [1.0; 4]);
        let at = first.windows(5).position(|w| w == [5, 0, 0, 0, 2]).unwrap();
        short[0][at + 4] = 3;
        assert!(matches!(refused("short", &short, 0), GgufError::Split(_)));
    }

    #[test]
    fn a_split_file_must_be_named_as_one() {
        let bytes = part_bytes(Some([0, 2]), "a", [1.0; 4]);
        let path =
            std::env::temp_dir().join(format!("splash-gguf-{}-part.gguf", std::process::id()));
        std::fs::write(&path, bytes).expect("the part is written");
        assert!(matches!(GgufFile::open(&path), Err(GgufError::Split(_))));
        std::fs::remove_file(&path).expect("the part is removed");
    }

    #[test]
    fn a_missing_file_is_an_io_error() {
        let path =
            std::env::temp_dir().join(format!("splash-gguf-{}-missing.gguf", std::process::id()));

        assert!(matches!(GgufFile::open(&path), Err(GgufError::Io(_))));
    }
}
