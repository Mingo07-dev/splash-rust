//! A GGUF file mapped into memory, with zero-copy views of its tensors.

use std::path::Path;

use memmap2::Mmap;

use crate::error::{GgufError, Result};
use crate::header::{Header, parse_header};
use crate::tensor::{TensorIndex, parse_tensor_infos};
use crate::tensor_type::TensorType;

/// A GGUF file mapped into memory, with its parsed header and tensor index.
pub struct GgufFile {
    /// Read-only mapping of the whole file.
    mmap: Mmap,
    /// Metadata and layout parsed from the header.
    header: Header,
    /// Tensor-info table parsed after the header.
    index: TensorIndex,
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
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|err| io_error(path, err))?;
        // SAFETY: the mapping is read-only. The file must not be truncated or
        // modified while it is mapped, which callers of this crate do not do.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|err| io_error(path, err))?;
        let file_len = mmap.len() as u64;
        let header = parse_header(&mmap)?;
        let index = parse_tensor_infos(&mmap, &header, file_len)?;
        Ok(Self {
            mmap,
            header,
            index,
        })
    }

    /// The metadata and layout parsed from the file header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// The tensor-info table of the file, in file order.
    pub fn tensors(&self) -> &TensorIndex {
        &self.index
    }

    /// Length of the mapped file, in bytes.
    pub fn file_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// Returns a view of the data of the tensor named `name`, or [`None`].
    ///
    /// The bytes are the mapped ones: no copy is made, and the mapping must
    /// outlive the view.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let info = self.index.get(name)?;
        let start = self.index.data_offset().checked_add(info.offset)?;
        let end = start.checked_add(info.n_bytes)?;
        let start = usize::try_from(start).ok()?;
        let end = usize::try_from(end).ok()?;
        Some(TensorView {
            name: info.name.as_str(),
            dtype: info.dtype,
            dims: &info.dims,
            bytes: &self.mmap[start..end],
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

    #[test]
    fn a_missing_file_is_an_io_error() {
        let path =
            std::env::temp_dir().join(format!("splash-gguf-{}-missing.gguf", std::process::id()));

        assert!(matches!(GgufFile::open(&path), Err(GgufError::Io(_))));
    }
}
