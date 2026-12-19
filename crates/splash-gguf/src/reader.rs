//! Little-endian cursor over a byte slice.

use crate::error::{GgufError, Result};

/// Reads little-endian values from a byte slice, tracking the current position.
#[derive(Debug, Default)]
pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    /// Creates a reader positioned at the start of `buf`.
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// Offset of the next byte to read.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Number of bytes left after the current position.
    pub(crate) fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// Returns the next `n` bytes and advances past them.
    ///
    /// This is the only bounds check of the reader: `n` is compared as a `u64`
    /// before any conversion, so a huge length can neither overflow nor
    /// allocate.
    pub(crate) fn bytes(&mut self, n: u64) -> Result<&'a [u8]> {
        let available = u64::try_from(self.remaining()).unwrap_or(u64::MAX);
        if n > available {
            return Err(GgufError::Truncated {
                offset: self.pos,
                needed: n - available,
            });
        }
        let start = self.pos;
        // `n <= available <= buf.len()`, so the cast cannot truncate and the
        // addition cannot overflow.
        let end = start + n as usize;
        let slice = &self.buf[start..end];
        self.pos = end;
        Ok(slice)
    }

    /// Reads exactly `N` bytes as an array.
    pub(crate) fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let bytes = self.bytes(N as u64)?;
        let mut out = [0u8; N];
        // `bytes` returned exactly `N` bytes, so the lengths always match.
        out.copy_from_slice(bytes);
        Ok(out)
    }

    /// Reads an unsigned 8-bit integer.
    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    /// Reads a signed 8-bit integer.
    pub(crate) fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    /// Reads an unsigned 16-bit integer.
    pub(crate) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }

    /// Reads a signed 16-bit integer.
    pub(crate) fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take::<2>()?))
    }

    /// Reads an unsigned 32-bit integer.
    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    /// Reads a signed 32-bit integer.
    pub(crate) fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take::<4>()?))
    }

    /// Reads an unsigned 64-bit integer.
    pub(crate) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }

    /// Reads a signed 64-bit integer.
    pub(crate) fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take::<8>()?))
    }

    /// Reads a 32-bit float.
    pub(crate) fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take::<4>()?))
    }

    /// Reads a 64-bit float.
    pub(crate) fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take::<8>()?))
    }

    /// Reads a GGUF string: a `u64` byte length followed by UTF-8 bytes.
    pub(crate) fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        let offset = self.pos;
        let bytes = self.bytes(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| GgufError::InvalidUtf8 { offset })
    }
}
