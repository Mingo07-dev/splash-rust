//! The system's zlib, for the streams and checksums of a PNG.

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void};

const OK: c_int = 0;
const STREAM_END: c_int = 1;
const BUF_ERROR: c_int = -5;

/// `z_stream`.
#[repr(C)]
struct Stream {
    next_in: *const u8,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: Option<unsafe extern "C" fn()>,
    zfree: Option<unsafe extern "C" fn()>,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

#[link(name = "z")]
unsafe extern "C" {
    fn zlibVersion() -> *const c_char;
    fn inflateInit_(stream: *mut Stream, version: *const c_char, size: c_int) -> c_int;
    fn inflate(stream: *mut Stream, flush: c_int) -> c_int;
    fn inflateEnd(stream: *mut Stream) -> c_int;
    fn compressBound(len: c_ulong) -> c_ulong;
    fn compress2(
        out: *mut u8,
        out_len: *mut c_ulong,
        data: *const u8,
        len: c_ulong,
        level: c_int,
    ) -> c_int;
    #[link_name = "crc32"]
    fn zlib_crc32(crc: c_ulong, data: *const u8, len: c_uint) -> c_ulong;
}

/// The CRC-32 of the parts one after the other.
pub(crate) fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = 0;
    for part in parts.iter().flat_map(|part| part.chunks(1 << 30)) {
        // SAFETY: the pointer and length are those of a live slice.
        crc = unsafe { zlib_crc32(crc, part.as_ptr(), part.len() as c_uint) };
    }
    crc as u32
}

/// `data` as a zlib stream, compressed as fast as zlib can.
pub(crate) fn compress(data: &[u8]) -> Option<Vec<u8>> {
    let length = c_ulong::try_from(data.len()).ok()?;
    // SAFETY: a computation on a number.
    let mut written = unsafe { compressBound(length) };
    let mut out = vec![0; usize::try_from(written).ok()?];
    // SAFETY: `out` holds the `written` bytes zlib is told it may fill, and
    // `data` the `length` bytes it reads.
    let status = unsafe { compress2(out.as_mut_ptr(), &mut written, data.as_ptr(), length, 1) };
    out.truncate(written as usize);
    (status == OK).then_some(out)
}

/// What one call of [`Inflater::fill`] found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Filled {
    /// The output is full.
    Full,
    /// The input ended, or the stream did, before the output was full; holds
    /// the bytes written.
    Short(usize),
    /// The stream is corrupt.
    Broken,
}

/// A zlib stream being read from one slice of input.
pub(crate) struct Inflater<'a> {
    /// Boxed: zlib keeps the address it was started at.
    stream: Box<Stream>,
    input: &'a [u8],
    ended: bool,
}

impl<'a> Inflater<'a> {
    pub(crate) fn new(input: &'a [u8]) -> Option<Self> {
        let mut stream = Box::new(Stream {
            next_in: std::ptr::null(),
            avail_in: 0,
            total_in: 0,
            next_out: std::ptr::null_mut(),
            avail_out: 0,
            total_out: 0,
            msg: std::ptr::null(),
            state: std::ptr::null_mut(),
            zalloc: None,
            zfree: None,
            opaque: std::ptr::null_mut(),
            data_type: 0,
            adler: 0,
            reserved: 0,
        });
        // SAFETY: the stream is zeroed as zlib asks, stays at its address
        // until dropped, and its size is passed for zlib to check.
        let status =
            unsafe { inflateInit_(&mut *stream, zlibVersion(), size_of::<Stream>() as c_int) };
        (status == OK).then_some(Self {
            stream,
            input,
            ended: false,
        })
    }

    /// Whether zlib has reached the end of the stream.
    pub(crate) fn ended(&self) -> bool {
        self.ended
    }

    /// Inflates until `output` is full or nothing more comes.
    pub(crate) fn fill(&mut self, output: &mut [u8]) -> Filled {
        let mut written = 0;
        while written < output.len() {
            let taken = self.input.len().min(1 << 30);
            let room = (output.len() - written).min(1 << 30);
            self.stream.next_in = self.input.as_ptr();
            self.stream.avail_in = taken as c_uint;
            self.stream.next_out = output[written..].as_mut_ptr();
            self.stream.avail_out = room as c_uint;
            // SAFETY: the stream was started, and its input and output
            // pointers and lengths are within live slices.
            let status = unsafe { inflate(&mut *self.stream, 0) };
            let read = taken - self.stream.avail_in as usize;
            let made = room - self.stream.avail_out as usize;
            self.input = &self.input[read..];
            written += made;
            self.ended |= status == STREAM_END;
            match status {
                OK | BUF_ERROR if read > 0 || made > 0 => {}
                OK | BUF_ERROR | STREAM_END => break,
                _ => return Filled::Broken,
            }
        }
        if written == output.len() {
            Filled::Full
        } else {
            Filled::Short(written)
        }
    }
}

impl Drop for Inflater<'_> {
    fn drop(&mut self) {
        // SAFETY: the stream was started and is ended once.
        unsafe { inflateEnd(&mut *self.stream) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// zlib.compress(b"abcabcabc")
    const STREAM: [u8; 13] = [120, 156, 75, 76, 74, 78, 4, 35, 0, 17, 61, 3, 115];

    #[test]
    fn a_stream_fills_outputs_in_turn() {
        let mut inflater = Inflater::new(&STREAM).unwrap();
        let mut first = [0; 4];
        assert_eq!(inflater.fill(&mut first), Filled::Full);
        assert_eq!(&first, b"abca");
        let mut rest = [0; 9];
        assert_eq!(inflater.fill(&mut rest), Filled::Short(5));
        assert_eq!(&rest[..5], b"bcabc");
    }

    #[test]
    fn a_cut_or_corrupt_stream_is_told() {
        let mut output = [0; 9];
        let cut = Inflater::new(&STREAM[..4]).unwrap().fill(&mut output);
        assert!(matches!(cut, Filled::Short(n) if n < 9), "{cut:?}");
        let corrupt = Inflater::new(b"not zlib").unwrap().fill(&mut output);
        assert_eq!(corrupt, Filled::Broken);
    }

    #[test]
    fn what_is_compressed_inflates_back() {
        let mut output = [0; 9];
        let stream = compress(b"abcabcabc").unwrap();
        let mut inflater = Inflater::new(&stream).unwrap();
        assert_eq!(inflater.fill(&mut output), Filled::Full);
        assert_eq!(&output, b"abcabcabc");
        assert!(inflater.ended());
    }

    #[test]
    fn crc_of_parts_is_that_of_the_whole() {
        assert_eq!(crc32(&[b"1234", b"56789"]), 0xcbf4_3926);
    }
}
