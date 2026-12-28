//! The identity of a prepared picture: the first 16 bytes of the SHA-256 of
//! its grid and pixels (`digest` in `server/images.py` of paperniuk/splash
//! 1.9.1-m1.1), computed by the system's CommonCrypto.

use std::ffi::c_void;

/// `CC_SHA256_CTX`: two counters, the state and one block.
#[repr(C)]
#[derive(Default)]
struct Context {
    count: [u32; 2],
    state: [u32; 8],
    block: [u32; 16],
}

unsafe extern "C" {
    fn CC_SHA256_Init(context: *mut Context) -> i32;
    fn CC_SHA256_Update(context: *mut Context, data: *const c_void, len: u32) -> i32;
    fn CC_SHA256_Final(digest: *mut u8, context: *mut Context) -> i32;
}

/// The digest of a grid of `height` by `width` patches and its pixels.
pub(crate) fn digest(height: u32, width: u32, pixels: &[u8]) -> [u8; 16] {
    let mut head = [0; 8];
    head[..4].copy_from_slice(&height.to_le_bytes());
    head[4..].copy_from_slice(&width.to_le_bytes());
    let mut context = Context::default();
    let mut full = [0u8; 32];
    // SAFETY: the context is laid out as the library's and lives through the
    // calls; each update is given the start and length of a live slice.
    unsafe {
        CC_SHA256_Init(&mut context);
        for part in std::iter::once(&head[..]).chain(pixels.chunks(1 << 30)) {
            CC_SHA256_Update(&mut context, part.as_ptr().cast(), part.len() as u32);
        }
        CC_SHA256_Final(full.as_mut_ptr(), &mut context);
    }
    let mut first = [0; 16];
    first.copy_from_slice(&full[..16]);
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_digest_is_sha_256_of_the_grid_and_the_pixels() {
        // hashlib.sha256(struct.pack("<II", 2, 4) + b"abc").hexdigest()[:32]
        let expected = 0xddc3_24be_0f06_70c9_cb14_4de7_89ea_7493u128;
        assert_eq!(u128::from_be_bytes(digest(2, 4, b"abc")), expected);
    }
}
