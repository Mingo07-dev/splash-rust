//! The memory that what clients send may take, counted before it is taken.
//!
//! Every request reserves its part of one amount, and one that finds too little
//! left is refused, so that no number of requests takes more than that: for its
//! body twice its length, as sent and then parsed, and the parsed values' own
//! size, until its prompt is ready; for its pictures all their pixels, from
//! before the first is decoded until the engine is done with the job.
//!
//! What is not counted is bounded where it is made. A picture's file, 32 MiB at
//! most, and what its decoder takes, 0.8 GB at most, are there once in the whole
//! server (`server::pictures::Line`). A prompt's text is copied while it is
//! rendered, and is 32 MiB at most whatever its pictures take; a longer one is
//! copied once, and refused.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::ApiError;

/// What all requests may hold together. One can take a quarter for its body, a
/// little more if it has very many values, and 0.3 GB for pictures that fill a
/// context of 128K tokens.
pub(crate) const MOST_BYTES: usize = 1 << 30;

pub(crate) struct Memory {
    left: Arc<AtomicUsize>,
}

impl Memory {
    pub fn new(bytes: usize) -> Self {
        Self {
            left: Arc::new(AtomicUsize::new(bytes)),
        }
    }

    /// Takes `bytes` for `what`, unless less than that is left.
    pub fn reserve(&self, bytes: usize, what: &str) -> Result<Reserved, ApiError> {
        let taken = self
            .left
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(bytes)
            });
        match taken {
            Ok(_) => Ok(Reserved {
                bytes,
                left: Arc::clone(&self.left),
            }),
            Err(_) => Err(ApiError::new(
                503,
                "frontend_overloaded",
                format!("{what} capacity is exhausted; retry shortly"),
            )),
        }
    }
}

/// A part of the memory, given back when dropped.
pub struct Reserved {
    bytes: usize,
    left: Arc<AtomicUsize>,
}

impl Drop for Reserved {
    fn drop(&mut self) {
        self.left.fetch_add(self.bytes, Ordering::AcqRel);
    }
}

impl fmt::Debug for Reserved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Reserved({})", self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_reserved_is_missing_until_it_is_given_back() {
        let memory = Memory::new(100);
        let most = memory.reserve(60, "body").unwrap();
        let refused = memory.reserve(41, "body").unwrap_err();
        assert_eq!((refused.status, refused.code), (503, "frontend_overloaded"));
        assert_eq!(refused.message, "body capacity is exhausted; retry shortly");
        let rest = memory.reserve(40, "body").unwrap();
        drop(most);
        assert!(memory.reserve(61, "body").is_err());
        drop(rest);
        assert!(memory.reserve(100, "body").is_ok());
    }
}
