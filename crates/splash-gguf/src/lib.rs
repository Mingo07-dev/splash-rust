//! GGUF reader and dequantisation, unofficial Splash port.

pub mod error;
pub mod header;
mod reader;

pub use crate::error::{GgufError, Result};
pub use crate::header::{Header, Metadata, Value, ValueType, parse_header};

/// Name of this crate.
pub const CRATE_NAME: &str = "splash-gguf";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
