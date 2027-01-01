//! GGUF reader and dequantisation, unofficial Splash port.

pub mod dequant;
pub mod error;
pub mod file;
mod grids;
pub mod header;
mod reader;
pub mod tensor;
pub mod tensor_type;
#[cfg(test)]
mod test_support;

pub use crate::dequant::{dequantize, dequantize_to_vec};
pub use crate::error::{GgufError, Result};
pub use crate::file::{GgufFile, TensorView, prefetch};
pub use crate::header::{Header, Metadata, Value, ValueType, parse_header};
pub use crate::tensor::{TensorIndex, TensorInfo, parse_tensor_infos};
pub use crate::tensor_type::TensorType;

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
