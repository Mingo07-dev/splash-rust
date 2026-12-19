//! Future role: scheduler, KV cache, sampling and speculative decoding.

/// Name of this crate.
pub const CRATE_NAME: &str = "splash-engine";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
