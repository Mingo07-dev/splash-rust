//! Future role: the Qwen4 model graph (layers, attention, MoE, DFlash2 draft).

/// Name of this crate.
pub const CRATE_NAME: &str = "splash-model";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
