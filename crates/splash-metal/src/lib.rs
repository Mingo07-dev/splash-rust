//! Future role: Metal host layer (device, pipelines, buffers, dispatch) built on `objc2-metal`.

/// Name of this crate.
pub const CRATE_NAME: &str = "splash-metal";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
