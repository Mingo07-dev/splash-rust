//! Command-line entry point of splash-rust (unofficial port of Splash).

/// Returns the program name and version, e.g. `splash 0.0.1`.
fn version_string() -> String {
    format!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"))
}

fn usage() -> &'static str {
    "Usage: splash [--version]\n\nUnofficial Rust port of Splash. Nothing runs yet (P0 bootstrap)."
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("--version") => println!("{}", version_string()),
        _ => println!("{}", usage()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_string_has_name_and_version() {
        assert_eq!(version_string(), "splash 0.0.1");
    }
}
