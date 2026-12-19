//! Command-line entry point of splash-rust (unofficial port of Splash).

mod gguf_info;

use std::process::ExitCode;

use splash_gguf::GgufFile;

/// Returns the program name and version, e.g. `splash 0.0.1`.
fn version_string() -> String {
    format!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"))
}

/// Returns the help text listing every command.
fn usage() -> &'static str {
    "Usage: splash [--version] | gguf-info <path>\n\n\
     Commands:\n  \
     --version         Print the program name and version\n  \
     gguf-info <path>  Map a GGUF file and summarise it"
}

/// Prints the `gguf-info` report of the GGUF file at `path`.
fn gguf_info(path: &str) -> ExitCode {
    match GgufFile::open(path) {
        Ok(file) => {
            print!("{}", gguf_info::report(&file));
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Prints the usage text to stderr and returns a failure exit code.
fn usage_error() -> ExitCode {
    eprintln!("{}", usage());
    ExitCode::FAILURE
}

/// Runs the command named by the first argument.
fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("--version") => {
            println!("{}", version_string());
            ExitCode::SUCCESS
        }
        Some("gguf-info") => match args.next() {
            Some(path) => gguf_info(&path),
            None => usage_error(),
        },
        Some(_) => usage_error(),
        None => {
            println!("{}", usage());
            ExitCode::SUCCESS
        }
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
