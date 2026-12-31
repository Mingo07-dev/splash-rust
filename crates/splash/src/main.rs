//! Command-line entry point of splash-rust (unofficial port of Splash).

mod generate;
mod gguf_info;
mod load;
mod serve;

use std::error::Error;
use std::process::ExitCode;

use splash_gguf::GgufFile;

/// Returns the program name and version, e.g. `splash 0.1.0`.
fn version_string() -> String {
    format!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"))
}

/// Returns the help text listing every command.
fn usage() -> &'static str {
    "Usage: splash --help | --version | gguf-info <path> | generate <options> | serve <options>\n\n\
     Commands:\n  \
     --help            Print this text\n  \
     --version         Print the program name and version\n  \
     gguf-info <path>  Map a GGUF file and summarise it\n  \
     generate          Continue a text, on the GPU\n  \
     serve             Answer an OpenAI client over HTTP, as Splash does\n\n\
     Options of generate:\n  \
     --model <path>    GGUF file of the model (of a split one the first part), or\n                          \
     the folder of Muse Glimmer's in NVFP4 safetensors\n  \
     --draft <folder>  Its DFlash2 draft: tokens come sooner\n  \
     --prompt <text>   Text to continue, as it is (no chat template)\n  \
     --prompt-file <path>  File of the text instead\n  \
     --max-tokens <n>  Most tokens to write (default 256)\n  \
     --context <n>     Tokens to make room for (default: what the request needs)\n  \
     --temperature <x>  0 takes the likeliest token (default 1)\n  \
     --top-p <x>       Keep the likeliest tokens up to this share (default 0.95,\n                          \
     NemoChonk 1)\n  \
     --top-k <n>       Keep as many of them; 0 keeps all (default 20, Muse Glimmer 64,\n                          \
     NemoChonk 0)\n  \
     --min-p <x>       Drop those below this share of the likeliest (default 0,\n                          \
     NemoChonk 0.005)\n  \
     --repetition-penalty <x>  Of tokens in the prompt or output (default 1)\n  \
     --presence-penalty <x>    Of tokens in the output (default 0)\n  \
     --frequency-penalty <x>   Of each time they are in it (default 0)\n  \
     --seed <n>        Of the random numbers (default: a random one)\n\n\
     Options of serve:\n  \
     --model-dir <path>      The model, as --model of generate\n  \
     --draft-model <folder>  Its DFlash2 draft: tokens come sooner\n  \
     --served-model-name <name>  What clients call it (default: that of --model)\n  \
     --model <name>          Its name where no other is given\n  \
     --max-context <n>       Most tokens of a prompt and its answer (default 131072,\n                          \
     up to 524288, Muse Glimmer and NemoChonk 131072)\n  \
     --host <address>        Where to listen (default 127.0.0.1)\n  \
     --port <n>              On which port\n  \
     --api-key <key>         What clients must send (default: nothing)\n  \
     --mmproj <path>         GGUF file of Muse Glimmer's vision projector: pictures\n                          \
     are seen (ignored for the other models)\n  \
     --max-image-pixels <n>  Most pixels of a picture, 65536 to 4194304 (default): a\n                          \
     larger one is made smaller\n  \
     --language-only         No pictures, whatever --mmproj says\n  \
     --offline, --max-cache-disk 0, --verify-rows all, --kv-format bf16\n                          \
     Taken as they are: it does nothing else"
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

/// Runs a command as the options `parsed` from what follows it tell.
fn command<T>(
    parsed: Result<T, String>,
    run: impl FnOnce(&T) -> Result<(), Box<dyn Error>>,
) -> ExitCode {
    let options = match parsed {
        Ok(options) => options,
        Err(err) => {
            eprintln!("error: {err}\n");
            return usage_error();
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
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

/// Whether the arguments `args` ask for the help text.
fn asks_help(args: &[String]) -> bool {
    let is_flag = |arg: &String| matches!(arg.as_str(), "--help" | "-h");
    match args {
        [first, ..] if is_flag(first) || first == "help" => true,
        [_, second, ..] => is_flag(second),
        _ => false,
    }
}

/// Runs the command named by the first argument.
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if asks_help(&args) {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let mut args = args.into_iter();
    match args.next().as_deref() {
        Some("--version") => {
            println!("{}", version_string());
            ExitCode::SUCCESS
        }
        Some("gguf-info") => match args.next() {
            Some(path) => gguf_info(&path),
            None => usage_error(),
        },
        Some("generate") => command(generate::Options::parse(args), generate::run),
        Some("serve") => command(serve::Options::parse(args), serve::run),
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
    fn help_is_asked_first_or_after_a_command() {
        let asks =
            |args: &[&str]| asks_help(&args.iter().map(|&arg| arg.into()).collect::<Vec<_>>());
        assert!(asks(&["--help"]) && asks(&["-h"]) && asks(&["help"]));
        assert!(asks(&["serve", "--help"]) && asks(&["generate", "-h"]));
        // What follows is a value or a mistake, which the command itself tells.
        assert!(!asks(&["generate", "--prompt", "--help"]));
        assert!(!asks(&["gguf-info", "help"]) && !asks(&["--version"]) && !asks(&[]));
    }

    #[test]
    fn version_string_has_name_and_version() {
        assert_eq!(version_string(), "splash 0.1.0");
    }
}
