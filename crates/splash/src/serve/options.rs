//! The command line of `splash serve`: upstream's, as far as LLMBar uses it.

use std::fmt;

use splash_model::qwen4::kv::MOST_TOKENS;

use crate::generate::number;

/// The longest context whose output is checked at every length.
const DEFAULT_CONTEXT: u32 = 131_072;

/// The key clients must send, which shows nowhere.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(pub String);

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey")
    }
}

/// What `splash serve` is asked for.
#[derive(Debug, PartialEq, Eq)]
pub struct Options {
    /// The GGUF file.
    pub model: String,
    /// The folder of the draft that guesses its tokens.
    pub draft: Option<String>,
    /// A vision projector was given, which nothing here reads.
    pub projector: bool,
    /// Tokens a prompt and its answer can take together.
    pub context: u32,
    pub host: String,
    pub port: u16,
    pub api_key: Option<ApiKey>,
    /// The name clients ask for the model by.
    pub served_name: String,
}

impl Options {
    /// Reads the flags; of one given twice the last counts. An error never
    /// shows an argument that may be the API key.
    pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let (mut name, mut served_name, mut model) = (None, None, None);
        let (mut draft, mut projector) = (None, false);
        let mut context = DEFAULT_CONTEXT;
        let (mut host, mut port, mut api_key) = ("127.0.0.1".to_owned(), None, None);
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or(format!("{flag} needs a value"));
            match flag.as_str() {
                "--model" => name = Some(value()?),
                "--served-model-name" => served_name = Some(value()?),
                "--model-dir" => model = Some(value()?),
                "--draft-model" => draft = Some(value()?),
                "--mmproj" => {
                    value()?;
                    projector = true;
                }
                "--max-context" => context = context_length(&flag, &value()?)?,
                "--host" => host = value()?,
                "--port" => port = Some(number(&flag, &value()?)?),
                "--api-key" => api_key = Some(ApiKey(value()?)),
                "--verify-rows" => only(&flag, "all", &value()?)?,
                "--kv-format" => only(&flag, "bf16", &value()?)?,
                "--max-cache-disk" => only(&flag, "0", &value()?)?,
                // Always so here.
                "--language-only" | "--offline" => {}
                _ => return Err(unknown(&flag)),
            }
        }
        Ok(Self {
            model: model.ok_or("--model-dir is missing")?,
            draft,
            projector,
            context,
            host,
            port: port.ok_or("--port is missing")?,
            api_key,
            served_name: served_name
                .or(name)
                .ok_or("--served-model-name is missing")?,
        })
    }
}

fn context_length(flag: &str, text: &str) -> Result<u32, String> {
    match number(flag, text)? {
        tokens @ 1..=MOST_TOKENS => Ok(tokens),
        tokens => Err(format!("{flag} {tokens} is not in 1 to {MOST_TOKENS}")),
    }
}

/// Refuses what the engine would not do.
fn only(flag: &str, supported: &str, asked: &str) -> Result<(), String> {
    match asked == supported {
        true => Ok(()),
        false => Err(format!("{flag} {asked} is not supported, only {supported}")),
    }
}

fn unknown(argument: &str) -> String {
    match argument.split_once('=') {
        _ if !argument.starts_with("--") => "a value that no option takes".to_owned(),
        Some((flag, _)) => format!("{flag} takes its value after a space, not after ="),
        None => format!("unknown option {argument}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEAST: [&str; 6] = [
        "--model-dir",
        "m.gguf",
        "--port",
        "9000",
        "--served-model-name",
        "m6",
    ];

    fn parse(args: &[&str]) -> Result<Options, String> {
        Options::parse(args.iter().map(|arg| (*arg).to_owned()))
    }

    fn with(args: &[&str]) -> Result<Options, String> {
        parse(&[&LEAST, args].concat())
    }

    /// As LLMBar 1 starts Splash, with a model that has a draft and a
    /// projector.
    #[test]
    fn llmbars_command_line_is_taken() {
        let line = "--model local/m6 --model-dir /models/m6.gguf --draft-model /models/draft \
                    --mmproj /models/mmproj.gguf --offline --max-context 262144 \
                    --max-cache-disk 0 --verify-rows all --kv-format bf16 --host 127.0.0.1 \
                    --port 8081 --api-key k3y --served-model-name m6";
        let args: Vec<&str> = line.split_whitespace().collect();
        let want = Options {
            model: "/models/m6.gguf".into(),
            draft: Some("/models/draft".into()),
            projector: true,
            context: 262_144,
            host: "127.0.0.1".into(),
            port: 8081,
            api_key: Some(ApiKey("k3y".into())),
            served_name: "m6".into(),
        };
        assert_eq!(parse(&args), Ok(want));
    }

    #[test]
    fn what_is_not_said_has_a_default() {
        let want = Options {
            model: "m.gguf".into(),
            draft: None,
            projector: false,
            context: 131_072,
            host: "127.0.0.1".into(),
            port: 9000,
            api_key: None,
            served_name: "m6".into(),
        };
        assert_eq!(with(&["--language-only"]), Ok(want));
        let unnamed = ["--model-dir", "m", "--port", "1", "--model", "local/m6"];
        assert_eq!(parse(&unnamed).unwrap().served_name, "local/m6");
    }

    #[test]
    fn the_context_has_a_longest() {
        for tokens in [1, 524_288] {
            let options = with(&["--max-context", &tokens.to_string()]);
            assert_eq!(options.unwrap().context, tokens);
        }
    }

    #[test]
    fn options_are_checked() {
        for (args, error) in [
            (
                ["--max-context", "0"],
                "--max-context 0 is not in 1 to 524288",
            ),
            (
                ["--max-context", "524289"],
                "--max-context 524289 is not in 1 to 524288",
            ),
            (
                ["--max-context", "128K"],
                "--max-context: 128K is not a number it takes",
            ),
            (
                ["--port", "65536"],
                "--port: 65536 is not a number it takes",
            ),
            (
                ["--kv-format", "int8"],
                "--kv-format int8 is not supported, only bf16",
            ),
            (
                ["--verify-rows", "auto"],
                "--verify-rows auto is not supported, only all",
            ),
            (
                ["--max-cache-disk", "20"],
                "--max-cache-disk 20 is not supported, only 0",
            ),
            (["--offline", "--api-key"], "--api-key needs a value"),
            (["--offline", "--queue-size"], "unknown option --queue-size"),
        ] {
            assert_eq!(with(&args).unwrap_err(), error);
        }
        for (left_out, error) in [
            (0, "--model-dir is missing"),
            (2, "--port is missing"),
            (4, "--served-model-name is missing"),
        ] {
            let mut args = LEAST.to_vec();
            args.drain(left_out..left_out + 2);
            assert_eq!(parse(&args).unwrap_err(), error);
        }
    }

    #[test]
    fn the_api_key_shows_nowhere() {
        let options = with(&["--api-key", "s3cret"]).unwrap();
        assert!(!format!("{options:?}").contains("s3cret"));
        for mistaken in [
            &["--api-key=s3cret"][..],
            &["--api-key", "a", "s3cret"],
            &["--offline", "s3cret"],
        ] {
            let error = with(mistaken).unwrap_err();
            assert!(!error.contains("s3cret"), "{error}");
        }
    }
}
