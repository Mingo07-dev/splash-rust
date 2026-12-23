//! `splash generate`: greedy text after a prompt.

use std::borrow::Cow;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::str::FromStr;
use std::time::Instant;

use splash_engine::decode::{Finish, Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::qwen4::Dimensions;
use splash_model::qwen4::dimensions::STOP_TOKENS;
use splash_model::qwen4::graph::Model;
use splash_model::qwen4::kv::KvLayout;
use splash_tokenizer::Tokenizer;

/// Where the text to go on from is.
#[derive(Debug, PartialEq, Eq)]
enum Prompt {
    Text(String),
    /// The path of a file of it.
    File(String),
}

impl Prompt {
    fn read(&self) -> Result<Cow<'_, str>, String> {
        match self {
            Self::Text(text) => Ok(Cow::Borrowed(text)),
            Self::File(path) => match fs::read_to_string(path) {
                Ok(text) => Ok(Cow::Owned(text)),
                Err(error) => Err(format!("--prompt-file {path}: {error}")),
            },
        }
    }
}

/// What `splash generate` is asked for.
#[derive(Debug, PartialEq, Eq)]
pub struct Options {
    model: String,
    prompt: Prompt,
    max_tokens: usize,
    /// Tokens to make room for; what the request needs if not given.
    context: Option<u32>,
}

impl Options {
    /// Reads `--model`, `--prompt` or `--prompt-file`, `--max-tokens` and
    /// `--context`, each with its value. The last prompt given counts.
    pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let (mut model, mut prompt, mut max_tokens, mut context) = (None, None, 256, None);
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or(format!("{flag} needs a value"));
            match flag.as_str() {
                "--model" => model = Some(value()?),
                "--prompt" => prompt = Some(Prompt::Text(value()?)),
                "--prompt-file" => prompt = Some(Prompt::File(value()?)),
                "--max-tokens" => max_tokens = count(&flag, &value()?)?,
                "--context" => context = Some(count(&flag, &value()?)?),
                _ => return Err(format!("unknown option {flag}")),
            }
        }
        Ok(Self {
            model: model.ok_or("--model is missing")?,
            prompt: prompt.ok_or("--prompt or --prompt-file is missing")?,
            max_tokens,
            context,
        })
    }
}

fn count<T: FromStr>(flag: &str, number: &str) -> Result<T, String> {
    let parsed = number.parse();
    parsed.map_err(|_| format!("{flag}: {number} is not a count"))
}

/// Tokens to make room for: `context`, or what the request needs, which must
/// fit in it. No more than the `most` tokens a KV holds.
fn capacity(
    prompt: usize,
    max_tokens: usize,
    context: Option<u32>,
    most: u32,
) -> Result<u32, String> {
    if let Some(context) = context.filter(|&context| context > most) {
        return Err(format!("--context {context} exceeds {most}"));
    }
    let most = context.unwrap_or(most);
    match u32::try_from(prompt.saturating_add(max_tokens)) {
        Ok(needed) if needed <= most => Ok(context.unwrap_or(needed)),
        _ => Err(format!(
            "{prompt} prompt tokens and --max-tokens {max_tokens} exceed {most}"
        )),
    }
}

/// Tokens whose text ends within a character, held until it is whole.
#[derive(Default)]
struct Pending(Vec<u32>);

impl Pending {
    /// Adds a token; the text it completes, if any.
    fn push(&mut self, token: u32, decode: impl Fn(&[u32]) -> String) -> String {
        self.0.push(token);
        let text = decode(&self.0);
        if text.ends_with(char::REPLACEMENT_CHARACTER) {
            return String::new();
        }
        self.0.clear();
        text
    }
}

/// Writes the text to stdout as it comes, and how fast it came to stderr.
pub fn run(options: &Options) -> Result<(), Box<dyn Error>> {
    let file = GgufFile::open(&options.model)?;
    let metadata = &file.header().metadata;
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let prompt = tokenizer.encode(&options.prompt.read()?, true);
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    let most = KvLayout::most_tokens(&Dimensions::from_metadata(metadata)?);
    let room = capacity(prompt.len(), options.max_tokens, options.context, most)?;

    let device = Device::new()?;
    let model = Model::load(&device, &file)?;
    let mut sequence = Sequence::new(&device, &model, room)?;

    let decode = |tokens: &[u32]| tokenizer.decode(tokens, true);
    let mut pending = Pending::default();
    let mut written = Ok(());
    let mut out = io::stdout().lock();
    let mut write = |text: &str| out.write_all(text.as_bytes()).and_then(|()| out.flush());
    let mut count = 0;
    let start = Instant::now();
    let mut first = start;
    let feed = |tokens: &[u32]| -> Result<u32, Box<dyn Error>> { Ok(sequence.feed(tokens)?) };
    let finish = generate(&prompt, options.max_tokens, &STOP_TOKENS, feed, |token| {
        if count == 0 {
            first = Instant::now();
        }
        count += 1;
        if written.is_ok() {
            written = write(&pending.push(token, decode));
        }
    })?;
    let end = Instant::now();
    written?;
    write(&decode(&pending.0))?;
    write("\n")?;

    let reason = match finish {
        Finish::Stop => "stop token",
        Finish::Length => "token limit",
    };
    eprintln!(
        "prompt: {} tokens in {:.2} s; output: {count} tokens, {:.1} tokens/s after the first; ended by {reason}",
        prompt.len(),
        (first - start).as_secs_f64(),
        f64::from(count - 1).max(0.0) / (end - first).as_secs_f64(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options, String> {
        Options::parse(args.iter().map(|arg| (*arg).to_owned()))
    }

    #[test]
    fn options_come_in_any_order() {
        let want = Options {
            model: "m.gguf".into(),
            prompt: Prompt::Text("Hi".into()),
            max_tokens: 5,
            context: None,
        };
        let args = ["--max-tokens", "5", "--prompt", "Hi", "--model", "m.gguf"];
        assert_eq!(parse(&args), Ok(want));
    }

    #[test]
    fn a_prompt_comes_from_a_file() {
        let prompt = |path| {
            parse(&["--model", "m", "--prompt-file", path])
                .unwrap()
                .prompt
        };
        let own = concat!(env!("CARGO_MANIFEST_DIR"), "/src/generate.rs");
        assert_eq!(prompt(own).read().unwrap(), include_str!("generate.rs"));
        let error = prompt("/no/such/file").read().unwrap_err();
        assert!(
            error.starts_with("--prompt-file /no/such/file: "),
            "{error}"
        );
    }

    #[test]
    fn the_context_is_what_is_asked_for_or_needed() {
        let args = ["--model", "m", "--prompt", "Hi", "--context", "4096"];
        assert_eq!(parse(&args).unwrap().context, Some(4096));
        assert_eq!(capacity(10, 20, None, 8192), Ok(30));
        assert_eq!(capacity(10, 20, Some(4096), 8192), Ok(4096));
        assert_eq!(capacity(10, 20, Some(30), 8192), Ok(30));
        let error = capacity(10, 21, Some(30), 8192).unwrap_err();
        assert_eq!(error, "10 prompt tokens and --max-tokens 21 exceed 30");
        let error = capacity(8000, 193, None, 8192).unwrap_err();
        assert_eq!(error, "8000 prompt tokens and --max-tokens 193 exceed 8192");
        let error = capacity(10, 20, Some(8193), 8192).unwrap_err();
        assert_eq!(error, "--context 8193 exceeds 8192");
        assert!(capacity(1, usize::MAX, None, 8192).is_err());
    }

    #[test]
    fn options_are_checked() {
        let error = |args: &[&str]| parse(args).unwrap_err();
        assert_eq!(error(&["--prompt", "Hi"]), "--model is missing");
        assert_eq!(
            error(&["--model", "m"]),
            "--prompt or --prompt-file is missing"
        );
        assert_eq!(error(&["--model"]), "--model needs a value");
        assert_eq!(error(&["--top-k", "1"]), "unknown option --top-k");
        let count = error(&["--max-tokens", "-1"]);
        assert_eq!(count, "--max-tokens: -1 is not a count");
        let count = error(&["--context", "4k"]);
        assert_eq!(count, "--context: 4k is not a count");
    }

    #[test]
    fn a_split_character_waits_for_its_last_token() {
        let bytes: [&[u8]; 4] = [b"a", b"\xf0\x9f", b"\x98\x80", b"b"];
        let decode = |tokens: &[u32]| {
            let parts: Vec<u8> = tokens
                .iter()
                .flat_map(|&t| bytes[t as usize])
                .copied()
                .collect();
            String::from_utf8_lossy(&parts).into_owned()
        };
        let mut pending = Pending::default();
        let texts: Vec<String> = (0..4).map(|token| pending.push(token, decode)).collect();
        assert_eq!(texts, ["a", "", "😀", "b"]);
    }
}
