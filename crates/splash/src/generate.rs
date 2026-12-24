//! `splash generate`: text after a prompt.

use std::borrow::Cow;
use std::error::Error;
use std::fs;
use std::hash::{BuildHasher, RandomState};
use std::io::{self, Write};
use std::ops::ControlFlow;
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

use splash_engine::decode::{Finish, Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::draft::Draft;
use splash_model::qwen4::dimensions::{DEFAULT_SAMPLING, STOP_TOKENS};
use splash_model::qwen4::graph::Model;
use splash_model::qwen4::kv::MOST_TOKENS;
use splash_model::sampling::Sampling;
use splash_model::selection::RowMode;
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
#[derive(Debug, PartialEq)]
pub struct Options {
    model: String,
    /// The folder of the draft that guesses its tokens.
    draft: Option<String>,
    prompt: Prompt,
    max_tokens: usize,
    /// Tokens to make room for; what the request needs if not given.
    context: Option<u32>,
    sampling: Sampling,
    /// Of the random numbers; a random one if not given.
    seed: Option<u64>,
}

impl Options {
    /// Reads the flags, each with its value. The last prompt given counts, and
    /// what is not said of the sampling is the model's default.
    pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let (mut model, mut draft, mut prompt) = (None, None, None);
        let (mut max_tokens, mut context) = (256, None);
        let (mut sampling, mut seed) = (DEFAULT_SAMPLING, None);
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or(format!("{flag} needs a value"));
            match flag.as_str() {
                "--model" => model = Some(value()?),
                "--draft" => draft = Some(value()?),
                "--prompt" => prompt = Some(Prompt::Text(value()?)),
                "--prompt-file" => prompt = Some(Prompt::File(value()?)),
                "--max-tokens" => max_tokens = number(&flag, &value()?)?,
                "--context" => context = Some(number(&flag, &value()?)?),
                "--temperature" => sampling.temperature = number(&flag, &value()?)?,
                "--top-p" => sampling.top_p = number(&flag, &value()?)?,
                "--top-k" => sampling.top_k = number(&flag, &value()?)?,
                "--min-p" => sampling.min_p = number(&flag, &value()?)?,
                "--repetition-penalty" => sampling.repetition = number(&flag, &value()?)?,
                "--presence-penalty" => sampling.presence = number(&flag, &value()?)?,
                "--frequency-penalty" => sampling.frequency = number(&flag, &value()?)?,
                "--seed" => seed = Some(number(&flag, &value()?)?),
                _ => return Err(format!("unknown option {flag}")),
            }
        }
        Ok(Self {
            model: model.ok_or("--model is missing")?,
            draft,
            prompt: prompt.ok_or("--prompt or --prompt-file is missing")?,
            max_tokens,
            context,
            sampling: sampling.requested()?,
            seed,
        })
    }
}

pub fn number<T: FromStr>(flag: &str, text: &str) -> Result<T, String> {
    let parsed = text.parse();
    parsed.map_err(|_| format!("{flag}: {text} is not a number it takes"))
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
    let room = capacity(
        prompt.len(),
        options.max_tokens,
        options.context,
        MOST_TOKENS,
    )?;

    let device = Device::new()?;
    let mut model = Model::load(&device, &file)?;
    // The same tokens with a draft as without.
    model.mode = RowMode::Independent;
    let draft = match &options.draft {
        Some(folder) => Some(Draft::load(&device, Path::new(folder), &model)?),
        None => None,
    };
    let seed = options
        .seed
        .unwrap_or_else(|| RandomState::new().hash_one(0));
    let mut sequence =
        Sequence::new(&device, &model, room)?.with_sampling(options.sampling, seed)?;
    if let Some(draft) = &draft {
        sequence = sequence.with_draft(draft)?;
    }

    let decode = |tokens: &[u32]| tokenizer.decode(tokens, true);
    let mut pending = Pending::default();
    let mut written = Ok(());
    let mut out = io::stdout().lock();
    let mut write = |text: &str| out.write_all(text.as_bytes()).and_then(|()| out.flush());
    let mut count = 0;
    let start = Instant::now();
    let mut first = start;
    let mut steps = 0;
    let feed = |tokens: &[u32]| {
        steps += 1;
        sequence.feed(tokens)
    };
    let finish = generate(&prompt, options.max_tokens, &STOP_TOKENS, feed, |token| {
        if count == 0 {
            first = Instant::now();
        }
        count += 1;
        written = write(&pending.push(token, decode));
        match written {
            Ok(()) => ControlFlow::Continue(()),
            Err(_) => ControlFlow::Break(()),
        }
    })?;
    let end = Instant::now();
    written?;
    write(&decode(&pending.0))?;
    write("\n")?;

    let reason = match finish {
        Finish::Stop => "stop token",
        Finish::Length => "token limit",
        Finish::Cancelled => "a failed write",
    };
    let choice = match options.sampling.samples() {
        true => format!("seed {seed}"),
        false => "greedy".to_owned(),
    };
    eprintln!(
        "prompt: {} tokens in {:.2} s; output: {count} tokens in {steps} steps, {:.1} tokens/s after the first, {choice}; ended by {reason}",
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
            draft: Some("d".into()),
            prompt: Prompt::Text("Hi".into()),
            max_tokens: 5,
            context: None,
            sampling: DEFAULT_SAMPLING,
            seed: None,
        };
        let mut args = vec!["--max-tokens", "5", "--prompt", "Hi", "--draft", "d"];
        args.extend(["--model", "m.gguf"]);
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
        assert_eq!(error(&["--top", "1"]), "unknown option --top");
        let count = error(&["--max-tokens", "-1"]);
        assert_eq!(count, "--max-tokens: -1 is not a number it takes");
        let count = error(&["--context", "4k"]);
        assert_eq!(count, "--context: 4k is not a number it takes");
        let hot = error(&["--model", "m", "--prompt", "Hi", "--temperature", "3"]);
        assert_eq!(hot, "temperature 3 is not in [0, 2]");
    }

    #[test]
    fn each_sampling_option_sets_its_field() {
        let mut args = vec!["--model", "m", "--prompt", "Hi"];
        args.extend(["--temperature", "0.7", "--top-p", "0.8", "--top-k", "40"]);
        args.extend(["--min-p", "0.05", "--repetition-penalty", "1.1"]);
        args.extend(["--presence-penalty", "0.5", "--frequency-penalty", "-0.25"]);
        args.extend(["--seed", "18446744073709551615"]);
        let options = parse(&args).unwrap();
        let want = Sampling {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 40,
            min_p: 0.05,
            repetition: 1.1,
            presence: 0.5,
            frequency: -0.25,
        };
        assert_eq!(options.sampling, want);
        assert_eq!(options.seed, Some(u64::MAX));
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
