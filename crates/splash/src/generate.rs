//! `splash generate`: text after a prompt.

use std::borrow::Cow;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::ops::ControlFlow;
use std::str::FromStr;
use std::time::Instant;

use splash_engine::decode::{Finish, Sequence, generate};
use splash_metal::Device;
use splash_model::ModelError;
use splash_model::draft::Draft;
use splash_model::model_file::ModelFile;
use splash_model::sampling::Sampling;
use splash_model::target::TargetModel;
use splash_tokenizer::Tokenizer;

use crate::load::{self, Family};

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

/// What is asked of the sampling; the rest is as the model's default.
#[derive(Debug, Default, PartialEq)]
struct Asked {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    repetition: Option<f32>,
    presence: Option<f32>,
    frequency: Option<f32>,
}

impl Asked {
    /// The sampling of a model with this `default`.
    fn or(&self, default: Sampling) -> Result<Sampling, String> {
        let sampling = Sampling {
            temperature: self.temperature.unwrap_or(default.temperature),
            top_p: self.top_p.unwrap_or(default.top_p),
            top_k: self.top_k.unwrap_or(default.top_k),
            min_p: self.min_p.unwrap_or(default.min_p),
            repetition: self.repetition.unwrap_or(default.repetition),
            presence: self.presence.unwrap_or(default.presence),
            frequency: self.frequency.unwrap_or(default.frequency),
        };
        sampling.requested()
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
    sampling: Asked,
    /// Of the random numbers; a random one if not given.
    seed: Option<u64>,
}

impl Options {
    /// Reads the flags, each with its value. The last prompt given counts.
    pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let (mut model, mut draft, mut prompt) = (None, None, None);
        let (mut max_tokens, mut context) = (256, None);
        let (mut sampling, mut seed) = (Asked::default(), None);
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or(format!("{flag} needs a value"));
            match flag.as_str() {
                "--model" => model = Some(value()?),
                "--draft" => draft = Some(value()?),
                "--prompt" => prompt = Some(Prompt::Text(value()?)),
                "--prompt-file" => prompt = Some(Prompt::File(value()?)),
                "--max-tokens" => max_tokens = number(&flag, &value()?)?,
                "--context" => context = Some(number(&flag, &value()?)?),
                "--temperature" => sampling.temperature = Some(number(&flag, &value()?)?),
                "--top-p" => sampling.top_p = Some(number(&flag, &value()?)?),
                "--top-k" => sampling.top_k = Some(number(&flag, &value()?)?),
                "--min-p" => sampling.min_p = Some(number(&flag, &value()?)?),
                "--repetition-penalty" => sampling.repetition = Some(number(&flag, &value()?)?),
                "--presence-penalty" => sampling.presence = Some(number(&flag, &value()?)?),
                "--frequency-penalty" => sampling.frequency = Some(number(&flag, &value()?)?),
                "--seed" => seed = Some(number(&flag, &value()?)?),
                _ => return Err(format!("unknown option {flag}")),
            }
        }
        // Whether a value is one it takes does not depend on the model.
        sampling.or(Sampling::GREEDY)?;
        Ok(Self {
            model: model.ok_or("--model is missing")?,
            draft,
            prompt: prompt.ok_or("--prompt or --prompt-file is missing")?,
            max_tokens,
            context,
            sampling,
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

/// Continues the text with the model asked for, whatever its family.
pub fn run(options: &Options) -> Result<(), Box<dyn Error>> {
    let file = ModelFile::open(&options.model)?;
    match Family::of(&file)? {
        Family::Qwen4 => go_on(options, &file, load::qwen4),
        Family::Glimmer => go_on(options, &file, load::glimmer),
        Family::NemoChonk => go_on(options, &file, load::nemo_chonk),
    }
}

/// Writes the text to stdout as it comes, and how fast it came to stderr.
fn go_on<'a, M: TargetModel>(
    options: &Options,
    file: &'a ModelFile,
    load: impl FnOnce(&Device, &'a ModelFile, Option<&str>) -> Result<(M, Option<Draft>), ModelError>,
) -> Result<(), Box<dyn Error>> {
    let metadata = file.metadata();
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let prompt = tokenizer.encode_raw(&options.prompt.read()?);
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    let room = capacity(
        prompt.len(),
        options.max_tokens,
        options.context,
        M::MOST_TOKENS,
    )?;
    let sampling = options.sampling.or(M::DEFAULT_SAMPLING)?;

    let device = Device::new()?;
    let (model, draft) = load(&device, file, options.draft.as_deref())?;
    let seed = options.seed.unwrap_or_else(load::random_seed);
    let mut sequence = Sequence::new(&device, &model, room)?.with_sampling(sampling, seed)?;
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
    let finish = generate(&prompt, options.max_tokens, M::STOP_TOKENS, feed, |token| {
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
    let choice = match sampling.samples() {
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
            sampling: Asked::default(),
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
        assert_eq!(options.sampling.or(Sampling::GREEDY), Ok(want));
        assert_eq!(options.seed, Some(u64::MAX));
    }

    #[test]
    fn what_is_not_asked_of_the_sampling_is_the_models_default() {
        let default = Sampling {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 40,
            min_p: 0.05,
            repetition: 1.1,
            presence: 0.5,
            frequency: -0.25,
        };
        let sampling = |more: &[&str]| {
            let least = ["--model", "m", "--prompt", "Hi"];
            parse(&[&least, more].concat()).unwrap().sampling
        };
        assert_eq!(sampling(&[]).or(default), Ok(default));
        let greedy = Sampling {
            temperature: 0.0,
            ..default
        };
        assert_eq!(sampling(&["--temperature", "0"]).or(default), Ok(greedy));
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
