//! Renders Hugging Face `transformers`-compatible chat templates with minijinja.
//!
//! [`ChatTemplate`] compiles a GGUF `tokenizer.chat_template` Jinja template and
//! renders it the way `apply_chat_template(tokenize=False)` does: Hugging Face
//! syntax options (`trim_blocks`, `lstrip_blocks`, no trailing newline), a
//! Python-style `tojson` filter, `raise_exception`, `strftime_now`, Python
//! methods through `pycompat`, and the standard context (`messages`, `tools`,
//! `documents`, `add_generation_prompt`, plus caller-supplied `kwargs`).

use std::ffi::CString;
use std::time::{SystemTime, UNIX_EPOCH};

/// GGUF metadata key holding the chat template.
const KEY_CHAT_TEMPLATE: &str = "tokenizer.chat_template";

/// GGUF metadata key holding the vocabulary.
const KEY_TOKENS: &str = "tokenizer.ggml.tokens";

/// The special tokens a template may name, and the metadata keys of their ids.
const SPECIAL_TOKENS: [(&str, &str); 3] = [
    ("bos_token", "tokenizer.ggml.bos_token_id"),
    ("eos_token", "tokenizer.ggml.eos_token_id"),
    ("pad_token", "tokenizer.ggml.padding_token_id"),
];

/// Pattern matching HF's `{% generation %}` and `{% endgeneration %}` block tags.
const GENERATION_TAG_PATTERN: &str = r"\{%(-?)\s*(end)?generation\s*(-?)%\}";

/// The most bytes a date a template asks for may take.
const MOST_DATE_BYTES: usize = 256;

/// The most work of one rendering, about one an instruction: some 10 s. Muse
/// Glimmer's template goes over all messages again for each tool's result: this
/// allows about 3,000 calls, more than fit in its context, and keeps a request
/// with many more from holding a thread for hours.
const MOST_WORK: u64 = 500_000_000;

/// Template variables besides `messages`, as HF passes them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderOptions {
    /// Ends the prompt with the assistant's opening, HF's add_generation_prompt.
    pub add_generation_prompt: bool,
    /// Tool schemas (a JSON array), or None.
    pub tools: Option<serde_json::Value>,
    /// Other template variables (enable_thinking, reasoning_effort, preserve_thinking, ...);
    /// set last, so they override every other variable.
    pub kwargs: serde_json::Map<String, serde_json::Value>,
}

/// Errors raised while compiling or rendering a chat template.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ChatTemplateError {
    /// A required metadata key is absent.
    #[error("missing metadata key: {0}")]
    MissingKey(&'static str),
    /// A metadata key is present with the wrong value type.
    #[error("metadata key {0} has the wrong type")]
    WrongType(&'static str),
    /// The template does not compile.
    #[error("chat template does not compile: {0}")]
    Compile(String),
    /// Rendering failed.
    #[error("chat template failed to render: {0}")]
    Render(String),
    /// The `messages` argument is not a JSON array.
    #[error("messages must be a JSON array")]
    Messages,
}

/// A compiled Jinja chat template, rendered like Hugging Face `transformers`.
#[derive(Debug)]
pub struct ChatTemplate {
    env: minijinja::Environment<'static>,
}

impl ChatTemplate {
    /// Compiles a chat template from its Jinja source.
    ///
    /// HF's `{% generation %}` block tags are rewritten as Jinja comments first,
    /// then the source is compiled with Hugging Face's syntax options.
    pub fn new(source: &str) -> Result<ChatTemplate, ChatTemplateError> {
        let source = preprocess_generation(source)
            .map_err(|err| ChatTemplateError::Compile(format!("{err:#}")))?;
        let mut env = minijinja::Environment::new();
        let syntax = minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .keep_trailing_newline(false)
            .build()
            .map_err(|err| ChatTemplateError::Compile(format!("{err:#}")))?;
        env.set_syntax(syntax);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.set_fuel(Some(MOST_WORK));
        env.add_template_owned("chat", source)
            .map_err(|err| ChatTemplateError::Compile(format!("{err:#}")))?;
        Ok(ChatTemplate { env })
    }

    /// Builds a chat template from GGUF metadata (`tokenizer.chat_template`),
    /// which may name the model's special tokens, as in HF.
    pub fn from_metadata(md: &splash_gguf::Metadata) -> Result<ChatTemplate, ChatTemplateError> {
        let mut template = match md.get_str(KEY_CHAT_TEMPLATE) {
            Ok(Some(source)) => ChatTemplate::new(source)?,
            Ok(None) => return Err(ChatTemplateError::MissingKey(KEY_CHAT_TEMPLATE)),
            Err(_) => return Err(ChatTemplateError::WrongType(KEY_CHAT_TEMPLATE)),
        };
        for (name, key) in SPECIAL_TOKENS {
            if let Some(token) = token_of(md, key) {
                template.env.add_global(name, token);
            }
        }
        Ok(template)
    }

    /// Renders `messages` (a JSON array of chat messages) into a prompt string.
    pub fn render(
        &self,
        messages: &serde_json::Value,
        options: &RenderOptions,
    ) -> Result<String, ChatTemplateError> {
        if !messages.is_array() {
            return Err(ChatTemplateError::Messages);
        }
        let mut context = serde_json::Map::new();
        context.insert("messages".to_owned(), messages.clone());
        context.insert(
            "tools".to_owned(),
            options.tools.clone().unwrap_or(serde_json::Value::Null),
        );
        context.insert("documents".to_owned(), serde_json::Value::Null);
        context.insert(
            "add_generation_prompt".to_owned(),
            serde_json::Value::Bool(options.add_generation_prompt),
        );
        for (key, value) in &options.kwargs {
            context.insert(key.clone(), value.clone());
        }
        let context = serde_json::Value::Object(context);
        let value = minijinja::Value::from(minijinja::value::Serde(&context));
        let template = self
            .env
            .get_template("chat")
            .map_err(|err| ChatTemplateError::Render(format!("{err:#}")))?;
        template
            .render(value)
            .map_err(|err| ChatTemplateError::Render(format!("{err:#}")))
    }
}

/// The text of the token whose id `key` holds.
fn token_of(md: &splash_gguf::Metadata, key: &str) -> Option<String> {
    let id = usize::try_from(md.get(key)?.as_u64()?).ok()?;
    let token = md.get(KEY_TOKENS)?.as_array()?.get(id)?;
    token.as_str().map(str::to_owned)
}

/// Rewrites HF's `{% generation %}` / `{% endgeneration %}` block tags as Jinja
/// comments, keeping the whitespace-control dashes so trimming is unchanged.
/// Uses of the word elsewhere (such as `add_generation_prompt`) are untouched.
fn preprocess_generation(source: &str) -> Result<String, fancy_regex::Error> {
    let regex = fancy_regex::Regex::new(GENERATION_TAG_PATTERN)?;
    let rewritten = regex.replace_all(source, |caps: &fancy_regex::Captures<'_, str>| {
        let open_dash = caps.get(1).map_or("", |m| m.as_str());
        let is_end = caps.get(2).is_some();
        let close_dash = caps.get(3).map_or("", |m| m.as_str());
        let word = if is_end {
            "endgeneration"
        } else {
            "generation"
        };
        format!("{{#{open_dash} {word} {close_dash}#}}")
    });
    Ok(rewritten.into_owned())
}

/// Maps a `serde_json` serialization failure to a minijinja error.
fn serialization_error(err: serde_json::Error) -> minijinja::Error {
    minijinja::Error::new(minijinja::ErrorKind::BadSerialization, err.to_string())
}

/// `tojson` filter: Python's `json.dumps(value, ensure_ascii=False)` formatting
/// (raw non-ASCII, `", "` between items), replacing the minijinja builtin.
fn tojson(value: &minijinja::Value) -> Result<String, minijinja::Error> {
    let json = serde_json::to_value(value).map_err(serialization_error)?;
    let mut out = String::new();
    write_python_json(&json, &mut out);
    Ok(out)
}

/// Jinja function that fails rendering with `message`, like HF's `raise_exception`.
fn raise_exception(message: String) -> Result<minijinja::Value, minijinja::Error> {
    Err(minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        message,
    ))
}

/// Jinja function that writes the local time now as `format` says, like HF's
/// `strftime_now`.
fn strftime_now(format: String) -> Result<String, minijinja::Error> {
    let since_1970 = SystemTime::now().duration_since(UNIX_EPOCH);
    let seconds = since_1970.map_or(0, |time| time.as_secs()) as libc::time_t;
    formatted(&local(seconds), &format).ok_or_else(|| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            format!("strftime_now cannot write the format {format:?}"),
        )
    })
}

/// The second `seconds` after 1970 as the clock of this machine shows it.
fn local(seconds: libc::time_t) -> libc::tm {
    // SAFETY: `tm` is plain integers and a pointer that may be null, and
    // `localtime_r` reads one of its arguments and writes the other, both alive
    // for the call.
    unsafe {
        let mut local = std::mem::zeroed::<libc::tm>();
        libc::localtime_r(&seconds, &mut local);
        local
    }
}

/// `time` as `format` says; None if it holds a NUL, or if the date would be
/// empty or longer than `MOST_DATE_BYTES`, which `strftime` cannot tell apart.
fn formatted(time: &libc::tm, format: &str) -> Option<String> {
    let format = CString::new(format).ok()?;
    let mut date = vec![0u8; MOST_DATE_BYTES];
    // SAFETY: `strftime` writes at most the length it is given into `date`,
    // reads a string that ends with a NUL and a whole `tm`, all alive for the
    // call, and returns how many bytes it wrote before its own NUL.
    let written =
        unsafe { libc::strftime(date.as_mut_ptr().cast(), date.len(), format.as_ptr(), time) };
    date.truncate(written);
    String::from_utf8(date).ok().filter(|date| !date.is_empty())
}

/// Writes `value` as Python's `json.dumps(value, ensure_ascii=False)`: raw
/// non-ASCII, `", "` between items, insertion order for objects.
fn write_python_json(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(true) => out.push_str("true"),
        serde_json::Value::Bool(false) => out.push_str("false"),
        serde_json::Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                out.push_str(&integer.to_string());
            } else if let Some(integer) = number.as_u64() {
                out.push_str(&integer.to_string());
            } else if let Some(float) = number.as_f64() {
                out.push_str(&python_float_repr(float));
            }
        }
        serde_json::Value::String(text) => write_python_string(text, out),
        serde_json::Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_python_string(key, out);
                out.push_str(": ");
                write_python_json(item, out);
            }
            out.push('}');
        }
    }
}

/// Writes a JSON string with Python's `ensure_ascii=False` escaping: only the
/// mandatory escapes and control characters below U+0020.
fn write_python_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < '\u{20}' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr(float)`: shortest round-trip digits, fixed notation for
/// exponents in `-4..16`, scientific notation otherwise.
fn python_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_owned();
    }
    if f.is_infinite() {
        if f.is_sign_negative() {
            return "-Infinity".to_owned();
        }
        return "Infinity".to_owned();
    }
    let scientific = format!("{:e}", f.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or(("0", "0"));
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exponent: i32 = exponent.parse().unwrap_or_default();
    let mut out = String::new();
    if f.is_sign_negative() {
        out.push('-');
    }
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        if point <= 0 {
            out.push_str("0.");
            for _ in 0..-point {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let point = point as usize;
            if point >= digits.len() {
                out.push_str(&digits);
                for _ in digits.len()..point {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..point]);
                out.push('.');
                out.push_str(&digits[point..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exponent < 0 { '-' } else { '+' });
        let magnitude = exponent.unsigned_abs();
        if magnitude < 10 {
            out.push('0');
        }
        out.push_str(&magnitude.to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        ChatTemplate, ChatTemplateError, MOST_DATE_BYTES, MOST_WORK, RenderOptions, formatted,
        local, python_float_repr,
    };
    use serde_json::json;

    fn render(
        source: &str,
        messages: serde_json::Value,
        options: &RenderOptions,
    ) -> Result<String, ChatTemplateError> {
        ChatTemplate::new(source)?.render(&messages, options)
    }

    #[test]
    fn tojson_matches_python_json_dumps() {
        let value = json!({"b": 1, "a": [true, null, 1.5, "é<>&'\"\\\n\u{1}/"]});
        let mut options = RenderOptions::default();
        options.kwargs.insert("x".to_owned(), value);
        let expected = r#"{"b": 1, "a": [true, null, 1.5, "é<>&'\"\\\n\u0001/"]}"#;
        assert_eq!(
            render("{{ x | tojson }}", json!([]), &options).unwrap(),
            expected
        );
    }

    #[test]
    fn tojson_renders_empty_containers() {
        let mut options = RenderOptions::default();
        options
            .kwargs
            .insert("x".to_owned(), json!({"e": [], "o": {}}));
        let expected = r#"{"e": [], "o": {}}"#;
        assert_eq!(
            render("{{ x | tojson }}", json!([]), &options).unwrap(),
            expected
        );
    }

    #[test]
    fn python_float_repr_matches_python() {
        let cases = [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.5, "1.5"),
            (100.0, "100.0"),
            (123.45, "123.45"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (1.5e16, "1.5e+16"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1.25e-7, "1.25e-07"),
            (1e100, "1e+100"),
        ];
        for (input, expected) in cases {
            assert_eq!(python_float_repr(input), expected);
        }
    }

    #[test]
    fn pycompat_methods_are_available() {
        let mut options = RenderOptions::default();
        options.kwargs.insert("m".to_owned(), json!({"a": "x"}));
        let source = "{{ m.get('a') }}|{{ m.get('z', 'd') }}";
        assert_eq!(render(source, json!([]), &options).unwrap(), "x|d");
    }

    #[test]
    fn generation_tags_are_rewritten_as_comments() {
        let source = "A\n{%- generation -%}\nB\n{%- endgeneration -%}\nC";
        assert_eq!(
            render(source, json!([]), &RenderOptions::default()).unwrap(),
            "ABC"
        );
        let options = RenderOptions {
            add_generation_prompt: true,
            ..Default::default()
        };
        let source = "{% if add_generation_prompt %}G{% endif %}";
        assert_eq!(render(source, json!([]), &options).unwrap(), "G");
    }

    #[test]
    fn syntax_matches_hf_whitespace_rules() {
        let source = "{% if true %}\n    x\n{% endif %}\n";
        assert_eq!(
            render(source, json!([]), &RenderOptions::default()).unwrap(),
            "    x\n"
        );
        let source = "  {% if true %}y{% endif %}";
        assert_eq!(
            render(source, json!([]), &RenderOptions::default()).unwrap(),
            "y"
        );
        assert_eq!(
            render("a\n", json!([]), &RenderOptions::default()).unwrap(),
            "a"
        );
    }

    #[test]
    fn a_rendering_that_takes_too_much_work_fails() {
        let source = "{% for a in messages %}{% for b in messages %}{% endfor %}{% endfor %}";
        let mut template = ChatTemplate::new(source).unwrap();
        assert_eq!(template.env.fuel(), Some(MOST_WORK));
        template.env.set_fuel(Some(10_000));
        let render = |count| template.render(&json!(vec![1; count]), &RenderOptions::default());
        assert_eq!(render(10), Ok(String::new()));
        let Err(ChatTemplateError::Render(said)) = render(1_000) else {
            panic!("it went on");
        };
        assert!(said.contains("ran out of fuel"), "{said}");
    }

    #[test]
    fn raise_exception_fails_rendering() {
        let source = "{{ raise_exception('boom') }}";
        let error = render(source, json!([]), &RenderOptions::default()).unwrap_err();
        match error {
            ChatTemplateError::Render(message) => assert!(message.contains("boom")),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn a_template_finds_the_date_of_today() {
        let source = "{% if strftime_now is defined %}{{ strftime_now('%Y-%m-%d') }}{% endif %}";
        let date = render(source, json!([]), &RenderOptions::default()).unwrap();
        let digits = date.replace('-', "");
        assert_eq!((date.len(), digits.len()), (10, 8), "{date}");
        assert!(digits.bytes().all(|b| b.is_ascii_digit()), "{date}");
        assert!(date.as_str() > "2026-01-01", "{date}");
    }

    #[test]
    fn a_time_is_written_as_the_format_says() {
        // Noon of a day in January 2026 in Greenwich: the same day from
        // eleven hours west of it to eleven east.
        let time = local(1_768_478_400);
        assert_eq!(formatted(&time, "%Y-%m-%d").unwrap(), "2026-01-15");
        assert_eq!(formatted(&time, "%d %b %Y").unwrap(), "15 Jan 2026");
        assert_eq!(formatted(&time, "è %Y").unwrap(), "è 2026");
    }

    #[test]
    fn a_date_that_cannot_be_written_fails_rendering() {
        let time = local(0);
        let long = "x".repeat(MOST_DATE_BYTES);
        for format in ["", "a\0b", long.as_str()] {
            assert_eq!(formatted(&time, format), None);
        }
        let error = render(
            "{{ strftime_now('') }}",
            json!([]),
            &RenderOptions::default(),
        );
        assert!(matches!(error, Err(ChatTemplateError::Render(_))));
    }

    #[test]
    fn loop_controls_work() {
        let source =
            "{% for i in [1, 2, 3] %}{% if i == 2 %}{% continue %}{% endif %}{{ i }}{% endfor %}";
        assert_eq!(
            render(source, json!([]), &RenderOptions::default()).unwrap(),
            "13"
        );
    }

    #[test]
    fn messages_must_be_an_array() {
        assert_eq!(
            render("x", json!({"role": "user"}), &RenderOptions::default()),
            Err(ChatTemplateError::Messages)
        );
    }

    #[test]
    fn context_exposes_hf_variables() {
        let mut options = RenderOptions::default();
        options
            .kwargs
            .insert("enable_thinking".to_owned(), json!(false));
        let source = concat!(
            "{% if tools is none %}N{% endif %}",
            "{% if documents is none %}D{% endif %}",
            "{% if add_generation_prompt %}G{% endif %}",
            "{% if enable_thinking == false %}F{% endif %}",
            "{{ messages[0].content }}",
        );
        let messages = json!([{"role": "user", "content": "hi"}]);
        assert_eq!(render(source, messages, &options).unwrap(), "NDFhi");
    }

    #[test]
    fn kwargs_override_other_variables() {
        let mut options = RenderOptions::default();
        options
            .kwargs
            .insert("add_generation_prompt".to_owned(), json!(true));
        let source = "{% if add_generation_prompt %}G{% endif %}";
        assert_eq!(render(source, json!([]), &options).unwrap(), "G");
    }

    #[test]
    fn tools_render_as_python_json() {
        let options = RenderOptions {
            tools: Some(json!([{"type": "function", "function": {"name": "f"}}])),
            ..Default::default()
        };
        let source = "{% for t in tools %}{{ t | tojson }};{% endfor %}";
        let expected = r#"{"type": "function", "function": {"name": "f"}};"#;
        assert_eq!(render(source, json!([]), &options).unwrap(), expected);
    }

    #[test]
    fn compile_errors_are_reported() {
        assert!(matches!(
            ChatTemplate::new("{% if %}"),
            Err(ChatTemplateError::Compile(_))
        ));
    }
}
