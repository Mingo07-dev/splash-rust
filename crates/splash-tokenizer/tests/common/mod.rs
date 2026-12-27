//! What the tests against splash-m1's own output share.
//!
//! The references come from `scripts/oracle/dump_tokens.py`, which sends
//! `scripts/oracle/tokenizer_prompts.json` to splash-m1's `/tokenize` and
//! `/apply-template`.

use std::path::{Path, PathBuf};

use serde_json::Value;
use splash_tokenizer::{ChatTemplate, RenderOptions, Tokenizer};

/// A model's tokenizer and chat template, and splash-m1's output for them.
pub struct Oracle {
    pub tokenizer: Tokenizer,
    pub template: ChatTemplate,
    pub expected: Value,
}

impl Oracle {
    /// The GGUF file named by `variable` and the references in `folder` of
    /// `testdata/oracle`.
    pub fn open(variable: &str, folder: &str) -> Self {
        let path = std::env::var_os(variable)
            .unwrap_or_else(|| panic!("{variable} must point to a GGUF file"));
        let file =
            splash_gguf::GgufFile::open(PathBuf::from(path)).expect("the GGUF file must open");
        let metadata = &file.header().metadata;
        Self {
            tokenizer: Tokenizer::from_metadata(metadata)
                .expect("the metadata must build a tokenizer"),
            template: ChatTemplate::from_metadata(metadata).expect("the template must compile"),
            expected: expected(folder),
        }
    }

    /// Every text encodes to splash-m1's ids and decodes back to itself.
    pub fn check_texts(&self) {
        let texts = entries(&self.expected, "texts");
        let mut failures = Vec::new();
        for entry in texts {
            let text = entry["text"].as_str().expect("text must be a string");
            let want = ids(entry);
            let got = self.tokenizer.encode(text, true);
            if got != want {
                failures.push(format!("{text:?}\n  want {want:?}\n  got  {got:?}"));
            }
            let decoded = self.tokenizer.decode(&want, false);
            assert_eq!(decoded, text, "decode of {text:?}");
        }
        assert!(
            failures.is_empty(),
            "{} of {} texts differ:\n{}",
            failures.len(),
            texts.len(),
            failures.join("\n")
        );
    }

    /// The chats of the reference.
    pub fn chats(&self) -> &[Value] {
        entries(&self.expected, "chats")
    }

    /// `case` renders to splash-m1's prompt, but for the `added` text its
    /// server puts after the template's, and the prompt encodes to its ids.
    pub fn check_chat(&self, case: &Value, options: &RenderOptions, added: &str) {
        let name = case["name"].as_str().expect("name must be a string");
        let rendered = self.template.render(&case["messages"], options);
        let prompt = rendered.expect("the chat must render") + added;
        let want = case["prompt"].as_str().expect("a string");
        assert_eq!(prompt, want, "prompt of {name}");
        let got = self.tokenizer.encode(&prompt, true);
        assert_eq!(got, ids(case), "tokens of {name}");
    }
}

/// The options every family's chats share: the case's own prompt and tools.
pub fn options(case: &Value) -> RenderOptions {
    RenderOptions {
        add_generation_prompt: case["add_generation_prompt"].as_bool().expect("a boolean"),
        tools: case.get("tools").cloned(),
        ..RenderOptions::default()
    }
}

/// The reference file written by the oracle script.
fn expected(folder: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/oracle")
        .join(folder)
        .join("expected.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "{}: {err}; run scripts/oracle/dump_tokens.py",
            path.display()
        )
    });
    serde_json::from_str(&text).expect("expected.json must be valid JSON")
}

fn entries<'a>(expected: &'a Value, kind: &str) -> &'a [Value] {
    expected[kind].as_array().expect("an array of cases")
}

/// The token ids of a reference entry.
fn ids(entry: &Value) -> Vec<u32> {
    serde_json::from_value(entry["tokens"].clone()).expect("tokens must be ids")
}
