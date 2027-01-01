//! splash-m1's answers to the vision oracle, asked of a server.

use std::time::Instant;

use serde_json::{Value, json};
use splash_gguf::GgufFile;
use splash_tokenizer::Tokenizer;

use super::client::{Served, Streamed};
use super::seen::done;
use super::vision::{Oracle, list, text};

const CHAT: &str = "/v1/chat/completions";

/// The tokenizer of the `model` in a file.
pub fn tokenizer(model: &str) -> Tokenizer {
    let file = GgufFile::open(model).expect("the model opens");
    Tokenizer::from_metadata(&file.header().metadata).expect("its tokenizer")
}

/// What splash-m1 answered on one family.
pub struct Answers<'a> {
    pub oracle: &'a Oracle,
    pub tokenizer: Tokenizer,
    /// Answers that leave splash-m1's: after how many tokens, and how far the
    /// two best lie apart there, as the tests of `splash-engine` say.
    pub near_ties: &'static [(&'static str, usize, f32)],
}

impl Answers<'_> {
    /// Asks all cases of the oracle; the names of those whose answers are
    /// neither splash-m1's nor among `near_ties`.
    pub fn not_given_by(&self, served: &Served) -> Vec<String> {
        let (prompts, answers) = (
            self.oracle.json("prompts.json"),
            self.oracle.json("answers.json"),
        );
        let mut others = Vec::new();
        for (case, expected) in list(&prompts).iter().zip(list(&answers)) {
            assert_eq!(case["name"], expected["name"]);
            if !self.answers_case(served, case, expected) {
                others.push(text(&case["name"]).to_owned());
            }
        }
        self.answers_the_same_again(served, &prompts, "exact");
        others
    }

    /// Whether the answer to a case of the oracle is splash-m1's, or leaves it
    /// at a near tie.
    fn answers_case(&self, served: &Served, case: &Value, expected: &Value) -> bool {
        let name = text(&case["name"]);
        let start = Instant::now();
        let answer = served.post(CHAT, &self.oracle.request(case)).json();
        let time = start.elapsed().as_secs_f64();
        let message = &answer["choices"][0]["message"];
        let (ours, theirs) = (text(&message["content"]), &expected["message"]["content"]);
        // The model's own tags part its messages and are never in one.
        assert!(!ours.contains("<|") && !ours.contains("<atem:"), "{ours}");
        let reasoning = message["reasoning_content"].as_str();
        assert_eq!(reasoning.unwrap_or_default(), "", "{name}");
        let count = answer["usage"]["completion_tokens"].as_u64().unwrap();
        let ids = list(&case["ids"]).len();
        assert_eq!(answer["usage"]["prompt_tokens"], ids, "{name}");
        let [.., [input, cached, _]] = done(&served.lines())[..] else {
            panic!("no answer");
        };
        assert_eq!(input as usize, ids, "{name}");
        if name == "second_turn_2" {
            // Of the turn before, only its answer is read, and what came next.
            let before = list(&self.oracle.json("prompts.json"))
                .iter()
                .find(|case| case["name"] == "second_turn")
                .map(|case| list(&case["ids"]).len());
            assert_eq!(Some(cached as usize), before);
        }

        let Some((_, same, margin)) = self.near_ties.iter().find(|(tie, ..)| *tie == name) else {
            let end = &answer["choices"][0]["finish_reason"];
            let same = theirs == ours
                && expected["completion_tokens"] == count
                && end == &expected["finish_reason"];
            println!("{name}: {count} tokens, {time:.1} s, {cached} cached, the same: {same}");
            if !same {
                println!("  ours: {ours}\n  splash-m1's: {theirs}");
            }
            return same;
        };
        println!("{name}: {count} tokens, a near tie ({margin}) after {same}, {time:.1} s: {ours}");
        let tokens: Vec<u32> = serde_json::from_value(expected["tokens"].clone()).expect("tokens");
        let shown = expected["completion_tokens"].as_u64() <= Some(tokens.len() as u64 + 1);
        if shown {
            let shared = self.tokenizer.decode(&tokens[..*same], true);
            assert!(ours.starts_with(&shared), "{name}: {ours}");
        } else {
            // More was written than is shown.
            assert!(count as usize > self.tokenizer.encode(ours, false).len());
        }
        true
    }

    /// The same request twice, whole and streamed: one answer.
    fn answers_the_same_again(&self, served: &Served, prompts: &Value, name: &str) {
        let case = list(prompts).iter().find(|case| case["name"] == name);
        let mut body = self.oracle.request(case.expect(name));
        let whole = served.post(CHAT, &body).json();
        body["stream"] = json!(true);
        let streamed = Streamed::from(served.post(CHAT, &body).events());
        assert_eq!(whole["choices"][0]["message"]["content"], streamed.content);
    }
}
