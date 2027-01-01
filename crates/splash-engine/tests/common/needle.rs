//! One fact in a haystack of the oracle's long texts, asked for after it.

use std::ops::ControlFlow;
use std::time::Instant;

use serde_json::{Value, json};
use splash_engine::decode::{Sequence, generate};
use splash_gguf::GgufFile;
use splash_metal::Device;
use splash_model::draft::Draft;
use splash_model::sampling::Sampling;
use splash_model::target::TargetModel;
use splash_tokenizer::{ChatTemplate, RenderOptions, Tokenizer};

use super::{FOLDER, long_ids};

const ANSWER: usize = 32;
const CODE: &str = "748215";
const FACT: &str = "The access code of the lighthouse at Porto Vento is 748215.";
const QUESTION: &str = "What is the access code of the lighthouse at Porto Vento? \
                        Answer with the code only.";

/// Tokens of a prompt and its answer, and after how many of them the fact is, in
/// percent. Prompts with the fact after equally many begin alike.
pub type Case = (usize, usize);

/// How a family is asked, without thinking.
pub struct Chat<'a> {
    pub file: &'a GgufFile,
    /// Of the oracle's ids, where the prompts are left too.
    pub set: &'a str,
    /// The template's variables.
    pub variables: Value,
    /// What the answer begins with, which the template leaves out.
    pub answer: &'a str,
    /// Room for the chat's turns, the fact and the question.
    pub frame: usize,
}

/// `text` with the fact as a paragraph of its own, `after` that many bytes.
fn hide(text: &str, after: usize) -> String {
    let from = text.floor_char_boundary(after);
    let paragraph = text[from..].find("\n\n").expect("a paragraph ends") + from;
    let (before, after) = text.split_at(paragraph);
    format!("{before}\n\n{FACT}{after}")
}

impl Chat<'_> {
    /// The chat that asks for the fact after `haystack`.
    fn ask(&self, template: &ChatTemplate, haystack: &str) -> String {
        let content = format!("{haystack}\n\n{QUESTION}");
        let messages = json!([{"role": "user", "content": content}]);
        let options = RenderOptions {
            add_generation_prompt: true,
            tools: None,
            kwargs: self.variables.as_object().expect("an object").clone(),
        };
        template.render(&messages, &options).unwrap() + self.answer
    }

    /// The prompts of `cases`, which it leaves in `needle.json`, for splash-m1
    /// to answer.
    fn prompts(&self, tokenizer: &Tokenizer, cases: &[Case]) -> Vec<Vec<u32>> {
        let template = ChatTemplate::from_metadata(&self.file.header().metadata).unwrap();
        let folder = format!("{FOLDER}/{}", self.set);
        let ids = long_ids(self.set);
        let prompt = |&(context, depth): &Case| {
            let room = context - ANSWER;
            let haystack = tokenizer.decode(&ids[..room - self.frame], true);
            assert!(!haystack.contains(CODE), "the haystack has the code");
            let before = tokenizer.decode(&ids[..context * depth / 100], true);
            let prompt = self.ask(&template, &hide(&haystack, before.len()));
            let prompt = tokenizer.encode(&prompt, true);
            assert!(prompt.len() <= room, "{} tokens", prompt.len());
            assert!(prompt.len() > room - self.frame, "{} tokens", prompt.len());
            prompt
        };
        let prompts: Vec<Vec<u32>> = cases.iter().map(prompt).collect();
        let named = cases.iter().zip(&prompts).map(
            |((context, depth), ids)| json!({"context": context, "depth": depth, "code": CODE, "ids": ids}),
        );
        let named = serde_json::to_string(&named.collect::<Vec<Value>>()).unwrap();
        std::fs::write(format!("{folder}/needle.json"), named).unwrap();
        prompts
    }

    /// Asks the model of each case, and checks that it finds the fact in all.
    pub fn check<M: TargetModel>(&self, device: &Device, load: impl FnOnce() -> M, cases: &[Case]) {
        self.check_drafted(device, load, |_| None, cases);
    }

    /// [`Self::check`] with the draft made for the model, if any.
    pub fn check_drafted<M: TargetModel>(
        &self,
        device: &Device,
        load: impl FnOnce() -> M,
        load_draft: impl FnOnce(&M) -> Option<Draft>,
        cases: &[Case],
    ) {
        let tokenizer = Tokenizer::from_metadata(&self.file.header().metadata).unwrap();
        let prompts = self.prompts(&tokenizer, cases);
        let allocated = || device.allocated_size() as f64 / 1e9;
        let model = load();
        println!("the model: {:.2} GB allocated", allocated());
        let draft = load_draft(&model);
        println!("and its draft, if any: {:.2} GB", allocated());
        let most = cases.iter().map(|&(context, _)| context).max().unwrap();
        let mut sequence = Sequence::new(device, &model, most as u32).unwrap();
        if let Some(draft) = &draft {
            sequence = sequence.with_draft(draft).unwrap();
        }
        println!("and {most} tokens of room: {:.2} GB", allocated());
        let mut answers = Vec::new();
        for ((context, depth), prompt) in cases.iter().zip(&prompts) {
            let answer = tokenizer.decode(&answer(&mut sequence, prompt), true);
            println!(
                "{context} tokens, {depth} %: {answer:?}, {:.2} GB",
                allocated()
            );
            answers.push(answer);
        }
        for ((context, depth), answer) in cases.iter().zip(&answers) {
            assert!(
                answer.contains(CODE),
                "{context} tokens, {depth} %: {answer:?}"
            );
        }
    }
}

fn answer<M: TargetModel>(sequence: &mut Sequence<'_, M>, prompt: &[u32]) -> Vec<u32> {
    let (mut tokens, mut first) = (Vec::new(), None);
    let kept = sequence.resume(prompt, Sampling::GREEDY, 0).unwrap();
    let start = Instant::now();
    let feed = |tokens: &[u32]| sequence.feed(tokens);
    let emit = |token| {
        first.get_or_insert_with(Instant::now);
        tokens.push(token);
        ControlFlow::Continue(())
    };
    generate(&prompt[kept..], ANSWER, M::STOP_TOKENS, feed, emit).unwrap();
    // A stop token is not emitted, but takes its step.
    let read = first.map_or_else(|| start.elapsed(), |first| first - start);
    let later = first.map_or(0.0, |first| first.elapsed().as_secs_f64());
    println!(
        "{} tokens read after {kept} in {read:.0?}, {:.0} a second; {} answered, the later ones in {later:.2} s",
        prompt.len() - kept,
        (prompt.len() - kept) as f64 / read.as_secs_f64(),
        tokens.len(),
    );
    tokens
}
