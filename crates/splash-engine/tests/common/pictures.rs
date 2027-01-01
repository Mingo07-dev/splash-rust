//! The oracle's pictures, and what splash-m1 answered about them.

use std::cell::Cell;
use std::ops::ControlFlow;

use serde_json::Value;
use splash_engine::decode::{Sequence, generate};
use splash_engine::picture::{Encoder, Picture};
use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::Result;
use splash_model::draft::Draft;
use splash_model::ops::MAX_PROMPT_ROWS;
use splash_model::sampling::Sampling;
use splash_model::target::{PictureRows, TargetModel, TargetScratch, TargetStates};
use splash_model::vision::{PatchGrid, VisionTower};

use super::{folder, ids, shared};

/// Tokens after a prompt, at least: the draft's are compared past short answers.
const COUNT: usize = 48;
/// How far splash-m1's token lies below ours at most, where they part.
const NEAR_TIE: f32 = 0.15;
/// Tokens of a prompt by when a copy is kept on the way.
const COPIED: usize = 8192;
/// Tokens of text before a prompt, for a copy that ends inside its picture.
const BEFORE: usize = 7900;

/// A prompt with pictures, and splash-m1's greedy answer if it runs the model.
pub struct Case {
    pub name: String,
    pub prompt: Vec<u32>,
    pub pictures: Vec<Picture>,
    /// Without the token that ends it.
    pub answer: Option<Vec<u32>>,
    /// Whether its limit ended the answer, and no token.
    cut: bool,
}

/// What splash-m1 writes on Muse Glimmer in `tool_picture` before the text its server shows: a
/// message to itself, between the headers of the two. The message is splash-m1's
/// own, not ours: its server leaves it out of the oracle's answer, but gives it
/// as `reasoning_content` for the same prompt asked with a `reasoning_effort` of
/// "low", whose answer has the same text and as many tokens.
const HIDDEN: [&[u32]; 3] = [
    &[328, 19_669, 200_023],
    &[
        33_455, 13_491, 24, 10_676, 1780, 23_374, 436, 536, 26, 8198, 5689, 4242, 11_338, 2799,
        3632, 24, 10_950, 5357, 11_659, 2433, 24, 10_394, 10_757, 8941, 1574, 180_574, 3168, 1750,
        1574,
    ],
    &[200_007, 200_022, 140_680, 328, 76_976, 200_023],
];

/// The pictures that `scripts/oracle/dump_vision.py` left of a family.
pub struct Oracle {
    folder: String,
    pictures: Value,
    prompts: Value,
    answers: Option<Value>,
}

impl Oracle {
    pub fn read(family: &str) -> Self {
        let folder = format!("{}/{family}/vision", folder());
        let found = |name: &str| {
            let text = std::fs::read_to_string(format!("{folder}/{name}.json")).ok()?;
            Some(serde_json::from_str(&text).unwrap())
        };
        let read = |name: &str| found(name).expect("a file of the vision oracle");
        Self {
            pictures: read("cases"),
            prompts: read("prompts"),
            answers: found("answers"),
            folder,
        }
    }

    pub fn cases(&self) -> Vec<Case> {
        let prompts = self.prompts.as_array().unwrap();
        let name = |prompt: &Value| prompt["name"].as_str().unwrap().to_owned();
        prompts.iter().map(|p| self.case(&name(p))).collect()
    }

    pub fn case(&self, name: &str) -> Case {
        let prompt = named(&self.prompts, name);
        let answers = self.answers.as_ref();
        let given = answers.map(|answers| named(answers, name));
        let picture = |span: &Value| {
            let offset = span["offset"].as_u64().unwrap() as usize;
            self.picture(span["picture"].as_str().unwrap(), offset)
        };
        Case {
            name: name.to_owned(),
            prompt: ids(&prompt["ids"]),
            pictures: prompt["spans"]
                .as_array()
                .unwrap()
                .iter()
                .map(picture)
                .collect(),
            answer: given.map(|given| self.answer(given)),
            cut: given.is_some_and(is_cut),
        }
    }

    fn answer(&self, answer: &Value) -> Vec<u32> {
        let mut tokens = ids(&answer["tokens"]);
        if answer["name"] == "tool_picture" && self.folder.ends_with("glimmer/vision") {
            tokens = [&HIDDEN.concat()[..], &tokens].concat();
        }
        let all = answer["completion_tokens"].as_u64().unwrap() as usize;
        let end = usize::from(!is_cut(answer));
        assert_eq!(tokens.len() + end, all, "the tokens of {}", answer["name"]);
        tokens
    }

    /// The picture `name`, for the tokens from `offset` on.
    pub fn picture(&self, name: &str, offset: usize) -> Picture {
        let of = named(&self.pictures["pictures"], name);
        let [height, width] = serde_json::from_value(of["grid"].clone()).unwrap();
        let mut grid = PatchGrid::new(height, width).unwrap();
        // As its preprocessing says, which one row of squares does not show.
        if self.folder.ends_with("nemo/vision") {
            grid = grid.with_breaks();
        }
        assert_eq!(of["tokens"], grid.tokens(), "{name}");
        let digest = u128::from_str_radix(of["digest"].as_str().unwrap(), 16).unwrap();
        let pixels = of["pixels"].as_str().unwrap();
        Picture {
            offset,
            grid,
            digest: digest.to_be_bytes(),
            pixels: std::fs::read(format!("{}/{pixels}", self.folder)).unwrap(),
        }
    }
}

fn named<'a>(list: &'a Value, name: &str) -> &'a Value {
    let mut list = list.as_array().unwrap().iter();
    list.find(|value| value["name"] == name).expect(name)
}

/// Whether its limit ended an answer of the oracle.
fn is_cut(answer: &Value) -> bool {
    answer["finish_reason"] == "length"
}

/// The tower, which counts what it encodes.
pub struct Tower {
    tower: VisionTower,
    encoded: Cell<usize>,
}

impl Tower {
    /// The one in the file that `variable` names.
    pub fn load(device: &Device, variable: &str) -> Self {
        let path = std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}"));
        let file = GgufFile::open(path).expect("the projector opens");
        Self {
            tower: VisionTower::load(device, &file).unwrap(),
            encoded: Cell::new(0),
        }
    }

    /// The pictures encoded since this was last asked.
    pub fn encoded(&self) -> usize {
        self.encoded.take()
    }

    /// Whether it has encoded any since then.
    pub fn has_encoded(&self) -> bool {
        self.encoded.get() > 0
    }
}

impl Encoder for Tower {
    fn encode(
        &self,
        device: &Device,
        picture: &Picture,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Buffer>> {
        let rows = Encoder::encode(&self.tower, device, picture, cancelled)?;
        self.encoded
            .set(self.encoded.get() + usize::from(rows.is_some()));
        Ok(rows)
    }
}

/// The greedy tokens after a prompt of which `sequence` holds `held` tokens.
fn ask<M: TargetModel>(
    sequence: &mut Sequence<'_, M>,
    prompt: &[u32],
    pictures: &[Picture],
    held: usize,
    count: usize,
) -> Vec<u32> {
    let resumed = sequence.resume_with_pictures(prompt, pictures.to_vec(), Sampling::GREEDY, 0);
    assert_eq!(resumed.unwrap(), held, "tokens held");
    let mut tokens = Vec::new();
    let emit = |token| {
        tokens.push(token);
        ControlFlow::Continue(())
    };
    let feed = |fed: &[u32]| sequence.feed(fed);
    generate(&prompt[held..], count, &[], feed, emit).unwrap();
    tokens
}

/// The logits after the prompt of `case` and `tokens`.
fn logits<M: TargetModel>(
    device: &Device,
    model: &M,
    tower: &Tower,
    case: &Case,
    tokens: &[u32],
) -> Vec<f32> {
    let ids = [&case.prompt, tokens].concat();
    let rows = |picture: &Picture| {
        let rows = tower.encode(device, picture, &|| false).unwrap();
        (picture.offset, picture.grid, rows.unwrap())
    };
    let pictures: Vec<(usize, PatchGrid, Buffer)> = case.pictures.iter().map(rows).collect();
    let row = model.sizes().hidden as usize * size_of::<u16>();
    let count = ids.len() as u32;
    let scratch = model.scratch(device, 1, MAX_PROMPT_ROWS, count).unwrap();
    let mut states = model.states(device, 1, count).unwrap();
    for (number, ids) in ids.chunks(MAX_PROMPT_ROWS as usize).enumerate() {
        let start = number * MAX_PROMPT_ROWS as usize;
        let part = |(offset, grid, rows): &(usize, PatchGrid, Buffer)| {
            let end = (offset + rows.len() / row).min(start + ids.len());
            let first = start.max(*offset);
            (first < end).then(|| PictureRows {
                first: (first - start) as u32,
                count: (end - first) as u32,
                grid: *grid,
                skipped: (first - offset) as u32,
                rows: rows
                    .view((first - offset) * row, (end - first) * row)
                    .unwrap(),
            })
        };
        let pictures: Vec<_> = pictures.iter().filter_map(part).collect();
        let step = model.prompt(device, &mut states, 0, ids, &pictures);
        let step = step.unwrap();
        let mut graph = CommandGraph::new();
        model.decode(&mut graph, &step, &scratch).unwrap();
        device.run(&graph).unwrap();
        states.keep_prompt(&step);
    }
    let bytes = model.sizes().vocabulary as usize * size_of::<f32>();
    scratch.logits().view(0, bytes).unwrap().read().unwrap()
}

/// Where the greedy `tokens` leave splash-m1's `answer`, which may be `cut`:
/// after how many, and what each chose there.
fn parting<M: TargetModel>(answer: &[u32], cut: bool, tokens: &[u32]) -> Option<(usize, u32, u32)> {
    let same = shared(tokens, answer);
    let stops = M::STOP_TOKENS;
    let ours = tokens[same];
    match answer.get(same) {
        Some(&served) => Some((same, ours, served)),
        None if cut || stops.contains(&ours) => None,
        None => Some((same, ours, stops[0])),
    }
}

/// The greedy answers to the oracle's prompts, with the draft and without, and
/// against splash-m1's if it has any: those that leave it where the two tokens
/// are no near tie are the `exceptions`, by name and tokens shared, and no others.
pub fn answers_the_oracle<M: TargetModel>(
    family: &str,
    exceptions: &[(&str, usize)],
    device: &Device,
    model: &M,
    draft: &Draft,
    tower: &Tower,
) {
    let allocated = || device.allocated_size() as f64 / 1e9;
    println!("{:.2} GB allocated before the prompts", allocated());
    let (mut changed, mut parted) = (Vec::new(), Vec::new());
    for case in Oracle::read(family).cases() {
        let Case {
            name,
            prompt,
            pictures,
            answer,
            cut,
        } = &case;
        let answered = answer.as_ref().map_or(0, |answer| answer.len() + 1);
        let count = answered.max(COUNT);
        let new = || {
            let room = (prompt.len() + count) as u32;
            Sequence::new(device, model, room)
                .unwrap()
                .with_encoder(tower)
        };
        let plain = ask(&mut new(), prompt, pictures, 0, count);
        let mut drafted = new().with_draft(draft).unwrap();
        let drafted = ask(&mut drafted, prompt, pictures, 0, count);
        if drafted != plain {
            changed.push(format!("{name} after {}", shared(&drafted, &plain)));
        }
        let Some(answer) = answer else {
            println!("{name}: {} tokens", plain.len());
            continue;
        };
        let length = answer.len();
        let Some((same, ours, served)) = parting::<M>(answer, *cut, &plain) else {
            println!("{name}: all {length} tokens");
            continue;
        };
        let logits = logits(device, model, tower, &case, &plain[..same]);
        let behind = logits[ours as usize] - logits[served as usize];
        println!("{name}: {same} of {length} tokens, then {served} is {behind} behind {ours}");
        if behind.abs() > NEAR_TIE {
            parted.push((name.clone(), same));
        }
    }
    println!("{:.2} GB after them", allocated());
    assert!(changed.is_empty(), "the draft changes {changed:?}");
    let parted: Vec<_> = parted.iter().map(|(name, at)| (&**name, *at)).collect();
    assert_eq!(parted, exceptions, "no near ties");
}

/// Another picture of the same size: `picture` upside down.
fn another(picture: &Picture) -> Picture {
    let mut other = picture.clone();
    // Whole pixels, of bytes or of fp32 values.
    other.pixels = other.pixels.rchunks(12).flatten().copied().collect();
    other.digest[0] ^= 1;
    other
}

/// The prompts of `cases` after `text`, as one.
fn joined(text: &[u32], cases: &[&Case]) -> (Vec<u32>, Vec<Picture>) {
    let (mut prompt, mut pictures) = (text.to_vec(), Vec::new());
    for case in cases {
        let moved = case.pictures.iter().cloned().map(|mut picture| {
            picture.offset += prompt.len();
            picture
        });
        pictures.extend(moved);
        prompt.extend(&case.prompt);
    }
    (prompt, pictures)
}

/// A sequence goes on from a prompt with the same pictures, and not from one
/// with others.
pub fn goes_on_from_the_same_alone<M: TargetModel>(
    family: &str,
    device: &Device,
    model: &M,
    draft: &Draft,
    tower: &Tower,
    long: &[u32],
) {
    let oracle = Oracle::read(family);
    let [exact, photo, two] = ["exact", "photo420", "two"].map(|name| oracle.case(name));
    let text = &long[..BEFORE];
    let (long, pictures) = joined(text, &[&photo, &exact]);
    let new = || {
        let empty = Sequence::new(device, model, (long.len() + 4 * COUNT) as u32);
        let empty = empty.unwrap().with_encoder(tower);
        empty.with_draft(draft).unwrap()
    };
    let read = |used: &mut _, prompt: &[u32], pictures: &[Picture], held| {
        let tokens = ask(used, prompt, pictures, held, COUNT);
        (tokens, tower.encoded())
    };
    // As the next turn has it: the answer, and some more.
    let turn = |prompt: &[u32], answer: &[u32]| [prompt, answer, &text[..COUNT]].concat();
    // What a later turn goes on from: all but what opens the answer.
    let kept = |prompt: &[u32]| prompt.len() - M::OPENING;
    let mut used = new();
    // Those of the prompts before do not count.
    tower.encoded();

    let first = read(&mut used, &exact.prompt, &exact.pictures, 0);
    assert_eq!(first.1, 1);
    let next = turn(&exact.prompt, &first.0);
    let (_, encoded) = read(&mut used, &next, &exact.pictures, kept(&exact.prompt));
    assert_eq!(encoded, 0, "the next turn");
    // Another picture of the same size, for the same ids.
    let other = [another(&exact.pictures[0])];
    let got = read(&mut used, &next, &other, 0);
    assert_eq!(got, read(&mut new(), &next, &other, 0), "another picture");

    // A client that leaves while the first of two is encoded, as it is again.
    used.forget_prompt();
    used.resume_with_pictures(&two.prompt, two.pictures, Sampling::GREEDY, 0)
        .unwrap();
    let gone = || tower.has_encoded();
    assert!(used.feed_unless(&two.prompt, &gone).unwrap().is_empty());
    assert_eq!(tower.encoded(), 1, "a client that left");
    let got = read(&mut used, &exact.prompt, &exact.pictures, 0);
    assert_eq!(got, (first.0, 0), "after a client that left, seen before");

    // Its copy on the way ends inside the first picture.
    let span = pictures[0].offset..pictures[0].offset + pictures[0].grid.tokens() as usize;
    assert!(span.contains(&COPIED));
    let first = read(&mut used, &long, &pictures, 0);
    assert_eq!(first.1, 1, "the second was seen before");
    // At least one token is read again: with no opening, from the copy before.
    let again = if M::OPENING > 0 { kept(&long) } else { COPIED };
    let got = read(&mut used, &long, &pictures, again);
    assert_eq!(got, (first.0.clone(), 0), "the same prompt");
    let next = turn(&long, &first.0);
    let (_, encoded) = read(&mut used, &next, &pictures, kept(&long));
    assert_eq!(encoded, 0, "the next turn of the long one");
    let mut others = pictures.clone();
    others[1] = another(&pictures[1]);
    let got = read(&mut used, &long, &others, COPIED);
    let want = read(&mut new(), &long, &others, 0);
    assert_eq!((got.0, got.1, want.1), (want.0, 1, 2), "another second");
    // The copy is no use with another first picture.
    others[0] = another(&others[0]);
    let held = used.resume_with_pictures(&long, others, Sampling::GREEDY, 0);
    assert_eq!(held.unwrap(), 0, "another first picture");
}
