//! A picture's rows in Muse Glimmer's prompts: a text's embedded tokens for a
//! picture count as the text does, whatever tokens they stand for, and steps may
//! cut a picture anywhere.
//!
//! Run: `SPLASH_RUST_GLIMMER_GGUF=<path> SPLASH_RUST_GLIMMER_MMPROJ=<path> cargo
//! test -p splash-model --release --test glimmer_pictures -- --ignored
//! --nocapture --test-threads=1`, with the ids of `scripts/oracle/dump_long.py
//! --family glimmer` in `testdata/oracle/glimmer/long` and the files of
//! `scripts/oracle/dump_vision.py` in `testdata/oracle/glimmer/vision`.

// GPU tests need an Apple-silicon Mac; elsewhere they are not built.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::ops::Range;
use std::time::Duration;

use common::glimmer::{Glimmer, HIDDEN};
use common::rows::run;
use common::steps::{DRAFT_ROWS, chunks, differing, logits_after, logits_row};
use common::vision::projector_path;
use common::{ids_of, oracle};
use serde_json::Value;
use splash_gguf::GgufFile;
use splash_metal::{Buffer, CommandGraph, Device};
use splash_model::glimmer::graph::Model;
use splash_model::reference::argmax;
use splash_model::selection::RowMode;
use splash_model::target::{PictureRows, TargetModel, TargetStates};
use splash_model::vision::{PatchGrid, VisionTower};

/// The token that stands for each row of a picture.
const PAD: u32 = 200_092;
/// Tokens of the prompt, and those of them that are the picture's.
const PROMPT: usize = 1900;
const PICTURE: Range<usize> = 300..1700;
/// Tokens forced after the prompt, whose logits are compared too.
const FORCED: usize = 8 * DRAFT_ROWS;
/// Lengths of steps that cut the picture in two, in three, and beside its first
/// row and before its last.
const CUTS: [&[usize]; 3] = [&[1000, 900], &[700, 500, 700], &[300, 1, 1398, 1, 200]];
/// The oracle's largest picture, of 4,096 tokens, and steps that cut its prompt
/// of 4,259: as the engine does, and otherwise.
const LARGEST: &str = "over";
const LARGEST_STEPS: [usize; 3] = [2048, 2048, 163];
const LARGEST_CUTS: [&[usize]; 2] = [&[1400, 1400, 1459], &[1024, 2048, 1187]];
/// The most that the best token may lead by where rounding leaves another.
const NEAR_TIE: f32 = 0.15;

fn load(glimmer: &Glimmer) -> Model<'_> {
    let mut model = Model::load(&glimmer.device, &glimmer.file).unwrap();
    model.mode = RowMode::Independent;
    model
}

/// A picture's rows, and the prompt's tokens that they stand for.
struct Picture {
    rows: Buffer,
    grid: PatchGrid,
    tokens: Range<usize>,
}

/// The value called `name` in a file of `scripts/oracle/dump_vision.py`.
fn named(file: &str, list: &str, name: &str) -> Value {
    let text = std::fs::read_to_string(format!("{}/glimmer/vision/{file}.json", oracle()));
    let value: Value = serde_json::from_str(&text.expect(file)).unwrap();
    let list = value.pointer(list).unwrap().as_array().unwrap();
    list.iter().find(|v| v["name"] == name).expect(name).clone()
}

impl Picture {
    /// The oracle's `name`, for the tokens from `offset` on.
    fn encoded(device: &Device, name: &str, offset: usize) -> Self {
        let case = named("cases", "/pictures", name);
        let [height, width] = serde_json::from_value(case["grid"].clone()).unwrap();
        let grid = PatchGrid::new(height, width).unwrap();
        let pixels = std::fs::read(format!("{}/glimmer/vision/pixels/{name}.bin", oracle()));
        let file = GgufFile::open(projector_path()).expect("the projector opens");
        let tower = VisionTower::load(device, &file).unwrap();
        let encoded = tower.encode_reported(device, &pixels.unwrap(), grid);
        let (rows, report) = encoded.unwrap();
        println!(
            "{name}: encoded in {:.2?}, a command buffer at most {:.1?}",
            report.wall_time, report.longest_buffer
        );
        Self {
            rows,
            grid,
            tokens: offset..offset + grid.tokens() as usize,
        }
    }

    /// Its part of a step of these tokens.
    fn part(&self, step: &Range<usize>) -> Option<PictureRows> {
        let part = self.tokens.start.max(step.start)..self.tokens.end.min(step.end);
        if part.is_empty() {
            return None;
        }
        let bytes = HIDDEN * size_of::<u16>();
        let start = (part.start - self.tokens.start) * bytes;
        Some(PictureRows {
            first: (part.start - step.start) as u32,
            count: part.len() as u32,
            grid: self.grid,
            skipped: (part.start - self.tokens.start) as u32,
            rows: self.rows.view(start, part.len() * bytes).unwrap(),
        })
    }
}

/// The logits after the prompt `ids`, with a `picture` or without, read in steps
/// of these `lengths`, and those of the rows of the `forced` tokens.
fn logits(
    glimmer: &Glimmer,
    model: &Model,
    (ids, forced): (&[u32], &[u32]),
    picture: Option<&Picture>,
    lengths: &[usize],
) -> Vec<Vec<f32>> {
    assert_eq!(lengths.iter().sum::<usize>(), ids.len());
    let device = &glimmer.device;
    let tokens = (ids.len() + forced.len() + DRAFT_ROWS) as u32;
    let rows = *lengths.iter().max().unwrap() as u32;
    let scratch = model.scratch(device, 1, rows, tokens).unwrap();
    let mut states = model.states(device, 1, tokens).unwrap();
    let (mut start, mut longest) = (0, Duration::ZERO);
    for length in lengths {
        let range = start..start + length;
        let rows = picture.and_then(|picture| picture.part(&range));
        let ids = &ids[range.clone()];
        let step = model.prompt(device, &mut states, 0, ids, rows.as_slice());
        let step = step.unwrap();
        let mut graph = CommandGraph::new();
        model.decode(&mut graph, &step, &scratch).unwrap();
        longest = longest.max(device.run(&graph).unwrap().longest_buffer);
        states.keep_prompt(&step);
        start = range.end;
    }
    println!("steps of {lengths:?}: a command buffer at most {longest:.1?}");
    let mut logits = vec![logits_row(model, &scratch, 0)];
    let steps = chunks(forced, DRAFT_ROWS);
    logits.extend(logits_after(device, model, &mut states, &scratch, &steps).0);
    logits
}

/// The most by which `want`'s best token leads in a row where `got` has another,
/// and what is `compared` printed.
fn missed_lead(compared: &str, want: &[Vec<f32>], got: &[Vec<f32>]) -> f32 {
    let mut misses = Vec::new();
    let mut largest = 0.0f32;
    for (row, (want, got)) in want.iter().zip(got).enumerate() {
        let errors = want.iter().zip(got).map(|(w, g)| (w - g).abs());
        largest = errors.fold(largest, f32::max);
        let (best, chosen) = (argmax(want) as usize, argmax(got) as usize);
        if best != chosen {
            misses.push((row, want[best] - want[chosen]));
        }
    }
    let rows = want.len();
    println!(
        "{compared}: {} of {rows} rows the same bits, logits off by {largest} at most, \
         other best tokens (row, lead): {misses:?}",
        rows - differing(want, got).len(),
    );
    misses.iter().map(|miss| miss.1).fold(0.0, f32::max)
}

/// A text whose tokens in [`PICTURE`] are pads, their embedded rows for a
/// picture, and what follows it.
struct Hidden {
    text: Vec<u32>,
    pads: Vec<u32>,
    picture: Picture,
    forced: Vec<u32>,
}

impl Hidden {
    fn new(glimmer: &Glimmer, model: &Model) -> Self {
        let device = &glimmer.device;
        let mut text = ids_of("glimmer/long", PROMPT + FORCED);
        let forced = text.split_off(PROMPT);
        let mut pads = text.clone();
        pads[PICTURE].fill(PAD);
        let rows = device.buffer_with(&vec![0u16; PICTURE.len() * HIDDEN]);
        let rows = rows.unwrap();
        run(device, |g| {
            let embedded = model.embed_tokens(g, device, &text[PICTURE], &rows);
            embedded.unwrap();
        });
        let picture = Picture {
            rows,
            grid: PatchGrid::new(80, 70).unwrap(),
            tokens: PICTURE,
        };
        Self {
            text,
            pads,
            picture,
            forced,
        }
    }
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn a_texts_embedded_rows_over_pads_count_as_the_text() {
    let glimmer = Glimmer::open();
    let model = load(&glimmer);
    let Hidden {
        text,
        pads,
        picture,
        forced,
    } = &Hidden::new(&glimmer, &model);
    let of = |ids: &[u32], picture| logits(&glimmer, &model, (ids, forced), picture, &[PROMPT]);
    let over_pads = of(pads, Some(picture));
    // The very bits, whatever tokens are under the rows.
    let over_text = of(text, Some(picture));
    assert_eq!(differing(&over_text, &over_pads), [], "the pads count");
    // A text's own rows are fp32, a picture's bf16.
    let lead = missed_lead("against the text", &of(text, None), &over_pads);
    assert!(lead <= NEAR_TIE, "another best token, {lead} behind");
    // Without the rows the pads leave something else.
    assert!(missed_lead("against bare pads", &of(pads, None), &over_pads) > NEAR_TIE);
}

/// Checks that a prompt read in steps of any of `cuts` leaves the best tokens it
/// does in steps of `lengths`.
fn check_cuts(
    glimmer: &Glimmer,
    model: &Model,
    prompt: (&[u32], &[u32]),
    picture: &Picture,
    lengths: &[usize],
    cuts: &[&[usize]],
) {
    let of = |lengths| logits(glimmer, model, prompt, Some(picture), lengths);
    let want = of(lengths);
    for cut in cuts {
        let lead = missed_lead(&format!("steps of {cut:?}"), &want, &of(cut));
        assert!(
            lead <= NEAR_TIE,
            "{cut:?}: another best token, {lead} behind"
        );
    }
}

#[test]
#[ignore = "needs Glimmer's GGUF (SPLASH_RUST_GLIMMER_GGUF)"]
fn a_picture_cut_by_steps_leaves_the_best_tokens() {
    let glimmer = Glimmer::open();
    let model = load(&glimmer);
    let hidden = &Hidden::new(&glimmer, &model);
    let prompt = (&hidden.pads[..], &hidden.forced[..]);
    check_cuts(&glimmer, &model, prompt, &hidden.picture, &[PROMPT], &CUTS);
}

#[test]
#[ignore = "needs Glimmer's GGUF and projector (SPLASH_RUST_GLIMMER_GGUF, SPLASH_RUST_GLIMMER_MMPROJ)"]
fn the_largest_picture_cut_by_steps_leaves_the_best_tokens() {
    let ids = |value: &Value| serde_json::from_value::<Vec<u32>>(value.clone()).unwrap();
    let prompt = named("prompts", "", LARGEST);
    let offset = prompt["spans"][0]["offset"].as_u64().unwrap() as usize;
    let answer = ids(&named("answers", "", LARGEST)["tokens"]);
    let glimmer = Glimmer::open();
    let picture = Picture::encoded(&glimmer.device, LARGEST, offset);
    let model = load(&glimmer);
    let prompt = (&ids(&prompt["ids"])[..], &answer[..]);
    let (lengths, cuts) = (&LARGEST_STEPS, &LARGEST_CUTS);
    check_cuts(&glimmer, &model, prompt, &picture, lengths, cuts);
}
