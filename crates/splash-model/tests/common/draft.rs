//! What the tests of the drafts share: the target's rows that upstream's
//! teacher-logits tool captured, and what upstream's draft proposed after them.

use serde_json::Value;
use splash_metal::{Buffer, Device};
use splash_model::draft::{Draft, DraftScratch};
use splash_model::ops::{CANDIDATES, Lattice};
use splash_model::target::DraftTarget;

use super::oracle;
use super::rows::run;

/// The tokens before each of the oracle's proposals.
pub const STARTS: [usize; 3] = [100, 700, 2040];

pub const WIDTH: usize = CANDIDATES as usize;

/// What upstream's draft made of a text's first tokens.
pub struct Upstream {
    /// The bits of the target's bf16 rows, a token's captured layers one after
    /// the other.
    pub captured: Vec<u16>,
    /// The token after them, which the proposal goes on from.
    pub anchor: u32,
    pub lattice: Lattice,
}

impl Upstream {
    /// After `start` tokens, from the oracle's `folder`.
    pub fn read(folder: &str, start: usize) -> Self {
        let read = |name: &str| {
            let path = format!("{}/{folder}draft/start_{start}.{name}", oracle());
            std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
        };
        let json: Value = serde_json::from_slice(&read("json")).unwrap();
        let numbers = |name: &str| -> Vec<f64> {
            let list = json[name].as_array().expect(name).iter();
            list.map(|n| n.as_f64().unwrap()).collect()
        };
        let floats = |name| numbers(name).iter().map(|&n| n as f32).collect();
        let captured = read("captures.bf16");
        let captured = captured.as_chunks().0.iter();
        Self {
            captured: captured.map(|&word| u16::from_le_bytes(word)).collect(),
            anchor: json["anchor"].as_u64().unwrap() as u32,
            lattice: Lattice {
                tokens: numbers("candidates").iter().map(|&n| n as u32).collect(),
                logits: floats("unary"),
                edges: floats("edges"),
            },
        }
    }
}

/// What the draft proposes after the target's `captured` rows of `tokens`.
pub fn propose(
    device: &Device,
    (target, draft): (&impl DraftTarget, &Draft),
    captured: &Buffer,
    tokens: &[u32],
    anchor: u32,
    scratch: &DraftScratch,
) -> Lattice {
    let mut context = draft.context(device).unwrap();
    run(device, |graph| {
        draft
            .follow(graph, device, &mut context, captured, 0, tokens, scratch)
            .unwrap();
        draft
            .propose(graph, device, target, &context, anchor, scratch)
            .unwrap();
    });
    draft.lattice(scratch).unwrap()
}

/// Prints how far a proposal is from upstream's, and holds it to `bound` on
/// the logits and edges of the candidates both have.
pub fn assert_agrees(label: &str, got: &Lattice, want: &Lattice, bound: f32) {
    let (mut shared, mut worst, mut worst_edge) = (0, 0.0f32, 0.0f32);
    for position in 0..want.tokens.len() / WIDTH {
        let row = position * WIDTH..(position + 1) * WIDTH;
        let (ours, theirs) = (&got.tokens[row.clone()], &want.tokens[row.clone()]);
        let places = theirs.iter().map(|t| ours.iter().position(|o| o == t));
        for (theirs, ours) in places.enumerate().filter_map(|(t, o)| Some((t, o?))) {
            shared += 1;
            let difference = got.logits[row.start + ours] - want.logits[row.start + theirs];
            worst = worst.max(difference.abs());
            // The first position's edges are the anchor's.
            if position == 0 {
                let table = position * WIDTH * WIDTH;
                let difference = got.edges[table + ours] - want.edges[table + theirs];
                worst_edge = worst_edge.max(difference.abs());
            }
        }
        assert_eq!(
            ours[0], theirs[0],
            "{label}: best of position {position}, logits off by at most {worst} up to it"
        );
    }
    println!(
        "{label}: {shared} of {} candidates shared, logits off by at most {worst}, \
         the anchor's edges by {worst_edge}",
        want.tokens.len()
    );
    assert!(worst <= bound && worst_edge <= bound, "{label}");
    assert!(shared * 10 >= want.tokens.len() * 9, "{label}");
}
