//! Greedy runs of one row a step, against the oracle's texts.

use std::ops::ControlFlow;

use serde_json::Value;
use splash_engine::decode::{Finish, Sequence, generate};
use splash_metal::Device;
use splash_model::target::TargetModel;

use super::{Text, shared};

/// The tool's best tokens and their logits, the best first, for each token
/// splash-m1 served.
struct Best(Vec<Vec<(u32, f64)>>);

impl Best {
    fn read(file: &Value) -> Self {
        let list = |v: &Value| v.as_array().unwrap().clone();
        let pair = |v: &Value| (v[0].as_u64().unwrap() as u32, v[1].as_f64().unwrap());
        let rows = list(&file["rows_data"]);
        let rows = rows
            .iter()
            .map(|row| list(&row["top"]).iter().map(pair).collect());
        Self(rows.collect())
    }

    /// How far below the tool's best token `token` lies at `row`, if the tool
    /// lists it.
    fn behind(&self, row: usize, token: u32) -> Option<f64> {
        let top = &self.0[row];
        let found = top.iter().find(|t| t.0 == token)?;
        Some(top[0].1 - found.1)
    }

    /// The same, to print.
    fn describe(&self, row: usize, token: u32) -> String {
        let top = &self.0[row];
        match self.behind(row, token) {
            Some(behind) => format!("{behind:.2}"),
            None => format!("over {:.2}", top[0].1 - top[top.len() - 1].1),
        }
    }
}

/// The `count` likeliest tokens after `prompt`, one row a step.
pub fn free_run<M: TargetModel>(
    device: &Device,
    model: &M,
    prompt: &[u32],
    count: usize,
) -> Vec<u32> {
    let room = (prompt.len() + count) as u32;
    let mut sequence = Sequence::new(device, model, room).unwrap();
    let mut got = Vec::new();
    let feed = |tokens: &[u32]| sequence.feed(tokens);
    let emit = |token| {
        got.push(token);
        ControlFlow::Continue(())
    };
    let finish = generate(prompt, count, &[], feed, emit).unwrap();
    assert_eq!(finish, Finish::Length);
    got
}

/// Where a free run leaves the stream splash-m1 served: how far below the
/// tool's best token there ours lies, and the one served, if the tool lists
/// them.
pub struct Parting {
    pub row: usize,
    pub behind: Option<f64>,
    pub served_behind: Option<f64>,
}

/// Runs `text` freely, whose rows the tool's `file` lists, and prints where
/// the two part, if they do.
pub fn compare_free_run<M: TargetModel>(
    device: &Device,
    model: &M,
    text: &Text,
    file: &Value,
) -> Option<Parting> {
    let Text {
        name,
        prompt,
        after: want,
    } = text;
    let got = free_run(device, model, prompt, want.len());
    let (same, count) = (shared(&got, want), want.len());
    if same == count {
        println!("{name}: all {count} tokens");
        return None;
    }
    let best = Best::read(file);
    println!(
        "{name}: {same} of {count} tokens; behind the tool's best: ours {}, the oracle's {}",
        best.describe(same, got[same]),
        best.describe(same, want[same]),
    );
    Some(Parting {
        row: same,
        behind: best.behind(same, got[same]),
        served_behind: best.behind(same, want[same]),
    })
}
