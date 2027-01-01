//! Prompts with pictures, on a server that LLMBar starts with a projector: what
//! a picture costs those who wait while it is encoded.

use std::net::TcpStream;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;

use super::client::{Served, await_that, numbers};
use super::vision::{Oracle, picture_part};

const CHAT: &str = "/v1/chat/completions";
const TEXT: &str = "/v1/completions";
/// Until the GPU has a picture well under way.
const BEGUN: Duration = Duration::from_secs(3);
/// From LLMBar's asking the process to end to its killing it.
const LLMBAR_KILLS_AFTER: Duration = Duration::from_secs(20);

/// A family's oracle and the server that is asked its questions.
pub struct Pictures {
    /// The name that it is served as.
    pub name: &'static str,
    pub oracle: Oracle,
}

impl Pictures {
    /// Asks about `count` pictures of the largest size, the first of which the
    /// engine then begins to encode.
    pub fn begin(&self, served: &Served, count: usize) -> TcpStream {
        let started = served.count("Started ·");
        let mut parts = vec![picture_part(&json!(self.oracle.picture_url("over"))); count];
        parts.push(json!({"type": "text", "text": "What is this?"}));
        let body = json!({"messages": [{"role": "user", "content": parts}]});
        let stream = served.begin(CHAT, &body);
        await_that("its start", || served.count("Started ·") > started);
        thread::sleep(BEGUN);
        stream
    }

    /// Before LLMBar kills it.
    pub fn ends_within_a_picture(&self, served: &mut Served) {
        let _reader = self.begin(served, 1);
        let start = Instant::now();
        let status = served.terminate();
        println!("ended after {:.2} s", start.elapsed().as_secs_f64());
        assert!(status.success(), "{status}");
        assert!(start.elapsed() < LLMBAR_KILLS_AFTER, "too slow an end");
    }

    /// The lines LLMBar looks for, and nothing of a picture.
    pub fn llmbar_reads(&self, lines: &[String]) {
        assert_eq!(lines[0], format!("Loading · model {}", self.name));
        let ready = format!("Ready · {} · context 128K · http://127.0.0.1:", self.name);
        assert!(lines[1].starts_with(&ready), "{}", lines[1]);
        for line in lines {
            assert!(!line.contains("base64") && line.len() < 200, "{line}");
        }
    }
}

/// The next client is answered within `patience` of the end of `stream`.
pub fn leaves(served: &Served, stream: TcpStream, patience: Duration) {
    let cancelled = served.count("Cancelled ·");
    drop(stream);
    let start = Instant::now();
    let body = json!({"prompt": "One, two,", "temperature": 0, "max_tokens": 16});
    served.post(TEXT, &body);
    let time = start.elapsed();
    println!("the next answered after {:.1} s", time.as_secs_f64());
    assert_eq!(served.count("Cancelled ·"), cancelled + 1);
    assert!(time < patience, "it went on");
}

/// The numbers of each answer that came to its end.
pub fn done(lines: &[String]) -> Vec<[u32; 3]> {
    let done = lines.iter().filter(|line| line.starts_with("Done · "));
    done.map(|line| numbers(line)).collect()
}

/// The path that the variable `name` holds.
pub fn path(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))
}

/// The memory for a model: two do not fit in it.
pub fn room() -> MutexGuard<'static, ()> {
    static ROOM: Mutex<()> = Mutex::new(());
    ROOM.lock().unwrap_or_else(PoisonError::into_inner)
}
