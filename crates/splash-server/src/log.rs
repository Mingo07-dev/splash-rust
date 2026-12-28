//! What the server says of itself, a line at a time. LLMBar reads these lines
//! to show what the model does, so their wording is fixed.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/diagnostics.py (Apache-2.0; see NOTICE). Changes: one stream, no
//! speculation or cache details, the effort only as the client sent it.

use std::io::{self, Write};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::answer::Tally;

const MOST_PATH_CHARACTERS: usize = 256;

/// Where the lines go. Clones write to the same place.
#[derive(Clone)]
pub struct Log(Arc<Mutex<dyn Write + Send>>);

impl Log {
    pub fn new(writer: impl Write + Send + 'static) -> Self {
        Self(Arc::new(Mutex::new(writer)))
    }

    pub fn stdout() -> Self {
        Self::new(io::stdout())
    }

    /// Writes `message` after the local time, as one line in one write.
    pub fn line(&self, message: &str) {
        let line = format!("{} {message}\n", local_time());
        let mut writer = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        // A log nobody can write to must not stop the server.
        let _ = writer
            .write_all(line.as_bytes())
            .and_then(|()| writer.flush());
    }
}

/// What a chat request asked of the reasoning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Thinking {
    /// As the client named it.
    pub effort: Option<String>,
    /// Whether the prompt opened it; unknown of a model that opens it itself.
    pub on: Option<bool>,
}

/// How a request the engine took came to its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ending {
    Done,
    Cancelled,
}

/// The engine began `request`; `thinking` is a chat's.
pub(crate) fn started(request: u64, tally: &Tally, thinking: Option<&Thinking>) -> String {
    let mut line = format!("Started · {}", input(request, tally));
    if let Some(thinking) = thinking {
        let effort = thinking.effort.as_deref().unwrap_or("absent");
        line.push_str(&format!(" · effort {effort}"));
        if let Some(on) = thinking.on {
            line.push_str(if on {
                " · thinking on"
            } else {
                " · thinking off"
            });
        }
    }
    line
}

pub(crate) fn first_token(request: u64, tally: &Tally) -> String {
    let time = tally.time_to_first_token().unwrap_or_default();
    format!(
        "TTFT of request {request}: {:.3} ms",
        time.as_secs_f64() * 1000.0
    )
}

pub(crate) fn ended(ending: Ending, request: u64, tally: &Tally) -> String {
    let mut line = format!(
        "{ending:?} · {} · output {}",
        input(request, tally),
        grouped(tally.completion_tokens)
    );
    if let Some(time) = tally.time_to_first_token() {
        line.push_str(&format!(" · TTFT {:.1}s", time.as_secs_f64()));
    }
    if let Some(speed) = tally.tokens_per_second() {
        line.push_str(&format!(" · {speed:.1} tok/s"));
    }
    line
}

/// The engine or the server gave `request` up. Only the code is told: a
/// message may quote the request.
pub(crate) fn failed(request: u64, code: &str) -> String {
    format!("Error · request {request} · {code}")
}

/// A request that never reached the engine.
pub(crate) fn refused(code: &str, method: &str, path: &str) -> String {
    // Nothing a client sends may look like a line or a part of one.
    let shown = |text: &str| -> String {
        text.chars()
            .take(MOST_PATH_CHARACTERS)
            .map(|c| if c.is_ascii_graphic() { c } else { '?' })
            .collect()
    };
    format!("Error · {code} · {} {}", shown(method), shown(path))
}

fn input(request: u64, tally: &Tally) -> String {
    format!(
        "request {request} · input {} · cached {}",
        grouped(tally.prompt_tokens),
        grouped(tally.cached_tokens)
    )
}

/// `number` with a comma every three digits.
fn grouped(number: u32) -> String {
    let digits = number.to_string();
    let mut grouped = String::new();
    for (at, digit) in digits.chars().enumerate() {
        if at > 0 && (digits.len() - at).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

/// `HH:MM:SS` where this machine is; the standard library only knows UTC.
fn local_time() -> String {
    let since_1970 = SystemTime::now().duration_since(UNIX_EPOCH);
    let seconds = since_1970.map_or(0, |time| time.as_secs()) as libc::time_t;
    // SAFETY: `tm` is plain integers and a pointer that may be null, and
    // `localtime_r` reads one of its arguments and writes the other, both alive
    // for the call.
    let local = unsafe {
        let mut local = std::mem::zeroed::<libc::tm>();
        libc::localtime_r(&seconds, &mut local);
        local
    };
    format!(
        "{:02}:{:02}:{:02}",
        local.tm_hour, local.tm_min, local.tm_sec
    )
}

#[cfg(test)]
mod tests {
    //! The lines of paperniuk/splash 1.8.2-m1 (9fbac1ee),
    //! dev/tests/server/log_lines_golden.txt (Apache-2.0; see NOTICE).

    use std::time::{Duration, Instant};

    use super::*;

    fn tally(prompt: u32, cached: u32) -> Tally {
        let now = Instant::now();
        let mut tally = Tally::new(prompt, now);
        tally.start(cached, now);
        tally
    }

    #[test]
    fn a_start_says_what_was_asked() {
        let tally = tally(4096, 1024);
        let mut thinking = Thinking {
            effort: Some("none".to_owned()),
            on: Some(false),
        };
        assert_eq!(
            started(7, &tally, Some(&thinking)),
            "Started · request 7 · input 4,096 · cached 1,024 · effort none · thinking off"
        );
        thinking = Thinking {
            effort: None,
            on: Some(true),
        };
        assert!(started(7, &tally, Some(&thinking)).ends_with(" · effort absent · thinking on"));
        thinking.on = None;
        assert!(started(7, &tally, Some(&thinking)).ends_with(" · cached 1,024 · effort absent"));
        assert_eq!(
            started(8, &tally, None),
            "Started · request 8 · input 4,096 · cached 1,024"
        );
    }

    #[test]
    fn an_end_says_what_was_done() {
        let now = Instant::now();
        let mut tally = Tally::new(4096, now);
        tally.start(1024, now);
        tally.add(1, now + Duration::from_micros(400_250));
        assert_eq!(first_token(7, &tally), "TTFT of request 7: 400.250 ms");
        tally.add(573, now + Duration::from_secs(1));
        tally.end(now + Duration::from_micros(400_250 + 15_570_652));
        assert_eq!(
            ended(Ending::Done, 7, &tally),
            "Done · request 7 · input 4,096 · cached 1,024 · output 574 · TTFT 0.4s · 36.8 tok/s"
        );
    }

    #[test]
    fn what_is_not_known_is_left_out() {
        assert_eq!(
            ended(Ending::Cancelled, 8, &tally(69, 0)),
            "Cancelled · request 8 · input 69 · cached 0 · output 0"
        );
    }

    #[test]
    fn an_error_is_only_its_code() {
        assert_eq!(
            failed(9, "runtime_unavailable"),
            "Error · request 9 · runtime_unavailable"
        );
        assert_eq!(
            refused("invalid_request_error", "POST", "/v1/completions"),
            "Error · invalid_request_error · POST /v1/completions"
        );
        assert_eq!(
            refused("not_found", "GET", "/a\nDone · request 1"),
            "Error · not_found · GET /a?Done???request?1"
        );
    }

    #[test]
    fn numbers_are_grouped_by_thousands() {
        for (number, text) in [
            (0, "0"),
            (999, "999"),
            (1000, "1,000"),
            (524_288, "524,288"),
        ] {
            assert_eq!(grouped(number), text);
        }
        assert_eq!(grouped(u32::MAX), "4,294,967,295");
    }

    #[test]
    fn every_line_is_one_write_after_the_time() {
        struct Writes(Arc<Mutex<Vec<String>>>);
        impl Write for Writes {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let text = String::from_utf8(bytes.to_vec()).expect("text");
                self.0.lock().expect("unpoisoned").push(text);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let writes = Arc::default();
        let log = Log::new(Writes(Arc::clone(&writes)));
        log.line("Stopping · releasing engine resources");
        log.clone().line("Loading · m6");
        let writes = writes.lock().expect("unpoisoned");
        assert_eq!(writes.len(), 2);
        let (time, message) = writes[0].split_once(' ').expect("a time");
        assert_eq!(message, "Stopping · releasing engine resources\n");
        let parts: Vec<u32> = time.split(':').map(|part| part.parse().unwrap()).collect();
        assert!(matches!(parts[..], [0..24, 0..60, 0..61]), "{time}");
    }
}
