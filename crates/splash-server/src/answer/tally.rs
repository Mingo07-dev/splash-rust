//! What a generation took, in tokens and in time.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/metrics.py (Apache-2.0; see NOTICE). Changes: timed by the server
//! from the engine's events.

use std::time::{Duration, Instant};

use serde_json::{Value, json};

#[derive(Clone, Debug)]
pub(crate) struct Tally {
    pub prompt_tokens: u32,
    /// Of the prompt's, those the engine had already computed.
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    /// Of the completion's, those of the reasoning.
    pub reasoning_tokens: u32,
    submitted: Instant,
    started: Option<Instant>,
    first: Option<FirstTokens>,
    ended: Option<Instant>,
}

/// The first tokens come together, computed before they are seen: none of
/// them counts in the speed.
#[derive(Clone, Copy, Debug)]
struct FirstTokens {
    at: Instant,
    count: u32,
}

impl Tally {
    pub fn new(prompt_tokens: u32, submitted: Instant) -> Self {
        Self {
            prompt_tokens,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            submitted,
            started: None,
            first: None,
            ended: None,
        }
    }

    /// The engine began to read the prompt.
    pub fn start(&mut self, cached_tokens: u32, at: Instant) {
        self.cached_tokens = cached_tokens;
        self.started = Some(at);
    }

    pub fn has_started(&self) -> bool {
        self.started.is_some()
    }

    /// `count` tokens came together; true if they are the first.
    pub fn add(&mut self, count: u32, at: Instant) -> bool {
        self.completion_tokens += count;
        let first = self.first.is_none() && count > 0;
        if first {
            self.first = Some(FirstTokens { at, count });
        }
        first
    }

    pub fn end(&mut self, at: Instant) {
        self.ended = Some(at);
    }

    /// From the request to its first token, the wait for its turn included.
    pub fn time_to_first_token(&self) -> Option<Duration> {
        Some(self.first?.at.duration_since(self.submitted))
    }

    /// The speed after the first tokens.
    pub fn tokens_per_second(&self) -> Option<f64> {
        let later = self.completion_tokens - self.first?.count;
        let seconds = self.generation_time()?.as_secs_f64();
        (later > 0 && seconds > 0.0).then(|| f64::from(later) / seconds)
    }

    fn generation_time(&self) -> Option<Duration> {
        Some(self.ended?.duration_since(self.first?.at))
    }

    /// OpenAI's `usage`.
    pub fn usage(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": self.reasoning_tokens},
        })
    }

    /// llama-server's `timings`; what is not known is 0.
    pub fn timings(&self) -> Value {
        let reading = match (self.started, self.first) {
            (Some(started), Some(first)) => first.at.duration_since(started),
            _ => Duration::ZERO,
        };
        let read = f64::from(self.prompt_tokens.saturating_sub(self.cached_tokens));
        let reading_speed = if reading.is_zero() {
            0.0
        } else {
            read / reading.as_secs_f64()
        };
        json!({
            "prompt_n": self.prompt_tokens,
            "prompt_ms": milliseconds(reading),
            "prompt_per_second": reading_speed,
            "predicted_n": self.completion_tokens,
            "predicted_ms": milliseconds(self.generation_time().unwrap_or_default()),
            "predicted_per_second": self.tokens_per_second().unwrap_or_default(),
            "cache_n": self.cached_tokens,
        })
    }
}

fn milliseconds(time: Duration) -> f64 {
    time.as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 100 tokens of which 20 cached, read in half a second after 10 ms in the
    /// queue; 3 tokens at first, then 20 in a second.
    fn finished() -> Tally {
        let submitted = Instant::now();
        let at = |milliseconds| submitted + Duration::from_millis(milliseconds);
        let mut tally = Tally::new(100, submitted);
        tally.start(20, at(10));
        assert!(!tally.add(0, at(100)));
        assert!(tally.add(3, at(510)));
        assert!(!tally.add(20, at(1000)));
        tally.end(at(1510));
        tally
    }

    #[test]
    fn times_and_speeds_leave_out_what_was_computed_before() {
        assert_eq!(
            finished().timings(),
            json!({"prompt_n": 100, "prompt_ms": 500.0, "prompt_per_second": 160.0,
                   "predicted_n": 23, "predicted_ms": 1000.0, "predicted_per_second": 20.0,
                   "cache_n": 20})
        );
        assert_eq!(finished().tokens_per_second(), Some(20.0));
        let first = finished().time_to_first_token();
        assert_eq!(first, Some(Duration::from_millis(510)));
    }

    #[test]
    fn usage_is_openais() {
        let mut tally = finished();
        tally.reasoning_tokens = 7;
        assert_eq!(
            tally.usage(),
            json!({"prompt_tokens": 100, "completion_tokens": 23, "total_tokens": 123,
                   "prompt_tokens_details": {"cached_tokens": 20},
                   "completion_tokens_details": {"reasoning_tokens": 7}})
        );
    }

    #[test]
    fn what_did_not_happen_takes_no_time() {
        let now = Instant::now();
        let mut tally = Tally::new(5, now);
        tally.start(5, now);
        tally.end(now);
        assert_eq!(tally.time_to_first_token(), None);
        assert_eq!(tally.tokens_per_second(), None);
        let nothing = json!({"prompt_n": 5, "prompt_ms": 0.0, "prompt_per_second": 0.0,
                             "predicted_n": 0, "predicted_ms": 0.0,
                             "predicted_per_second": 0.0, "cache_n": 5});
        assert_eq!(tally.timings(), nothing);
        // All at once: no time to divide by.
        assert!(tally.add(4, now));
        assert_eq!(tally.timings()["prompt_per_second"], 0.0);
        assert_eq!(tally.tokens_per_second(), None);
    }
}
