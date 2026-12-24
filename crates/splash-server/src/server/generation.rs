//! Runs one generation: gives the job to the engine and its events to the
//! client, whole or as they come.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/server.py and server/dialects/openai.py (Apache-2.0; see NOTICE).
//! Changes: no time limit but the one a request asks for.

use std::io::{self, Read};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use super::State;
use super::request::Request;
use crate::answer::{Answer, Message, Reader, Tally};
use crate::engine::{Event, FinishReason, Job};
use crate::error::ApiError;
use crate::http::{EventStream, Response};
use crate::log::{self, Ending, Thinking};
use crate::output::{Delta, End, Mode};

/// How often a generation looks whether its client is still there.
const POLL: Duration = Duration::from_millis(200);
/// The longest a stream says nothing.
const KEEPALIVE: Duration = Duration::from_secs(2);

/// What ends a generation before its answer is whole.
enum Interruption {
    ClientGone,
    Failed(ApiError),
}

/// The only thing written to is the client.
impl From<io::Error> for Interruption {
    fn from(_: io::Error) -> Self {
        Self::ClientGone
    }
}

/// Where the answer goes.
enum Sink<'a> {
    Whole(Message),
    Stream {
        events: EventStream<&'a TcpStream>,
        include_usage: bool,
    },
}

/// Tells the engine that nobody waits any more, whatever ends the wait.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A generation the engine took.
struct Run<'a> {
    state: &'a State,
    client: &'a TcpStream,
    number: u64,
    deadline: Option<Instant>,
    thinking: Option<Thinking>,
    answer: Answer,
    reader: Reader<'a>,
    tally: Tally,
    sink: Sink<'a>,
    /// When the client was last seen there.
    seen: Instant,
}

/// Generates what `request` asks for. Gives the response still to be sent,
/// none if the client has it all or is gone; an error if the engine did not
/// take the job.
pub(super) fn run(
    state: &State,
    request: Request,
    client: &TcpStream,
) -> Result<Option<Response>, ApiError> {
    let now = Instant::now();
    if is_gone(client) {
        return Ok(None);
    }
    let cancel = CancelOnDrop(Arc::default());
    // Bounded by the context, which is a `u32`.
    let tally = Tally::new(request.prompt.len() as u32, now);
    let events = state.engine.submit(Job {
        prompt: request.prompt,
        sampling: request.generation.sampling,
        max_tokens: request.max_tokens,
        cache_salt: request.generation.cache_salt,
        cancel: Arc::clone(&cancel.0),
    })?;
    let (mode, sink) = if request.delivery.stream {
        let sink = Sink::Stream {
            events: EventStream::new(client),
            include_usage: request.delivery.include_usage,
        };
        (Mode::Streamed, sink)
    } else {
        (Mode::Complete, Sink::Whole(Message::default()))
    };
    let stops = request.generation.stops;
    let mut run = Run {
        state,
        client,
        number: state.requests.fetch_add(1, Ordering::Relaxed) + 1,
        deadline: request
            .generation
            .timeout
            .and_then(|timeout| now.checked_add(timeout)),
        thinking: request.thinking,
        answer: Answer::new(request.kind, state.served_name.clone()),
        reader: Reader::new(&state.chat, request.format, mode, stops),
        tally,
        sink,
        seen: now,
    };
    let outcome = run.follow(&events);
    // Before the last write, which a slow client can hold up.
    drop(cancel);
    Ok(match outcome {
        Ok(end) => run.finish(end),
        Err(interruption) => run.interrupt(interruption),
    })
}

impl Run<'_> {
    /// Passes the events on until the answer ends.
    fn follow(&mut self, events: &Receiver<Event>) -> Result<End, Interruption> {
        loop {
            let event = events.recv_timeout(self.patience());
            self.check_client()?;
            match event {
                Ok(Event::Started { cached_tokens }) => self.start(cached_tokens)?,
                Ok(Event::Tokens(tokens)) => self.pass_on(&tokens)?,
                Ok(Event::Finished(FinishReason::Stop)) => return Ok(End::Stop),
                Ok(Event::Finished(FinishReason::Length)) => return Ok(End::Length),
                Ok(Event::Failed(message)) => return Err(broken(message)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err(broken("the engine stopped")),
            }
            if self.reader.stopped() {
                return Ok(End::Stop);
            }
            self.keep_alive()?;
        }
    }

    /// How long to wait for an event before looking around.
    fn patience(&self) -> Duration {
        self.deadline.map_or(POLL, |deadline| {
            POLL.min(deadline.saturating_duration_since(Instant::now()))
        })
    }

    fn check_client(&mut self) -> Result<(), Interruption> {
        let now = Instant::now();
        if self.deadline.is_some_and(|deadline| now >= deadline) {
            let late = ApiError::new(504, "request_timeout", "request timed out");
            return Err(Interruption::Failed(late));
        }
        if now.duration_since(self.seen) >= POLL {
            if is_gone(self.client) {
                return Err(Interruption::ClientGone);
            }
            self.seen = now;
        }
        Ok(())
    }

    fn start(&mut self, cached_tokens: u32) -> io::Result<()> {
        self.tally.start(cached_tokens, Instant::now());
        self.log(&log::started(
            self.number,
            &self.tally,
            self.thinking.as_ref(),
        ));
        match &mut self.sink {
            Sink::Whole(_) => Ok(()),
            Sink::Stream { events, .. } => events.send(self.answer.opening()),
        }
    }

    fn pass_on(&mut self, tokens: &[u32]) -> io::Result<()> {
        let read = self.reader.read(tokens);
        if self.tally.add(read.tokens, Instant::now()) {
            self.log(&log::first_token(self.number, &self.tally));
        }
        match &mut self.sink {
            Sink::Whole(message) => {
                message.extend(read.deltas);
                Ok(())
            }
            Sink::Stream { events, .. } => events.send(chunks(&self.answer, &read.deltas)),
        }
    }

    /// Breaks a long silence: a prompt being read, or a call's argument that
    /// is given only once it is whole. A client may count only real events as
    /// a sign of life, so after the opening it gets a chunk that adds nothing.
    fn keep_alive(&mut self) -> io::Result<()> {
        match &mut self.sink {
            Sink::Stream { events, .. } if events.silence() >= KEEPALIVE => {
                if self.tally.has_started() {
                    events.send([self.answer.idle()])
                } else {
                    events.comment()
                }
            }
            _ => Ok(()),
        }
    }

    fn finish(mut self, end: End) -> Option<Response> {
        self.tally.end(Instant::now());
        self.tally.reasoning_tokens = self.reader.reasoning_tokens();
        self.log(&log::ended(Ending::Done, self.number, &self.tally));
        let finished = self.reader.finish(end);
        let reason = match end {
            _ if finished.called => "tool_calls",
            End::Stop => "stop",
            End::Length => "length",
        };
        match self.sink {
            Sink::Whole(mut message) => {
                message.extend(finished.deltas);
                let body = self.answer.whole(message, reason, &self.tally);
                Some(Response::ok(body))
            }
            Sink::Stream {
                mut events,
                include_usage,
            } => {
                let last = self.answer.last(reason, &self.tally);
                let usage = include_usage.then(|| self.answer.usage(&self.tally));
                let rest = chunks(&self.answer, &finished.deltas);
                // Done either way, whether the client is there to read it.
                let _ = events.finish(rest.chain([last]).chain(usage));
                None
            }
        }
    }

    fn interrupt(mut self, interruption: Interruption) -> Option<Response> {
        self.tally.end(Instant::now());
        let error = match interruption {
            Interruption::ClientGone => {
                self.log(&log::ended(Ending::Cancelled, self.number, &self.tally));
                return None;
            }
            Interruption::Failed(error) => error,
        };
        self.log(&log::failed(self.number, error.code));
        match self.sink {
            Sink::Stream { mut events, .. } if events.is_open() => {
                // The status is sent: what is left is an event that tells.
                let _ = events.finish([error.body()]);
                None
            }
            _ => Some(error.into()),
        }
    }

    fn log(&self, line: &str) {
        self.state.log.line(line);
    }
}

fn chunks<'a>(answer: &'a Answer, deltas: &'a [Delta]) -> impl Iterator<Item = serde_json::Value> {
    deltas.iter().map(|delta| answer.piece(delta))
}

fn broken(message: impl Into<String>) -> Interruption {
    Interruption::Failed(ApiError::new(500, "runtime_error", message))
}

/// Whether the client closed its side. Its one request is read, so anything
/// else it sends is thrown away.
fn is_gone(mut client: &TcpStream) -> bool {
    if client.set_nonblocking(true).is_err() {
        return true;
    }
    let gone = match client.read(&mut [0; 4096]) {
        Ok(count) => count == 0,
        Err(error) => !matches!(
            error.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
        ),
    };
    client.set_nonblocking(false).is_err() || gone
}
