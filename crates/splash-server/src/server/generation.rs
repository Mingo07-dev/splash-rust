//! Runs one generation: gives the job to the engine and its events to the
//! client, whole or as they come.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/server.py and server/dialects/openai.py (Apache-2.0; see NOTICE).
//! Changes: one request at a time, its events read from a channel.

use std::io;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use super::State;
use super::client::{Client, Interruption};
use super::request::Request;
use crate::answer::{Answer, Message, Reader, Tally};
use crate::engine::{Event, FinishReason, Job};
use crate::error::ApiError;
use crate::http::{EventStream, Response};
use crate::log::{self, Ending, Thinking};
use crate::output::{Delta, End, Mode};

/// The longest a stream says nothing.
const KEEPALIVE: Duration = Duration::from_secs(2);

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
    client: Client<'a>,
    number: u64,
    thinking: Option<Thinking>,
    answer: Answer,
    reader: Reader<'a>,
    tally: Tally,
    sink: Sink<'a>,
}

/// Generates what `request` asks for. Gives the response still to be sent,
/// none if the client has it all or left meanwhile; an error if the engine did
/// not get the job or did not take it.
pub(super) fn run(
    state: &State,
    request: Request,
    mut client: Client,
) -> Result<Option<Response>, Interruption> {
    client.look()?;
    let cancel = CancelOnDrop(Arc::default());
    // Bounded by the context, which is a `u32`.
    let tally = Tally::new(request.prompt.len() as u32, Instant::now());
    let job = Job {
        prompt: request.prompt,
        pictures: request.pictures,
        held: request.held.map(Arc::new),
        sampling: request.generation.sampling,
        max_tokens: request.max_tokens,
        cache_salt: request.generation.cache_salt,
        cancel: Arc::clone(&cancel.0),
    };
    let events = state.engine.submit(job).map_err(ApiError::from)?;
    let (mode, sink) = if request.delivery.stream {
        let sink = Sink::Stream {
            events: EventStream::new(client.stream()),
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
        thinking: request.thinking,
        answer: Answer::new(request.kind, state.served_name.clone()),
        reader: Reader::new(&state.chat, request.format, mode, stops),
        tally,
        sink,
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
            let event = events.recv_timeout(self.client.patience());
            self.client.check()?;
            match event {
                Ok(Event::Started { cached_tokens }) => self.start(cached_tokens)?,
                Ok(Event::Tokens(tokens)) => self.pass_on(&tokens)?,
                Ok(Event::Finished(FinishReason::Stop)) => {
                    // The token that ends the answer was generated too.
                    self.count(1);
                    return Ok(End::Stop);
                }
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
        self.count(read.tokens);
        match &mut self.sink {
            Sink::Whole(message) => {
                message.extend(read.deltas);
                Ok(())
            }
            Sink::Stream { events, .. } => events.send(chunks(&self.answer, &read.deltas)),
        }
    }

    fn count(&mut self, tokens: u32) {
        if self.tally.add(tokens, Instant::now()) {
            self.log(&log::first_token(self.number, &self.tally));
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
