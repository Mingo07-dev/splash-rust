//! The client of a request under way: whether it still waits, and until when.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/server.py (Apache-2.0; see NOTICE). Changes: no time limit but the
//! one a request asks for.

use std::io::{self, Read};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use crate::error::ApiError;

/// How often a request under way looks whether its client is still there.
const POLL: Duration = Duration::from_millis(200);

/// What ends a request before its answer is whole.
pub(super) enum Interruption {
    ClientGone,
    Failed(ApiError),
}

/// The only thing written to is the client.
impl From<io::Error> for Interruption {
    fn from(_: io::Error) -> Self {
        Self::ClientGone
    }
}

impl From<ApiError> for Interruption {
    fn from(error: ApiError) -> Self {
        Self::Failed(error)
    }
}

pub(super) struct Client<'a> {
    stream: &'a TcpStream,
    since: Instant,
    deadline: Option<Instant>,
    /// When it was last seen there.
    seen: Option<Instant>,
}

impl<'a> Client<'a> {
    /// A client whose request has just been read.
    pub fn new(stream: &'a TcpStream) -> Self {
        Self {
            stream,
            since: Instant::now(),
            deadline: None,
            seen: None,
        }
    }

    pub fn stream(&self) -> &'a TcpStream {
        self.stream
    }

    /// Lets it wait `timeout` in all, counted from its request.
    pub fn waits(&mut self, timeout: Option<Duration>) {
        self.deadline = timeout.and_then(|timeout| self.since.checked_add(timeout));
    }

    /// How long to wait for anything before the next `check`.
    pub fn patience(&self) -> Duration {
        self.deadline.map_or(POLL, |deadline| {
            POLL.min(deadline.saturating_duration_since(Instant::now()))
        })
    }

    /// Fails once the client has waited as long as it would, or is seen to be
    /// gone; it is looked for only so often.
    pub fn check(&mut self) -> Result<(), Interruption> {
        match self.seen {
            Some(seen) if seen.elapsed() < POLL => self.check_time(),
            _ => self.look(),
        }
    }

    /// As `check`, with a look at the client now: before costly work for it.
    pub fn look(&mut self) -> Result<(), Interruption> {
        self.check_time()?;
        if is_gone(self.stream) {
            return Err(Interruption::ClientGone);
        }
        self.seen = Some(Instant::now());
        Ok(())
    }

    fn check_time(&self) -> Result<(), Interruption> {
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(ApiError::new(504, "request_timeout", "request timed out").into());
        }
        Ok(())
    }
}

/// Whether the client closed its side. Its one request is read, so anything
/// else it sends is thrown away.
fn is_gone(mut stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let gone = match stream.read(&mut [0; 4096]) {
        Ok(count) => count == 0,
        Err(error) => !matches!(
            error.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
        ),
    };
    stream.set_nonblocking(false).is_err() || gone
}
