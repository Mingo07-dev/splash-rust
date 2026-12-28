//! Listens, and gives each connection a thread and one answer.

mod client;
mod generation;
mod pictures;
mod request;
mod routes;

use std::io;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use crate::access::Access;
use crate::chat::Chat;
use crate::engine::Engine;
use crate::error::ApiError;
use crate::http::{self, IDLE_TIMEOUT, RequestReader, Response, Timed};
use crate::log::{self, Log};
use crate::memory::{self, Memory};

const MOST_CONNECTIONS: usize = 64;
/// Threads that tell further clients the server is busy; past them a
/// connection is closed without a word.
const MOST_REFUSALS: usize = 16;
/// How long what a client still sends is read after its answer.
const DRAIN_TIME: Duration = Duration::from_secs(1);

/// Where to listen and whom to answer.
#[derive(Clone)]
pub struct Config {
    pub host: String,
    /// 0 takes a free one.
    pub port: u16,
    pub api_key: Option<String>,
    /// The name the model is asked for by.
    pub served_name: String,
    /// Names, besides the bind address and loopback, a Host header may give.
    pub allowed_hosts: Vec<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    #[error("API key must contain only visible ASCII characters")]
    ApiKey,
    #[error("the served model name must not be empty")]
    ServedName,
    #[error("cannot listen on {address}: {source}")]
    Bind { address: String, source: io::Error },
}

struct State {
    access: Access,
    served_name: String,
    chat: Chat,
    engine: Arc<dyn Engine>,
    log: Log,
    memory: Memory,
    /// The requests that read a picture.
    reading: pictures::Line,
    /// The generations the engine took, each known in the log by its number.
    requests: AtomicU64,
}

pub struct Server {
    listener: TcpListener,
    address: SocketAddr,
    state: Arc<State>,
}

impl Server {
    /// Takes the port; the engine need not be ready.
    pub fn bind(
        config: Config,
        chat: Chat,
        engine: Arc<dyn Engine>,
        log: Log,
    ) -> Result<Self, ServerError> {
        let visible = |key: &String| !key.is_empty() && key.bytes().all(|b| b.is_ascii_graphic());
        if !config.api_key.as_ref().is_none_or(visible) {
            return Err(ServerError::ApiKey);
        }
        if config.served_name.is_empty() {
            return Err(ServerError::ServedName);
        }
        let failed = |source| ServerError::Bind {
            address: format!("{}:{}", config.host, config.port),
            source,
        };
        let listener = TcpListener::bind((config.host.as_str(), config.port)).map_err(failed)?;
        let address = listener.local_addr().map_err(failed)?;
        let state = State {
            access: Access::new(&config.host, &config.allowed_hosts, config.api_key),
            served_name: config.served_name,
            chat,
            engine,
            log,
            memory: Memory::new(memory::MOST_BYTES),
            reading: pictures::Line::default(),
            requests: AtomicU64::new(0),
        };
        Ok(Self {
            listener,
            address,
            state: Arc::new(state),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.address
    }

    /// Answers connections for as long as the process runs.
    pub fn serve(self) -> ! {
        let serving = Slots::new(MOST_CONNECTIONS);
        let refusing = Slots::new(MOST_REFUSALS);
        loop {
            let Ok((stream, _)) = self.listener.accept() else {
                // Out of descriptors, or a client gone before its turn.
                thread::sleep(Duration::from_millis(50));
                continue;
            };
            if let Some(slot) = serving.take() {
                let state = self.state.clone();
                spawn(slot, move || handle(&state, &stream));
            } else if let Some(slot) = refusing.take() {
                spawn(slot, move || refuse(&stream));
            }
        }
    }
}

/// A count of threads that may run at once.
struct Slots {
    used: Arc<AtomicUsize>,
    most: usize,
}

/// One of them, given back when dropped.
struct Slot(Arc<AtomicUsize>);

impl Slots {
    fn new(most: usize) -> Self {
        Self {
            used: Arc::default(),
            most,
        }
    }

    /// Only the accepting thread takes, so the count cannot pass the limit.
    fn take(&self) -> Option<Slot> {
        (self.used.load(Ordering::Acquire) < self.most).then(|| {
            self.used.fetch_add(1, Ordering::AcqRel);
            Slot(self.used.clone())
        })
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn spawn(slot: Slot, work: impl FnOnce() + Send + 'static) {
    // Where no thread can start, dropping the work closes the connection.
    let _ = thread::Builder::new().spawn(move || {
        work();
        drop(slot);
    });
}

fn handle(state: &State, stream: &TcpStream) {
    let Ok(local) = stream.local_addr() else {
        return;
    };
    if stream.set_write_timeout(Some(IDLE_TIMEOUT)).is_err() {
        return;
    }
    // A token is a small packet that must not wait for the next one; where this
    // cannot be set, it does.
    let _ = stream.set_nodelay(true);
    let mut reader = RequestReader::new(Timed::new(stream, IDLE_TIMEOUT, IDLE_TIMEOUT));
    let (response, head_only) = match reader.head() {
        Ok(head) => {
            let answered = routes::answer(state, &head, local.ip(), &mut reader, stream);
            let response = answered.unwrap_or_else(|error| {
                let line = log::refused(error.code, &head.method, &head.path);
                state.log.line(&line);
                Some(error.into())
            });
            (response, head.method == "HEAD")
        }
        Err(error) => (Some(error.into()), false),
    };
    match response {
        Some(response) => finish(stream, &response, head_only),
        None => close(stream),
    }
}

fn refuse(stream: &TcpStream) {
    if stream.set_write_timeout(Some(DRAIN_TIME)).is_err() {
        return;
    }
    let busy = ApiError::new(503, "frontend_overloaded", "too many connections");
    finish(stream, &busy.into(), false);
}

fn finish(mut stream: &TcpStream, response: &Response, head_only: bool) {
    if http::write_response(&mut stream, response, head_only).is_ok() {
        close(stream);
    }
}

/// Closes an answered connection. What the client still sends is read first:
/// closing with it unread would reset the connection and could lose the answer.
fn close(stream: &TcpStream) {
    if stream.shutdown(Shutdown::Write).is_ok() {
        // Ends at the client's close or at the deadline, either way done.
        let _ = io::copy(
            &mut Timed::new(stream, DRAIN_TIME, DRAIN_TIME),
            &mut io::sink(),
        );
    }
}
