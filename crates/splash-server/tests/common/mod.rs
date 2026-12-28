//! A server on a loopback port over a fake engine, and a client for it.

#![allow(dead_code, reason = "each test file uses a part of this")]

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;
use splash_server::{Chat, Config, Engine, Event, Job, Log, Server, SubmitError};

/// How long anything here may take before the test is lost.
const PATIENCE: Duration = Duration::from_secs(10);

/// What the engine does next with a job.
#[derive(Clone, Debug)]
pub enum Step {
    Send(Event),
    Wait(Duration),
    /// Until the server gives the job up.
    UntilCancelled,
}

/// Plays its script for every job, and keeps the jobs. It begins unready, but
/// that stops no job.
pub struct FakeEngine {
    context: u32,
    pub ready: AtomicBool,
    pub jobs: Mutex<Vec<Job>>,
    script: Mutex<Vec<Step>>,
    refusal: Mutex<Option<SubmitError>>,
}

impl Default for FakeEngine {
    fn default() -> Self {
        Self::with_context(4096)
    }
}

impl FakeEngine {
    pub fn with_context(context: u32) -> Self {
        Self {
            context,
            ready: AtomicBool::default(),
            jobs: Mutex::default(),
            script: Mutex::default(),
            refusal: Mutex::default(),
        }
    }

    pub fn play(&self, script: Vec<Step>) {
        *self.script.lock().expect("unpoisoned") = script;
    }

    /// Takes no job from now on, or takes them again.
    pub fn refuse(&self, refusal: Option<SubmitError>) {
        *self.refusal.lock().expect("unpoisoned") = refusal;
    }

    /// The last job taken.
    pub fn job(&self) -> Job {
        let jobs = self.jobs.lock().expect("unpoisoned");
        jobs.last().expect("a job").clone()
    }

    pub fn job_count(&self) -> usize {
        self.jobs.lock().expect("unpoisoned").len()
    }

    /// Returns once the server has given up the last job.
    pub fn await_cancel(&self) {
        let job = self.job();
        await_that("the job is cancelled", || {
            job.cancel.load(Ordering::Relaxed)
        });
    }
}

impl Engine for FakeEngine {
    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
    }

    fn context_length(&self) -> u32 {
        self.context
    }

    fn submit(&self, job: Job) -> Result<Receiver<Event>, SubmitError> {
        if let Some(refusal) = *self.refusal.lock().expect("unpoisoned") {
            return Err(refusal);
        }
        let script = self.script.lock().expect("unpoisoned").clone();
        let cancel = Arc::clone(&job.cancel);
        self.jobs.lock().expect("unpoisoned").push(job);
        let (events, received) = mpsc::channel();
        thread::spawn(move || perform(script, &cancel, &events));
        Ok(received)
    }
}

/// Ends with the script, or where nobody listens any more.
fn perform(script: Vec<Step>, cancel: &AtomicBool, events: &Sender<Event>) {
    for step in script {
        match step {
            Step::Send(event) => {
                if events.send(event).is_err() {
                    return;
                }
            }
            Step::Wait(time) => thread::sleep(time),
            Step::UntilCancelled => {
                await_that("the job is cancelled", || cancel.load(Ordering::Relaxed));
            }
        }
    }
}

pub fn await_that(what: &str, happened: impl Fn() -> bool) {
    let start = Instant::now();
    while !happened() {
        assert!(start.elapsed() < PATIENCE, "waited too long: {what}");
        thread::sleep(Duration::from_millis(5));
    }
}

/// A log a test can read.
#[derive(Clone, Default)]
pub struct Lines(Arc<Mutex<Vec<u8>>>);

impl Lines {
    /// The lines so far, without the time each begins with.
    pub fn all(&self) -> Vec<String> {
        let bytes = self.0.lock().expect("unpoisoned").clone();
        let text = String::from_utf8(bytes).expect("text");
        let untimed = |line: &str| line.split_once(' ').expect("a time").1.to_owned();
        text.lines().map(untimed).collect()
    }
}

impl Write for Lines {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().expect("unpoisoned").write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub fn config() -> Config {
    Config {
        host: "127.0.0.1".to_owned(),
        port: 0,
        api_key: None,
        served_name: "m6".to_owned(),
        allowed_hosts: Vec::new(),
    }
}

/// Serves until the test process ends.
pub fn start(config: Config, chat: Chat, engine: Arc<FakeEngine>, log: Log) -> SocketAddr {
    let server = Server::bind(config, chat, engine, log).expect("a free loopback port");
    let address = server.local_addr();
    thread::spawn(move || server.serve());
    address
}

pub struct Answer {
    pub status: u16,
    pub head: String,
    pub body: String,
}

impl Answer {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).expect("a JSON body")
    }

    /// The payloads of a stream that came to its end, without the comments.
    pub fn events(&self) -> Vec<Value> {
        let events = self.body.strip_suffix("data: [DONE]\n\n");
        let events = events.unwrap_or_else(|| panic!("no end: {}", self.body));
        events
            .split_terminator("\n\n")
            .filter(|event| !event.starts_with(':'))
            .map(|event| {
                let payload = event.strip_prefix("data: ").expect("an event of data");
                serde_json::from_str(payload).expect("a JSON payload")
            })
            .collect()
    }
}

pub fn connect(address: SocketAddr) -> TcpStream {
    let stream = TcpStream::connect(address).expect("the server listens");
    stream
        .set_read_timeout(Some(PATIENCE))
        .expect("a time limit");
    stream
}

/// Everything the server sends until it closes.
pub fn read_answer(stream: &mut TcpStream) -> Answer {
    let mut text = String::new();
    stream.read_to_string(&mut text).expect("an answer");
    let (head, body) = text.split_once("\r\n\r\n").expect("a head and a body");
    let status = head.split(' ').nth(1).expect("a status");
    Answer {
        status: status.parse().expect("a number"),
        head: head.to_owned(),
        body: body.to_owned(),
    }
}

/// Reads only until `text` has come.
pub fn read_until(stream: &mut TcpStream, text: &str) {
    let mut read = Vec::new();
    while !String::from_utf8_lossy(&read).contains(text) {
        let mut some = [0; 1024];
        let count = stream.read(&mut some).expect("more of the answer");
        assert!(count > 0, "the answer ended without {text:?}");
        read.extend_from_slice(&some[..count]);
    }
}

/// Sends `request` as written.
pub fn send(address: SocketAddr, request: &str) -> Answer {
    let mut stream = connect(address);
    stream.write_all(request.as_bytes()).expect("sent");
    read_answer(&mut stream)
}

pub fn get(address: SocketAddr, path: &str) -> Answer {
    send(
        address,
        &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n"),
    )
}

pub fn post(address: SocketAddr, path: &str, body: &Value) -> Answer {
    read_answer(&mut begin(address, path, body))
}

/// Sends a request whose answer is still to be read.
pub fn begin(address: SocketAddr, path: &str, body: &Value) -> TcpStream {
    let body = body.to_string();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut stream = connect(address);
    stream.write_all(request.as_bytes()).expect("sent");
    stream
}
