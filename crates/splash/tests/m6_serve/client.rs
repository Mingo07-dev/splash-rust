//! `splash serve` as LLMBar starts it, and what its clients ask of it.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::process::{Child, Command, ExitStatus};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

/// A dummy that no log may show.
const KEY: &str = "the-key-of-this-test";
/// Where the process writes, as LLMBar has it.
const LOG: &str = concat!(env!("CARGO_TARGET_TMPDIR"), "/m6-serve.log");
/// The longest an answer may take, with its reasoning.
const PATIENCE: Duration = Duration::from_secs(600);

/// A running server. It is killed if the test fails.
pub struct Served {
    process: Child,
    address: SocketAddr,
}

impl Drop for Served {
    fn drop(&mut self) {
        // Both fail only if it is gone already.
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

impl Served {
    /// Starts it with LLMBar's command line for M6, on a port that is free.
    pub fn start(model: &str, draft: &str) -> Self {
        let free = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a free port");
        let address = free.local_addr().expect("its address");
        drop(free);
        let log = File::create(LOG).expect("a log");
        let process = Command::new(env!("CARGO_BIN_EXE_splash"))
            .args(["serve", "--model", "local/m6", "--model-dir", model])
            .args(["--draft-model", draft, "--language-only", "--offline"])
            .args(["--max-context", "262144", "--max-cache-disk", "0"])
            .args(["--verify-rows", "all", "--kv-format", "bf16"])
            .args(["--host", "127.0.0.1"])
            .args(["--port", &address.port().to_string()])
            .args(["--api-key", KEY, "--served-model-name", "m6"])
            .stdout(log.try_clone().expect("the log"))
            .stderr(log)
            .spawn()
            .expect("the binary runs");
        Self { process, address }
    }

    /// What it logged so far, without the time of each line.
    pub fn lines(&self) -> Vec<String> {
        let text = fs::read_to_string(LOG).expect("the log");
        assert!(!text.contains(KEY), "the key is in the log");
        let untimed = |line: &str| match line.split_once(' ') {
            Some((_, message)) => message.to_owned(),
            None => line.to_owned(),
        };
        text.lines().map(untimed).collect()
    }

    /// How many of these lines begin with `start`.
    pub fn count(&self, start: &str) -> usize {
        let lines = self.lines().into_iter();
        lines.filter(|line| line.starts_with(start)).count()
    }

    /// The status of `path` and its answer, asked without the key.
    pub fn get(&self, path: &str) -> Answer {
        read_answer(self.send(&format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n")))
    }

    pub fn models(&self) -> Answer {
        read_answer(self.send(&format!(
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\n\r\n"
        )))
    }

    /// The answer to `body`, which must be one.
    pub fn post(&self, path: &str, body: &Value) -> Answer {
        let answer = read_answer(self.begin(path, body));
        assert_eq!(answer.status, 200, "{}", answer.body);
        answer
    }

    /// Sends `body`, whose answer is still to be read.
    pub fn begin(&self, path: &str, body: &Value) -> TcpStream {
        let body = body.to_string();
        self.send(&format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ))
    }

    fn send(&self, request: &str) -> TcpStream {
        let mut stream = TcpStream::connect(self.address).expect("it listens");
        stream.set_read_timeout(Some(PATIENCE)).expect("a limit");
        stream.write_all(request.as_bytes()).expect("sent");
        stream
    }

    /// Asks the process to end, as LLMBar does.
    pub fn terminate(&mut self) -> ExitStatus {
        let process = self.process.id() as libc::pid_t;
        // SAFETY: the process is a child nobody has waited for yet, so the
        // number is still its own.
        assert_eq!(unsafe { libc::kill(process, libc::SIGTERM) }, 0);
        let status = await_some("its end", || self.process.try_wait().expect("a child"));
        let connected = TcpStream::connect(self.address);
        assert!(connected.is_err(), "the port is still taken");
        status
    }
}

pub struct Answer {
    pub status: u16,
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
        let payloads = events
            .split_terminator("\n\n")
            .filter_map(|event| event.strip_prefix("data: "));
        payloads
            .map(|payload| serde_json::from_str(payload).expect("a JSON payload"))
            .collect()
    }
}

/// All the server sends until it closes.
pub fn read_answer(mut stream: TcpStream) -> Answer {
    let mut text = String::new();
    stream.read_to_string(&mut text).expect("an answer");
    let (head, body) = text.split_once("\r\n\r\n").expect("a head and a body");
    let status = head.split(' ').nth(1).expect("a status");
    Answer {
        status: status.parse().expect("a number"),
        body: body.to_owned(),
    }
}

/// Reads until `text` has come.
pub fn read_until(stream: &mut TcpStream, text: &str) {
    let mut read = Vec::new();
    while !String::from_utf8_lossy(&read).contains(text) {
        let mut some = [0; 1024];
        let count = stream.read(&mut some).expect("more of the answer");
        assert!(count > 0, "the answer ended without {text:?}");
        read.extend_from_slice(&some[..count]);
    }
}

pub fn await_that(what: &str, happened: impl Fn() -> bool) {
    await_some(what, || happened().then_some(()));
}

fn await_some<T>(what: &str, mut look: impl FnMut() -> Option<T>) -> T {
    let start = Instant::now();
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(start.elapsed() < PATIENCE, "waited too long for {what}");
        thread::sleep(Duration::from_millis(20));
    }
}
