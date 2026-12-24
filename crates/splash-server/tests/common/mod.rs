//! A server on a loopback port over a fake engine, and a client for it.

#![allow(dead_code, reason = "each test file uses a part of this")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;
use splash_server::{Chat, Config, Engine, Event, FinishReason, Job, Server, SubmitError};

/// Answers every job at once with no tokens, and keeps it.
#[derive(Default)]
pub struct FakeEngine {
    pub ready: AtomicBool,
    pub jobs: Mutex<Vec<Job>>,
}

impl Engine for FakeEngine {
    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
    }

    fn context_length(&self) -> u32 {
        4096
    }

    fn submit(&self, job: Job) -> Result<Receiver<Event>, SubmitError> {
        let (events, received) = mpsc::channel();
        for event in [
            Event::Started { cached_tokens: 0 },
            Event::Finished(FinishReason::Stop),
        ] {
            events.send(event).map_err(|_| SubmitError::Unavailable)?;
        }
        self.jobs.lock().expect("unpoisoned").push(job);
        Ok(received)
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
pub fn start(config: Config, chat: Chat, engine: Arc<FakeEngine>) -> SocketAddr {
    let server = Server::bind(config, chat, engine).expect("a free loopback port");
    let address = server.local_addr();
    std::thread::spawn(move || server.serve());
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
}

pub fn connect(address: SocketAddr) -> TcpStream {
    let stream = TcpStream::connect(address).expect("the server listens");
    let limit = Some(Duration::from_secs(10));
    stream.set_read_timeout(limit).expect("a time limit");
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
    let body = body.to_string();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    send(address, &request)
}
