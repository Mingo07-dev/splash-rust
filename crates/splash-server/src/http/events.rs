//! An answer sent as server-sent events.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/server.py (Apache-2.0; see NOTICE). Changes: what is sent together
//! is one write.

use std::io::{self, Write};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::write_head;

/// The head goes out with the first event, so until then the request can still
/// be answered with a status of its own.
#[derive(Debug)]
pub(crate) struct EventStream<W> {
    writer: W,
    open: bool,
    last_write: Instant,
}

impl<W: Write> EventStream<W> {
    pub fn new(writer: W) -> Self {
        Self {
            writer,
            open: false,
            last_write: Instant::now(),
        }
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    /// How long the client has heard nothing.
    pub fn silence(&self) -> Duration {
        self.last_write.elapsed()
    }

    /// Opens the stream if need be and sends each of `payloads` as an event.
    pub fn send(&mut self, payloads: impl IntoIterator<Item = Value>) -> io::Result<()> {
        self.write(events(payloads))
    }

    /// Sends `payloads` and what tells the client that no more will come.
    pub fn finish(&mut self, payloads: impl IntoIterator<Item = Value>) -> io::Result<()> {
        self.write(events(payloads) + "data: [DONE]\n\n")
    }

    /// Sends what only keeps the connection from looking dead.
    pub fn comment(&mut self) -> io::Result<()> {
        self.write(": splash-keepalive\n\n".to_owned())
    }

    fn write(&mut self, text: String) -> io::Result<()> {
        let mut out = Vec::new();
        if !self.open {
            let headers = [
                ("Content-Type", "text/event-stream"),
                ("Cache-Control", "no-cache"),
            ];
            write_head(&mut out, 200, &headers);
            // Even a write that fails may have sent a part.
            self.open = true;
        }
        out.extend_from_slice(text.as_bytes());
        if out.is_empty() {
            return Ok(());
        }
        self.writer.write_all(&out)?;
        self.writer.flush()?;
        self.last_write = Instant::now();
        Ok(())
    }
}

fn events(payloads: impl IntoIterator<Item = Value>) -> String {
    payloads
        .into_iter()
        .map(|payload| format!("data: {payload}\n\n"))
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_head_goes_before_the_first_thing_sent() {
        let mut sent = Vec::new();
        let mut stream = EventStream::new(&mut sent);
        assert!(!stream.is_open());
        stream.comment().expect("written");
        assert!(stream.is_open());
        stream
            .send([json!({"a": 1}), json!("two\nlines")])
            .expect("written");
        stream.send([]).expect("nothing to write");
        stream.finish([json!(3)]).expect("written");
        assert_eq!(
            String::from_utf8(sent).expect("text"),
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
             Cache-Control: no-cache\r\nConnection: close\r\n\r\n\
             : splash-keepalive\n\ndata: {\"a\":1}\n\ndata: \"two\\nlines\"\n\n\
             data: 3\n\ndata: [DONE]\n\n"
        );
    }

    #[test]
    fn a_stream_can_open_with_nothing_in_it() {
        let mut sent = Vec::new();
        EventStream::new(&mut sent).send([]).expect("written");
        assert!(sent.ends_with(b"\r\n\r\n"));
    }
}
