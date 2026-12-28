//! HTTP/1.1 as far as the server needs it: one request a connection, a body of
//! a stated length, JSON both ways.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/server.py (Apache-2.0; see NOTICE). Changes: an own parser in place
//! of Python's, UTF-8 bodies only, no chunked or compressed bodies, 32 MiB at
//! most where they hold no pictures, the parsed values counted.

mod events;

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::error::ApiError;
use crate::memory::{Memory, Reserved};
pub(crate) use events::EventStream;

const MOST_HEAD_BYTES: usize = 64 * 1024;
/// The longest body without pictures: several times what the longest context
/// takes with every character escaped.
pub(crate) const MOST_TEXT_BYTES: usize = 32 * 1024 * 1024;
/// The longest body with pictures, whose text is no longer for that.
pub(crate) const MOST_PICTURE_BYTES: usize = 128 * 1024 * 1024;
const MOST_JSON_DEPTH: usize = 128;
/// What a parsed value counts for beside its text. An array or object that
/// grew holds room for up to twice its values.
const VALUE_BYTES: usize = 2 * size_of::<Value>();
/// How long a client may make no progress; also how long it has for the head.
pub(crate) const IDLE_TIMEOUT: Duration = Duration::from_secs(30);
/// A body gets `IDLE_TIMEOUT` and the time it takes at this rate.
const UPLOAD_BYTES_PER_SECOND: usize = 512 * 1024;
const HEAD_END: &[u8] = b"\r\n\r\n";

/// A request without its body.
#[derive(Debug)]
pub(crate) struct Head {
    pub method: String,
    /// Percent-decoded and without the query.
    pub path: String,
    /// Names in lower case.
    headers: Vec<(String, String)>,
}

impl Head {
    /// Every value of the header `name`, given in lower case.
    pub fn header_values<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.headers
            .iter()
            .filter(move |(header, _)| header == name)
            .map(|(_, value)| value.as_str())
    }

    /// The value of a header sent exactly once.
    fn only_value<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        let mut values = self.header_values(name);
        values.next().filter(|_| values.next().is_none())
    }
}

/// A body announced and let in, with the memory it takes as sent and parsed.
pub(crate) struct Admitted {
    length: usize,
    held: Reserved,
}

/// The JSON object a request sent.
#[derive(Debug)]
pub(crate) struct Body {
    pub fields: Map<String, Value>,
    /// In bytes, as sent.
    length: usize,
    _held: [Reserved; 2],
}

impl Body {
    /// Refuses a body that is too long even without the URLs of its pictures:
    /// all the rest is rendered and read as tokens.
    pub fn check_text(&self, urls: &[&str]) -> Result<(), ApiError> {
        let pictures: usize = urls.iter().map(|url| url.len()).sum();
        if self.length.saturating_sub(pictures) <= MOST_TEXT_BYTES {
            return Ok(());
        }
        Err(too_large(format!(
            "{MOST_TEXT_BYTES} bytes without its pictures"
        )))
    }
}

/// A source of request bytes whose time limit can be moved.
pub(crate) trait Source: Read {
    /// Gives what is read from now on `total` to arrive.
    fn allow(&mut self, _total: Duration) {}
}

impl<T: AsRef<[u8]>> Source for io::Cursor<T> {}

/// A socket read under two limits: without progress, and in all.
pub(crate) struct Timed<'a> {
    stream: &'a TcpStream,
    idle: Duration,
    deadline: Instant,
}

impl<'a> Timed<'a> {
    pub fn new(stream: &'a TcpStream, idle: Duration, total: Duration) -> Self {
        Self {
            stream,
            idle,
            deadline: Instant::now() + total,
        }
    }
}

impl Read for Timed<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left.min(self.idle)))?;
        self.stream.read(buffer)
    }
}

impl Source for Timed<'_> {
    fn allow(&mut self, total: Duration) {
        self.deadline = Instant::now() + total;
    }
}

/// Reads one request: the head first, so that it can be refused before its body
/// is read.
pub(crate) struct RequestReader<S> {
    source: S,
    /// What has arrived past the head.
    buffered: Vec<u8>,
}

impl<S: Source> RequestReader<S> {
    pub fn new(source: S) -> Self {
        Self {
            source,
            buffered: Vec::new(),
        }
    }

    pub fn head(&mut self) -> Result<Head, ApiError> {
        let mut searched = 0;
        let end = loop {
            let found = self.buffered[searched..]
                .windows(HEAD_END.len())
                .position(|window| window == HEAD_END);
            if let Some(at) = found {
                break searched + at;
            }
            if self.buffered.len() > MOST_HEAD_BYTES {
                return Err(head_too_long());
            }
            searched = self.buffered.len().saturating_sub(HEAD_END.len() - 1);
            self.fill(8192)?;
        };
        if end + HEAD_END.len() > MOST_HEAD_BYTES {
            return Err(head_too_long());
        }
        let head = parse_head(&self.buffered[..end])?;
        self.buffered.drain(..end + HEAD_END.len());
        Ok(head)
    }

    /// Reads and parses the body let in, which must be a JSON object.
    pub fn json_body(&mut self, admitted: Admitted, memory: &Memory) -> Result<Body, ApiError> {
        let Admitted { length, held } = admitted;
        let upload = Duration::from_secs((length / UPLOAD_BYTES_PER_SECOND) as u64);
        self.source.allow(IDLE_TIMEOUT + upload);
        // To the byte: a buffer that grows by itself takes up to twice that.
        let missing = length.saturating_sub(self.buffered.len());
        self.buffered.reserve_exact(missing);
        while self.buffered.len() < length {
            self.fill(65_536.min(length - self.buffered.len()))?;
        }
        // Not kept past the parsing: the answer may be long in coming.
        let text = std::mem::take(&mut self.buffered);
        let (fields, values) = parse_object(&text[..length], memory)?;
        Ok(Body {
            fields,
            length,
            _held: [held, values],
        })
    }

    /// Appends at most `most` bytes; the end of the stream is an error.
    fn fill(&mut self, most: usize) -> Result<(), ApiError> {
        let start = self.buffered.len();
        self.buffered.resize(start + most, 0);
        let read = self.source.read(&mut self.buffered[start..]);
        self.buffered
            .truncate(start + read.as_ref().map_or(0, |&count| count));
        match read {
            Ok(0) => Err(ApiError::invalid("request ended early")),
            Ok(_) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(()),
            Err(error) if is_timeout(&error) => {
                Err(ApiError::new(408, "request_timeout", "HTTP I/O timed out"))
            }
            Err(_) => Err(ApiError::invalid("request could not be read")),
        }
    }
}

fn is_timeout(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    )
}

fn head_too_long() -> ApiError {
    ApiError::new(431, "invalid_request_error", "request head is too long")
}

/// `bytes` is the head without its final empty line.
fn parse_head(bytes: &[u8]) -> Result<Head, ApiError> {
    let malformed = || ApiError::invalid("malformed request head");
    let text = std::str::from_utf8(bytes).map_err(|_| malformed())?;
    // A CR or LF left in a line was not part of a line end.
    let stray = |line: &str| line.contains(|c: char| c.is_control() && c != '\t');
    if text.split("\r\n").any(stray) {
        return Err(malformed());
    }
    let mut lines = text.split("\r\n");
    let (method, path) = parse_request_line(lines.next().unwrap_or_default())?;
    let headers = lines
        .map(|line| {
            let (name, value) = line.split_once(':')?;
            is_token(name).then(|| {
                let value = value.trim_matches([' ', '\t']);
                (name.to_ascii_lowercase(), value.to_owned())
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(malformed)?;
    let head = Head {
        method,
        path,
        headers,
    };
    check_framing(&head)?;
    Ok(head)
}

/// The method and the path of `METHOD /target HTTP/1.x`.
fn parse_request_line(line: &str) -> Result<(String, String), ApiError> {
    let parts: Vec<&str> = line.split(' ').collect();
    let &[method, target, version] = parts.as_slice() else {
        return Err(ApiError::invalid("malformed request line"));
    };
    if !is_token(method) || !target.starts_with('/') {
        return Err(ApiError::invalid("malformed request line"));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(ApiError::new(
            505,
            "http_version_not_supported",
            "HTTP version not supported",
        ));
    }
    let path = target.split(['?', '#']).next().unwrap_or(target);
    Ok((method.to_owned(), percent_decode(path)))
}

/// An HTTP token, as methods and header names are.
fn is_token(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

/// `%XX` as the byte it names; anything else stays as written.
fn percent_decode(path: &str) -> String {
    let bytes = path.as_bytes();
    let hex = |at: usize| bytes.get(at).and_then(|&b| char::from(b).to_digit(16));
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        match (bytes[at], hex(at + 1), hex(at + 2)) {
            (b'%', Some(high), Some(low)) => {
                decoded.push((high * 16 + low) as u8);
                at += 3;
            }
            (byte, ..) => {
                decoded.push(byte);
                at += 1;
            }
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Refuses what would let two readers disagree on where the request ends.
fn check_framing(head: &Head) -> Result<(), ApiError> {
    if head.header_values("transfer-encoding").next().is_some() {
        return Err(ApiError::invalid("transfer encoding is not supported"));
    }
    let mut lengths = head.header_values("content-length");
    let Some(length) = lengths.next() else {
        return Ok(());
    };
    if lengths.next().is_some() {
        return Err(ApiError::invalid(
            "exactly one Content-Length header is required",
        ));
    }
    if length.is_empty() || !length.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ApiError::invalid("invalid Content-Length header"));
    }
    Ok(())
}

/// Lets in the JSON body `head` announces, of at most `most` bytes, before any
/// of it is read.
pub(crate) fn admit_body(head: &Head, most: usize, memory: &Memory) -> Result<Admitted, ApiError> {
    let length = body_length(head)?;
    if length > most {
        return Err(too_large(format!("{most} bytes")));
    }
    let held = memory.reserve(2 * length, "request body")?;
    Ok(Admitted { length, held })
}

fn too_large(most: String) -> ApiError {
    let message = format!("request body is larger than {most}");
    ApiError::new(413, "request_too_large", message)
}

/// The length of the JSON body `head` announces.
fn body_length(head: &Head) -> Result<usize, ApiError> {
    let unsupported = |message| ApiError::new(415, "unsupported_media_type", message);
    let mut encodings = head.header_values("content-encoding");
    let identity = encodings
        .next()
        .is_none_or(|encoding| encoding.eq_ignore_ascii_case("identity"));
    if !identity || encodings.next().is_some() {
        return Err(unsupported("content encoding is not supported"));
    }
    if !head.only_value("content-type").is_some_and(is_json_type) {
        return Err(unsupported("Content-Type must be application/json"));
    }
    let length = head
        .only_value("content-length")
        .ok_or_else(|| ApiError::invalid("exactly one Content-Length header is required"))?;
    // Digits only (check_framing): a number too long to parse is too large.
    let length = length.parse::<usize>().unwrap_or(usize::MAX);
    if length == 0 {
        return Err(ApiError::invalid("request body must not be empty"));
    }
    Ok(length)
}

fn is_json_type(content_type: &str) -> bool {
    let kind = content_type.split(';').next().unwrap_or_default();
    let kind = kind.trim().to_ascii_lowercase();
    kind == "application/json" || (kind.starts_with("application/") && kind.ends_with("+json"))
}

/// The object `bytes` write, and the memory its values take beside their text.
fn parse_object(bytes: &[u8], memory: &Memory) -> Result<(Map<String, Value>, Reserved), ApiError> {
    let invalid = || ApiError::invalid("invalid JSON request body");
    let values = count_values(bytes, MOST_JSON_DEPTH).ok_or_else(invalid)?;
    let held = memory.reserve(values * VALUE_BYTES, "request body")?;
    let mut parser = serde_json::Deserializer::from_slice(bytes);
    // The depth is bounded above; the parser's own bound is one level short.
    parser.disable_recursion_limit();
    let value = Value::deserialize(&mut parser).map_err(|_| invalid())?;
    parser.end().map_err(|_| invalid())?;
    match value {
        Value::Object(fields) => Ok((fields, held)),
        _ => Err(ApiError::invalid("request body must be an object")),
    }
}

/// The most values and keys `json` can hold; `None` if its arrays and objects
/// nest deeper than `most_depth`. Read without recursion.
fn count_values(json: &[u8], most_depth: usize) -> Option<usize> {
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    let mut count = 1;
    for &byte in json {
        if in_string {
            in_string = escaped || byte != b'"';
            escaped = !escaped && byte == b'\\';
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'[' | b'{' => {
                depth += 1;
                count += 1;
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            b',' | b':' => count += 1,
            _ => {}
        }
        if depth > most_depth {
            return None;
        }
    }
    Some(count)
}

/// A complete answer: a status and a JSON body.
#[derive(Debug)]
pub(crate) struct Response {
    pub status: u16,
    pub body: Value,
    /// The method a 405 names as the one that serves the path.
    pub allow: Option<&'static str>,
}

impl Response {
    pub fn new(status: u16, body: Value) -> Self {
        Self {
            status,
            body,
            allow: None,
        }
    }

    pub fn ok(body: Value) -> Self {
        Self::new(200, body)
    }
}

impl From<ApiError> for Response {
    fn from(error: ApiError) -> Self {
        Self::new(error.status, error.body())
    }
}

/// The status line and `headers`; every answer closes its connection.
fn write_head(out: &mut Vec<u8>, status: u16, headers: &[(&str, &str)]) {
    let mut head = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    out.extend_from_slice(head.as_bytes());
}

/// Writes `response` at once; `head_only` answers a HEAD.
pub(crate) fn write_response(
    writer: &mut impl Write,
    response: &Response,
    head_only: bool,
) -> io::Result<()> {
    let body = response.body.to_string();
    let length = body.len().to_string();
    let mut headers = vec![
        ("Content-Type", "application/json"),
        ("Content-Length", length.as_str()),
    ];
    match response.status {
        401 => headers.push(("WWW-Authenticate", "Bearer")),
        503 => headers.push(("Retry-After", "1")),
        _ => {}
    }
    headers.extend(response.allow.map(|method| ("Allow", method)));
    let mut out = Vec::new();
    write_head(&mut out, response.status, &headers);
    if !head_only {
        out.extend_from_slice(body.as_bytes());
    }
    writer.write_all(&out)?;
    writer.flush()
}

/// Lets a client that announced `Expect: 100-continue` send its body.
pub(crate) fn invite_body(head: &Head, writer: &mut impl Write) -> io::Result<()> {
    let expected = head
        .header_values("expect")
        .any(|value| value.eq_ignore_ascii_case("100-continue"));
    if expected {
        writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    Ok(())
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        505 => "HTTP Version Not Supported",
        _ => "Internal Server Error",
    }
}

#[cfg(test)]
mod tests;
