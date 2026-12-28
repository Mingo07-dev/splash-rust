//! Cases in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! dev/tests/server/test_http_boundaries.py and test_request_contract.py
//! (Apache-2.0; see NOTICE).

use std::io::{Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use super::*;

fn head_of(text: &str) -> Result<Head, ApiError> {
    RequestReader::new(Cursor::new(text.as_bytes().to_vec())).head()
}

/// The body of a POST with these header lines and `body` after the head.
fn body_of(headers: &str, body: &[u8]) -> Result<Body, ApiError> {
    read_body(headers, body, &Memory::new(1 << 30))
}

fn read_body(headers: &str, body: &[u8], memory: &Memory) -> Result<Body, ApiError> {
    let mut bytes = format!("POST /tokenize HTTP/1.1\r\n{headers}\r\n").into_bytes();
    bytes.extend_from_slice(body);
    let mut reader = RequestReader::new(Cursor::new(bytes));
    let head = reader.head()?;
    reader.json_body(admit_body(&head, MOST_TEXT_BYTES, memory)?, memory)
}

fn json_post(body: &[u8]) -> Result<Body, ApiError> {
    body_of(&json_headers(body.len()), body)
}

fn json_headers(length: usize) -> String {
    format!("Content-Type: application/json\r\nContent-Length: {length}\r\n")
}

fn status<T: std::fmt::Debug>(result: Result<T, ApiError>) -> u16 {
    result.expect_err("must be refused").status
}

#[test]
fn the_head_gives_the_method_the_decoded_path_and_the_headers() {
    let head = head_of(
        "GET /v1/models/local%2Fm%6F?beta=true HTTP/1.1\r\nHOST:  h \r\nX-A: 1\r\nx-a: 2\r\n\r\n",
    )
    .unwrap();
    assert_eq!(head.method, "GET");
    assert_eq!(head.path, "/v1/models/local/mo");
    assert_eq!(head.header_values("host").collect::<Vec<_>>(), ["h"]);
    assert_eq!(head.header_values("x-a").collect::<Vec<_>>(), ["1", "2"]);
}

#[test]
fn malformed_heads_are_refused() {
    for text in [
        "GET /health\r\n\r\n",
        "GET  /health HTTP/1.1\r\n\r\n",
        "GET /health HTTP/1.1 x\r\n\r\n",
        "GET health HTTP/1.1\r\n\r\n",
        "GET /health HTTP/1.1\r\nHost\r\n\r\n",
        "GET /health HTTP/1.1\r\nHost : h\r\n\r\n",
        "GET /health HTTP/1.1\r\n: h\r\n\r\n",
        "GET /health HTTP/1.1\r\nA: 1\r\n folded\r\n\r\n",
        "GET /health HTTP/1.1\r\nA: 1\nB: 2\r\n\r\n",
        "GET /health HTTP/1.1\r\nA: 1\rB\r\n\r\n",
        "GET /health HTTP/1.1\r\nA: \0\r\n\r\n",
        "GET /health HTTP/1.1\r\nHost: h\r\n",
        "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: +2\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 2, 2\r\n\r\n",
    ] {
        assert_eq!(status(head_of(text)), 400, "{text:?}");
    }
    assert_eq!(status(head_of("GET / HTTP/2.0\r\n\r\n")), 505);
}

#[test]
fn a_head_past_64_kib_is_refused() {
    let fits = format!("GET / HTTP/1.1\r\nA: {}\r\n\r\n", "a".repeat(65_000));
    assert!(head_of(&fits).is_ok());
    let long = format!("GET / HTTP/1.1\r\nA: {}\r\n\r\n", "a".repeat(66_000));
    assert_eq!(status(head_of(&long)), 431);
}

#[test]
fn a_json_object_body_is_read() {
    assert_eq!(json_post(br#"{"a":1}"#).unwrap().fields["a"], 1);
    let headers = "content-type: application/vnd.x+json; charset=utf-8\r\ncontent-length: 2\r\n";
    assert!(body_of(headers, b"{}").is_ok());
}

#[test]
fn only_json_of_a_stated_length_is_read() {
    let json = "Content-Type: application/json\r\n";
    let cases: [(String, u16); 8] = [
        ("Content-Length: 2\r\n".into(), 415),
        (
            "Content-Type: text/plain\r\nContent-Length: 2\r\n".into(),
            415,
        ),
        (format!("{json}{json}Content-Length: 2\r\n"), 415),
        (
            format!("{json}Content-Encoding: gzip\r\nContent-Length: 2\r\n"),
            415,
        ),
        (json.into(), 400),
        (format!("{json}Content-Length: 0\r\n"), 400),
        (format!("{json}Content-Length: 33554433\r\n"), 413),
        (format!("{json}Content-Length: 3\r\n"), 400),
    ];
    for (headers, want) in cases {
        assert_eq!(status(body_of(&headers, b"{}")), want, "{headers:?}");
    }
}

#[test]
fn a_body_that_is_not_a_json_object_is_refused() {
    for body in [&b"{"[..], b"{} {}", b"[1]", b"1", b"{\"a\":NaN}", b"\xff"] {
        assert_eq!(status(json_post(body)), 400, "{body:?}");
    }
}

#[test]
fn a_body_takes_twice_its_length_and_the_room_of_its_values() {
    let left = |memory: &Memory, bytes| {
        memory.reserve(bytes, "test").is_ok() && memory.reserve(bytes + 1, "test").is_err()
    };
    let body = br#"{"a":["b,[:",1]}"#;
    let headers = json_headers(body.len());
    // Two containers, a key, two values.
    let taken = 2 * body.len() + 5 * VALUE_BYTES;
    let memory = Memory::new(taken + 10);
    let read = read_body(&headers, body, &memory).unwrap();
    assert!(left(&memory, 10));
    let refused = read_body(&headers, body, &memory).unwrap_err();
    assert_eq!((refused.status, refused.code), (503, "frontend_overloaded"));
    assert_eq!(
        refused.message,
        "request body capacity is exhausted; retry shortly"
    );
    drop(read);
    assert!(left(&memory, taken + 10));
    // Its text fits, but not its values.
    let memory = Memory::new(taken - 1);
    assert_eq!(status(read_body(&headers, body, &memory)), 503);
    assert!(left(&memory, taken - 1));
}

#[test]
fn only_its_pictures_make_a_body_longer_than_a_text() {
    let body = |length| Body {
        fields: Map::new(),
        length,
        _held: [0, 0].map(|bytes| Memory::new(0).reserve(bytes, "").unwrap()),
    };
    let picture = "x".repeat(1000);
    assert!(body(MOST_TEXT_BYTES).check_text(&[]).is_ok());
    let longer = body(MOST_TEXT_BYTES + 2000);
    assert!(longer.check_text(&[&picture, &picture]).is_ok());
    let error = longer.check_text(&[&picture]).unwrap_err();
    assert_eq!((error.status, error.code), (413, "request_too_large"));
    assert_eq!(
        error.message,
        "request body is larger than 33554432 bytes without its pictures"
    );
}

#[test]
fn json_nests_up_to_128_levels() {
    let nested = |levels: usize| {
        let inner = levels - 1;
        format!("{{\"a\":{}{}}}", "[".repeat(inner), "]".repeat(inner))
    };
    assert!(json_post(nested(128).as_bytes()).is_ok());
    assert_eq!(status(json_post(nested(129).as_bytes())), 400);
    assert_eq!(status(json_post("[".repeat(100_000).as_bytes())), 400);
    // Brackets inside a string nest nothing.
    let text = format!("{{\"a\":\"\\\"{}\"}}", "[".repeat(200));
    assert!(json_post(text.as_bytes()).is_ok());
}

/// A connected pair: the client's end and the server's.
fn pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    (client, server)
}

#[test]
fn a_silent_client_times_out() {
    let (mut client, server) = pair();
    client.write_all(b"GET / HTTP/1.1\r\n").unwrap();
    let timed = Timed::new(&server, Duration::from_millis(50), Duration::from_secs(5));
    assert_eq!(status(RequestReader::new(timed).head()), 408);
}

#[test]
fn a_trickling_client_times_out_at_the_deadline() {
    let (mut client, server) = pair();
    let writer = std::thread::spawn(move || {
        while client.write_all(b"a").is_ok() {
            std::thread::sleep(Duration::from_millis(10));
        }
    });
    let started = Instant::now();
    let mut timed = Timed::new(&server, Duration::from_secs(5), Duration::from_millis(100));
    let mut sink = [0u8; 16];
    while timed.read(&mut sink).is_ok() {
        assert!(started.elapsed() < Duration::from_secs(2));
    }
    drop(server);
    writer.join().unwrap();
}

#[test]
fn a_response_states_its_length_and_closes() {
    let mut out = Vec::new();
    write_response(&mut out, &Response::ok(serde_json::json!({"a": 1})), false).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 7\r\n\
         Connection: close\r\n\r\n{\"a\":1}"
    );
}

#[test]
fn refusals_carry_their_hints() {
    let text = |error: ApiError, head_only| {
        let mut out = Vec::new();
        write_response(&mut out, &Response::from(error), head_only).unwrap();
        String::from_utf8(out).unwrap()
    };
    let busy = text(ApiError::new(503, "frontend_overloaded", "full"), false);
    assert!(busy.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
    assert!(busy.contains("\r\nRetry-After: 1\r\n"));
    let unauthorized = text(ApiError::new(401, "authentication_error", "no"), false);
    assert!(unauthorized.contains("\r\nWWW-Authenticate: Bearer\r\n"));
    assert!(!unauthorized.contains("Retry-After"));
    let head = text(ApiError::new(404, "not_found", "not found"), true);
    assert!(head.ends_with("\r\n\r\n"));
}
