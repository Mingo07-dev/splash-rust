//! Generations that end badly, and what the log says of each.

use serde_json::{Value, json};
use splash_server::{Config, Event, SubmitError};

use super::common::{Step, await_that, begin, config, read_until, send};
use super::*;

fn failed(message: &str) -> Step {
    Step::Send(Event::Failed(message.to_owned()))
}

/// Both routes, each whole and streamed, with `fields` besides.
fn every_kind(fields: &Value) -> [(&'static str, Value); 4] {
    let with = |mut body: Value, stream: bool| {
        merge(&mut body, json!({"stream": stream}));
        merge(&mut body, fields.clone());
        body
    };
    [
        (CHAT, with(chat(json!({})), false)),
        (CHAT, with(chat(json!({})), true)),
        (TEXT, with(text(json!({})), false)),
        (TEXT, with(text(json!({})), true)),
    ]
}

/// The one line that begins with `start`.
fn line(served: &Served, start: &str) -> String {
    let find = || {
        let lines = served.log.all();
        lines.into_iter().find(|line| line.starts_with(start))
    };
    await_that(start, || find().is_some());
    find().expect("the line")
}

#[test]
fn a_client_that_leaves_cancels_its_job() {
    for (path, body) in every_kind(&json!({})) {
        // Before the engine begins, and in the middle of the answer.
        for script in [
            vec![Step::UntilCancelled],
            vec![started(), said("abc"), Step::UntilCancelled],
        ] {
            let served = serve(script);
            let stream = begin(served.address, path, &body);
            await_that("the job comes", || served.engine.job_count() == 1);
            drop(stream);
            served.engine.await_cancel();
            let line = line(&served, "Cancelled · request 1 · input ");
            assert!(line.contains(" · cached 0 · output "), "{line}");
            assert!(!served.log.all().iter().any(|line| line.contains("Done")));

            served.engine.play(saying(&["next"]));
            let answer = served.post(path, &body);
            assert_eq!(answer.status, 200, "{path}");
            assert!(answer.body.contains("next") || answer.body.contains("\"n\""));
        }
    }
}

#[test]
fn a_client_that_leaves_an_open_stream_cancels_its_job() {
    let served = serve(vec![started(), said("abc"), Step::UntilCancelled]);
    let mut stream = begin(served.address, TEXT, &text(json!({"stream": true})));
    read_until(&mut stream, "\"c\"");
    drop(stream);
    served.engine.await_cancel();
    let line = line(&served, "Cancelled");
    let start = "Cancelled · request 1 · input 3 · cached 0 · output 3 · TTFT ";
    assert!(line.starts_with(start), "{line}");
}

#[test]
fn a_request_can_say_how_long_it_waits() {
    for (path, body) in every_kind(&json!({"timeout": 0.3})) {
        let served = serve(vec![Step::UntilCancelled]);
        let answer = served.post(path, &body);
        assert_eq!(answer.status, 504, "{path}");
        let error = json!({"message": "request timed out", "type": "server_error",
                           "code": "request_timeout"});
        assert_eq!(answer.json(), json!({"error": error}));
        served.engine.await_cancel();
        line(&served, "Error · request 1 · request_timeout");

        served.engine.play(saying(&["a"]));
        assert_eq!(served.post(path, &body).status, 200);
    }
}

#[test]
fn a_time_too_long_to_tell_is_no_limit() {
    let served = serve(saying(&["a"]));
    let body = text(json!({"timeout": 1e300}));
    assert_eq!(served.post(TEXT, &body).status, 200);
}

#[test]
fn a_failure_has_its_status_until_the_stream_opens() {
    let error = json!({"error": {"message": "broken", "type": "server_error",
                                 "code": "runtime_error"}});
    for (path, body) in every_kind(&json!({})) {
        let served = serve(vec![failed("broken")]);
        let answer = served.post(path, &body);
        assert_eq!(answer.status, 500, "{path}");
        assert_eq!(answer.json(), error);

        served
            .engine
            .play(vec![started(), said("a"), failed("broken")]);
        let answer = served.post(path, &body);
        if body["stream"] == true {
            assert_eq!(answer.status, 200, "{path}");
            assert_eq!(*answer.events().last().unwrap(), error);
        } else {
            assert_eq!(answer.status, 500, "{path}");
            assert_eq!(answer.json(), error);
        }
        line(&served, "Error · request 2 · runtime_error");
        served.engine.await_cancel();
    }
}

#[test]
fn an_engine_that_goes_away_is_a_failure() {
    let served = serve(vec![started(), said("a")]);
    let answer = served.post(CHAT, &chat(json!({})));
    assert_eq!(answer.status, 500);
    assert_eq!(answer.json()["error"]["code"], "runtime_error");
}

#[test]
fn an_engine_that_takes_no_job_is_busy_or_not_there() {
    for (refusal, code) in [
        (SubmitError::Full, "frontend_overloaded"),
        (SubmitError::Unavailable, "runtime_unavailable"),
    ] {
        for (path, body) in every_kind(&json!({})) {
            let served = serve(saying(&["a"]));
            served.engine.refuse(Some(refusal));
            let answer = served.post(path, &body);
            assert_eq!(answer.status, 503, "{path}");
            assert!(answer.head.contains("Retry-After: 1"));
            assert_eq!(answer.json()["error"]["code"], code);
            assert_eq!(served.log.all(), [format!("Error · {code} · POST {path}")]);

            served.engine.refuse(None);
            assert_eq!(served.post(path, &body).status, 200);
            line(&served, "Done · request 1 · ");
        }
    }
}

#[test]
fn the_log_follows_each_request() {
    let served = serve(vec![
        Step::Send(Event::Started { cached_tokens: 7 }),
        said("a"),
        wait(20),
        said("bcd"),
        finished(FinishReason::Stop),
    ]);
    let thinking = json!({"messages": [{"role": "user", "content": "Hi"}],
                          "reasoning_effort": "none"});
    served.post(CHAT, &thinking);
    served.post(TEXT, &text(json!({"stream": true})));
    let lines = served.log.all();
    assert_eq!(lines.len(), 6, "{lines:?}");
    let input = "input 23 · cached 7";
    assert_eq!(
        lines[0],
        format!("Started · request 1 · {input} · effort none · thinking off")
    );
    assert!(lines[1].starts_with("TTFT of request 1: "), "{lines:?}");
    let done = format!("Done · request 1 · {input} · output 4 · TTFT 0.0s · ");
    assert!(lines[2].starts_with(&done), "{lines:?}");
    assert!(lines[2].ends_with(" tok/s"), "{lines:?}");
    assert_eq!(lines[3], "Started · request 2 · input 3 · cached 7");
    assert!(lines[5].starts_with("Done · request 2 · "), "{lines:?}");
}

#[test]
fn the_log_tells_no_secrets() {
    let served = serve_as(
        Config {
            api_key: Some("a-secret-key".to_owned()),
            ..config()
        },
        saying(&["private"]),
    );
    let body = chat(json!({"messages": [{"role": "user", "content": "private"}]})).to_string();
    let request = |key: &str, path: &str| {
        let length = body.len();
        let head = format!(
            "POST {path}?key=a-secret-key HTTP/1.1\r\nHost: localhost\r\n\
             Authorization: Bearer {key}\r\nContent-Type: application/json\r\n\
             Content-Length: {length}\r\n\r\n{body}"
        );
        send(served.address, &head).status
    };
    assert_eq!(request("a-secret-key", CHAT), 200);
    assert_eq!(request("a-secret-kez", CHAT), 401);
    assert_eq!(request("a-secret-key", TEXT), 400);
    let log = served.log.all().join("\n");
    assert!(log.contains("Error · authentication_error · POST /v1/chat/completions"));
    assert!(log.contains("Error · invalid_request_error · POST /v1/completions"));
    assert!(!log.contains("secret") && !log.contains("private"), "{log}");
}
