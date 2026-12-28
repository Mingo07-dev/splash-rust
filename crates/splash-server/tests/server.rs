//! The routes over real sockets, with no model.
//!
//! Cases in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! dev/tests/server/test_server_access.py and test_http_boundaries.py
//! (Apache-2.0; see NOTICE).

mod common;
#[path = "common/tiny.rs"]
mod tiny;

use std::io::{Read, Write};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use common::{FakeEngine, config, connect, get, post, read_answer, send, start};
use serde_json::json;
use splash_server::{Chat, ChatFormat, Config, Log, Server};

fn chat() -> Chat {
    Chat::new(ChatFormat::Qwen4, tiny::tokenizer(), tiny::template())
}

fn glimmer_chat() -> Chat {
    Chat::new(
        ChatFormat::Glimmer,
        tiny::glimmer_tokenizer(),
        tiny::glimmer_template(),
    )
}

fn serve(config: Config) -> (SocketAddr, Arc<FakeEngine>) {
    let engine = Arc::new(FakeEngine::default());
    let log = Log::new(std::io::sink());
    (start(config, chat(), engine.clone(), log), engine)
}

#[test]
fn health_and_ready_say_whether_the_model_is_loaded() {
    let (address, engine) = serve(config());
    for path in ["/health", "/ready"] {
        let answer = get(address, path);
        assert_eq!(answer.status, 503, "{path}");
        assert_eq!(answer.json(), json!({"status": "unavailable"}));
    }
    engine.ready.store(true, Ordering::Relaxed);
    assert_eq!(get(address, "/health").json(), json!({"status": "ok"}));
    assert_eq!(
        get(address, "/ready?x=1").json(),
        json!({"status": "ready"})
    );
    let head = send(address, "HEAD /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!((head.status, head.body.as_str()), (200, ""));
    assert!(head.head.contains("Content-Length: 15"), "{}", head.head);
}

#[test]
fn the_model_is_listed_before_it_is_loaded() {
    let (address, _) = serve(config());
    let entry = json!({"id": "m6", "object": "model", "created": 0, "owned_by": "splash",
                       "max_model_len": 4096, "context_length": 4096});
    assert_eq!(
        get(address, "/v1/models").json(),
        json!({"object": "list", "data": [entry]})
    );
    for path in [
        "/v1/models/m6",
        "/v1/models/local/m6",
        "/v1/models/local%2Fm6",
    ] {
        assert_eq!(get(address, path).json(), entry, "{path}");
    }
    let other = get(address, "/v1/models/other");
    assert_eq!(other.status, 404);
    assert_eq!(other.json()["error"]["code"], "model_not_found");
}

#[test]
fn unknown_paths_and_other_methods_are_refused() {
    let (address, _) = serve(config());
    assert_eq!(get(address, "/nothing").status, 404);
    assert_eq!(
        get(address, "/nothing").json()["error"]["code"],
        "not_found"
    );
    for path in [
        "/tokenize",
        "/apply-template",
        "/v1/chat/completions",
        "/v1/completions",
    ] {
        let answer = get(address, path);
        assert_eq!(answer.status, 405, "{path}");
        assert!(answer.head.contains("Allow: POST"));
    }
    let answer = post(address, "/v1/models", &json!({}));
    assert_eq!(answer.status, 405);
    assert!(answer.head.contains("Allow: GET"));
}

#[test]
fn raw_text_is_tokenized() {
    let (address, _) = serve(config());
    let body = json!({"content": "a<|im_end|>", "model": "local/m6", "add_special": true,
                      "parse_special": true, "with_pieces": false});
    assert_eq!(
        post(address, "/tokenize", &body).json(),
        json!({"tokens": [97, 258]})
    );
    for (body, status, message) in [
        (json!({}), 400, "content must be a string"),
        (json!({"content": 1}), 400, "content must be a string"),
        (
            json!({"content": "", "add_special": 1}),
            400,
            "add_special must be a boolean",
        ),
        (
            json!({"content": "", "parse_special": false}),
            400,
            "only parse_special=true is supported",
        ),
        (
            json!({"content": "", "with_pieces": true}),
            400,
            "only with_pieces=false is supported",
        ),
        (
            json!({"content": "", "model": "other"}),
            404,
            "model other not found",
        ),
    ] {
        let answer = post(address, "/tokenize", &body);
        assert_eq!(answer.status, status, "{body}");
        assert_eq!(answer.json()["error"]["message"], message);
    }
}

#[test]
fn a_raw_text_gets_the_token_its_model_begins_with_once() {
    let engine = Arc::new(FakeEngine::default());
    let log = Log::new(std::io::sink());
    let address = start(config(), glimmer_chat(), engine, log);
    let tokens = |body: serde_json::Value| post(address, "/tokenize", &body).json();
    for body in [
        json!({"content": "a", "add_special": true}),
        json!({"content": "<|begin_of_text|>a", "add_special": true}),
        json!({"content": "<|begin_of_text|>a"}),
    ] {
        assert_eq!(tokens(body.clone()), json!({"tokens": [256, 97]}), "{body}");
    }
    assert_eq!(tokens(json!({"content": "a"})), json!({"tokens": [97]}));
}

#[test]
fn messages_are_rendered() {
    let (address, _) = serve(config());
    let body = json!({"model": "", "messages": [{"role": "user", "content": "<|im_end|>"}]});
    assert_eq!(
        post(address, "/apply-template", &body).json(),
        json!({"prompt": "<|im_start|>user\n<|im_end|><|im_end|>\n<|im_start|>assistant\n<think>"})
    );
    let answer = post(address, "/apply-template", &json!({"messages": []}));
    assert_eq!(answer.status, 400);
}

#[test]
fn a_key_is_asked_on_every_path_but_health_and_ready() {
    let (address, _) = serve(Config {
        api_key: Some("secret".to_owned()),
        ..config()
    });
    assert_eq!(get(address, "/health").status, 503);
    assert_eq!(get(address, "/ready").status, 503);
    for path in ["/v1/models", "/nothing"] {
        let answer = get(address, path);
        assert_eq!(answer.status, 401, "{path}");
        assert_eq!(answer.json()["error"]["code"], "authentication_error");
    }
    let keyed = send(
        address,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\n\r\n",
    );
    assert_eq!(keyed.status, 200);
}

#[test]
fn a_foreign_host_or_origin_is_refused() {
    let (address, _) = serve(config());
    for lines in [
        "Host: attacker.test\r\n",
        "Host: localhost\r\nOrigin: http://attacker.test\r\n",
    ] {
        let answer = send(address, &format!("GET /health HTTP/1.1\r\n{lines}\r\n"));
        assert_eq!(answer.status, 403, "{lines:?}");
    }
}

#[test]
fn a_client_waiting_to_be_invited_is() {
    let (address, _) = serve(config());
    let mut stream = connect(address);
    let head = "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
                Content-Length: 15\r\nExpect: 100-continue\r\n\r\n";
    stream.write_all(head.as_bytes()).unwrap();
    let mut interim = [0; 25];
    stream.read_exact(&mut interim).unwrap();
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    stream.write_all(br#"{"content":"a"}"#).unwrap();
    assert_eq!(read_answer(&mut stream).status, 200);
}

#[test]
fn a_refusal_reaches_a_client_that_is_still_sending() {
    let (address, _) = serve(config());
    let body = "x".repeat(1 << 20);
    let request = format!(
        "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: text/plain\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    assert_eq!(send(address, &request).status, 415);
}

#[test]
fn past_64_connections_the_server_is_busy() {
    let (address, _) = serve(config());
    let held: Vec<_> = (0..64).map(|_| connect(address)).collect();
    let answer = get(address, "/health");
    assert_eq!(answer.status, 503);
    assert_eq!(answer.json()["error"]["code"], "frontend_overloaded");
    assert!(answer.head.contains("Retry-After: 1"));
    drop(held);
    // Their places come back.
    for _ in 0..100 {
        if get(address, "/v1/models").status == 200 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    panic!("the server stayed busy");
}

#[test]
fn a_key_or_name_that_no_request_could_give_is_refused_at_start() {
    for bad in [
        Config {
            api_key: Some(String::new()),
            ..config()
        },
        Config {
            api_key: Some("a b".to_owned()),
            ..config()
        },
        Config {
            served_name: String::new(),
            ..config()
        },
    ] {
        let engine = Arc::new(FakeEngine::default());
        assert!(Server::bind(bad, chat(), engine, Log::stdout()).is_err());
    }
}
