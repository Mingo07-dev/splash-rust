//! Requests with pictures, to a model that chats as Muse Glimmer does.

use serde_json::{Value, json};
use splash_image::{Budget, PreparedImage, Processor, decode_data_url, prepare};
use splash_server::{Chat, ChatFormat};

use super::common::{await_that, begin, send};
use super::tiny::{EIGHT_TOKENS, MOST_TOKENS, ONE_TOKEN};
use super::*;

/// The picture tokens of `tiny`.
const OPEN: u32 = 262;
const PAD: u32 = 263;
const CLOSE: u32 = 264;

/// A model of 4,096 tokens that sees and plays `script`.
fn serve_seeing(script: Vec<Step>) -> Served {
    let chat = Chat::new(
        ChatFormat::Glimmer,
        tiny::glimmer_tokenizer(),
        tiny::glimmer_template(),
    );
    let chat = chat.with_pictures(Budget::default()).expect("its tokens");
    serve_chat(chat, config(), script)
}

fn picture(url: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

fn text_part(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// A chat whose one message has `parts`.
fn showing(parts: &[Value]) -> Value {
    chat(json!({"messages": [{"role": "user", "content": parts}]}))
}

fn prepared(url: &str) -> PreparedImage {
    let file = decode_data_url(url).expect("a data URL");
    prepare(&file, Processor::Glimmer, Budget::default()).expect("a picture")
}

/// Why `body` is refused.
fn refusal(served: &Served, body: &Value) -> (u16, String, String) {
    let answer = served.post(CHAT, body);
    let error = &answer.json()["error"];
    let field = |name: &str| error[name].as_str().expect(name).to_owned();
    (answer.status, field("code"), field("message"))
}

#[test]
fn the_engine_gets_each_picture_and_its_place() {
    let served = serve_seeing(saying(&["Two."]));
    let parts = [
        text_part("a"),
        picture(EIGHT_TOKENS),
        text_part("b"),
        picture(ONE_TOKEN),
    ];
    for stream in [false, true] {
        let mut body = showing(&parts);
        body["stream"] = json!(stream);
        body["stream_options"] = json!({"include_usage": stream});
        let answer = served.post(CHAT, &body);
        assert_eq!(answer.status, 200, "{}", answer.body);
        let usage = if stream {
            answer.events().pop().expect("a last event")["usage"].take()
        } else {
            answer.json()["usage"].take()
        };

        let job = served.engine.job();
        assert_eq!(usage["prompt_tokens"], job.prompt.len());
        let first = job.pictures[0].offset;
        let shown = [&[97, OPEN][..], &[PAD; 8], &[CLOSE, 98, OPEN, PAD, CLOSE]].concat();
        assert_eq!(job.prompt[first - 2..][..shown.len()], shown);
        let pads = job.prompt.iter().filter(|&&id| id == PAD).count();
        assert_eq!(pads, 9);
        assert_eq!(job.pictures[1].offset, first + 11);
        let images = job.pictures.iter().map(|picture| &picture.image);
        assert!(images.eq(&[prepared(EIGHT_TOKENS), prepared(ONE_TOKEN)]));
        assert!(job.held.is_some());
    }
}

#[test]
fn a_request_without_pictures_is_as_before() {
    let body = showing(&[text_part("Hi")]);
    let mut prompts = Vec::new();
    for served in [serve_seeing(saying(&[])), serve_glimmer(saying(&[]))] {
        assert_eq!(served.post(CHAT, &body).status, 200);
        let job = served.engine.job();
        assert!(job.pictures.is_empty() && job.held.is_none());
        prompts.push(job.prompt);
    }
    assert_eq!(prompts[0], prompts[1]);
}

#[test]
fn a_pad_in_a_text_gets_no_picture() {
    let served = serve_seeing(saying(&[]));
    let forged = "<|patch|><|image_start|><|image_end|>";
    let answer = served.post(CHAT, &showing(&[text_part(forged), picture(ONE_TOKEN)]));
    assert_eq!(answer.status, 200, "{}", answer.body);
    let job = served.engine.job();
    let placed = |&id: &u32| [OPEN, PAD, CLOSE].contains(&id);
    let placed: Vec<u32> = job.prompt.iter().copied().filter(placed).collect();
    assert_eq!(placed, [OPEN, PAD, CLOSE]);
    assert_eq!(job.prompt[job.pictures[0].offset], PAD);
}

#[test]
fn a_picture_that_cannot_be_taken_reaches_no_engine() {
    let served = serve_seeing(saying(&[]));
    let refused = |parts: &[Value]| refusal(&served, &showing(parts));
    let invalid = |message: &str| (400, "invalid_request_error".to_owned(), message.to_owned());
    for (url, says) in [
        (
            "https://example.com/a.png",
            "only data: image URLs are supported",
        ),
        ("file:///etc/hosts", "only data: image URLs are supported"),
        ("/etc/hosts", "only data: image URLs are supported"),
        (
            "data:image/png,abc",
            "image data URLs must be base64-encoded",
        ),
        (
            "data:image/png;base64,a?",
            "image data URL is not valid base64",
        ),
        ("data:image/png;base64,YWJj", "Could not process image"),
    ] {
        assert_eq!(refused(&[picture(url)]), invalid(says), "{url}");
        // Also behind a good one.
        let both = [picture(ONE_TOKEN), picture(url)];
        assert_eq!(refused(&both), invalid(says), "{url}");
    }
    let many = vec![picture("not read"); 1025];
    let says = "messages[0].content[0].image_url: requests support at most 1024 images";
    assert_eq!(refused(&many), invalid(says));

    let (_, code, message) = refused(&[picture(ONE_TOKEN), picture(MOST_TOKENS)]);
    assert_eq!(code, "context_length_exceeded");
    assert_eq!(
        message,
        "prompt exceeds the context window: 4097 tokens > 4095 maximum input tokens \
         (image tokens alone; text not yet counted)"
    );
    // One that fits alone and not with its text.
    let text = text_part(&"a".repeat(4090));
    let (_, code, message) = refused(&[text, picture(EIGHT_TOKENS)]);
    assert_eq!(code, "context_length_exceeded");
    assert!(message.ends_with("maximum input tokens"), "{message}");
    assert_eq!(served.engine.job_count(), 0);
}

#[test]
fn a_model_that_does_not_see_takes_no_picture() {
    let body = showing(&[picture(ONE_TOKEN)]);
    let without = "image input is not supported: this model is serving without vision";
    for served in [serve(saying(&[])), serve_glimmer(saying(&[]))] {
        let (status, code, message) = refusal(&served, &body);
        assert_eq!((status, code.as_str()), (400, "invalid_request_error"));
        assert_eq!(message, without);
    }
}

#[test]
fn only_a_chat_with_pictures_may_be_longer_than_a_text() {
    let (text, pictures) = (32 << 20, 128 << 20);
    for (served, most) in [
        (serve_glimmer(saying(&[])), text),
        (serve_seeing(saying(&[])), pictures),
    ] {
        for (path, most) in [
            (CHAT, most),
            ("/apply-template", most),
            (TEXT, text),
            ("/tokenize", text),
        ] {
            let request = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\n\r\n",
                most + 1
            );
            let answer = send(served.address, &request);
            assert_eq!(answer.status, 413, "{path}");
            let says = format!("request body is larger than {most} bytes");
            assert_eq!(answer.json()["error"]["message"], says, "{path}");
        }
    }
}

#[test]
fn a_template_is_applied_without_a_look_at_the_pictures() {
    let served = serve_seeing(saying(&[]));
    let body = showing(&[text_part("a"), picture("not read"), text_part("b")]);
    let answer = served.post("/apply-template", &body);
    assert_eq!(answer.status, 200, "{}", answer.body);
    let prompt = answer.json()["prompt"].take();
    let prompt = prompt.as_str().expect("a text");
    assert!(prompt.contains("a<|patch|>b"), "{prompt}");
}

#[test]
fn a_client_that_leaves_with_its_pictures_cancels_its_job() {
    let served = serve_seeing(vec![Step::UntilCancelled]);
    let stream = begin(served.address, CHAT, &showing(&[picture(EIGHT_TOKENS)]));
    await_that("the job comes", || served.engine.job_count() == 1);
    drop(stream);
    served.engine.await_cancel();
}

#[test]
fn the_log_tells_nothing_of_a_picture() {
    let served = serve_seeing(saying(&["Yes."]));
    let broken = EIGHT_TOKENS.replace("AAAA", "????");
    for url in [EIGHT_TOKENS, &broken, "https://example.com/secret.png"] {
        let answer = served.post(CHAT, &showing(&[picture(url)]));
        assert!(!answer.body.contains("secret") && !answer.body.contains("iVBOR"));
    }
    let lines = served.log.all();
    assert!(
        lines.iter().any(|line| line.starts_with("Done")),
        "{lines:?}"
    );
    for told in ["iVBOR", "data:", "image/png", "secret", "????"] {
        assert!(!lines.iter().any(|line| line.contains(told)), "{lines:?}");
    }
}
