//! Requests to a model that chats as Muse Glimmer does.
//!
//! Cases in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! dev/tests/server/test_chat_formats.py (Apache-2.0; see NOTICE).

use serde_json::json;

use super::*;

#[test]
fn tokens_are_drawn_as_the_model_was_made_for() {
    let served = serve_glimmer(saying(&[]));
    let sampling = |path: &str, body: Value| {
        assert_eq!(served.post(path, &body).status, 200, "{path}");
        served.engine.job().sampling
    };
    for (path, body) in [(CHAT, chat(json!({}))), (TEXT, text(json!({})))] {
        let drawn = sampling(path, body);
        assert_eq!((drawn.temperature, drawn.top_p), (1.0, 0.95), "{path}");
        assert_eq!(drawn.top_k, 64, "{path}");
    }
    assert_eq!(sampling(CHAT, chat(json!({"top_k": 20}))).top_k, 20);
}

#[test]
fn a_text_completion_begins_with_the_models_first_token() {
    let served = serve_glimmer(saying(&[]));
    for (prompt, tokens) in [
        (json!("ab"), vec![256, 97, 98]),
        (json!("<|begin_of_text|>ab"), vec![256, 97, 98]),
        // Ids are taken as they are.
        (json!([97, 98]), vec![97, 98]),
    ] {
        let answer = served.post(TEXT, &json!({"prompt": prompt}));
        assert_eq!(answer.status, 200, "{}", answer.body);
        assert_eq!(served.engine.job().prompt, tokens, "{prompt}");
    }
}
