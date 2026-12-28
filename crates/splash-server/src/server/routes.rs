//! What each path answers.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/server.py and server/frontend.py (Apache-2.0; see NOTICE). Changes:
//! `/health` is 200 only when the model is ready.

use std::net::{IpAddr, TcpStream};

use serde_json::{Map, Value, json};

use super::client::{Client, Interruption};
use super::request::Request;
use super::{State, generation};
use crate::answer::Kind;
use crate::error::ApiError;
use crate::http::{self, Body, Head, RequestReader, Response, Source};

enum Route<'a> {
    Health,
    Ready,
    Models,
    Model(&'a str),
    Tokenize,
    ApplyTemplate,
    /// Completes a chat.
    Chat,
    /// Completes a raw text.
    Text,
}

impl<'a> Route<'a> {
    fn of(path: &'a str) -> Option<Self> {
        Some(match path {
            "/health" => Self::Health,
            "/ready" => Self::Ready,
            "/v1/models" => Self::Models,
            "/tokenize" => Self::Tokenize,
            "/apply-template" => Self::ApplyTemplate,
            "/v1/chat/completions" => Self::Chat,
            "/v1/completions" => Self::Text,
            _ => Self::Model(path.strip_prefix("/v1/models/")?),
        })
    }

    fn method(&self) -> &'static str {
        match self {
            Self::Health | Self::Ready | Self::Models | Self::Model(_) => "GET",
            Self::Tokenize | Self::ApplyTemplate | Self::Chat | Self::Text => "POST",
        }
    }
}

/// The answer to the request `head` opens; its body is read from `reader`.
/// There is none left to send where `client` was already sent a stream.
pub(super) fn answer(
    state: &State,
    head: &Head,
    local: IpAddr,
    reader: &mut RequestReader<impl Source>,
    client: &TcpStream,
) -> Result<Option<Response>, ApiError> {
    let keyed = !matches!(head.path.as_str(), "/health" | "/ready");
    state.access.check(head, local, keyed)?;
    let route =
        Route::of(&head.path).ok_or_else(|| ApiError::new(404, "not_found", "not found"))?;
    let method = route.method();
    if head.method != method && !(head.method == "HEAD" && method == "GET") {
        let refusal = ApiError::new(405, "method_not_allowed", "method not allowed");
        return Ok(Some(Response {
            allow: Some(method),
            ..refusal.into()
        }));
    }
    let mut body = || read_body(state, head, most_bytes(state, &route), reader, client);
    Ok(Some(match route {
        Route::Health => readiness(state, "ok"),
        Route::Ready => readiness(state, "ready"),
        Route::Models => Response::ok(json!({"object": "list", "data": [model(state)]})),
        Route::Model(name) => one_model(state, name)?,
        Route::Tokenize => tokenize(state, &body()?.fields)?,
        Route::ApplyTemplate => apply_template(state, &body()?)?,
        Route::Chat => return complete(state, Kind::Chat, body()?, client),
        Route::Text => return complete(state, Kind::Text, body()?, client),
    }))
}

/// Completes what `body` holds, unless its client leaves before that is asked
/// of the engine.
fn complete(
    state: &State,
    kind: Kind,
    body: Body,
    client: &TcpStream,
) -> Result<Option<Response>, ApiError> {
    match generate(state, kind, body, Client::new(client)) {
        Ok(response) => Ok(response),
        Err(Interruption::ClientGone) => Ok(None),
        Err(Interruption::Failed(error)) => Err(error),
    }
}

/// Generates what `body` asks for. The body is not kept meanwhile.
fn generate(
    state: &State,
    kind: Kind,
    body: Body,
    mut client: Client,
) -> Result<Option<Response>, Interruption> {
    check_model(state, &body.fields)?;
    let request = Request::read(kind, state, &body, &mut client)?;
    drop(body);
    generation::run(state, request, client)
}

/// The longest body `route` takes.
fn most_bytes(state: &State, route: &Route) -> usize {
    match route {
        Route::Chat | Route::ApplyTemplate if state.chat.picture_budget().is_some() => {
            http::MOST_PICTURE_BYTES
        }
        _ => http::MOST_TEXT_BYTES,
    }
}

/// The JSON object a request sent.
fn read_body(
    state: &State,
    head: &Head,
    most: usize,
    reader: &mut RequestReader<impl Source>,
    mut client: &TcpStream,
) -> Result<Body, ApiError> {
    // A body that will be refused is not asked for.
    let admitted = http::admit_body(head, most, &state.memory)?;
    // Where the invitation cannot be sent, the read says what went wrong.
    let _ = http::invite_body(head, &mut client);
    reader.json_body(admitted, &state.memory)
}

fn readiness(state: &State, ready: &str) -> Response {
    if state.engine.is_ready() {
        Response::ok(json!({"status": ready}))
    } else {
        Response::new(503, json!({"status": "unavailable"}))
    }
}

fn model(state: &State) -> Value {
    let context = state.engine.context_length();
    json!({
        "id": state.served_name,
        "object": "model",
        "created": 0,
        "owned_by": "splash",
        "max_model_len": context,
        "context_length": context,
    })
}

/// Whether `name` is what the served model is called.
fn is_served(state: &State, name: &str) -> bool {
    name.strip_prefix("local/").unwrap_or(name) == state.served_name || name == state.served_name
}

fn one_model(state: &State, name: &str) -> Result<Response, ApiError> {
    if !is_served(state, name) {
        return Err(model_not_found("model not found".to_owned()));
    }
    Ok(Response::ok(model(state)))
}

fn model_not_found(message: String) -> ApiError {
    ApiError::new(404, "model_not_found", message)
}

/// A body may leave the model out, or leave it empty.
fn check_model(state: &State, body: &Map<String, Value>) -> Result<(), ApiError> {
    let other = match body.get("model") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::String(name)) if name.is_empty() || is_served(state, name) => return Ok(()),
        Some(Value::String(name)) => name.clone(),
        Some(other) => other.to_string(),
    };
    Err(model_not_found(format!("model {other} not found")))
}

fn tokenize(state: &State, body: &Map<String, Value>) -> Result<Response, ApiError> {
    check_model(state, body)?;
    let content = body
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid("content must be a string"))?;
    let add_special = body
        .get("add_special")
        .map_or(Some(false), Value::as_bool)
        .ok_or_else(|| ApiError::invalid("add_special must be a boolean"))?;
    for (name, only) in [("parse_special", true), ("with_pieces", false)] {
        if body.get(name).is_some_and(|flag| flag != only) {
            return Err(ApiError::invalid(format!(
                "only {name}={only} is supported"
            )));
        }
    }
    let tokens = if add_special {
        state.chat.raw_ids(content)
    } else {
        state.chat.tokenize(content)
    };
    Ok(Response::ok(json!({"tokens": tokens})))
}

/// The prompt of a chat, with one pad for each picture, of which nothing is
/// read.
fn apply_template(state: &State, body: &Body) -> Result<Response, ApiError> {
    check_model(state, &body.fields)?;
    let conversation = state.chat.read(&body.fields)?;
    body.check_text(&conversation.pictures)?;
    let rendered = state.chat.render(&body.fields, conversation)?;
    Ok(Response::ok(json!({"prompt": rendered.text()})))
}
