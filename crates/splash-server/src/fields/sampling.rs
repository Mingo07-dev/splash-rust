//! How the tokens are drawn and what ends them.

use std::ops::RangeInclusive;
use std::time::Duration;

use serde_json::{Map, Value};

use super::{flag, given};
use crate::engine::Sampling;
use crate::error::ApiError;

/// How tokens are drawn when a request does not say (upstream's
/// `QWEN_SAMPLING` in install/families.py).
const DEFAULTS: Sampling = Sampling {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 20,
    min_p: 0.0,
    repetition_penalty: 1.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    seed: None,
};
/// A temperature above 0 and below this is raised to it.
const LEAST_TEMPERATURE: f64 = 0.01;
/// The least positive `f32`: anything lower would reach the engine as 0.
const LEAST_POSITIVE: f64 = f32::from_bits(1) as f64;

const MOST_STOPS: usize = 4;
const MOST_STOP_CHARACTERS: usize = 16_384;

/// The fields chat and text completions share.
#[derive(Clone, Debug)]
pub(crate) struct Generation {
    pub sampling: Sampling,
    pub stops: Vec<String>,
    /// How long the client waits for the whole answer.
    pub timeout: Option<Duration>,
    pub cache_salt: Option<String>,
}

pub(crate) fn generation(body: &Map<String, Value>) -> Result<Generation, ApiError> {
    check_extras(body)?;
    Ok(Generation {
        sampling: sampling(body)?,
        stops: stops(body)?,
        timeout: timeout(body)?,
        cache_salt: cache_salt(body)?,
    })
}

fn sampling(body: &Map<String, Value>) -> Result<Sampling, ApiError> {
    let number = |name, default: f32, range, rule| {
        number(body, name, range, rule).map(|given| given.unwrap_or(default.into()))
    };
    let unit = "a number in [0, 1]";
    let penalty = "a number in [-2, 2]";
    let mut temperature = number(
        "temperature",
        DEFAULTS.temperature,
        0.0..=2.0,
        "a number in [0, 2]",
    )?;
    if temperature > 0.0 {
        temperature = temperature.max(LEAST_TEMPERATURE);
    }
    let top_p = number(
        "top_p",
        DEFAULTS.top_p,
        LEAST_POSITIVE..=1.0,
        "a number in (0, 1]",
    )?;
    let repetition = number(
        "repetition_penalty",
        DEFAULTS.repetition_penalty,
        LEAST_POSITIVE..=f32::MAX.into(),
        "a positive number",
    )?;
    let presence = number(
        "presence_penalty",
        DEFAULTS.presence_penalty,
        -2.0..=2.0,
        penalty,
    )?;
    let frequency = number(
        "frequency_penalty",
        DEFAULTS.frequency_penalty,
        -2.0..=2.0,
        penalty,
    )?;
    Ok(Sampling {
        temperature: temperature as f32,
        top_p: top_p as f32,
        top_k: top_k(body)?,
        min_p: number("min_p", DEFAULTS.min_p, 0.0..=1.0, unit)? as f32,
        repetition_penalty: repetition as f32,
        presence_penalty: presence as f32,
        frequency_penalty: frequency as f32,
        seed: seed(body)?,
    })
}

/// The number `name`, which must lie in `range`; `rule` says so in words.
fn number(
    body: &Map<String, Value>,
    name: &str,
    range: RangeInclusive<f64>,
    rule: &str,
) -> Result<Option<f64>, ApiError> {
    given(body, name)
        .map(|value| {
            value
                .as_f64()
                .filter(|number| range.contains(number))
                .ok_or_else(|| ApiError::invalid(format!("{name} must be {rule}")))
        })
        .transpose()
}

fn top_k(body: &Map<String, Value>) -> Result<u32, ApiError> {
    let Some(value) = given(body, "top_k") else {
        return Ok(DEFAULTS.top_k);
    };
    match (value.as_i64(), value.as_u64()) {
        (Some(-1), _) => Ok(0),
        // Past `u32` it is past any vocabulary, and keeps every token too.
        (_, Some(count)) => Ok(u32::try_from(count).unwrap_or(u32::MAX)),
        _ => Err(ApiError::invalid(
            "top_k must be 0 or -1 (disabled) or a positive integer",
        )),
    }
}

/// -1 asks for a random seed; another negative one is taken as its 64 bits.
fn seed(body: &Map<String, Value>) -> Result<Option<u64>, ApiError> {
    let Some(value) = given(body, "seed") else {
        return Ok(None);
    };
    match (value.as_u64(), value.as_i64()) {
        (Some(seed), _) => Ok(Some(seed)),
        (None, Some(-1)) => Ok(None),
        (None, Some(negative)) => Ok(Some(negative.cast_unsigned())),
        (None, None) => Err(ApiError::invalid("seed must be a 64-bit integer")),
    }
}

fn stops(body: &Map<String, Value>) -> Result<Vec<String>, ApiError> {
    let given = match given(body, "stop") {
        None => return Ok(Vec::new()),
        Some(Value::Array(stops)) => stops.as_slice(),
        Some(one) => std::slice::from_ref(one),
    };
    let stops = given
        .iter()
        .map(|stop| stop.as_str().filter(|stop| !stop.is_empty()))
        .map(|stop| stop.map(str::to_owned))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| ApiError::invalid("stop must be a string or up to four strings"))?;
    if stops.len() > MOST_STOPS {
        return Err(ApiError::invalid("stop must be up to four strings"));
    }
    if stops
        .iter()
        .any(|stop| stop.chars().count() > MOST_STOP_CHARACTERS)
    {
        return Err(ApiError::invalid(format!(
            "each of stop must be at most {MOST_STOP_CHARACTERS} characters"
        )));
    }
    Ok(stops)
}

/// A wait too long to count is no limit.
fn timeout(body: &Map<String, Value>) -> Result<Option<Duration>, ApiError> {
    let positive = f64::MIN_POSITIVE..=f64::MAX;
    let seconds = given(body, "timeout")
        .map(|value| {
            value
                .as_f64()
                .filter(|seconds| positive.contains(seconds))
                .ok_or_else(|| ApiError::invalid("timeout must be positive"))
        })
        .transpose()?;
    Ok(seconds.and_then(|seconds| Duration::try_from_secs_f64(seconds).ok()))
}

fn cache_salt(body: &Map<String, Value>) -> Result<Option<String>, ApiError> {
    match given(body, "cache_salt") {
        None => Ok(None),
        Some(Value::String(salt)) if !salt.is_empty() => Ok(Some(salt.clone())),
        Some(_) => Err(ApiError::invalid("cache_salt must be a non-empty string")),
    }
}

/// Upstream's own fields. One that only helps the engine schedule is checked
/// and left; one that would change the answer is refused.
fn check_extras(body: &Map<String, Value>) -> Result<(), ApiError> {
    let unsupported = |name| Err(ApiError::invalid(format!("{name} is not supported")));
    let no_bias = |bias: &Value| bias.as_object().is_some_and(Map::is_empty);
    if !given(body, "logit_bias").is_none_or(no_bias) {
        return unsupported("logit_bias");
    }
    if flag(body, "ignore_eos")? == Some(true) {
        return unsupported("ignore_eos");
    }
    let priorities = ["foreground", "normal", "background"];
    let known = |priority: &Value| priorities.iter().any(|name| priority == name);
    if !given(body, "priority").is_none_or(known) {
        return Err(ApiError::invalid(
            "priority must be foreground, normal, or background",
        ));
    }
    match given(body, "thinking_token_budget").map(|budget| (budget.as_i64(), budget.is_u64())) {
        None | Some((Some(-1), _)) => Ok(()),
        Some((_, true)) => unsupported("thinking_token_budget"),
        Some(_) => Err(ApiError::invalid(
            "thinking_token_budget must be a non-negative integer or -1 for no cap",
        )),
    }
}
