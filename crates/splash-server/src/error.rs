//! The one error a request can end in, and the OpenAI body it is answered with.
//!
//! Translated in part from paperniuk/splash 1.8.2-m1 (9fbac1ee),
//! server/errors.py (Apache-2.0; see NOTICE). Changes: only OpenAI's dialect.

use serde_json::{Value, json};

/// A refusal: the HTTP status, the code clients read and what was wrong.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{status} {code}: {message}")]
pub struct ApiError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
}

impl ApiError {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    /// A 400 for a bad field or a malformed request.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", message)
    }

    /// `{"error":{"message","type","code"}}`; the type follows the status.
    pub fn body(&self) -> Value {
        let kind = if self.status >= 500 {
            "server_error"
        } else {
            "invalid_request_error"
        };
        json!({"error": {"message": self.message, "type": kind, "code": self.code}})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_body_is_openais_and_the_type_follows_the_status() {
        assert_eq!(
            ApiError::invalid("bad").body(),
            json!({"error": {"message": "bad", "type": "invalid_request_error",
                             "code": "invalid_request_error"}})
        );
        let failed = ApiError::new(503, "frontend_overloaded", "full");
        assert_eq!(failed.body()["error"]["type"], "server_error");
        assert_eq!(failed.body()["error"]["code"], "frontend_overloaded");
    }
}
