//! OpenAI-compatible HTTP server.
//!
//! [`Server`] answers over HTTP what a [`Chat`] can render and an [`Engine`]
//! can generate.

mod access;
mod chat;
mod engine;
mod error;
mod http;
pub mod output;
mod server;

pub use chat::Chat;
pub use engine::{Engine, Event, FinishReason, Job, Sampling, SubmitError};
pub use error::ApiError;
pub use server::{Config, Server, ServerError};
