//! OpenAI-compatible HTTP server.
//!
//! [`Server`] answers over HTTP what a [`Chat`] can render and an [`Engine`]
//! can generate.

mod access;
mod answer;
mod chat;
mod engine;
mod error;
mod fields;
mod http;
mod log;
mod memory;
pub mod output;
mod server;
#[cfg(test)]
#[path = "../tests/common/tiny.rs"]
mod tiny;

pub use chat::{Chat, ChatFormat, NoPictures};
pub use engine::{Engine, Event, FinishReason, Job, Picture, Sampling, SubmitError};
pub use error::ApiError;
pub use log::Log;
pub use memory::Reserved;
pub use server::{Config, Server, ServerError};
