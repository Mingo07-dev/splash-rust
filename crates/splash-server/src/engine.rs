//! What the server asks of whatever generates: facts about the model, and jobs
//! answered by a stream of events.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;

use splash_image::PreparedImage;

use crate::error::ApiError;
use crate::memory::Reserved;

pub trait Engine: Send + Sync {
    /// Whether the model is loaded. The server listens before it is.
    fn is_ready(&self) -> bool;

    /// The most tokens a prompt and its answer can take together.
    fn context_length(&self) -> u32;

    /// Queues `job`. Its events end with `Finished` or `Failed`.
    fn submit(&self, job: Job) -> Result<Receiver<Event>, SubmitError>;
}

#[derive(Clone, Debug)]
pub struct Job {
    pub prompt: Vec<u32>,
    /// The pictures `prompt` has pads for, in its order.
    pub pictures: Vec<Picture>,
    /// The memory their pixels take: to keep as long as the pixels.
    pub held: Option<Arc<Reserved>>,
    pub sampling: Sampling,
    /// The most tokens to generate.
    pub max_tokens: u32,
    /// A prompt may go on only from one with the same salt, so that a client
    /// learns nothing of another's from what is cached.
    pub cache_salt: Option<String>,
    /// Set by the server when nobody waits for the answer any more.
    pub cancel: Arc<AtomicBool>,
}

#[derive(Clone, Debug)]
pub struct Picture {
    /// Where the first of its pads is in the prompt.
    pub offset: usize,
    pub image: PreparedImage,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 picks the best token.
    pub temperature: f32,
    pub top_p: f32,
    /// 0 keeps every token.
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// `None` leaves the draws to the engine.
    pub seed: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// The job left the queue, with this much of its prompt already computed.
    Started {
        cached_tokens: u32,
    },
    Tokens(Vec<u32>),
    Finished(FinishReason),
    Failed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// At a token that ends an answer, which no event gave.
    Stop,
    Length,
}

/// Why a job was not queued.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SubmitError {
    #[error("request queue is full")]
    Full,
    #[error("the model is not available")]
    Unavailable,
}

impl From<SubmitError> for ApiError {
    fn from(error: SubmitError) -> Self {
        let code = match error {
            SubmitError::Full => "frontend_overloaded",
            SubmitError::Unavailable => "runtime_unavailable",
        };
        ApiError::new(503, code, error.to_string())
    }
}
