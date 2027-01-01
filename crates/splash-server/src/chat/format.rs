//! What sets one model family's chats apart from another's.
//!
//! Translated in part from paperniuk/splash 1.9.1-m1.1 (353ce8f3),
//! install/families.py, server/chat_format.py and server/chat_templates.py
//! (Apache-2.0; see NOTICE).

use splash_image::Processor;

use crate::engine::Sampling;
use crate::output::Tag;

const QWEN4_SAMPLING: Sampling = Sampling {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 20,
    min_p: 0.0,
    repetition_penalty: 1.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    seed: None,
};
const GLIMMER_SAMPLING: Sampling = Sampling {
    top_k: 64,
    ..QWEN4_SAMPLING
};
/// What Mistral recommends for its model.
const NEMOCHONK_SAMPLING: Sampling = Sampling {
    top_p: 1.0,
    top_k: 0,
    min_p: 0.005,
    ..QWEN4_SAMPLING
};

/// What Muse Glimmer's template breaks up in a client's text, besides tokens.
const GLIMMER_LITERALS: [&str; 3] = ["<|", "<image>", "<video>"];
/// Whom a message of Muse Glimmer's is to when it calls no tool: the model
/// itself, who reasons, and the user, of an answer or beside a call.
const GLIMMER_RECIPIENTS: [&str; 3] = ["self", "user", "commentary"];

/// The family a model's chat template and answers are of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatFormat {
    Qwen4,
    /// Muse Glimmer's.
    Glimmer,
    NemoChonk,
}

/// How pictures are prepared for a family and stand in its prompt.
pub(super) struct PictureFormat {
    pub processor: Processor,
    /// The token the template writes for a picture.
    pub pad: &'static str,
    /// The token before its pads, unless the template writes it.
    pub before: Option<&'static str>,
    /// The token after each row of its pads but the last, if any is.
    pub row_break: Option<&'static str>,
    /// The token after its pads, unless the template writes it.
    pub after: Option<&'static str>,
}

impl ChatFormat {
    /// How tokens are drawn when a request does not say.
    pub fn default_sampling(self) -> Sampling {
        match self {
            Self::Qwen4 => QWEN4_SAMPLING,
            Self::Glimmer => GLIMMER_SAMPLING,
            Self::NemoChonk => NEMOCHONK_SAMPLING,
        }
    }

    /// The tokens that mean something in an answer.
    pub(super) fn tags(self) -> &'static [Tag] {
        match self {
            Self::Qwen4 => &Tag::QWEN4,
            Self::Glimmer => &Tag::GLIMMER,
            Self::NemoChonk => &Tag::NEMOCHONK,
        }
    }

    /// Texts that stay a client's own words, besides the added tokens.
    pub(super) fn literals(self) -> &'static [&'static str] {
        match self {
            Self::Qwen4 | Self::NemoChonk => &[],
            Self::Glimmer => &GLIMMER_LITERALS,
        }
    }

    /// How it takes pictures, if it does.
    pub(super) fn picture_format(self) -> Option<PictureFormat> {
        match self {
            Self::Qwen4 => Some(PictureFormat {
                processor: Processor::Qwen4,
                pad: "<|image_pad|>",
                before: None,
                row_break: None,
                after: None,
            }),
            Self::Glimmer => Some(PictureFormat {
                processor: Processor::Glimmer,
                pad: "<|patch|>",
                before: Some("<|image_start|>"),
                row_break: None,
                after: Some("<|image_end|>"),
            }),
            Self::NemoChonk => Some(PictureFormat {
                processor: Processor::NemoChonk,
                pad: "[IMG]",
                before: None,
                row_break: Some("[IMG_BREAK]"),
                after: Some("[IMG_END]"),
            }),
        }
    }

    /// Names no tool can have.
    pub(super) fn recipients(self) -> &'static [&'static str] {
        match self {
            Self::Qwen4 | Self::NemoChonk => &[],
            Self::Glimmer => &GLIMMER_RECIPIENTS,
        }
    }

    /// Whether the template names a tool's result by the call it answers.
    pub(super) fn results_name_their_call(self) -> bool {
        match self {
            Self::Qwen4 | Self::NemoChonk => false,
            Self::Glimmer => true,
        }
    }

    /// The template's name for an effort a client may ask for. Muse Glimmer's
    /// and NemoChonk's have none for `none`.
    pub(super) fn effort_name(self, effort: &str) -> Option<&'static str> {
        match (self, effort) {
            (_, "none" | "off") => Some("none"),
            (_, "minimal" | "low") => Some("low"),
            (Self::Glimmer, "medium") => Some("medium"),
            (_, "medium" | "high") => Some("high"),
            (Self::NemoChonk, "xhigh" | "max") => Some("max"),
            (_, "xhigh" | "max") => Some("xhigh"),
            _ => None,
        }
    }
}
