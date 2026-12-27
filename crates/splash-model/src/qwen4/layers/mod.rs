//! The layers' mixers, their MoE block, the mixes ahead of both and the n-gram
//! embedding of one layer.

mod attention;
mod gdn;
mod hyper;
mod moe;
mod ple;

pub use attention::{AttentionLayer, AttentionLayerScratch};
pub use gdn::{GdnLayer, GdnScratch};
pub use hyper::{MixLayer, MixScratch, Residual};
pub use moe::MoeLayer;
pub use ple::{PleLayer, PleScratch};

use splash_metal::Buffer;

/// The bf16 rows a mixer reads.
#[derive(Clone, Copy, Debug)]
pub struct MixerInput<'a> {
    pub rows: &'a Buffer,
    /// Whether the table of the mixer's scratch holds them already, for the
    /// projection that reads them first ([`GdnLayer::input_table`],
    /// [`AttentionLayer::input_table`]).
    pub tabulated: bool,
}

impl<'a> From<&'a Buffer> for MixerInput<'a> {
    fn from(rows: &'a Buffer) -> Self {
        Self {
            rows,
            tabulated: false,
        }
    }
}
