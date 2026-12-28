//! The inference engine: decoding of one sequence, greedy or sampled, and with
//! a draft several tokens a step. Future role: scheduler.

pub mod decode;
pub mod picture;
mod prefix;
mod sampler;
mod speculation;
