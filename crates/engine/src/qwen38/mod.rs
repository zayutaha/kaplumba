//! Isolated Qwen3.8-Flash-Next support.
//!
//! This backend deliberately does not widen Gemma-specific model validation or
//! change the existing Gemma sampler defaults.

pub mod config;
pub mod reference;
pub mod sampling;
pub mod speculative;
pub mod tokenizer;
