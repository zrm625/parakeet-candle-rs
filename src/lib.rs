//! Parakeet speech recognition (NVIDIA NeMo Conformer with TDT, RNNT or CTC
//! decoding) on [Candle](https://github.com/huggingface/candle).
//!
//! The public API lives in [`parakeet`]:
//!
//! - [`from_config_value`](parakeet::from_config_value) loads a
//!   [`ParakeetModel`](parakeet::ParakeetModel) from a NeMo `config.json`,
//!   read with [`parse_config`](parakeet::parse_config), and its safetensors
//!   weights.
//! - [`ParakeetModel::transcribe`](parakeet::ParakeetModel::transcribe)
//!   transcribes an audio file held in memory, optionally in overlapping
//!   windows described by [`Chunking`](parakeet::Chunking).
//! - [`ParakeetModel::transcribe_file_streaming`](parakeet::ParakeetModel::transcribe_file_streaming)
//!   reads a long file incrementally and reports tokens as they become final.
//! - [`ParakeetModel::generate`](parakeet::ParakeetModel::generate) decodes
//!   log-mel features from [`get_logmel`](parakeet::get_logmel).
//! - [`ParakeetModel::stream`](parakeet::ParakeetModel::stream) returns a
//!   [`StreamingParakeet`](parakeet::StreamingParakeet) for incremental
//!   transcription with a rotating encoder cache.
//!
//! # Logging
//!
//! The crate never writes to stdout or stderr. Decoders report their
//! internals through the [`log`](https://docs.rs/log) crate: beam search
//! summaries at `debug` level, and each greedy TDT step at `trace` level.
//! Install a logger such as `env_logger` to see them.
//!
//! # Example
//!
//! This example uses `candle-core` under the name `candle`, as this crate's
//! `Cargo.toml` does: `candle = { package = "candle-core", version = "0.11" }`.
//!
//! ```no_run
//! use candle::{DType, Device};
//! use candle_nn::VarBuilder;
//! use parakeet_candle_rs::parakeet::{
//!     Chunking, DecodingConfig, UndecodablePackets, from_config_value, parse_config,
//! };
//!
//! # fn main() -> anyhow::Result<()> {
//! let device = Device::Cpu;
//! let config = parse_config(&std::fs::read_to_string("config.json")?)?;
//! // SAFETY: the weights file is not modified while it is memory-mapped.
//! let vb = unsafe {
//!     VarBuilder::from_mmaped_safetensors(&["model.safetensors"], DType::F32, &device)?
//! };
//! let model = from_config_value(config, vb)?;
//!
//! let result = model.transcribe(
//!     std::path::Path::new("speech.wav"),
//!     &DecodingConfig::default(),
//!     Some(Chunking::new(60.0, 15.0)?), // 60 s windows, 15 s overlap
//!     UndecodablePackets::Fail,          // a damaged packet is an error
//! )?;
//! println!("{}", result.text());
//! for sentence in result.sentences() {
//!     println!("[{:.2}-{:.2}] {}", sentence.start(), sentence.end(), sentence.text());
//! }
//! # Ok(())
//! # }
//! ```

pub mod parakeet;
