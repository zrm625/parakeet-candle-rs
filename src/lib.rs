//! Parakeet speech recognition (NVIDIA NeMo Conformer with TDT, RNNT or CTC
//! decoding) on [Candle](https://github.com/huggingface/candle).
//!
//! The public API lives in [`parakeet`]:
//!
//! - [`from_config_value`](parakeet::from_config_value) loads a
//!   [`ParakeetModel`](parakeet::ParakeetModel) from a NeMo `config.json` and
//!   its safetensors weights.
//! - [`ParakeetModel::transcribe`](parakeet::ParakeetModel::transcribe)
//!   transcribes an audio file, with optional chunking for long inputs.
//! - [`load_audio`](parakeet::load_audio), [`AudioReader`](parakeet::AudioReader)
//!   and [`get_logmel`](parakeet::get_logmel) prepare audio for
//!   [`ParakeetModel::generate`](parakeet::ParakeetModel::generate) when you
//!   drive chunking yourself.
//! - [`ParakeetModel::transcribe_stream`](parakeet::ParakeetModel::transcribe_stream)
//!   returns a [`StreamingParakeet`](parakeet::StreamingParakeet) for
//!   incremental transcription with a rotating encoder cache.
//!
//! # Example
//!
//! This example uses `candle-core` under the name `candle`, as this crate's
//! `Cargo.toml` does: `candle = { package = "candle-core", version = "0.11" }`.
//!
//! ```no_run
//! use candle::{DType, Device};
//! use candle_nn::VarBuilder;
//! use parakeet_candle::parakeet::{DecodingConfig, from_config_value};
//!
//! # fn main() -> anyhow::Result<()> {
//! let device = Device::Cpu;
//! let config: serde_json::Value =
//!     serde_json::from_reader(std::fs::File::open("config.json")?)?;
//! // SAFETY: the weights file is not modified while it is memory-mapped.
//! let vb = unsafe {
//!     VarBuilder::from_mmaped_safetensors(&["model.safetensors"], DType::F32, &device)?
//! };
//! let mut model = from_config_value(config, vb)?;
//!
//! let result = model.transcribe(
//!     std::path::Path::new("speech.wav"),
//!     &DecodingConfig::default(),
//!     None, // no chunking
//!     15.0, // overlap in seconds; used only when chunking
//!     None, // no progress callback
//! )?;
//! println!("{}", result.text);
//! for sentence in &result.sentences {
//!     println!("[{:.2}-{:.2}] {}", sentence.start, sentence.end, sentence.text);
//! }
//! # Ok(())
//! # }
//! ```

pub mod parakeet;
