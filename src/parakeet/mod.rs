//! Parakeet ASR model (Conformer encoder + TDT/RNNT/CTC decoder).
//!
//! The submodules are private. This module re-exports the supported public
//! API; everything else is an implementation detail.

mod alignment;
mod attention;
mod audio;
mod cache;
mod chunking;
mod conformer;
mod ctc;
mod decoder;
mod linear;
mod model;
mod rnnt;
mod streaming;
mod tdt;
mod tokenizer;
mod weights;
mod words;

// Transcription output, and the sentence-splitting rules that shape it.
pub use alignment::{AlignedResult, AlignedSentence, AlignedToken, SentenceConfig};
// Audio input: decode and resample files, stream them in chunks, and compute
// the log-mel features that `ParakeetModel::generate` consumes.
pub use audio::{AudioReader, PreprocessArgs, UndecodablePackets, get_logmel, load_audio};
// Long-audio transcription in overlapping windows.
pub use chunking::{ChunkProgress, Chunking};
// Decoding strategy selection.
pub use model::{Decoding, DecodingConfig, Greedy, NBestRescorer, RnntBeamConfig};
pub use tdt::Beam;
pub use words::ExpectedWords;
// Model loading and inference.
pub use linear::{QuantCache, QuantRecorder, WeightFormat, with_quant_cache, with_quant_recorder};
pub use model::{
    Architecture, ParakeetModel, from_config_value, from_config_value_with_format, parse_config,
};
// Incremental transcription with an encoder cache.
pub use streaming::{StreamingAttention, StreamingConfig, StreamingOutput, StreamingParakeet};
pub use weights::{load_safetensors, validate_safetensors_shard};
