//! Parakeet ASR model (Conformer + RNNT/TDT/CTC).
//!
//! The submodules are private. This module re-exports the supported public
//! API; everything else is an implementation detail.

mod alignment;
mod attention;
mod audio;
mod cache;
mod conformer;
mod ctc;
mod model;
mod rnnt;
mod tokenizer;

// Transcription output, and the sentence-splitting rules that shape it.
pub use alignment::{AlignedResult, AlignedSentence, AlignedToken, SentenceConfig};
// Helpers for callers that drive their own chunking (for example over
// `AudioReader`): stitch overlapping chunk results together, then regroup
// the merged tokens into sentences.
pub use alignment::{
    merge_longest_common_subsequence, merge_longest_contiguous, sentences_to_result,
    tokens_to_sentences,
};
// Audio input: decode and resample files, stream them in chunks, and compute
// the log-mel features that `ParakeetModel::generate` consumes.
pub use audio::{AudioReader, PreprocessArgs, get_logmel, load_audio};
// Validated chunk sizing in samples, shared by `ParakeetModel::transcribe`
// and callers that chunk audio themselves (the CLI's `--stream` mode).
pub use model::{ChunkWindow, chunk_window};
// Decoding strategy selection.
pub use model::{Beam, Decoding, DecodingConfig, Greedy};
// Model loading and inference. The architecture-specific types are the
// payloads of `ParakeetModel`'s variants; they are opaque.
pub use model::{
    ParakeetCtc, ParakeetModel, ParakeetRnnt, ParakeetTdt, ParakeetTdtCtc, StreamingParakeet,
    from_config_value,
};
