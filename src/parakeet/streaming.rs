//! Incremental transcription with a rotating encoder cache.

use candle::Result;

use crate::parakeet::alignment::{AlignedResult, AlignedToken, into_sentences};
use crate::parakeet::audio::get_logmel;
use crate::parakeet::cache::RotatingConformerCache;
use crate::parakeet::conformer::LocalContext;
use crate::parakeet::decoder::{DecoderState, decode_last_window, decode_window};
use crate::parakeet::model::{DecodingConfig, ParakeetModel};

/// Settings for [`ParakeetModel::stream`]. Context sizes are in encoder
/// frames, after subsampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingConfig {
    /// Frames of past context kept in the encoder cache.
    pub left_context: usize,
    /// Frames of lookahead per depth step.
    pub right_context: usize,
    /// Lookahead steps. The last `right_context * depth` frames of each
    /// window are decoded as a draft and re-decoded when more audio arrives.
    ///
    /// The same number of frames before the draft are encoded again by the
    /// next window too, as context only, before the cache keeps them. A
    /// frame's cached keys and values then come from a window with at least
    /// `2 * right_context * depth` frames after it instead of
    /// `right_context * depth`. The models are trained on whole utterances,
    /// and caching frames encoded with less right context than that loses
    /// most of the words of some utterances.
    pub depth: usize,
    pub attention: StreamingAttention,
}

/// Which attention window the encoder uses while streaming.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StreamingAttention {
    /// Restrict relative-position attention to
    /// `left_context`/`right_context` frames.
    #[default]
    Local,
    /// Keep the attention the model was configured with.
    ModelDefault,
}

/// Which tokens a [quality stream](ParakeetModel::stream_quality) decodes
/// before the end of the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingOutput {
    /// Include a provisional transcript of the lookahead in each update.
    WithDrafts,
    /// Skip provisional decoding. Updates contain only finalized tokens.
    FinalOnly,
}

impl ParakeetModel {
    /// Starts a stream that trades later updates for more context.
    ///
    /// The stream processes one second of audio at a time regardless of how
    /// the caller splits it. It uses local attention with 128 past frames,
    /// 24 future frames, and depth 1. For TDT 0.6B v3, 24 frames represent
    /// 1.92 seconds. The first update can contain drafts, but no final tokens.
    /// Use [`Self::stream`] for updates on every call or to set the context.
    ///
    /// Call [`StreamingParakeet::finalize`] to decode the remaining audio,
    /// including a partial second. Both output modes finalize the same frames.
    pub fn stream_quality(
        &self,
        decoding: DecodingConfig,
        output: StreamingOutput,
    ) -> Result<StreamingParakeet<'_>> {
        let config = StreamingConfig {
            left_context: 128,
            right_context: 24,
            depth: 1,
            attention: StreamingAttention::Local,
        };
        let mut stream = self.stream(config, decoding)?;
        stream.samples_until_update = Some(self.sample_rate());
        stream.output = output;
        Ok(stream)
    }
}

/// Incremental transcription session that borrows a [`ParakeetModel`].
///
/// Feed audio with [`add_audio`](Self::add_audio), read the current text
/// with [`result`](Self::result), and call [`finalize`](Self::finalize) at
/// the end of the stream to decode the rest and get the final transcript.
/// `finalize` consumes the session. The model is not modified.
#[derive(Debug)]
pub struct StreamingParakeet<'a> {
    model: &'a ParakeetModel,
    cache: Vec<RotatingConformerCache>,
    /// Raw samples waiting for the next update or a complete hop.
    audio_buffer: Vec<f32>,
    /// For one-second updates, count new samples independently of the
    /// residual samples in `audio_buffer` when a hop doesn't divide a second.
    samples_until_update: Option<usize>,
    output: StreamingOutput,
    /// Samples passed to `add_audio` so far.
    received: usize,
    /// Raw audio samples for the carryover mel region (re-encoded with new context).
    audio_carryover: Vec<f32>,
    /// Leading mel frames of the next chunk that come from `audio_carryover`
    /// only as left context for the STFT, and are not re-encoded.
    carryover_skip: usize,
    /// Decoder state at the end of the finalized tokens.
    state: DecoderState,
    finalized_tokens: Vec<AlignedToken>,
    draft_tokens: Vec<AlignedToken>,
    /// Encoder frames already decoded into `finalized_tokens`.
    committed_frames: usize,
    /// The first encoder frame of the next window: the cache holds the
    /// frames before it.
    window_start: usize,
    /// Encoder frames at the end of each window that are only drafted.
    lookahead: usize,
    /// Encoder frames at the end of each window that the next window
    /// encodes again: the lookahead and as many finalized frames before it.
    /// The cache's drop size, which keeps it out of the cache.
    reencoded: usize,
    attention_override: Option<LocalContext>,
    decoding_config: DecodingConfig,
}

impl<'a> StreamingParakeet<'a> {
    pub(crate) fn new(
        model: &'a ParakeetModel,
        config: StreamingConfig,
        decoding_config: DecodingConfig,
    ) -> Result<Self> {
        let lookahead = config
            .right_context
            .checked_mul(config.depth)
            .ok_or_else(|| {
                candle::Error::Msg(format!(
                    "streaming lookahead overflows: right_context {} * depth {}",
                    config.right_context, config.depth
                ))
            })?;
        let attention_override = match config.attention {
            StreamingAttention::Local => Some(LocalContext {
                left: config.left_context,
                right: config.right_context,
            }),
            StreamingAttention::ModelDefault => None,
        };
        // The next window encodes the lookahead again, and as many finalized
        // frames before it; the cache leaves both out.
        let reencoded = lookahead.checked_mul(2).ok_or_else(|| {
            candle::Error::Msg(format!("streaming lookahead {lookahead} overflows"))
        })?;
        let cache = (0..model.encoder.num_layers())
            .map(|_| RotatingConformerCache::new(config.left_context, reencoded))
            .collect();
        Ok(Self {
            model,
            cache,
            audio_buffer: Vec::new(),
            samples_until_update: None,
            output: StreamingOutput::WithDrafts,
            received: 0,
            audio_carryover: Vec::new(),
            carryover_skip: 0,
            state: DecoderState::default(),
            finalized_tokens: Vec::new(),
            draft_tokens: Vec::new(),
            committed_frames: 0,
            window_start: 0,
            lookahead,
            reencoded,
            attention_override,
            decoding_config,
        })
    }

    /// Appends `audio` and decodes whole encoder frames. A
    /// [quality stream](ParakeetModel::stream_quality) updates once per
    /// complete second. Any remainder waits for the next call or for
    /// [`finalize`](Self::finalize).
    ///
    /// `audio` must be mono `f32` samples at the model's
    /// [`sample_rate`](ParakeetModel::sample_rate), continuing the samples
    /// passed before. Mix multichannel audio down and resample it first;
    /// [`AudioReader`](crate::parakeet::AudioReader) does both for files.
    /// Audio at another rate gives a wrong transcript without an error.
    pub fn add_audio(&mut self, mut audio: &[f32]) -> Result<()> {
        self.received = self.received.saturating_add(audio.len());
        let Some(mut remaining) = self.samples_until_update else {
            self.audio_buffer.extend_from_slice(audio);
            return self.decode_pending(Pending::KeepLookahead);
        };
        while let Some((batch, tail)) = audio.split_at_checked(remaining) {
            self.audio_buffer.extend_from_slice(batch);
            self.decode_pending(Pending::KeepLookahead)?;
            remaining = self.model.sample_rate();
            audio = tail;
        }
        self.audio_buffer.extend_from_slice(audio);
        self.samples_until_update = Some(remaining - audio.len());
        Ok(())
    }

    /// The finalized tokens followed by the current draft, if requested.
    pub fn result(&self) -> AlignedResult {
        let tokens = self
            .finalized_tokens
            .iter()
            .chain(&self.draft_tokens)
            .cloned();
        AlignedResult::new(into_sentences(tokens, &self.decoding_config.sentence))
    }

    /// Ends the stream and returns the final transcript.
    ///
    /// Decodes all pending audio: the samples that don't fill a hop, the
    /// mel frames that don't fill an encoder frame, and the lookahead
    /// frames, which are encoded again with the rest of the audio and
    /// decoded as final instead of keeping their draft tokens.
    ///
    /// A stream with less than one hop of audio in total, including an
    /// empty stream, gives an empty result without running the model, as
    /// [`ParakeetModel::transcribe`] does for such a file.
    pub fn finalize(mut self) -> Result<AlignedResult> {
        if self.received >= self.model.preprocessor.hop_length() {
            self.decode_pending(Pending::Flush)?;
        }
        let tokens = self.finalized_tokens.into_iter().chain(self.draft_tokens);
        Ok(AlignedResult::new(into_sentences(
            tokens,
            &self.decoding_config.sentence,
        )))
    }

    /// The number of tokens that later audio can no longer change.
    ///
    /// For CTC this excludes the last token decoded so far, even when its
    /// frames are final, because the next token's start decides its end.
    pub fn finalized_count(&self) -> usize {
        self.finalized_tokens.len()
    }

    fn decode_pending(&mut self, pending: Pending) -> Result<()> {
        let pre = &self.model.preprocessor;
        let subsampling = self.model.subsampling_factor;
        let flush = pending == Pending::Flush;

        let hop = pre.hop_length();
        let usable = if flush {
            self.audio_buffer.len()
        } else {
            self.audio_buffer.len() / hop * hop
        };
        // A flush still has the carried-over lookahead and leftover frames.
        if usable == 0 && (!flush || self.audio_carryover.is_empty()) {
            return Ok(());
        }

        // Normalize the carryover and new audio together to avoid a discontinuity at the chunk boundary.
        let mut full_audio = std::mem::take(&mut self.audio_carryover);
        full_audio.extend_from_slice(&self.audio_buffer[..usable]);
        self.audio_buffer.drain(0..usable);

        // While the entire first window fits in the lookahead, the encoder
        // would populate neither the cache nor any finalized features.
        if !flush
            && self.output == StreamingOutput::FinalOnly
            && full_audio.len() / hop / subsampling <= self.lookahead
        {
            self.audio_carryover = full_audio;
            return Ok(());
        }

        // Drop the mel frames that only exist to give the carryover frames
        // real audio on their left (see below).
        let mel = get_logmel(&full_audio, pre, &self.model.device)?;
        let skip = self.carryover_skip.min(mel.dims3()?.1);
        let mel = mel.narrow(1, skip, mel.dims3()?.1 - skip)?;
        let total_mel = mel.dims3()?.1;
        // At the end of the stream the last, partial encoder frame is
        // encoded too, as offline decoding does.
        let usable_mel = if flush {
            total_mel
        } else {
            (total_mel / subsampling) * subsampling
        };
        if usable_mel == 0 {
            self.audio_carryover = full_audio;
            return Ok(());
        }
        let mel_in = mel.narrow(1, 0, usable_mel)?;

        let (features, lengths) = self.model.encoder.forward_with_cache(
            &mel_in,
            &mut self.cache,
            self.attention_override,
        )?;

        let length = lengths.to_vec1::<i64>()?[0] as usize;
        if length == 0 {
            self.audio_carryover = full_audio;
            return Ok(());
        }

        let frames = WindowFrames::plan(
            self.window_start,
            self.committed_frames,
            length,
            self.lookahead,
            self.reencoded,
            pending,
        );
        if !flush {
            let leftover_mel = total_mel - length * subsampling;
            let keep_mel = (frames.end - frames.next_start) * subsampling + leftover_mel;

            // Re-encode the last `keep_mel` frames next time. Mel frame `t`
            // of `full_audio` reads no samples before `t * hop - n_fft / 2`, so
            // keep enough whole hops before the first kept frame for it to
            // see real audio instead of padding, and skip those frames next
            // time. Whole hops keep the recomputed frames on the same sample
            // grid.
            let first_kept = skip + total_mel - keep_mel;
            let start_frame = first_kept.saturating_sub((pre.n_fft() / 2).div_ceil(hop));
            self.audio_carryover = full_audio[start_frame * hop..].to_vec();
            self.carryover_skip = first_kept - start_frame;
            self.window_start = frames.next_start;
        }

        let finalized_length = frames.draft - frames.committed;
        let decoder = self.model.decoder.as_ref();
        let config = &self.decoding_config;
        let finalized_features =
            features.narrow(1, frames.committed - frames.start, finalized_length)?;
        let (mut finalized, mut draft) = if flush {
            // A flush keeps no lookahead, so the draft is empty.
            let finalized = decode_last_window(decoder, &finalized_features, &self.state, config)?;
            (finalized, Vec::new())
        } else {
            let (finalized, mut state) =
                decode_window(decoder, &finalized_features, &self.state, config)?;
            if finalized.is_empty() {
                state.forget_last_token();
            }
            let draft = match self.output {
                StreamingOutput::WithDrafts => {
                    // The draft includes any token the decoder keeps open
                    // after the finalized frames, without changing the state.
                    let draft_features = features.narrow(
                        1,
                        frames.draft - frames.start,
                        frames.end - frames.draft,
                    )?;
                    decode_last_window(decoder, &draft_features, &state, config)?
                }
                StreamingOutput::FinalOnly => Vec::new(),
            };
            self.state = state;
            (finalized, draft)
        };

        // The decoder times tokens from the first frame it sees, which is the
        // first frame not yet committed. Shift them to stream time.
        let frame_secs = (subsampling * hop) as f64 / pre.sample_rate() as f64;
        shift_tokens(&mut finalized, self.committed_frames as f64 * frame_secs);
        shift_tokens(
            &mut draft,
            (self.committed_frames + finalized_length) as f64 * frame_secs,
        );
        self.committed_frames += finalized_length;
        self.finalized_tokens.extend(finalized);
        self.draft_tokens = draft;
        Ok(())
    }
}

/// The encoder frames of one streaming window, as frame indices from the
/// start of the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WindowFrames {
    /// The first frame the window encodes. Frames from here to `committed`
    /// were decoded as final by earlier windows and are encoded again only
    /// as context.
    start: usize,
    /// The first frame this window decodes. Frames from here to `draft` are
    /// final.
    committed: usize,
    /// The first frame decoded as a draft. Frames from here to `end` are
    /// decoded again by the next window.
    draft: usize,
    /// The end of the window.
    end: usize,
    /// The first frame of the next window. The cache keeps the frames
    /// before it, so this must match the drop size of the cache.
    next_start: usize,
}

impl WindowFrames {
    /// Plans a window of `length` frames that starts at `start` when frames
    /// before `committed` are final. Unless the stream ends, the last
    /// `lookahead` frames are a draft, and the next window encodes the last
    /// `reencoded` frames again.
    fn plan(
        start: usize,
        committed: usize,
        length: usize,
        lookahead: usize,
        reencoded: usize,
        pending: Pending,
    ) -> Self {
        let end = start + length;
        let (draft, next_start) = match pending {
            Pending::Flush => (end, end),
            Pending::KeepLookahead => (
                end.saturating_sub(lookahead).max(committed),
                end.saturating_sub(reencoded).max(start),
            ),
        };
        Self {
            start,
            committed,
            draft,
            end,
            next_start,
        }
    }
}

/// What [`StreamingParakeet::decode_pending`] does with the end of the
/// buffered audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pending {
    /// Leave the samples and mel frames that don't fill an encoder frame
    /// for later, and decode the lookahead frames as a draft.
    KeepLookahead,
    /// The stream has ended: decode everything as final.
    Flush,
}

fn shift_tokens(tokens: &mut [AlignedToken], secs: f64) {
    for token in tokens {
        token.shift(secs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The next window starts `reencoded` frames before the end, so frames
    /// committed by this window are encoded again with more audio after
    /// them before the cache keeps them.
    #[test]
    fn next_window_encodes_finalized_frames_again() {
        // Frames 10..26 were final before; 26..32 become final; 32..48 are
        // the draft. The next window starts at 16, not at the draft.
        let frames = WindowFrames::plan(10, 26, 38, 16, 32, Pending::KeepLookahead);
        assert_eq!(
            frames,
            WindowFrames {
                start: 10,
                committed: 26,
                draft: 32,
                end: 48,
                next_start: 16,
            }
        );
    }

    #[test]
    fn short_windows_keep_their_start_and_commit_nothing() {
        // At the start of a stream, before a window is longer than the
        // lookahead, nothing is final and the next window starts at 0.
        let frames = WindowFrames::plan(0, 0, 6, 16, 32, Pending::KeepLookahead);
        assert_eq!((frames.draft, frames.next_start), (0, 0));
        // Once frames are final, a window that ends inside the lookahead of
        // the last one commits nothing more.
        let frames = WindowFrames::plan(10, 26, 20, 16, 32, Pending::KeepLookahead);
        assert_eq!((frames.draft, frames.next_start), (26, 10));
    }

    #[test]
    fn flush_finalizes_the_whole_window() {
        let frames = WindowFrames::plan(10, 26, 38, 16, 32, Pending::Flush);
        assert_eq!((frames.draft, frames.end, frames.next_start), (48, 48, 48));
    }
}
