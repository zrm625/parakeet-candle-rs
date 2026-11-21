//! Long-audio transcription: decode overlapping windows and merge their
//! tokens.
//!
//! [`ChunkMerger`] owns the part every caller shares: shift a window's tokens
//! to absolute time, merge them with the tokens so far, and track which
//! tokens can no longer change. The two loops differ only in how they read
//! windows and when they stop, and they keep the exact boundary rules of the
//! two paths they replaced.

use candle::Result;

use crate::parakeet::alignment::{
    AlignedResult, AlignedToken, SentenceConfig, merge_overlapping, sentences_to_result,
    tokens_to_sentences,
};
use crate::parakeet::audio::AudioReader;

/// Window and overlap lengths for chunked transcription, in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chunking {
    chunk_secs: f64,
    overlap_secs: f64,
}

impl Chunking {
    /// Fails unless both durations are finite, `chunk_secs > 0`,
    /// `overlap_secs >= 0` and `overlap_secs < chunk_secs`.
    pub fn new(chunk_secs: f64, overlap_secs: f64) -> Result<Self> {
        if !chunk_secs.is_finite() || chunk_secs <= 0.0 {
            return Err(candle::Error::Msg(format!(
                "chunk duration must be a positive number of seconds, got {chunk_secs}"
            )));
        }
        if !overlap_secs.is_finite() || overlap_secs < 0.0 {
            return Err(candle::Error::Msg(format!(
                "overlap duration must be a non-negative number of seconds, got {overlap_secs}"
            )));
        }
        if overlap_secs >= chunk_secs {
            return Err(overlap_error(chunk_secs, overlap_secs));
        }
        Ok(Self {
            chunk_secs,
            overlap_secs,
        })
    }

    pub fn chunk_secs(&self) -> f64 {
        self.chunk_secs
    }

    pub fn overlap_secs(&self) -> f64 {
        self.overlap_secs
    }

    /// Converts to sample counts at `sample_rate`.
    ///
    /// Fails if a duration does not fit in a `usize` sample count, if the
    /// chunk is shorter than one `hop_length` (it would never reach the
    /// model), or if the overlap is not shorter than the chunk once both are
    /// truncated to whole samples (a zero advance would decode the same
    /// window forever).
    pub(crate) fn window(&self, sample_rate: usize, hop_length: usize) -> Result<WindowSamples> {
        let to_samples = |name: &str, secs: f64| -> Result<usize> {
            let samples = secs * sample_rate as f64;
            if !samples.is_finite() || samples >= usize::MAX as f64 {
                return Err(candle::Error::Msg(format!(
                    "{name} duration ({secs}s) is too large to convert to samples at {sample_rate} Hz"
                )));
            }
            Ok(samples as usize)
        };
        let chunk = to_samples("chunk", self.chunk_secs)?;
        let overlap = to_samples("overlap", self.overlap_secs)?;
        if chunk < hop_length {
            return Err(candle::Error::Msg(format!(
                "chunk duration ({}s) is {chunk} samples, shorter than one \
                 {hop_length}-sample hop at {sample_rate} Hz",
                self.chunk_secs
            )));
        }
        if overlap >= chunk {
            return Err(candle::Error::Msg(format!(
                "overlap duration ({}s) must be shorter than chunk duration ({}s) \
                 after conversion to samples at {sample_rate} Hz ({overlap} >= {chunk})",
                self.overlap_secs, self.chunk_secs
            )));
        }
        Ok(WindowSamples {
            chunking: *self,
            sample_rate,
            hop_length,
            chunk,
            advance: chunk - overlap,
        })
    }
}

fn overlap_error(chunk_secs: f64, overlap_secs: f64) -> candle::Error {
    candle::Error::Msg(format!(
        "overlap duration ({overlap_secs}s) must be shorter than chunk duration ({chunk_secs}s)"
    ))
}

/// A [`Chunking`] validated against a sample rate and hop, in samples; see
/// [`Chunking::window`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WindowSamples {
    chunking: Chunking,
    sample_rate: usize,
    hop_length: usize,
    chunk: usize,
    advance: usize,
}

/// Progress of a streaming chunked transcription.
#[derive(Debug)]
pub struct ChunkProgress<'a> {
    /// Seconds of audio read so far.
    pub processed_secs: f64,
    /// Tokens that start before the next window's overlap and have not been
    /// reported yet, in order. They are suitable for progressive display,
    /// but a later merge can still revise them in rare cases. The returned
    /// [`AlignedResult`] is the authoritative transcript. On the last call,
    /// every remaining token.
    pub new_tokens: &'a [AlignedToken],
    /// Total merged tokens so far.
    pub total_tokens: usize,
    /// `true` on the last call.
    pub done: bool,
}

struct ChunkMerger {
    window: WindowSamples,
    tokens: Vec<AlignedToken>,
    emitted: usize,
}

impl ChunkMerger {
    fn new(window: WindowSamples) -> Self {
        Self {
            window,
            tokens: Vec::new(),
            emitted: 0,
        }
    }

    fn secs(&self, samples: usize) -> f64 {
        samples as f64 / self.window.sample_rate as f64
    }

    /// Adds the result for the window that starts at `offset` samples.
    fn push(&mut self, offset: usize, mut window: AlignedResult) {
        let offset_secs = self.secs(offset);
        for sentence in window.sentences.iter_mut() {
            for token in sentence.tokens.iter_mut() {
                token.start += offset_secs;
                token.end = token.start + token.duration;
            }
        }
        let window_tokens = window.tokens();
        self.tokens = if self.tokens.is_empty() {
            window_tokens
        } else {
            merge_overlapping(
                &self.tokens,
                &window_tokens,
                self.window.chunking.overlap_secs,
            )
        };
    }

    /// Tokens that start before the next window's overlap, which begins
    /// `chunk - overlap` seconds after the window at `offset`, and have not
    /// been returned yet.
    fn take_stable(&mut self, offset: usize) -> &[AlignedToken] {
        let chunking = self.window.chunking;
        let boundary = self.secs(offset) + chunking.chunk_secs - chunking.overlap_secs;
        let stable = self
            .tokens
            .iter()
            .position(|t| t.start >= boundary)
            .unwrap_or(self.tokens.len());
        let start = self.emitted.min(stable);
        self.emitted = self.emitted.max(stable);
        &self.tokens[start..stable]
    }

    fn take_rest(&mut self) -> &[AlignedToken] {
        let start = self.emitted.min(self.tokens.len());
        self.emitted = self.tokens.len();
        &self.tokens[start..]
    }

    fn finish(self, sentence: &SentenceConfig) -> AlignedResult {
        sentences_to_result(&tokens_to_sentences(&self.tokens, sentence))
    }
}

/// Transcribes in-memory audio in overlapping windows.
///
/// Audio no longer than one window is decoded in a single pass. Otherwise
/// windows start every `advance` samples, the loop stops at the window that
/// reaches the end, and a final window shorter than one hop is skipped.
pub(crate) fn transcribe_slice(
    audio: &[f32],
    window: WindowSamples,
    sentence: &SentenceConfig,
    mut generate: impl FnMut(&[f32]) -> Result<AlignedResult>,
) -> Result<AlignedResult> {
    if audio.len() as f64 / window.sample_rate as f64 <= window.chunking.chunk_secs {
        return generate(audio);
    }

    let mut merger = ChunkMerger::new(window);
    let mut start = 0usize;
    while start < audio.len() {
        let end = (start + window.chunk).min(audio.len());
        if end - start < window.hop_length {
            break;
        }
        merger.push(start, generate(&audio[start..end])?);
        if end == audio.len() {
            break;
        }
        start += window.advance;
    }
    Ok(merger.finish(sentence))
}

/// A source of samples read incrementally, such as [`AudioReader`].
pub(crate) trait SampleSource {
    /// Reads up to `n` samples; an empty result means end of input.
    fn read_chunk(&mut self, n: usize) -> Result<Vec<f32>>;
    fn position_secs(&self) -> f64;
}

impl SampleSource for AudioReader {
    fn read_chunk(&mut self, n: usize) -> Result<Vec<f32>> {
        AudioReader::read_chunk(self, n)
    }

    fn position_secs(&self) -> f64 {
        AudioReader::position_secs(self)
    }
}

/// Transcribes audio read incrementally from `source`, holding at most one
/// window in memory.
///
/// A window is the last one when it is shorter than a full chunk, so input
/// that ends exactly on a window boundary also decodes the overlap-only
/// tail. A window shorter than one hop stops the loop without decoding.
/// `on_progress` receives newly stable tokens after each window and the
/// remaining tokens at the end. An error from it stops transcription.
pub(crate) fn transcribe_source(
    source: &mut impl SampleSource,
    window: WindowSamples,
    sentence: &SentenceConfig,
    mut generate: impl FnMut(&[f32]) -> Result<AlignedResult>,
    mut on_progress: impl FnMut(ChunkProgress<'_>) -> Result<()>,
) -> Result<AlignedResult> {
    let mut merger = ChunkMerger::new(window);
    let mut offset = 0usize;
    let mut leftover: Vec<f32> = Vec::new();

    loop {
        let mut chunk = std::mem::take(&mut leftover);
        let needed = window.chunk.saturating_sub(chunk.len());
        if needed > 0 {
            let new = source.read_chunk(needed)?;
            if new.is_empty() && chunk.is_empty() {
                break;
            }
            chunk.extend_from_slice(&new);
        }
        if chunk.len() < window.hop_length {
            break;
        }

        merger.push(offset, generate(&chunk)?);
        let total_tokens = merger.tokens.len();
        on_progress(ChunkProgress {
            processed_secs: source.position_secs(),
            new_tokens: merger.take_stable(offset),
            total_tokens,
            done: false,
        })?;

        if chunk.len() < window.chunk {
            break;
        }
        offset += window.advance;
        if window.advance < chunk.len() {
            leftover = chunk[window.advance..].to_vec();
        }
    }

    let total_tokens = merger.tokens.len();
    on_progress(ChunkProgress {
        processed_secs: source.position_secs(),
        new_tokens: merger.take_rest(),
        total_tokens,
        done: true,
    })?;
    Ok(merger.finish(sentence))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::alignment::AlignedSentence;

    const SR: usize = 100;
    const HOP: usize = 2;

    /// Emits one token per second of the window, with id = absolute second,
    /// using each sample's value as its absolute index.
    fn fake_generate(samples: &[f32]) -> Result<AlignedResult> {
        let tokens: Vec<AlignedToken> = samples
            .iter()
            .enumerate()
            .filter(|(_, s)| (**s as usize).is_multiple_of(SR))
            .map(|(i, s)| {
                let id = *s as usize / SR;
                AlignedToken::new(id, format!(" t{id}"), i as f64 / SR as f64, 0.5, 1.0)
            })
            .collect();
        if tokens.is_empty() {
            return Ok(AlignedResult::new(String::new(), Vec::new()));
        }
        let text = tokens.iter().map(|t| t.text.clone()).collect::<String>();
        Ok(AlignedResult::new(
            text.clone(),
            vec![AlignedSentence::new(text, tokens)],
        ))
    }

    fn ramp(n: usize) -> Vec<f32> {
        (0..n).map(|i| i as f32).collect()
    }

    struct VecSource {
        data: Vec<f32>,
        pos: usize,
    }

    impl SampleSource for VecSource {
        fn read_chunk(&mut self, n: usize) -> Result<Vec<f32>> {
            let end = (self.pos + n).min(self.data.len());
            let out = self.data[self.pos..end].to_vec();
            self.pos = end;
            Ok(out)
        }
        fn position_secs(&self) -> f64 {
            self.pos as f64 / SR as f64
        }
    }

    fn run_slice(
        audio: &[f32],
        chunking: Chunking,
        generate: impl FnMut(&[f32]) -> Result<AlignedResult>,
    ) -> Result<AlignedResult> {
        let window = chunking.window(SR, HOP)?;
        transcribe_slice(audio, window, &SentenceConfig::default(), generate)
    }

    fn run_source(
        source: &mut VecSource,
        chunking: Chunking,
        generate: impl FnMut(&[f32]) -> Result<AlignedResult>,
        on_progress: impl FnMut(ChunkProgress<'_>) -> Result<()>,
    ) -> Result<AlignedResult> {
        let window = chunking.window(SR, HOP)?;
        transcribe_source(
            source,
            window,
            &SentenceConfig::default(),
            generate,
            on_progress,
        )
    }

    fn ids(result: &AlignedResult) -> Vec<usize> {
        result.iter_tokens().map(|t| t.id).collect()
    }

    #[test]
    fn chunking_rejects_invalid_durations() {
        assert!(Chunking::new(0.0, 0.0).is_err());
        assert!(Chunking::new(-1.0, 0.0).is_err());
        assert!(Chunking::new(f64::NAN, 0.0).is_err());
        assert!(Chunking::new(10.0, -1.0).is_err());
        assert!(Chunking::new(10.0, f64::INFINITY).is_err());
        // The default --overlap-duration is 15; --chunk-duration 10 used to hang.
        assert!(Chunking::new(10.0, 15.0).is_err());
        assert!(Chunking::new(10.0, 10.0).is_err());
    }

    #[test]
    fn window_advance_is_chunk_minus_overlap() {
        let w = Chunking::new(30.0, 15.0)
            .unwrap()
            .window(16_000, 160)
            .unwrap();
        assert_eq!((w.chunk, w.advance), (480_000, 240_000));
        let w = Chunking::new(10.0, 0.0)
            .unwrap()
            .window(16_000, 160)
            .unwrap();
        assert_eq!((w.chunk, w.advance), (160_000, 160_000));
    }

    #[test]
    fn window_rejects_overlap_equal_in_samples() {
        // Shorter in seconds, but both truncate to 160000 samples.
        let c = Chunking::new(10.00001, 10.0).unwrap();
        assert!(c.window(16_000, 160).is_err());
    }

    #[test]
    fn window_rejects_unrepresentable_sample_counts() {
        assert!(
            Chunking::new(1e308, 15.0)
                .unwrap()
                .window(16_000, 160)
                .is_err()
        );
        assert!(
            Chunking::new(1e300, 0.0)
                .unwrap()
                .window(16_000, 160)
                .is_err()
        );
    }

    #[test]
    fn window_requires_one_hop() {
        // 79 and 80 samples are shorter than the 160-sample hop.
        for samples in [79.0, 80.0] {
            let c = Chunking::new(samples / 16_000.0, 0.0).unwrap();
            assert!(c.window(16_000, 160).is_err());
        }
        let c = Chunking::new(160.0 / 16_000.0, 0.0).unwrap();
        let w = c.window(16_000, 160).unwrap();
        assert_eq!((w.chunk, w.advance), (160, 160));
    }

    #[test]
    fn slice_short_input_is_single_pass() {
        let audio = ramp(3 * SR);
        let mut calls = Vec::new();
        let c = Chunking::new(3.0, 1.0).unwrap();
        run_slice(&audio, c, |s| {
            calls.push(s.len());
            fake_generate(s)
        })
        .unwrap();
        assert_eq!(calls, vec![3 * SR]);
    }

    #[test]
    fn slice_merges_windows_and_skips_sub_hop_tail() {
        // 3 s windows every 2 s over 7.01 s: [0,3) [2,5) [4,7) [6,7.01).
        let audio = ramp(7 * SR + 1);
        let mut windows = Vec::new();
        let c = Chunking::new(3.0, 1.0).unwrap();
        let result = run_slice(&audio, c, |s| {
            windows.push((s[0] as usize, s.len()));
            fake_generate(s)
        })
        .unwrap();
        assert_eq!(windows, vec![(0, 300), (200, 300), (400, 300), (600, 101)]);
        assert_eq!(ids(&result), (0..=7).collect::<Vec<_>>());

        // With no overlap, a 1-sample tail is shorter than one hop and skipped.
        let audio = ramp(6 * SR + 1);
        let mut windows = Vec::new();
        let c = Chunking::new(3.0, 0.0).unwrap();
        run_slice(&audio, c, |s| {
            windows.push((s[0] as usize, s.len()));
            fake_generate(s)
        })
        .unwrap();
        assert_eq!(windows, vec![(0, 300), (300, 300)]);
    }

    #[test]
    fn slice_stops_at_exact_boundary() {
        // 5 s = chunk + 1·advance: the window [2,5) reaches the end.
        let audio = ramp(5 * SR);
        let mut windows = Vec::new();
        let c = Chunking::new(3.0, 1.0).unwrap();
        run_slice(&audio, c, |s| {
            windows.push(s[0] as usize);
            fake_generate(s)
        })
        .unwrap();
        assert_eq!(windows, vec![0, 200]);
    }

    #[test]
    fn source_decodes_overlap_tail_at_exact_boundary() {
        let mut source = VecSource {
            data: ramp(5 * SR),
            pos: 0,
        };
        let mut windows = Vec::new();
        let c = Chunking::new(3.0, 1.0).unwrap();
        run_source(
            &mut source,
            c,
            |s| {
                windows.push((s[0] as usize, s.len()));
                fake_generate(s)
            },
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(windows, vec![(0, 300), (200, 300), (400, 100)]);
    }

    #[test]
    fn source_tail_changes_merged_result() {
        // The overlap-only tail disagrees with the previous window about its
        // one token. With too few overlap tokens to align, the merge cuts at
        // the midpoint of the overlap and drops that token. The slice path
        // never decodes this tail and keeps it.
        let mut source = VecSource {
            data: ramp(5 * SR),
            pos: 0,
        };
        let c = Chunking::new(3.0, 1.0).unwrap();
        let result = run_source(
            &mut source,
            c,
            |s| {
                let mut r = fake_generate(s)?;
                if s[0] as usize == 4 * SR {
                    for sentence in r.sentences.iter_mut() {
                        for t in sentence.tokens.iter_mut() {
                            t.id = 99;
                        }
                    }
                }
                Ok(r)
            },
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(ids(&result), vec![0, 1, 2, 3]);

        let sliced = run_slice(&ramp(5 * SR), c, fake_generate).unwrap();
        assert_eq!(ids(&sliced), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn source_skips_sub_hop_input() {
        for n in [0, 1] {
            let mut source = VecSource {
                data: ramp(n),
                pos: 0,
            };
            let mut finals = 0;
            let result = run_source(
                &mut source,
                Chunking::new(3.0, 1.0).unwrap(),
                |_| panic!("generate must not run"),
                |p| {
                    assert!(p.done && p.new_tokens.is_empty());
                    finals += 1;
                    Ok(())
                },
            )
            .unwrap();
            assert!(result.sentences.is_empty());
            assert_eq!(finals, 1);
        }
        let mut source = VecSource {
            data: ramp(HOP),
            pos: 0,
        };
        let mut calls = 0;
        run_source(
            &mut source,
            Chunking::new(3.0, 1.0).unwrap(),
            |s| {
                calls += 1;
                fake_generate(s)
            },
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(calls, 1, "exactly one hop is decoded");
    }

    #[test]
    fn source_reports_each_token_once_in_order() {
        let mut source = VecSource {
            data: ramp(9 * SR + 50),
            pos: 0,
        };
        let mut seen = Vec::new();
        let mut done_calls = 0;
        let result = run_source(
            &mut source,
            Chunking::new(3.0, 1.0).unwrap(),
            fake_generate,
            |p| {
                seen.extend(p.new_tokens.iter().map(|t| t.id));
                done_calls += usize::from(p.done);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, ids(&result));
        assert_eq!(done_calls, 1);
    }

    #[test]
    fn source_stops_on_progress_error() {
        let mut source = VecSource {
            data: ramp(9 * SR),
            pos: 0,
        };
        let mut calls = 0;
        let result = run_source(
            &mut source,
            Chunking::new(3.0, 1.0).unwrap(),
            |s| {
                calls += 1;
                fake_generate(s)
            },
            |_| Err(candle::Error::Msg("stdout closed".to_string())),
        );
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn stable_tokens_stop_at_next_overlap() {
        let window = Chunking::new(3.0, 1.0).unwrap().window(SR, HOP).unwrap();
        let mut merger = ChunkMerger::new(window);
        merger.push(0, fake_generate(&ramp(3 * SR)).unwrap());
        // Window [0,3) with overlap 1 s: tokens at 0 s and 1 s are final.
        let stable: Vec<usize> = merger.take_stable(0).iter().map(|t| t.id).collect();
        assert_eq!(stable, vec![0, 1]);
        assert!(merger.take_stable(0).is_empty());
        let rest: Vec<usize> = merger.take_rest().iter().map(|t| t.id).collect();
        assert_eq!(rest, vec![2]);
    }
}
