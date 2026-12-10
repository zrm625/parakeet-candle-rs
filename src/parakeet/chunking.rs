//! Long-audio transcription: decode overlapping windows and merge their
//! tokens.
//!
//! [`ChunkMerger`] owns the part every caller shares: shift a window's tokens
//! to absolute time, merge them with the tokens so far, and track which
//! tokens are final. The two loops differ only in how they read windows:
//! [`transcribe_slice`] has all the audio up front, and [`transcribe_source`]
//! reads it incrementally and reports final tokens as it goes.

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
    /// Tokens that became final since the last call, in order. A token
    /// becomes final once it starts before the next window, and later
    /// windows never change it. Joining `new_tokens` across all calls gives
    /// exactly the tokens of the returned [`AlignedResult`], in order. On the
    /// last call, every remaining token.
    pub new_tokens: &'a [AlignedToken],
    /// Total merged tokens so far, final or not.
    pub total_tokens: usize,
    /// `true` on the last call.
    pub done: bool,
}

/// Merges window results into one token list.
///
/// Tokens are either reported or pending. Every reported token starts
/// before `boundary` and every pending token at or after it, so a window
/// that starts at `boundary` can only change pending tokens.
struct ChunkMerger {
    window: WindowSamples,
    /// Tokens returned by [`Self::take_stable`]. Later merges keep them as
    /// they are.
    reported: Vec<AlignedToken>,
    /// Tokens the next merge may still drop or replace.
    pending: Vec<AlignedToken>,
    /// Start of the next window in seconds, or negative infinity before
    /// anything is reported.
    boundary: f64,
}

impl ChunkMerger {
    fn new(window: WindowSamples) -> Self {
        Self {
            window,
            reported: Vec::new(),
            pending: Vec::new(),
            boundary: f64::NEG_INFINITY,
        }
    }

    fn secs(&self, samples: usize) -> f64 {
        samples as f64 / self.window.sample_rate as f64
    }

    fn total_tokens(&self) -> usize {
        self.reported.len() + self.pending.len()
    }

    /// Adds the result for the window that starts at `offset` samples.
    ///
    /// The merge sees the reported tokens too, so it can still recognize
    /// words that the new window repeats. Its output keeps only tokens at
    /// or after `boundary`: every token from the new window, and the pending
    /// tokens it chose. The reported tokens stay as they were, even where
    /// the merge would have dropped or replaced them.
    fn push(&mut self, offset: usize, window: AlignedResult) {
        let offset_secs = self.secs(offset);
        debug_assert!(
            offset_secs >= self.boundary,
            "window starts before the boundary"
        );
        let mut tokens = window.tokens();
        for token in &mut tokens {
            token.shift(offset_secs);
        }
        let context: Vec<AlignedToken> =
            self.reported.iter().chain(&self.pending).cloned().collect();
        let boundary = self.boundary;
        self.pending = merge_overlapping(&context, &tokens, self.window.chunking.overlap_secs)
            .into_iter()
            .filter(|t| t.start() >= boundary)
            .collect();
    }

    /// Reports the pending tokens that start before the next window, which
    /// starts at `next_offset` samples, and returns them by start time.
    fn take_stable(&mut self, next_offset: usize) -> &[AlignedToken] {
        let boundary = self.secs(next_offset);
        let (stable, pending): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|t| t.start() < boundary);
        self.pending = pending;
        self.boundary = boundary;
        self.report(stable)
    }

    /// Reports every pending token and returns them by start time.
    fn take_rest(&mut self) -> &[AlignedToken] {
        let rest = std::mem::take(&mut self.pending);
        self.report(rest)
    }

    /// Appends `tokens` to the reported tokens, sorted by start time.
    ///
    /// A merge can leave tokens out of order, and [`AlignedSentence`] sorts
    /// each sentence's tokens by start. Reporting in start order keeps the
    /// reported order equal to the returned result's.
    ///
    /// [`AlignedSentence`]: crate::parakeet::alignment::AlignedSentence
    fn report(&mut self, mut tokens: Vec<AlignedToken>) -> &[AlignedToken] {
        tokens.sort_by(|a, b| a.start().total_cmp(&b.start()));
        let start = self.reported.len();
        self.reported.append(&mut tokens);
        &self.reported[start..]
    }

    fn finish(mut self, sentence: &SentenceConfig) -> AlignedResult {
        self.reported.append(&mut self.pending);
        sentences_to_result(&tokens_to_sentences(&self.reported, sentence))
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
    /// Reads `n` samples, or fewer only when the input ends first. An empty
    /// result means end of input.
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
/// It decodes the same windows as [`transcribe_slice`] on the same audio.
/// Input shorter than one hop is not decoded at all. A window is
/// the last one when it is shorter than a full chunk or when the input ends
/// right after it, so an overlap that was already decoded is never decoded
/// again on its own.
///
/// `on_progress` receives newly final tokens after each window and the
/// remaining tokens at the end; see [`ChunkProgress`]. An error from it
/// stops transcription.
pub(crate) fn transcribe_source(
    source: &mut impl SampleSource,
    window: WindowSamples,
    sentence: &SentenceConfig,
    mut generate: impl FnMut(&[f32]) -> Result<AlignedResult>,
    mut on_progress: impl FnMut(ChunkProgress<'_>) -> Result<()>,
) -> Result<AlignedResult> {
    let mut merger = ChunkMerger::new(window);
    let mut offset = 0usize;
    // The overlap of the previous window, which it has already decoded.
    let mut leftover: Vec<f32> = Vec::new();

    loop {
        let new = source.read_chunk(window.chunk - leftover.len())?;
        if new.is_empty() {
            break;
        }
        let mut chunk = std::mem::take(&mut leftover);
        chunk.extend_from_slice(&new);
        if chunk.len() < window.hop_length {
            break;
        }

        merger.push(offset, generate(&chunk)?);
        let next_offset = offset + window.advance;
        let total_tokens = merger.total_tokens();
        on_progress(ChunkProgress {
            processed_secs: source.position_secs(),
            new_tokens: merger.take_stable(next_offset),
            total_tokens,
            done: false,
        })?;

        if chunk.len() < window.chunk {
            break;
        }
        offset = next_offset;
        leftover = chunk.split_off(window.advance);
    }

    let total_tokens = merger.total_tokens();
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
        Ok(one_sentence(tokens))
    }

    /// A result with `tokens` as its only sentence, or no sentences.
    fn one_sentence(tokens: Vec<AlignedToken>) -> AlignedResult {
        if tokens.is_empty() {
            return AlignedResult::new(Vec::new());
        }
        AlignedResult::new(vec![AlignedSentence::new(tokens)])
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
        result.iter_tokens().map(|t| t.id()).collect()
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
    fn source_stops_at_exact_boundary() {
        // 5 s = chunk + 1·advance: the window [2,5) reaches the end, so the
        // overlap-only tail [4,5) must not be decoded. The tail would
        // disagree with the previous window, so decoding it would change
        // the merged tokens.
        for (overlap, expected) in [(1.0, vec![0, 200]), (0.0, vec![0, 300])] {
            let c = Chunking::new(3.0, overlap).unwrap();
            let len = if overlap > 0.0 { 5 * SR } else { 6 * SR };
            let mut source = VecSource {
                data: ramp(len),
                pos: 0,
            };
            let mut windows = Vec::new();
            let result = run_source(
                &mut source,
                c,
                |s| {
                    windows.push(s[0] as usize);
                    let r = fake_generate(s)?;
                    if s.len() < 3 * SR {
                        return Ok(one_sentence(
                            r.iter_tokens()
                                .map(|t| {
                                    AlignedToken::new(
                                        99,
                                        t.text().to_string(),
                                        t.start(),
                                        t.duration(),
                                        t.confidence(),
                                    )
                                })
                                .collect(),
                        ));
                    }
                    Ok(r)
                },
                |_| Ok(()),
            )
            .unwrap();
            assert_eq!(windows, expected);
            let sliced = run_slice(&ramp(len), c, fake_generate).unwrap();
            assert_eq!(ids(&result), ids(&sliced));
        }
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
            assert!(result.sentences().is_empty());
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
                seen.extend(p.new_tokens.iter().map(|t| t.id()));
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

    /// The result for window `samples` from `windows`: the window starting
    /// at second `k` returns `windows[k / 2]`, as `(id, start, end)` with
    /// times relative to the window.
    fn scripted(windows: &[Vec<(usize, f64, f64)>], samples: &[f32]) -> AlignedResult {
        one_sentence(
            windows[samples[0] as usize / (2 * SR)]
                .iter()
                .map(|&(id, start, end)| {
                    AlignedToken::new(id, format!(" t{id}"), start, end - start, 1.0)
                })
                .collect(),
        )
    }

    /// Runs `transcribe_source` over `secs` seconds with 3 s windows and a
    /// 1 s overlap, where each window returns [`scripted`] tokens. Returns
    /// the joined progressive tokens and the result's tokens, as ids.
    fn run_scripted(secs: usize, windows: &[Vec<(usize, f64, f64)>]) -> (Vec<usize>, Vec<usize>) {
        let mut source = VecSource {
            data: ramp(secs * SR),
            pos: 0,
        };
        let mut seen = Vec::new();
        let result = run_source(
            &mut source,
            Chunking::new(3.0, 1.0).unwrap(),
            |s| Ok(scripted(windows, s)),
            |p| {
                seen.extend(p.new_tokens.iter().map(|t| t.id()));
                Ok(())
            },
        )
        .unwrap();
        (seen, ids(&result))
    }

    #[test]
    fn progress_keeps_reported_token_the_merge_drops() {
        // Window [0,3) reports 1, 2 and 3 before the 2 s boundary. Window
        // [2,5) repeats 1 and 2 and then has 7, so the merge keeps window
        // [0,3) up to its 2 and continues with 7, dropping the reported
        // token 3. The result keeps it.
        let (seen, result) = run_scripted(
            5,
            &[
                vec![(1, 1.8, 1.85), (2, 1.9, 1.95), (3, 1.97, 2.05)],
                vec![(1, 0.0, 0.05), (2, 0.06, 0.08), (7, 0.5, 0.6)],
            ],
        );
        assert_eq!(result, vec![1, 2, 3, 7]);
        assert_eq!(seen, result);
    }

    #[test]
    fn merge_keeps_token_straddling_the_cut() {
        // Window [2,5) has too few overlap tokens to align, so the merge
        // cuts at (2.08 + 2.0) / 2 = 2.04 s. Window [0,3)'s token 2 runs
        // from 1.99 s to 2.08 s, across the cut, and window [2,5) has the
        // same word from 2.0 s. It used to be dropped from both windows.
        let windows = [
            vec![(1, 0.5, 0.6), (2, 1.99, 2.08)],
            vec![(2, 0.0, 0.08), (4, 0.5, 0.6)],
        ];
        let result = run_slice(&ramp(5 * SR), Chunking::new(3.0, 1.0).unwrap(), |s| {
            Ok(scripted(&windows, s))
        })
        .unwrap();
        assert_eq!(ids(&result), vec![1, 2, 4]);
        let (seen, streamed) = run_scripted(5, &windows);
        assert_eq!(streamed, vec![1, 2, 4]);
        assert_eq!(seen, streamed);
    }

    #[test]
    fn progress_keeps_reported_tokens_the_merge_replaces() {
        // Window [0,3) reports 1 and 2. Window [2,5) repeats 1 and then
        // inserts 9 before its copy of 2, so the merge continues with that
        // window's tokens after 1. The reported 2 stays, and the new tokens
        // follow it.
        let (seen, result) = run_scripted(
            5,
            &[
                vec![(1, 1.6, 1.7), (2, 1.9, 2.05)],
                vec![(1, 0.0, 0.05), (9, 0.1, 0.15), (2, 0.2, 0.25)],
            ],
        );
        assert_eq!(result, vec![1, 2, 9, 2]);
        assert_eq!(seen, result);
    }

    #[test]
    fn slice_text_matches_token_order_when_merge_reorders_tokens() {
        // Same windows as below: the merge returns 1 (2.32 s) before
        // 9 (2.08 s). The sentence sorts its tokens, and its text must
        // follow that order.
        let windows = [
            vec![(1, 2.32, 2.4), (5, 2.8, 2.9)],
            vec![(1, 0.0, 0.05), (9, 0.08, 0.1)],
        ];
        let result = run_slice(&ramp(5 * SR), Chunking::new(3.0, 1.0).unwrap(), |s| {
            Ok(scripted(&windows, s))
        })
        .unwrap();
        assert_eq!(ids(&result), vec![9, 1]);
        assert_eq!(result.text(), "t9 t1");
    }

    #[test]
    fn progress_matches_result_when_merge_reorders_tokens() {
        // The merge keeps 1 from window [0,3) at 2.32 s, then continues with
        // 9 from window [2,5) at 2.08 s, out of time order. The result's
        // sentence lists 9 first, so the progressive output must too.
        let (seen, result) = run_scripted(
            5,
            &[
                vec![(1, 2.32, 2.4), (5, 2.8, 2.9)],
                vec![(1, 0.0, 0.05), (9, 0.08, 0.1)],
            ],
        );
        assert_eq!(result, vec![9, 1]);
        assert_eq!(seen, result);
    }

    #[test]
    fn stable_tokens_stop_at_next_overlap() {
        let window = Chunking::new(3.0, 1.0).unwrap().window(SR, HOP).unwrap();
        let mut merger = ChunkMerger::new(window);
        merger.push(0, fake_generate(&ramp(3 * SR)).unwrap());
        // Window [0,3) with overlap 1 s: tokens at 0 s and 1 s are final.
        let stable: Vec<usize> = merger.take_stable(2 * SR).iter().map(|t| t.id()).collect();
        assert_eq!(stable, vec![0, 1]);
        assert!(merger.take_stable(2 * SR).is_empty());
        let rest: Vec<usize> = merger.take_rest().iter().map(|t| t.id()).collect();
        assert_eq!(rest, vec![2]);
    }
}
