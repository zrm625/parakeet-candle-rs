//! Token-and-duration transducer (TDT) decoding.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::ops::Deref;

use candle::{D, IndexOp, Result, Tensor};
use candle_nn::ops::log_softmax;

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::decoder::{
    Decoder, DecoderState, Transducer, WindowEnd, confidence_from_logits,
};
use crate::parakeet::model::{Decoding, DecodingConfig};
use crate::parakeet::tokenizer;

/// The frames each TDT duration output advances, from `decoding.durations`.
///
/// Never empty, and at least one entry is non-zero, so some duration always
/// makes progress.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
#[serde(try_from = "Vec<usize>")]
pub(crate) struct Durations(Vec<usize>);

impl TryFrom<Vec<usize>> for Durations {
    type Error = String;

    fn try_from(durations: Vec<usize>) -> std::result::Result<Self, String> {
        if durations.is_empty() {
            return Err("decoding.durations must not be empty".to_string());
        }
        if durations.iter().all(|&d| d == 0) {
            return Err(format!(
                "decoding.durations must contain a non-zero duration, got {durations:?}"
            ));
        }
        Ok(Self(durations))
    }
}

impl Deref for Durations {
    type Target = [usize];

    fn deref(&self) -> &[usize] {
        &self.0
    }
}

/// Beam-search settings for TDT decoding.
///
/// Start from [`Beam::new`] or [`Beam::default`] and change settings with
/// the `with_*` methods. Each of them checks the settings and returns an
/// error for a search that can't produce a transcript, so a `Beam` is
/// always valid before any audio is encoded.
///
/// The search keeps up to `beam_size` hypotheses. Like parakeet-mlx, it
/// stops once `round(beam_size * patience)` of them have consumed every
/// frame, but it also keeps going while an unfinished hypothesis outscores
/// every finished one. This is a heuristic: a hypothesis's score can still
/// rise after the search stops. It returns the finished hypothesis with the
/// best score divided by `tokens ^ length_penalty`.
#[derive(Debug, Clone, PartialEq)]
pub struct Beam {
    beam_size: NonZeroUsize,
    length_penalty: f64,
    patience: f64,
    duration_reward: f64,
    /// `round(beam_size * patience)`: finished hypotheses to collect before
    /// the search stops.
    max_candidates: NonZeroUsize,
}

impl Default for Beam {
    /// parakeet-mlx's defaults: a beam of 5, length penalty 1, patience 1
    /// and duration reward 0.7.
    fn default() -> Self {
        const BEAM_SIZE: NonZeroUsize = NonZeroUsize::new(5).unwrap();
        Self {
            beam_size: BEAM_SIZE,
            length_penalty: 1.0,
            patience: 1.0,
            duration_reward: 0.7,
            max_candidates: BEAM_SIZE,
        }
    }
}

impl Beam {
    /// The default settings with a beam of `beam_size` hypotheses, which
    /// must be at least 1.
    pub fn new(beam_size: usize) -> Result<Self> {
        let beam_size = NonZeroUsize::new(beam_size)
            .ok_or_else(|| candle::Error::Msg("beam size must be at least 1, got 0".to_string()))?;
        Self {
            beam_size,
            ..Self::default()
        }
        .validated()
    }

    /// Sets the exponent of the token count that divides each finished
    /// hypothesis's score. It must be finite.
    pub fn with_length_penalty(self, length_penalty: f64) -> Result<Self> {
        Self {
            length_penalty,
            ..self
        }
        .validated()
    }

    /// Sets how many finished hypotheses to collect, as a multiple of the
    /// beam size. It must be finite, and `beam_size * patience` must round to
    /// at least 1.
    pub fn with_patience(self, patience: f64) -> Result<Self> {
        Self { patience, ..self }.validated()
    }

    /// Sets the weight of the duration log-probability in each step's score.
    /// The token log-probability gets `1 - duration_reward`. It must be in
    /// `[0, 1]`.
    pub fn with_duration_reward(self, duration_reward: f64) -> Result<Self> {
        Self {
            duration_reward,
            ..self
        }
        .validated()
    }

    pub fn beam_size(&self) -> usize {
        self.beam_size.get()
    }

    pub fn length_penalty(&self) -> f64 {
        self.length_penalty
    }

    pub fn patience(&self) -> f64 {
        self.patience
    }

    pub fn duration_reward(&self) -> f64 {
        self.duration_reward
    }

    /// Checks every setting and recomputes `max_candidates`.
    fn validated(self) -> Result<Self> {
        let err = |msg: String| Err(candle::Error::Msg(msg));
        if !self.length_penalty.is_finite() {
            return err(format!(
                "beam length penalty must be finite, got {}",
                self.length_penalty
            ));
        }
        if !(0.0..=1.0).contains(&self.duration_reward) {
            return err(format!(
                "beam duration reward must be between 0 and 1, got {}",
                self.duration_reward
            ));
        }
        if !self.patience.is_finite() {
            return err(format!(
                "beam patience must be finite, got {}",
                self.patience
            ));
        }
        // `as` saturates, so a huge product can't wrap to a small count.
        let candidates = (self.beam_size.get() as f64 * self.patience).round() as usize;
        let Some(max_candidates) = NonZeroUsize::new(candidates) else {
            return err(format!(
                "beam size {} times patience {} must round to at least 1",
                self.beam_size, self.patience
            ));
        };
        Ok(Self {
            max_candidates,
            ..self
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TdtDecoder {
    pub(crate) transducer: Transducer,
    pub(crate) vocabulary: Vec<String>,
    /// One per duration output of the joint network.
    pub(crate) durations: Durations,
    /// The most tokens one frame may emit before decoding moves on.
    pub(crate) max_symbols: NonZeroUsize,
    pub(crate) time_ratio: f64,
}

#[derive(Clone)]
struct Hypothesis {
    score: f64,
    step: usize,
    state: DecoderState,
    stuck: usize,
    tokens: Vec<AlignedToken>,
}

impl Hypothesis {
    /// The score that ranks finished hypotheses: the log-probability score
    /// divided by `tokens ^ length_penalty`.
    fn final_score(&self, length_penalty: f64) -> f64 {
        self.score / (self.tokens.len().max(1) as f64).powf(length_penalty)
    }
}

impl Decoder for TdtDecoder {
    fn vocabulary(&self) -> &[String] {
        &self.vocabulary
    }

    fn decode(
        &self,
        features: &Tensor,
        state: &DecoderState,
        config: &DecodingConfig,
        _end: WindowEnd,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        // The previous call's last duration may skip this whole window.
        let length = features.dim(1)?;
        let start = state.pending_advance();
        if start >= length {
            let state = state.clone().with_pending_advance(start - length);
            return Ok((Vec::new(), state));
        }
        let (tokens, step, state) = match &config.decoding {
            Decoding::Greedy(_) => self.decode_greedy(features, start, state)?,
            Decoding::Beam(beam) => {
                let best = self.beam_search(features, start, state, beam)?;
                (best.tokens, best.step, best.state)
            }
        };
        // Decoding stops on the first step at or past the end. Carry the
        // frames it advanced past the end into the next call.
        Ok((tokens, state.with_pending_advance(step - length)))
    }
}

impl TdtDecoder {
    /// Decodes from frame `start`, which is inside `feature`. Returns the
    /// tokens, the first step at or past the end, and the decoder state.
    fn decode_greedy(
        &self,
        feature: &Tensor,
        start: usize,
        state: &DecoderState,
    ) -> Result<(Vec<AlignedToken>, usize, DecoderState)> {
        let length = feature.dim(1)?;
        let tr = self.time_ratio;
        let blank = self.vocabulary.len();
        let vocab_size = blank + 1;
        let mut hypothesis = Vec::new();
        let mut step = start;
        let mut new_symbols = 0usize;
        let mut state = state.clone();

        while step < length {
            let step_before = step;
            let out = self.transducer.step(&state, &feature.narrow(1, step, 1)?)?;

            let token_logits = out.joint_out.i((0, 0, 0, 0..vocab_size))?;
            let duration_logits = out.joint_out.i((0, 0, 0, vocab_size..))?;

            let pred_token = token_logits.argmax(D::Minus1)?.to_vec0::<u32>()? as usize;
            // In range: the joint has one extra output per duration.
            let decision = duration_logits.argmax(D::Minus1)?.to_vec0::<u32>()? as usize;
            let duration = self.durations[decision];
            let is_blank = pred_token == blank;

            if !is_blank {
                let confidence = confidence_from_logits(&token_logits, vocab_size)?;
                hypothesis.push(AlignedToken::new(
                    pred_token,
                    tokenizer::token_text(pred_token, &self.vocabulary)?,
                    step as f64 * tr,
                    duration as f64 * tr,
                    confidence,
                ));
                state = out.emit(pred_token);
                new_symbols += 1;
            }

            // A zero duration stays on the frame. A blank leaves the state
            // unchanged, so staying would repeat it; like NeMo, advance one
            // frame instead. A frame that has emitted `max_symbols` tokens
            // also advances one frame.
            let forced_advance =
                duration == 0 && (is_blank || new_symbols >= self.max_symbols.get());
            let advance = if forced_advance { 1 } else { duration };
            if advance != 0 {
                new_symbols = 0;
            }
            step = step.saturating_add(advance);
            log::trace!(
                "step={step_before} token_id={pred_token} blank={is_blank} duration={duration} step_advance={advance} forced_advance={forced_advance}"
            );
        }

        Ok((hypothesis, step, state))
    }

    /// Returns the best hypothesis that has consumed every frame, searching
    /// from frame `start`, which is inside `feature`.
    fn beam_search(
        &self,
        feature: &Tensor,
        start: usize,
        state: &DecoderState,
        beam: &Beam,
    ) -> Result<Hypothesis> {
        let length = feature.dim(1)?;
        let beam_size = beam.beam_size.get();
        let beam_token = beam_size.min(self.vocabulary.len() + 1);
        let beam_duration = beam_size.min(self.durations.len());
        let max_candidates = beam.max_candidates.get();
        let tr = self.time_ratio;

        // The best finished hypothesis, and how many have finished.
        let mut best: Option<Hypothesis> = None;
        let mut finished = 0usize;
        let mut active = vec![Hypothesis {
            score: 0.0,
            step: start,
            state: state.clone(),
            stuck: 0,
            tokens: Vec::new(),
        }];

        log::debug!(
            "beam search length={length} beam_size={} patience={:.1}",
            beam.beam_size,
            beam.patience
        );

        // parakeet-mlx stops once `max_candidates` hypotheses have finished,
        // then may return an active one. This search also continues while an
        // active hypothesis outscores every finished one, so that it can
        // finish instead. Every round expands each active hypothesis into at
        // least one candidate, and every candidate either finishes or stays
        // active, so the loop only ends with a finished hypothesis. It does
        // end: a hypothesis advances a frame at least every `max_symbols`
        // rounds.
        loop {
            let best_finished = best
                .as_ref()
                .map_or(f64::NEG_INFINITY, |h| h.final_score(beam.length_penalty));
            let leader_finished = active
                .iter()
                .all(|h| h.final_score(beam.length_penalty) <= best_finished);
            if active.is_empty() || (finished >= max_candidates && leader_finished) {
                break;
            }
            let mut candidates: HashMap<String, Hypothesis> = HashMap::new();
            for hyp in active.iter() {
                let out = self
                    .transducer
                    .step(&hyp.state, &feature.narrow(1, hyp.step, 1)?)?;

                let vocab_size = self.vocabulary.len() + 1;
                let token_logits = out.joint_out.i((0, 0, 0, 0..vocab_size))?;
                let duration_logits = out.joint_out.i((0, 0, 0, vocab_size..))?;

                let token_logprobs = log_softmax(&token_logits, D::Minus1)?.to_vec1::<f32>()?;
                let duration_logprobs =
                    log_softmax(&duration_logits, D::Minus1)?.to_vec1::<f32>()?;

                let mut token_idx: Vec<usize> = (0..token_logprobs.len()).collect();
                token_idx.sort_by(|&a, &b| {
                    token_logprobs[b]
                        .partial_cmp(&token_logprobs[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                token_idx.truncate(beam_token);

                let mut dur_idx: Vec<usize> = (0..self.durations.len()).collect();
                dur_idx.sort_by(|&a, &b| {
                    duration_logprobs[b]
                        .partial_cmp(&duration_logprobs[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                dur_idx.truncate(beam_duration);

                for token in token_idx.iter().copied() {
                    let is_blank = token == self.vocabulary.len();
                    let next_state = if is_blank {
                        hyp.state.clone()
                    } else {
                        out.emit(token)
                    };
                    for decision in dur_idx.iter().copied() {
                        let duration = self.durations[decision];
                        // Every zero-duration expansion, blank or not, counts
                        // towards `max_symbols`, which bounds the expansions
                        // on one frame. This matches parakeet-mlx.
                        let mut stuck = if duration != 0 { 0 } else { hyp.stuck + 1 };
                        let step = if stuck >= self.max_symbols.get() {
                            stuck = 0;
                            hyp.step + 1
                        } else {
                            hyp.step.saturating_add(duration)
                        };

                        let tokens = if is_blank {
                            hyp.tokens.clone()
                        } else {
                            let mut h = hyp.tokens.clone();
                            h.push(AlignedToken::new(
                                token,
                                tokenizer::token_text(token, &self.vocabulary)?,
                                hyp.step as f64 * tr,
                                duration as f64 * tr,
                                (token_logprobs[token] + duration_logprobs[decision]).exp() as f64,
                            ));
                            h
                        };

                        let score = hyp.score
                            + (token_logprobs[token] as f64) * (1.0 - beam.duration_reward)
                            + (duration_logprobs[decision] as f64) * beam.duration_reward;

                        let key = format!(
                            "{}:{}",
                            step,
                            tokens
                                .iter()
                                .map(|t| t.id().to_string())
                                .collect::<Vec<_>>()
                                .join(",")
                        );
                        let new_hyp = Hypothesis {
                            score,
                            step,
                            state: next_state.clone(),
                            stuck,
                            tokens,
                        };

                        if let Some(existing) = candidates.get_mut(&key) {
                            let maxima = existing.score.max(new_hyp.score);
                            let combined_score = maxima
                                + ((existing.score - maxima).exp()
                                    + (new_hyp.score - maxima).exp())
                                .ln();
                            if new_hyp.score > existing.score {
                                *existing = new_hyp;
                            }
                            // Must be last: *existing = new_hyp overwrites score
                            existing.score = combined_score;
                        } else {
                            candidates.insert(key, new_hyp);
                        }
                    }
                }
            }

            let (done, mut active_list): (Vec<_>, Vec<_>) =
                candidates.into_values().partition(|h| h.step >= length);
            finished += done.len();
            for hyp in done {
                let score = hyp.final_score(beam.length_penalty);
                if best
                    .as_ref()
                    .is_none_or(|b| score > b.final_score(beam.length_penalty))
                {
                    best = Some(hyp);
                }
            }
            active_list.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            active = active_list.into_iter().take(beam_size).collect();
        }

        // Only finished hypotheses have consumed every frame.
        let Some(best) = best else {
            return Err(candle::Error::Msg(
                "internal error: beam search ended without a finished hypothesis".to_string(),
            ));
        };
        log::debug!(
            "beam best score={:.4} tokens={}",
            best.score,
            best.tokens.len()
        );
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::decoder::{decode_window, finishes, test_features};
    use crate::parakeet::model::Greedy;
    use crate::parakeet::rnnt::{constant_transducer, frame_transducer};

    /// A two-token TDT decoder (blank is id 2) with durations `[0, 1]`, whose
    /// joint always picks `token` and duration index `duration`.
    fn decoder(token: usize, duration: usize, max_symbols: usize) -> TdtDecoder {
        decoder_with_durations(token, duration, max_symbols, vec![0, 1])
    }

    fn decoder_with_durations(
        token: usize,
        duration: usize,
        max_symbols: usize,
        durations: Vec<usize>,
    ) -> TdtDecoder {
        let mut joint_out = vec![0.0; 5];
        joint_out[token] = 1.0;
        joint_out[3 + duration] = 1.0;
        TdtDecoder {
            transducer: constant_transducer(&joint_out),
            vocabulary: vec!["a".to_string(), "b".to_string()],
            durations: Durations::try_from(durations).unwrap(),
            max_symbols: NonZeroUsize::new(max_symbols).unwrap(),
            time_ratio: 0.08,
        }
    }

    fn decode(decoder: TdtDecoder, frames: usize, decoding: Decoding) -> Vec<AlignedToken> {
        let config = DecodingConfig {
            decoding,
            ..DecodingConfig::default()
        };
        finishes(move || {
            decoder.decode(
                &test_features(frames),
                &DecoderState::default(),
                &config,
                WindowEnd::UtteranceEnd,
            )
        })
        .unwrap()
        .0
    }

    /// Returns the log records this thread emits while running `f`.
    fn captured_logs(f: impl FnOnce()) -> Vec<(log::Level, String)> {
        use std::cell::RefCell;

        thread_local! {
            static RECORDS: RefCell<Vec<(log::Level, String)>> = const { RefCell::new(Vec::new()) };
        }
        struct Capture;
        impl log::Log for Capture {
            fn enabled(&self, _: &log::Metadata) -> bool {
                true
            }
            fn log(&self, record: &log::Record) {
                RECORDS.with_borrow_mut(|r| r.push((record.level(), record.args().to_string())));
            }
            fn flush(&self) {}
        }
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            log::set_logger(&Capture).unwrap();
            log::set_max_level(log::LevelFilter::Trace);
        });
        RECORDS.with_borrow_mut(Vec::clear);
        f();
        RECORDS.with_borrow_mut(std::mem::take)
    }

    #[test]
    fn decoding_logs_through_the_log_crate() {
        // Decoders used to print to stderr when `debug_decode` was set. The
        // capture is per thread, so decode on this one.
        let logs = |decoding| {
            let config = DecodingConfig {
                decoding,
                ..DecodingConfig::default()
            };
            captured_logs(|| {
                decoder(0, 1, 3)
                    .decode(
                        &test_features(2),
                        &DecoderState::default(),
                        &config,
                        WindowEnd::UtteranceEnd,
                    )
                    .unwrap();
            })
        };

        let greedy = logs(Decoding::Greedy(Greedy));
        assert_eq!(greedy.len(), 2, "{greedy:?}");
        assert!(greedy.iter().all(|(level, _)| *level == log::Level::Trace));
        assert!(greedy[0].1.starts_with("step=0 token_id=0"), "{greedy:?}");

        let beam = logs(Decoding::Beam(Beam::new(2).unwrap()));
        let messages: Vec<&str> = beam.iter().map(|(_, m)| m.as_str()).collect();
        assert!(beam.iter().all(|(level, _)| *level == log::Level::Debug));
        assert!(
            messages[0].starts_with("beam search length=2 beam_size=2"),
            "{messages:?}"
        );
        assert!(messages[1].starts_with("beam best score="), "{messages:?}");
    }

    #[test]
    fn greedy_token_with_zero_duration_emits_at_most_max_symbols_per_frame() {
        let tokens = decode(decoder(0, 0, 3), 4, Decoding::Greedy(Greedy));
        assert_eq!(tokens.len(), 4 * 3);
        let starts: Vec<f64> = tokens.iter().map(|t| t.start() / 0.08).collect();
        assert_eq!(
            starts
                .iter()
                .map(|s| s.round() as usize)
                .collect::<Vec<_>>(),
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
        );
    }

    /// Decodes `frames` split into windows of `splits` frames, carrying the
    /// state, and returns each token's start frame in utterance time.
    fn decode_split(decoder: TdtDecoder, splits: &[usize], decoding: Decoding) -> Vec<usize> {
        let config = DecodingConfig {
            decoding,
            ..DecodingConfig::default()
        };
        let splits = splits.to_vec();
        finishes(move || {
            let mut state = DecoderState::default();
            let mut offset = 0;
            let mut starts = Vec::new();
            for frames in splits {
                let (tokens, next) =
                    decode_window(&decoder, &test_features(frames), &state, &config).unwrap();
                starts.extend(
                    tokens
                        .iter()
                        .map(|t| offset + (t.start() / 0.08).round() as usize),
                );
                state = next;
                offset += frames;
            }
            starts
        })
    }

    #[test]
    fn duration_past_the_window_carries_into_the_next() {
        // Every step emits "a" with duration 3, so tokens start every third
        // frame however the frames are split.
        for decoding in [
            Decoding::Greedy(Greedy),
            Decoding::Beam(Beam::new(1).unwrap()),
        ] {
            let decoder = || decoder_with_durations(0, 1, 3, vec![0, 3]);
            let whole = decode_split(decoder(), &[7], decoding.clone());
            assert_eq!(whole, [0, 3, 6]);
            // "a" at frame 0 skips to frame 3, one frame into the second
            // window, and to frame 6 across a window it skips entirely.
            assert_eq!(decode_split(decoder(), &[2, 5], decoding.clone()), whole);
            assert_eq!(decode_split(decoder(), &[1, 1, 5], decoding.clone()), whole);
            assert_eq!(decode_split(decoder(), &[4, 1, 1, 1], decoding), whole);
        }
    }

    #[test]
    fn greedy_blank_with_zero_duration_advances_one_frame() {
        let tokens = decode(decoder(2, 0, 3), 4, Decoding::Greedy(Greedy));
        assert!(tokens.is_empty());
    }

    #[test]
    fn beam_with_zero_duration_emits_at_most_max_symbols_per_frame() {
        // With a beam of one, every hypothesis takes duration 0.
        let beam = Beam::new(1).unwrap();
        let tokens = decode(decoder(0, 0, 3), 4, Decoding::Beam(beam));
        assert_eq!(tokens.len(), 4 * 3);
    }

    #[test]
    fn huge_duration_ends_decoding_without_overflow() {
        // Blank always wins. Frame 0 picks duration 1; later frames pick
        // usize::MAX, which overflows `1 + usize::MAX` without saturation.
        let decoder = || TdtDecoder {
            transducer: frame_transducer(&[0.0, 0.0, 9.0, 1.0, 0.0], &[0.0, 0.0, 0.0, 0.0, 2.0]),
            vocabulary: vec!["a".to_string(), "b".to_string()],
            durations: Durations::try_from(vec![1, usize::MAX]).unwrap(),
            max_symbols: NonZeroUsize::new(3).unwrap(),
            time_ratio: 0.08,
        };
        let features = Tensor::from_vec(
            vec![0.0f32, 0.0, 10.0, 0.0, 10.0, 0.0],
            (1, 3, 2),
            &candle::Device::Cpu,
        )
        .unwrap();
        let beam = Decoding::Beam(Beam::new(1).unwrap());
        for decoding in [Decoding::Greedy(Greedy), beam] {
            let decoder = decoder();
            let features = features.clone();
            let config = DecodingConfig {
                decoding,
                ..DecodingConfig::default()
            };
            let (tokens, _) = finishes(move || {
                decoder.decode(
                    &features,
                    &DecoderState::default(),
                    &config,
                    WindowEnd::UtteranceEnd,
                )
            })
            .unwrap();
            assert!(tokens.is_empty());
        }
    }

    /// The issue #5 example: one token ("a", blank is id 1), one frame and
    /// durations `[0, 1]`. Token and duration probabilities are both
    /// `[0.9, 0.1]`. With a beam of 2, "a" and blank with duration 1 finish in
    /// the first round, which meets parakeet-mlx's stopping rule. "a" with
    /// duration 0 scores higher but is still on frame 0.
    fn issue_example_search() -> Hypothesis {
        let (p, q) = (0.9f32.ln(), 0.1f32.ln());
        let decoder = TdtDecoder {
            transducer: constant_transducer(&[p, q, p, q]),
            vocabulary: vec!["a".to_string()],
            durations: Durations::try_from(vec![0, 1]).unwrap(),
            max_symbols: NonZeroUsize::new(10).unwrap(),
            time_ratio: 0.08,
        };
        finishes(move || {
            decoder.beam_search(
                &test_features(1),
                0,
                &DecoderState::default(),
                &Beam::new(2).unwrap(),
            )
        })
        .unwrap()
    }

    #[test]
    fn beam_returns_only_finished_hypotheses() {
        let best = issue_example_search();
        assert_eq!(best.step, 1, "the winner stopped at frame {}", best.step);
        assert!(!best.tokens.is_empty());
    }

    #[test]
    fn beam_keeps_searching_while_an_active_hypothesis_leads() {
        // Stopping after the first round would return "a" with duration 1,
        // although "a" with duration 0 led and can still finish.
        let (p, q) = (0.9f64.ln(), 0.1f64.ln());
        let first_round_best = 0.3 * p + 0.7 * q;
        let best = issue_example_search();
        assert!(
            best.final_score(1.0) > first_round_best + 1e-6,
            "best final score {} after {} tokens",
            best.final_score(1.0),
            best.tokens.len()
        );
    }

    #[test]
    fn beam_default_is_parakeet_mlx_default() {
        let beam = Beam::default();
        assert_eq!(beam, Beam::new(5).unwrap());
        assert_eq!(beam.beam_size(), 5);
        assert_eq!(beam.length_penalty(), 1.0);
        assert_eq!(beam.patience(), 1.0);
        assert_eq!(beam.duration_reward(), 0.7);
        assert_eq!(beam.max_candidates.get(), 5);
    }

    #[test]
    fn beam_rejects_settings_that_cannot_decode() {
        let message = |beam: Result<Beam>| beam.unwrap_err().to_string();
        let beam = || Beam::new(1).unwrap();

        assert!(message(Beam::new(0)).contains("beam size must be at least 1"));
        for patience in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = message(beam().with_patience(patience));
            assert!(err.contains("patience must be finite"), "{err}");
        }
        // These round to zero candidates, which used to decode nothing.
        for patience in [0.1, 0.0, -1.0] {
            let err = message(beam().with_patience(patience));
            assert!(err.contains("must round to at least 1"), "{err}");
        }
        for penalty in [f64::NAN, f64::INFINITY] {
            let err = message(beam().with_length_penalty(penalty));
            assert!(err.contains("length penalty must be finite"), "{err}");
        }
        for reward in [f64::NAN, -0.1, 1.1] {
            let err = message(beam().with_duration_reward(reward));
            assert!(
                err.contains("duration reward must be between 0 and 1"),
                "{err}"
            );
        }

        // The edges of each range are accepted.
        let edges = beam()
            .with_patience(0.5)
            .and_then(|b| b.with_length_penalty(-2.0))
            .and_then(|b| b.with_duration_reward(0.0))
            .and_then(|b| b.with_duration_reward(1.0))
            .unwrap();
        assert_eq!(edges.max_candidates.get(), 1);
        assert_eq!(edges.patience(), 0.5);
        // A huge patience saturates instead of wrapping.
        let huge = beam().with_patience(1e300).unwrap();
        assert_eq!(huge.max_candidates.get(), usize::MAX);
    }

    #[test]
    fn durations_must_make_progress() {
        let err = Durations::try_from(vec![]).unwrap_err();
        assert_eq!(err, "decoding.durations must not be empty");
        let err = Durations::try_from(vec![0, 0]).unwrap_err();
        assert!(err.contains("must contain a non-zero duration"), "{err}");
        assert_eq!(&*Durations::try_from(vec![0, 2]).unwrap(), [0, 2]);
    }
}
