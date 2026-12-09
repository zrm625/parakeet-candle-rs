//! Token-and-duration transducer (TDT) decoding.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::ops::Deref;

use candle::{D, IndexOp, Result, Tensor};
use candle_nn::ops::log_softmax;

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::decoder::{Decoder, DecoderState, Transducer, confidence_from_logits};
use crate::parakeet::model::{Beam, Decoding, DecodingConfig};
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

impl Decoder for TdtDecoder {
    fn vocabulary(&self) -> &[String] {
        &self.vocabulary
    }

    fn decode(
        &self,
        features: &Tensor,
        state: &DecoderState,
        config: &DecodingConfig,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        match &config.decoding {
            Decoding::Greedy(_) => self.decode_greedy(features, state, config),
            Decoding::Beam(beam) => self.decode_beam(features, state, beam, config),
        }
    }
}

impl TdtDecoder {
    fn decode_greedy(
        &self,
        feature: &Tensor,
        state: &DecoderState,
        config: &DecodingConfig,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        let length = feature.dim(1)?;
        let tr = self.time_ratio;
        let blank = self.vocabulary.len();
        let vocab_size = blank + 1;
        let mut hypothesis = Vec::new();
        let mut step = 0usize;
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
            if config.debug_decode {
                eprintln!(
                    "debug: step={step_before} token_id={pred_token} blank={is_blank} duration={duration} step_advance={advance} forced_advance={forced_advance}"
                );
            }
        }

        Ok((hypothesis, state))
    }

    fn decode_beam(
        &self,
        feature: &Tensor,
        state: &DecoderState,
        beam: &Beam,
        config: &DecodingConfig,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        if beam.beam_size == 0 {
            return Err(candle::Error::Msg("beam_size must be >= 1".to_string()));
        }
        if beam.patience <= 0.0 {
            return Err(candle::Error::Msg("beam patience must be > 0".to_string()));
        }
        let length = feature.dim(1)?;
        let beam_token = beam.beam_size.min(self.vocabulary.len() + 1);
        let beam_duration = beam.beam_size.min(self.durations.len());
        let max_candidates = ((beam.beam_size as f64) * beam.patience).round() as usize;
        let tr = self.time_ratio;

        let mut finished = Vec::new();
        let mut active = vec![Hypothesis {
            score: 0.0,
            step: 0,
            state: state.clone(),
            stuck: 0,
            tokens: Vec::new(),
        }];

        if config.debug_decode {
            eprintln!(
                "debug: beam search length={length} beam_size={} patience={:.1}",
                beam.beam_size, beam.patience
            );
        }

        while finished.len() < max_candidates && !active.is_empty() {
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

            for hyp in candidates.values() {
                if hyp.step >= length {
                    finished.push(hyp.clone());
                }
            }

            let mut active_list: Vec<Hypothesis> = candidates
                .into_values()
                .filter(|h| h.step < length)
                .collect();
            active_list.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            active = active_list.into_iter().take(beam.beam_size).collect();
        }

        let mut all = finished;
        all.extend(active);

        let Some(best) = all.into_iter().max_by(|a, b| {
            let score_a = a.score / (a.tokens.len().max(1) as f64).powf(beam.length_penalty);
            let score_b = b.score / (b.tokens.len().max(1) as f64).powf(beam.length_penalty);
            score_a
                .partial_cmp(&score_b)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) else {
            return Ok((Vec::new(), state.clone()));
        };
        if config.debug_decode {
            eprintln!(
                "debug: beam best score={:.4} tokens={}",
                best.score,
                best.tokens.len()
            );
        }
        Ok((best.tokens, best.state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::decoder::{finishes, test_features};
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
        finishes(move || decoder.decode(&test_features(frames), &DecoderState::default(), &config))
            .unwrap()
            .0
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

    #[test]
    fn greedy_blank_with_zero_duration_advances_one_frame() {
        let tokens = decode(decoder(2, 0, 3), 4, Decoding::Greedy(Greedy));
        assert!(tokens.is_empty());
    }

    #[test]
    fn beam_with_zero_duration_emits_at_most_max_symbols_per_frame() {
        // With a beam of one, every hypothesis takes duration 0.
        let beam = Beam {
            beam_size: 1,
            ..Beam::default()
        };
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
        let beam = Decoding::Beam(Beam {
            beam_size: 1,
            ..Beam::default()
        });
        for decoding in [Decoding::Greedy(Greedy), beam] {
            let decoder = decoder();
            let features = features.clone();
            let config = DecodingConfig {
                decoding,
                ..DecodingConfig::default()
            };
            let (tokens, _) =
                finishes(move || decoder.decode(&features, &DecoderState::default(), &config))
                    .unwrap();
            assert!(tokens.is_empty());
        }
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
