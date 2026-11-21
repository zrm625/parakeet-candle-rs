//! Token-and-duration transducer (TDT) decoding.

use std::collections::HashMap;

use candle::{D, IndexOp, Result, Tensor};
use candle_nn::ops::log_softmax;

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::decoder::{Decoder, DecoderState, Transducer, confidence_from_logits};
use crate::parakeet::model::{Beam, Decoding, DecodingConfig};
use crate::parakeet::tokenizer;

#[derive(Debug, Clone)]
pub(crate) struct TdtDecoder {
    pub(crate) transducer: Transducer,
    pub(crate) vocabulary: Vec<String>,
    pub(crate) durations: Vec<usize>,
    pub(crate) max_symbols: Option<usize>,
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
        let vocab_size = self.vocabulary.len() + 1;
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
            let decision = (duration_logits.argmax(D::Minus1)?.to_vec0::<u32>()? as usize)
                .min(self.durations.len() - 1);

            let confidence = confidence_from_logits(&token_logits, vocab_size)?;

            if pred_token != self.vocabulary.len() {
                hypothesis.push(AlignedToken::new(
                    pred_token,
                    tokenizer::decode(&[pred_token], &self.vocabulary),
                    step as f64 * tr,
                    self.durations[decision] as f64 * tr,
                    confidence,
                ));
                state = out.emit(pred_token);
                new_symbols += 1;
            }

            let duration = self.durations[decision];
            step += duration;
            let mut forced_advance = false;
            if duration != 0 {
                new_symbols = 0;
            } else if let Some(max_symbols) = self.max_symbols
                && new_symbols >= max_symbols
            {
                step += 1;
                forced_advance = true;
                new_symbols = 0;
            }
            if config.debug_decode {
                let is_blank = pred_token == self.vocabulary.len();
                eprintln!(
                    "debug: step={step_before} token_id={pred_token} blank={is_blank} duration={duration} step_advance={} forced_advance={forced_advance}",
                    step - step_before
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

                let mut dur_idx: Vec<usize> =
                    (0..duration_logprobs.len().min(self.durations.len())).collect();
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
                        let mut stuck = if duration != 0 { 0 } else { hyp.stuck + 1 };
                        let step = if let Some(max_sym) = self.max_symbols
                            && stuck >= max_sym
                        {
                            stuck = 0;
                            hyp.step + 1
                        } else {
                            hyp.step + duration
                        };

                        let tokens = if is_blank {
                            hyp.tokens.clone()
                        } else {
                            let mut h = hyp.tokens.clone();
                            h.push(AlignedToken::new(
                                token,
                                tokenizer::decode(&[token], &self.vocabulary),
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
                                .map(|t| t.id.to_string())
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
