use candle::{D, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Module, VarBuilder, ops::log_softmax};

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::conformer::load_conv1d_weight;
use crate::parakeet::decoder::{Decoder, DecoderState, confidence_from_span};
use crate::parakeet::model::DecodingConfig;
use crate::parakeet::tokenizer;

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct ConvASRDecoderArgs {
    pub(crate) feat_in: usize,
    /// Classes excluding blank. As in NeMo, zero or less means "the size of
    /// the vocabulary"; any other value must equal it.
    pub(crate) num_classes: i64,
    pub(crate) vocabulary: Vec<String>,
}

impl ConvASRDecoderArgs {
    /// Checks that `num_classes` agrees with the vocabulary. `key` names
    /// this head in the config, for the error message.
    pub(crate) fn validate(&self, key: &str) -> Result<()> {
        let vocabulary = self.vocabulary.len();
        if self.num_classes > 0 && self.num_classes as u64 != vocabulary as u64 {
            return Err(candle::Error::Msg(format!(
                "{key}.num_classes is {} but {key}.vocabulary has {vocabulary} entries",
                self.num_classes
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct AuxCTCArgs {
    pub(crate) decoder: ConvASRDecoderArgs,
}

#[derive(Debug, Clone)]
pub(crate) struct ConvASRDecoder {
    conv: Conv1d,
}

impl ConvASRDecoder {
    /// Loads the head of `args`, which [`ConvASRDecoderArgs::validate`] has
    /// accepted: one output per vocabulary entry, plus blank.
    ///
    /// `vb` is the head's prefix. As in NeMo, its only layer is the 1-wide
    /// convolution `decoder_layers.0`.
    pub(crate) fn load(args: &ConvASRDecoderArgs, vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("decoder_layers").pp(0);
        let num_classes = args.vocabulary.len() + 1;
        let cfg = Conv1dConfig {
            padding: 0,
            stride: 1,
            groups: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let weight = load_conv1d_weight(&vb, "weight", num_classes, args.feat_in, 1)?;
        let bias = vb.get((num_classes,), "bias")?;
        let conv = Conv1d::new(weight, Some(bias), cfg);
        Ok(Self { conv })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.transpose(1, 2)?; // (B, C, T)
        let logits = self.conv.forward(&x)?;
        let logits = logits.transpose(1, 2)?; // (B, T, C)
        log_softmax(&logits, D::Minus1)
    }
}

/// Greedy CTC decoding: collapse repeats, drop blanks.
#[derive(Debug, Clone)]
pub(crate) struct CtcDecoder {
    pub(crate) head: ConvASRDecoder,
    pub(crate) vocabulary: Vec<String>,
    pub(crate) time_ratio: f64,
}

impl Decoder for CtcDecoder {
    fn vocabulary(&self) -> &[String] {
        &self.vocabulary
    }

    /// Always greedy; `config` is ignored. `state` carries the label of the
    /// previous call's last frame, so a repeat across calls collapses.
    fn decode(
        &self,
        features: &Tensor,
        state: &DecoderState,
        _config: &DecodingConfig,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        let logits = self.head.forward(features)?;
        let probs = logits.exp()?;
        let tr = self.time_ratio;
        let blank = self.vocabulary.len();
        let vocab_size = blank + 1;

        let best_tokens = logits.argmax(D::Minus1)?.squeeze(0)?.to_vec1::<u32>()?;
        let hypothesis = token_spans(&best_tokens, blank, state.previous_label())
            .into_iter()
            .map(|(id, start, end)| {
                let span_probs = probs.narrow(1, start, end - start)?;
                Ok(AlignedToken::new(
                    id,
                    tokenizer::token_text(id, &self.vocabulary)?,
                    start as f64 * tr,
                    end as f64 * tr - start as f64 * tr,
                    confidence_from_span(&span_probs, vocab_size)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        // `decode_frames` never passes an empty window.
        let last = best_tokens.last().map_or(blank, |&label| label as usize);
        Ok((hypothesis, DecoderState::after_label(last)))
    }
}

/// Collapses per-frame labels into `(token, start_frame, end_frame)` spans.
///
/// Adjacent equal labels collapse into one token, and a blank between two
/// equal labels separates them. A token's span runs until the next token
/// starts; the last one ends after its last non-blank frame.
///
/// `previous` is the label of the frame before `labels[0]`, from the
/// previous decode call, or `None` at the start of an utterance. A leading
/// run of that label continues the previous call's token, so it emits
/// nothing.
fn token_spans(
    labels: &[u32],
    blank: usize,
    previous: Option<usize>,
) -> Vec<(usize, usize, usize)> {
    let mut spans = Vec::new();
    // The token being built and the frame where it started.
    let mut current: Option<(usize, usize)> = None;
    let mut previous = previous;
    for (t, &label) in labels.iter().enumerate() {
        let label = label as usize;
        let repeat = previous == Some(label);
        previous = Some(label);
        if label == blank || repeat {
            continue;
        }
        if let Some((id, start)) = current {
            spans.push((id, start, t));
        }
        current = Some((label, t));
    }
    if let Some((id, start)) = current {
        let last_non_blank = (start..labels.len())
            .rev()
            .find(|&t| labels[t] as usize != blank)
            .unwrap_or(labels.len().saturating_sub(1));
        spans.push((id, start, last_non_blank + 1));
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::token_spans;

    const B: u32 = 9;

    #[test]
    fn adjacent_repeats_collapse() {
        assert_eq!(
            token_spans(&[1, 1, 2, 2, B], 9, None),
            vec![(1, 0, 2), (2, 2, 4)]
        );
    }

    #[test]
    fn blank_separates_repeated_labels() {
        assert_eq!(token_spans(&[1, B, 1], 9, None), vec![(1, 0, 2), (1, 2, 3)]);
    }

    #[test]
    fn spans_skip_leading_blanks_and_trim_trailing_ones() {
        assert_eq!(
            token_spans(&[B, 3, B, B, 4, B, B], 9, None),
            vec![(3, 1, 4), (4, 4, 5)]
        );
        assert!(token_spans(&[B, B], 9, None).is_empty());
        assert!(token_spans(&[], 9, None).is_empty());
    }

    #[test]
    fn repeat_across_calls_collapses() {
        // Labels [1, 1] split across two calls give one token, as unsplit.
        assert_eq!(token_spans(&[1], 9, None), vec![(1, 0, 1)]);
        assert!(token_spans(&[1], 9, Some(1)).is_empty());
        assert_eq!(token_spans(&[1, 2], 9, Some(1)), vec![(2, 1, 2)]);
        // A blank at the end of the previous call separates them.
        assert_eq!(token_spans(&[1], 9, Some(9)), vec![(1, 0, 1)]);
    }
}
