use candle::{D, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Module, VarBuilder, ops::log_softmax};

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::conformer::load_conv1d_weight;
use crate::parakeet::decoder::{
    Decoder, DecoderState, WindowEnd, confidence_from_entropy, frame_entropies,
};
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

    /// Always greedy; `config` is ignored, since `ParakeetModel` rejects beam
    /// search for CTC before decoding.
    ///
    /// A token's span runs until the next token starts, so unless `end` is
    /// [`WindowEnd::UtteranceEnd`] the window's last token is not returned
    /// but carried in the state, and a later call returns it. Its timing
    /// is then relative to that call's first frame, so its start is
    /// negative. Timings and confidences don't depend on how the frames are
    /// split into calls.
    fn decode(
        &self,
        features: &Tensor,
        state: &DecoderState,
        _config: &DecodingConfig,
        end: WindowEnd,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        let blank = self.vocabulary.len();
        let (labels, entropies) = if features.dim(1)? == 0 {
            (Vec::new(), Vec::new())
        } else {
            let logits = self.head.forward(features)?;
            let labels = logits.argmax(D::Minus1)?.squeeze(0)?.to_vec1::<u32>()?;
            (labels, frame_entropies(&logits.exp()?)?)
        };
        let (spans, open) = token_spans(&labels, &entropies, blank, state.open_token(), end);
        let tr = self.time_ratio;
        let vocab_size = blank + 1;
        let tokens = spans
            .into_iter()
            .map(|span| {
                Ok(AlignedToken::new(
                    span.id,
                    tokenizer::token_text(span.id, &self.vocabulary)?,
                    span.start as f64 * tr,
                    span.end as f64 * tr - span.start as f64 * tr,
                    confidence_from_entropy(span.mean_entropy, vocab_size),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((tokens, DecoderState::with_open_token(open)))
    }
}

/// A token whose end is not known yet, carried from one decode call to the
/// next. Frames are counted from the next call's first frame, so they are
/// negative.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OpenToken {
    id: usize,
    start: isize,
    /// One past the last frame labelled `id`. Equal to 0 when the previous
    /// call's last frame was, so a leading run of `id` continues this token.
    label_end: isize,
    /// Entropy summed over the frames from `start` to the end of the
    /// frames decoded so far, and from `start` to `label_end`.
    entropy: f64,
    label_entropy: f64,
}

impl OpenToken {
    /// The span if the next token starts at `next_start`.
    fn ended_by_next(&self, next_start: isize) -> Span {
        Span::new(self.id, self.start, next_start, self.entropy)
    }

    /// The span at the end of the utterance: up to its last labelled frame.
    fn ended_by_utterance(&self) -> Span {
        Span::new(self.id, self.start, self.label_end, self.label_entropy)
    }
}

/// A finished token over frames `start..end`, relative to the decode
/// call's first frame.
#[derive(Debug, Clone, PartialEq)]
struct Span {
    id: usize,
    start: isize,
    end: isize,
    mean_entropy: f64,
}

impl Span {
    fn new(id: usize, start: isize, end: isize, entropy: f64) -> Self {
        Self {
            id,
            start,
            end,
            mean_entropy: entropy / (end - start) as f64,
        }
    }
}

/// Collapses per-frame labels into token spans.
///
/// Adjacent equal labels collapse into one token, and a blank between two
/// equal labels separates them. A token's span runs until the next token
/// starts; the utterance's last token ends after its last non-blank frame.
/// `entropies` holds each frame's entropy, for the confidence.
///
/// `open` is the previous call's last token, or `None` at the start of an
/// utterance. The tokens this call finishes are returned; unless `end` is
/// [`WindowEnd::UtteranceEnd`], the last token stays open and is returned
/// for the next call.
fn token_spans(
    labels: &[u32],
    entropies: &[f32],
    blank: usize,
    open: Option<&OpenToken>,
    end: WindowEnd,
) -> (Vec<Span>, Option<OpenToken>) {
    let mut spans = Vec::new();
    let mut open = open.cloned();
    for (t, (&label, &entropy)) in labels.iter().zip(entropies).enumerate() {
        let label = label as usize;
        let t = t as isize;
        let continues = open
            .as_ref()
            .is_some_and(|token| token.id == label && token.label_end == t);
        if label != blank && !continues {
            if let Some(token) = open.take() {
                spans.push(token.ended_by_next(t));
            }
            open = Some(OpenToken {
                id: label,
                start: t,
                label_end: t,
                entropy: 0.0,
                label_entropy: 0.0,
            });
        }
        if let Some(token) = open.as_mut() {
            token.entropy += f64::from(entropy);
            if token.id == label {
                token.label_end = t + 1;
                token.label_entropy = token.entropy;
            }
        }
    }
    match end {
        WindowEnd::UtteranceEnd => {
            spans.extend(open.map(|token| token.ended_by_utterance()));
            (spans, None)
        }
        WindowEnd::MoreFrames => {
            // Count the open token's frames from the next call's first frame.
            let frames = labels.len() as isize;
            let open = open.map(|token| OpenToken {
                start: token.start - frames,
                label_end: token.label_end - frames,
                ..token
            });
            (spans, open)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::decoder::{decode_last_window, decode_window, test_features};

    const B: u32 = 9;

    /// `(id, start, end)` of each token from decoding `labels` in one call,
    /// each frame with entropy 1.
    fn whole(labels: &[u32]) -> Vec<(usize, isize, isize)> {
        split(labels, &[labels.len()])
    }

    /// Decodes `labels` in calls of `sizes` frames, which must sum to the
    /// label count, and returns `(id, start, end)` in utterance frames.
    fn split(labels: &[u32], sizes: &[usize]) -> Vec<(usize, isize, isize)> {
        split_spans(labels, &vec![1.0; labels.len()], sizes)
            .into_iter()
            .map(|s| (s.id, s.start, s.end))
            .collect()
    }

    fn split_spans(labels: &[u32], entropies: &[f32], sizes: &[usize]) -> Vec<Span> {
        assert_eq!(sizes.iter().sum::<usize>(), labels.len());
        let mut spans = Vec::new();
        let mut open = None;
        let mut offset = 0;
        for (i, &size) in sizes.iter().enumerate() {
            let end = if i + 1 == sizes.len() {
                WindowEnd::UtteranceEnd
            } else {
                WindowEnd::MoreFrames
            };
            let range = offset..offset + size;
            let (done, next) = token_spans(
                &labels[range.clone()],
                &entropies[range],
                9,
                open.as_ref(),
                end,
            );
            spans.extend(done.into_iter().map(|s| Span {
                start: s.start + offset as isize,
                end: s.end + offset as isize,
                ..s
            }));
            open = next;
            offset += size;
        }
        assert!(open.is_none(), "the last call closes every token");
        spans
    }

    #[test]
    fn adjacent_repeats_collapse() {
        assert_eq!(whole(&[1, 1, 2, 2, B]), vec![(1, 0, 2), (2, 2, 4)]);
    }

    #[test]
    fn blank_separates_repeated_labels() {
        assert_eq!(whole(&[1, B, 1]), vec![(1, 0, 2), (1, 2, 3)]);
    }

    #[test]
    fn spans_skip_leading_blanks_and_trim_trailing_ones() {
        assert_eq!(whole(&[B, 3, B, B, 4, B, B]), vec![(3, 1, 4), (4, 4, 5)]);
        assert!(whole(&[B, B]).is_empty());
        assert!(whole(&[]).is_empty());
    }

    #[test]
    fn repeat_across_calls_collapses() {
        // Labels [1, 1] split across two calls give one token, as unsplit.
        assert_eq!(split(&[1, 1], &[1, 1]), vec![(1, 0, 2)]);
        assert_eq!(split(&[1, 1, 2], &[1, 2]), vec![(1, 0, 2), (2, 2, 3)]);
        // A blank at the end of the previous call separates them.
        assert_eq!(split(&[1, B, 1], &[2, 1]), vec![(1, 0, 2), (1, 2, 3)]);
    }

    #[test]
    fn a_call_returns_only_tokens_it_has_ended() {
        let (spans, open) = token_spans(&[1, B, 2, B], &[1.0; 4], 9, None, WindowEnd::MoreFrames);
        assert_eq!(spans, vec![Span::new(1, 0, 2, 2.0)]);
        let open = open.unwrap();
        assert_eq!((open.id, open.start, open.label_end), (2, -2, -1));
        // An empty last call ends it after its last labelled frame.
        let (spans, open) = token_spans(&[], &[], 9, Some(&open), WindowEnd::UtteranceEnd);
        assert_eq!(spans, vec![Span::new(2, -2, -1, 1.0)]);
        assert!(open.is_none());
    }

    #[test]
    fn empty_last_window_returns_the_open_token() {
        // Zero weights label every frame 0 ("a").
        let args = ConvASRDecoderArgs {
            feat_in: 2,
            num_classes: 2,
            vocabulary: vec!["a".to_string(), "b".to_string()],
        };
        let vb = VarBuilder::zeros(candle::DType::F32, &candle::Device::Cpu);
        let decoder = CtcDecoder {
            head: ConvASRDecoder::load(&args, vb).unwrap(),
            vocabulary: args.vocabulary,
            time_ratio: 0.08,
        };
        let config = DecodingConfig::default();
        let (tokens, state) = decode_window(
            &decoder,
            &test_features(3),
            &DecoderState::default(),
            &config,
        )
        .unwrap();
        assert!(tokens.is_empty(), "{tokens:?}");
        let tokens = decode_last_window(&decoder, &test_features(0), &state, &config).unwrap();
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens[0].text(), "a");
        assert!((tokens[0].start() + 0.24).abs() < 1e-9, "{tokens:?}");
        assert!(tokens[0].end().abs() < 1e-9, "{tokens:?}");
    }

    /// Every way to split the frames into calls gives the same spans and
    /// confidences as one call.
    #[test]
    fn spans_do_not_depend_on_how_frames_are_split() {
        let labels = [B, 1, 1, B, 1, 2, 2, B, B, 3, B, 3, 3, B];
        let entropies: Vec<f32> = (0..labels.len())
            .map(|t| 0.1 * (t % 5) as f32 + 0.05)
            .collect();
        let expected = split_spans(&labels, &entropies, &[labels.len()]);
        assert_eq!(
            expected
                .iter()
                .map(|s| (s.id, s.start, s.end))
                .collect::<Vec<_>>(),
            vec![(1, 1, 4), (1, 4, 5), (2, 5, 9), (3, 9, 11), (3, 11, 13)]
        );
        // Each bit of `mask` is a split after that frame.
        for mask in 0u32..1 << (labels.len() - 1) {
            let mut sizes = Vec::new();
            let mut size = 0;
            for t in 0..labels.len() {
                size += 1;
                if t + 1 == labels.len() || mask & (1 << t) != 0 {
                    sizes.push(size);
                    size = 0;
                }
            }
            assert_eq!(
                split_spans(&labels, &entropies, &sizes),
                expected,
                "calls of {sizes:?} frames"
            );
        }
    }
}
