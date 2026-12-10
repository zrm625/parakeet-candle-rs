//! The decoder interface shared by every Parakeet architecture.
//!
//! An architecture is an encoder (shared, see `conformer`) followed by one
//! [`Decoder`]. Adding an architecture means writing one `Decoder` impl and
//! one arm in `model::from_config_value`.

use std::fmt;

use candle::{D, Result, Tensor};
use candle_nn::ops::softmax;

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::ctc::OpenToken;
use crate::parakeet::model::DecodingConfig;
use crate::parakeet::rnnt::{JointNetwork, PredictNetwork};

/// Turns encoder features for one utterance into tokens.
pub(crate) trait Decoder: fmt::Debug + Send + Sync {
    fn vocabulary(&self) -> &[String];

    /// Decodes one window of an utterance.
    ///
    /// `features` is `(1, T, D)` where every one of the `T` frames is valid.
    /// `state` is the decoder state at the first frame. Use
    /// `DecoderState::default()` at the start of an utterance, or the state
    /// returned for the previous window when streaming. `end` says whether
    /// the window ends the utterance. Returns the tokens, timed from the
    /// first frame, and the state after the last frame.
    ///
    /// Callers go through [`decode_window`] or [`decode_last_window`].
    /// They skip a window with `T == 0` unless it ends the utterance, so
    /// implementations may assume `T >= 1` when `end` is
    /// [`WindowEnd::MoreFrames`].
    fn decode(
        &self,
        features: &Tensor,
        state: &DecoderState,
        config: &DecodingConfig,
        end: WindowEnd,
    ) -> Result<(Vec<AlignedToken>, DecoderState)>;
}

/// Whether more frames of the utterance follow the window being decoded.
///
/// A CTC token ends where the next token starts, so CTC holds its last
/// token in the state until the next window or the end of the utterance
/// shows where it ends. The transducers ignore this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WindowEnd {
    /// A later call continues the utterance from the returned state.
    MoreFrames,
    /// The window ends the utterance.
    UtteranceEnd,
}

/// Decodes a window that later windows continue. Returns the tokens and
/// the state to pass with the next window. An empty window yields no
/// tokens and leaves the state unchanged, without running the network.
///
/// Tokens the decoder holds open come out of a later call: pass the
/// utterance's last window, even an empty one, to [`decode_last_window`].
pub(crate) fn decode_window(
    decoder: &dyn Decoder,
    features: &Tensor,
    state: &DecoderState,
    config: &DecodingConfig,
) -> Result<(Vec<AlignedToken>, DecoderState)> {
    if features.dim(1)? == 0 {
        return Ok((Vec::new(), state.clone()));
    }
    decoder.decode(features, state, config, WindowEnd::MoreFrames)
}

/// Decodes the last window of an utterance, which may be empty, and
/// returns every token not yet returned, timed from its first frame.
pub(crate) fn decode_last_window(
    decoder: &dyn Decoder,
    features: &Tensor,
    state: &DecoderState,
    config: &DecodingConfig,
) -> Result<Vec<AlignedToken>> {
    let (tokens, _) = decoder.decode(features, state, config, WindowEnd::UtteranceEnd)?;
    Ok(tokens)
}

/// Decoder state for one utterance, carried from one decode call to the
/// next when an utterance is decoded in pieces.
///
/// The default value is the start of an utterance. Each decoder reads and
/// writes only its own part:
///
/// - Transducers carry the prediction network's LSTM state and usually the
///   last emitted token (see [`DecoderState::forget_last_token`]).
/// - TDT also carries the frames its last step advances past the end of
///   the decoded window, so the next call starts that many frames in.
/// - CTC carries its last token, whose end the next window decides. A
///   label repeated across the boundary continues it.
#[derive(Debug, Clone, Default)]
pub(crate) struct DecoderState {
    predictor: Option<PredictorContext>,
    pending_advance: usize,
    open_token: Option<OpenToken>,
}

#[derive(Debug, Clone)]
struct PredictorContext {
    /// `None` only after [`DecoderState::forget_last_token`].
    last_token: Option<usize>,
    lstm: (Tensor, Tensor),
}

impl DecoderState {
    /// Keeps the LSTM state but feeds a blank (zero) embedding at the next
    /// step instead of the last token.
    ///
    /// Streaming does this after a finalized window that emits no tokens. It
    /// preserves this crate's established streaming output, which the
    /// reference parity test pins. parakeet-mlx instead keeps the last token.
    pub(crate) fn forget_last_token(&mut self) {
        if let Some(ctx) = self.predictor.as_mut() {
            ctx.last_token = None;
        }
    }

    fn after_emitting(token: usize, lstm: (Tensor, Tensor)) -> Self {
        Self {
            predictor: Some(PredictorContext {
                last_token: Some(token),
                lstm,
            }),
            ..Self::default()
        }
    }

    /// TDT: the frames to skip at the start of the next decode call,
    /// because the last step's duration ran past the end of the previous
    /// window.
    pub(crate) fn pending_advance(&self) -> usize {
        self.pending_advance
    }

    /// This state with `frames` left to skip at the start of the next call.
    pub(crate) fn with_pending_advance(self, frames: usize) -> Self {
        Self {
            pending_advance: frames,
            ..self
        }
    }

    /// CTC: the last token, which has no end yet.
    pub(crate) fn open_token(&self) -> Option<&OpenToken> {
        self.open_token.as_ref()
    }

    /// The CTC state with `token` open.
    pub(crate) fn with_open_token(token: Option<OpenToken>) -> Self {
        Self {
            open_token: token,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn last_token(&self) -> Option<usize> {
        self.predictor.as_ref().and_then(|c| c.last_token)
    }
}

/// The prediction and joint networks shared by the TDT and RNNT decoders.
#[derive(Debug, Clone)]
pub(crate) struct Transducer {
    pub(crate) predictor: PredictNetwork,
    pub(crate) joint: JointNetwork,
}

/// One transducer step: the joint output for an encoder frame, and the state
/// to adopt if the step emits a token.
pub(crate) struct TransducerStep {
    pub(crate) joint_out: Tensor,
    lstm: (Tensor, Tensor),
}

impl TransducerStep {
    /// The state after emitting `token` at this step.
    pub(crate) fn emit(&self, token: usize) -> DecoderState {
        DecoderState::after_emitting(token, self.lstm.clone())
    }
}

impl Transducer {
    /// Runs the prediction network from `state` and joins it with
    /// `enc_frame` (shape `(1, 1, D)`).
    pub(crate) fn step(&self, state: &DecoderState, enc_frame: &Tensor) -> Result<TransducerStep> {
        let (decoder_out, lstm) = match &state.predictor {
            None => self.predictor.forward(None, None)?,
            Some(ctx) => match ctx.last_token {
                Some(tok) => {
                    let input = Tensor::from_vec(vec![tok as i64], (1, 1), enc_frame.device())?;
                    self.predictor
                        .forward(Some(&input), Some(ctx.lstm.clone()))?
                }
                None => self.predictor.forward(None, Some(ctx.lstm.clone()))?,
            },
        };
        let joint_out = self.joint.forward(enc_frame, &decoder_out)?;
        Ok(TransducerStep { joint_out, lstm })
    }
}

pub(crate) fn confidence_from_logits(logits: &Tensor, vocab_size: usize) -> Result<f64> {
    let probs = softmax(logits, D::Minus1)?;
    let log_probs = (&probs + 1e-10)?.log()?;
    let entropy = (&probs * &log_probs)?.sum_all()?.neg()?;
    let entropy = entropy.to_vec0::<f32>()? as f64;
    let max_entropy = (vocab_size as f64).ln();
    Ok(1.0 - (entropy / max_entropy))
}

/// The entropy of each frame's distribution. `probs` is `(1, T, V)`.
pub(crate) fn frame_entropies(probs: &Tensor) -> Result<Vec<f32>> {
    let log_probs = (probs + 1e-10)?.log()?;
    (probs * &log_probs)?
        .sum(D::Minus1)?
        .neg()?
        .squeeze(0)?
        .to_vec1::<f32>()
}

/// Confidence from the mean frame entropy over a span.
pub(crate) fn confidence_from_entropy(mean_entropy: f64, vocab_size: usize) -> f64 {
    let max_entropy = (vocab_size as f64).ln();
    1.0 - (mean_entropy / max_entropy)
}

/// Runs `f` on another thread and returns its result, or panics if it takes
/// more than ten seconds. Tests of decoder progress use it so that a decoder
/// that never terminates fails instead of hanging the test run.
#[cfg(test)]
pub(crate) fn finishes<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    use std::sync::mpsc::RecvTimeoutError;

    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(std::time::Duration::from_secs(10)) {
        Ok(value) => value,
        Err(RecvTimeoutError::Timeout) => panic!("decoding did not finish within 10 s"),
        Err(RecvTimeoutError::Disconnected) => match handle.join() {
            Err(panic) => std::panic::resume_unwind(panic),
            Ok(()) => unreachable!("the thread sends before it exits"),
        },
    }
}

/// Zero encoder features of shape `(1, frames, 2)`, for decoders built with
/// `rnnt::constant_transducer`.
#[cfg(test)]
pub(crate) fn test_features(frames: usize) -> Tensor {
    Tensor::zeros((1, frames, 2), candle::DType::F32, &candle::Device::Cpu).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::{DType, Device};

    #[derive(Debug)]
    struct PanicsOnDecode;

    impl Decoder for PanicsOnDecode {
        fn vocabulary(&self) -> &[String] {
            &[]
        }
        fn decode(
            &self,
            _: &Tensor,
            _: &DecoderState,
            _: &DecodingConfig,
            _: WindowEnd,
        ) -> Result<(Vec<AlignedToken>, DecoderState)> {
            panic!("decode must not run on an empty window")
        }
    }

    #[test]
    fn default_state_is_start_of_utterance() {
        assert_eq!(DecoderState::default().last_token(), None);
    }

    #[test]
    fn empty_window_skips_decoder_and_keeps_state() {
        let lstm = (
            Tensor::zeros((1, 1, 2), DType::F32, &Device::Cpu).unwrap(),
            Tensor::zeros((1, 1, 2), DType::F32, &Device::Cpu).unwrap(),
        );
        let state = DecoderState::after_emitting(7, lstm);
        let features = Tensor::zeros((1, 0, 4), DType::F32, &Device::Cpu).unwrap();
        let (tokens, next) = decode_window(
            &PanicsOnDecode,
            &features,
            &state,
            &DecodingConfig::default(),
        )
        .unwrap();
        assert!(tokens.is_empty());
        assert_eq!(next.last_token(), Some(7));
    }

    #[test]
    fn forget_last_token_keeps_lstm_state() {
        let lstm = (
            Tensor::zeros((1, 1, 2), DType::F32, &Device::Cpu).unwrap(),
            Tensor::zeros((1, 1, 2), DType::F32, &Device::Cpu).unwrap(),
        );
        let mut state = DecoderState::after_emitting(7, lstm);
        state.forget_last_token();
        assert_eq!(state.last_token(), None);
        assert!(state.predictor.is_some(), "LSTM state must survive");

        let mut start = DecoderState::default();
        start.forget_last_token();
        assert!(start.predictor.is_none());
    }

    #[test]
    fn confidence_from_logits_uniform_distribution() {
        let logits = Tensor::zeros((4,), DType::F32, &Device::Cpu).unwrap();
        let conf = confidence_from_logits(&logits, 4).unwrap();
        assert!(
            conf < 0.1,
            "uniform distribution should have low confidence, got {conf}"
        );
    }

    #[test]
    fn confidence_from_logits_peaked_distribution() {
        let data = vec![-100.0f32, -100.0, 100.0, -100.0];
        let logits = Tensor::from_vec(data, (4,), &Device::Cpu).unwrap();
        let conf = confidence_from_logits(&logits, 4).unwrap();
        assert!(
            conf > 0.9,
            "peaked distribution should have high confidence, got {conf}"
        );
    }

    #[test]
    fn confidence_from_entropy_returns_valid_range() {
        let mut data = vec![0.1f32; 12];
        for i in 0..3 {
            data[i * 4] = 0.7;
        }
        let probs = Tensor::from_vec(data, (1, 3, 4), &Device::Cpu).unwrap();
        let entropies = frame_entropies(&probs).unwrap();
        let mean = entropies.iter().map(|&e| f64::from(e)).sum::<f64>() / 3.0;
        let conf = confidence_from_entropy(mean, 4);
        assert!(
            conf > 0.0,
            "confidence should be positive for peaked distribution, got {conf}"
        );
        assert!(conf <= 1.0, "confidence should be <= 1.0, got {conf}");
    }
}
