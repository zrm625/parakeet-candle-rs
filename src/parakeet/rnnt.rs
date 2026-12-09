use std::num::NonZeroUsize;

use candle::{D, DType, IndexOp, Result, Tensor};
use candle_nn::{Embedding, Linear, Module, VarBuilder};

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::decoder::{Decoder, DecoderState, Transducer, confidence_from_logits};
use crate::parakeet::model::DecodingConfig;
use crate::parakeet::tokenizer;

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct PredictNetworkArgs {
    pub(crate) pred_hidden: usize,
    pub(crate) pred_rnn_layers: usize,
    #[serde(default)]
    pub(crate) rnn_hidden_size: Option<i64>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct JointNetworkArgs {
    pub(crate) joint_hidden: usize,
    pub(crate) activation: JointActivation,
    pub(crate) encoder_hidden: usize,
    pub(crate) pred_hidden: usize,
}

/// The joint network's hidden activation, as NeMo names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum JointActivation {
    Relu,
    Sigmoid,
    Tanh,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct PredictArgs {
    pub(crate) blank_as_pad: bool,
    pub(crate) vocab_size: usize,
    pub(crate) prednet: PredictNetworkArgs,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct JointArgs {
    pub(crate) num_classes: usize,
    pub(crate) vocabulary: Vec<String>,
    pub(crate) jointnet: JointNetworkArgs,
    #[serde(default)]
    pub(crate) num_extra_outputs: usize,
}

#[derive(Debug, Clone)]
struct LstmLayer {
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor,
    b_hh: Tensor,
}

impl LstmLayer {
    fn load(
        input_size: usize,
        hidden_size: usize,
        layer_idx: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        fn try_get_weight(
            vb: &VarBuilder,
            name: &str,
            out_dim: usize,
            in_dim: usize,
        ) -> Option<Tensor> {
            if let Ok(w) = vb.get((out_dim, in_dim), name) {
                return Some(w);
            }
            if let Ok(w) = vb.get((in_dim, out_dim), name) {
                return w.t().ok();
            }
            None
        }

        fn load_weight(
            vb_layer: &VarBuilder,
            vb_root: &VarBuilder,
            vb_nemo: &VarBuilder,
            base: &str,
            layer_idx: usize,
            out_dim: usize,
            in_dim: usize,
        ) -> Result<Tensor> {
            let layer_name = format!("{base}_l{layer_idx}");
            let nemo_name = match base {
                "weight_ih" => Some("Wx"),
                "weight_hh" => Some("Wh"),
                _ => None,
            };
            let candidates = [
                (vb_layer, base),
                (vb_layer, layer_name.as_str()),
                (vb_root, layer_name.as_str()),
                (vb_root, base),
            ];
            for (vb, name) in candidates {
                if let Some(w) = try_get_weight(vb, name, out_dim, in_dim) {
                    return Ok(w);
                }
            }
            if let Some(name) = nemo_name
                && let Some(w) = try_get_weight(vb_nemo, name, out_dim, in_dim)
            {
                return Ok(w);
            }
            Err(candle::Error::Msg(format!(
                "missing lstm weight {base} (layer {layer_idx})"
            )))
        }

        fn load_bias(
            vb_layer: &VarBuilder,
            vb_root: &VarBuilder,
            vb_nemo: &VarBuilder,
            base: &str,
            layer_idx: usize,
            size: usize,
            alt: Option<&str>,
        ) -> Result<Tensor> {
            let layer_name = format!("{base}_l{layer_idx}");
            let candidates = [
                (vb_layer, base),
                (vb_layer, layer_name.as_str()),
                (vb_root, layer_name.as_str()),
                (vb_root, base),
            ];
            for (vb, name) in candidates {
                if let Ok(bias) = vb.get((size,), name) {
                    return Ok(bias);
                }
            }
            if let Some(name) = alt
                && let Ok(bias) = vb_nemo.get((size,), name)
            {
                return Ok(bias);
            }
            Tensor::zeros((size,), vb_root.dtype(), vb_root.device())
        }

        let vb_layer = vb.pp(format!("layer_{layer_idx}"));
        let vb_nemo = vb.pp("lstm").pp(format!("{layer_idx}"));
        let w_ih = load_weight(
            &vb_layer,
            &vb,
            &vb_nemo,
            "weight_ih",
            layer_idx,
            4 * hidden_size,
            input_size,
        )?;
        let w_hh = load_weight(
            &vb_layer,
            &vb,
            &vb_nemo,
            "weight_hh",
            layer_idx,
            4 * hidden_size,
            hidden_size,
        )?;
        let b_ih = load_bias(
            &vb_layer,
            &vb,
            &vb_nemo,
            "bias_ih",
            layer_idx,
            4 * hidden_size,
            Some("bias"),
        )?;
        let b_hh = load_bias(
            &vb_layer,
            &vb,
            &vb_nemo,
            "bias_hh",
            layer_idx,
            4 * hidden_size,
            None,
        )?;
        Ok(Self {
            w_ih,
            w_hh,
            b_ih,
            b_hh,
        })
    }

    fn forward(&self, x: &Tensor, h: &Tensor, c: &Tensor) -> Result<(Tensor, Tensor)> {
        let gates = x.matmul(&self.w_ih.t()?)?.broadcast_add(&self.b_ih)?;
        let gates = gates
            .broadcast_add(&h.matmul(&self.w_hh.t()?)?)?
            .broadcast_add(&self.b_hh)?;
        let chunks = gates.chunk(4, D::Minus1)?;
        let i = candle_nn::ops::sigmoid(&chunks[0])?;
        let f = candle_nn::ops::sigmoid(&chunks[1])?;
        let g = chunks[2].tanh()?;
        let o = candle_nn::ops::sigmoid(&chunks[3])?;
        let c_next = ((&f * c)? + (&i * &g)?)?;
        let h_next = (&o * c_next.tanh()?)?;
        Ok((h_next, c_next))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Lstm {
    layers: Vec<LstmLayer>,
    hidden_size: usize,
    num_layers: usize,
}

impl Lstm {
    pub(crate) fn load(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        batch_first: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        if !batch_first {
            return Err(candle::Error::Msg(
                "only batch_first=true is supported".to_string(),
            ));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let in_size = if i == 0 { input_size } else { hidden_size };
            layers.push(LstmLayer::load(in_size, hidden_size, i, vb.clone())?);
        }
        Ok(Self {
            layers,
            hidden_size,
            num_layers,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        h_c: Option<(Tensor, Tensor)>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let (b, t, _) = x.dims3()?;
        let device = x.device();
        let dtype = x.dtype();

        let mut h_layers: Vec<Tensor> = Vec::with_capacity(self.num_layers);
        let mut c_layers: Vec<Tensor> = Vec::with_capacity(self.num_layers);

        if let Some((h, c)) = h_c {
            for i in 0..self.num_layers {
                h_layers.push(h.narrow(0, i, 1)?.squeeze(0)?);
                c_layers.push(c.narrow(0, i, 1)?.squeeze(0)?);
            }
        } else {
            for _ in 0..self.num_layers {
                h_layers.push(Tensor::zeros((b, self.hidden_size), dtype, device)?);
                c_layers.push(Tensor::zeros((b, self.hidden_size), dtype, device)?);
            }
        }

        let mut outputs = x.clone();
        for layer_idx in 0..self.num_layers {
            let layer = &self.layers[layer_idx];
            let mut h_t = h_layers[layer_idx].clone();
            let mut c_t = c_layers[layer_idx].clone();

            let mut layer_outputs = Vec::with_capacity(t);
            for time_idx in 0..t {
                let x_t = outputs.narrow(1, time_idx, 1)?.squeeze(1)?;
                let (h_next, c_next) = layer.forward(&x_t, &h_t, &c_t)?;
                h_t = h_next;
                c_t = c_next;
                layer_outputs.push(h_t.clone());
            }
            outputs = Tensor::stack(&layer_outputs, 1)?;
            h_layers[layer_idx] = h_t;
            c_layers[layer_idx] = c_t;
        }

        let h = Tensor::stack(&h_layers, 0)?;
        let c = Tensor::stack(&c_layers, 0)?;
        Ok((outputs, (h, c)))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PredictNetwork {
    pred_hidden: usize,
    embed: Embedding,
    dec_rnn: Lstm,
}

impl PredictNetwork {
    pub(crate) fn load(args: &PredictArgs, vb: VarBuilder) -> Result<Self> {
        let vocab = if args.blank_as_pad {
            args.vocab_size + 1
        } else {
            args.vocab_size
        };
        let pred_hidden = args.prednet.pred_hidden;
        let embed = candle_nn::embedding(vocab, pred_hidden, vb.pp("prediction").pp("embed"))?;
        let hidden_size = args
            .prednet
            .rnn_hidden_size
            .and_then(|v| if v > 0 { Some(v as usize) } else { None })
            .unwrap_or(pred_hidden);
        let dec_rnn = Lstm::load(
            pred_hidden,
            hidden_size,
            args.prednet.pred_rnn_layers,
            true,
            vb.pp("prediction").pp("dec_rnn"),
        )?;
        Ok(Self {
            pred_hidden,
            embed,
            dec_rnn,
        })
    }

    pub(crate) fn forward(
        &self,
        y: Option<&Tensor>,
        h_c: Option<(Tensor, Tensor)>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let device = if let Some(y) = y {
            y.device()
        } else if let Some((ref h, _)) = h_c {
            h.device()
        } else {
            self.embed.embeddings().device()
        };
        let embedded = if let Some(y) = y {
            self.embed.forward(y)?
        } else {
            let batch = if let Some((ref h, _)) = h_c {
                h.dims3()?.1
            } else {
                1
            };
            Tensor::zeros((batch, 1, self.pred_hidden), DType::F32, device)?
        };
        self.dec_rnn.forward(&embedded, h_c)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct JointNetwork {
    pred: Linear,
    enc: Linear,
    activation: JointActivation,
    out: Linear,
}

impl JointNetwork {
    pub(crate) fn load(args: &JointArgs, vb: VarBuilder) -> Result<Self> {
        let num_classes = args.num_classes + 1 + args.num_extra_outputs;
        let pred = candle_nn::linear(
            args.jointnet.pred_hidden,
            args.jointnet.joint_hidden,
            vb.pp("pred"),
        )?;
        let enc = candle_nn::linear(
            args.jointnet.encoder_hidden,
            args.jointnet.joint_hidden,
            vb.pp("enc"),
        )?;
        let out = candle_nn::linear(
            args.jointnet.joint_hidden,
            num_classes,
            vb.pp("joint_net").pp(2),
        )?;
        Ok(Self {
            pred,
            enc,
            activation: args.jointnet.activation,
            out,
        })
    }

    pub(crate) fn forward(&self, enc: &Tensor, pred: &Tensor) -> Result<Tensor> {
        let enc = self.enc.forward(enc)?;
        let pred = self.pred.forward(pred)?;
        let enc = enc.unsqueeze(2)?;
        let pred = pred.unsqueeze(1)?;
        let mut x = enc.broadcast_add(&pred)?;
        x = match self.activation {
            JointActivation::Relu => x.relu()?,
            JointActivation::Sigmoid => candle_nn::ops::sigmoid(&x)?,
            JointActivation::Tanh => x.tanh()?,
        };
        self.out.forward(&x)
    }
}

/// Conventional RNN-T decoding: a blank advances one frame.
#[derive(Debug, Clone)]
pub(crate) struct RnntDecoder {
    pub(crate) transducer: Transducer,
    pub(crate) vocabulary: Vec<String>,
    /// The most tokens one frame may emit before decoding moves on.
    pub(crate) max_symbols: NonZeroUsize,
    pub(crate) time_ratio: f64,
}

impl Decoder for RnntDecoder {
    fn vocabulary(&self) -> &[String] {
        &self.vocabulary
    }

    /// Always greedy; `config.decoding` is ignored.
    fn decode(
        &self,
        feature: &Tensor,
        state: &DecoderState,
        _config: &DecodingConfig,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        let length = feature.dim(1)?;
        let tr = self.time_ratio;
        let vocab_size = self.vocabulary.len() + 1;
        let mut hypothesis = Vec::new();
        let mut step = 0usize;
        let mut new_symbols = 0usize;
        let mut state = state.clone();

        while step < length {
            let out = self.transducer.step(&state, &feature.narrow(1, step, 1)?)?;

            let token_logits = out.joint_out.i((0, 0, 0, ..))?;
            let pred_token = token_logits.argmax(D::Minus1)?.to_vec0::<u32>()? as usize;

            let confidence = confidence_from_logits(&token_logits, vocab_size)?;

            if pred_token != self.vocabulary.len() {
                hypothesis.push(AlignedToken::new(
                    pred_token,
                    tokenizer::token_text(pred_token, &self.vocabulary)?,
                    step as f64 * tr,
                    1.0 * tr,
                    confidence,
                ));
                state = out.emit(pred_token);

                new_symbols += 1;
                if new_symbols >= self.max_symbols.get() {
                    step += 1;
                    new_symbols = 0;
                }
            } else {
                step += 1;
                new_symbols = 0;
            }
        }

        Ok((hypothesis, state))
    }
}

/// A transducer whose joint network outputs `joint_out` at every step,
/// whatever the encoder frame and decoder state. Encoder features must have
/// width 2.
#[cfg(test)]
pub(crate) fn constant_transducer(joint_out: &[f32]) -> Transducer {
    frame_transducer(joint_out, &vec![0.0; joint_out.len()])
}

/// A transducer whose joint network outputs `joint_out + tanh(x) * shift`,
/// where `x` is the first feature of the encoder frame, whatever the decoder
/// state. Encoder features must have width 2.
#[cfg(test)]
pub(crate) fn frame_transducer(joint_out: &[f32], shift: &[f32]) -> Transducer {
    use candle::Device;

    let device = Device::Cpu;
    let zeros = VarBuilder::zeros(DType::F32, &device);
    let args = PredictArgs {
        blank_as_pad: true,
        vocab_size: joint_out.len(),
        prednet: PredictNetworkArgs {
            pred_hidden: 2,
            pred_rnn_layers: 1,
            rnn_hidden_size: None,
        },
    };
    let matrix = |data: Vec<f32>, rows: usize| Tensor::from_vec(data, (rows, 2), &device).unwrap();
    // The joint's hidden layer is tanh of the frame; `out` scales its first
    // unit by `shift`.
    let out_weight = shift.iter().flat_map(|&s| [s, 0.0]).collect();
    Transducer {
        predictor: PredictNetwork::load(&args, zeros).unwrap(),
        joint: JointNetwork {
            pred: Linear::new(matrix(vec![0.0; 4], 2), None),
            enc: Linear::new(matrix(vec![1.0, 0.0, 0.0, 1.0], 2), None),
            activation: JointActivation::Tanh,
            out: Linear::new(
                matrix(out_weight, joint_out.len()),
                Some(Tensor::new(joint_out, &device).unwrap()),
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parakeet::decoder::{finishes, test_features};

    fn jointnet(activation: &str) -> serde_json::Result<JointNetworkArgs> {
        serde_json::from_value(serde_json::json!({
            "joint_hidden": 640,
            "activation": activation,
            "encoder_hidden": 1024,
            "pred_hidden": 640,
        }))
    }

    #[test]
    fn joint_activation_parses_known_names() {
        for (name, activation) in [
            ("relu", JointActivation::Relu),
            ("sigmoid", JointActivation::Sigmoid),
            ("tanh", JointActivation::Tanh),
        ] {
            assert_eq!(jointnet(name).unwrap().activation, activation);
        }
    }

    #[test]
    fn joint_activation_rejects_unknown_names() {
        let err = jointnet("rleu").unwrap_err().to_string();
        assert!(err.contains("unknown variant"), "{err}");
    }

    fn vocabulary(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("t{i}")).collect()
    }

    #[test]
    fn greedy_emits_at_most_max_symbols_per_frame() {
        // Token 0 always beats blank (id 2), so only `max_symbols` moves on.
        let decoder = RnntDecoder {
            transducer: constant_transducer(&[1.0, 0.0, 0.0]),
            vocabulary: vocabulary(2),
            max_symbols: NonZeroUsize::new(3).unwrap(),
            time_ratio: 0.08,
        };
        let (tokens, _) = finishes(move || {
            decoder.decode(
                &test_features(4),
                &DecoderState::default(),
                &DecodingConfig::default(),
            )
        })
        .unwrap();
        assert_eq!(tokens.len(), 4 * 3);
        assert!(tokens.iter().all(|t| t.id() == 0));
    }

    #[test]
    fn greedy_blank_advances_one_frame() {
        let decoder = RnntDecoder {
            transducer: constant_transducer(&[0.0, 0.0, 1.0]),
            vocabulary: vocabulary(2),
            max_symbols: NonZeroUsize::new(3).unwrap(),
            time_ratio: 0.08,
        };
        let (tokens, _) = finishes(move || {
            decoder.decode(
                &test_features(4),
                &DecoderState::default(),
                &DecodingConfig::default(),
            )
        })
        .unwrap();
        assert!(tokens.is_empty());
    }
}
