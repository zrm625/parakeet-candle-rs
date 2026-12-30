use std::num::NonZeroUsize;

use candle::{D, DType, Result, Tensor};
use candle_nn::{Embedding, Linear, Module, VarBuilder};

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::decoder::{
    Decoder, DecoderState, GreedySteps, Transducer, WindowEnd, argmax, confidence_from_logits,
};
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

/// One LSTM layer. `bias` is the sum of the input and hidden biases, which
/// is all the gate computation needs.
#[derive(Debug, Clone)]
struct LstmLayer {
    w_ih: Tensor,
    w_hh: Tensor,
    bias: Tensor,
}

impl LstmLayer {
    /// Loads layer `layer_idx` from one of two weight layouts, chosen by
    /// whether `lstm.{layer_idx}.Wx` exists:
    ///
    /// - MLX: `lstm.{i}.Wx`, `lstm.{i}.Wh` and one combined `lstm.{i}.bias`.
    /// - PyTorch: `weight_ih`, `weight_hh`, `bias_ih` and `bias_hh`, each
    ///   under `layer_{i}.{name}`, `layer_{i}.{name}_l{i}`, `{name}_l{i}` or
    ///   `{name}`.
    ///
    /// Every tensor of the chosen layout is required. A missing one is an
    /// error that names the paths tried.
    fn load(
        input_size: usize,
        hidden_size: usize,
        layer_idx: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let gates = 4 * hidden_size;
        let vb_mlx = vb.pp("lstm").pp(layer_idx);
        if vb_mlx.contains_tensor("Wx") {
            let mlx = |name: &str| [(vb_mlx.clone(), name.to_string())];
            return Ok(Self {
                w_ih: load_weight(&mlx("Wx"), gates, input_size)?,
                w_hh: load_weight(&mlx("Wh"), gates, hidden_size)?,
                bias: load_bias(&mlx("bias"), gates)?,
            });
        }

        let vb_layer = vb.pp(format!("layer_{layer_idx}"));
        let pytorch = |base: &str| {
            let indexed = format!("{base}_l{layer_idx}");
            [
                (vb_layer.clone(), base.to_string()),
                (vb_layer.clone(), indexed.clone()),
                (vb.clone(), indexed),
                (vb.clone(), base.to_string()),
            ]
        };
        let w_ih = load_weight(&pytorch("weight_ih"), gates, input_size)?;
        let w_hh = load_weight(&pytorch("weight_hh"), gates, hidden_size)?;
        let b_ih = load_bias(&pytorch("bias_ih"), gates)?;
        let b_hh = load_bias(&pytorch("bias_hh"), gates)?;
        Ok(Self {
            w_ih,
            w_hh,
            bias: (b_ih + b_hh)?,
        })
    }

    fn forward(&self, x: &Tensor, h: &Tensor, c: &Tensor) -> Result<(Tensor, Tensor)> {
        let gates = x.matmul(&self.w_ih.t()?)?.broadcast_add(&self.bias)?;
        let gates = gates.broadcast_add(&h.matmul(&self.w_hh.t()?)?)?;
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

/// The first of `candidates` that exists, or an error naming every path
/// tried.
fn find_tensor<'a, 'v>(
    candidates: &'a [(VarBuilder<'v>, String)],
) -> Result<(&'a VarBuilder<'v>, &'a str)> {
    candidates
        .iter()
        .find(|(vb, name)| vb.contains_tensor(name))
        .map(|(vb, name)| (vb, name.as_str()))
        .ok_or_else(|| {
            let tried: Vec<String> = candidates
                .iter()
                .map(|(vb, name)| tensor_path(vb, name))
                .collect();
            candle::Error::Msg(format!("missing LSTM tensor; tried {}", tried.join(", ")))
        })
}

fn tensor_path(vb: &VarBuilder, name: &str) -> String {
    let prefix = vb.prefix();
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Loads an `(out_dim, in_dim)` weight, also accepting it stored transposed.
fn load_weight(
    candidates: &[(VarBuilder, String)],
    out_dim: usize,
    in_dim: usize,
) -> Result<Tensor> {
    let (vb, name) = find_tensor(candidates)?;
    match vb.get((out_dim, in_dim), name) {
        Ok(w) => Ok(w),
        Err(err) => vb
            .get((in_dim, out_dim), name)
            .and_then(|w| w.t())
            .map_err(|_| err),
    }
}

fn load_bias(candidates: &[(VarBuilder, String)], size: usize) -> Result<Tensor> {
    let (vb, name) = find_tensor(candidates)?;
    vb.get((size,), name)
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

    /// Projects encoder features to the joint's hidden width, for
    /// [`join`](Self::join). Each frame is projected on its own, so a whole
    /// window can be projected once instead of frame by frame.
    pub(crate) fn project_encoder(&self, enc: &Tensor) -> Result<Tensor> {
        self.enc.forward(enc)
    }

    /// Projects the prediction network's output, for [`join`](Self::join).
    pub(crate) fn project_prediction(&self, pred: &Tensor) -> Result<Tensor> {
        self.pred.forward(pred)
    }

    /// The logits for projected encoder features `(B, T, H)` and a projected
    /// prediction `(B, U, H)`, shaped `(B, T, U, outputs)`.
    pub(crate) fn join(&self, enc: &Tensor, pred: &Tensor) -> Result<Tensor> {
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

    /// Always greedy; `config.decoding` is ignored, since `ParakeetModel`
    /// rejects beam search for RNNT before decoding.
    fn decode(
        &self,
        feature: &Tensor,
        state: &DecoderState,
        _config: &DecodingConfig,
        _end: WindowEnd,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        let length = feature.dim(1)?;
        let tr = self.time_ratio;
        let vocab_size = self.vocabulary.len() + 1;
        let mut hypothesis = Vec::new();
        let mut step = 0usize;
        let mut new_symbols = 0usize;
        let mut steps = GreedySteps::new(&self.transducer, feature, state)?;

        while step < length {
            let token_logits = steps.logits(step)?;
            let pred_token = argmax(&token_logits);

            if pred_token != self.vocabulary.len() {
                let confidence = confidence_from_logits(&token_logits, vocab_size);
                hypothesis.push(AlignedToken::new(
                    pred_token,
                    tokenizer::token_text(pred_token, &self.vocabulary)?,
                    step as f64 * tr,
                    1.0 * tr,
                    confidence,
                ));
                steps.emit(pred_token)?;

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

        Ok((hypothesis, steps.into_state()))
    }
}

/// A transducer with random weights, three tokens and a blank. Encoder
/// features must have width 2.
#[cfg(test)]
pub(crate) fn random_transducer() -> Transducer {
    let vb = VarBuilder::from_varmap(&candle_nn::VarMap::new(), DType::F32, &candle::Device::Cpu);
    let size = 2;
    let predictor = PredictNetwork {
        pred_hidden: size,
        embed: candle_nn::embedding(4, size, vb.pp("embed")).unwrap(),
        dec_rnn: Lstm {
            layers: vec![LstmLayer {
                w_ih: Tensor::randn(0f32, 1.0, (4 * size, size), vb.device()).unwrap(),
                w_hh: Tensor::randn(0f32, 1.0, (4 * size, size), vb.device()).unwrap(),
                bias: Tensor::randn(0f32, 1.0, 4 * size, vb.device()).unwrap(),
            }],
            hidden_size: size,
            num_layers: 1,
        },
    };
    let joint = JointNetwork {
        pred: candle_nn::linear(size, size, vb.pp("pred")).unwrap(),
        enc: candle_nn::linear(size, size, vb.pp("enc")).unwrap(),
        activation: JointActivation::Tanh,
        out: candle_nn::linear(size, 4, vb.pp("out")).unwrap(),
    };
    Transducer { predictor, joint }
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
                WindowEnd::UtteranceEnd,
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
                WindowEnd::UtteranceEnd,
            )
        })
        .unwrap();
        assert!(tokens.is_empty());
    }

    /// Loads a one-layer LSTM (input 2, hidden 1) under `dec_rnn` from the
    /// named tensors.
    fn load_lstm(tensors: &[(&str, &[f32])]) -> Result<Lstm> {
        use candle::Device;
        use std::collections::HashMap;

        let device = Device::Cpu;
        let tensors: HashMap<String, Tensor> = tensors
            .iter()
            .map(|(name, data)| {
                let shape: &[usize] = if name.contains("bias") {
                    &[4]
                } else if name.contains("ih") || name.ends_with("Wx") {
                    &[4, 2]
                } else {
                    &[4, 1]
                };
                let t = Tensor::from_slice(data, shape, &device).unwrap();
                (format!("dec_rnn.{name}"), t)
            })
            .collect();
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        Lstm::load(2, 1, 1, true, vb.pp("dec_rnn"))
    }

    const W_IH: &[f32] = &[0.0; 8];
    const W_HH: &[f32] = &[0.0; 4];
    const B_IH: &[f32] = &[1.0, 2.0, 3.0, 4.0];
    const B_HH: &[f32] = &[10.0, 20.0, 30.0, 40.0];

    fn bias(lstm: &Lstm) -> Vec<f32> {
        lstm.layers[0].bias.to_vec1().unwrap()
    }

    #[test]
    fn lstm_mlx_layout_uses_combined_bias() {
        let lstm = load_lstm(&[
            ("lstm.0.Wx", W_IH),
            ("lstm.0.Wh", W_HH),
            ("lstm.0.bias", B_IH),
        ])
        .unwrap();
        assert_eq!(bias(&lstm), B_IH);
    }

    #[test]
    fn lstm_mlx_layout_requires_bias() {
        let err = load_lstm(&[("lstm.0.Wx", W_IH), ("lstm.0.Wh", W_HH)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing LSTM tensor"), "{err}");
        assert!(err.contains("dec_rnn.lstm.0.bias"), "{err}");
    }

    #[test]
    fn lstm_pytorch_layout_sums_both_biases() {
        let lstm = load_lstm(&[
            ("weight_ih_l0", W_IH),
            ("weight_hh_l0", W_HH),
            ("bias_ih_l0", B_IH),
            ("bias_hh_l0", B_HH),
        ])
        .unwrap();
        assert_eq!(bias(&lstm), [11.0, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn lstm_pytorch_layout_requires_each_bias() {
        for (present, missing) in [("bias_hh_l0", "bias_ih"), ("bias_ih_l0", "bias_hh")] {
            let err = load_lstm(&[
                ("weight_ih_l0", W_IH),
                ("weight_hh_l0", W_HH),
                (present, B_IH),
            ])
            .unwrap_err()
            .to_string();
            assert_eq!(
                err,
                format!(
                    "missing LSTM tensor; tried dec_rnn.layer_0.{missing}, \
                     dec_rnn.layer_0.{missing}_l0, dec_rnn.{missing}_l0, dec_rnn.{missing}"
                )
            );
        }
    }
}
