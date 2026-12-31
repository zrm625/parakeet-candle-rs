use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::rc::Rc;

use candle::{D, DType, Result, Tensor};
#[cfg(test)]
use candle_nn::Linear;
use candle_nn::{Embedding, Module, VarBuilder};

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::decoder::{
    Decoder, DecoderState, GreedySteps, Prediction, Transducer, WindowEnd, argmax,
    confidence_from_logits,
};
use crate::parakeet::linear::{WeightFormat, WeightedLinear};
use crate::parakeet::model::{DecodingConfig, RnntBeamConfig};
use crate::parakeet::tokenizer;
use crate::parakeet::words::{Emission, Position};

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
    w_ih: WeightedLinear,
    w_hh: WeightedLinear,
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
        format: WeightFormat,
        vb: VarBuilder,
    ) -> Result<Self> {
        // Keep decoder LSTM at least Q8_0 (tiny compared to encoder, very sensitive).
        let lstm_fmt = if format.is_quantized() {
            WeightFormat::Q8
        } else {
            WeightFormat::Float32
        };
        let gates = 4 * hidden_size;
        let vb_mlx = vb.pp("lstm").pp(layer_idx);
        if vb_mlx.contains_tensor("Wx") {
            let bias = load_bias(&[(vb_mlx.clone(), "bias".to_string())], gates)?;
            let w_ih =
                WeightedLinear::load(lstm_fmt, &vb_mlx, (gates, input_size), Some(bias), |vb| {
                    load_weight(&[(vb, "Wx".to_string())], gates, input_size)
                })?;
            let w_hh = WeightedLinear::load(lstm_fmt, &vb_mlx, (gates, hidden_size), None, |vb| {
                load_weight(&[(vb, "Wh".to_string())], gates, hidden_size)
            })?;
            return Ok(Self { w_ih, w_hh });
        }

        fn pytorch_candidates<'v>(
            base: &str,
            layer_idx: usize,
            base_vb: &VarBuilder<'v>,
        ) -> [(VarBuilder<'v>, String); 4] {
            let indexed = format!("{base}_l{layer_idx}");
            let layer_vb = base_vb.pp(format!("layer_{layer_idx}"));
            [
                (layer_vb.clone(), base.to_string()),
                (layer_vb, indexed.clone()),
                (base_vb.clone(), indexed),
                (base_vb.clone(), base.to_string()),
            ]
        }
        let b_ih = load_bias(&pytorch_candidates("bias_ih", layer_idx, &vb), gates)?;
        let b_hh = load_bias(&pytorch_candidates("bias_hh", layer_idx, &vb), gates)?;
        let bias = (b_ih + b_hh)?;
        let w_ih = WeightedLinear::load(lstm_fmt, &vb, (gates, input_size), Some(bias), |vb| {
            load_weight(
                &pytorch_candidates("weight_ih", layer_idx, &vb),
                gates,
                input_size,
            )
        })?;
        let w_hh = WeightedLinear::load(lstm_fmt, &vb, (gates, hidden_size), None, |vb| {
            load_weight(
                &pytorch_candidates("weight_hh", layer_idx, &vb),
                gates,
                hidden_size,
            )
        })?;
        Ok(Self { w_ih, w_hh })
    }

    fn forward(&self, x: &Tensor, h: &Tensor, c: &Tensor) -> Result<(Tensor, Tensor)> {
        let gates = (self.w_ih.forward(x)? + self.w_hh.forward(h)?)?;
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
        format: WeightFormat,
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
            layers.push(LstmLayer::load(
                in_size,
                hidden_size,
                i,
                format,
                vb.clone(),
            )?);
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
    pub(crate) fn load(args: &PredictArgs, format: WeightFormat, vb: VarBuilder) -> Result<Self> {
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
            format,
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
    pred: WeightedLinear,
    enc: WeightedLinear,
    activation: JointActivation,
    out: WeightedLinear,
}

impl JointNetwork {
    pub(crate) fn load(args: &JointArgs, format: WeightFormat, vb: VarBuilder) -> Result<Self> {
        let joint_fmt = if format.is_quantized() {
            WeightFormat::Q8
        } else {
            WeightFormat::Float32
        };
        let load_lin = |vb: VarBuilder, in_d: usize, out_d: usize| -> Result<WeightedLinear> {
            let bias = vb.get(out_d, "bias")?;
            WeightedLinear::load(joint_fmt, &vb, (out_d, in_d), Some(bias), |vb| {
                vb.get((out_d, in_d), "weight")
            })
        };
        let num_classes = args.num_classes + 1 + args.num_extra_outputs;
        let pred = load_lin(
            vb.pp("pred"),
            args.jointnet.pred_hidden,
            args.jointnet.joint_hidden,
        )?;
        let enc = load_lin(
            vb.pp("enc"),
            args.jointnet.encoder_hidden,
            args.jointnet.joint_hidden,
        )?;
        let out = load_lin(
            vb.pp("joint_net").pp(2),
            args.jointnet.joint_hidden,
            num_classes,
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
        let (b, t, u, h) = x.dims4()?;
        let flat = x.reshape((b * t * u, h))?;
        let out = self.out.forward(&flat)?;
        let out_dim = out.dim(D::Minus1)?;
        out.reshape((b, t, u, out_dim))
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

    /// Greedy by default, or time-synchronous RNNT beam search when
    /// `config.rnnt_beam` is set.
    fn decode(
        &self,
        feature: &Tensor,
        state: &DecoderState,
        config: &DecodingConfig,
        end: WindowEnd,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        if let Some(beam_cfg) = config.rnnt_beam {
            return self.decode_beam(feature, state, config, beam_cfg, end);
        }
        let length = feature.dim(1)?;
        let tr = self.time_ratio;
        let vocab_size = self.vocabulary.len() + 1;
        let mut emissions = Vec::new();
        let steps = GreedySteps::new(&self.transducer, feature, state)?;
        let mut position = Position::new(steps, self.max_symbols.get());

        while position.frame < length {
            let logits = position.logits()?;
            let token = argmax(&logits);
            if token == self.vocabulary.len() {
                position.advance();
                continue;
            }
            let expected = match &config.expected_words {
                Some(words) => words.find(&position, token, &logits, length, end)?,
                None => None,
            };
            match expected {
                Some(found) => {
                    emissions.extend(found.emissions);
                    position = found.position;
                }
                None => emissions.push(position.emit(token, logits)?),
            }
        }

        let mut hypothesis: Vec<AlignedToken> = emissions
            .into_iter()
            .map(
                |Emission {
                     token,
                     frame,
                     logits,
                 }| {
                    Ok(AlignedToken::new(
                        token,
                        tokenizer::token_text(token, &self.vocabulary)?,
                        frame as f64 * tr,
                        1.0 * tr,
                        confidence_from_logits(&logits, vocab_size),
                    ))
                },
            )
            .collect::<Result<_>>()?;
        if end == WindowEnd::UtteranceEnd
            && let Some(words) = &config.expected_words
        {
            hypothesis = words.apply_phonetic(hypothesis);
        }
        Ok((hypothesis, position.steps.into_state()))
    }
}

#[derive(Clone)]
struct BeamHyp {
    score: f64,
    tokens: Vec<usize>,
    frames: Vec<usize>,
    confs: Vec<f64>,
    state: DecoderState,
    pred: Prediction,
}

fn log_sum_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn log_softmax_slice(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&x| f64::from((x - max).exp())).sum();
    let lse = max + sum.ln() as f32;
    logits.iter().map(|&x| x - lse).collect()
}

impl RnntDecoder {
    fn decode_beam(
        &self,
        feature: &Tensor,
        init_state: &DecoderState,
        config: &DecodingConfig,
        beam_cfg: RnntBeamConfig,
        end: WindowEnd,
    ) -> Result<(Vec<AlignedToken>, DecoderState)> {
        let length = feature.dim(1)?;
        let blank_id = self.vocabulary.len();
        let vocab_size = blank_id + 1;
        let beam_size = beam_cfg.beam_size.max(1);
        let max_sym = self.max_symbols.get();
        let tr = self.time_ratio;
        let device = feature.device();
        let frames = self.transducer.joint.project_encoder(feature)?;

        let init_pred = self.transducer.predict(init_state, device)?;
        let mut beam = vec![BeamHyp {
            score: 0.0,
            tokens: Vec::new(),
            frames: Vec::new(),
            confs: Vec::new(),
            state: init_state.clone(),
            pred: init_pred,
        }];
        let mut future: HashMap<usize, Vec<BeamHyp>> = HashMap::new();

        for t in 0..length {
            if let Some(arriving) = future.remove(&t) {
                let mut map: HashMap<Vec<usize>, BeamHyp> =
                    beam.into_iter().map(|h| (h.tokens.clone(), h)).collect();
                for h in arriving {
                    match map.get_mut(&h.tokens) {
                        Some(existing) => {
                            let merged = log_sum_exp(existing.score, h.score);
                            if h.score > existing.score {
                                *existing = h;
                            }
                            existing.score = merged;
                        }
                        None => {
                            map.insert(h.tokens.clone(), h);
                        }
                    }
                }
                beam = map.into_values().collect();
                beam.sort_by(|a, b| b.score.total_cmp(&a.score));
                beam.truncate(beam_size);
            }

            let enc_t = frames.narrow(1, t, 1)?;
            let mut next_beam: HashMap<Vec<usize>, BeamHyp> = HashMap::new();
            let mut cur = beam;

            for sym in 0..max_sym {
                if cur.is_empty() {
                    break;
                }
                let b_cur = cur.len();
                let mut logits_flat = Vec::with_capacity(b_cur * vocab_size);
                for hyp in &cur {
                    let row = self
                        .transducer
                        .joint
                        .join(&enc_t, &hyp.pred.projected)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    logits_flat.extend_from_slice(&row);
                }

                // Margin-gated fast path: when only 1 hyp is active and top-1
                // dominates #2 by >= fast_margin, avoid full sorting/branching.
                if b_cur == 1 && next_beam.is_empty() && beam_cfg.fast_margin > 0.0 {
                    let row = &logits_flat[..vocab_size];
                    let mut best_i = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    let mut second_v = f32::NEG_INFINITY;
                    for (idx, &v) in row.iter().enumerate() {
                        if v > best_v {
                            second_v = best_v;
                            best_v = v;
                            best_i = idx;
                        } else if v > second_v {
                            second_v = v;
                        }
                    }
                    if best_v - second_v >= beam_cfg.fast_margin {
                        let lp = log_softmax_slice(row);
                        let mut hyp = cur.swap_remove(0);
                        if best_i == blank_id {
                            hyp.score += f64::from(lp[blank_id]);
                            next_beam.insert(hyp.tokens.clone(), hyp);
                            break;
                        }
                        if let Some(words) = &config.expected_words {
                            let steps = GreedySteps::from_projected(
                                &self.transducer,
                                frames.clone(),
                                &hyp.state,
                                Some(hyp.pred.clone()),
                            )?;
                            let pos = Position::at(steps, t, sym, max_sym);
                            let rc_logits: Rc<[f32]> = row.into();
                            if let Some(found) =
                                words.find(&pos, best_i, &rc_logits, length, end)?
                            {
                                let mut h2 = hyp.clone();
                                for em in &found.emissions {
                                    h2.tokens.push(em.token);
                                    h2.frames.push(em.frame);
                                    h2.confs
                                        .push(confidence_from_logits(&em.logits, vocab_size));
                                }
                                let f_frame = found.position.frame;
                                h2.state = found.position.steps.into_state();
                                h2.pred = self.transducer.predict(&h2.state, device)?;
                                if f_frame <= t {
                                    cur.push(h2);
                                } else if f_frame == t + 1 {
                                    next_beam.insert(h2.tokens.clone(), h2);
                                } else {
                                    future.entry(f_frame).or_default().push(h2);
                                }
                                if f_frame > t {
                                    break;
                                }
                                continue;
                            }
                        }
                        let conf = confidence_from_logits(row, vocab_size);
                        let next_state =
                            DecoderState::after_emitting(best_i, hyp.pred.lstm.clone());
                        let next_pred = self.transducer.predict(&next_state, device)?;
                        hyp.score += f64::from(lp[best_i]) + f64::from(beam_cfg.token_bonus);
                        hyp.tokens.push(best_i);
                        hyp.frames.push(t);
                        hyp.confs.push(conf);
                        hyp.state = next_state;
                        hyp.pred = next_pred;
                        if sym + 1 >= max_sym {
                            next_beam.insert(hyp.tokens.clone(), hyp);
                            break;
                        }
                        cur.push(hyp);
                        continue;
                    }
                }

                // On first step of frame, check acoustic hotwords for leading hyp.
                if sym == 0
                    && let Some(words) = &config.expected_words
                {
                    let row0 = &logits_flat[..vocab_size];
                    let top0 = argmax(row0);
                    if top0 != blank_id {
                        let hyp0 = &cur[0];
                        let steps = GreedySteps::from_projected(
                            &self.transducer,
                            frames.clone(),
                            &hyp0.state,
                            Some(hyp0.pred.clone()),
                        )?;
                        let pos = Position::at(steps, t, 0, max_sym);
                        let rc_logits: Rc<[f32]> = row0.into();
                        if let Some(found) = words.find(&pos, top0, &rc_logits, length, end)? {
                            let mut h2 = hyp0.clone();
                            let mut added_lp = 0.0f64;
                            for em in &found.emissions {
                                let lp_em = log_softmax_slice(&em.logits);
                                added_lp += f64::from(lp_em[em.token]);
                                h2.tokens.push(em.token);
                                h2.frames.push(em.frame);
                                h2.confs
                                    .push(confidence_from_logits(&em.logits, vocab_size));
                            }
                            // Boost the matched hotword so it competes with the
                            // acoustic misspelling in the beam at its end frame.
                            h2.score = hyp0.score + added_lp.max(-0.5) + 0.5;
                            let f_frame = found.position.frame;
                            h2.state = found.position.steps.into_state();
                            h2.pred = self.transducer.predict(&h2.state, device)?;
                            if f_frame <= t + 1 {
                                next_beam.insert(h2.tokens.clone(), h2);
                            } else {
                                future.entry(f_frame).or_default().push(h2);
                            }
                        }
                    }
                }

                let mut expand: HashMap<Vec<usize>, (f64, usize, usize, f64)> = HashMap::new();
                for (hi, hyp) in cur.iter().enumerate() {
                    let row = &logits_flat[hi * vocab_size..(hi + 1) * vocab_size];
                    let lp = log_softmax_slice(row);
                    // 1. Blank transition -> advance to t+1.
                    let b_score = hyp.score + f64::from(lp[blank_id]);
                    match next_beam.get_mut(&hyp.tokens) {
                        Some(existing) => {
                            let merged = log_sum_exp(existing.score, b_score);
                            if b_score > existing.score {
                                *existing = hyp.clone();
                            }
                            existing.score = merged;
                        }
                        None => {
                            let mut h_next = hyp.clone();
                            h_next.score = b_score;
                            next_beam.insert(h_next.tokens.clone(), h_next);
                        }
                    }
                    // 2. Non-blank top-(beam_size+1) transitions.
                    if sym + 1 < max_sym {
                        let conf = confidence_from_logits(row, vocab_size);
                        let mut top: Vec<(usize, f32)> = Vec::with_capacity(beam_size + 2);
                        for (tid, &val) in lp.iter().enumerate() {
                            if tid == blank_id {
                                continue;
                            }
                            if top.len() < beam_size {
                                top.push((tid, val));
                                if top.len() == beam_size {
                                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                                }
                            } else if val > top[beam_size - 1].1 {
                                top[beam_size - 1] = (tid, val);
                                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                            }
                        }
                        for (tid, val) in top {
                            let n_score =
                                hyp.score + f64::from(val) + f64::from(beam_cfg.token_bonus);
                            let mut nk = hyp.tokens.clone();
                            nk.push(tid);
                            match expand.get_mut(&nk) {
                                Some(entry) => {
                                    let merged = log_sum_exp(entry.0, n_score);
                                    if n_score > entry.0 {
                                        *entry = (merged, hi, tid, conf);
                                    } else {
                                        entry.0 = merged;
                                    }
                                }
                                None => {
                                    expand.insert(nk, (n_score, hi, tid, conf));
                                }
                            }
                        }
                    }
                }

                if expand.is_empty() {
                    break;
                }
                let best_blank = next_beam
                    .values()
                    .map(|h| h.score)
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut sorted_exp: Vec<_> = expand.into_iter().collect();
                sorted_exp.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                sorted_exp.truncate(beam_size);

                let mut next_cur = Vec::with_capacity(sorted_exp.len());
                for (nk, (n_score, hi, tid, conf)) in sorted_exp {
                    if n_score <= best_blank - f64::from(beam_cfg.prune_margin) {
                        continue;
                    }
                    let parent = &cur[hi];
                    let next_state = DecoderState::after_emitting(tid, parent.pred.lstm.clone());
                    let next_pred = self.transducer.predict(&next_state, device)?;
                    let mut n_frames = parent.frames.clone();
                    n_frames.push(t);
                    let mut n_confs = parent.confs.clone();
                    n_confs.push(conf);
                    next_cur.push(BeamHyp {
                        score: n_score,
                        tokens: nk,
                        frames: n_frames,
                        confs: n_confs,
                        state: next_state,
                        pred: next_pred,
                    });
                }
                cur = next_cur;
            }

            let mut next_vec: Vec<BeamHyp> = next_beam.into_values().collect();
            next_vec.sort_by(|a, b| b.score.total_cmp(&a.score));
            next_vec.truncate(beam_size);
            beam = next_vec;
        }

        // Collect any future hotword hypotheses landing at or past `length`.
        for (_, arriving) in future {
            beam.extend(arriving);
        }
        beam.sort_by(|a, b| b.score.total_cmp(&a.score));
        beam.truncate(beam_size);

        let mut decoded_hyps: Vec<(f64, Vec<AlignedToken>, DecoderState)> =
            Vec::with_capacity(beam.len());
        for hyp in beam {
            let mut aligned: Vec<AlignedToken> = hyp
                .tokens
                .iter()
                .zip(hyp.frames.iter())
                .zip(hyp.confs.iter())
                .map(|((&tok, &fr), &conf)| {
                    Ok(AlignedToken::new(
                        tok,
                        tokenizer::token_text(tok, &self.vocabulary)?,
                        fr as f64 * tr,
                        1.0 * tr,
                        conf,
                    ))
                })
                .collect::<Result<_>>()?;
            if end == WindowEnd::UtteranceEnd
                && let Some(words) = &config.expected_words
            {
                aligned = words.apply_phonetic(aligned);
            }
            decoded_hyps.push((hyp.score, aligned, hyp.state));
        }

        let winner_idx = if let Some(rescorer) = &config.nbest_rescorer
            && decoded_hyps.len() >= 2
        {
            let candidates: Vec<(f64, String)> = decoded_hyps
                .iter()
                .map(|(sc, toks, _)| {
                    let text: String = toks.iter().map(|t| t.text()).collect();
                    (*sc, text.trim().to_string())
                })
                .collect();
            rescorer.0(&candidates).min(decoded_hyps.len() - 1)
        } else {
            0
        };
        let (_, tokens, state) = decoded_hyps.swap_remove(winner_idx);
        Ok((tokens, state))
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
                w_ih: WeightedLinear::Float32(Linear::new(
                    Tensor::randn(0f32, 1.0, (4 * size, size), vb.device()).unwrap(),
                    Some(Tensor::randn(0f32, 1.0, 4 * size, vb.device()).unwrap()),
                )),
                w_hh: WeightedLinear::Float32(Linear::new(
                    Tensor::randn(0f32, 1.0, (4 * size, size), vb.device()).unwrap(),
                    None,
                )),
            }],
            hidden_size: size,
            num_layers: 1,
        },
    };
    let joint = JointNetwork {
        pred: WeightedLinear::Float32(candle_nn::linear(size, size, vb.pp("pred")).unwrap()),
        enc: WeightedLinear::Float32(candle_nn::linear(size, size, vb.pp("enc")).unwrap()),
        activation: JointActivation::Tanh,
        out: WeightedLinear::Float32(candle_nn::linear(size, 4, vb.pp("out")).unwrap()),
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
        predictor: PredictNetwork::load(&args, WeightFormat::Float32, zeros).unwrap(),
        joint: JointNetwork {
            pred: WeightedLinear::Float32(Linear::new(matrix(vec![0.0; 4], 2), None)),
            enc: WeightedLinear::Float32(Linear::new(matrix(vec![1.0, 0.0, 0.0, 1.0], 2), None)),
            activation: JointActivation::Tanh,
            out: WeightedLinear::Float32(Linear::new(
                matrix(out_weight, joint_out.len()),
                Some(Tensor::new(joint_out, &device).unwrap()),
            )),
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
        Lstm::load(2, 1, 1, true, WeightFormat::Float32, vb.pp("dec_rnn"))
    }

    const W_IH: &[f32] = &[0.0; 8];
    const W_HH: &[f32] = &[0.0; 4];
    const B_IH: &[f32] = &[1.0, 2.0, 3.0, 4.0];
    const B_HH: &[f32] = &[10.0, 20.0, 30.0, 40.0];

    fn bias(lstm: &Lstm) -> Vec<f32> {
        match &lstm.layers[0].w_ih {
            WeightedLinear::Float32(l) => l.bias().unwrap().to_vec1().unwrap(),
            WeightedLinear::Quantized { bias, .. } => bias.as_ref().unwrap().to_vec1().unwrap(),
        }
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
