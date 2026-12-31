use std::num::NonZeroUsize;

use candle::{D, DType, ModuleT, Result, Tensor};
use candle_nn::{BatchNorm, Conv2d, Conv2dConfig, LayerNorm, Linear, Module, VarBuilder};

use crate::parakeet::attention::{
    MultiHeadAttention, RelPositionMultiHeadAttention, RelPositionalEncoding,
};
use crate::parakeet::cache::{CacheLike, ConformerCache};
use crate::parakeet::linear::{WeightFormat, WeightedLinear};

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct ConformerArgs {
    pub(crate) feat_in: usize,
    pub(crate) n_layers: usize,
    pub(crate) d_model: usize,
    pub(crate) n_heads: usize,
    pub(crate) ff_expansion_factor: usize,
    pub(crate) subsampling_factor: SubsamplingFactor,
    pub(crate) self_attention_model: String,
    pub(crate) subsampling: String,
    pub(crate) conv_kernel_size: usize,
    pub(crate) subsampling_conv_channels: usize,
    #[serde(deserialize_with = "deserialize_pos_emb_max_len")]
    pub(crate) pos_emb_max_len: NonZeroUsize,
    #[serde(default)]
    pub(crate) causal_downsampling: bool,
    #[serde(default = "default_true")]
    pub(crate) use_bias: bool,
    #[serde(default)]
    pub(crate) xscaling: bool,
    #[serde(default)]
    pub(crate) att_context_size: Option<Vec<i64>>,
}

impl ConformerArgs {
    fn validate_attention_dimensions(&self) -> Result<()> {
        if self.d_model == 0 {
            candle::bail!("encoder.d_model must be at least 1, got 0");
        }
        if self.n_heads == 0 {
            candle::bail!("encoder.n_heads must be at least 1, got 0");
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            candle::bail!(
                "encoder.d_model ({}) must be divisible by encoder.n_heads ({})",
                self.d_model,
                self.n_heads
            );
        }
        Ok(())
    }
}

fn default_true() -> bool {
    true
}

/// Reads `pos_emb_max_len`, which must be at least 1: the relative
/// positional table spans `2 * pos_emb_max_len - 1` positions.
fn deserialize_pos_emb_max_len<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<NonZeroUsize, D::Error> {
    use serde::{Deserialize, de::Error};
    let value = i64::deserialize(deserializer)?;
    usize::try_from(value)
        .ok()
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| {
            D::Error::custom(format!(
                "encoder.pos_emb_max_len must be at least 1, got {value}"
            ))
        })
}

/// How many mel frames make one encoder frame: 1, or a power of two built
/// from that many stride-2 convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(try_from = "usize")]
pub(crate) struct SubsamplingFactor {
    /// Number of stride-2 stages; the factor is `2^stages`.
    stages: u32,
}

impl SubsamplingFactor {
    pub(crate) fn get(self) -> usize {
        1 << self.stages
    }

    fn stages(self) -> usize {
        self.stages as usize
    }
}

impl TryFrom<usize> for SubsamplingFactor {
    type Error = String;

    fn try_from(factor: usize) -> std::result::Result<Self, String> {
        if factor.is_power_of_two() {
            Ok(Self {
                stages: factor.trailing_zeros(),
            })
        } else {
            Err(format!(
                "subsampling_factor must be 1 or a power of two, got {factor}"
            ))
        }
    }
}

fn optional_bias(vb: &VarBuilder, name: &str, size: usize) -> Result<Option<Tensor>> {
    if vb.contains_tensor(name) {
        vb.get((size,), name).map(Some)
    } else {
        Ok(None)
    }
}

fn layer_norm(size: usize, vb: VarBuilder) -> Result<LayerNorm> {
    candle_nn::layer_norm(
        size,
        candle_nn::LayerNormConfig {
            eps: 1e-5,
            remove_mean: true,
            affine: true,
        },
        vb,
    )
}

#[derive(Debug, Clone)]
struct FeedForward {
    linear1: WeightedLinear,
    linear2: WeightedLinear,
}

impl FeedForward {
    fn load(d_model: usize, d_ff: usize, format: WeightFormat, vb: VarBuilder) -> Result<Self> {
        let load = |name: &str, in_dim: usize, out_dim: usize| {
            let vb = vb.pp(name);
            let bias = optional_bias(&vb, "bias", out_dim)?;
            WeightedLinear::load(format, &vb, (out_dim, in_dim), bias, |vb| {
                vb.get((out_dim, in_dim), "weight")
            })
        };
        let linear1 = load("linear1", d_model, d_ff)?;
        let linear2 = load("linear2", d_ff, d_model)?;
        Ok(Self { linear1, linear2 })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.linear1.forward(x)?;
        let x = x.silu()?;
        self.linear2.forward(&x)
    }
}

/// A depthwise convolution over time: one filter per channel, stride 1.
///
/// Candle runs a grouped convolution as one convolution per group, which for
/// a depthwise layer means one per channel. Those thousands of small calls
/// took nearly all of the encoder's time. This computes the same sums one
/// kernel tap at a time, over all channels at once.
#[derive(Debug, Clone)]
struct DepthwiseConv1d {
    /// The `(C,)` weights of each kernel tap.
    taps: Vec<Tensor>,
    /// `(C,)`.
    bias: Option<Tensor>,
}

impl DepthwiseConv1d {
    /// `weight` is `(C, 1, K)` and `bias` is `(C,)`.
    fn new(weight: &Tensor, bias: Option<Tensor>) -> Result<Self> {
        let weight = weight.squeeze(1)?;
        let taps = (0..weight.dim(1)?)
            .map(|k| weight.narrow(1, k, 1)?.squeeze(1)?.contiguous())
            .collect::<Result<_>>()?;
        Ok(Self { taps, bias })
    }

    /// Maps `(B, T, C)` to `(B, T - K + 1, C)`. The caller pads.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, frames, _) = x.dims3()?;
        let kernel = self.taps.len();
        if kernel == 0 || frames < kernel {
            return Err(candle::Error::Msg(format!(
                "a depthwise kernel of {kernel} taps can't cover {frames} frames"
            )));
        }
        let frames = frames - kernel + 1;
        let mut sum = x.narrow(1, 0, frames)?.broadcast_mul(&self.taps[0])?;
        for (k, tap) in self.taps.iter().enumerate().skip(1) {
            sum = (sum + x.narrow(1, k, frames)?.broadcast_mul(tap)?)?;
        }
        match &self.bias {
            Some(bias) => sum.broadcast_add(bias),
            None => Ok(sum),
        }
    }
}

/// A strided depthwise convolution over time and frequency: one square filter
/// per channel, computed one kernel tap at a time for the reason given on
/// [`DepthwiseConv1d`].
#[derive(Debug, Clone)]
struct DepthwiseConv2d {
    /// The `(C, 1, 1)` weights of each kernel tap, row by row.
    taps: Vec<Vec<Tensor>>,
    /// `(C, 1, 1)`.
    bias: Tensor,
    stride: usize,
    padding: usize,
}

impl DepthwiseConv2d {
    /// `weight` is `(C, 1, K, K)` and `bias` is `(C,)`.
    fn new(weight: &Tensor, bias: &Tensor, stride: usize, padding: usize) -> Result<Self> {
        let (_, _, kernel, _) = weight.dims4()?;
        let taps = (0..kernel)
            .map(|row| {
                (0..kernel)
                    .map(|col| weight.narrow(2, row, 1)?.narrow(3, col, 1)?.squeeze(3))
                    .collect()
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            taps,
            bias: bias.reshape(((), 1, 1))?,
            stride,
            padding,
        })
    }

    /// Maps `(B, C, T, F)` to `(B, C, T', F')` with
    /// `T' = (T + 2 * padding - K) / stride + 1`, and `F'` likewise.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, channels, frames, bands) = x.dims4()?;
        let kernel = self.taps.len();
        let reads = |len: usize| -> Result<Vec<TapReads>> {
            (0..kernel)
                .map(|tap| TapReads::new(len, kernel, tap, self.stride, self.padding))
                .collect()
        };
        let (rows, columns) = (reads(frames)?, reads(bands)?);
        let flat = x.flatten_from(2)?;
        let mut sum: Option<Tensor> = None;
        for (row, taps) in rows.iter().zip(&self.taps) {
            for (column, tap) in columns.iter().zip(taps) {
                let index: Vec<u32> = row
                    .inside
                    .iter()
                    .flat_map(|r| column.inside.iter().map(move |c| (r * bands + c) as u32))
                    .collect();
                // Padding the selection instead of the input avoids copying
                // the whole input, which is the encoder's largest tensor.
                let mut term = flat
                    .index_select(&Tensor::new(index, x.device())?, 2)?
                    .reshape((batch, channels, row.inside.len(), column.inside.len()))?
                    .broadcast_mul(tap)?;
                term = column.pad(&term, 3)?;
                term = row.pad(&term, 2)?;
                sum = Some(match sum {
                    Some(sum) => (sum + term)?,
                    None => term,
                });
            }
        }
        sum.ok_or_else(|| candle::Error::Msg("empty depthwise kernel".to_string()))?
            .broadcast_add(&self.bias)
    }
}

/// The input positions one kernel tap reads along one axis, in output order.
/// The first `before` and last `after` outputs read padding instead.
struct TapReads {
    before: usize,
    inside: Vec<usize>,
    after: usize,
}

impl TapReads {
    fn new(len: usize, kernel: usize, tap: usize, stride: usize, padding: usize) -> Result<Self> {
        let last = (len + 2 * padding).checked_sub(kernel).ok_or_else(|| {
            candle::Error::Msg(format!(
                "a depthwise kernel of {kernel} taps can't cover {len} positions"
            ))
        })?;
        let mut reads = Self {
            before: 0,
            inside: Vec::with_capacity(last / stride + 1),
            after: 0,
        };
        for position in (tap..=last + tap).step_by(stride) {
            match position.checked_sub(padding) {
                None => reads.before += 1,
                Some(position) if position >= len => reads.after += 1,
                Some(position) => reads.inside.push(position),
            }
        }
        Ok(reads)
    }

    /// Adds zeros along `dim` for the outputs that read padding.
    fn pad(&self, x: &Tensor, dim: usize) -> Result<Tensor> {
        if self.before + self.after == 0 {
            return Ok(x.clone());
        }
        x.pad_with_zeros(dim, self.before, self.after)
    }
}

#[derive(Debug, Clone)]
struct Convolution {
    /// The pointwise convolutions, as the matrix products they are.
    pointwise_conv1: WeightedLinear,
    depthwise_conv: DepthwiseConv1d,
    batch_norm: BatchNorm,
    pointwise_conv2: WeightedLinear,
    padding: usize,
}

/// Loads a Conv1d weight as `(out_ch, in_ch, k)`. NeMo checkpoints store
/// it in that layout and MLX checkpoints as `(out_ch, k, in_ch)`.
pub(crate) fn load_conv1d_weight(
    vb: &VarBuilder,
    name: &str,
    out_ch: usize,
    in_ch: usize,
    k: usize,
) -> Result<Tensor> {
    if let Ok(weight) = vb.get((out_ch, in_ch, k), name) {
        return Ok(weight);
    }
    let weight = vb.get((out_ch, k, in_ch), name)?;
    weight.permute((0, 2, 1))
}

impl Convolution {
    fn load(args: &ConformerArgs, format: WeightFormat, vb: VarBuilder) -> Result<Self> {
        let padding = (args.conv_kernel_size - 1) / 2;
        let d_model = args.d_model;
        let pointwise = |name: &str, out_ch: usize| {
            let bias = optional_bias(&vb, &format!("{name}.bias"), out_ch)?;
            WeightedLinear::load(format, &vb, (out_ch, d_model), bias, |vb| {
                load_conv1d_weight(&vb, &format!("{name}.weight"), out_ch, d_model, 1)?.squeeze(2)
            })
        };
        let pointwise_conv1 = pointwise("pointwise_conv1", 2 * d_model)?;
        let pointwise_conv2 = pointwise("pointwise_conv2", d_model)?;

        let dw_w = load_conv1d_weight(
            &vb,
            "depthwise_conv.weight",
            args.d_model,
            1,
            args.conv_kernel_size,
        )?;
        let dw_b = optional_bias(&vb, "depthwise_conv.bias", args.d_model)?;
        let depthwise_conv = DepthwiseConv1d::new(&dw_w, dw_b)?;

        let batch_norm = candle_nn::batch_norm(args.d_model, 1e-5, vb.pp("batch_norm"))?;

        Ok(Self {
            pointwise_conv1,
            depthwise_conv,
            batch_norm,
            pointwise_conv2,
            padding,
        })
    }

    fn forward(&self, x: &Tensor, cache: Option<&mut dyn CacheLike>) -> Result<Tensor> {
        let x = self.pointwise_conv1.forward(x)?; // (B, T, 2C)
        let (_, _, c2) = x.dims3()?;
        let c = c2 / 2;
        let a = x.narrow(2, 0, c)?;
        let b_part = x.narrow(2, c, c)?;
        let gate = candle_nn::ops::sigmoid(&b_part)?;
        let mut x = (&a * &gate)?;

        if let Some(cache) = cache {
            x = cache.update_and_fetch_conv(&x, self.padding)?;
        } else if self.padding > 0 {
            x = x.pad_with_zeros(D::Minus2, self.padding, self.padding)?;
        }

        x = self.depthwise_conv.forward(&x)?;
        // The batch norm takes channels second.
        x = self.batch_norm.forward_t(&x.transpose(1, 2)?, false)?;
        x = x.transpose(1, 2)?.silu()?;
        self.pointwise_conv2.forward(&x)
    }
}

/// A local attention window, in encoder frames on each side of a query frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalContext {
    pub(crate) left: usize,
    pub(crate) right: usize,
}

/// The encoder's self-attention, parsed once from `self_attention_model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelfAttentionKind {
    /// Relative-position attention, optionally restricted to a local window.
    RelPos { local: Option<LocalContext> },
    /// Absolute-position attention.
    Absolute,
}

impl SelfAttentionKind {
    pub(crate) fn from_config(name: &str, att_context_size: Option<&[i64]>) -> Result<Self> {
        match name {
            "rel_pos" => Ok(Self::RelPos { local: None }),
            "rel_pos_local_attn" => match att_context_size {
                // NeMo also requires a window wider than the query frame.
                Some(&[left, right]) if left >= 0 && right >= 0 && left.max(right) > 0 => {
                    Ok(Self::RelPos {
                        local: Some(LocalContext {
                            left: left as usize,
                            right: right as usize,
                        }),
                    })
                }
                other => Err(candle::Error::Msg(format!(
                    "rel_pos_local_attn needs att_context_size [left, right] with both \
                     non-negative and at least one positive, got {other:?}"
                ))),
            },
            "abs_pos" => Ok(Self::Absolute),
            other => Err(candle::Error::Msg(format!(
                "unsupported self_attention_model {other:?}; expected rel_pos, rel_pos_local_attn or abs_pos"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
enum SelfAttention {
    RelPos {
        attn: RelPositionMultiHeadAttention,
        local: Option<LocalContext>,
    },
    Absolute(MultiHeadAttention),
}

#[derive(Debug, Clone)]
struct ConformerBlock {
    norm_ff1: LayerNorm,
    ff1: FeedForward,
    norm_self_att: LayerNorm,
    self_attn: SelfAttention,
    norm_conv: LayerNorm,
    conv: Convolution,
    norm_ff2: LayerNorm,
    ff2: FeedForward,
    norm_out: LayerNorm,
}

fn build_local_attn_mask(
    q_len: usize,
    k_len: usize,
    offset: usize,
    window: LocalContext,
    device: &candle::Device,
) -> Result<Tensor> {
    let mut data = vec![0f32; q_len * k_len];
    for i in 0..q_len {
        let center = i + offset;
        let start = center.saturating_sub(window.left);
        let end = (center + window.right).min(k_len.saturating_sub(1));
        for j in 0..k_len {
            if j < start || j > end {
                data[i * k_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, k_len), device)
}

impl ConformerBlock {
    fn load(
        args: &ConformerArgs,
        attention: SelfAttentionKind,
        layer_idx: usize,
        format: WeightFormat,
        vb: VarBuilder,
    ) -> Result<Self> {
        let ffn_fmt = format.for_layer(layer_idx, args.n_layers, true);
        let non_ffn_fmt = format.for_layer(layer_idx, args.n_layers, false);
        let ff_hidden_dim = args.d_model * args.ff_expansion_factor;
        let norm_ff1 = layer_norm(args.d_model, vb.pp("norm_feed_forward1"))?;
        let ff1 = FeedForward::load(args.d_model, ff_hidden_dim, ffn_fmt, vb.pp("feed_forward1"))?;

        let norm_self_att = layer_norm(args.d_model, vb.pp("norm_self_att"))?;
        let self_attn = match attention {
            SelfAttentionKind::RelPos { local } => SelfAttention::RelPos {
                attn: RelPositionMultiHeadAttention::load(
                    args.n_heads,
                    args.d_model,
                    args.use_bias,
                    non_ffn_fmt,
                    vb.pp("self_attn"),
                )?,
                local,
            },
            SelfAttentionKind::Absolute => SelfAttention::Absolute(MultiHeadAttention::load(
                args.n_heads,
                args.d_model,
                true,
                non_ffn_fmt,
                vb.pp("self_attn"),
            )?),
        };

        let norm_conv = layer_norm(args.d_model, vb.pp("norm_conv"))?;
        let conv = Convolution::load(args, non_ffn_fmt, vb.pp("conv"))?;

        let norm_ff2 = layer_norm(args.d_model, vb.pp("norm_feed_forward2"))?;
        let ff2 = FeedForward::load(args.d_model, ff_hidden_dim, ffn_fmt, vb.pp("feed_forward2"))?;

        let norm_out = layer_norm(args.d_model, vb.pp("norm_out"))?;

        Ok(Self {
            norm_ff1,
            ff1,
            norm_self_att,
            self_attn,
            norm_conv,
            conv,
            norm_ff2,
            ff2,
            norm_out,
        })
    }

    /// `local_override` replaces the configured local window of
    /// relative-position attention. It has no effect on absolute attention.
    fn forward(
        &self,
        x: &Tensor,
        pos_emb: Option<&Tensor>,
        mut cache: Option<&mut dyn CacheLike>,
        local_override: Option<LocalContext>,
    ) -> Result<Tensor> {
        let mut x = x.clone();
        let ff1 = self.ff1.forward(&self.norm_ff1.forward(&x)?)?;
        x = (&x + &(&ff1 * 0.5)?)?;

        let x_norm = self.norm_self_att.forward(&x)?;
        // Reborrow the cache for attention, then hand it to the convolution.
        let attn_cache = cache.as_deref_mut().map(|c| c as &mut dyn CacheLike);
        let attn_out = match &self.self_attn {
            SelfAttention::RelPos { attn, local } => {
                let pos_emb =
                    pos_emb.ok_or_else(|| candle::Error::Msg("pos_emb required".to_string()))?;
                let mask = match local_override.or(*local) {
                    Some(window) => {
                        let q_len = x_norm.dims3()?.1;
                        let offset = attn_cache.as_deref().map_or(0, |c| c.cached_len());
                        Some(build_local_attn_mask(
                            q_len,
                            offset + q_len,
                            offset,
                            window,
                            x.device(),
                        )?)
                    }
                    None => None,
                };
                attn.forward(
                    &x_norm,
                    &x_norm,
                    &x_norm,
                    pos_emb,
                    mask.as_ref(),
                    attn_cache,
                )?
            }
            SelfAttention::Absolute(attn) => {
                attn.forward(&x_norm, &x_norm, &x_norm, None, attn_cache)?
            }
        };

        x = (&x + &attn_out)?;
        let norm_x = self.norm_conv.forward(&x)?;
        let conv_out = self.conv.forward(&norm_x, cache)?;
        x = (&x + &conv_out)?;
        let ff2 = self.ff2.forward(&self.norm_ff2.forward(&x)?)?;
        x = (&x + &(&ff2 * 0.5)?)?;
        self.norm_out.forward(&x)
    }
}

/// The most output frames subsampled at once. The first convolution's output
/// is by far the largest tensor in the encoder, so long inputs run in parts.
const PART_FRAMES: usize = 16;

#[derive(Debug, Clone)]
struct DwStridingSubsampling {
    conv_in: Conv2d,
    /// A depthwise and a pointwise convolution for each later stage.
    stages: Vec<(DepthwiseConv2d, Conv2d)>,
    out: WeightedLinear,
    stride: usize,
    kernel_size: usize,
    padding: usize,
    sampling_num: usize,
}

impl DwStridingSubsampling {
    fn load(args: &ConformerArgs, format: WeightFormat, vb: VarBuilder) -> Result<Self> {
        fn try_load_conv2d_weight(
            vb: &VarBuilder,
            name: &str,
            out_ch: usize,
            in_ch: usize,
            k: usize,
        ) -> Result<Tensor> {
            if let Ok(weight) = vb.get((out_ch, in_ch, k, k), name) {
                return Ok(weight);
            }
            let weight = vb.get((out_ch, k, k, in_ch), name)?;
            weight.permute((0, 3, 1, 2))
        }

        fn load_conv2d_weight(
            vb: &VarBuilder,
            primary: &str,
            alt: Option<&str>,
            out_ch: usize,
            in_ch: usize,
            k: usize,
        ) -> Result<Tensor> {
            if let Ok(weight) = try_load_conv2d_weight(vb, primary, out_ch, in_ch, k) {
                return Ok(weight);
            }
            if let Some(alt) = alt {
                return try_load_conv2d_weight(vb, alt, out_ch, in_ch, k);
            }
            try_load_conv2d_weight(vb, primary, out_ch, in_ch, k)
        }

        fn load_conv_bias(
            vb: &VarBuilder,
            primary: &str,
            alt: Option<&str>,
            channels: usize,
        ) -> Result<Tensor> {
            if let Ok(bias) = vb.get((channels,), primary) {
                return Ok(bias);
            }
            if let Some(alt) = alt {
                return vb.get((channels,), alt);
            }
            vb.get((channels,), primary)
        }

        let sampling_num = args.subsampling_factor.stages();
        let stride = 2;
        let kernel_size = 3;
        let padding = (kernel_size - 1) / 2;

        let channels = args.subsampling_conv_channels;
        let mut final_freq_dim = args.feat_in;
        for _ in 0..sampling_num {
            final_freq_dim = ((final_freq_dim + 2 * padding - kernel_size) / stride) + 1;
        }
        let conv_in = Conv2d::new(
            load_conv2d_weight(&vb, "conv.0.weight", None, channels, 1, kernel_size)?,
            Some(load_conv_bias(&vb, "conv.0.bias", None, channels)?),
            Conv2dConfig {
                padding,
                stride,
                ..Conv2dConfig::default()
            },
        );

        let mut stages = Vec::new();
        for i in 0..(sampling_num - 1) {
            let load = |idx: usize, in_ch: usize, k: usize| -> Result<(Tensor, Tensor)> {
                let name = format!("conv.{idx}");
                let weight = format!("{name}.weight");
                let bias = format!("{name}.bias");
                Ok((
                    load_conv2d_weight(&vb, &weight, Some(&name), channels, in_ch, k)?,
                    load_conv_bias(&vb, &bias, Some(&name), channels)?,
                ))
            };
            let (weight, bias) = load(2 + i * 3, 1, kernel_size)?;
            let depthwise = DepthwiseConv2d::new(&weight, &bias, stride, padding)?;
            let (weight, bias) = load(2 + i * 3 + 1, channels, 1)?;
            let pointwise = Conv2d::new(weight, Some(bias), Conv2dConfig::default());
            stages.push((depthwise, pointwise));
        }

        let vb = vb.pp("out");
        let bias = vb.get(args.d_model, "bias")?;
        let shape = (args.d_model, channels * final_freq_dim);
        let out =
            WeightedLinear::load(format, &vb, shape, Some(bias), |vb| vb.get(shape, "weight"))?;

        Ok(Self {
            conv_in,
            stages,
            out,
            stride,
            kernel_size,
            padding,
            sampling_num,
        })
    }

    fn forward(&self, x: &Tensor, lengths: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut lengths = lengths.to_dtype(DType::F32)?;
        for _ in 0..self.sampling_num {
            lengths = (&lengths + (2 * self.padding) as f64)?;
            lengths = (&lengths - self.kernel_size as f64)?;
            lengths = (&lengths / self.stride as f64)?;
            lengths = lengths.floor()?;
            lengths = (&lengths + 1.0)?;
        }
        lengths = lengths.to_dtype(DType::I64)?;

        let factor = self.stride.pow(self.sampling_num as u32);
        let frames = x.dim(1)?;
        let mut parts = Vec::with_capacity(frames.div_ceil(factor * PART_FRAMES));
        for start in (0..frames.div_ceil(factor)).step_by(PART_FRAMES) {
            // Output frame `i` reads input frames `factor * i - (factor - 1)`
            // to `factor * i + (factor - 1)`. Start a part one output frame
            // early so that it reads the frames before it rather than
            // padding, then drop that output frame.
            let warmup = start.min(1);
            let first = factor * (start - warmup);
            let last = (factor * (start + PART_FRAMES)).min(frames);
            let part = self.forward_part(&x.narrow(1, first, last - first)?)?;
            parts.push(part.narrow(1, warmup, part.dim(1)? - warmup)?);
        }
        let x = match parts.len() {
            1 => parts.swap_remove(0),
            _ => Tensor::cat(&parts, 1)?,
        };
        Ok((x, lengths))
    }

    /// Maps `(B, T, F)` to `(B, T', d_model)`, treating it as a whole input.
    fn forward_part(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.unsqueeze(1)?; // (B, 1, T, F)
        let mut x = self.conv_in.forward(&x)?.relu()?;
        for (depthwise, pointwise) in &self.stages {
            x = pointwise.forward(&depthwise.forward(&x)?)?.relu()?;
        }
        let x = x.transpose(1, 2)?; // (B, T, C, F)
        let (b, t, c, f) = x.dims4()?;
        self.out.forward(&x.reshape((b, t, c * f))?)
    }
}

#[derive(Debug, Clone)]
enum PreEncode {
    Subsampling(DwStridingSubsampling),
    Linear(Linear),
}

#[derive(Debug, Clone)]
pub(crate) struct Conformer {
    d_model: usize,
    pos_enc: Option<RelPositionalEncoding>,
    pre_encode: PreEncode,
    layers: Vec<ConformerBlock>,
}

impl Conformer {
    pub(crate) fn load(args: ConformerArgs, format: WeightFormat, vb: VarBuilder) -> Result<Self> {
        args.validate_attention_dimensions()?;
        let device = vb.device().clone();
        let attention = SelfAttentionKind::from_config(
            &args.self_attention_model,
            args.att_context_size.as_deref(),
        )?;
        let pos_enc = match attention {
            SelfAttentionKind::RelPos { .. } => Some(RelPositionalEncoding::new(
                args.d_model,
                args.pos_emb_max_len,
                args.xscaling,
                &device,
            )?),
            SelfAttentionKind::Absolute => None,
        };

        let pre_encode = if args.subsampling_factor.stages() > 0 {
            if args.subsampling == "dw_striding" && !args.causal_downsampling {
                PreEncode::Subsampling(DwStridingSubsampling::load(
                    &args,
                    format,
                    vb.pp("pre_encode"),
                )?)
            } else {
                return Err(candle::Error::Msg(
                    "unsupported subsampling type".to_string(),
                ));
            }
        } else {
            PreEncode::Linear(candle_nn::linear(
                args.feat_in,
                args.d_model,
                vb.pp("pre_encode"),
            )?)
        };

        let mut layers = Vec::with_capacity(args.n_layers);
        for i in 0..args.n_layers {
            layers.push(ConformerBlock::load(
                &args,
                attention,
                i,
                format,
                vb.pp(format!("layers.{i}")),
            )?);
        }

        Ok(Self {
            d_model: args.d_model,
            pos_enc,
            pre_encode,
            layers,
        })
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Encodes a whole (B, T, F) log-mel batch with the configured attention.
    /// A batch with no frames gives `(B, 0, d_model)` features and zero
    /// lengths.
    pub(crate) fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        self.forward_inner::<ConformerCache>(x, None, None)
    }

    /// Encodes the next streaming window, reading and updating one cache per
    /// layer. `local_override` replaces the configured local attention window.
    pub(crate) fn forward_with_cache<C: CacheLike>(
        &self,
        x: &Tensor,
        cache: &mut [C],
        local_override: Option<LocalContext>,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_inner::<C>(x, Some(cache), local_override)
    }

    fn forward_inner<C: CacheLike>(
        &self,
        x: &Tensor,
        mut cache: Option<&mut [C]>,
        local_override: Option<LocalContext>,
    ) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        if t == 0 {
            // No frames to encode: an empty result, and the cache untouched.
            return Ok((
                Tensor::zeros((b, 0, self.d_model), x.dtype(), x.device())?,
                Tensor::zeros((b,), DType::I64, x.device())?,
            ));
        }
        let lengths = Tensor::from_vec(vec![t as i64; b], (b,), x.device())?;

        let (mut x, out_lengths) = match &self.pre_encode {
            PreEncode::Subsampling(pre) => pre.forward(x, &lengths)?,
            PreEncode::Linear(linear) => (linear.forward(x)?, lengths),
        };

        let mut pos_emb = None;
        if let Some(pos_enc) = &self.pos_enc {
            let offset = cache
                .as_ref()
                .and_then(|c| c.first().map(|c| c.cached_len()))
                .unwrap_or(0);
            let (x_scaled, pos) = pos_enc.forward(&x, offset)?;
            x = x_scaled;
            pos_emb = Some(pos);
        }

        if let Some(cache) = cache.as_mut() {
            for (layer, cache) in self.layers.iter().zip(cache.iter_mut()) {
                x = layer.forward(&x, pos_emb.as_ref(), Some(cache), local_override)?;
            }
        } else {
            for layer in &self.layers {
                x = layer.forward(&x, pos_emb.as_ref(), None, local_override)?;
            }
        }

        Ok((x, out_lengths))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(shape: impl Into<candle::Shape>) -> Tensor {
        Tensor::randn(0f32, 1.0, shape, &candle::Device::Cpu).unwrap()
    }

    fn assert_close(actual: &Tensor, expected: &Tensor) {
        assert_eq!(actual.dims(), expected.dims());
        let max_abs = (actual - expected)
            .and_then(|d| d.abs()?.flatten_all()?.max(0)?.to_vec0::<f32>())
            .unwrap();
        assert!(max_abs <= 1e-5, "max_abs {max_abs}");
    }

    #[test]
    fn subsampling_in_parts_matches_a_single_pass() {
        let (channels, features) = (2, 16);
        let conv = |in_channels, kernel| {
            Conv2d::new(
                random((channels, in_channels, kernel, kernel)),
                Some(random(channels)),
                Conv2dConfig::default(),
            )
        };
        let depthwise =
            || DepthwiseConv2d::new(&random((channels, 1, 3, 3)), &random(channels), 2, 1).unwrap();
        let conv_in = Conv2d::new(
            random((channels, 1, 3, 3)),
            Some(random(channels)),
            Conv2dConfig {
                padding: 1,
                stride: 2,
                ..Conv2dConfig::default()
            },
        );
        let out = Linear::new(random((3, channels * features / 8)), None);
        let subsampling = DwStridingSubsampling {
            conv_in,
            stages: vec![
                (depthwise(), conv(channels, 1)),
                (depthwise(), conv(channels, 1)),
            ],
            out: WeightedLinear::Float32(out),
            stride: 2,
            kernel_size: 3,
            padding: 1,
            sampling_num: 3,
        };
        let part = 8 * PART_FRAMES;
        for frames in [1, part - 1, part, part + 1, 2 * part + 13] {
            let x = random((2, frames, features));
            let lengths = Tensor::new(&[frames as i64; 2], x.device()).unwrap();
            let (actual, lengths) = subsampling.forward(&x, &lengths).unwrap();
            let expected = subsampling.forward_part(&x).unwrap();
            // Random weights give large outputs, and rounding grows with them.
            let scale = expected
                .abs()
                .and_then(|x| x.max_all()?.to_scalar::<f32>())
                .unwrap()
                .max(1.0) as f64;
            assert_close(&(&actual / scale).unwrap(), &(expected / scale).unwrap());
            assert_eq!(
                lengths.to_vec1::<i64>().unwrap(),
                [actual.dim(1).unwrap() as i64; 2]
            );
        }
    }

    #[test]
    fn depthwise_conv1d_matches_a_grouped_convolution() {
        let (channels, kernel) = (6, 5);
        let weight = random((channels, 1, kernel));
        for bias in [None, Some(random(channels))] {
            let conv = DepthwiseConv1d::new(&weight, bias.clone()).unwrap();
            for frames in [kernel, 12] {
                let x = random((2, frames, channels));
                let mut expected = x
                    .transpose(1, 2)
                    .and_then(|x| x.conv1d(&weight, 0, 1, 1, channels)?.transpose(1, 2))
                    .unwrap();
                if let Some(bias) = &bias {
                    expected = expected.broadcast_add(bias).unwrap();
                }
                assert_close(&conv.forward(&x).unwrap(), &expected);
            }
            let short = random((2, kernel - 1, channels));
            assert!(conv.forward(&short).is_err());
        }
    }

    #[test]
    fn depthwise_conv2d_matches_a_grouped_convolution() {
        let (channels, kernel) = (4, 3);
        let weight = random((channels, 1, kernel, kernel));
        let bias = random(channels);
        // Odd and even sizes, down to one frame that only reads padding on
        // both sides.
        for (frames, bands) in [(1, 8), (2, 7), (9, 8), (10, 5)] {
            for (stride, padding) in [(1, 0), (2, 1), (2, 2)] {
                let x = random((2, channels, frames, bands));
                let conv = DepthwiseConv2d::new(&weight, &bias, stride, padding).unwrap();
                if frames + 2 * padding < kernel {
                    assert!(conv.forward(&x).is_err());
                    continue;
                }
                let expected = x
                    .conv2d(&weight, padding, stride, 1, channels)
                    .and_then(|y| y.broadcast_add(&bias.reshape((channels, 1, 1))?))
                    .unwrap();
                assert_close(&conv.forward(&x).unwrap(), &expected);
            }
        }
    }

    #[test]
    fn feed_forward_loads_each_bias_only_if_present() {
        let device = &candle::Device::Cpu;
        let weights = [
            ("linear1.weight", Tensor::zeros((4, 2), DType::F32, device)),
            ("linear1.bias", Tensor::zeros(4, DType::F32, device)),
            ("linear2.weight", Tensor::zeros((2, 4), DType::F32, device)),
        ]
        .into_iter()
        .map(|(name, tensor)| (name.to_string(), tensor.unwrap()))
        .collect();
        let vb = VarBuilder::from_tensors(weights, DType::F32, device);
        let ff = FeedForward::load(2, 4, WeightFormat::Float32, vb).unwrap();
        assert!(ff.linear1.has_bias());
        assert!(!ff.linear2.has_bias());
    }

    #[test]
    fn attention_kind_parses_known_names() {
        assert_eq!(
            SelfAttentionKind::from_config("rel_pos", Some(&[70, 1])).unwrap(),
            SelfAttentionKind::RelPos { local: None }
        );
        assert_eq!(
            SelfAttentionKind::from_config("rel_pos_local_attn", Some(&[70, 1])).unwrap(),
            SelfAttentionKind::RelPos {
                local: Some(LocalContext { left: 70, right: 1 })
            }
        );
        assert_eq!(
            SelfAttentionKind::from_config("abs_pos", None).unwrap(),
            SelfAttentionKind::Absolute
        );
    }

    #[test]
    fn attention_kind_rejects_invalid_local_context() {
        for ctx in [
            None,
            Some(&[-1i64, -1][..]),
            Some(&[-1, 1][..]),
            Some(&[0, 0][..]),
            Some(&[1][..]),
            Some(&[1, 2, 3][..]),
        ] {
            let err = SelfAttentionKind::from_config("rel_pos_local_attn", ctx)
                .expect_err(&format!("{ctx:?} should fail"));
            assert!(err.to_string().contains("att_context_size"), "{err}");
        }
    }

    /// `att_context_size` only matters for local attention; real global
    /// configs carry `[-1, -1]`.
    #[test]
    fn attention_kind_ignores_context_for_global_attention() {
        assert_eq!(
            SelfAttentionKind::from_config("rel_pos", Some(&[-1, -1])).unwrap(),
            SelfAttentionKind::RelPos { local: None }
        );
    }

    #[test]
    fn attention_kind_rejects_unknown_names() {
        assert!(SelfAttentionKind::from_config("rel_pos_typo", None).is_err());
        assert!(SelfAttentionKind::from_config("", None).is_err());
    }

    #[test]
    fn local_mask_matches_uncached_and_cached_offsets() {
        let window = LocalContext { left: 1, right: 0 };
        let m = build_local_attn_mask(2, 4, 2, window, &candle::Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let inf = f32::NEG_INFINITY;
        assert_eq!(m, vec![inf, 0.0, 0.0, inf, inf, inf, 0.0, 0.0]);
    }

    #[test]
    fn subsampling_factor_accepts_one_and_powers_of_two() {
        for (factor, stages) in [(1, 0), (2, 1), (4, 2), (8, 3), (16, 4)] {
            let parsed = SubsamplingFactor::try_from(factor).unwrap();
            assert_eq!(parsed.stages(), stages);
            assert_eq!(parsed.get(), factor);
        }
    }

    #[test]
    fn subsampling_factor_rejects_others() {
        for factor in [0, 3, 6, 12] {
            let err = SubsamplingFactor::try_from(factor).expect_err(&format!("{factor}"));
            assert!(err.contains("subsampling_factor"), "{err}");
        }
        let json = serde_json::json!(3);
        assert!(serde_json::from_value::<SubsamplingFactor>(json).is_err());
    }

    fn tiny_encoder(subsampling_factor: usize) -> Conformer {
        let args: ConformerArgs = serde_json::from_value(serde_json::json!({
            "feat_in": 16,
            "n_layers": 1,
            "d_model": 8,
            "n_heads": 2,
            "ff_expansion_factor": 2,
            "subsampling_factor": subsampling_factor,
            "self_attention_model": "rel_pos",
            "subsampling": "dw_striding",
            "conv_kernel_size": 3,
            "subsampling_conv_channels": 4,
            "pos_emb_max_len": 64,
        }))
        .unwrap();
        let vb = VarBuilder::zeros(DType::F32, &candle::Device::Cpu);
        Conformer::load(args, WeightFormat::Float32, vb).unwrap()
    }

    #[test]
    fn encoder_returns_empty_result_for_zero_frames() {
        for factor in [1, 8] {
            let encoder = tiny_encoder(factor);
            let mel = Tensor::zeros((2, 0, 16), DType::F32, &candle::Device::Cpu).unwrap();
            let (features, lengths) = encoder.forward(&mel).unwrap();
            assert_eq!(features.dims3().unwrap(), (2, 0, 8), "factor {factor}");
            assert_eq!(lengths.to_vec1::<i64>().unwrap(), vec![0, 0]);
        }
    }

    #[test]
    fn encoder_subsamples_by_the_configured_factor() {
        for (factor, frames) in [(1, 16), (2, 8), (4, 4), (8, 2)] {
            let encoder = tiny_encoder(factor);
            let mel = Tensor::zeros((1, 16, 16), DType::F32, &candle::Device::Cpu).unwrap();
            let (features, lengths) = encoder.forward(&mel).unwrap();
            assert_eq!(features.dims3().unwrap(), (1, frames, 8), "factor {factor}");
            assert_eq!(lengths.to_vec1::<i64>().unwrap(), vec![frames as i64]);
        }
    }

    #[test]
    fn encoder_runs_from_several_threads_through_a_shared_borrow() {
        // 100 frames exceed `pos_emb_max_len` (64), the case that used to
        // grow the positional table and so needed `&mut self`.
        let encoder = tiny_encoder(1);
        let mel = Tensor::randn(0f32, 1f32, (1, 100, 16), &candle::Device::Cpu).unwrap();
        let expected = encoder.forward(&mel).unwrap().0;
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..2)
                .map(|_| scope.spawn(|| encoder.forward(&mel).unwrap().0))
                .collect();
            for worker in workers {
                let features = worker.join().unwrap();
                assert_eq!(features.dims3().unwrap(), (1, 100, 8));
                assert_eq!(
                    features.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                    expected.flatten_all().unwrap().to_vec1::<f32>().unwrap()
                );
            }
        });
    }
}
