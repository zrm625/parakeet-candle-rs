use std::num::NonZeroUsize;

use candle::{D, DType, Device, Result, Tensor};
use candle_nn::{Module, VarBuilder, ops::softmax_last_dim};

use crate::parakeet::cache::CacheLike;
use crate::parakeet::linear::{WeightFormat, WeightedLinear};

#[derive(Debug, Clone)]
pub(crate) struct MultiHeadAttention {
    q_proj: WeightedLinear,
    k_proj: WeightedLinear,
    v_proj: WeightedLinear,
    out_proj: WeightedLinear,
    n_head: usize,
    head_dim: usize,
}

impl MultiHeadAttention {
    pub(crate) fn load(
        n_head: usize,
        n_feat: usize,
        bias: bool,
        format: WeightFormat,
        vb: VarBuilder,
    ) -> Result<Self> {
        let load = |name: &str| {
            let vb = vb.pp(name);
            let bias = bias.then(|| vb.get(n_feat, "bias")).transpose()?;
            WeightedLinear::load(format, &vb, (n_feat, n_feat), bias, |vb| {
                vb.get((n_feat, n_feat), "weight")
            })
        };
        let q_proj = load("linear_q")?;
        let k_proj = load("linear_k")?;
        let v_proj = load("linear_v")?;
        let out_proj = load("linear_out")?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            n_head,
            head_dim: n_feat / n_head,
        })
    }

    pub(crate) fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        cache: Option<&mut dyn CacheLike>,
    ) -> Result<Tensor> {
        let q = self.q_proj.forward(q)?;
        let k = self.k_proj.forward(k)?;
        let v = self.v_proj.forward(v)?;
        let (b, tq, _) = q.dims3()?;
        let (_, tk, _) = k.dims3()?;

        let q = q
            .reshape((b, tq, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let mut k = k
            .reshape((b, tk, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let mut v = v
            .reshape((b, tk, self.n_head, self.head_dim))?
            .transpose(1, 2)?;

        if let Some(cache) = cache {
            let (k_cached, v_cached) = cache.update_and_fetch_kv(k, v)?;
            k = k_cached;
            v = v_cached;
        }
        let v = v.contiguous()?;

        let scale = (self.head_dim as f64).powf(-0.5);
        let q = (&q * scale)?;
        let k_t = k.transpose(2, 3)?;
        let mut scores = q.matmul(&k_t)?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(mask)?;
        }
        let attn = softmax_last_dim(&scores)?;
        let out = attn.matmul(&v)?;
        let out = out
            .transpose(1, 2)?
            .reshape((b, tq, self.n_head * self.head_dim))?;
        self.out_proj.forward(&out)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RelPositionMultiHeadAttention {
    inner: MultiHeadAttention,
    linear_pos: WeightedLinear,
    pos_bias_u: Tensor,
    pos_bias_v: Tensor,
}

impl RelPositionMultiHeadAttention {
    pub(crate) fn load(
        n_head: usize,
        n_feat: usize,
        bias: bool,
        format: WeightFormat,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = MultiHeadAttention::load(n_head, n_feat, bias, format, vb.clone())?;
        let linear_pos =
            WeightedLinear::load(format, &vb.pp("linear_pos"), (n_feat, n_feat), None, |vb| {
                vb.get((n_feat, n_feat), "weight")
            })?;
        let pos_bias_u = vb.get((n_head, n_feat / n_head), "pos_bias_u")?;
        let pos_bias_v = vb.get((n_head, n_feat / n_head), "pos_bias_v")?;
        Ok(Self {
            inner,
            linear_pos,
            pos_bias_u,
            pos_bias_v,
        })
    }

    fn rel_shift(x: Tensor) -> Result<Tensor> {
        let (b, h, tq, pos_len) = x.dims4()?;
        let x = x.pad_with_zeros(D::Minus1, 1, 0)?;
        let x = x.reshape((b, h, pos_len + 1, tq))?;
        let x = x.narrow(2, 1, pos_len)?;
        x.reshape((b, h, tq, pos_len))
    }

    pub(crate) fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        pos_emb: &Tensor,
        mask: Option<&Tensor>,
        cache: Option<&mut dyn CacheLike>,
    ) -> Result<Tensor> {
        let (b, tq, _) = q.dims3()?;
        let (_, tk, _) = k.dims3()?;
        let (q_u, q_v) = {
            let q_proj = self.inner.q_proj.forward(q)?;
            let q = q_proj.reshape((b, tq, self.inner.n_head, self.inner.head_dim))?;
            let q_u = q
                .broadcast_add(&self.pos_bias_u.reshape((
                    1,
                    1,
                    self.inner.n_head,
                    self.inner.head_dim,
                ))?)?
                .transpose(1, 2)?
                .contiguous()?;
            let q_v = q
                .broadcast_add(&self.pos_bias_v.reshape((
                    1,
                    1,
                    self.inner.n_head,
                    self.inner.head_dim,
                ))?)?
                .transpose(1, 2)?
                .contiguous()?;
            (q_u, q_v)
        };

        let mut k = self
            .inner
            .k_proj
            .forward(k)?
            .reshape((b, tk, self.inner.n_head, self.inner.head_dim))?
            .transpose(1, 2)?;
        let mut v = self
            .inner
            .v_proj
            .forward(v)?
            .reshape((b, tk, self.inner.n_head, self.inner.head_dim))?
            .transpose(1, 2)?;

        if let Some(cache) = cache {
            let (k_cached, v_cached) = cache.update_and_fetch_kv(k, v)?;
            k = k_cached;
            v = v_cached;
        }
        let v = v.contiguous()?;

        let scale = (self.inner.head_dim as f64).powf(-0.5);
        let k_len = k.dims4()?.2;
        let matrix_ac = {
            let k_t = k.transpose(2, 3)?.contiguous()?;
            drop(k);
            (&q_u.matmul(&k_t)? * scale)?
        };
        drop(q_u);
        let matrix_bd = {
            let p_proj = self.linear_pos.forward(pos_emb)?;
            let (_, pos_len, _) = p_proj.dims3()?;
            let p_t = p_proj
                .reshape((b, pos_len, self.inner.n_head, self.inner.head_dim))?
                .transpose(1, 2)?
                .transpose(2, 3)?
                .contiguous()?;
            drop(p_proj);
            let bd = q_v.matmul(&p_t)?;
            drop(p_t);
            drop(q_v);
            let mut bd = Self::rel_shift(bd)?;
            if bd.dims4()?.3 > k_len {
                bd = bd.narrow(3, 0, k_len)?;
            }
            (&bd * scale)?
        };

        let mut scores = matrix_ac.broadcast_add(&matrix_bd)?;
        drop(matrix_ac);
        drop(matrix_bd);
        if let Some(mask) = mask {
            scores = scores.broadcast_add(mask)?;
        }

        let attn = softmax_last_dim(&scores)?;
        drop(scores);
        let out = attn.matmul(&v)?;
        drop(attn);
        drop(v);
        let out = out
            .transpose(1, 2)?
            .reshape((b, tq, self.inner.n_head * self.inner.head_dim))?;
        self.inner.out_proj.forward(&out)
    }
}

/// The most frames the table built at load time covers, 164 seconds at the
/// usual 80 ms each. A checkpoint's `pos_emb_max_len` can ask for far more than
/// callers send at once, and the whole table would stay in device memory.
const MAX_TABLE_FRAMES: NonZeroUsize = NonZeroUsize::new(512).unwrap();

#[derive(Debug, Clone)]
pub(crate) struct RelPositionalEncoding {
    d_model: usize,
    max_len: NonZeroUsize,
    scale: f64,
    pe: Tensor,
}

impl RelPositionalEncoding {
    pub(crate) fn new(
        d_model: usize,
        max_len: NonZeroUsize,
        scale_input: bool,
        device: &Device,
    ) -> Result<Self> {
        let scale = if scale_input {
            (d_model as f64).sqrt()
        } else {
            1.0
        };
        let max_len = max_len.min(MAX_TABLE_FRAMES);
        let pe = Self::build_pe(d_model, max_len, device)?;
        Ok(Self {
            d_model,
            max_len,
            scale,
            pe,
        })
    }

    /// Builds the table for positions `max_len - 1` down to `-(max_len - 1)`.
    fn build_pe(d_model: usize, max_len: NonZeroUsize, device: &Device) -> Result<Tensor> {
        let max_len = max_len.get();
        let len = 2 * max_len - 1;
        let mut data = vec![0f32; len * d_model];
        let mut div_term = Vec::with_capacity(d_model / 2);
        for i in 0..(d_model / 2) {
            let exp = -((10000.0f64).ln() / d_model as f64) * (2 * i) as f64;
            div_term.push(exp.exp() as f32);
        }
        for idx in 0..len {
            let position = (max_len - 1) as i32 - idx as i32;
            let pos_f = position as f32;
            for i in 0..(d_model / 2) {
                let v = pos_f * div_term[i];
                data[idx * d_model + 2 * i] = v.sin();
                data[idx * d_model + 2 * i + 1] = v.cos();
            }
        }
        Tensor::from_vec(data, (1, len, d_model), device)?.to_dtype(DType::F32)
    }

    /// Scales `x` and returns the relative position embeddings for
    /// `offset` cached frames followed by the frames of `x`.
    ///
    /// Inputs up to `max_len` frames slice the table built at load time.
    /// Longer inputs build a table for this call only, so the encoding is
    /// never mutated and a model can run inference from several threads.
    /// Both paths produce the same values for the same positions.
    pub(crate) fn forward(&self, x: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        let (_, seq_len, _) = x.dims3()?;
        let Some(input_len) = NonZeroUsize::new(seq_len + offset) else {
            return Err(candle::Error::Msg(
                "relative positional encoding needs at least one frame".to_string(),
            ));
        };
        let pos_emb = if input_len > self.max_len {
            Self::build_pe(self.d_model, input_len, x.device())?
        } else {
            // The table holds positions `max_len - 1` down to
            // `-(max_len - 1)`, with position 0 at index `max_len - 1`.
            let center = self.max_len.get() - 1;
            let input_len = input_len.get();
            self.pe
                .narrow(1, center - (input_len - 1), 2 * input_len - 1)?
        };
        let x = (x * self.scale)?;
        Ok((x, pos_emb))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn len(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    #[test]
    fn rel_pos_encoding_rejects_zero_frames() {
        let device = Device::Cpu;
        let pos_enc = RelPositionalEncoding::new(8, len(16), false, &device).unwrap();
        let empty = Tensor::zeros((1, 0, 8), DType::F32, &device).unwrap();
        assert!(pos_enc.forward(&empty, 0).is_err());
        // With cached frames before it, an empty chunk still has positions.
        let (_, pos) = pos_enc.forward(&empty, 3).unwrap();
        assert_eq!(pos.dims3().unwrap(), (1, 5, 8));
    }

    #[test]
    fn rel_pos_encoding_beyond_max_len_matches_a_larger_table() {
        let device = Device::Cpu;
        let small = RelPositionalEncoding::new(8, len(4), false, &device).unwrap();
        let large = RelPositionalEncoding::new(8, len(32), false, &device).unwrap();
        for (frames, offset) in [(1, 0), (4, 0), (5, 0), (3, 6), (20, 0)] {
            let x = Tensor::zeros((1, frames, 8), DType::F32, &device).unwrap();
            let (_, from_small) = small.forward(&x, offset).unwrap();
            let (_, from_large) = large.forward(&x, offset).unwrap();
            let input_len = frames + offset;
            assert_eq!(from_small.dims3().unwrap(), (1, 2 * input_len - 1, 8));
            assert_eq!(
                from_small.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                from_large.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                "frames {frames}, offset {offset}"
            );
        }
    }
}
