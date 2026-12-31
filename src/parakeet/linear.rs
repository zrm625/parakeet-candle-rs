//! Linear layers whose weights can be stored in quantized formats,
//! with optional pre-quantized binary cache for fast model loading.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;

use candle::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle::{Device, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder};

const UQ_MAGIC: &[u8; 4] = b"UQ01";

/// Pre-quantized tensor payloads loaded from a `.uq` cache file.
pub struct QuantCache {
    entries: HashMap<String, (GgmlDType, Vec<usize>, Vec<u8>)>,
}

/// Records quantized tensors produced during a normal load so they can be
/// written to a `.uq` cache file.
#[derive(Default)]
pub struct QuantRecorder {
    entries: Vec<(String, GgmlDType, Vec<usize>, Vec<u8>)>,
    /// Counter per prefix for disambiguating layers that share a VarBuilder
    /// prefix (e.g. LSTM `w_ih` and `w_hh`).
    counts: HashMap<String, usize>,
}

thread_local! {
    static ACTIVE_CACHE: RefCell<Option<QuantCache>> = const { RefCell::new(None) };
    static CACHE_COUNTS: RefCell<HashMap<String, usize>> = RefCell::new(HashMap::new());
    static ACTIVE_RECORDER: RefCell<Option<QuantRecorder>> = const { RefCell::new(None) };
}

fn dtype_to_u8(d: GgmlDType) -> u8 {
    match d {
        GgmlDType::Q8_0 => 1,
        GgmlDType::Q6K => 2,
        GgmlDType::Q5K => 3,
        GgmlDType::Q4K => 4,
        GgmlDType::Q3K => 5,
        GgmlDType::Q2K => 6,
        _ => 0,
    }
}

fn u8_to_dtype(v: u8) -> Option<GgmlDType> {
    match v {
        1 => Some(GgmlDType::Q8_0),
        2 => Some(GgmlDType::Q6K),
        3 => Some(GgmlDType::Q5K),
        4 => Some(GgmlDType::Q4K),
        5 => Some(GgmlDType::Q3K),
        6 => Some(GgmlDType::Q2K),
        _ => None,
    }
}

impl QuantCache {
    /// Loads a `.uq` file of at most `max_bytes` if its magic, config hash,
    /// and format tag match and every matrix has the bytes its shape needs.
    pub fn load(
        path: &Path,
        max_bytes: u64,
        expected_hash: &[u8; 32],
        format_tag: u8,
    ) -> Option<Self> {
        let file = std::fs::File::open(path).ok()?;
        let size = file.metadata().ok()?.len();
        if size > max_bytes {
            return None;
        }
        let mut file = Reader { file, left: size };
        if &file.array::<4>()? != UQ_MAGIC
            || &file.array::<32>()? != expected_hash
            || file.array::<1>()? != [format_tag]
        {
            return None;
        }
        let count = u32::from_le_bytes(file.array()?);
        let mut entries = HashMap::new();
        for _ in 0..count {
            let length = u32::from_le_bytes(file.array()?);
            let key = String::from_utf8(file.bytes(length.into())?).ok()?;
            let [dtype, rank] = file.array()?;
            let dtype = u8_to_dtype(dtype)?;
            let dims: Vec<usize> = (0..rank)
                .map(|_| usize::try_from(u64::from_le_bytes(file.array()?)).ok())
                .collect::<Option<_>>()?;
            let length = u64::from_le_bytes(file.array()?);
            if quantized_bytes(dtype, &dims)? != length {
                return None;
            }
            entries.insert(key, (dtype, dims, file.bytes(length)?));
        }
        Some(Self { entries })
    }
}

/// Reads a file without allocating more than it has left.
struct Reader {
    file: std::fs::File,
    left: u64,
}

impl Reader {
    fn bytes(&mut self, count: u64) -> Option<Vec<u8>> {
        self.left = self.left.checked_sub(count)?;
        let mut bytes = vec![0; usize::try_from(count).ok()?];
        self.file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.bytes(N as u64)?.try_into().ok()
    }
}

/// The size of a quantized matrix, unless its rows aren't whole blocks.
fn quantized_bytes(dtype: GgmlDType, dims: &[usize]) -> Option<u64> {
    let block = dtype.block_size();
    if !dims.last()?.is_multiple_of(block) {
        return None;
    }
    let values = dims
        .iter()
        .try_fold(1usize, |total, &dim| total.checked_mul(dim))?;
    u64::try_from((values / block).checked_mul(dtype.type_size())?).ok()
}

impl QuantRecorder {
    pub fn save(&self, path: &Path, config_hash: &[u8; 32], format_tag: u8) -> std::io::Result<()> {
        let tmp = path.with_extension("uq.tmp");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(UQ_MAGIC)?;
        f.write_all(config_hash)?;
        f.write_all(&[format_tag])?;
        f.write_all(&(self.entries.len() as u32).to_le_bytes())?;
        for (key, dtype, dims, data) in &self.entries {
            f.write_all(&(key.len() as u32).to_le_bytes())?;
            f.write_all(key.as_bytes())?;
            f.write_all(&[dtype_to_u8(*dtype), dims.len() as u8])?;
            for &d in dims {
                f.write_all(&(d as u64).to_le_bytes())?;
            }
            f.write_all(&(data.len() as u64).to_le_bytes())?;
            f.write_all(data)?;
        }
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)
    }
}

/// Runs `f` with `cache` supplying pre-quantized matrices on this thread.
pub fn with_quant_cache<T>(cache: QuantCache, f: impl FnOnce() -> Result<T>) -> Result<T> {
    ACTIVE_CACHE.with(|c| *c.borrow_mut() = Some(cache));
    CACHE_COUNTS.with(|c| c.borrow_mut().clear());
    let res = f();
    ACTIVE_CACHE.with(|c| *c.borrow_mut() = None);
    CACHE_COUNTS.with(|c| c.borrow_mut().clear());
    res
}

/// Runs `f` while recording all quantized matrices on this thread.
pub fn with_quant_recorder<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, QuantRecorder)> {
    ACTIVE_RECORDER.with(|r| *r.borrow_mut() = Some(QuantRecorder::default()));
    let res = f();
    let rec = ACTIVE_RECORDER
        .with(|r| r.borrow_mut().take())
        .unwrap_or_default();
    Ok((res?, rec))
}

/// How a loaded model stores weight matrices.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WeightFormat {
    /// The checkpoint's float32 weights.
    #[default]
    Float32,
    /// GGML's Q8_0: 8-bit integers with one scale for every 32 weights.
    Q8,
    /// GGML's Q6_K: ~6.56 bits/weight.
    Q6K,
    /// GGML's Q5_K: ~5.5 bits/weight.
    Q5K,
    /// GGML's Q4_K: ~4.5 bits/weight.
    Q4K,
    /// GGML's Q3_K: ~3.44 bits/weight.
    Q3K,
    /// Mixed sensitivity-aware quantization: attention/conv in Q5_K/Q6_K,
    /// FFNs in Q4_K (layers 22-23 kept higher).
    Mixed,
    /// Compact mixed quantization: FFNs in Q3_K, attention/conv in Q4_K,
    /// final layer in Q5_K.
    MixedCompact,
}

impl WeightFormat {
    pub fn tag(self) -> u8 {
        match self {
            Self::Float32 => 0,
            Self::Q8 => 1,
            Self::Q6K => 2,
            Self::Q5K => 3,
            Self::Q4K => 4,
            Self::Q3K => 5,
            Self::Mixed => 6,
            Self::MixedCompact => 7,
        }
    }

    pub(crate) fn is_quantized(self) -> bool {
        !matches!(self, Self::Float32)
    }

    pub(crate) fn ggml_dtype(self) -> Option<GgmlDType> {
        match self {
            Self::Float32 => None,
            Self::Q8 => Some(GgmlDType::Q8_0),
            Self::Q6K => Some(GgmlDType::Q6K),
            Self::Q5K => Some(GgmlDType::Q5K),
            Self::Q4K => Some(GgmlDType::Q4K),
            Self::Q3K => Some(GgmlDType::Q3K),
            Self::Mixed => Some(GgmlDType::Q5K),
            Self::MixedCompact => Some(GgmlDType::Q4K),
        }
    }

    /// Selects a quantization dtype for a specific encoder role and layer.
    pub(crate) fn for_layer(self, layer_idx: usize, n_layers: usize, is_ffn: bool) -> Self {
        match self {
            Self::Mixed => {
                if layer_idx + 1 >= n_layers {
                    if is_ffn { Self::Q6K } else { Self::Q8 }
                } else if layer_idx + 3 >= n_layers {
                    if is_ffn { Self::Q5K } else { Self::Q6K }
                } else if is_ffn {
                    Self::Q4K
                } else {
                    Self::Q5K
                }
            }
            Self::MixedCompact => {
                if layer_idx + 1 >= n_layers {
                    if is_ffn { Self::Q4K } else { Self::Q5K }
                } else if is_ffn {
                    Self::Q3K
                } else {
                    Self::Q4K
                }
            }
            other => other,
        }
    }
}

/// Multiplies by a weight matrix and adds an optional bias.
#[derive(Debug, Clone)]
pub(crate) enum WeightedLinear {
    Float32(Linear),
    Quantized {
        weight: QMatMul,
        bias: Option<Tensor>,
    },
}

impl WeightedLinear {
    /// Loads `bias` onto `vb`'s device and lets `weight` load its matrix, of
    /// `shape` `(out, in)`, from the builder it is given. A quantized matrix is
    /// rounded on the CPU, so its float32 form never takes device memory.
    pub(crate) fn load(
        format: WeightFormat,
        vb: &VarBuilder,
        shape: (usize, usize),
        bias: Option<Tensor>,
        weight: impl FnOnce(VarBuilder) -> Result<Tensor>,
    ) -> Result<Self> {
        match format.ggml_dtype() {
            None => Ok(Self::Float32(Linear::new(weight(vb.clone())?, bias))),
            Some(dtype) => {
                let prefix = vb.prefix();
                let cached = ACTIVE_CACHE.with(|cell| {
                    let mut borrow = cell.borrow_mut();
                    let cache = borrow.as_mut()?;
                    let idx = CACHE_COUNTS.with(|cc| {
                        let mut m = cc.borrow_mut();
                        let e = m.entry(prefix.clone()).or_insert(0);
                        let cur = *e;
                        *e += 1;
                        cur
                    });
                    let key = format!("{prefix}#{idx}");
                    cache.entries.remove(&key)
                });
                if let Some((actual, dims, bytes)) = cached {
                    if dims != [shape.0, shape.1] {
                        return Err(candle::Error::Msg(format!(
                            "cached matrix {prefix} has shape {dims:?}, not {shape:?}"
                        )));
                    }
                    let storage = QStorage::from_data(bytes.into(), vb.device(), actual)?;
                    let weight = QTensor::new(storage, dims)?;
                    return Ok(Self::Quantized {
                        weight: QMatMul::from_qtensor(weight)?,
                        bias,
                    });
                }
                let weight = weight(vb.clone().set_device(Device::Cpu))?;
                let cols = *weight.dims().last().unwrap_or(&0);
                // K-quants require the inner dimension to be a multiple of 256;
                // fall back to Q8_0 (block size 32) when not divisible.
                let actual = if !cols.is_multiple_of(dtype.block_size()) {
                    GgmlDType::Q8_0
                } else {
                    dtype
                };
                if !cols.is_multiple_of(actual.block_size()) {
                    return Ok(Self::Float32(Linear::new(
                        weight.to_device(vb.device())?,
                        bias,
                    )));
                }
                let rounded = QTensor::quantize(&weight, actual)?;
                let data = rounded.data()?;
                ACTIVE_RECORDER.with(|cell| {
                    if let Some(rec) = cell.borrow_mut().as_mut() {
                        let e = rec.counts.entry(prefix.clone()).or_insert(0);
                        let idx = *e;
                        *e += 1;
                        let key = format!("{prefix}#{idx}");
                        rec.entries
                            .push((key, actual, weight.dims().to_vec(), data.to_vec()));
                    }
                });
                // `QTensor::quantize_onto` allocates every matrix twice, and
                // the freed copies leave gaps that CUDA's pool never returns.
                let storage = QStorage::from_data(data, vb.device(), actual)?;
                let weight = QTensor::new(storage, weight.shape())?;
                Ok(Self::Quantized {
                    weight: QMatMul::from_qtensor(weight)?,
                    bias,
                })
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn has_bias(&self) -> bool {
        match self {
            Self::Float32(linear) => linear.bias().is_some(),
            Self::Quantized { bias, .. } => bias.is_some(),
        }
    }
}

impl Module for WeightedLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Float32(linear) => linear.forward(x),
            Self::Quantized { weight, bias } => {
                let x = weight.forward(&x.contiguous()?)?;
                match bias {
                    Some(bias) => x.broadcast_add(bias),
                    None => Ok(x),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle::DType;

    use super::*;

    #[test]
    fn q8_multiplies_almost_as_float32_does() {
        let (inputs, outputs) = (64, 32);
        let random = |shape: (usize, usize)| Tensor::randn(0f32, 1.0, shape, &Device::Cpu).unwrap();
        let weights = HashMap::from([("weight".to_string(), random((outputs, inputs)))]);
        let vb = VarBuilder::from_tensors(weights, DType::F32, &Device::Cpu);
        let bias = Tensor::ones(outputs, DType::F32, &Device::Cpu).unwrap();
        let load = |format, bias| {
            WeightedLinear::load(format, &vb, (outputs, inputs), bias, |vb| {
                vb.get((outputs, inputs), "weight")
            })
            .unwrap()
        };
        let x = random((5, inputs)).unsqueeze(0).unwrap();
        for bias in [None, Some(bias)] {
            let exact = load(WeightFormat::Float32, bias.clone());
            let rounded = load(WeightFormat::Q8, bias.clone());
            assert_eq!(rounded.has_bias(), bias.is_some());
            let error = (exact.forward(&x).unwrap() - rounded.forward(&x).unwrap())
                .and_then(|d| d.abs()?.flatten_all()?.max(0)?.to_vec0::<f32>())
                .unwrap();
            // Outputs have a standard deviation of 8.
            assert!(error > 0.0 && error < 0.5, "error {error}");
        }
    }

    const HASH: [u8; 32] = [7; 32];

    fn load_cache(bytes: &[u8], max_bytes: u64) -> Option<QuantCache> {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.uq");
        std::fs::write(&path, bytes).unwrap();
        QuantCache::load(&path, max_bytes, &HASH, WeightFormat::Q8.tag())
    }

    /// A cache file with one Q8_0 matrix at `m`.
    fn cache_file(shape: [u64; 2], length: u64, data: &[u8]) -> Vec<u8> {
        let mut bytes = UQ_MAGIC.to_vec();
        bytes.extend(HASH);
        bytes.push(WeightFormat::Q8.tag());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(b"m#0");
        bytes.extend([dtype_to_u8(GgmlDType::Q8_0), 2]);
        bytes.extend(shape.iter().flat_map(|dim| dim.to_le_bytes()));
        bytes.extend(length.to_le_bytes());
        bytes.extend(data);
        bytes
    }

    #[test]
    fn damaged_caches_are_rejected_before_allocating() {
        // One block of 32 values is 34 bytes.
        let good = cache_file([2, 32], 68, &[0; 68]);
        assert!(load_cache(&good, 1 << 20).is_some());
        assert!(load_cache(&good, good.len() as u64 - 1).is_none());
        assert!(load_cache(&good[..good.len() - 1], 1 << 20).is_none());
        for (shape, length) in [
            ([2, 32], u64::MAX),
            ([2, 32], 34),
            ([2, 33], 68),
            ([u64::MAX, 32], 68),
            ([1 << 40, 32], 34 << 40),
        ] {
            let bytes = cache_file(shape, length, &[0; 68]);
            assert!(load_cache(&bytes, 1 << 20).is_none(), "{shape:?} {length}");
        }
        // The key's length and the number of matrices.
        for at in [41, 37] {
            let mut bytes = good.clone();
            bytes[at..at + 4].fill(0xff);
            assert!(load_cache(&bytes, 1 << 20).is_none());
        }
    }

    #[test]
    fn a_cached_matrix_must_have_the_layers_shape() {
        let vb = VarBuilder::zeros(DType::F32, &Device::Cpu).pp("m");
        for (shape, fits) in [((2, 32), true), ((1, 64), false)] {
            let cache = load_cache(&cache_file([2, 32], 68, &[0; 68]), 1 << 20).unwrap();
            let loaded = with_quant_cache(cache, || {
                WeightedLinear::load(WeightFormat::Q8, &vb, shape, None, |_| {
                    candle::bail!("not in the cache")
                })
            });
            assert_eq!(loaded.is_ok(), fits, "{shape:?}");
        }
    }
}
