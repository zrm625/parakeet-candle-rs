use std::fmt;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use candle::{Device, Result, Tensor};
use candle_nn::VarBuilder;

use crate::parakeet::alignment::{AlignedResult, SentenceConfig, into_sentences};
use crate::parakeet::audio::{AudioReader, PreprocessArgs, UndecodablePackets, get_logmel};
use crate::parakeet::chunking::{self, ChunkProgress, Chunking};
use crate::parakeet::conformer::{Conformer, ConformerArgs};
use crate::parakeet::ctc::{AuxCTCArgs, ConvASRDecoder, ConvASRDecoderArgs, CtcDecoder};
use crate::parakeet::decoder::{Decoder, DecoderState, Transducer, decode_last_window};
use crate::parakeet::linear::WeightFormat;
use crate::parakeet::rnnt::{JointArgs, JointNetwork, PredictArgs, PredictNetwork, RnntDecoder};
use crate::parakeet::streaming::{StreamingConfig, StreamingParakeet};
use crate::parakeet::tdt::{Beam, Durations, TdtDecoder};
use crate::parakeet::words::ExpectedWords;

#[derive(Debug, Clone)]
pub struct Greedy;

#[derive(Debug, Clone)]
pub enum Decoding {
    Greedy(Greedy),
    /// Beam search. Only TDT and TDT-CTC models support it; see
    /// [`Architecture::supports_beam`]. Transcribing with an RNNT or CTC
    /// model returns an error.
    Beam(Beam),
}

/// Settings for time-synchronous RNNT beam search with prefix merging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RnntBeamConfig {
    /// Maximum active hypotheses kept after each frame (e.g. 4 or 8).
    pub beam_size: usize,
    /// Additive log-prob reward per emitted non-blank token.
    pub token_bonus: f32,
    /// Skip branching on frames where `beam.len() == 1` and top-1 beats #2 by >= `fast_margin`.
    pub fast_margin: f32,
    /// Prune intra-frame expansions worse than `best_blank - prune_margin`.
    pub prune_margin: f32,
}

impl Default for RnntBeamConfig {
    fn default() -> Self {
        Self {
            beam_size: 4,
            token_bonus: 0.0,
            fast_margin: 4.5,
            prune_margin: 5.0,
        }
    }
}

/// Callback type for N-best hypothesis rescoring.
pub type NBestRescoreFn = dyn Fn(&[(f64, String)]) -> usize + Send + Sync;

/// Optional N-best rescorer invoked on the finished RNNT beam candidates
/// `(acoustic_score, text)`, returning the index of the selected candidate.
#[derive(Clone)]
pub struct NBestRescorer(pub Arc<NBestRescoreFn>);

impl fmt::Debug for NBestRescorer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NBestRescorer(..)")
    }
}

#[derive(Debug, Clone)]
pub struct DecodingConfig {
    pub decoding: Decoding,
    pub sentence: SentenceConfig,
    /// Words to prefer, from [`ParakeetModel::expected_words`].
    pub expected_words: Option<ExpectedWords>,
    /// Optional time-synchronous RNNT beam search settings.
    pub rnnt_beam: Option<RnntBeamConfig>,
    /// Optional N-best rescorer for RNNT beam hypotheses.
    pub nbest_rescorer: Option<NBestRescorer>,
}

impl Default for DecodingConfig {
    fn default() -> Self {
        Self {
            decoding: Decoding::Greedy(Greedy),
            sentence: SentenceConfig::default(),
            expected_words: None,
            rnnt_beam: None,
            nbest_rescorer: None,
        }
    }
}

/// The most tokens a transducer emits on one encoder frame when the config
/// does not set `decoding.greedy.max_symbols`. This is NeMo's default.
///
/// Both greedy and beam decoding apply the limit.
const DEFAULT_MAX_SYMBOLS: NonZeroUsize = NonZeroUsize::new(10).unwrap();

#[derive(Debug, Clone, serde::Deserialize)]
struct GreedyConfig {
    #[serde(
        default = "default_max_symbols",
        deserialize_with = "deserialize_max_symbols"
    )]
    max_symbols: NonZeroUsize,
}

impl Default for GreedyConfig {
    fn default() -> Self {
        Self {
            max_symbols: DEFAULT_MAX_SYMBOLS,
        }
    }
}

fn default_max_symbols() -> NonZeroUsize {
    DEFAULT_MAX_SYMBOLS
}

/// Reads `max_symbols`: `null` means the default, and the value must be at
/// least 1. NeMo rejects zero and negative values too.
fn deserialize_max_symbols<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<NonZeroUsize, D::Error> {
    use serde::{Deserialize, de::Error};
    match Option::<i64>::deserialize(deserializer)? {
        None => Ok(DEFAULT_MAX_SYMBOLS),
        Some(v) => usize::try_from(v)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| {
                D::Error::custom(format!(
                    "decoding.greedy.max_symbols must be at least 1, got {v}"
                ))
            }),
    }
}

/// Reads `decoding.greedy`, where `null` means the defaults.
fn deserialize_greedy<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<GreedyConfig, D::Error> {
    use serde::Deserialize;
    Ok(Option::<GreedyConfig>::deserialize(deserializer)?.unwrap_or_default())
}

/// The parts of a NeMo config every architecture shares.
#[derive(Debug, Clone, serde::Deserialize)]
struct EncoderConfig {
    preprocessor: PreprocessArgs,
    encoder: ConformerArgs,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct TdtDecodingArgs {
    model_type: String,
    durations: Durations,
    #[serde(default, deserialize_with = "deserialize_greedy")]
    greedy: GreedyConfig,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct TdtConfig {
    decoder: PredictArgs,
    joint: JointArgs,
    decoding: TdtDecodingArgs,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RnntDecodingArgs {
    #[serde(default, deserialize_with = "deserialize_greedy")]
    greedy: GreedyConfig,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RnntConfig {
    decoder: PredictArgs,
    joint: JointArgs,
    decoding: RnntDecodingArgs,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct CtcConfig {
    decoder: ConvASRDecoderArgs,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct AuxCtcConfig {
    aux_ctc: AuxCTCArgs,
}

/// A decoder config that has been parsed and checked before any weights load.
///
/// The decoders treat id `vocabulary.len()` as blank and split the joint
/// output after it, so `parse` rejects any class count that disagrees with
/// the vocabulary, and TDT duration lists that cannot make progress.
enum DecoderSpec {
    Tdt {
        config: TdtConfig,
        /// The auxiliary CTC head of a hybrid model, stored under
        /// `ctc_decoder` as in NeMo. It is loaded only to check that the
        /// checkpoint is complete.
        aux_ctc: Option<ConvASRDecoderArgs>,
    },
    Rnnt(RnntConfig),
    Ctc(CtcConfig),
}

impl DecoderSpec {
    fn parse(architecture: Architecture, config: &serde_json::Value) -> Result<Self> {
        Ok(match architecture {
            Architecture::Tdt | Architecture::TdtCtc => {
                let tdt: TdtConfig = parse(config)?;
                if tdt.decoding.model_type != "tdt" {
                    return Err(candle::Error::Msg("model type must be tdt".to_string()));
                }
                check_transducer(&tdt.decoder, &tdt.joint)?;
                let durations = tdt.decoding.durations.len();
                if tdt.joint.num_extra_outputs != durations {
                    return Err(candle::Error::Msg(format!(
                        "joint.num_extra_outputs is {} but decoding.durations has {durations} entries",
                        tdt.joint.num_extra_outputs
                    )));
                }
                let aux_ctc = if architecture == Architecture::TdtCtc {
                    let aux: AuxCtcConfig = parse(config)?;
                    aux.aux_ctc.decoder.validate("aux_ctc.decoder")?;
                    Some(aux.aux_ctc.decoder)
                } else {
                    None
                };
                Self::Tdt {
                    config: tdt,
                    aux_ctc,
                }
            }
            Architecture::Rnnt => {
                let rnnt: RnntConfig = parse(config)?;
                check_transducer(&rnnt.decoder, &rnnt.joint)?;
                if rnnt.joint.num_extra_outputs != 0 {
                    return Err(candle::Error::Msg(format!(
                        "joint.num_extra_outputs must be 0 for an RNNT model, got {}",
                        rnnt.joint.num_extra_outputs
                    )));
                }
                Self::Rnnt(rnnt)
            }
            Architecture::Ctc => {
                let ctc: CtcConfig = parse(config)?;
                ctc.decoder.validate("decoder")?;
                Self::Ctc(ctc)
            }
        })
    }

    fn load(
        self,
        format: WeightFormat,
        vb: &VarBuilder,
        time_ratio: f64,
    ) -> Result<Box<dyn Decoder>> {
        Ok(match self {
            Self::Tdt { config, aux_ctc } => {
                let transducer = load_transducer(&config.decoder, &config.joint, format, vb)?;
                if let Some(aux_ctc) = aux_ctc {
                    ConvASRDecoder::load(&aux_ctc, vb.pp("ctc_decoder"))?;
                }
                Box::new(TdtDecoder {
                    transducer,
                    vocabulary: config.joint.vocabulary,
                    durations: config.decoding.durations,
                    max_symbols: config.decoding.greedy.max_symbols,
                    time_ratio,
                })
            }
            Self::Rnnt(config) => Box::new(RnntDecoder {
                transducer: load_transducer(&config.decoder, &config.joint, format, vb)?,
                vocabulary: config.joint.vocabulary,
                max_symbols: config.decoding.greedy.max_symbols,
                time_ratio,
            }),
            Self::Ctc(config) => Box::new(CtcDecoder {
                head: ConvASRDecoder::load(&config.decoder, vb.pp("decoder"))?,
                vocabulary: config.decoder.vocabulary,
                time_ratio,
            }),
        })
    }
}

/// Checks that the prediction and joint networks agree with the vocabulary.
fn check_transducer(predictor: &PredictArgs, joint: &JointArgs) -> Result<()> {
    let vocabulary = joint.vocabulary.len();
    for (key, count) in [
        ("joint.num_classes", joint.num_classes),
        ("decoder.vocab_size", predictor.vocab_size),
    ] {
        if count != vocabulary {
            return Err(candle::Error::Msg(format!(
                "{key} is {count} but joint.vocabulary has {vocabulary} entries"
            )));
        }
    }
    Ok(())
}

/// The decoder architecture of a loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Architecture {
    /// Token-and-duration transducer.
    Tdt,
    /// Conventional RNN transducer.
    Rnnt,
    /// Connectionist temporal classification.
    Ctc,
    /// Hybrid TDT model with an auxiliary CTC head. Decodes with TDT.
    TdtCtc,
}

impl Architecture {
    /// Whether models of this architecture can decode with
    /// [`Decoding::Beam`]. Only TDT and TDT-CTC can; RNNT and CTC decode
    /// greedily only.
    pub fn supports_beam(self) -> bool {
        matches!(self, Self::Tdt | Self::TdtCtc)
    }
}

/// A loaded Parakeet model: a Conformer encoder and one decoder.
///
/// Inference takes `&self` and never modifies the model, so one loaded
/// model can be shared across threads, for example in an `Arc`, and used
/// for concurrent transcription without a lock.
#[derive(Debug)]
pub struct ParakeetModel {
    architecture: Architecture,
    pub(crate) preprocessor: PreprocessArgs,
    pub(crate) subsampling_factor: usize,
    pub(crate) encoder: Conformer,
    pub(crate) decoder: Box<dyn Decoder>,
    pub(crate) device: Device,
}

// Sharing a model across threads is part of the public contract.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ParakeetModel>();
};

impl ParakeetModel {
    pub fn architecture(&self) -> Architecture {
        self.architecture
    }

    pub fn sample_rate(&self) -> usize {
        self.preprocessor.sample_rate()
    }

    pub fn preprocessor_config(&self) -> &PreprocessArgs {
        &self.preprocessor
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn vocabulary(&self) -> &[String] {
        self.decoder.vocabulary()
    }

    /// Prepares words for [`DecodingConfig::expected_words`]. Build the list
    /// once and reuse it. It only works with models that share this model's
    /// vocabulary.
    ///
    /// Fails if this isn't an RNNT model.
    pub fn expected_words<S: AsRef<str>>(&self, words: &[S]) -> Result<ExpectedWords> {
        let words = ExpectedWords::new(words, self.vocabulary());
        self.check_expected_words(&words)?;
        Ok(words)
    }

    fn check_expected_words(&self, words: &ExpectedWords) -> Result<()> {
        if self.architecture != Architecture::Rnnt {
            return Err(candle::Error::Msg(format!(
                "expected words need an RNNT model, but the model is {:?}",
                self.architecture
            )));
        }
        if words.vocabulary_size() != self.vocabulary().len() {
            return Err(candle::Error::Msg(
                "the expected words were built for another model's vocabulary".to_string(),
            ));
        }
        Ok(())
    }

    /// Fails if this model can't decode with `config`, before any audio is
    /// read or encoded.
    fn check_decoding(&self, config: &DecodingConfig) -> Result<()> {
        if let Some(words) = &config.expected_words {
            self.check_expected_words(words)?;
        }
        match config.decoding {
            Decoding::Beam(_) if !self.architecture.supports_beam() => {
                Err(candle::Error::Msg(format!(
                    "beam search needs a TDT or TDT-CTC model, but the model is {:?}",
                    self.architecture
                )))
            }
            Decoding::Beam(_) | Decoding::Greedy(_) => Ok(()),
        }
    }

    /// Runs the Conformer encoder on a log-mel batch from [`get_logmel`],
    /// computed as [`generate`](Self::generate) describes.
    ///
    /// Returns the encoder features, shaped `(batch, frames, d_model)`, and
    /// the valid frame count of each batch item as `i64`.
    pub fn encode(&self, mel: &Tensor) -> Result<(Tensor, Tensor)> {
        self.encoder.forward(mel)
    }

    /// Transcribes a log-mel batch of shape `(B, T, F)` or `(T, F)`, one
    /// result per batch row.
    ///
    /// Compute each row with [`get_logmel`] from mono `f32` samples at
    /// [`Self::sample_rate`] and this model's
    /// [`preprocessor_config`](Self::preprocessor_config). Mix multichannel
    /// audio down and resample it first; [`load_audio`](crate::parakeet::load_audio) and [`AudioReader`]
    /// do both for files. Features computed at another rate or with other
    /// settings give a wrong transcript without an error.
    ///
    /// Fails if `config` asks for beam search and the model's architecture
    /// doesn't support it; see [`Architecture::supports_beam`].
    pub fn generate(&self, mel: &Tensor, config: &DecodingConfig) -> Result<Vec<AlignedResult>> {
        self.check_decoding(config)?;
        let mel = if mel.dims().len() == 2 {
            mel.unsqueeze(0)?
        } else {
            mel.clone()
        };
        log::debug!("mel dims={:?}", mel.dims());
        let (features, lengths) = self.encoder.forward(&mel)?;
        let lengths = lengths.to_vec1::<i64>()?;
        log::debug!(
            "encoder features dims={:?} lengths={lengths:?}",
            features.dims()
        );
        lengths
            .into_iter()
            .enumerate()
            .map(|(row, length)| {
                let features = features.narrow(0, row, 1)?.narrow(1, 0, length as usize)?;
                let tokens = decode_last_window(
                    self.decoder.as_ref(),
                    &features,
                    &DecoderState::default(),
                    config,
                )?;
                Ok(AlignedResult::new(into_sentences(tokens, &config.sentence)))
            })
            .collect()
    }

    /// Transcribes mono `samples` at [`Self::sample_rate`]. Input shorter
    /// than one hop, including empty input, gives an empty result without
    /// running the model. Every file transcription path decodes through
    /// here, so they all treat short input the same way.
    fn generate_samples(&self, samples: &[f32], config: &DecodingConfig) -> Result<AlignedResult> {
        let sample_rate = self.sample_rate();
        log::debug!(
            "audio {} samples, {:.2}s at {sample_rate} Hz",
            samples.len(),
            samples.len() as f64 / sample_rate as f64
        );
        if samples.len() < self.preprocessor.hop_length() {
            return Ok(AlignedResult::new(Vec::new()));
        }
        let mel = get_logmel(samples, &self.preprocessor, &self.device)?;
        Ok(self.generate(&mel, config)?.swap_remove(0))
    }

    /// Transcribes an audio file, loading it fully into memory.
    ///
    /// With `chunking`, audio is decoded in windows whose tokens are
    /// merged according to the policy in [`Chunking`]. The windows are checked
    /// against the model's sample rate and hop before the file is read.
    ///
    /// A file with less than one hop of audio, including an empty file,
    /// gives an empty result, as it does with
    /// [`transcribe_file_streaming`](Self::transcribe_file_streaming). A
    /// packet that fails to decode is handled as `undecodable` says: an
    /// error, or silence counted in
    /// [`AlignedResult::replaced_packets`]. A decoding the model doesn't
    /// support is an error, as with [`generate`](Self::generate), and the
    /// file isn't read.
    pub fn transcribe(
        &self,
        path: &Path,
        config: &DecodingConfig,
        chunking: Option<Chunking>,
        undecodable: UndecodablePackets,
    ) -> Result<AlignedResult> {
        self.check_decoding(config)?;
        let window = chunking
            .map(|c| c.window(self.sample_rate(), self.preprocessor.hop_length()))
            .transpose()?;
        let mut reader = AudioReader::open(path, self.sample_rate(), undecodable)?;
        let audio = reader.read_to_end()?;
        let result = match window {
            None => self.generate_samples(&audio, config)?,
            Some(window) => {
                chunking::transcribe_slice(&audio, window, &config.sentence, |samples| {
                    self.generate_samples(samples, config)
                })?
            }
        };
        Ok(result.with_replaced_packets(reader.replaced_packets()))
    }

    /// Transcribes an audio file in windows, reading it incrementally.
    /// The input buffer is bounded by the configured window duration.
    ///
    /// `on_progress` receives tokens as they become final, which lets a
    /// caller print a transcript progressively: joining every
    /// [`ChunkProgress::new_tokens`] gives exactly the tokens of the returned
    /// result. A token is final once it starts before the next window, and a
    /// later window never drops or replaces it. Where a merge would have
    /// revised a final token, the result can differ from
    /// [`transcribe`](Self::transcribe) with the same chunking. An
    /// error from `on_progress` stops transcription and is returned.
    ///
    /// Short and empty files give an empty result, and an unsupported
    /// decoding is an error, as with [`transcribe`](Self::transcribe).
    /// `undecodable` also works as it does there.
    pub fn transcribe_file_streaming(
        &self,
        path: &Path,
        config: &DecodingConfig,
        chunking: Chunking,
        undecodable: UndecodablePackets,
        on_progress: impl FnMut(ChunkProgress<'_>) -> Result<()>,
    ) -> Result<AlignedResult> {
        self.check_decoding(config)?;
        let sample_rate = self.sample_rate();
        let hop_length = self.preprocessor.hop_length();
        let window = chunking.window(sample_rate, hop_length)?;
        let mut reader = AudioReader::open(path, sample_rate, undecodable)?;
        let result = chunking::transcribe_source(
            &mut reader,
            window,
            &config.sentence,
            |samples| self.generate_samples(samples, config),
            on_progress,
        )?;
        Ok(result.with_replaced_packets(reader.replaced_packets()))
    }

    /// Starts an incremental transcription session with a rotating encoder
    /// cache. The model is borrowed for the session and is not modified.
    ///
    /// Fails if the model can't decode with `decoding`, as
    /// [`generate`](Self::generate) does.
    pub fn stream(
        &self,
        config: StreamingConfig,
        decoding: DecodingConfig,
    ) -> Result<StreamingParakeet<'_>> {
        self.check_decoding(&decoding)?;
        StreamingParakeet::new(self, config, decoding)
    }
}

/// Parses the text of a NeMo `config.json` for [`from_config_value`].
///
/// NeMo writes `config.json` with Python's `json` module, which spells
/// non-finite floats as the bare words `NaN`, `Infinity` and `-Infinity`.
/// Standard JSON has no such values, so `serde_json` rejects the file; the
/// config of `mlx-community/parakeet-ctc-0.6b`, for example, sets a beam
/// search weight to `-Infinity`. This parser reads each of those words as
/// a string holding it, for example `"-Infinity"`. The model never reads
/// those fields. A numeric field that it does read fails to load with a
/// type error instead of taking a wrong value; a string field, such as a
/// vocabulary entry, reads the word as text.
pub fn parse_config(json: &str) -> Result<serde_json::Value> {
    serde_json::from_str(&quote_non_finite(json)).map_err(candle::Error::wrap)
}

/// Quotes Python's non-finite float constants outside JSON strings.
fn quote_non_finite(json: &str) -> String {
    // `-Infinity` comes first so that its sign is quoted with it.
    const CONSTANTS: [&str; 3] = ["-Infinity", "Infinity", "NaN"];
    let bytes = json.as_bytes();
    let mut out = String::with_capacity(json.len());
    let mut copied = 0;
    let mut in_string = false;
    let mut i = 0;
    while i < bytes.len() {
        if in_string {
            match bytes[i] {
                // Skip the escaped byte, which may be a quote.
                b'\\' => i += 1,
                b'"' => in_string = false,
                _ => {}
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
        } else if let Some(constant) = CONSTANTS
            .iter()
            .find(|c| bytes[i..].starts_with(c.as_bytes()))
        {
            // Every constant starts with an ASCII byte, so `i` is a char
            // boundary.
            out.push_str(&json[copied..i]);
            out.push('"');
            out.push_str(constant);
            out.push('"');
            i += constant.len();
            copied = i;
            continue;
        }
        i += 1;
    }
    out.push_str(&json[copied..]);
    out
}

/// Loads a model from a NeMo `config.json` value and its weights.
///
/// Read `config.json` with [`parse_config`], which accepts the non-finite
/// numbers that NeMo configs can contain.
///
/// Weights keep the checkpoint's float32 values. To store them in 8 bits, use
/// [`from_config_value_with_format`].
pub fn from_config_value(config: serde_json::Value, vb: VarBuilder) -> Result<ParakeetModel> {
    from_config_value_with_format(config, vb, WeightFormat::Float32)
}

/// Loads a model as [`from_config_value`] does, storing the encoder's weight
/// matrices in `format`.
///
/// With [`WeightFormat::Q8`], each matrix is read and rounded on the CPU. So
/// that no float32 copy takes device memory, back `vb` with files or CPU
/// tensors.
pub fn from_config_value_with_format(
    config: serde_json::Value,
    vb: VarBuilder,
    format: WeightFormat,
) -> Result<ParakeetModel> {
    let target = config
        .get("target")
        .and_then(|v| v.as_str())
        .ok_or_else(|| candle::Error::Msg("missing target in config".to_string()))?;
    let has_tdt = config
        .get("model_defaults")
        .and_then(|v| v.get("tdt_durations"))
        .is_some();
    let architecture = match (target, has_tdt) {
        ("nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel", true) => {
            Architecture::Tdt
        }
        (
            "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel",
            true,
        ) => Architecture::TdtCtc,
        ("nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel", false) => {
            Architecture::Rnnt
        }
        ("nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE", _) => Architecture::Ctc,
        _ => {
            return Err(candle::Error::Msg(
                "unsupported parakeet config".to_string(),
            ));
        }
    };

    let EncoderConfig {
        preprocessor,
        encoder: encoder_args,
    } = parse(&config)?;
    let decoder = DecoderSpec::parse(architecture, &config)?;

    let tr = time_ratio(&preprocessor, &encoder_args);
    let subsampling_factor = encoder_args.subsampling_factor.get();
    let device = vb.device().clone();
    let encoder = Conformer::load(encoder_args, format, vb.pp("encoder"))?;
    let decoder = decoder.load(format, &vb, tr)?;

    Ok(ParakeetModel {
        architecture,
        preprocessor,
        subsampling_factor,
        encoder,
        decoder,
        device,
    })
}

fn parse<T: serde::de::DeserializeOwned>(config: &serde_json::Value) -> Result<T> {
    T::deserialize(config).map_err(candle::Error::wrap)
}

fn load_transducer(
    decoder: &PredictArgs,
    joint: &JointArgs,
    format: WeightFormat,
    vb: &VarBuilder,
) -> Result<Transducer> {
    Ok(Transducer {
        predictor: PredictNetwork::load(decoder, format, vb.pp("decoder"))?,
        joint: JointNetwork::load(joint, format, vb.pp("joint"))?,
    })
}

fn time_ratio(pre: &PreprocessArgs, enc: &ConformerArgs) -> f64 {
    enc.subsampling_factor.get() as f64 / pre.sample_rate() as f64 * pre.hop_length() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_ratio_is_seconds_per_encoder_frame() {
        let pre: PreprocessArgs = serde_json::from_value(serde_json::json!({
            "sample_rate": 16000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": 80,
            "n_fft": 512,
        }))
        .unwrap();
        let enc: ConformerArgs = serde_json::from_value(serde_json::json!({
            "feat_in": 80,
            "n_layers": 24,
            "d_model": 512,
            "n_heads": 8,
            "ff_expansion_factor": 4,
            "subsampling_factor": 4,
            "self_attention_model": "rel_pos",
            "subsampling": "dw_striding",
            "conv_kernel_size": 9,
            "subsampling_conv_channels": 256,
            "pos_emb_max_len": 5000,
        }))
        .unwrap();
        // Four 10 ms hops per encoder frame.
        assert!((time_ratio(&pre, &enc) - 0.04).abs() < 1e-12);
    }

    #[test]
    fn decoding_config_default_is_greedy() {
        let config = DecodingConfig::default();
        assert!(matches!(config.decoding, Decoding::Greedy(_)));
    }

    #[test]
    fn unknown_target_is_rejected() {
        let vb = VarBuilder::zeros(candle::DType::F32, &Device::Cpu);
        let err = from_config_value(serde_json::json!({ "target": "x" }), vb).unwrap_err();
        assert!(err.to_string().contains("unsupported parakeet config"));
    }

    const ARCHITECTURES: [Architecture; 4] = [
        Architecture::Tdt,
        Architecture::TdtCtc,
        Architecture::Rnnt,
        Architecture::Ctc,
    ];

    /// A consistent config with a two-entry vocabulary.
    fn config(architecture: Architecture) -> serde_json::Value {
        use serde_json::json;

        let vocabulary = json!(["a", "b"]);
        let transducer = |num_extra_outputs: usize| {
            json!({
                "decoder": {
                    "blank_as_pad": true,
                    "vocab_size": 2,
                    "prednet": { "pred_hidden": 4, "pred_rnn_layers": 1 },
                },
                "joint": {
                    "num_classes": 2,
                    "vocabulary": vocabulary,
                    "num_extra_outputs": num_extra_outputs,
                    "jointnet": {
                        "joint_hidden": 4,
                        "activation": "relu",
                        "encoder_hidden": 8,
                        "pred_hidden": 4,
                    },
                },
            })
        };
        let ctc_head = json!({ "feat_in": 8, "num_classes": 2, "vocabulary": vocabulary });
        let decoder = match architecture {
            Architecture::Tdt | Architecture::TdtCtc => {
                let mut config = transducer(3);
                config["model_defaults"] = json!({ "tdt_durations": [0, 1, 2] });
                config["decoding"] = json!({
                    "model_type": "tdt",
                    "durations": [0, 1, 2],
                    "greedy": { "max_symbols": 10 },
                });
                if architecture == Architecture::TdtCtc {
                    config["target"] = json!(
                        "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel"
                    );
                    config["aux_ctc"] = json!({ "decoder": ctc_head });
                } else {
                    config["target"] =
                        json!("nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel");
                }
                config
            }
            Architecture::Rnnt => {
                let mut config = transducer(0);
                config["target"] =
                    json!("nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel");
                config["decoding"] = json!({ "greedy": { "max_symbols": 10 } });
                config
            }
            Architecture::Ctc => json!({
                "target": "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE",
                "decoder": ctc_head,
            }),
        };
        let mut config = json!({
            "preprocessor": {
                "sample_rate": 16000,
                "normalize": "per_feature",
                "window_size": 0.025,
                "window_stride": 0.01,
                "window": "hann",
                "features": 80,
                "n_fft": 512,
                "dither": 0.0,
            },
            "encoder": {
                "feat_in": 80,
                "n_layers": 1,
                "d_model": 8,
                "n_heads": 2,
                "ff_expansion_factor": 4,
                "subsampling_factor": 8,
                "self_attention_model": "rel_pos",
                "subsampling": "dw_striding",
                "conv_kernel_size": 9,
                "subsampling_conv_channels": 8,
                "pos_emb_max_len": 5000,
            },
        });
        for (key, value) in decoder.as_object().unwrap() {
            config[key] = value.clone();
        }
        config
    }

    /// Loads `config` with no weights, so loading fails on the first tensor
    /// unless the config is rejected first.
    fn load_error(config: serde_json::Value) -> String {
        let vb = VarBuilder::from_tensors(
            std::collections::HashMap::new(),
            candle::DType::F32,
            &Device::Cpu,
        );
        from_config_value(config, vb).unwrap_err().to_string()
    }

    fn assert_rejected(config: serde_json::Value, message: &str) {
        let err = load_error(config);
        assert!(err.contains(message), "expected {message:?}, got {err:?}");
    }

    #[test]
    fn consistent_configs_reach_weight_loading() {
        for architecture in ARCHITECTURES {
            let err = load_error(config(architecture));
            assert!(
                err.contains("cannot find tensor"),
                "{architecture:?}: expected a missing weight, got {err:?}"
            );
        }
    }

    #[test]
    fn max_symbols_defaults_to_nemo_value() {
        let parse = |greedy: serde_json::Value| {
            serde_json::from_value::<GreedyConfig>(greedy).map(|g| g.max_symbols.get())
        };
        assert_eq!(parse(serde_json::json!({})).unwrap(), 10);
        assert_eq!(
            parse(serde_json::json!({ "max_symbols": null })).unwrap(),
            10
        );
        assert_eq!(parse(serde_json::json!({ "max_symbols": 3 })).unwrap(), 3);
        assert_eq!(GreedyConfig::default().max_symbols.get(), 10);

        for decoding in [serde_json::json!({}), serde_json::json!({ "greedy": null })] {
            let mut rnnt = config(Architecture::Rnnt);
            rnnt["decoding"] = decoding;
            let err = load_error(rnnt);
            assert!(err.contains("cannot find tensor"), "{err}");
        }
    }

    #[test]
    fn max_symbols_below_one_is_rejected() {
        for value in [0, -1] {
            for architecture in [Architecture::Tdt, Architecture::Rnnt] {
                let mut config = config(architecture);
                config["decoding"]["greedy"]["max_symbols"] = value.into();
                assert_rejected(
                    config,
                    &format!("decoding.greedy.max_symbols must be at least 1, got {value}"),
                );
            }
        }
    }

    #[test]
    fn pos_emb_max_len_below_one_is_rejected() {
        for value in [0, -1] {
            for architecture in ARCHITECTURES {
                let mut config = config(architecture);
                config["encoder"]["pos_emb_max_len"] = value.into();
                assert_rejected(
                    config,
                    &format!("encoder.pos_emb_max_len must be at least 1, got {value}"),
                );
            }
        }
    }

    #[test]
    fn empty_durations_are_rejected() {
        let mut config = config(Architecture::Tdt);
        config["decoding"]["durations"] = serde_json::json!([]);
        assert_rejected(config, "decoding.durations must not be empty");
    }

    #[test]
    fn durations_without_a_non_zero_value_are_rejected() {
        let mut config = config(Architecture::Tdt);
        config["decoding"]["durations"] = serde_json::json!([0, 0, 0]);
        assert_rejected(
            config,
            "decoding.durations must contain a non-zero duration",
        );
    }

    #[test]
    fn duration_count_must_match_joint_extra_outputs() {
        let mut config = config(Architecture::TdtCtc);
        config["decoding"]["durations"] = serde_json::json!([0, 1]);
        assert_rejected(
            config,
            "joint.num_extra_outputs is 3 but decoding.durations has 2 entries",
        );
    }

    #[test]
    fn rnnt_joint_must_have_no_extra_outputs() {
        let mut config = config(Architecture::Rnnt);
        config["joint"]["num_extra_outputs"] = 1.into();
        assert_rejected(
            config,
            "joint.num_extra_outputs must be 0 for an RNNT model, got 1",
        );
    }

    #[test]
    fn transducer_class_counts_must_match_vocabulary() {
        for architecture in [Architecture::Tdt, Architecture::Rnnt] {
            let mut config = config(architecture);
            config["joint"]["num_classes"] = 3.into();
            assert_rejected(
                config,
                "joint.num_classes is 3 but joint.vocabulary has 2 entries",
            );

            let mut config = self::config(architecture);
            config["decoder"]["vocab_size"] = 3.into();
            assert_rejected(
                config,
                "decoder.vocab_size is 3 but joint.vocabulary has 2 entries",
            );
        }
    }

    #[test]
    fn ctc_class_count_must_match_vocabulary() {
        // Before validation, num_classes 3 made id 2 the blank, so the real
        // blank (id 3) decoded as empty text.
        let mut ctc = config(Architecture::Ctc);
        ctc["decoder"]["num_classes"] = 3.into();
        assert_rejected(
            ctc,
            "decoder.num_classes is 3 but decoder.vocabulary has 2 entries",
        );

        let mut hybrid = config(Architecture::TdtCtc);
        hybrid["aux_ctc"]["decoder"]["num_classes"] = 3.into();
        assert_rejected(
            hybrid,
            "aux_ctc.decoder.num_classes is 3 but aux_ctc.decoder.vocabulary has 2 entries",
        );
    }

    #[test]
    fn parse_config_quotes_python_non_finite_numbers() {
        let config = parse_config(
            r#"{"a": -Infinity, "b": [NaN,Infinity], "NaN": "x \" -Infinity NaN", "c": -1.5}"#,
        )
        .unwrap();
        assert_eq!(
            config,
            serde_json::json!({
                "a": "-Infinity",
                "b": ["NaN", "Infinity"],
                "NaN": "x \" -Infinity NaN",
                "c": -1.5,
            })
        );
    }

    #[test]
    fn non_finite_value_in_a_read_field_is_rejected() {
        let mut text = config(Architecture::Rnnt).to_string();
        text = text.replace(r#""max_symbols":10"#, r#""max_symbols":Infinity"#);
        assert!(text.contains("Infinity"));
        let err = load_error(parse_config(&text).unwrap());
        assert!(err.contains("invalid type: string \"Infinity\""), "{err}");
    }

    #[test]
    fn ctc_num_classes_below_one_means_vocabulary_size() {
        for value in [0, -1] {
            let mut ctc = config(Architecture::Ctc);
            ctc["decoder"]["num_classes"] = value.into();
            assert!(load_error(ctc).contains("cannot find tensor"));
        }
    }
}
