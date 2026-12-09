use std::path::Path;

use candle::{Device, Result, Tensor};
use candle_nn::VarBuilder;

use crate::parakeet::alignment::{
    AlignedResult, SentenceConfig, sentences_to_result, tokens_to_sentences,
};
use crate::parakeet::audio::{AudioReader, PreprocessArgs, get_logmel, load_audio};
use crate::parakeet::chunking::{self, ChunkProgress, Chunking};
use crate::parakeet::conformer::{Conformer, ConformerArgs};
use crate::parakeet::ctc::{AuxCTCArgs, ConvASRDecoder, ConvASRDecoderArgs, CtcDecoder};
use crate::parakeet::decoder::{Decoder, DecoderState, Transducer, decode_frames};
use crate::parakeet::rnnt::{JointArgs, JointNetwork, PredictArgs, PredictNetwork, RnntDecoder};
use crate::parakeet::streaming::{StreamingConfig, StreamingParakeet};
use crate::parakeet::tdt::TdtDecoder;

#[derive(Debug, Clone)]
pub struct Greedy;

#[derive(Debug, Clone)]
pub struct Beam {
    pub beam_size: usize,
    pub length_penalty: f64,
    pub patience: f64,
    pub duration_reward: f64,
}

impl Default for Beam {
    fn default() -> Self {
        Self {
            beam_size: 5,
            length_penalty: 1.0,
            patience: 1.0,
            duration_reward: 0.7,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Decoding {
    Greedy(Greedy),
    /// Beam search. Only TDT models use it; RNNT and CTC decode greedily.
    Beam(Beam),
}

#[derive(Debug, Clone)]
pub struct DecodingConfig {
    pub decoding: Decoding,
    pub sentence: SentenceConfig,
    pub debug_decode: bool,
}

impl Default for DecodingConfig {
    fn default() -> Self {
        Self {
            decoding: Decoding::Greedy(Greedy),
            sentence: SentenceConfig::default(),
            debug_decode: false,
        }
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
struct GreedyConfig {
    #[serde(default)]
    max_symbols: Option<i64>,
}

fn max_symbols(greedy: Option<GreedyConfig>) -> Option<usize> {
    greedy
        .and_then(|g| g.max_symbols)
        .and_then(|v| if v > 0 { Some(v as usize) } else { None })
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
    durations: Vec<usize>,
    #[serde(default)]
    greedy: Option<GreedyConfig>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct TdtConfig {
    decoder: PredictArgs,
    joint: JointArgs,
    decoding: TdtDecodingArgs,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RnntDecodingArgs {
    #[serde(default)]
    greedy: Option<GreedyConfig>,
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

    /// Runs the Conformer encoder on a log-mel batch from [`get_logmel`].
    ///
    /// Returns the encoder features, shaped `(batch, frames, d_model)`, and
    /// the valid frame count of each batch item as `i64`.
    pub fn encode(&self, mel: &Tensor) -> Result<(Tensor, Tensor)> {
        self.encoder.forward(mel)
    }

    /// Transcribes a log-mel batch of shape `(B, T, F)` or `(T, F)`, one
    /// result per batch row.
    pub fn generate(&self, mel: &Tensor, config: &DecodingConfig) -> Result<Vec<AlignedResult>> {
        let mel = if mel.dims().len() == 2 {
            mel.unsqueeze(0)?
        } else {
            mel.clone()
        };
        let (features, lengths) = self.encoder.forward(&mel)?;
        lengths
            .to_vec1::<i64>()?
            .into_iter()
            .enumerate()
            .map(|(row, length)| {
                let features = features.narrow(0, row, 1)?.narrow(1, 0, length as usize)?;
                let (tokens, _) = decode_frames(
                    self.decoder.as_ref(),
                    &features,
                    &DecoderState::default(),
                    config,
                )?;
                Ok(sentences_to_result(&tokens_to_sentences(
                    &tokens,
                    &config.sentence,
                )))
            })
            .collect()
    }

    fn generate_samples(&self, samples: &[f32], config: &DecodingConfig) -> Result<AlignedResult> {
        let mel = get_logmel(samples, &self.preprocessor, &self.device)?;
        Ok(self.generate(&mel, config)?.swap_remove(0))
    }

    /// Transcribes an audio file, loading it fully into memory.
    ///
    /// With `chunking`, audio longer than one window is decoded in
    /// overlapping windows whose tokens are merged. The windows are checked
    /// against the model's sample rate and hop before the file is read.
    pub fn transcribe(
        &self,
        path: &Path,
        config: &DecodingConfig,
        chunking: Option<Chunking>,
    ) -> Result<AlignedResult> {
        let Some(chunking) = chunking else {
            let audio = load_audio(path, self.sample_rate())?;
            return self.generate_samples(&audio, config);
        };
        let window = chunking.window(self.sample_rate(), self.preprocessor.hop_length())?;
        let audio = load_audio(path, self.sample_rate())?;
        chunking::transcribe_slice(&audio, window, &config.sentence, |samples| {
            self.generate_samples(samples, config)
        })
    }

    /// Transcribes an audio file in overlapping windows, reading it
    /// incrementally so that at most one window is held in memory.
    ///
    /// `on_progress` receives tokens as they become final, which lets a
    /// caller print a transcript progressively: joining every
    /// [`ChunkProgress::new_tokens`] gives exactly the tokens of the returned
    /// result. A token is final once it starts before the next window, and a
    /// later window never drops or replaces it. Where a merge would have
    /// revised a final token, the result can differ from
    /// [`transcribe`](Self::transcribe) with the same chunking. An
    /// error from `on_progress` stops transcription and is returned.
    pub fn transcribe_file_streaming(
        &self,
        path: &Path,
        config: &DecodingConfig,
        chunking: Chunking,
        on_progress: impl FnMut(ChunkProgress<'_>) -> Result<()>,
    ) -> Result<AlignedResult> {
        let sample_rate = self.sample_rate();
        let hop_length = self.preprocessor.hop_length();
        let window = chunking.window(sample_rate, hop_length)?;
        let mut reader = AudioReader::open(path, sample_rate)?;
        chunking::transcribe_source(
            &mut reader,
            window,
            &config.sentence,
            |samples| self.generate_samples(samples, config),
            on_progress,
        )
    }

    /// Starts an incremental transcription session with a rotating encoder
    /// cache. The model is borrowed for the session and is not modified.
    pub fn stream(
        &self,
        config: StreamingConfig,
        decoding: DecodingConfig,
    ) -> Result<StreamingParakeet<'_>> {
        StreamingParakeet::new(self, config, decoding)
    }
}

/// Loads a model from a NeMo `config.json` value and its weights.
pub fn from_config_value(config: serde_json::Value, vb: VarBuilder) -> Result<ParakeetModel> {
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
    let tr = time_ratio(&preprocessor, &encoder_args);
    let subsampling_factor = encoder_args.subsampling_factor.get();
    let device = vb.device().clone();
    let encoder = Conformer::load(encoder_args, vb.pp("encoder"))?;

    let decoder: Box<dyn Decoder> = match architecture {
        Architecture::Tdt | Architecture::TdtCtc => {
            let tdt: TdtConfig = parse(&config)?;
            if tdt.decoding.model_type != "tdt" {
                return Err(candle::Error::Msg("model type must be tdt".to_string()));
            }
            let decoder = Box::new(TdtDecoder {
                transducer: load_transducer(&tdt.decoder, &tdt.joint, &vb)?,
                vocabulary: tdt.joint.vocabulary,
                durations: tdt.decoding.durations,
                max_symbols: max_symbols(tdt.decoding.greedy),
                time_ratio: tr,
            });
            if architecture == Architecture::TdtCtc {
                // Decoding uses only the TDT head. Loading the auxiliary CTC
                // head still checks that the checkpoint is complete.
                let aux: AuxCtcConfig = parse(&config)?;
                ConvASRDecoder::load(&aux.aux_ctc.decoder, vb.pp("aux_ctc").pp("decoder"))?;
            }
            decoder
        }
        Architecture::Rnnt => {
            let rnnt: RnntConfig = parse(&config)?;
            Box::new(RnntDecoder {
                transducer: load_transducer(&rnnt.decoder, &rnnt.joint, &vb)?,
                vocabulary: rnnt.joint.vocabulary,
                max_symbols: max_symbols(rnnt.decoding.greedy),
                time_ratio: tr,
            })
        }
        Architecture::Ctc => {
            let ctc: CtcConfig = parse(&config)?;
            Box::new(CtcDecoder {
                head: ConvASRDecoder::load(&ctc.decoder, vb.pp("decoder"))?,
                vocabulary: ctc.decoder.vocabulary,
                time_ratio: tr,
            })
        }
    };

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
    vb: &VarBuilder,
) -> Result<Transducer> {
    Ok(Transducer {
        predictor: PredictNetwork::load(decoder, vb.pp("decoder"))?,
        joint: JointNetwork::load(joint, vb.pp("joint"))?,
    })
}

fn time_ratio(pre: &PreprocessArgs, enc: &ConformerArgs) -> f64 {
    enc.subsampling_factor.get() as f64 / pre.sample_rate() as f64 * pre.hop_length() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beam_default_valid() {
        let beam = Beam::default();
        assert!(beam.beam_size >= 1);
        assert!(beam.patience > 0.0);
    }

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
        assert!(!config.debug_decode);
    }

    #[test]
    fn unknown_target_is_rejected() {
        let vb = VarBuilder::zeros(candle::DType::F32, &Device::Cpu);
        let err = from_config_value(serde_json::json!({ "target": "x" }), vb).unwrap_err();
        assert!(err.to_string().contains("unsupported parakeet config"));
    }
}
