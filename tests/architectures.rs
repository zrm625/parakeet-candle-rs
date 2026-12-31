//! End-to-end coverage for every architecture the README lists.
//!
//! The default tests load a tiny synthetic model of each architecture from
//! tensors named and shaped as in the `mlx-community` checkpoints, then
//! decode with it. A loader that asks for a tensor the checkpoints do not
//! have, or skips one they do, fails here without downloading anything.
//!
//! The `#[ignore]`d smoke tests transcribe the fixture clip with the real
//! RNNT, CTC and TDT-CTC models at pinned revisions and compare the
//! transcript with `tests/fixtures/reference/architectures.json` (from
//! parakeet-mlx; see `tests/fixtures/README.md`). The TDT model has its own
//! tests in `reference_parity.rs`. Run the smoke tests with:
//!
//! ```sh
//! cargo test --release --test architectures -- --ignored --nocapture
//! ```

mod common;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use candle::{DType, Device, Result, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::{Init, VarBuilder};
use parakeet_candle_rs::parakeet::{
    AlignedResult, Architecture, Beam, Chunking, Decoding, DecodingConfig, ParakeetModel,
    StreamingAttention, StreamingConfig, UndecodablePackets, from_config_value, get_logmel,
    parse_config,
};
use serde::Deserialize;
use serde_json::json;

use common::{fixture_dir, load_pinned_model, word_edits};

// ---------------------------------------------------------------------------
// Synthetic models: no weights needed.
// ---------------------------------------------------------------------------

/// `window_stride` 0.01 s at 16 kHz.
const HOP: usize = 160;
const SUBSAMPLING: usize = 8;
const D_MODEL: usize = 8;
const VOCABULARY: [&str; 2] = ["a", "b"];
/// Vocabulary plus blank.
const CLASSES: usize = VOCABULARY.len() + 1;

/// Serves the decoder tensors a test names and zeros for the encoder.
///
/// The encoder's weights are all zero, so every frame of its output equals
/// the bias of the last layer's `norm_out`, which the test sets. Any other
/// tensor must be in `tensors` with the requested shape, so a loader that
/// uses a name or layout the checkpoints lack fails to load. `used` records
/// which of `tensors` were loaded.
struct Checkpoint {
    tensors: HashMap<String, Tensor>,
    used: Arc<Mutex<HashSet<String>>>,
}

impl SimpleBackend for Checkpoint {
    fn get(&self, s: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        match self.tensors.get(name) {
            Some(tensor) if tensor.shape() == &s => {
                self.used.lock().unwrap().insert(name.to_string());
                tensor.to_dtype(dtype)?.to_device(dev)
            }
            Some(tensor) => Err(candle::Error::Msg(format!(
                "{name} has shape {:?}, not {s:?}",
                tensor.shape()
            ))),
            None if name.starts_with("encoder.") => Tensor::zeros(s, dtype, dev),
            None => Err(candle::Error::CannotFindTensor {
                path: name.to_string(),
            }),
        }
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| candle::Error::CannotFindTensor {
                path: name.to_string(),
            })?
            .to_dtype(dtype)?
            .to_device(dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}

fn tensor(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(data, shape, &Device::Cpu).unwrap()
}

/// The encoder outputs `[1, 0, 0, ...]` on every frame.
fn encoder_output() -> (String, Tensor) {
    let mut bias = [0.0; D_MODEL];
    bias[0] = 1.0;
    (
        "encoder.layers.0.norm_out.bias".to_string(),
        tensor(&bias, &[D_MODEL]),
    )
}

/// A CTC head under `prefix` whose logit for "b" is 5 times the first
/// feature, so it labels every frame "b". `mlx_layout` stores the 1-wide
/// convolution as MLX does, `(out, 1, in)`, instead of NeMo's
/// `(out, in, 1)`.
fn ctc_head(prefix: &str, mlx_layout: bool) -> Vec<(String, Tensor)> {
    let mut weight = [0.0; CLASSES * D_MODEL];
    weight[D_MODEL] = 5.0;
    let shape = if mlx_layout {
        [CLASSES, 1, D_MODEL]
    } else {
        [CLASSES, D_MODEL, 1]
    };
    vec![
        (
            format!("{prefix}.decoder_layers.0.weight"),
            tensor(&weight, &shape),
        ),
        (
            format!("{prefix}.decoder_layers.0.bias"),
            tensor(&[0.0; CLASSES], &[CLASSES]),
        ),
    ]
}

/// Prediction and joint networks that emit "a" from the start state and
/// blank once "a" has been emitted, whatever the encoder output.
///
/// The embedding of "a" drives the LSTM's first cell, through the `g`
/// gate, to about 1. The joint's logit for "a" is `1 - 4 h`, where `h` is
/// the first hidden unit: 1 from the start state and about -2 after "a".
/// Blank's logit is 0. A predictor that ignored its input would emit "a"
/// `max_symbols` times on every frame. `extra_logits` are the duration
/// logits of a TDT joint.
fn transducer(extra_logits: &[f32]) -> Vec<(String, Tensor)> {
    // LSTM gates are ordered i, f, g, o, two units each. Input and output
    // gates open, forget gate closed.
    let mut wx = [0.0; 8 * 2];
    wx[4 * 2] = 10.0; // g[0] += 10 * x[0]
    let lstm_bias = [10.0, 10.0, -10.0, -10.0, 0.0, 0.0, 10.0, 10.0];
    let outputs = CLASSES + extra_logits.len();
    // Rows "a", "b", blank, then the extra outputs; columns are the two
    // joint hidden units.
    let mut joint_weight = vec![0.0; outputs * 2];
    joint_weight[0] = -4.0;
    let mut joint_bias = vec![1.0, -10.0, 0.0];
    joint_bias.extend_from_slice(extra_logits);
    [
        (
            "decoder.prediction.embed.weight",
            // "a", "b", blank.
            tensor(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[CLASSES, 2]),
        ),
        ("decoder.prediction.dec_rnn.lstm.0.Wx", tensor(&wx, &[8, 2])),
        (
            "decoder.prediction.dec_rnn.lstm.0.Wh",
            tensor(&[0.0; 16], &[8, 2]),
        ),
        (
            "decoder.prediction.dec_rnn.lstm.0.bias",
            tensor(&lstm_bias, &[8]),
        ),
        ("joint.pred.weight", tensor(&[1.0, 0.0, 0.0, 1.0], &[2, 2])),
        ("joint.pred.bias", tensor(&[0.0; 2], &[2])),
        (
            "joint.enc.weight",
            tensor(&[0.0; 2 * D_MODEL], &[2, D_MODEL]),
        ),
        ("joint.enc.bias", tensor(&[0.0; 2], &[2])),
        (
            "joint.joint_net.2.weight",
            tensor(&joint_weight, &[outputs, 2]),
        ),
        ("joint.joint_net.2.bias", tensor(&joint_bias, &[outputs])),
    ]
    .into_iter()
    .map(|(name, tensor)| (name.to_string(), tensor))
    .collect()
}

fn transducer_config(num_extra_outputs: usize) -> serde_json::Value {
    json!({
        "decoder": {
            "blank_as_pad": true,
            "vocab_size": VOCABULARY.len(),
            "prednet": { "pred_hidden": 2, "pred_rnn_layers": 1 },
        },
        "joint": {
            "num_classes": VOCABULARY.len(),
            "vocabulary": VOCABULARY,
            "num_extra_outputs": num_extra_outputs,
            "jointnet": {
                "joint_hidden": 2,
                "activation": "relu",
                "encoder_hidden": D_MODEL,
                "pred_hidden": 2,
            },
        },
    })
}

/// TDT durations; the duration logits pick 2.
const DURATIONS: [usize; 2] = [1, 2];
const DURATION_LOGITS: [f32; 2] = [0.0, 1.0];

fn tdt_config() -> serde_json::Value {
    let mut config = transducer_config(DURATIONS.len());
    config["model_defaults"] = json!({ "tdt_durations": DURATIONS });
    config["decoding"] = json!({ "model_type": "tdt", "durations": DURATIONS });
    config
}

const HYBRID_TARGET: &str =
    "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel";

/// The config and checkpoint of the synthetic model of `architecture`.
fn synthetic(
    architecture: Architecture,
    mlx_layout: bool,
) -> (serde_json::Value, Vec<(String, Tensor)>) {
    let (mut config, mut tensors) = match architecture {
        Architecture::Ctc => (
            json!({
                "target": "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE",
                "decoder": { "feat_in": D_MODEL, "num_classes": -1, "vocabulary": VOCABULARY },
            }),
            ctc_head("decoder", mlx_layout),
        ),
        Architecture::Rnnt => {
            let mut config = transducer_config(0);
            config["target"] =
                json!("nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel");
            config["decoding"] = json!({ "greedy": { "max_symbols": 10 } });
            (config, transducer(&[]))
        }
        Architecture::Tdt => {
            let mut config = tdt_config();
            config["target"] =
                json!("nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel");
            (config, transducer(&DURATION_LOGITS))
        }
        Architecture::TdtCtc => {
            let mut config = tdt_config();
            config["target"] = json!(HYBRID_TARGET);
            config["aux_ctc"] = json!({
                "decoder": { "feat_in": D_MODEL, "num_classes": 2, "vocabulary": VOCABULARY },
            });
            let mut tensors = transducer(&DURATION_LOGITS);
            tensors.extend(ctc_head("ctc_decoder", mlx_layout));
            (config, tensors)
        }
        _ => unreachable!("no synthetic model for {architecture:?}"),
    };
    config["preprocessor"] = json!({
        "sample_rate": 16_000,
        "normalize": "per_feature",
        "window_size": 0.025,
        "window_stride": 0.01,
        "window": "hann",
        "features": 8,
        "n_fft": 512,
    });
    config["encoder"] = json!({
        "feat_in": 8,
        "n_layers": 1,
        "d_model": D_MODEL,
        "n_heads": 2,
        "ff_expansion_factor": 2,
        "subsampling_factor": SUBSAMPLING,
        "self_attention_model": "rel_pos",
        "subsampling": "dw_striding",
        "conv_kernel_size": 3,
        "subsampling_conv_channels": 4,
        "pos_emb_max_len": 5000,
    });
    tensors.push(encoder_output());
    (config, tensors)
}

/// Loads `config` from `tensors`. Also returns the names of the tensors
/// that loading did not use.
fn load(
    config: serde_json::Value,
    tensors: Vec<(String, Tensor)>,
) -> Result<(ParakeetModel, Vec<String>)> {
    let names: HashSet<String> = tensors.iter().map(|(name, _)| name.clone()).collect();
    let used = Arc::new(Mutex::new(HashSet::new()));
    let checkpoint = Checkpoint {
        tensors: tensors.into_iter().collect(),
        used: used.clone(),
    };
    let vb = VarBuilder::from_backend(Box::new(checkpoint), DType::F32, Device::Cpu);
    let model = from_config_value(config, vb)?;
    let used = used.lock().unwrap();
    let mut unused: Vec<String> = names.difference(&used).cloned().collect();
    unused.sort();
    Ok((model, unused))
}

/// Loads the synthetic model of `architecture` and checks that loading
/// used every tensor in its checkpoint.
fn synthetic_model(architecture: Architecture, mlx_layout: bool) -> ParakeetModel {
    let (config, tensors) = synthetic(architecture, mlx_layout);
    let (model, unused) =
        load(config, tensors).unwrap_or_else(|e| panic!("load synthetic {architecture:?}: {e}"));
    assert_eq!(model.architecture(), architecture);
    assert!(
        unused.is_empty(),
        "{architecture:?}: loading skipped {unused:?}"
    );
    model
}

/// Decodes one second of a tone into each token's text, start and duration
/// in encoder frames.
fn decode(model: &ParakeetModel) -> Vec<(String, usize, usize)> {
    let result = model
        .generate(&tone_mel(model), &DecodingConfig::default())
        .unwrap()
        .swap_remove(0);
    let frame_secs = (SUBSAMPLING * HOP) as f64 / 16_000.0;
    let frames = |secs: f64| {
        let frames = secs / frame_secs;
        assert!((frames - frames.round()).abs() < 1e-6, "{secs} s");
        frames.round() as usize
    };
    result
        .iter_tokens()
        .map(|t| {
            (
                t.text().to_string(),
                frames(t.start()),
                frames(t.duration()),
            )
        })
        .collect()
}

fn token(text: &str, start: usize, duration: usize) -> (String, usize, usize) {
    (text.to_string(), start, duration)
}

#[test]
fn synthetic_ctc_loads_and_decodes() {
    // Every frame is "b", which collapses into one token over the 13
    // encoder frames of one second.
    for mlx_layout in [true, false] {
        let model = synthetic_model(Architecture::Ctc, mlx_layout);
        assert_eq!(
            decode(&model),
            [token("b", 0, 13)],
            "mlx_layout {mlx_layout}"
        );
    }
}

#[test]
fn synthetic_rnnt_loads_and_decodes() {
    let model = synthetic_model(Architecture::Rnnt, true);
    assert_eq!(decode(&model), [token("a", 0, 1)]);
}

#[test]
fn synthetic_tdt_loads_and_decodes() {
    let model = synthetic_model(Architecture::Tdt, true);
    assert_eq!(decode(&model), [token("a", 0, 2)]);
}

#[test]
fn invalid_attention_dimensions_fail_before_loading_weights() {
    for (width, heads, expected) in [
        (D_MODEL, 0, "encoder.n_heads"),
        (0, 2, "encoder.d_model"),
        (D_MODEL, 3, "divisible"),
    ] {
        let (mut config, _) = synthetic(Architecture::Tdt, true);
        config["encoder"]["d_model"] = json!(width);
        config["encoder"]["n_heads"] = json!(heads);
        // An empty checkpoint fails on the first lookup if validation runs too late.
        let vb = VarBuilder::from_tensors(HashMap::new(), DType::F32, &Device::Cpu);
        let err = from_config_value(config, vb).unwrap_err().to_string();
        assert!(
            err.contains(expected),
            "{width} channels, {heads} heads: {err}"
        );
    }
}

#[test]
fn invalid_optional_encoder_bias_fails_to_load() {
    for field in [
        "feed_forward1.linear1.bias",
        "feed_forward2.linear2.bias",
        "conv.pointwise_conv1.bias",
        "conv.depthwise_conv.bias",
        "conv.pointwise_conv2.bias",
    ] {
        let (config, mut tensors) = synthetic(Architecture::Tdt, true);
        let name = format!("encoder.layers.0.{field}");
        tensors.push((name.clone(), tensor(&[1.0], &[1])));
        let err = load(config, tensors).map(drop).unwrap_err().to_string();
        assert!(err.contains(&name), "{name}: {err}");
    }
}

#[test]
fn synthetic_tdt_ctc_loads_and_decodes() {
    // The CTC head is loaded but not used: hybrid models decode with TDT.
    for mlx_layout in [true, false] {
        let model = synthetic_model(Architecture::TdtCtc, mlx_layout);
        assert_eq!(
            decode(&model),
            [token("a", 0, 2)],
            "mlx_layout {mlx_layout}"
        );
    }
}

/// One second of a tone as a log-mel batch for `model`.
fn tone_mel(model: &ParakeetModel) -> Tensor {
    let audio: Vec<f32> = (0..100 * HOP)
        .map(|i| (i as f32 * 0.05).sin() * 0.5)
        .collect();
    get_logmel(&audio, model.preprocessor_config(), &Device::Cpu).unwrap()
}

#[test]
fn expected_words_need_an_rnnt_model() {
    let rnnt = synthetic_model(Architecture::Rnnt, true);
    let config = DecodingConfig {
        expected_words: Some(rnnt.expected_words(&["word"]).unwrap()),
        ..DecodingConfig::default()
    };
    rnnt.generate(&tone_mel(&rnnt), &config).unwrap();
    for architecture in [Architecture::Tdt, Architecture::TdtCtc, Architecture::Ctc] {
        let model = synthetic_model(architecture, true);
        let errors = [
            model.expected_words(&["word"]).map(drop),
            model.generate(&tone_mel(&model), &config).map(drop),
        ];
        for error in errors.map(|result| result.unwrap_err().to_string()) {
            assert!(error.contains("need an RNNT model"), "{error}");
        }
    }
}

#[test]
fn beam_search_on_rnnt_or_ctc_is_an_error() {
    // Beam search used to fall back to greedy decoding without a word.
    let beam = DecodingConfig {
        decoding: Decoding::Beam(Beam::new(2).unwrap()),
        ..DecodingConfig::default()
    };
    let streaming = StreamingConfig {
        left_context: 4,
        right_context: 1,
        depth: 1,
        attention: StreamingAttention::default(),
    };
    for architecture in [Architecture::Rnnt, Architecture::Ctc] {
        assert!(!architecture.supports_beam());
        let model = synthetic_model(architecture, true);
        // The file doesn't exist: the decoding is checked before it is read.
        let missing = std::path::Path::new("missing.wav");
        let chunking = Chunking::new(3.0, 1.0).unwrap();
        let errors = [
            model.generate(&tone_mel(&model), &beam).map(drop),
            model
                .transcribe(missing, &beam, None, UndecodablePackets::Fail)
                .map(drop),
            model
                .transcribe(missing, &beam, Some(chunking), UndecodablePackets::Fail)
                .map(drop),
            model
                .transcribe_file_streaming(
                    missing,
                    &beam,
                    chunking,
                    UndecodablePackets::Fail,
                    |_| Ok(()),
                )
                .map(drop),
            model.stream(streaming, beam.clone()).map(drop),
        ];
        for (call, result) in errors.into_iter().enumerate() {
            let err = result.unwrap_err().to_string();
            assert!(
                err.contains(&format!(
                    "beam search needs a TDT or TDT-CTC model, but the model is {architecture:?}"
                )),
                "{architecture:?} call {call}: {err}"
            );
        }
    }
    for architecture in [Architecture::Tdt, Architecture::TdtCtc] {
        assert!(architecture.supports_beam());
        let model = synthetic_model(architecture, true);
        model.generate(&tone_mel(&model), &beam).unwrap();
        model.stream(streaming, beam.clone()).unwrap();
    }
}

/// Returns the messages this crate logs on this thread while running `f`.
fn captured_logs(f: impl FnOnce()) -> Vec<String> {
    use std::cell::RefCell;

    thread_local! {
        static RECORDS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }
    struct Capture;
    impl log::Log for Capture {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.target().starts_with("parakeet_candle_rs")
        }
        fn log(&self, record: &log::Record) {
            if self.enabled(record.metadata()) {
                RECORDS.with_borrow_mut(|r| r.push(record.args().to_string()));
            }
        }
        fn flush(&self) {}
    }
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        log::set_logger(&Capture).unwrap();
        log::set_max_level(log::LevelFilter::Debug);
    });
    RECORDS.with_borrow_mut(Vec::clear);
    f();
    RECORDS.with_borrow_mut(std::mem::take)
}

#[test]
fn transcribe_logs_features_from_its_only_encoder_pass() {
    // `--debug` used to run the front end and encoder once for its own
    // output and then again to transcribe. The transcription now logs what
    // it computes, so `--debug` needs no second pass.
    let model = synthetic_model(Architecture::Rnnt, true);
    let clip = fixture_dir().join("librivox_7s.flac");
    let logs = captured_logs(|| {
        model
            .transcribe(
                &clip,
                &DecodingConfig::default(),
                None,
                UndecodablePackets::Fail,
            )
            .unwrap();
    });
    let count = |prefix: &str| logs.iter().filter(|m| m.starts_with(prefix)).count();
    assert_eq!(count("audio "), 1, "{logs:?}");
    assert_eq!(count("mel dims=[1, "), 1, "{logs:?}");
    assert_eq!(count("encoder features dims=[1, "), 1, "{logs:?}");
}

#[test]
fn hybrid_without_ctc_head_fails_to_load() {
    // The checkpoint must hold the auxiliary CTC head that the config
    // declares, under NeMo's name for it.
    let (config, mut tensors) = synthetic(Architecture::TdtCtc, true);
    tensors.retain(|(name, _)| !name.starts_with("ctc_decoder."));
    let err = load(config, tensors).unwrap_err().to_string();
    assert!(err.contains("ctc_decoder.decoder_layers.0.weight"), "{err}");
}

/// The CTC model's config has `"unk_weight": -Infinity`, which standard
/// JSON rejects.
#[test]
fn config_with_python_non_finite_numbers_loads() {
    let (config, tensors) = synthetic(Architecture::Ctc, true);
    let mut config = config.to_string();
    config.pop(); // the closing brace
    config.push_str(
        r#", "decoding": { "beam": { "unk_weight": -Infinity, "x": [NaN, Infinity] } } }"#,
    );
    assert!(serde_json::from_str::<serde_json::Value>(&config).is_err());
    let config = parse_config(&config).unwrap();
    assert_eq!(config["decoding"]["beam"]["unk_weight"], "-Infinity");
    let (model, _) = load(config, tensors).unwrap();
    assert_eq!(model.architecture(), Architecture::Ctc);
}

// ---------------------------------------------------------------------------
// Smoke tests: `#[ignore]`d, need the weights from the Hugging Face Hub.
// ---------------------------------------------------------------------------

/// parakeet-mlx and this crate compute the same log-mel and encoder output
/// to within 1e-5 (see `reference_parity.rs`), so greedy decoding gives the
/// same transcript on this clip. One word edit of headroom absorbs a
/// near-tie that another BLAS backend could flip; a wrong decoder or
/// weight gives many more.
const MAX_WORD_EDITS: usize = 1;

#[derive(Debug, Deserialize)]
struct References {
    audio: String,
    models: Vec<ModelReference>,
}

#[derive(Debug, Deserialize)]
struct ModelReference {
    model_id: String,
    model_revision: String,
    greedy: Transcript,
}

#[derive(Debug, Deserialize)]
struct Transcript {
    text: String,
}

fn smoke_test(model_id: &str, architecture: Architecture) {
    let path = fixture_dir().join("architectures.json");
    let file = std::fs::File::open(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let references: References = serde_json::from_reader(file).unwrap();
    let reference = references
        .models
        .iter()
        .find(|m| m.model_id == model_id)
        .unwrap_or_else(|| panic!("no reference for {model_id}"));

    let model = load_pinned_model(model_id, &reference.model_revision);
    assert_eq!(model.architecture(), architecture);
    let result: AlignedResult = model
        .transcribe(
            &fixture_dir().join(&references.audio),
            &DecodingConfig::default(),
            None,
            UndecodablePackets::Fail,
        )
        .unwrap();
    let expected = &reference.greedy.text;
    let edits = word_edits(expected, result.text());
    eprintln!("{model_id}: {:?} ({edits} word edits)", result.text());
    assert!(
        edits <= MAX_WORD_EDITS,
        "{model_id}: {:?}, expected {expected:?}",
        result.text()
    );
}

#[test]
#[ignore = "needs model weights from the Hugging Face Hub"]
fn rnnt_transcribes_clip() {
    smoke_test("mlx-community/parakeet-rnnt-0.6b", Architecture::Rnnt);
}

#[test]
#[ignore = "needs model weights from the Hugging Face Hub"]
fn ctc_transcribes_clip() {
    smoke_test("mlx-community/parakeet-ctc-0.6b", Architecture::Ctc);
}

#[test]
#[ignore = "needs model weights from the Hugging Face Hub"]
fn tdt_ctc_transcribes_clip() {
    smoke_test("mlx-community/parakeet-tdt_ctc-110m", Architecture::TdtCtc);
}
