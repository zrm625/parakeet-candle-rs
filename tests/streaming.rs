//! Cached streaming against offline decoding, with tiny models whose
//! weights are all zero. Zero weights make every frame's logits equal, so
//! each decoder makes the same choice on every frame whatever the audio:
//!
//! - CTC labels every frame token 0, which collapses into a single token.
//! - TDT emits token 0 with the first duration on every step.
//!
//! So the streamed tokens must equal the offline ones exactly, which checks
//! the decoder state carried across decode calls and the audio decoded at
//! the end of the stream.

use candle::{DType, Device};
use candle_nn::VarBuilder;
use parakeet_candle_rs::parakeet::{
    AlignedResult, DecodingConfig, ParakeetModel, StreamingAttention, StreamingConfig,
    StreamingOutput, from_config_value, get_logmel,
};
use serde_json::json;

/// `window_stride` 0.01 s at 16 kHz.
const HOP: usize = 160;
const SUBSAMPLING: usize = 8;
/// Seconds per encoder frame.
const FRAME_SECS: f64 = (SUBSAMPLING * HOP) as f64 / 16_000.0;

fn tiny_model(decoder: serde_json::Value) -> ParakeetModel {
    let mut config = json!({
        "preprocessor": {
            "sample_rate": 16_000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": 8,
            "n_fft": 512,
        },
        "encoder": {
            "feat_in": 8,
            "n_layers": 1,
            "d_model": 8,
            "n_heads": 2,
            "ff_expansion_factor": 2,
            "subsampling_factor": SUBSAMPLING,
            "self_attention_model": "rel_pos",
            "subsampling": "dw_striding",
            "conv_kernel_size": 3,
            "subsampling_conv_channels": 4,
            "pos_emb_max_len": 5000,
        },
    });
    for (key, value) in decoder.as_object().unwrap() {
        config[key] = value.clone();
    }
    let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
    from_config_value(config, vb).unwrap()
}

fn ctc_model() -> ParakeetModel {
    tiny_model(json!({
        "target": "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE",
        "decoder": { "feat_in": 8, "num_classes": 2, "vocabulary": ["a", "b"] },
    }))
}

/// A TDT model that emits "a" with duration 3 on every step.
fn tdt_model() -> ParakeetModel {
    tiny_model(json!({
        "target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
        "model_defaults": { "tdt_durations": [3, 1] },
        "decoding": {
            "model_type": "tdt",
            "durations": [3, 1],
            "greedy": { "max_symbols": 10 },
        },
        "decoder": {
            "blank_as_pad": true,
            "vocab_size": 2,
            "prednet": { "pred_hidden": 4, "pred_rnn_layers": 1 },
        },
        "joint": {
            "num_classes": 2,
            "vocabulary": ["a", "b"],
            "num_extra_outputs": 2,
            "jointnet": {
                "joint_hidden": 4,
                "activation": "relu",
                "encoder_hidden": 8,
                "pred_hidden": 4,
            },
        },
    }))
}

/// `len` samples of a tone. Zero weights ignore the audio, but the front
/// end needs a non-constant signal to normalize.
fn tone(len: usize) -> Vec<f32> {
    (0..len).map(|i| (i as f32 * 0.05).sin() * 0.5).collect()
}

fn offline(model: &ParakeetModel, audio: &[f32]) -> AlignedResult {
    let mel = get_logmel(audio, model.preprocessor_config(), &Device::Cpu).unwrap();
    model
        .generate(&mel, &DecodingConfig::default())
        .unwrap()
        .swap_remove(0)
}

/// Streams `audio` in `chunk`-sample pieces with a lookahead of two encoder
/// frames, then finalizes.
fn stream(model: &ParakeetModel, audio: &[f32], chunk: usize) -> AlignedResult {
    let config = StreamingConfig {
        left_context: 16,
        right_context: 2,
        depth: 1,
        attention: StreamingAttention::Local,
    };
    let mut stream = model.stream(config, DecodingConfig::default()).unwrap();
    for samples in audio.chunks(chunk) {
        stream.add_audio(samples).unwrap();
    }
    stream.finalize().unwrap()
}

/// Each token's text, start and end in encoder frames.
fn tokens(result: &AlignedResult) -> Vec<(String, usize, usize)> {
    let frame = |secs: f64| {
        let frame = secs / FRAME_SECS;
        assert!((frame - frame.round()).abs() < 1e-6, "{secs} s");
        frame.round() as usize
    };
    result
        .iter_tokens()
        .map(|t| (t.text().to_string(), frame(t.start()), frame(t.end())))
        .collect()
}

/// 193 whole hops and 159 samples: 193 mel frames, one per whole hop. The
/// 193rd starts encoder frame 24 on its own and reads samples from the
/// 159-sample tail, so the stream must decode both when it is finalized.
const LEN: usize = 193 * HOP + 159;

#[test]
fn tdt_streaming_matches_offline() {
    let model = tdt_model();
    let audio = tone(LEN);
    let expected = tokens(&offline(&model, &audio));
    let starts: Vec<usize> = expected.iter().map(|(_, s, _)| *s).collect();
    assert_eq!(starts, (0..25).step_by(3).collect::<Vec<_>>());
    for chunk in [HOP, 1000, 1234, 4000, LEN] {
        assert_eq!(
            tokens(&stream(&model, &audio, chunk)),
            expected,
            "chunks of {chunk} samples"
        );
    }
}

#[test]
fn ctc_repeat_across_windows_is_one_token() {
    // The token spans all 25 frames however the audio is split.
    let model = ctc_model();
    let audio = tone(LEN);
    let expected = tokens(&offline(&model, &audio));
    assert_eq!(expected, [("a".to_string(), 0, 25)]);
    for chunk in [HOP, 1234, LEN] {
        assert_eq!(
            tokens(&stream(&model, &audio, chunk)),
            expected,
            "chunks of {chunk} samples"
        );
    }
}

#[test]
fn stream_shorter_than_a_hop_is_empty() {
    // As for a file, less than one hop gives an empty result, and one hop
    // is decoded.
    for model in [ctc_model(), tdt_model()] {
        for len in [0, 1, HOP - 1] {
            let result = stream(&model, &tone(len), HOP);
            assert!(result.text().is_empty(), "{len} samples: {result:?}");
        }
        assert!(!stream(&model, &tone(HOP), HOP).text().is_empty());
    }
}

#[test]
fn quality_stream_updates_each_second_and_only_drafts_on_request() {
    let model = tdt_model();
    let sec = model.sample_rate();
    let audio = tone(2 * sec);
    for (output, first_count, second_count) in [
        (StreamingOutput::WithDrafts, 4, 9),
        (StreamingOutput::FinalOnly, 0, 1),
    ] {
        let mut stream = model
            .stream_quality(DecodingConfig::default(), output)
            .unwrap();
        stream.add_audio(&audio[..sec - 1]).unwrap();
        assert!(stream.result().text().is_empty());

        // One second fills 12 encoder frames, all inside the lookahead.
        stream.add_audio(&audio[sec - 1..sec]).unwrap();
        assert_eq!(stream.finalized_count(), 0);
        assert_eq!(stream.result().iter_tokens().count(), first_count);

        stream.add_audio(&audio[sec..2 * sec - 1]).unwrap();
        assert_eq!(stream.finalized_count(), 0);
        assert_eq!(stream.result().iter_tokens().count(), first_count);

        // Two seconds fill 25 frames, just enough to finalize frame 0.
        stream.add_audio(&audio[2 * sec - 1..]).unwrap();
        assert_eq!(stream.finalized_count(), 1);
        assert_eq!(stream.result().iter_tokens().count(), second_count);
        assert_eq!(
            tokens(&stream.finalize().unwrap()),
            tokens(&offline(&model, &audio))
        );
    }
}

#[test]
fn quality_stream_survives_irregular_feeds_cache_wrap_and_partial_frames() {
    for model in [tdt_model(), ctc_model()] {
        let sec = model.sample_rate();
        // 200 frames exceed the 128 cached frames plus 48 re-encoded ones.
        // One extra hop and a partial hop are only processed on finalize.
        let audio = tone(16 * sec + 2 * HOP - 1);
        let expected = tokens(&offline(&model, &audio));
        let mut reference = model
            .stream_quality(DecodingConfig::default(), StreamingOutput::WithDrafts)
            .unwrap();
        let mut updates = vec![(0, Vec::new())];
        let mut seconds = audio.chunks_exact(sec);
        for chunk in &mut seconds {
            reference.add_audio(chunk).unwrap();
            updates.push((reference.finalized_count(), tokens(&reference.result())));
        }
        reference.add_audio(seconds.remainder()).unwrap();
        let reference = reference.finalize().unwrap();
        assert_eq!(tokens(&reference), expected);

        for output in [StreamingOutput::WithDrafts, StreamingOutput::FinalOnly] {
            let mut stream = model
                .stream_quality(DecodingConfig::default(), output)
                .unwrap();
            let mut pending = audio.as_slice();
            for size in [1, 320, sec * 3, 0, 1_637].into_iter().cycle() {
                let (chunk, rest) = pending.split_at(size.min(pending.len()));
                stream.add_audio(chunk).unwrap();
                let seconds_received = (audio.len() - rest.len()) / sec;
                let (stable, ref with_drafts) = updates[seconds_received];
                assert_eq!(stream.finalized_count(), stable);
                let current = tokens(&stream.result());
                match output {
                    StreamingOutput::WithDrafts => assert_eq!(&current, with_drafts),
                    StreamingOutput::FinalOnly => assert_eq!(current, expected[..stable]),
                }
                if rest.is_empty() {
                    break;
                }
                pending = rest;
            }
            assert_eq!(
                serde_json::to_value(stream.finalize().unwrap()).unwrap(),
                serde_json::to_value(&reference).unwrap()
            );
        }
    }
}

#[test]
fn quality_stream_finalizes_short_inputs() {
    let model = tdt_model();
    let sec = model.sample_rate();
    for len in [0, HOP - 1, HOP, sec - 1, sec, 2 * sec - 1] {
        let audio = tone(len);
        let mut stream = model
            .stream_quality(DecodingConfig::default(), StreamingOutput::FinalOnly)
            .unwrap();
        stream.add_audio(&audio).unwrap();
        assert_eq!(stream.finalized_count(), 0);
        let result = stream.finalize().unwrap();
        if len < HOP {
            assert!(result.text().is_empty());
        } else {
            assert_eq!(tokens(&result), tokens(&offline(&model, &audio)));
        }
    }
}
