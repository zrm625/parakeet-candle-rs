//! Audio input edge cases on every file transcription path, with a tiny
//! CTC model whose weights are all zero. Zero weights make every frame's
//! logits equal, so CTC picks token 0 and any decoded frame yields text.

use std::path::{Path, PathBuf};

use candle::{DType, Device};
use candle_nn::VarBuilder;
use parakeet_candle_rs::parakeet::{
    AlignedResult, Chunking, DecodingConfig, ParakeetModel, from_config_value,
};

const SAMPLE_RATE: u32 = 16_000;
/// `window_stride` 0.01 s at 16 kHz.
const HOP: usize = 160;

fn tiny_model() -> ParakeetModel {
    let config = serde_json::json!({
        "target": "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE",
        "preprocessor": {
            "sample_rate": SAMPLE_RATE,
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
            "subsampling_factor": 4,
            "self_attention_model": "rel_pos",
            "subsampling": "dw_striding",
            "conv_kernel_size": 3,
            "subsampling_conv_channels": 4,
            "pos_emb_max_len": 100,
        },
        "decoder": {
            "feat_in": 8,
            "num_classes": 2,
            "vocabulary": ["a", "b"],
        },
    });
    let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
    from_config_value(config, vb).unwrap()
}

/// Writes a mono 16-bit PCM WAV file of `samples` to a fresh temp path.
fn write_wav(name: &str, samples: &[i16]) -> PathBuf {
    let path = temp_path(name);
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    bytes.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
    bytes.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(&path, bytes).unwrap();
    path
}

fn temp_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("parakeet-audio-input-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// Transcribes `path` on all three file paths.
fn transcribe_all(model: &ParakeetModel, path: &Path) -> [(&'static str, AlignedResult); 3] {
    let config = DecodingConfig::default();
    let chunking = Chunking::new(1.0, 0.25).unwrap();
    let mut progress_calls = 0;
    let streamed = model
        .transcribe_file_streaming(path, &config, chunking, |p| {
            assert!(p.new_tokens.is_empty());
            progress_calls += 1;
            Ok(())
        })
        .unwrap();
    assert!(progress_calls >= 1);
    [
        ("transcribe", model.transcribe(path, &config, None).unwrap()),
        (
            "chunked transcribe",
            model.transcribe(path, &config, Some(chunking)).unwrap(),
        ),
        ("transcribe_file_streaming", streamed),
    ]
}

fn assert_empty(results: &[(&str, AlignedResult)]) {
    for (path, result) in results {
        assert!(
            result.text().is_empty() && result.sentences().is_empty(),
            "{path}: expected an empty result, got {result:?}"
        );
    }
}

#[test]
fn empty_file_gives_empty_result_on_every_path() {
    let model = tiny_model();
    let path = write_wav("empty.wav", &[]);
    assert_empty(&transcribe_all(&model, &path));
}

#[test]
fn sub_hop_file_gives_empty_result_on_every_path() {
    let model = tiny_model();
    for len in [1, HOP - 1] {
        let path = write_wav(&format!("sub-hop-{len}.wav"), &vec![1000; len]);
        assert_empty(&transcribe_all(&model, &path));
    }
}

#[test]
fn one_hop_file_is_decoded_on_every_path() {
    let model = tiny_model();
    let path = write_wav("one-hop.wav", &vec![1000; HOP]);
    let config = DecodingConfig::default();
    let chunking = Chunking::new(1.0, 0.25).unwrap();
    let plain = model.transcribe(&path, &config, None).unwrap();
    assert!(!plain.text().is_empty(), "zero weights decode token 0");
    let chunked = model.transcribe(&path, &config, Some(chunking)).unwrap();
    let streamed = model
        .transcribe_file_streaming(&path, &config, chunking, |_| Ok(()))
        .unwrap();
    assert_eq!(chunked.text(), plain.text());
    assert_eq!(streamed.text(), plain.text());
}
