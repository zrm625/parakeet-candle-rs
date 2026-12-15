//! Audio input edge cases on every file transcription path, with a tiny
//! CTC model whose weights are all zero. Zero weights make every frame's
//! logits equal, so CTC picks token 0 and any decoded frame yields text.

use std::path::{Path, PathBuf};

use candle::{DType, Device};
use candle_nn::VarBuilder;
use parakeet_candle_rs::parakeet::{
    AlignedResult, AudioReader, Chunking, DecodingConfig, ParakeetModel, UndecodablePackets,
    from_config_value, load_audio,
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

/// Bytes in each IMA ADPCM block that [`write_adpcm_wav`] writes.
const ADPCM_BLOCK: usize = 1024;
/// Samples in each block: one in the header, then two per byte. Symphonia
/// reads blocks of at least 1152 samples as one packet each.
const ADPCM_FRAMES: usize = 1 + (ADPCM_BLOCK - 4) * 2;

/// Writes a mono 16 kHz IMA ADPCM WAV file of `blocks` blocks, each one a
/// packet of [`ADPCM_FRAMES`] samples, to a fresh temp path. The
/// audio is a fixed, non-silent pattern. Each block in `corrupt` gets an
/// out-of-range step index, which the codec rejects as malformed while the
/// container still reads the block.
fn write_adpcm_wav(name: &str, blocks: usize, corrupt: &[usize]) -> PathBuf {
    const BLOCK: usize = ADPCM_BLOCK;
    let mut data = Vec::with_capacity(blocks * BLOCK);
    for block in 0..blocks {
        // Header: predictor 0, step index 40, reserved byte. Every block
        // starts from its own header, so blocks decode independently.
        let step_index = if corrupt.contains(&block) { 0xff } else { 40 };
        data.extend_from_slice(&[0, 0, step_index, 0]);
        data.extend((0..BLOCK - 4).map(|i| (i * 73 + block * 11) as u8));
    }
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&0x11u16.to_le_bytes()); // IMA ADPCM
    fmt.extend_from_slice(&1u16.to_le_bytes()); // mono
    fmt.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    fmt.extend_from_slice(&(SAMPLE_RATE * BLOCK as u32 / ADPCM_FRAMES as u32).to_le_bytes());
    fmt.extend_from_slice(&(BLOCK as u16).to_le_bytes());
    fmt.extend_from_slice(&4u16.to_le_bytes()); // bits per sample
    fmt.extend_from_slice(&2u16.to_le_bytes()); // extension size
    fmt.extend_from_slice(&(ADPCM_FRAMES as u16).to_le_bytes());
    let fact = ((blocks * ADPCM_FRAMES) as u32).to_le_bytes();

    let mut riff = b"WAVE".to_vec();
    for (id, chunk) in [
        (b"fmt ", &fmt[..]),
        (b"fact", &fact[..]),
        (b"data", &data[..]),
    ] {
        riff.extend_from_slice(id);
        riff.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        riff.extend_from_slice(chunk);
    }
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&(riff.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&riff);
    let path = temp_path(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn read_all(path: &Path, target_sr: usize, undecodable: UndecodablePackets) -> (Vec<f32>, usize) {
    let mut reader = AudioReader::open(path, target_sr, undecodable).unwrap();
    let audio = reader.read_to_end().unwrap();
    (audio, reader.replaced_packets())
}

fn temp_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("parakeet-audio-input-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// Transcribes `path` on all file paths, including both opt-in policies.
fn try_transcribe_all(
    model: &ParakeetModel,
    path: &Path,
    undecodable: UndecodablePackets,
) -> [(&'static str, candle::Result<AlignedResult>); 5] {
    let config = DecodingConfig::default();
    let chunking = Chunking::new(1.0, 0.25).unwrap();
    [
        (
            "transcribe",
            model.transcribe(path, &config, None, undecodable),
        ),
        (
            "chunked transcribe",
            model.transcribe(path, &config, Some(chunking), undecodable),
        ),
        (
            "transcribe_file_streaming",
            model.transcribe_file_streaming(path, &config, chunking, undecodable, |_| Ok(())),
        ),
        (
            "chunked transcribe with recovery",
            model.transcribe(path, &config, Some(chunking.with_recovery()), undecodable),
        ),
        (
            "streamed transcribe with pause splitting",
            model.transcribe_file_streaming(
                path,
                &config,
                chunking.with_pause_splitting(),
                undecodable,
                |_| Ok(()),
            ),
        ),
    ]
}

/// Transcribes `path` on all three file paths.
fn transcribe_all(model: &ParakeetModel, path: &Path) -> [(&'static str, AlignedResult); 3] {
    let config = DecodingConfig::default();
    let chunking = Chunking::new(1.0, 0.25).unwrap();
    let mut progress_calls = 0;
    let streamed = model
        .transcribe_file_streaming(path, &config, chunking, UndecodablePackets::Fail, |p| {
            assert!(p.new_tokens.is_empty());
            progress_calls += 1;
            Ok(())
        })
        .unwrap();
    assert!(progress_calls >= 1);
    [
        (
            "transcribe",
            model
                .transcribe(path, &config, None, UndecodablePackets::Fail)
                .unwrap(),
        ),
        (
            "chunked transcribe",
            model
                .transcribe(path, &config, Some(chunking), UndecodablePackets::Fail)
                .unwrap(),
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
    let plain = model
        .transcribe(&path, &config, None, UndecodablePackets::Fail)
        .unwrap();
    assert!(!plain.text().is_empty(), "zero weights decode token 0");
    let chunked = model
        .transcribe(&path, &config, Some(chunking), UndecodablePackets::Fail)
        .unwrap();
    let streamed = model
        .transcribe_file_streaming(&path, &config, chunking, UndecodablePackets::Fail, |_| {
            Ok(())
        })
        .unwrap();
    assert_eq!(chunked.text(), plain.text());
    assert_eq!(streamed.text(), plain.text());
}

#[test]
fn undecodable_packet_is_an_error_by_default() {
    let model = tiny_model();
    let valid = write_adpcm_wav("valid-default.wav", 20, &[]);
    assert_eq!(load_audio(&valid, 16_000).unwrap().len(), 20 * ADPCM_FRAMES);

    let corrupt = write_adpcm_wav("corrupt-default.wav", 20, &[10]);
    let err = load_audio(&corrupt, 16_000).map(drop).unwrap_err();
    assert!(
        err.to_string().contains("failed to decode audio packet"),
        "{err}"
    );
    for (path, result) in try_transcribe_all(&model, &corrupt, UndecodablePackets::Fail) {
        let err = result.map(drop).unwrap_err().to_string();
        assert!(
            err.contains("failed to decode audio packet"),
            "{path}: {err}"
        );
    }
}

#[test]
fn undecodable_packet_becomes_silence_of_the_same_length() {
    const BLOCKS: usize = 20;
    const BAD: usize = 10;
    let valid = write_adpcm_wav("valid-replace.wav", BLOCKS, &[]);
    let corrupt = write_adpcm_wav("corrupt-replace.wav", BLOCKS, &[BAD]);
    let replace = UndecodablePackets::ReplaceWithSilence;

    // At the source rate: every sample outside the bad packet is unchanged,
    // and the bad packet is exactly one packet of silence.
    let (expected, replaced) = read_all(&valid, 16_000, replace);
    assert_eq!(replaced, 0);
    let (audio, replaced) = read_all(&corrupt, 16_000, replace);
    assert_eq!(replaced, 1);
    assert_eq!(audio.len(), expected.len());
    let bad = BAD * ADPCM_FRAMES..(BAD + 1) * ADPCM_FRAMES;
    assert!(
        expected[bad.clone()].iter().any(|&s| s != 0.0),
        "fixture is silent"
    );
    assert!(audio[bad.clone()].iter().all(|&s| s == 0.0));
    assert_eq!(audio[..bad.start], expected[..bad.start]);
    assert_eq!(audio[bad.end..], expected[bad.end..]);

    // Resampled: the length matches, and audio after the damage, past the
    // resampler's reach, is where it is in the valid file.
    let (expected, _) = read_all(&valid, 24_000, UndecodablePackets::Fail);
    let (audio, replaced) = read_all(&corrupt, 24_000, replace);
    assert_eq!(replaced, 1);
    assert_eq!(audio.len(), expected.len());
    let after = (bad.end * 3 / 2) + 2_048;
    assert!(after < audio.len());
    for (i, (a, e)) in audio.iter().zip(&expected).enumerate().skip(after) {
        assert!((a - e).abs() < 1e-5, "sample {i}: {a} != {e}");
    }
}

#[test]
fn file_with_undecodable_packet_transcribes_with_count_and_aligned_timestamps() {
    let model = tiny_model();
    // 2 bad packets are 0.26 s of audio, about 3 encoder frames.
    let bad = [10, 11];
    let valid = write_adpcm_wav("valid-transcribe.wav", 20, &[]);
    let corrupt = write_adpcm_wav("corrupt-transcribe.wav", 20, &bad);
    let replace = UndecodablePackets::ReplaceWithSilence;
    let times = |result: &AlignedResult| -> Vec<(f64, f64)> {
        result.iter_tokens().map(|t| (t.start(), t.end())).collect()
    };
    let expected = try_transcribe_all(&model, &valid, UndecodablePackets::Fail);
    let damaged = try_transcribe_all(&model, &corrupt, replace);
    for ((path, expected), (_, damaged)) in expected.into_iter().zip(damaged) {
        let (expected, damaged) = (expected.unwrap(), damaged.unwrap());
        assert_eq!(expected.replaced_packets(), 0, "{path}");
        assert_eq!(damaged.replaced_packets(), bad.len(), "{path}");
        // Zero weights decode the same token from every frame, so the token
        // times depend only on how much audio there is. A dropped packet
        // would end the transcript early.
        assert!(!damaged.text().is_empty(), "{path}");
        assert_eq!(times(&damaged), times(&expected), "{path}");
    }
}
