//! Check the direct CPU reader against Candle's mapped loader.

mod common;

use std::path::{Path, PathBuf};

use candle::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use parakeet_candle_rs::parakeet::{
    DecodingConfig, ParakeetModel, UndecodablePackets, load_safetensors, validate_safetensors_shard,
};
use serde::Deserialize;

use common::{fixture_dir, load_pinned_model, load_pinned_model_with, word_edits};

fn open<P: AsRef<Path>>(paths: &[P]) -> candle::Result<VarBuilder<'static>> {
    // SAFETY: Test checkpoints stay unchanged while the builder is alive.
    unsafe { load_safetensors(paths, &Device::Cpu) }
}

fn save(path: &Path, tensors: &[(&str, &[f32])]) {
    let tensors = tensors
        .iter()
        .map(|&(name, values)| {
            let tensor = Tensor::from_slice(values, values.len(), &Device::Cpu).unwrap();
            (name.to_owned(), tensor)
        })
        .collect();
    candle::safetensors::save(&tensors, path).unwrap();
}

#[test]
fn direct_reader_resolves_named_tensors_across_shards() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("1.safetensors");
    let second = dir.path().join("2.safetensors");
    save(&first, &[("x.w", &[1., -0.25]), ("x.b", &[0.75])]);
    // Cross a parallel read boundary and leave a short final block.
    let values: Vec<_> = (0..262_147).map(|n| n as f32).collect();
    save(&second, &[("y", &values)]);
    validate_safetensors_shard(&first, &["x.w", "x.b"]).unwrap();
    let vb = open(&[&second, &first]).unwrap();
    let x = vb.pp("x");
    assert!(x.contains_tensor("b"));
    assert!(!x.contains_tensor("unknown"));
    assert!(x.get(1, "unknown").is_err());
    assert!(x.get(1, "w").is_err());
    let w = x.get(2, "w").unwrap();
    assert_eq!(w.to_vec1::<f32>().unwrap(), [1., -0.25]);
    let y = vb.get_unchecked("y").unwrap();
    assert_eq!(y.to_vec1::<f32>().unwrap(), values);
    let b = x.get_unchecked_dtype("b", DType::F64).unwrap();
    assert_eq!(b.to_vec1::<f64>().unwrap(), [0.75]);
}

#[test]
fn mixed_precision_uses_candles_dtype_conversion() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.safetensors");
    let values = Tensor::new(&[4u32, 5], &Device::Cpu).unwrap();
    let floats = Tensor::new(&[1f32, 2.], &Device::Cpu).unwrap();
    let tensors = [("i", values), ("f", floats)].into_iter().collect();
    candle::safetensors::save(&tensors, &path).unwrap();
    let vb = open(&[path]).unwrap();
    assert_eq!(vb.get(2, "i").unwrap().to_vec1::<f32>().unwrap(), [4., 5.]);
    assert_eq!(vb.get(2, "f").unwrap().to_vec1::<f32>().unwrap(), [1., 2.]);
}

#[test]
fn missing_and_ambiguous_shard_references_fail_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("1.safetensors");
    let second = dir.path().join("2.safetensors");
    save(&first, &[("weight", &[1.])]);
    save(&second, &[("weight", &[2.])]);
    assert!(open::<PathBuf>(&[]).is_err());
    assert!(open(&[&first, &second]).is_err());
    assert!(open(&[dir.path().join("missing.safetensors")]).is_err());
    let error = validate_safetensors_shard(&first, &["missing"]).unwrap_err();
    assert!(error.to_string().contains("missing"), "{error}");
}

#[test]
fn invalid_headers_fail_before_any_weight_is_requested() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalid.safetensors");
    std::fs::write(&path, u64::MAX.to_le_bytes()).unwrap();
    assert!(open(&[&path]).is_err());
    for (shape, offsets, bytes) in [
        ("[1]", "[0,4]", 3),                        // truncated payload
        ("[1]", "[0,4]", 5),                        // trailing bytes
        ("[1]", "[1,5]", 5),                        // missing first byte
        ("[2]", "[0,4]", 4),                        // shape disagrees with length
        ("[18446744073709551615,2]", "[0,0]", 0),   // overflow
        ("[0,18446744073709551615,2]", "[0,0]", 0), // stride overflow
    ] {
        let header =
            format!(r#"{{"w":{{"dtype":"F32","shape":{shape},"data_offsets":{offsets}}}}}"#);
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.resize(file.len() + bytes, 0);
        std::fs::write(&path, &file).unwrap();
        assert!(open(&[&path]).is_err(), "{header}, {bytes} data bytes");
    }
}

#[test]
#[ignore = "needs all four pinned model checkpoints from the Hugging Face Hub"]
fn direct_reader_matches_mapped_transcripts_on_all_architectures() {
    #[derive(Deserialize)]
    struct Fixture {
        model_id: String,
        model_revision: String,
        greedy: Transcript,
    }

    #[derive(Deserialize)]
    struct Transcript {
        text: String,
    }

    #[derive(Deserialize)]
    struct Architectures {
        models: Vec<Fixture>,
    }

    fn transcribe(model: ParakeetModel) -> parakeet_candle_rs::parakeet::AlignedResult {
        model
            .transcribe(
                &fixture_dir().join("librivox_7s.flac"),
                &DecodingConfig::default(),
                None,
                UndecodablePackets::Fail,
            )
            .unwrap()
    }

    let mut fixtures: Architectures =
        serde_json::from_str(include_str!("fixtures/reference/architectures.json")).unwrap();
    fixtures
        .models
        .push(serde_json::from_str(include_str!("fixtures/reference/reference.json")).unwrap());
    for fixture in fixtures.models {
        let id = &fixture.model_id;
        let rev = &fixture.model_revision;
        // Drop each model before loading another copy of the weights.
        let expected = transcribe(load_pinned_model(id, rev));
        let actual = transcribe(load_pinned_model_with(id, rev, |file| {
            open(&[file]).unwrap()
        }));
        assert!(word_edits(&fixture.greedy.text, actual.text()) <= 1, "{id}");
        // Includes every token's ID, text, time, duration, and confidence.
        assert_eq!(
            serde_json::to_value(actual).unwrap(),
            serde_json::to_value(expected).unwrap(),
            "{id}"
        );
    }
}
