//! The log-mel front end against NeMo's own, on short synthetic signals.
//!
//! `tests/fixtures/reference/frontend.json` comes from
//! `tests/fixtures/generate_frontend.py`, which runs NeMo 3.0.0's
//! `FilterbankFeatures` in evaluation mode. Each case exercises one part of
//! the front end; see the generator for what each one covers.
//! `tests/reference_parity.rs` checks the shipped config on real speech.

use candle::{Device, IndexOp};
use parakeet_candle_rs::parakeet::{PreprocessArgs, get_logmel};
use serde::Deserialize;

/// Largest difference from NeMo. Both compute in float32, but in a
/// different order: torch's FFT and reductions against realfft and f64
/// sums. Measured differences are below 3e-5.
const MAX_ABS: f32 = 1e-4;

#[derive(Debug, Deserialize)]
struct Fixture {
    signal: Vec<f32>,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    preprocessor: PreprocessArgs,
    num_samples: usize,
    shape: (usize, usize),
    mel: Vec<Vec<f32>>,
}

fn fixture() -> Fixture {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/reference/frontend.json");
    let file = std::fs::File::open(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_reader(file).expect("parse frontend.json")
}

#[test]
fn logmel_matches_nemo() {
    let fixture = fixture();
    assert!(!fixture.cases.is_empty());
    for case in &fixture.cases {
        let samples = &fixture.signal[..case.num_samples];
        let mel = get_logmel(samples, &case.preprocessor, &Device::Cpu).unwrap();
        let (frames, features) = case.shape;
        assert_eq!(mel.dims(), &[1, frames, features], "{}: shape", case.name);
        let mel = mel.i(0).unwrap().to_vec2::<f32>().unwrap();
        let mut max_abs = 0f32;
        for (actual, expected) in mel.iter().flatten().zip(case.mel.iter().flatten()) {
            assert!(actual.is_finite(), "{}: non-finite value", case.name);
            max_abs = max_abs.max((actual - expected).abs());
        }
        eprintln!("{}: max_abs={max_abs:.3e}", case.name);
        assert!(max_abs <= MAX_ABS, "{}: max_abs {max_abs}", case.name);
    }
}
