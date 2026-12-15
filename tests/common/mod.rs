//! Helpers shared by the integration tests that compare with fixtures.

use std::path::{Path, PathBuf};

use candle::{DType, Device};
use candle_nn::VarBuilder;
use hf_hub::{HFClientSync, split_id};
use parakeet_candle_rs::parakeet::{ParakeetModel, from_config_value, parse_config};

pub fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference")
}

/// Loads `model_id` from the Hugging Face Hub at `revision`, downloading it
/// on first use.
pub fn load_pinned_model(model_id: &str, revision: &str) -> ParakeetModel {
    load_pinned_model_with(model_id, revision, |weights| {
        // SAFETY: The Hub cache file is not modified while mapped.
        unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, &Device::Cpu) }
            .unwrap()
    })
}

pub fn load_pinned_model_with(
    model_id: &str,
    revision: &str,
    open: impl FnOnce(PathBuf) -> VarBuilder<'static>,
) -> ParakeetModel {
    let api = HFClientSync::new().unwrap();
    let (owner, name) = split_id(model_id);
    let repo = api.model(owner, name);
    let fetch = |filename: &str| -> PathBuf {
        repo.download_file()
            .filename(filename)
            .revision(revision.to_string())
            .send()
            .unwrap_or_else(|e| panic!("download {model_id} {filename}: {e}"))
    };
    let config = parse_config(&std::fs::read_to_string(fetch("config.json")).unwrap()).unwrap();
    let vb = open(fetch("model.safetensors"));
    from_config_value(config, vb).unwrap_or_else(|e| panic!("load {model_id}: {e}"))
}

/// Word-level edit distance of `hyp` from `reference`.
pub fn word_edits(reference: &str, hyp: &str) -> usize {
    let r: Vec<&str> = reference.split_whitespace().collect();
    let h: Vec<&str> = hyp.split_whitespace().collect();
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rw) in r.iter().enumerate() {
        let mut cur = vec![i + 1; h.len() + 1];
        for (j, hw) in h.iter().enumerate() {
            let sub = prev[j] + usize::from(rw != hw);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[h.len()]
}
