//! Keep calls to new APIs in one place so both revisions use the same runner.

use super::*;
use parakeet_candle_rs::parakeet::{StreamingOutput, load_safetensors};

pub fn load(path: &Path, force_mmap: bool) -> Result<VarBuilder<'static>> {
    if force_mmap {
        return mmap(path);
    }
    // SAFETY: The benchmark uses a read-only snapshot throughout inference.
    Ok(unsafe { load_safetensors(&[path], &Device::Cpu)? })
}

pub fn file(mode: Mode) -> Result<Chunking> {
    let fixed = Chunking::new(30., 15.)?;
    Ok(match mode {
        Mode::Fixed => fixed,
        Mode::Recover => fixed.with_recovery(),
        Mode::Pauses => fixed.with_pause_splitting(),
        _ => anyhow::bail!("unavailable file mode: {mode:?}"),
    })
}

pub fn recovery_counts(result: &AlignedResult) -> (usize, usize) {
    (result.recovery_attempts(), result.unresolved_gaps())
}

pub fn quality(model: &ParakeetModel, mode: Mode) -> Result<StreamingParakeet<'_>> {
    let output = if mode == Mode::QualityFinal {
        StreamingOutput::FinalOnly
    } else {
        StreamingOutput::WithDrafts
    };
    Ok(model.stream_quality(DecodingConfig::default(), output)?)
}
