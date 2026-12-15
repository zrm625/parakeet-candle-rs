//! Adapter for benchmarking commit 88e5fca. In a disposable copy of that
//! checkout, copy this file over candidate.rs before building the example.

use super::*;

pub fn load(path: &Path, _: bool) -> Result<VarBuilder<'static>> {
    mmap(path)
}

pub fn file(mode: Mode) -> Result<Chunking> {
    anyhow::ensure!(mode == Mode::Fixed, "unavailable on the baseline: {mode:?}");
    Ok(Chunking::new(30., 15.)?)
}

pub fn recovery_counts(_: &AlignedResult) -> (usize, usize) {
    (0, 0)
}

pub fn quality(_: &ParakeetModel, _: Mode) -> Result<StreamingParakeet<'_>> {
    anyhow::bail!("quality mode unavailable on the baseline")
}
