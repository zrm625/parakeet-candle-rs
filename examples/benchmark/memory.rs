//! Linux resident memory in KiB. Sample file-backed and anonymous memory
//! during loading. The kernel high-water mark may exceed the highest sample.

use serde::Serialize;
use std::{
    fs,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

#[derive(Serialize, Default)]
struct Snapshot {
    rss_kib: usize,
    file_kib: usize,
    anon_kib: usize,
    hwm_kib: usize,
}

fn snapshot() -> std::io::Result<Snapshot> {
    let mut sample = Snapshot::default();
    for line in fs::read_to_string("/proc/self/status")?.lines() {
        let mut fields = line.split_ascii_whitespace();
        let dst = match fields.next() {
            Some("VmRSS:") => &mut sample.rss_kib,
            Some("RssFile:") => &mut sample.file_kib,
            Some("RssAnon:") => &mut sample.anon_kib,
            Some("VmHWM:") => &mut sample.hwm_kib,
            _ => continue,
        };
        *dst = fields.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    }
    Ok(sample)
}

#[derive(Serialize)]
pub struct Memory {
    after: Snapshot,
    load_peak_sample: Option<Snapshot>,
    hwm_reset: bool,
}

pub fn measure<T>(
    enabled: bool,
    loading: bool,
    run: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<(T, f64, Option<Memory>)> {
    let reset = enabled && !loading && fs::write("/proc/self/clear_refs", "5").is_ok();
    let (tx, rx) = mpsc::channel::<()>();
    let sampler = (enabled && loading).then(|| {
        thread::spawn(move || {
            let mut peak = snapshot()?;
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                rx.recv_timeout(Duration::from_millis(3))
            {
                let current = snapshot()?;
                if current.rss_kib > peak.rss_kib {
                    peak = current;
                }
            }
            Ok::<_, std::io::Error>(peak)
        })
    });
    let start = Instant::now();
    let output = run();
    let elapsed = start.elapsed().as_secs_f64();
    drop(tx);
    let memory = if enabled {
        let load_peak_sample = sampler
            .map(|h| h.join().expect("memory sampler"))
            .transpose()?;
        Some(Memory {
            after: snapshot()?,
            load_peak_sample,
            hwm_reset: reset,
        })
    } else {
        None
    };
    Ok((output?, elapsed, memory))
}
