//! Compare transcription modes on local LibriSpeech WAV files, one JSON
//! object per line. Use the pinned snapshot directory containing config.json
//! and model.safetensors. The weights must remain unchanged throughout the run.
//! For the parent revision use the adapter in benchmark/baseline.rs.

use anyhow::{Context, Result, ensure};
use candle::{DType, Device};
use candle_nn::VarBuilder;
use clap::{Parser, ValueEnum};
use parakeet_candle_rs::parakeet::{
    AlignedResult, AlignedToken, AudioReader, Chunking, DecodingConfig, ParakeetModel,
    StreamingAttention, StreamingConfig, StreamingParakeet, UndecodablePackets, from_config_value,
    load_audio, parse_config,
};
use serde::Serialize;
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

#[path = "benchmark/candidate.rs"]
mod adapter;
#[path = "benchmark/memory.rs"]
mod memory;
#[path = "benchmark/score.rs"]
mod score;

#[derive(Parser)]
struct Args {
    /// Local mlx-community/parakeet-tdt-0.6b-v3 snapshot.
    #[arg(long)]
    model_dir: PathBuf,
    /// Case names refer to pairs of NAME.wav and NAME.txt in this directory.
    #[arg(long)]
    audio_dir: PathBuf,
    #[arg(long, value_enum, value_delimiter = ',', default_value = "fixed")]
    modes: Vec<Mode>,
    /// Deliver live samples at playback speed. Report elapsed wall time.
    #[arg(long)]
    paced: bool,
    /// Report Linux process memory in KiB.
    #[arg(long)]
    memory: bool,
    /// Force the original memory-mapped loader.
    #[arg(long)]
    mmap: bool,
    /// Include token metadata in the output.
    #[arg(long)]
    tokens: bool,
    /// Print chunk merge diagnostics to stderr, where supported.
    #[arg(long)]
    trace: bool,
    /// Omit to measure only model loading.
    cases: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
enum Mode {
    Full,
    Fixed,
    Recover,
    Pauses,
    Live,
    Quality,
    QualityFinal,
}

struct Trace;
impl log::Log for Trace {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.target() == "parakeet_candle_rs::parakeet::chunking"
    }
    fn log(&self, r: &log::Record<'_>) {
        if self.enabled(r.metadata()) {
            eprintln!("{}", r.args());
        }
    }
    fn flush(&self) {}
}

fn mmap(path: &Path) -> Result<VarBuilder<'static>> {
    // SAFETY: The benchmark uses a read-only snapshot throughout inference.
    Ok(unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &Device::Cpu)? })
}

#[derive(Default, Serialize)]
struct Progress {
    first_stable_audio_seconds: Option<f64>,
    first_stable_wall_seconds: Option<f64>,
    calls: usize,
}

#[derive(Serialize)]
struct Row<'a> {
    event: &'static str,
    case: &'a str,
    mode: Mode,
    seconds: f64,
    audio_seconds: f64,
    paced: bool,
    text: &'a str,
    ordered: bool,
    backward: usize,
    past_end: usize,
    replaced_packets: usize,
    recovery_attempts: usize,
    unresolved_gaps: usize,
    memory: Option<memory::Memory>,
    #[serde(flatten)]
    progress: Progress,
    #[serde(flatten)]
    score: score::Score,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens: Option<Vec<AlignedToken>>,
}

fn same_token(a: &AlignedToken, b: &AlignedToken) -> bool {
    a.id() == b.id()
        && a.text() == b.text()
        && a.start() == b.start()
        && a.duration() == b.duration()
        && a.confidence() == b.confidence()
}

fn run(
    model: &ParakeetModel,
    path: &Path,
    mode: Mode,
    paced: bool,
) -> Result<(AlignedResult, Progress)> {
    let start = Instant::now();
    let config = DecodingConfig::default();
    let mut progress = Progress::default();
    let result = match mode {
        Mode::Full => model.transcribe(path, &config, None, UndecodablePackets::Fail)?,
        Mode::Fixed | Mode::Recover | Mode::Pauses => {
            let mut done = false;
            let mut reported = Vec::new();
            let result = model.transcribe_file_streaming(
                path,
                &config,
                adapter::file(mode)?,
                UndecodablePackets::Fail,
                |p| {
                    if done {
                        candle::bail!("progress callback after completion")
                    }
                    done = p.done;
                    progress.calls += usize::from(!done);
                    reported.extend_from_slice(p.new_tokens);
                    Ok(())
                },
            )?;
            ensure!(
                done && reported.len() == result.iter_tokens().count()
                    && reported
                        .iter()
                        .zip(result.iter_tokens())
                        .all(|(a, b)| same_token(a, b)),
                "callback output differs from final tokens"
            );
            result
        }
        Mode::Live | Mode::Quality | Mode::QualityFinal => {
            let rate = model.sample_rate();
            let audio = load_audio(path, rate)?;
            let mut stream = if mode == Mode::Live {
                model.stream(
                    StreamingConfig {
                        left_context: 128,
                        right_context: 16,
                        depth: 1,
                        attention: StreamingAttention::Local,
                    },
                    config,
                )?
            } else {
                adapter::quality(model, mode)?
            };
            let mut samples = 0;
            let mut stable = 0;
            for batch in audio.chunks((rate / 2).max(1)) {
                samples += batch.len();
                let elapsed = samples as f64 / rate as f64;
                if paced {
                    thread::sleep(Duration::from_secs_f64(elapsed).saturating_sub(start.elapsed()));
                }
                stream.add_audio(batch)?;
                progress.calls += 1;
                ensure!(
                    stream.finalized_count() >= stable,
                    "stable token count decreased"
                );
                stable = stream.finalized_count();
                if stable > 0 && progress.first_stable_audio_seconds.is_none() {
                    progress.first_stable_audio_seconds = Some(elapsed);
                    progress.first_stable_wall_seconds = Some(start.elapsed().as_secs_f64());
                }
            }
            let result = stream.finalize()?;
            ensure!(
                result.iter_tokens().count() >= stable,
                "lost finalized tokens"
            );
            result
        }
    };
    Ok((result, progress))
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.trace {
        log::set_logger(&Trace)?;
        log::set_max_level(log::LevelFilter::Trace);
    }
    let (model, load_seconds, memory) = memory::measure(args.memory, true, || {
        let config = parse_config(&fs::read_to_string(args.model_dir.join("config.json"))?)?;
        let vb = adapter::load(&args.model_dir.join("model.safetensors"), args.mmap)?;
        Ok(from_config_value(config, vb)?)
    })?;
    println!(
        "{}",
        json!({"event":"load","seconds":load_seconds,"memory":memory})
    );
    for case in &args.cases {
        let path = args.audio_dir.join(format!("{case}.wav"));
        let reference = fs::read_to_string(args.audio_dir.join(format!("{case}.txt")))
            .with_context(|| format!("read reference for {case}"))?;
        // Count input samples outside the timer without holding a second full
        // waveform in memory. Each timed mode still decodes the file itself.
        let mut reader = AudioReader::open(&path, model.sample_rate(), UndecodablePackets::Fail)?;
        while !reader.is_finished() {
            reader.read_chunk(16_384)?;
        }
        let audio_seconds = reader.position_secs();
        drop(reader);
        for &mode in &args.modes {
            if args.trace {
                eprintln!("case={case} mode={mode:?}");
            }
            let ((result, progress), seconds, memory) =
                memory::measure(args.memory, false, || run(&model, &path, mode, args.paced))
                    .with_context(|| format!("{case} {mode:?}"))?;
            let (mut previous, mut backward, mut past_end) = (0.0, 0, 0);
            for t in result.iter_tokens() {
                ensure!(
                    t.start().is_finite() && t.end().is_finite() && t.end() >= t.start(),
                    "invalid token time in {case} {mode:?}"
                );
                backward += usize::from(t.start() + 1e-6 < previous);
                past_end += usize::from(t.end() > audio_seconds + 1e-6);
                previous = t.start();
            }
            let (recovery_attempts, unresolved_gaps) = adapter::recovery_counts(&result);
            let row = Row {
                event: "case",
                case,
                mode,
                seconds,
                audio_seconds,
                paced: args.paced
                    && matches!(mode, Mode::Live | Mode::Quality | Mode::QualityFinal),
                text: result.text(),
                ordered: backward == 0,
                backward,
                past_end,
                replaced_packets: result.replaced_packets(),
                recovery_attempts,
                unresolved_gaps,
                memory,
                progress,
                score: score::score(&reference, result.text()),
                tokens: args.tokens.then(|| result.tokens()),
            };
            println!("{}", serde_json::to_string(&row)?);
        }
    }
    Ok(())
}
