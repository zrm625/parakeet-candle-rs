#[cfg(feature = "accelerate")]
extern crate accelerate_src;

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{CommandFactory, Parser};
use hf_hub::{HFClientSync, HFRepositorySync, RepoTypeModel, split_id};
use parakeet_candle_rs::parakeet::{
    AlignedResult, AlignedSentence, AlignedToken, Architecture, Beam, ChunkProgress, Chunking,
    Decoding, DecodingConfig, Greedy, UndecodablePackets, from_config_value, load_safetensors,
    parse_config, validate_safetensors_shard,
};

use candle::utils::{cuda_is_available, metal_is_available};
use candle::{DType, Device};
use candle_nn::VarBuilder;

#[derive(Clone, Debug, Default, clap::ValueEnum)]
enum OutputFormat {
    /// Plain text (default).
    #[default]
    Text,
    /// Machine-readable JSON.
    Json,
    /// SRT subtitles. Implies timestamps.
    Srt,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum StreamPolicy {
    /// Use fixed overlapping windows without retries.
    Fixed,
    /// Retry likely gaps in the fixed windows.
    Recover,
    /// Split at clear pauses when possible and retry likely gaps.
    Pauses,
}

const DEFAULT_MODEL_ID: &str = "mlx-community/parakeet-tdt-0.6b-v3";
const DEFAULT_STREAM_SECS: f64 = 30.0;

#[derive(Parser, Debug)]
#[command(author, version, about = "Parakeet ASR on Candle", long_about = None)]
struct Args {
    /// Run on CPU rather than GPU.
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Hugging Face model id.
    #[arg(long, default_value = DEFAULT_MODEL_ID)]
    model_id: String,

    /// Force memory-mapped loading. Unix CPUs read float32 weights directly by default.
    #[arg(long)]
    mmap: bool,

    /// Input audio file path.
    #[arg(long)]
    input: PathBuf,

    /// Chunk duration in seconds for long audio. Must be longer than --overlap-duration.
    #[arg(long)]
    chunk_duration: Option<f64>,

    /// Overlap duration in seconds when chunking [default: 15]. Must be shorter
    /// than --chunk-duration, and needs it unless --stream is set.
    #[arg(long)]
    overlap_duration: Option<f64>,

    /// Decode with a beam of this many hypotheses (at least 1). Only TDT and
    /// TDT-CTC models support beam search.
    #[arg(long = "beam-size", value_name = "BEAM_SIZE", value_parser = parse_beam)]
    beam: Option<Beam>,

    /// Print decoder internals and token alignment debug data.
    #[arg(long, default_value_t = false)]
    debug: bool,

    /// Print sentence timestamps after the transcript.
    #[arg(long, default_value_t = false)]
    timestamps: bool,

    /// Output format: text (default), json, srt.
    #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
    format: OutputFormat,

    /// Use streaming mode for large file transcription (progressive output, lower memory).
    #[arg(long, default_value_t = false, conflicts_with = "chunk_duration")]
    stream: bool,

    /// Override the file streaming policy. The default is recover for
    /// greedy TDT 0.6B v3 with 30-second windows on CPU or CUDA, fixed otherwise.
    #[arg(long, value_enum, requires = "stream")]
    stream_policy: Option<StreamPolicy>,

    /// Audio chunk duration in seconds per streaming iteration (minimum 5).
    /// Fixed windows overlap by min(15, chunk / 2) seconds. Windows split at
    /// pauses do not overlap. --overlap-duration does not apply to --stream.
    #[arg(long, default_value_t = DEFAULT_STREAM_SECS, value_parser = parse_positive_secs)]
    stream_chunk_secs: f64,

    /// Replace audio packets that fail to decode with silence of the same
    /// length, instead of stopping with an error, and report how many were
    /// replaced. Timestamps after a replaced packet stay aligned.
    #[arg(long, default_value_t = false)]
    skip_bad_packets: bool,
}

impl Args {
    fn stream_policy(&self) -> StreamPolicy {
        if let Some(policy) = self.stream_policy {
            return policy;
        }
        // Keep custom settings and untested backends on the original path.
        if self.model_id == DEFAULT_MODEL_ID
            && self.beam.is_none()
            && self.stream_chunk_secs == DEFAULT_STREAM_SECS
            && (self.cpu || cuda_is_available() || !metal_is_available())
        {
            StreamPolicy::Recover
        } else {
            StreamPolicy::Fixed
        }
    }
}

/// The overlap for `--chunk-duration` when `--overlap-duration` is not set.
const DEFAULT_OVERLAP_SECS: f64 = 15.0;

fn parse_positive_secs(s: &str) -> Result<f64, String> {
    let secs: f64 = s.parse().map_err(|e| format!("{e}"))?;
    if !secs.is_finite() || secs <= 0.0 {
        return Err(format!(
            "expected a finite number of seconds greater than 0, got {s}"
        ));
    }
    Ok(secs)
}

fn parse_beam(s: &str) -> Result<Beam, String> {
    let beam_size: usize = s.parse().map_err(|e| format!("{e}"))?;
    Beam::new(beam_size).map_err(|e| e.to_string())
}

/// Rejects beam search for a model that would silently decode greedily.
fn validate_beam(architecture: Architecture, beam: Option<&Beam>) -> Result<(), String> {
    match beam {
        Some(_) if !architecture.supports_beam() => Err(format!(
            "--beam-size needs a TDT or TDT-CTC model, but the model is {architecture:?}"
        )),
        Some(_) | None => Ok(()),
    }
}

/// How the CLI reads and decodes the input.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    /// Load and decode the whole file at once.
    Whole,
    /// Load the whole file and decode it in overlapping windows.
    Chunked(Chunking),
    /// Read the file incrementally and decode it in overlapping windows.
    Stream(Chunking),
}

impl Mode {
    /// Builds the validated mode from the chunking options.
    fn from_args(args: &Args) -> Result<Self, clap::Error> {
        let invalid = |e: candle::Error| {
            Args::command().error(clap::error::ErrorKind::ValueValidation, e.to_string())
        };
        match (args.stream, args.chunk_duration, args.overlap_duration) {
            // `--stream` conflicts with `--chunk-duration`, and its help says
            // --overlap-duration does not apply.
            (true, _, _) => {
                let (chunk, overlap) = stream_window(args.stream_chunk_secs);
                let fixed = Chunking::new(chunk, overlap).map_err(invalid)?;
                Ok(Mode::Stream(match args.stream_policy() {
                    StreamPolicy::Fixed => fixed,
                    StreamPolicy::Recover => fixed.with_recovery(),
                    StreamPolicy::Pauses => fixed.with_pause_splitting(),
                }))
            }
            (false, Some(chunk), overlap) => {
                Chunking::new(chunk, overlap.unwrap_or(DEFAULT_OVERLAP_SECS))
                    .map(Mode::Chunked)
                    .map_err(invalid)
            }
            (false, None, Some(_)) => Err(Args::command().error(
                clap::error::ErrorKind::MissingRequiredArgument,
                "--overlap-duration needs --chunk-duration",
            )),
            (false, None, None) => Ok(Mode::Whole),
        }
    }
}

/// Parses the command line and validates the chunking options.
fn parse_cli<I, T>(argv: I) -> Result<(Args, Mode), clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let args = Args::try_parse_from(argv)?;
    let mode = Mode::from_args(&args)?;
    Ok((args, mode))
}

/// Where `--debug` lines go, each one timed from `start` when it is logged.
///
/// While [`hold_during`](Self::hold_during) runs, lines wait in memory
/// instead, so that they don't split a transcript that `--stream` prints to
/// the same terminal.
struct DebugOutput {
    start: Instant,
    sink: Mutex<DebugSink>,
}

struct DebugSink {
    out: Box<dyn std::io::Write + Send>,
    /// Lines logged while held, in order.
    held: Option<Vec<String>>,
}

impl DebugOutput {
    fn new(start: Instant, out: Box<dyn std::io::Write + Send>) -> Self {
        Self {
            start,
            sink: Mutex::new(DebugSink { out, held: None }),
        }
    }

    fn sink(&self) -> std::sync::MutexGuard<'_, DebugSink> {
        // A panic while writing a debug line leaves nothing half-updated.
        self.sink.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn line(&self, message: std::fmt::Arguments<'_>) {
        let line = format!("[{:>6.3}s] {message}", self.start.elapsed().as_secs_f64());
        let mut sink = self.sink();
        match &mut sink.held {
            Some(held) => held.push(line),
            // Debug output is best effort, like `eprintln!` without the panic.
            None => _ = writeln!(sink.out, "{line}"),
        }
    }

    /// Runs `f`, holding every line logged meanwhile until it returns.
    fn hold_during<T>(&self, f: impl FnOnce() -> T) -> T {
        self.sink().held.get_or_insert_with(Vec::new);
        let result = f();
        let mut sink = self.sink();
        for line in sink.held.take().unwrap_or_default() {
            _ = writeln!(sink.out, "{line}");
        }
        result
    }
}

/// Writes this crate's log records to a [`DebugOutput`].
///
/// The library logs decoder internals through the `log` crate; `--debug`
/// installs this logger so that they stay visible. Records from
/// dependencies such as `hf-hub` are dropped.
struct DebugLogger(Arc<DebugOutput>);

impl log::Log for DebugLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        // The benchmark's merge traces contain entire token windows. Keep
        // the existing decoder traces without serializing these for --debug.
        metadata.target().starts_with(env!("CARGO_CRATE_NAME"))
            && !(metadata.level() == log::Level::Trace
                && metadata.target() == concat!(env!("CARGO_CRATE_NAME"), "::parakeet::chunking"))
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            self.0.line(*record.args());
        }
    }

    fn flush(&self) {}
}

/// Returns `(chunk, overlap)` in seconds for `--stream`.
///
/// The chunk is at least 5 s and the overlap is `min(15, chunk / 2)`, so each
/// iteration always advances by at least half a chunk.
fn stream_window(stream_chunk_secs: f64) -> (f64, f64) {
    let chunk = stream_chunk_secs.max(5.0);
    (chunk, (chunk / 2.0).min(15.0))
}

#[derive(serde::Serialize)]
struct JsonOutput<'a> {
    text: &'a str,
    model_id: &'a str,
    input: String,
    device: String,
    sentences: Option<&'a [AlignedSentence]>,
    tokens: Option<Vec<AlignedToken>>,
    /// Packets replaced with silence; always 0 without `--skip-bad-packets`.
    replaced_packets: usize,
}

fn device(cpu: bool) -> Result<Device> {
    if cpu {
        Ok(Device::Cpu)
    } else if cuda_is_available() {
        Ok(Device::new_cuda(0)?)
    } else if metal_is_available() {
        Ok(Device::new_metal(0)?)
    } else {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        eprintln!("Running on CPU. Build with `--features metal` to enable Apple GPU.");

        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        eprintln!("Running on CPU. Build with `--features cuda` to enable GPU.");

        Ok(Device::Cpu)
    }
}

/// Check every compatible layout in the cache before trying a download.
/// In particular, a cached single file needs no Hub request for an index.
fn first_available<'a>(
    names: &[&'a str],
    offline: bool,
    mut fetch: impl FnMut(&str, bool) -> Result<PathBuf>,
) -> Result<(&'a str, PathBuf)> {
    let mut error = None;
    for local in [true, false] {
        if !local && offline {
            break;
        }
        for &name in names {
            match fetch(name, local) {
                Ok(path) => return Ok((name, path)),
                Err(e) => error = Some(e),
            }
        }
    }
    Err(error.unwrap_or_else(|| anyhow::anyhow!("no model filenames supplied")))
}

fn hub_file<'a>(
    repo: &HFRepositorySync<RepoTypeModel>,
    names: &[&'a str],
) -> Result<(&'a str, PathBuf)> {
    let offline = std::env::var("HF_HUB_OFFLINE").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    });
    first_available(names, offline, |name, local| {
        Ok(repo
            .download_file()
            .filename(name)
            .local_files_only(local)
            .send()?)
    })
}

/// Validate the entire index before requesting any of the referenced files.
fn weight_shards(index: &serde_json::Value) -> Result<BTreeMap<&str, Vec<&str>>> {
    let weights = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .filter(|map| !map.is_empty())
        .context("weight_map must be a nonempty object")?;
    let mut shards = BTreeMap::<_, Vec<_>>::new();
    for (name, value) in weights {
        anyhow::ensure!(!name.trim().is_empty(), "empty tensor name in weight_map");
        let file = value
            .as_str()
            .with_context(|| format!("expected a shard filename for tensor {name:?}"))?;
        // Hub paths are relative to the repository and use forward slashes,
        // regardless of the host OS. Reject URL escapes and path traversal.
        anyhow::ensure!(
            !file.contains(['\\', ':', '?', '#', '%'])
                && !file.chars().any(char::is_control)
                && file
                    .split('/')
                    .all(|part| !matches!(part.trim(), "" | "." | "..")),
            "invalid shard path {file:?} for tensor {name:?}"
        );
        shards.entry(file).or_default().push(name.as_str());
    }
    Ok(shards)
}

fn hub_load_safetensors(
    repo: &HFRepositorySync<RepoTypeModel>,
    json_path: &Path,
) -> Result<Vec<PathBuf>> {
    let json = serde_json::from_reader(File::open(json_path)?)
        .with_context(|| format!("reading {json_path:?}"))?;
    weight_shards(&json)
        .with_context(|| format!("invalid weight index {json_path:?}"))?
        .into_iter()
        .map(|(file, names)| {
            let (_, path) =
                hub_file(repo, &[file]).with_context(|| format!("loading weight shard {file}"))?;
            validate_safetensors_shard(&path, &names)?;
            Ok(path)
        })
        .collect()
}

fn print_timestamps(result: &AlignedResult) {
    for sentence in result.sentences() {
        println!(
            "[{:.3} - {:.3}] {}",
            sentence.start(),
            sentence.end(),
            sentence.text().trim()
        );
    }
}

fn format_srt_timestamp(seconds: f64) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let secs = (total_ms % 60_000) / 1000;
    let millis = total_ms % 1000;
    format!("{hours:02}:{minutes:02}:{secs:02},{millis:03}")
}

fn print_srt(result: &AlignedResult) {
    for (idx, sentence) in result.sentences().iter().enumerate() {
        println!("{}", idx + 1);
        println!(
            "{} --> {}",
            format_srt_timestamp(sentence.start()),
            format_srt_timestamp(sentence.end())
        );
        println!("{}", sentence.text().trim());
        println!();
    }
}

fn print_output(args: &Args, selected_device: &Device, result: &AlignedResult) -> Result<()> {
    let include_timestamps = args.timestamps || matches!(args.format, OutputFormat::Srt);

    if matches!(args.format, OutputFormat::Json) {
        let payload = JsonOutput {
            text: result.text(),
            model_id: &args.model_id,
            input: args.input.display().to_string(),
            device: format!("{selected_device:?}"),
            sentences: include_timestamps.then_some(result.sentences()),
            tokens: include_timestamps.then(|| result.tokens()),
            replaced_packets: result.replaced_packets(),
        };
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    if matches!(args.format, OutputFormat::Srt) {
        print_srt(result);
        return Ok(());
    }

    println!("{}", result.text());
    if include_timestamps {
        println!();
        print_timestamps(result);
    }

    Ok(())
}

macro_rules! debug_log {
    ($debug:expr, $($arg:tt)*) => {
        $debug.line(format_args!($($arg)*))
    };
}

/// Prints `--stream` text as tokens become stable, all on one line.
struct ProgressiveText<W> {
    out: W,
    /// Text was printed and the line is not ended yet.
    mid_line: bool,
}

impl<W: std::io::Write> ProgressiveText<W> {
    fn new(out: W) -> Self {
        Self {
            out,
            mid_line: false,
        }
    }

    /// Prints the new tokens, and ends the line on the last call.
    fn print(&mut self, progress: &ChunkProgress<'_>) -> std::io::Result<()> {
        for token in progress.new_tokens {
            write!(self.out, "{}", token.text())?;
        }
        if !progress.new_tokens.is_empty() {
            self.mid_line = true;
            self.out.flush()?;
        }
        if progress.done {
            self.end_line()?;
        }
        Ok(())
    }

    /// Ends the line if text was printed on it. Call it when transcription
    /// fails, so that later output starts on its own line.
    fn end_line(&mut self) -> std::io::Result<()> {
        if self.mid_line {
            writeln!(self.out)?;
            self.mid_line = false;
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let (args, mode) = parse_cli(std::env::args_os()).unwrap_or_else(|e| e.exit());
    let debug = Arc::new(DebugOutput::new(
        Instant::now(),
        Box::new(std::io::stderr()),
    ));
    if args.debug {
        log::set_boxed_logger(Box::new(DebugLogger(debug.clone())))?;
        log::set_max_level(log::LevelFilter::Trace);
    }

    let device = device(args.cpu)?;
    if args.debug {
        debug_log!(debug, "device={device:?}");
    }

    let api = HFClientSync::new()?;
    let (owner, name) = split_id(&args.model_id);
    let repo = api.model(owner, name);

    if args.debug {
        debug_log!(debug, "fetching config from {}", args.model_id);
    }
    let (_, config_path) = hub_file(&repo, &["config.json"]).context("loading config.json")?;
    if args.debug {
        debug_log!(debug, "config loaded from {}", config_path.display());
    }
    let config = parse_config(&std::fs::read_to_string(&config_path)?)?;

    if args.debug {
        debug_log!(debug, "fetching model weights from {}", args.model_id);
    }
    const INDEX: &str = "model.safetensors.index.json";
    let (name, path) = hub_file(&repo, &[INDEX, "model.safetensors"])
        .context("loading model.safetensors or its shard index")?;
    let safetensors_files = if name == INDEX {
        hub_load_safetensors(&repo, &path)?
    } else {
        vec![path]
    };
    if args.debug {
        let total_bytes: u64 = safetensors_files
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum();
        debug_log!(
            debug,
            "{} weight file(s), {:.1} MB total",
            safetensors_files.len(),
            total_bytes as f64 / 1_048_576.0
        );
    }

    if args.debug {
        debug_log!(debug, "loading model into memory");
    }
    // SAFETY: The safetensors files are downloaded from HuggingFace Hub and are not
    // modified while memory-mapped. The mmap lifetime is tied to the VarBuilder.
    let vb = unsafe {
        if cfg!(unix) && device.is_cpu() && !args.mmap {
            load_safetensors(&safetensors_files, &device)?
        } else {
            VarBuilder::from_mmaped_safetensors(&safetensors_files, DType::F32, &device)?
        }
    };
    let model = from_config_value(config, vb)?;
    if args.debug {
        debug_log!(debug, "model loaded successfully");
    }

    if let Err(msg) = validate_beam(model.architecture(), args.beam.as_ref()) {
        Args::command()
            .error(clap::error::ErrorKind::ArgumentConflict, msg)
            .exit();
    }
    let decoding_config = DecodingConfig {
        decoding: match &args.beam {
            Some(beam) => Decoding::Beam(beam.clone()),
            None => Decoding::Greedy(Greedy),
        },
        ..DecodingConfig::default()
    };

    if !matches!(mode, Mode::Stream(_))
        && let Ok(meta) = std::fs::metadata(&args.input)
    {
        let size_mb = meta.len() as f64 / 1_048_576.0;
        if size_mb > 100.0 {
            eprintln!(
                "Warning: input file is {size_mb:.0} MB. \
                 Consider --stream for large files to reduce memory usage."
            );
        }
    }

    let undecodable = if args.skip_bad_packets {
        UndecodablePackets::ReplaceWithSilence
    } else {
        UndecodablePackets::Fail
    };
    if args.debug {
        debug_log!(debug, "starting transcription of {}", args.input.display());
    }
    let result = match mode {
        Mode::Stream(chunking) => {
            if args.debug {
                debug_log!(
                    debug,
                    "streaming mode: policy={:?} chunk={:.1}s overlap={:.1}s",
                    args.stream_policy(),
                    chunking.chunk_secs(),
                    chunking.overlap_secs()
                );
            }
            let progressive = matches!(args.format, OutputFormat::Text) && !args.timestamps;
            let transcribe = || {
                let mut text = ProgressiveText::new(std::io::stdout());
                let result = model.transcribe_file_streaming(
                    &args.input,
                    &decoding_config,
                    chunking,
                    undecodable,
                    |progress| {
                        if progressive {
                            text.print(&progress).map_err(candle::Error::wrap)?;
                        }
                        if args.debug && !progress.done {
                            debug_log!(
                                debug,
                                "streamed {:.1}s, tokens={}",
                                progress.processed_secs,
                                progress.total_tokens
                            );
                        }
                        Ok(())
                    },
                );
                if result.is_err() {
                    // Best effort: the transcription error is the one to report.
                    _ = text.end_line();
                }
                result
            };
            // Debug lines would land in the middle of the transcript line.
            if progressive {
                debug.hold_during(transcribe)?
            } else {
                transcribe()?
            }
        }
        Mode::Chunked(chunking) => {
            model.transcribe(&args.input, &decoding_config, Some(chunking), undecodable)?
        }
        Mode::Whole => model.transcribe(&args.input, &decoding_config, None, undecodable)?,
    };
    if result.replaced_packets() > 0 {
        eprintln!(
            "Warning: replaced {} undecodable audio packet(s) with silence.",
            result.replaced_packets()
        );
    }

    if args.debug {
        debug_log!(debug, "transcription complete");
        if args.stream {
            debug_log!(
                debug,
                "recovery_attempts={} unresolved_gaps={}",
                result.recovery_attempts(),
                result.unresolved_gaps()
            );
        }
        let token_count = result.iter_tokens().count();
        debug_log!(
            debug,
            "text_len={} tokens={} sentences={}",
            result.text().len(),
            token_count,
            result.sentences().len()
        );
        for (i, tok) in result.iter_tokens().take(20).enumerate() {
            debug_log!(
                debug,
                "tok[{i}] id={} text={:?} start={:.3} dur={:.3} conf={:.3}",
                tok.id(),
                tok.text(),
                tok.start(),
                tok.duration(),
                tok.confidence()
            );
        }
        if token_count > 20 {
            debug_log!(debug, "... ({} more tokens)", token_count - 20);
        }
    }

    let skip_print = args.stream && matches!(args.format, OutputFormat::Text) && !args.timestamps;
    if !skip_print {
        print_output(&args, &device, &result)?;
    }
    if args.debug {
        debug_log!(debug, "done");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn cached_weights_skip_remote_index_lookup() {
        let names = ["index", "single"];
        for cached in names {
            let (found, _) = first_available(&names, false, |name, local| {
                assert!(local, "unexpected Hub request for {name}");
                anyhow::ensure!(name == cached, "not cached");
                Ok(PathBuf::from(name))
            })
            .unwrap();
            assert_eq!(found, cached);
        }
    }

    #[test]
    fn empty_cache_respects_offline_setting_and_index_preference() {
        for offline in [true, false] {
            let result = first_available(&["index", "single"], offline, |name, local| {
                assert!(local || !offline);
                anyhow::ensure!(!local, "empty cache");
                Ok(PathBuf::from(name))
            });
            if offline {
                assert!(result.unwrap_err().to_string().contains("empty cache"));
            } else {
                assert_eq!(result.unwrap().0, "index");
            }
        }
    }

    #[test]
    fn index_groups_tensors_by_relative_shard_path() {
        let index = json!({"weight_map": {
            "z": "second.safetensors",
            "a": "nested/first.safetensors",
            "b": "nested/first.safetensors",
        }});
        assert_eq!(
            weight_shards(&index).unwrap(),
            BTreeMap::from([
                ("nested/first.safetensors", vec!["a", "b"]),
                ("second.safetensors", vec!["z"]),
            ])
        );
    }

    #[test]
    fn index_rejects_empty_or_malformed_weight_maps() {
        for index in [
            json!({}),
            json!({"weight_map": {}}),
            json!({"weight_map": []}),
            json!({"weight_map": {"": "file.safetensors"}}),
            json!({"weight_map": {"x": "file.safetensors", "y": null}}),
        ] {
            assert!(weight_shards(&index).is_err(), "accepted {index}");
        }
    }

    #[test]
    fn index_rejects_unsafe_shard_paths() {
        for path in [
            "",
            " ",
            "/file",
            "./file",
            "shards/../file",
            "shards//file",
            "shards/",
            r"..\file",
            "C:/file",
            "%2e%2e/file",
            "file?query",
            "file#fragment",
            "file\0",
        ] {
            let index = json!({"weight_map": {"x": "file.safetensors", "y": path}});
            assert!(weight_shards(&index).is_err(), "accepted {path:?}");
        }
    }

    #[test]
    fn stream_window_always_advances() {
        // Chunks <= 15 s used to get overlap == chunk and loop forever.
        for secs in [0.1, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0, 600.0] {
            let (chunk, overlap) = stream_window(secs);
            assert!(
                Chunking::new(chunk, overlap).is_ok(),
                "stream_chunk_secs={secs} gave zero advance"
            );
        }
    }

    #[test]
    fn beam_size_must_be_at_least_one() {
        let args = |beam: &str| {
            Args::try_parse_from(["parakeet", "--input", "a.wav", "--beam-size", beam])
        };
        assert_eq!(args("3").unwrap().beam.unwrap().beam_size(), 3);
        let err = args("0").unwrap_err().to_string();
        assert!(err.contains("beam size must be at least 1"), "{err}");
    }

    #[test]
    fn beam_search_needs_a_tdt_model() {
        let beam = Beam::default();
        for architecture in [Architecture::Tdt, Architecture::TdtCtc] {
            assert_eq!(validate_beam(architecture, Some(&beam)), Ok(()));
        }
        for architecture in [Architecture::Rnnt, Architecture::Ctc] {
            assert_eq!(validate_beam(architecture, None), Ok(()));
            let err = validate_beam(architecture, Some(&beam)).unwrap_err();
            assert!(
                err.contains("--beam-size needs a TDT or TDT-CTC model"),
                "{err}"
            );
        }
    }

    fn progress<'a>(tokens: &'a [AlignedToken], total: usize, done: bool) -> ChunkProgress<'a> {
        ChunkProgress {
            processed_secs: 0.0,
            new_tokens: tokens,
            total_tokens: total,
            done,
        }
    }

    #[test]
    fn progressive_output_prints_tokens_then_one_newline() {
        let token = |id, text: &str| AlignedToken::new(id, text.to_string(), 0.0, 0.1, 1.0);
        let tokens = [token(1, " hi"), token(2, " there")];
        let mut text = ProgressiveText::new(Vec::new());
        text.print(&progress(&tokens, 2, false)).unwrap();
        // Every token was printed before the end of input.
        text.print(&progress(&[], 2, true)).unwrap();
        assert_eq!(String::from_utf8(text.out).unwrap(), " hi there\n");
    }

    #[test]
    fn progressive_output_is_empty_without_tokens() {
        let mut text = ProgressiveText::new(Vec::new());
        text.print(&progress(&[], 0, false)).unwrap();
        text.print(&progress(&[], 0, true)).unwrap();
        text.end_line().unwrap();
        assert!(text.out.is_empty());
    }

    #[test]
    fn progressive_output_ends_a_line_cut_short() {
        // When transcription fails mid-stream, the held debug lines used to
        // continue the unfinished transcript line.
        let token = AlignedToken::new(1, " hi".to_string(), 0.0, 0.1, 1.0);
        let tokens = [token];
        let mut text = ProgressiveText::new(Vec::new());
        text.print(&progress(&tokens, 1, false)).unwrap();
        text.end_line().unwrap();
        text.end_line().unwrap();
        assert_eq!(String::from_utf8(text.out).unwrap(), " hi\n");
    }

    #[test]
    fn progressive_output_reports_write_errors() {
        struct Full;
        impl std::io::Write for Full {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let token = AlignedToken::new(1, " hi".to_string(), 0.0, 0.1, 1.0);
        let tokens = [token];
        assert!(
            ProgressiveText::new(Full)
                .print(&progress(&tokens, 1, false))
                .is_err()
        );
    }

    #[test]
    fn stream_window_overlap_rule() {
        assert_eq!(stream_window(1.0), (5.0, 2.5));
        assert_eq!(stream_window(10.0), (10.0, 5.0));
        assert_eq!(stream_window(30.0), (30.0, 15.0));
        assert_eq!(stream_window(60.0), (60.0, 15.0));
    }

    fn parse(extra: &[&str]) -> Result<Mode, String> {
        let mut argv = vec!["parakeet", "--input", "a.wav"];
        argv.extend_from_slice(extra);
        parse_cli(argv)
            .map(|(_, mode)| mode)
            .map_err(|e| e.to_string())
    }

    fn chunking(chunk: f64, overlap: f64) -> Chunking {
        Chunking::new(chunk, overlap).unwrap()
    }

    #[test]
    fn cli_builds_validated_chunking() {
        assert_eq!(parse(&[]), Ok(Mode::Whole));
        assert_eq!(
            parse(&["--chunk-duration", "30"]),
            Ok(Mode::Chunked(chunking(30.0, DEFAULT_OVERLAP_SECS)))
        );
        assert_eq!(
            parse(&["--chunk-duration", "10", "--overlap-duration", "2"]),
            Ok(Mode::Chunked(chunking(10.0, 2.0)))
        );
        assert_eq!(
            parse(&["--chunk-duration", "10", "--overlap-duration", "0"]),
            Ok(Mode::Chunked(chunking(10.0, 0.0)))
        );
        assert_eq!(
            parse(&["--stream", "--stream-policy", "fixed"]),
            Ok(Mode::Stream(chunking(30.0, 15.0)))
        );
        assert_eq!(
            parse(&["--stream", "--stream-chunk-secs", "10"]),
            Ok(Mode::Stream(chunking(10.0, 5.0)))
        );
    }

    #[test]
    fn streaming_recovers_by_default_only_for_the_tested_profile() {
        let fixed = chunking(30.0, 15.0);
        assert_eq!(
            parse(&["--cpu", "--stream"]),
            Ok(Mode::Stream(fixed.with_recovery()))
        );
        for extra in [
            ["--stream-policy", "fixed"],
            ["--model-id", "other/checkpoint"],
            ["--beam-size", "4"],
        ] {
            assert_eq!(
                parse(&["--cpu", "--stream", extra[0], extra[1]]),
                Ok(Mode::Stream(fixed))
            );
        }
        assert_eq!(
            parse(&[
                "--stream",
                "--model-id",
                "other/checkpoint",
                "--stream-policy",
                "recover"
            ]),
            Ok(Mode::Stream(fixed.with_recovery()))
        );
    }

    #[test]
    fn stream_policy_requires_stream_and_keeps_the_selected_window() {
        let window = chunking(10.0, 5.0);
        for (name, expected) in [
            ("fixed", window),
            ("recover", window.with_recovery()),
            ("pauses", window.with_pause_splitting()),
        ] {
            assert!(parse(&["--stream-policy", name]).is_err());
            assert_eq!(
                parse(&[
                    "--stream",
                    "--stream-chunk-secs",
                    "10",
                    "--stream-policy",
                    name
                ]),
                Ok(Mode::Stream(expected))
            );
        }
        assert!(parse(&["--stream", "--stream-policy", "bad"]).is_err());
    }

    #[test]
    fn mmap_is_opt_in_and_independent_of_streaming() {
        let args = ["parakeet", "--input", "a.wav"];
        assert!(!parse_cli(args).unwrap().0.mmap);
        let (args, mode) = parse_cli(args.into_iter().chain(["--mmap"])).unwrap();
        assert!(args.mmap);
        assert_eq!(mode, Mode::Whole);
    }

    #[test]
    fn overlap_without_chunk_duration_is_an_error() {
        // It used to be accepted and ignored.
        let err = parse(&["--overlap-duration", "5"]).unwrap_err();
        assert!(
            err.contains("--overlap-duration needs --chunk-duration"),
            "{err}"
        );
        // --stream documents that it ignores --overlap-duration.
        assert_eq!(
            parse(&["--cpu", "--stream", "--overlap-duration", "5"]),
            Ok(Mode::Stream(chunking(30.0, 15.0).with_recovery()))
        );
    }

    #[test]
    fn cli_rejects_overlap_not_shorter_than_chunk() {
        // The default 15 s overlap with --chunk-duration 10 used to hang.
        for extra in [
            &["--chunk-duration", "10"][..],
            &["--chunk-duration", "15", "--overlap-duration", "15"],
        ] {
            let err = parse(extra).unwrap_err();
            assert!(err.contains("must be shorter than chunk duration"), "{err}");
        }
    }

    #[test]
    fn cli_rejects_bad_durations() {
        for extra in [
            &["--chunk-duration", "0"][..],
            &["--chunk-duration", "-5"],
            &["--chunk-duration", "NaN"],
            &["--chunk-duration", "inf"],
            &["--chunk-duration", "x"],
            &["--chunk-duration", "30", "--overlap-duration", "-1"],
            &["--chunk-duration", "30", "--overlap-duration", "NaN"],
            &["--stream-chunk-secs", "inf"],
            &["--stream-chunk-secs", "0"],
            &["--stream", "--chunk-duration", "30"],
        ] {
            assert!(parse(extra).is_err(), "{extra:?} was accepted");
        }
    }

    /// A writer whose bytes the test can read while a `DebugOutput` owns it.
    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl SharedBuf {
        /// The written lines with their `[  0.000s] ` time prefix removed.
        fn lines(&self) -> Vec<String> {
            String::from_utf8(self.0.lock().unwrap().clone())
                .unwrap()
                .lines()
                .map(|l| l.split_once("s] ").unwrap().1.to_string())
                .collect()
        }
    }

    #[test]
    fn debug_lines_wait_until_the_streamed_transcript_ends() {
        // `--stream --debug` used to write debug lines in the middle of the
        // transcript line.
        let buf = SharedBuf::default();
        let debug = Arc::new(DebugOutput::new(Instant::now(), Box::new(buf.clone())));
        let logger = DebugLogger(debug.clone());
        debug_log!(debug, "before");
        assert_eq!(buf.lines(), ["before"]);
        let result: Result<(), &str> = debug.hold_during(|| {
            debug_log!(debug, "streamed 30.0s");
            log::Log::log(
                &logger,
                &log::Record::builder()
                    .target("parakeet_candle_rs::parakeet::tdt")
                    .args(format_args!("decoder step"))
                    .build(),
            );
            assert_eq!(buf.lines(), ["before"], "held lines were written");
            Err("stream failed")
        });
        assert_eq!(result, Err("stream failed"));
        assert_eq!(buf.lines(), ["before", "streamed 30.0s", "decoder step"]);
        debug_log!(debug, "after");
        assert_eq!(buf.lines().last().unwrap(), "after");
    }

    #[test]
    fn debug_logger_excludes_dependencies_and_window_traces() {
        use log::Log;
        let logger = DebugLogger(Arc::new(DebugOutput::new(
            Instant::now(),
            Box::new(std::io::sink()),
        )));
        let enabled = |target| {
            logger.enabled(
                &log::Metadata::builder()
                    .level(log::Level::Trace)
                    .target(target)
                    .build(),
            )
        };
        assert!(enabled("parakeet_candle_rs::parakeet::tdt"));
        assert!(!enabled("parakeet_candle_rs::parakeet::chunking"));
        assert!(!enabled("hf_hub"));
        assert!(!enabled("reqwest::connect"));
    }
}
