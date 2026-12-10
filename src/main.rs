#[cfg(feature = "accelerate")]
extern crate accelerate_src;

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{CommandFactory, Parser};
use hf_hub::{HFClientSync, HFRepositorySync, RepoTypeModel, split_id};
use parakeet_candle_rs::parakeet::{
    AlignedResult, AlignedSentence, AlignedToken, Architecture, Beam, ChunkProgress, Chunking,
    Decoding, DecodingConfig, Greedy, UndecodablePackets, from_config_value, parse_config,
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

#[derive(Parser, Debug)]
#[command(author, version, about = "Parakeet ASR on Candle", long_about = None)]
struct Args {
    /// Run on CPU rather than GPU.
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Hugging Face model id.
    #[arg(long, default_value = "mlx-community/parakeet-tdt-0.6b-v3")]
    model_id: String,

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

    /// Audio chunk duration in seconds per streaming iteration (minimum 5).
    /// Consecutive chunks overlap by min(15, chunk / 2) seconds; --overlap-duration
    /// does not apply to --stream.
    #[arg(long, default_value_t = 30.0, value_parser = parse_positive_secs)]
    stream_chunk_secs: f64,

    /// Replace audio packets that fail to decode with silence of the same
    /// length, instead of stopping with an error, and report how many were
    /// replaced. Timestamps after a replaced packet stay aligned.
    #[arg(long, default_value_t = false)]
    skip_bad_packets: bool,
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
                Chunking::new(chunk, overlap)
                    .map(Mode::Stream)
                    .map_err(invalid)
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
        metadata.target().starts_with(env!("CARGO_CRATE_NAME"))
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

fn hub_file(repo: &HFRepositorySync<RepoTypeModel>, filename: &str) -> hf_hub::HFResult<PathBuf> {
    repo.download_file()
        .filename(filename)
        .local_files_only(true)
        .send()
        .or_else(|_| repo.download_file().filename(filename).send())
}

fn hub_load_safetensors(
    repo: &HFRepositorySync<RepoTypeModel>,
    json_path: &Path,
) -> Result<Vec<PathBuf>> {
    let reader = File::open(json_path)?;
    let json: serde_json::Value = serde_json::from_reader(reader).map_err(candle::Error::wrap)?;
    let weight_map = match json.get("weight_map") {
        None => anyhow::bail!("no weight map in {json_path:?}"),
        Some(serde_json::Value::Object(map)) => map,
        Some(_) => anyhow::bail!("weight map in {json_path:?} is not an object"),
    };

    let files = weight_map
        .values()
        .filter_map(|value| value.as_str())
        .map(ToOwned::to_owned)
        .collect::<HashSet<_>>();

    files
        .into_iter()
        .map(|file| hub_file(repo, &file).with_context(|| format!("loading weight shard {file}")))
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
    let config_path = hub_file(&repo, "config.json").context("loading config.json")?;
    if args.debug {
        debug_log!(debug, "config loaded from {}", config_path.display());
    }
    let config = parse_config(&std::fs::read_to_string(&config_path)?)?;

    if args.debug {
        debug_log!(debug, "fetching model weights from {}", args.model_id);
    }
    let safetensors_files = match hub_file(&repo, "model.safetensors.index.json") {
        Ok(index_path) => hub_load_safetensors(&repo, &index_path)?,
        Err(_) => vec![hub_file(&repo, "model.safetensors").context("loading model.safetensors")?],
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
    let vb =
        unsafe { VarBuilder::from_mmaped_safetensors(&safetensors_files, DType::F32, &device)? };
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
                    "streaming mode: chunk={:.1}s overlap={:.1}s",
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
        assert_eq!(parse(&["--stream"]), Ok(Mode::Stream(chunking(30.0, 15.0))));
        assert_eq!(
            parse(&["--stream", "--stream-chunk-secs", "10"]),
            Ok(Mode::Stream(chunking(10.0, 5.0)))
        );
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
            parse(&["--stream", "--overlap-duration", "5"]),
            Ok(Mode::Stream(chunking(30.0, 15.0)))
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
    fn debug_logger_shows_only_this_crate() {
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
        assert!(!enabled("hf_hub"));
        assert!(!enabled("reqwest::connect"));
    }
}
