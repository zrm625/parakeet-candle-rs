#[cfg(feature = "accelerate")]
extern crate accelerate_src;

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{CommandFactory, Parser};
use hf_hub::{HFClientSync, HFRepositorySync, RepoTypeModel, split_id};
use parakeet_candle_rs::parakeet::{
    AlignedResult, AlignedSentence, AlignedToken, Architecture, Beam, ChunkProgress, Chunking,
    Decoding, DecodingConfig, Greedy, ParakeetModel, from_config_value, get_logmel, load_audio,
    parse_config,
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
    match (architecture, beam) {
        (Architecture::Tdt | Architecture::TdtCtc, _) | (_, None) => Ok(()),
        (architecture, Some(_)) => Err(format!(
            "--beam-size needs a TDT or TDT-CTC model, but the model is {architecture:?}"
        )),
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

/// Prints this crate's log records to stderr, timed from `start`.
///
/// The library logs decoder internals through the `log` crate; `--debug`
/// installs this logger so that they stay visible. Records from
/// dependencies such as `hf-hub` are dropped.
struct StderrLogger {
    start: Instant,
}

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.target().starts_with(env!("CARGO_CRATE_NAME"))
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            eprintln!(
                "[{:>6.3}s] {}",
                self.start.elapsed().as_secs_f64(),
                record.args()
            );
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

fn print_debug_features(model: &ParakeetModel, input: &Path) -> Result<()> {
    let pre = model.preprocessor_config().clone();
    let audio = load_audio(input, pre.sample_rate())?;
    let audio_secs = audio.len() as f64 / pre.sample_rate() as f64;
    eprintln!(
        "debug: audio_len={} samples secs={audio_secs:.2} sr={}",
        audio.len(),
        pre.sample_rate()
    );
    let mel = get_logmel(&audio, &pre, model.device())?;
    let (mb, mt, mf) = mel.dims3()?;
    eprintln!("debug: mel dims=({mb},{mt},{mf})");
    let (features, lengths) = model.encode(&mel)?;
    let (fb, ft, ff) = features.dims3()?;
    let lengths_vec = lengths.to_vec1::<i64>()?;
    eprintln!("debug: features dims=({fb},{ft},{ff}) lengths={lengths_vec:?}");
    Ok(())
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
    ($start:expr, $($arg:tt)*) => {{
        let elapsed = $start.elapsed();
        eprintln!(
            "[{:>6.3}s] {}",
            elapsed.as_secs_f64(),
            format!($($arg)*)
        );
    }};
}

/// Prints `--stream` text as tokens become stable, then a newline if any
/// token was merged.
fn print_progressive(
    progress: &ChunkProgress<'_>,
    out: &mut impl std::io::Write,
) -> std::io::Result<()> {
    for token in progress.new_tokens {
        write!(out, "{}", token.text())?;
    }
    if !progress.new_tokens.is_empty() {
        out.flush()?;
    }
    if progress.done && progress.total_tokens > 0 {
        writeln!(out)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let (args, mode) = parse_cli(std::env::args_os()).unwrap_or_else(|e| e.exit());
    let t0 = Instant::now();
    if args.debug {
        log::set_boxed_logger(Box::new(StderrLogger { start: t0 }))?;
        log::set_max_level(log::LevelFilter::Trace);
    }

    let device = device(args.cpu)?;
    if args.debug {
        debug_log!(t0, "device={device:?}");
    }

    let api = HFClientSync::new()?;
    let (owner, name) = split_id(&args.model_id);
    let repo = api.model(owner, name);

    if args.debug {
        debug_log!(t0, "fetching config from {}", args.model_id);
    }
    let config_path = hub_file(&repo, "config.json").context("loading config.json")?;
    if args.debug {
        debug_log!(t0, "config loaded from {}", config_path.display());
    }
    let config = parse_config(&std::fs::read_to_string(&config_path)?)?;

    if args.debug {
        debug_log!(t0, "fetching model weights from {}", args.model_id);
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
            t0,
            "{} weight file(s), {:.1} MB total",
            safetensors_files.len(),
            total_bytes as f64 / 1_048_576.0
        );
    }

    if args.debug {
        debug_log!(t0, "loading model into memory");
    }
    // SAFETY: The safetensors files are downloaded from HuggingFace Hub and are not
    // modified while memory-mapped. The mmap lifetime is tied to the VarBuilder.
    let vb =
        unsafe { VarBuilder::from_mmaped_safetensors(&safetensors_files, DType::F32, &device)? };
    let model = from_config_value(config, vb)?;
    if args.debug {
        debug_log!(t0, "model loaded successfully");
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

    // The other modes exist to avoid encoding the whole file at once.
    if args.debug && mode == Mode::Whole {
        print_debug_features(&model, &args.input)?;
    }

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

    if args.debug {
        debug_log!(t0, "starting transcription of {}", args.input.display());
    }
    let result = match mode {
        Mode::Stream(chunking) => {
            if args.debug {
                debug_log!(
                    t0,
                    "streaming mode: chunk={:.1}s overlap={:.1}s",
                    chunking.chunk_secs(),
                    chunking.overlap_secs()
                );
            }
            let progressive = matches!(args.format, OutputFormat::Text) && !args.timestamps;
            let mut stdout = std::io::stdout();
            model.transcribe_file_streaming(
                &args.input,
                &decoding_config,
                chunking,
                |progress| {
                    if progressive {
                        print_progressive(&progress, &mut stdout).map_err(candle::Error::wrap)?;
                    }
                    if args.debug && !progress.done {
                        debug_log!(
                            t0,
                            "streamed {:.1}s, tokens={}",
                            progress.processed_secs,
                            progress.total_tokens
                        );
                    }
                    Ok(())
                },
            )?
        }
        Mode::Chunked(chunking) => {
            model.transcribe(&args.input, &decoding_config, Some(chunking))?
        }
        Mode::Whole => model.transcribe(&args.input, &decoding_config, None)?,
    };

    if args.debug {
        debug_log!(t0, "transcription complete");
        let token_count = result.iter_tokens().count();
        debug_log!(
            t0,
            "text_len={} tokens={} sentences={}",
            result.text().len(),
            token_count,
            result.sentences().len()
        );
        for (i, tok) in result.iter_tokens().take(20).enumerate() {
            eprintln!(
                "         tok[{i}] id={} text={:?} start={:.3} dur={:.3} conf={:.3}",
                tok.id(),
                tok.text(),
                tok.start(),
                tok.duration(),
                tok.confidence()
            );
        }
        if token_count > 20 {
            eprintln!("         ... ({} more tokens)", token_count - 20);
        }
    }

    let skip_print = args.stream && matches!(args.format, OutputFormat::Text) && !args.timestamps;
    if !skip_print {
        print_output(&args, &device, &result)?;
    }
    if args.debug {
        debug_log!(t0, "done");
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
        let mut out = Vec::new();
        print_progressive(&progress(&tokens, 2, false), &mut out).unwrap();
        // Every token was printed before the end of input.
        print_progressive(&progress(&[], 2, true), &mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), " hi there\n");
    }

    #[test]
    fn progressive_output_is_empty_without_tokens() {
        let mut out = Vec::new();
        print_progressive(&progress(&[], 0, false), &mut out).unwrap();
        print_progressive(&progress(&[], 0, true), &mut out).unwrap();
        assert!(out.is_empty());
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
        assert!(print_progressive(&progress(&tokens, 1, false), &mut Full).is_err());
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

    #[test]
    fn debug_logger_shows_only_this_crate() {
        use log::Log;
        let logger = StderrLogger {
            start: Instant::now(),
        };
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
