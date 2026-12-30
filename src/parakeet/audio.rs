use audioadapter_buffers::direct::InterleavedSlice;
use candle::{DType, Device, Result, Tensor};
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use rubato::{
    Async, FixedAsync, FixedSync, Indexing, Resampler, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions, CODEC_ID_NULL_AUDIO};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::{Duration, TimeBase, Timestamp};

/// The spectrogram window applied to each frame, as NeMo names it.
///
/// NeMo builds every window with `periodic=False`, so these are the
/// symmetric forms of torch's window functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Window {
    #[serde(alias = "hanning")]
    Hann,
    Hamming,
    Blackman,
    Bartlett,
    /// Rectangular, as `torch.stft` uses without a window. NeMo 3.0.0
    /// accepts this name, but its STFT then fails.
    None,
}

/// How log-mel features are normalized, as NeMo names it. Both use the
/// unbiased standard deviation plus `1e-5`, as NeMo's `normalize_batch`
/// does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Normalize {
    /// Zero mean and unit variance for each mel band over time.
    PerFeature,
    /// Zero mean and unit variance over all bands and frames together.
    AllFeatures,
}

/// How NeMo keeps the log of a zero mel energy finite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum LogZeroGuardType {
    /// `ln(x + guard)`.
    #[default]
    Add,
    /// `ln(max(x, guard))`.
    Clamp,
}

/// NeMo's `log_zero_guard_value`: a number, or the name of a float32
/// constant as torch's `finfo` spells it.
#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
#[serde(untagged)]
enum LogZeroGuardValue {
    Number(f64),
    Named(FloatConstant),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum FloatConstant {
    /// `torch.finfo(torch.float32).tiny`, the smallest normal float32.
    Tiny,
    /// `torch.finfo(torch.float32).eps`.
    Eps,
}

impl Default for LogZeroGuardValue {
    /// NeMo's default, `2**-24`.
    fn default() -> Self {
        Self::Number(2f64.powi(-24))
    }
}

/// The validated log guard applied to each mel energy before the log.
#[derive(Debug, Clone, Copy, PartialEq)]
enum LogGuard {
    Add(f32),
    Clamp(f32),
}

impl LogGuard {
    fn new(kind: LogZeroGuardType, value: LogZeroGuardValue) -> std::result::Result<Self, String> {
        let value = match value {
            LogZeroGuardValue::Number(v) => {
                let guard = v as f32;
                if !(guard > 0.0 && guard.is_finite()) {
                    return Err(format!(
                        "log_zero_guard_value = {v} must be positive and finite in float32"
                    ));
                }
                guard
            }
            LogZeroGuardValue::Named(FloatConstant::Tiny) => f32::MIN_POSITIVE,
            LogZeroGuardValue::Named(FloatConstant::Eps) => f32::EPSILON,
        };
        Ok(match kind {
            LogZeroGuardType::Add => Self::Add(value),
            LogZeroGuardType::Clamp => Self::Clamp(value),
        })
    }

    fn log(self, energy: f32) -> f32 {
        match self {
            Self::Add(guard) => (energy + guard).ln(),
            Self::Clamp(guard) => energy.max(guard).ln(),
        }
    }
}

/// The preprocessor section of a NeMo config, as written.
#[derive(Debug, serde::Deserialize)]
struct RawPreprocessArgs {
    sample_rate: usize,
    normalize: Normalize,
    window_size: f64,
    window_stride: f64,
    window: Window,
    features: usize,
    n_fft: usize,
    #[serde(default = "default_preemph")]
    preemph: Option<f64>,
    #[serde(default = "default_mag_power")]
    mag_power: f64,
    #[serde(default)]
    log_zero_guard_type: LogZeroGuardType,
    #[serde(default)]
    log_zero_guard_value: LogZeroGuardValue,
}

fn default_preemph() -> Option<f64> {
    Some(0.97)
}

fn default_mag_power() -> f64 {
    2.0
}

/// Validated log-mel front-end settings, read from the `preprocessor`
/// section of a NeMo config.
///
/// The only way to build one is to deserialize it, which rejects settings
/// [`get_logmel`] can't honor: unknown `window`, `normalize` or
/// `log_zero_guard_type` names, a window or hop shorter than one sample, a
/// window longer than `n_fft`, and a log guard that isn't positive.
///
/// `dither`, `pad_to` and `pad_value` are accepted and ignored. NeMo applies
/// dither only in training. `pad_to` pads the spectrogram with `pad_value`
/// frames after its valid length, and NeMo's encoder masks every frame past
/// that length, so they don't change a single utterance's output.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(try_from = "RawPreprocessArgs")]
pub struct PreprocessArgs {
    sample_rate: usize,
    normalize: Normalize,
    window: Window,
    features: usize,
    n_fft: usize,
    win_length: usize,
    hop_length: usize,
    preemph: Option<f64>,
    mag_power: f64,
    log_guard: LogGuard,
}

/// Converts a config duration in seconds to whole samples, truncating as
/// NeMo does. The result is at least one sample and fits in `usize`.
fn duration_to_samples(
    name: &str,
    secs: f64,
    sample_rate: usize,
) -> std::result::Result<usize, String> {
    let samples = secs * sample_rate as f64;
    // `usize::MAX as f64` rounds up to 2^64, so `<` excludes saturation.
    if !(samples >= 1.0 && samples < usize::MAX as f64) {
        return Err(format!(
            "{name} = {secs} s is {samples} samples at {sample_rate} Hz; \
             it must be at least one sample and finite"
        ));
    }
    Ok(samples as usize)
}

impl TryFrom<RawPreprocessArgs> for PreprocessArgs {
    type Error = String;

    fn try_from(raw: RawPreprocessArgs) -> std::result::Result<Self, String> {
        if raw.sample_rate == 0 {
            return Err("sample_rate must be > 0".to_string());
        }
        let win_length = duration_to_samples("window_size", raw.window_size, raw.sample_rate)?;
        let hop_length = duration_to_samples("window_stride", raw.window_stride, raw.sample_rate)?;
        if !raw.n_fft.is_power_of_two() {
            return Err(format!(
                "n_fft must be a positive power of 2, got {}",
                raw.n_fft
            ));
        }
        if win_length > raw.n_fft {
            return Err(format!(
                "window length ({win_length}) must not exceed n_fft ({})",
                raw.n_fft
            ));
        }
        if raw.features == 0 {
            return Err("features must be > 0".to_string());
        }
        let log_guard = LogGuard::new(raw.log_zero_guard_type, raw.log_zero_guard_value)?;
        Ok(Self {
            sample_rate: raw.sample_rate,
            normalize: raw.normalize,
            window: raw.window,
            features: raw.features,
            n_fft: raw.n_fft,
            win_length,
            hop_length,
            preemph: raw.preemph,
            mag_power: raw.mag_power,
            log_guard,
        })
    }
}

impl PreprocessArgs {
    /// Audio sample rate in Hz. Always non-zero.
    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Number of mel bands in each frame. Always non-zero.
    pub fn features(&self) -> usize {
        self.features
    }

    /// FFT size in samples. Always a power of two.
    pub fn n_fft(&self) -> usize {
        self.n_fft
    }

    /// Window length in samples. Always non-zero and at most [`Self::n_fft`].
    pub fn win_length(&self) -> usize {
        self.win_length
    }

    /// Hop between frames in samples. Always non-zero.
    pub fn hop_length(&self) -> usize {
        self.hop_length
    }
}

/// Decodes a whole audio file into mono `f32` samples at `sampling_rate`
/// Hz, as [`AudioReader`] does. A file with no audio gives an empty `Vec`.
///
/// A packet that the codec can't decode is an error. To replace such
/// packets with silence instead, open an [`AudioReader`] with
/// [`UndecodablePackets::ReplaceWithSilence`] and call
/// [`read_to_end`](AudioReader::read_to_end).
pub fn load_audio(path: &std::path::Path, sampling_rate: usize) -> Result<Vec<f32>> {
    AudioReader::open(path, sampling_rate, UndecodablePackets::Fail)?.read_to_end()
}

/// What [`AudioReader`] does with a packet that the codec can't decode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UndecodablePackets {
    /// Return an error. Skipping the packet would drop its audio and shift
    /// every later timestamp.
    #[default]
    Fail,
    /// Replace the packet with silence as long as the packet, so that later
    /// timestamps stay aligned, and count it; see
    /// [`AudioReader::replaced_packets`]. A packet is still an error if the
    /// container doesn't give its duration, or if reading it fails for a
    /// reason other than malformed data, such as an I/O error.
    ReplaceWithSilence,
}

/// The longest packet, in seconds, that [`AudioReader`] replaces with
/// silence. Real packets are far shorter, so a longer duration is itself
/// damage, and allocating it could exhaust memory.
const MAX_REPLACED_PACKET_SECS: usize = 10;

/// The number of frames at `sample_rate` of silence for a packet that
/// failed to decode, which starts at `pts` and lasts `dur` ticks of
/// `time_base`.
///
/// The silence ends where the next packet starts, at `next_pts`, when that
/// is within one tick of `pts + dur` or `dur` is unknown (zero), and after
/// `dur` otherwise. Containers can round each duration down to whole ticks
/// (Matroska does), while timestamps are each rounded once, so ending at the
/// next timestamp keeps a run of replaced packets as long as the audio it
/// stands for. Both ends are rounded to the
/// nearest frame. `None` if the length is unknown (no later `next_pts` and a
/// zero `dur`) or longer than [`MAX_REPLACED_PACKET_SECS`].
fn silence_frames(
    pts: Timestamp,
    dur: Duration,
    next_pts: Option<Timestamp>,
    time_base: TimeBase,
    sample_rate: usize,
) -> Option<usize> {
    let start = i128::from(pts.get());
    let declared = (dur.get() > 0).then(|| start + i128::from(dur.get()));
    let end = match (next_pts.map(|next| i128::from(next.get())), declared) {
        // Within a tick of the declared end, the next timestamp is the more
        // precise end. Further away, the timestamps jump, and decoded audio
        // doesn't follow such jumps either.
        (Some(next), Some(declared)) if next > start && (next - declared).abs() <= 1 => next,
        (_, Some(declared)) => declared,
        (Some(next), None) if next > start => next,
        (_, None) => return None,
    };
    let numer = i128::from(time_base.numer.get()) * i128::try_from(sample_rate).ok()?;
    let denom = i128::from(time_base.denom.get());
    let to_frame = |ticks: i128| (2 * ticks * numer + denom).div_euclid(2 * denom);
    let frames = to_frame(end) - to_frame(start);
    let max = i128::try_from(MAX_REPLACED_PACKET_SECS * sample_rate).ok()?;
    usize::try_from(frames).ok().filter(|_| frames <= max)
}

/// A packet that failed to decode, waiting for the next packet's start time
/// to end its silence; see [`silence_frames`].
struct UndecodedPacket {
    pts: Timestamp,
    dur: Duration,
    time_base: TimeBase,
    error: SymphoniaError,
}

const RESAMPLE_CHUNK_SIZE: usize = 1024;

/// Minimum FFT block on each side, in frames. rubato's FFT resampler builds
/// its anti-aliasing filter on the smaller block (the output when
/// downsampling, the input when upsampling), so a short block rolls off well
/// below Nyquist. 512 frames keeps the response flat to 94% of the lower
/// Nyquist frequency: 7.5 kHz at a 16 kHz target, which covers the top of
/// Parakeet's mel filterbank.
const MIN_FFT_BLOCK: usize = 512;

/// Largest FFT block allowed on either side. Rate pairs with no useful common
/// divisor (for example 44,101 Hz) would need huge blocks, so they use sinc
/// interpolation, which works for any ratio.
const MAX_FFT_BLOCK: usize = 16_384;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// FFT block sizes `(input, output)` for a rate pair, or `None` if the pair
/// needs blocks larger than [`MAX_FFT_BLOCK`]. Both sizes are at least
/// [`MIN_FFT_BLOCK`] and even, since an odd block makes rubato's reported
/// delay off by a fraction of a sample. Rates must be non-zero.
fn fft_block_sizes(source_sr: usize, target_sr: usize) -> Option<(usize, usize)> {
    let g = gcd(source_sr, target_sr);
    let (min_in, min_out) = (source_sr / g, target_sr / g);
    let mut blocks = MIN_FFT_BLOCK
        .div_ceil(min_in)
        .max(MIN_FFT_BLOCK.div_ceil(min_out));
    if (blocks * min_in) % 2 == 1 || (blocks * min_out) % 2 == 1 {
        blocks *= 2;
    }
    let (fft_in, fft_out) = (blocks.checked_mul(min_in)?, blocks.checked_mul(min_out)?);
    (fft_in <= MAX_FFT_BLOCK && fft_out <= MAX_FFT_BLOCK).then_some((fft_in, fft_out))
}

fn make_resampler(
    source_sr: usize,
    target_sr: usize,
) -> std::result::Result<Box<dyn Resampler<f32>>, String> {
    if source_sr == 0 || target_sr == 0 {
        return Err(format!(
            "invalid sample rates: {source_sr} Hz -> {target_sr} Hz"
        ));
    }
    let resampler: Box<dyn Resampler<f32>> = match fft_block_sizes(source_sr, target_sr) {
        // One sub-chunk of exactly `fft_in` frames makes rubato use these sizes.
        Some((fft_in, _)) => Box::new(
            rubato::Fft::new_custom(
                source_sr,
                target_sr,
                fft_in,
                1,
                1,
                WindowFunction::BlackmanHarris2,
                FixedSync::Input,
            )
            .map_err(|e| format!("resampler creation failed: {e}"))?,
        ),
        None => Box::new(sinc_resampler(source_sr, target_sr)?),
    };
    Ok(resampler)
}

fn sinc_resampler(source_sr: usize, target_sr: usize) -> std::result::Result<Async<f32>, String> {
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: Some(0.95),
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    Async::new_sinc(
        target_sr as f64 / source_sr as f64,
        2.0,
        &params,
        RESAMPLE_CHUNK_SIZE,
        1,
        FixedAsync::Input,
    )
    .map_err(|e| format!("resampler creation failed: {e}"))
}

/// Mono resampler fed incrementally. Output is aligned with the input: the
/// resampler's startup delay is dropped, and after [`finish`](Self::finish)
/// the total output length is `ceil(input_len * ratio)`.
struct StreamResampler {
    resampler: Box<dyn Resampler<f32>>,
    source_sr: usize,
    target_sr: usize,
    pending: Vec<f32>,
    scratch: Vec<f32>,
    delay_left: usize,
    input_len: usize,
    output_len: usize,
}

impl StreamResampler {
    fn new(source_sr: usize, target_sr: usize) -> Result<Self> {
        let resampler = make_resampler(source_sr, target_sr).map_err(candle::Error::Msg)?;
        Ok(Self {
            delay_left: resampler.output_delay(),
            scratch: vec![0.0; resampler.output_frames_max()],
            resampler,
            source_sr,
            target_sr,
            pending: Vec::new(),
            input_len: 0,
            output_len: 0,
        })
    }

    /// Resample every complete input chunk now available.
    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.pending.extend_from_slice(input);
        self.input_len += input.len();
        let mut consumed = 0;
        while self.pending.len() - consumed >= self.resampler.input_frames_next() {
            let frames = self.resampler.input_frames_next();
            consumed += self.process(consumed, frames, None, out)?;
        }
        self.pending.drain(..consumed);
        Ok(())
    }

    /// Resample the remaining input, then feed silence until the delayed tail
    /// has been emitted.
    fn finish(&mut self, out: &mut Vec<f32>) -> Result<()> {
        let rest = self.pending.len();
        if rest > 0 {
            self.process(0, rest, Some(rest), out)?;
            self.pending.clear();
        }
        while self.output_len < self.expected_output_len() {
            self.process(0, 0, Some(0), out)?;
        }
        Ok(())
    }

    fn expected_output_len(&self) -> usize {
        let len =
            (self.input_len as u128 * self.target_sr as u128).div_ceil(self.source_sr as u128);
        len as usize
    }

    /// Run one resampler call on `pending[offset..offset + frames]`. Returns
    /// the number of input frames consumed.
    fn process(
        &mut self,
        offset: usize,
        frames: usize,
        partial_len: Option<usize>,
        out: &mut Vec<f32>,
    ) -> Result<usize> {
        let input = &self.pending[offset..offset + frames];
        let input = InterleavedSlice::new(input, 1, frames).map_err(candle::Error::wrap)?;
        let out_frames = self.scratch.len();
        let mut output = InterleavedSlice::new_mut(&mut self.scratch, 1, out_frames)
            .map_err(candle::Error::wrap)?;
        let indexing = Indexing {
            partial_len,
            ..Default::default()
        };
        let (consumed, produced) = self
            .resampler
            .process_into_buffer(&input, &mut output, Some(&indexing))
            .map_err(|e| candle::Error::Msg(format!("resampling failed: {e}")))?;

        let skip = self.delay_left.min(produced);
        self.delay_left -= skip;
        let keep = (produced - skip).min(self.expected_output_len() - self.output_len);
        out.extend_from_slice(&self.scratch[skip..skip + keep]);
        self.output_len += keep;
        Ok(consumed)
    }
}

/// Incremental audio file reader that decodes and resamples audio in chunks
/// without loading the entire file into memory.
///
/// It reads the first audio track, mixes its channels down to mono by
/// averaging them, and resamples to the target rate, so its output is what
/// [`get_logmel`] and [`StreamingParakeet::add_audio`] expect.
///
/// A packet that the codec can't decode is handled as the
/// [`UndecodablePackets`] given to [`open`](Self::open) says: by default it
/// is an error, not skipped, because skipping it would drop its audio and
/// shift every later timestamp.
///
/// [`StreamingParakeet::add_audio`]: crate::parakeet::StreamingParakeet::add_audio
pub struct AudioReader {
    reader: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
    track_id: u32,
    /// The track's time base, which packet durations are counted in.
    time_base: Option<TimeBase>,
    source_sr: usize,
    target_sr: usize,
    undecodable: UndecodablePackets,
    /// The last packet that failed to decode, until its silence is added.
    undecoded: Option<UndecodedPacket>,
    replaced_packets: usize,
    resampler: Option<StreamResampler>,
    mono_buffer: Vec<f32>,
    output_buffer: Vec<f32>,
    sample_buf: Vec<f32>,
    finished: bool,
    total_samples_read: usize,
}

impl AudioReader {
    /// Opens `path` to read its first audio track at `target_sr` Hz,
    /// handling packets that fail to decode as `undecodable` says.
    pub fn open(
        path: &std::path::Path,
        target_sr: usize,
        undecodable: UndecodablePackets,
    ) -> Result<Self> {
        if !path.exists() {
            return Err(candle::Error::Msg(format!(
                "audio file not found: {}",
                path.display()
            )));
        }

        let file = std::fs::File::open(path)
            .map_err(|e| candle::Error::Msg(format!("failed to open audio file: {e}")))?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());

        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }

        let reader = symphonia::default::get_probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(|e| candle::Error::Msg(format!("unsupported audio format: {e}")))?;

        let (track_id, time_base, codec_params) = reader
            .tracks()
            .iter()
            .filter_map(|track| {
                let params = track.codec_params.as_ref()?.audio()?;
                Some((track.id, track.time_base, params))
            })
            .find(|(_, _, params)| params.codec != CODEC_ID_NULL_AUDIO)
            .ok_or_else(|| candle::Error::Msg("no audio track found".to_string()))?;
        let source_sr = codec_params
            .sample_rate
            .ok_or_else(|| candle::Error::Msg("unknown sample rate".to_string()))?
            as usize;

        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(codec_params, &AudioDecoderOptions::default())
            .map_err(|e| candle::Error::Msg(format!("unsupported codec: {e}")))?;

        let resampler = if source_sr != target_sr {
            Some(StreamResampler::new(source_sr, target_sr)?)
        } else {
            None
        };

        Ok(Self {
            reader,
            decoder,
            track_id,
            time_base,
            source_sr,
            target_sr,
            undecodable,
            undecoded: None,
            replaced_packets: 0,
            resampler,
            mono_buffer: Vec::new(),
            output_buffer: Vec::new(),
            sample_buf: Vec::new(),
            finished: false,
            total_samples_read: 0,
        })
    }

    /// Reads the next `requested_samples` mono samples at the target rate,
    /// or fewer at the end of the file. Returns an empty `Vec` when all
    /// audio has been consumed.
    pub fn read_chunk(&mut self, requested_samples: usize) -> Result<Vec<f32>> {
        while self.output_buffer.len() < requested_samples && !self.finished {
            self.decode_next_packet()?;
            self.resample_buffered(false)?;
        }

        let n = requested_samples.min(self.output_buffer.len());
        let chunk: Vec<f32> = self.output_buffer.drain(..n).collect();
        self.total_samples_read += chunk.len();
        Ok(chunk)
    }

    /// Reads all remaining audio. A file with no audio gives an empty `Vec`.
    pub fn read_to_end(&mut self) -> Result<Vec<f32>> {
        let mut audio = Vec::new();
        while !self.is_finished() {
            audio.extend(self.read_chunk(16_384)?);
        }
        Ok(audio)
    }

    pub fn is_finished(&self) -> bool {
        self.finished && self.output_buffer.is_empty()
    }

    /// How many packets that failed to decode have been replaced with
    /// silence so far. Always 0 unless the reader was opened with
    /// [`UndecodablePackets::ReplaceWithSilence`].
    pub fn replaced_packets(&self) -> usize {
        self.replaced_packets
    }

    /// Current read position in seconds (based on samples returned so far).
    pub fn position_secs(&self) -> f64 {
        self.total_samples_read as f64 / self.target_sr as f64
    }

    fn decode_next_packet(&mut self) -> Result<()> {
        let packet = match self.reader.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => {
                self.add_silence(None)?;
                self.resample_buffered(true)?;
                self.finished = true;
                return Ok(());
            }
            Err(e) => return Err(candle::Error::Msg(format!("decode error: {e}"))),
        };
        if packet.track_id != self.track_id {
            return Ok(());
        }
        self.add_silence(Some(packet.pts))?;
        let decoded = match self.decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(e @ SymphoniaError::DecodeError(_))
                if self.undecodable == UndecodablePackets::ReplaceWithSilence =>
            {
                let time_base = self.time_base.ok_or_else(|| {
                    candle::Error::Msg(format!(
                        "failed to decode audio packet: {e}; can't replace it with \
                         silence because the track has no time base"
                    ))
                })?;
                self.undecoded = Some(UndecodedPacket {
                    pts: packet.pts,
                    dur: packet.dur,
                    time_base,
                    error: e,
                });
                return Ok(());
            }
            Err(e) => {
                return Err(candle::Error::Msg(format!(
                    "failed to decode audio packet: {e}"
                )));
            }
        };
        decoded.copy_to_vec_interleaved(&mut self.sample_buf);
        let channels = decoded.spec().channels().count();

        if channels == 1 {
            self.mono_buffer.extend_from_slice(&self.sample_buf);
        } else {
            self.mono_buffer.extend(
                self.sample_buf
                    .chunks_exact(channels)
                    .map(|frame| frame.iter().sum::<f32>() / channels as f32),
            );
        }

        Ok(())
    }

    /// Adds the silence for the packet that last failed to decode, if any,
    /// ending it where the next packet starts at `next_pts`.
    fn add_silence(&mut self, next_pts: Option<Timestamp>) -> Result<()> {
        let Some(UndecodedPacket {
            pts,
            dur,
            time_base,
            error,
        }) = self.undecoded.take()
        else {
            return Ok(());
        };
        let frames =
            silence_frames(pts, dur, next_pts, time_base, self.source_sr).ok_or_else(|| {
                candle::Error::Msg(format!(
                    "failed to decode audio packet: {error}; can't replace it with \
                     silence because its duration is unknown or implausible"
                ))
            })?;
        log::warn!(
            "replaced an undecodable audio packet at {:.3}s ({frames} frames) \
             with silence: {error}",
            pts.get() as f64 * f64::from(time_base.numer.get()) / f64::from(time_base.denom.get())
        );
        self.mono_buffer
            .resize(self.mono_buffer.len() + frames, 0.0);
        self.replaced_packets += 1;
        Ok(())
    }

    fn resample_buffered(&mut self, flush: bool) -> Result<()> {
        let Some(resampler) = &mut self.resampler else {
            self.output_buffer.append(&mut self.mono_buffer);
            return Ok(());
        };
        resampler.push(&self.mono_buffer, &mut self.output_buffer)?;
        self.mono_buffer.clear();
        if flush {
            resampler.finish(&mut self.output_buffer)?;
        }
        Ok(())
    }
}

fn hz_to_mel(freq: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if freq < min_log_hz {
        freq / f_sp
    } else {
        min_log_mel + (freq / min_log_hz).ln() / logstep
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if mel < min_log_mel {
        f_sp * mel
    } else {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    }
}

/// Slaney-normalised triangular mel filters, computed like
/// `librosa.filters.mel(norm="slaney", htk=False)`, which NeMo and
/// parakeet-mlx use. Triangle edges sit at exact mel frequencies rather than
/// rounded FFT bins, so narrow low-frequency filters still overlap a bin.
fn mel_filterbank(sr: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let fmin = 0.0;
    let fmax = sr as f64 / 2.0;
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);
    let hz_points: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64))
        .collect();

    let n_fft_bins = n_fft / 2 + 1;
    let mut filters = vec![0f32; n_mels * n_fft_bins];
    for m in 0..n_mels {
        let (left, center, right) = (hz_points[m], hz_points[m + 1], hz_points[m + 2]);
        let enorm = 2.0 / (right - left);
        for k in 0..n_fft_bins {
            let freq = k as f64 * sr as f64 / n_fft as f64;
            let lower = (freq - left) / (center - left);
            let upper = (right - freq) / (right - center);
            filters[m * n_fft_bins + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    filters
}

/// `len` samples of `kind`, as `torch.<kind>_window(len, periodic=False)`
/// computes them for NeMo: in float32, in torch's order of operations, so
/// that rounding matches too. Blackman's endpoints, for example, are
/// -2.98e-8 rather than 0, which matters with a tiny log guard.
fn window_values(kind: Window, len: usize) -> Vec<f32> {
    // Every formula below divides by `len - 1`. torch gives a one-sample
    // window of any kind the value 1.
    if len == 1 {
        return vec![1.0];
    }
    let n = (len - 1) as f64;
    let ramp = |scale: f64| (0..len).map(move |i| i as f32 * scale as f32);
    let cosine = |alpha: f32, beta: f32| -> Vec<f32> {
        ramp(2.0 * std::f64::consts::PI / n)
            .map(|x| x.cos() * -beta + alpha)
            .collect()
    };
    match kind {
        Window::Hann => cosine(0.5, 0.5),
        Window::Hamming => cosine(0.54, 0.46),
        Window::Blackman => ramp(std::f64::consts::PI / n)
            .map(|x| (x * 4.0).cos() * 0.08 - (x * 2.0).cos() * 0.5 + 0.42)
            .collect(),
        // torch reflects the second half as 2 - x.
        Window::Bartlett => ramp(2.0 / n)
            .enumerate()
            .map(|(i, x)| if i > (len - 1) / 2 { 2.0 - x } else { x })
            .collect(),
        Window::None => vec![1.0; len],
    }
}

/// Magnitude of one FFT bin raised to `power`. The `power == 2` case skips the
/// square root.
fn spectral_magnitude(bin: Complex<f32>, power: f64) -> f32 {
    if (power - 2.0).abs() <= f64::EPSILON {
        bin.norm_sqr()
    } else if (power - 1.0).abs() <= f64::EPSILON {
        bin.norm()
    } else {
        bin.norm().powf(power as f32)
    }
}

/// Mean and unbiased standard deviation of `values`, as NeMo's
/// `normalize_batch` computes them. A single value has a standard deviation
/// of 0, where NeMo's `per_feature` also replaces torch's NaN with 0.
fn mean_and_std(values: impl Iterator<Item = f32> + Clone) -> (f32, f32) {
    let (count, sum) = values
        .clone()
        .fold((0usize, 0f64), |(n, s), v| (n + 1, s + v as f64));
    let mean = sum / count.max(1) as f64;
    let sq: f64 = values.map(|v| (v as f64 - mean).powi(2)).sum();
    let std = if count > 1 {
        (sq / (count - 1) as f64).sqrt()
    } else {
        0.0
    };
    (mean as f32, std as f32)
}

/// Computes log-mel features for mono `samples` at `args.sample_rate()`,
/// shaped `(1, frames, features)`, as NeMo's
/// `AudioToMelSpectrogramPreprocessor` does in evaluation mode.
///
/// That is: pre-emphasis; a centred STFT with `n_fft / 2` zeros of padding
/// on each side and the window centred in each `n_fft` frame; the magnitude
/// raised to `mag_power`; Slaney mel filters; the guarded log; and
/// normalization over the valid frames.
///
/// The result has NeMo's valid length, `(len + 2 * (n_fft / 2) - n_fft) /
/// hop` frames, which is `len / hop` for the usual even `n_fft`. NeMo's
/// STFT has one more frame; it fills that frame with `pad_value` and its
/// encoder masks it, so it is left out here. Input shorter than one hop
/// gives zero frames.
///
/// One intended difference: a constant band normalizes to exactly 0. Such a
/// band comes from digital silence, or from a mel filter that covers no FFT
/// bin. NeMo's float32 mean of a constant row is off by a rounding error,
/// which its `1e-5` guard then scales up: about -0.16 for one second of
/// silence and -0.28 for two. That value depends on the length and on
/// torch's summation order, so it is not reproduced.
pub fn get_logmel(samples: &[f32], args: &PreprocessArgs, device: &Device) -> Result<Tensor> {
    let win_length = args.win_length;
    let hop_length = args.hop_length;
    let n_fft = args.n_fft;
    let pad = n_fft / 2;

    // torch.stft(center=True, pad_mode="constant") pads with zeros.
    let mut padded = vec![0f32; samples.len() + 2 * pad];
    let audio = &mut padded[pad..pad + samples.len()];
    audio.copy_from_slice(samples);
    if let Some(preemph) = args.preemph {
        let preemph = preemph as f32;
        for i in (1..audio.len()).rev() {
            audio[i] -= preemph * audio[i - 1];
        }
    }

    let frame_count = (padded.len().saturating_sub(n_fft)) / hop_length;

    // torch.stft centres a window shorter than `n_fft` in the frame.
    let window = window_values(args.window, win_length);
    let window_offset = (n_fft - win_length) / 2;

    let n_fft_bins = n_fft / 2 + 1;
    let filters = mel_filterbank(args.sample_rate, n_fft, args.features);
    // Each filter only covers a few bins, so skip the zeros around them.
    let filters: Vec<(usize, &[f32])> = filters
        .chunks_exact(n_fft_bins)
        .map(|filter| {
            let start = filter.iter().position(|&w| w != 0.0).unwrap_or(0);
            let end = filter.iter().rposition(|&w| w != 0.0).map_or(0, |i| i + 1);
            (start, &filter[start..end.max(start)])
        })
        .collect();

    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n_fft);
    let mut frame_buf = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let mut mags = vec![0f32; n_fft_bins];

    let mut mel = vec![0f32; args.features * frame_count];
    for frame in 0..frame_count {
        let start = frame * hop_length + window_offset;
        let slice = &padded[start..start + win_length];
        frame_buf.fill(0.0);
        for ((dst, &v), &w) in frame_buf[window_offset..]
            .iter_mut()
            .zip(slice)
            .zip(&window)
        {
            *dst = v * w;
        }

        fft.process_with_scratch(&mut frame_buf, &mut spectrum, &mut scratch)
            .map_err(candle::Error::wrap)?;
        for (mag, bin) in mags.iter_mut().zip(&spectrum) {
            *mag = spectral_magnitude(*bin, args.mag_power);
        }

        for (mel_idx, &(start, filter)) in filters.iter().enumerate() {
            let sum: f32 = filter.iter().zip(&mags[start..]).map(|(f, m)| f * m).sum();
            mel[mel_idx * frame_count + frame] = args.log_guard.log(sum);
        }
    }

    // NeMo adds this to the standard deviation so it is never zero.
    const STD_GUARD: f32 = 1e-5;
    match args.normalize {
        Normalize::PerFeature => {
            for band in mel.chunks_mut(frame_count.max(1)) {
                let (mean, std) = mean_and_std(band.iter().copied());
                for v in band {
                    *v = (*v - mean) / (std + STD_GUARD);
                }
            }
        }
        Normalize::AllFeatures => {
            let (mean, std) = mean_and_std(mel.iter().copied());
            for v in &mut mel {
                *v = (*v - mean) / (std + STD_GUARD);
            }
        }
    }

    // shape: (features, frames) -> (frames, features)
    let mut mel_t = vec![0f32; mel.len()];
    for mel_idx in 0..args.features {
        for frame in 0..frame_count {
            mel_t[frame * args.features + mel_idx] = mel[mel_idx * frame_count + frame];
        }
    }

    let mel_tensor = Tensor::from_vec(mel_t, (frame_count, args.features), device)?
        .to_dtype(DType::F32)?
        .unsqueeze(0)?;
    Ok(mel_tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Power spectrum by direct DFT, used as an independent reference.
    fn naive_power_spectrum(signal: &[f32]) -> Vec<f32> {
        let n = signal.len();
        (0..=n / 2)
            .map(|k| {
                let (mut re, mut im) = (0f64, 0f64);
                for (i, &x) in signal.iter().enumerate() {
                    let theta = -2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
                    re += x as f64 * theta.cos();
                    im += x as f64 * theta.sin();
                }
                (re * re + im * im) as f32
            })
            .collect()
    }

    #[test]
    fn realfft_power_matches_naive_dft() {
        let n = 512;
        let signal: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / 16000.0;
                (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 3100.0 * t).cos()
                    + 0.01 * ((i * 7919) % 101) as f32
            })
            .collect();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n);
        let mut input = signal.clone();
        let mut spectrum = fft.make_output_vec();
        fft.process(&mut input, &mut spectrum).unwrap();
        let got: Vec<f32> = spectrum
            .iter()
            .map(|&bin| spectral_magnitude(bin, 2.0))
            .collect();
        let want = naive_power_spectrum(&signal);
        assert_eq!(got.len(), want.len());
        let peak = want.iter().cloned().fold(0f32, f32::max);
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4 * peak, "bin {k}: got {g}, want {w}");
        }
    }

    #[test]
    fn spectral_magnitude_powers() {
        let bin = Complex::new(3.0f32, 4.0);
        assert_eq!(spectral_magnitude(bin, 1.0), 5.0);
        assert_eq!(spectral_magnitude(bin, 2.0), 25.0);
        assert!((spectral_magnitude(bin, 3.0) - 125.0).abs() < 1e-3);
    }

    #[test]
    fn mel_filterbank_shape() {
        let sr = 16000;
        let n_fft = 512;
        let n_mels = 80;
        let filters = mel_filterbank(sr, n_fft, n_mels);
        assert_eq!(filters.len(), n_mels * (n_fft / 2 + 1));
    }

    #[test]
    fn mel_filterbank_non_negative() {
        let filters = mel_filterbank(16000, 512, 80);
        for &v in &filters {
            assert!(v >= 0.0, "filter value = {v}");
        }
    }

    /// With 128 mels on a 512-point FFT (parakeet-tdt-0.6b-v3), the lowest
    /// filters are narrower than one FFT bin. Each must still have weight.
    #[test]
    fn mel_filterbank_has_no_empty_filters() {
        let n_bins = 512 / 2 + 1;
        let filters = mel_filterbank(16000, 512, 128);
        for (m, filter) in filters.chunks(n_bins).enumerate() {
            assert!(filter.iter().any(|&v| v > 0.0), "mel filter {m} is empty");
        }
    }

    #[test]
    fn hz_mel_roundtrip() {
        for &freq in &[0.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0] {
            let mel = hz_to_mel(freq);
            let hz_back = mel_to_hz(mel);
            assert!(
                (hz_back - freq).abs() < 1e-6,
                "roundtrip failed for {freq}: got {hz_back}"
            );
        }
    }

    /// `torch.<kind>_window(n, periodic=False)`, as NeMo builds them, for an
    /// odd and an even length.
    #[test]
    fn windows_match_torch_symmetric() {
        let expected: [(Window, [&[f32]; 2]); 4] = [
            (
                Window::Hann,
                [
                    &[0.0, 0.25, 0.75, 1.0, 0.7499999, 0.2500001, 0.0],
                    &[
                        0.0, 0.1882551, 0.6112605, 0.9504845, 0.9504844, 0.6112605, 0.188255, 0.0,
                    ],
                ],
            ),
            (
                Window::Hamming,
                [
                    &[0.08, 0.31, 0.77, 1.0, 0.77, 0.3100001, 0.08],
                    &[
                        0.08, 0.2531947, 0.6423597, 0.9544457, 0.9544457, 0.6423597, 0.2531946,
                        0.08,
                    ],
                ],
            ),
            (
                Window::Blackman,
                [
                    &[-2.98e-8, 0.13, 0.63, 1.0, 0.6299999, 0.13, -2.98e-8],
                    &[
                        -2.98e-8, 0.0904534, 0.4591829, 0.9203637, 0.9203636, 0.459183, 0.0904533,
                        -2.98e-8,
                    ],
                ],
            ),
            (
                Window::Bartlett,
                [
                    &[0.0, 0.3333333, 0.6666667, 1.0, 0.6666666, 0.3333333, 0.0],
                    &[
                        0.0, 0.2857143, 0.5714286, 0.8571429, 0.8571428, 0.5714285, 0.2857142, 0.0,
                    ],
                ],
            ),
        ];
        // Rounding near zero matters with a tiny log guard: torch's float32
        // Blackman endpoints are 0.08 - 0.5 + 0.42 = -2.9802322e-8, not 0.
        let blackman = window_values(Window::Blackman, 400);
        assert_eq!((blackman[0], blackman[399]), (-2.9802322e-8, -2.9802322e-8));
        for (kind, lengths) in expected {
            for want in lengths {
                let got = window_values(kind, want.len());
                assert_eq!(got.len(), want.len());
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (g - w).abs() <= 1e-6,
                        "{kind:?}({}) [{i}]: {g} vs {w}",
                        want.len()
                    );
                }
            }
        }
    }

    #[test]
    fn one_sample_windows_are_one() {
        for kind in [
            Window::Hann,
            Window::Hamming,
            Window::Blackman,
            Window::Bartlett,
            Window::None,
        ] {
            assert_eq!(window_values(kind, 1), vec![1.0], "{kind:?}");
        }
    }

    #[test]
    fn window_none_is_rectangular() {
        assert_eq!(window_values(Window::None, 4), vec![1.0; 4]);
    }

    /// A valid preprocessor section, like parakeet-ctc-0.6b's.
    fn preprocessor_json() -> serde_json::Value {
        serde_json::json!({
            "sample_rate": 16000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": 80,
            "n_fft": 512,
            "dither": 1e-5,
            "pad_to": 0,
            "pad_value": 0.0,
        })
    }

    fn parse_with(
        key: &str,
        value: serde_json::Value,
    ) -> std::result::Result<PreprocessArgs, String> {
        let mut json = preprocessor_json();
        json[key] = value;
        serde_json::from_value(json).map_err(|e| e.to_string())
    }

    fn assert_rejected(key: &str, value: serde_json::Value, needle: &str) {
        let err =
            parse_with(key, value.clone()).expect_err(&format!("{key} = {value} should fail"));
        assert!(
            err.contains(needle),
            "{key} = {value}: error {err:?} lacks {needle:?}"
        );
    }

    #[test]
    fn preprocess_args_valid() {
        let args: PreprocessArgs = serde_json::from_value(preprocessor_json()).unwrap();
        assert_eq!(args.sample_rate(), 16000);
        assert_eq!(args.win_length(), 400);
        assert_eq!(args.hop_length(), 160);
        assert_eq!(args.n_fft(), 512);
        assert_eq!(args.features(), 80);
        assert_eq!(args.window, Window::Hann);
        assert_eq!(args.normalize, Normalize::PerFeature);
    }

    #[test]
    fn preprocess_args_accepts_known_names() {
        for (name, window) in [
            ("hann", Window::Hann),
            ("hanning", Window::Hann),
            ("hamming", Window::Hamming),
            ("blackman", Window::Blackman),
            ("bartlett", Window::Bartlett),
            ("none", Window::None),
        ] {
            assert_eq!(parse_with("window", name.into()).unwrap().window, window);
        }
        assert_eq!(
            parse_with("normalize", "all_features".into())
                .unwrap()
                .normalize,
            Normalize::AllFeatures
        );
    }

    #[test]
    fn preprocess_args_rejects_unknown_names() {
        assert_rejected("window", "kaiser".into(), "unknown variant");
        assert_rejected("normalize", "per_band".into(), "unknown variant");
    }

    #[test]
    fn preprocess_args_zero_sample_rate() {
        assert_rejected("sample_rate", 0.into(), "sample_rate");
    }

    #[test]
    fn preprocess_args_non_power_of_two_nfft() {
        assert_rejected("n_fft", 400.into(), "n_fft");
        assert_rejected("n_fft", 0.into(), "n_fft");
    }

    #[test]
    fn preprocess_args_window_longer_than_nfft() {
        // 1024 samples at 16 kHz.
        assert_rejected("window_size", 0.064.into(), "must not exceed n_fft");
    }

    #[test]
    fn preprocess_args_zero_features() {
        assert_rejected("features", 0.into(), "features");
    }

    #[test]
    fn preprocess_args_non_positive_durations() {
        assert_rejected("window_size", 0.0.into(), "window_size");
        assert_rejected("window_stride", (-0.01).into(), "window_stride");
    }

    /// Positive durations shorter than one sample truncate to zero samples.
    #[test]
    fn preprocess_args_sub_sample_lengths() {
        assert_rejected("window_stride", 1e-5.into(), "window_stride");
        assert_rejected("window_size", 1e-5.into(), "window_size");
    }

    /// A duration too long for `usize` would saturate instead of failing.
    #[test]
    fn preprocess_args_unrepresentable_lengths() {
        assert_rejected("window_stride", 1e100.into(), "window_stride");
        assert_rejected("window_stride", 2e15.into(), "window_stride");
    }

    /// `pad_to` only adds frames that NeMo's encoder masks, so any value is
    /// accepted, including NeMo's `"max"`.
    #[test]
    fn preprocess_args_accepts_pad_to() {
        for pad_to in [16.into(), "max".into()] {
            parse_with("pad_to", pad_to).unwrap();
        }
    }

    /// `dither`, `pad_to` and `pad_value` are optional and ignored, as in
    /// parakeet-tdt_ctc-110m's config, which omits `pad_value`.
    #[test]
    fn preprocess_args_ignores_dither_and_padding() {
        let mut json = preprocessor_json();
        let map = json.as_object_mut().unwrap();
        map.remove("dither");
        map.remove("pad_to");
        map.remove("pad_value");
        let _: PreprocessArgs = serde_json::from_value(json).unwrap();
    }

    #[test]
    fn preprocess_args_log_guard() {
        let guard = |key: &str, value: serde_json::Value| parse_with(key, value).unwrap().log_guard;
        let default: PreprocessArgs = serde_json::from_value(preprocessor_json()).unwrap();
        assert_eq!(default.log_guard, LogGuard::Add(2f32.powi(-24)));
        assert_eq!(
            guard("log_zero_guard_type", "clamp".into()),
            LogGuard::Clamp(2f32.powi(-24))
        );
        assert_eq!(
            guard("log_zero_guard_value", 1e-3.into()),
            LogGuard::Add(1e-3)
        );
        assert_eq!(
            guard("log_zero_guard_value", "tiny".into()),
            LogGuard::Add(f32::MIN_POSITIVE)
        );
        assert_eq!(
            guard("log_zero_guard_value", "eps".into()),
            LogGuard::Add(f32::EPSILON)
        );
    }

    #[test]
    fn preprocess_args_rejects_bad_log_guard() {
        assert_rejected("log_zero_guard_type", "floor".into(), "unknown variant");
        assert_rejected("log_zero_guard_value", 0.0.into(), "log_zero_guard_value");
        assert_rejected(
            "log_zero_guard_value",
            (-1.0).into(),
            "log_zero_guard_value",
        );
        // Positive in f64 but zero in float32.
        assert_rejected("log_zero_guard_value", 1e-50.into(), "log_zero_guard_value");
        assert_rejected("log_zero_guard_value", "huge".into(), "LogZeroGuardValue");
    }

    #[test]
    fn get_logmel_produces_correct_shape() {
        let args: PreprocessArgs = serde_json::from_value(preprocessor_json()).unwrap();
        // NeMo's valid length: one frame per whole hop. Its STFT's extra
        // frame is masked.
        for (samples, frames) in [(16000, 100), (16159, 100), (160, 1), (159, 0)] {
            let mel = get_logmel(&vec![0.0f32; samples], &args, &Device::Cpu).unwrap();
            assert_eq!(mel.dims3().unwrap(), (1, frames, 80), "{samples} samples");
        }
    }

    /// A constant band has zero variance and normalizes to exactly 0, where
    /// NeMo gives a length-dependent float32 rounding artifact.
    #[test]
    fn get_logmel_constant_bands_are_zero() {
        let args: PreprocessArgs = serde_json::from_value(preprocessor_json()).unwrap();
        for normalize in [Normalize::PerFeature, Normalize::AllFeatures] {
            let args = PreprocessArgs {
                normalize,
                ..args.clone()
            };
            let mel = get_logmel(&vec![0.0f32; 32000], &args, &Device::Cpu).unwrap();
            let values = mel.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert!(values.iter().all(|&v| v == 0.0), "{normalize:?}");
        }
    }

    #[test]
    fn get_logmel_empty_input_has_no_frames() {
        let args: PreprocessArgs = serde_json::from_value(preprocessor_json()).unwrap();
        let mel = get_logmel(&[], &args, &Device::Cpu).unwrap();
        assert_eq!(mel.dims3().unwrap(), (1, 0, 80));
    }

    fn sine(freq: f64, sr: usize, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sr as f64).sin() as f32)
            .collect()
    }

    fn resample_in_pieces(input: &[f32], src: usize, dst: usize, piece: usize) -> Vec<f32> {
        let mut resampler = StreamResampler::new(src, dst).unwrap();
        let mut out = Vec::new();
        for chunk in input.chunks(piece.max(1)) {
            resampler.push(chunk, &mut out).unwrap();
        }
        resampler.finish(&mut out).unwrap();
        out
    }

    /// Peak amplitude of a unit sine at `freq` after resampling, measured away
    /// from the clip edges.
    fn tone_gain(src: usize, dst: usize, freq: f64) -> f64 {
        let out = resample_in_pieces(&sine(freq, src, src), src, dst, 4096);
        let mid = &out[dst / 4..out.len() - dst / 4];
        let mean_sq = mid.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / mid.len() as f64;
        (2.0 * mean_sq).sqrt()
    }

    /// Resampling a 1 kHz sine must give the same sine at the new rate: exact
    /// length, no startup delay, no drift. `max_lag` is the allowed phase
    /// offset in output samples. Edges are skipped because the filter sees
    /// silence beyond the clip.
    fn assert_resampled_sine(src: usize, dst: usize, max_lag: f32) {
        let input = sine(1000.0, src, 2 * src);
        let out = resample_in_pieces(&input, src, dst, 1000);
        assert_eq!(out.len(), 2 * dst, "{src} -> {dst}: output length");
        let want = sine(1000.0, dst, out.len());
        let edge = dst / 4;
        let max_err = out[edge..out.len() - edge]
            .iter()
            .zip(&want[edge..])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        // A phase offset of `lag` samples gives a peak error of about
        // 2*pi*f*lag/dst for a unit sine.
        let limit = 2.0 * std::f32::consts::PI * 1000.0 * max_lag / dst as f32;
        assert!(
            max_err < limit,
            "{src} -> {dst}: max error {max_err}, limit {limit}"
        );
    }

    #[test]
    fn fft_resampler_is_aligned() {
        // 7 and 8 kHz upsample. 11,025 and 22,050 Hz have odd minimum blocks.
        for src in [7000, 8000, 11025, 22050, 32000, 44100, 48000, 96000, 192000] {
            assert!(
                fft_block_sizes(src, 16000).is_some(),
                "{src} should use FFT"
            );
            assert_resampled_sine(src, 16000, 0.05);
        }
    }

    #[test]
    fn fft_resampler_passband_and_stopband() {
        for src in [22050, 44100, 48000, 96000, 192000] {
            for freq in [1000.0, 4000.0, 7000.0, 7500.0] {
                let gain = tone_gain(src, 16000, freq);
                assert!(gain > 0.98, "{src} Hz: {freq} Hz tone kept {gain:.3}");
            }
            // 9 kHz is above the 8 kHz output Nyquist and would alias to 7 kHz.
            let alias = tone_gain(src, 16000, 9000.0);
            assert!(alias < 0.01, "{src} Hz: 9 kHz alias {alias:.4}");
        }
    }

    #[test]
    fn fft_resampler_upsampling_passband() {
        // Up to 90% of the input Nyquist frequency must pass unchanged.
        for src in [1000, 4000, 8000, 11025] {
            assert!(
                fft_block_sizes(src, 16000).is_some(),
                "{src} should use FFT"
            );
            let nyquist = src as f64 / 2.0;
            for frac in [0.2, 0.5, 0.8, 0.9] {
                let gain = tone_gain(src, 16000, frac * nyquist);
                assert!(
                    gain > 0.98,
                    "{src} Hz: {:.0} Hz tone kept {gain:.3}",
                    frac * nyquist
                );
            }
        }
    }

    #[test]
    fn zero_sample_rate_is_an_error() {
        assert!(StreamResampler::new(48000, 0).is_err());
        assert!(StreamResampler::new(0, 16000).is_err());
    }

    /// Output for a single unit impulse at input index `at` in `len` frames.
    fn impulse_response(src: usize, dst: usize, len: usize, at: usize) -> Vec<f32> {
        let mut input = vec![0.0; len];
        input[at] = 1.0;
        resample_in_pieces(&input, src, dst, 1000)
    }

    /// An impulse just before the end of input must come out the same as one
    /// in the middle, shifted by exactly one second. This checks that the
    /// flushed tail holds real, aligned output and not padding.
    #[test]
    fn flushed_tail_matches_interior() {
        // FFT downsampling and upsampling, then the sinc fallback.
        for src in [44100, 48000, 8000, 4000, 44101, 8463] {
            let dst = 16000;
            let chunk = match fft_block_sizes(src, dst) {
                Some((fft_in, _)) => fft_in,
                None => RESAMPLE_CHUNK_SIZE,
            };
            let exact = (3 * src).div_ceil(chunk) * chunk;
            for len in [exact, exact + 37] {
                // Leave about 25 output samples after the impulse.
                let end_at = len - (25 * src).div_ceil(dst) - 1;
                let mid_at = end_at - src;
                let mid = impulse_response(src, dst, len, mid_at);
                let end = impulse_response(src, dst, len, end_at);
                assert_eq!(end.len(), (len * dst).div_ceil(src));
                // One second of input is exactly `dst` output samples.
                let t = mid_at * dst / src;
                let window = 20;
                let peak = mid[t - window..=t + window]
                    .iter()
                    .fold(0f32, |m, v| m.max(v.abs()));
                assert!(peak > 0.1, "{src} Hz: impulse missing in the interior");
                for k in t - window..=t + window {
                    let (a, b) = (mid[k], end[k + dst]);
                    assert!(
                        (a - b).abs() < 1e-3 * peak.max(1.0),
                        "{src} Hz, len {len}: tail sample {} is {b}, interior gives {a}",
                        k + dst
                    );
                }
            }
        }
    }

    #[test]
    fn fft_block_sizes_are_even_and_bounded() {
        for src in [7000, 8000, 11025, 22050, 44100, 48000, 192000] {
            let (fft_in, fft_out) = fft_block_sizes(src, 16000).unwrap();
            assert_eq!(fft_in % 2, 0, "{src}: input block {fft_in}");
            assert_eq!(fft_out % 2, 0, "{src}: output block {fft_out}");
            assert!(fft_in >= MIN_FFT_BLOCK && fft_out >= MIN_FFT_BLOCK);
        }
        // No useful common divisor, or an extreme ratio: use sinc instead.
        assert_eq!(fft_block_sizes(44101, 16000), None);
        assert_eq!(fft_block_sizes(1, 16000), None);
    }

    #[test]
    fn sinc_fallback_is_aligned() {
        assert_resampled_sine(44101, 16000, 1.0);
        assert_resampled_sine(8463, 16000, 1.0);
    }

    #[test]
    fn output_length_is_exact() {
        // 8463 * 16000 / 8463 is exactly 16000; float rounding gave 16001.
        assert_eq!(
            resample_in_pieces(&vec![0.0; 8463], 8463, 16000, 1000).len(),
            16000
        );
        assert_eq!(resample_in_pieces(&[0.5; 10], 44100, 16000, 10).len(), 4);
        assert!(resample_in_pieces(&[], 44100, 16000, 1).is_empty());
    }

    #[test]
    fn output_independent_of_push_sizes() {
        let input = sine(300.0, 44100, 30_000);
        let a = resample_in_pieces(&input, 44100, 16000, 1);
        let b = resample_in_pieces(&input, 44100, 16000, 4093);
        let c = resample_in_pieces(&input, 44100, 16000, input.len());
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), c.len());
        for (x, (y, z)) in a.iter().zip(b.iter().zip(&c)) {
            assert!((x - y).abs() < 1e-5 && (x - z).abs() < 1e-5);
        }
    }

    #[test]
    fn silence_frames_converts_time_base_ticks() {
        let tb = |numer, denom| TimeBase::try_new(numer, denom).unwrap();
        let frames = |pts: i64, dur: u64, next: Option<i64>, time_base, sr| {
            let next = next.map(Timestamp::new);
            silence_frames(
                Timestamp::new(pts),
                Duration::from(dur),
                next,
                time_base,
                sr,
            )
        };
        // Ticks are frames when the time base is one over the sample rate.
        assert_eq!(frames(0, 505, None, tb(1, 16_000), 16_000), Some(505));
        // Millisecond ticks: 20 ms at 16 kHz.
        assert_eq!(frames(40, 20, None, tb(1, 1_000), 16_000), Some(320));
        // A tick of 1/3 s is 5333.3 frames at 16 kHz. Each packet's ends
        // are rounded, so three packets in a row add up to exactly 1 s.
        let thirds: Vec<_> = (0..3)
            .map(|pts| frames(pts, 1, None, tb(1, 3), 16_000).unwrap())
            .collect();
        assert_eq!(thirds, [5_333, 5_334, 5_333]);
        // Negative timestamps, such as encoder delay, round the same way.
        assert_eq!(frames(-1, 1, None, tb(1, 3), 16_000), Some(5_333));
        // With no later packet, a zero duration means the length is unknown.
        assert_eq!(frames(0, 0, None, tb(1, 16_000), 16_000), None);
        assert_eq!(frames(0, 0, Some(0), tb(1, 16_000), 16_000), None);
        assert_eq!(frames(0, 0, Some(320), tb(1, 16_000), 16_000), Some(320));
        // A jump in the timestamps after the packet is not silence.
        assert_eq!(
            frames(0, 320, Some(16_000), tb(1, 16_000), 16_000),
            Some(320)
        );
        assert_eq!(frames(0, 320, Some(321), tb(1, 16_000), 16_000), Some(321));
        // Up to 10 s is replaced; anything longer is implausible.
        assert_eq!(
            frames(0, 160_000, None, tb(1, 16_000), 16_000),
            Some(160_000)
        );
        assert_eq!(frames(0, 160_001, None, tb(1, 16_000), 16_000), None);
        assert_eq!(frames(0, 0, Some(160_001), tb(1, 16_000), 16_000), None);
        assert_eq!(frames(0, u64::MAX, None, tb(1, 16_000), 16_000), None);
    }

    #[test]
    fn silence_ends_at_the_next_packet() {
        // 1024-frame AAC packets at 48 kHz in Matroska's 1 ms ticks: the
        // timestamps are rounded, but every duration is cut to 21 ms.
        let tb = TimeBase::try_new(1, 1_000).unwrap();
        let pts = |k: i64| Timestamp::new((k * 1024 * 1_000 + 24_000) / 48_000);
        let total: usize = (0..30)
            .map(|k| silence_frames(pts(k), Duration::from(21u64), Some(pts(k + 1)), tb, 48_000))
            .map(Option::unwrap)
            .sum();
        assert_eq!(total, 30 * 1024);
        // Without the next timestamp, the cut durations lose 16 frames each.
        assert_eq!(
            silence_frames(pts(0), Duration::from(21u64), None, tb, 48_000),
            Some(1008)
        );
    }
}
