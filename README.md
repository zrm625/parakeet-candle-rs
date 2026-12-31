# parakeet-candle-rs

Transcribe audio locally with NVIDIA Parakeet models in Rust using [Candle](https://github.com/huggingface/candle). Supports TDT, RNNT, CTC, and hybrid TDT-CTC models and reads WAV, MP3, FLAC, Ogg Vorbis, and mono or stereo AAC-LC (ADTS `.aac`, `.m4a`, or `.mp4`) audio.

## Origins

parakeet-candle-rs is a spiritual successor to [parakeet-candle](https://github.com/n0madic/parakeet-candle) by [Nomadic (@n0madic)](https://github.com/n0madic). That project did the original Candle port of the Parakeet models, and this repository started from its code and keeps its commit history. Since then, this repository has changed the code in these ways:

- One shared encoder and a `Decoder` trait cover all model architectures.
- The public API is a smaller, deliberate set of exports.
- The log-mel front end matches NeMo's, which trained the models. Tests compare it with NeMo's own output.
- Golden-output parity tests compare the model's results against parakeet-mlx.
- Streaming has fixes for a crash, timestamp errors, and chunk loops that never advanced.
- Cached streaming encodes the frames it commits once more, with more audio after them, before it caches them. On LibriSpeech dev-clean this cuts TDT 0.6b-v3 streaming word errors from 26% to 6%.
- The log-mel STFT uses realfft, and resampling uses Rubato's FFT resampler.

Thanks to Nomadic for the foundation.

## Run

Install Rust with rustup to use the pinned toolchain. The first transcription downloads the model from Hugging Face Hub. Set `HF_HUB_OFFLINE=1` to require cached files and skip all Hub requests. Use `--model-id` to select a different repository with a compatible config and safetensors weights.

```sh
cargo run --locked --release -- --input audio.wav
cargo run --locked --release -- --help
```

For GPU inference, add `--features cuda` on NVIDIA or `--features metal,accelerate` on Apple Silicon before the first `--`. For Intel MKL on CPU, use `--features mkl`.

On Unix CPUs, the CLI reads float32 weights directly into the model buffers to reduce peak memory. Use `--mmap` to force the previous loader. Other devices and mixed-precision checkpoints use memory mapping automatically. Library callers can use `load_safetensors` as shown in the [crate example](src/lib.rs).

## Smaller weights and expected words

Two options are in the Rust API only:

- `from_config_value_with_format(config, vb, WeightFormat::Q8)` rounds the encoder's weight matrices to 8 bits while loading. This uses less than half the GPU memory. Transcripts can differ slightly from float32.
- `model.expected_words(&["Hyprland"])?` prepares names or terms for `DecodingConfig::expected_words`. Where the audio fits one of them almost as well as the model's own choice, decoding writes it instead. It needs an RNNT model, such as Parakeet Unified.

## Long recordings and live audio

Use `--stream` to transcribe long recordings with bounded audio buffering.

```sh
cargo run --locked --release -- --input audio.wav --stream
```

With the default TDT 0.6B v3 model, greedy decoding and 30-second windows on CPU or CUDA, the CLI automatically retries likely gaps in speech. Other models, beam search, custom window lengths and Metal keep fixed windows without retries. Use `--stream-policy` to choose explicitly.

- `recover` checks for likely missing speech before reporting final tokens. It tries one extra decode per affected window. A failed retry or a disagreement with neighboring words leaves the first pass intact. Use `--debug` to see the selected policy, retry count and unresolved gaps.
- `fixed` uses the same overlapping windows and skips the extra decode. Choose this for predictable processing time.
- `pauses` looks for a quiet 200 ms interval between 10 and 20 seconds. It cuts there without repeating audio, falling back to fixed overlap if no pause qualifies. It includes recovery but can miss short words. Windows of 20 seconds or less use recovery alone.

In the Rust API, `Chunking::new(30., 15.)?` keeps fixed windows. Add `.with_recovery()` or `.with_pause_splitting()` to opt in. Read the counts with `AlignedResult::recovery_attempts()` and `unresolved_gaps()`. Reported tokens stay final. Timing gaps cannot reveal an omission covered by another token's duration, as often happens with CTC.

For microphone input, `model.stream_quality(config, StreamingOutput::WithDrafts)?` batches audio into one-second updates with 24 frames of lookahead. Use `StreamingOutput::FinalOnly` to skip draft decoding. Call `finalize()` once to include the last partial second. Keep `model.stream(...)` for more frequent updates and configurable latency. The CLI’s `--stream` option processes files without the live encoder cache.

See the [benchmark results and reproduction steps](docs/transcription-benchmarks.md) for the accuracy and latency tradeoffs.

## Output

- Use `--format json --timestamps` for sentence and token timing and confidence scores. Times are in seconds.
- Use `--format srt` for subtitles.
- Use `--stream` to process a large file in chunks. Plain text prints progressively when timestamps are disabled.
- Use `--skip-bad-packets` to transcribe a damaged file. Each audio packet that fails to decode becomes silence of the same length, so later timestamps stay correct. A warning on stderr gives the number of replaced packets, and JSON output includes it as `replaced_packets`. Without this option, a damaged packet stops transcription with an error.

The model implementation follows [NVIDIA NeMo](https://github.com/NVIDIA/NeMo). Audio decoding uses [Symphonia](https://github.com/pdeljanov/Symphonia), and resampling uses [Rubato](https://github.com/HEnquist/rubato).
