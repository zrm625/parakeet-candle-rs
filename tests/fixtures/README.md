# Reference fixtures

`tests/reference_parity.rs` compares parakeet-candle-rs with
[parakeet-mlx](https://github.com/senstella/parakeet-mlx), the implementation
this crate follows module by module, fed the log-mel features of NeMo, which
trained the models. The fixtures in `reference/` come from
`generate_reference.py` and `generate_frontend.py`.

## Files

| File | Contents |
| --- | --- |
| `reference/librivox_7s.flac` | 7.0 s, 16 kHz mono s16 speech clip (117 KB). |
| `reference/tensors.safetensors` | Reference log-mel (f16), eight full encoder frames, and per-frame and per-channel encoder statistics (f32). |
| `reference/reference.json` | Versions, model revision, preprocessor config, audio checksums, and the greedy, beam, and streaming transcripts with token ids, timestamps, and confidences. |
| `reference/architectures.json` | Greedy transcripts of the clip, with tokens, from the RNNT, CTC, and TDT-CTC models, for `tests/architectures.rs`. |
| `reference/frontend.json` | NeMo's log-mel of a synthetic signal for several front-end configs, for `tests/frontend.rs`. |
| `generate_reference.py` | Generator for everything except `frontend.json`. |
| `generate_frontend.py` | Generator for `frontend.json`. |
| `nemo_features.py` | Loads NeMo's log-mel front end for both generators. |
| `requirements.txt` | Exact Python package versions used for the committed fixtures. |

## Audio source

The clip is the first 7 seconds of chapters 1–2 of *The Art of War* by Sun
Tzu, read by Moira Fogarty for LibriVox. LibriVox recordings are in the
public domain. The clip says "This is a LibriVox recording. All LibriVox
recordings are in the public domain."

- Source: <https://archive.org/download/art_of_war_librivox/art_of_war_01-02_sun_tzu_64kb.mp3>
- SHA-256: `6cb289fa9a13cfc94b18e8a89159da687c60db88c2b6377311f9bc5664d5492f`
- Clip PCM SHA-256 (little-endian int16 samples):
  `5f9c6ea6f9adf82a579b5a6cdcf08ffc68569280b490482905cee218f92abeab`

The clip was cut with FFmpeg n9.0.2 and written with libsndfile 1.2.2. The
generator checks the PCM checksum both when it rebuilds the clip and before it
uses the committed FLAC. A different FFmpeg build may decode or resample the
MP3 differently; the generator then stops instead of writing new goldens.

## Reference choices

- **Implementation:** parakeet-mlx 0.7.0 on MLX 0.32.4 with the CPU backend,
  so it runs on Linux. Model: `mlx-community/parakeet-tdt-0.6b-v3` at
  revision `ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15`.
- **Precision:** float32 weights and audio. parakeet-mlx defaults to bfloat16.
- **Log-mel front end:** NeMo 3.0.0's `FilterbankFeatures`, which the
  models were trained with, in evaluation mode. `nemo_features.py` loads it
  from the installed `nemo-toolkit` without the rest of NeMo. The generator
  uses it for every log-mel, including the ones parakeet-mlx computes while
  streaming. parakeet-mlx's own front end differs from NeMo's in six ways:
  its log guard (`1e-5` instead of `2**-24`), periodic instead of symmetric
  window, window at the start instead of the centre of the `n_fft` frame,
  reflect instead of zero STFT padding, one extra frame past NeMo's valid
  length, biased instead of unbiased standard deviation, and the STFT
  magnitude (`|re| + |im|`). On the clip its mel differs from NeMo's by up
  to about 5. The generator records that difference and the resulting
  transcript under `parakeet_mlx_stock`.
- **Local attention on CPU:** streaming uses parakeet-mlx's local attention,
  whose kernels are Metal-only. The generator replaces them with equivalent
  MLX ops. With a context wider than the clip, the replacement matches full
  attention to 3e-7.
- **Encoder input:** the encoder runs on the f16-rounded mel that the Rust
  tests read. The reference encoder output is therefore exact for that input.

## Other architectures

`tests/architectures.rs` has smoke tests for the other architectures the
README lists. Each one transcribes the clip end to end with a real model and
compares the text with `reference/architectures.json`:

| Model | Architecture | Revision |
| --- | --- | --- |
| `mlx-community/parakeet-rnnt-0.6b` | RNNT | `3345306d07196a53242f9b00c0af75b177da5697` |
| `mlx-community/parakeet-ctc-0.6b` | CTC | `cab8442993d67d7343d5d41971203cf663dc7009` |
| `mlx-community/parakeet-tdt_ctc-110m` | TDT-CTC | `d62547387c356a1ab6bb3d85d98b2103f655282e` |

The references come from the same setup as above: float32, CPU, and NeMo's
log-mel. parakeet-mlx runs each model on the full-precision log-mel of the
clip, as the Rust tests do. The tests allow
one word edit, because these tests check that each architecture loads and
decodes, not numerical parity. On the reference machine the Rust
transcripts match exactly.

## Front-end cases

`reference/frontend.json` holds NeMo's log-mel of a short synthetic signal
for front-end configs the shipped models don't use: each window, a window
centred at an odd offset, `all_features` normalization, the `clamp` log
guard and the named guard values, no pre-emphasis, `mag_power` 1, a length
that isn't a whole number of hops, and a single frame. `tests/frontend.rs`
compares `get_logmel` with it. `generate_frontend.py` writes it, in the same
environment.

NeMo 3.0.0 accepts `window: none` but its STFT then fails, so no case
covers it. parakeet-candle-rs uses a rectangular window for it, as
`torch.stft` does without a window.

## Run the tests

The audio and log-mel tests run with `cargo test`. The model tests need the
weights (about 2.5 GB for the TDT model, and 5.4 GB more for the other three,
downloaded once into the Hugging Face cache):

```sh
cargo test --release --test reference_parity -- --ignored --nocapture
cargo test --release --test architectures -- --ignored --nocapture
```

## Regenerate the fixtures

Use a throwaway virtual environment outside the repository.
`requirements.txt` pins every package, so install it without dependency
resolution: `nemo-toolkit` would otherwise pull in most of NeMo's
dependencies, which the front end doesn't need. `torch` is the CPU build
from the PyTorch index.

```sh
uv venv -p 3.12 /tmp/parakeet-ref
VIRTUAL_ENV=/tmp/parakeet-ref uv pip install --no-deps \
    --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r tests/fixtures/requirements.txt
/tmp/parakeet-ref/bin/python -I tests/fixtures/generate_reference.py
/tmp/parakeet-ref/bin/python -I tests/fixtures/generate_reference.py --architectures
/tmp/parakeet-ref/bin/python -I tests/fixtures/generate_frontend.py
```

The first command writes `reference.json` and `tensors.safetensors`. The
second writes only `architectures.json`, and the third only `frontend.json`.

To rebuild the clip from the source MP3 as well (needs ffmpeg), add
`--source-mp3 path/to/art_of_war_01-02_sun_tzu_64kb.mp3`. A run takes about
two minutes on a 16-core x86-64 CPU.
