# Reference fixtures

`tests/reference_parity.rs` compares parakeet-candle-rs with
[parakeet-mlx](https://github.com/senstella/parakeet-mlx), the implementation
this crate follows module by module. The fixtures in `reference/` come from
`generate_reference.py`.

## Files

| File | Contents |
| --- | --- |
| `reference/librivox_7s.flac` | 7.0 s, 16 kHz mono s16 speech clip (117 KB). |
| `reference/tensors.safetensors` | Reference log-mel (f16), eight full encoder frames, and per-frame and per-channel encoder statistics (f32). |
| `reference/reference.json` | Versions, model revision, preprocessor config, audio checksums, and the greedy, beam, and streaming transcripts with token ids, timestamps, and confidences. |
| `reference/architectures.json` | Greedy transcripts of the clip, with tokens, from the RNNT, CTC, and TDT-CTC models, for `tests/architectures.rs`. |
| `generate_reference.py` | Generator. |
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
- **STFT magnitude:** stock parakeet-mlx computes `|re| + |im|`. NeMo, which
  trained the model, and parakeet-candle-rs both use `sqrt(re² + im²)`. The
  generator patches parakeet-mlx to use the true magnitude. It still records
  the stock mel difference and transcript under `parakeet_mlx_l1_magnitude`.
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

The references come from the same parakeet-mlx setup as above: float32,
CPU, and the true STFT magnitude. parakeet-mlx runs each model on the
full-precision log-mel of the clip, as the Rust tests do. The tests allow
one word edit, because these tests check that each architecture loads and
decodes, not numerical parity. On the reference machine the Rust
transcripts match exactly.

## Run the tests

The audio and log-mel tests run with `cargo test`. The model tests need the
weights (about 2.5 GB for the TDT model, and 5.4 GB more for the other three,
downloaded once into the Hugging Face cache):

```sh
cargo test --release --test reference_parity -- --ignored --nocapture
cargo test --release --test architectures -- --ignored --nocapture
```

## Regenerate the fixtures

Use a throwaway virtual environment outside the repository:

```sh
uv venv -p 3.12 /tmp/parakeet-ref
VIRTUAL_ENV=/tmp/parakeet-ref uv pip install -r tests/fixtures/requirements.txt
/tmp/parakeet-ref/bin/python -I tests/fixtures/generate_reference.py
/tmp/parakeet-ref/bin/python -I tests/fixtures/generate_reference.py --architectures
```

The first command writes `reference.json` and `tensors.safetensors`. The
second writes only `architectures.json`.

To rebuild the clip from the source MP3 as well (needs ffmpeg), add
`--source-mp3 path/to/art_of_war_01-02_sun_tzu_64kb.mp3`. A run takes about
two minutes on a 16-core x86-64 CPU.
