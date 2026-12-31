# Transcription benchmarks

The CLI uses recovery for `--stream` with the default TDT 0.6B v3 model,
greedy decoding and 30-second windows on CPU or CUDA. It restored both
missing passages at the cost of extra decoding. Use `--stream-policy fixed`
to skip retries. Other configurations and the Rust API default to fixed
windows. Whole-file transcription is unchanged.

The faster pause and live modes each lost words on at least one test set,
so both remain opt-in. Direct float32 loading is the new Unix CPU default.

These are local release-build results against `88e5fca` on a Ryzen 7 9800X3D
with eight Rayon threads. They use the pinned Parakeet TDT 0.6B v3 snapshot,
float32 weights and greedy decoding. The host was shared. Timings are
medians of five warm runs unless marked otherwise. No downloads are included.

## Faster encoder and greedy decoding

These changes came after the measurements in the rest of this report, so the
processing times below are higher than current ones. Whole-clip greedy
decoding of the seven-second LibriVox clip with TDT 0.6B v3 in float32, on
the same machine, against `305d257`:

| Device | Before | After |
| --- | ---: | ---: |
| RTX 5080, CUDA | 335 ms | 25 ms |
| Ryzen 7 9800X3D, CPU | 2,500 ms | 440 to 480 ms |

Cells are medians of 15 warm runs, repeated twice. The host was shared.

- Candle runs a depthwise convolution as one convolution per channel. The
  encoder has 1,024 channels in each of 24 layers, so those calls took most of
  its time at any clip length. They now run one kernel tap at a time over all
  channels.
- Greedy decoding runs the prediction network once per token instead of once
  per step, and reads each step's logits back from the device once.
- The log-mel front end skips the zeros in each mel filter.

Token IDs and times matched the previous build on every clip compared. Peak
GPU memory was within 32 MiB on short clips.

## Recorded speech

Seven mixed-speaker recordings contain 1,509 words. Four single-speaker
recordings contain 755. Each cell gives skipped words, total word edits
and word error rate. Total edits include skipped words.

| Mode | Mixed speakers | Single speaker |
| --- | ---: | ---: |
| Original fixed windows | 31 / 73 / 4.84% | 1 / 30 / 3.97% |
| New fixed windows without retries | 25 / 67 / 4.44% | 1 / 30 / 3.97% |
| Fixed windows with recovery (CLI default for this model) | 4 / 45 / 2.98% | 1 / 30 / 3.97% |
| Split at pauses | 2 / 41 / 2.72% | 2 / 32 / 4.24% |
| Entire file in memory, both builds | 2 / 46 / 3.05% | 2 / 30 / 3.97% |

On Clean 0 the old merge matched “the” and a period roughly four seconds
apart. The corrected merge preserves six words before the first reliable
match. A retry found the missing “I had to” as well. On Clean 2 the last
21.14 seconds decoded to no tokens. The previous window covered most of
that interval. Retrying the uncovered tail with two seconds of earlier
audio recovered the final 18 words and replaced “Captain” with “Kenneth”.

Across the seven mixes, recovery tried six extra decodes, accepted three
and kept the existing tokens for the other three. The longest sequence of
deleted words fell from 18 to one. None of the four single-speaker recordings
triggered recovery. A rejected retry means the candidate failed the checks.
The original transcription can still be correct. Recovery can miss short
omissions, gaps covered by another token and later gaps in the same window.

Across all 11 recordings, splitting at pauses took **42.19 s** against
62.75 s for the original fixed windows, a 32.8% reduction. The mixed group
took 27.66 s against 43.67 s. The single-speaker group took 14.96 s against
20.50 s. Each median comes from the group total per run. They need not
sum to the median across all files. These comparisons include any retries.
The separate fixed, recovery and full-file checks establish accuracy only.

With no policy flag, the CPU CLI matched the saved recovery results on
all 11 files and the four reserved recordings. The check compared text,
every token field, packet counts and retry counts. Explicit
`--stream-policy fixed` reproduced the fixed-window results on Clean 0
and Clean 2. A failed retry preserves the first pass, while primary decode
errors still stop transcription.

The pause policy missed “he” near a cut in Check 3 (`hold3`). Moving the cuts later
did not reliably help. Use fixed overlap for the more conservative choice.
The default window planner retains only recent merge context. Synthetic
10-minute and two-hour streams at one token per second both needed at most
30 prior tokens per merge. The returned transcript still grows with duration.

## Live audio

Each run fed 16 clips containing 277 words in half-second calls. The original
stream uses 128 past and 16 future frames. The quality preset buffers one
second at a time and uses 24 future frames. Both use local attention and
depth 1.

| Measure | Original stream | Quality with drafts |
| --- | ---: | ---: |
| Processing time for 109.9 s of audio | 50.73 s | 29.00 s |
| Deletions / insertions / substitutions | 10 / 7 / 11 | 1 / 1 / 6 |
| Word error rate | 10.11% | 2.89% |
| Median audio before first stable token | 2.00 s | 3.00 s |
| Median wall time before first stable token, paced | 2.20 s | 3.31 s |
| Clips with no stable token before finalization | 0 | 1 |

The quality preset took 43% less processing time. The paced test delivered
samples in real time once per clip while a lower-priority accuracy run
shared the machine. Latency medians exclude clips without a stable token.
The 2.95-second clip `other0_2` needed the final flush in quality mode.
With drafts and final-only output, all 16 final transcripts and every
token field matched.

## Reserved recordings

Two speakers were held out until the settings were fixed. The quiet passage
was attenuated by 24.08 dB and the noisy passage used seeded uniform white
noise at 15 dB signal-to-noise ratio. Cells show deletions / total edits.

| Audio | Words | Fixed or recovery | Pauses | Live | Live quality |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous | 166 | 0 / 2 | 0 / 2 | 0 / 1 | 2 / 7 |
| Quiet | 118 | 0 / 3 | 0 / 2 | 0 / 5 | 0 / 3 |
| Noise | 133 | 2 / 14 | 2 / 14 | 9 / 21 | 7 / 17 |

The original and new fixed modes and the recovery mode produced identical
tokens on these recordings. Live quality improved the quiet and noisy
passages but lost words at the start of the continuous passage. Both live
settings made 27 edits across 417 words. Every mode
returned empty text and zero insertions for 35 seconds of digital silence.
Token starts stayed ordered and no token ended beyond the audio. The
benchmark compared every file callback with the final result, including
token IDs, text, timing and confidence.

## Startup and memory

On Linux, five alternating process pairs read the same checkpoint from a
warm file cache. These figures cover model loading alone.

| Measure | Memory mapping | Direct CPU reads |
| --- | ---: | ---: |
| Load time | 0.666 s | 0.279 s |
| Peak resident memory | 4.72 GiB | 2.38 GiB |
| File-backed memory at highest sample | 2.335 GiB | 0.004 GiB |
| Anonymous memory at highest sample | 2.371 GiB | 2.377 GiB |
| Resident memory after loading | 2.380 GiB | 2.381 GiB |

The loader avoids a second resident copy of the weights during startup.
The settled footprint differed by 820 KiB. The two loaders gave identical
serialized results on the pinned TDT, CTC, RNNT and TDT-CTC reference clip.
Cold-cache timings and the portable non-Unix reader remain unmeasured.

The CLI also checks for a cached single-file model before contacting the
Hub for a missing shard index. In an offline sandbox, one debug run spent
2.06 seconds on that lookup before the fix. The new lookup finished within
one millisecond. Network timeouts vary. Set `HF_HUB_OFFLINE=1` to require
local files for CLI inference.

## GPU checks

An RTX 5080 ran synchronized float32 inference with CUDA 13.5 and cudarc's
13.4 bindings. The build used `CUDARC_CUDA_VERSION=13040` because cudarc
0.19.10 rejected this host's detected toolkit version. The existing clip,
cached live and fixed-window paths retained the original text, IDs, times
and confidence exactly. Five alternating pairs
gave 0.350 s and 0.351 s median model loads, and 0.432 s and 0.418 s for the
seven-second LibriVox clip. Longer GPU tests ran in separate batches on the
shared host, so they cannot establish an overall speed improvement.

| Clean 2 on CUDA | Processing | Sampled device peak | Deletions / total edits |
| --- | ---: | ---: | ---: |
| Fixed, original | 2.21 s | 3,016 MiB | 18 / 20 |
| Fixed, new | 2.33 s | 3,016 MiB | 18 / 20 |
| Recovery | 2.79 s | 3,016 MiB | 0 / 1 |
| Pauses | 2.63 s | 2,952 MiB | 0 / 2 |

On the seven-second clip, the new build took 6.40 s with the original
streaming settings, 3.38 s with quality drafts and 3.02 s with final-only
output. All three transcribed all 13 words. Per-process NVML sampling at
roughly 10 ms intervals measured 2,886 MiB for the original settings and
2,888 MiB for either quality mode. The measurements include context and
cache allocations and may miss short spikes. With the new default, the CUDA
CLI recovered both missing passages once each and matched all 412 tokens
from the explicit Clean 2 recovery run. Metal was not tested.

## Reproduce the CPU comparison

Use the same release toolchain for both builds. The runner reads a local
checkpoint and WAV files. It does not contact the Hub. The example below
assumes that Cargo dependencies, the pinned TDT model and both LibriSpeech
splits are already available. Run in a disposable checkout with a private
target directory. The input archives stay read-only.

```bash
set -euo pipefail
work=$(mktemp -d)
export RAYON_NUM_THREADS=8 CARGO_TARGET_DIR="$work/target" HF_HUB_OFFLINE=1
model="$HOME/.cache/huggingface/hub/models--mlx-community--parakeet-tdt-0.6b-v3"
model="$model/snapshots/ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15"

python3 -I scripts/prepare_benchmark.py --test-clean /path/to/test-clean.tar.gz \
    --dev-other /path/to/dev-other.tar.gz --output "$work/audio"
mkdir "$work/base"
git archive 88e5fca | tar -x -C "$work/base"
cp -R examples "$work/base/"
cp "$work/base/examples/benchmark/"{baseline,candidate}.rs
(cd "$work/base" && cargo build --locked --offline --release \
    --target-dir "$work/base-target" --example benchmark)
cp "$work/base-target/release/examples/benchmark" "$work/before"
cargo build --locked --offline --release --example benchmark
cp "$work/target/release/examples/benchmark" "$work/after"

args=(--model-dir "$model" --audio-dir "$work/audio" --memory --tokens)
files=(clean{0..3} other{0..2} hold{0..3})
clips=(clean0_{0..7} other0_{0..7})
"$work/after" "${args[@]}" --modes fixed,recover,pauses --trace clean0 clean2 \
    >"$work/cases.jsonl" 2>"$work/merges.log"
"$work/after" "${args[@]}" --modes live,quality --paced "${clips[@]}" >"$work/paced.jsonl"
```

The [manifest](../tests/fixtures/benchmark.txt) identifies the clips and
their order. The [preparation script](../scripts/prepare_benchmark.py)
requires Python 3.10 or later and the `flac` executable for compressed
input. It joins utterances without padding and rejects evaluation speakers
used for tuning. The source is LibriSpeech by Vassil Panayotov, CC BY 4.0.
The benchmark data and model weights are not included in this repository.

Use Bash to alternate the order of paired runs. Discard the first case in
each process as a warmup. The warmup uses a separate name to keep its rows
out of the totals.

```bash
for ext in txt wav; do
    cp "$work/audio/clean0_0.$ext" "$work/audio/warmup.$ext"
done
for n in {1..5}; do
    bins=(before after)
    if (( n % 2 == 0 )); then bins=(after before); fi
    for bin in "${bins[@]}"; do
        file_mode=fixed
        live_mode=live
        if [[ $bin == after ]]; then file_mode=pauses; live_mode=quality; fi
        "$work/$bin" "${args[@]}" --modes "$file_mode" warmup "${files[@]}" \
            >"$work/$bin-files-$n.jsonl"
        "$work/$bin" "${args[@]}" --modes "$live_mode" warmup "${clips[@]}" \
            >"$work/$bin-live-$n.jsonl"
    done
done
"$work/after" "${args[@]}" --modes full,fixed,recover "${files[@]}" >"$work/controls.jsonl"
"$work/after" "${args[@]}" --modes quality-final "${clips[@]}" >"$work/final-only.jsonl"
reserved=(eval_continuous eval_quiet eval_noise eval_silence)
"$work/before" "${args[@]}" --modes fixed "${reserved[@]}" >"$work/old-eval.jsonl"
"$work/after" "${args[@]}" --modes fixed,recover,pauses "${reserved[@]}" >"$work/new-eval.jsonl"
"$work/after" "${args[@]}" --modes live,quality "${reserved[@]}" >"$work/live-eval.jsonl"
```

Each JSON line describes a model load or one case. For a loading-only test,
omit case names and alternate the new binary with and without `--mmap`.
`--memory` requires Linux procfs. `memory.after.hwm_kib` is the kernel peak.
`load_peak_sample` records the highest sampled RSS and its components.
`hwm_reset` says whether the process could reset the peak before a case.
Remove `--tokens` when token-level output is unnecessary. Transcripts, token
traces and confidence scores can contain private information.

Sum `seconds` across the group for each pass, then take the median of those
five sums. File timing includes reading, preprocessing, decoding, retries
and the callback check. Reference scoring and serialization run outside the
timer. Word error rate is the sum of substitutions, deletions and insertions
divided by the total reference words. The [scorer](../examples/benchmark/score.rs)
lowercases English words and retains internal apostrophes. It reports
insertions on silence without assigning a word error rate.

For the regression suite, run the commands in the [plan](transcription-improvement-plan.md)
and `cargo test --locked --offline --release --example benchmark`. The ignored
model tests require the [four pinned snapshots](../tests/fixtures/README.md).
