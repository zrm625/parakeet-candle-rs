# Plan for fewer missed words, faster transcription, and lower memory use

The [benchmark report](transcription-benchmarks.md) records the results and default settings.

Start with the two recordings that account for 27 of the 31 deleted words in
the mixed-speaker test. One window returned no text. In another recording,
the decoder found words that disappeared from the final transcript.
These failures need different fixes.

Keep the current defaults while testing the changes below. The measurements
come from CPU experiments at `88e5fca` on a Ryzen 7 9800X3D. The proposed
targets are at most five deletions on the mixed-speaker set, 25% less
processing time, and a loading peak below 3 GiB.

## 1. Make the failures repeatable

Add a benchmark that runs the same audio through whole-file transcription,
`transcribe_file_streaming`, and the cached `stream` API. The CLI's
[`--stream` mode](../src/main.rs) uses overlapping file windows. It does
not use the live encoder cache.

Use the [recordings below](#recordings) and the TDT 0.6B v3 model pinned in the
[reference fixtures](../tests/fixtures/README.md). Compare each result with
the human transcript. Report word error rate, deletions, insertions,
substitutions, and the longest run of missing words per file. Record
window boundaries and token times before and after each merge for test audio.

Run the baseline and candidate on the same machine in alternating order.
Use release builds, eight Rayon threads, float32 weights, and greedy decoding.
The original file timings came from one warm run per setting. For the new
comparison, report the median of five warm runs. Include preprocessing and retries.
Measure loading time and peak resident memory separately from inference.

**Pass when** the benchmark reproduces both failures and explains which
window or merge lost the words. Reserve unseen speakers, continuous speech,
quiet speech, background noise, and silence for the final evaluation.

## 2. Recover speech before reporting final tokens

Write a failing test for each case. Fix them in separate changes so the
benchmark can measure each effect.

- **Clean 0 lost nine words.** The final window included "read it over
  carefully as the". Trace [`splice`](../src/parakeet/alignment.rs) and
  [`ChunkMerger::push`](../src/parakeet/chunking.rs). Preserve unmatched
  words that fill a gap before the first reliable match. Check repeated
  phrases and words that cross a cut. Never repeat or revise reported tokens.
- **Clean 2 lost 18 words.** The final 21.14 seconds produced no tokens
  even in isolation. Before `take_stable` or `take_rest`, check whether
  likely speech lacks token coverage. Test a single retry with shifted
  boundaries and more context from the retained audio. Accept it only if
  it covers the gap and agrees with neighboring words where available.
  Keep the original result if the retry fails that check. Count retries
  and unresolved gaps. Require empty output on silence.

**Pass when** both missing passages return exactly once. Target at most
five deletions across 1,509 mixed-speaker words, down from 31. Keep the
single-speaker set at or below its baseline of one deletion and 30 total
errors across 755 words. Test leading and trailing silence, damaged packets
replaced with silence, and callback cancellation.

## 3. Limit how much work each window repeats

Share sample offsets, overlap, and end-of-file handling between
[`transcribe_slice` and `transcribe_source`](../src/parakeet/chunking.rs).
Keep their different rules for revising earlier tokens. The streaming callback
promises that every reported token is final.

Keep the completed transcript for the result. Borrow only the recent tokens
that can still match the next window, including tokens that span its edge.
Move finalized tokens once. Avoid cloning the entire transcript at every merge.

**Pass when** the fixed-window path preserves each API's text, token IDs,
times, confidence, and packet counts from step 2. Concatenating callback
tokens must reproduce the returned tokens. Use synthetic 10-minute and
two-hour streams to show that temporary merge work per window stays bounded
at a fixed speech rate. Account for the growing output separately.

## 4. Test faster file transcription at pauses

Add an opt-in window policy. Start with the quietest 200 ms between 10 and
20 seconds. Cut only at a clear pause. Otherwise use the existing 30-second
window with 15 seconds of overlap. Preserve every sample, use absolute
sample offsets for timestamps, and reuse the recovery checks from step 2.

The offline prototype took 24.60 seconds against 40.47 seconds for default
streaming on seven mixed-speaker files. On four single-speaker files,
errors rose from 30 to 32. Simply reducing overlap to five seconds lost
79 words on the mixed-speaker set.

**Pass when** the complete streaming path cuts median processing time by
at least 25% against the original default on the same machine. Require
no increase in word error rate or deletions in any evaluation group.
Include a continuous passage with no usable pause and a final partial window.
Keep fixed overlap as the fallback.

## 5. Offer a live mode that favors accuracy

Test one-second feeds with 24 frames of lookahead against half-second feeds
with 16 frames. Keep local attention, 128 past frames, and depth 1. On 16
clips, deletions fell from 10 to 1 and processing time fell from 50.88 to
31.10 seconds. The median audio needed for the first stable token rose from
two to three seconds. With one-second feeds and only 16 future frames,
deletions rose to 21.

Keep the existing low-latency option. Buffer small input callbacks in the
new mode. Preserve [cache refresh and finalization](../src/parakeet/streaming.rs).
Skip draft decoding only when the caller requests final text alone.

**Pass when** the new mode uses at least 25% less processing time, loses at
most two of the 277 test words, and needs at most three seconds of audio
for the median first stable token. Report streams with no stable token
before finalization. Measure wall-clock latency separately with paced input.
Check irregular feeds, cache wraparound, and the final partial frame.

## 6. Validate models and reduce startup memory

This work can start after step 1. First reject zero attention heads and
head counts that do not divide the model width. In the
[encoder loader](../src/parakeet/conformer.rs), distinguish an absent optional
bias from a present tensor with an invalid shape. Test both malformed inputs
and valid models without biases.

Then compare the [current weight loader](../src/main.rs) with a reader
that fills each tensor's final CPU buffer directly. Validate the metadata,
offsets, shapes, and shard references before allocating. Preserve the existing
loader for unsupported formats and devices.

**Pass when** malformed inputs return descriptive errors and all four
architectures retain reference parity. Target a loading peak below 3 GiB
for TDT 0.6B v3. The single-file prototype reduced peak resident memory
from 4.72 to 2.38 GiB. Both loaders settled near 2.38 GiB. Report file-backed
and anonymous memory separately. Verify sharded models and check that
loading time and post-load memory do not regress.

## 7. Decide which changes to enable by default

Compare each change alone and the combined build with `88e5fca`. Use the
reserved recordings once the settings are fixed. For each group, require
no increase in deletions or word error rate. Check insertions on silence
separately because silence has no reference words. Confirm that timestamps
stay ordered and that the last words survive the final flush.

Keep the existing behavior for any option that misses its target. Keep
the live latency tradeoff explicit. For each supported GPU backend, verify
parity, latency, and device memory on real hardware before recommending a
change there. The CPU measurements establish no GPU results.

Run the following checks in a disposable checkout with cached dependencies
and model weights. The baseline passed 189 tests, including eight real-model
checks. Keep synthetic regression tests in the default suite.

```sh
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
HF_HUB_OFFLINE=1 cargo test --locked --offline --release -- --include-ignored --test-threads=1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --offline --no-deps
```

## Recordings

Use LibriSpeech by Vassil Panayotov, CC BY 4.0. Join each group in the
order in the [utterance manifest](../tests/fixtures/benchmark.txt) at 16 kHz
mono with no added silence. Use `test-clean` for Clean and `dev-other` for
Other and Check. The seven Clean and Other files
mix speakers. Each Check file has one speaker. For live tests, decode the
first eight clips each from Clean 0 and Other 0 individually.

Lowercase the references and predictions. Keep internal apostrophes and
split on other punctuation and whitespace. Divide the total number of word
edits by the reference word count for each group. These recordings have
already informed the plan. Keep them separate from the unseen evaluation set.
