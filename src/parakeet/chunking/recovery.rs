//! Check pending tokens before they become visible to the caller. A gap
//! earns at most one extra decode, even if the next window overlaps it.

use super::{AlignedResult, AlignedToken, Result, Window};
use std::ops::Range;

#[derive(Default)]
pub(super) struct Recovery {
    pub(super) attempts: usize,
    pub(super) unresolved: usize,
    checked_until: f64,
}

impl Recovery {
    pub(super) fn check(
        &mut self,
        window: Window<'_>,
        rate: usize,
        tokens: &mut Vec<AlignedToken>,
        pending: usize,
        generate: &mut impl FnMut(&[f32]) -> Result<AlignedResult>,
    ) {
        let offset = window.offset as f64 / rate as f64;
        let end = offset + window.samples.len() as f64 / rate as f64;
        let sample =
            |t: f64| (((t - offset) * rate as f64).round() as usize).min(window.samples.len());
        let mut covered = offset;
        // Coverage needs time order, but future merges depend on the
        // original order. Save only a disordered, unreported suffix.
        let suffix = &mut tokens[pending..];
        let original = (!suffix.is_sorted_by(|a, b| a.start() <= b.start())).then(|| {
            let original = suffix.to_vec();
            suffix.sort_by(|a, b| a.start().total_cmp(&b.start()));
            original
        });
        let start = pending + tokens[pending..].partition_point(|t| t.start() < offset);
        for i in start..=tokens.len() {
            let next = tokens.get(i).map_or(end, |t| t.start().min(end));
            let gap = covered..next;
            if let Some(t) = tokens.get(i) {
                covered = covered.max(t.end());
            }
            let unchecked = gap.start.max(self.checked_until);
            if gap.end - unchecked < 1.6
                || !active(&window.samples[sample(unchecked)..sample(gap.end)], rate)
            {
                continue;
            }

            // Use context on both sides for an interior gap. At the edges
            // the only available context is on the opposite side.
            let context = if i == start || i == tokens.len() {
                2.
            } else {
                3.
            };
            let from = sample(gap.start - context);
            let to = sample(gap.end + context);
            let mut origin = offset + from as f64 / rate as f64;
            self.checked_until = gap.end;
            self.attempts += 1;
            let retry = if from == 0 && to == window.samples.len() {
                // An unchanged crop would give the same decode. Shift the
                // first frame with 200 ms of silence and undo that shift.
                let pad = rate / 5;
                let mut shifted = vec![0.; pad];
                shifted.extend_from_slice(window.samples);
                origin -= pad as f64 / rate as f64;
                generate(&shifted)
            } else {
                generate(&window.samples[from..to])
            };
            let mut retry = match retry {
                Ok(result) => result.into_tokens(),
                Err(error) => {
                    // The primary decode already succeeded. Keep that
                    // transcript if the optional second pass cannot run.
                    log::warn!("Gap recovery failed at {:.2}s: {error}", gap.start);
                    self.unresolved += 1;
                    break;
                }
            };
            for token in &mut retry {
                token.shift(origin);
            }
            retry.retain(|t| (offset..end).contains(&t.start()));
            if fill(tokens, start, i, gap, retry) {
                return;
            }
            self.unresolved += 1;
            // Limit the extra work to one window even on corrupted audio.
            break;
        }
        if let Some(original) = original {
            tokens.truncate(pending);
            tokens.extend(original);
        }
    }
}

// Count active 20 ms frames away from the neighboring words. Require
// modulation as well as energy so silence and steady noise cannot trigger
// a retry on their own.
fn active(audio: &[f32], rate: usize) -> bool {
    let frame = (rate / 50).max(1);
    let guard = rate / 5;
    let mut count = 0;
    let mut high = 0_f32;
    let mut low = f32::INFINITY;
    for samples in audio[guard..audio.len() - guard].chunks_exact(frame) {
        let power = samples.iter().map(|x| x * x).sum::<f32>() / frame as f32;
        count += usize::from(power > 1e-7);
        high = high.max(power);
        low = low.min(power);
    }
    count * frame >= rate / 4 && high > 8. * low
}

// An isolated "the" or punctuation mark is too weak to justify a splice.
// Require two adjacent matching IDs near the same time, with lexical content.
fn anchor(old: &[AlignedToken], new: &[AlignedToken]) -> bool {
    old.iter()
        .zip(new)
        .all(|(a, b)| a.id() == b.id() && (a.start() - b.start()).abs() <= 0.48)
        && old
            .iter()
            .any(|t| t.text().chars().any(char::is_alphanumeric))
}

fn fill(
    tokens: &mut Vec<AlignedToken>,
    start: usize,
    split: usize,
    gap: Range<f64>,
    mut retry: Vec<AlignedToken>,
) -> bool {
    let mut old = split..split;
    let mut new = 0..retry.len();
    if split > start {
        // A truncated final word can disagree with the retry. Replace at
        // most the last second after an agreeing pair.
        let Some((a, b)) = tokens[start..split]
            .windows(2)
            .enumerate()
            .rev()
            .take_while(|(_, pair)| pair[1].end() >= gap.start - 1.)
            .find_map(|(a, pair)| {
                retry
                    .windows(2)
                    .rposition(|r| anchor(pair, r))
                    .map(|b| (a, b))
            })
        else {
            return false;
        };
        old.start = start + a + 2;
        new.start = b + 2;
        if old.start < split {
            // Correct a clipped word only if the new word overlaps it
            // relative to the matching pair. A later addition alone
            // does not disprove the old word.
            let Some(first) = retry.get(new.start) else {
                return false;
            };
            let delay = first.start() - retry[b + 1].end();
            let projected = tokens[old.start - 1].end() + delay;
            if projected >= tokens[old.start].end()
                || tokens[old.clone()]
                    .iter()
                    .filter(|t| t.text().starts_with(' '))
                    .count()
                    > 1
            {
                return false;
            }
        }
    }
    if split < tokens.len() {
        let Some(pair) = tokens[split..].get(..2) else {
            return false;
        };
        let Some(b) = retry.windows(2).position(|r| anchor(pair, r)) else {
            return false;
        };
        new.end = b;
    }
    let Some(add) = retry.get(new.clone()).filter(|s| !s.is_empty()) else {
        return false;
    };
    let first = add[0].start();
    let last = add[add.len() - 1].start();
    if first > gap.start + 0.8
        || last < gap.end - 0.8
        || (old.start > start && first < tokens[old.start - 1].start())
        || last > gap.end
        || add
            .windows(2)
            .any(|pair| pair[1].start() - pair[0].end() >= 1.6)
        || !add
            .iter()
            .any(|t| t.text().chars().any(char::is_alphanumeric))
    {
        return false;
    }
    tokens.splice(old, retry.drain(new));
    true
}

#[cfg(test)]
mod tests {
    use super::super::Chunking;
    use super::super::tests::{SR, VecSource, one_sentence, run_slice, run_source};
    use super::*;

    fn token(id: usize, text: &str, start: f64) -> AlignedToken {
        AlignedToken::new(id, text.to_owned(), start, 0.2, 0.99)
    }

    fn spoken(seconds: usize) -> Vec<f32> {
        (0..seconds * SR)
            .map(|i| if i % SR < SR / 2 { 0.04 } else { 0. })
            .collect()
    }

    fn windows() -> Chunking {
        Chunking::new(6., 3.).unwrap().with_recovery()
    }

    #[test]
    fn empty_final_window_can_correct_a_clipped_word_before_reporting() {
        // The first decode ends with a truncated name. The next window is
        // empty despite speech in its tail, as in Clean 2.
        let mut source = VecSource {
            data: [vec![0.; 6 * SR], spoken(3)].concat(),
            pos: 0,
        };
        let mut calls = 0;
        let mut reported = vec![];
        let result = run_source(
            &mut source,
            windows(),
            |audio| {
                calls += 1;
                Ok(one_sentence(match calls {
                    1 => vec![
                        token(0, " Your", 1.),
                        token(1, " story", 5.),
                        token(2, " said", 5.2),
                        token(3, " Captain", 5.4),
                        token(4, ".", 5.8),
                    ],
                    2 => vec![],
                    3 => {
                        assert_eq!(audio.len(), 5 * SR);
                        vec![
                            token(1, " story", 1.08),
                            token(2, " said", 1.28),
                            token(5, " Kenneth", 1.48),
                            token(6, " and", 2.2),
                            token(7, " are", 3.),
                            token(8, " interested", 4.),
                            token(9, ".", 4.8),
                        ]
                    }
                    _ => panic!("more than one retry"),
                }))
            },
            |p| {
                reported.extend_from_slice(p.new_tokens);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, 3);
        assert_eq!(result.text(), "Your story said Kenneth and are interested.");
        assert_eq!(result.recovery_attempts(), 1);
        assert_eq!(result.unresolved_gaps(), 0);
        assert_eq!(
            serde_json::to_value(&reported).unwrap(),
            serde_json::to_value(result.tokens()).unwrap()
        );
        assert_eq!(reported.last().unwrap().start(), 8.8);
    }

    #[test]
    fn interior_gap_needs_both_neighbors_and_continuous_coverage() {
        let old = vec![
            token(1, " its", 0.6),
            token(2, " waters", 0.8),
            token(3, " Better", 4.),
            token(4, " go", 4.2),
        ];
        let mut good = old.clone();
        good.splice(
            2..2,
            [
                token(5, " I", 1.3),
                token(6, " had", 2.2),
                token(7, " to", 3.5),
            ],
        );
        for bad in [0, 1, 3, 5, 6] {
            let mut retry = good.clone();
            retry.remove(bad);
            let mut tokens = old.clone();
            assert!(!fill(&mut tokens, 0, 2, 1.0..4., retry));
            assert_eq!(
                serde_json::to_value(tokens).unwrap(),
                serde_json::to_value(&old).unwrap()
            );
        }
        let mut tokens = old;
        assert!(fill(&mut tokens, 0, 2, 1.0..4., good.clone()));
        assert_eq!(
            serde_json::to_value(tokens).unwrap(),
            serde_json::to_value(good).unwrap()
        );
    }

    #[test]
    fn later_speech_does_not_disprove_a_word_before_a_gap() {
        let mut tokens = vec![
            token(1, " a", 0.),
            token(2, " b", 0.2),
            token(3, " correct", 0.8),
        ];
        let mut retry = tokens[..2].to_vec();
        retry.extend([
            token(4, " here", 1.1),
            token(5, " we", 2.2),
            token(6, " go", 3.5),
        ]);
        assert!(!fill(&mut tokens, 0, 3, 1.0..4., retry));
        assert_eq!(tokens.last().unwrap().text(), " correct");
    }

    #[test]
    fn a_retry_error_preserves_the_first_pass_and_its_callbacks() {
        let mut source = VecSource {
            data: spoken(6),
            pos: 0,
        };
        let mut calls = 0;
        let mut reported = Vec::new();
        let result = run_source(
            &mut source,
            windows(),
            |_| {
                calls += 1;
                if calls == 1 {
                    return Ok(one_sentence(vec![
                        token(1, " Keep", 0.2),
                        token(2, " this", 0.6),
                    ]));
                }
                candle::bail!("retry failed")
            },
            |p| {
                reported.extend_from_slice(p.new_tokens);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(result.text(), "Keep this");
        assert_eq!(
            (result.recovery_attempts(), result.unresolved_gaps()),
            (1, 1)
        );
        assert_eq!(
            serde_json::to_value(reported).unwrap(),
            serde_json::to_value(result.tokens()).unwrap()
        );
    }

    #[test]
    fn rejected_retry_preserves_pending_order_for_the_next_merge() {
        let audio = spoken(6);
        let window = Window {
            offset: 0,
            samples: &audio,
            overlap_secs: 0.,
            next_offset: 3 * SR,
            last: false,
        };
        let mut tokens = vec![
            token(0, " Stable", 0.),
            token(1, " one", 1.),
            token(2, " two", 0.8),
        ];
        let original = serde_json::to_value(&tokens).unwrap();
        let mut stats = Recovery::default();
        stats.check(window, SR, &mut tokens, 1, &mut |_| {
            Ok(one_sentence(vec![]))
        });
        assert_eq!(stats.unresolved, 1);
        assert_eq!(serde_json::to_value(tokens).unwrap(), original);
    }

    #[test]
    fn primary_decode_errors_still_stop_transcription() {
        let error =
            run_slice(&spoken(6), windows(), |_| candle::bail!("primary failed")).unwrap_err();
        assert!(error.to_string().contains("primary failed"));
    }

    #[test]
    fn failed_retry_is_counted_once_across_overlapping_windows() {
        let mut audio = vec![0.; 9 * SR];
        audio[3 * SR..6 * SR].copy_from_slice(&spoken(3));
        let mut calls = 0;
        let result = run_slice(&audio, windows(), |_| {
            calls += 1;
            Ok(one_sentence(vec![]))
        })
        .unwrap();
        assert!(result.text().is_empty());
        assert_eq!(calls, 3);
        assert_eq!(
            (result.recovery_attempts(), result.unresolved_gaps()),
            (1, 1)
        );
    }

    #[test]
    fn silence_and_steady_noise_do_not_trigger_a_retry() {
        for level in [0., 0.01] {
            let mut audio = vec![level; 6 * SR];
            audio[3 * SR..4 * SR].copy_from_slice(&spoken(1));
            let result = run_slice(&audio, windows(), |_| {
                Ok(one_sentence(vec![
                    token(1, " here", 3.),
                    token(2, " now", 3.8),
                ]))
            })
            .unwrap();
            assert_eq!(result.recovery_attempts(), 0);
            let result = run_slice(&vec![level; 8 * SR], windows(), |_| {
                Ok(one_sentence(vec![]))
            })
            .unwrap();
            assert_eq!(result.recovery_attempts(), 0);
            assert!(result.text().is_empty());
        }
    }

    #[test]
    fn shifted_retry_undoes_padding_and_respects_callback_cancellation() {
        let mut source = VecSource {
            data: spoken(11),
            pos: 0,
        };
        let mut calls = 0;
        let result = run_source(
            &mut source,
            windows(),
            |audio| {
                calls += 1;
                if calls == 1 {
                    return Ok(one_sentence(vec![]));
                }
                assert_eq!(audio.len(), 6 * SR + SR / 5);
                Ok(one_sentence(
                    (0..6).map(|i| token(i, " x", i as f64 + 0.5)).collect(),
                ))
            },
            |p| {
                assert_eq!(p.new_tokens.len(), 3);
                assert!((p.new_tokens[0].start() - 0.3).abs() < 1e-6);
                candle::bail!("stop now")
            },
        );
        assert!(result.unwrap_err().to_string().contains("stop now"));
        assert_eq!(calls, 2);
        assert_eq!(source.pos, 6 * SR);
    }
}
