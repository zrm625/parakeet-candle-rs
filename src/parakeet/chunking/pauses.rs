//! Optional disjoint windows. The quiet interval stays in the audio, half on
//! either side of the cut. All distances here are in samples.

use super::WindowSamples;

pub(super) fn find_cut(audio: &[f32], size: WindowSamples, overlap: usize) -> Option<usize> {
    let rate = size.sample_rate;
    let step = (rate / 100).max(1);
    let half = (rate / 10).max(1);
    if audio.len() <= rate.saturating_mul(20) {
        return None;
    }
    // Leave at least three seconds for the last window. After a fallback
    // decode, never end a window inside audio the previous one already saw.
    let first = (10 * rate).max(overlap + half).max(size.hop_length);
    let last = (20 * rate).min(audio.len().checked_sub((3 * rate).max(size.hop_length))?);
    if first > last {
        return None;
    }

    let power = |slice: &[f32]| slice.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    let mut best = first;
    let mut energy = power(&audio[first - half..first + half]);
    let mut quietest = energy;
    for mid in (first + step..=last).step_by(step) {
        energy += power(&audio[mid + half - step..mid + half])
            - power(&audio[mid - half - step..mid - half]);
        if energy < quietest {
            quietest = energy;
            best = mid;
        }
    }
    // Require a quiet absolute level (-50 dBFS) and a 25 dB drop relative
    // to the signal. A steady hum or quiet continuous speech is not a pause.
    let mean = power(&audio[..best]) / best as f64;
    let quiet = quietest / (2 * half) as f64;
    (quiet <= 1e-5 && quiet * 316.23 < mean).then_some(best)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{SR, VecSource, one_sentence, run_slice, run_source};
    use super::super::{AlignedToken, Chunking};
    use super::*;

    fn policy() -> Chunking {
        Chunking::new(30.0, 15.0).unwrap().with_pause_splitting()
    }

    fn pause(audio: &mut [f32], second: usize, level: f32) {
        let center = second * SR;
        audio[center - SR / 10..center + SR / 10].fill(level);
    }

    #[test]
    fn cut_requires_a_quiet_interval_and_a_drop_from_surrounding_audio() {
        let size = policy().window(SR, 2).unwrap();
        for level in [0.0, 0.001, 0.25] {
            assert_eq!(find_cut(&vec![level; 30 * SR], size, 0), None);
        }
        let mut audio = vec![0.25; 30 * SR];
        pause(&mut audio, 12, 0.01);
        assert_eq!(find_cut(&audio, size, 0), None);
        pause(&mut audio, 12, 0.001);
        pause(&mut audio, 17, 0.0);
        assert_eq!(find_cut(&audio, size, 0), Some(17 * SR));
    }

    #[test]
    fn cut_leaves_enough_audio_for_the_final_window() {
        let size = policy().window(SR, 2).unwrap();
        let mut audio = vec![0.25; 21 * SR];
        pause(&mut audio, 19, 0.0);
        assert_eq!(find_cut(&audio, size, 0), None);
        pause(&mut audio, 18, 0.0);
        assert_eq!(find_cut(&audio, size, 0), Some(18 * SR));
        assert_eq!(find_cut(&audio[..20 * SR], size, 0), None);
    }

    /// Each non-silent sample has a unique value, so a missing or repeated
    /// sample fails the check even if it leaves the window length unchanged.
    fn check_windows(seconds: usize, pauses: &[usize], expected: &[(usize, usize)]) {
        let mut audio: Vec<_> = (0..seconds * SR)
            .map(|i| 0.125 + i as f32 / 65536.0)
            .collect();
        for &second in pauses {
            pause(&mut audio, second, 0.0);
        }
        let decoder = || {
            let mut windows = expected.iter();
            let audio = &audio;
            move |samples: &[f32]| {
                let &(start, end) = windows.next().expect("extra decode");
                assert!(samples == &audio[start * SR..end * SR], "{start}..{end}");
                Ok(one_sentence(
                    (start..end)
                        .map(|id| {
                            let at = (id - start) as f64 + 0.25;
                            AlignedToken::new(id, format!(" t{id}"), at, 0.5, 1.0)
                        })
                        .collect(),
                ))
            }
        };
        let sliced = run_slice(&audio, policy(), decoder()).unwrap();
        let mut source = VecSource {
            data: audio.clone(),
            pos: 0,
        };
        let mut seen = Vec::new();
        let mut callbacks = 0;
        let streamed = run_source(&mut source, policy(), decoder(), |progress| {
            assert_eq!(progress.done, callbacks == expected.len());
            seen.extend_from_slice(progress.new_tokens);
            if progress.done {
                assert_eq!(progress.processed_secs, seconds as f64);
                assert_eq!(progress.total_tokens, seconds);
            } else {
                let (start, end) = expected[callbacks];
                assert_eq!(progress.processed_secs, (start + 30).min(seconds) as f64);
                assert_eq!(progress.total_tokens, end);
                let boundary = expected
                    .get(callbacks + 1)
                    .map_or(start + 15, |next| next.0);
                assert_eq!(seen.len(), boundary.min(end));
            }
            callbacks += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(callbacks, expected.len() + 1);
        assert_eq!(source.pos, audio.len());
        assert_eq!(
            serde_json::to_value(&sliced).unwrap(),
            serde_json::to_value(&streamed).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&seen).unwrap(),
            serde_json::to_value(streamed.tokens()).unwrap()
        );
        assert_eq!(seen.len(), seconds);
        for (id, token) in seen.iter().enumerate() {
            assert_eq!((token.id(), token.start()), (id, id as f64 + 0.25));
        }
    }

    #[test]
    fn disjoint_cuts_keep_every_sample_even_after_the_reader_reaches_eof() {
        // The 26..48 buffer is already a partial read but contains a cut.
        check_windows(48, &[12, 26, 39], &[(0, 12), (12, 26), (26, 39), (39, 48)]);
    }

    #[test]
    fn a_pause_after_fallback_must_extend_beyond_the_previous_window() {
        // The 27 s pause is inside the 15 s overlap. The next one at 32 s
        // is eligible, and the following window has no overlap at all.
        check_windows(66, &[27, 32], &[(0, 30), (15, 32), (32, 62), (47, 66)]);
    }

    #[test]
    fn continuous_audio_uses_fixed_windows_until_exact_eof() {
        check_windows(60, &[], &[(0, 30), (15, 45), (30, 60)]);
    }
}
