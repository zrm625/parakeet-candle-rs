//! Levenshtein distance with the same tie break as the CPU review. Keep two
//! rows, including the current deletion run for each path, instead of a matrix.

use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Score {
    pub words: usize,
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
    pub longest_deletion: usize,
    /// Fraction of reference words. Undefined for silence.
    pub wer: Option<f64>,
    #[serde(skip)]
    run: usize,
}

impl Score {
    fn edits(self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }

    fn delete(mut self) -> Self {
        self.deletions += 1;
        self.run += 1;
        self.longest_deletion = self.longest_deletion.max(self.run);
        self
    }
}

// English LibriSpeech references. Preserve apostrophes within words only.
fn words(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut word = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_alphanumeric() {
            word.push(c.to_ascii_lowercase());
        } else if matches!(c, '\'' | '’')
            && !word.is_empty()
            && chars.peek().is_some_and(char::is_ascii_alphanumeric)
        {
            word.push('\'');
        } else if !word.is_empty() {
            result.push(std::mem::take(&mut word));
        }
    }
    if !word.is_empty() {
        result.push(word);
    }
    result
}

pub fn score(reference: &str, text: &str) -> Score {
    let reference = words(reference);
    let hypothesis = words(text);
    let mut prev: Vec<_> = (0..=hypothesis.len())
        .map(|insertions| Score {
            insertions,
            ..Score::default()
        })
        .collect();
    let mut row = prev.clone();
    for a in &reference {
        row[0] = prev[0].delete();
        for (j, b) in hypothesis.iter().enumerate() {
            // On equal distance, prefer a match or substitution, then deletion.
            let mut best = Score {
                substitutions: prev[j].substitutions + usize::from(a != b),
                run: 0,
                ..prev[j]
            };
            if prev[j + 1].edits() + 1 < best.edits() {
                best = prev[j + 1].delete();
            }
            if row[j].edits() + 1 < best.edits() {
                best = Score {
                    insertions: row[j].insertions + 1,
                    run: 0,
                    ..row[j]
                };
            }
            row[j + 1] = best;
        }
        std::mem::swap(&mut prev, &mut row);
    }
    let mut score = prev[hypothesis.len()];
    score.words = reference.len();
    score.wer = (!reference.is_empty()).then(|| score.edits() as f64 / score.words as f64);
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_preserves_contractions() {
        assert_eq!(score("It's 'ONE' book.", "IT’S ONE-book!").wer, Some(0.0));
    }

    #[test]
    fn counts_runs_and_ties() {
        let s = score("one two three four five six", "one four six");
        assert_eq!((s.words, s.deletions, s.longest_deletion), (6, 3, 2));
        assert_eq!(s.wer, Some(0.5));
        let s = score("a b", "b a");
        assert_eq!((s.substitutions, s.deletions, s.insertions), (2, 0, 0));
        assert_eq!(score("a b", "").longest_deletion, 2);
    }

    #[test]
    fn silence_counts_insertions_without_a_denominator() {
        let s = score("", "two words");
        assert_eq!((s.insertions, s.wer), (2, None));
    }
}
