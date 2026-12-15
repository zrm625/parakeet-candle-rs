/// One decoded token with its timing in seconds.
///
/// `end` is always `start + duration`. The fields are private so that the
/// two can't drift apart.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AlignedToken {
    id: usize,
    text: String,
    start: f64,
    duration: f64,
    confidence: f64,
    end: f64,
}

impl AlignedToken {
    /// Creates a token that starts at `start` seconds and lasts `duration`
    /// seconds.
    #[must_use]
    pub fn new(id: usize, text: String, start: f64, duration: f64, confidence: f64) -> Self {
        Self {
            id,
            text,
            start,
            duration,
            confidence,
            end: start + duration,
        }
    }

    /// Vocabulary id.
    #[must_use]
    pub fn id(&self) -> usize {
        self.id
    }

    /// Decoded text. A leading space starts a new word.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Start time in seconds.
    #[must_use]
    pub fn start(&self) -> f64 {
        self.start
    }

    /// Duration in seconds.
    #[must_use]
    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// End time in seconds, `start + duration`.
    #[must_use]
    pub fn end(&self) -> f64 {
        self.end
    }

    /// Decoder confidence in `[0, 1]`.
    #[must_use]
    pub fn confidence(&self) -> f64 {
        self.confidence
    }

    /// Moves the token `secs` seconds later, keeping its duration.
    pub(crate) fn shift(&mut self, secs: f64) {
        self.start += secs;
        self.end = self.start + self.duration;
    }
}

/// Consecutive tokens grouped into one sentence; see [`SentenceConfig`].
///
/// Every field is derived from the tokens, which are sorted by start time:
/// `text` joins their text in that order, `start` is the earliest token start,
/// `end` is the latest token end, and `confidence` is the geometric mean of
/// their confidences. A sentence without tokens has empty text, spans
/// `0.0..0.0` and has confidence 1.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AlignedSentence {
    text: String,
    tokens: Vec<AlignedToken>,
    start: f64,
    end: f64,
    duration: f64,
    confidence: f64,
}

impl AlignedSentence {
    pub(crate) fn new(mut tokens: Vec<AlignedToken>) -> Self {
        tokens.sort_by(|a, b| a.start.total_cmp(&b.start));
        let text = tokens.iter().map(|t| t.text.as_str()).collect();
        let (start, end) = if tokens.is_empty() {
            (0.0, 0.0)
        } else {
            let end = tokens
                .iter()
                .map(|t| t.end)
                .fold(f64::NEG_INFINITY, f64::max);
            (tokens[0].start, end)
        };
        let confidence = if tokens.is_empty() {
            1.0
        } else {
            let log_sum = tokens
                .iter()
                .map(|t| (t.confidence + 1e-10).ln())
                .sum::<f64>();
            (log_sum / tokens.len() as f64).exp()
        };
        Self {
            text,
            tokens,
            start,
            end,
            duration: end - start,
            confidence,
        }
    }

    /// The tokens' text joined in start order.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Tokens sorted by start time.
    #[must_use]
    pub fn tokens(&self) -> &[AlignedToken] {
        &self.tokens
    }

    /// Earliest token start in seconds.
    #[must_use]
    pub fn start(&self) -> f64 {
        self.start
    }

    /// Latest token end in seconds. A token that starts earlier can end
    /// later than the last one.
    #[must_use]
    pub fn end(&self) -> f64 {
        self.end
    }

    /// `end - start` in seconds.
    #[must_use]
    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Geometric mean of the token confidences.
    #[must_use]
    pub fn confidence(&self) -> f64 {
        self.confidence
    }
}

/// A transcription: sentences in order, and their joined text.
///
/// `text` is the sentences' text joined in order, with leading and trailing
/// whitespace trimmed.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AlignedResult {
    text: String,
    sentences: Vec<AlignedSentence>,
    replaced_packets: usize,
    #[serde(skip)]
    recovery_attempts: usize,
    #[serde(skip)]
    unresolved_gaps: usize,
}

impl AlignedResult {
    pub(crate) fn new(sentences: Vec<AlignedSentence>) -> Self {
        let text = sentences
            .iter()
            .map(|s| s.text.as_str())
            .collect::<String>();
        Self {
            text: text.trim().to_string(),
            sentences,
            replaced_packets: 0,
            recovery_attempts: 0,
            unresolved_gaps: 0,
        }
    }

    /// Number of extra decodes triggered by suspected missing speech.
    #[must_use]
    pub fn recovery_attempts(&self) -> usize {
        self.recovery_attempts
    }

    /// Number of retried gaps where we kept the original tokens because
    /// the extra decode failed, lacked coverage or disagreed with its neighbors.
    #[must_use]
    pub fn unresolved_gaps(&self) -> usize {
        self.unresolved_gaps
    }

    pub(crate) fn with_recovery_stats(mut self, attempts: usize, unresolved: usize) -> Self {
        self.recovery_attempts = attempts;
        self.unresolved_gaps = unresolved;
        self
    }

    /// Records that `count` undecodable packets of the input file were
    /// replaced with silence.
    pub(crate) fn with_replaced_packets(mut self, count: usize) -> Self {
        self.replaced_packets = count;
        self
    }

    /// How many packets of the input file failed to decode and were
    /// replaced with silence; see
    /// [`UndecodablePackets::ReplaceWithSilence`](crate::parakeet::UndecodablePackets::ReplaceWithSilence).
    /// Always 0 for a result that wasn't read from a file with that option.
    #[must_use]
    pub fn replaced_packets(&self) -> usize {
        self.replaced_packets
    }

    /// The sentences' text joined in order and trimmed.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Sentences in order.
    #[must_use]
    pub fn sentences(&self) -> &[AlignedSentence] {
        &self.sentences
    }

    pub fn tokens(&self) -> Vec<AlignedToken> {
        self.iter_tokens().cloned().collect()
    }

    /// Moves a decoded window's tokens into the merger without cloning their text.
    pub(crate) fn into_tokens(self) -> Vec<AlignedToken> {
        self.sentences.into_iter().flat_map(|s| s.tokens).collect()
    }

    /// Iterate over all tokens without cloning. Prefer this over `tokens()`
    /// when ownership is not needed.
    pub fn iter_tokens(&self) -> impl Iterator<Item = &AlignedToken> {
        self.sentences.iter().flat_map(|s| s.tokens.iter())
    }
}

#[derive(Debug, Clone, Default)]
pub struct SentenceConfig {
    pub max_words: Option<usize>,
    pub silence_gap: Option<f64>,
    pub max_duration: Option<f64>,
}

#[cfg(test)]
#[must_use]
pub(crate) fn tokens_to_sentences(
    tokens: &[AlignedToken],
    config: &SentenceConfig,
) -> Vec<AlignedSentence> {
    into_sentences(tokens.iter().cloned(), config)
}

/// Groups tokens into sentences, splitting in input order. Each sentence then
/// sorts its own tokens by start time and builds its text from them; see
/// [`AlignedSentence`].
///
/// A sentence ends after a token containing `!` or `?` (ASCII or full-width)
/// or `。`, or a `.` followed by a new word or the end of input. It also ends
/// when a limit in `config` is reached: word count, a silence gap before the
/// next token, or sentence duration.
/// Takes ownership of decoded tokens so the final transcript can reuse their text.
pub(crate) fn into_sentences(
    tokens: impl IntoIterator<Item = AlignedToken>,
    config: &SentenceConfig,
) -> Vec<AlignedSentence> {
    let mut tokens = tokens.into_iter().peekable();
    let mut sentences = Vec::new();
    let mut current: Vec<AlignedToken> = Vec::new();
    let mut words = 0;

    while let Some(token) = tokens.next() {
        let next = tokens.peek();
        let is_punctuation = token.text.contains(['!', '?', '。', '？', '！'])
            || (token.text.contains('.') && next.is_none_or(|t| t.text.contains(' ')));
        let is_word_limit = if let Some(max) = config.max_words {
            words += usize::from(token.text.contains(' '));
            next.is_some_and(|t| words + usize::from(t.text.contains(' ')) > max)
        } else {
            false
        };
        let is_long_silence = config
            .silence_gap
            .is_some_and(|gap| next.is_some_and(|t| t.start - token.end >= gap));
        let is_over_duration = config.max_duration.is_some_and(|max| {
            let start = current.first().map_or(token.start, |t| t.start);
            token.end - start >= max
        });

        current.push(token);
        if is_punctuation || is_word_limit || is_long_silence || is_over_duration {
            sentences.push(AlignedSentence::new(std::mem::take(&mut current)));
            words = 0;
        }
    }

    if !current.is_empty() {
        sentences.push(AlignedSentence::new(current));
    }
    sentences
}

/// Merges the tokens of two overlapping audio chunks, `a` followed by `b`.
///
/// Both slices must use the same time origin, so shift chunk-relative
/// timestamps by the chunk's offset first. Each slice is matched in its own
/// order, and neither needs to be sorted by time. `overlap_duration` is the
/// chunk overlap in seconds. Tokens match when they have the same id and
/// their start times differ by less than half of it.
///
/// Keeps `a` up to the longest contiguous run of matching tokens in the
/// overlap, then continues with `b`. A prefix of `b` that fills an uncovered
/// gap before the run can also survive (see [`splice`]). If that run covers
/// fewer than half of `a`'s overlap tokens, uses the longest common subsequence
/// instead. If every token in `a` ends by the earliest start in `b`, concatenates them.
/// If either overlap region has fewer than two tokens, or no tokens match,
/// cuts at the midpoint between the latest end in `a` and the earliest start
/// in `b`: tokens that start before the cut come from `a`, the rest from `b`.
#[must_use]
pub(crate) fn merge_overlapping(
    a: &[AlignedToken],
    b: &[AlignedToken],
    overlap_duration: f64,
) -> Vec<AlignedToken> {
    merge_longest_contiguous(a, b, overlap_duration)
        .unwrap_or_else(|| merge_longest_common_subsequence(a, b, overlap_duration))
}

/// How two chunks overlap in time.
enum Overlap {
    /// The chunks can't be matched token by token, and this is their merge.
    Merged(Vec<AlignedToken>),
    /// Indices into `a` and `b` of the tokens in the overlap, in slice order.
    /// Each side has at least two. `midpoint` is halfway between the latest
    /// end in `a` and the earliest start in `b`.
    Region {
        a: Vec<usize>,
        b: Vec<usize>,
        midpoint: f64,
    },
}

/// Finds the tokens of `a` and `b` that lie in their overlap.
///
/// The overlap starts `overlap_duration` before the earliest start in `b` and
/// ends `overlap_duration` after the latest end in `a`.
fn find_overlap(a: &[AlignedToken], b: &[AlignedToken], overlap_duration: f64) -> Overlap {
    if a.is_empty() || b.is_empty() {
        return Overlap::Merged(a.iter().chain(b).cloned().collect());
    }
    let a_end = a.iter().map(|t| t.end).fold(f64::NEG_INFINITY, f64::max);
    let b_start = b.iter().map(|t| t.start).fold(f64::INFINITY, f64::min);
    if a_end <= b_start {
        return Overlap::Merged(a.iter().chain(b).cloned().collect());
    }

    let overlap_a: Vec<usize> = (0..a.len())
        .filter(|&i| a[i].end > b_start - overlap_duration)
        .collect();
    let overlap_b: Vec<usize> = (0..b.len())
        .filter(|&j| b[j].start < a_end + overlap_duration)
        .collect();
    let midpoint = (a_end + b_start) / 2.0;
    if overlap_a.len() < 2 || overlap_b.len() < 2 {
        return Overlap::Merged(split_at(a, b, midpoint));
    }
    Overlap::Region {
        a: overlap_a,
        b: overlap_b,
        midpoint,
    }
}

/// Keeps the tokens of `a` that start before `cutoff` and those of `b` that
/// start at or after it.
///
/// Each token goes to the side that owns its start, so a word that straddles
/// the cut is kept once, from `a`, instead of being dropped from both sides.
fn split_at(a: &[AlignedToken], b: &[AlignedToken], cutoff: f64) -> Vec<AlignedToken> {
    a.iter()
        .filter(|t| t.start < cutoff)
        .chain(b.iter().filter(|t| t.start >= cutoff))
        .cloned()
        .collect()
}

fn tokens_match(x: &AlignedToken, y: &AlignedToken, overlap_duration: f64) -> bool {
    x.id == y.id && (x.start - y.start).abs() < overlap_duration / 2.0
}

/// Finds the first pair after a gap in `a` filled by the start of `b`.
/// Ordinary matching can pair short words or punctuation several seconds
/// apart. Ignore such pairs before the gap only if the windows agree on
/// two consecutive tokens at the same time where `a` resumes.
fn prefix_in_gap(
    a: &[AlignedToken],
    b: &[AlignedToken],
    pairs: &[(usize, usize)],
) -> Option<usize> {
    // A small shift between windows can make already matched speech look
    // uncovered. Never copy the start of b if it's already a match.
    if pairs.first()?.1 == 0 {
        return None;
    }
    let start = b[0].start;
    let k = pairs.iter().position(|&(i, _)| a[i].start >= start)?;
    let (i, j) = pairs[k];
    let same_time = |x: &AlignedToken, y: &AlignedToken| {
        x.start == y.start || x.start.max(y.start) < x.end.min(y.end)
    };
    if pairs.get(k + 1) != Some(&(i + 1, j + 1))
        || !same_time(&a[i], &b[j])
        || !same_time(&a[i + 1], &b[j + 1])
    {
        return None;
    }

    // The longest run can omit a matching token right at the left edge.
    // Treat a repeat within one token duration of that edge as ambiguous.
    if a[..i].last().is_some_and(|t| {
        b[..j]
            .iter()
            .any(|u| t.id == u.id && u.start - t.end < u.duration.max(t.duration))
    }) {
        return None;
    }

    // Copy only whole words, in order, entirely between the earlier tokens
    // and the first match. A token straddling either edge rules out a repair.
    let end = a[i].start;
    if !b[0].text.starts_with(' ')
        || !b[j].text.starts_with(' ')
        || !b[..=j].is_sorted_by(|x, y| x.start <= y.start)
        || a[..i].iter().any(|t| t.end >= start)
        || a[i..].iter().any(|t| t.start < end)
        || b[..j].iter().any(|t| t.end > end)
    {
        return None;
    }
    Some(k)
}

/// Joins `a` and `b` at `pairs`, matching indices into `a` and `b` that
/// increase on both sides.
///
/// Keeps `a` before the first pair, plus the prefix of `b` if it fills a
/// gap. Between pairs it keeps whichever side has more tokens, preferring
/// `a` on a tie. After the last pair it keeps `b`.
fn splice(a: &[AlignedToken], b: &[AlignedToken], pairs: &[(usize, usize)]) -> Vec<AlignedToken> {
    let gap = prefix_in_gap(a, b, pairs);
    let pairs = &pairs[gap.unwrap_or(0)..];
    let (Some(&(first_a, first_b)), Some(&(_, last_b))) = (pairs.first(), pairs.last()) else {
        unreachable!("splice needs at least one matching pair");
    };
    let mut result = a[..first_a].to_vec();
    if gap.is_some() {
        result.extend_from_slice(&b[..first_b]);
    }
    for (k, &(idx_a, idx_b)) in pairs.iter().enumerate() {
        result.push(a[idx_a].clone());
        if let Some(&(next_a, next_b)) = pairs.get(k + 1) {
            let gap_a = &a[idx_a + 1..next_a];
            let gap_b = &b[idx_b + 1..next_b];
            result.extend_from_slice(if gap_b.len() > gap_a.len() {
                gap_b
            } else {
                gap_a
            });
        }
    }
    result.extend_from_slice(&b[last_b + 1..]);
    result
}

/// Returns `None` when the longest contiguous run is too short to trust.
fn merge_longest_contiguous(
    a: &[AlignedToken],
    b: &[AlignedToken],
    overlap_duration: f64,
) -> Option<Vec<AlignedToken>> {
    let (overlap_a, overlap_b) = match find_overlap(a, b, overlap_duration) {
        Overlap::Merged(merged) => return Some(merged),
        Overlap::Region { a, b, .. } => (a, b),
    };
    let matches =
        |i: usize, j: usize| tokens_match(&a[overlap_a[i]], &b[overlap_b[j]], overlap_duration);

    let mut best: Vec<(usize, usize)> = Vec::new();
    for i in 0..overlap_a.len() {
        for j in 0..overlap_b.len() {
            let run: Vec<(usize, usize)> = (i..overlap_a.len())
                .zip(j..overlap_b.len())
                .take_while(|&(k, l)| matches(k, l))
                .map(|(k, l)| (overlap_a[k], overlap_b[l]))
                .collect();
            if run.len() > best.len() {
                best = run;
            }
        }
    }

    if best.is_empty() || best.len() < overlap_a.len() / 2 {
        return None;
    }
    Some(splice(a, b, &best))
}

fn merge_longest_common_subsequence(
    a: &[AlignedToken],
    b: &[AlignedToken],
    overlap_duration: f64,
) -> Vec<AlignedToken> {
    let (overlap_a, overlap_b, midpoint) = match find_overlap(a, b, overlap_duration) {
        Overlap::Merged(merged) => return merged,
        Overlap::Region { a, b, midpoint } => (a, b, midpoint),
    };
    let matches =
        |i: usize, j: usize| tokens_match(&a[overlap_a[i]], &b[overlap_b[j]], overlap_duration);

    let mut dp = vec![vec![0usize; overlap_b.len() + 1]; overlap_a.len() + 1];
    for i in 1..=overlap_a.len() {
        for j in 1..=overlap_b.len() {
            dp[i][j] = if matches(i - 1, j - 1) {
                dp[i - 1][j - 1] + 1
            } else {
                dp[i - 1][j].max(dp[i][j - 1])
            };
        }
    }

    let mut pairs = Vec::new();
    let mut i = overlap_a.len();
    let mut j = overlap_b.len();
    while i > 0 && j > 0 {
        if matches(i - 1, j - 1) {
            pairs.push((overlap_a[i - 1], overlap_b[j - 1]));
            i -= 1;
            j -= 1;
        } else if dp[i - 1][j] > dp[i][j - 1] {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    pairs.reverse();

    if pairs.is_empty() {
        return split_at(a, b, midpoint);
    }
    splice(a, b, &pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(id: usize, text: &str, start: f64, dur: f64) -> AlignedToken {
        AlignedToken::new(id, text.to_string(), start, dur, 0.9)
    }

    #[test]
    fn aligned_token_end_computed() {
        let t = AlignedToken::new(0, "hi".to_string(), 1.0, 0.5, 0.9);
        assert!((t.end - 1.5).abs() < 1e-10);
    }

    #[test]
    fn aligned_sentence_computes_span() {
        let tokens = vec![tok(0, " hello", 0.0, 0.5), tok(1, " world", 0.6, 0.4)];
        let sentence = AlignedSentence::new(tokens);
        assert!((sentence.start - 0.0).abs() < 1e-10);
        assert!((sentence.end - 1.0).abs() < 1e-10);
        assert!((sentence.duration - 1.0).abs() < 1e-10);
    }

    #[test]
    fn shift_moves_start_and_end() {
        let mut t = tok(0, " hi", 1.0, 0.5);
        t.shift(2.0);
        assert_eq!((t.start(), t.duration(), t.end()), (3.0, 0.5, 3.5));
    }

    #[test]
    fn sentence_end_is_latest_token_end() {
        // The token that starts last is not the one that ends last.
        let sentence = AlignedSentence::new(vec![tok(0, " a", 0.0, 3.0), tok(1, " b", 1.0, 0.1)]);
        assert_eq!((sentence.start(), sentence.end()), (0.0, 3.0));
        assert_eq!(sentence.duration(), 3.0);
    }

    #[test]
    fn sentence_text_follows_token_order() {
        // A merge can hand over tokens out of time order.
        let tokens = vec![tok(1, " world", 1.0, 0.5), tok(0, " hello", 0.0, 0.5)];
        let sentences = tokens_to_sentences(&tokens, &SentenceConfig::default());
        assert_eq!(sentences.len(), 1);
        assert_eq!(sentences[0].text(), " hello world");
        let ids: Vec<usize> = sentences[0].tokens().iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![0, 1]);

        let result = AlignedResult::new(sentences);
        let joined: String = result.iter_tokens().map(|t| t.text()).collect();
        assert_eq!(result.text(), joined.trim());
    }

    #[test]
    fn aligned_sentence_empty_tokens() {
        let sentence = AlignedSentence::new(vec![]);
        assert!((sentence.confidence - 1.0).abs() < 1e-10);
    }

    #[test]
    fn tokens_to_sentences_splits_on_period() {
        let tokens = vec![
            tok(0, " Hello", 0.0, 0.3),
            tok(1, ".", 0.3, 0.1),
            tok(2, " World", 0.5, 0.3),
        ];
        let config = SentenceConfig::default();
        let sentences = tokens_to_sentences(&tokens, &config);
        assert_eq!(sentences.len(), 2, "expected 2 sentences: {sentences:?}");
    }

    #[test]
    fn tokens_to_sentences_splits_on_question_mark() {
        let tokens = vec![
            tok(0, " Really", 0.0, 0.3),
            tok(1, "?", 0.3, 0.1),
            tok(2, " Yes", 0.5, 0.3),
        ];
        let sentences = tokens_to_sentences(&tokens, &SentenceConfig::default());
        assert_eq!(sentences.len(), 2);
    }

    #[test]
    fn tokens_to_sentences_max_words() {
        let tokens = vec![
            tok(0, " a", 0.0, 0.1),
            tok(1, " b", 0.1, 0.1),
            tok(2, " c", 0.2, 0.1),
            tok(3, " d", 0.3, 0.1),
        ];
        let config = SentenceConfig {
            max_words: Some(2),
            ..Default::default()
        };
        let sentences = tokens_to_sentences(&tokens, &config);
        let texts: Vec<_> = sentences.iter().map(AlignedSentence::text).collect();
        assert_eq!(texts, [" a b", " c d"]);
    }

    #[test]
    fn into_sentences_splits_at_duration_and_silence_without_cloning_text() {
        let tokens = [
            tok(0, " start", 0.0, 0.25),
            tok(1, "ed", 0.25, 0.25),
            tok(2, " here", 0.5, 0.25),
            tok(3, " again", 2.0, 0.25),
        ];
        let first = tokens[0].text.as_ptr();
        let config = SentenceConfig {
            max_duration: Some(0.5),
            silence_gap: Some(1.0),
            ..Default::default()
        };
        let sentences = into_sentences(tokens, &config);
        let texts: Vec<_> = sentences.iter().map(AlignedSentence::text).collect();
        assert_eq!(texts, [" started", " here", " again"]);
        assert_eq!(sentences[0].tokens[0].text.as_ptr(), first);
    }

    #[test]
    fn merge_contiguous_no_overlap() {
        let a = vec![tok(0, " a", 0.0, 0.5)];
        let b = vec![tok(1, " b", 1.0, 0.5)];
        let result = merge_longest_contiguous(&a, &b, 1.0).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].id, 0);
        assert_eq!(result[1].id, 1);
    }

    #[test]
    fn merge_contiguous_empty_inputs() {
        let empty: Vec<AlignedToken> = vec![];
        let a = vec![tok(0, " a", 0.0, 0.5)];
        assert_eq!(merge_longest_contiguous(&empty, &a, 1.0).unwrap().len(), 1);
        assert_eq!(merge_longest_contiguous(&a, &empty, 1.0).unwrap().len(), 1);
    }

    #[test]
    fn merge_lcs_no_overlap() {
        let a = vec![tok(0, " a", 0.0, 0.5)];
        let b = vec![tok(1, " b", 1.0, 0.5)];
        let result = merge_longest_common_subsequence(&a, &b, 1.0);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn merge_lcs_empty_inputs() {
        let empty: Vec<AlignedToken> = vec![];
        let a = vec![tok(0, " a", 0.0, 0.5)];
        assert_eq!(merge_longest_common_subsequence(&empty, &a, 1.0).len(), 1);
        assert_eq!(merge_longest_common_subsequence(&a, &empty, 1.0).len(), 1);
    }

    #[test]
    fn merge_contiguous_with_overlap() {
        let a = vec![
            tok(0, " a", 0.0, 0.5),
            tok(1, " b", 0.5, 0.5),
            tok(2, " c", 1.0, 0.5),
            tok(3, " d", 1.5, 0.5),
        ];
        let b = vec![
            tok(2, " c", 1.0, 0.5),
            tok(3, " d", 1.5, 0.5),
            tok(4, " e", 2.0, 0.5),
        ];
        let result = merge_longest_contiguous(&a, &b, 2.0).unwrap();
        let ids: Vec<usize> = result.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn merge_lcs_with_overlap() {
        let a = vec![
            tok(0, " a", 0.0, 0.5),
            tok(1, " b", 0.5, 0.5),
            tok(2, " c", 1.0, 0.5),
            tok(3, " d", 1.5, 0.5),
        ];
        let b = vec![
            tok(2, " c", 1.0, 0.5),
            tok(3, " d", 1.5, 0.5),
            tok(4, " e", 2.0, 0.5),
        ];
        let result = merge_longest_common_subsequence(&a, &b, 2.0);
        let ids: Vec<usize> = result.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn merge_contiguous_fails_falls_back_to_lcs() {
        let a = vec![
            tok(0, " a", 0.0, 0.5),
            tok(1, " b", 0.5, 0.5),
            tok(2, " c", 1.0, 0.5),
            tok(99, " x", 1.5, 0.5),
            tok(3, " d", 2.0, 0.5),
        ];
        let b = vec![
            tok(2, " c", 1.0, 0.5),
            tok(88, " y", 1.5, 0.5),
            tok(3, " d", 2.0, 0.5),
            tok(4, " e", 2.5, 0.5),
        ];
        // Contiguous should fail (max contiguous run is 1, threshold is 2)
        let contiguous_result = merge_longest_contiguous(&a, &b, 2.0);
        assert!(contiguous_result.is_none(), "contiguous should fail here");

        let lcs_result = merge_longest_common_subsequence(&a, &b, 2.0);
        let merged = merge_overlapping(&a, &b, 2.0);
        assert_eq!(
            merged.iter().map(|t| t.id).collect::<Vec<_>>(),
            lcs_result.iter().map(|t| t.id).collect::<Vec<_>>(),
            "merge_overlapping must fall back to LCS"
        );
        let ids: Vec<usize> = lcs_result.iter().map(|t| t.id).collect();
        assert!(ids.contains(&0), "should have token 0 from a");
        assert!(ids.contains(&4), "should have token 4 from b");
        assert!(ids.contains(&2), "should have shared token 2");
        assert!(ids.contains(&3), "should have shared token 3");
    }

    #[test]
    fn merge_contiguous_few_overlap_uses_cutoff() {
        // When overlap has < 2 tokens, the cutoff-time heuristic is used
        let a = vec![tok(0, " a", 0.0, 0.5), tok(1, " b", 0.5, 0.5)];
        let b = vec![tok(2, " c", 0.8, 0.5), tok(3, " d", 1.5, 0.5)];
        let result = merge_longest_contiguous(&a, &b, 0.1).unwrap();
        assert!(!result.is_empty());
    }

    /// `a` is out of time order, as merged context can be: token 20 starts
    /// early but comes after 1, so `a`'s overlap tokens 1 and 2 are not a
    /// suffix of `a`.
    fn unsorted_overlap() -> (Vec<AlignedToken>, Vec<AlignedToken>) {
        let a = vec![
            tok(1, " x", 2.1, 0.2),
            tok(20, " m", 0.5, 0.1),
            tok(2, " y", 2.4, 0.2),
        ];
        let b = vec![tok(1, " x", 2.1, 0.2), tok(7, " q", 2.4, 0.2)];
        (a, b)
    }

    #[test]
    fn merge_contiguous_uses_real_indices() {
        let (a, b) = unsorted_overlap();
        let merged = merge_longest_contiguous(&a, &b, 1.0).unwrap();
        let ids: Vec<usize> = merged.iter().map(|t| t.id).collect();
        // Keeps `a` up to the match (token 1), then the rest of `b`.
        assert_eq!(ids, vec![1, 7]);
    }

    #[test]
    fn merge_lcs_uses_real_indices() {
        let (a, b) = unsorted_overlap();
        let merged = merge_longest_common_subsequence(&a, &b, 1.0);
        let ids: Vec<usize> = merged.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![1, 7]);
    }

    #[test]
    fn merge_uses_latest_end_of_a() {
        // Token 1 ends at 3.0, after `b` starts at 2.5, but `a`'s last
        // token ends at 0.7. The chunks overlap, so they must not be
        // concatenated; with one overlap token in `a`, they split at the
        // midpoint 2.75. Token 1 starts before it, so `a` keeps it, and
        // `b`'s token 3 starts before it too, so `b` drops it.
        let a = vec![tok(1, " a", 0.0, 3.0), tok(2, " b", 0.5, 0.2)];
        let b = vec![tok(3, " c", 2.5, 0.2), tok(4, " d", 3.5, 0.2)];
        let ids: Vec<usize> = merge_overlapping(&a, &b, 0.1)
            .iter()
            .map(|t| t.id)
            .collect();
        assert_eq!(ids, vec![1, 2, 4]);
    }

    #[test]
    fn merge_split_keeps_token_straddling_the_cut_once() {
        // Each side has one overlap token, so the merge cuts at the midpoint
        // (2.2 + 2.0) / 2 = 2.1. Both chunks hold "word" from 2.0 to 2.2,
        // across the cut. It used to be dropped from both sides, since `a`'s
        // copy ends after the cut and `b`'s starts before it.
        let a = vec![tok(1, " so", 1.0, 0.2), tok(2, " word", 2.0, 0.2)];
        let b = vec![tok(2, " word", 2.0, 0.2), tok(3, " next", 3.0, 0.2)];
        let ids: Vec<usize> = merge_overlapping(&a, &b, 0.1)
            .iter()
            .map(|t| t.id)
            .collect();
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn merge_restores_prefix_despite_earlier_false_matches() {
        // Clean 0. The 45 s window resumes only at "Better". The 60 s
        // window fills the gap. With 15 s of overlap, "the" and "." both
        // match other occurrences at least four seconds earlier.
        let mut a = vec![
            tok(506, " the", 57.44, 0.16),
            tok(1, " colour", 57.6, 0.32),
            tok(2, " of", 57.92, 0.24),
            tok(3, " its", 58.16, 0.32),
            tok(4, " waters", 58.48, 0.4),
            tok(7883, ".", 58.88, 0.24),
            tok(2577, " Bet", 63.88, 0.24),
            tok(441, "ter", 64.12, 0.24),
            tok(1455, " go", 64.36, 0.24),
        ];
        let b = vec![
            AlignedToken::new(427, " re".into(), 60.24, 0.08, 0.73),
            tok(319, "ad", 60.32, 0.08),
            tok(869, " it", 60.4, 0.16),
            tok(1388, " over", 60.56, 0.16),
            tok(5, " carefully", 60.72, 0.4),
            tok(618, " as", 61.2, 0.24),
            tok(506, " the", 61.44, 0.16),
            tok(6, " text", 61.6, 0.32),
            tok(7, " must", 61.92, 0.24),
            tok(555, " be", 62.16, 0.16),
            tok(8, " absolutely", 62.32, 0.64),
            tok(9, " correct", 62.96, 0.48),
            tok(7883, ".", 63.44, 0.08),
            tok(2577, " Bet", 63.92, 0.24),
            tok(441, "ter", 64.16, 0.24),
            tok(1455, " go", 64.4, 0.24),
            tok(10, ",", 64.64, 0.16),
        ];
        let merged = merge_overlapping(&a, &b, 15.0);
        a.splice(6..6, b[..13].iter().cloned());
        a.push(b.last().unwrap().clone());
        let fields = |tokens: &[AlignedToken]| {
            tokens
                .iter()
                .map(|t| (t.id, t.start, t.duration, t.confidence))
                .collect::<Vec<_>>()
        };
        assert_eq!(fields(&merged), fields(&a));
    }

    #[test]
    fn merge_keeps_repetitions_in_a_missing_prefix() {
        let a = [
            tok(1, " try", 0., 0.5),
            tok(2, " now", 3., 0.5),
            tok(3, " please", 3.5, 0.5),
        ];
        let b = [
            tok(4, " again", 1., 0.5),
            tok(4, " again", 1.5, 0.5),
            tok(2, " now", 3., 0.5),
            tok(3, " please", 3.5, 0.5),
        ];
        let merged = merge_overlapping(&a, &b, 4.);
        assert_eq!(
            merged.iter().map(|t| t.id).collect::<Vec<_>>(),
            [1, 4, 4, 2, 3]
        );
    }

    #[test]
    fn merge_does_not_repeat_an_already_matched_prefix() {
        // "again" shifts by slightly more than its duration, so the time
        // spans alone would suggest a gap before the match on "now please".
        let a = [
            tok(1, " again", 0.8, 0.16),
            tok(2, " now", 2., 0.2),
            tok(3, " please", 2.2, 0.2),
        ];
        let b = [tok(1, " again", 1., 0.16), a[1].clone(), a[2].clone()];
        let merged = merge_overlapping(&a, &b, 2.);
        assert_eq!(merged.iter().map(|t| t.id).collect::<Vec<_>>(), [1, 2, 3]);

        // An extra token can put "again" outside the longest match.
        let b = [
            b[0].clone(),
            tok(4, " and", 1.2, 0.2),
            a[1].clone(),
            a[2].clone(),
        ];
        let merged = merge_overlapping(&a, &b, 2.);
        assert_eq!(merged.iter().filter(|t| t.id == 1).count(), 1);

        // A leading determiner can also place a near match second in b.
        let b = [
            tok(4, " and", 1., 0.08),
            tok(1, " again", 1.08, 0.16),
            a[1].clone(),
            a[2].clone(),
        ];
        let merged = merge_overlapping(&a, &b, 2.);
        assert_eq!(merged.iter().filter(|t| t.id == 1).count(), 1);
    }

    #[test]
    fn merge_leaves_ambiguous_prefixes_out() {
        let a = [
            tok(1, " say", 0., 1.),
            tok(2, " it", 2., 0.2),
            tok(3, " now", 2.2, 0.2),
        ];
        for prefix in [
            tok(4, " again", 0.9, 0.3), // overlaps earlier speech
            tok(4, " again", 1.8, 0.3), // straddles the first match
            tok(4, "ing", 1.5, 0.3),    // partial word
        ] {
            let b = [prefix, a[1].clone(), a[2].clone()];
            let merged = merge_overlapping(&a, &b, 2.);
            assert_eq!(merged.iter().map(|t| t.id).collect::<Vec<_>>(), [1, 2, 3]);
        }

        // One match, or two several seconds apart, cannot confirm a gap.
        let prefix = tok(4, " again", 1.5, 0.3);
        for b in [
            vec![prefix.clone(), a[1].clone()],
            vec![prefix, tok(2, " it", 5., 0.2), tok(3, " now", 5.2, 0.2)],
        ] {
            let merged = merge_overlapping(&a, &b, 8.);
            assert!(merged.iter().all(|t| t.id != 4));
        }
    }

    #[test]
    fn iter_tokens_matches_tokens() {
        let sentences = vec![
            AlignedSentence::new(vec![tok(0, "Hello.", 0.0, 0.5)]),
            AlignedSentence::new(vec![tok(1, " World.", 1.0, 0.5)]),
        ];
        let result = AlignedResult::new(sentences);
        let owned: Vec<usize> = result.tokens().iter().map(|t| t.id).collect();
        let refs: Vec<usize> = result.iter_tokens().map(|t| t.id).collect();
        assert_eq!(owned, refs);
        let moved: Vec<usize> = result.into_tokens().iter().map(|t| t.id).collect();
        assert_eq!(moved, refs);
    }

    #[test]
    fn result_concatenates_text() {
        let sentences = vec![
            AlignedSentence::new(vec![tok(0, "Hello.", 0.0, 0.5)]),
            AlignedSentence::new(vec![tok(1, " World.", 1.0, 0.5)]),
        ];
        let result = AlignedResult::new(sentences);
        assert_eq!(result.text, "Hello. World.");
    }
}
