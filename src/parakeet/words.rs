//! Prefers words the caller expects, such as names a model misspells.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::rc::Rc;

use candle::Result;

use crate::parakeet::alignment::AlignedToken;
use crate::parakeet::decoder::{GreedySteps, WindowEnd, argmax};

/// How much less likely an expected word may be than the model's own choice,
/// in nats per character. On recorded dictation, 1.5 replaced correct words;
/// 0.5 did not, there or on 344 other recordings.
const TOLERANCE: f32 = 0.5;

/// Maximum cost (in nats below argmax) allowed on a hotword's very first
/// token. Prevents long words (which have a large total `TOLERANCE * len`
/// budget) from entering the search on unrelated word starts.
const MAX_START_COST: f32 = 3.5;

/// The most non-blank decoder steps one search for an expected word may take.
const MAX_SEARCH_STEPS: usize = 64;

/// Hard upper bound on total Dijkstra pops per `find` call.
const MAX_TOTAL_POPS: usize = 128;

/// Words to prefer where the audio fits them almost as well as what the model
/// would write. Build one with
/// [`ParakeetModel::expected_words`](crate::parakeet::ParakeetModel::expected_words).
///
/// A word is only written whole: where none fits, the transcript is what it
/// would be without the list. Matching ignores case, and the model chooses the
/// case it writes.
#[derive(Debug, Clone)]
pub struct ExpectedWords {
    /// Character prefix trie over all expected words so words sharing a prefix
    /// (e.g. many `c`- or `p`-words) share one search state and GPU evaluation.
    trie: Vec<TrieNode>,
    tokens: Vec<TokenStart>,
    /// Vowel-preserving English phonetic key -> canonical hotword spelling,
    /// built for hotwords with >= 5 alphanumeric characters or 4-letter
    /// all-uppercase acronyms so short words do not collide with English.
    phonetic: HashMap<String, String>,
    /// Labial-relaxed (`b`->`v`) phonetic key for long (`>= 7` chars) single-word
    /// hotwords, consulted only for multi-word decoded spans (`width >= 2`).
    phonetic_multi: HashMap<String, String>,
    /// Initial-vowel + consonant key for 4-letter all-uppercase acronyms (e.g.
    /// `ONNX` matching `Onyx` when internal unstressed vowels differ).
    phonetic_acronym4: HashMap<String, String>,
}

#[derive(Debug, Clone)]
struct TrieNode {
    /// `(token_id, target_node_id)` transitions matching one vocabulary token.
    edges: Vec<(usize, usize)>,
    /// Depth in characters from the root (used for tie-breaking).
    depth: usize,
    /// Maximum budget of any hotword in this subtree.
    max_budget: f32,
    /// Exact budget if this node completes a hotword.
    terminal_budget: Option<f32>,
}

/// What a token's first character says about the word before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenStart {
    /// The token starts a new word.
    Word,
    /// The token is punctuation, so it ends the word before it.
    Punctuation,
    /// The token may continue the word before it.
    Letters,
}

impl ExpectedWords {
    /// `vocabulary` is the text of each of the model's tokens.
    pub(crate) fn new<S: AsRef<str>>(words: &[S], vocabulary: &[String]) -> Self {
        let tokens: Vec<Vec<char>> = vocabulary
            .iter()
            .map(|token| token.replace('▁', " ").to_lowercase().chars().collect())
            .collect();
        let mut phonetic = HashMap::new();
        let mut phonetic_multi = HashMap::new();
        let mut phonetic_acronym4 = HashMap::new();
        for word in words {
            let trimmed = word.as_ref().trim();
            let alnum_len = trimmed
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .count();
            let is_acronym4 = alnum_len == 4 && trimmed.chars().all(|c| c.is_ascii_uppercase());
            if alnum_len >= 5 || is_acronym4 {
                let key = phonetic_word(trimmed);
                if !key.is_empty() {
                    if alnum_len >= 7 && !trimmed.contains(' ') {
                        let soft = key.replace('b', "v");
                        phonetic_multi
                            .entry(soft)
                            .or_insert_with(|| trimmed.to_string());
                    }
                    if is_acronym4 {
                        let skel = init_vowel_consonants(&key);
                        if skel.len() >= 3 {
                            phonetic_acronym4
                                .entry(skel)
                                .or_insert_with(|| trimmed.to_string());
                        }
                    }
                    phonetic.entry(key).or_insert_with(|| trimmed.to_string());
                }
            }
        }
        let trie = build_trie(words, &tokens);
        let tokens = tokens
            .iter()
            .map(|token| match token.first() {
                Some(' ') => TokenStart::Word,
                Some(c) if !c.is_alphanumeric() => TokenStart::Punctuation,
                _ => TokenStart::Letters,
            })
            .collect();
        Self {
            trie,
            tokens,
            phonetic,
            phonetic_multi,
            phonetic_acronym4,
        }
    }

    /// The number of tokens in the vocabulary this list was built for.
    pub(crate) fn vocabulary_size(&self) -> usize {
        self.tokens.len()
    }

    fn blank(&self) -> usize {
        self.tokens.len()
    }

    /// Finds the expected word that best fits the audio at `start`, where the
    /// model would emit `token`. `logits` are that step's, and `length` is the
    /// window's frame count.
    ///
    /// A word costs the sum, over its steps, of how far each choice falls
    /// below the model's own. The cheapest word within its budget wins.
    pub(crate) fn find<'a>(
        &self,
        start: &Position<'a>,
        token: usize,
        logits: &Rc<[f32]>,
        length: usize,
        end: WindowEnd,
    ) -> Result<Option<Found<'a>>> {
        if self.tokens.get(token) != Some(&TokenStart::Word) || self.trie.is_empty() {
            return Ok(None);
        }
        let mut queue = BinaryHeap::new();
        let best0 = logits[argmax(logits)];
        let (init_frame, init_sym) = if start.symbols + 1 >= start.max_symbols {
            (start.frame + 1, 0)
        } else {
            (start.frame, start.symbols + 1)
        };
        for &(tok, target) in &self.trie[0].edges {
            let child = &self.trie[target];
            let cost = best0 - logits[tok];
            if cost > child.max_budget.min(MAX_START_COST) {
                continue;
            }
            queue.push(Candidate {
                cost,
                node: target,
                depth: child.depth,
                frame: init_frame,
                symbols: init_sym,
                tokens: vec![tok],
                emissions: vec![Emission {
                    token: tok,
                    frame: start.frame,
                    logits: logits.clone(),
                }],
            });
        }
        if queue.is_empty() {
            return Ok(None);
        }

        // Memoize emitted token prefixes -> `(steps, frame -> logits)` and track
        // best Dijkstra cost per `(trie_node, frame)` so shared prefixes are
        // evaluated once even with hundreds of hotwords.
        struct PrefixState<'s> {
            steps: GreedySteps<'s>,
            frame_logits: HashMap<usize, Rc<[f32]>>,
        }
        let mut prefix_cache: HashMap<Vec<usize>, PrefixState<'a>> = HashMap::new();
        prefix_cache.insert(
            Vec::new(),
            PrefixState {
                steps: start.steps.clone(),
                frame_logits: HashMap::new(),
            },
        );
        let mut best_seen: HashMap<(usize, usize), f32> = HashMap::new();

        let mut search_steps = 0usize;
        let mut total_pops = 0usize;
        while search_steps < MAX_SEARCH_STEPS && total_pops < MAX_TOTAL_POPS {
            let Some(mut candidate) = queue.pop() else {
                break;
            };
            if best_seen
                .get(&(candidate.node, candidate.frame))
                .is_some_and(|&prev| prev <= candidate.cost)
            {
                continue;
            }
            best_seen.insert((candidate.node, candidate.frame), candidate.cost);
            total_pops += 1;

            // Materialize the candidate's GPU predictor state lazily via prefix cache.
            if !prefix_cache.contains_key(&candidate.tokens) {
                let parent_len = candidate.tokens.len() - 1;
                let parent_key = &candidate.tokens[..parent_len];
                let mut steps = prefix_cache[parent_key].steps.clone();
                let last_tok = *candidate.tokens.last().expect("non-empty tokens");
                steps.emit(last_tok)?;
                prefix_cache.insert(
                    candidate.tokens.clone(),
                    PrefixState {
                        steps,
                        frame_logits: HashMap::new(),
                    },
                );
            }
            let entry = prefix_cache
                .get_mut(&candidate.tokens)
                .expect("just inserted");
            let pos = Position {
                steps: entry.steps.clone(),
                frame: candidate.frame,
                symbols: candidate.symbols,
                max_symbols: start.max_symbols,
            };

            let node = &self.trie[candidate.node];
            if node
                .terminal_budget
                .is_some_and(|budget| candidate.cost <= budget)
                && self.word_ends(pos.clone(), length, end)?
            {
                return Ok(Some(Found {
                    position: pos,
                    emissions: candidate.emissions,
                }));
            }
            if pos.frame >= length || node.edges.is_empty() {
                continue;
            }
            let step_logits = if let Some(cached) = entry.frame_logits.get(&pos.frame) {
                cached.clone()
            } else {
                let computed: Rc<[f32]> = entry.steps.logits(pos.frame)?.into();
                entry.frame_logits.insert(pos.frame, computed.clone());
                computed
            };
            let best_tok = argmax(&step_logits);
            let best_val = step_logits[best_tok];
            if best_tok != self.blank() {
                search_steps += 1;
            }
            let next_symbols = pos.symbols + 1;
            let (next_frame, next_sym) = if next_symbols >= pos.max_symbols {
                (pos.frame + 1, 0)
            } else {
                (pos.frame, next_symbols)
            };
            for &(tok, target) in &node.edges {
                let child = &self.trie[target];
                let cost = candidate.cost + best_val - step_logits[tok];
                if cost > child.max_budget {
                    continue;
                }
                if best_seen
                    .get(&(target, next_frame))
                    .is_some_and(|&prev| prev <= cost)
                {
                    continue;
                }
                let mut next_tokens = candidate.tokens.clone();
                next_tokens.push(tok);
                let mut next_emissions = candidate.emissions.clone();
                next_emissions.push(Emission {
                    token: tok,
                    frame: pos.frame,
                    logits: step_logits.clone(),
                });
                queue.push(Candidate {
                    cost,
                    node: target,
                    depth: child.depth,
                    frame: next_frame,
                    symbols: next_sym,
                    tokens: next_tokens,
                    emissions: next_emissions,
                });
            }
            // The next token may come on a later frame.
            candidate.cost += best_val - step_logits[self.blank()];
            if candidate.cost <= node.max_budget {
                candidate.frame = pos.frame + 1;
                candidate.symbols = 0;
                queue.push(candidate);
            }
        }
        Ok(None)
    }

    /// Replaces decoded 1–3 word spans whose vowel-preserving English phonetic
    /// pronunciation exactly matches an expected word (preserving timestamps
    /// and trailing punctuation).
    pub(crate) fn apply_phonetic(&self, tokens: Vec<AlignedToken>) -> Vec<AlignedToken> {
        if self.phonetic.is_empty() || tokens.is_empty() {
            return tokens;
        }
        // Group subword tokens into word spans (starting at leading space).
        let mut spans: Vec<Vec<AlignedToken>> = Vec::new();
        for tok in tokens {
            let starts_word = tok.text().starts_with(' ') || spans.is_empty();
            if starts_word {
                spans.push(vec![tok]);
            } else if let Some(last) = spans.last_mut() {
                last.push(tok);
            }
        }
        let span_texts: Vec<String> = spans
            .iter()
            .map(|s| s.iter().map(|t| t.text()).collect::<String>())
            .collect();

        let mut out: Vec<AlignedToken> = Vec::new();
        let mut i = 0;
        while i < spans.len() {
            let mut matched: Option<(usize, String)> = None;
            'spans: for width in (1..=3).rev() {
                if i + width > spans.len() {
                    continue;
                }
                // Do not bridge across sentence punctuation.
                if (0..width - 1).any(|k| {
                    span_texts[i + k]
                        .trim_end()
                        .ends_with(['.', ',', '!', '?', ';', ':'])
                }) {
                    continue;
                }
                let leading_space = span_texts[i].starts_with(' ');
                let last_text = span_texts[i + width - 1].as_str();
                let (last_body, trail) = split_trailing_punct(last_text);
                let mut key = String::new();
                let mut raw_joined = String::new();
                for k in 0..width {
                    let piece = if k + 1 == width {
                        last_body.trim()
                    } else {
                        span_texts[i + k].trim()
                    };
                    key.push_str(&phonetic_word(piece));
                    for c in piece.chars() {
                        if c.is_ascii_alphanumeric() {
                            raw_joined.push(c.to_ascii_lowercase());
                        }
                    }
                }
                let canonical = self
                    .phonetic
                    .get(&key)
                    .or_else(|| {
                        (width >= 2)
                            .then(|| self.phonetic_multi.get(&key.replace('b', "v")))
                            .flatten()
                    })
                    .or_else(|| {
                        (width == 1 && raw_joined.len() == 4)
                            .then(|| self.phonetic_acronym4.get(&init_vowel_consonants(&key)))
                            .flatten()
                    });
                if let Some(canonical) = canonical {
                    let canon_raw: String = canonical
                        .chars()
                        .filter(|c| c.is_ascii_alphanumeric())
                        .map(|c| c.to_ascii_lowercase())
                        .collect();
                    if raw_joined != canon_raw {
                        let mut rep = String::new();
                        if leading_space {
                            rep.push(' ');
                        }
                        rep.push_str(canonical);
                        rep.push_str(trail);
                        matched = Some((width, rep));
                        break 'spans;
                    }
                }
            }
            if let Some((width, rep)) = matched {
                let first = &spans[i][0];
                let last_span = &spans[i + width - 1];
                let last = &last_span[last_span.len() - 1];
                let start = first.start();
                let end = (last.start() + last.duration()).max(start);
                let conf = spans[i..i + width]
                    .iter()
                    .flatten()
                    .map(|t| t.confidence())
                    .fold(f64::INFINITY, f64::min);
                out.push(AlignedToken::new(first.id(), rep, start, end - start, conf));
                i += width;
            } else {
                out.extend(spans[i].iter().cloned());
                i += 1;
            }
        }
        out
    }

    /// Whether the word emitted just before `position` is whole, judged by the
    /// token the model emits next.
    fn word_ends(&self, mut position: Position, length: usize, end: WindowEnd) -> Result<bool> {
        while position.frame < length {
            let token = argmax(&position.logits()?);
            if token != self.blank() {
                return Ok(self.tokens[token] != TokenStart::Letters);
            }
            position.advance();
        }
        // More of the word may be in the next window.
        Ok(end == WindowEnd::UtteranceEnd)
    }
}

fn init_vowel_consonants(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    for (i, ch) in key.chars().enumerate() {
        let is_v = matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u');
        if i == 0 || !is_v {
            out.push(ch);
        }
    }
    out
}

fn split_trailing_punct(s: &str) -> (&str, &str) {
    let trimmed = s.trim_end_matches(['.', ',', '!', '?', ';', ':']);
    (trimmed, &s[trimmed.len()..])
}

fn letter_name(c: char) -> &'static str {
    match c {
        'a' => "ei",
        'b' => "bi",
        'c' => "si",
        'd' => "di",
        'e' => "i",
        'f' => "ef",
        'g' => "ji",
        'h' => "eich",
        'i' => "ai",
        'j' => "jei",
        'k' => "kei",
        'l' => "el",
        'm' => "em",
        'n' => "en",
        'o' => "ou",
        'p' => "pi",
        'q' => "kyu",
        'r' => "ar",
        's' => "es",
        't' => "ti",
        'u' => "yu",
        'v' => "vi",
        'w' => "dablyu",
        'x' => "eks",
        'y' => "wai",
        'z' => "zi",
        _ => "",
    }
}

fn digit_name(c: char) -> &'static str {
    match c {
        '0' => "ziro",
        '1' => "wan",
        '2' => "tu",
        '3' => "tri",
        '4' => "for",
        '5' => "faiv",
        '6' => "siks",
        '7' => "sevn",
        '8' => "eit",
        '9' => "nain",
        _ => "",
    }
}

fn is_ascii_consonant(c: char) -> bool {
    c.is_ascii_lowercase() && !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

/// Vowel-preserving English grapheme-to-phoneme key for one camel/acronym chunk.
fn phonetic_chunk(chunk: &str) -> String {
    let chars: Vec<char> = chunk.chars().collect();
    // Consonant-only uppercase acronyms (e.g. TTS, GPU, CLI) are spoken letter by letter.
    if (2..=5).contains(&chars.len())
        && chars.iter().all(|c| c.is_ascii_uppercase())
        && !chars
            .iter()
            .any(|c| matches!(c, 'A' | 'E' | 'I' | 'O' | 'U'))
    {
        return chars
            .iter()
            .map(|c| letter_name(c.to_ascii_lowercase()))
            .collect();
    }
    let mut s = String::with_capacity(chunk.len() * 2);
    for c in chars {
        if c.is_ascii_digit() {
            s.push_str(digit_name(c));
        } else if c.is_ascii_alphabetic() {
            s.push(c.to_ascii_lowercase());
        }
    }
    // Syllabic 'r' after consonant before end or consonant (e.g. -dr -> -dER, -prl -> -pERl).
    let sc: Vec<char> = s.chars().collect();
    let mut with_r = String::with_capacity(s.len() + 4);
    for idx in 0..sc.len() {
        if sc[idx] == 'r'
            && idx > 0
            && is_ascii_consonant(sc[idx - 1])
            && (idx + 1 == sc.len() || is_ascii_consonant(sc[idx + 1]))
        {
            with_r.push_str("ER");
        } else {
            with_r.push(sc[idx]);
        }
    }
    let mut t = with_r;
    for (from, to) in [
        ("tch", "CH"),
        ("ch", "CH"),
        ("sh", "SH"),
        ("ph", "f"),
        ("gh", ""),
        ("ck", "k"),
        ("qu", "kw"),
        ("x", "ks"),
        ("ce", "se"),
        ("ci", "si"),
        ("cy", "si"),
        ("c", "k"),
        ("q", "k"),
        ("eu", "U"),
        ("ew", "U"),
        ("oo", "U"),
        ("ee", "I"),
        ("ea", "I"),
        ("ie", "I"),
        ("er", "ER"),
        ("ir", "ER"),
        ("ur", "ER"),
        ("yr", "ER"),
        ("ar", "AR"),
        ("or", "OR"),
        ("y", "i"),
    ] {
        t = t.replace(from, to);
    }
    let mut collapsed = String::with_capacity(t.len());
    let mut prev: Option<char> = None;
    for c in t.chars() {
        let lc = c.to_ascii_lowercase();
        if prev != Some(lc) {
            collapsed.push(lc);
            prev = Some(lc);
        }
    }
    collapsed
}

/// Splits camelCase, uppercase acronyms, and digit runs, then joins their phonetic keys.
fn phonetic_word(word: &str) -> String {
    let bytes = word.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        if bytes[i].is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else if bytes[i].is_ascii_uppercase() {
            // Either an uppercase acronym run (stop before Upper+Lower) or TitleCase word.
            if i + 1 < bytes.len() && bytes[i + 1].is_ascii_uppercase() {
                while i < bytes.len() && bytes[i].is_ascii_uppercase() {
                    if i + 1 < bytes.len() && bytes[i + 1].is_ascii_lowercase() && i > start {
                        break;
                    }
                    i += 1;
                }
            } else {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_lowercase() {
                    i += 1;
                }
            }
        } else {
            while i < bytes.len() && bytes[i].is_ascii_lowercase() {
                i += 1;
            }
        }
        out.push_str(&phonetic_chunk(&word[start..i]));
    }
    out
}

/// Builds a character prefix trie over all expected words and precomputes all
/// multi-character vocabulary token transitions out of each node.
fn build_trie<S: AsRef<str>>(words: &[S], tokens: &[Vec<char>]) -> Vec<TrieNode> {
    let mut children: Vec<HashMap<char, usize>> = vec![HashMap::new()];
    let mut nodes: Vec<TrieNode> = vec![TrieNode {
        edges: Vec::new(),
        depth: 0,
        max_budget: 0.0,
        terminal_budget: None,
    }];
    for raw in words {
        let trimmed = raw.as_ref().trim().to_lowercase();
        if trimmed.is_empty() {
            continue;
        }
        let budget = TOLERANCE * trimmed.chars().count() as f32;
        let mut cur = 0usize;
        nodes[cur].max_budget = nodes[cur].max_budget.max(budget);
        for ch in std::iter::once(' ').chain(trimmed.chars()) {
            let next = if let Some(&id) = children[cur].get(&ch) {
                id
            } else {
                let id = nodes.len();
                let depth = nodes[cur].depth + 1;
                children[cur].insert(ch, id);
                children.push(HashMap::new());
                nodes.push(TrieNode {
                    edges: Vec::new(),
                    depth,
                    max_budget: 0.0,
                    terminal_budget: None,
                });
                id
            };
            cur = next;
            nodes[cur].max_budget = nodes[cur].max_budget.max(budget);
        }
        nodes[cur].terminal_budget = Some(
            nodes[cur]
                .terminal_budget
                .map_or(budget, |prev| prev.max(budget)),
        );
    }
    if nodes.len() == 1 {
        return Vec::new();
    }
    // Index vocabulary tokens by their first char so edge construction is fast
    // even for hundreds of hotwords.
    let mut by_first: HashMap<char, Vec<(usize, &[char])>> = HashMap::new();
    for (tid, chars) in tokens.iter().enumerate() {
        if let Some(&first) = chars.first() {
            by_first.entry(first).or_default().push((tid, chars));
        }
    }
    for node_id in 0..nodes.len() {
        let mut edges = Vec::new();
        for (&first_ch, &first_child) in &children[node_id] {
            let Some(cands) = by_first.get(&first_ch) else {
                continue;
            };
            for &(tid, chars) in cands {
                let mut cur = first_child;
                let mut ok = true;
                for &ch in &chars[1..] {
                    if let Some(&nxt) = children[cur].get(&ch) {
                        cur = nxt;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    edges.push((tid, cur));
                }
            }
        }
        nodes[node_id].edges = edges;
    }
    nodes
}

/// Where a greedy search is in its window.
#[derive(Clone)]
pub(crate) struct Position<'a> {
    pub(crate) steps: GreedySteps<'a>,
    pub(crate) frame: usize,
    /// Tokens emitted on `frame`.
    symbols: usize,
    /// The most tokens one frame may emit before the search moves on.
    max_symbols: usize,
}

impl<'a> Position<'a> {
    pub(crate) fn new(steps: GreedySteps<'a>, max_symbols: usize) -> Self {
        Self::at(steps, 0, 0, max_symbols)
    }

    pub(crate) fn at(
        steps: GreedySteps<'a>,
        frame: usize,
        symbols: usize,
        max_symbols: usize,
    ) -> Self {
        Self {
            steps,
            frame,
            symbols,
            max_symbols,
        }
    }

    pub(crate) fn logits(&mut self) -> Result<Rc<[f32]>> {
        Ok(self.steps.logits(self.frame)?.into())
    }

    /// Moves to the next frame, as a blank does.
    pub(crate) fn advance(&mut self) {
        self.frame += 1;
        self.symbols = 0;
    }

    /// Emits `token`, whose step had `logits`.
    pub(crate) fn emit(&mut self, token: usize, logits: Rc<[f32]>) -> Result<Emission> {
        let emission = Emission {
            token,
            frame: self.frame,
            logits,
        };
        self.steps.emit(token)?;
        self.symbols += 1;
        if self.symbols >= self.max_symbols {
            self.advance();
        }
        Ok(emission)
    }
}

/// A token and the step that emitted it.
#[derive(Clone)]
pub(crate) struct Emission {
    pub(crate) token: usize,
    pub(crate) frame: usize,
    pub(crate) logits: Rc<[f32]>,
}

/// An expected word, and where decoding continues after it.
pub(crate) struct Found<'a> {
    pub(crate) position: Position<'a>,
    pub(crate) emissions: Vec<Emission>,
}

/// A trie prefix that fits the audio so far (lazy: GPU state is only
/// materialized in `prefix_cache` if popped from the heap).
struct Candidate {
    cost: f32,
    node: usize,
    depth: usize,
    frame: usize,
    symbols: usize,
    tokens: Vec<usize>,
    emissions: Vec<Emission>,
}

/// Orders candidates so that a heap pops the cheapest first, and the furthest
/// along of equals.
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then(self.depth.cmp(&other.depth))
            .then(self.frame.cmp(&other.frame))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use candle::{Device, Tensor};

    use super::*;
    use crate::parakeet::decoder::{Decoder, DecoderState};
    use crate::parakeet::model::DecodingConfig;
    use crate::parakeet::rnnt::{RnntDecoder, frame_transducer};

    /// Frames for [`decode`]. The model writes "a" on `A`, writes "b" on `B`
    /// where "c" is 0.5 less likely, and writes nothing on `PAUSE`.
    const A: f32 = 1.0;
    const B: f32 = -1.0;
    const PAUSE: f32 = 0.0;

    fn decode(frames: &[f32], words: &[&str], end: WindowEnd) -> String {
        let vocabulary: Vec<String> = ["▁a", "b", "c"].map(String::from).to_vec();
        // The transducer sees the tanh of each frame.
        let one = 1f32.tanh();
        let decoder = RnntDecoder {
            transducer: frame_transducer(
                &[0.0, 0.0, 0.0, 1.0],
                &[10.0 / one, -2.0 / one, -1.5 / one, 0.0],
            ),
            max_symbols: NonZeroUsize::MIN,
            time_ratio: 0.08,
            vocabulary,
        };
        let features: Vec<f32> = frames.iter().flat_map(|&x| [x, 0.0]).collect();
        let features = Tensor::from_vec(features, (1, frames.len(), 2), &Device::Cpu).unwrap();
        let config = DecodingConfig {
            expected_words: Some(ExpectedWords::new(words, &decoder.vocabulary)),
            ..DecodingConfig::default()
        };
        let (tokens, _) = decoder
            .decode(&features, &DecoderState::default(), &config, end)
            .unwrap();
        tokens.iter().map(|token| token.text()).collect()
    }

    #[test]
    fn an_expected_word_replaces_a_close_choice() {
        let decode = |words: &[&str]| decode(&[A, B, PAUSE], words, WindowEnd::UtteranceEnd);
        assert_eq!(decode(&[]), " ab");
        assert_eq!(decode(&["ac"]), " ac");
        assert_eq!(decode(&[" AC "]), " ac");
        // The cheapest expected word wins.
        assert_eq!(decode(&["ac", "ab"]), " ab");
    }

    #[test]
    fn an_expected_word_can_wait_for_later_frames() {
        let frames = [A, PAUSE, B, PAUSE, A, B];
        let text = decode(&frames, &["ac"], WindowEnd::UtteranceEnd);
        assert_eq!(text, " ac ac");
    }

    #[test]
    fn a_word_that_never_completes_changes_nothing() {
        for word in ["acc", "acz", "zac", "", " "] {
            let text = decode(&[A, B], &[word], WindowEnd::UtteranceEnd);
            assert_eq!(text, " ab", "{word:?}");
        }
    }

    #[test]
    fn a_longer_word_is_not_cut_to_an_expected_one() {
        let text = decode(&[A, B, B], &["ac"], WindowEnd::UtteranceEnd);
        assert_eq!(text, " abb");
    }

    #[test]
    fn a_word_at_the_window_end_needs_the_utterance_end() {
        let decode = |end| decode(&[A, B], &["ac"], end);
        assert_eq!(decode(WindowEnd::UtteranceEnd), " ac");
        assert_eq!(decode(WindowEnd::MoreFrames), " ab");
    }

    #[test]
    fn phonetic_matcher_normalizes_homophones_and_preserves_distinct_words() {
        let vocab = vec!["▁a".to_string()];
        let expected = ExpectedWords::new(
            &["Herdr", "Hyprland", "NeuTTS", "Utter", "PipeWire"],
            &vocab,
        );
        let tok = |s: &str, t: f64| AlignedToken::new(0, s.to_string(), t, 0.1, 0.9);
        let input = vec![
            tok(" Open", 0.0),
            tok(" Herder", 0.2),
            tok(" and", 0.4),
            tok(" harder", 0.5),
            tok(" new", 0.7),
            tok(" TTS.", 0.8),
            tok(" water", 1.0),
        ];
        let out = expected.apply_phonetic(input);
        let text: String = out.iter().map(|t| t.text()).collect();
        assert_eq!(text, " Open Herdr and harder NeuTTS. water");
    }
}
