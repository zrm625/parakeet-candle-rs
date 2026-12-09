use candle::Result;

/// The text of token `id`, with SentencePiece's `▁` turned into a space.
///
/// Fails if `id` is not in `vocabulary`. Model loading checks that every
/// class the decoders can emit has an entry, so an error here means a bug.
pub(crate) fn token_text(id: usize, vocabulary: &[String]) -> Result<String> {
    vocabulary
        .get(id)
        .map(|s| s.replace('▁', " "))
        .ok_or_else(|| {
            candle::Error::Msg(format!(
                "token id {id} is outside the vocabulary of {} entries",
                vocabulary.len()
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> Vec<String> {
        vec![
            "▁hello".to_string(),
            "▁world".to_string(),
            "▁foo".to_string(),
        ]
    }

    #[test]
    fn token_text_replaces_sentencepiece_space() {
        assert_eq!(token_text(0, &vocab()).unwrap(), " hello");
        assert_eq!(token_text(2, &vocab()).unwrap(), " foo");
    }

    #[test]
    fn token_text_rejects_unknown_id() {
        let err = token_text(3, &vocab()).unwrap_err();
        assert!(
            err.to_string()
                .contains("token id 3 is outside the vocabulary of 3 entries"),
            "{err}"
        );
    }
}
