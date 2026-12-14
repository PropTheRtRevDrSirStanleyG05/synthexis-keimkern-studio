//! Deterministic, bounded byte-pair-style tokenization for the standalone language-model path.
//!
//! The optional token-level recurrent trainer uses this tokenizer and persists its merge table in
//! checkpoint schema v32; the Training Studio exposes a separate BPE training panel alongside its
//! character-level path. This utility has no external dependencies so its merge/encode/decode
//! behavior is independently testable.

use std::collections::HashMap;

pub const MAX_BPE_VOCABULARY_SIZE: usize = 4096;
pub const MAX_BPE_MERGES: usize = 3072;
pub const MAX_BPE_TRAINING_CHARS: usize = 512 * 1024;
/// Caps merge-token size so prompt suffix tokenization and generated output stay bounded.
pub const MAX_BPE_TOKEN_CHARS: usize = 256;

/// A Unicode-scalar BPE tokenizer. ID zero is reserved for unknown scalars; learned merges are
/// stored in rank order and applied in deterministic right-to-left sweeps, keeping suffix windows
/// independent of arbitrarily long left prefixes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpeTokenizer {
    vocabulary: Vec<String>,
    base_vocabulary_size: usize,
    merges: Vec<(usize, usize)>,
    base_character_ids: HashMap<char, usize>,
    /// Cached merge ranks for encode(); rebuilding this HashMap per encode
    /// call dominated pool-encoding time at scale.
    ranks: HashMap<(usize, usize), usize>,
}

impl BpeTokenizer {
    /// Learn character bases and pair merges from training text only.
    ///
    /// `vocabulary_size` includes the unknown token. Ties are resolved by pair ID so repeated
    /// training on the same text always produces identical IDs and merges.
    pub fn train(
        training_text: &str,
        vocabulary_size: usize,
        min_pair_frequency: usize,
    ) -> Result<Self, String> {
        if training_text.is_empty() {
            return Err("Tokenizer training text must not be empty.".into());
        }
        if training_text.chars().count() > MAX_BPE_TRAINING_CHARS {
            return Err(format!(
                "Tokenizer training text exceeds the {MAX_BPE_TRAINING_CHARS}-character limit."
            ));
        }
        if !(2..=MAX_BPE_VOCABULARY_SIZE).contains(&vocabulary_size) {
            return Err(format!(
                "Tokenizer vocabulary size must be between 2 and {MAX_BPE_VOCABULARY_SIZE}."
            ));
        }
        if min_pair_frequency == 0 {
            return Err("Tokenizer minimum pair frequency must be at least one.".into());
        }

        let mut character_counts = HashMap::<char, usize>::new();
        for character in training_text.chars() {
            *character_counts.entry(character).or_default() += 1;
        }
        let mut frequent_characters = character_counts.into_iter().collect::<Vec<_>>();
        frequent_characters
            .sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
        frequent_characters.truncate(vocabulary_size - 1);

        let mut vocabulary = vec!["<unk>".to_string()];
        let mut base_character_ids = HashMap::new();
        for (character, _) in frequent_characters {
            let id = vocabulary.len();
            vocabulary.push(character.to_string());
            base_character_ids.insert(character, id);
        }
        let base_vocabulary_size = vocabulary.len() - 1;
        let mut encoded = training_text
            .chars()
            .map(|character| base_character_ids.get(&character).copied().unwrap_or(0))
            .collect::<Vec<_>>();
        let mut merges = Vec::with_capacity(vocabulary_size.saturating_sub(vocabulary.len()));

        while vocabulary.len() < vocabulary_size && merges.len() < MAX_BPE_MERGES {
            let mut pair_counts = HashMap::<(usize, usize), usize>::new();
            for pair in encoded.windows(2) {
                if pair[0] != 0 && pair[1] != 0 {
                    *pair_counts.entry((pair[0], pair[1])).or_default() += 1;
                }
            }
            let mut candidates = pair_counts
                .into_iter()
                .filter(|((left, right), count)| {
                    *count >= min_pair_frequency
                        && vocabulary[*left]
                            .chars()
                            .count()
                            .saturating_add(vocabulary[*right].chars().count())
                            <= MAX_BPE_TOKEN_CHARS
                })
                .collect::<Vec<_>>();
            candidates
                .sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
            let Some(((left, right), _)) = candidates.into_iter().next() else {
                break;
            };
            let merged_token = format!("{}{}", vocabulary[left], vocabulary[right]);
            let merged_id = vocabulary.len();
            encoded = merge_pair(&encoded, left, right, merged_id);
            vocabulary.push(merged_token);
            merges.push((left, right));
        }

        Self::from_parts(vocabulary, base_vocabulary_size, merges)
    }

    /// Construct and validate a tokenizer from checkpoint-ready components.
    pub fn from_parts(
        vocabulary: Vec<String>,
        base_vocabulary_size: usize,
        merges: Vec<(usize, usize)>,
    ) -> Result<Self, String> {
        if vocabulary.len() < 2 || vocabulary.len() > MAX_BPE_VOCABULARY_SIZE {
            return Err("Tokenizer vocabulary length is outside the supported bounds.".into());
        }
        if vocabulary.first().map(String::as_str) != Some("<unk>") {
            return Err("Tokenizer ID zero must be the <unk> token.".into());
        }
        if vocabulary
            .iter()
            .skip(1)
            .any(|token| token.chars().count() > MAX_BPE_TOKEN_CHARS)
        {
            return Err("Tokenizer merge tokens exceed the supported character bound.".into());
        }
        if base_vocabulary_size == 0
            || base_vocabulary_size >= vocabulary.len()
            || merges.len() > MAX_BPE_MERGES
            || base_vocabulary_size + merges.len() + 1 != vocabulary.len()
        {
            return Err("Tokenizer base vocabulary and merge counts do not match.".into());
        }

        let mut base_character_ids = HashMap::new();
        for (id, token) in vocabulary
            .iter()
            .enumerate()
            .take(base_vocabulary_size + 1)
            .skip(1)
        {
            let mut characters = token.chars();
            let Some(character) = characters.next() else {
                return Err("Tokenizer base tokens must not be empty.".into());
            };
            if characters.next().is_some() || base_character_ids.insert(character, id).is_some() {
                return Err("Tokenizer base tokens must be unique Unicode scalars.".into());
            }
        }

        for (index, &(left, right)) in merges.iter().enumerate() {
            let merged_id = base_vocabulary_size + index + 1;
            if left == 0 || right == 0 || left >= merged_id || right >= merged_id {
                return Err("Tokenizer merge references an unavailable or unknown token.".into());
            }
            if vocabulary[merged_id] != format!("{}{}", vocabulary[left], vocabulary[right]) {
                return Err("Tokenizer merge text does not match its parent tokens.".into());
            }
        }

        let ranks = merges
            .iter()
            .enumerate()
            .map(|(i, &pair)| (pair, i))
            .collect();
        Ok(Self {
            vocabulary,
            base_vocabulary_size,
            merges,
            base_character_ids,
            ranks,
        })
    }

    pub fn vocabulary(&self) -> &[String] {
        &self.vocabulary
    }

    pub fn base_vocabulary_size(&self) -> usize {
        self.base_vocabulary_size
    }

    pub fn merges(&self) -> &[(usize, usize)] {
        &self.merges
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        // Rank-ordered BPE encode: repeatedly apply the lowest-rank merge
        // present (right-to-left within that pair, matching merge_pair).
        // Equivalent to sweeping merges in rank order, but O(len^2) instead
        // of O(merges * len), which matters at vocab ~1024.
        let mut encoded = text
            .chars()
            .map(|character| {
                self.base_character_ids
                    .get(&character)
                    .copied()
                    .unwrap_or(0)
            })
            .collect::<Vec<_>>();
        if self.merges.is_empty() {
            return encoded;
        }
        let ranks = &self.ranks;
        loop {
            let mut best: Option<usize> = None;
            for pair in encoded.windows(2) {
                if let Some(&rank) = ranks.get(&(pair[0], pair[1])) {
                    if best.map_or(true, |b| rank < b) {
                        best = Some(rank);
                    }
                }
            }
            let Some(rank) = best else { break };
            let (left, right) = self.merges[rank];
            let merged_id = self.base_vocabulary_size + rank + 1;
            encoded = merge_pair(&encoded, left, right, merged_id);
        }
        encoded
    }

    /// Encode text losslessly while preserving ordinary BPE IDs. Scalars absent
    /// from the checkpoint vocabulary use virtual UTF-8 byte IDs appended after
    /// the saved vocabulary; this does not change the serialized BPE vocabulary
    /// or the behavior of the legacy `encode` method.
    pub fn encode_lossless(&self, text: &str) -> Vec<usize> {
        let mut encoded = Vec::new();
        let mut known = String::new();
        let flush_known = |known: &mut String, encoded: &mut Vec<usize>| {
            if !known.is_empty() {
                encoded.extend(self.encode(known));
                known.clear();
            }
        };
        for character in text.chars() {
            if self.base_character_ids.contains_key(&character) {
                known.push(character);
            } else {
                flush_known(&mut known, &mut encoded);
                encoded.extend(
                    character
                        .to_string()
                        .bytes()
                        .map(|byte| self.vocabulary.len() + byte as usize),
                );
            }
        }
        flush_known(&mut known, &mut encoded);
        encoded
    }

    /// Decode BPE and virtual byte-fallback IDs to their exact concatenated
    /// bytes. Callers that need valid text should decode the full sequence, not
    /// individual byte IDs, because a Unicode scalar may span several IDs.
    pub fn decode_lossless_bytes(&self, ids: &[usize]) -> Vec<u8> {
        let mut decoded = Vec::new();
        for &id in ids {
            if id == 0 || id >= self.vocabulary.len().saturating_add(256) {
                decoded.extend_from_slice("\u{fffd}".as_bytes());
            } else if id < self.vocabulary.len() {
                decoded.extend_from_slice(self.vocabulary[id].as_bytes());
            } else {
                decoded.push((id - self.vocabulary.len()) as u8);
            }
        }
        decoded
    }

    /// Decode a complete lossless token sequence as text. All sequences emitted
    /// by `encode_lossless` are valid UTF-8 and round-trip exactly.
    pub fn decode_lossless(&self, ids: &[usize]) -> String {
        String::from_utf8_lossy(&self.decode_lossless_bytes(ids)).into_owned()
    }

    /// Encode only the trailing token window needed for causal inference. One extra maximum-size
    /// token of left overlap keeps merges in the returned suffix independent of an earlier prefix.
    pub fn encode_suffix(&self, text: &str, max_tokens: usize) -> Vec<usize> {
        if max_tokens == 0 {
            return Vec::new();
        }
        let max_chars = max_tokens
            .saturating_add(1)
            .saturating_mul(MAX_BPE_TOKEN_CHARS);
        let suffix = text
            .chars()
            .rev()
            .take(max_chars)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<String>();
        let mut encoded = self.encode(&suffix);
        let start = encoded.len().saturating_sub(max_tokens);
        encoded.drain(..start);
        encoded
    }

    /// Decode token IDs, rendering unknown or invalid IDs as the Unicode replacement character.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut decoded = String::new();
        for &id in ids {
            if id == 0 || id >= self.vocabulary.len() {
                decoded.push('\u{fffd}');
            } else {
                decoded.push_str(&self.vocabulary[id]);
            }
        }
        decoded
    }
}

fn merge_pair(ids: &[usize], left: usize, right: usize, merged_id: usize) -> Vec<usize> {
    let mut merged = Vec::with_capacity(ids.len());
    let mut index = ids.len();
    while index > 0 {
        if index >= 2 && ids[index - 2] == left && ids[index - 1] == right {
            merged.push(merged_id);
            index -= 2;
        } else {
            merged.push(ids[index - 1]);
            index -= 1;
        }
    }
    merged.reverse();
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_deterministic_merges_and_round_trips_code_and_text() {
        let training =
            "fn parseValue(input: &str) -> Result<(), Error> {\n    Ok(())\n}\n".repeat(8);
        let first = BpeTokenizer::train(&training, 192, 2).unwrap();
        let second = BpeTokenizer::train(&training, 192, 2).unwrap();

        assert_eq!(first, second);
        assert!(!first.merges().is_empty());
        assert_eq!(first.decode(&first.encode(&training)), training);
        for symbol in ["f", "n", "-", ">", "{", "}", "(", ")"] {
            assert!(first.vocabulary().iter().any(|token| token == symbol));
        }
    }

    #[test]
    fn preserves_case_and_unknown_scalars_are_explicit() {
        let tokenizer = BpeTokenizer::train("Value value value", 32, 2).unwrap();
        let encoded = tokenizer.encode("Value Ω");
        assert!(encoded.contains(&0));
        assert_eq!(tokenizer.decode(&encoded), "Value \u{fffd}");
        assert_ne!(tokenizer.encode("Value"), tokenizer.encode("value"));
    }

    #[test]
    fn lossless_fallback_round_trips_unseen_unicode_without_changing_legacy_ids() {
        let tokenizer = BpeTokenizer::train("Value value value", 32, 2).unwrap();
        let text = "Value Ω 🙂 \u{e000}";
        let legacy = tokenizer.encode("Value Ω");
        let lossless = tokenizer.encode_lossless(text);
        assert!(lossless.iter().all(|&id| id != 0));
        assert!(lossless
            .iter()
            .any(|&id| id >= tokenizer.vocabulary().len()));
        assert_eq!(tokenizer.decode_lossless(&lossless), text);
        assert_eq!(tokenizer.encode("Value Ω"), legacy);
        assert_eq!(tokenizer.decode(&legacy), "Value \u{fffd}");
    }

    #[test]
    fn suffix_encoding_is_bounded_and_matches_full_encoding_tail() {
        let training = "ab".repeat(2_000);
        let tokenizer = BpeTokenizer::train(&training, 64, 2).unwrap();
        let long_contexts = [
            "ab".repeat(5_000),
            format!("{}a", "ab".repeat(5_000)),
            "aba".repeat(3_500),
            format!("{}b", "aba".repeat(3_500)),
        ];
        for long_context in &long_contexts {
            let full = tokenizer.encode(long_context);
            let suffix = tokenizer.encode_suffix(long_context, 12);
            assert!(suffix.len() <= 12);
            assert_eq!(suffix, full[full.len().saturating_sub(12)..]);
        }
        assert!(tokenizer.encode_suffix(&long_contexts[0], 0).is_empty());
        assert!(tokenizer
            .vocabulary()
            .iter()
            .skip(1)
            .all(|token| token.chars().count() <= MAX_BPE_TOKEN_CHARS));
    }

    #[test]
    fn validates_checkpoint_components_and_rejects_bad_merge_references() {
        let tokenizer = BpeTokenizer::train("abababab", 8, 2).unwrap();
        assert_eq!(
            BpeTokenizer::from_parts(
                tokenizer.vocabulary().to_vec(),
                tokenizer.base_vocabulary_size(),
                tokenizer.merges().to_vec(),
            )
            .unwrap(),
            tokenizer
        );
        assert!(BpeTokenizer::from_parts(
            vec!["<unk>".into(), "a".into(), "aa".into()],
            1,
            vec![(0, 1)],
        )
        .is_err());
    }

    #[test]
    fn rejects_empty_input_and_unbounded_vocabulary_requests() {
        assert!(BpeTokenizer::train("", 32, 2).is_err());
        assert!(BpeTokenizer::train("abc", MAX_BPE_VOCABULARY_SIZE + 1, 2).is_err());
        assert!(BpeTokenizer::train(&"x".repeat(MAX_BPE_TRAINING_CHARS + 1), 32, 2,).is_err());
        assert!(BpeTokenizer::train("abc", 32, 0).is_err());
    }
}
