use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};

pub(crate) const DIMENSIONS: usize = 64;
pub(crate) const MAX_VOCABULARY: usize = 8_192;
pub(crate) const MAX_FILE_BYTES: u64 = 6 * 1024 * 1024;
pub(crate) const MAX_LINE_BYTES: usize = 64 + 1 + DIMENSIONS * 7 + 1;
pub(crate) const MAX_EXPANSIONS: usize = 128;
const CONTEXT_WINDOW: usize = 2;
const NEIGHBORS_PER_WORD: usize = 2;
const MIN_SIMILARITY: f32 = 0.25;

#[derive(Debug, Clone)]
pub(crate) struct SemanticEntry {
    pub(crate) term: String,
    vector: Vec<i16>,
}

#[derive(Debug, Default)]
pub(crate) struct SemanticLexicon {
    entries: Vec<SemanticEntry>,
}

#[derive(Debug, Default)]
pub(crate) struct SemanticIndexBuilder {
    word_ids: HashMap<String, usize>,
    words: Vec<String>,
    accumulators: Vec<i32>,
}

impl SemanticIndexBuilder {
    pub(crate) fn observe(&mut self, token: &str, preceding: &VecDeque<(String, u64)>) {
        let Some(target_id) = self.intern(token) else {
            return;
        };
        let target_index = random_index_vector(token);
        for (context, _) in preceding.iter().rev().take(CONTEXT_WINDOW) {
            let Some(context_id) = self.word_ids.get(context).copied() else {
                continue;
            };
            let context_index = random_index_vector(context);
            self.add_vector(target_id, &context_index);
            self.add_vector(context_id, &target_index);
        }
    }

    pub(crate) fn vocabulary_size(&self) -> usize {
        self.words.len()
    }

    pub(crate) fn write_to(&self, writer: &mut impl Write) -> Result<(), String> {
        let mut order = (0..self.words.len()).collect::<Vec<_>>();
        order.sort_unstable_by(|left, right| self.words[*left].cmp(&self.words[*right]));
        for id in order {
            let start = id * DIMENSIONS;
            let values = &self.accumulators[start..start + DIMENSIONS];
            let scale = values
                .iter()
                .map(|value| value.unsigned_abs())
                .max()
                .unwrap_or(0);
            write!(writer, "{}\t", self.words[id])
                .map_err(|error| format!("Could not write semantic index: {error}"))?;
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    writer
                        .write_all(b",")
                        .map_err(|error| format!("Could not write semantic index: {error}"))?;
                }
                let quantized = if scale == 0 {
                    0
                } else {
                    ((*value as f64 * i16::MAX as f64 / scale as f64).round() as i32)
                        .clamp(i16::MIN as i32, i16::MAX as i32) as i16
                };
                write!(writer, "{quantized}")
                    .map_err(|error| format!("Could not write semantic index: {error}"))?;
            }
            writer
                .write_all(b"\n")
                .map_err(|error| format!("Could not write semantic index: {error}"))?;
        }
        Ok(())
    }

    fn intern(&mut self, word: &str) -> Option<usize> {
        if let Some(id) = self.word_ids.get(word) {
            return Some(*id);
        }
        if self.words.len() >= MAX_VOCABULARY {
            return None;
        }
        let id = self.words.len();
        self.words.push(word.to_string());
        self.word_ids.insert(word.to_string(), id);
        self.accumulators.resize(self.words.len() * DIMENSIONS, 0);
        Some(id)
    }

    fn add_vector(&mut self, word_id: usize, features: &[(usize, i32); 8]) {
        let start = word_id * DIMENSIONS;
        for (dimension, value) in features {
            let slot = &mut self.accumulators[start + dimension];
            *slot = slot.saturating_add(*value);
        }
    }
}

impl SemanticLexicon {
    pub(crate) fn load(reader: impl Read, expected_count: u64) -> Result<Self, String> {
        if expected_count > MAX_VOCABULARY as u64 {
            return Err("Semantic lexicon exceeds its vocabulary bound.".into());
        }
        let mut reader = BufReader::new(reader);
        let mut line = Vec::new();
        let mut entries = Vec::with_capacity(expected_count as usize);
        let mut previous: Option<String> = None;
        loop {
            line.clear();
            let read = reader
                .read_until(b'\n', &mut line)
                .map_err(|error| format!("Could not read semantic index: {error}"))?;
            if read == 0 {
                break;
            }
            if line.len() > MAX_LINE_BYTES {
                return Err("Semantic index record exceeds its size bound.".into());
            }
            let text = std::str::from_utf8(&line)
                .map_err(|_| "Semantic index contains invalid UTF-8 bytes.".to_string())?
                .trim_end_matches('\n');
            let (term, values) = text
                .split_once('\t')
                .ok_or_else(|| "Semantic index record is missing its vector.".to_string())?;
            if !valid_term(term) || previous.as_deref().is_some_and(|last| last >= term) {
                return Err("Semantic index terms are invalid, duplicated, or unordered.".into());
            }
            let vector = values
                .split(',')
                .map(|value| {
                    value
                        .parse::<i16>()
                        .map_err(|_| "Semantic index contains an invalid vector value.".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            if vector.len() != DIMENSIONS {
                return Err("Semantic index vector has the wrong dimension.".into());
            }
            previous = Some(term.to_string());
            entries.push(SemanticEntry {
                term: term.to_string(),
                vector,
            });
            if entries.len() > MAX_VOCABULARY {
                return Err("Semantic index contains more terms than its bound allows.".into());
            }
        }
        if entries.len() as u64 != expected_count {
            return Err("Semantic index term count does not match its manifest.".into());
        }
        Ok(Self { entries })
    }

    pub(crate) fn expand_ngrams(&self, terms: &[String]) -> Vec<String> {
        let exact = terms.iter().cloned().collect::<HashSet<_>>();
        let mut candidates = Vec::<(String, f32)>::new();
        for term in terms {
            let words = term.split(' ').collect::<Vec<_>>();
            if !(2..=4).contains(&words.len()) {
                continue;
            }
            let options = words
                .iter()
                .map(|word| {
                    let mut choices = vec![(word.to_string(), 1.0_f32)];
                    if !is_common_word(word) {
                        choices.extend(self.nearest(word));
                    }
                    choices
                })
                .collect::<Vec<_>>();
            let mut generated = Vec::new();
            enumerate_expansions(
                &options,
                0,
                &mut Vec::with_capacity(words.len()),
                1.0,
                false,
                &mut generated,
            );
            candidates.extend(
                generated
                    .into_iter()
                    .filter(|(candidate, _)| !exact.contains(candidate)),
            );
        }
        candidates.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        let mut seen = exact;
        let mut output = Vec::with_capacity(MAX_EXPANSIONS);
        for (candidate, _) in candidates {
            if seen.insert(candidate.clone()) {
                output.push(candidate);
                if output.len() >= MAX_EXPANSIONS {
                    break;
                }
            }
        }
        output
    }

    fn nearest(&self, term: &str) -> Vec<(String, f32)> {
        let Ok(query_index) = self
            .entries
            .binary_search_by(|entry| entry.term.as_str().cmp(term))
        else {
            return Vec::new();
        };
        let query = &self.entries[query_index].vector;
        let query_norm = squared_norm(query);
        if query_norm == 0 {
            return Vec::new();
        }
        let mut scored = self
            .entries
            .iter()
            .filter(|entry| entry.term != term && !is_common_word(&entry.term))
            .filter_map(|entry| {
                let candidate_norm = squared_norm(&entry.vector);
                if candidate_norm == 0 {
                    return None;
                }
                let dot = query
                    .iter()
                    .zip(&entry.vector)
                    .map(|(left, right)| *left as i64 * *right as i64)
                    .sum::<i64>();
                let similarity =
                    dot as f64 / ((query_norm as f64).sqrt() * (candidate_norm as f64).sqrt());
                (similarity >= MIN_SIMILARITY as f64)
                    .then(|| (entry.term.clone(), similarity as f32))
            })
            .collect::<Vec<_>>();
        scored.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        scored.truncate(NEIGHBORS_PER_WORD);
        scored
    }
}

fn enumerate_expansions(
    options: &[Vec<(String, f32)>],
    position: usize,
    current: &mut Vec<String>,
    score: f32,
    changed: bool,
    output: &mut Vec<(String, f32)>,
) {
    if position == options.len() {
        if changed {
            output.push((current.join(" "), score));
        }
        return;
    }
    for (word, similarity) in &options[position] {
        current.push(word.clone());
        enumerate_expansions(
            options,
            position + 1,
            current,
            score * similarity,
            changed || similarity.to_bits() != 1.0_f32.to_bits(),
            output,
        );
        current.pop();
    }
}

fn squared_norm(vector: &[i16]) -> i64 {
    vector
        .iter()
        .map(|value| *value as i64 * *value as i64)
        .sum()
}

fn valid_term(term: &str) -> bool {
    !term.is_empty()
        && term.len() <= 64
        && term
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

fn is_common_word(word: &str) -> bool {
    matches!(
        word,
        "a" | "about"
            | "after"
            | "all"
            | "also"
            | "an"
            | "and"
            | "any"
            | "are"
            | "as"
            | "at"
            | "be"
            | "been"
            | "before"
            | "being"
            | "but"
            | "by"
            | "can"
            | "could"
            | "did"
            | "do"
            | "does"
            | "for"
            | "from"
            | "had"
            | "has"
            | "have"
            | "he"
            | "her"
            | "here"
            | "hers"
            | "him"
            | "his"
            | "how"
            | "i"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "me"
            | "more"
            | "most"
            | "my"
            | "no"
            | "not"
            | "of"
            | "on"
            | "one"
            | "or"
            | "our"
            | "out"
            | "she"
            | "so"
            | "some"
            | "such"
            | "than"
            | "that"
            | "the"
            | "their"
            | "them"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "to"
            | "too"
            | "up"
            | "us"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
    )
}

fn random_index_vector(word: &str) -> [(usize, i32); 8] {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in word.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut output = [(0, 0); 8];
    for item in &mut output {
        hash = splitmix64(hash);
        *item = (
            (hash as usize) % DIMENSIONS,
            if hash >> 63 == 1 { 1 } else { -1 },
        );
    }
    output
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn semantic_index_round_trips_and_expands_a_context_neighbor() {
        let mut builder = SemanticIndexBuilder::default();
        for sentence in [
            "the cat journeys through shared garden paths",
            "the feline rests through shared garden paths",
        ] {
            let mut preceding = VecDeque::new();
            for token in sentence.split_whitespace() {
                builder.observe(token, &preceding);
                preceding.push_back((token.to_string(), 0));
                while preceding.len() > 4 {
                    preceding.pop_front();
                }
            }
        }
        let mut bytes = Vec::new();
        builder.write_to(&mut bytes).unwrap();
        let lexicon =
            SemanticLexicon::load(Cursor::new(bytes), builder.vocabulary_size() as u64).unwrap();
        let alternatives = lexicon.expand_ngrams(&["feline journeys".into()]);
        assert!(alternatives.iter().any(|term| term == "cat journeys"));
    }

    #[test]
    fn semantic_loader_rejects_unordered_or_malformed_vectors() {
        let malformed = b"zeta\t0\nalpha\t0\n";
        assert!(SemanticLexicon::load(Cursor::new(malformed), 2).is_err());
        assert!(SemanticLexicon::load(Cursor::new(b"alpha\t1,2\n"), 1).is_err());
    }
}
