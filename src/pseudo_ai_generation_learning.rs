//! Lightweight after-generation learning for Pseudo-AI.
//!
//! This is a bounded retrieval memory, not model-weight training and not the
//! shared Chimera TTT path. Only verifier-approved outputs are promoted. The
//! exact normalized-query recall is shared across sessions, as requested.
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::path::Path;

pub const MAX_GENERATION_MEMORIES: usize = 512;
pub const MAX_GENERATION_MEMORY_BYTES: usize = 2 * 1024 * 1024;
const MAX_QUERY_BYTES: usize = 4 * 1024;
const MAX_ANSWER_BYTES: usize = 24 * 1024;
const MAX_PERSISTED_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MEMORY_FILE_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationSource {
    Gguf,
    Chimera,
    ExternalApi,
    PseudoAi,
    FrontierAgent,
    HumanAuthored,
    Other,
}

impl GenerationSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Chimera => "chimera",
            Self::ExternalApi => "external_api",
            Self::PseudoAi => "pseudo_ai",
            Self::FrontierAgent => "frontier_agent",
            Self::HumanAuthored => "human_authored",
            Self::Other => "other",
        }
    }

    pub fn from_community_label(label: &str) -> Option<Self> {
        match label {
            "gguf" => Some(Self::Gguf),
            "chimera" => Some(Self::Chimera),
            "external_api" => Some(Self::ExternalApi),
            "pseudo_ai" => Some(Self::PseudoAi),
            "frontier_agent" => Some(Self::FrontierAgent),
            "human_authored" => Some(Self::HumanAuthored),
            "other" => Some(Self::Other),
            _ => None,
        }
    }
}

impl<'de> Deserialize<'de> for GenerationSource {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Ok(match value.as_str() {
            "gguf" => Self::Gguf,
            "chimera" => Self::Chimera,
            "external_api" => Self::ExternalApi,
            "pseudo_ai" => Self::PseudoAi,
            "frontier_agent" => Self::FrontierAgent,
            "human_authored" => Self::HumanAuthored,
            "other" => Self::Other,
            _ => Self::Other,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LearnedGeneration {
    /// Original trimmed user question, retained for explicit local review.
    /// Older memory snapshots omit this field and fall back to the normalized key.
    #[serde(default)]
    question: String,
    normalized_query: String,
    answer: String,
    source: GenerationSource,
    verifier_score: f32,
    reinforcements: u32,
}

#[derive(Clone, Debug, Default)]
pub struct GenerationMemory {
    entries: VecDeque<LearnedGeneration>,
    resident_bytes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LearnedAnswer {
    pub text: String,
    pub source: GenerationSource,
    pub verifier_score: f32,
}

/// Exact local content and provenance for records that passed the verifier.
/// This projection is used only by the explicitly invoked review/export UI.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedKnowledgeRecord {
    pub question: String,
    pub answer: String,
    pub source: GenerationSource,
    pub verifier_score: f32,
}

#[derive(Serialize, Deserialize)]
struct MemoryFile {
    version: u32,
    entries: Vec<LearnedGeneration>,
}

fn normalize_query(query: &str) -> String {
    query
        .trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['?', '.'])
        .to_string()
}

impl GenerationMemory {
    /// Promote one post-generation answer only when the deterministic
    /// verifier clears the same threshold used by verified session memory.
    /// Conflicting answers to an already learned exact prompt are not replaced.
    pub fn learn(
        &mut self,
        query: &str,
        answer: &str,
        source: GenerationSource,
        verifier_score: f32,
    ) -> bool {
        if !verifier_score.is_finite()
            || verifier_score > 1.0
            || verifier_score < crate::session_state::LEARN_VERIFIER_BAR
            || query.trim().is_empty()
            || query.len() > MAX_QUERY_BYTES
            || answer.trim().is_empty()
            || answer.len() > MAX_ANSWER_BYTES
        {
            return false;
        }
        let normalized_query = normalize_query(query);
        if normalized_query.is_empty() {
            return false;
        }
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|entry| entry.normalized_query == normalized_query)
        {
            if existing.answer != answer.trim() {
                return false;
            }
            existing.verifier_score = existing.verifier_score.max(verifier_score);
            existing.source = source;
            existing.reinforcements = existing.reinforcements.saturating_add(1);
            return true;
        }

        let entry = LearnedGeneration {
            question: query.trim().to_string(),
            normalized_query,
            answer: answer.trim().to_string(),
            source,
            verifier_score,
            reinforcements: 1,
        };
        let entry_bytes = entry.question.len()
            + entry.normalized_query.len()
            + entry.answer.len()
            + std::mem::size_of::<LearnedGeneration>()
            + 64;
        if entry_bytes > MAX_GENERATION_MEMORY_BYTES {
            return false;
        }
        while self.entries.len() >= MAX_GENERATION_MEMORIES
            || self.resident_bytes.saturating_add(entry_bytes) > MAX_GENERATION_MEMORY_BYTES
        {
            let Some(oldest) = self.entries.pop_front() else {
                return false;
            };
            self.resident_bytes = self.resident_bytes.saturating_sub(
                oldest.question.len()
                    + oldest.normalized_query.len()
                    + oldest.answer.len()
                    + std::mem::size_of::<LearnedGeneration>()
                    + 64,
            );
        }
        self.resident_bytes = self.resident_bytes.saturating_add(entry_bytes);
        self.entries.push_back(entry);
        true
    }

    /// Exact normalized-question recall only; no fuzzy generalization is
    /// performed, so a similar but different request cannot inherit an answer.
    pub fn answer(&self, query: &str) -> Option<LearnedAnswer> {
        let normalized_query = normalize_query(query);
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.normalized_query == normalized_query)
            .map(|entry| LearnedAnswer {
                text: entry.answer.clone(),
                source: entry.source,
                verifier_score: entry.verifier_score,
            })
    }

    /// Load a versioned snapshot, validating every row through the same caps
    /// and verifier threshold as live learning. Missing file means empty memory.
    pub fn load(path: &Path) -> Result<Self, String> {
        let metadata = match fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default())
            }
            Err(error) => return Err(format!("could not stat generation memory: {error}")),
        };
        if metadata.len() > MAX_PERSISTED_FILE_BYTES {
            return Err(format!(
                "generation-memory snapshot exceeds {MAX_PERSISTED_FILE_BYTES} bytes"
            ));
        }
        let bytes =
            fs::read(path).map_err(|error| format!("could not read generation memory: {error}"))?;
        let snapshot: MemoryFile = serde_json::from_slice(&bytes)
            .map_err(|error| format!("invalid generation-memory JSON: {error}"))?;
        if snapshot.version != MEMORY_FILE_VERSION {
            return Err(format!(
                "unsupported generation-memory version {}",
                snapshot.version
            ));
        }
        let mut memory = Self::default();
        for entry in snapshot.entries {
            let question = if entry.question.trim().is_empty() {
                entry.normalized_query.as_str()
            } else {
                entry.question.as_str()
            };
            memory.learn(question, &entry.answer, entry.source, entry.verifier_score);
        }
        Ok(memory)
    }

    /// Persist atomically using a sibling temporary file and rename.
    pub fn persist(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!("could not create generation-memory directory: {error}")
            })?;
        }
        let snapshot = MemoryFile {
            version: MEMORY_FILE_VERSION,
            entries: self.entries.iter().cloned().collect(),
        };
        let bytes = serde_json::to_vec(&snapshot)
            .map_err(|error| format!("could not encode generation memory: {error}"))?;
        if bytes.len() as u64 > MAX_PERSISTED_FILE_BYTES {
            return Err("serialized generation-memory snapshot exceeds file cap".into());
        }
        let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
        fs::write(&tmp, bytes)
            .map_err(|error| format!("could not write generation-memory snapshot: {error}"))?;
        if let Err(error) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!(
                "could not replace generation-memory snapshot: {error}"
            ));
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return only entries already accepted by `learn`'s verifier gate.
    /// Nothing is staged or exported by this accessor.
    pub fn verified_records(&self) -> Vec<VerifiedKnowledgeRecord> {
        self.entries
            .iter()
            .map(|entry| VerifiedKnowledgeRecord {
                question: if entry.question.trim().is_empty() {
                    entry.normalized_query.clone()
                } else {
                    entry.question.clone()
                },
                answer: entry.answer.clone(),
                source: entry.source,
                verifier_score: entry.verifier_score,
            })
            .collect()
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn verified_answers_are_recalled_across_sessions_with_provenance() {
        let mut memory = GenerationMemory::default();
        assert!(!memory.learn("What is 6 times 7?", "42", GenerationSource::PseudoAi, 0.79));
        assert!(memory.is_empty());
        assert!(memory.learn("What is 6 times 7?", "42", GenerationSource::Gguf, 1.0));
        let recalled = memory.answer(" what is 6 times 7? ").unwrap();
        assert_eq!(recalled.text, "42");
        assert_eq!(recalled.source, GenerationSource::Gguf);
        assert!(memory.answer("What is 6 times 8?").is_none());
        assert_eq!(memory.verified_records()[0].question, "What is 6 times 7?");
    }

    #[test]
    fn retired_source_deserializes_as_other_but_is_not_a_current_pack_label() {
        assert_eq!(
            serde_json::from_str::<GenerationSource>("\"seeded\"").unwrap(),
            GenerationSource::Other
        );
        assert_eq!(GenerationSource::from_community_label("chimera"), Some(GenerationSource::Chimera));
        assert_eq!(GenerationSource::from_community_label("pseudo_ai"), Some(GenerationSource::PseudoAi));
        assert_eq!(GenerationSource::from_community_label("seeded"), None);
    }

    #[test]
    fn conflicting_answer_does_not_overwrite_verified_memory() {
        let mut memory = GenerationMemory::default();
        assert!(memory.learn("capital of France?", "Paris", GenerationSource::PseudoAi, 1.0));
        assert!(!memory.learn("capital of France?", "Lyon", GenerationSource::Gguf, 1.0));
        assert_eq!(memory.answer("capital of France?").unwrap().text, "Paris");
    }

    #[test]
    fn memory_is_bounded() {
        let mut memory = GenerationMemory::default();
        for i in 0..=MAX_GENERATION_MEMORIES {
            assert!(memory.learn(
                &format!("question {i}"),
                &format!("answer {i}"),
                GenerationSource::PseudoAi,
                1.0,
            ));
        }
        assert_eq!(memory.len(), MAX_GENERATION_MEMORIES);
        assert!(memory.resident_bytes() <= MAX_GENERATION_MEMORY_BYTES);
        assert!(memory.answer("question 0").is_none());
    }

    #[test]
    fn persistent_snapshot_round_trips_across_new_memory_instances() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "pseudo-generation-memory-{}-{unique}.json",
            std::process::id()
        ));
        let mut memory = GenerationMemory::default();
        assert!(memory.learn(
            "verified question?",
            "verified answer",
            GenerationSource::Gguf,
            0.95
        ));
        memory.persist(&path).unwrap();
        let reloaded = GenerationMemory::load(&path).unwrap();
        let answer = reloaded.answer("verified question?").unwrap();
        assert_eq!(answer.text, "verified answer");
        assert_eq!(answer.source, GenerationSource::Gguf);
        assert_eq!(answer.verifier_score, 0.95);
        std::fs::remove_file(path).unwrap();
    }
}
