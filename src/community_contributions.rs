//! Local community-contribution diagnostics and explicitly reviewed knowledge packs.
//!
//! Aggregate counters remain content-free diagnostics. Verifier-approved
//! knowledge is imported into a local review queue only on user action; export
//! includes only individually selected records and never performs network IO.
use crate::pseudo_ai_generation_learning::{GenerationSource, VerifiedKnowledgeRecord};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const PACK_FORMAT: &str = "synthexis-pseudo-ai-community-v1";
pub const KNOWLEDGE_PACK_FORMAT: &str = "synthexis-pseudo-ai-knowledge-v1";
pub const KNOWLEDGE_VERIFIER_ID: &str = "synthexis-local-verifier-v1";
const STORE_VERSION: u32 = 2;
const PACK_VERSION: u32 = 1;
const KNOWLEDGE_PACK_VERSION: u32 = 1;
const MAX_STORE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_PACK_BYTES: usize = 64 * 1024;
const MAX_KNOWLEDGE_PACK_BYTES: usize = 2 * 1024 * 1024;
const MAX_KNOWLEDGE_RECORDS: usize = 512;
const MAX_KNOWLEDGE_BYTES: usize = 2 * 1024 * 1024;
const MAX_QUESTION_BYTES: usize = 4 * 1024;
const MAX_ANSWER_BYTES: usize = 24 * 1024;
const MAX_METADATA_BYTES: usize = 8 * 1024;
const MAX_EVIDENCE_ITEMS: usize = 32;
const MAX_COUNT: u64 = 1_000_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendCategory {
    PseudoAi,
    Gguf,
}

impl BackendCategory {
    /// Accept only the fixed labels emitted by the app's generation router.
    pub fn from_app_label(label: &str) -> Option<Self> {
        match label {
            "Pseudo-AI" => Some(Self::PseudoAi),
            "GGUF" => Some(Self::Gguf),
            _ => None,
        }
    }

    pub const ALL: [Self; 2] = [Self::PseudoAi, Self::Gguf];

    pub fn label(self) -> &'static str {
        match self {
            Self::PseudoAi => "Pseudo-AI",
            Self::Gguf => "GGUF",
        }
    }
}

fn deserialize_backend_counts<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<BackendCategory, OutcomeCounts>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let legacy: BTreeMap<String, OutcomeCounts> = BTreeMap::deserialize(deserializer)?;
    let mut counts = BTreeMap::new();
    for (label, value) in legacy {
        let category = match label.as_str() {
            "pseudo_ai" => Some(BackendCategory::PseudoAi),
            "gguf" => Some(BackendCategory::Gguf),
            // Old counters are deliberately dropped instead of resurfacing
            // a retired category in the current UI or exported packs.
            "seeded_ai" | "seeded" => None,
            _ => return Err(serde::de::Error::unknown_variant(&label, &["pseudo_ai", "gguf"])),
        };
        if let Some(category) = category {
            counts.insert(category, value);
        }
    }
    Ok(counts)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutcomeCounts {
    pub nonempty: u64,
    pub empty: u64,
    pub error: u64,
}

impl OutcomeCounts {
    fn is_within_bounds(self) -> bool {
        self.nonempty <= MAX_COUNT && self.empty <= MAX_COUNT && self.error <= MAX_COUNT
    }

    fn is_empty(self) -> bool {
        self.nonempty == 0 && self.empty == 0 && self.error == 0
    }

    fn increment(&mut self, outcome: GenerationOutcome) {
        let counter = match outcome {
            GenerationOutcome::Nonempty => &mut self.nonempty,
            GenerationOutcome::Empty => &mut self.empty,
            GenerationOutcome::Error => &mut self.error,
        };
        *counter = counter.saturating_add(1).min(MAX_COUNT);
    }

    pub fn total(self) -> u64 {
        self.nonempty
            .saturating_add(self.empty)
            .saturating_add(self.error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationOutcome {
    Nonempty,
    Empty,
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContributionPack {
    pub format: String,
    pub version: u32,
    #[serde(deserialize_with = "deserialize_backend_counts")]
    pub counts: BTreeMap<BackendCategory, OutcomeCounts>,
}

impl ContributionPack {
    pub fn validate(&self) -> Result<(), String> {
        if self.format != PACK_FORMAT || self.version != PACK_VERSION {
            return Err("unsupported community contribution pack format/version".into());
        }
        if self.counts.is_empty() || self.counts.values().all(|counts| counts.is_empty()) {
            return Err("community contribution pack contains no aggregate outcomes".into());
        }
        if self
            .counts
            .values()
            .any(|counts| !counts.is_within_bounds())
        {
            return Err("community contribution counts exceed the supported bound".into());
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        let json = serde_json::to_string_pretty(self)
            .map_err(|error| format!("could not encode contribution pack: {error}"))?;
        if json.len() > MAX_PACK_BYTES {
            return Err("community contribution pack exceeds the size cap".into());
        }
        Ok(json)
    }

    pub fn parse(json: &str) -> Result<Self, String> {
        if json.len() > MAX_PACK_BYTES {
            return Err("community contribution pack exceeds the size cap".into());
        }
        let pack: Self = serde_json::from_str(json)
            .map_err(|error| format!("invalid community contribution pack: {error}"))?;
        pack.validate()?;
        Ok(pack)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueuedKnowledgeRecord {
    pub question: String,
    pub answer: String,
    pub source: GenerationSource,
    pub verifier_score: f32,
    #[serde(default)]
    pub provenance: String,
    #[serde(default)]
    pub evidence: String,
    #[serde(default)]
    pub caveats: String,
    #[serde(default)]
    pub selected: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnowledgePackRecord {
    pub question: String,
    pub answer: String,
    pub source: String,
    pub provenance: String,
    pub evidence: Vec<String>,
    pub caveats: String,
    pub verification: KnowledgeVerification,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnowledgeVerification {
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnowledgeContributionPack {
    pub format: String,
    pub version: u32,
    pub records: Vec<KnowledgePackRecord>,
}

impl KnowledgeContributionPack {
    pub fn validate(&self) -> Result<(), String> {
        if self.format != KNOWLEDGE_PACK_FORMAT || self.version != KNOWLEDGE_PACK_VERSION {
            return Err("unsupported knowledge pack format/version".into());
        }
        if self.records.is_empty() || self.records.len() > MAX_KNOWLEDGE_RECORDS {
            return Err("knowledge pack must contain 1–512 records".into());
        }
        if self.records.iter().any(|record| !valid_pack_record(record)) {
            return Err("knowledge pack contains invalid content, evidence, or provenance".into());
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        let json = serde_json::to_string_pretty(self)
            .map_err(|error| format!("could not encode knowledge pack: {error}"))?;
        if json.len() > MAX_KNOWLEDGE_PACK_BYTES {
            return Err("knowledge pack exceeds the 2 MiB size cap".into());
        }
        Ok(json)
    }

    pub fn parse(json: &str) -> Result<Self, String> {
        if json.len() > MAX_KNOWLEDGE_PACK_BYTES {
            return Err("knowledge pack exceeds the 2 MiB size cap".into());
        }
        let pack: Self = serde_json::from_str(json)
            .map_err(|error| format!("invalid knowledge pack: {error}"))?;
        pack.validate()?;
        Ok(pack)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnowledgePackImportSummary {
    pub added: usize,
    pub skipped_unverified: usize,
    pub skipped_duplicate: usize,
    pub skipped_limit: usize,
}

fn valid_knowledge_content(question: &str, answer: &str, verifier_score: f32) -> bool {
    verifier_score.is_finite()
        && verifier_score >= crate::session_state::LEARN_VERIFIER_BAR
        && verifier_score <= 1.0
        && !question.trim().is_empty()
        && question.len() <= MAX_QUESTION_BYTES
        && !answer.trim().is_empty()
        && answer.len() <= MAX_ANSWER_BYTES
}

fn valid_queued_record(record: &QueuedKnowledgeRecord) -> bool {
    valid_knowledge_content(&record.question, &record.answer, record.verifier_score)
        && record.provenance.len() <= MAX_METADATA_BYTES
        && record.evidence.len() <= MAX_METADATA_BYTES * MAX_EVIDENCE_ITEMS
        && record.evidence.lines().count() <= MAX_EVIDENCE_ITEMS
        && record.caveats.len() <= MAX_METADATA_BYTES
}

fn valid_pack_record(record: &KnowledgePackRecord) -> bool {
    let valid_source = matches!(
        record.source.as_str(),
        "pseudo_ai" | "chimera" | "gguf" | "external_api" | "frontier_agent" | "human_authored" | "other"
    );
    let evidence: Vec<_> = record
        .evidence
        .iter()
        .map(|item| item.trim())
        .filter(|item| !item.is_empty())
        .collect();
    let metadata_ok = valid_source
        && !record.provenance.trim().is_empty()
        && record.provenance.len() <= MAX_METADATA_BYTES
        && !record.caveats.trim().is_empty()
        && record.caveats.len() <= MAX_METADATA_BYTES
        && !evidence.is_empty()
        && evidence.len() <= MAX_EVIDENCE_ITEMS
        && evidence.iter().all(|item| item.len() <= MAX_METADATA_BYTES);
    if !metadata_ok
        || record.question.trim().is_empty()
        || record.question.len() > MAX_QUESTION_BYTES
        || record.answer.trim().is_empty()
        || record.answer.len() > MAX_ANSWER_BYTES
    {
        return false;
    }
    match record.verification.status.as_str() {
        "local_verifier_passed" => {
            record.verification.score.is_some_and(|score| {
                score.is_finite()
                    && score >= crate::session_state::LEARN_VERIFIER_BAR
                    && score <= 1.0
            }) && record.verification.verifier_id.as_deref() == Some(KNOWLEDGE_VERIFIER_ID)
        }
        "candidate_unverified" => {
            record.verification.score.is_none() && record.verification.verifier_id.is_none()
        }
        _ => false,
    }
}

fn normalized_review_key(question: &str) -> String {
    question
        .trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['?', '.'])
        .to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoreFile {
    version: u32,
    enabled: bool,
    #[serde(deserialize_with = "deserialize_backend_counts")]
    counts: BTreeMap<BackendCategory, OutcomeCounts>,
    #[serde(default)]
    knowledge_records: Vec<QueuedKnowledgeRecord>,
}

/// Locally persisted policy and aggregate counters. A missing settings file
/// means enabled by default; a corrupt file is handled by the UI fail-closed.
#[derive(Clone, Debug)]
pub struct ContributionStore {
    enabled: bool,
    counts: BTreeMap<BackendCategory, OutcomeCounts>,
    knowledge_records: Vec<QueuedKnowledgeRecord>,
}

impl Default for ContributionStore {
    fn default() -> Self {
        Self {
            enabled: true,
            counts: BTreeMap::new(),
            knowledge_records: Vec::new(),
        }
    }
}

impl ContributionStore {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            counts: BTreeMap::new(),
            knowledge_records: Vec::new(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Turning contributions off clears staged diagnostics and knowledge
    /// candidates. The separate Pseudo-AI memory file is never modified.
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled && !enabled {
            self.counts.clear();
            self.knowledge_records.clear();
        }
        self.enabled = enabled;
    }

    pub fn counts_for(&self, backend: BackendCategory) -> OutcomeCounts {
        self.counts.get(&backend).copied().unwrap_or_default()
    }

    pub fn knowledge_records(&self) -> &[QueuedKnowledgeRecord] {
        &self.knowledge_records
    }

    /// Import records from the local verifier-approved memory. Newly queued
    /// items are always unselected and require individual user review.
    pub fn import_verified_records(&mut self, records: &[VerifiedKnowledgeRecord]) -> usize {
        if !self.enabled {
            return 0;
        }
        let mut added = 0;
        for record in records {
            if !valid_knowledge_content(&record.question, &record.answer, record.verifier_score) {
                continue;
            }
            let key = normalized_review_key(&record.question);
            if key.is_empty()
                || self.knowledge_records.iter().any(|existing| {
                    normalized_review_key(&existing.question) == key
                        && existing.answer == record.answer
                })
            {
                continue;
            }
            if self.knowledge_records.len() >= MAX_KNOWLEDGE_RECORDS
                || self
                    .knowledge_bytes()
                    .saturating_add(record.question.len())
                    .saturating_add(record.answer.len())
                    > MAX_KNOWLEDGE_BYTES
            {
                break;
            }
            self.knowledge_records.push(QueuedKnowledgeRecord {
                question: record.question.clone(),
                answer: record.answer.clone(),
                source: record.source,
                verifier_score: record.verifier_score,
                provenance: format!(
                    "Local generation source {}; accepted by {} with score {:.3}.",
                    record.source.as_str(),
                    KNOWLEDGE_VERIFIER_ID,
                    record.verifier_score
                ),
                evidence: String::new(),
                caveats: String::new(),
                selected: false,
            });
            added += 1;
        }
        added
    }

    /// Stage verifier-passed records from a signed community pack for local
    /// review. This never writes Pseudo-AI memory; every imported record starts
    /// unselected, and unverified candidates are skipped.
    pub fn import_knowledge_pack(
        &mut self,
        pack: &KnowledgeContributionPack,
    ) -> Result<KnowledgePackImportSummary, String> {
        if !self.enabled {
            return Err("community contributions are turned off".into());
        }
        pack.validate()?;
        let mut summary = KnowledgePackImportSummary::default();
        for record in &pack.records {
            let score = match (
                record.verification.status.as_str(),
                record.verification.verifier_id.as_deref(),
                record.verification.score,
            ) {
                ("local_verifier_passed", Some(KNOWLEDGE_VERIFIER_ID), Some(score)) => score,
                _ => {
                    summary.skipped_unverified += 1;
                    continue;
                }
            };
            let Some(source) = GenerationSource::from_community_label(&record.source) else {
                summary.skipped_unverified += 1;
                continue;
            };
            if !valid_knowledge_content(&record.question, &record.answer, score) {
                summary.skipped_unverified += 1;
                continue;
            }
            let key = normalized_review_key(&record.question);
            if key.is_empty()
                || self.knowledge_records.iter().any(|existing| {
                    normalized_review_key(&existing.question) == key
                        && existing.answer == record.answer
                })
            {
                summary.skipped_duplicate += 1;
                continue;
            }
            let evidence = record.evidence.join("\n");
            let added_bytes = record
                .question
                .len()
                .saturating_add(record.answer.len())
                .saturating_add(record.provenance.len())
                .saturating_add(evidence.len())
                .saturating_add(record.caveats.len());
            if self.knowledge_records.len() >= MAX_KNOWLEDGE_RECORDS
                || self.knowledge_bytes().saturating_add(added_bytes) > MAX_KNOWLEDGE_BYTES
            {
                summary.skipped_limit += 1;
                continue;
            }
            self.knowledge_records.push(QueuedKnowledgeRecord {
                question: record.question.clone(),
                answer: record.answer.clone(),
                source,
                verifier_score: score,
                provenance: record.provenance.clone(),
                evidence,
                caveats: record.caveats.clone(),
                selected: false,
            });
            summary.added += 1;
        }
        Ok(summary)
    }

    fn knowledge_bytes(&self) -> usize {
        self.knowledge_records
            .iter()
            .map(|record| {
                record.question.len()
                    + record.answer.len()
                    + record.provenance.len()
                    + record.evidence.len()
                    + record.caveats.len()
            })
            .sum()
    }

    pub fn set_knowledge_selected(&mut self, index: usize, selected: bool) -> bool {
        if !self.enabled {
            return false;
        }
        let Some(record) = self.knowledge_records.get_mut(index) else {
            return false;
        };
        record.selected = selected;
        true
    }

    pub fn set_knowledge_metadata(
        &mut self,
        index: usize,
        provenance: String,
        evidence: String,
        caveats: String,
    ) -> bool {
        if provenance.len() > MAX_METADATA_BYTES
            || evidence.len() > MAX_METADATA_BYTES * MAX_EVIDENCE_ITEMS
            || caveats.len() > MAX_METADATA_BYTES
            || evidence.lines().count() > MAX_EVIDENCE_ITEMS
        {
            return false;
        }
        let Some(existing) = self.knowledge_records.get(index) else {
            return false;
        };
        let old_size = existing.provenance.len() + existing.evidence.len() + existing.caveats.len();
        let new_size = provenance.len() + evidence.len() + caveats.len();
        if self
            .knowledge_bytes()
            .saturating_sub(old_size)
            .saturating_add(new_size)
            > MAX_KNOWLEDGE_BYTES
        {
            return false;
        }
        let Some(record) = self.knowledge_records.get_mut(index) else {
            return false;
        };
        record.provenance = provenance;
        record.evidence = evidence;
        record.caveats = caveats;
        true
    }

    pub fn delete_knowledge_record(&mut self, index: usize) -> bool {
        if index >= self.knowledge_records.len() {
            return false;
        }
        self.knowledge_records.remove(index);
        true
    }

    pub fn selected_knowledge_count(&self) -> usize {
        self.knowledge_records
            .iter()
            .filter(|record| record.selected)
            .count()
    }

    pub fn knowledge_pack(&self) -> Result<KnowledgeContributionPack, String> {
        if !self.enabled {
            return Err("community contributions are turned off".into());
        }
        let records = self
            .knowledge_records
            .iter()
            .filter(|record| record.selected)
            .map(|record| KnowledgePackRecord {
                question: record.question.clone(),
                answer: record.answer.clone(),
                source: record.source.as_str().to_string(),
                provenance: record.provenance.clone(),
                evidence: record
                    .evidence
                    .lines()
                    .map(str::trim)
                    .filter(|line| !line.is_empty())
                    .map(str::to_string)
                    .collect(),
                caveats: record.caveats.clone(),
                verification: KnowledgeVerification {
                    status: "local_verifier_passed".into(),
                    verifier_id: Some(KNOWLEDGE_VERIFIER_ID.into()),
                    score: Some(record.verifier_score),
                },
            })
            .collect();
        let pack = KnowledgeContributionPack {
            format: KNOWLEDGE_PACK_FORMAT.into(),
            version: KNOWLEDGE_PACK_VERSION,
            records,
        };
        pack.validate()?;
        Ok(pack)
    }

    pub fn export_selected_knowledge_pack(&self, path: &Path) -> Result<(), String> {
        let json = self.knowledge_pack()?.to_json()?;
        atomic_write(path, json.as_bytes())
    }

    pub fn record_outcome(&mut self, backend_label: &str, outcome: GenerationOutcome) -> bool {
        if !self.enabled {
            return false;
        }
        let Some(backend) = BackendCategory::from_app_label(backend_label) else {
            return false;
        };
        self.counts.entry(backend).or_default().increment(outcome);
        true
    }

    pub fn pack(&self) -> Result<ContributionPack, String> {
        if !self.enabled {
            return Err("community contributions are turned off".into());
        }
        let counts: BTreeMap<_, _> = self
            .counts
            .iter()
            .filter(|(_, counts)| !counts.is_empty())
            .map(|(backend, counts)| (*backend, *counts))
            .collect();
        let pack = ContributionPack {
            format: PACK_FORMAT.into(),
            version: PACK_VERSION,
            counts,
        };
        pack.validate()?;
        Ok(pack)
    }

    pub fn export_pack(&self, path: &Path) -> Result<(), String> {
        let json = self.pack()?.to_json()?;
        atomic_write(path, json.as_bytes())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let metadata = match fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default())
            }
            Err(error) => return Err(format!("could not inspect contribution settings: {error}")),
        };
        if metadata.len() > MAX_STORE_BYTES {
            return Err("contribution settings file exceeds the size cap".into());
        }
        let bytes = fs::read(path)
            .map_err(|error| format!("could not read contribution settings: {error}"))?;
        let stored: StoreFile = serde_json::from_slice(&bytes)
            .map_err(|error| format!("invalid contribution settings: {error}"))?;
        if stored.version != 1 && stored.version != STORE_VERSION {
            return Err(format!(
                "unsupported contribution settings version {}",
                stored.version
            ));
        }
        if stored
            .counts
            .values()
            .any(|counts| !counts.is_within_bounds())
        {
            return Err("contribution settings contain out-of-range counters".into());
        }
        if stored.knowledge_records.len() > MAX_KNOWLEDGE_RECORDS
            || stored
                .knowledge_records
                .iter()
                .any(|record| !valid_queued_record(record))
            || stored
                .knowledge_records
                .iter()
                .map(|record| {
                    record.question.len()
                        + record.answer.len()
                        + record.provenance.len()
                        + record.evidence.len()
                        + record.caveats.len()
                })
                .sum::<usize>()
                > MAX_KNOWLEDGE_BYTES
        {
            return Err(
                "contribution settings contain invalid or oversized knowledge records".into(),
            );
        }
        Ok(Self {
            enabled: stored.enabled,
            counts: if stored.enabled {
                stored.counts
            } else {
                BTreeMap::new()
            },
            knowledge_records: if stored.enabled {
                stored.knowledge_records
            } else {
                Vec::new()
            },
        })
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let stored = StoreFile {
            version: STORE_VERSION,
            enabled: self.enabled,
            counts: if self.enabled {
                self.counts.clone()
            } else {
                BTreeMap::new()
            },
            knowledge_records: if self.enabled {
                self.knowledge_records.clone()
            } else {
                Vec::new()
            },
        };
        let bytes = serde_json::to_vec(&stored)
            .map_err(|error| format!("could not encode contribution settings: {error}"))?;
        if bytes.len() as u64 > MAX_STORE_BYTES {
            return Err("serialized contribution settings exceed the size cap".into());
        }
        atomic_write(path, &bytes)
    }

    /// Load the app-private settings file; absent means default-on. Corrupt
    /// existing preferences fail closed to disabled until the user opts in.
    pub fn load_default() -> (Self, String) {
        let Some(path) = default_settings_path() else {
            return (
                Self::default(),
                "Privacy-safe aggregate collection is on for this session; settings could not be persisted on this platform.".into(),
            );
        };
        match Self::load(&path) {
            Ok(store) => {
                let status = if store.enabled {
                    "Privacy-safe aggregate collection is on by default; counters stay on this device until you export a pack.".into()
                } else {
                    "Community contributions are off; no aggregate counters are being collected."
                        .into()
                };
                (store, status)
            }
            Err(error) => (
                Self::disabled(),
                format!("Contribution settings could not be read; collection is paused. {error}"),
            ),
        }
    }

    pub fn save_default(&self) -> Result<(), String> {
        let path = default_settings_path()
            .ok_or("no app-private settings directory is available on this platform")?;
        self.save(&path)
    }

    pub fn export_default(&self) -> Result<PathBuf, String> {
        let path = default_export_path()
            .ok_or("no app-private export directory is available on this platform")?;
        self.export_pack(&path)?;
        Ok(path)
    }

    pub fn export_selected_knowledge_default(&self) -> Result<PathBuf, String> {
        let path = default_knowledge_export_path()
            .ok_or("no app-private export directory is available on this platform")?;
        self.export_selected_knowledge_pack(&path)?;
        Ok(path)
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    crate::atomic_file::write_atomic(path, bytes)
        .map_err(|error| format!("could not replace contribution file: {error}"))
}

fn app_config_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    if let Some(root) = std::env::var_os("APPDATA") {
        return Some(PathBuf::from(root).join("SynthexisKeimKernStudio"));
    }

    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME") {
        return Some(
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("SynthexisKeimKernStudio"),
        );
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    if let Some(root) = std::env::var_os("XDG_CONFIG_HOME") {
        let root = PathBuf::from(root);
        if root.is_absolute() {
            return Some(root.join("synthexis-keimkern-studio"));
        }
    }

    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("synthexis-keimkern-studio")
    })
}

pub fn default_settings_path() -> Option<PathBuf> {
    app_config_dir().map(|dir| dir.join("community-contributions.json"))
}

pub fn default_export_path() -> Option<PathBuf> {
    app_config_dir().map(|dir| {
        dir.join("contributions")
            .join("pseudo-ai-community-v1.json")
    })
}

pub fn default_knowledge_export_path() -> Option<PathBuf> {
    app_config_dir().map(|dir| {
        dir.join("contributions")
            .join("pseudo-ai-knowledge-v1.json")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(tag: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "synthexis-community-{tag}-{}-{unique}.json",
            std::process::id()
        ))
    }

    #[test]
    fn contributions_are_on_by_default_but_can_be_disabled() {
        let mut store = ContributionStore::default();
        assert!(store.is_enabled());
        assert!(store.record_outcome("Pseudo-AI", GenerationOutcome::Nonempty));
        store.set_enabled(false);
        assert!(!store.is_enabled());
        assert_eq!(store.counts_for(BackendCategory::PseudoAi).total(), 0);
        assert!(!store.record_outcome("Pseudo-AI", GenerationOutcome::Nonempty));
        assert!(store.pack().is_err());
    }

    #[test]
    fn exported_pack_contains_only_fixed_category_aggregate_counts() {
        let mut store = ContributionStore::default();
        store.record_outcome("Pseudo-AI", GenerationOutcome::Nonempty);
        store.record_outcome("Pseudo-AI", GenerationOutcome::Error);
        store.record_outcome("GGUF", GenerationOutcome::Empty);
        let json = store.pack().unwrap().to_json().unwrap();
        assert!(json.contains("pseudo_ai"));
        assert!(json.contains("gguf"));
        assert!(!json.contains("prompt"));
        assert!(!json.contains("answer"));
        assert!(!json.contains("model_path"));
        assert_eq!(ContributionPack::parse(&json).unwrap().counts.len(), 2);
    }

    #[test]
    fn arbitrary_labels_and_free_text_are_never_recorded() {
        let mut store = ContributionStore::default();
        assert!(!store.record_outcome("Stanley's prompt", GenerationOutcome::Nonempty));
        assert!(store.pack().is_err());
    }

    #[test]
    fn settings_round_trip_and_opt_out_clears_staged_counts() {
        let path = temp_path("settings");
        let mut store = ContributionStore::default();
        store.record_outcome("Pseudo-AI", GenerationOutcome::Nonempty);
        store.save(&path).unwrap();
        let mut loaded = ContributionStore::load(&path).unwrap();
        assert!(loaded.is_enabled());
        assert_eq!(loaded.counts_for(BackendCategory::PseudoAi).nonempty, 1);
        loaded.set_enabled(false);
        loaded.save(&path).unwrap();
        let reloaded = ContributionStore::load(&path).unwrap();
        assert!(!reloaded.is_enabled());
        assert_eq!(reloaded.counts_for(BackendCategory::PseudoAi).total(), 0);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn legacy_seeded_counts_are_ignored_when_loading_settings() {
        let path = temp_path("legacy-seeded-settings");
        let legacy = r#"{"version":2,"enabled":true,"counts":{"pseudo_ai":{"nonempty":2,"empty":0,"error":0},"seeded_ai":{"nonempty":9,"empty":1,"error":0},"gguf":{"nonempty":1,"empty":0,"error":0}},"knowledge_records":[]}"#;
        fs::write(&path, legacy).unwrap();
        let loaded = ContributionStore::load(&path).unwrap();
        assert_eq!(loaded.counts_for(BackendCategory::PseudoAi).nonempty, 2);
        assert_eq!(loaded.counts_for(BackendCategory::Gguf).nonempty, 1);
        let exported = loaded.pack().unwrap().to_json().unwrap();
        assert!(!exported.contains("seeded_ai"));
        let _ = fs::remove_file(path);
    }

    fn sample_verified_record(question: &str, answer: &str) -> VerifiedKnowledgeRecord {
        VerifiedKnowledgeRecord {
            question: question.into(),
            answer: answer.into(),
            source: GenerationSource::Gguf,
            verifier_score: 0.95,
        }
    }

    #[test]
    fn knowledge_records_require_individual_selection_and_export_exact_provenance() {
        let mut store = ContributionStore::default();
        let imported = vec![
            sample_verified_record("What is 6 times 7?", "42"),
            sample_verified_record("What is 7 times 8?", "56"),
        ];
        assert_eq!(store.import_verified_records(&imported), 2);
        assert_eq!(store.selected_knowledge_count(), 0);
        assert!(store.knowledge_pack().is_err());

        assert!(store.set_knowledge_metadata(
            0,
            "Reviewed after local generation; no personal data included.".into(),
            "manual verification\ndocs/reference-notes.md".into(),
            "Example is narrowly scoped; independently check before reuse.".into(),
        ));
        assert!(store.set_knowledge_selected(0, true));
        let json = store.knowledge_pack().unwrap().to_json().unwrap();
        let pack = KnowledgeContributionPack::parse(&json).unwrap();
        assert_eq!(pack.records.len(), 1);
        assert_eq!(pack.records[0].question, "What is 6 times 7?");
        assert_eq!(pack.records[0].answer, "42");
        assert_eq!(pack.records[0].source, "gguf");
        assert_eq!(
            pack.records[0].provenance,
            "Reviewed after local generation; no personal data included."
        );
        assert_eq!(pack.records[0].evidence.len(), 2);
        assert_eq!(pack.records[0].verification.status, "local_verifier_passed");
        assert_eq!(
            pack.records[0].verification.verifier_id.as_deref(),
            Some(KNOWLEDGE_VERIFIER_ID)
        );
        assert_eq!(pack.records[0].verification.score, Some(0.95));
        assert!(!json.contains("What is 7 times 8?"));
    }

    #[test]
    fn community_pack_import_stages_only_verified_records_for_review() {
        let pack = KnowledgeContributionPack {
            format: KNOWLEDGE_PACK_FORMAT.into(),
            version: KNOWLEDGE_PACK_VERSION,
            records: vec![
                KnowledgePackRecord {
                    question: "How is this verified?".into(),
                    answer: "By an exact fixture.".into(),
                    source: "human_authored".into(),
                    provenance: "Reviewed in the release pack.".into(),
                    evidence: vec!["tests::verified_fixture".into()],
                    caveats: "Applies only to this fixture.".into(),
                    verification: KnowledgeVerification {
                        status: "local_verifier_passed".into(),
                        verifier_id: Some(KNOWLEDGE_VERIFIER_ID.into()),
                        score: Some(0.97),
                    },
                },
                KnowledgePackRecord {
                    question: "What remains unknown?".into(),
                    answer: "Not yet verified.".into(),
                    source: "frontier_agent".into(),
                    provenance: "Candidate from a community run.".into(),
                    evidence: vec!["candidate note".into()],
                    caveats: "Requires independent verification.".into(),
                    verification: KnowledgeVerification {
                        status: "candidate_unverified".into(),
                        verifier_id: None,
                        score: None,
                    },
                },
            ],
        };
        let mut store = ContributionStore::default();
        let summary = store.import_knowledge_pack(&pack).unwrap();
        assert_eq!(summary.added, 1);
        assert_eq!(summary.skipped_unverified, 1);
        assert_eq!(summary.skipped_duplicate, 0);
        assert_eq!(summary.skipped_limit, 0);
        let imported = &store.knowledge_records()[0];
        assert_eq!(imported.source.as_str(), "human_authored");
        assert_eq!(imported.provenance, "Reviewed in the release pack.");
        assert_eq!(imported.evidence, "tests::verified_fixture");
        assert_eq!(imported.caveats, "Applies only to this fixture.");
        assert!(!imported.selected);
        assert!(store.knowledge_pack().is_err());

        let duplicate = store.import_knowledge_pack(&pack).unwrap();
        assert_eq!(duplicate.added, 0);
        assert_eq!(duplicate.skipped_duplicate, 1);
        assert_eq!(duplicate.skipped_unverified, 1);
        assert_eq!(store.knowledge_records().len(), 1);
    }

    #[test]
    fn queue_deletion_and_opt_out_clear_staged_records_only() {
        let mut store = ContributionStore::default();
        store
            .import_verified_records(&[sample_verified_record("Private query?", "Private answer")]);
        assert!(store.delete_knowledge_record(0));
        assert!(store.knowledge_records().is_empty());
        store.import_verified_records(&[sample_verified_record("Public fact?", "Answer")]);
        store.set_knowledge_selected(0, true);
        store.set_enabled(false);
        assert!(store.knowledge_records().is_empty());
        assert_eq!(store.selected_knowledge_count(), 0);
        assert!(store.knowledge_pack().is_err());
    }

    #[test]
    fn reviewed_queue_round_trips_but_new_records_are_unselected() {
        let path = temp_path("knowledge-settings");
        let mut store = ContributionStore::default();
        store.import_verified_records(&[sample_verified_record("Exact question?", "Exact answer")]);
        store.set_knowledge_metadata(
            0,
            "source reviewed".into(),
            "test::exact_answer".into(),
            "limited example".into(),
        );
        store.set_knowledge_selected(0, true);
        store.save(&path).unwrap();
        let loaded = ContributionStore::load(&path).unwrap();
        assert_eq!(loaded.knowledge_records().len(), 1);
        assert!(loaded.knowledge_records()[0].selected);
        assert_eq!(loaded.knowledge_records()[0].question, "Exact question?");
        assert_eq!(loaded.knowledge_records()[0].evidence, "test::exact_answer");

        let mut fresh = ContributionStore::default();
        fresh.import_verified_records(&[sample_verified_record("Another question?", "Answer")]);
        assert!(!fresh.knowledge_records()[0].selected);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn malformed_or_unknown_fields_are_rejected() {
        let bad = r#"{"format":"synthexis-pseudo-ai-community-v1","version":1,"counts":{"pseudo_ai":{"nonempty":1,"empty":0,"error":0},"chat":"private text"}}"#;
        assert!(ContributionPack::parse(bad).is_err());
    }

    #[test]
    fn export_requires_enabled_collection_and_writes_local_pack() {
        let path = temp_path("pack");
        let mut store = ContributionStore::default();
        store.record_outcome("GGUF", GenerationOutcome::Nonempty);
        store.export_pack(&path).unwrap();
        assert_eq!(
            ContributionPack::parse(&fs::read_to_string(&path).unwrap())
                .unwrap()
                .counts[&BackendCategory::Gguf]
                .nonempty,
            1
        );
        store.set_enabled(false);
        assert!(store.export_pack(&path).is_err());
        let _ = fs::remove_file(path);
    }
}
