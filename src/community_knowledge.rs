//! Locally installed Pseudo-AI community knowledge from signed release packs
//! and maintainer-approved merged repository packs.
//!
//! This store is separate from private generation memory and the user's
//! contribution review/export queue. Records are retrieved only by an exact
//! normalized question; candidate-unverified records stay stored but inactive.
use crate::community_contributions::{KnowledgeContributionPack, KnowledgePackRecord};
use crate::update_channel::{is_sha256_hex, sha256_hex};
use crate::update_security::{self, UpdateAsset, UpdateAssetKind, VerifiedCatalog};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const STORE_FORMAT: &str = "synthexis-pseudo-ai-community-store";
const STORE_VERSION: u32 = 1;
const MAX_STORE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_INSTALLED_PACKS: usize = 128;
const MAX_INSTALLED_RECORDS: usize = 8192;
const MAX_SOURCE_URL_BYTES: usize = 4096;
const MAX_LICENSE_BYTES: usize = 512;
const MAX_NOTES_BYTES: usize = 8192;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InstalledCommunityPack {
    pub id: String,
    pub version: String,
    pub sha256: String,
    pub license: String,
    pub notes: String,
    pub source_url: String,
    /// Trust source identifier. The serialized field name remains for compatibility.
    #[serde(rename = "signing_key_id")]
    pub trust_source: String,
    pub channel: String,
    pub installed_at_unix: u64,
    pub records: Vec<KnowledgePackRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoreFile {
    format: String,
    version: u32,
    packs: BTreeMap<String, InstalledCommunityPack>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileStamp {
    size: u64,
    modified: Option<SystemTime>,
}

#[derive(Clone, Debug, Default)]
pub struct CommunityKnowledgeStore {
    packs: BTreeMap<String, InstalledCommunityPack>,
    source_stamp: Option<FileStamp>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallAction {
    Installed,
    Updated,
    AlreadyInstalled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallSummary {
    pub action: InstallAction,
    pub active_records: usize,
    pub held_unverified_records: usize,
    pub duplicate_questions: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommunityKnowledgeAnswer {
    pub text: String,
    pub confidence: f32,
    pub pack_id: String,
    pub pack_version: String,
    pub license: String,
    pub provenance: String,
    pub evidence: Vec<String>,
    pub caveats: String,
}

impl CommunityKnowledgeStore {
    pub fn load_default() -> Result<Self, String> {
        Self::load(&default_store_path()?)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let metadata = match fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default())
            }
            Err(error) => {
                return Err(format!(
                    "could not inspect community-knowledge store: {error}"
                ))
            }
        };
        if metadata.len() > MAX_STORE_BYTES {
            return Err("community-knowledge store exceeds the 16 MiB limit".into());
        }
        let bytes = fs::read(path)
            .map_err(|error| format!("could not read community-knowledge store: {error}"))?;
        let stored: StoreFile = serde_json::from_slice(&bytes)
            .map_err(|error| format!("invalid community-knowledge store JSON: {error}"))?;
        if stored.format != STORE_FORMAT || stored.version != STORE_VERSION {
            return Err("unsupported community-knowledge store format/version".into());
        }
        validate_packs(&stored.packs)?;
        let stamp = file_stamp(path)?;
        Ok(Self {
            packs: stored.packs,
            source_stamp: stamp,
        })
    }

    /// Reload the separate on-disk store only when it changed. This lets a
    /// running API server see a pack installed by the GUI without reparsing
    /// the bounded JSON store on every request.
    pub fn refresh_default_if_changed(&mut self) -> Result<(), String> {
        let path = default_store_path()?;
        let current = file_stamp(&path)?;
        if current == self.source_stamp {
            return Ok(());
        }
        match Self::load(&path) {
            Ok(fresh) => {
                *self = fresh;
                Ok(())
            }
            Err(error) => {
                // Never keep serving stale community content after a changed
                // store fails validation.
                self.packs.clear();
                self.source_stamp = current;
                Err(error)
            }
        }
    }

    /// Validate the signed catalog asset, content hash, pack schema and store
    /// invariants before adding anything. Callers must pass a catalog returned
    /// by `verify_signed_catalog`; the pack is never merged into private memory.
    pub fn install_catalog_pack(
        &mut self,
        catalog: &VerifiedCatalog,
        asset: &UpdateAsset,
        bytes: &[u8],
        now_unix: u64,
    ) -> Result<InstallSummary, String> {
        update_security::validate_catalog(&catalog.catalog, now_unix)?;
        if !catalog
            .catalog
            .assets
            .iter()
            .any(|candidate| candidate == asset)
        {
            return Err("asset is not present in the verified catalog".into());
        }
        if asset.kind != UpdateAssetKind::PseudoAiKnowledgePack {
            return Err("only Pseudo-AI knowledge packs can be installed in this store".into());
        }
        if bytes.len() as u64 != asset.size_bytes {
            return Err("staged knowledge-pack size differs from its signed catalog entry".into());
        }
        if sha256_hex(bytes) != asset.sha256 {
            return Err(
                "staged knowledge-pack SHA-256 differs from its signed catalog entry".into(),
            );
        }
        let json =
            std::str::from_utf8(bytes).map_err(|_| "staged knowledge pack is not valid UTF-8")?;
        let pack = KnowledgeContributionPack::parse(json)?;
        self.install_validated_pack(catalog, asset, pack, now_unix)
    }

    fn install_validated_pack(
        &mut self,
        catalog: &VerifiedCatalog,
        asset: &UpdateAsset,
        pack: KnowledgeContributionPack,
        now_unix: u64,
    ) -> Result<InstallSummary, String> {
        pack.validate()?;
        let installed = InstalledCommunityPack {
            id: asset.id.clone(),
            version: asset.version.clone(),
            sha256: asset.sha256.clone(),
            license: asset.license.clone(),
            notes: asset.notes.clone(),
            source_url: asset.url.clone(),
            trust_source: catalog.key_id.clone(),
            channel: catalog.catalog.channel.clone(),
            installed_at_unix: now_unix,
            records: pack.records,
        };
        self.store_validated_pack(installed)
    }

    /// Install a knowledge pack whose approval source is a merge to the
    /// repository's main branch. The source content is still schema-checked,
    /// size-bounded and independently hash-recorded; this does not use the
    /// signed desktop update catalog. The declared verifier id and score are
    /// validated as an attestation; the original answer verifier is not rerun.
    pub(crate) fn install_merged_main_pack(
        &mut self,
        id: &str,
        version: &str,
        source_url: &str,
        bytes: &[u8],
        now_unix: u64,
    ) -> Result<InstallSummary, String> {
        if bytes.is_empty() || bytes.len() as u64 > update_security::MAX_KNOWLEDGE_PACK_BYTES {
            return Err("merged Pseudo-AI knowledge packs must be 1 byte–2 MiB".into());
        }
        let source = reqwest::Url::parse(source_url)
            .map_err(|error| format!("merged community source URL is invalid: {error}"))?;
        let pinned_path = source
            .path()
            .strip_prefix("/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio/blob/")
            .and_then(|path| path.split_once('/'));
        if source.scheme() != "https"
            || source.host_str() != Some("github.com")
            || !source.username().is_empty()
            || source.password().is_some()
            || !pinned_path.is_some_and(|(commit, path)| {
                commit.len() == 40
                    && commit
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                    && path
                        .strip_prefix("community-contributions/packs/")
                        .is_some_and(|filename| {
                            filename.ends_with(".json")
                                && !filename.is_empty()
                                && !filename.contains('/')
                                && filename.bytes().all(|byte| {
                                    byte.is_ascii_alphanumeric()
                                        || matches!(byte, b'.' | b'_' | b'-')
                                })
                        })
            })
        {
            return Err("merged community source must be a pinned repository GitHub URL".into());
        }
        let json =
            std::str::from_utf8(bytes).map_err(|_| "merged community pack is not valid UTF-8")?;
        let pack = KnowledgeContributionPack::parse(json)?;
        if pack
            .records
            .iter()
            .any(|record| !has_valid_verifier_attestation(record))
        {
            return Err(
                "merged public packs must contain only records with valid local-verifier-pass attestations".into(),
            );
        }
        let installed = InstalledCommunityPack {
            id: id.to_string(),
            version: version.to_string(),
            sha256: sha256_hex(bytes),
            license: "MIT".into(),
            notes: "Accepted by merge to main; public Pseudo-AI retrieval data only.".into(),
            source_url: source_url.to_string(),
            trust_source: "github-main-merge".into(),
            channel: "stable".into(),
            installed_at_unix: now_unix,
            records: pack.records,
        };
        self.store_validated_pack(installed)
    }

    fn store_validated_pack(
        &mut self,
        installed: InstalledCommunityPack,
    ) -> Result<InstallSummary, String> {
        validate_pack_metadata(&installed)?;

        let old = self.packs.get(&installed.id);
        if old.is_some_and(|existing| {
            let source_matches = existing.source_url == installed.source_url
                || (installed.trust_source == "github-main-merge"
                    && existing.trust_source == installed.trust_source
                    && existing.sha256 == installed.sha256);
            existing.version == installed.version
                && existing.sha256 == installed.sha256
                && existing.license == installed.license
                && source_matches
                && existing.trust_source == installed.trust_source
                && existing.channel == installed.channel
                && existing.notes == installed.notes
        }) {
            return Ok(summary_for(&installed, InstallAction::AlreadyInstalled));
        }
        let action = if old.is_some() {
            InstallAction::Updated
        } else {
            InstallAction::Installed
        };
        let mut proposed = self.packs.clone();
        proposed.insert(installed.id.clone(), installed.clone());
        validate_packs(&proposed)?;
        self.packs = proposed;
        Ok(summary_for(&installed, action))
    }

    pub fn save_default(&mut self) -> Result<(), String> {
        self.save(&default_store_path()?)
    }

    pub fn save(&mut self, path: &Path) -> Result<(), String> {
        validate_packs(&self.packs)?;
        let stored = StoreFile {
            format: STORE_FORMAT.into(),
            version: STORE_VERSION,
            packs: self.packs.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&stored)
            .map_err(|error| format!("could not encode community-knowledge store: {error}"))?;
        if bytes.len() as u64 > MAX_STORE_BYTES {
            return Err("serialized community-knowledge store exceeds the 16 MiB limit".into());
        }
        atomic_write(path, &bytes)?;
        self.source_stamp = file_stamp(path)?;
        Ok(())
    }

    pub fn remove_pack(&mut self, id: &str) -> bool {
        self.packs.remove(id).is_some()
    }

    /// Retract merged-main packs that were removed from the accepted source tree.
    pub(crate) fn remove_merged_main_packs_not_in(
        &mut self,
        current_ids: &BTreeSet<String>,
    ) -> usize {
        let removed = self
            .packs
            .iter()
            .filter(|(id, pack)| {
                pack.trust_source == "github-main-merge" && !current_ids.contains(*id)
            })
            .map(|(id, _)| id.clone())
            .collect::<Vec<_>>();
        for id in &removed {
            self.packs.remove(id);
        }
        removed.len()
    }

    pub fn installed_pack(&self, id: &str) -> Option<&InstalledCommunityPack> {
        self.packs.get(id)
    }

    pub fn installed_packs(&self) -> impl Iterator<Item = &InstalledCommunityPack> {
        self.packs.values()
    }

    pub fn installed_pack_count(&self) -> usize {
        self.packs.len()
    }

    pub fn active_record_count(&self) -> usize {
        self.packs
            .values()
            .flat_map(|pack| &pack.records)
            .filter(|record| has_valid_verifier_attestation(record))
            .count()
    }

    pub fn held_unverified_record_count(&self) -> usize {
        self.packs
            .values()
            .flat_map(|pack| &pack.records)
            .filter(|record| !has_valid_verifier_attestation(record))
            .count()
    }

    /// Exact normalized-question retrieval only. Similar prompts do not
    /// inherit community answers. Unverified records stay installed but inert.
    pub fn answer(&self, query: &str) -> Option<CommunityKnowledgeAnswer> {
        let key = normalize_question(query);
        if key.is_empty() {
            return None;
        }
        for pack in self.packs.values() {
            for record in &pack.records {
                if has_valid_verifier_attestation(record)
                    && normalize_question(&record.question) == key
                {
                    let score = record.verification.score?;
                    return Some(CommunityKnowledgeAnswer {
                        text: record.answer.clone(),
                        confidence: score,
                        pack_id: pack.id.clone(),
                        pack_version: pack.version.clone(),
                        license: pack.license.clone(),
                        provenance: record.provenance.clone(),
                        evidence: record.evidence.clone(),
                        caveats: record.caveats.clone(),
                    });
                }
            }
        }
        None
    }
}

pub fn default_store_path() -> Result<PathBuf, String> {
    #[cfg(target_os = "windows")]
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("APPDATA"))
        .map(PathBuf::from);
    #[cfg(target_os = "macos")]
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|home| home.join("Library").join("Application Support"));
    #[cfg(all(unix, not(target_os = "macos")))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share")));
    base.map(|base| {
        base.join("synthexis-keimkern-studio")
            .join("community-knowledge.json")
    })
    .ok_or_else(|| "could not determine this user's community-knowledge storage path".into())
}

fn file_stamp(path: &Path) -> Result<Option<FileStamp>, String> {
    match fs::metadata(path) {
        Ok(metadata) => Ok(Some(FileStamp {
            size: metadata.len(),
            modified: metadata.modified().ok(),
        })),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!(
            "could not inspect community-knowledge store: {error}"
        )),
    }
}

fn validate_packs(packs: &BTreeMap<String, InstalledCommunityPack>) -> Result<(), String> {
    if packs.len() > MAX_INSTALLED_PACKS {
        return Err("community-knowledge store has too many installed packs".into());
    }
    let mut total_records = 0usize;
    let mut answers_by_question = BTreeMap::<String, String>::new();
    for (id, pack) in packs {
        if id != &pack.id {
            return Err("community-knowledge pack key does not match its id".into());
        }
        validate_pack_metadata(pack)?;
        total_records = total_records.saturating_add(pack.records.len());
        if total_records > MAX_INSTALLED_RECORDS {
            return Err("community-knowledge store has too many records".into());
        }
        for record in &pack.records {
            let question = normalize_question(&record.question);
            if question.is_empty() {
                return Err(format!(
                    "community pack {:?} has a question that normalizes to empty",
                    pack.id
                ));
            }
            if let Some(existing) = answers_by_question.get(&question) {
                if existing != &record.answer {
                    return Err(format!(
                        "community pack {:?} conflicts with an installed answer for the same normalized question; remove the conflicting pack before installing",
                        pack.id
                    ));
                }
            } else {
                answers_by_question.insert(question, record.answer.clone());
            }
        }
    }
    let encoded = serde_json::to_vec(packs)
        .map_err(|error| format!("could not size community-knowledge store: {error}"))?;
    if encoded.len() as u64 > MAX_STORE_BYTES {
        return Err("community-knowledge records exceed the 16 MiB storage limit".into());
    }
    Ok(())
}

fn validate_pack_metadata(pack: &InstalledCommunityPack) -> Result<(), String> {
    if !safe_id(&pack.id) {
        return Err("community pack id is invalid".into());
    }
    if pack.version.trim().is_empty() || pack.version.len() > 128 {
        return Err("community pack version is invalid".into());
    }
    if !is_sha256_hex(&pack.sha256) {
        return Err("community pack SHA-256 is invalid".into());
    }
    if pack.license.trim().is_empty() || pack.license.len() > MAX_LICENSE_BYTES {
        return Err("community pack license is invalid".into());
    }
    if pack.notes.len() > MAX_NOTES_BYTES || pack.source_url.len() > MAX_SOURCE_URL_BYTES {
        return Err("community pack metadata exceeds its size limits".into());
    }
    let source = reqwest::Url::parse(&pack.source_url)
        .map_err(|error| format!("stored community source URL is invalid: {error}"))?;
    if source.scheme() != "https"
        || source.host_str().is_none()
        || !source.username().is_empty()
        || source.password().is_some()
    {
        return Err(
            "stored community source URL must be HTTPS without embedded credentials".into(),
        );
    }
    if pack.trust_source.trim().is_empty()
        || pack.trust_source.len() > 128
        || !matches!(pack.channel.as_str(), "stable" | "preview")
    {
        return Err("community pack trust provenance is invalid".into());
    }
    let schema = KnowledgeContributionPack {
        format: crate::community_contributions::KNOWLEDGE_PACK_FORMAT.into(),
        version: 1,
        records: pack.records.clone(),
    };
    schema.validate()
}

/// Validate the pack's declared local-verifier attestation fields. This does
/// not execute the original verifier against the question and answer.
fn has_valid_verifier_attestation(record: &KnowledgePackRecord) -> bool {
    record.verification.status == "local_verifier_passed"
        && record.verification.verifier_id.as_deref()
            == Some(crate::community_contributions::KNOWLEDGE_VERIFIER_ID)
        && record.verification.score.is_some_and(|score| {
            score.is_finite() && score >= crate::session_state::LEARN_VERIFIER_BAR && score <= 1.0
        })
}

fn summary_for(pack: &InstalledCommunityPack, action: InstallAction) -> InstallSummary {
    let active_records = pack
        .records
        .iter()
        .filter(|record| has_valid_verifier_attestation(record))
        .count();
    let held_unverified_records = pack.records.len().saturating_sub(active_records);
    let mut questions = BTreeSet::new();
    let duplicate_questions = pack
        .records
        .iter()
        .filter(|record| !questions.insert(normalize_question(&record.question)))
        .count();
    InstallSummary {
        action,
        active_records,
        held_unverified_records,
        duplicate_questions,
    }
}

pub fn normalize_question(question: &str) -> String {
    question
        .trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['?', '.', '!'])
        .trim_end()
        .to_string()
}

fn safe_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path.parent().ok_or("community store path has no parent")?;
    fs::create_dir_all(parent)
        .map_err(|error| format!("could not create community-knowledge directory: {error}"))?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| format!("system clock is before the Unix epoch: {error}"))?
        .as_nanos();
    let temp = path.with_extension(format!("json.tmp-{}-{nonce}", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|error| format!("could not create temporary community store: {error}"))?;
    if let Err(error) = file.write_all(bytes).and_then(|_| file.sync_all()) {
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "could not write community-knowledge store: {error}"
        ));
    }
    drop(file);

    #[cfg(windows)]
    if path.exists() {
        let backup = path.with_extension(format!("json.bak-{}-{nonce}", std::process::id()));
        fs::rename(path, &backup)
            .map_err(|error| format!("could not preserve existing community store: {error}"))?;
        if let Err(error) = fs::rename(&temp, path) {
            let _ = fs::rename(&backup, path);
            let _ = fs::remove_file(&temp);
            return Err(format!(
                "could not replace community-knowledge store: {error}"
            ));
        }
        let _ = fs::remove_file(backup);
        return Ok(());
    }

    fs::rename(&temp, path).map_err(|error| {
        let _ = fs::remove_file(&temp);
        format!("could not replace community-knowledge store: {error}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::update_security::{AssetCompatibility, UpdateCatalog};

    fn test_catalog(asset: UpdateAsset, now: u64) -> VerifiedCatalog {
        VerifiedCatalog {
            key_id: "keimkern-ed25519-fixture".into(),
            catalog: UpdateCatalog {
                format: update_security::CATALOG_FORMAT.into(),
                version: 1,
                channel: "stable".into(),
                issued_at_unix: now,
                expires_at_unix: now + 3600,
                assets: vec![asset],
            },
        }
    }

    fn make_pack(question: &str, answer: &str, status: &str) -> KnowledgeContributionPack {
        let (verifier_id, score) = if status == "local_verifier_passed" {
            (
                Some(crate::community_contributions::KNOWLEDGE_VERIFIER_ID.into()),
                Some(0.95),
            )
        } else {
            (None, None)
        };
        KnowledgeContributionPack {
            format: crate::community_contributions::KNOWLEDGE_PACK_FORMAT.into(),
            version: 1,
            records: vec![KnowledgePackRecord {
                question: question.into(),
                answer: answer.into(),
                source: "human_authored".into(),
                provenance: "Reviewed public fixture; release pack fixture.".into(),
                evidence: vec!["fixture-test::community_answer".into()],
                caveats: "Fixture only; exact-query retrieval.".into(),
                verification: crate::community_contributions::KnowledgeVerification {
                    status: status.into(),
                    verifier_id,
                    score,
                },
            }],
        }
    }

    fn make_asset(id: &str, version: &str, bytes: &[u8]) -> UpdateAsset {
        UpdateAsset {
            id: id.into(),
            kind: UpdateAssetKind::PseudoAiKnowledgePack,
            version: version.into(),
            url: format!("https://github.com/owner/repo/releases/download/v1/{id}.json"),
            sha256: sha256_hex(bytes),
            size_bytes: bytes.len() as u64,
            license: "CC-BY-4.0".into(),
            notes: "Reviewed community knowledge.".into(),
            compatibility: update_security::AssetCompatibility {
                min_app_version: env!("CARGO_PKG_VERSION").into(),
                checkpoint_magic: None,
                knowledge_pack_format: Some(update_security::KNOWLEDGE_PACK_FORMAT.into()),
            },
        }
    }

    fn package_bytes(pack: &KnowledgeContributionPack) -> Vec<u8> {
        pack.to_json().unwrap().into_bytes()
    }

    #[test]
    fn question_normalization_removes_spaces_before_trailing_punctuation() {
        assert_eq!(normalize_question("  Hello   ?  "), "hello");
        assert_eq!(normalize_question("hello"), "hello");
    }

    #[test]
    fn install_uses_verified_catalog_hash_and_exact_verified_retrieval() {
        let now = 1_800_000_000;
        let bytes = package_bytes(&make_pack(
            "  What is 6 times 7?  ",
            "42",
            "local_verifier_passed",
        ));
        let asset = make_asset("public-math", "1.0.0", &bytes);
        let catalog = test_catalog(asset.clone(), now);
        let mut store = CommunityKnowledgeStore::default();
        let summary = store
            .install_catalog_pack(&catalog, &asset, &bytes, now)
            .unwrap();
        assert_eq!(summary.action, InstallAction::Installed);
        assert_eq!(summary.active_records, 1);
        assert_eq!(store.answer("what is 6 times 7").unwrap().text, "42");
        assert!(store.answer("what is 6 times 8").is_none());
        let installed = store.installed_pack("public-math").unwrap();
        assert_eq!(installed.trust_source, catalog.key_id);
        assert_eq!(
            installed.records[0].provenance,
            "Reviewed public fixture; release pack fixture."
        );
        assert_eq!(
            installed.records[0].evidence[0],
            "fixture-test::community_answer"
        );
        let mut corrupt = bytes.clone();
        corrupt.push(b' ');
        assert!(store
            .install_catalog_pack(&catalog, &asset, &corrupt, now)
            .is_err());
    }

    #[test]
    fn merged_main_pack_removal_retracts_only_repository_managed_content() {
        let now = 1_800_000_000;
        let bytes = package_bytes(&make_pack(
            "What is 6 times 7?",
            "42",
            "local_verifier_passed",
        ));
        let mut store = CommunityKnowledgeStore::default();
        store
            .install_merged_main_pack(
                "community-math",
                "sha256-0123456789abcdef",
                "https://github.com/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio/blob/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/community-contributions/packs/math.json",
                &bytes,
                now,
            )
            .unwrap();
        let signed_asset = make_asset("signed-math", "1.0.0", &bytes);
        let signed_catalog = test_catalog(signed_asset.clone(), now);
        store
            .install_catalog_pack(&signed_catalog, &signed_asset, &bytes, now)
            .unwrap();

        let removed = store.remove_merged_main_packs_not_in(&BTreeSet::new());

        assert_eq!(removed, 1);
        assert!(store.installed_pack("community-math").is_none());
        assert!(store.installed_pack("signed-math").is_some());
    }

    #[test]
    fn unverified_records_are_preserved_but_never_answered() {
        let now = 1_800_000_000;
        let bytes = package_bytes(&make_pack(
            "Who wrote this?",
            "A candidate answer",
            "candidate_unverified",
        ));
        let asset = make_asset("candidate-pack", "1.0.0", &bytes);
        let catalog = test_catalog(asset.clone(), now);
        let mut store = CommunityKnowledgeStore::default();
        let summary = store
            .install_catalog_pack(&catalog, &asset, &bytes, now)
            .unwrap();
        assert_eq!(summary.active_records, 0);
        assert_eq!(summary.held_unverified_records, 1);
        assert!(store.answer("Who wrote this?").is_none());
        assert_eq!(
            store.installed_pack("candidate-pack").unwrap().records[0].answer,
            "A candidate answer"
        );
    }

    #[test]
    fn installs_are_idempotent_versioned_and_conflicting_answers_fail_atomically() {
        let now = 1_800_000_000;
        let first_bytes = package_bytes(&make_pack(
            "What is 6 times 7?",
            "42",
            "local_verifier_passed",
        ));
        let first_asset = make_asset("math-pack", "1.0.0", &first_bytes);
        let first_catalog = test_catalog(first_asset.clone(), now);
        let mut store = CommunityKnowledgeStore::default();
        assert_eq!(
            store
                .install_catalog_pack(&first_catalog, &first_asset, &first_bytes, now)
                .unwrap()
                .action,
            InstallAction::Installed
        );
        assert_eq!(
            store
                .install_catalog_pack(&first_catalog, &first_asset, &first_bytes, now)
                .unwrap()
                .action,
            InstallAction::AlreadyInstalled
        );

        let updated_bytes = package_bytes(&make_pack(
            "What is 6 times 7?",
            "forty-two",
            "local_verifier_passed",
        ));
        let updated_asset = make_asset("math-pack", "2.0.0", &updated_bytes);
        let updated_catalog = test_catalog(updated_asset.clone(), now + 1);
        assert_eq!(
            store
                .install_catalog_pack(&updated_catalog, &updated_asset, &updated_bytes, now + 1)
                .unwrap()
                .action,
            InstallAction::Updated
        );
        assert_eq!(store.installed_pack("math-pack").unwrap().version, "2.0.0");
        assert_eq!(
            store.answer("what is 6 times 7?").unwrap().text,
            "forty-two"
        );

        let conflicting_bytes = package_bytes(&make_pack(
            "WHAT IS 6 TIMES 7!!!",
            "42",
            "local_verifier_passed",
        ));
        let conflict_asset = make_asset("other-pack", "1.0.0", &conflicting_bytes);
        let conflict_catalog = test_catalog(conflict_asset.clone(), now + 2);
        assert!(store
            .install_catalog_pack(
                &conflict_catalog,
                &conflict_asset,
                &conflicting_bytes,
                now + 2
            )
            .is_err());
        assert_eq!(store.installed_pack_count(), 1);
    }

    #[test]
    fn expired_catalogs_and_checkpoint_assets_cannot_be_installed() {
        let now = 1_800_000_000;
        let bytes = package_bytes(&make_pack("Question?", "Answer", "local_verifier_passed"));
        let asset = make_asset("expired-pack", "1.0.0", &bytes);
        let mut catalog = test_catalog(asset.clone(), now);
        catalog.catalog.expires_at_unix = now;
        let mut store = CommunityKnowledgeStore::default();
        assert!(store
            .install_catalog_pack(&catalog, &asset, &bytes, now)
            .is_err());

        let mut checkpoint = asset;
        checkpoint.kind = UpdateAssetKind::ChimeraCheckpoint;
        checkpoint.compatibility = AssetCompatibility {
            min_app_version: env!("CARGO_PKG_VERSION").into(),
            checkpoint_magic: Some("KEIMKRN8".into()),
            knowledge_pack_format: None,
        };
        let checkpoint_catalog = test_catalog(checkpoint.clone(), now);
        assert!(store
            .install_catalog_pack(&checkpoint_catalog, &checkpoint, &bytes, now)
            .is_err());
    }

    #[test]
    fn store_persistence_round_trips_and_corrupt_store_is_rejected() {
        let now = 1_800_000_000;
        let bytes = package_bytes(&make_pack(
            "Persist me?",
            "Persisted answer",
            "local_verifier_passed",
        ));
        let asset = make_asset("persisted-pack", "1.0.0", &bytes);
        let catalog = test_catalog(asset.clone(), now);
        let mut store = CommunityKnowledgeStore::default();
        store
            .install_catalog_pack(&catalog, &asset, &bytes, now)
            .unwrap();
        let path =
            std::env::temp_dir().join(format!("community-store-{}-{now}.json", std::process::id()));
        store.save(&path).unwrap();
        let loaded = CommunityKnowledgeStore::load(&path).unwrap();
        assert_eq!(
            loaded.answer("persist me?").unwrap().text,
            "Persisted answer"
        );
        assert_eq!(
            loaded.installed_pack("persisted-pack").unwrap().sha256,
            asset.sha256
        );
        fs::write(&path, b"not-json").unwrap();
        assert!(CommunityKnowledgeStore::load(&path).is_err());
        let _ = fs::remove_file(path);
    }
}
