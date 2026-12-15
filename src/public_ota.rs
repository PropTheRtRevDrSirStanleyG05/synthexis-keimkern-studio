//! Automatic community-pack import for the anonymous public Pseudo-AI service.
//!
//! The importer treats a pack merged into the repository's `main` branch as
//! maintainer-approved input. It pins each poll to one GitHub commit, accepts
//! only bounded JSON files directly under `community-contributions/packs/`,
//! and validates the declared local-verifier attestation. The original answer
//! verifier is not rerun during sync; maintainer review and merge approve the
//! public content. This imports retrieval knowledge only, never checkpoints
//! or shared model-weight training.

use crate::community_contributions::{KnowledgeContributionPack, KNOWLEDGE_VERIFIER_ID};
use crate::community_knowledge::{CommunityKnowledgeStore, InstallAction};
use crate::update_security::MAX_KNOWLEDGE_PACK_BYTES;
use serde::Deserialize;
use std::collections::BTreeSet;
use std::io::Read;
use std::time::{SystemTime, UNIX_EPOCH};

const GITHUB_API_BASE: &str =
    "https://api.github.com/repos/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio";
const GITHUB_RAW_BASE: &str =
    "https://raw.githubusercontent.com/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio";
const GITHUB_WEB_BASE: &str =
    "https://github.com/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio";
const PACK_DIRECTORY: &str = "community-contributions/packs/";
const MAX_REDIRECTS: usize = 5;
const MAX_TREE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_PACKS_PER_SYNC: usize = 16;
const MAX_PACK_BYTES_PER_SYNC: u64 = 8 * 1024 * 1024;
const MERGED_MAIN_TRUST_SOURCE: &str = "github-main-merge";

#[derive(Debug, Deserialize)]
struct GitHubCommitResponse {
    sha: String,
}

#[derive(Debug, Deserialize)]
struct GitHubTreeResponse {
    truncated: bool,
    tree: Vec<GitHubTreeEntry>,
}

#[derive(Debug, Deserialize)]
struct GitHubTreeEntry {
    path: String,
    mode: String,
    #[serde(rename = "type")]
    object_type: String,
    sha: String,
    size: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MergedPackReference {
    id: String,
    filename: String,
    size_bytes: u64,
}

#[derive(Debug)]
struct FetchedPack {
    reference: MergedPackReference,
    bytes: Vec<u8>,
    source_url: String,
}

fn now_unix() -> Result<u64, String> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|error| format!("system clock is before the Unix epoch: {error}"))
}

fn https_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(20))
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            let url = attempt.url();
            if url.scheme() != "https"
                || url.host_str().is_none()
                || !url.username().is_empty()
                || url.password().is_some()
            {
                return attempt.error("community-pack redirects must remain credential-free HTTPS");
            }
            if attempt.previous().len() >= MAX_REDIRECTS {
                return attempt.error("community-pack redirect limit exceeded");
            }
            attempt.follow()
        }))
        .build()
        .map_err(|error| format!("could not create community-pack HTTPS client: {error}"))
}

fn read_bounded(response: reqwest::blocking::Response, maximum: u64) -> Result<Vec<u8>, String> {
    if !response.status().is_success() {
        return Err(format!("GitHub returned HTTP {}", response.status()));
    }
    if response.url().scheme() != "https" {
        return Err("GitHub response did not remain on HTTPS".into());
    }
    if response
        .content_length()
        .is_some_and(|length| length > maximum)
    {
        return Err(format!("GitHub response exceeds the {maximum}-byte limit"));
    }
    let mut bytes = Vec::new();
    response
        .take(maximum.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| format!("could not read GitHub response: {error}"))?;
    if bytes.len() as u64 > maximum {
        return Err(format!("GitHub response exceeds the {maximum}-byte limit"));
    }
    Ok(bytes)
}

fn get_github_bytes(
    client: &reqwest::blocking::Client,
    url: &str,
    expected_host: &str,
    maximum: u64,
) -> Result<Vec<u8>, String> {
    let response = client
        .get(url)
        .header(reqwest::header::USER_AGENT, "Synthexis-KeimKern-Studio")
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .map_err(|error| format!("could not fetch GitHub community source: {error}"))?;
    if response.url().host_str() != Some(expected_host) {
        return Err(format!(
            "GitHub response resolved to an unexpected host: {}",
            response.url().host_str().unwrap_or("<missing>")
        ));
    }
    read_bounded(response, maximum)
}

fn valid_git_sha(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn safe_pack_filename(filename: &str) -> bool {
    let Some(stem) = filename.strip_suffix(".json") else {
        return false;
    };
    !stem.is_empty()
        && stem != "."
        && stem != ".."
        && stem.len() <= 52
        && stem
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn select_merged_pack_references(
    tree: GitHubTreeResponse,
) -> Result<Vec<MergedPackReference>, String> {
    if tree.truncated {
        return Err("GitHub's repository tree was truncated; refusing a partial pack sync".into());
    }
    let mut references = Vec::new();
    let mut total_bytes = 0u64;
    let mut ids = BTreeSet::new();
    for entry in tree.tree {
        let Some(relative_path) = entry.path.strip_prefix(PACK_DIRECTORY) else {
            continue;
        };
        if relative_path
            .split('/')
            .any(|segment| matches!(segment, "." | ".."))
        {
            return Err(format!("unsafe community-pack path: {relative_path:?}"));
        }
        if relative_path.contains('/') || !relative_path.ends_with(".json") {
            continue;
        }
        if !safe_pack_filename(relative_path) {
            return Err(format!("unsafe community-pack filename: {relative_path:?}"));
        }
        if entry.object_type != "blob" || entry.mode != "100644" {
            return Err(format!(
                "community pack {relative_path} must be a regular Git file"
            ));
        }
        if !valid_git_sha(&entry.sha) {
            return Err(format!(
                "community pack {relative_path} has an invalid Git blob id"
            ));
        }
        let size_bytes = entry
            .size
            .ok_or_else(|| format!("community pack {relative_path} has no declared size"))?;
        if size_bytes == 0 || size_bytes > MAX_KNOWLEDGE_PACK_BYTES {
            return Err(format!(
                "community pack {relative_path} must be 1 byte–2 MiB"
            ));
        }
        total_bytes = total_bytes.saturating_add(size_bytes);
        if total_bytes > MAX_PACK_BYTES_PER_SYNC {
            return Err(format!(
                "merged community packs exceed the per-sync {}-byte limit",
                MAX_PACK_BYTES_PER_SYNC
            ));
        }
        let stem = relative_path.strip_suffix(".json").expect("checked suffix");
        let id = format!("merged-main-{stem}");
        if !ids.insert(id.clone()) {
            return Err(format!("duplicate community-pack id {id}"));
        }
        references.push(MergedPackReference {
            id,
            filename: relative_path.to_string(),
            size_bytes,
        });
    }
    references.sort_by(|left, right| left.filename.cmp(&right.filename));
    if references.len() > MAX_PACKS_PER_SYNC {
        return Err(format!(
            "{} merged packs exceed the per-sync limit of {MAX_PACKS_PER_SYNC}",
            references.len()
        ));
    }
    Ok(references)
}

fn fetch_merged_packs(client: &reqwest::blocking::Client) -> Result<Vec<FetchedPack>, String> {
    let commit_url = format!("{GITHUB_API_BASE}/commits/main");
    let commit_bytes = get_github_bytes(client, &commit_url, "api.github.com", 1024 * 1024)?;
    let commit: GitHubCommitResponse = serde_json::from_slice(&commit_bytes)
        .map_err(|error| format!("invalid GitHub main-commit response: {error}"))?;
    if !valid_git_sha(&commit.sha) {
        return Err("GitHub main returned an invalid commit id".into());
    }

    let tree_url = format!("{GITHUB_API_BASE}/git/trees/{}?recursive=1", commit.sha);
    let tree_bytes = get_github_bytes(client, &tree_url, "api.github.com", MAX_TREE_BYTES)?;
    let tree: GitHubTreeResponse = serde_json::from_slice(&tree_bytes)
        .map_err(|error| format!("invalid GitHub main-tree response: {error}"))?;
    let references = select_merged_pack_references(tree)?;

    let mut packs = Vec::with_capacity(references.len());
    for reference in references {
        let raw_url = format!(
            "{GITHUB_RAW_BASE}/{}/{PACK_DIRECTORY}{}",
            commit.sha, reference.filename
        );
        let bytes = get_github_bytes(
            client,
            &raw_url,
            "raw.githubusercontent.com",
            reference.size_bytes,
        )?;
        if bytes.len() as u64 != reference.size_bytes {
            return Err(format!(
                "community pack {} differs from its pinned Git-tree size",
                reference.filename
            ));
        }
        let source_url = format!(
            "{GITHUB_WEB_BASE}/blob/{}/{PACK_DIRECTORY}{}",
            commit.sha, reference.filename
        );
        packs.push(FetchedPack {
            reference,
            bytes,
            source_url,
        });
    }
    Ok(packs)
}

fn every_record_has_valid_verifier_attestation(pack: &KnowledgeContributionPack) -> bool {
    pack.records.iter().all(|record| {
        record.verification.status == "local_verifier_passed"
            && record.verification.verifier_id.as_deref() == Some(KNOWLEDGE_VERIFIER_ID)
            && record.verification.score.is_some_and(|score| {
                score.is_finite()
                    && score >= crate::session_state::LEARN_VERIFIER_BAR
                    && score <= 1.0
            })
    })
}

fn verify_pack_payload(bytes: &[u8]) -> Result<KnowledgeContributionPack, String> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| "community pack is not valid UTF-8".to_string())?;
    let pack = KnowledgeContributionPack::parse(text)?;
    if !every_record_has_valid_verifier_attestation(&pack) {
        return Err(
            "public OTA accepts only records with a valid local-verifier-pass attestation".into(),
        );
    }
    Ok(pack)
}

/// Poll the repository's merged `main` tree and import its approved knowledge
/// packs. A successful merge is the maintainer approval boundary; no separate
/// Ed25519 catalog signature or curated release step is used for this service.
/// Packs remain retrieval data and do not train model weights.
pub fn sync_merged_main_knowledge_once() -> Result<usize, String> {
    let now = now_unix()?;
    let client = https_client()?;
    let packs = fetch_merged_packs(&client)?;
    let mut store = CommunityKnowledgeStore::load_default()?;
    let current_ids = packs
        .iter()
        .map(|pack| pack.reference.id.clone())
        .collect::<BTreeSet<_>>();
    let mut changed = 0usize;

    // Validate every remote pack before saving or retracting anything, so a
    // transient or malformed source cannot partially replace the active set.
    for fetched in &packs {
        verify_pack_payload(&fetched.bytes)
            .map_err(|error| format!("{}: {error}", fetched.reference.filename))?;
    }
    for fetched in packs {
        let sha256 = crate::update_channel::sha256_hex(&fetched.bytes);
        let version = format!("sha256-{}", &sha256[..16]);
        let result = store.install_merged_main_pack(
            &fetched.reference.id,
            &version,
            &fetched.source_url,
            &fetched.bytes,
            now,
        )?;
        if matches!(
            result.action,
            InstallAction::Installed | InstallAction::Updated
        ) {
            changed += 1;
        }
    }
    changed += store.remove_merged_main_packs_not_in(&current_ids);
    if changed > 0 {
        store.save_default()?;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::community_contributions::{
        KnowledgePackRecord, KnowledgeVerification, KNOWLEDGE_PACK_FORMAT,
    };

    fn make_pack(status: &str) -> KnowledgeContributionPack {
        let (verifier_id, score) = if status == "local_verifier_passed" {
            (
                Some(KNOWLEDGE_VERIFIER_ID.to_string()),
                Some(crate::session_state::LEARN_VERIFIER_BAR.max(0.95)),
            )
        } else {
            (None, None)
        };
        KnowledgeContributionPack {
            format: KNOWLEDGE_PACK_FORMAT.into(),
            version: 1,
            records: vec![KnowledgePackRecord {
                question: "What does OTA import do here?".into(),
                answer: "It installs approved community knowledge for Pseudo-AI retrieval.".into(),
                source: "human_authored".into(),
                provenance: "Reviewed merged-main OTA fixture.".into(),
                evidence: vec!["public_ota::tests".into()],
                caveats: "Retrieval knowledge, not model-weight training.".into(),
                verification: KnowledgeVerification {
                    status: status.into(),
                    verifier_id,
                    score,
                },
            }],
        }
    }

    fn make_tree_entry(path: &str, mode: &str, object_type: &str, size: u64) -> GitHubTreeEntry {
        GitHubTreeEntry {
            path: path.into(),
            mode: mode.into(),
            object_type: object_type.into(),
            sha: "a".repeat(40),
            size: Some(size),
        }
    }

    #[test]
    fn selects_only_safe_bounded_json_packs_at_the_expected_directory_root() {
        let tree = GitHubTreeResponse {
            truncated: false,
            tree: vec![
                make_tree_entry(
                    "community-contributions/packs/rust-basics.json",
                    "100644",
                    "blob",
                    128,
                ),
                make_tree_entry(
                    "community-contributions/packs/nested/ignored.json",
                    "100644",
                    "blob",
                    128,
                ),
                make_tree_entry(
                    "community-contributions/packs/README.md",
                    "100644",
                    "blob",
                    128,
                ),
                make_tree_entry("other/packs/ignored.json", "100644", "blob", 128),
            ],
        };
        let packs = select_merged_pack_references(tree).unwrap();
        assert_eq!(packs.len(), 1);
        assert_eq!(packs[0].id, "merged-main-rust-basics");
        assert_eq!(packs[0].filename, "rust-basics.json");
    }

    #[test]
    fn rejects_unsafe_symlink_oversized_and_truncated_pack_sources() {
        let unsafe_name = GitHubTreeResponse {
            truncated: false,
            tree: vec![make_tree_entry(
                "community-contributions/packs/../escape.json",
                "100644",
                "blob",
                100,
            )],
        };
        assert!(select_merged_pack_references(unsafe_name).is_err());

        let symlink = GitHubTreeResponse {
            truncated: false,
            tree: vec![make_tree_entry(
                "community-contributions/packs/link.json",
                "120000",
                "blob",
                100,
            )],
        };
        assert!(select_merged_pack_references(symlink).is_err());

        let oversized = GitHubTreeResponse {
            truncated: false,
            tree: vec![make_tree_entry(
                "community-contributions/packs/large.json",
                "100644",
                "blob",
                MAX_KNOWLEDGE_PACK_BYTES + 1,
            )],
        };
        assert!(select_merged_pack_references(oversized).is_err());

        let truncated = GitHubTreeResponse {
            truncated: true,
            tree: Vec::new(),
        };
        assert!(select_merged_pack_references(truncated).is_err());
    }

    #[test]
    fn pinned_commit_and_pack_filename_are_validated() {
        assert!(valid_git_sha(&"a".repeat(40)));
        assert!(!valid_git_sha(&"A".repeat(40)));
        assert!(!valid_git_sha(&"a".repeat(39)));
        assert!(safe_pack_filename("rust-basics_2.json"));
        assert!(!safe_pack_filename("../escape.json"));
        assert!(!safe_pack_filename("with spaces.json"));
    }

    #[test]
    fn merged_pack_import_keeps_provenance_and_stays_out_of_private_memory() {
        let now = 1_800_000_000;
        let bytes = make_pack("local_verifier_passed")
            .to_json()
            .unwrap()
            .into_bytes();
        let mut store = CommunityKnowledgeStore::default();

        assert_eq!(
            store
                .install_merged_main_pack(
                    "merged-main-ota-fixture",
                    "sha256-0123456789abcdef",
                    "https://github.com/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio/blob/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/community-contributions/packs/ota-fixture.json",
                    &bytes,
                    now,
                )
                .unwrap()
                .action,
            InstallAction::Installed
        );
        let installed = store.installed_pack("merged-main-ota-fixture").unwrap();
        assert_eq!(installed.trust_source, MERGED_MAIN_TRUST_SOURCE);
        assert_eq!(installed.channel, "stable");
        assert_eq!(
            store.answer("what does OTA import do here?").unwrap().text,
            "It installs approved community knowledge for Pseudo-AI retrieval."
        );

        let path = std::env::temp_dir().join(format!(
            "public-ota-community-store-{}-{now}.json",
            std::process::id()
        ));
        store.save(&path).unwrap();
        let persisted = CommunityKnowledgeStore::load(&path).unwrap();
        assert_eq!(
            persisted
                .answer("what does OTA import do here?")
                .unwrap()
                .text,
            "It installs approved community knowledge for Pseudo-AI retrieval."
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn public_ota_rejects_unverified_community_records_before_install() {
        let now = 1_800_000_000;
        let bytes = make_pack("candidate_unverified")
            .to_json()
            .unwrap()
            .into_bytes();
        let mut store = CommunityKnowledgeStore::default();

        assert!(
            store
                .install_merged_main_pack(
                    "merged-main-ota-fixture",
                    "sha256-0123456789abcdef",
                    "https://github.com/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio/blob/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/community-contributions/packs/ota-fixture.json",
                    &bytes,
                    now,
                )
                .is_err()
        );
        assert_eq!(store.installed_pack_count(), 0);
        assert!(store.answer("what does OTA import do here?").is_none());
    }
}
