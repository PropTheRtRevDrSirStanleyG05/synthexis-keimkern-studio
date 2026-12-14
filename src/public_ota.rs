//! Automatic OTA import for the anonymous public Pseudo-AI service only.
//!
//! This fetches the fixed stable release catalog, verifies the Ed25519 trust
//! chain and catalog lifetime, then imports only bounded, compatible,
//! verifier-approved Pseudo-AI knowledge packs. It never downloads checkpoints
//! or trains/updates shared model weights.

use crate::community_contributions::{KnowledgeContributionPack, KNOWLEDGE_VERIFIER_ID};
use crate::community_knowledge::{CommunityKnowledgeStore, InstallAction};
use crate::update_security::{
    self, TrustedUpdateKeys, UpdateAsset, UpdateAssetKind, VerifiedCatalog, MAX_CATALOG_BYTES,
    MAX_KNOWLEDGE_PACK_BYTES,
};
use std::io::Read;
use std::time::{SystemTime, UNIX_EPOCH};

const STABLE_CATALOG_URL: &str = "https://github.com/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio/releases/latest/download/update-catalog.json";
const MAX_REDIRECTS: usize = 5;
const MAX_PACKS_PER_SYNC: usize = 16;
const MAX_PACK_BYTES_PER_SYNC: u64 = 8 * 1024 * 1024;

fn now_unix() -> Result<u64, String> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|error| format!("system clock is before the Unix epoch: {error}"))
}

fn trusted_keys() -> Result<TrustedUpdateKeys, String> {
    update_security::compiled_trusted_keys()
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
                return attempt.error("OTA redirects must remain credential-free HTTPS");
            }
            if attempt.previous().len() >= MAX_REDIRECTS {
                return attempt.error("OTA redirect limit exceeded");
            }
            attempt.follow()
        }))
        .build()
        .map_err(|error| format!("could not create OTA HTTPS client: {error}"))
}

fn read_bounded(response: reqwest::blocking::Response, maximum: u64) -> Result<Vec<u8>, String> {
    if !response.status().is_success() {
        return Err(format!("OTA server returned HTTP {}", response.status()));
    }
    if response.url().scheme() != "https" {
        return Err("OTA response did not remain on HTTPS".into());
    }
    if response
        .content_length()
        .is_some_and(|length| length > maximum)
    {
        return Err(format!("OTA response exceeds the {maximum}-byte limit"));
    }
    let mut bytes = Vec::new();
    response
        .take(maximum.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| format!("could not read OTA response: {error}"))?;
    if bytes.len() as u64 > maximum {
        return Err(format!("OTA response exceeds the {maximum}-byte limit"));
    }
    Ok(bytes)
}

fn download_asset(
    client: &reqwest::blocking::Client,
    asset: &UpdateAsset,
) -> Result<Vec<u8>, String> {
    let response = client
        .get(&asset.url)
        .send()
        .map_err(|error| format!("could not download OTA asset {}: {error}", asset.id))?;
    let maximum = asset
        .size_bytes
        .min(MAX_KNOWLEDGE_PACK_BYTES)
        .min(asset.kind.maximum_size());
    let bytes = read_bounded(response, maximum)?;
    if bytes.len() as u64 != asset.size_bytes {
        return Err(format!(
            "OTA asset {} has {} bytes; signed catalog requires {}",
            asset.id,
            bytes.len(),
            asset.size_bytes
        ));
    }
    Ok(bytes)
}

fn every_record_is_verified(pack: &KnowledgeContributionPack) -> bool {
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

fn verify_pack_payload(bytes: &[u8]) -> Result<(), String> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| "community pack is not valid UTF-8".to_string())?;
    let pack = KnowledgeContributionPack::parse(text)?;
    if !every_record_is_verified(&pack) {
        return Err(
            "public OTA accepts only records that passed the local knowledge verifier".into(),
        );
    }
    Ok(())
}

fn import_accepted_pack(
    store: &mut CommunityKnowledgeStore,
    catalog: &VerifiedCatalog,
    asset: &UpdateAsset,
    bytes: &[u8],
    now_unix: u64,
) -> Result<InstallAction, String> {
    verify_pack_payload(bytes)?;
    Ok(store
        .install_catalog_pack(catalog, asset, bytes, now_unix)?
        .action)
}

/// Fetch and install the latest accepted stable OTA packs once. The caller is
/// responsible for invoking this only in the public Pseudo-AI-only server.
pub fn sync_curated_knowledge_once() -> Result<usize, String> {
    let now = now_unix()?;
    let trusted = trusted_keys()?;
    let client = https_client()?;
    let catalog_response = client
        .get(STABLE_CATALOG_URL)
        .send()
        .map_err(|error| format!("could not fetch signed OTA catalog: {error}"))?;
    let catalog_bytes = read_bounded(catalog_response, MAX_CATALOG_BYTES as u64)?;
    let catalog_json = std::str::from_utf8(&catalog_bytes)
        .map_err(|_| "signed OTA catalog is not valid UTF-8".to_string())?;
    let verified: VerifiedCatalog =
        update_security::verify_signed_catalog(catalog_json, &trusted, now)?;
    if verified.catalog.channel != "stable" {
        return Err("public OTA accepts only the stable release channel".into());
    }
    update_security::validate_catalog(&verified.catalog, now)?;

    let mut store = CommunityKnowledgeStore::load_default()?;
    let mut changed = 0usize;
    let mut considered = 0usize;
    let mut total_bytes = 0u64;
    let mut errors = Vec::new();

    for asset in &verified.catalog.assets {
        if asset.kind != UpdateAssetKind::PseudoAiKnowledgePack {
            continue;
        }
        if !update_security::app_version_compatible(
            &asset.compatibility.min_app_version,
            env!("CARGO_PKG_VERSION"),
        ) {
            errors.push(format!("{} requires a newer app version", asset.id));
            continue;
        }
        if considered >= MAX_PACKS_PER_SYNC
            || total_bytes.saturating_add(asset.size_bytes) > MAX_PACK_BYTES_PER_SYNC
        {
            errors.push(format!(
                "stopped after the public OTA pack budget of {MAX_PACKS_PER_SYNC} packs / {MAX_PACK_BYTES_PER_SYNC} bytes"
            ));
            break;
        }
        considered += 1;
        total_bytes = total_bytes.saturating_add(asset.size_bytes);
        let result = (|| -> Result<InstallAction, String> {
            let bytes = download_asset(&client, asset)?;
            import_accepted_pack(&mut store, &verified, asset, &bytes, now_unix()?)
        })();
        match result {
            Ok(InstallAction::Installed | InstallAction::Updated) => changed += 1,
            Ok(InstallAction::AlreadyInstalled) => {}
            Err(error) => errors.push(format!("{}: {error}", asset.id)),
        }
    }

    if changed > 0 {
        store.save_default()?;
    }
    if !errors.is_empty() {
        eprintln!(
            "public OTA skipped one or more packs: {}",
            errors.join("; ")
        );
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::community_contributions::{
        KnowledgePackRecord, KnowledgeVerification, KNOWLEDGE_PACK_FORMAT,
    };
    use crate::update_security::{AssetCompatibility, UpdateCatalog};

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
                provenance: "Signed OTA importer regression fixture.".into(),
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

    fn signed_catalog_for(bytes: &[u8], now: u64) -> (VerifiedCatalog, UpdateAsset) {
        let asset = UpdateAsset {
            id: "community-ota-fixture".into(),
            kind: UpdateAssetKind::PseudoAiKnowledgePack,
            version: "1.0.0".into(),
            url: "https://example.invalid/community-pack.json".into(),
            sha256: crate::update_channel::sha256_hex(bytes),
            size_bytes: bytes.len() as u64,
            license: "CC-BY-4.0".into(),
            notes: "Reviewed test fixture.".into(),
            compatibility: AssetCompatibility {
                min_app_version: env!("CARGO_PKG_VERSION").into(),
                checkpoint_magic: None,
                knowledge_pack_format: Some(crate::update_security::KNOWLEDGE_PACK_FORMAT.into()),
            },
        };
        let catalog = UpdateCatalog {
            format: update_security::CATALOG_FORMAT.into(),
            version: 1,
            channel: "stable".into(),
            issued_at_unix: now.saturating_sub(1),
            expires_at_unix: now + 3600,
            assets: vec![asset.clone()],
        };
        let payload = serde_json::to_string(&catalog).unwrap();
        let seed = "42".repeat(32);
        let (public_key, _) = update_security::derive_public_key_hex(&seed).unwrap();
        let trusted = TrustedUpdateKeys::from_public_key_hex(&public_key).unwrap();
        let signed = update_security::sign_catalog_payload(&payload, &seed).unwrap();
        (
            update_security::verify_signed_catalog(&signed, &trusted, now).unwrap(),
            asset,
        )
    }

    #[test]
    fn public_ota_import_installs_and_persists_verified_community_knowledge() {
        let now = 1_800_000_000;
        let bytes = make_pack("local_verifier_passed")
            .to_json()
            .unwrap()
            .into_bytes();
        let (catalog, asset) = signed_catalog_for(&bytes, now);
        let mut store = CommunityKnowledgeStore::default();

        assert_eq!(
            import_accepted_pack(&mut store, &catalog, &asset, &bytes, now).unwrap(),
            InstallAction::Installed
        );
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
        let (catalog, asset) = signed_catalog_for(&bytes, now);
        let mut store = CommunityKnowledgeStore::default();

        assert!(import_accepted_pack(&mut store, &catalog, &asset, &bytes, now).is_err());
        assert_eq!(store.installed_pack_count(), 0);
        assert!(store.answer("what does OTA import do here?").is_none());
    }
}
