//! Signed, versioned update catalog and asset compatibility policy.
//!
//! The trust root is compiled into the application through
//! `KEIMKERN_UPDATE_PUBLIC_KEY_HEX`. Empty/unconfigured trust fails closed.
//! The signature covers the exact `payload_json` bytes plus a domain separator
//! and key id, so reformatting the envelope does not change signed content.

use crate::update_channel::{is_sha256_hex, sha256_hex};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const CATALOG_FORMAT: &str = "synthexis-update-catalog-v1";
pub const SIGNED_CATALOG_FORMAT: &str = "synthexis-signed-update-v1";
pub const KNOWLEDGE_PACK_FORMAT: &str = "synthexis-pseudo-ai-knowledge-v1";
pub const MAX_CATALOG_BYTES: usize = 1024 * 1024;
pub const MAX_CATALOG_ASSETS: usize = 1024;
pub const MAX_CHECKPOINT_BYTES: u64 = 16 * 1024 * 1024 * 1024;
pub const MAX_KNOWLEDGE_PACK_BYTES: u64 = 2 * 1024 * 1024;
const MAX_CATALOG_LIFETIME_SECS: u64 = 90 * 24 * 60 * 60;
const MAX_CLOCK_SKEW_SECS: u64 = 10 * 60;
const SIGNING_DOMAIN: &[u8] = b"Synthexis KeimKern update catalog signature v1\0";

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UpdateAssetKind {
    ChimeraCheckpoint,
    PseudoAiKnowledgePack,
}

impl UpdateAssetKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::ChimeraCheckpoint => "Chimera checkpoint",
            Self::PseudoAiKnowledgePack => "Pseudo-AI knowledge pack",
        }
    }

    pub fn maximum_size(self) -> u64 {
        match self {
            Self::ChimeraCheckpoint => MAX_CHECKPOINT_BYTES,
            Self::PseudoAiKnowledgePack => MAX_KNOWLEDGE_PACK_BYTES,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AssetCompatibility {
    pub min_app_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_magic: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knowledge_pack_format: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UpdateAsset {
    /// Stable opt-in key; safe filename characters only.
    pub id: String,
    pub kind: UpdateAssetKind,
    pub version: String,
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub license: String,
    #[serde(default)]
    pub notes: String,
    pub compatibility: AssetCompatibility,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UpdateCatalog {
    pub format: String,
    pub version: u32,
    pub channel: String,
    pub issued_at_unix: u64,
    pub expires_at_unix: u64,
    pub assets: Vec<UpdateAsset>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SignedUpdateCatalog {
    pub format: String,
    pub key_id: String,
    /// Exact serialized JSON payload bytes carried as UTF-8 text.
    pub payload_json: String,
    /// 64-byte Ed25519 signature, lowercase hexadecimal.
    pub signature_hex: String,
}

#[derive(Clone, Debug)]
pub struct VerifiedCatalog {
    pub key_id: String,
    pub catalog: UpdateCatalog,
}

#[derive(Clone, Debug, Default)]
pub struct TrustedUpdateKeys {
    keys: BTreeMap<String, VerifyingKey>,
}

impl TrustedUpdateKeys {
    pub fn from_public_key_hex(public_key_hex: &str) -> Result<Self, String> {
        let bytes = decode_hex::<32>(public_key_hex)?;
        let key = VerifyingKey::from_bytes(&bytes)
            .map_err(|error| format!("invalid Ed25519 update trust key: {error}"))?;
        let key_id = key_id(&bytes);
        Ok(Self {
            keys: BTreeMap::from([(key_id, key)]),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Load the runtime public trust root, falling back to the build-time key.
/// The value is a public verification key, never the release signing secret.
/// No valid key means no update can pass.
pub fn compiled_trusted_keys() -> Result<TrustedUpdateKeys, String> {
    let public_key = std::env::var("KEIMKERN_UPDATE_PUBLIC_KEY_HEX")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| option_env!("KEIMKERN_UPDATE_PUBLIC_KEY_HEX").map(str::to_string))
        .ok_or_else(|| {
            "no update signing trust key is configured; set KEIMKERN_UPDATE_PUBLIC_KEY_HEX or rebuild with it".to_string()
        })?;
    TrustedUpdateKeys::from_public_key_hex(&public_key)
}

pub fn key_id(public_key: &[u8; 32]) -> String {
    format!("keimkern-ed25519-{}", &sha256_hex(public_key)[..24])
}

fn signature_message(key_id: &str, payload_json: &[u8]) -> Result<Vec<u8>, String> {
    let key_id_len = u32::try_from(key_id.len()).map_err(|_| "key id is too long")?;
    let mut message =
        Vec::with_capacity(SIGNING_DOMAIN.len() + 4 + key_id.len() + payload_json.len());
    message.extend_from_slice(SIGNING_DOMAIN);
    message.extend_from_slice(&key_id_len.to_le_bytes());
    message.extend_from_slice(key_id.as_bytes());
    message.extend_from_slice(payload_json);
    Ok(message)
}

pub fn sign_catalog_payload(payload_json: &str, seed_hex: &str) -> Result<String, String> {
    if payload_json.len() > MAX_CATALOG_BYTES {
        return Err("update catalog payload exceeds the 1 MiB cap".into());
    }
    let seed = decode_hex::<32>(seed_hex)?;
    let signing_key = SigningKey::from_bytes(&seed);
    let public_key = signing_key.verifying_key().to_bytes();
    let key_id = key_id(&public_key);
    let message = signature_message(&key_id, payload_json.as_bytes())?;
    let signature = signing_key.sign(&message);
    let signed = SignedUpdateCatalog {
        format: SIGNED_CATALOG_FORMAT.into(),
        key_id,
        payload_json: payload_json.to_string(),
        signature_hex: encode_hex(&signature.to_bytes()),
    };
    serde_json::to_string_pretty(&signed)
        .map_err(|error| format!("could not encode signed update catalog: {error}"))
}

pub fn derive_public_key_hex(seed_hex: &str) -> Result<(String, String), String> {
    let seed = decode_hex::<32>(seed_hex)?;
    let signing_key = SigningKey::from_bytes(&seed);
    let public = signing_key.verifying_key().to_bytes();
    Ok((encode_hex(&public), key_id(&public)))
}

pub fn verify_signed_catalog(
    signed_json: &str,
    trusted_keys: &TrustedUpdateKeys,
    now_unix: u64,
) -> Result<VerifiedCatalog, String> {
    if signed_json.len() > MAX_CATALOG_BYTES {
        return Err("signed update catalog exceeds the 1 MiB cap".into());
    }
    let signed: SignedUpdateCatalog = serde_json::from_str(signed_json)
        .map_err(|error| format!("invalid signed update catalog: {error}"))?;
    if signed.format != SIGNED_CATALOG_FORMAT {
        return Err("unsupported signed update catalog format".into());
    }
    if signed.payload_json.len() > MAX_CATALOG_BYTES {
        return Err("update catalog payload exceeds the 1 MiB cap".into());
    }
    let key = trusted_keys.keys.get(&signed.key_id).ok_or_else(|| {
        format!(
            "update catalog uses untrusted signing key {:?}",
            signed.key_id
        )
    })?;
    let signature_bytes = decode_hex::<64>(&signed.signature_hex)?;
    let signature = Signature::from_bytes(&signature_bytes);
    let message = signature_message(&signed.key_id, signed.payload_json.as_bytes())?;
    key.verify_strict(&message, &signature)
        .map_err(|_| "update catalog signature verification failed".to_string())?;

    let catalog: UpdateCatalog = serde_json::from_str(&signed.payload_json)
        .map_err(|error| format!("invalid update catalog payload: {error}"))?;
    validate_catalog(&catalog, now_unix)?;
    Ok(VerifiedCatalog {
        key_id: signed.key_id,
        catalog,
    })
}

pub fn validate_catalog(catalog: &UpdateCatalog, now_unix: u64) -> Result<(), String> {
    if catalog.format != CATALOG_FORMAT || catalog.version != 1 {
        return Err("unsupported update catalog format/version".into());
    }
    if !matches!(catalog.channel.as_str(), "stable" | "preview") {
        return Err("update catalog channel must be stable or preview".into());
    }
    if catalog.issued_at_unix > now_unix.saturating_add(MAX_CLOCK_SKEW_SECS) {
        return Err("update catalog issue time is too far in the future".into());
    }
    if catalog.expires_at_unix <= now_unix
        || catalog.expires_at_unix <= catalog.issued_at_unix
        || catalog
            .expires_at_unix
            .saturating_sub(catalog.issued_at_unix)
            > MAX_CATALOG_LIFETIME_SECS
    {
        return Err("update catalog is expired or has an invalid validity window".into());
    }
    if catalog.assets.len() > MAX_CATALOG_ASSETS {
        return Err("update catalog contains too many assets".into());
    }
    let mut ids = BTreeSet::new();
    for asset in &catalog.assets {
        validate_asset(asset)?;
        if !ids.insert(asset.id.as_str()) {
            return Err(format!("duplicate update asset id {:?}", asset.id));
        }
    }
    Ok(())
}

pub fn validate_asset(asset: &UpdateAsset) -> Result<(), String> {
    if asset.id.is_empty()
        || asset.id.len() > 64
        || !asset
            .id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err("asset id must be 1–64 safe filename characters".into());
    }
    if asset.version.trim().is_empty() || asset.version.len() > 128 {
        return Err("asset version must be non-empty and at most 128 bytes".into());
    }
    let url =
        reqwest::Url::parse(&asset.url).map_err(|error| format!("invalid asset URL: {error}"))?;
    if url.scheme() != "https"
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("update assets must use HTTPS URLs without embedded credentials".into());
    }
    if !is_sha256_hex(&asset.sha256) || asset.size_bytes == 0 {
        return Err("asset must include a lowercase SHA-256 and non-zero size".into());
    }
    if asset.size_bytes > asset.kind.maximum_size() {
        return Err(format!("{} asset exceeds its size cap", asset.kind.label()));
    }
    if asset.license.trim().is_empty() || asset.license.len() > 512 || asset.notes.len() > 8192 {
        return Err("asset license is required; license/notes exceed metadata bounds".into());
    }
    validate_compatibility(asset)
}

fn validate_compatibility(asset: &UpdateAsset) -> Result<(), String> {
    if !valid_semver_triplet(&asset.compatibility.min_app_version) {
        return Err("asset min_app_version must be a numeric x.y.z version".into());
    }
    match asset.kind {
        UpdateAssetKind::ChimeraCheckpoint => {
            let Some(magic) = asset.compatibility.checkpoint_magic.as_deref() else {
                return Err("Chimera checkpoint requires checkpoint_magic".into());
            };
            if !matches!(
                magic,
                "KEIMKRN2"
                    | "KEIMKRN3"
                    | "KEIMKRN4"
                    | "KEIMKRN5"
                    | "KEIMKRN6"
                    | "KEIMKRN7"
                    | "KEIMKRN8"
            ) {
                return Err("unsupported KeimKern checkpoint magic".into());
            }
            if asset.compatibility.knowledge_pack_format.is_some() {
                return Err("checkpoint asset cannot declare a knowledge-pack format".into());
            }
        }
        UpdateAssetKind::PseudoAiKnowledgePack => {
            if asset.compatibility.knowledge_pack_format.as_deref() != Some(KNOWLEDGE_PACK_FORMAT) {
                return Err(
                    "Pseudo-AI pack requires the supported v1 knowledge-pack format".into(),
                );
            }
            if asset.compatibility.checkpoint_magic.is_some() {
                return Err("knowledge-pack asset cannot declare checkpoint magic".into());
            }
        }
    }
    Ok(())
}

pub fn app_version_compatible(minimum: &str, current: &str) -> bool {
    let (Some(minimum), Some(current)) =
        (parse_semver_triplet(minimum), parse_semver_triplet(current))
    else {
        return false;
    };
    current >= minimum
}

fn valid_semver_triplet(value: &str) -> bool {
    parse_semver_triplet(value).is_some()
}

fn parse_semver_triplet(value: &str) -> Option<(u64, u64, u64)> {
    let mut parts = value.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

pub fn decode_hex<const N: usize>(value: &str) -> Result<[u8; N], String> {
    if value.len() != N * 2 || !value.is_ascii() {
        return Err(format!(
            "expected exactly {} lowercase hexadecimal bytes",
            N
        ));
    }
    let mut out = [0u8; N];
    for (index, byte) in out.iter_mut().enumerate() {
        let high = hex_nibble(value.as_bytes()[index * 2])?;
        let low = hex_nibble(value.as_bytes()[index * 2 + 1])?;
        *byte = (high << 4) | low;
    }
    Ok(out)
}

fn hex_nibble(byte: u8) -> Result<u8, String> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        _ => Err("hexadecimal values must use lowercase 0-9a-f characters".into()),
    }
}

pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;

    fn test_catalog(now: u64) -> UpdateCatalog {
        UpdateCatalog {
            format: CATALOG_FORMAT.into(),
            version: 1,
            channel: "stable".into(),
            issued_at_unix: now,
            expires_at_unix: now + 24 * 60 * 60,
            assets: vec![UpdateAsset {
                id: "pseudo-ai-core".into(),
                kind: UpdateAssetKind::PseudoAiKnowledgePack,
                version: "1.2.0".into(),
                url: "https://github.com/example/repo/releases/download/v1/pseudo.json".into(),
                sha256: "a".repeat(64),
                size_bytes: 512,
                license: "CC-BY-4.0".into(),
                notes: "Reviewed contribution pack".into(),
                compatibility: AssetCompatibility {
                    min_app_version: "0.2.0".into(),
                    checkpoint_magic: None,
                    knowledge_pack_format: Some(KNOWLEDGE_PACK_FORMAT.into()),
                },
            }],
        }
    }

    #[test]
    fn signed_catalog_round_trip_and_payload_tampering_fail_closed() {
        let now = 1_800_000_000;
        let signing_key = SigningKey::from_bytes(&[7; 32]);
        let seed = encode_hex(&[7; 32]);
        let payload = serde_json::to_string(&test_catalog(now)).unwrap();
        let signed = sign_catalog_payload(&payload, &seed).unwrap();
        let keys = TrustedUpdateKeys::from_public_key_hex(&encode_hex(
            &signing_key.verifying_key().to_bytes(),
        ))
        .unwrap();
        let verified = verify_signed_catalog(&signed, &keys, now).unwrap();
        assert_eq!(verified.catalog, test_catalog(now));

        let tampered = signed.replace("Reviewed contribution pack", "modified contribution pack");
        assert!(verify_signed_catalog(&tampered, &keys, now).is_err());
    }

    #[test]
    fn signed_catalog_rejects_unknown_key_expiry_duplicate_ids_and_http_assets() {
        let now = 1_800_000_000;
        let seed = encode_hex(&[3; 32]);
        let key = SigningKey::from_bytes(&[3; 32]);
        let unrelated_key = SigningKey::from_bytes(&[4; 32]);
        let payload = serde_json::to_string(&test_catalog(now)).unwrap();
        let signed = sign_catalog_payload(&payload, &seed).unwrap();
        let wrong_keys = TrustedUpdateKeys::from_public_key_hex(&encode_hex(
            &unrelated_key.verifying_key().to_bytes(),
        ))
        .unwrap();
        assert!(verify_signed_catalog(&signed, &wrong_keys, now).is_err());
        let keys =
            TrustedUpdateKeys::from_public_key_hex(&encode_hex(&key.verifying_key().to_bytes()))
                .unwrap();
        assert!(verify_signed_catalog(&signed, &keys, now + 2 * 24 * 60 * 60).is_err());

        let mut bad = test_catalog(now);
        bad.assets[0].url = "http://updates.example.org/pack.json".into();
        assert!(validate_catalog(&bad, now).is_err());
        bad.assets[0] = bad.assets[0].clone();
        bad.assets.push(bad.assets[0].clone());
        assert!(validate_catalog(&bad, now).is_err());
    }

    #[test]
    fn compatibility_uses_numeric_versions_and_asset_type_fields() {
        assert!(app_version_compatible("0.2.0", "0.3.0"));
        assert!(!app_version_compatible("0.3.0", "0.2.9"));
        assert!(!app_version_compatible("0.2.0-beta", "0.3.0"));
        let mut checkpoint = test_catalog(1_800_000_000).assets.remove(0);
        checkpoint.kind = UpdateAssetKind::ChimeraCheckpoint;
        checkpoint.compatibility.knowledge_pack_format = None;
        checkpoint.compatibility.checkpoint_magic = Some("KEIMKRN8".into());
        checkpoint.size_bytes = 1024;
        checkpoint.license = "MIT".into();
        assert!(validate_asset(&checkpoint).is_ok());
        let mut unsupported_checkpoint = checkpoint;
        unsupported_checkpoint.compatibility.checkpoint_magic = Some("KEIMKRN9".into());
        assert!(validate_asset(&unsupported_checkpoint).is_err());

        let mut unsupported_pack = test_catalog(1_800_000_000).assets.remove(0);
        unsupported_pack.compatibility.knowledge_pack_format =
            Some("synthexis-pseudo-ai-knowledge-v2".into());
        assert!(validate_asset(&unsupported_pack).is_err());
    }

    #[test]
    fn signed_catalog_rejects_malformed_envelopes_and_payloads() {
        let now = 1_800_000_000;
        let seed = encode_hex(&[9; 32]);
        let key = SigningKey::from_bytes(&[9; 32]);
        let keys =
            TrustedUpdateKeys::from_public_key_hex(&encode_hex(&key.verifying_key().to_bytes()))
                .unwrap();
        assert!(verify_signed_catalog("not json", &keys, now).is_err());

        let malformed_payload = sign_catalog_payload("{", &seed).unwrap();
        assert!(verify_signed_catalog(&malformed_payload, &keys, now).is_err());

        let unknown_field_payload = r#"{"format":"synthexis-update-catalog-v1","version":1,"channel":"stable","issued_at_unix":1800000000,"expires_at_unix":1800003600,"assets":[],"unexpected":true}"#;
        let signed_unknown_field = sign_catalog_payload(unknown_field_payload, &seed).unwrap();
        assert!(verify_signed_catalog(&signed_unknown_field, &keys, now).is_err());
    }

    #[test]
    fn release_builder_ed25519_signature_matches_app_verifier() {
        let payload = r#"{"assets":[],"channel":"stable","expires_at_unix":1800086400,"format":"synthexis-update-catalog-v1","issued_at_unix":1800000000,"version":1}"#;
        let signed = serde_json::json!({
            "format": SIGNED_CATALOG_FORMAT,
            "key_id": "keimkern-ed25519-fe812c12f3ab4ce6ac5db69a",
            "payload_json": payload,
            "signature_hex": "744e42ce357c5d8a383b97949873fbf6a4424aedd81378160171e7880e433bc3219e5b71849df9600e7fca68342c8bb42ea8105f7545577007d999cd2adec600"
        })
        .to_string();
        let private_test_key = SigningKey::from_bytes(&[7; 32]);
        let trusted = TrustedUpdateKeys::from_public_key_hex(&encode_hex(
            &private_test_key.verifying_key().to_bytes(),
        ))
        .unwrap();
        let verified = verify_signed_catalog(&signed, &trusted, 1_800_000_000).unwrap();
        assert_eq!(verified.catalog.assets.len(), 0);
        assert_eq!(verified.catalog.channel, "stable");
    }
}
