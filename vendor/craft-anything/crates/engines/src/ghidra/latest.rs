//! Resolve the latest public Ghidra release from the official GitHub API, then validate the
//! release-tagged guide and archive before the installer downloads anything.
use crate::version::{Version, parse as parse_version};
use craft_anything_evidence::{ErrorCode, ToolError};
use serde_json::Value;

const RELEASE_API: &str = "https://api.github.com/repos/NationalSecurityAgency/ghidra/releases/latest";
const GUIDE_BASE: &str = "https://raw.githubusercontent.com/NationalSecurityAgency/ghidra";
const ASSET_BASE: &str = "https://github.com/NationalSecurityAgency/ghidra/releases/download";
const MAX_METADATA_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LatestRelease {
    pub(super) version: Version,
    pub(super) tag: String,
    pub(super) url: String,
    pub(super) sha256: String,
    pub(super) java_major: u32,
}

/// Fetch a small release record and its release-tagged Getting Started guide through the same
/// HTTPS-only, platform-verified client used by managed engine downloads.
pub(super) fn fetch_latest() -> Result<LatestRelease, ToolError> {
    let api_text = official_text(RELEASE_API)?;
    let api: Value = serde_json::from_str(&api_text).map_err(|_| invalid_metadata("GitHub returned malformed release JSON."))?;
    let tag = release_tag(&api)?;
    let guide_url = format!("{GUIDE_BASE}/{tag}/GhidraDocs/GettingStarted.md");
    let guide = official_text(&guide_url)?;
    parse_release(&api, &guide)
}

fn official_text(url: &str) -> Result<String, ToolError> {
    let mut bytes = Vec::new();
    crate::install::download_to(url, &mut bytes, MAX_METADATA_BYTES, None, &|_, _| {})?;
    String::from_utf8(bytes).map_err(|_| invalid_metadata("An official release document was not valid UTF-8."))
}

fn release_tag(api: &Value) -> Result<String, ToolError> {
    let tag = api.get("tag_name").and_then(Value::as_str).ok_or_else(|| invalid_metadata("The latest release has no tag name."))?;
    let raw_version = tag
        .strip_prefix("Ghidra_")
        .and_then(|s| s.strip_suffix("_build"))
        .ok_or_else(|| invalid_metadata("The latest release tag is not a public Ghidra build."))?;
    let version = parse_version(raw_version)
        .filter(|v| v.to_string() == raw_version)
        .ok_or_else(|| invalid_metadata("The latest release tag has an invalid version."))?;
    if version.0.is_empty() {
        return Err(invalid_metadata("The latest release tag has an empty version."));
    }
    Ok(tag.to_string())
}

fn parse_release(api: &Value, guide: &str) -> Result<LatestRelease, ToolError> {
    let tag = release_tag(api)?;
    if api.get("draft") != Some(&Value::Bool(false)) || api.get("prerelease") != Some(&Value::Bool(false)) {
        return Err(invalid_metadata("The latest Ghidra entry is not a published stable release."));
    }
    let raw_version =
        tag.strip_prefix("Ghidra_").and_then(|s| s.strip_suffix("_build")).ok_or_else(|| invalid_metadata("The latest release tag is malformed."))?;
    let version =
        parse_version(raw_version).filter(|v| v.to_string() == raw_version).ok_or_else(|| invalid_metadata("The latest release version could not be read."))?;
    let expected_name = api.get("name").and_then(Value::as_str).ok_or_else(|| invalid_metadata("The latest release has no display name."))?;
    if expected_name != format!("Ghidra {version}") {
        return Err(invalid_metadata("The release name does not match its tag."));
    }

    let assets = api.get("assets").and_then(Value::as_array).ok_or_else(|| invalid_metadata("The latest release has no asset list."))?;
    let prefix = format!("ghidra_{version}_PUBLIC_");
    let mut matches = assets.iter().filter(|asset| {
        asset
            .get("name")
            .and_then(Value::as_str)
            .and_then(|name| name.strip_prefix(&prefix))
            .and_then(|date| date.strip_suffix(".zip"))
            .is_some_and(|date| date.len() == 8 && date.bytes().all(|b| b.is_ascii_digit()))
    });
    let asset = matches.next().ok_or_else(|| invalid_metadata("The latest release has no correctly named public archive."))?;
    if matches.next().is_some() {
        return Err(invalid_metadata("The latest release has more than one candidate public archive."));
    }
    let name = asset.get("name").and_then(Value::as_str).ok_or_else(|| invalid_metadata("The public archive has no name."))?;
    let expected_url = format!("{ASSET_BASE}/{tag}/{name}");
    let url = asset.get("browser_download_url").and_then(Value::as_str).ok_or_else(|| invalid_metadata("The public archive has no download URL."))?;
    if url != expected_url {
        return Err(invalid_metadata("The public archive URL is not the exact official GitHub release asset."));
    }
    let digest = asset
        .get("digest")
        .and_then(Value::as_str)
        .and_then(|d| d.strip_prefix("sha256:"))
        .ok_or_else(|| invalid_metadata("The public archive has no published SHA-256 digest."))?;
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
        return Err(invalid_metadata("The published SHA-256 digest is malformed."));
    }
    if let Some(body_digest) = body_sha256(api.get("body").and_then(Value::as_str).unwrap_or(""))? {
        if body_digest != digest {
            return Err(invalid_metadata("The release body and asset SHA-256 digests disagree."));
        }
    }
    let java_major = minimum_java_major(guide).ok_or_else(|| invalid_metadata("The release-tagged guide does not state a readable 64-bit JDK minimum."))?;
    Ok(LatestRelease { version, tag, url: expected_url, sha256: digest.to_string(), java_major })
}

/// Extract the minimum JDK major only from the guide's Software subsection, not unrelated Java
/// notes elsewhere in the document.
fn minimum_java_major(markdown: &str) -> Option<u32> {
    let (_, after) = markdown.split_once("### Software")?;
    let section = after.split("\n### ").next().unwrap_or(after);
    section.lines().find_map(|line| {
        let line = line.trim().strip_prefix("* ").unwrap_or(line.trim());
        let rest = line.strip_prefix("Java ")?;
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if digits.is_empty() || !rest[digits.len()..].contains("64-bit Runtime and Development Kit (JDK)") {
            return None;
        }
        digits.parse().ok()
    })
}

/// If GitHub publishes the same SHA-256 in the release body, require it to agree with the
/// machine-readable asset digest. Some releases may omit the prose checksum, so the asset digest
/// remains authoritative.
fn body_sha256(body: &str) -> Result<Option<&str>, ToolError> {
    let Some((_, rest)) = body.split_once("SHA-256:") else {
        return Ok(None);
    };
    let value = rest.trim().trim_start_matches('`');
    let value = value.split(['`', ' ', '\r', '\n']).next().unwrap_or("");
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
        return Err(invalid_metadata("The release body contains a malformed SHA-256 checksum."));
    }
    Ok(Some(value))
}

fn invalid_metadata(message: &str) -> ToolError {
    ToolError::new(ErrorCode::GarbledOutput, format!("The official latest Ghidra release could not be verified: {message}"))
        .with_remediation("Try again later, or install Ghidra from the official release page in Settings → Engines.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SHA: &str = "2c2cd776db3c1f6a097ba418922378ac3649cadd5e844a6f5f088ae628a7be67";
    const GUIDE: &str =
        "# Getting Started\n### Minimum Requirements\n### Software\n* Java 25 64-bit Runtime and Development Kit (JDK)\n### Installing Ghidra\n";

    fn api() -> Value {
        json!({
            "tag_name": "Ghidra_12.2_build",
            "name": "Ghidra 12.2",
            "draft": false,
            "prerelease": false,
            "body": format!("* SHA-256: `{SHA}`"),
            "assets": [{
                "name": "ghidra_12.2_PUBLIC_20261016.zip",
                "digest": format!("sha256:{SHA}"),
                "browser_download_url": "https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_12.2_build/ghidra_12.2_PUBLIC_20261016.zip"
            }]
        })
    }

    #[test]
    fn accepts_only_the_official_stable_archive_and_tagged_java_floor() {
        let release = parse_release(&api(), GUIDE).unwrap();
        assert_eq!(release.version.to_string(), "12.2");
        assert_eq!(release.tag, "Ghidra_12.2_build");
        assert_eq!(release.java_major, 25);
        assert_eq!(release.sha256, SHA);
        assert_eq!(release.url, "https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_12.2_build/ghidra_12.2_PUBLIC_20261016.zip");
    }

    #[test]
    fn rejects_tag_url_digest_and_guide_mismatches() {
        let mut bad = api();
        bad["tag_name"] = json!("Ghidra_12.2_build/other");
        assert!(parse_release(&bad, GUIDE).is_err());

        let mut bad = api();
        bad["assets"][0]["browser_download_url"] = json!("https://evil.example/ghidra.zip");
        assert!(parse_release(&bad, GUIDE).is_err());

        let mut bad = api();
        bad["assets"][0]["digest"] = json!("sha256:abcd");
        assert!(parse_release(&bad, GUIDE).is_err());

        let mut bad = api();
        bad["body"] = json!("SHA-256: `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`");
        assert!(parse_release(&bad, GUIDE).is_err());

        assert!(parse_release(&api(), "### Software\n* Java runtime (JDK)\n").is_err());
    }

    #[test]
    fn refuses_draft_prerelease_and_noncanonical_tag_versions() {
        let mut bad = api();
        bad["draft"] = json!(true);
        assert!(parse_release(&bad, GUIDE).is_err());
        let mut bad = api();
        bad["prerelease"] = json!(true);
        assert!(parse_release(&bad, GUIDE).is_err());
        let mut bad = api();
        bad["tag_name"] = json!("Ghidra_012.2_build");
        assert!(parse_release(&bad, GUIDE).is_err());
    }
}
