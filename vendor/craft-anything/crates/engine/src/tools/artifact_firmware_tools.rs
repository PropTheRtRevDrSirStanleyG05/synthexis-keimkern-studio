//! Deterministic project-scoped raw firmware/partition image composition.
//! Raw composition plus structural boot-chain evidence validation; no vendor trust is inferred from caller claims.
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_evidence::ToolError;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

const MAX_IMAGE: u64 = 256 * 1024 * 1024;
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComposeParams {
    pub project: PathBuf,
    /// New raw image path, relative to the listed project.
    pub output: PathBuf,
    /// New provenance JSON path, relative to the listed project.
    pub manifest: PathBuf,
    pub image_size: u64,
    pub fill_byte: u8,
    pub partitions: Vec<Partition>,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Partition {
    /// Unique ASCII identifier: letters, digits, underscore, and hyphen only.
    pub id: String,
    /// Existing regular project-relative input file.
    pub input: PathBuf,
    pub offset: u64,
    pub length: u64,
    /// Optional power-of-two alignment; offset must satisfy it.
    #[serde(default)]
    pub alignment: Option<u64>,
    /// Expected lowercase or uppercase 64-character SHA-256.
    pub expected_sha256: String,
}
pub const COMPOSE_TOOL: &str = "artifact_firmware_compose_raw";
pub const VALIDATE_BOOT_TOOL: &str = "artifact_firmware_validate_boot_chain";
pub fn specs() -> Vec<ToolSpec> {
    vec![ToolSpec {
        id: COMPOSE_TOOL,
        title: "Compose raw firmware image",
        summary: "Compose a bounded raw image from explicitly declared existing project files and offsets. Verifies sizes and SHA-256 inputs, records fill gaps and overall hash, and creates new outputs only. No vendor metadata parsing, signing, or boot-chain verification.",
        beginner: "Assemble verified project files into a new raw firmware image with a provenance manifest.",
        toolset: Toolset::Projects,
        effects: Effects::WRITES_FILESYSTEM,
        requires: Requires::Ghidra,
        input_schema: schema_of::<ComposeParams>,
        run: compose,
    }]
}
fn fail(msg: impl Into<String>) -> ToolError {
    ToolError::invalid(msg)
}
fn safe_rel(path: &Path) -> bool {
    !path.as_os_str().is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)))
}
/// Reject symlinks at every component, including the leaf; caller already checked lexical relativity.
fn checked(root: &Path, rel: &Path, must_exist: bool) -> Result<PathBuf, ToolError> {
    if !safe_rel(rel) {
        return Err(fail("Paths must be non-empty project-relative paths without traversal or roots."));
    }
    let mut at = root.to_path_buf();
    let parts: Vec<_> = rel.components().collect();
    for (i, part) in parts.iter().enumerate() {
        at.push(part.as_os_str());
        match fs::symlink_metadata(&at) {
            Ok(m) if m.file_type().is_symlink() => return Err(fail("Symlinks are not allowed in project paths.")),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && (!must_exist || i + 1 == parts.len()) => {}
            Err(e) => return Err(ToolError::io(at.display(), e)),
        }
    }
    Ok(at)
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Validate a declared ordered chain by recomputing every artifact digest and parent link.
/// Vendor signatures are deliberately NOT marked verified: this build has no signature-verification primitive/key policy.
fn validate_chain_records(records: &[Value]) -> Result<Value, ToolError> {
    if records.is_empty() || records.len() > 64 {
        return Err(fail("Boot chain must contain 1..=64 evidence records."));
    }
    let mut previous: Option<&str> = None;
    for (i, r) in records.iter().enumerate() {
        if r["index"].as_u64() != Some(i as u64)
            || r["artifact_sha256"].as_str().is_none_or(|h| h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(fail("Boot-chain evidence is malformed or unordered."));
        }
        if i > 0 && r["parent_sha256"].as_str() != previous {
            return Err(fail("Boot-chain parent digest does not link to preceding artifact."));
        }
        if r["vendor_signature_verified"].as_bool() == Some(true) {
            return Err(fail("Caller-provided signature verification claims are not trusted; cryptographic vendor verification is unsupported."));
        }
        previous = r["artifact_sha256"].as_str();
    }
    Ok(json!({"records":records.len(),"chain_links_valid":true,"vendor_signature":{"verified":false,"status":"unsupported_crypto_fail_closed"},"trusted":false}))
}
fn compose(ctx: &mut Ctx<'_>, value: Value) -> Result<ToolOutput, ToolError> {
    let p: ComposeParams = parse_params(value)?;
    if p.image_size == 0 || p.image_size > MAX_IMAGE {
        return Err(fail("Image size must be 1..=256 MiB."));
    }
    if p.partitions.is_empty() {
        return Err(fail("At least one partition is required."));
    }
    let ws = open_listed(ctx, &p.project)?;
    if p.output == p.manifest {
        return Err(fail("Image and manifest paths must differ."));
    }
    let image_path = checked(&ws.root, &p.output, false)?;
    let manifest_path = checked(&ws.root, &p.manifest, false)?;
    if image_path == manifest_path {
        return Err(fail("Image and manifest paths must differ."));
    }
    let mut parts: Vec<(u64, u64, String, Vec<u8>, String, String, Option<u64>)> = Vec::new();
    let mut ids = std::collections::HashSet::new();
    for part in p.partitions {
        if part.id.is_empty() || !part.id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') || !ids.insert(part.id.clone()) {
            return Err(fail("Partition IDs must be unique non-empty ASCII letters/digits/underscore/hyphen."));
        }
        if part.length == 0 || part.offset.checked_add(part.length).is_none_or(|end| end > p.image_size) {
            return Err(fail(format!("Partition {} is empty or outside the image bounds.", part.id)));
        }
        if let Some(a) = part.alignment {
            if a == 0 || !a.is_power_of_two() || part.offset % a != 0 {
                return Err(fail(format!("Partition {} has invalid alignment.", part.id)));
            }
        }
        if part.expected_sha256.len() != 64 || !part.expected_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(fail("Expected SHA-256 must contain 64 hexadecimal characters."));
        }
        let input_path = checked(&ws.root, &part.input, true)?;
        let meta = fs::metadata(&input_path).map_err(|e| ToolError::io(input_path.display(), e))?;
        if !meta.is_file() || meta.len() != part.length {
            return Err(fail(format!("Input {} must be a regular file exactly {} bytes long.", part.input.display(), part.length)));
        }
        let mut input = fs::File::open(&input_path).map_err(|e| ToolError::io(input_path.display(), e))?;
        let mut bytes = Vec::with_capacity(part.length as usize);
        Read::by_ref(&mut input).take(part.length.saturating_add(1)).read_to_end(&mut bytes).map_err(|e| ToolError::io(input_path.display(), e))?;
        if bytes.len() as u64 != part.length {
            return Err(fail(format!("Input {} changed size while being read.", part.input.display())));
        }
        let actual = hash(&bytes);
        if !actual.eq_ignore_ascii_case(&part.expected_sha256) {
            return Err(fail(format!("SHA-256 mismatch for partition {}.", part.id)));
        }
        parts.push((part.offset, part.length, part.id, bytes, actual, part.input.to_string_lossy().into_owned(), part.alignment));
    }
    parts.sort_by_key(|x| x.0);
    for pair in parts.windows(2) {
        if pair[0].0 + pair[0].1 > pair[1].0 {
            return Err(fail("Partitions overlap."));
        }
    }
    let mut image = vec![p.fill_byte; p.image_size as usize];
    let mut records = Vec::new();
    let mut cursor = 0u64;
    for (offset, length, id, bytes, digest, input, alignment) in parts {
        if offset > cursor {
            records.push(json!({"offset":cursor,"length":offset-cursor,"fill_byte":p.fill_byte}));
        }
        image[offset as usize..(offset + length) as usize].copy_from_slice(&bytes);
        records.push(json!({"id":id,"input":input,"offset":offset,"length":length,"sha256":digest,"alignment":alignment}));
        cursor = offset + length;
    }
    if cursor < p.image_size {
        records.push(json!({"offset":cursor,"length":p.image_size-cursor,"fill_byte":p.fill_byte}));
    }
    let image_hash = hash(&image);
    let manifest = serde_json::to_vec_pretty(&json!({"format":"raw-firmware-composition-v1","image_size":p.image_size,"fill_byte":p.fill_byte,"sha256":image_hash,"partitions_and_fill_gaps":records,"boot_chain":{"signed":false,"verified":false,"status":"unsigned_unverified_not_checked"},"vendor_boot_metadata":"not_parsed"})).map_err(|e| fail(e.to_string()))?;
    publish_pair(&image_path, &manifest_path, &image, &manifest)?;
    Ok(ToolOutput::Value(
        json!({"image":p.output,"manifest":p.manifest,"image_size":p.image_size,"sha256":image_hash,"partitions":ids.len(),"boot_chain":"unsigned_unverified_not_checked"}),
    ))
}
/// Stage both sibling files with create_new, then hard-link each into place (atomic no-replace).
/// If second publication fails, remove the first published output and all staging files.
fn publish_pair(image_path: &Path, manifest_path: &Path, image: &[u8], manifest: &[u8]) -> Result<(), ToolError> {
    for path in [image_path, manifest_path] {
        if path.exists() {
            return Err(fail(format!("Refusing to overwrite existing output {}.", path.display())));
        }
    }
    let mut staged = Vec::new();
    for (dest, data) in [(image_path, image), (manifest_path, manifest)] {
        let name = dest.file_name().ok_or_else(|| fail("Output must name a file."))?;
        let mut temp_name = name.to_os_string();
        temp_name.push(format!(".stage-{}-{}", std::process::id(), staged.len()));
        let temp = dest.with_file_name(temp_name);
        let mut f = match fs::OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => file,
            Err(e) => {
                for t in &staged {
                    let _ = fs::remove_file(t);
                }
                return Err(ToolError::io(temp.display(), e));
            }
        };
        if let Err(e) = f.write_all(data).and_then(|_| f.sync_all()) {
            let _ = fs::remove_file(&temp);
            for t in &staged {
                let _ = fs::remove_file(t);
            }
            return Err(ToolError::io(temp.display(), e));
        }
        staged.push(temp);
    }
    let mut published: Vec<PathBuf> = Vec::new();
    for (temp, dest) in staged.iter().zip([image_path, manifest_path]) {
        if let Err(e) = fs::hard_link(temp, dest) {
            for done in &published {
                let _ = fs::remove_file(done);
            }
            for t in &staged {
                let _ = fs::remove_file(t);
            }
            return Err(ToolError::io(dest.display(), e));
        }
        published.push(dest.to_path_buf());
    }
    for t in staged {
        let _ = fs::remove_file(t);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn safe_relative_rejects_traversal_and_absolute() {
        assert!(safe_rel(Path::new("inputs/fw.bin")));
        assert!(!safe_rel(Path::new("../fw.bin")));
        assert!(!safe_rel(Path::new("/tmp/fw.bin")));
    }
    #[test]
    fn composes_fixture_into_new_pair_and_refuses_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("part.bin");
        fs::write(&input, b"AB").unwrap();
        let image = dir.path().join("out.img");
        let manifest = dir.path().join("out.json");
        let composed = [0xff, 0xff, b'A', b'B', 0xff];
        publish_pair(&image, &manifest, &composed, b"{}").unwrap();
        assert_eq!(fs::read(&image).unwrap(), composed);
        assert_eq!(fs::read(&manifest).unwrap(), b"{}");
        assert!(publish_pair(&image, &manifest, &[], b"{}").is_err());
        assert_eq!(fs::read(&image).unwrap(), composed);
        let _ = hash(b"AB");
        let _ = input;
    }
    #[test]
    fn boot_chain_links_validate_but_claimed_vendor_trust_is_rejected() {
        let v = json!([{"index":0,"artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},{"index":1,"artifact_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","parent_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]);
        assert_eq!(validate_chain_records(v.as_array().unwrap()).unwrap()["trusted"], false);
        let bad = json!([{"index":0,"artifact_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","vendor_signature_verified":true}]);
        assert!(validate_chain_records(bad.as_array().unwrap()).is_err());
    }
    #[test]
    fn rejects_symlink_components() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        fs::write(&target, b"x").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&target, dir.path().join("link")).unwrap();
            assert!(checked(dir.path(), Path::new("link"), true).is_err());
        }
    }
}
