//! Read-only, evidence-bound feasibility preflight for artifact rebuild routes.
//! This module is intentionally not registered here; its caller owns registration.
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_evidence::{ErrorCode, ToolError};
use craft_anything_platform::which;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
};

const FILE_LIMIT: u64 = 512 * 1024 * 1024;
const TREE_LIMIT: u64 = 512 * 1024 * 1024;
const FILE_COUNT_LIMIT: usize = 20_000;
const META: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain",
    "rust-toolchain.toml",
    "Makefile",
    "build.ninja",
    "CMakeLists.txt",
    "CMakeCache.txt",
    "project.yml",
    "apktool.yml",
    "AndroidManifest.xml",
    ".cargo/config",
    ".cargo/config.toml",
    "flake.nix",
    "flake.lock",
];

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FeasibilityParams {
    /// Listed Harness project folder.
    pub project: PathBuf,
    /// Project-relative artifact file or extracted source/workflow directory.
    pub source: PathBuf,
}
pub const TOOL: &str = "artifact_rebuild_feasibility";

pub fn specs() -> Vec<ToolSpec> {
    vec![ToolSpec {
        id: TOOL,
        title: "Assess artifact rebuild feasibility",
        summary: "Read-only bounded fingerprint and conservative route preflight for a listed project artifact. Reports evidence, installed tools, confidence, and blockers; never executes builders or modifies files. Ghidra pseudocode is not source.",
        beginner: "Check what evidence and tools are actually available before rebuilding an artifact.",
        toolset: Toolset::Projects,
        effects: Effects::READ_ONLY,
        requires: Requires::Ghidra,
        input_schema: schema_of::<FeasibilityParams>,
        run: assess,
    }]
}

fn safe_rel(p: &Path) -> bool {
    !p.as_os_str().is_empty() && p.components().all(|c| matches!(c, Component::Normal(_)))
}
fn checked_path(root: &Path, rel: &Path) -> Result<PathBuf, ToolError> {
    if !safe_rel(rel) {
        return Err(ToolError::invalid("Path must be project-relative and contain no parent, root, or prefix component."));
    }
    let mut cur = root.to_path_buf();
    for c in rel.components() {
        cur.push(c);
        let m = fs::symlink_metadata(&cur).map_err(|e| ToolError::io(cur.display(), e))?;
        if m.file_type().is_symlink() {
            return Err(ToolError::invalid("Symlink paths are not accepted."));
        }
    }
    let canon = cur.canonicalize().map_err(|e| ToolError::io(cur.display(), e))?;
    if !canon.starts_with(root) {
        return Err(ToolError::invalid("Input must remain inside the listed project."));
    }
    Ok(canon)
}
fn sha_file(path: &Path) -> Result<(String, u64), ToolError> {
    let m = fs::symlink_metadata(path).map_err(|e| ToolError::io(path.display(), e))?;
    if m.file_type().is_symlink() || !m.is_file() || m.len() > FILE_LIMIT {
        return Err(ToolError::new(ErrorCode::OverLimit, "Evidence must be a regular non-symlink file no larger than 512 MiB."));
    }
    let mut f = fs::File::open(path).map_err(|e| ToolError::io(path.display(), e))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    let mut size = 0u64;
    loop {
        let n = f.read(&mut buf).map_err(|e| ToolError::io(path.display(), e))?;
        if n == 0 {
            break;
        }
        size = size.saturating_add(n as u64);
        if size > FILE_LIMIT {
            return Err(ToolError::new(ErrorCode::OverLimit, "File grew beyond 512 MiB."));
        }
        h.update(&buf[..n]);
    }
    Ok((format!("{:x}", h.finalize()), size))
}
fn fingerprint(path: &Path) -> Result<(String, u64, usize), ToolError> {
    if path.is_file() {
        let (h, n) = sha_file(path)?;
        return Ok((h, n, 1));
    }
    let mut paths = Vec::new();
    let mut dirs = vec![path.to_path_buf()];
    let mut bytes = 0u64;
    while let Some(d) = dirs.pop() {
        for e in fs::read_dir(&d).map_err(|e| ToolError::io(d.display(), e))? {
            let e = e.map_err(|e| ToolError::io(d.display(), e))?;
            let p = e.path();
            let m = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
            if m.file_type().is_symlink() {
                return Err(ToolError::invalid("Input trees containing symlinks are unsupported."));
            }
            if m.is_dir() {
                dirs.push(p)
            } else if m.is_file() {
                bytes = bytes.saturating_add(m.len());
                if bytes > TREE_LIMIT {
                    return Err(ToolError::new(ErrorCode::OverLimit, "Input tree exceeds 512 MiB."));
                }
                paths.push(p);
                if paths.len() > FILE_COUNT_LIMIT {
                    return Err(ToolError::new(ErrorCode::OverLimit, "Input tree exceeds 20,000 files."));
                }
            }
        }
    }
    paths.sort();
    let mut h = Sha256::new();
    for p in &paths {
        let rel = p.strip_prefix(path).unwrap().to_string_lossy().replace('\\', "/");
        let (digest, n) = sha_file(p)?;
        h.update((rel.len() as u64).to_le_bytes());
        h.update(rel.as_bytes());
        h.update(digest.as_bytes());
        h.update(n.to_le_bytes());
    }
    Ok((format!("{:x}", h.finalize()), bytes, paths.len()))
}
fn rel(root: &Path, p: &Path) -> String {
    p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/")
}
fn exists_regular(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok_and(|m| m.is_file() && !m.file_type().is_symlink())
}
fn rust_source(dir: &Path) -> bool {
    fn walk(d: &Path, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        let Ok(es) = fs::read_dir(d) else { return false };
        for e in es.flatten() {
            let p = e.path();
            if p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                continue;
            }
            if exists_regular(&p) && p.extension().is_some_and(|x| x == "rs") {
                return true;
            }
            if p.is_dir() && !p.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(true) && walk(&p, depth + 1) {
                return true;
            }
        }
        false
    }
    walk(dir, 0)
}
fn artifact_format(p: &Path) -> Value {
    if p.is_dir() {
        return json!({"format":"directory_tree","confidence":"high","basis":"directory, not a recognized binary header"});
    }
    let mut b = [0u8; 8];
    let n = fs::File::open(p).and_then(|mut f| f.read(&mut b)).unwrap_or(0);
    let (format, confidence, basis) = if n >= 4 && &b[..4] == b"\x7fELF" {
        ("ELF", "high", "ELF magic")
    } else if n >= 4 && &b[..4] == b"PK\x03\x04" {
        ("ZIP_or_APK", "medium", "ZIP local-file header; APK identity not established")
    } else if n >= 4 && (&b[..4] == b"hsqs" || &b[..4] == b"sqsh") {
        ("SquashFS", "high", "SquashFS superblock magic")
    } else if n >= 4 && &b[..4] == b"EROFS" {
        ("EROFS_candidate", "low", "possible EROFS leading bytes; header position/validity not checked")
    } else if n >= 4 && &b[..4] == b"\x28\xb5\x2f\xfd" {
        ("Zstandard_stream", "high", "Zstandard frame magic")
    } else if n >= 4 && &b[..4] == b"\x04\x22\x4d\x18" {
        ("LZ4_frame", "high", "LZ4 frame magic")
    } else {
        ("unknown", "low", "no recognized magic in first four bytes")
    };
    json!({"format":format,"confidence":confidence,"basis":basis})
}
fn evidence(root: &Path, path: &Path) -> Result<Value, ToolError> {
    let (h, size, count) = fingerprint(path)?;
    Ok(
        json!({"path":rel(root,path),"sha256":h,"size_bytes":size,"file_count":count,"provenance":"SHA-256 of bounded file bytes, or sorted relative paths plus per-file SHA-256 and lengths for a tree"}),
    )
}
fn assess(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: FeasibilityParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    let root = ws.root.canonicalize().map_err(|e| ToolError::io(ws.root.display(), e))?;
    let src = checked_path(&root, &p.source)?;
    let mut ev = vec![evidence(&root, &src)?];
    let meta_root = if src.is_dir() { src.as_path() } else { src.parent().unwrap_or(&root) };
    let mut metadata = Vec::new();
    for name in META {
        let f = meta_root.join(name);
        if exists_regular(&f) {
            let e = evidence(&root, &f)?;
            metadata.push(e.clone());
            ev.push(e)
        }
    }
    let tool_names = [
        "cargo",
        "rustc",
        "apktool",
        "aapt",
        "apkanalyzer",
        "mksquashfs",
        "mkfs.erofs",
        "nm",
        "readelf",
        "objcopy",
        "llvm-nm",
        "llvm-readelf",
        "llvm-objcopy",
        "apksigner",
        "jarsigner",
        "zipalign",
        "abidw",
        "abidiff",
        "abi-dumper",
        "abi-compliance-checker",
    ];
    let tools: Vec<Value> = tool_names.iter().filter_map(|n| which::which(n).map(|p| json!({"name":n,"path":p}))).collect();
    let has = |n: &str| tools.iter().any(|t| t["name"] == n);
    let is_tree = src.is_dir();
    let cargo_meta = is_tree
        && exists_regular(&src.join("Cargo.toml"))
        && exists_regular(&src.join("Cargo.lock"))
        && (exists_regular(&src.join("rust-toolchain")) || exists_regular(&src.join("rust-toolchain.toml")));
    let exact = cargo_meta && rust_source(&src) && has("cargo");
    let apk = is_tree && exists_regular(&src.join("apktool.yml")) && exists_regular(&src.join("AndroidManifest.xml")) && has("apktool");
    let fsroute = is_tree && !exists_regular(&src.join("apktool.yml")) && (has("mksquashfs") || has("mkfs.erofs"));
    let elf = !is_tree && artifact_format(&src)["format"] == "ELF";
    let elf_hash = if elf { Some(evidence(&root, &src)?) } else { None };
    let sym = has("nm") || has("llvm-nm");
    let patch = elf && elf_hash.is_some() && sym && (has("objcopy") || has("llvm-objcopy"));
    let mut routes = Vec::new();
    let blockers_common = vec!["No build/repack was executed; route feasibility is not correctness or reproducibility proof.".to_string()];
    let mut add = |id: &str, available: bool, confidence: &str, mut blockers: Vec<String>| {
        if available {
            blockers.extend(blockers_common.clone())
        }
        routes.push(json!({"route":id,"feasible":available,"confidence":if available{confidence}else{"none"},"blockers":blockers}))
    };
    let mut b = Vec::new();
    if !cargo_meta {
        b.push("Exact original Cargo.toml, Cargo.lock, and rust-toolchain/rust-toolchain.toml metadata are missing.".into())
    }
    if cargo_meta && !rust_source(&src) {
        b.push("Real Rust source is missing; Ghidra pseudocode does not qualify.".into())
    }
    if !has("cargo") {
        b.push("cargo is not installed.".into())
    }
    b.extend([
        "Signing/release credentials and signature verification are not assessed or performed.".into(),
        "Full target ABI compatibility and emulator/device smoke testing remain required.".into(),
    ]);
    add("exact_source_cargo_build", exact, "high", b);
    let mut b = Vec::new();
    if !is_tree || !exists_regular(&src.join("apktool.yml")) || !exists_regular(&src.join("AndroidManifest.xml")) {
        b.push("Decoded apktool project metadata (apktool.yml and AndroidManifest.xml) is missing.".into())
    }
    if !has("apktool") {
        b.push("apktool is not installed.".into())
    }
    b.extend([
        "Output would be unsigned; signing and signature verification remain required where applicable. Installed signer availability is inventory only, not a key/signature safety check.".into(),
        "No network-isolated execution boundary is provided; build scripts and repacker plugins could access the network.".into(),
        "Reference-output reproducibility comparison is not available in this route; fingerprints are evidence only.".into(),
        "Full ABI/device or emulator smoke testing is not established.".into(),
    ]);
    add("decoded_apk_repack", apk, "high", b);
    let mut b = Vec::new();
    if !is_tree {
        b.push("An extracted filesystem tree is missing.".into())
    }
    if !has("mksquashfs") && !has("mkfs.erofs") {
        b.push("Neither mksquashfs nor mkfs.erofs is installed.".into())
    }
    b.extend([
        "Original image metadata/format parameters may be missing; filesystem equivalence is not established.".into(),
        "Signing, signature verification, and full ABI/emulator smoke checks may still be needed by the consuming system.".into(),
    ]);
    add("filesystem_image_repack", fsroute, "medium", b);
    let mut b = Vec::new();
    if !elf {
        b.push("Input is not identified as an ELF file from its magic.".into())
    }
    if !sym {
        b.push("nm or llvm-nm is not installed.".into())
    }
    if !has("objcopy") && !has("llvm-objcopy") {
        b.push("objcopy or llvm-objcopy is not installed.".into())
    }
    b.extend([
        "Original source and symbol/build metadata are not established; a binary patch is not a source rebuild.".into(),
        "Patch location, ABI behavior, full smoke/emulator tests, and any signature verification require independent validation.".into(),
    ]);
    add("narrow_elf_byte_patch", patch, "low", b);
    let format = artifact_format(&src);
    Ok(ToolOutput::Value(
        json!({"status":"preflight_complete","project":root,"source":ev.first(),"artifact_format":format,"evidence":ev,"metadata_evidence":metadata,"installed_relevant_tools":tools,"routes":routes,"claims_ghidra_pseudocode_as_source":false,"execution_performed":false,"filesystem_mutation_performed":false,"apk_signing_tools_detected_only":tools.iter().filter(|t| ["apksigner","jarsigner","zipalign"].contains(&t["name"].as_str().unwrap_or(""))).collect::<Vec<_>>(),"abi_diff_tools_detected_only":tools.iter().filter(|t| ["abidw","abidiff","abi-dumper","abi-compliance-checker"].contains(&t["name"].as_str().unwrap_or(""))).collect::<Vec<_>>(),"interpretation":"Availability means only that minimum local evidence and tools were observed; it is not a guarantee of successful build, semantic equivalence, ABI compatibility, signing, or valid signatures. No network isolation or reference-output reproducibility comparison is provided."}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn traversal_and_symlink_rejected() {
        let t = tempfile::tempdir().unwrap();
        fs::create_dir(t.path().join("ok")).unwrap();
        assert!(checked_path(t.path(), Path::new("../escape")).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(t.path().join("ok"), t.path().join("link")).unwrap();
            assert!(checked_path(t.path(), Path::new("link")).is_err());
        }
    }
    #[test]
    fn fingerprints_stable_and_change_on_metadata() {
        let t = tempfile::tempdir().unwrap();
        let d = t.path().join("src");
        fs::create_dir(&d).unwrap();
        fs::write(d.join("Cargo.toml"), "first").unwrap();
        let a = fingerprint(&d).unwrap();
        assert_eq!(a, fingerprint(&d).unwrap());
        fs::write(d.join("Cargo.toml"), "second").unwrap();
        assert_ne!(a.0, fingerprint(&d).unwrap().0);
    }
    #[test]
    fn magic_detection_is_conservative() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a");
        fs::write(&p, b"\x7fELF\x02\x01\x01\0").unwrap();
        assert_eq!(artifact_format(&p)["format"], "ELF");
        fs::write(&p, b"PK\x03\x04xxxx").unwrap();
        assert_eq!(artifact_format(&p)["format"], "ZIP_or_APK");
        assert_eq!(artifact_format(&p)["confidence"], "medium");
        fs::write(&p, b"data").unwrap();
        assert_eq!(artifact_format(&p)["format"], "unknown");
    }
    #[test]
    fn route_evidence_requires_source_and_metadata() {
        let t = tempfile::tempdir().unwrap();
        let d = t.path();
        fs::write(d.join("Cargo.toml"), "manifest").unwrap();
        fs::write(d.join("Cargo.lock"), "").unwrap();
        fs::write(d.join("rust-toolchain.toml"), "[toolchain]").unwrap();
        assert!(!rust_source(d));
        fs::write(d.join("ghidra_pseudocode.txt"), "int main(){}").unwrap();
        assert!(!rust_source(d));
        fs::write(d.join("main.rs"), "fn main(){}").unwrap();
        assert!(rust_source(d));
    }
}
