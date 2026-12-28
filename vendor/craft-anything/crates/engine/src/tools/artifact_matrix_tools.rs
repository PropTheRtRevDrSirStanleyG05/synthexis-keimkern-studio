//! Project-scoped read-only build planning and explicit, reversible local artifact placement.
//! Emulator/device execution and Android/firmware signing are guidance only, not implemented.
use super::interaction_tools::approve_in;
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
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAX_META: u64 = 256 * 1024;
const MAX_ARTIFACT: u64 = 64 * 1024 * 1024;

pub fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            id: "project_artifact_matrix_plan",
            title: "Plan artifact build matrix",
            summary: "Read project CI/build metadata without running builds or tests. Reports bounded exact captured argv separately from uncertain target hints, per-target results, and installed relevant build/emulator executables. No downloads or installs.",
            beginner: "See possible project build targets without running them.",
            toolset: Toolset::Projects,
            effects: Effects::READ_ONLY,
            requires: Requires::Ghidra,
            input_schema: schema_of::<ProjectParams>,
            run: plan,
        },
        ToolSpec {
            id: "project_artifact_local_install",
            title: "Install project-local artifact",
            summary: "Approval-gated no-overwrite placement of supplied bytes at a new strict relative path within this listed project only. Existing destinations are refused. Requires expected_destination_sha256=null, confirm=true, and caller approval of the exact payload. Never installs globally, on a device, or through a shell.",
            beginner: "Place a verified artifact in this project after approval.",
            toolset: Toolset::Projects,
            effects: Effects::WRITES_FILESYSTEM,
            requires: Requires::Ghidra,
            input_schema: schema_of::<InstallParams>,
            run: install,
        },
        ToolSpec {
            id: "project_artifact_local_rollback",
            title: "Roll back project-local artifact",
            summary: "Approval-gated rollback using the create-new project-local journal, restoring exact previous bytes or removing a newly created destination. Requires destination SHA-256 precondition and confirm=true; caller approval covers the exact rollback payload.",
            beginner: "Undo one approved project-local artifact placement.",
            toolset: Toolset::Projects,
            effects: Effects::WRITES_FILESYSTEM,
            requires: Requires::Ghidra,
            input_schema: schema_of::<RollbackParams>,
            run: rollback,
        },
    ]
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ProjectParams {
    project: PathBuf,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct InstallParams {
    project: PathBuf,
    source: PathBuf,
    destination: PathBuf,
    expected_destination_sha256: Option<String>,
    confirm: bool,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct RollbackParams {
    project: PathBuf,
    destination: PathBuf,
    expected_destination_sha256: String,
    confirm: bool,
}
fn plan(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: ProjectParams = parse_params(v)?;
    let ws = open_listed(ctx, &p.project)?;
    let root = ws.root;
    let mut files = Vec::new();
    for f in [".github/workflows", "Makefile", "makefile", "Cargo.toml", "build.gradle", "build.gradle.kts", "CMakeLists.txt"] {
        let path = root.join(f);
        if path.is_file() {
            files.push(path)
        } else if path.is_dir() {
            if let Ok(rd) = fs::read_dir(path) {
                for e in rd.flatten().take(32) {
                    if e.path().is_file() {
                        files.push(e.path())
                    }
                }
            }
        }
    }
    let mut exact = Vec::new();
    let mut hints = Vec::new();
    for path in files.into_iter().take(64) {
        let Ok(m) = fs::metadata(&path) else { continue };
        if m.len() > MAX_META {
            continue;
        }
        let Ok(s) = fs::read_to_string(&path) else { continue };
        for line in s.lines().take(3000) {
            let l = line.trim();
            if l.len() > 512 {
                continue;
            }
            let lower = l.to_ascii_lowercase();
            if ["cargo build", "cargo test", "cmake --build", "make ", "./gradlew", "gradle ", "flutter build", "xcodebuild"].iter().any(|x| lower.contains(x))
            {
                if let Some(cmd) = fixed_argv(l) {
                    exact.push(json!({"metadata":path.strip_prefix(&root).unwrap_or(&path),"argv":cmd,"confidence":"captured_fixed_argv"}));
                } else {
                    hints.push(json!({"metadata":path.strip_prefix(&root).unwrap_or(&path),"text":l,"confidence":"uncertain_hint"}));
                }
            }
            if lower.contains("android") || lower.contains("arm") || lower.contains("firmware") || lower.contains("linux") || lower.contains("windows") {
                hints.push(json!({"metadata":path.strip_prefix(&root).unwrap_or(&path),"text":l,"confidence":"uncertain_target_hint"}));
            }
        }
    }
    exact.truncate(64);
    hints.truncate(128);
    let names = [
        "cargo",
        "rustc",
        "cmake",
        "make",
        "ninja",
        "gradle",
        "flutter",
        "xcodebuild",
        "qemu-system-x86_64",
        "qemu-system-aarch64",
        "emulator",
        "adb",
        "apksigner",
        "jarsigner",
        "zipalign",
        "abidiff",
        "abi-dumper",
        "abi-compliance-checker",
    ];
    let installed: Vec<Value> = names.iter().map(|n| json!({"name":n,"installed":which(n).map(|p|p.display().to_string())})).collect();
    let targets: Vec<Value> = hints.iter().filter_map(|h| h.get("text").and_then(Value::as_str).map(|_| json!({"hint":h,"result":"not_executed"}))).collect();
    Ok(ToolOutput::Value(
        json!({"project":root,"captured_commands":exact,"uncertain_hints":hints,"targets":targets,"installed_executables":installed,"actions_taken":[],"apk_signing_tools_detected_only":installed.iter().filter(|t| ["apksigner","jarsigner","zipalign"].contains(&t["name"].as_str().unwrap_or(""))).collect::<Vec<_>>(),"abi_diff_tools_detected_only":installed.iter().filter(|t| ["abidiff","abi-dumper","abi-compliance-checker"].contains(&t["name"].as_str().unwrap_or(""))).collect::<Vec<_>>(),"guidance":"Emulator/device execution and Android/firmware signing are guidance only and are not wired. No signing keys are created or used; tool availability is inventory only. Network isolation and reference-output reproducibility comparison are not provided."}),
    ))
}
fn fixed_argv(s: &str) -> Option<Vec<String>> {
    let mut line = s.trim();
    if line.starts_with('#') || line.starts_with('$') {
        return None;
    }
    line = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")).unwrap_or(line).trim();
    line = line.strip_prefix("run:").unwrap_or(line).trim();
    if line.is_empty() || line.chars().any(|c| ";|&$`><\\\"'(){}#".contains(c)) {
        return None;
    }
    let words: Vec<String> = line.split_ascii_whitespace().map(str::to_owned).collect();
    if words.len() > 16 || words.iter().any(|w| w.is_empty() || w.contains(['(', ')', '{', '}'])) { None } else { Some(words) }
}
fn safe(root: &Path, rel: &Path) -> Result<PathBuf, ToolError> {
    if rel.as_os_str().is_empty() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Err(ToolError::invalid("Path must be a strict non-empty relative path without parent, root, or prefix components."));
    }
    let p = root.join(rel);
    let mut cur = root.to_path_buf();
    let components: Vec<_> = rel.components().collect();
    for (index, c) in components.iter().enumerate() {
        cur.push(c);
        match fs::symlink_metadata(&cur) {
            Ok(m) if m.file_type().is_symlink() => return Err(ToolError::invalid("Symlinks are not allowed in artifact paths.")),
            Ok(m) if index + 1 < components.len() && !m.is_dir() => return Err(ToolError::invalid("Parent artifact path component is not a directory.")),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(ToolError::io(cur.display(), e)),
        }
    }
    Ok(p)
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn current_hash(p: &Path) -> Result<Option<String>, ToolError> {
    match fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_symlink() || !m.is_file() || m.len() > MAX_ARTIFACT => {
            Err(ToolError::invalid("Destination must be a regular, non-symlink file no larger than 64 MiB."))
        }
        Ok(_) => {
            let b = read_limited(p)?;
            Ok(Some(hash(&b)))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(ToolError::io(p.display(), e)),
    }
}
fn read_limited(p: &Path) -> Result<Vec<u8>, ToolError> {
    let mut file = fs::File::open(p).map_err(|e| ToolError::io(p.display(), e))?;
    let mut bytes = Vec::new();
    Read::by_ref(&mut file).take(MAX_ARTIFACT + 1).read_to_end(&mut bytes).map_err(|e| ToolError::io(p.display(), e))?;
    if bytes.len() as u64 > MAX_ARTIFACT {
        return Err(ToolError::new(ErrorCode::OverLimit, "Artifact grew beyond 64 MiB while being read."));
    }
    Ok(bytes)
}
fn ensure_dirs(root: &Path, parent: &Path) -> Result<(), ToolError> {
    if !parent.starts_with(root) {
        return Err(ToolError::invalid("Artifact directory escapes the listed project."));
    }
    let mut current = root.to_path_buf();
    for component in parent.strip_prefix(root).unwrap().components() {
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(m) if m.file_type().is_symlink() || !m.is_dir() => {
                return Err(ToolError::invalid("Artifact directory contains a symlink or non-directory component."));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => fs::create_dir(&current).map_err(|e| ToolError::io(current.display(), e))?,
            Err(e) => return Err(ToolError::io(current.display(), e)),
        }
    }
    Ok(())
}
fn journal_path(dst: &Path) -> PathBuf {
    dst.with_file_name(format!(".{}.artifact-rollback.json", dst.file_name().unwrap_or_default().to_string_lossy()))
}
static NEXT_STAGE: AtomicU64 = AtomicU64::new(0);
fn stage_path(dst: &Path, suffix: &str) -> PathBuf {
    let sequence = NEXT_STAGE.fetch_add(1, Ordering::Relaxed);
    dst.with_file_name(format!(".{}.{}-{}-{sequence}", dst.file_name().unwrap_or_default().to_string_lossy(), suffix, std::process::id()))
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), ToolError> {
    let mut f = fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| ToolError::io(path.display(), e))?;
    if let Err(e) = f.write_all(bytes).and_then(|_| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(path);
        return Err(ToolError::io(path.display(), e));
    }
    Ok(())
}
fn install_new(dst: &Path, journal: &Path, destination: &Path, bytes: &[u8]) -> Result<(), ToolError> {
    if current_hash(dst)?.is_some() {
        return Err(ToolError::invalid("Destination already exists; installation never replaces files."));
    }
    let payload = json!({"destination":destination,"prior":null,"installed_sha256":hash(bytes)});
    write_new(journal, payload.to_string().as_bytes())?;
    let temp = stage_path(dst, "install-stage");
    if let Err(e) = write_new(&temp, bytes) {
        let _ = fs::remove_file(journal);
        return Err(e);
    }
    if let Err(e) = fs::hard_link(&temp, dst) {
        let _ = fs::remove_file(&temp);
        let _ = fs::remove_file(journal);
        return Err(ToolError::io(dst.display(), e));
    }
    let _ = fs::remove_file(&temp);
    Ok(())
}
fn rollback_new(dst: &Path, journal: &Path, destination: &Path, expected_sha256: &str) -> Result<(), ToolError> {
    if current_hash(dst)?.as_deref() != Some(expected_sha256) {
        return Err(ToolError::invalid("Destination SHA-256 precondition failed."));
    }
    let raw = read_limited(journal)?;
    let record: Value = serde_json::from_slice(&raw).map_err(|e| ToolError::invalid(format!("Invalid rollback journal: {e}")))?;
    if record["destination"] != json!(destination) || !record["prior"].is_null() || record["installed_sha256"] != json!(expected_sha256) {
        return Err(ToolError::invalid("Rollback journal does not match the exact destination and installed artifact hash."));
    }
    fs::remove_file(dst).map_err(|e| ToolError::io(dst.display(), e))?;
    fs::remove_file(journal).map_err(|e| ToolError::io(journal.display(), e))?;
    Ok(())
}
fn install(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: InstallParams = parse_params(v)?;
    if !p.confirm {
        return Err(ToolError::invalid("confirm=true is required."));
    }
    let ws = open_listed(ctx, &p.project)?;
    let src = safe(&ws.root, &p.source)?;
    let dst = safe(&ws.root, &p.destination)?;
    let bytes = read_limited(&src)?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_ARTIFACT {
        return Err(ToolError::new(ErrorCode::OverLimit, "Artifact must be non-empty and at most 64 MiB."));
    }
    if p.expected_destination_sha256.is_some() || current_hash(&dst)?.is_some() {
        return Err(ToolError::invalid("Install only creates a new destination; expected_destination_sha256 must be null and the destination must be absent."));
    }
    let journal = journal_path(&dst);
    safe(&ws.root, journal.strip_prefix(&ws.root).map_err(|_| ToolError::invalid("Invalid journal path."))?)?;
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        approve_in(
            ctx,
            "Install project-local artifact",
            &json!({"project":ws.root,"destination":p.destination,"artifact_sha256":hash(&bytes),"expected_destination_sha256":null,"confirm":p.confirm}),
            &ws.root,
        )?
        .map_err(|r| ToolError::new(ErrorCode::NoPermission, r))?;
    }
    if let Some(parent) = dst.parent() {
        ensure_dirs(&ws.root, parent)?;
    }
    install_new(&dst, &journal, &p.destination, &bytes)?;
    Ok(ToolOutput::Value(json!({"installed":p.destination,"sha256":hash(&bytes),"journal":journal.strip_prefix(&ws.root).unwrap_or(&journal)})))
}
fn rollback(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: RollbackParams = parse_params(v)?;
    if !p.confirm {
        return Err(ToolError::invalid("confirm=true is required."));
    }
    let ws = open_listed(ctx, &p.project)?;
    let dst = safe(&ws.root, &p.destination)?;
    let journal = journal_path(&dst);
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        approve_in(ctx,"Rollback project-local artifact",&json!({"project":ws.root,"destination":p.destination,"expected_destination_sha256":p.expected_destination_sha256,"restore_sha256":null,"confirm":true}),&ws.root)?.map_err(|r|ToolError::new(ErrorCode::NoPermission,r))?;
    }
    rollback_new(&dst, &journal, &p.destination, &p.expected_destination_sha256)?;
    Ok(ToolOutput::Value(json!({"rolled_back":p.destination,"restored_sha256":current_hash(&dst)?})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    #[test]
    fn fixed_argv_is_conservative() {
        assert!(fixed_argv("cargo build --release").is_some());
        assert!(fixed_argv("cargo build $FLAGS").is_none());
        assert!(fixed_argv("run: cargo build --release").is_some());
        assert!(fixed_argv("run: cargo build; rm -rf /tmp/x").is_none());
        assert!(fixed_argv("# cargo build --release").is_none());
    }
    #[test]
    fn path_rejects_escape() {
        let d = tempdir().unwrap();
        assert!(safe(d.path(), Path::new("../outside")).is_err());
    }
    #[test]
    fn hashes_are_sha256() {
        assert_eq!(hash(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
    #[test]
    fn install_rollback_wrong_hash_and_no_overwrite_use_disposable_files() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("source.bin");
        let dst = dir.path().join("inbox/nested/output.bin");
        let journal = journal_path(&dst);
        let bytes = b"disposable fixture";
        fs::write(&src, bytes).unwrap();
        ensure_dirs(dir.path(), dst.parent().unwrap()).unwrap();
        install_new(&dst, &journal, Path::new("inbox/nested/output.bin"), bytes).unwrap();
        assert_eq!(fs::read(&dst).unwrap(), bytes);
        assert!(install_new(&dst, &journal, Path::new("inbox/nested/output.bin"), b"replacement").is_err());
        assert_eq!(fs::read(&dst).unwrap(), bytes);
        assert!(rollback_new(&dst, &journal, Path::new("inbox/nested/output.bin"), "wrong-hash").is_err());
        assert_eq!(fs::read(&dst).unwrap(), bytes);
        rollback_new(&dst, &journal, Path::new("inbox/nested/output.bin"), &hash(bytes)).unwrap();
        assert!(!dst.exists());
        assert!(!journal.exists());
    }
}
