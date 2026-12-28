//! Deterministic, explicitly opted-in artifact repack/build prototypes.
//! No AI-generated source, shell commands, package installation, downloads, or signing.
use super::interaction_tools::approve_in;
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_evidence::{ErrorCode, ToolError};
use craft_anything_platform::{process::Process, which};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

const RUN_LIMIT: Duration = Duration::from_secs(20 * 60);
const OUTPUT_LIMIT: usize = 256 * 1024;
const FILE_LIMIT: u64 = 512 * 1024 * 1024;
const TREE_FILE_LIMIT: usize = 20_000;
const META_FILES: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain",
    "rust-toolchain.toml",
    "Makefile",
    "build.ninja",
    "CMakeCache.txt",
    "CMakeLists.txt",
    "project.yml",
    "apktool.yml",
    "AndroidManifest.xml",
    ".cargo/config.toml",
    ".cargo/config",
    "flake.nix",
    "flake.lock",
];

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InspectParams {
    /// Listed Harness project folder.
    pub project: PathBuf,
    /// Project-relative source artifact or extracted workflow directory.
    pub source: PathBuf,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExecuteParams {
    /// Listed Harness project folder.
    pub project: PathBuf,
    /// Project-relative input file or extracted project directory.
    pub source: PathBuf,
    /// Exact new output path, relative to project/inbox/artifact-rebuild/.
    pub output: PathBuf,
    /// Workflow exactly as returned by inspection: cargo, apktool, squashfs, or erofs.
    pub workflow: String,
    /// Required Cargo binary target name when workflow=cargo; no output is guessed.
    #[serde(default)]
    pub cargo_target: Option<String>,
    /// Optional Cargo package selector when a workspace has duplicate binary target names.
    #[serde(default)]
    pub cargo_package: Option<String>,
    /// Required explicit opt-in.
    pub confirm: bool,
}
pub const INSPECT_TOOL: &str = "artifact_rebuild_inspect";
pub const EXECUTE_TOOL: &str = "artifact_rebuild_execute";

pub fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            id: INSPECT_TOOL,
            title: "Inspect artifact rebuild options",
            summary: "Fingerprint a source and relevant metadata, then report only bounded deterministic rebuild/repack paths supported by the files and already-installed tools. Ghidra pseudocode is not source.",
            beginner: "Check which safe rebuild or repack workflows are actually available for this project artifact.",
            toolset: Toolset::Projects,
            effects: Effects::READ_ONLY,
            requires: Requires::Ghidra,
            input_schema: schema_of::<InspectParams>,
            run: inspect,
        },
        ToolSpec {
            id: EXECUTE_TOOL,
            title: "Run deterministic artifact rebuild",
            summary: "Explicitly execute one fixed-argv build or repack workflow in project-local staging, then publish only a new output without replacement. Cargo requires an exact --bin target; build scripts may modify project files or attempt network access despite offline dependency resolution. No signing, keys, installs, or downloads are performed by this tool.",
            beginner: "Run one specifically approved local rebuild or repack and verify its output hash.",
            toolset: Toolset::Projects,
            effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM).union(Effects::ACCESSES_NETWORK).union(Effects::EXECUTES_FOREIGN_CODE),
            requires: Requires::Ghidra,
            input_schema: schema_of::<ExecuteParams>,
            run: execute,
        },
    ]
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/")
}
fn safe_rel(p: &Path) -> bool {
    !p.as_os_str().is_empty() && p.components().all(|c| matches!(c, Component::Normal(_)))
}
fn checked_path(root: &Path, rel: &Path) -> Result<PathBuf, ToolError> {
    if !safe_rel(rel) {
        return Err(ToolError::invalid("Path must be project-relative and contain no parent, root, or prefix component."));
    }
    let p = root.join(rel);
    let mut cur = root.to_path_buf();
    for component in rel.components() {
        cur.push(component);
        let m = fs::symlink_metadata(&cur).map_err(|e| ToolError::io(cur.display(), e))?;
        if m.file_type().is_symlink() {
            return Err(ToolError::invalid("Symlink paths are not accepted."));
        }
    }
    let canon = p.canonicalize().map_err(|e| ToolError::io(p.display(), e))?;
    if !canon.starts_with(root) {
        return Err(ToolError::invalid("Input must remain inside the listed project."));
    }
    Ok(canon)
}
fn hash_file(path: &Path) -> Result<String, ToolError> {
    let meta = fs::metadata(path).map_err(|e| ToolError::io(path.display(), e))?;
    if !meta.is_file() || meta.len() > FILE_LIMIT {
        return Err(ToolError::new(ErrorCode::OverLimit, "Input must be a regular file no larger than 512 MiB."));
    }
    let mut f = fs::File::open(path).map_err(|e| ToolError::io(path.display(), e))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut size = 0_u64;
    loop {
        let n = f.read(&mut buf).map_err(|e| ToolError::io(path.display(), e))?;
        if n == 0 {
            break;
        }
        size = size.saturating_add(n as u64);
        if size > FILE_LIMIT {
            return Err(ToolError::new(ErrorCode::OverLimit, "Input grew beyond the 512 MiB limit."));
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
/// Directory digest binds sorted relative names and bytes, refusing symlinks and bounding traversal.
fn hash_tree(dir: &Path) -> Result<String, ToolError> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    let mut total = 0u64;
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).map_err(|e| ToolError::io(d.display(), e))? {
            let e = e.map_err(|e| ToolError::io(d.display(), e))?;
            let p = e.path();
            let m = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
            if m.file_type().is_symlink() {
                return Err(ToolError::invalid("Input trees containing symlinks are unsupported."));
            }
            if m.is_dir() {
                stack.push(p);
            } else if m.is_file() {
                total = total.saturating_add(m.len());
                if total > FILE_LIMIT {
                    return Err(ToolError::new(ErrorCode::OverLimit, "Input tree exceeds 512 MiB."));
                }
                files.push(p);
                if files.len() > TREE_FILE_LIMIT {
                    return Err(ToolError::new(ErrorCode::OverLimit, "Input tree exceeds 20,000 files."));
                }
            }
        }
    }
    files.sort();
    let mut h = Sha256::new();
    for p in files {
        let rel = p.strip_prefix(dir).unwrap().to_string_lossy().replace('\\', "/");
        let digest = hash_file(&p)?;
        h.update((rel.len() as u64).to_le_bytes());
        h.update(rel.as_bytes());
        h.update(digest.as_bytes());
    }
    Ok(format!("{:x}", h.finalize()))
}
fn digest_path(p: &Path) -> Result<String, ToolError> {
    if p.is_dir() { hash_tree(p) } else { hash_file(p) }
}
fn metadata(root: &Path, source: &Path) -> Vec<Value> {
    let mut files = Vec::new();
    for rel in META_FILES {
        let p = source.join(rel);
        if p.is_file() && !p.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(true) {
            if let Ok(hash) = hash_file(&p) {
                files.push(json!({"path":relative(root, &p),"sha256":hash}));
            }
        }
    }
    files.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
    files
}
fn installed(names: &[&str]) -> Vec<Value> {
    names.iter().filter_map(|n| which::which(n).map(|p| json!({"name":n,"path":p}))).collect()
}
fn inspect(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: InspectParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    let root = ws.root.canonicalize().map_err(|e| ToolError::io(ws.root.display(), e))?;
    let src = checked_path(&root, &p.source)?;
    let source_hash = digest_path(&src)?;
    let meta = metadata(&root, &src);
    let tools = installed(&[
        "cargo",
        "apktool",
        "aapt",
        "apkanalyzer",
        "mksquashfs",
        "unsquashfs",
        "mkfs.erofs",
        "dump.erofs",
        "apksigner",
        "jarsigner",
        "zipalign",
        "abidiff",
        "abi-dumper",
        "abi-compliance-checker",
    ]);
    let decoded_apk =
        src.is_dir() && src.join("apktool.yml").is_file() && src.join("AndroidManifest.xml").is_file() && tools.iter().any(|t| t["name"] == "apktool");
    let fs_image = src.is_dir()
        && !src.join("apktool.yml").exists()
        && (tools.iter().any(|t| t["name"] == "mksquashfs") || tools.iter().any(|t| t["name"] == "mkfs.erofs"));
    let cargo_evidence = src.is_dir()
        && src.join("Cargo.toml").is_file()
        && src.join("Cargo.lock").is_file()
        && (src.join("rust-toolchain").is_file() || src.join("rust-toolchain.toml").is_file());
    let exact_cargo = cargo_evidence && tools.iter().any(|t| t["name"] == "cargo") && has_rust_sources(&src);
    let (status, reason) = if exact_cargo {
        (
            "supported_exact_source_build",
            "Real Rust source, Cargo.lock, rust-toolchain evidence, and installed Cargo are present; execution requires an explicit --bin target and isolated staging. Build scripts remain project code and may modify files or attempt network access.",
        )
    } else if decoded_apk {
        ("supported_apk_repack", "Decoded apktool project and already-installed apktool found. Output will remain unsigned.")
    } else if fs_image {
        ("supported_filesystem_image_repack", "Extracted tree and an installed filesystem image packer found; select the exact output format during execution.")
    } else {
        (
            "unsupported",
            "No bounded supported workflow is established. ELF/native artifacts need real source plus original build metadata/environment or carefully verified binary patching. Ghidra pseudocode is analysis evidence, not source code.",
        )
    };
    Ok(ToolOutput::Value(
        json!({"status":status,"reason":reason,"source":relative(&root,&src),"source_sha256":source_hash,"metadata":meta,"installed_packers":tools,"cargo_output_selection":"explicit cargo_target required; only an exact --bin target path is accepted; no directory scan chooses an output","claims_ghidra_pseudocode_as_source":false,"signature_or_semantic_equivalence_proven":false}),
    ))
}
fn has_rust_sources(src: &Path) -> bool {
    fn walk(d: &Path, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        let Ok(entries) = fs::read_dir(d) else {
            return false;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                continue;
            }
            if p.is_file() && p.extension().is_some_and(|x| x == "rs") {
                return true;
            }
            if p.is_dir() && !p.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(true) && walk(&p, depth + 1) {
                return true;
            }
        }
        false
    }
    walk(src, 0)
}
fn output_path(root: &Path, rel: &Path) -> Result<PathBuf, ToolError> {
    if !safe_rel(rel) {
        return Err(ToolError::invalid("output must be a relative path under inbox/artifact-rebuild/"));
    }
    let base = root.join("inbox/artifact-rebuild");
    let out = base.join(rel);
    if !out.starts_with(&base) {
        return Err(ToolError::invalid("output escapes artifact-rebuild storage."));
    }
    Ok(out)
}
fn command(workflow: &str, executable: &Path, src: &Path, out: &Path) -> Result<Vec<String>, ToolError> {
    let s = src.to_string_lossy().to_string();
    let o = out.to_string_lossy().to_string();
    match workflow {
        "cargo" => Err(ToolError::invalid("Cargo requires an explicit binary target and isolated target directory.")),
        "apktool" => Ok(vec!["b".into(), s, "-o".into(), o]),
        "squashfs" if executable.file_name().is_some_and(|n| n == "mksquashfs") => Ok(vec![s, o, "-noappend".into(), "-all-root".into(), "-no-xattrs".into()]),
        "erofs" if executable.file_name().is_some_and(|n| n == "mkfs.erofs") => {
            Ok(vec!["-T".into(), "0".into(), "-U".into(), "00000000-0000-0000-0000-000000000000".into(), o, s])
        }
        _ => Err(ToolError::invalid("Workflow and installed executable do not match an allowed fixed command.")),
    }
}
fn valid_cargo_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
}
fn cargo_args(src: &Path, target_dir: &Path, target: &str, package: Option<&str>) -> Result<Vec<String>, ToolError> {
    if !valid_cargo_name(target) || package.is_some_and(|p| !valid_cargo_name(p)) {
        return Err(ToolError::invalid("Cargo target/package names must be bounded ASCII letters, digits, '.', '_' or '-'."));
    }
    let mut args = vec![
        "build".into(),
        "--locked".into(),
        "--offline".into(),
        "--release".into(),
        "--manifest-path".into(),
        src.join("Cargo.toml").to_string_lossy().into_owned(),
        "--target-dir".into(),
        target_dir.to_string_lossy().into_owned(),
        "--bin".into(),
        target.into(),
    ];
    if let Some(package) = package {
        args.extend(["--package".into(), package.into()]);
    }
    Ok(args)
}
static NEXT_STAGE: AtomicU64 = AtomicU64::new(0);
fn stage_dir(out: &Path) -> Result<PathBuf, ToolError> {
    let parent = out.parent().ok_or_else(|| ToolError::invalid("Invalid output path."))?;
    let name = out.file_name().ok_or_else(|| ToolError::invalid("Output must name a file."))?.to_string_lossy();
    let sequence = NEXT_STAGE.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!(".{name}.stage-{}-{sequence}", std::process::id())))
}
struct StageGuard(PathBuf);
impl Drop for StageGuard {
    fn drop(&mut self) {
        match fs::symlink_metadata(&self.0) {
            Ok(m) if m.file_type().is_symlink() || !m.is_dir() => {
                let _ = fs::remove_file(&self.0);
            }
            Ok(_) => {
                let _ = fs::remove_dir_all(&self.0);
            }
            Err(_) => {}
        }
    }
}
fn publish_new(staged: &Path, output: &Path) -> Result<(), ToolError> {
    fs::hard_link(staged, output).map_err(|e| ToolError::io(output.display(), e))?;
    if let Some(parent) = output.parent() {
        if let Err(e) = fs::File::open(parent).and_then(|f| f.sync_all()) {
            let _ = fs::remove_file(output);
            return Err(ToolError::io(parent.display(), e));
        }
    }
    fs::remove_file(staged).map_err(|e| ToolError::io(staged.display(), e))?;
    Ok(())
}
/// This runner currently exposes no enforceable network namespace/seccomp policy.
fn network_isolation_available() -> bool {
    false
}
fn execute(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: ExecuteParams = parse_params(params)?;
    if !p.confirm {
        return Err(ToolError::invalid("Set confirm=true to explicitly authorize this workflow."));
    }
    if !network_isolation_available() {
        return Err(ToolError::unsupported(
            "Rebuild/repack execution is disabled because this process runner cannot provide OS-enforced no-network isolation. No command was run and no output was created; retry only through a verified isolated runner.",
        ));
    }
    let ws = open_listed(ctx, &p.project)?;
    let root = ws.root.canonicalize().map_err(|e| ToolError::io(ws.root.display(), e))?;
    let src = checked_path(&root, &p.source)?;
    let out = output_path(&root, &p.output)?;
    let stage = stage_dir(&out)?;
    let staged_output = stage.join(out.file_name().ok_or_else(|| ToolError::invalid("Output must name a file."))?);
    let (tool, cwd, args, format, cargo_target_dir) = match p.workflow.as_str() {
        "cargo" => {
            return Err(ToolError::unsupported(
                "Cargo execution is disabled: --offline does not isolate arbitrary build-script networking or writes. Use an externally network-isolated build runner; this tool will not claim isolation.",
            ));
        }
        "apktool" => {
            if p.cargo_target.is_some() || p.cargo_package.is_some() {
                return Err(ToolError::invalid("Cargo target/package fields are only valid for the cargo workflow."));
            }
            if !src.is_dir() || !src.join("apktool.yml").is_file() || !src.join("AndroidManifest.xml").is_file() {
                return Err(ToolError::invalid("APK workflow requires an extracted apktool project."));
            }
            let tool = which::which("apktool").ok_or_else(|| ToolError::invalid("apktool is not already installed."))?;
            (tool, root.clone(), command("apktool", Path::new("apktool"), &src, &staged_output)?, "apk-unsigned", None::<(String, std::path::PathBuf)>)
        }
        "squashfs" | "erofs" => {
            if p.cargo_target.is_some() || p.cargo_package.is_some() {
                return Err(ToolError::invalid("Cargo target/package fields are only valid for the cargo workflow."));
            }
            if !src.is_dir() || src.join("apktool.yml").exists() {
                return Err(ToolError::invalid("Filesystem repack requires an extracted non-apktool tree."));
            }
            let name = if p.workflow == "squashfs" { "mksquashfs" } else { "mkfs.erofs" };
            let tool = which::which(name).ok_or_else(|| ToolError::invalid("Requested image packer is not already installed."))?;
            (tool.clone(), root.clone(), command(&p.workflow, &tool, &src, &staged_output)?, p.workflow.as_str(), None::<(String, std::path::PathBuf)>)
        }
        _ => return Err(ToolError::invalid("Supported workflow values are cargo, apktool, squashfs, and erofs.")),
    };
    if p.workflow == "cargo" && p.cargo_target.as_deref().is_none_or(|name| !valid_cargo_name(name)) {
        return Err(ToolError::invalid("cargo_target must be a bounded exact Cargo binary target name."));
    }
    let parent = out.parent().ok_or_else(|| ToolError::invalid("Invalid output path."))?;
    let before = fs::symlink_metadata(&out);
    if before.is_ok() {
        return Err(ToolError::invalid("Output already exists; outputs are never overwritten."));
    }
    if before.as_ref().err().is_some_and(|e| e.kind() != std::io::ErrorKind::NotFound) {
        return Err(ToolError::io(out.display(), before.unwrap_err()));
    }
    let source_hash = digest_path(&src)?;
    let metadata_hashes = metadata(&root, &src);
    let executable_hash = hash_file(&tool)?;
    let approval = json!({"action":"execute deterministic artifact workflow","executable":tool,"executable_sha256":executable_hash,"arguments":args,"working_directory":cwd,"input":relative(&root,&src),"output":relative(&root,&out),"staging_directory":relative(&root,&stage),"cargo_target":p.cargo_target,"cargo_package":p.cargo_package,"build_scripts_may_access_network_or_modify_files":p.workflow=="cargo","confirm":true});
    if matches!(ctx.caller, crate::tool::Caller::Agent | crate::tool::Caller::Mcp) {
        if let Err(reason) = approve_in(ctx, "Execute deterministic artifact rebuild", &approval, &root)? {
            return Ok(ToolOutput::Value(json!({"status":"cancelled","reason":reason,"output_created":false})));
        }
    }
    create_dirs_safe(&root, parent)?;
    fs::create_dir(&stage).map_err(|e| ToolError::io(stage.display(), e))?;
    let _stage_guard = StageGuard(stage.clone());
    let exe = tool.clone();
    ctx.report(None, "Running fixed-argv artifact workflow in project-local staging…".to_string());
    let result = Process::new(&tool)
        .args(&args)
        .cwd(&cwd)
        .timeout(RUN_LIMIT)
        .env("CARGO_NET_OFFLINE", "true")
        .env("CARGO_HTTP_MULTIPLEXING", "false")
        .stdout_cap(OUTPUT_LIMIT)
        .stderr_cap(OUTPUT_LIMIT)
        .cancel_when({
            let c = ctx.cancel.clone();
            move || c.is_cancelled()
        })
        .label("bounded artifact rebuild/repack")
        .run();
    let run = match result {
        Ok(o) => o,
        Err(e) => {
            let _ = fs::remove_dir_all(&stage);
            return Ok(ToolOutput::Value(json!({"status":"failed_or_cancelled","reason":e.message,"output_created":false})));
        }
    };
    if !run.success {
        let _ = fs::remove_dir_all(&stage);
        return Ok(ToolOutput::Value(
            json!({"status":"failed","exit_code":run.code,"stdout":run.stdout_text(),"stderr":run.stderr_text(),"output_created":false}),
        ));
    }
    if let Some((target, target_dir)) = cargo_target_dir {
        let produced = target_dir.join("release").join(format!("{target}{}", std::env::consts::EXE_SUFFIX));
        copy_create_new(&produced, &staged_output)?;
    }
    let staged_meta = fs::symlink_metadata(&staged_output).map_err(|e| ToolError::io(staged_output.display(), e))?;
    if staged_meta.file_type().is_symlink() || !staged_meta.is_file() || staged_meta.len() > FILE_LIMIT {
        let _ = fs::remove_dir_all(&stage);
        return Err(ToolError::invalid("Workflow output is missing, non-regular, or exceeds the 512 MiB limit."));
    }
    let output_hash = hash_file(&staged_output)?;
    let version_args = match p.workflow.as_str() {
        "cargo" => vec!["--version"],
        "apktool" => vec!["--version"],
        "squashfs" => vec!["-version"],
        _ => vec!["--version"],
    };
    let version = Process::new(&exe)
        .args(&version_args)
        .timeout(Duration::from_secs(10))
        .stdout_cap(4096)
        .stderr_cap(4096)
        .run()
        .ok()
        .map(|x| x.stdout_text().trim().to_string());
    let smoke = smoke(&p.workflow, &staged_output, &root);
    publish_new(&staged_output, &out)?;
    let published_hash = hash_file(&out)?;
    if published_hash != output_hash {
        let _ = fs::remove_dir_all(&stage);
        return Err(ToolError::invalid("Published output SHA-256 differs from the verified staged output."));
    }
    let _ = fs::remove_dir_all(&stage);
    Ok(ToolOutput::Value(
        json!({"status":"completed","workflow":format,"input":relative(&root,&src),"source_sha256":source_hash,"metadata_hashes":metadata_hashes,"tool":{"path":exe,"sha256":executable_hash,"version":version},"cargo_target":p.cargo_target,"cargo_package":p.cargo_package,"output":relative(&root,&out),"output_sha256":output_hash,"smoke_check":smoke,"apk_signature":"unsigned; no signing performed; signature verification not applicable to this unsigned output","signing_tools_detected_only":installed(&["apksigner","jarsigner","zipalign"]),"test_key_signing_performed":false,"reference_output_comparison":"not performed; no reference-output input is accepted by this interface","semantic_equivalence":"not established by the output hash or smoke check","signature_validity":"not established","staging_cleanup":"attempted"}),
    ))
}
fn create_dirs_safe(root: &Path, dir: &Path) -> Result<(), ToolError> {
    if !dir.starts_with(root) {
        return Err(ToolError::invalid("Output directory escapes the listed project."));
    }
    let rel = dir.strip_prefix(root).unwrap();
    let mut cur = root.to_path_buf();
    for c in rel.components() {
        cur.push(c);
        match fs::symlink_metadata(&cur) {
            Ok(m) if m.file_type().is_symlink() || !m.is_dir() => return Err(ToolError::invalid("Output path contains a symlink or non-directory component.")),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => fs::create_dir(&cur).map_err(|e| ToolError::io(cur.display(), e))?,
            Err(e) => return Err(ToolError::io(cur.display(), e)),
        }
    }
    Ok(())
}
fn copy_create_new(src: &Path, dst: &Path) -> Result<(), ToolError> {
    let i = fs::File::open(src).map_err(|e| ToolError::io(src.display(), e))?;
    let mut o = fs::OpenOptions::new().write(true).create_new(true).open(dst).map_err(|e| ToolError::io(dst.display(), e))?;
    let copied = std::io::copy(&mut i.take(FILE_LIMIT + 1), &mut o).map_err(|e| ToolError::io(dst.display(), e))?;
    if copied == 0 || copied > FILE_LIMIT {
        drop(o);
        let _ = fs::remove_file(dst);
        return Err(ToolError::new(ErrorCode::OverLimit, "Cargo target is empty or exceeds 512 MiB."));
    }
    if let Err(e) = o.sync_all() {
        drop(o);
        let _ = fs::remove_file(dst);
        return Err(ToolError::io(dst.display(), e));
    }
    Ok(())
}
fn smoke(workflow: &str, out: &Path, root: &Path) -> Value {
    if workflow == "apktool" {
        if let Some(aapt) = which::which("aapt") {
            let r = Process::new(aapt)
                .args(["dump", "badging", out.to_string_lossy().as_ref()])
                .timeout(Duration::from_secs(20))
                .stdout_cap(OUTPUT_LIMIT)
                .stderr_cap(OUTPUT_LIMIT)
                .run();
            return json!({"available":true,"tool":"aapt","passed":r.as_ref().is_ok_and(|x|x.success),"applicable":"unsigned APK structural smoke only; does not verify signature"});
        }
        if let Some(apk) = which::which("apkanalyzer") {
            let r = Process::new(apk)
                .args(["manifest", "print", out.to_string_lossy().as_ref()])
                .timeout(Duration::from_secs(20))
                .stdout_cap(OUTPUT_LIMIT)
                .stderr_cap(OUTPUT_LIMIT)
                .run();
            return json!({"available":true,"tool":"apkanalyzer","passed":r.as_ref().is_ok_and(|x|x.success),"applicable":"unsigned APK manifest smoke only; does not verify signature"});
        }
        return json!({"available":false,"result":"unavailable"});
    }
    if workflow == "squashfs" {
        if let Some(v) = which::which("unsquashfs") {
            let r = Process::new(v)
                .args(["-s", out.to_string_lossy().as_ref()])
                .timeout(Duration::from_secs(20))
                .stdout_cap(OUTPUT_LIMIT)
                .stderr_cap(OUTPUT_LIMIT)
                .run();
            return json!({"available":true,"tool":"unsquashfs -s","passed":r.as_ref().is_ok_and(|x|x.success)});
        }
    }
    if workflow == "erofs" {
        if let Some(v) = which::which("dump.erofs") {
            let r =
                Process::new(v).args([out.to_string_lossy().as_ref()]).timeout(Duration::from_secs(20)).stdout_cap(OUTPUT_LIMIT).stderr_cap(OUTPUT_LIMIT).run();
            return json!({"available":true,"tool":"dump.erofs","passed":r.as_ref().is_ok_and(|x|x.success)});
        }
    }
    let _ = root;
    json!({"available":false,"result":"hash_only_smoke_check_unavailable"})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn output_create_new_never_overwrites() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("existing");
        fs::write(&p, b"old").unwrap();
        assert!(copy_create_new(&p, &p).is_err());
        assert_eq!(fs::read(p).unwrap(), b"old");
    }
    #[test]
    fn execution_requires_an_enforced_network_isolation_boundary() {
        assert!(!network_isolation_available());
    }
    #[test]
    fn publication_is_create_only_and_staging_names_are_distinct() {
        let t = tempfile::tempdir().unwrap();
        let out = t.path().join("result.bin");
        let a = stage_dir(&out).unwrap();
        let b = stage_dir(&out).unwrap();
        assert_ne!(a, b);
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        let staged = a.join("result.bin");
        fs::write(&staged, b"new bytes").unwrap();
        publish_new(&staged, &out).unwrap();
        assert_eq!(fs::read(&out).unwrap(), b"new bytes");
        let second = b.join("result.bin");
        fs::write(&second, b"replacement").unwrap();
        assert!(publish_new(&second, &out).is_err());
        assert_eq!(fs::read(&out).unwrap(), b"new bytes");
    }
    #[test]
    fn no_source_or_pseudocode_cannot_qualify_for_cargo() {
        let t = tempfile::tempdir().unwrap();
        fs::write(t.path().join("Cargo.toml"), "[package]").unwrap();
        fs::write(t.path().join("Cargo.lock"), "").unwrap();
        fs::write(t.path().join("rust-toolchain.toml"), "[toolchain]").unwrap();
        assert!(!has_rust_sources(t.path()));
        fs::write(t.path().join("ghidra_pseudocode.txt"), "int main() {}").unwrap();
        assert!(!has_rust_sources(t.path()));
        fs::write(t.path().join("main.rs"), "fn main() {}").unwrap();
        assert!(has_rust_sources(t.path()));
    }
    #[test]
    fn commands_are_deterministic_and_fixed() {
        let ex = Path::new("/usr/bin/mksquashfs");
        let cargo = cargo_args(Path::new("/src"), Path::new("/stage/target"), "demo", Some("package-a")).unwrap();
        assert_eq!(
            &cargo[..10],
            ["build", "--locked", "--offline", "--release", "--manifest-path", "/src/Cargo.toml", "--target-dir", "/stage/target", "--bin", "demo"]
        );
        assert!(cargo_args(Path::new("/src"), Path::new("/stage"), "../escape", None).is_err());
        assert!(command("cargo", Path::new("/usr/bin/cargo"), Path::new("source"), Path::new("out")).is_err());
        assert_eq!(command("squashfs", ex, Path::new("src"), Path::new("out")).unwrap(), ["src", "out", "-noappend", "-all-root", "-no-xattrs"]);
        assert_eq!(command("apktool", Path::new("apktool"), Path::new("dir"), Path::new("out.apk")).unwrap(), ["b", "dir", "-o", "out.apk"]);
        assert!(command("sh", Path::new("sh"), Path::new("x"), Path::new("y")).is_err());
    }
    #[test]
    fn output_and_provenance_helpers_hash_expected_bytes() {
        let t = tempfile::tempdir().unwrap();
        fs::write(t.path().join("src"), b"artifact").unwrap();
        assert_eq!(hash_file(&t.path().join("src")).unwrap(), sha(b"artifact"));
        let out = output_path(t.path(), Path::new("result.apk")).unwrap();
        assert!(out.starts_with(t.path().join("inbox/artifact-rebuild")));
        assert!(output_path(t.path(), Path::new("../escape")).is_err());
    }
}
