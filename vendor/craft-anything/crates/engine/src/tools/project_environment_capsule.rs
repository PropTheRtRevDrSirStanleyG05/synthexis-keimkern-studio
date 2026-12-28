//! Capture bounded project environment metadata and explicitly replay a captured safe command.

use super::interaction_tools::approve_in;
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use crate::workspace::Workspace;
use craft_anything_evidence::{ErrorCode, ToolError};
use craft_anything_platform::process::Process;
use craft_anything_platform::which;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

const FILE_LIMIT: u64 = 256 * 1024;
const TOTAL_LIMIT: usize = 4 * 1024 * 1024;
const FILE_COUNT: usize = 128;
const SCAN_ENTRY_LIMIT: usize = 4096;
const SCAN_DEPTH_LIMIT: usize = 16;
const NIX_EXECUTABLE_LIMIT: u64 = 256 * 1024 * 1024;
const RUN_LIMIT: Duration = Duration::from_secs(20 * 60);
const OUTPUT_LIMIT: usize = 1024 * 1024;
const CAPSULE_DIR: &str = "environment-capsules";
const SANDBOX_EXECUTABLE: &str = "bwrap";

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectParams {
    /// Project folder shown in the Harness.
    pub project: PathBuf,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplayParams {
    /// Project folder shown in the Harness.
    pub project: PathBuf,
    /// SHA-256 digest (filename stem) of a capsule in inbox/environment-capsules.
    pub capsule_digest: String,
    /// Exact safe candidate captured in that capsule.
    pub command: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Candidate {
    argv: Vec<String>,
    source: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Capsule {
    format_version: u32,
    project: String,
    files: Vec<FileRecord>,
    #[serde(default)]
    required_inputs: Vec<InputRecord>,
    #[serde(default)]
    nix_runner: Option<RunnerRecord>,
    indicators: Vec<String>,
    unsupported_or_unpinned: Vec<String>,
    candidates: Vec<Candidate>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileRecord {
    path: String,
    sha256: String,
    bytes: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
struct InputRecord {
    path: String,
    sha256: String,
    bytes: u64,
    role: String,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct RunnerRecord {
    sha256: String,
    bytes: u64,
}

pub const CAPTURE_TOOL: &str = "project_environment_capsule_capture";
pub const REPLAY_TOOL: &str = "project_environment_capsule_replay";
pub fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            id: CAPTURE_TOOL,
            title: "Capture project environment capsule",
            summary: "Hash bounded existing workflow, container, Nix, and common toolchain/lock metadata and record conservative test/check command candidates. Capture executes or installs nothing; unpinned/unsupported setup is reported.",
            beginner: "Save a fingerprint of this project's existing environment setup.",
            toolset: Toolset::Projects,
            effects: Effects::READ_ONLY.union(Effects::WRITES_FILESYSTEM),
            requires: Requires::Nothing,
            input_schema: schema_of::<ProjectParams>,
            run: capture,
        },
        ToolSpec {
            id: REPLAY_TOOL,
            title: "Replay captured project check",
            summary: "With explicit approval, replay only a command captured in this exact capsule using an installed Nix flake.nix+flake.lock via nix develop --offline. Does not install tools. It executes project test code, which itself can attempt network access even though environment setup is offline; project code may modify files.",
            beginner: "Run one previously captured check through the project's locked Nix environment.",
            toolset: Toolset::Projects,
            effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM).union(Effects::ACCESSES_NETWORK).union(Effects::EXECUTES_FOREIGN_CODE),
            requires: Requires::Nothing,
            input_schema: schema_of::<ReplayParams>,
            run: replay,
        },
    ]
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn file_fingerprint(path: &Path, limit: u64) -> Result<(String, u64), ToolError> {
    let metadata = fs::symlink_metadata(path).map_err(|e| ToolError::io(path.display(), e))?;
    if metadata.file_type().is_symlink() {
        return Err(ToolError::invalid("Symlink inputs cannot be fingerprinted."));
    }
    if !metadata.is_file() || metadata.len() > limit {
        return Err(ToolError::new(ErrorCode::OverLimit, "File is not regular or exceeds its fingerprint size limit."));
    }
    let mut file = fs::File::open(path).map_err(|e| ToolError::io(path.display(), e))?;
    let opened = file.metadata().map_err(|e| ToolError::io(path.display(), e))?;
    if !opened.is_file() || opened.len() != metadata.len() {
        return Err(ToolError::invalid("Input changed while it was being opened."));
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    let mut size = 0_u64;
    loop {
        let read = file.read(&mut buffer).map_err(|e| ToolError::io(path.display(), e))?;
        if read == 0 {
            break;
        }
        size = size.saturating_add(read as u64);
        if size > limit {
            return Err(ToolError::new(ErrorCode::OverLimit, "File grew beyond its fingerprint size limit."));
        }
        hasher.update(&buffer[..read]);
    }
    let after = file.metadata().map_err(|e| ToolError::io(path.display(), e))?;
    let path_after = fs::symlink_metadata(path).map_err(|e| ToolError::io(path.display(), e))?;
    if size != opened.len() || after.len() != opened.len() || path_after.file_type().is_symlink() || path_after.len() != opened.len() {
        return Err(ToolError::invalid("Input changed during fingerprint capture; retry with a stable file."));
    }
    Ok((format!("{:x}", hasher.finalize()), size))
}
fn read_capped(path: &Path, limit: u64) -> Result<Vec<u8>, ToolError> {
    let file = fs::File::open(path).map_err(|e| ToolError::io(path.display(), e))?;
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut bytes).map_err(|e| ToolError::io(path.display(), e))?;
    if bytes.len() as u64 > limit {
        return Err(ToolError::new(ErrorCode::OverLimit, "File grew beyond its read limit."));
    }
    Ok(bytes)
}
fn verify_file_records(root: &Path, records: &[FileRecord]) -> Vec<String> {
    let mut changed = Vec::new();
    for record in records {
        let relative = Path::new(&record.path);
        if relative.is_absolute() || relative.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
            changed.push(record.path.clone());
            continue;
        }
        let path = root.join(relative);
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            changed.push(record.path.clone());
            continue;
        };
        if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() != record.bytes {
            changed.push(record.path.clone());
            continue;
        }
        match file_fingerprint(&path, FILE_LIMIT) {
            Ok((digest, size)) if digest == record.sha256 && size == record.bytes => {}
            _ => changed.push(record.path.clone()),
        }
    }
    changed.sort();
    changed.dedup();
    changed
}
fn capture_required_inputs(candidates: &[Candidate]) -> Vec<InputRecord> {
    let mut names = vec!["nix".to_owned()];
    for candidate in candidates {
        if let Some(command) = candidate.argv.first() {
            let name = Path::new(command).file_name().and_then(|n| n.to_str()).unwrap_or(command);
            if !names.iter().any(|n| n == name) {
                names.push(name.to_owned());
            }
        }
    }
    let mut inputs = Vec::new();
    for name in names {
        let Some(path) = which::which(&name) else { continue };
        let Ok(path) = path.canonicalize() else { continue };
        let Ok((sha256, bytes)) = file_fingerprint(&path, NIX_EXECUTABLE_LIMIT) else { continue };
        inputs.push(InputRecord { path: path.to_string_lossy().into_owned(), sha256, bytes, role: format!("{name} executable") });
    }
    if let Ok((sha256, bytes)) = file_fingerprint(Path::new("/etc/os-release"), FILE_LIMIT) {
        inputs.push(InputRecord { path: "/etc/os-release".into(), sha256, bytes, role: "operating-system identity".into() });
    }
    inputs.sort_by(|a, b| a.path.cmp(&b.path));
    inputs.dedup_by(|a, b| a.path == b.path);
    inputs
}
fn verify_required_inputs(inputs: &[InputRecord]) -> Vec<String> {
    let mut changed = Vec::new();
    for input in inputs {
        let path = Path::new(&input.path);
        if !path.is_absolute() || path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
            changed.push(input.path.clone());
            continue;
        }
        match file_fingerprint(path, NIX_EXECUTABLE_LIMIT) {
            Ok((digest, size)) if digest == input.sha256 && size == input.bytes => {}
            _ => changed.push(input.path.clone()),
        }
    }
    changed.sort();
    changed.dedup();
    changed
}
fn valid_relative_path(path: &str) -> bool {
    let relative = Path::new(path);
    !path.is_empty() && !relative.is_absolute() && relative.components().all(|c| matches!(c, std::path::Component::Normal(_))) && !path.contains('\\')
}
fn validate_capsule(c: &Capsule, project: &str) -> bool {
    c.format_version == 1
        && !c.required_inputs.is_empty()
        && c.required_inputs
            .iter()
            .all(|i| i.path.starts_with('/') && i.sha256.len() == 64 && i.sha256.bytes().all(|b| b.is_ascii_hexdigit()) && i.bytes <= NIX_EXECUTABLE_LIMIT)
        && c.project == project
        && c.files
            .iter()
            .all(|f| valid_relative_path(&f.path) && f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_hexdigit()) && f.bytes <= FILE_LIMIT)
        && c.files.windows(2).all(|w| w[0].path < w[1].path)
        && c.candidates.iter().all(|candidate| !candidate.argv.is_empty() && candidate.argv.iter().all(|arg| !arg.chars().any(char::is_control)))
}
fn safe_argv(line: &str) -> Option<Vec<String>> {
    let s = line.trim();
    if s.is_empty() || s.len() > 1024 || s.chars().any(|c| c.is_control() && c != '\t') || s.chars().any(|c| ";&|$`<>\\\"'(){}[]*?!".contains(c)) {
        return None;
    }
    let argv: Vec<String> = s.split_ascii_whitespace().map(str::to_owned).collect();
    let executable = argv.first()?.rsplit('/').next()?;
    let allowed = matches!(executable, "cargo" | "pytest" | "python" | "python3" | "go" | "make" | "npm" | "pnpm" | "yarn" | "bun" | "just" | "nix");
    if !allowed || argv.iter().any(|a| a.starts_with('-') && a.len() > 128) {
        return None;
    }
    let valid = match executable {
        "cargo" => argv.len() >= 2 && matches!(argv[1].as_str(), "test" | "check" | "fmt" | "clippy"),
        "pytest" => true,
        "python" | "python3" => argv.get(1).is_some_and(|a| a == "-m") && argv.get(2).is_some_and(|a| a == "pytest"),
        "go" => argv.len() >= 2 && matches!(argv[1].as_str(), "test" | "vet"),
        "make" => argv.len() <= 2 && argv.get(1).is_none_or(|a| matches!(a.as_str(), "test" | "check")),
        "npm" | "pnpm" | "yarn" | "bun" => {
            argv.len() >= 2
                && matches!(argv[1].as_str(), "test" | "run")
                && (argv.get(1).is_some_and(|a| a == "test") || argv.get(2).is_some_and(|a| matches!(a.as_str(), "test" | "check" | "lint")))
        }
        "just" => argv.len() <= 2 && argv.get(1).is_none_or(|a| matches!(a.as_str(), "test" | "check" | "lint")),
        "nix" => false,
        _ => false,
    };
    valid.then_some(argv)
}
fn collect_files(root: &Path) -> Result<Vec<(String, Vec<u8>)>, ToolError> {
    let mut paths = Vec::<PathBuf>::new();
    let mut add = |relative: PathBuf| -> Result<(), ToolError> {
        if !paths.contains(&relative) {
            if paths.len() >= FILE_COUNT {
                return Err(ToolError::new(ErrorCode::OverLimit, "Environment metadata file count exceeds the 128-file capsule limit."));
            }
            paths.push(relative);
        }
        Ok(())
    };
    for name in [
        "flake.nix",
        "flake.lock",
        "Dockerfile",
        "Containerfile",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "rust-toolchain",
        "package.json",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "bun.lockb",
        "bun.lock",
        "pyproject.toml",
        "poetry.lock",
        "uv.lock",
        "Pipfile",
        "Pipfile.lock",
        "go.mod",
        "go.sum",
        "Gemfile",
        "Gemfile.lock",
        "composer.json",
        "composer.lock",
        "Makefile",
    ] {
        if root.join(name).is_file() {
            add(PathBuf::from(name))?;
        }
    }
    for dir in [".devcontainer", ".github/workflows"] {
        let base = root.join(dir);
        let base_meta = match fs::symlink_metadata(&base) {
            Ok(m) if m.is_dir() && !m.file_type().is_symlink() => Some(m),
            Ok(_) => None,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(ToolError::io(base.display(), e)),
        };
        if base_meta.is_some() {
            let mut stack = vec![(base, 0_usize)];
            let mut scanned = 0_usize;
            while let Some((d, depth)) = stack.pop() {
                let entries = fs::read_dir(&d).map_err(|e| ToolError::io(d.display(), e))?;
                for entry in entries {
                    let entry = entry.map_err(|e| ToolError::io(d.display(), e))?;
                    scanned += 1;
                    if scanned > SCAN_ENTRY_LIMIT {
                        return Err(ToolError::new(ErrorCode::OverLimit, "Environment metadata directory scan exceeds its 4096-entry limit."));
                    }
                    let p = entry.path();
                    let metadata = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
                    if metadata.file_type().is_symlink() {
                        continue;
                    }
                    if metadata.is_dir() {
                        if depth >= SCAN_DEPTH_LIMIT {
                            return Err(ToolError::new(ErrorCode::OverLimit, "Environment metadata directory nesting exceeds its 16-level limit."));
                        }
                        stack.push((p, depth + 1));
                    } else if metadata.is_file() && (dir != ".github/workflows" || matches!(p.extension().and_then(|x| x.to_str()), Some("yml" | "yaml"))) {
                        if let Ok(r) = p.strip_prefix(root) {
                            add(r.to_path_buf())?;
                        }
                    }
                }
            }
        }
    }
    paths.sort();
    let mut total = 0usize;
    let mut out = Vec::new();
    for rel in paths {
        let p = root.join(&rel);
        let md = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
        if !md.is_file() || md.file_type().is_symlink() || md.len() > FILE_LIMIT {
            continue;
        }
        let bytes = read_capped(&p, FILE_LIMIT)?;
        total = total.saturating_add(bytes.len());
        if total > TOTAL_LIMIT {
            return Err(ToolError::new(ErrorCode::OverLimit, "Environment metadata exceeds the 4 MiB capsule limit."));
        }
        out.push((rel.to_string_lossy().replace('\\', "/"), bytes));
    }
    Ok(out)
}
fn build_capsule(ws: &Workspace) -> Result<(Capsule, String), ToolError> {
    let app = ws.app_dir();
    let files = collect_files(&app)?;
    let mut records = Vec::new();
    let mut indicators = Vec::new();
    let mut unknown = Vec::new();
    let mut candidates = Vec::new();
    let mut has_nix = false;
    let mut has_lock = false;
    let nix_runner =
        which::which("nix").and_then(|path| file_fingerprint(&path, NIX_EXECUTABLE_LIMIT).ok().map(|(sha256, bytes)| RunnerRecord { sha256, bytes }));
    if nix_runner.is_some() {
        indicators.push("Installed Nix executable SHA-256 captured".into());
    } else {
        unknown.push("Nix executable identity was unavailable during capture; locked replay cannot be verified".into());
    }
    for (path, bytes) in files {
        records.push(FileRecord { path: path.clone(), sha256: sha(&bytes), bytes: bytes.len() as u64 });
        let text = String::from_utf8_lossy(&bytes);
        if path == "flake.nix" {
            has_nix = true;
        }
        if path == "flake.lock" {
            has_lock = true;
            if text.contains("\"narHash\"") {
                indicators.push("flake.lock contains narHash-locked inputs".into())
            } else {
                unknown.push("flake.lock has no recognizable narHash pin".into())
            }
        }
        if path.ends_with("Cargo.lock")
            || path.ends_with("package-lock.json")
            || path.ends_with("pnpm-lock.yaml")
            || path.ends_with("yarn.lock")
            || path.ends_with("uv.lock")
            || path.ends_with("poetry.lock")
            || path.ends_with("go.sum")
        {
            indicators.push(format!("lock file present: {path}"));
        }
        if path.ends_with("rust-toolchain") || path.ends_with("rust-toolchain.toml") {
            indicators.push(format!("Rust toolchain declaration present: {path}"));
        }
        if path.ends_with("devcontainer.json") {
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                if v.get("image").is_some() || v.get("dockerFile").is_some() || v.get("build").is_some() {
                    indicators.push("devcontainer declares an image or build source (pin status requires review)".into())
                }
            } else {
                unknown.push("devcontainer.json could not be parsed".into())
            }
        }
        if path.contains(".github/workflows/") {
            for line in text.lines() {
                let l = line.trim().strip_prefix("- ").unwrap_or(line.trim());
                if let Some(run) = l.strip_prefix("run:") {
                    let run = run.trim();
                    if let Some(argv) = safe_argv(run) {
                        candidates.push(Candidate { argv, source: path.clone() });
                    } else if !run.is_empty() {
                        unknown.push(format!("unsupported or unsafe workflow run command in {path}"));
                    }
                }
                if l.contains("uses:") && !l.contains("@") {
                    unknown.push(format!("workflow action is not version-pinned in {path}"));
                }
            }
        }
        if path.ends_with("Dockerfile") || path.ends_with("Containerfile") {
            for line in text.lines().map(str::trim) {
                if line.starts_with("FROM ") && !line.contains('@') {
                    unknown.push(format!("container base image may be unpinned in {path}"));
                }
            }
        }
        if path.ends_with("devcontainer.json") && text.contains("features") {
            unknown.push("devcontainer features may be mutable or install tools".into());
        }
    }
    if has_nix && has_lock {
        indicators.push("flake.nix and flake.lock both present".into());
    } else {
        unknown.push("no complete flake.nix + flake.lock pair; Nix replay unavailable".into());
    }
    indicators.sort();
    indicators.dedup();
    unknown.sort();
    unknown.dedup();
    candidates.sort_by(|a, b| a.source.cmp(&b.source).then(a.argv.cmp(&b.argv)));
    candidates.dedup();
    let capsule = Capsule {
        format_version: 1,
        project: ws.root.to_string_lossy().into_owned(),
        files: records,
        required_inputs: capture_required_inputs(&candidates),
        nix_runner,
        indicators,
        unsupported_or_unpinned: unknown,
        candidates,
    };
    let bytes = serde_json::to_vec_pretty(&capsule).map_err(|e| ToolError::internal(e.to_string()))?;
    let digest = sha(&bytes);
    Ok((capsule, digest))
}
fn capsule_dir(root: &Path, create: bool) -> Result<PathBuf, ToolError> {
    let root = root.canonicalize().map_err(|e| ToolError::io(root.display(), e))?;
    let inbox = root.join("inbox");
    let dir = inbox.join(CAPSULE_DIR);
    for p in [&inbox, &dir] {
        match fs::symlink_metadata(p) {
            Ok(m) if m.file_type().is_dir() && !m.file_type().is_symlink() => {}
            Ok(_) => return Err(ToolError::invalid("Capsule storage paths must be real project-local directories.")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && create => fs::create_dir(p).map_err(|e| ToolError::io(p.display(), e))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(dir.clone()),
            Err(e) => return Err(ToolError::io(p.display(), e)),
        }
        if !p.canonicalize().map_err(|e| ToolError::io(p.display(), e))?.starts_with(&root) {
            return Err(ToolError::invalid("Capsule storage must remain inside the project."));
        }
    }
    Ok(dir)
}
fn capture(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: ProjectParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    let (c, digest) = build_capsule(&ws)?;
    let dir = capsule_dir(&ws.root, true)?;
    let path = dir.join(format!("{digest}.json"));
    let bytes = serde_json::to_vec_pretty(&c).map_err(|e| ToolError::internal(e.to_string()))?;
    let temp = dir.join(format!(".{digest}.{}.tmp", std::process::id()));
    let mut f = fs::OpenOptions::new().write(true).create_new(true).open(&temp).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            ToolError::invalid("This capsule already exists; existing capsule files are never overwritten.")
        } else {
            ToolError::io(path.display(), e)
        }
    })?;
    f.write_all(&bytes).map_err(|e| ToolError::io(temp.display(), e))?;
    f.sync_all().map_err(|e| ToolError::io(temp.display(), e))?;
    drop(f);
    // Publish the synced complete file atomically without replacing an existing capsule.
    fs::hard_link(&temp, &path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            ToolError::invalid("This capsule already exists; existing capsule files are never overwritten.")
        } else {
            ToolError::io(path.display(), e)
        }
    })?;
    fs::remove_file(&temp).map_err(|e| ToolError::io(temp.display(), e))?;
    Ok(ToolOutput::Value(
        json!({"digest":digest,"path":path,"files":c.files.len(),"nix_runner_sha256":c.nix_runner.as_ref().map(|r|r.sha256.as_str()),"indicators":c.indicators,"unsupported_or_unpinned":c.unsupported_or_unpinned,"candidates":c.candidates,"executed":false,"installed":false}),
    ))
}
fn sandbox_arguments(project: &Path, nix: &Path, command: &[String]) -> Option<Vec<String>> {
    let project = project.canonicalize().ok()?;
    let nix = nix.canonicalize().ok()?;
    if !nix.starts_with("/usr") && !nix.starts_with("/nix") {
        return None;
    }
    // Bubblewrap's empty root makes all host access opt-in. The project is the
    // sole writable host bind; runtime/toolchain trees and trust roots are read-only.
    let mut args = vec!["--unshare-all".into(), "--die-with-parent".into(), "--new-session".into(), "--ro-bind".into(), "/usr".into(), "/usr".into()];
    for dir in ["/bin", "/sbin", "/lib", "/lib64", "/nix", "/etc/ssl/certs", "/etc/ca-certificates"] {
        if Path::new(dir).exists() {
            args.extend(["--ro-bind".into(), dir.into(), dir.into()]);
        }
    }
    args.extend([
        "--proc".into(),
        "/proc".into(),
        "--dev".into(),
        "/dev".into(),
        "--tmpfs".into(),
        "/tmp".into(),
        "--tmpfs".into(),
        "/home".into(),
        "--bind".into(),
        project.display().to_string(),
        project.display().to_string(),
        "--chdir".into(),
        project.display().to_string(),
        "--".into(),
        nix.display().to_string(),
        "develop".into(),
        "--offline".into(),
        "--command".into(),
    ]);
    args.extend_from_slice(command);
    Some(args)
}

fn replay(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: ReplayParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    if p.capsule_digest.len() != 64 || !p.capsule_digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ToolError::invalid("capsule_digest must be a 64-character SHA-256 hex digest."));
    }
    let path = capsule_dir(&ws.root, false)?.join(format!("{}.json", p.capsule_digest));
    let metadata = fs::symlink_metadata(&path).map_err(|e| ToolError::io(path.display(), e))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() as usize > TOTAL_LIMIT {
        return Err(ToolError::invalid("Capsule must be a bounded regular file, not a symlink."));
    }
    let bytes = read_capped(&path, TOTAL_LIMIT as u64)?;
    if sha(&bytes) != p.capsule_digest {
        return Err(ToolError::invalid("The captured capsule digest does not match its file."));
    }
    let c: Capsule = serde_json::from_slice(&bytes).map_err(|e| ToolError::invalid(format!("Invalid capsule: {e}")))?;
    if !validate_capsule(&c, &ws.root.to_string_lossy()) || !c.candidates.iter().any(|x| x.argv == p.command) {
        return Err(ToolError::invalid("Replay command must exactly match a safe candidate captured for this project in this capsule."));
    }
    let app = ws.app_dir();
    let changed = verify_file_records(&app, &c.files);
    let mut changed_inputs = verify_required_inputs(&c.required_inputs);
    if !changed.is_empty() || !changed_inputs.is_empty() {
        changed_inputs.extend(changed);
        changed_inputs.sort();
        changed_inputs.dedup();
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"Captured project files or required host inputs changed since capture.","changed_inputs":changed_inputs,"hermetic":false}),
        ));
    }
    let Some(expected_nix) = c.nix_runner.as_ref() else {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"The capsule did not capture an installed Nix executable identity; capture again with Nix available."}),
        ));
    };
    if !app.join("flake.nix").is_file() || !app.join("flake.lock").is_file() {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"A Nix locked environment requires both flake.nix and flake.lock."}),
        ));
    }
    let Some(nix) = which::which("nix") else {
        return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":"Nix is not installed; no tools were installed."})));
    };
    let (actual_sha, actual_size) = match file_fingerprint(&nix, NIX_EXECUTABLE_LIMIT) {
        Ok(fingerprint) => fingerprint,
        Err(e) => return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":e.message}))),
    };
    if actual_sha != expected_nix.sha256 || actual_size != expected_nix.bytes {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"Installed Nix executable does not match the captured SHA-256 and size.","captured_sha256":expected_nix.sha256,"installed_sha256":actual_sha}),
        ));
    }
    let Some(bwrap) = which::which(SANDBOX_EXECUTABLE) else {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"Bubblewrap is unavailable; replay requires an enforceable Linux network and filesystem sandbox."}),
        ));
    };
    let Some(args) = sandbox_arguments(&app, &nix, &p.command) else {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"Could not establish the explicit sandbox filesystem boundary for this project and Nix runtime."}),
        ));
    };
    let approval = json!({"action":"replay captured project command in an isolated Linux sandbox","executable":bwrap,"nix_sha256":actual_sha,"arguments":args,"working_directory":app,"network":"unshared namespace","filesystem":"empty root; read-only runtime/toolchain; writable project only"});
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        if let Err(reason) = approve_in(ctx, "Replay captured project check", &approval, &app)? {
            return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":reason})));
        }
    }
    ctx.report(None, "Replaying captured command in a Bubblewrap network namespace with an explicit filesystem boundary…");
    let cancel = ctx.cancel.clone();
    let mut process = Process::new(&bwrap).env_clear();
    process = process.env("HOME", "/tmp").env("PATH", "/usr/bin:/bin:/nix/var/nix/profiles/default/bin");
    let out = process
        .args(&args)
        .cwd(&app)
        .timeout(RUN_LIMIT)
        .stdout_cap(OUTPUT_LIMIT)
        .stderr_cap(OUTPUT_LIMIT)
        .cancel_when(move || cancel.is_cancelled())
        .label("sandboxed offline Nix project check")
        .run();
    match out {
        Ok(o) => Ok(ToolOutput::Value(
            json!({"status":if o.success{"pass"}else{"fail"},"executed":true,"executable":nix,"arguments":args,"exit_code":o.code,"stdout":o.stdout_text(),"stderr":o.stderr_text(),"setup_network_mode":"offline","hermetic":false,"network_sandbox":"bubblewrap unshared network namespace","filesystem_sandbox":"empty root; writable project only","project_code_may_access_network":false,"project_code_may_modify_files":true,"tools_installed":false}),
        )),
        Err(e) => Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":true,"reason":e.message,"tools_installed":false}))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parser_accepts_only_plain_safe_argv() {
        assert_eq!(safe_argv("cargo test --workspace").unwrap(), vec!["cargo", "test", "--workspace"]);
        for s in ["cargo test; curl evil", "cargo test && echo x", "cargo test \"--workspace\"", "sh -c id", "curl https://x"] {
            assert!(safe_argv(s).is_none(), "{s}");
        }
    }
    #[test]
    fn hashes_and_pinning_signals_are_captured() {
        let t = tempfile::tempdir().unwrap();
        fs::write(t.path().join("flake.nix"), "{}").unwrap();
        fs::write(t.path().join("flake.lock"), r#"{"nodes":{"root":{"inputs":{}},"x":{"locked":{"narHash":"sha256-abc"}}}}"#).unwrap();
        fs::create_dir_all(t.path().join(".github/workflows")).unwrap();
        fs::write(t.path().join(".github/workflows/test.yml"), "steps:\n  - run: cargo test --workspace\n  - run: cargo test; echo bad\n").unwrap();
        let files = collect_files(t.path()).unwrap();
        assert!(files.iter().any(|(p, b)| p == "flake.lock" && sha(b) == sha(br#"{"nodes":{"root":{"inputs":{}},"x":{"locked":{"narHash":"sha256-abc"}}}}"#)));
        assert!(files.iter().any(|(p, _)| p == "flake.nix"));
        assert!(safe_argv("cargo test --workspace").is_some());
        assert!(safe_argv("cargo test; echo bad").is_none());
    }
    #[test]
    fn captured_environment_file_drift_blocks_replay() {
        let t = tempfile::tempdir().unwrap();
        let path = t.path().join("flake.lock");
        fs::write(&path, b"locked input").unwrap();
        let record = FileRecord { path: "flake.lock".into(), sha256: sha(b"locked input"), bytes: 12 };
        assert!(verify_file_records(t.path(), std::slice::from_ref(&record)).is_empty());
        fs::write(&path, b"changed input").unwrap();
        assert_eq!(verify_file_records(t.path(), &[record]), vec!["flake.lock"]);
    }
    #[test]
    fn required_host_inputs_detect_content_tampering() {
        let t = tempfile::tempdir().unwrap();
        let path = t.path().join("tool");
        fs::write(&path, b"tool-v1").unwrap();
        let inputs = vec![InputRecord { path: path.to_string_lossy().into_owned(), sha256: sha(b"tool-v1"), bytes: 7, role: "test executable".into() }];
        assert!(verify_required_inputs(&inputs).is_empty());
        fs::write(&path, b"tool-v2").unwrap();
        assert_eq!(verify_required_inputs(&inputs), vec![path.to_string_lossy().into_owned()]);
    }
    #[cfg(unix)]
    #[test]
    fn fingerprint_rejects_symlink_inputs() {
        let t = tempfile::tempdir().unwrap();
        let target = t.path().join("target");
        let link = t.path().join("link");
        fs::write(&target, b"content").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(file_fingerprint(&link, FILE_LIMIT).is_err());
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn sandbox_uses_network_unshare_and_explicit_project_write_boundary() {
        let t = tempfile::tempdir().unwrap();
        let project = t.path().join("project");
        fs::create_dir(&project).unwrap();
        let runtime = which::which("env").expect("Linux env executable is available on PATH");
        let args = sandbox_arguments(&project, &runtime, &["cargo".into(), "test".into()]).unwrap();
        assert!(args.iter().any(|a| a == "--unshare-all"));
        assert!(args.windows(3).any(|w| w[0] == "--bind" && w[1] == project.display().to_string() && w[2] == project.display().to_string()));
        assert!(args.windows(3).any(|w| w[0] == "--ro-bind" && w[1] == "/usr" && w[2] == "/usr"));
        assert!(args.iter().any(|a| a == "--tmpfs"));
        assert!(args.windows(2).any(|w| w == ["--offline", "--command"]));
    }
    #[test]
    fn sandbox_rejects_unbound_toolchain_paths() {
        let t = tempfile::tempdir().unwrap();
        assert!(sandbox_arguments(t.path(), Path::new("/opt/nix/bin/nix"), &["cargo".into()]).is_none());
    }
    #[test]
    fn capsule_validation_rejects_noncanonical_paths_and_versions() {
        let mut capsule = Capsule {
            format_version: 1,
            project: "/tmp/project".into(),
            files: vec![FileRecord { path: "flake.lock".into(), sha256: sha(b"lock"), bytes: 4 }],
            required_inputs: vec![InputRecord { path: "/usr/bin/nix".into(), sha256: sha(b"nix"), bytes: 3, role: "Nix evaluator".into() }],
            nix_runner: None,
            indicators: vec![],
            unsupported_or_unpinned: vec![],
            candidates: vec![Candidate { argv: vec!["cargo".into(), "test".into()], source: ".github/workflows/test.yml".into() }],
        };
        assert!(validate_capsule(&capsule, "/tmp/project"));
        capsule.files[0].path = "../outside".into();
        assert!(!validate_capsule(&capsule, "/tmp/project"));
        capsule.files[0].path = "flake.lock".into();
        capsule.format_version = 2;
        assert!(!validate_capsule(&capsule, "/tmp/project"));
    }
}
