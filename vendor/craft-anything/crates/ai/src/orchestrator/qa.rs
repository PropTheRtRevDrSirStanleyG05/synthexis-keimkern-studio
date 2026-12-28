//! Fixed, project-path-scoped QA recipes. No model-supplied command string is ever executed.

use craft_anything_engine::evidence::{ErrorCode, ToolError};
use craft_anything_engine::workspace::Workspace;
use craft_anything_platform::process::Process;
use craft_anything_platform::which;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const REPORT_SCHEMA: u32 = 1;
const MAX_FILES: usize = 10_000;
const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_SNAPSHOT_BYTES: u64 = 256 * 1024 * 1024;
const MAX_STDOUT_BYTES: usize = 128 * 1024;
const MAX_STDERR_BYTES: usize = 128 * 1024;
const MAX_TMPFS_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_HOME_TMPFS_BYTES: u64 = 64 * 1024 * 1024;
const RUN_TIMEOUT: Duration = Duration::from_secs(10 * 60);
const CPU_LIMIT_SECONDS: u64 = 600;
const ADDRESS_SPACE_LIMIT_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const FILE_SIZE_LIMIT_BYTES: u64 = 512 * 1024 * 1024;
const PROCESS_LIMIT: u64 = 128;
static STAGE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QaStatus {
    Passed,
    Failed,
    Inconclusive,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputFingerprint {
    pub sha256: String,
    pub files: usize,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaReport {
    pub schema_version: u32,
    pub mission_id: String,
    pub task_id: String,
    pub attempt: u8,
    pub status: QaStatus,
    pub recipe: String,
    pub manifest_path: String,
    pub target_paths: Vec<String>,
    pub input_fingerprint: Option<InputFingerprint>,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub output_truncated: bool,
    pub duration_ms: u64,
    pub reason: Option<String>,
    pub network: String,
    pub filesystem: String,
}

struct StagedProject {
    parent: PathBuf,
    source: PathBuf,
    fingerprint: InputFingerprint,
}
impl Drop for StagedProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.parent);
    }
}

struct SnapshotBuilder {
    hasher: Sha256,
    files: usize,
    bytes: u64,
    seen: BTreeSet<PathBuf>,
}
impl SnapshotBuilder {
    fn new() -> Self {
        Self { hasher: Sha256::new(), files: 0, bytes: 0, seen: BTreeSet::new() }
    }
    fn finish(self) -> InputFingerprint {
        InputFingerprint { sha256: format!("{:x}", self.hasher.finalize()), files: self.files, bytes: self.bytes }
    }
}

/// Run the one supported recipe: `cargo test --workspace --locked --offline`.
/// Source files are copied only from declared paths, then bind-mounted read-only inside Bubblewrap.
/// Only the bounded tmpfs is writable. Missing OS isolation returns `Inconclusive`; there is no fallback.
pub fn run_cargo_tests(
    project: &Path,
    mission_id: &str,
    task_id: &str,
    attempt: u8,
    target_paths: &[String],
    manifest_path: &str,
    cancel: &craft_anything_engine::CancelToken,
) -> Result<QaReport, ToolError> {
    let report_base = |status, reason: Option<String>, fingerprint: Option<InputFingerprint>| QaReport {
        schema_version: REPORT_SCHEMA,
        mission_id: mission_id.to_owned(),
        task_id: task_id.to_owned(),
        attempt,
        status,
        recipe: "cargo_test_workspace_locked_offline".into(),
        manifest_path: manifest_path.to_owned(),
        target_paths: target_paths.to_vec(),
        input_fingerprint: fingerprint,
        exit_code: None,
        stdout: String::new(),
        stderr: String::new(),
        output_truncated: false,
        duration_ms: 0,
        reason,
        network: "unshared network namespace".into(),
        filesystem: "declared source snapshot read-only; bounded temporary storage writable".into(),
    };

    if !manifest_path.ends_with("Cargo.toml") || !target_path_allowed(manifest_path, target_paths) {
        return Err(ToolError::new(ErrorCode::NoPermission, "The Cargo manifest must be an explicit task target or inside a declared target directory."));
    }
    let lock_path = sibling_lock_path(manifest_path)?;
    if !target_path_allowed(&lock_path, target_paths) {
        return Err(ToolError::new(ErrorCode::NoPermission, "Declare the Cargo.lock file in the Verifier task targets before running tests."));
    }
    cancel.check()?;

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (project, target_paths, manifest_path);
        return Ok(report_base(
            QaStatus::Inconclusive,
            Some("Automatic test execution requires Linux Bubblewrap; no unsandboxed fallback is available.".into()),
            None,
        ));
    }

    #[cfg(target_os = "linux")]
    {
        let staged = match stage_project(project, target_paths) {
            Ok(staged) => staged,
            Err(error) => return Ok(report_base(QaStatus::Inconclusive, Some(error.message), None)),
        };
        let staged_manifest = staged.source.join(manifest_path);
        let staged_lock = staged.source.join(&lock_path);
        if !staged_manifest.is_file() || !staged_lock.is_file() {
            return Ok(report_base(
                QaStatus::Inconclusive,
                Some("The declared snapshot must contain both the selected Cargo.toml and its adjacent Cargo.lock.".into()),
                Some(staged.fingerprint.clone()),
            ));
        }
        let cargo = match rustup_cargo() {
            Ok(path) => path,
            Err(reason) => return Ok(report_base(QaStatus::Inconclusive, Some(reason), Some(staged.fingerprint.clone()))),
        };
        let toolchain = cargo.parent().and_then(Path::parent).ok_or_else(|| ToolError::unavailable("The installed Cargo path has no toolchain directory."))?;
        let bwrap = match trusted_system_tool("bwrap") {
            Ok(path) => path,
            Err(reason) => return Ok(report_base(QaStatus::Inconclusive, Some(reason), Some(staged.fingerprint.clone()))),
        };
        let prlimit = match trusted_system_tool("prlimit") {
            Ok(path) => path,
            Err(reason) => return Ok(report_base(QaStatus::Inconclusive, Some(reason), Some(staged.fingerprint.clone()))),
        };
        let linker = match trusted_system_tool("cc") {
            Ok(path) => path,
            Err(reason) => return Ok(report_base(QaStatus::Inconclusive, Some(reason), Some(staged.fingerprint.clone()))),
        };
        let args = match sandbox_args(&staged.source, toolchain, &prlimit, &linker, manifest_path) {
            Ok(args) => args,
            Err(reason) => return Ok(report_base(QaStatus::Inconclusive, Some(reason), Some(staged.fingerprint.clone()))),
        };
        let start = Instant::now();
        let process = Process::new(&bwrap)
            .env_clear()
            .env("PATH", "/opt/rust/bin:/usr/bin:/bin")
            .env("HOME", "/tmp/home")
            .args(&args)
            .timeout(RUN_TIMEOUT)
            .stdout_cap(MAX_STDOUT_BYTES)
            .stderr_cap(MAX_STDERR_BYTES)
            .cancel_when({
                let cancel = cancel.clone();
                move || cancel.is_cancelled()
            })
            .label("isolated Orchestrator Cargo QA")
            .run();
        let duration_ms = start.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let mut report = report_base(QaStatus::Inconclusive, None, Some(staged.fingerprint.clone()));
        report.duration_ms = duration_ms;
        match process {
            Ok(output) => {
                report.exit_code = output.code;
                report.stdout = output.stdout_text();
                report.stderr = output.stderr_text();
                report.output_truncated = output.stdout_truncated || output.stderr_truncated;
                let setup_error = format!("{}{}", report.stdout, report.stderr);
                if !output.success && (setup_error.starts_with("bwrap:") || setup_error.starts_with("prlimit:")) {
                    report.reason =
                        Some("The OS sandbox or resource limits could not be established; project code did not receive an unsandboxed retry.".into());
                } else {
                    report.status = if output.success { QaStatus::Passed } else { QaStatus::Failed };
                }
            }
            Err(error) => {
                report.reason = Some(format!("Sandboxed QA did not complete: {}", error.message));
            }
        }
        Ok(report)
    }
}

/// Fingerprint the current declared inputs again before a Verifier result can be recorded.
pub fn fingerprint_declared(project: &Path, target_paths: &[String]) -> Result<InputFingerprint, ToolError> {
    let staged = stage_project(project, target_paths)?;
    Ok(staged.fingerprint.clone())
}

fn sibling_lock_path(manifest: &str) -> Result<String, ToolError> {
    let path = safe_relative(manifest)?;
    let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).map_or_else(PathBuf::new, Path::to_path_buf);
    Ok(parent.join("Cargo.lock").to_string_lossy().replace('\\', "/"))
}

fn safe_relative(value: &str) -> Result<PathBuf, ToolError> {
    if value.is_empty() || value.len() > 512 || value.contains('\\') || value.starts_with('/') || value.contains(':') {
        return Err(ToolError::invalid("QA paths must be project-relative normal paths."));
    }
    let path = Path::new(value);
    if path.components().any(|component| !matches!(component, Component::Normal(_))) {
        return Err(ToolError::invalid("QA paths cannot contain traversal or root components."));
    }
    Ok(path.to_path_buf())
}

fn target_path_allowed(path: &str, targets: &[String]) -> bool {
    if safe_relative(path).is_err() {
        return false;
    }
    targets.iter().any(|target| {
        if safe_relative(target.trim_end_matches('/')).is_err() {
            return false;
        }
        let directory = target.ends_with('/');
        let target = target.trim_end_matches('/');
        path == target || directory && path.starts_with(&format!("{target}/"))
    })
}

fn stage_project(project: &Path, target_paths: &[String]) -> Result<StagedProject, ToolError> {
    if target_paths.is_empty() {
        return Err(ToolError::new(ErrorCode::NoPermission, "The Verifier task has no declared project paths to stage."));
    }
    let workspace = Workspace::open(project)?;
    let root = workspace.root.canonicalize().map_err(|error| ToolError::io(workspace.root.display(), error))?;
    let stage_parent = create_stage_dir()?;
    let source = stage_parent.join("source");
    fs::create_dir(&source).map_err(|error| ToolError::io(source.display(), error))?;
    let mut builder = SnapshotBuilder::new();
    let mut copied_targets = BTreeSet::new();
    let result = (|| -> Result<(), ToolError> {
        for target in target_paths {
            let relative = safe_relative(target.trim_end_matches('/'))?;
            if !copied_targets.insert(relative.clone()) {
                continue;
            }
            let (base, original) = resolve_target(&workspace, &root, target.trim_end_matches('/'))?;
            copy_entry(&base, &original, &relative, &source, &mut builder, true)?;
        }
        Ok(())
    })();
    if let Err(error) = result {
        let _ = fs::remove_dir_all(&stage_parent);
        return Err(error);
    }
    Ok(StagedProject { parent: stage_parent, source, fingerprint: builder.finish() })
}

fn resolve_target(workspace: &Workspace, root: &Path, relative: &str) -> Result<(PathBuf, PathBuf), ToolError> {
    let relative = safe_relative(relative)?;
    let root_candidate = root.join(&relative);
    let starts_with_app = relative.components().next().is_some_and(|component| component.as_os_str() == "app");
    let root_exists = fs::symlink_metadata(&root_candidate).is_ok();
    let (base, candidate) = if workspace.manifest.app_in_root || root_exists || starts_with_app {
        (root.to_path_buf(), root_candidate)
    } else {
        let app = workspace.app_dir().canonicalize().map_err(|error| ToolError::io(workspace.app_dir().display(), error))?;
        (app.clone(), app.join(&relative))
    };
    let mut cursor = base.clone();
    for component in relative.components() {
        let Component::Normal(part) = component else { return Err(ToolError::invalid("QA paths must contain only normal components.")) };
        cursor.push(part);
        let metadata = fs::symlink_metadata(&cursor).map_err(|error| ToolError::io(cursor.display(), error))?;
        if metadata.file_type().is_symlink() {
            return Err(ToolError::new(ErrorCode::NoPermission, format!("Symlink inputs are refused in QA scope: {}", relative.display())));
        }
    }
    let canonical = candidate.canonicalize().map_err(|error| ToolError::io(candidate.display(), error))?;
    if !canonical.starts_with(&base) || !canonical.starts_with(root) {
        return Err(ToolError::new(ErrorCode::NoPermission, "A declared QA path resolves outside the project."));
    }
    Ok((base, candidate))
}

fn copy_entry(base: &Path, source: &Path, relative: &Path, stage: &Path, builder: &mut SnapshotBuilder, explicit: bool) -> Result<(), ToolError> {
    let name = relative.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    if sensitive_component(name, relative) {
        return if explicit {
            Err(ToolError::new(ErrorCode::NoPermission, format!("Sensitive or environment-specific path is excluded from QA scope: {}", relative.display())))
        } else {
            Ok(())
        };
    }
    let metadata = fs::symlink_metadata(source).map_err(|error| ToolError::io(source.display(), error))?;
    if metadata.file_type().is_symlink() {
        return Err(ToolError::new(ErrorCode::NoPermission, format!("Symlinks are refused in QA scope: {}", relative.display())));
    }
    let destination = stage.join(relative);
    if metadata.is_dir() {
        fs::create_dir_all(&destination).map_err(|error| ToolError::io(destination.display(), error))?;
        let mut entries = fs::read_dir(source)
            .map_err(|error| ToolError::io(source.display(), error))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| ToolError::io(source.display(), error))?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let child_name = entry.file_name();
            let child = Path::new(&child_name);
            let child_rel = relative.join(child);
            if excluded_component(child.to_string_lossy().as_ref()) || sensitive_component(child.to_string_lossy().as_ref(), &child_rel) {
                continue;
            }
            let child_source = entry.path();
            let child_metadata = fs::symlink_metadata(&child_source).map_err(|error| ToolError::io(child_source.display(), error))?;
            if child_metadata.file_type().is_symlink() {
                return Err(ToolError::new(ErrorCode::NoPermission, format!("Symlinks are refused in QA scope: {}", child_rel.display())));
            }
            let canonical = child_source.canonicalize().map_err(|error| ToolError::io(child_source.display(), error))?;
            if !canonical.starts_with(base) {
                return Err(ToolError::new(ErrorCode::NoPermission, format!("QA input escaped its declared project root: {}", child_rel.display())));
            }
            copy_entry(base, &child_source, &child_rel, stage, builder, false)?;
        }
        Ok(())
    } else if metadata.is_file() {
        if metadata.len() > MAX_FILE_BYTES {
            return Err(ToolError::new(ErrorCode::OverLimit, format!("QA input exceeds the per-file size limit: {}", relative.display())));
        }
        if builder.seen.contains(relative) {
            return Ok(());
        }
        if builder.files >= MAX_FILES || builder.bytes.saturating_add(metadata.len()) > MAX_SNAPSHOT_BYTES {
            return Err(ToolError::new(ErrorCode::OverLimit, "Declared QA inputs exceed the 10,000-file or 256 MiB snapshot limit."));
        }
        let input = open_snapshot_file(source).map_err(|error| ToolError::io(source.display(), error))?;
        let opened = input.metadata().map_err(|error| ToolError::io(source.display(), error))?;
        if !opened.is_file() || opened.len() != metadata.len() {
            return Err(ToolError::invalid("A QA input changed while it was being opened."));
        }
        let mut bytes = Vec::with_capacity(metadata.len() as usize);
        input.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes).map_err(|error| ToolError::io(source.display(), error))?;
        let after = fs::symlink_metadata(source).map_err(|error| ToolError::io(source.display(), error))?;
        if after.file_type().is_symlink() || !after.is_file() || after.len() != bytes.len() as u64 || bytes.len() as u64 > MAX_FILE_BYTES {
            return Err(ToolError::invalid("A QA input changed during snapshot; retry with stable project files."));
        }
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent).map_err(|error| ToolError::io(parent.display(), error))?;
        }
        let mut output = OpenOptions::new().write(true).create_new(true).open(&destination).map_err(|error| ToolError::io(destination.display(), error))?;
        output.write_all(&bytes).map_err(|error| ToolError::io(destination.display(), error))?;
        output.sync_all().map_err(|error| ToolError::io(destination.display(), error))?;
        builder.hasher.update(relative.to_string_lossy().replace('\\', "/").as_bytes());
        builder.hasher.update([0]);
        let digest = Sha256::digest(&bytes);
        builder.hasher.update(digest);
        builder.bytes = builder.bytes.saturating_add(bytes.len() as u64);
        builder.files += 1;
        builder.seen.insert(relative.to_path_buf());
        Ok(())
    } else {
        Err(ToolError::new(ErrorCode::NoPermission, format!("Non-regular files are refused in QA scope: {}", relative.display())))
    }
}

fn open_snapshot_file(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        const O_NOFOLLOW: i32 = 0x20000;
        options.custom_flags(O_NOFOLLOW);
    }
    options.open(path)
}

fn excluded_component(name: &str) -> bool {
    matches!(name.to_ascii_lowercase().as_str(), ".git" | ".craft" | "target" | "node_modules" | ".venv" | "venv" | "__pycache__" | ".cache")
}
fn sensitive_component(name: &str, relative: &Path) -> bool {
    let lower = name.to_ascii_lowercase();
    let extension = Path::new(name).extension().and_then(|extension| extension.to_str()).unwrap_or_default().to_ascii_lowercase();
    if lower == ".env"
        || lower.starts_with(".env.")
        || lower.starts_with("id_")
        || lower.starts_with("credential")
        || lower.starts_with("secret")
        || matches!(lower.as_str(), ".npmrc" | ".netrc" | ".ssh" | ".aws" | ".azure" | ".gnupg" | "keystore" | "credentials" | "credentials.json")
        || matches!(extension.as_str(), "pem" | "key" | "p12" | "pfx" | "jks" | "keystore" | "p8")
    {
        return true;
    }
    let components = relative.components().filter_map(|component| component.as_os_str().to_str()).map(str::to_ascii_lowercase).collect::<Vec<_>>();
    components.windows(2).any(|pair| pair[0] == ".cargo" && matches!(pair[1].as_str(), "credentials" | "credentials.toml" | "config" | "config.toml"))
}

fn create_stage_dir() -> Result<PathBuf, ToolError> {
    let temp = std::env::temp_dir().canonicalize().map_err(|error| ToolError::io("temporary directory", error))?;
    for _ in 0..64 {
        let path = temp.join(format!("craft-orchestrator-qa-{}-{}", std::process::id(), STAGE_SEQUENCE.fetch_add(1, Ordering::Relaxed)));
        match fs::create_dir(&path) {
            Ok(()) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).map_err(|error| ToolError::io(path.display(), error))?;
                }
                return Ok(path);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(ToolError::io(path.display(), error)),
        }
    }
    Err(ToolError::new(ErrorCode::OverLimit, "Could not allocate a unique QA staging directory."))
}

#[cfg(target_os = "linux")]
fn trusted_system_tool(name: &str) -> Result<PathBuf, String> {
    let path = which::which(name).ok_or_else(|| format!("{name} is unavailable; isolated Cargo QA is disabled."))?;
    let canonical = path.canonicalize().map_err(|error| format!("Could not resolve {name}: {error}"))?;
    if !canonical.starts_with("/usr/bin") && !canonical.starts_with("/bin") {
        return Err(format!("{name} must resolve to an installed system executable under /usr/bin or /bin."));
    }
    Ok(canonical)
}

#[cfg(target_os = "linux")]
fn rustup_cargo() -> Result<PathBuf, String> {
    let home = dirs::home_dir()
        .ok_or_else(|| "The user home is unavailable; isolated Cargo QA is disabled.".to_owned())?
        .canonicalize()
        .map_err(|error| format!("Could not resolve the user home: {error}"))?;
    let rustup = which::which("rustup")
        .ok_or_else(|| "Rustup is unavailable; isolated Cargo QA is disabled.".to_owned())?
        .canonicalize()
        .map_err(|error| format!("Could not resolve Rustup: {error}"))?;
    let trusted_rustup_dirs = [home.join(".cargo/bin"), PathBuf::from("/usr/local/bin"), PathBuf::from("/usr/bin"), PathBuf::from("/bin")];
    if !rustup.is_file() || !trusted_rustup_dirs.iter().any(|directory| directory.canonicalize().ok().is_some_and(|directory| rustup.starts_with(directory))) {
        return Err("Rustup must resolve inside the user's Cargo bin directory or a trusted system bin directory.".into());
    }
    let rustup_home = [home.join(".rustup"), PathBuf::from("/usr/local/rustup")]
        .into_iter()
        .filter_map(|path| path.canonicalize().ok())
        .find(|path| path.join("toolchains").is_dir())
        .ok_or_else(|| "No installed Rust toolchains directory is available.".to_owned())?;
    let output = Process::new(&rustup)
        .env_clear()
        .env("HOME", home.display().to_string())
        .env("RUSTUP_HOME", rustup_home.display().to_string())
        .env("PATH", "/usr/bin:/bin")
        .args(["which", "cargo"])
        .timeout(Duration::from_secs(5))
        .stdout_cap(4096)
        .stderr_cap(4096)
        .run()
        .map_err(|error| format!("Could not locate the installed Cargo toolchain: {}", error.message))?;
    if !output.success {
        return Err("Rustup could not locate an installed Cargo toolchain.".into());
    }
    let cargo = PathBuf::from(output.stdout_text().trim()).canonicalize().map_err(|error| format!("Could not resolve the installed Cargo binary: {error}"))?;
    let toolchains =
        rustup_home.join("toolchains").canonicalize().map_err(|error| format!("The installed Rust toolchains directory is unavailable: {error}"))?;
    if !cargo.is_file() || cargo.file_name().is_none_or(|name| name != "cargo") || !cargo.starts_with(&toolchains) {
        return Err("Rustup returned a Cargo binary outside the user's installed toolchains.".into());
    }
    Ok(cargo)
}

#[cfg(target_os = "linux")]
fn sandbox_args(project_copy: &Path, toolchain: &Path, prlimit: &Path, linker: &Path, manifest_path: &str) -> Result<Vec<String>, String> {
    let source = project_copy.canonicalize().map_err(|error| format!("Could not resolve the declared source snapshot: {error}"))?;
    let toolchain = toolchain.canonicalize().map_err(|error| format!("Could not resolve the read-only Rust toolchain: {error}"))?;
    if !source.is_dir()
        || !toolchain.is_dir()
        || !prlimit.starts_with("/usr/bin") && !prlimit.starts_with("/bin")
        || !linker.starts_with("/usr/bin") && !linker.starts_with("/bin")
    {
        return Err("The requested QA mounts are not canonical project/toolchain/system paths.".into());
    }
    let manifest = safe_relative(manifest_path).map_err(|error| error.message)?;
    let workdir = manifest
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(|| "/workspace".into(), |parent| format!("/workspace/{}", parent.to_string_lossy().replace('\\', "/")));
    let cargo_registry = dirs::home_dir().and_then(|home| {
        let home = home.canonicalize().ok()?;
        let registry = home.join(".cargo/registry").canonicalize().ok()?;
        (registry.is_dir() && registry.starts_with(&home)).then_some(registry)
    });
    let mut args = vec![
        "--unshare-all".into(),
        "--unshare-user".into(),
        "--die-with-parent".into(),
        "--new-session".into(),
        "--disable-userns".into(),
        "--cap-drop".into(),
        "ALL".into(),
    ];
    for directory in ["/usr", "/bin", "/sbin", "/lib", "/lib64"] {
        if Path::new(directory).exists() {
            args.extend(["--ro-bind".into(), directory.into(), directory.into()]);
        }
    }
    args.extend(["--dir".into(), "/opt".into(), "--ro-bind".into(), toolchain.display().to_string(), "/opt/rust".into()]);
    args.extend(["--dir".into(), "/workspace".into(), "--ro-bind".into(), source.display().to_string(), "/workspace".into()]);
    args.extend(["--size".into(), MAX_TMPFS_BYTES.to_string(), "--tmpfs".into(), "/tmp".into()]);
    args.extend(["--dir".into(), "/tmp/home".into(), "--dir".into(), "/tmp/cargo".into(), "--dir".into(), "/tmp/target".into()]);
    args.extend(["--size".into(), MAX_HOME_TMPFS_BYTES.to_string(), "--tmpfs".into(), "/home".into()]);
    if let Some(registry) = cargo_registry {
        args.extend(["--dir".into(), "/cargo-cache".into(), "--ro-bind".into(), registry.display().to_string(), "/cargo-cache/registry".into()]);
        args.extend(["--symlink".into(), "/cargo-cache/registry".into(), "/tmp/cargo/registry".into()]);
    }
    args.extend(["--proc".into(), "/proc".into(), "--dev".into(), "/dev".into()]);
    args.extend([
        "--clearenv".into(),
        "--setenv".into(),
        "PATH".into(),
        "/opt/rust/bin:/usr/bin:/bin".into(),
        "--setenv".into(),
        "HOME".into(),
        "/tmp/home".into(),
        "--setenv".into(),
        "CARGO_HOME".into(),
        "/tmp/cargo".into(),
        "--setenv".into(),
        "CARGO_TARGET_DIR".into(),
        "/tmp/target".into(),
        "--setenv".into(),
        "CARGO_NET_OFFLINE".into(),
        "true".into(),
        "--setenv".into(),
        "TMPDIR".into(),
        "/tmp".into(),
        "--setenv".into(),
        "RUSTC".into(),
        "/opt/rust/bin/rustc".into(),
        "--setenv".into(),
        "RUSTFLAGS".into(),
        format!("-C linker={}", linker.display()),
        "--chdir".into(),
        workdir,
        "--".into(),
        prlimit.display().to_string(),
        format!("--cpu={CPU_LIMIT_SECONDS}"),
        format!("--as={ADDRESS_SPACE_LIMIT_BYTES}"),
        format!("--nproc={PROCESS_LIMIT}"),
        format!("--fsize={FILE_SIZE_LIMIT_BYTES}"),
        "--".into(),
        "/opt/rust/bin/cargo".into(),
        "test".into(),
        "--workspace".into(),
        "--locked".into(),
        "--offline".into(),
        "--manifest-path".into(),
        format!("/workspace/{}", manifest.to_string_lossy().replace('\\', "/")),
    ]);
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (tempfile::TempDir, Workspace) {
        let temp = tempfile::tempdir().unwrap();
        let workspace = Workspace::create(temp.path(), "QA fixture", "Confined Cargo test fixture", craft_anything_engine::workspace::TargetRef::None).unwrap();
        let app = workspace.app_dir();
        fs::create_dir_all(app.join("src")).unwrap();
        fs::write(app.join("Cargo.toml"), "[package]\nname = \"qa-fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(app.join("Cargo.lock"), "version = 4\n\n[[package]]\nname = \"qa-fixture\"\nversion = \"0.1.0\"\n").unwrap();
        fs::write(app.join("src/lib.rs"), "#[test] fn it_works() { assert_eq!(2 + 2, 4); }\n").unwrap();
        (temp, workspace)
    }

    #[test]
    fn cargo_recipe_has_no_model_command_parameter_and_requires_declared_manifest_and_lock() {
        let (_temp, fixture) = fixture();
        let cancel = craft_anything_engine::CancelToken::default();
        assert!(run_cargo_tests(&fixture.root, "m", "t", 1, &["app/src/".into()], "app/Cargo.toml", &cancel).is_err());
        assert!(run_cargo_tests(&fixture.root, "m", "t", 1, &["app/Cargo.toml".into(), "app/src/".into()], "app/Cargo.toml", &cancel).is_err());
        assert!(
            run_cargo_tests(&fixture.root, "m", "t", 1, &["app/Cargo.toml".into(), "app/Cargo.lock".into(), "app/src/".into()], "../Cargo.toml", &cancel)
                .is_err()
        );
        assert!(target_path_allowed("src/lib.rs", &["src/".into()]));
        assert!(!target_path_allowed("../outside", &["src/".into()]));
    }

    #[test]
    fn declared_snapshot_excludes_unlisted_and_sensitive_files() {
        let (_temp, fixture) = fixture();
        fs::write(fixture.root.join(".env"), "SECRET=not-for-QA\n").unwrap();
        fs::write(fixture.root.join("private.txt"), "not-declared\n").unwrap();
        let staged = stage_project(&fixture.root, &["app/Cargo.toml".into(), "app/Cargo.lock".into(), "app/src/".into()]).unwrap();
        assert!(staged.source.join("app/Cargo.toml").is_file());
        assert!(!staged.source.join(".env").exists());
        assert!(!staged.source.join("private.txt").exists());
        assert_eq!(staged.fingerprint.files, 3);
    }

    #[test]
    fn symlink_inputs_and_sensitive_explicit_paths_fail_closed() {
        let (_temp, fixture) = fixture();
        fs::write(fixture.root.join(".env"), "SECRET=x\n").unwrap();
        assert!(stage_project(&fixture.root, &[".env".into()]).is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(fixture.root.join("app/src"), fixture.root.join("linked")).unwrap();
            assert!(stage_project(&fixture.root, &["linked/".into()]).is_err());
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cargo_test_runs_in_bubblewrap_when_available_and_never_falls_back() {
        let (_temp, fixture) = fixture();
        let cancel = craft_anything_engine::CancelToken::default();
        let prerequisites_available = ["bwrap", "prlimit", "cc"].into_iter().all(|tool| trusted_system_tool(tool).is_ok()) && rustup_cargo().is_ok();
        let report = run_cargo_tests(
            &fixture.root,
            "mission",
            "qa",
            1,
            &["app/Cargo.toml".into(), "app/Cargo.lock".into(), "app/src/".into()],
            "app/Cargo.toml",
            &cancel,
        )
        .unwrap();
        if prerequisites_available {
            assert_eq!(
                report.status,
                QaStatus::Passed,
                "the isolated fixture must actually pass when its sandbox prerequisites exist: {}",
                report.reason.as_deref().unwrap_or(&report.stderr)
            );
            assert_eq!(report.exit_code, Some(0));
            assert!(report.stdout.contains("test result: ok"));
            assert_eq!(report.input_fingerprint.as_ref().map(|fp| fp.files), Some(3));
        } else {
            assert_eq!(report.status, QaStatus::Inconclusive, "missing sandbox prerequisites must fail closed, never run outside isolation");
            assert!(report.reason.is_some());
            assert_eq!(report.exit_code, None);
        }
        assert_eq!(fs::read_to_string(fixture.app_dir().join("src/lib.rs")).unwrap(), "#[test] fn it_works() { assert_eq!(2 + 2, 4); }\n");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sandbox_arguments_fix_the_recipe_and_limit_access() {
        let (_temp, fixture) = fixture();
        let cargo = rustup_cargo().unwrap();
        let toolchain = cargo.parent().unwrap().parent().unwrap();
        let prlimit = trusted_system_tool("prlimit").unwrap();
        let linker = trusted_system_tool("cc").unwrap();
        let args = sandbox_args(&fixture.app_dir(), toolchain, &prlimit, &linker, "Cargo.toml").unwrap();
        assert!(args.iter().any(|arg| arg == "--unshare-all"));
        assert!(args.iter().any(|arg| arg == "--unshare-user"));
        assert!(args.iter().any(|arg| arg == "--disable-userns"));
        assert!(args.windows(3).any(|w| w[0] == "--ro-bind" && w[2] == "/workspace"));
        assert!(args.windows(2).any(|w| w[0] == "--size" && w[1] == MAX_TMPFS_BYTES.to_string()));
        assert!(args.windows(3).any(|w| w[0] == "--size" && w[1] == MAX_HOME_TMPFS_BYTES.to_string() && w[2] == "--tmpfs"));
        assert!(args.contains(&"--offline".into()));
        assert!(args.contains(&"test".into()));
        assert!(args.windows(3).any(|window| window[0] == "--setenv" && window[1] == "RUSTFLAGS" && window[2] == format!("-C linker={}", linker.display())));
        assert!(!args.contains(&"sh".into()));
        assert!(!args.contains(&"-c".into()));
    }
}
