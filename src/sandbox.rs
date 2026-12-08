use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_PROJECT_FILES: usize = 20_000;
const MAX_PROJECT_BYTES: u64 = 512 * 1024 * 1024;
const MAX_SINGLE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DIRECTORY_DEPTH: usize = 32;
const MAX_PATCH_BYTES: usize = 1024 * 1024;
const MAX_OUTPUT_BYTES_PER_STREAM: usize = 256 * 1024;
const WALL_TIMEOUT_SECONDS: u64 = 180;
const CPU_LIMIT_SECONDS: u64 = 180;
const ADDRESS_SPACE_LIMIT_BYTES: u64 = 3 * 1024 * 1024 * 1024;
// 64-bit Chromium reserves 1 TiB for V8's sandbox, even though most of that is virtual only.
const BROWSER_ADDRESS_SPACE_LIMIT_BYTES: u64 = 2 * 1024 * 1024 * 1024 * 1024;
const PROCESS_LIMIT: u64 = 1024;
const BROWSER_PROCESS_LIMIT: u64 = 2048;
const SYSTEM_TOOL_PATH: &str = "/usr/bin:/bin:/usr/sbin:/sbin";
const SAFE_PATH: &str = "/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin";
const HIDDEN_HOST_ROOTS: &[&str] = &["/home", "/tmp"];
const OMITTED_DIRECTORIES: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".localloop",
    ".cargo",
    ".cache",
    ".next",
    ".nuxt",
    ".turbo",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "target",
    "dist",
    "build",
    "coverage",
    "test-results",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckKind {
    CargoRust,
    CargoTest,
    CargoClippy,
    TypeScript,
    HeadlessBrowser,
}

impl CheckKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::CargoRust => "Cargo / Rust",
            Self::CargoTest => "Cargo tests",
            Self::CargoClippy => "Cargo / Clippy",
            Self::TypeScript => "TypeScript",
            Self::HeadlessBrowser => "Headless browser QA",
        }
    }

    fn required_manifest(self) -> Option<&'static str> {
        match self {
            Self::CargoRust | Self::CargoTest | Self::CargoClippy => Some("Cargo.toml"),
            Self::TypeScript => Some("tsconfig.json"),
            Self::HeadlessBrowser => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckPhase {
    PatchValidation,
    PatchCopy,
    CompilerCheck,
    BrowserQa,
}

impl CheckPhase {
    fn label(self) -> &'static str {
        match self {
            Self::PatchValidation => "Patch preflight",
            Self::PatchCopy => "Patch copy",
            Self::CompilerCheck => "Compiler check",
            Self::BrowserQa => "Browser QA",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CheckReport {
    pub kind: CheckKind,
    pub phase: CheckPhase,
    pub success: bool,
    pub exit_code: Option<i32>,
    pub process_status: String,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub output_truncated: bool,
    pub copied_files: usize,
    pub copied_bytes: u64,
    pub omitted_symlinks: usize,
    pub patch_applied_to_copy: bool,
    pub elapsed_ms: u128,
    pub command_summary: String,
    /// Stable digest of the copied project contents checked, including any applied draft patch.
    pub project_fingerprint: Option<u64>,
}

impl CheckReport {
    pub fn summary(&self) -> String {
        let outcome = if self.success { "passed" } else { "failed" };
        let patch_note = if self.patch_applied_to_copy {
            " Generated diff was applied to the disposable copy only."
        } else {
            " No generated diff was applied."
        };
        let timeout_note = if self.timed_out {
            " The command exceeded its wall-time limit."
        } else {
            ""
        };
        format!(
            "{} {} ({}; exit {}; {} ms). Copied {} files ({} bytes); omitted {} symlink(s).{}{} The selected source project was not modified.",
            self.kind.label(),
            outcome,
            self.phase.label(),
            self.exit_code
                .map_or_else(|| self.process_status.clone(), |code| code.to_string()),
            self.elapsed_ms,
            self.copied_files,
            self.copied_bytes,
            self.omitted_symlinks,
            patch_note,
            timeout_note,
        )
    }
}

/// A browser report carries a private, short-lived runner attestation. It can only be created
/// after Bubblewrap has passed its no-network/read-only-host probe and a real browser completed.
#[derive(Debug, Clone)]
pub struct BrowserQaReport {
    report: CheckReport,
    attestation: Option<BrowserRunAttestation>,
}

#[derive(Debug, Clone)]
struct BrowserRunAttestation {
    project_fingerprint: u64,
    completed_at: Instant,
    run_nonce: u128,
    namespace_probe_passed: bool,
}

impl BrowserQaReport {
    pub fn report(&self) -> &CheckReport {
        &self.report
    }

    pub(crate) fn evidence_material(&self) -> Option<Vec<u8>> {
        let attestation = self.attestation.as_ref()?;
        let now = Instant::now();
        if !attestation.namespace_probe_passed
            || now < attestation.completed_at
            || now.duration_since(attestation.completed_at) > Duration::from_secs(120)
            || self.report.kind != CheckKind::HeadlessBrowser
            || self.report.phase != CheckPhase::BrowserQa
            || !self.report.success
            || self.report.exit_code != Some(0)
            || self.report.timed_out
            || self.report.output_truncated
            || self.report.project_fingerprint != Some(attestation.project_fingerprint)
        {
            return None;
        }
        let mut material = Vec::new();
        material.extend_from_slice(&attestation.project_fingerprint.to_le_bytes());
        material.extend_from_slice(&attestation.run_nonce.to_le_bytes());
        material.extend_from_slice(self.report.command_summary.as_bytes());
        material.extend_from_slice(self.report.stdout.as_bytes());
        material.extend_from_slice(self.report.stderr.as_bytes());
        Some(material)
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct CopyStats {
    files: usize,
    bytes: u64,
    omitted_symlinks: usize,
}

struct DisposableProject {
    directory: PathBuf,
    workspace: PathBuf,
    stats: CopyStats,
}

impl DisposableProject {
    fn create(source: &Path) -> Result<Self, String> {
        Self::create_inner(source, false)
    }

    fn create_for_browser(source: &Path) -> Result<Self, String> {
        Self::create_inner(source, true)
    }

    fn create_inner(source: &Path, include_web_outputs: bool) -> Result<Self, String> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("keimkern-sandbox-{}-{nonce}", std::process::id()));
        fs::create_dir(&directory)
            .map_err(|error| format!("Could not create a temporary sandbox directory: {error}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Err(error) = fs::set_permissions(&directory, fs::Permissions::from_mode(0o700)) {
                let _ = fs::remove_dir(&directory);
                return Err(format!(
                    "Could not restrict temporary sandbox permissions: {error}"
                ));
            }
        }
        let workspace = directory.join("workspace");
        if let Err(error) = fs::create_dir(&workspace) {
            let _ = fs::remove_dir_all(&directory);
            return Err(format!(
                "Could not create the isolated project copy: {error}"
            ));
        }
        let mut stats = CopyStats::default();
        if let Err(error) =
            copy_project_tree(source, &workspace, 0, &mut stats, include_web_outputs)
        {
            let _ = fs::remove_dir_all(&directory);
            return Err(error);
        }
        Ok(Self {
            directory,
            workspace,
            stats,
        })
    }
}

impl Drop for DisposableProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}

#[derive(Debug)]
struct CapturedOutput {
    text: String,
    truncated: bool,
}

#[derive(Debug)]
struct ProcessOutput {
    status: ExitStatus,
    stdout: CapturedOutput,
    stderr: CapturedOutput,
}

#[derive(Debug)]
struct ToolSet {
    bwrap: PathBuf,
    timeout: PathBuf,
    prlimit: PathBuf,
    git: PathBuf,
    cargo: Option<PathBuf>,
    rustc: Option<PathBuf>,
    tsc: Option<PathBuf>,
    node: Option<PathBuf>,
    browser: Option<PathBuf>,
    python: Option<PathBuf>,
}

#[derive(Debug)]
struct NamespaceLayout {
    tools: ToolSet,
    tool_aliases: BTreeMap<PathBuf, PathBuf>,
    rustup_home: Option<PathBuf>,
    cargo_home: Option<PathBuf>,
}

impl NamespaceLayout {
    fn discover() -> Result<Self, String> {
        let required = ["bwrap", "timeout", "prlimit", "git"];
        let mut required_paths = BTreeMap::new();
        for name in required {
            let path = find_executable_on(name, OsString::from(SYSTEM_TOOL_PATH).as_os_str())
                .ok_or_else(|| {
                format!(
                    "Sandbox checks require `{name}` on PATH. The check was not run; no unconfined fallback is used."
                )
            })?;
            required_paths.insert(name, path);
        }
        let cargo = find_executable("cargo");
        let rustc = find_executable("rustc");
        let tsc = find_executable("tsc");
        let node = find_executable("node");
        let python = ["python3", "python"].into_iter().find_map(find_executable);
        let browser = [
            "google-chrome-stable",
            "google-chrome",
            "chromium",
            "chromium-browser",
        ]
        .into_iter()
        .find_map(find_executable);
        let git = required_paths.remove("git").expect("required Git tool");
        let mut tool_dirs = BTreeMap::new();
        for path in [
            cargo.as_ref(),
            rustc.as_ref(),
            tsc.as_ref(),
            node.as_ref(),
            browser.as_ref(),
            python.as_ref(),
            Some(&git),
        ]
        .into_iter()
        .flatten()
        {
            if path_is_hidden_in_namespace(path) {
                if let Some(parent) = path.parent() {
                    tool_dirs.insert(parent.to_path_buf(), PathBuf::new());
                }
            }
        }
        for (index, (host_dir, alias_dir)) in tool_dirs.iter_mut().enumerate() {
            *alias_dir = PathBuf::from(format!("/tmp/runner/tools/tool-{index}"));
            let _ = host_dir;
        }
        let tools = ToolSet {
            bwrap: required_paths.remove("bwrap").expect("required Bubblewrap"),
            timeout: required_paths.remove("timeout").expect("required timeout"),
            prlimit: required_paths.remove("prlimit").expect("required prlimit"),
            git,
            cargo,
            rustc,
            tsc,
            node,
            browser,
            python,
        };
        let home = env_path("HOME").unwrap_or_else(|| PathBuf::from("/home/ubuntu"));
        let cargo_home = env_path("CARGO_HOME").unwrap_or_else(|| home.join(".cargo"));
        let rustup_home = env_path("RUSTUP_HOME").unwrap_or_else(|| home.join(".rustup"));
        Ok(Self {
            tools,
            tool_aliases: tool_dirs,
            rustup_home: canonical_directory(&rustup_home),
            cargo_home: canonical_directory(&cargo_home),
        })
    }

    fn inner_path(&self, executable: &Path) -> PathBuf {
        if path_is_hidden_in_namespace(executable) {
            if let Some(parent) = executable.parent() {
                if let Some(alias) = self.tool_aliases.get(parent) {
                    if let Some(name) = executable.file_name() {
                        return alias.join(name);
                    }
                }
            }
        }
        executable.to_path_buf()
    }

    fn namespace_args(
        &self,
        project: &DisposableProject,
        node_modules: Option<&Path>,
    ) -> Vec<OsString> {
        let mut args = Vec::new();
        push_args(
            &mut args,
            [
                "--unshare-all",
                "--die-with-parent",
                "--new-session",
                "--ro-bind",
                "/",
                "/",
                "--tmpfs",
                "/home",
                "--tmpfs",
                "/tmp",
                "--tmpfs",
                "/run",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
            ],
        );
        push_args(
            &mut args,
            [
                "--bind",
                project.workspace.to_str().unwrap_or_default(),
                "/workspace",
                "--dir",
                "/tmp/runner",
                "--dir",
                "/tmp/runner/tools",
                "--dir",
                "/tmp/home",
                "--dir",
                "/tmp/cargo-home",
                "--dir",
                "/tmp/cargo-home/registry",
                "--dir",
                "/tmp/cargo-home/git",
            ],
        );
        for (host_dir, alias_dir) in &self.tool_aliases {
            args.push(OsString::from("--dir"));
            args.push(alias_dir.as_os_str().to_owned());
            args.push(OsString::from("--ro-bind"));
            args.push(host_dir.as_os_str().to_owned());
            args.push(alias_dir.as_os_str().to_owned());
        }
        if let Some(rustup_home) = self.rustup_home.as_deref() {
            args.push(OsString::from("--dir"));
            args.push(OsString::from("/tmp/runner/rustup"));
            args.push(OsString::from("--ro-bind"));
            args.push(rustup_home.as_os_str().to_owned());
            args.push(OsString::from("/tmp/runner/rustup"));
        }
        if let Some(cargo_home) = self.cargo_home.as_deref() {
            for cache_name in ["registry", "git"] {
                let source = cargo_home.join(cache_name);
                if source.is_dir() {
                    args.push(OsString::from("--ro-bind"));
                    args.push(source.into_os_string());
                    args.push(OsString::from(format!("/tmp/cargo-home/{cache_name}")));
                }
            }
        }
        if let Some(node_modules) = node_modules {
            // The dependency directory is intentionally read-only; the TypeScript checker does
            // not run npm scripts or execute project package code.
            args.push(OsString::from("--dir"));
            args.push(OsString::from("/workspace/node_modules"));
            args.push(OsString::from("--ro-bind"));
            args.push(node_modules.as_os_str().to_owned());
            args.push(OsString::from("/workspace/node_modules"));
        }

        args.push(OsString::from("--chdir"));
        args.push(OsString::from("/workspace"));
        push_args(
            &mut args,
            [
                "--setenv",
                "HOME",
                "/tmp/home",
                "--setenv",
                "TMPDIR",
                "/tmp",
                "--setenv",
                "CARGO_HOME",
                "/tmp/cargo-home",
                "--setenv",
                "CARGO_TARGET_DIR",
                "/tmp/cargo-target",
                "--setenv",
                "CARGO_NET_OFFLINE",
                "true",
                "--setenv",
                "CARGO_BUILD_JOBS",
                "1",
                "--setenv",
                "CARGO_INCREMENTAL",
                "0",
            ],
        );
        if self.rustup_home.is_some() {
            push_args(&mut args, ["--setenv", "RUSTUP_HOME", "/tmp/runner/rustup"]);
        }
        let mut path_parts = self
            .tool_aliases
            .values()
            .map(|path| path.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        if let Some(node_parent) = self.tools.node.as_deref().and_then(Path::parent) {
            if !self.tool_aliases.contains_key(node_parent) {
                path_parts.push(node_parent.to_string_lossy().into_owned());
            }
        }
        path_parts.push(SAFE_PATH.to_string());
        args.push(OsString::from("--setenv"));
        args.push(OsString::from("PATH"));
        args.push(OsString::from(path_parts.join(":")));
        args
    }

    fn run(
        &self,
        project: &DisposableProject,
        executable: &Path,
        arguments: &[OsString],
        stdin: Option<&[u8]>,
        node_modules: Option<&Path>,
    ) -> Result<ProcessOutput, String> {
        let bwrap_args = self.namespace_args(project, node_modules);
        self.run_wrapped(bwrap_args, &self.inner_path(executable), arguments, stdin)
    }

    fn run_browser(
        &self,
        project: &DisposableProject,
        executable: &Path,
        arguments: &[OsString],
    ) -> Result<ProcessOutput, String> {
        let bwrap_args = self.namespace_args(project, None);
        self.run_wrapped_with_address_limit(
            bwrap_args,
            &self.inner_path(executable),
            arguments,
            None,
            BROWSER_ADDRESS_SPACE_LIMIT_BYTES,
            BROWSER_PROCESS_LIMIT,
        )
    }

    fn probe(&self, project: &DisposableProject) -> Result<(), String> {
        let args = self.namespace_args(project, None);
        let output = self.run_wrapped(args, Path::new("/usr/bin/true"), &[], None)?;
        if output.status.success() {
            return Ok(());
        }
        let details = [output.stderr.text.trim(), output.stdout.text.trim()]
            .into_iter()
            .filter(|value| !value.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        Err(format!(
            "Bubblewrap could not establish the required no-network, read-only-host namespace ({}). The check was not run.{}{}",
            output.status,
            if details.is_empty() { "" } else { ":\n" },
            details
        ))
    }

    fn run_wrapped(
        &self,
        bwrap_args: Vec<OsString>,
        executable: &Path,
        arguments: &[OsString],
        stdin: Option<&[u8]>,
    ) -> Result<ProcessOutput, String> {
        self.run_wrapped_with_address_limit(
            bwrap_args,
            executable,
            arguments,
            stdin,
            ADDRESS_SPACE_LIMIT_BYTES,
            PROCESS_LIMIT,
        )
    }

    fn run_wrapped_with_address_limit(
        &self,
        mut bwrap_args: Vec<OsString>,
        executable: &Path,
        arguments: &[OsString],
        stdin: Option<&[u8]>,
        address_space_limit_bytes: u64,
        process_limit: u64,
    ) -> Result<ProcessOutput, String> {
        bwrap_args.push(OsString::from("--"));
        bwrap_args.push(executable.as_os_str().to_owned());
        bwrap_args.extend(arguments.iter().cloned());

        let mut command = Command::new(&self.tools.timeout);
        command
            .arg("--signal=TERM")
            .arg("--kill-after=5s")
            .arg(format!("{WALL_TIMEOUT_SECONDS}s"))
            .arg(&self.tools.prlimit)
            .arg(format!("--as={address_space_limit_bytes}"))
            .arg(format!("--cpu={CPU_LIMIT_SECONDS}"))
            .arg(format!("--nproc={process_limit}"))
            .arg("--fsize=1073741824")
            .arg("--nofile=512")
            .arg("--")
            .arg(&self.tools.bwrap)
            .args(bwrap_args)
            .env_clear()
            .env("PATH", SAFE_PATH)
            .stdin(if stdin.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command
            .spawn()
            .map_err(|error| format!("Could not start the isolated checker: {error}"))?;
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let stdout_reader = thread::spawn(|| read_bounded(stdout));
        let stderr_reader = thread::spawn(|| read_bounded(stderr));
        if let Some(input) = stdin {
            if let Some(mut pipe) = child.stdin.take() {
                if let Err(error) = pipe.write_all(input) {
                    // A rejected patch may close stdin early. The process diagnostics below are
                    // more useful than turning that expected condition into a runner failure.
                    if error.kind() != io::ErrorKind::BrokenPipe {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(format!(
                            "Could not send input to the isolated checker: {error}"
                        ));
                    }
                }
            }
        }
        let status = child
            .wait()
            .map_err(|error| format!("Could not collect isolated checker status: {error}"))?;
        let stdout = stdout_reader
            .join()
            .map_err(|_| "Could not collect isolated checker stdout.".to_string())?;
        let stderr = stderr_reader
            .join()
            .map_err(|_| "Could not collect isolated checker stderr.".to_string())?;
        Ok(ProcessOutput {
            status,
            stdout,
            stderr,
        })
    }
}

pub fn run_check(
    source_root: &Path,
    kind: CheckKind,
    patch: Option<&str>,
) -> Result<CheckReport, String> {
    if kind == CheckKind::HeadlessBrowser {
        return Err("Use the browser QA runner with an explicit local HTML entry path.".into());
    }
    let started = Instant::now();
    let source_root = fs::canonicalize(source_root)
        .map_err(|error| format!("Could not open the selected project folder: {error}"))?;
    if !source_root.is_dir() {
        return Err("The selected project path is not a directory.".to_string());
    }
    let required_manifest = kind
        .required_manifest()
        .ok_or_else(|| "This check does not use a compiler manifest.".to_string())?;
    if !source_root.join(required_manifest).is_file() {
        return Err(format!(
            "{} check requires `{}` in the selected project.",
            kind.label(),
            required_manifest
        ));
    }
    let layout = NamespaceLayout::discover()?;
    let executable = match kind {
        CheckKind::CargoRust | CheckKind::CargoTest | CheckKind::CargoClippy => {
            let cargo = layout.tools.cargo.as_deref().ok_or_else(|| {
                "Cargo / Rust checks require `cargo` on PATH. No check was run.".to_string()
            })?;
            if layout.tools.rustc.is_none() {
                return Err(
                    "Cargo / Rust checks require `rustc` on PATH. No check was run.".into(),
                );
            }
            cargo
        }
        CheckKind::TypeScript => layout.tools.tsc.as_deref().ok_or_else(|| {
            "TypeScript checks require `tsc` on PATH. No check was run.".to_string()
        })?,
        CheckKind::HeadlessBrowser => unreachable!("browser checks use run_browser_qa"),
    };
    if let Some(patch) = patch {
        validate_patch(patch)?;
    }
    let disposable = DisposableProject::create(&source_root)?;
    let mut project_fingerprint = fingerprint_directory(&disposable.workspace)?;
    let node_modules = if kind == CheckKind::TypeScript {
        readonly_node_modules(&source_root)
    } else {
        None
    };
    layout.probe(&disposable)?;

    let mut phase = CheckPhase::CompilerCheck;
    let mut patch_applied_to_copy = false;
    let mut prior_stdout = String::new();
    let mut prior_stderr = String::new();
    let mut prior_truncated = false;

    if let Some(patch) = patch {
        let preflight = layout.run(
            &disposable,
            &layout.tools.git,
            &[
                OsString::from("-C"),
                OsString::from("/workspace"),
                OsString::from("apply"),
                OsString::from("--check"),
                OsString::from("--whitespace=nowarn"),
                OsString::from("-"),
            ],
            Some(patch.as_bytes()),
            None,
        )?;
        if !preflight.status.success() {
            phase = CheckPhase::PatchValidation;
            let mut report = report_from_output(
                kind,
                phase,
                preflight,
                started.elapsed(),
                disposable.stats,
                false,
                project_fingerprint,
                "git apply --check (disposable copy)".to_string(),
            );
            report.stdout = join_diagnostics(prior_stdout, report.stdout);
            report.stderr = join_diagnostics(prior_stderr, report.stderr);
            report.output_truncated |= prior_truncated;
            return Ok(report);
        }
        append_captured(&mut prior_stdout, &mut prior_truncated, &preflight.stdout);
        append_captured(&mut prior_stderr, &mut prior_truncated, &preflight.stderr);
        let applied = layout.run(
            &disposable,
            &layout.tools.git,
            &[
                OsString::from("-C"),
                OsString::from("/workspace"),
                OsString::from("apply"),
                OsString::from("--whitespace=nowarn"),
                OsString::from("-"),
            ],
            Some(patch.as_bytes()),
            None,
        )?;
        if !applied.status.success() {
            phase = CheckPhase::PatchCopy;
            let mut report = report_from_output(
                kind,
                phase,
                applied,
                started.elapsed(),
                disposable.stats,
                false,
                project_fingerprint,
                "git apply (disposable copy)".to_string(),
            );
            report.stdout = join_diagnostics(prior_stdout, report.stdout);
            report.stderr = join_diagnostics(prior_stderr, report.stderr);
            report.output_truncated |= prior_truncated;
            return Ok(report);
        }
        append_captured(&mut prior_stdout, &mut prior_truncated, &applied.stdout);
        append_captured(&mut prior_stderr, &mut prior_truncated, &applied.stderr);
        patch_applied_to_copy = true;
        project_fingerprint = fingerprint_directory(&disposable.workspace)?;
    }

    let (arguments, command_summary) = match kind {
        CheckKind::CargoRust | CheckKind::CargoTest | CheckKind::CargoClippy => {
            let cargo_subcommand = match kind {
                CheckKind::CargoRust => "check",
                CheckKind::CargoTest => "test",
                CheckKind::CargoClippy => "clippy",
                CheckKind::TypeScript => unreachable!("TypeScript is handled separately"),
                CheckKind::HeadlessBrowser => unreachable!("browser checks use run_browser_qa"),
            };
            let mut arguments = vec![
                OsString::from(cargo_subcommand),
                OsString::from("--offline"),
                OsString::from("--manifest-path"),
                OsString::from("/workspace/Cargo.toml"),
                OsString::from("--target-dir"),
                OsString::from("/tmp/cargo-target"),
                OsString::from("--jobs"),
                OsString::from("1"),
            ];
            if disposable.workspace.join("Cargo.lock").is_file() {
                arguments.push(OsString::from("--locked"));
            }
            if kind == CheckKind::CargoClippy {
                arguments.push(OsString::from("--"));
                arguments.push(OsString::from("-D"));
                arguments.push(OsString::from("warnings"));
            }
            let command_summary = match kind {
                CheckKind::CargoRust => "cargo check --offline --jobs 1 (isolated copy)",
                CheckKind::CargoTest => "cargo test --offline --jobs 1 (isolated copy)",
                CheckKind::CargoClippy => {
                    "cargo clippy --offline --jobs 1 -- -D warnings (isolated copy)"
                }
                CheckKind::TypeScript => unreachable!("TypeScript is handled separately"),
                CheckKind::HeadlessBrowser => unreachable!("browser checks use run_browser_qa"),
            };
            (arguments, command_summary.to_string())
        }
        CheckKind::TypeScript => (
            vec![
                OsString::from("--noEmit"),
                OsString::from("--pretty"),
                OsString::from("false"),
                OsString::from("--project"),
                OsString::from("/workspace/tsconfig.json"),
            ],
            "tsc --noEmit --pretty false --project tsconfig.json (isolated copy)".to_string(),
        ),
        CheckKind::HeadlessBrowser => unreachable!("browser checks use run_browser_qa"),
    };
    let output = layout.run(
        &disposable,
        executable,
        &arguments,
        None,
        node_modules.as_deref(),
    )?;
    let mut report = report_from_output(
        kind,
        phase,
        output,
        started.elapsed(),
        disposable.stats,
        patch_applied_to_copy,
        project_fingerprint,
        command_summary,
    );
    report.stdout = join_diagnostics(prior_stdout, report.stdout);
    report.stderr = join_diagnostics(prior_stderr, report.stderr);
    report.output_truncated |= prior_truncated;
    Ok(report)
}

fn validate_patch(patch: &str) -> Result<(), String> {
    if patch.len() > MAX_PATCH_BYTES || !patch.starts_with("diff --git ") {
        return Err(format!(
            "A generated diff must start with `diff --git` and be no larger than {MAX_PATCH_BYTES} bytes."
        ));
    }
    Ok(())
}

fn report_from_output(
    kind: CheckKind,
    phase: CheckPhase,
    output: ProcessOutput,
    elapsed: Duration,
    stats: CopyStats,
    patch_applied_to_copy: bool,
    project_fingerprint: u64,
    command_summary: String,
) -> CheckReport {
    let exit_code = output.status.code();
    let timed_out = exit_code == Some(124) || exit_code == Some(137);
    CheckReport {
        kind,
        phase,
        success: output.status.success(),
        exit_code,
        process_status: output.status.to_string(),
        timed_out,
        stdout: output.stdout.text,
        stderr: output.stderr.text,
        output_truncated: output.stdout.truncated || output.stderr.truncated,
        copied_files: stats.files,
        copied_bytes: stats.bytes,
        omitted_symlinks: stats.omitted_symlinks,
        patch_applied_to_copy,
        elapsed_ms: elapsed.as_millis(),
        command_summary,
        project_fingerprint: Some(project_fingerprint),
    }
}

fn fingerprint_directory(root: &Path) -> Result<u64, String> {
    fn visit(root: &Path, directory: &Path, hash: &mut u64) -> Result<(), String> {
        let mut entries = fs::read_dir(directory)
            .map_err(|error| format!("Could not fingerprint the disposable project: {error}"))?
            .map(|entry| entry.map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| format!("Could not fingerprint the disposable project: {error}"))?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let path = entry.path();
            let relative = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
            fingerprint_bytes(hash, relative.as_bytes());
            let metadata = fs::symlink_metadata(&path).map_err(|error| {
                format!("Could not inspect a disposable project entry: {error}")
            })?;
            if metadata.file_type().is_symlink() {
                fingerprint_bytes(hash, b"symlink");
                let target = fs::read_link(&path).map_err(|error| {
                    format!("Could not fingerprint a disposable symlink: {error}")
                })?;
                fingerprint_bytes(hash, target.to_string_lossy().as_bytes());
            } else if metadata.is_dir() {
                fingerprint_bytes(hash, b"directory");
                visit(root, &path, hash)?;
            } else if metadata.is_file() {
                fingerprint_bytes(hash, b"file");
                let mut file = fs::File::open(&path).map_err(|error| {
                    format!("Could not read a disposable project file: {error}")
                })?;
                let mut buffer = [0_u8; 8192];
                loop {
                    let count = file.read(&mut buffer).map_err(|error| {
                        format!("Could not fingerprint a project file: {error}")
                    })?;
                    if count == 0 {
                        break;
                    }
                    fingerprint_bytes(hash, &buffer[..count]);
                }
            }
        }
        Ok(())
    }

    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    visit(root, root, &mut hash)?;
    Ok(hash)
}

fn fingerprint_bytes(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash = (*hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn read_bounded(mut input: impl Read) -> CapturedOutput {
    let mut captured = Vec::with_capacity(MAX_OUTPUT_BYTES_PER_STREAM.min(16 * 1024));
    let mut truncated = false;
    let mut buffer = [0_u8; 8192];
    loop {
        match input.read(&mut buffer) {
            Ok(0) => break,
            Ok(length) => {
                let remaining = MAX_OUTPUT_BYTES_PER_STREAM.saturating_sub(captured.len());
                let keep = remaining.min(length);
                captured.extend_from_slice(&buffer[..keep]);
                truncated |= keep < length;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let text = String::from_utf8_lossy(&captured).into_owned();
    CapturedOutput { text, truncated }
}

fn append_captured(destination: &mut String, truncated: &mut bool, source: &CapturedOutput) {
    if source.text.is_empty() {
        *truncated |= source.truncated;
        return;
    }
    let remaining = MAX_OUTPUT_BYTES_PER_STREAM.saturating_sub(destination.len());
    let addition = truncate_utf8(&source.text, remaining);
    destination.push_str(&addition);
    *truncated |= source.truncated || addition.len() < source.text.len();
}

fn join_diagnostics(previous: String, current: String) -> String {
    if previous.is_empty() {
        current
    } else if current.is_empty() {
        previous
    } else {
        format!("{previous}\n{current}")
    }
}

fn truncate_utf8(value: &str, limit: usize) -> String {
    let mut end = limit.min(value.len());
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_string()
}

fn copy_project_tree(
    source: &Path,
    destination: &Path,
    depth: usize,
    stats: &mut CopyStats,
    include_web_outputs: bool,
) -> Result<(), String> {
    if depth > MAX_DIRECTORY_DEPTH {
        return Err(format!(
            "Project copy exceeded the {MAX_DIRECTORY_DEPTH}-directory depth limit."
        ));
    }
    let entries = fs::read_dir(source)
        .map_err(|error| format!("Could not scan project for its isolated copy: {error}"))?;
    let mut entries = entries
        .map(|entry| entry.map_err(|error| format!("Could not read project directory: {error}")))
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let name = entry.file_name();
        let name_text = name.to_string_lossy();
        if depth == 0 && name_text == "node_modules" {
            continue;
        }
        let source_path = entry.path();
        let destination_path = destination.join(&name);
        let metadata = fs::symlink_metadata(&source_path)
            .map_err(|error| format!("Could not inspect project entry `{name_text}`: {error}"))?;
        let kind = metadata.file_type();
        if kind.is_symlink() {
            stats.omitted_symlinks += 1;
            continue;
        }
        if kind.is_dir() {
            let include_selected_web_output =
                include_web_outputs && depth == 0 && matches!(name_text.as_ref(), "dist" | "build");
            if OMITTED_DIRECTORIES.contains(&name_text.as_ref()) && !include_selected_web_output {
                continue;
            }
            fs::create_dir(&destination_path).map_err(|error| {
                format!("Could not create isolated project directory `{name_text}`: {error}")
            })?;
            copy_project_tree(
                &source_path,
                &destination_path,
                depth + 1,
                stats,
                include_web_outputs,
            )?;
            continue;
        }
        if !kind.is_file() || is_sensitive_or_local_config(&name_text) {
            continue;
        }
        if metadata.len() > MAX_SINGLE_FILE_BYTES {
            return Err(format!(
                "Project copy stopped: `{name_text}` exceeds the {MAX_SINGLE_FILE_BYTES}-byte per-file limit."
            ));
        }
        if stats.files >= MAX_PROJECT_FILES {
            return Err(format!(
                "Project copy stopped at the {MAX_PROJECT_FILES}-file limit."
            ));
        }
        if stats.bytes.saturating_add(metadata.len()) > MAX_PROJECT_BYTES {
            return Err(format!(
                "Project copy stopped at the {}-byte total limit.",
                MAX_PROJECT_BYTES
            ));
        }
        copy_regular_file(&source_path, &destination_path, metadata.len()).map_err(|error| {
            format!("Could not copy `{name_text}` to the isolated workspace: {error}")
        })?;
        stats.files += 1;
        stats.bytes = stats.bytes.saturating_add(metadata.len());
    }
    Ok(())
}

fn is_sensitive_or_local_config(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == ".env"
        || lower.starts_with(".env.")
        || lower == ".npmrc"
        || lower == ".netrc"
        || lower == ".pypirc"
        || lower == "credentials"
}

fn copy_regular_file(source: &Path, destination: &Path, expected_size: u64) -> io::Result<()> {
    let mut source_options = OpenOptions::new();
    source_options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NOFOLLOW prevents a last-moment replacement of the checked file with a symlink.
        source_options.custom_flags(0x20_000);
    }
    let mut input = source_options.open(source)?;
    let opened_metadata = input.metadata()?;
    if !opened_metadata.is_file() || opened_metadata.len() != expected_size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "project file changed while it was being copied",
        ));
    }
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    let copied = io::copy(&mut input, &mut output)?;
    if copied != expected_size {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "project file changed size while it was being copied",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = opened_metadata.permissions().mode() & 0o777;
        fs::set_permissions(destination, fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

fn readonly_node_modules(root: &Path) -> Option<PathBuf> {
    let path = root.join("node_modules");
    let metadata = fs::symlink_metadata(&path).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return None;
    }
    canonical_directory(&path)
}

fn find_executable(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    find_executable_on(name, &path)
}

fn find_executable_on(name: &str, path: &OsStr) -> Option<PathBuf> {
    for directory in std::env::split_paths(path) {
        if !directory.is_absolute()
            || directory
                .components()
                .any(|part| part == std::path::Component::ParentDir)
        {
            continue;
        }
        let candidate = directory.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        return metadata.permissions().mode() & 0o111 != 0;
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn path_is_hidden_in_namespace(path: &Path) -> bool {
    HIDDEN_HOST_ROOTS.iter().any(|root| path.starts_with(root))
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn canonical_directory(path: &Path) -> Option<PathBuf> {
    let canonical = fs::canonicalize(path).ok()?;
    canonical.is_dir().then_some(canonical)
}

fn push_args<const N: usize>(args: &mut Vec<OsString>, values: [&str; N]) {
    args.extend(values.into_iter().map(OsString::from));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempProject(PathBuf);

    impl TempProject {
        fn new() -> Self {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("keimkern-sandbox-test-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn rust_project(&self, source: &str) {
            fs::create_dir_all(self.0.join("src")).unwrap();
            fs::write(
                self.0.join("Cargo.toml"),
                "[package]\nname = \"sandbox-fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            )
            .unwrap();
            fs::write(self.0.join("src/main.rs"), source).unwrap();
        }
    }

    impl Drop for TempProject {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn copy_skips_build_artifacts_credentials_and_symlinks() {
        let project = TempProject::new();
        fs::write(project.0.join("Cargo.toml"), "[package]\n").unwrap();
        fs::write(project.0.join(".env"), "TOKEN=private\n").unwrap();
        fs::write(project.0.join(".env.local"), "TOKEN=private\n").unwrap();
        fs::create_dir_all(project.0.join("target/debug")).unwrap();
        fs::write(project.0.join("target/debug/large.rs"), "ignored").unwrap();
        fs::create_dir_all(project.0.join("node_modules/pkg")).unwrap();
        fs::write(project.0.join("node_modules/pkg/index.d.ts"), "ignored").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = project.0.join("outside.txt");
            fs::write(&outside, "outside").unwrap();
            symlink(&outside, project.0.join("linked.txt")).unwrap();
        }

        let copy = DisposableProject::create(&project.0).unwrap();

        assert!(copy.workspace.join("Cargo.toml").is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&copy.directory).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
        assert!(!copy.workspace.join(".env").exists());
        assert!(!copy.workspace.join(".env.local").exists());
        assert!(!copy.workspace.join("target").exists());
        assert!(!copy.workspace.join("node_modules").exists());
        #[cfg(unix)]
        assert_eq!(copy.stats.omitted_symlinks, 1);
    }

    #[test]
    fn isolated_process_captures_exit_stdout_and_stderr_without_touching_source() {
        let project = TempProject::new();
        fs::write(project.0.join("input.txt"), "source baseline").unwrap();
        let copy = DisposableProject::create(&project.0).unwrap();
        let layout = match NamespaceLayout::discover() {
            Ok(layout) => layout,
            Err(error) => {
                eprintln!("Skipping Bubblewrap integration check: {error}");
                return;
            }
        };
        if let Err(error) = layout.probe(&copy) {
            eprintln!("Skipping Bubblewrap integration check: {error}");
            return;
        }
        let shell = find_executable("sh").or_else(|| find_executable("bash"));
        let Some(shell) = shell else {
            eprintln!("Skipping process integration check: no shell available");
            return;
        };
        let output = layout
            .run(
                &copy,
                &shell,
                &[
                    OsString::from("-c"),
                    OsString::from(
                        "printf 'stdout-diagnostic'; printf 'stderr-diagnostic' >&2; printf changed > /workspace/only-copy.txt; exit 7",
                    ),
                ],
                None,
                None,
            )
            .unwrap();
        assert_eq!(output.status.code(), Some(7));
        assert!(output.stdout.text.contains("stdout-diagnostic"));
        assert!(output.stderr.text.contains("stderr-diagnostic"));
        assert!(copy.workspace.join("only-copy.txt").is_file());
        assert_eq!(
            fs::read_to_string(project.0.join("input.txt")).unwrap(),
            "source baseline"
        );
        assert!(!project.0.join("only-copy.txt").exists());
    }

    #[test]
    fn cargo_patch_check_applies_only_to_copy_and_returns_compiler_diagnostics() {
        if find_executable("cargo").is_none() || find_executable("rustc").is_none() {
            eprintln!("Skipping Cargo integration check: cargo/rustc not installed");
            return;
        }
        if !isolation_available() {
            eprintln!(
                "Skipping Cargo integration check: required Bubblewrap isolation is unavailable"
            );
            return;
        }
        let project = TempProject::new();
        project.rust_project("fn main() {}\n");
        let baseline = run_check(&project.0, CheckKind::CargoRust, None).unwrap();
        assert!(baseline.success, "{}\n{}", baseline.stdout, baseline.stderr);
        assert_eq!(baseline.exit_code, Some(0));

        let patch = "diff --git a/src/main.rs b/src/main.rs\n--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1 +1 @@\n-fn main() {}\n+fn main( {}\n";

        let report = run_check(&project.0, CheckKind::CargoRust, Some(patch)).unwrap();

        assert!(!report.success);
        assert_eq!(report.phase, CheckPhase::CompilerCheck);
        assert!(report.patch_applied_to_copy);
        assert!(report.exit_code.is_some_and(|code| code != 0));
        assert!(report.stderr.contains("error"));
        assert_eq!(
            fs::read_to_string(project.0.join("src/main.rs")).unwrap(),
            "fn main() {}\n"
        );
        assert!(!project.0.join("target").exists());
    }

    #[test]
    fn typescript_check_captures_errors_from_a_confined_copy() {
        if find_executable("tsc").is_none() {
            eprintln!("Skipping TypeScript integration check: tsc not installed");
            return;
        }
        if !isolation_available() {
            eprintln!("Skipping TypeScript integration check: required Bubblewrap isolation is unavailable");
            return;
        }
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("src")).unwrap();
        fs::write(
            project.0.join("tsconfig.json"),
            "{\"compilerOptions\":{\"strict\":true},\"include\":[\"src/**/*.ts\"]}\n",
        )
        .unwrap();
        fs::write(
            project.0.join("src/index.ts"),
            "const count: number = 'not a number';\n",
        )
        .unwrap();

        let report = run_check(&project.0, CheckKind::TypeScript, None).unwrap();

        assert!(!report.success);
        assert_eq!(report.phase, CheckPhase::CompilerCheck);
        assert!(report.exit_code.is_some_and(|code| code != 0));
        assert!(format!("{}{}", report.stdout, report.stderr).contains("TS2322"));
        assert!(project.0.join("src/index.ts").is_file());
        assert!(!project.0.join("tsconfig.tsbuildinfo").exists());
    }

    #[test]
    fn cargo_test_check_runs_tests_in_the_copy_and_fingerprints_that_copy() {
        if find_executable("cargo").is_none() || find_executable("rustc").is_none() {
            eprintln!("Skipping Cargo test integration check: cargo/rustc not installed");
            return;
        }
        if !isolation_available() {
            eprintln!("Skipping Cargo test integration check: required Bubblewrap isolation is unavailable");
            return;
        }
        let project = TempProject::new();
        project.rust_project(
            "#[test]\nfn bounded_test_passes() { assert_eq!(2 + 2, 4); }\nfn main() {}\n",
        );
        let source_before = fs::read_to_string(project.0.join("src/main.rs")).unwrap();

        let report = run_check(&project.0, CheckKind::CargoTest, None).unwrap();

        assert!(report.success, "{}\n{}", report.stdout, report.stderr);
        assert_eq!(report.exit_code, Some(0));
        assert!(report.stdout.contains("1 passed"));
        assert!(report.command_summary.contains("cargo test"));
        assert!(report.project_fingerprint.is_some());
        assert_eq!(
            fs::read_to_string(project.0.join("src/main.rs")).unwrap(),
            source_before
        );
        assert!(!project.0.join("target").exists());
    }

    fn isolation_available() -> bool {
        let Ok(layout) = NamespaceLayout::discover() else {
            return false;
        };
        let project = TempProject::new();
        let Ok(copy) = DisposableProject::create(&project.0) else {
            return false;
        };
        layout.probe(&copy).is_ok()
    }
}
const MAX_BROWSER_ENTRY_PATH_BYTES: usize = 1_024;
const MAX_BROWSER_PROBE_ERRORS: usize = 32;

pub fn browser_entry_available(source_root: &Path, entry: &str) -> bool {
    let Ok(root) = fs::canonicalize(source_root) else {
        return false;
    };
    resolve_browser_entry(&root, entry).is_ok()
}

fn relative_browser_entry(entry: &str) -> Result<PathBuf, String> {
    let entry = entry.trim();
    if entry.is_empty() || entry.len() > MAX_BROWSER_ENTRY_PATH_BYTES {
        return Err("Provide a relative local .html or .htm entry path (maximum 1 KiB).".into());
    }
    let relative = Path::new(entry);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
        || !matches!(
            relative
                .extension()
                .and_then(OsStr::to_str)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("html" | "htm")
        )
    {
        return Err("Browser QA accepts only a project-relative .html or .htm entry path without `.` or `..` traversal.".into());
    }
    Ok(relative.to_path_buf())
}

fn resolve_browser_entry(root: &Path, entry: &str) -> Result<PathBuf, String> {
    let relative = relative_browser_entry(entry)?;
    let mut current = root.to_path_buf();
    let components = relative.components().collect::<Vec<_>>();
    for (index, component) in components.iter().enumerate() {
        current.push(component.as_os_str());
        let metadata = fs::symlink_metadata(&current)
            .map_err(|error| format!("Could not inspect browser entry `{entry}`: {error}"))?;
        if metadata.file_type().is_symlink() {
            return Err("Browser QA will not follow a symlink in the selected entry path.".into());
        }
        if index + 1 < components.len() && !metadata.is_dir() {
            return Err(
                "Every parent of the browser entry must be a regular project directory.".into(),
            );
        }
    }
    let metadata = fs::metadata(&current)
        .map_err(|error| format!("Could not inspect browser entry `{entry}`: {error}"))?;
    if !metadata.is_file() {
        return Err("The selected browser entry is not a regular file.".into());
    }
    if metadata.len() > MAX_SINGLE_FILE_BYTES {
        return Err(format!(
            "Browser entry exceeds the {}-byte per-file limit.",
            MAX_SINGLE_FILE_BYTES
        ));
    }
    let canonical = fs::canonicalize(&current)
        .map_err(|error| format!("Could not resolve browser entry `{entry}`: {error}"))?;
    if !canonical.starts_with(root) {
        return Err("Browser entry resolves outside the selected project.".into());
    }
    Ok(canonical)
}

pub fn run_browser_qa(
    source_root: &Path,
    entry: &str,
    patch: Option<&str>,
) -> Result<BrowserQaReport, String> {
    let started = Instant::now();
    let source_root = fs::canonicalize(source_root)
        .map_err(|error| format!("Could not open the selected project folder: {error}"))?;
    if !source_root.is_dir() {
        return Err("The selected project path is not a directory.".to_string());
    }
    resolve_browser_entry(&source_root, entry)?;
    let layout = NamespaceLayout::discover()?;
    let browser = layout.tools.browser.as_deref().ok_or_else(|| {
        "Headless browser QA requires Chromium or Google Chrome on PATH. No browser result was produced and no evidence was created.".to_string()
    })?;
    let python = layout.tools.python.as_deref().ok_or_else(|| {
        "Headless browser QA requires Python 3 with Playwright available. No browser result was produced and no evidence was created.".to_string()
    })?;
    if let Some(patch) = patch {
        validate_patch(patch)?;
    }

    let disposable = DisposableProject::create_for_browser(&source_root)?;
    let mut project_fingerprint = fingerprint_directory(&disposable.workspace)?;
    layout.probe(&disposable)?;
    let mut patch_applied_to_copy = false;
    if let Some(patch) = patch {
        let preflight = layout.run(
            &disposable,
            &layout.tools.git,
            &[
                OsString::from("-C"),
                OsString::from("/workspace"),
                OsString::from("apply"),
                OsString::from("--check"),
                OsString::from("--whitespace=nowarn"),
                OsString::from("-"),
            ],
            Some(patch.as_bytes()),
            None,
        )?;
        if !preflight.status.success() {
            let diagnostics = join_diagnostics(preflight.stdout.text, preflight.stderr.text);
            return Err(format!("Generated diff did not apply to the disposable browser project copy: {diagnostics}"));
        }
        let applied = layout.run(
            &disposable,
            &layout.tools.git,
            &[
                OsString::from("-C"),
                OsString::from("/workspace"),
                OsString::from("apply"),
                OsString::from("--whitespace=nowarn"),
                OsString::from("-"),
            ],
            Some(patch.as_bytes()),
            None,
        )?;
        if !applied.status.success() {
            let diagnostics = join_diagnostics(applied.stdout.text, applied.stderr.text);
            return Err(format!("Could not apply generated diff to the disposable browser project copy: {diagnostics}"));
        }
        patch_applied_to_copy = true;
        project_fingerprint = fingerprint_directory(&disposable.workspace)?;
    }

    let relative = relative_browser_entry(entry)?;
    let run_nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        ^ u128::from(std::process::id());
    let browser_url = file_url(&relative)?;
    let arguments = vec![
        OsString::from("-c"),
        OsString::from(BROWSER_DRIVER_SCRIPT),
        browser.as_os_str().to_owned(),
        OsString::from(browser_url),
        OsString::from(format!("keimkern-browser-qa-{run_nonce:032x}")),
    ];
    let output = layout.run_browser(&disposable, python, &arguments)?;
    let exit_code = output.status.code();
    let timed_out = exit_code == Some(124) || exit_code == Some(137);
    let truncated = output.stdout.truncated || output.stderr.truncated;
    let outcome = parse_browser_result(&output.stdout.text, run_nonce);
    let mut diagnostics = outcome.diagnostics;
    if !output.status.success() {
        diagnostics.push(format!("Chromium exited with {}.", output.status));
    }
    if !output.status.success() || !outcome.passed {
        let native_stderr = output.stderr.text.trim();
        if !native_stderr.is_empty() {
            diagnostics.push(format!(
                "Browser runner stderr: {}",
                truncate_utf8(native_stderr, 8 * 1024)
            ));
        }
    }
    if truncated {
        diagnostics.push("Browser output exceeded the bounded capture limit; this result cannot qualify as evidence.".into());
    }
    if diagnostics.len() > MAX_BROWSER_PROBE_ERRORS {
        diagnostics.truncate(MAX_BROWSER_PROBE_ERRORS);
    }
    let success = output.status.success() && !timed_out && !truncated && outcome.passed;
    let report = CheckReport {
        kind: CheckKind::HeadlessBrowser,
        phase: CheckPhase::BrowserQa,
        success,
        exit_code,
        process_status: if success {
            "browser exited successfully; page probe passed".into()
        } else {
            format!("browser/page QA failed ({})", output.status)
        },
        timed_out,
        stdout: output.stdout.text,
        stderr: diagnostics.join("\n"),
        output_truncated: truncated,
        copied_files: disposable.stats.files,
        copied_bytes: disposable.stats.bytes,
        omitted_symlinks: disposable.stats.omitted_symlinks,
        patch_applied_to_copy,
        elapsed_ms: started.elapsed().as_millis(),
        command_summary: format!(
            "Playwright-controlled browser `{}` local-page QA in Bubblewrap (network disabled; entry `{}`)",
            browser.display(),
            entry.trim(),
        ),
        project_fingerprint: Some(project_fingerprint),
    };
    let attestation = success.then_some(BrowserRunAttestation {
        project_fingerprint,
        completed_at: Instant::now(),
        run_nonce,
        namespace_probe_passed: true,
    });
    Ok(BrowserQaReport {
        report,
        attestation,
    })
}

fn file_url(relative: &Path) -> Result<String, String> {
    let relative = relative
        .to_str()
        .ok_or_else(|| "Browser entry path must be valid UTF-8.".to_string())?;
    let mut url = String::from("file:///workspace/");
    for byte in relative.bytes() {
        if byte.is_ascii_alphanumeric() || b"/-_.~".contains(&byte) {
            url.push(char::from(byte));
        } else {
            url.push_str(&format!("%{byte:02X}"));
        }
    }
    Ok(url)
}

const BROWSER_DRIVER_SCRIPT: &str = r#"import json
import sys
from playwright.sync_api import sync_playwright

browser_executable, page_url, token = sys.argv[1:4]
state = {"errors": [], "overflow": False, "meaningful": False}

def record(message):
    text = str(message).replace("\x00", "?")[:512]
    if text not in state["errors"]:
        if len(state["errors"]) < 32:
            state["errors"].append(text)
        else:
            state["overflow"] = True

def on_console(message):
    if message.type == "error":
        record("console.error: " + message.text)

def on_page_error(error):
    record("runtime error: " + str(error))

def on_request_failed(request):
    reason = request.failure or "unknown failure"
    record("request failed: " + request.url + " (" + reason + ")")

page_init_script = r"""
(() => {
  window.__keimkernQaErrors = [];
  window.addEventListener("error", event => {
    const message = event.message || (event.error && event.error.message) || "unknown error";
    window.__keimkernQaErrors.push("runtime error: " + String(message).slice(0, 512));
  });
  window.addEventListener("unhandledrejection", event => {
    window.__keimkernQaErrors.push("unhandled rejection: " + String(event.reason).slice(0, 512));
  });
})();
"""

browser = None
try:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=browser_executable,
            headless=True,
            timeout=25000,
            args=[
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--disable-component-update",
                "--disable-extensions",
                "--disable-sync",
                "--disable-breakpad",
                "--disable-crash-reporter",
                "--no-first-run",
                "--no-default-browser-check",
                "--ozone-platform=headless",
                "--use-gl=disabled",
                "--renderer-process-limit=1",
                "--js-flags=--max-old-space-size=256 --max-semi-space-size=8",
            ],
        )
        page = browser.new_page()
        page.on("console", on_console)
        page.on("pageerror", on_page_error)
        page.on("requestfailed", on_request_failed)
        page.add_init_script(page_init_script)
        try:
            page.goto(page_url, wait_until="load", timeout=20000)
            page.wait_for_timeout(250)
            for message in page.evaluate("window.__keimkernQaErrors || []"):
                record(message)
            state["meaningful"] = bool(page.evaluate("""() => {
              const body = document.body;
              if (!body) return false;
              const visibleText = typeof body.innerText === "string" ? body.innerText.trim() : "";
              const selector = "img,canvas,svg,video,button,input,form,main,section,article,nav,header,footer,table,ul,ol,textarea,select";
              const visibleNode = Array.from(body.querySelectorAll(selector)).some(node => {
                const rect = node.getBoundingClientRect();
                const style = getComputedStyle(node);
                return rect.width > 0 && rect.height > 0 && style.display !== "none" && style.visibility !== "hidden" && Number(style.opacity) !== 0;
              });
              return visibleText.length > 0 || visibleNode;
            }"""))
        except Exception as error:
            record("browser/page error: " + repr(error))
        finally:
            browser.close()
            browser = None
except Exception as error:
    record("browser launch/driver error: " + repr(error))
    if browser is not None:
        try:
            browser.close()
        except Exception:
            pass

passed = state["meaningful"] and not state["errors"] and not state["overflow"]
result = {"token": token, "passed": passed, "meaningful": state["meaningful"], "errors": state["errors"], "overflow": state["overflow"]}
print("KEIMKERN_QA_RESULT:" + json.dumps(result, ensure_ascii=True))
"#;

#[derive(Debug)]
struct BrowserOutcome {
    passed: bool,
    diagnostics: Vec<String>,
}

fn parse_browser_result(output: &str, nonce: u128) -> BrowserOutcome {
    let token = format!("keimkern-browser-qa-{nonce:032x}");
    let Some(result_json) = output
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix("KEIMKERN_QA_RESULT:"))
    else {
        return BrowserOutcome {
            passed: false,
            diagnostics: vec!["No authenticated browser result was returned; Chromium or its Playwright driver did not complete the isolated QA scenario.".into()],
        };
    };
    let Ok(result) = serde_json::from_str::<serde_json::Value>(result_json) else {
        return BrowserOutcome {
            passed: false,
            diagnostics: vec!["The isolated browser returned malformed QA result data.".into()],
        };
    };
    if result.get("token").and_then(serde_json::Value::as_str) != Some(token.as_str()) {
        return BrowserOutcome {
            passed: false,
            diagnostics: vec![
                "The isolated browser result did not match this run's private token.".into(),
            ],
        };
    }
    let meaningful = result
        .get("meaningful")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let overflow = result
        .get("overflow")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let errors = result.get("errors").and_then(serde_json::Value::as_array);
    let mut diagnostics = errors
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .take(MAX_BROWSER_PROBE_ERRORS)
        .map(str::to_string)
        .collect::<Vec<_>>();
    if errors.is_none() {
        diagnostics.push("Browser QA error data was missing or malformed.".into());
    }
    if !meaningful {
        diagnostics
            .push("Page loaded but produced no visible text or supported visual content.".into());
    }
    if overflow {
        diagnostics
            .push("The page produced more browser errors than the bounded probe records.".into());
    }
    let errors_empty = errors.is_some_and(|errors| errors.is_empty());
    BrowserOutcome {
        passed: result.get("passed").and_then(serde_json::Value::as_bool) == Some(true)
            && meaningful
            && errors_empty
            && !overflow,
        diagnostics,
    }
}

#[cfg(test)]
mod browser_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    static NEXT_BROWSER_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempProject(PathBuf);

    impl TempProject {
        fn new() -> Self {
            let id = NEXT_BROWSER_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("keimkern-browser-test-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempProject {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn browser_result_parser_accepts_a_visible_clean_page_and_rejects_errors_or_bad_tokens() {
        let nonce = 0x1234_u128;
        let token = format!("keimkern-browser-qa-{nonce:032x}");
        let passing = format!(
            "KEIMKERN_QA_RESULT:{}",
            serde_json::json!({
                "token": token,
                "passed": true,
                "meaningful": true,
                "errors": [],
                "overflow": false
            })
        );
        let result = parse_browser_result(&passing, nonce);
        assert!(result.passed);
        assert!(result.diagnostics.is_empty());

        let failing = format!(
            "KEIMKERN_QA_RESULT:{}",
            serde_json::json!({
                "token": token,
                "passed": false,
                "meaningful": true,
                "errors": ["console.error: boom"],
                "overflow": false
            })
        );
        let result = parse_browser_result(&failing, nonce);
        assert!(!result.passed);
        assert!(result
            .diagnostics
            .iter()
            .any(|line| line.contains("console.error: boom")));

        let unauthenticated = format!(
            "KEIMKERN_QA_RESULT:{}",
            serde_json::json!({
                "token": "wrong-run-token",
                "passed": true,
                "meaningful": true,
                "errors": [],
                "overflow": false
            })
        );
        assert!(!parse_browser_result(&unauthenticated, nonce).passed);
    }

    #[test]
    fn browser_auto_learn_rejects_stale_and_unauthenticated_reports() {
        let check = CheckReport {
            kind: CheckKind::HeadlessBrowser,
            phase: CheckPhase::BrowserQa,
            success: true,
            exit_code: Some(0),
            process_status: "browser exited successfully; page probe passed".into(),
            timed_out: false,
            stdout: "<html><body><main>ok</main></body></html>".into(),
            stderr: String::new(),
            output_truncated: false,
            copied_files: 1,
            copied_bytes: 64,
            omitted_symlinks: 0,
            patch_applied_to_copy: false,
            elapsed_ms: 10,
            command_summary: "Chromium headless local-page QA in Bubblewrap".into(),
            project_fingerprint: Some(0x5678),
        };
        let unattested = BrowserQaReport {
            report: check.clone(),
            attestation: None,
        };
        assert!(crate::auto_learn::VerifiedQaEvidence::from_browser_report(&unattested).is_none());

        let stale = BrowserQaReport {
            report: check,
            attestation: Some(BrowserRunAttestation {
                project_fingerprint: 0x5678,
                completed_at: Instant::now() - Duration::from_secs(121),
                run_nonce: 1,
                namespace_probe_passed: true,
            }),
        };
        assert!(crate::auto_learn::VerifiedQaEvidence::from_browser_report(&stale).is_none());
    }

    #[test]
    fn browser_entry_rejects_traversal_and_copy_can_include_selected_build_output() {
        let project = TempProject::new();
        fs::create_dir_all(project.0.join("dist")).unwrap();
        fs::write(project.0.join("dist/index.html"), "<main>built</main>").unwrap();
        assert!(browser_entry_available(&project.0, "dist/index.html"));
        assert!(!browser_entry_available(&project.0, "../outside.html"));
        let copy = DisposableProject::create_for_browser(&project.0).unwrap();
        assert!(copy.workspace.join("dist/index.html").is_file());
        let compiler_copy = DisposableProject::create(&project.0).unwrap();
        assert!(!compiler_copy.workspace.join("dist").exists());
    }

    #[test]
    fn isolated_browser_qa_reports_page_pass_or_console_error_without_editing_source() {
        if [
            "chromium",
            "chromium-browser",
            "google-chrome",
            "google-chrome-stable",
        ]
        .into_iter()
        .all(|name| find_executable(name).is_none())
        {
            eprintln!("Skipping browser QA integration test: no Chromium/Chrome executable found");
            return;
        }
        if !isolation_available() {
            eprintln!("Skipping browser QA integration test: required Bubblewrap isolation is unavailable");
            return;
        }
        let project = TempProject::new();
        let passing_html = "<!doctype html><html><head><title>Pass</title></head><body><main>Local page ready</main></body></html>";
        fs::write(project.0.join("index.html"), passing_html).unwrap();
        let passing = run_browser_qa(&project.0, "index.html", None).unwrap();
        assert!(
            passing.report().success,
            "{}\n{}",
            passing.report().command_summary,
            passing.report().stderr
        );
        assert!(crate::auto_learn::VerifiedQaEvidence::from_browser_report(&passing).is_some());
        assert_eq!(
            fs::read_to_string(project.0.join("index.html")).unwrap(),
            passing_html
        );

        let failing_html = "<!doctype html><html><head></head><body><main>Page with runtime error</main><script>console.error('expected browser QA failure')</script></body></html>";
        fs::write(project.0.join("index.html"), failing_html).unwrap();
        let failing = run_browser_qa(&project.0, "index.html", None).unwrap();
        assert!(!failing.report().success);
        assert!(failing
            .report()
            .stderr
            .contains("expected browser QA failure"));
        assert!(crate::auto_learn::VerifiedQaEvidence::from_browser_report(&failing).is_none());
        assert_eq!(
            fs::read_to_string(project.0.join("index.html")).unwrap(),
            failing_html
        );
    }

    fn isolation_available() -> bool {
        let Ok(layout) = NamespaceLayout::discover() else {
            return false;
        };
        let project = TempProject::new();
        let Ok(copy) = DisposableProject::create(&project.0) else {
            return false;
        };
        layout.probe(&copy).is_ok()
    }
}
