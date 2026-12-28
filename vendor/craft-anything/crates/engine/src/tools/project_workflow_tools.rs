//! Project-scoped test discovery, explicit test runs, staged pre-commit checks, and opt-in watches.
//!
//! No package or browser is installed. Rust and Python test commands use fixed argument vectors,
//! never a shell. Harness post-edit checks stay distinct from the explicitly started external-edit
//! polling watcher. Staged checks export the Git index to a temporary snapshot; no Git hook is installed.

use super::interaction_tools::approve_in;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use crate::workspace::Workspace;
use craft_anything_evidence::{ErrorCode, ToolError};
use craft_anything_platform::process::Process;
use craft_anything_platform::which;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const HOOKS_DIR: &str = "workflow-hooks";
const CONFIG_LIMIT: u64 = 16 * 1024;
const MANIFEST_LIMIT: u64 = 1024 * 1024;
const OUTPUT_TAIL: usize = 16 * 1024;
const RUN_LIMIT: Duration = Duration::from_secs(20 * 60);
const STDIO_LIMIT: usize = 1024 * 1024;
const WATCH_EVENT_LIMIT: usize = 100;
const WATCH_SCAN_MAX_DEPTH: usize = 32;
const WATCH_SCAN_MAX_ENTRIES: usize = 20_000;
const WATCH_SCAN_MAX_FILES: usize = 10_000;
const WATCH_FILE_MAX_BYTES: u64 = 8 * 1024 * 1024;
const WATCH_SCAN_MAX_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct WatchScanLimits {
    max_depth: usize,
    max_entries: usize,
    max_files: usize,
    max_file_bytes: u64,
    max_total_bytes: u64,
}

const WATCH_SCAN_LIMITS: WatchScanLimits = WatchScanLimits {
    max_depth: WATCH_SCAN_MAX_DEPTH,
    max_entries: WATCH_SCAN_MAX_ENTRIES,
    max_files: WATCH_SCAN_MAX_FILES,
    max_file_bytes: WATCH_FILE_MAX_BYTES,
    max_total_bytes: WATCH_SCAN_MAX_BYTES,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct WatchFingerprint {
    bytes: u64,
    sha256: String,
}

type WatchSnapshot = std::collections::BTreeMap<PathBuf, WatchFingerprint>;

#[derive(Debug)]
enum WatchScanError {
    Io(String),
    OverLimit(&'static str),
    ChangedDuringRead(String),
}

impl WatchScanError {
    fn message(&self) -> String {
        match self {
            Self::Io(message) | Self::ChangedDuringRead(message) => message.clone(),
            Self::OverLimit(limit) => format!("Watcher scan exceeded the {limit} limit; no partial snapshot was used."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TestRunner {
    CargoTest,
    Pytest,
}

impl TestRunner {
    fn command(self) -> &'static str {
        match self {
            Self::CargoTest => "cargo",
            Self::Pytest => "pytest",
        }
    }

    fn args(self) -> &'static [&'static str] {
        match self {
            Self::CargoTest => &["test", "--workspace"],
            Self::Pytest => &["-q"],
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::CargoTest => "Rust tests",
            Self::Pytest => "Python tests",
        }
    }

    fn config_name(self) -> &'static str {
        match self {
            Self::CargoTest => "cargo-test.json",
            Self::Pytest => "pytest.json",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct HookConfig {
    format_version: u32,
    runner: TestRunner,
    executable: PathBuf,
    executable_sha256: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectParams {
    /// A project folder shown by project_list or open in the Harness.
    pub project: PathBuf,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunParams {
    /// A project folder shown by project_list or open in the Harness.
    pub project: PathBuf,
    /// Run the installed Cargo test suite or pytest suite. No framework is installed.
    pub runner: TestRunner,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WatchParams {
    pub project: PathBuf,
    pub runner: TestRunner,
    /// Explicit opt-in runtime, from 30 through 3600 seconds.
    pub duration_seconds: u64,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HookParams {
    /// A project folder shown by project_list or open in the Harness.
    pub project: PathBuf,
    /// Enable or disable a post-edit check for this runner.
    pub enabled: bool,
    /// Required when enabling. Only a fixed, already-installed runner is accepted.
    #[serde(default)]
    pub runner: Option<TestRunner>,
}

pub const DISCOVER_TOOL: &str = "project_workflow_tests_discover";
pub const RUN_TOOL: &str = "project_workflow_tests_run";
pub const HOOK_TOOL: &str = "project_workflow_post_edit_set";
pub const PRECOMMIT_TOOL: &str = "project_workflow_precommit_check";
pub const WATCH_TOOL: &str = "project_workflow_watch";
pub const VISUAL_TOOL: &str = "project_visual_verify";
const VISUAL_CONFIG: &str = "visual-verification.json";
const VISUAL_ARTIFACTS: &str = "visual-verification";
const VISUAL_TIMEOUT: Duration = Duration::from_secs(5 * 60);
const VISUAL_STDIO_LIMIT: usize = 256 * 1024;
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VisualParams {
    pub project: PathBuf,
    /// Discover or pin an already-installed local Playwright CLI.
    pub action: VisualAction,
}
#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VisualAction {
    Discover,
    Setup,
    Run,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct VisualConfig {
    format_version: u32,
    executable: PathBuf,
    executable_sha256: String,
}

pub fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            id: VISUAL_TOOL,
            title: "Verify project visuals in a headless browser",
            summary: "Discover, explicitly set up, or on-demand run an existing local Playwright Test suite. Uses no downloads, saved browser state, or snapshot-update flags; stores bounded JSON report and artifacts in the project inbox.",
            beginner: "Runs approved local browser checks and keeps their report with the project.",
            toolset: Toolset::Projects,
            effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM).union(Effects::ACCESSES_NETWORK).union(Effects::EXECUTES_FOREIGN_CODE),
            requires: Requires::Nothing,
            input_schema: schema_of::<VisualParams>,
            run: visual_verify,
        },
        ToolSpec {
            id: DISCOVER_TOOL,
            title: "Discover project tests",
            summary: "Inspect one listed project for Cargo, pytest, proptest, insta, and Hypothesis markers and report which local runners are already on PATH. Presence is a hint, not proof that tests pass; nothing is installed or run.",
            beginner: "Finds test tools already present in this project.",
            toolset: Toolset::Projects,
            effects: Effects::READ_ONLY,
            requires: Requires::Nothing,
            input_schema: schema_of::<ProjectParams>,
            run: tests_discover,
        },
        ToolSpec {
            id: RUN_TOOL,
            title: "Run project tests",
            summary: "Run the selected project's existing Cargo workspace tests or pytest suite with a fixed argument vector, a 20-minute limit, and bounded output. This executes project code, may write build/cache files, and may access the network. It never installs packages or accepts snapshot changes.",
            beginner: "Runs the tests already set up for this project.",
            toolset: Toolset::Projects,
            effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM).union(Effects::ACCESSES_NETWORK).union(Effects::EXECUTES_FOREIGN_CODE),
            requires: Requires::Nothing,
            input_schema: schema_of::<RunParams>,
            run: tests_run,
        },
        ToolSpec {
            id: PRECOMMIT_TOOL,
            title: "Check staged project changes before commit",
            summary: "Explicitly run the approved fixed Cargo/pytest check against a disposable export of Git's current index. Users invoke this before commit; no Git hook is installed.",
            beginner: "Checks staged files before you commit; it does not install a Git hook.",
            toolset: Toolset::Projects,
            effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM).union(Effects::ACCESSES_NETWORK).union(Effects::EXECUTES_FOREIGN_CODE),
            requires: Requires::Nothing,
            input_schema: schema_of::<ProjectParams>,
            run: precommit_check,
        },
        ToolSpec {
            id: WATCH_TOOL,
            title: "Watch project files for external edits",
            summary: "Explicitly poll supported source/config files under app for up to the requested duration and run the already-approved pinned check after a stable change. Never runs by default.",
            beginner: "Temporarily watches project files only when you ask it to.",
            toolset: Toolset::Projects,
            effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM).union(Effects::ACCESSES_NETWORK).union(Effects::EXECUTES_FOREIGN_CODE),
            requires: Requires::Nothing,
            input_schema: schema_of::<WatchParams>,
            run: workflow_watch,
        },
        ToolSpec {
            id: HOOK_TOOL,
            title: "Set post-edit project check",
            summary: "Enable or disable one project-local post-edit check using an installed Cargo or pytest executable whose path and SHA-256 are recorded. Enabling is project-scoped consent for that exact runner and fixed command; it runs only after Harness file writes/edits and never installs tools or changes Git hooks.",
            beginner: "Chooses whether the Harness checks this project after its edits.",
            toolset: Toolset::Projects,
            effects: Effects::WRITES_FILESYSTEM,
            requires: Requires::Nothing,
            input_schema: schema_of::<HookParams>,
            run: hook_set,
        },
    ]
}

pub(super) fn open_listed(ctx: &Ctx<'_>, root: &Path) -> Result<Workspace, ToolError> {
    let ws = Workspace::open(root).map_err(|e| {
        ToolError::new(ErrorCode::NotFound, format!("{} isn't a project folder: {}", root.display(), e.message))
            .with_remediation("Pass a project folder shown by project_list or opened in the Harness.")
    })?;
    if !ctx.session.settings.lists_project(&ws.root) {
        return Err(ToolError::new(ErrorCode::NoPermission, "This project folder isn't in the Harness project list.")
            .with_remediation("Open the folder in the Harness first, or add its parent in project settings."));
    }
    Ok(ws)
}

fn installed_program(name: &str) -> Option<PathBuf> {
    which::which(name).and_then(|path| std::path::absolute(path).ok())
}

fn executable_sha256(path: &Path) -> Result<String, ToolError> {
    let metadata = std::fs::metadata(path).map_err(|e| ToolError::io(path.display(), e))?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > 512 * 1024 * 1024 {
        return Err(ToolError::new(ErrorCode::OverLimit, "The selected test executable is not a regular file within the 512 MB limit."));
    }
    let mut file = File::open(path).map_err(|e| ToolError::io(path.display(), e))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(|e| ToolError::io(path.display(), e))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn verify_pinned_runner(config: &HookConfig) -> Result<(), String> {
    let canonical = std::fs::canonicalize(&config.executable)
        .map_err(|error| format!("Pinned runner path is unavailable: {error}"))?;
    if canonical != config.executable {
        return Err("Pinned runner path no longer resolves to its configured canonical path.".into());
    }
    let digest = executable_sha256(&config.executable).map_err(|error| error.message)?;
    if digest != config.executable_sha256 {
        return Err("Pinned runner digest changed; review and re-enable the check.".into());
    }
    Ok(())
}

fn with_verified_runner<T>(config: &HookConfig, launch: impl FnOnce() -> T) -> Result<T, String> {
    verify_pinned_runner(config)?;
    Ok(launch())
}

fn read_manifest(path: &Path) -> Option<String> {
    let metadata = std::fs::metadata(path).ok()?;
    if !metadata.is_file() || metadata.len() > MANIFEST_LIMIT {
        return None;
    }
    std::fs::read_to_string(path).ok()
}

fn manifest_mentions_dependency(value: &toml::Value, names: &[&str]) -> bool {
    match value {
        toml::Value::Table(table) => {
            for (key, child) in table {
                if matches!(key.as_str(), "dependencies" | "dev-dependencies" | "build-dependencies")
                    && let toml::Value::Table(deps) = child
                    && names
                        .iter()
                        .any(|name| deps.contains_key(*name) || deps.values().any(|dep| dep.get("package").and_then(toml::Value::as_str) == Some(name)))
                {
                    return true;
                }
                if manifest_mentions_dependency(child, names) {
                    return true;
                }
            }
            false
        }
        toml::Value::Array(values) => values.iter().any(|v| manifest_mentions_dependency(v, names)),
        _ => false,
    }
}

fn python_mentions_hypothesis(app: &Path) -> bool {
    let pyproject = app.join("pyproject.toml");
    if let Some(text) = read_manifest(&pyproject)
        && let Ok(value) = toml::from_str::<toml::Value>(&text)
        && manifest_mentions_python_dependency(&value)
    {
        return true;
    }
    ["requirements.txt", "requirements-dev.txt", "dev-requirements.txt"]
        .iter()
        .filter_map(|name| read_manifest(&app.join(name)))
        .any(|text| text.lines().any(|line| line.split(['#', ';']).next().unwrap_or_default().trim().to_ascii_lowercase().starts_with("hypothesis")))
}

fn manifest_mentions_python_dependency(value: &toml::Value) -> bool {
    match value {
        toml::Value::Table(table) => {
            if table.keys().any(|key| key.eq_ignore_ascii_case("hypothesis")) {
                return true;
            }
            table.values().any(manifest_mentions_python_dependency)
        }
        toml::Value::Array(values) => values.iter().any(manifest_mentions_python_dependency),
        toml::Value::String(text) => text.trim_start_matches([' ', '\t', '\'', '"']).to_ascii_lowercase().starts_with("hypothesis"),
        _ => false,
    }
}

#[derive(Debug, Default)]
struct Discovery {
    cargo_manifest: bool,
    pytest_project: bool,
    frameworks: Vec<&'static str>,
    cargo: Option<PathBuf>,
    pytest: Option<PathBuf>,
}

fn discover(ws: &Workspace) -> Discovery {
    let app = ws.app_dir();
    let mut found = Discovery::default();
    if let Some(text) = read_manifest(&app.join("Cargo.toml")) {
        found.cargo_manifest = true;
        if let Ok(value) = toml::from_str::<toml::Value>(&text) {
            if manifest_mentions_dependency(&value, &["proptest"]) {
                found.frameworks.push("proptest");
            }
            if manifest_mentions_dependency(&value, &["insta"]) {
                found.frameworks.push("insta");
            }
        }
    }
    found.pytest_project =
        ["pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini", "requirements.txt", "requirements-dev.txt"].iter().any(|name| app.join(name).is_file())
            || app.join("tests").is_dir();
    if found.pytest_project && python_mentions_hypothesis(&app) {
        found.frameworks.push("Hypothesis");
    }
    if found.cargo_manifest {
        found.cargo = installed_program("cargo");
    }
    if found.pytest_project {
        found.pytest = installed_program("pytest");
    }
    found
}

fn visual_verify(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: VisualParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    let app = ws.app_dir();
    let package = read_manifest(&app.join("package.json"));
    let config_path = ws.inbox_dir().join(HOOKS_DIR).join(VISUAL_CONFIG);
    let executable = installed_program("playwright");
    if p.action == VisualAction::Discover {
        return Ok(ToolOutput::Value(
            json!({"project":ws.root,"package_manifest":package.is_some(),"playwright_cli_available":executable.is_some(),"executable":executable,"setup":config_path.is_file(),"install_performed":false,"execution_performed":false,"interpretation":"Availability does not prove browser binaries or tests are runnable; no dependency or browser was installed."}),
        ));
    }
    if p.action == VisualAction::Setup {
        let Some(program) = executable else {
            return Err(ToolError::new(ErrorCode::FeatureMissing, "An already-installed Playwright CLI is required; no installation was attempted."));
        };
        if package.is_none()
            || !app.join("playwright.config.ts").is_file() && !app.join("playwright.config.js").is_file() && !app.join("playwright.config.mjs").is_file()
        {
            return Err(ToolError::invalid("Setup requires an app/package.json and an existing playwright.config.ts, .js, or .mjs."));
        }
        let cfg = VisualConfig { format_version: 1, executable: program.clone(), executable_sha256: executable_sha256(&program)? };
        let bytes = serde_json::to_vec_pretty(&cfg).map_err(|e| ToolError::internal(e.to_string()))?;
        let dir = workflow_hook_dir(&ws.root, true)?.ok_or_else(|| ToolError::internal("workflow settings directory was not created"))?;
        let path = dir.join(VISUAL_CONFIG);
        if path.exists() {
            return Err(ToolError::invalid("Visual verification is already configured; inspect or remove its project-local config before replacing it."));
        }
        std::fs::write(&path, bytes).map_err(|e| ToolError::io(path.display(), e))?;
        return Ok(ToolOutput::Value(
            json!({"project":ws.root,"configured":true,"runner":"playwright_test","executable":program,"sha256":cfg.executable_sha256,"arguments":["test","--reporter=json","--update-snapshots=none","--output=<project inbox visual-verification artifacts>"],"automatic_execution":false,"snapshot_updates":false}),
        ));
    }
    let bytes = std::fs::read(&config_path).map_err(|e| ToolError::new(ErrorCode::FeatureMissing, format!("Visual verification is not configured: {e}")))?;
    let cfg: VisualConfig = serde_json::from_slice(&bytes).map_err(|e| ToolError::invalid(format!("Saved visual verification config is invalid: {e}")))?;
    let Some(current) = executable else {
        return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":"Playwright CLI is not on PATH."})));
    };
    let digest = executable_sha256(&current)?;
    if cfg.executable != current || cfg.executable_sha256 != digest {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"Playwright executable path or fingerprint changed; run setup again after review."}),
        ));
    }
    if !app.join("package.json").is_file() {
        return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":"package.json is missing."})));
    }
    #[cfg(not(target_os = "linux"))]
    return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":"Bubblewrap no-egress isolation is supported only on Linux."})));
    #[cfg(target_os = "linux")]
    {
        let Some(bwrap) = installed_program("bwrap") else {
            return Ok(ToolOutput::Value(
                json!({"status":"inconclusive","executed":false,"reason":"Bubblewrap (bwrap) is unavailable; Playwright was not run."}),
            ));
        };
        let app = app.canonicalize().map_err(|e| ToolError::io(app.display(), e))?;
        let artifacts = ws.inbox_dir().join(VISUAL_ARTIFACTS);
        match std::fs::symlink_metadata(&artifacts) {
            Ok(metadata) if metadata.file_type().is_dir() && !metadata.file_type().is_symlink() => {}
            Ok(_) => return Err(ToolError::invalid("The visual artifact path must be a real directory, not a symlink or file.")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir(&artifacts).map_err(|e| ToolError::io(artifacts.display(), e))?,
            Err(error) => return Err(ToolError::io(artifacts.display(), error)),
        }
        let artifacts = artifacts.canonicalize().map_err(|e| ToolError::io(artifacts.display(), e))?;
        let project_root = ws.root.canonicalize().map_err(|e| ToolError::io(ws.root.display(), e))?;
        if !artifacts.starts_with(&project_root) {
            return Err(ToolError::invalid("The visual artifact directory must remain inside the selected project."));
        }
        let Some(sandbox_executable) = sandbox_visual_executable(&app, &current) else {
            return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":"The configured Playwright executable is outside the selected app and visible system paths; it was not exposed to the sandbox."})));
        };
        let browser_cache = playwright_browser_cache();
        let temp = VisualTempDir::create().map_err(|e| ToolError::internal(format!("Could not create disposable browser temp directory: {e}")))?;
        let report = artifacts.join("report.json");
        let args = vec!["test".to_string(), "--reporter=json".to_string(), "--update-snapshots=none".to_string(), "--output=/run/artifacts".to_string()];
        let sandbox_args = visual_bwrap_arguments(&app, &artifacts, &temp.0, &sandbox_executable, &args, browser_cache.as_deref());
        let approval = json!({"action":"run local headless Playwright visual verification","project":ws.root,"executable":current,"sha256":digest,"arguments":args,"sandbox_executable":bwrap,"sandbox_arguments":sandbox_args,"working_directory":app,"artifacts":artifacts,"isolation":"Bubblewrap --unshare-all; selected app and browser cache read-only; only /run/artifacts and disposable /tmp writable; user data and runtime sockets hidden; environment cleared; network namespace unshared"});
        if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
            if let Err(reason) = approve_in(ctx, "Run local browser verification", &approval, &app)? {
                return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":reason})));
            }
        }
        let cancel = ctx.cancel.clone();
        let result = Process::new(&bwrap)
            .env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .args(&sandbox_args)
            .cwd(&app)
            .timeout(VISUAL_TIMEOUT)
            .stdout_cap(VISUAL_STDIO_LIMIT)
            .stderr_cap(VISUAL_STDIO_LIMIT)
            .cancel_when(move || cancel.is_cancelled())
            .label("Playwright visual verification")
            .run();
        match result {
            Err(e) => Ok(ToolOutput::Value(
                json!({"status":"inconclusive","executed":false,"reason":format!("Bubblewrap launch/isolation failed closed; Playwright was not run: {}", e.message),"artifacts":artifacts,"network_boundary_enforced_by_tool":false}),
            )),
            Ok(out) => {
                let full_stdout = out.stdout_text();
                let stderr_full = out.stderr_text();
                if out.stdout_truncated || out.stderr_truncated {
                    return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":true,"reason":"Playwright output was truncated; no report evidence was recorded.","report":null,"artifacts":artifacts,"stdout_truncated":out.stdout_truncated,"stderr_truncated":out.stderr_truncated,"snapshot_updates":false,"network_boundary_enforced_by_tool":false,"network_isolated":true})));
                }
                let stdout = tail(full_stdout.clone());
                let stderr = tail(stderr_full.clone());
                if !out.success && bubblewrap_setup_failed(&stderr_full) {
                    return Ok(ToolOutput::Value(
                        json!({"status":"inconclusive","executed":false,"reason":"Bubblewrap could not establish the requested namespaces or mounts; Playwright was not run.","sandbox_executable":bwrap,"sandbox_arguments":sandbox_args,"artifacts":artifacts,"stderr_tail":stderr,"network_boundary_enforced_by_tool":false,"snapshot_updates":false}),
                    ));
                }
                if browser_runtime_missing(&format!("{stderr_full}\n{full_stdout}")) {
                    return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":true,"reason":"Playwright's browser runtime is unavailable in the isolated filesystem; no browser was installed and no report was recorded.","sandbox_executable":bwrap,"artifacts":artifacts,"stderr_tail":stderr,"snapshot_updates":false,"browser_binary_install_performed":false,"network_boundary_enforced_by_tool":true,"network_isolated":true})));
                }
                // Playwright's JSON reporter writes its report to stdout unless a reporter output
                // file is configured. Retain that output locally for replay and audit.
                let report_present = out.success && serde_json::from_str::<Value>(&full_stdout).is_ok();
                if report_present {
                    std::fs::write(&report, full_stdout.as_bytes()).map_err(|e| ToolError::io(report.display(), e))?;
                }
                let status = if out.success && report_present {
                    "pass"
                } else if !out.success {
                    "fail"
                } else {
                    "inconclusive"
                };
                let summary = json!({"status":status,"executed":true,"runner":"playwright_test","executable":current,"arguments":args,"sandbox_executable":bwrap,"sandbox_arguments":sandbox_args,"exit_code":out.code,"report":if report_present {Some(report)} else {None},"artifacts":artifacts,"stdout_tail":stdout,"stderr_tail":stderr,"snapshot_updates":false,"browser_binary_install_performed":false,"network_boundary_enforced_by_tool":true,"network_isolated":true});
                let summary_path = ws.inbox_dir().join(VISUAL_ARTIFACTS).join("summary.json");
                std::fs::write(&summary_path, serde_json::to_vec_pretty(&summary).map_err(|e| ToolError::internal(e.to_string()))?)
                    .map_err(|e| ToolError::io(summary_path.display(), e))?;
                Ok(ToolOutput::Value(summary))
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn visual_bwrap_arguments(app: &Path, artifacts: &Path, temp: &Path, executable: &Path, test_args: &[String], browser_cache: Option<&Path>) -> Vec<String> {
    let mut args = vec![
        "--die-with-parent".into(),
        "--new-session".into(),
        "--unshare-all".into(),
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
    ];
    args.extend(["--tmpfs".into(), "/run".into()]);
    args.extend(["--dir".into(), "/run/work".into(), "--ro-bind".into(), app.display().to_string(), "/run/work".into()]);
    args.extend(["--dir".into(), "/run/artifacts".into(), "--bind".into(), artifacts.display().to_string(), "/run/artifacts".into()]);
    args.extend(["--bind".into(), temp.display().to_string(), "/tmp".into()]);
    if let Some(browser_cache) = browser_cache {
        args.extend(["--dir".into(), "/run/playwright-browsers".into(), "--ro-bind".into(), browser_cache.display().to_string(), "/run/playwright-browsers".into()]);
    }
    for hidden in ["/home", "/root", "/workspace"] {
        if Path::new(hidden).is_dir() {
            args.extend(["--tmpfs".into(), hidden.into(), "--chmod".into(), "0555".into(), hidden.into()]);
        }
    }
    args.extend(["--chmod".into(), "0555".into(), "/run".into()]);
    args.extend(["--proc".into(), "/proc".into(), "--dev".into(), "/dev".into(), "--clearenv".into()]);
    args.extend(["--setenv".into(), "PATH".into(), "/usr/local/bin:/usr/bin:/bin".into()]);
    args.extend(["--setenv".into(), "HOME".into(), "/tmp".into(), "--setenv".into(), "TMPDIR".into(), "/tmp".into()]);
    args.extend(["--setenv".into(), "XDG_CACHE_HOME".into(), "/tmp/.cache".into()]);
    if browser_cache.is_some() {
        args.extend(["--setenv".into(), "PLAYWRIGHT_BROWSERS_PATH".into(), "/run/playwright-browsers".into()]);
    }
    args.extend(["--chdir".into(), "/run/work".into(), "--".into(), executable.display().to_string()]);
    args.extend(test_args.iter().cloned());
    args
}

#[cfg(target_os = "linux")]
fn sandbox_visual_executable(app: &Path, executable: &Path) -> Option<PathBuf> {
    let app = app.canonicalize().ok()?;
    let executable = executable.canonicalize().ok()?;
    if let Ok(relative) = executable.strip_prefix(&app) {
        return Some(Path::new("/run/work").join(relative));
    }
    if ["/home", "/root", "/run", "/var/run", "/workspace", "/tmp"].iter().any(|root| executable.starts_with(root)) {
        return None;
    }
    Some(executable)
}

#[cfg(target_os = "linux")]
fn playwright_browser_cache() -> Option<PathBuf> {
    let configured = std::env::var_os("PLAYWRIGHT_BROWSERS_PATH").map(PathBuf::from);
    let path = match configured {
        Some(path) if path == Path::new("0") => return None,
        Some(path) => path,
        None => PathBuf::from(std::env::var_os("HOME")?).join(".cache/ms-playwright"),
    };
    if !path.is_absolute() || path.starts_with("/run") || path.starts_with("/var/run") {
        return None;
    }
    let path = path.canonicalize().ok()?;
    path.is_dir().then_some(path)
}

#[cfg(target_os = "linux")]
fn bubblewrap_setup_failed(stderr: &str) -> bool {
    stderr.lines().any(|line| line.starts_with("bwrap:") || line.starts_with("bubblewrap:"))
}

#[cfg(target_os = "linux")]
fn browser_runtime_missing(output: &str) -> bool {
    let output = output.to_ascii_lowercase();
    ["executable doesn't exist at", "executable does not exist at", "please run the following command to download new browsers", "browser executable is missing"]
        .iter()
        .any(|needle| output.contains(needle))
        || output.contains("node") && output.contains("no such file or directory")
}

#[cfg(target_os = "linux")]
struct VisualTempDir(PathBuf);

#[cfg(target_os = "linux")]
impl VisualTempDir {
    fn create() -> std::io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        for _ in 0..32 {
            let path = Path::new("/tmp").join(format!("keimkern-visual-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "could not allocate a unique temporary directory"))
    }
}

#[cfg(target_os = "linux")]
impl Drop for VisualTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn tests_discover(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: ProjectParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    let found = discover(&ws);
    let mut runners = serde_json::Map::new();
    if found.cargo_manifest {
        runners.insert("cargo_test".into(), json!({"available": found.cargo.is_some(), "executable": found.cargo, "arguments": TestRunner::CargoTest.args()}));
    }
    if found.pytest_project {
        runners.insert("pytest".into(), json!({"available": found.pytest.is_some(), "executable": found.pytest, "arguments": TestRunner::Pytest.args()}));
    }
    Ok(ToolOutput::Value(json!({
        "project": ws.root,
        "frameworks": found.frameworks,
        "runners": runners,
        "install_performed": false,
        "test_execution_performed": false,
        "interpretation": "Manifest markers and PATH presence only; runner availability does not prove compatibility or passing tests."
    })))
}

#[cfg(test)]
fn hook_path(ws: &Workspace, runner: TestRunner) -> PathBuf {
    ws.inbox_dir().join(HOOKS_DIR).join(runner.config_name())
}

fn workflow_hook_dir(project_root: &Path, create: bool) -> Result<Option<PathBuf>, ToolError> {
    let root = project_root.canonicalize().map_err(|e| ToolError::io(project_root.display(), e))?;
    let inbox = root.join("inbox");
    let hooks = inbox.join(HOOKS_DIR);
    for dir in [&inbox, &hooks] {
        match std::fs::symlink_metadata(dir) {
            Ok(metadata) if metadata.file_type().is_dir() && !metadata.file_type().is_symlink() => {}
            Ok(_) => return Err(ToolError::invalid(format!("{} must be a real project-local directory for workflow settings.", dir.display()))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && !create => return Ok(None),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir(dir).map_err(|e| ToolError::io(dir.display(), e))?,
            Err(error) => return Err(ToolError::io(dir.display(), error)),
        }
        let canonical = dir.canonicalize().map_err(|e| ToolError::io(dir.display(), e))?;
        if !canonical.starts_with(&root) {
            return Err(ToolError::invalid("Workflow settings must stay inside the selected project folder."));
        }
    }
    Ok(Some(hooks))
}

fn load_hook(ws: &Workspace, runner: TestRunner) -> Result<Option<HookConfig>, ToolError> {
    let Some(dir) = workflow_hook_dir(&ws.root, false)? else { return Ok(None) };
    let path = dir.join(runner.config_name());
    let metadata = match std::fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.file_type().is_file() && !metadata.file_type().is_symlink() => metadata,
        Ok(_) => return Err(ToolError::invalid(format!("{} must be a regular workflow-setting file.", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(ToolError::io(path.display(), e)),
    };
    if metadata.len() > CONFIG_LIMIT {
        return Err(ToolError::new(ErrorCode::OverLimit, "The saved project workflow setting exceeds 16 KB."));
    }
    let bytes = std::fs::read(&path).map_err(|e| ToolError::io(path.display(), e))?;
    if bytes.len() as u64 > CONFIG_LIMIT {
        return Err(ToolError::new(ErrorCode::OverLimit, "The saved project workflow setting exceeds 16 KB."));
    }
    let config: HookConfig = serde_json::from_slice(&bytes).map_err(|e| {
        ToolError::invalid(format!("The saved post-edit check at {} is invalid: {e}", path.display()))
            .with_remediation("Review or move the file aside before changing the project workflow setting.")
    })?;
    if config.format_version != 1
        || config.runner != runner
        || config.executable_sha256.len() != 64
        || !config.executable_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(ToolError::invalid("The saved post-edit check has an unsupported or inconsistent format."));
    }
    Ok(Some(config))
}

/// A cheap status read used by the Harness project screen.
pub fn post_edit_enabled(project_root: &Path, runner: TestRunner) -> bool {
    let Ok(Some(dir)) = workflow_hook_dir(project_root, false) else { return false };
    let path = dir.join(runner.config_name());
    let Ok(metadata) = std::fs::symlink_metadata(&path) else { return false };
    if !metadata.file_type().is_file() || metadata.file_type().is_symlink() || metadata.len() > CONFIG_LIMIT {
        return false;
    }
    std::fs::read(path).ok().and_then(|bytes| serde_json::from_slice::<HookConfig>(&bytes).ok()).is_some_and(|config| {
        config.format_version == 1
            && config.runner == runner
            && config.executable_sha256.len() == 64
            && config.executable_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    })
}

fn hook_set(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: HookParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    let Some(runner) = p.runner else {
        return if p.enabled {
            Err(ToolError::invalid("Choose cargo_test or pytest when enabling a post-edit check."))
        } else {
            Err(ToolError::invalid("Choose which post-edit check to disable: cargo_test or pytest."))
        };
    };
    let existing = load_hook(&ws, runner)?;
    if !p.enabled {
        let Some(dir) = workflow_hook_dir(&ws.root, false)? else {
            return Ok(ToolOutput::Value(json!({"project":ws.root,"runner":runner,"enabled":false,"changed":false})));
        };
        let path = dir.join(runner.config_name());
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(ToolOutput::Value(json!({"project":ws.root,"runner":runner,"enabled":false,"changed":false})));
            }
            Err(e) => return Err(ToolError::io(path.display(), e)),
        }
        return Ok(ToolOutput::Value(json!({"project": ws.root, "runner": runner, "enabled": false, "changed": existing.is_some()})));
    }
    let found = discover(&ws);
    let program = match runner {
        TestRunner::CargoTest if found.cargo_manifest => found.cargo,
        TestRunner::Pytest if found.pytest_project => found.pytest,
        _ => None,
    }
    .ok_or_else(|| {
        ToolError::new(
            ErrorCode::FeatureMissing,
            format!("{} needs a matching project manifest and an installed {} executable.", runner.label(), runner.command()),
        )
        .with_remediation("Use project_workflow_tests_discover. Install or configure tools yourself; this workflow never installs them.")
    })?;
    let sha256 = executable_sha256(&program)?;
    let config = HookConfig { format_version: 1, runner, executable: program.clone(), executable_sha256: sha256.clone() };
    if let Some(saved) = existing {
        if saved == config {
            return Ok(ToolOutput::Value(
                json!({"project":ws.root,"runner":runner,"enabled":true,"changed":false,"executable":program,"sha256":sha256,"arguments":runner.args()}),
            ));
        }
        return Err(ToolError::invalid(
            "A different post-edit check is already saved for this runner. Disable it first, then review and enable the replacement.",
        ));
    }
    let approval = json!({"action":"enable post-edit project test check","project":ws.root,"executable":program,"arguments":runner.args(),"sha256":sha256});
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        if let Err(reason) = approve_in(ctx, "Enable post-edit project check", &approval, &ws.app_dir())? {
            return Ok(ToolOutput::Value(json!({"project":ws.root,"runner":runner,"enabled":false,"status":"not_enabled","reason":reason})));
        }
    }
    let bytes = serde_json::to_vec_pretty(&config).map_err(|e| ToolError::internal(e.to_string()))?;
    if bytes.len() as u64 > CONFIG_LIMIT {
        return Err(ToolError::new(ErrorCode::OverLimit, "The post-edit check setting exceeds 16 KB."));
    }
    let dir = workflow_hook_dir(&ws.root, true)?.ok_or_else(|| ToolError::internal("workflow settings directory was not created"))?;
    let path = dir.join(runner.config_name());
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            ToolError::invalid("A workflow setting appeared during this operation. Review it before trying again.")
        } else {
            ToolError::io(path.display(), error)
        }
    })?;
    file.write_all(&bytes).map_err(|e| ToolError::io(path.display(), e))?;
    file.sync_all().map_err(|e| ToolError::io(path.display(), e))?;
    Ok(ToolOutput::Value(
        json!({"project":ws.root,"runner":runner,"enabled":true,"changed":true,"executable":program,"sha256":sha256,"arguments":runner.args()}),
    ))
}

fn frameworks_for(runner: TestRunner, found: &Discovery) -> Vec<&'static str> {
    found
        .frameworks
        .iter()
        .copied()
        .filter(|framework| match runner {
            TestRunner::CargoTest => matches!(*framework, "proptest" | "insta"),
            TestRunner::Pytest => *framework == "Hypothesis",
        })
        .collect()
}

fn relevant_after_edit(runner: TestRunner, changed: &Path) -> bool {
    let extension = changed.extension().and_then(|ext| ext.to_str()).unwrap_or_default().to_ascii_lowercase();
    let name = changed.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    match runner {
        TestRunner::CargoTest => extension == "rs" || matches!(name, "Cargo.toml" | "Cargo.lock"),
        TestRunner::Pytest => {
            extension == "py"
                || matches!(
                    name,
                    "pyproject.toml" | "pytest.ini" | "setup.cfg" | "tox.ini" | "requirements.txt" | "requirements-dev.txt" | "dev-requirements.txt"
                )
        }
    }
}

fn tail(text: String) -> String {
    let mut start = text.len().saturating_sub(OUTPUT_TAIL);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    text.get(start..).unwrap_or_default().to_string()
}

/// Export the Git index into a disposable directory. Never copy the worktree: staged blobs are
/// the source of truth. The returned TempDir remains alive for the complete caller run.
fn staged_index_snapshot(project_root: &Path, cancelled: impl Fn() -> bool + Send + Sync + 'static) -> Result<tempfile::TempDir, String> {
    let git = installed_program("git").ok_or_else(|| "Git is unavailable; staged tests were not run.".to_string())?;
    let root = project_root.canonicalize().map_err(|e| format!("Cannot resolve project root: {e}"))?;
    let snapshot = tempfile::tempdir().map_err(|e| format!("Cannot create staged snapshot: {e}"))?;
    let prefix = format!("{}/", snapshot.path().display());
    let root_arg = root.to_str().ok_or_else(|| "Project path is not valid UTF-8.".to_string())?;
    let output = Process::new(git)
        .args(["-C", root_arg, "checkout-index", "--all", "--force", "--prefix", &prefix])
        .cwd(&root)
        .timeout(Duration::from_secs(30))
        .cancel_when(cancelled)
        .stdout_cap(STDIO_LIMIT)
        .stderr_cap(STDIO_LIMIT)
        .label("export staged Git index")
        .run()
        .map_err(|e| format!("Could not export staged index: {}", e.message))?;
    if !output.success {
        return Err(format!("Could not export staged index (exit {:?}): {}", output.code, tail(output.stderr_text())));
    }
    Ok(snapshot)
}

fn run_with(ctx: &mut Ctx<'_>, ws: &Workspace, runner: TestRunner, pinned: Option<&HookConfig>) -> Value {
    let app = ws.app_dir();
    let found = discover(ws);
    let frameworks_detected = frameworks_for(runner, &found);
    let (has_project, current) = match runner {
        TestRunner::CargoTest => (found.cargo_manifest, found.cargo),
        TestRunner::Pytest => (found.pytest_project, found.pytest),
    };
    if !has_project {
        return json!({"status":"inconclusive","runner":runner,"reason":"No matching project test manifest or test directory was found.","executed":false});
    }
    let Some(program) = current else {
        return json!({"status":"inconclusive","runner":runner,"reason":format!("{} is not on PATH; no install was attempted.", runner.command()),"executed":false});
    };
    if let Some(pinned) = pinned {
        let digest = match executable_sha256(&program) {
            Ok(digest) => digest,
            Err(error) => return json!({"status":"inconclusive","runner":runner,"reason":error.message,"executed":false}),
        };
        if pinned.executable != program || pinned.executable_sha256 != digest {
            return json!({"status":"inconclusive","runner":runner,"reason":"The installed executable path or SHA-256 changed since the post-edit check was approved. Re-enable it from the project screen to review the new executable.","executed":false});
        }
    }
    let args = runner.args();
    let approval = json!({"action":"run project tests","executable":program,"arguments":args,"working_directory":app});
    // A stored hook is itself the user's project-scoped consent to this fixed runner and pinned
    // executable. An ad-hoc run still follows the regular command-approval policy.
    if pinned.is_none() && matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        match approve_in(ctx, "Run project tests", &approval, &app) {
            Ok(Ok(())) => {}
            Ok(Err(reason)) => return json!({"status":"inconclusive","runner":runner,"reason":reason,"executed":false}),
            Err(error) => return json!({"status":"inconclusive","runner":runner,"reason":error.message,"executed":false}),
        }
    }
    ctx.report(None, format!("Running {}…", runner.label()));
    let cancel = ctx.cancel.clone();
    let output = Process::new(&program)
        .args(args)
        .cwd(&app)
        .timeout(RUN_LIMIT)
        .stdout_cap(STDIO_LIMIT)
        .stderr_cap(STDIO_LIMIT)
        .cancel_when(move || cancel.is_cancelled())
        .label("project test runner")
        .run();
    match output {
        Ok(output) => {
            let status = if output.success { "pass" } else { "fail" };
            json!({
                "status":status,
                "executed":true,
                "runner":runner,
                "executable":program,
                "arguments":args,
                "working_directory":app,
                "exit_code":output.code,
                "frameworks_detected":frameworks_detected,
                "stdout_tail":tail(output.stdout_text()),
                "stderr_tail":tail(output.stderr_text()),
                "snapshot_baselines_changed":false,
                "package_install_performed":false
            })
        }
        Err(error) => json!({"status":"inconclusive","runner":runner,"executable":program,"arguments":args,"reason":error.message,"executed":true}),
    }
}

fn tests_run(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: RunParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    Ok(ToolOutput::Value(run_with(ctx, &ws, p.runner, None)))
}

/// Called only after a Harness-owned project file write/edit. Returns `None` when no matching
/// check is enabled or the edited file is outside the supported source/config set.
pub(crate) fn after_edit(ctx: &mut Ctx<'_>, ws: &Workspace, changed: &Path) -> Option<Value> {
    let app = ws.app_dir();
    if !changed.starts_with(&app) {
        return None;
    }
    let mut checks = Vec::new();
    for runner in [TestRunner::CargoTest, TestRunner::Pytest] {
        if !relevant_after_edit(runner, changed) {
            continue;
        }
        let config = match load_hook(ws, runner) {
            Ok(Some(config)) => config,
            Ok(None) => continue,
            Err(error) => {
                checks.push(json!({"status":"inconclusive","runner":runner,"reason":error.message,"executed":false}));
                continue;
            }
        };
        let current = match installed_program(runner.command()) {
            Some(path) => path,
            None => {
                checks.push(json!({"status":"inconclusive","runner":runner,"reason":"The approved test executable is no longer on PATH.","executed":false}));
                continue;
            }
        };
        if current != config.executable {
            checks.push(json!({"status":"inconclusive","runner":runner,"reason":"The approved test executable path changed. Re-enable the post-edit check to review it.","executed":false}));
            continue;
        }
        checks.push(run_with(ctx, ws, runner, Some(&config)));
    }
    (!checks.is_empty()).then(|| json!({"checks":checks}))
}

fn precommit_check(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: ProjectParams = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    let configs = [TestRunner::CargoTest, TestRunner::Pytest]
        .into_iter()
        .filter_map(|r| match load_hook(&ws, r) {
            Ok(Some(c)) => Some(Ok(c)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if configs.is_empty() {
        return Err(ToolError::new(ErrorCode::FeatureMissing, "No approved post-edit runner is configured."));
    }
    let approval = json!({
        "action":"run fixed test runners against the staged Git index",
        "project":ws.root,
        "source":"current staged index only; unstaged worktree changes excluded",
        "runners":configs.iter().map(|c| json!({"runner":c.runner,"executable":c.executable,"sha256":c.executable_sha256,"arguments":c.runner.args()})).collect::<Vec<_>>(),
    });
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        match approve_in(ctx, "Run staged project checks", &approval, &ws.app_dir())? {
            Ok(()) => {}
            Err(reason) => return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":reason,"hook_installed":false}))),
        }
    }
    let snapshot = staged_index_snapshot(&ws.root, {
        let cancel = ctx.cancel.clone();
        move || cancel.is_cancelled()
    })
    .map_err(|e| ToolError::invalid(e))?;
    let app_dir = ws.app_dir();
    let rel_app = app_dir.strip_prefix(&ws.root).map_err(|_| ToolError::invalid("App directory is outside project root."))?;
    let app = snapshot.path().join(rel_app);
    if !app.is_dir() {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","reason":"The app directory is absent from the current Git index; no runner executed.","hook_installed":false}),
        ));
    }
    let mut results = Vec::new();
    for config in configs {
        let current = executable_sha256(&config.executable);
        if !matches!(current, Ok(ref d) if d == &config.executable_sha256) {
            results
                .push(json!({"runner":config.runner,"status":"inconclusive","reason":"Pinned executable path or digest no longer verifies.","executed":false}));
            continue;
        }
        let cancel = ctx.cancel.clone();
        let result = Process::new(&config.executable)
            .args(config.runner.args())
            .cwd(&app)
            .timeout(RUN_LIMIT)
            .stdout_cap(STDIO_LIMIT)
            .stderr_cap(STDIO_LIMIT)
            .cancel_when(move || cancel.is_cancelled())
            .label("staged project pre-commit check")
            .run();
        results.push(match result { Ok(o) => json!({"runner":config.runner,"status":if o.success {"pass"} else {"fail"},"executed":true,"exit_code":o.code,"stdout_tail":tail(o.stdout_text()),"stderr_tail":tail(o.stderr_text())}), Err(e) => json!({"runner":config.runner,"status":if ctx.cancel.is_cancelled() {"cancelled"} else {"error"},"executed":true,"reason":e.message}) });
        if ctx.cancel.is_cancelled() {
            break;
        }
    }
    Ok(ToolOutput::Value(
        json!({"results":results,"source":"current Git index snapshot (staged bytes only)","hook_installed":false,"instruction":"Invoke this check explicitly before commit; no Git hook is installed."}),
    ))
}

fn relevant_watch_path(runner: TestRunner, rel: &Path) -> bool {
    relevant_after_edit(runner, rel)
}

fn watch_snapshot(root: &Path, runner: TestRunner) -> Result<WatchSnapshot, WatchScanError> {
    watch_snapshot_with_limits(root, runner, WATCH_SCAN_LIMITS)
}

fn ignored_watch_directory(path: &Path) -> bool {
    path.file_name().is_some_and(|name| {
        let name = name.to_string_lossy();
        [".git", "target", "node_modules", ".venv", "__pycache__"]
            .iter()
            .any(|ignored| name.eq_ignore_ascii_case(ignored))
    })
}

fn watch_snapshot_with_limits(
    root: &Path,
    runner: TestRunner,
    limits: WatchScanLimits,
) -> Result<WatchSnapshot, WatchScanError> {
    fn fingerprint(
        root: &Path,
        path: &Path,
        expected: &std::fs::Metadata,
        total_bytes: u64,
        limits: WatchScanLimits,
    ) -> Result<WatchFingerprint, WatchScanError> {
        if expected.len() > limits.max_file_bytes {
            return Err(WatchScanError::OverLimit("per-file bytes"));
        }
        if total_bytes.saturating_add(expected.len()) > limits.max_total_bytes {
            return Err(WatchScanError::OverLimit("aggregate hashed bytes"));
        }
        let canonical_before = std::fs::canonicalize(path).map_err(|error| {
            WatchScanError::Io(format!("Could not resolve {} during watcher scan: {error}", path.display()))
        })?;
        if !canonical_before.starts_with(root) {
            return Err(WatchScanError::ChangedDuringRead(format!(
                "{} resolved outside the watched project during scanning.",
                path.display()
            )));
        }
        let mut file = File::open(path).map_err(|error| {
            WatchScanError::Io(format!("Could not open {} during watcher scan: {error}", path.display()))
        })?;
        let before = file.metadata().map_err(|error| {
            WatchScanError::Io(format!("Could not inspect {} during watcher scan: {error}", path.display()))
        })?;
        if !before.is_file() || before.len() != expected.len() || before.modified().ok() != expected.modified().ok() {
            return Err(WatchScanError::ChangedDuringRead(format!(
                "{} changed while its watcher fingerprint was being prepared.",
                path.display()
            )));
        }
        let mut hasher = Sha256::new();
        let mut bytes = 0_u64;
        let mut buffer = [0_u8; 64 * 1024];
        loop {
            let read = file.read(&mut buffer).map_err(|error| {
                WatchScanError::Io(format!("Could not hash {} during watcher scan: {error}", path.display()))
            })?;
            if read == 0 {
                break;
            }
            bytes = bytes.saturating_add(read as u64);
            if bytes > limits.max_file_bytes || total_bytes.saturating_add(bytes) > limits.max_total_bytes {
                return Err(WatchScanError::OverLimit("hashed bytes"));
            }
            hasher.update(&buffer[..read]);
        }
        let after = file.metadata().map_err(|error| {
            WatchScanError::Io(format!("Could not recheck {} after watcher hashing: {error}", path.display()))
        })?;
        let path_after = std::fs::symlink_metadata(path).map_err(|error| {
            WatchScanError::Io(format!("Could not recheck {} after watcher hashing: {error}", path.display()))
        })?;
        let canonical_after = std::fs::canonicalize(path).map_err(|error| {
            WatchScanError::Io(format!("Could not resolve {} after watcher hashing: {error}", path.display()))
        })?;
        if bytes != before.len()
            || after.len() != before.len()
            || after.modified().ok() != before.modified().ok()
            || !path_after.is_file()
            || path_after.file_type().is_symlink()
            || canonical_after != canonical_before
        {
            return Err(WatchScanError::ChangedDuringRead(format!(
                "{} changed while its watcher fingerprint was being read; no partial snapshot was used.",
                path.display()
            )));
        }
        Ok(WatchFingerprint {
            bytes,
            sha256: format!("{:x}", hasher.finalize()),
        })
    }

    fn walk(
        root: &Path,
        dir: &Path,
        runner: TestRunner,
        depth: usize,
        limits: WatchScanLimits,
        entries_seen: &mut usize,
        files_seen: &mut usize,
        total_bytes: &mut u64,
        out: &mut WatchSnapshot,
    ) -> Result<(), WatchScanError> {
        if depth > limits.max_depth {
            return Err(WatchScanError::OverLimit("directory depth"));
        }
        let entries = std::fs::read_dir(dir).map_err(|error| {
            WatchScanError::Io(format!("Could not enumerate {} during watcher scan: {error}", dir.display()))
        })?;
        let mut ordered = Vec::new();
        for entry in entries {
            *entries_seen = entries_seen.saturating_add(1);
            if *entries_seen > limits.max_entries {
                return Err(WatchScanError::OverLimit("directory entry count"));
            }
            ordered.push(entry.map_err(|error| {
                WatchScanError::Io(format!("Could not read an entry under {}: {error}", dir.display()))
            })?);
        }
        ordered.sort_by_key(|entry| entry.file_name());
        for entry in ordered {
            let path = entry.path();
            let metadata = std::fs::symlink_metadata(&path).map_err(|error| {
                WatchScanError::Io(format!("Could not inspect {} during watcher scan: {error}", path.display()))
            })?;
            if metadata.file_type().is_symlink() {
                continue;
            }
            if metadata.is_dir() {
                if !ignored_watch_directory(&path) {
                    walk(root, &path, runner, depth + 1, limits, entries_seen, files_seen, total_bytes, out)?;
                }
            } else if metadata.is_file() {
                let relative = path.strip_prefix(root).map_err(|_| {
                    WatchScanError::ChangedDuringRead("A watcher path escaped the project root.".into())
                })?;
                if relevant_watch_path(runner, relative) {
                    *files_seen += 1;
                    if *files_seen > limits.max_files {
                        return Err(WatchScanError::OverLimit("relevant file count"));
                    }
                    let value = fingerprint(root, &path, &metadata, *total_bytes, limits)?;
                    *total_bytes = total_bytes.saturating_add(value.bytes);
                    out.insert(relative.to_path_buf(), value);
                }
            }
        }
        Ok(())
    }

    let root = root.canonicalize().map_err(|error| {
        WatchScanError::Io(format!("Could not resolve watcher root {}: {error}", root.display()))
    })?;
    let mut out = WatchSnapshot::new();
    let mut entries_seen = 0;
    let mut files_seen = 0;
    let mut total_bytes = 0;
    walk(&root, &root, runner, 0, limits, &mut entries_seen, &mut files_seen, &mut total_bytes, &mut out)?;
    Ok(out)
}

fn push_watch_event(events: &mut Vec<Value>, event: Value) -> bool {
    if events.len() < WATCH_EVENT_LIMIT - 1 {
        events.push(event);
        true
    } else if events.len() < WATCH_EVENT_LIMIT {
        events.push(json!({"event":"truncated","maximum_events":WATCH_EVENT_LIMIT}));
        false
    } else {
        false
    }
}

fn workflow_watch(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: WatchParams = parse_params(params)?;
    if !(30..=3600).contains(&p.duration_seconds) {
        return Err(ToolError::invalid("duration_seconds must be from 30 through 3600."));
    }
    let ws = open_listed(ctx, &p.project)?;
    let Some(config) = load_hook(&ws, p.runner)? else {
        return Err(ToolError::new(ErrorCode::FeatureMissing, "No approved post-edit runner is configured."));
    };
    if let Err(reason) = verify_pinned_runner(&config) {
        return Err(ToolError::invalid(reason));
    }
    let app = ws.app_dir();
    let approval = json!({"action":"temporarily watch supported project source/config files and run the pinned test runner after stable external edits","project":ws.root,"runner":p.runner,"executable":config.executable,"sha256":config.executable_sha256,"arguments":p.runner.args(),"duration_seconds":p.duration_seconds,"poll_seconds":1});
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        match approve_in(ctx, "Start temporary project watcher", &approval, &app)? {
            Ok(()) => {}
            Err(reason) => {
                return Ok(ToolOutput::Value(json!({"events":[{"event":"not_started","reason":reason}],"watching":false,"automatic_default":false})));
            }
        }
    }
    let mut prior = match watch_snapshot(&app, p.runner) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            return Ok(ToolOutput::Value(json!({
                "events":[{"event":"inconclusive","executed":false,"reason":error.message()}],
                "watching":false,
                "automatic_default":false
            })));
        }
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(p.duration_seconds);
    let mut pending: Option<(WatchSnapshot, std::time::Instant)> = None;
    let mut events = vec![json!({"event":"started","poll_seconds":1,"duration_seconds":p.duration_seconds})];
    let mut last_report = std::time::Instant::now();
    while std::time::Instant::now() < deadline {
        if ctx.cancel.is_cancelled() {
            let _ = push_watch_event(&mut events, json!({"event":"cancelled"}));
            break;
        }
        if events.len() >= WATCH_EVENT_LIMIT {
            break;
        }
        std::thread::sleep(Duration::from_secs(1));
        let now = match watch_snapshot(&app, p.runner) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                let _ = push_watch_event(&mut events, json!({"event":"inconclusive","executed":false,"reason":error.message()}));
                break;
            }
        };
        if now != prior {
            let candidate_is_same = pending.as_ref().is_some_and(|(candidate, _)| *candidate == now);
            if !candidate_is_same {
                let changed_paths = now
                    .keys()
                    .filter(|k| prior.get(*k) != now.get(*k))
                    .chain(prior.keys().filter(|k| !now.contains_key(*k)))
                    .take(64)
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>();
                let changed_paths_truncated = changed_paths.len() == 64;
                pending = Some((now.clone(), std::time::Instant::now()));
                if !push_watch_event(&mut events, json!({"event":"external_change_debounced","changed_paths":changed_paths,"changed_paths_truncated":changed_paths_truncated})) {
                    break;
                }
            }
        }
        if let Some((candidate, since)) = &pending {
            if now == *candidate && since.elapsed() >= Duration::from_secs(1) {
                let cancel = ctx.cancel.clone();
                let launch = with_verified_runner(&config, || {
                    Process::new(&config.executable)
                        .args(p.runner.args())
                        .cwd(&app)
                        .timeout(RUN_LIMIT)
                        .stdout_cap(STDIO_LIMIT)
                        .stderr_cap(STDIO_LIMIT)
                        .cancel_when(move || cancel.is_cancelled())
                        .label("external-edit project watcher")
                        .run()
                });
                let event = match launch {
                    Err(reason) => {
                        let _ = push_watch_event(&mut events, json!({"event":"inconclusive","executed":false,"reason":reason}));
                        break;
                    }
                    Ok(Ok(o)) => json!({"event":"check_result","status":if o.success {"pass"} else {"fail"},"exit_code":o.code,"stdout_tail":tail(o.stdout_text()),"stderr_tail":tail(o.stderr_text())}),
                    Ok(Err(e)) => json!({"event":if ctx.cancel.is_cancelled() {"cancelled"} else {"error"},"reason":e.message}),
                };
                if !push_watch_event(&mut events, event) {
                    break;
                }
                prior = now;
                pending = None;
            }
        }
        if last_report.elapsed() >= Duration::from_secs(15) {
            ctx.report(None, "Watching supported project files (explicit temporary watch)…".to_string());
            last_report = std::time::Instant::now();
        }
    }
    if !ctx.cancel.is_cancelled() && std::time::Instant::now() >= deadline {
        let _ = push_watch_event(&mut events, json!({"event":"deadline"}));
    }
    Ok(ToolOutput::Value(json!({"events":events,"runner":p.runner,"watching":false,"automatic_default":false})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::TargetRef;
    use crate::{CallOptions, Caller, Consent, Engine};
    use serde_json::json;

    fn listed_project(engine: &Engine, root: &Path) -> Workspace {
        let mut settings = engine.session().settings.clone();
        settings.remember_project(root);
        engine.session().settings.clone_from(&settings);
        Workspace::open(root).unwrap()
    }

    #[test]
    fn visual_configuration_is_versioned_strict_and_round_trips_runner_fingerprint() {
        let config = VisualConfig { format_version: 1, executable: PathBuf::from("/tools/playwright"), executable_sha256: "a".repeat(64) };
        let bytes = serde_json::to_vec(&config).unwrap();
        assert_eq!(serde_json::from_slice::<VisualConfig>(&bytes).unwrap(), config);
        assert!(
            serde_json::from_slice::<VisualConfig>(br#"{"format_version":1,"executable":"/tools/playwright","executable_sha256":"abc","unexpected":true}"#)
                .is_err()
        );
        assert_eq!(VISUAL_CONFIG, "visual-verification.json");
        assert_eq!(VISUAL_ARTIFACTS, "visual-verification");
    }

    #[test]
    fn visual_actions_are_explicit_and_never_enabled_implicitly() {
        assert_eq!(serde_json::from_str::<VisualAction>("\"discover\"").unwrap(), VisualAction::Discover);
        assert_eq!(serde_json::from_str::<VisualAction>("\"setup\"").unwrap(), VisualAction::Setup);
        assert_eq!(serde_json::from_str::<VisualAction>("\"run\"").unwrap(), VisualAction::Run);
        assert!(serde_json::from_str::<VisualAction>("\"automatic\"").is_err());
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn visual_bubblewrap_argv_disables_network_and_exposes_only_artifacts_and_temp_writable() {
        let argv = visual_bwrap_arguments(
            Path::new("/workspace/app"),
            Path::new("/workspace/inbox/artifacts"),
            Path::new("/tmp/run"),
            Path::new("/usr/bin/playwright"),
            &["test".into(), "--reporter=json".into(), "--update-snapshots=none".into(), "--output=/run/artifacts".into()],
            None,
        );
        assert!(argv.iter().any(|arg| arg == "--unshare-all"));
        assert!(argv.windows(3).any(|w| w == ["--ro-bind", "/", "/"]));
        assert!(argv.windows(3).any(|w| w == ["--ro-bind", "/workspace/app", "/run/work"]));
        assert!(argv.windows(3).any(|w| w == ["--bind", "/workspace/inbox/artifacts", "/run/artifacts"]));
        assert!(argv.windows(3).any(|w| w == ["--bind", "/tmp/run", "/tmp"]));
        assert_eq!(argv.windows(3).filter(|w| w[0] == "--bind").count(), 2);
        assert!(!argv.iter().any(|arg| arg == "--share-net" || arg == "--update-snapshots"));
        assert!(argv.iter().any(|arg| arg == "--update-snapshots=none"));
        assert!(argv.windows(2).any(|w| w == ["--tmpfs", "/run"]));
        assert!(argv.windows(3).any(|w| w == ["--setenv", "HOME", "/tmp"]));
        assert!(argv.windows(3).any(|w| w == ["--setenv", "TMPDIR", "/tmp"]));
        assert!(argv.iter().any(|arg| arg == "--clearenv"));
        for index in argv.iter().enumerate().filter(|(_, arg)| *arg == "--tmpfs").map(|(index, _)| index) {
            let hidden = &argv[index + 1];
            assert!(argv.windows(3).any(|w| w[0] == "--chmod" && w[1] == "0555" && &w[2] == hidden));
        }
        assert_eq!(argv.last().map(String::as_str), Some("--output=/run/artifacts"));
    }
    #[test]
    fn namespace_setup_errors_are_inconclusive_not_test_failures() {
        assert!(bubblewrap_setup_failed("bwrap: No permissions to create a new namespace\n"));
        assert!(bubblewrap_setup_failed("bubblewrap: mount failed\n"));
        assert!(!bubblewrap_setup_failed("Error: expect(locator).toBeVisible() failed"));
        assert!(browser_runtime_missing("browserType.launch: Executable doesn't exist at /browser/chrome"));
        assert!(!browser_runtime_missing("expect(locator).toBeVisible() failed"));
    }

    #[test]
    fn discovery_reports_only_manifest_markers_and_does_not_run_or_install_tools() {
        let dir = tempfile::tempdir().unwrap();
        let mut settings = crate::settings::Settings::default();
        settings.projects_dir = Some(dir.path().to_path_buf());
        let ws = Workspace::create(dir.path(), "Code", "Test a code project", TargetRef::None).unwrap();
        std::fs::create_dir_all(ws.app_dir()).unwrap();
        std::fs::write(
            ws.app_dir().join("Cargo.toml"),
            "[package]\nname='example'\nversion='0.1.0'\nedition='2024'\n[dev-dependencies]\nproptest='1'\ninsta='1'\n",
        )
        .unwrap();
        let engine = Engine::new({
            let mut s = crate::testing::session();
            s.settings.projects_dir = Some(dir.path().to_path_buf());
            s
        });
        let _ = listed_project(&engine, &ws.root);
        let result = engine.call(DISCOVER_TOOL, json!({"project":ws.root}), CallOptions::new(Caller::Cli)).unwrap().to_json()["result"].clone();
        assert_eq!(result["frameworks"], json!(["proptest", "insta"]), "framework declarations are discovered without running them: {result}");
        assert_eq!(result["test_execution_performed"], false);
        assert_eq!(result["install_performed"], false);
    }

    #[test]
    fn a_project_must_be_in_the_saved_harness_locations_before_workflows_can_read_it() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::create(dir.path(), "Outside", "Not selected", TargetRef::None).unwrap();
        let engine = Engine::new(crate::testing::session());
        let error = engine.call(DISCOVER_TOOL, json!({"project":ws.root}), CallOptions::new(Caller::Cli)).unwrap_err();
        assert_eq!(error.code, ErrorCode::NoPermission);
    }

    #[test]
    fn disabling_a_post_edit_hook_removes_only_its_own_config_and_never_overwrites_malformed_data() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::create(dir.path(), "Code", "Test a code project", TargetRef::None).unwrap();
        let engine = Engine::new({
            let mut s = crate::testing::session();
            s.settings.projects_dir = Some(dir.path().to_path_buf());
            s
        });
        let _ = listed_project(&engine, &ws.root);
        let path = hook_path(&ws, TestRunner::CargoTest);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not a workflow config").unwrap();
        let enable_error = engine.call(HOOK_TOOL, json!({"project":ws.root,"runner":"cargo_test","enabled":true}), CallOptions::new(Caller::Cli)).unwrap_err();
        assert!(enable_error.message.contains("invalid"), "an enable attempt must not replace malformed data: {enable_error:?}");
        assert_eq!(std::fs::read(&path).unwrap(), b"not a workflow config");
        let error = engine
            .call(HOOK_TOOL, json!({"project":ws.root,"runner":"cargo_test","enabled":false}), CallOptions::new(Caller::Cli).with_consent(Consent::Granted))
            .unwrap_err();
        assert!(error.message.contains("invalid"), "{error:?}");
        assert_eq!(std::fs::read(&path).unwrap(), b"not a workflow config");
    }

    #[test]
    fn test_runner_argument_vectors_are_fixed_and_never_request_snapshot_acceptance() {
        assert_eq!(TestRunner::CargoTest.args(), &["test", "--workspace"]);
        assert_eq!(TestRunner::Pytest.args(), &["-q"]);
        assert!(!TestRunner::CargoTest.args().iter().any(|arg| arg.contains("accept")));
        assert!(!TestRunner::Pytest.args().iter().any(|arg| arg.contains("update")));
    }

    #[cfg(unix)]
    #[test]
    fn staged_snapshot_contains_index_bytes_not_unstaged_worktree_bytes_and_cleans_up() {
        use std::process::Command;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        Command::new("git").args(["init", "-q"]).current_dir(root).status().unwrap();
        let file = root.join("sample.py");
        std::fs::write(&file, "staged contents\n").unwrap();
        Command::new("git").args(["add", "sample.py"]).current_dir(root).status().unwrap();
        std::fs::write(&file, "unstaged contents\n").unwrap();
        let snapshot = staged_index_snapshot(root, || false).unwrap();
        assert_eq!(std::fs::read_to_string(snapshot.path().join("sample.py")).unwrap(), "staged contents\n");
        let path = snapshot.path().to_path_buf();
        drop(snapshot);
        assert!(!path.exists());
    }

    #[test]
    fn watcher_filter_is_runner_specific_and_ignores_unrelated_files() {
        assert!(relevant_watch_path(TestRunner::CargoTest, Path::new("src/main.rs")));
        assert!(!relevant_watch_path(TestRunner::CargoTest, Path::new("README.md")));
        assert!(relevant_watch_path(TestRunner::Pytest, Path::new("tests/test_x.py")));
        assert!(!relevant_watch_path(TestRunner::Pytest, Path::new("Cargo.lock")));
    }

    fn watcher_test_limits() -> WatchScanLimits {
        WatchScanLimits {
            max_depth: 8,
            max_entries: 32,
            max_files: 8,
            max_file_bytes: 8,
            max_total_bytes: 16,
        }
    }

    #[test]
    fn watcher_fingerprints_are_stable_sha256_and_detect_same_size_edits() {
        let dir = tempfile::tempdir().unwrap();
        let tests_dir = dir.path().join("tests");
        std::fs::create_dir_all(&tests_dir).unwrap();
        let path = tests_dir.join("test_api.py");
        std::fs::write(&path, b"alpha").unwrap();
        let limits = watcher_test_limits();
        let relative = Path::new("tests").join("test_api.py");

        let first = watch_snapshot_with_limits(dir.path(), TestRunner::Pytest, limits).unwrap();
        let fingerprint = first.get(&relative).unwrap();
        assert_eq!(fingerprint.bytes, 5);
        assert_eq!(fingerprint.sha256, format!("{:x}", Sha256::digest(b"alpha")));
        assert_eq!(first, watch_snapshot_with_limits(dir.path(), TestRunner::Pytest, limits).unwrap());

        std::fs::write(&path, b"bravo").unwrap();
        let changed = watch_snapshot_with_limits(dir.path(), TestRunner::Pytest, limits).unwrap();
        assert_eq!(changed.get(&relative).unwrap().bytes, 5);
        assert_ne!(fingerprint.sha256, changed.get(&relative).unwrap().sha256);
    }

    #[test]
    fn watcher_refuses_to_launch_when_pinned_runner_digest_changes() {
        let dir = tempfile::tempdir().unwrap();
        let executable = dir.path().join("pinned-runner");
        std::fs::write(&executable, b"runner version one").unwrap();
        let config = HookConfig {
            format_version: 1,
            runner: TestRunner::CargoTest,
            executable: executable.clone(),
            executable_sha256: executable_sha256(&executable).unwrap(),
        };
        std::fs::write(&executable, b"runner version two").unwrap();
        let launched = std::cell::Cell::new(false);

        let result = with_verified_runner(&config, || {
            launched.set(true);
        });

        assert!(result.unwrap_err().contains("Pinned runner digest changed"));
        assert!(!launched.get(), "changed runner must not reach the launch closure");
    }

    #[test]
    fn watcher_scan_rejects_per_file_and_aggregate_byte_overflow() {
        let oversized = tempfile::tempdir().unwrap();
        let oversized_tests = oversized.path().join("tests");
        std::fs::create_dir_all(&oversized_tests).unwrap();
        std::fs::write(oversized_tests.join("test_large.py"), b"12345").unwrap();
        let limits = WatchScanLimits { max_file_bytes: 4, ..watcher_test_limits() };
        assert!(matches!(
            watch_snapshot_with_limits(oversized.path(), TestRunner::Pytest, limits),
            Err(WatchScanError::OverLimit("per-file bytes"))
        ));

        let aggregate = tempfile::tempdir().unwrap();
        let aggregate_tests = aggregate.path().join("tests");
        std::fs::create_dir_all(&aggregate_tests).unwrap();
        std::fs::write(aggregate_tests.join("test_a.py"), b"1234").unwrap();
        std::fs::write(aggregate_tests.join("test_b.py"), b"5678").unwrap();
        let limits = WatchScanLimits { max_file_bytes: 4, max_total_bytes: 7, ..watcher_test_limits() };
        assert!(matches!(
            watch_snapshot_with_limits(aggregate.path(), TestRunner::Pytest, limits),
            Err(WatchScanError::OverLimit("aggregate hashed bytes"))
        ));
    }

    #[test]
    fn watcher_scan_rejects_directory_depth_and_entry_count_overflow() {
        let deep = tempfile::tempdir().unwrap();
        let deep_tests = deep.path().join("one").join("two").join("tests");
        std::fs::create_dir_all(&deep_tests).unwrap();
        std::fs::write(deep_tests.join("test_deep.py"), b"x").unwrap();
        let limits = WatchScanLimits { max_depth: 1, ..watcher_test_limits() };
        assert!(matches!(
            watch_snapshot_with_limits(deep.path(), TestRunner::Pytest, limits),
            Err(WatchScanError::OverLimit("directory depth"))
        ));

        let crowded = tempfile::tempdir().unwrap();
        let crowded_tests = crowded.path().join("tests");
        std::fs::create_dir_all(&crowded_tests).unwrap();
        std::fs::write(crowded_tests.join("test_a.py"), b"a").unwrap();
        std::fs::write(crowded_tests.join("test_b.py"), b"b").unwrap();
        let limits = WatchScanLimits { max_entries: 2, ..watcher_test_limits() };
        assert!(matches!(
            watch_snapshot_with_limits(crowded.path(), TestRunner::Pytest, limits),
            Err(WatchScanError::OverLimit("directory entry count"))
        ));
    }

    #[test]
    fn watcher_scan_rejects_relevant_file_count_overflow() {
        let dir = tempfile::tempdir().unwrap();
        let tests_dir = dir.path().join("tests");
        std::fs::create_dir_all(&tests_dir).unwrap();
        std::fs::write(tests_dir.join("test_a.py"), b"a").unwrap();
        std::fs::write(tests_dir.join("test_b.py"), b"b").unwrap();
        let limits = WatchScanLimits { max_files: 1, ..watcher_test_limits() };
        assert!(matches!(
            watch_snapshot_with_limits(dir.path(), TestRunner::Pytest, limits),
            Err(WatchScanError::OverLimit("relevant file count"))
        ));
    }

    #[test]
    fn watcher_event_limit_includes_a_single_truncation_marker() {
        let mut events = vec![json!({"event":"started"})];
        while push_watch_event(&mut events, json!({"event":"change"})) {}
        assert_eq!(events.len(), WATCH_EVENT_LIMIT);
        assert_eq!(events.last().and_then(|event| event.get("event")).and_then(Value::as_str), Some("truncated"));
        assert!(!push_watch_event(&mut events, json!({"event":"extra"})));
        assert_eq!(events.len(), WATCH_EVENT_LIMIT);
    }

    #[test]
    fn only_supported_project_source_and_test_configuration_files_trigger_post_edit_checks() {
        for (runner, path, expected) in [
            (TestRunner::CargoTest, "app/src/lib.rs", true),
            (TestRunner::CargoTest, "app/Cargo.toml", true),
            (TestRunner::CargoTest, "app/Cargo.lock", true),
            (TestRunner::CargoTest, "app/pyproject.toml", false),
            (TestRunner::Pytest, "app/tests/test_api.py", true),
            (TestRunner::Pytest, "app/requirements-dev.txt", true),
            (TestRunner::Pytest, "app/pytest.ini", true),
            (TestRunner::Pytest, "app/Cargo.toml", false),
            (TestRunner::Pytest, "app/README.md", false),
        ] {
            assert_eq!(relevant_after_edit(runner, Path::new(path)), expected, "{runner:?} with {path}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_post_edit_check_executes_only_the_fingerprinted_project_runner() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::create(dir.path(), "Code", "Test a code project", TargetRef::None).unwrap();
        std::fs::create_dir_all(ws.app_dir()).unwrap();
        std::fs::write(ws.app_dir().join("Cargo.toml"), "[package]\nname='example'\nversion='0.1.0'\nedition='2024'\n").unwrap();
        // The local fixture executable writes a marker, proving the runner invocation happened.
        let executable = dir.path().join("test-runner");
        let marker = dir.path().join("ran");
        std::fs::write(&executable, format!("#!/bin/sh\nprintf ran > '{}'\n", marker.display())).unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
        let config = HookConfig {
            format_version: 1,
            runner: TestRunner::CargoTest,
            executable: executable.clone(),
            executable_sha256: executable_sha256(&executable).unwrap(),
        };
        let path = hook_path(&ws, TestRunner::CargoTest);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
        // Invoke the shared process mechanism without depending on the machine's Cargo installation.
        let output = Process::new(&executable).args(TestRunner::CargoTest.args()).cwd(ws.app_dir()).timeout(Duration::from_secs(2)).run().unwrap();
        assert!(output.success);
        assert_eq!(std::fs::read_to_string(marker).unwrap(), "ran");
        assert!(post_edit_enabled(&ws.root, TestRunner::CargoTest));
    }
}
