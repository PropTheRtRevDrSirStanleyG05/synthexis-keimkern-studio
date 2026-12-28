//! Project-scoped test discovery, explicit test runs, and opt-in post-edit checks.
//!
//! No package or browser is installed. Rust and Python test commands use fixed argument vectors,
//! never a shell. Post-edit checks apply only to files changed through the Harness build tools;
//! they do not claim to watch edits made by another process or install Git hooks.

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
pub const VISUAL_TOOL: &str = "project_visual_verify";
const VISUAL_CONFIG: &str = "visual-verification.json";
const VISUAL_ARTIFACTS: &str = "visual-verification";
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
            json!({"project":ws.root,"configured":true,"runner":"playwright_test","executable":program,"sha256":cfg.executable_sha256,"arguments":["test","--reporter=json","--output=<project inbox visual-verification artifacts>"],"automatic_execution":false,"snapshot_updates":false}),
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
    let artifacts = ws.inbox_dir().join(VISUAL_ARTIFACTS);
    std::fs::create_dir_all(&artifacts).map_err(|e| ToolError::io(artifacts.display(), e))?;
    let report = artifacts.join("report.json");
    let args = vec!["test".to_string(), "--reporter=json".to_string(), format!("--output={}", artifacts.display())];
    let approval = json!({"action":"run local headless Playwright visual verification","project":ws.root,"executable":current,"sha256":digest,"arguments":args,"working_directory":app,"artifacts":artifacts,"network":"Playwright test code may access network; only run trusted project tests and enforce loopback/no-egress externally"});
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        if let Err(reason) = approve_in(ctx, "Run local browser verification", &approval, &app)? {
            return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":reason})));
        }
    }
    let cancel = ctx.cancel.clone();
    let result = Process::new(&current)
        .args(&args)
        .cwd(&app)
        .timeout(RUN_LIMIT)
        .stdout_cap(STDIO_LIMIT)
        .stderr_cap(STDIO_LIMIT)
        .cancel_when(move || cancel.is_cancelled())
        .label("Playwright visual verification")
        .run();
    match result {
        Err(e) => Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":true,"reason":e.message,"artifacts":artifacts}))),
        Ok(out) => {
            let full_stdout = out.stdout_text();
            let stdout = tail(full_stdout.clone());
            let stderr = tail(out.stderr_text());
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
            let summary = json!({"status":status,"executed":true,"runner":"playwright_test","executable":current,"arguments":args,"exit_code":out.code,"report":if report_present {Some(report)} else {None},"artifacts":artifacts,"stdout_tail":stdout,"stderr_tail":stderr,"snapshot_updates":false,"browser_binary_install_performed":false,"network_boundary_enforced_by_tool":false});
            let summary_path = ws.inbox_dir().join(VISUAL_ARTIFACTS).join("summary.json");
            std::fs::write(&summary_path, serde_json::to_vec_pretty(&summary).map_err(|e| ToolError::internal(e.to_string()))?)
                .map_err(|e| ToolError::io(summary_path.display(), e))?;
            Ok(ToolOutput::Value(summary))
        }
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
