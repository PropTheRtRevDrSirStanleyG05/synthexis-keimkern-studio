//! Craft Anything sidecar integration (Synthexis KeimKern Studio).
//!
//! Craft Anything (storytold/craft-anything, v0.8.0, commit fa670de) is a
//! separate upstream program, dual-licensed MIT OR Apache-2.0. It is NOT
//! vendored or linked into this crate: KeimKern talks to an installed
//! `craft-anything-cli` executable as a sidecar process over its documented
//! CLI (`doctor` / `commands` / `mcp` / `rebuild`), with bounded timeouts,
//! bounded output, secret redaction, and an explicit allowlisted argv
//! (never a shell). Clean-room mode is the default for every run; Deep mode
//! (which lets Craft Anything read a target's code/files/page source) is
//! refused unless the caller passes `deep_acknowledged: true`.
//!
//! Public contract (used by the Orion-Synthexis API surface):
//! [`status_value`], [`tool_definition`], [`handle_action`] with actions
//! `status`, `doctor`, `commands`, `mcp_tools`, `mcp_call`,
//! `rebuild_start`, `job_status`, `job_list`, `job_cancel`, `job_logs`,
//! `job_answer`, `project_state`, `configure_backend`, plus the engine
//! catalog actions `engines`, `engine_download`, `engine_scaffold`
//! (Unity/Unreal/Godot/Rust/STANBEYOND Spark; see
//! [`crate::craft_engines`]). A rebuild may carry `engine: "<id>"`,
//! which appends that engine's brief to the Craft request.
//! Every result carries an `attribution` object naming the upstream.
//!
//! Android: there is no sidecar process; discovery reports unavailable and
//! every process-spawning action fails gracefully. The GUI panel shows the
//! same unavailable state instead of controls that cannot work.

use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const UPSTREAM_NAME: &str = "Craft Anything";
pub const UPSTREAM_VERSION: &str = "0.8.0";
pub const UPSTREAM_COMMIT: &str = "fa670de";
pub const UPSTREAM_LICENSE: &str = "MIT OR Apache-2.0";
pub const UPSTREAM_REPO: &str = "https://github.com/storytold/craft-anything";
pub const ENV_BIN: &str = "KEIMKERN_CRAFT_ANYTHING_BIN";
pub const BACKEND_NAME: &str = "Orion-Synthexis";
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8765/v1";
pub const DEFAULT_MODEL: &str = "orion-synthexis";
const CONFIG_MARKER_START: &str = "# >>> keimkern-craft-anything-backend v1 >>>";
const CONFIG_MARKER_END: &str = "# <<< keimkern-craft-anything-backend v1 <<<";

const MAX_OUTPUT_BYTES: usize = 256 * 1024;
const MAX_MCP_LINE_BYTES: usize = 1024 * 1024;
const MAX_MCP_ARGUMENTS_BYTES: usize = 64 * 1024;
const MAX_TARGET_CHARS: usize = 2048;
const MAX_REQUEST_CHARS: usize = 16_000;
const MAX_ANSWER_CHARS: usize = 4_000;
const MAX_LOG_LINES: usize = 500;
const MAX_LOG_LINE_CHARS: usize = 2_000;
const MAX_RUNNING_JOBS: usize = 2;
const MAX_RETAINED_JOBS: usize = 16;
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

pub fn attribution() -> Value {
    json!({
        "upstream": UPSTREAM_NAME,
        "upstream_version": UPSTREAM_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_license": UPSTREAM_LICENSE,
        "upstream_repo": UPSTREAM_REPO,
        "integration": "external craft-anything-cli sidecar process (not vendored, not linked); \
                        Synthexis KeimKern Studio drives its doctor/commands/mcp/rebuild CLI",
    })
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn truncate_chars(text: &str, max: usize) -> (String, bool) {
    if text.chars().count() <= max {
        return (text.to_string(), false);
    }
    (text.chars().take(max).collect(), true)
}

// ---------------------------------------------------------------------------
// Secret redaction. Applied to every piece of sidecar output, log line and
// JSON result before it leaves this module. No API key is ever stored by
// this integration; redaction is defence-in-depth for upstream output.
// ---------------------------------------------------------------------------

const SENSITIVE_NAMES: &[&str] = &[
    "api_key",
    "apikey",
    "api-key",
    "x-api-key",
    "access_token",
    "refresh_token",
    "auth_token",
    "client_secret",
    "private_key",
    "authorization",
    "password",
    "passwd",
    "secret",
    "token",
];

fn is_secret_value_char(c: char) -> bool {
    !c.is_whitespace() && !matches!(c, '"' | '\'' | ',' | '}' | ']' | ';' | ')' | '<' | '>')
}

/// Redact `name = value` / `"name": "value"` assignments, `Bearer …` tokens
/// and `sk-…` style keys from free text.
pub fn redact_secrets(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();

    for name in SENSITIVE_NAMES {
        let mut from = 0usize;
        while let Some(rel) = lower[from..].find(name) {
            let start = from + rel;
            let after_name = start + name.len();
            from = after_name;
            // The name must not be the tail of a longer identifier
            // (e.g. `max_tokens` must not match `token`).
            if start > 0 {
                let prev = bytes[start - 1] as char;
                if prev.is_ascii_alphanumeric() || prev == '_' || prev == '-' {
                    continue;
                }
            }
            // Skip an optional closing quote, spaces, then require ':'/'='.
            let mut i = after_name;
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                i += 1;
            }
            while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
            if i >= bytes.len() || (bytes[i] != b':' && bytes[i] != b'=') {
                continue;
            }
            i += 1;
            while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
            let quoted = i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'');
            if quoted {
                i += 1;
            }
            let value_start = i;
            while i < bytes.len() && is_secret_value_char(bytes[i] as char) {
                i += 1;
            }
            if i > value_start {
                spans.push((value_start, i));
            }
        }
    }

    // Bearer tokens.
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find("bearer ") {
        let start = from + rel + "bearer ".len();
        from = start;
        let mut i = start;
        while i < bytes.len() && is_secret_value_char(bytes[i] as char) {
            i += 1;
        }
        if i > start + 3 {
            spans.push((start, i));
        }
    }

    // sk-… provider keys (also sk-proj-…, sk-ant-…).
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find("sk-") {
        let start = from + rel;
        from = start + 3;
        if start > 0 {
            let prev = bytes[start - 1] as char;
            if prev.is_ascii_alphanumeric() || prev == '_' || prev == '-' {
                continue;
            }
        }
        let mut i = start + 3;
        while i < bytes.len() {
            let c = bytes[i] as char;
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                i += 1;
            } else {
                break;
            }
        }
        if i - start >= 11 {
            spans.push((start, i));
        }
    }

    if spans.is_empty() {
        return text.to_string();
    }
    spans.sort_unstable();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for (start, end) in spans {
        if start < cursor {
            continue;
        }
        out.push_str(&text[cursor..start]);
        out.push_str("[redacted]");
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

fn is_sensitive_key(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    k == "token"
        || k.contains("api_key")
        || k.contains("apikey")
        || k.contains("api-key")
        || k.contains("access_token")
        || k.contains("refresh_token")
        || k.contains("auth_token")
        || k.contains("secret")
        || k.contains("password")
        || k.contains("passwd")
        || k.contains("authorization")
        || k.contains("private_key")
}

/// Recursively redact a JSON value (sensitive keys + secret-looking strings).
pub fn redact_value(value: &Value) -> Value {
    redact_value_depth(value, 0)
}

fn redact_value_depth(value: &Value, depth: usize) -> Value {
    if depth > 16 {
        return json!("[truncated: nesting too deep]");
    }
    match value {
        Value::String(s) => Value::String(redact_secrets(s)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .take(1000)
                .map(|item| redact_value_depth(item, depth + 1))
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (key, item) in map.iter().take(1000) {
                if is_sensitive_key(key) && item.is_string() {
                    out.insert(key.clone(), json!("[redacted]"));
                } else {
                    out.insert(key.clone(), redact_value_depth(item, depth + 1));
                }
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// Sidecar discovery: $KEIMKERN_CRAFT_ANYTHING_BIN, then bundled beside this
// executable, then PATH. `craft-anything-cli[.exe]` is the CLI. A plain
// `craft-anything[.exe]` is the upstream desktop app, which in v0.8.0 has
// no `--cli` mode, so it is reported as a desktop-only candidate and is
// never spawned (spawning it would open a GUI window, not a CLI).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Sidecar {
    pub path: PathBuf,
    /// "env" | "bundled" | "path"
    pub source: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct Discovery {
    pub sidecar: Option<Sidecar>,
    /// A plain desktop `craft-anything` binary that was found but cannot be
    /// driven as a CLI.
    pub desktop_only: Option<PathBuf>,
    /// `$KEIMKERN_CRAFT_ANYTHING_BIN` was set but unusable; discovery does
    /// not silently fall through to PATH in that case.
    pub env_error: Option<String>,
    pub platform_note: Option<String>,
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn cli_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &["craft-anything-cli.exe", "craft-anything-cli"]
    } else {
        &["craft-anything-cli", "craft-anything-cli.exe"]
    }
}

fn desktop_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &["craft-anything.exe", "craft-anything"]
    } else {
        &["craft-anything", "craft-anything.exe"]
    }
}

fn scan_dir(dir: &Path, found: &mut Discovery, source: &'static str) {
    if found.sidecar.is_none() {
        for name in cli_names() {
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                found.sidecar = Some(Sidecar {
                    path: candidate,
                    source,
                });
                break;
            }
        }
    }
    if found.desktop_only.is_none() {
        for name in desktop_names() {
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                found.desktop_only = Some(candidate);
                break;
            }
        }
    }
}

pub fn discover() -> Discovery {
    let mut found = Discovery::default();
    if cfg!(target_os = "android") {
        found.platform_note = Some(
            "Android: no Craft Anything sidecar process is available on this platform.".to_string(),
        );
        return found;
    }
    if let Ok(raw) = std::env::var(ENV_BIN) {
        let raw = raw.trim();
        if !raw.is_empty() {
            let path = PathBuf::from(raw);
            let path = if path.is_absolute() {
                path
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(&path))
                    .unwrap_or(path)
            };
            if is_executable_file(&path) {
                // An explicitly configured binary is trusted as the CLI
                // whatever its file name (wrappers/renamed builds included).
                found.sidecar = Some(Sidecar {
                    path,
                    source: "env",
                });
            } else {
                found.env_error = Some(format!(
                    "{ENV_BIN} is set to {} but that is not an executable file; \
                     fix it or unset it to use bundled/PATH discovery",
                    path.display()
                ));
            }
            return found;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            scan_dir(dir, &mut found, "bundled");
            scan_dir(&dir.join("craft-anything"), &mut found, "bundled");
            scan_dir(&dir.join("sidecars"), &mut found, "bundled");
        }
    }
    if found.sidecar.is_none() {
        if let Some(paths) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&paths) {
                if dir.as_os_str().is_empty() {
                    continue;
                }
                scan_dir(&dir, &mut found, "path");
                if found.sidecar.is_some() {
                    break;
                }
            }
        }
    }
    found
}

fn require_sidecar() -> Result<Sidecar, String> {
    let found = discover();
    if let Some(error) = found.env_error {
        return Err(error);
    }
    if let Some(note) = found.platform_note {
        return Err(note);
    }
    match found.sidecar {
        Some(sidecar) => Ok(sidecar),
        None => Err(match found.desktop_only {
            Some(desktop) => format!(
                "only the Craft Anything desktop app was found ({}); it has no CLI mode in \
                 v{UPSTREAM_VERSION}. Install craft-anything-cli beside this app, put it on \
                 PATH, or set {ENV_BIN} to its path",
                desktop.display()
            ),
            None => format!(
                "craft-anything-cli not found: install Craft Anything v{UPSTREAM_VERSION} \
                 ({UPSTREAM_REPO}), put craft-anything-cli on PATH or beside this app, or set \
                 {ENV_BIN} to its path"
            ),
        }),
    }
}

// ---------------------------------------------------------------------------
// Bounded one-shot process runs (doctor / commands / --version).
// ---------------------------------------------------------------------------

pub(crate) struct BoundedOutput {
    pub(crate) exit_code: Option<i32>,
    pub(crate) timed_out: bool,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) stdout_truncated: bool,
    pub(crate) stderr_truncated: bool,
}

/// Bounded one-shot run of an arbitrary discovered binary (used by the
/// engine catalog's explicit Spark `--version` probe).
pub(crate) fn run_bounded_path(
    path: &Path,
    args: &[String],
    timeout: Duration,
    max_output: usize,
) -> Result<BoundedOutput, String> {
    run_bounded(
        &Sidecar {
            path: path.to_path_buf(),
            source: "engine",
        },
        args,
        timeout,
        max_output,
    )
}

fn spawn_reader(
    mut stream: impl Read + Send + 'static,
    cap: usize,
) -> mpsc::Receiver<(Vec<u8>, usize)> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut kept: Vec<u8> = Vec::new();
        let mut total = 0usize;
        let mut buf = [0u8; 8192];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    total += n;
                    if kept.len() < cap {
                        let take = (cap - kept.len()).min(n);
                        kept.extend_from_slice(&buf[..take]);
                    }
                    // Keep draining past the cap so the child never blocks
                    // on a full pipe; only the kept prefix is bounded.
                }
                Err(_) => break,
            }
        }
        let _ = tx.send((kept, total));
    });
    rx
}

fn run_bounded(
    sidecar: &Sidecar,
    args: &[String],
    timeout: Duration,
    max_output: usize,
) -> Result<BoundedOutput, String> {
    if cfg!(target_os = "android") {
        return Err("Android: no Craft Anything sidecar process is available.".to_string());
    }
    let mut command = std::process::Command::new(&sidecar.path);
    command
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|e| format!("could not start {}: {e}", sidecar.path.display()))?;
    let stdout_rx = child.stdout.take().map(|s| spawn_reader(s, max_output));
    let stderr_rx = child.stderr.take().map(|s| spawn_reader(s, max_output));
    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    break child.wait().ok().and_then(|s| s.code());
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("waiting for craft-anything-cli failed: {e}")),
        }
    };
    let collect = |rx: Option<mpsc::Receiver<(Vec<u8>, usize)>>| -> (String, bool) {
        match rx {
            Some(rx) => match rx.recv_timeout(Duration::from_secs(2)) {
                Ok((bytes, total)) => (
                    redact_secrets(&String::from_utf8_lossy(&bytes)),
                    total > bytes.len(),
                ),
                Err(_) => (String::new(), true),
            },
            None => (String::new(), false),
        }
    };
    let (stdout, stdout_truncated) = collect(stdout_rx);
    let (stderr, stderr_truncated) = collect(stderr_rx);
    Ok(BoundedOutput {
        exit_code,
        timed_out,
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
    })
}

fn bounded_output_value(out: &BoundedOutput) -> Value {
    let (stdout_text, stdout_text_truncated) = truncate_chars(&out.stdout, 8000);
    let (stderr_text, stderr_text_truncated) = truncate_chars(&out.stderr, 4000);
    let parsed = {
        let trimmed = out.stdout.trim();
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            serde_json::from_str::<Value>(trimmed)
                .ok()
                .map(|v| redact_value(&v))
        } else {
            None
        }
    };
    json!({
        "exit_code": out.exit_code,
        "timed_out": out.timed_out,
        "stdout": stdout_text,
        "stdout_truncated": out.stdout_truncated || stdout_text_truncated,
        "stderr": stderr_text,
        "stderr_truncated": out.stderr_truncated || stderr_text_truncated,
        "json": parsed,
    })
}

fn timeout_arg(args: &Value, default_secs: u64, max_secs: u64) -> Result<Duration, String> {
    match args.get("timeout_secs") {
        None | Some(Value::Null) => Ok(Duration::from_secs(default_secs)),
        Some(v) => {
            let secs = v
                .as_u64()
                .ok_or_else(|| "timeout_secs must be a positive integer".to_string())?;
            if secs == 0 || secs > max_secs {
                return Err(format!("timeout_secs must be between 1 and {max_secs}"));
            }
            Ok(Duration::from_secs(secs))
        }
    }
}

fn doctor_value(sidecar: &Sidecar, args: &Value) -> Result<Value, String> {
    let timeout = timeout_arg(args, 20, 60)?;
    let version = run_bounded(
        sidecar,
        &["--version".to_string()],
        Duration::from_secs(5),
        4096,
    )?;
    let doctor = run_bounded(sidecar, &["doctor".to_string()], timeout, MAX_OUTPUT_BYTES)?;
    Ok(json!({
        "sidecar": sidecar_value(sidecar),
        "version": bounded_output_value(&version),
        "doctor": bounded_output_value(&doctor),
    }))
}

fn commands_value(sidecar: &Sidecar, args: &Value) -> Result<Value, String> {
    let timeout = timeout_arg(args, 20, 60)?;
    let out = run_bounded(
        sidecar,
        &["commands".to_string()],
        timeout,
        MAX_OUTPUT_BYTES,
    )?;
    let mut value = bounded_output_value(&out);
    value["sidecar"] = sidecar_value(sidecar);
    Ok(value)
}

fn sidecar_value(sidecar: &Sidecar) -> Value {
    json!({
        "path": sidecar.path.display().to_string(),
        "source": sidecar.source,
    })
}

// ---------------------------------------------------------------------------
// Mode gate: CleanRoom by default; Deep only with explicit acknowledgement.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    CleanRoom,
    Deep,
}

impl Mode {
    fn flag(self) -> &'static str {
        match self {
            Mode::CleanRoom => "--clean-room",
            Mode::Deep => "--deep",
        }
    }
    fn name(self) -> &'static str {
        match self {
            Mode::CleanRoom => "clean_room",
            Mode::Deep => "deep",
        }
    }
}

fn parse_mode(args: &Value) -> Result<Mode, String> {
    let deep_requested = match args.get("mode") {
        None | Some(Value::Null) => args.get("deep").and_then(Value::as_bool).unwrap_or(false),
        Some(Value::String(mode)) => match mode.trim().to_ascii_lowercase().as_str() {
            "clean_room" | "clean-room" | "cleanroom" | "clean" => false,
            "deep" => true,
            other => {
                return Err(format!(
                    "unknown mode {other:?}: use \"clean_room\" (default) or \"deep\""
                ))
            }
        },
        Some(_) => return Err("mode must be a string".to_string()),
    };
    if !deep_requested {
        return Ok(Mode::CleanRoom);
    }
    if args
        .get("deep_acknowledged")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        Ok(Mode::Deep)
    } else {
        Err(
            "Deep mode lets Craft Anything read a target's code, files and page source; \
             it requires deep_acknowledged=true from the person. Clean-room is the default."
                .to_string(),
        )
    }
}

// ---------------------------------------------------------------------------
// MCP stdio client: JSON-RPC 2.0, one message per line, bounded line size,
// overall deadline, notifications skipped, child always killed afterwards.
// ---------------------------------------------------------------------------

struct McpSession {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    lines: mpsc::Receiver<Result<String, String>>,
    stderr_tail: Arc<Mutex<String>>,
    next_id: u64,
    notifications_seen: usize,
}

impl McpSession {
    fn start(sidecar: &Sidecar, argv: &[String], max_line: usize) -> Result<Self, String> {
        if cfg!(target_os = "android") {
            return Err("Android: no Craft Anything sidecar process is available.".to_string());
        }
        let mut child = std::process::Command::new(&sidecar.path)
            .args(argv)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("could not start {} mcp: {e}", sidecar.path.display()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "mcp stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "mcp stdout unavailable".to_string())?;
        let (tx, rx) = mpsc::channel::<Result<String, String>>();
        std::thread::spawn(move || {
            let mut stream = stdout;
            let mut pending: Vec<u8> = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                match stream.read(&mut buf) {
                    Ok(0) => {
                        if !pending.is_empty() {
                            let _ = tx.send(Ok(String::from_utf8_lossy(&pending).into_owned()));
                        }
                        break;
                    }
                    Ok(n) => {
                        pending.extend_from_slice(&buf[..n]);
                        loop {
                            match pending.iter().position(|b| *b == b'\n') {
                                Some(pos) => {
                                    if pos > max_line {
                                        let _ = tx.send(Err(format!(
                                            "mcp message exceeds {max_line} byte limit"
                                        )));
                                        return;
                                    }
                                    let line: Vec<u8> = pending.drain(..=pos).collect();
                                    let text = String::from_utf8_lossy(&line).trim().to_string();
                                    if !text.is_empty() && tx.send(Ok(text)).is_err() {
                                        return;
                                    }
                                }
                                None => {
                                    if pending.len() > max_line {
                                        let _ = tx.send(Err(format!(
                                            "mcp message exceeds {max_line} byte limit"
                                        )));
                                        return;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(format!("mcp stdout read failed: {e}")));
                        break;
                    }
                }
            }
        });
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        if let Some(mut stderr) = child.stderr.take() {
            let tail = Arc::clone(&stderr_tail);
            std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                loop {
                    match stderr.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if let Ok(mut guard) = tail.lock() {
                                guard.push_str(&String::from_utf8_lossy(&buf[..n]));
                                if guard.len() > 8192 {
                                    let cut = guard.len() - 8192;
                                    guard.drain(..cut);
                                }
                            }
                        }
                    }
                }
            });
        }
        Ok(McpSession {
            child,
            stdin,
            lines: rx,
            stderr_tail,
            next_id: 1,
            notifications_seen: 0,
        })
    }

    fn send(&mut self, message: &Value) -> Result<(), String> {
        let line = serde_json::to_string(message)
            .map_err(|e| format!("could not encode mcp message: {e}"))?;
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("could not write to craft-anything-cli mcp stdin: {e}"))
    }

    fn request(&mut self, method: &str, params: Value, deadline: Instant) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))?;
        loop {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .ok_or_else(|| format!("mcp {method} timed out"))?;
            match self.lines.recv_timeout(remaining) {
                Ok(Ok(line)) => {
                    let message: Value = serde_json::from_str(&line).map_err(|e| {
                        format!(
                            "mcp server sent a non-JSON line ({e}): {}",
                            truncate_chars(&redact_secrets(&line), 200).0
                        )
                    })?;
                    if message.get("id").and_then(Value::as_u64) == Some(id) {
                        if let Some(error) = message.get("error") {
                            return Err(format!(
                                "mcp {method} error: {}",
                                truncate_chars(&redact_value(error).to_string(), 1000).0
                            ));
                        }
                        return Ok(message.get("result").cloned().unwrap_or(Value::Null));
                    }
                    if message.get("method").is_some() {
                        self.notifications_seen += 1;
                    }
                    // Responses to other ids are ignored; keep waiting.
                }
                Ok(Err(e)) => return Err(e),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    return Err(format!("mcp {method} timed out"));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    let tail = self
                        .stderr_tail
                        .lock()
                        .map(|g| redact_secrets(&g))
                        .unwrap_or_default();
                    let (tail, _) = truncate_chars(tail.trim(), 1000);
                    return Err(if tail.is_empty() {
                        format!("mcp server exited before answering {method}")
                    } else {
                        format!("mcp server exited before answering {method}; stderr: {tail}")
                    });
                }
            }
        }
    }

    fn shutdown(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn mcp_exchange(
    sidecar: &Sidecar,
    args: &Value,
    call: Option<(String, Value)>,
) -> Result<Value, String> {
    mcp_exchange_with_limits(sidecar, args, call, MAX_MCP_LINE_BYTES)
}

fn mcp_exchange_with_limits(
    sidecar: &Sidecar,
    args: &Value,
    call: Option<(String, Value)>,
    max_line: usize,
) -> Result<Value, String> {
    let mode = parse_mode(args)?;
    let timeout = timeout_arg(args, 30, 120)?;
    let mut argv: Vec<String> = vec![mode.flag().to_string(), "mcp".to_string()];
    if args
        .get("all_tools")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        argv.push("--all-tools".to_string());
    }
    if args
        .get("restricted")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        argv.push("--restricted".to_string());
    }
    let deadline = Instant::now() + timeout;
    let mut session = McpSession::start(sidecar, &argv, max_line)?;
    let outcome = (|| -> Result<Value, String> {
        let initialized = session.request(
            "initialize",
            json!({
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {
                    "name": "Orion-Synthexis (Synthexis KeimKern Studio)",
                    "version": env!("CARGO_PKG_VERSION"),
                },
            }),
            deadline,
        )?;
        session.send(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }))?;
        let (kind, result) = match &call {
            None => ("tools", session.request("tools/list", json!({}), deadline)?),
            Some((name, arguments)) => (
                "result",
                session.request(
                    "tools/call",
                    json!({ "name": name, "arguments": arguments }),
                    deadline,
                )?,
            ),
        };
        let mut value = json!({
            "sidecar": sidecar_value(sidecar),
            "mode": mode.name(),
            "protocol_version": initialized.get("protocolVersion").cloned().unwrap_or(Value::Null),
            "server_info": redact_value(
                initialized.get("serverInfo").unwrap_or(&Value::Null)
            ),
            "notifications_seen": session.notifications_seen,
        });
        value[kind] = redact_value(&result);
        if let Some((name, _)) = &call {
            value["tool"] = json!(name);
        }
        Ok(value)
    })();
    session.shutdown();
    outcome
}

fn validate_mcp_call(args: &Value) -> Result<(String, Value), String> {
    let name = args
        .get("tool")
        .or_else(|| args.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "mcp_call requires a tool name (\"tool\")".to_string())?;
    if name.len() > 128
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return Err(format!("invalid mcp tool name {name:?}"));
    }
    let arguments = match args.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(v @ Value::Object(_)) => v.clone(),
        Some(_) => return Err("mcp_call arguments must be a JSON object".to_string()),
    };
    let encoded = serde_json::to_string(&arguments).unwrap_or_default();
    if encoded.len() > MAX_MCP_ARGUMENTS_BYTES {
        return Err(format!(
            "mcp_call arguments exceed {MAX_MCP_ARGUMENTS_BYTES} bytes"
        ));
    }
    Ok((name.to_string(), arguments))
}

// ---------------------------------------------------------------------------
// Rebuild jobs: validated, allowlisted argv, no shell, bounded logs,
// stdin answers for the upstream's questions/approvals, cancel.
// ---------------------------------------------------------------------------

fn arg_str<'a>(args: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| args.get(key).and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn validate_no_control(field: &str, value: &str) -> Result<(), String> {
    if value
        .chars()
        .any(|c| c == '\0' || (c.is_control() && c != '\n' && c != '\t'))
    {
        return Err(format!("{field} contains control characters"));
    }
    Ok(())
}

fn validate_target(target: &str) -> Result<(), String> {
    if target.chars().count() > MAX_TARGET_CHARS {
        return Err(format!("target exceeds {MAX_TARGET_CHARS} characters"));
    }
    validate_no_control("target", target)?;
    if target == "-" {
        return Ok(());
    }
    if target.starts_with('-') {
        return Err("target must not start with '-' (use \"-\" for no target)".to_string());
    }
    if let Some(rest) = target
        .strip_prefix("https://")
        .or_else(|| target.strip_prefix("http://"))
    {
        let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
        if host.is_empty()
            || host.contains(char::is_whitespace)
            || target.contains(char::is_whitespace)
        {
            return Err(format!("target URL {target:?} has no valid host"));
        }
        return Ok(());
    }
    let path = Path::new(target);
    if !path.is_absolute() {
        return Err(format!(
            "target {target:?} must be an http(s) URL, an absolute path to an app/game/file, \
             or \"-\" for none"
        ));
    }
    if !path.exists() {
        return Err(format!("target path {} does not exist", path.display()));
    }
    Ok(())
}

fn validate_absolute_dir(field: &str, raw: &str, must_exist: bool) -> Result<PathBuf, String> {
    validate_no_control(field, raw)?;
    let path = PathBuf::from(raw);
    if !path.is_absolute() {
        return Err(format!("{field} must be an absolute path"));
    }
    if must_exist && !path.is_dir() {
        return Err(format!(
            "{field} {} is not an existing directory",
            path.display()
        ));
    }
    if let Ok(meta) = std::fs::symlink_metadata(&path) {
        if meta.file_type().is_symlink() {
            return Err(format!("{field} {} is a symlink; refusing", path.display()));
        }
        if meta.is_file() {
            return Err(format!(
                "{field} {} is a file, not a directory",
                path.display()
            ));
        }
    } else if let Some(parent) = path.parent() {
        if !parent.is_dir() {
            return Err(format!(
                "{field} parent {} does not exist",
                parent.display()
            ));
        }
    }
    Ok(path)
}

#[derive(Debug, Clone)]
struct RebuildSpec {
    argv: Vec<String>,
    target: String,
    request: String,
    mode: Mode,
    rounds: u64,
    project_folder: Option<PathBuf>,
    continue_in: Option<PathBuf>,
    engine: Option<&'static crate::craft_engines::EngineInfo>,
    code3d: bool,
}

fn build_rebuild_spec(args: &Value) -> Result<RebuildSpec, String> {
    let mode = parse_mode(args)?;
    let target = arg_str(args, &["target"])
        .ok_or_else(|| {
            "rebuild_start requires a target (URL, absolute path, or \"-\")".to_string()
        })?
        .to_string();
    validate_target(&target)?;
    let request = arg_str(args, &["request"])
        .ok_or_else(|| "rebuild_start requires a non-empty request".to_string())?
        .to_string();
    if request.chars().count() > MAX_REQUEST_CHARS {
        return Err(format!("request exceeds {MAX_REQUEST_CHARS} characters"));
    }
    validate_no_control("request", &request)?;
    let rounds = match args.get("rounds") {
        None | Some(Value::Null) => 2,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| "rounds must be an integer between 1 and 6".to_string())?,
    };
    if !(1..=6).contains(&rounds) {
        return Err("rounds must be between 1 and 6".to_string());
    }
    let project_folder = match arg_str(args, &["project_folder", "projectFolder"]) {
        Some(raw) => Some(validate_absolute_dir("project_folder", raw, false)?),
        None => None,
    };
    let continue_in = match arg_str(args, &["continue_in", "continueIn"]) {
        Some(raw) => {
            let dir = validate_absolute_dir("continue_in", raw, true)?;
            if !dir.join("craft.json").is_file() {
                return Err(format!(
                    "continue_in {} holds no craft.json project to continue",
                    dir.display()
                ));
            }
            Some(dir)
        }
        None => None,
    };
    if project_folder.is_some() && continue_in.is_some() {
        return Err("project_folder and continue_in are mutually exclusive".to_string());
    }
    let existing = arg_str(args, &["existing"]);
    if let Some(existing) = existing {
        if project_folder.is_none() {
            return Err("existing requires project_folder".to_string());
        }
        if existing != "edit" && existing != "start-from" {
            return Err("existing must be \"edit\" or \"start-from\"".to_string());
        }
    }
    let backend = arg_str(args, &["backend"]);
    let build_with = arg_str(args, &["build_with", "buildWith"]);
    for (field, value) in [("backend", backend), ("build_with", build_with)] {
        if let Some(value) = value {
            if value.chars().count() > 128 {
                return Err(format!("{field} exceeds 128 characters"));
            }
            validate_no_control(field, value)?;
            if value.starts_with('-') {
                return Err(format!("{field} must not start with '-'"));
            }
        }
    }

    let mut argv: Vec<String> = vec![
        mode.flag().to_string(),
        "rebuild".to_string(),
        "--rounds".to_string(),
        rounds.to_string(),
    ];
    if let Some(dir) = &project_folder {
        argv.push("--project-folder".to_string());
        argv.push(dir.display().to_string());
        if let Some(existing) = existing {
            argv.push("--existing".to_string());
            argv.push(existing.to_string());
        }
    }
    if let Some(dir) = &continue_in {
        argv.push("--continue-in".to_string());
        argv.push(dir.display().to_string());
    }
    if let Some(backend) = backend {
        argv.push("--backend".to_string());
        argv.push(backend.to_string());
    }
    if let Some(build_with) = build_with {
        argv.push("--build-with".to_string());
        argv.push(build_with.to_string());
    }
    if args
        .get("unattended")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        argv.push("--unattended".to_string());
    }
    // Optional engine target: the selection flows into the Craft
    // request as a structured brief (Craft Anything has no engine
    // flag) and is recorded on the job. The person's original request
    // text is kept verbatim at the head of the briefed request.
    let engine = crate::craft_engines::parse_engine_arg(args)?;
    // Code-in-3D assets: `code3d: true` (or an `asset3d` object with
    // an optional language) appends the KeimKern code-in-3D brief so
    // 3D assets are made by model-written scene code executed in the
    // KeimKern sandbox — never by a fal.ai/hosted image-to-3D default.
    let code3d = args.get("code3d").and_then(Value::as_bool).unwrap_or(false)
        || args.get("asset3d").is_some();
    let code3d_language = match args
        .get("asset3d")
        .and_then(|v| v.get("language"))
        .and_then(Value::as_str)
        .or_else(|| args.get("code3d_language").and_then(Value::as_str))
    {
        Some(raw) => crate::code3d::SceneLanguage::parse(raw)?,
        None => crate::code3d::SceneLanguage::KeimScene,
    };
    let briefed_request = match engine {
        Some(engine) => {
            let spark = if engine.id == crate::craft_engines::SPARK_ID {
                crate::craft_engines::discover_spark()
            } else {
                crate::craft_engines::SparkDiscovery::default()
            };
            format!(
                "{request}{}",
                crate::craft_engines::engine_brief(engine, &spark)
            )
        }
        None => request.clone(),
    };
    let briefed_request = if code3d {
        format!("{briefed_request}{}", crate::code3d::craft_brief(code3d_language))
    } else {
        briefed_request
    };
    // `--` ends option parsing upstream, so target/request can never be
    // reinterpreted as flags. Argv is passed directly, never via a shell.
    argv.push("--".to_string());
    argv.push(target.clone());
    argv.push(briefed_request);
    Ok(RebuildSpec {
        argv,
        target,
        request,
        mode,
        rounds,
        project_folder,
        continue_in,
        engine,
        code3d,
    })
}

struct Job {
    id: String,
    argv_display: Vec<String>,
    target: String,
    request: String,
    mode: Mode,
    rounds: u64,
    project_folder: Option<PathBuf>,
    continue_in: Option<PathBuf>,
    engine: Option<&'static crate::craft_engines::EngineInfo>,
    code3d: bool,
    started_ms: u64,
    finished_ms: Option<u64>,
    status: String, // running | exited | cancelled | failed
    exit_code: Option<i32>,
    child: Option<std::process::Child>,
    stdin: Option<std::process::ChildStdin>,
    logs: Arc<Mutex<VecDeque<String>>>,
    answers_sent: usize,
}

impl Job {
    fn refresh(&mut self) {
        if self.status != "running" {
            return;
        }
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.exit_code = status.code();
                    self.status = "exited".to_string();
                    self.finished_ms = Some(now_ms());
                    self.child = None;
                    self.stdin = None;
                }
                Ok(None) => {}
                Err(_) => {
                    self.status = "failed".to_string();
                    self.finished_ms = Some(now_ms());
                    self.child = None;
                    self.stdin = None;
                }
            }
        }
    }

    fn value(&self, log_limit: Option<usize>) -> Value {
        let (request, request_truncated) = truncate_chars(&redact_secrets(&self.request), 500);
        let mut value = json!({
            "job_id": self.id,
            "status": self.status,
            "exit_code": self.exit_code,
            "mode": self.mode.name(),
            "rounds": self.rounds,
            "target": redact_secrets(&self.target),
            "request": request,
            "request_truncated": request_truncated,
            "project_folder": self.project_folder.as_ref().map(|p| p.display().to_string()),
            "continue_in": self.continue_in.as_ref().map(|p| p.display().to_string()),
            "engine": self.engine.map(|e| e.id),
            "code3d": self.code3d,
            "engine_display_name": self.engine.map(|e| e.display_name),
            "argv": self.argv_display,
            "started_ms": self.started_ms,
            "finished_ms": self.finished_ms,
            "answers_sent": self.answers_sent,
            "accepts_answer": self.status == "running" && self.stdin.is_some(),
        });
        if let Some(limit) = log_limit {
            let lines: Vec<String> = self
                .logs
                .lock()
                .map(|logs| logs.iter().rev().take(limit).rev().cloned().collect())
                .unwrap_or_default();
            value["logs"] = json!(lines);
            value["log_lines_returned"] = json!(lines.len());
        }
        value
    }
}

#[derive(Default)]
struct JobManager {
    jobs: BTreeMap<String, Job>,
    counter: u64,
}

fn job_manager() -> &'static Mutex<JobManager> {
    static MANAGER: OnceLock<Mutex<JobManager>> = OnceLock::new();
    MANAGER.get_or_init(|| Mutex::new(JobManager::default()))
}

fn spawn_log_reader(
    stream: impl Read + Send + 'static,
    label: &'static str,
    logs: Arc<Mutex<VecDeque<String>>>,
) {
    std::thread::spawn(move || {
        let mut stream = stream;
        let mut pending: Vec<u8> = Vec::new();
        let mut buf = [0u8; 8192];
        let push = |logs: &Arc<Mutex<VecDeque<String>>>, raw: &[u8]| {
            let text = String::from_utf8_lossy(raw);
            let (line, truncated) =
                truncate_chars(&redact_secrets(text.trim_end()), MAX_LOG_LINE_CHARS);
            if let Ok(mut guard) = logs.lock() {
                guard.push_back(format!(
                    "{label}: {line}{}",
                    if truncated { " …[truncated]" } else { "" }
                ));
                while guard.len() > MAX_LOG_LINES {
                    guard.pop_front();
                }
            }
        };
        loop {
            match stream.read(&mut buf) {
                Ok(0) => {
                    if !pending.is_empty() {
                        push(&logs, &pending);
                    }
                    break;
                }
                Ok(n) => {
                    pending.extend_from_slice(&buf[..n]);
                    while let Some(pos) = pending.iter().position(|b| *b == b'\n') {
                        let line: Vec<u8> = pending.drain(..=pos).collect();
                        push(&logs, &line);
                    }
                    // A child that never emits a newline must not grow
                    // this buffer without bound.
                    if pending.len() > 64 * 1024 {
                        let chunk: Vec<u8> = pending.drain(..).collect();
                        push(&logs, &chunk);
                    }
                }
                Err(_) => break,
            }
        }
    });
}

fn rebuild_start(sidecar: &Sidecar, args: &Value) -> Result<Value, String> {
    if cfg!(target_os = "android") {
        return Err("Android: no Craft Anything sidecar process is available.".to_string());
    }
    let spec = build_rebuild_spec(args)?;
    let mut manager = job_manager()
        .lock()
        .map_err(|_| "craft job manager lock poisoned".to_string())?;
    for job in manager.jobs.values_mut() {
        job.refresh();
    }
    let running = manager
        .jobs
        .values()
        .filter(|job| job.status == "running")
        .count();
    if running >= MAX_RUNNING_JOBS {
        return Err(format!(
            "already {running} Craft Anything rebuild jobs running (limit {MAX_RUNNING_JOBS}); \
             wait for one to finish or cancel it"
        ));
    }
    while manager.jobs.len() >= MAX_RETAINED_JOBS {
        let oldest_finished = manager
            .jobs
            .values()
            .filter(|job| job.status != "running")
            .min_by_key(|job| job.started_ms)
            .map(|job| job.id.clone());
        match oldest_finished {
            Some(id) => {
                manager.jobs.remove(&id);
            }
            None => break,
        }
    }
    let mut child = std::process::Command::new(&sidecar.path)
        .args(&spec.argv)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not start {} rebuild: {e}", sidecar.path.display()))?;
    let stdin = child.stdin.take();
    let logs = Arc::new(Mutex::new(VecDeque::new()));
    if let Some(stdout) = child.stdout.take() {
        spawn_log_reader(stdout, "stdout", Arc::clone(&logs));
    }
    if let Some(stderr) = child.stderr.take() {
        spawn_log_reader(stderr, "stderr", Arc::clone(&logs));
    }
    manager.counter += 1;
    let id = format!("craft-{}-{}", std::process::id(), manager.counter);
    let argv_display: Vec<String> = spec
        .argv
        .iter()
        .map(|arg| truncate_chars(&redact_secrets(arg), 500).0)
        .collect();
    let job = Job {
        id: id.clone(),
        argv_display,
        target: spec.target,
        request: spec.request,
        mode: spec.mode,
        rounds: spec.rounds,
        project_folder: spec.project_folder,
        continue_in: spec.continue_in,
        engine: spec.engine,
        code3d: spec.code3d,
        started_ms: now_ms(),
        finished_ms: None,
        status: "running".to_string(),
        exit_code: None,
        child: Some(child),
        stdin,
        logs,
        answers_sent: 0,
    };
    let value = job.value(None);
    manager.jobs.insert(id, job);
    Ok(json!({
        "sidecar": sidecar_value(sidecar),
        "job": value,
    }))
}

fn job_id_arg(args: &Value) -> Result<String, String> {
    arg_str(args, &["job_id", "jobId", "id"])
        .map(str::to_string)
        .ok_or_else(|| "job_id is required".to_string())
}

fn with_job<T>(args: &Value, f: impl FnOnce(&mut Job) -> Result<T, String>) -> Result<T, String> {
    let id = job_id_arg(args)?;
    let mut manager = job_manager()
        .lock()
        .map_err(|_| "craft job manager lock poisoned".to_string())?;
    let job = manager
        .jobs
        .get_mut(&id)
        .ok_or_else(|| format!("no Craft Anything job {id:?} (see job_list)"))?;
    job.refresh();
    f(job)
}

fn job_list_value() -> Value {
    let Ok(mut manager) = job_manager().lock() else {
        return json!({ "jobs": [], "error": "craft job manager lock poisoned" });
    };
    for job in manager.jobs.values_mut() {
        job.refresh();
    }
    let mut jobs: Vec<Value> = manager.jobs.values().map(|job| job.value(None)).collect();
    jobs.sort_by_key(|job| job["started_ms"].as_u64().unwrap_or(0));
    json!({ "jobs": jobs })
}

fn running_job_count() -> usize {
    let Ok(mut manager) = job_manager().lock() else {
        return 0;
    };
    for job in manager.jobs.values_mut() {
        job.refresh();
    }
    manager
        .jobs
        .values()
        .filter(|job| job.status == "running")
        .count()
}

// ---------------------------------------------------------------------------
// Project state: bounded, symlink-safe read of a Craft Anything project
// folder (craft.json manifest, inbox/ questions, checks/, app/).
// ---------------------------------------------------------------------------

fn read_bounded_file(path: &Path, cap: u64) -> Result<Vec<u8>, String> {
    let meta =
        std::fs::metadata(path).map_err(|e| format!("could not stat {}: {e}", path.display()))?;
    if meta.len() > cap {
        return Err(format!(
            "{} is {} bytes, over the {cap} byte read limit",
            path.display(),
            meta.len()
        ));
    }
    std::fs::read(path).map_err(|e| format!("could not read {}: {e}", path.display()))
}

/// A direct child of `root` that exists and is not a symlink. Anything
/// symlinked is refused rather than followed out of the project folder.
fn safe_child(root: &Path, name: &str) -> Result<Option<PathBuf>, String> {
    let path = root.join(name);
    match std::fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                Err(format!(
                    "{name} inside the project is a symlink; refusing to follow it"
                ))
            } else {
                Ok(Some(path))
            }
        }
        Err(_) => Ok(None),
    }
}

fn bounded_dir_names(dir: &Path, cap: usize) -> (Vec<(String, bool)>, bool) {
    let mut names = Vec::new();
    let mut truncated = false;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if names.len() >= cap {
                truncated = true;
                break;
            }
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            names.push((redact_secrets(&entry.file_name().to_string_lossy()), is_dir));
        }
    }
    names.sort();
    (names, truncated)
}

fn short_text(value: Option<&Value>, max: usize) -> Value {
    match value.and_then(Value::as_str) {
        Some(text) => json!(truncate_chars(&redact_secrets(text), max).0),
        None => Value::Null,
    }
}

fn project_state_value(args: &Value) -> Result<Value, String> {
    let raw = arg_str(
        args,
        &[
            "path",
            "project_folder",
            "projectFolder",
            "dir",
            "continue_in",
        ],
    )
    .ok_or_else(|| "project_state requires a project folder path".to_string())?;
    let root = validate_absolute_dir("path", raw, true)?;
    let root = root
        .canonicalize()
        .map_err(|e| format!("could not resolve {}: {e}", root.display()))?;

    let mut manifest_value = Value::Null;
    let mut manifest_error: Option<String> = None;
    match safe_child(&root, "craft.json") {
        Ok(Some(manifest_path)) => match read_bounded_file(&manifest_path, MAX_MANIFEST_BYTES) {
            Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
                Ok(manifest) => {
                    let checks = manifest
                        .get("checks")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let recent_checks: Vec<Value> = checks
                        .iter()
                        .rev()
                        .take(10)
                        .rev()
                        .map(|check| {
                            json!({
                                "round": check.get("round").cloned().unwrap_or(Value::Null),
                                "similarity": check.get("similarity").cloned().unwrap_or(Value::Null),
                                "passed": check.get("passed").cloned().unwrap_or(Value::Null),
                                "note": short_text(check.get("note"), 300),
                                "at_ms": check.get("at_ms").cloned().unwrap_or(Value::Null),
                            })
                        })
                        .collect();
                    manifest_value = json!({
                        "version": manifest.get("version").cloned().unwrap_or(Value::Null),
                        "name": short_text(manifest.get("name"), 200),
                        "request": short_text(manifest.get("request"), 1000),
                        "status": redact_value(
                            manifest.get("status").unwrap_or(&Value::Null)
                        ),
                        "note": short_text(manifest.get("note"), 500),
                        "stack": short_text(manifest.get("stack"), 200),
                        "target": redact_value(
                            manifest.get("target").unwrap_or(&Value::Null)
                        ),
                        "created_ms": manifest.get("created_ms").cloned().unwrap_or(Value::Null),
                        "updated_ms": manifest.get("updated_ms").cloned().unwrap_or(Value::Null),
                        "checks_total": checks.len(),
                        "recent_checks": recent_checks,
                        "last_reply": short_text(manifest.get("last_reply"), 1000),
                    });
                }
                Err(e) => manifest_error = Some(format!("craft.json is not valid JSON: {e}")),
            },
            Err(e) => manifest_error = Some(e),
        },
        Ok(None) => {
            manifest_error =
                Some("no craft.json in this folder; not a Craft Anything project (yet)".to_string())
        }
        Err(e) => manifest_error = Some(e),
    }

    // inbox/: questions/approvals waiting for the person, plus lock files.
    let mut inbox_value = json!({ "present": false, "pending": [], "other_files": 0 });
    if let Ok(Some(inbox)) = safe_child(&root, "inbox") {
        if inbox.is_dir() {
            let (names, truncated) = bounded_dir_names(&inbox, 100);
            let mut pending = Vec::new();
            let mut other_files = 0usize;
            for (name, is_dir) in &names {
                if *is_dir || !name.ends_with(".json") || pending.len() >= 20 {
                    other_files += 1;
                    continue;
                }
                let entry_path = inbox.join(name);
                let parsed = safe_child(&inbox, name)
                    .ok()
                    .flatten()
                    .and_then(|p| read_bounded_file(&p, 64 * 1024).ok())
                    .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
                match parsed {
                    Some(item) => pending.push(json!({
                        "file": name,
                        "kind": short_text(item.get("kind"), 100),
                        "question": short_text(
                            item.get("question").or_else(|| item.get("prompt")),
                            1000,
                        ),
                        "status": short_text(item.get("status"), 100),
                    })),
                    None => {
                        let _ = entry_path;
                        other_files += 1;
                    }
                }
            }
            inbox_value = json!({
                "present": true,
                "pending": pending,
                "other_files": other_files,
                "listing_truncated": truncated,
            });
        }
    }

    // checks/: one folder per round.
    let mut checks_value = json!({ "present": false, "rounds": [] });
    if let Ok(Some(checks)) = safe_child(&root, "checks") {
        if checks.is_dir() {
            let (names, truncated) = bounded_dir_names(&checks, 64);
            let rounds: Vec<Value> = names
                .iter()
                .map(|(name, is_dir)| {
                    let file_count = if *is_dir {
                        bounded_dir_names(&checks.join(name), 500).0.len()
                    } else {
                        0
                    };
                    json!({ "name": name, "is_dir": is_dir, "entries": file_count })
                })
                .collect();
            checks_value = json!({
                "present": true,
                "rounds": rounds,
                "listing_truncated": truncated,
            });
        }
    }

    // app/: the generated project; bounded walk, symlinks never followed.
    let mut app_value = json!({ "present": false });
    if let Ok(Some(app)) = safe_child(&root, "app") {
        if app.is_dir() {
            let (top, top_truncated) = bounded_dir_names(&app, 100);
            let mut total_entries = 0usize;
            let mut walk_truncated = false;
            let mut stack: Vec<(PathBuf, usize)> = vec![(app.clone(), 0)];
            while let Some((dir, depth)) = stack.pop() {
                if total_entries >= 5000 {
                    walk_truncated = true;
                    break;
                }
                if let Ok(entries) = std::fs::read_dir(&dir) {
                    for entry in entries.flatten() {
                        total_entries += 1;
                        if total_entries >= 5000 {
                            walk_truncated = true;
                            break;
                        }
                        let Ok(file_type) = entry.file_type() else {
                            continue;
                        };
                        if file_type.is_dir() && depth < 6 {
                            stack.push((entry.path(), depth + 1));
                        }
                    }
                }
            }
            app_value = json!({
                "present": true,
                "top_level": top.iter().map(|(name, is_dir)| json!({
                    "name": name, "is_dir": is_dir,
                })).collect::<Vec<_>>(),
                "top_level_truncated": top_truncated,
                "entries_seen": total_entries,
                "walk_truncated": walk_truncated,
            });
        }
    }

    Ok(json!({
        "project_folder": root.display().to_string(),
        "is_craft_project": manifest_error.is_none(),
        "manifest": manifest_value,
        "manifest_error": manifest_error,
        "inbox": inbox_value,
        "checks": checks_value,
        "app": app_value,
    }))
}

// ---------------------------------------------------------------------------
// configure_backend: explicit action only. Writes/merges the Orion-Synthexis
// OpenAI-compatible backend into Craft Anything's config.toml ONLY when the
// file is absent, carries our marker block, or already contains our backend.
// A foreign config is refused untouched. Any change is preceded by a backup.
// No API key is accepted, stored, or logged.
// ---------------------------------------------------------------------------

fn default_config_path() -> PathBuf {
    if let Ok(dir) = std::env::var("CRAFT_ANYTHING_CONFIG_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir.trim()).join("config.toml");
        }
    }
    if cfg!(windows) {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return PathBuf::from(appdata)
                .join("craft-anything")
                .join("config.toml");
        }
    } else if cfg!(target_os = "macos") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("craft-anything")
                .join("config.toml");
        }
    } else {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg.trim())
                    .join("craft-anything")
                    .join("config.toml");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".config")
                .join("craft-anything")
                .join("config.toml");
        }
    }
    PathBuf::from(".craft-anything").join("config.toml")
}

fn validate_loopback_base_url(raw: &str) -> Result<String, String> {
    let url = raw.trim().trim_end_matches('/');
    validate_no_control("base_url", url)?;
    if url.contains(char::is_whitespace) || url.contains('"') || url.contains('\'') {
        return Err("base_url must not contain whitespace or quotes".to_string());
    }
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(|| "base_url must start with http:// or https://".to_string())?;
    if rest.contains('@') || rest.contains('?') || rest.contains('#') {
        return Err("base_url must not contain credentials, a query, or a fragment".to_string());
    }
    let authority = rest.split('/').next().unwrap_or_default();
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        // [::1] or [::1]:port
        match stripped.split_once(']') {
            Some((host, tail)) => {
                if !tail.is_empty() {
                    let port = tail.strip_prefix(':').unwrap_or("");
                    if port.parse::<u16>().is_err() {
                        return Err("base_url port is invalid".to_string());
                    }
                }
                host.to_string()
            }
            None => return Err("base_url IPv6 host is malformed".to_string()),
        }
    } else {
        match authority.rsplit_once(':') {
            Some((host, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => {
                if port.parse::<u16>().is_err() {
                    return Err("base_url port is invalid".to_string());
                }
                host.to_string()
            }
            _ => authority.to_string(),
        }
    };
    let host_lower = host.to_ascii_lowercase();
    let loopback = host_lower == "localhost"
        || host_lower == "localhost."
        || host_lower == "::1"
        || host_lower.strip_prefix("127.").is_some_and(|tail| {
            tail.split('.').count() == 3 && tail.split('.').all(|part| part.parse::<u8>().is_ok())
        });
    if !loopback {
        return Err(format!(
            "base_url host {host:?} is not loopback; the Orion-Synthexis backend is local-only \
             (use 127.0.0.1, localhost, or [::1])"
        ));
    }
    Ok(url.to_string())
}

fn validate_model(raw: &str) -> Result<String, String> {
    let model = raw.trim();
    if model.is_empty() || model.chars().count() > 128 {
        return Err("model must be 1-128 characters".to_string());
    }
    if !model
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':'))
    {
        return Err("model may only contain letters, digits, and - _ . / :".to_string());
    }
    Ok(model.to_string())
}

fn backend_block(base_url: &str, model: &str) -> String {
    format!(
        "{CONFIG_MARKER_START}\n\
         # Managed by Synthexis KeimKern Studio: the local Orion-Synthexis\n\
         # OpenAI-compatible API as a Craft Anything backend. No API key is\n\
         # stored here. Re-running configure_backend updates this block.\n\
         [[ai.backends]]\n\
         name = \"{BACKEND_NAME}\"\n\
         kind = \"openai_compatible\"\n\
         model = \"{model}\"\n\
         base_url = \"{base_url}\"\n\
         enabled = true\n\
         {CONFIG_MARKER_END}\n"
    )
}

/// If the config already has a `[[ai.backends]]` section named
/// Orion-Synthexis (without our marker), update its model/base_url lines in
/// place and add the marker above it. Returns None when no such section.
fn merge_existing_backend(text: &str, base_url: &str, model: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed == "[[ai.backends]]" {
            // Scan this section for its name.
            let mut j = i + 1;
            let mut is_ours = false;
            while j < lines.len() && !lines[j].trim_start().starts_with('[') {
                let line = lines[j].trim();
                if let Some(rest) = line.strip_prefix("name") {
                    let rest = rest.trim_start();
                    if let Some(value) = rest.strip_prefix('=') {
                        let value = value.trim().trim_matches('"').trim_matches('\'');
                        if value == BACKEND_NAME {
                            is_ours = true;
                        }
                    }
                }
                j += 1;
            }
            if is_ours {
                let section_end = j;
                let mut out: Vec<String> = lines[..i].iter().map(|s| s.to_string()).collect();
                out.push(CONFIG_MARKER_START.to_string());
                let mut saw_model = false;
                let mut saw_base_url = false;
                for line in &lines[i..section_end] {
                    let trimmed = line.trim_start();
                    if trimmed.starts_with("model") && trimmed[5..].trim_start().starts_with('=') {
                        out.push(format!("model = \"{model}\""));
                        saw_model = true;
                    } else if trimmed.starts_with("base_url")
                        && trimmed[8..].trim_start().starts_with('=')
                    {
                        out.push(format!("base_url = \"{base_url}\""));
                        saw_base_url = true;
                    } else {
                        out.push(line.to_string());
                    }
                }
                if !saw_model {
                    out.push(format!("model = \"{model}\""));
                }
                if !saw_base_url {
                    out.push(format!("base_url = \"{base_url}\""));
                }
                out.push(CONFIG_MARKER_END.to_string());
                out.extend(lines[section_end..].iter().map(|s| s.to_string()));
                let mut merged = out.join("\n");
                if !merged.ends_with('\n') {
                    merged.push('\n');
                }
                return Some(merged);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    None
}

fn configure_backend_value(args: &Value) -> Result<Value, String> {
    for key in ["api_key", "apikey", "key", "token", "password", "secret"] {
        if args.get(key).is_some_and(|v| !v.is_null()) {
            return Err(format!(
                "configure_backend never accepts or stores a key ({key} was provided); \
                 the local Orion-Synthexis backend needs none in Craft Anything's config"
            ));
        }
    }
    let base_url = validate_loopback_base_url(
        arg_str(args, &["base_url", "baseUrl"]).unwrap_or(DEFAULT_BASE_URL),
    )?;
    let model = validate_model(arg_str(args, &["model"]).unwrap_or(DEFAULT_MODEL))?;
    let config_path = match arg_str(args, &["config_path", "configPath"]) {
        Some(raw) => {
            let path = PathBuf::from(raw);
            if !path.is_absolute() {
                return Err("config_path must be an absolute path".to_string());
            }
            if path.extension().is_none_or(|ext| ext != "toml") {
                return Err("config_path must name a .toml file".to_string());
            }
            path
        }
        None => default_config_path(),
    };
    if let Ok(meta) = std::fs::symlink_metadata(&config_path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "{} is a symlink; refusing to write through it",
                config_path.display()
            ));
        }
        if meta.is_dir() {
            return Err(format!("{} is a directory", config_path.display()));
        }
    }

    let block = backend_block(&base_url, &model);
    let (new_text, action, backup_path) = match std::fs::read(&config_path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (block.clone(), "created", None),
        Err(e) => return Err(format!("could not read {}: {e}", config_path.display())),
        Ok(bytes) => {
            if bytes.len() as u64 > MAX_CONFIG_BYTES {
                return Err(format!(
                    "{} exceeds the {MAX_CONFIG_BYTES} byte config limit; refusing",
                    config_path.display()
                ));
            }
            let text = String::from_utf8(bytes).map_err(|_| {
                format!(
                    "{} is not UTF-8 text; refusing to edit it",
                    config_path.display()
                )
            })?;
            let merged = if let (Some(start), Some(end)) =
                (text.find(CONFIG_MARKER_START), text.find(CONFIG_MARKER_END))
            {
                if end < start {
                    return Err(
                        "config contains a malformed KeimKern marker block; refusing".to_string(),
                    );
                }
                let end_of_block = end + CONFIG_MARKER_END.len();
                let mut merged = String::with_capacity(text.len() + block.len());
                merged.push_str(&text[..start]);
                merged.push_str(block.trim_end());
                merged.push_str(&text[end_of_block..]);
                if !merged.ends_with('\n') {
                    merged.push('\n');
                }
                Some((merged, "updated_marker_block"))
            } else if text.contains(CONFIG_MARKER_START) || text.contains(CONFIG_MARKER_END) {
                return Err("config contains a partial KeimKern marker block; refusing".to_string());
            } else {
                merge_existing_backend(&text, &base_url, &model)
                    .map(|merged| (merged, "merged_existing_backend"))
            };
            match merged {
                Some((merged, action)) => {
                    // Back up the existing file before any change.
                    let backup = config_path.with_file_name(format!(
                        "{}.keimkern-backup-{}",
                        config_path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "config.toml".to_string()),
                        now_ms()
                    ));
                    std::fs::copy(&config_path, &backup).map_err(|e| {
                        format!(
                            "could not back up {} to {} ({e}); no change made",
                            config_path.display(),
                            backup.display()
                        )
                    })?;
                    (merged, action, Some(backup))
                }
                None => {
                    return Err(format!(
                        "{} already exists and contains neither the KeimKern marker nor an \
                         {BACKEND_NAME} backend; refusing to overwrite a foreign Craft \
                         Anything config. Add the backend in Craft Anything's own settings, \
                         or point config_path at a new file.",
                        config_path.display()
                    ));
                }
            }
        }
    };

    if let Some(parent) = config_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
        }
    }
    // Write via a temp file in the same directory, then rename over.
    let temp_path = config_path.with_file_name(format!(
        ".{}.keimkern-tmp-{}",
        config_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "config.toml".to_string()),
        std::process::id()
    ));
    std::fs::write(&temp_path, new_text.as_bytes())
        .map_err(|e| format!("could not write {}: {e}", temp_path.display()))?;
    if let Err(e) = std::fs::rename(&temp_path, &config_path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(format!("could not replace {}: {e}", config_path.display()));
    }

    Ok(json!({
        "config_path": config_path.display().to_string(),
        "configure_action": action,
        "backup_path": backup_path.map(|p| p.display().to_string()),
        "backend": {
            "name": BACKEND_NAME,
            "kind": "openai_compatible",
            "model": model,
            "base_url": base_url,
            "enabled": true,
        },
        "key_stored": false,
        "note": "Explicit action only; no API key was accepted, stored, or logged. \
                 Make sure the Orion-Synthexis API is running at base_url before a rebuild.",
    }))
}

// ---------------------------------------------------------------------------
// Public contract for the API surface.
// ---------------------------------------------------------------------------

pub const ACTIONS: &[&str] = &[
    "status",
    "doctor",
    "commands",
    "mcp_tools",
    "mcp_call",
    "rebuild_start",
    "job_status",
    "job_list",
    "job_cancel",
    "job_logs",
    "job_answer",
    "project_state",
    "configure_backend",
    "engines",
    "engine_download",
    "engine_scaffold",
];

pub fn status_value() -> Value {
    let found = discover();
    let spark = crate::craft_engines::discover_spark();
    json!({
        "attribution": attribution(),
        "available": found.sidecar.is_some(),
        "sidecar": found.sidecar.as_ref().map(sidecar_value),
        "desktop_only_binary": found.desktop_only.map(|p| p.display().to_string()),
        "env_var": ENV_BIN,
        "env_error": found.env_error,
        "platform_note": found.platform_note,
        "default_mode": "clean_room",
        "code3d": {
            "rebuild_arg": "code3d (true) or asset3d {language}",
            "note": "3D assets via KeimKern code-in-3D (model-written scene code, Rust sandbox, GLB/OBJ/STL); fal.ai optional legacy only, never required/default",
        },
        "deep_mode_requires": "deep_acknowledged=true",
        "rounds_range": [1, 6],
        "running_jobs": running_job_count(),
        "max_running_jobs": MAX_RUNNING_JOBS,
        "actions": ACTIONS,
        "engines": {
            "ids": crate::craft_engines::ENGINE_CATALOG.iter().map(|e| e.id).collect::<Vec<_>>(),
            "rebuild_arg": "engine",
            "spark": {
                "display_name": crate::craft_engines::SPARK_DISPLAY_NAME,
                "version": crate::craft_engines::SPARK_VERSION,
                "installed": spark.path.is_some(),
                "path": spark.path.as_ref().map(|p| p.display().to_string()),
                "source": spark.source,
                "env_var": crate::craft_engines::SPARK_ENV_BIN,
                "env_error": spark.env_error,
                "store_dir": spark.store_dir.display().to_string(),
                "download_action": "engine_download (confirm=true; never auto-installed or auto-run)",
            },
        },
        "backend": {
            "name": BACKEND_NAME,
            "kind": "openai_compatible",
            "default_base_url": DEFAULT_BASE_URL,
            "default_model": DEFAULT_MODEL,
            "default_config_path": default_config_path().display().to_string(),
        },
    })
}

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "craft_anything",
            "description": format!(
                "Drive the external Craft Anything v{UPSTREAM_VERSION} sidecar \
                 (craft-anything-cli, {UPSTREAM_LICENSE}, {UPSTREAM_REPO}): study a target \
                 and rebuild it, list/call its MCP tools, inspect project state, and \
                 configure the local Orion-Synthexis backend. Clean-room mode is the \
                 default; Deep mode requires deep_acknowledged=true. Rebuilds run as \
                 bounded background jobs; answer their questions with job_answer. \
                 Optional engine target (unity, unreal, godot, rust, spark = \
                 STANBEYOND Spark) briefs the rebuild for that engine; engines lists \
                 the catalog/discovery, engine_download fetches Spark v0.1.2 from \
                 GitHub on explicit confirm (never auto-installed/run), and \
                 engine_scaffold writes a minimal Spark project."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ACTIONS },
                    "target": {
                        "type": "string",
                        "description": "rebuild_start: http(s) URL, absolute path, or \"-\" for none",
                    },
                    "request": {
                        "type": "string",
                        "description": "rebuild_start: what to make, in the person's words",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["clean_room", "deep"],
                        "description": "Default clean_room. Deep reads the target's code/files.",
                    },
                    "deep_acknowledged": {
                        "type": "boolean",
                        "description": "Must be true for mode=deep; only set when the person agreed",
                    },
                    "rounds": {
                        "type": "integer", "minimum": 1, "maximum": 6, "default": 2,
                        "description": "rebuild_start: refinement rounds",
                    },
                    "project_folder": { "type": "string" },
                    "continue_in": { "type": "string" },
                    "existing": { "type": "string", "enum": ["edit", "start-from"] },
                    "backend": { "type": "string" },
                    "build_with": { "type": "string" },
                    "unattended": { "type": "boolean" },
                    "tool": { "type": "string", "description": "mcp_call: tool name" },
                    "arguments": { "type": "object", "description": "mcp_call: tool arguments" },
                    "all_tools": { "type": "boolean" },
                    "restricted": { "type": "boolean" },
                    "job_id": { "type": "string" },
                    "answer": {
                        "type": "string",
                        "description": "job_answer: one line answering the job's question/approval",
                    },
                    "log_limit": { "type": "integer", "minimum": 1, "maximum": 500 },
                    "path": { "type": "string", "description": "project_state: project folder" },
                    "config_path": { "type": "string" },
                    "base_url": {
                        "type": "string",
                        "description": "configure_backend: loopback OpenAI-compatible base URL",
                    },
                    "model": { "type": "string" },
                    "timeout_secs": { "type": "integer", "minimum": 1 },
                    "engine": {
                        "type": "string",
                        "enum": ["unity", "unreal", "godot", "rust", "spark"],
                        "description": "rebuild_start/engine_download/engine_scaffold: target engine (spark = STANBEYOND Spark)",
                    },
                    "asset": {
                        "type": "string",
                        "description": "engine_download: explicit Spark release asset name (default: platform asset; deb/APK only when named, never installed)",
                    },
                    "replace": {
                        "type": "boolean",
                        "description": "engine_download: overwrite a different existing store asset",
                    },
                    "probe": {
                        "type": "boolean",
                        "description": "engines: run one bounded Spark --version probe on the discovered binary",
                    },
                    "name": {
                        "type": "string",
                        "description": "engine_scaffold: project name",
                    },
                    "code3d": {
                        "type": "boolean",
                        "description": "rebuild_start: brief Craft to make 3D assets with KeimKern code-in-3D (never fal.ai by default)",
                    },
                    "asset3d": {
                        "type": "object",
                        "description": "rebuild_start: code-in-3D asset options, e.g. {language: keim-scene|threejs|babylon|openscad|cadquery|blender-python|spark-lua|spark-basic|gltf}",
                    },
                },
                "required": ["action"],
            },
        },
        "attribution": attribution(),
    })
}

pub fn handle_action(action: &str, args: &Value) -> Result<Value, String> {
    let args = if args.is_object() {
        args.clone()
    } else if args.is_null() {
        json!({})
    } else {
        return Err("craft_anything arguments must be a JSON object".to_string());
    };
    let result = match action {
        "status" => Ok(status_value()),
        "doctor" => doctor_value(&require_sidecar()?, &args),
        "commands" => commands_value(&require_sidecar()?, &args),
        "mcp_tools" => mcp_exchange(&require_sidecar()?, &args, None),
        "mcp_call" => {
            let call = validate_mcp_call(&args)?;
            mcp_exchange(&require_sidecar()?, &args, Some(call))
        }
        "rebuild_start" => rebuild_start(&require_sidecar()?, &args),
        "job_status" => with_job(&args, |job| Ok(json!({ "job": job.value(None) }))),
        "job_list" => Ok(job_list_value()),
        "job_cancel" => with_job(&args, |job| {
            if job.status == "running" {
                if let Some(child) = job.child.as_mut() {
                    let _ = child.kill();
                    let deadline = Instant::now() + Duration::from_secs(5);
                    loop {
                        match child.try_wait() {
                            Ok(Some(status)) => {
                                job.exit_code = status.code();
                                break;
                            }
                            Ok(None) if Instant::now() < deadline => {
                                std::thread::sleep(Duration::from_millis(10));
                            }
                            _ => break,
                        }
                    }
                }
                job.status = "cancelled".to_string();
                job.finished_ms = Some(now_ms());
                job.child = None;
                job.stdin = None;
            }
            Ok(json!({ "job": job.value(None) }))
        }),
        "job_logs" => {
            let limit = match args.get("log_limit") {
                None | Some(Value::Null) => 200usize,
                Some(v) => {
                    let limit = v
                        .as_u64()
                        .ok_or_else(|| "log_limit must be an integer 1-500".to_string())?;
                    if limit == 0 || limit > MAX_LOG_LINES as u64 {
                        return Err("log_limit must be between 1 and 500".to_string());
                    }
                    limit as usize
                }
            };
            with_job(&args, |job| Ok(json!({ "job": job.value(Some(limit)) })))
        }
        "job_answer" => {
            let answer = args
                .get("answer")
                .and_then(Value::as_str)
                .ok_or_else(|| "job_answer requires an answer string".to_string())?
                .to_string();
            if answer.chars().count() > MAX_ANSWER_CHARS {
                return Err(format!("answer exceeds {MAX_ANSWER_CHARS} characters"));
            }
            validate_no_control("answer", &answer)?;
            // One line only: the upstream reads answers line by line.
            let line = answer.replace(['\r', '\n'], " ");
            let line = line.trim().to_string();
            if line.is_empty() {
                return Err("answer must not be empty".to_string());
            }
            with_job(&args, |job| {
                if job.status != "running" {
                    return Err(format!(
                        "job {} is {}, not running; it cannot take an answer",
                        job.id, job.status
                    ));
                }
                let stdin = job
                    .stdin
                    .as_mut()
                    .ok_or_else(|| "job stdin is closed".to_string())?;
                stdin
                    .write_all(line.as_bytes())
                    .and_then(|_| stdin.write_all(b"\n"))
                    .and_then(|_| stdin.flush())
                    .map_err(|e| format!("could not send answer to job: {e}"))?;
                job.answers_sent += 1;
                Ok(json!({ "job": job.value(None), "answer_sent": true }))
            })
        }
        "project_state" => project_state_value(&args),
        "configure_backend" => configure_backend_value(&args),
        "engines" => crate::craft_engines::engines_value(&args),
        "engine_download" => crate::craft_engines::engine_download_value(&args),
        "engine_scaffold" => crate::craft_engines::engine_scaffold_value(&args),
        other => Err(format!(
            "unknown craft_anything action {other:?}; expected one of {}",
            ACTIONS.join(", ")
        )),
    };
    result.map(|mut value| {
        if value.get("attribution").is_none() {
            value["attribution"] = attribution();
        }
        value["action"] = json!(action);
        value["ok"] = json!(true);
        value
    })
}

// ---------------------------------------------------------------------------
// GUI panel (Settings / core lab, beside the cluster panel).
// ---------------------------------------------------------------------------

#[cfg_attr(target_os = "android", allow(dead_code))]
struct PanelState {
    discovery_line: String,
    message: String,
    target: String,
    request: String,
    deep: bool,
    deep_acknowledged: bool,
    rounds: u32,
    project_folder: String,
    continue_in: String,
    existing: String, // "" | "edit" | "start-from"
    job_id: String,
    job_line: String,
    logs: String,
    answer: String,
    base_url: String,
    model: String,
    busy: bool,
    /// Selected engine id for rebuilds ("" = no engine target).
    engine: String,
    engine_line: String,
    download_confirm: bool,
}

impl Default for PanelState {
    fn default() -> Self {
        PanelState {
            discovery_line: String::new(),
            message: String::new(),
            target: "-".to_string(),
            request: String::new(),
            deep: false,
            deep_acknowledged: false,
            rounds: 2,
            project_folder: String::new(),
            continue_in: String::new(),
            existing: String::new(),
            job_id: String::new(),
            job_line: String::new(),
            logs: String::new(),
            answer: String::new(),
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            busy: false,
            engine: String::new(),
            engine_line: String::new(),
            download_confirm: false,
        }
    }
}

#[cfg_attr(target_os = "android", allow(dead_code))]
fn panel_state() -> &'static Mutex<PanelState> {
    static STATE: OnceLock<Mutex<PanelState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(PanelState::default()))
}

#[cfg_attr(target_os = "android", allow(dead_code))]
fn panel_refresh_discovery(state: &mut PanelState) {
    let status = status_value();
    state.discovery_line = if status["available"].as_bool().unwrap_or(false) {
        format!(
            "Sidecar: {} (via {})",
            status["sidecar"]["path"].as_str().unwrap_or("?"),
            status["sidecar"]["source"].as_str().unwrap_or("?"),
        )
    } else if let Some(error) = status["env_error"].as_str() {
        error.to_string()
    } else if let Some(desktop) = status["desktop_only_binary"].as_str() {
        format!(
            "Only the desktop app was found ({desktop}); install craft-anything-cli or set {ENV_BIN}."
        )
    } else {
        format!("craft-anything-cli not found. Install Craft Anything or set {ENV_BIN}.")
    };
}

pub fn craft_panel(ui: &mut eframe::egui::Ui) {
    use eframe::egui;
    ui.heading("Craft Anything · study & rebuild sidecar");
    ui.small(format!(
        "Upstream {UPSTREAM_NAME} v{UPSTREAM_VERSION} ({UPSTREAM_COMMIT}), {UPSTREAM_LICENSE}, \
         {UPSTREAM_REPO}. Runs as an external craft-anything-cli sidecar; not vendored."
    ));
    if cfg!(target_os = "android") {
        ui.label(
            "Unavailable on Android: there is no Craft Anything sidecar process on this \
             platform. Use the desktop build for study/rebuild jobs.",
        );
        return;
    }
    let Ok(mut state) = panel_state().lock() else {
        ui.label("Craft Anything panel state unavailable.");
        return;
    };
    if state.discovery_line.is_empty() {
        panel_refresh_discovery(&mut state);
    }
    ui.label(state.discovery_line.clone());
    ui.horizontal(|ui| {
        if ui.button("Refresh discovery").clicked() {
            panel_refresh_discovery(&mut state);
        }
        if ui
            .add_enabled(!state.busy, egui::Button::new("Doctor"))
            .clicked()
        {
            state.busy = true;
            state.message = "Running craft-anything-cli doctor…".to_string();
            std::thread::spawn(|| {
                let text = match handle_action("doctor", &json!({})) {
                    Ok(value) => format!(
                        "version: {}\ndoctor exit {:?}{}\n{}",
                        value["version"]["stdout"].as_str().unwrap_or("").trim(),
                        value["doctor"]["exit_code"],
                        if value["doctor"]["timed_out"].as_bool().unwrap_or(false) {
                            " (timed out)"
                        } else {
                            ""
                        },
                        truncate_chars(value["doctor"]["stdout"].as_str().unwrap_or(""), 2000).0,
                    ),
                    Err(e) => format!("Doctor failed: {e}"),
                };
                if let Ok(mut state) = panel_state().lock() {
                    state.message = text;
                    state.busy = false;
                }
            });
        }
        if ui
            .add_enabled(!state.busy, egui::Button::new("Commands"))
            .clicked()
        {
            state.busy = true;
            state.message = "Listing craft-anything-cli commands…".to_string();
            std::thread::spawn(|| {
                let text = match handle_action("commands", &json!({})) {
                    Ok(value) => truncate_chars(value["stdout"].as_str().unwrap_or(""), 3000).0,
                    Err(e) => format!("Commands failed: {e}"),
                };
                if let Ok(mut state) = panel_state().lock() {
                    state.message = text;
                    state.busy = false;
                }
            });
        }
    });

    ui.separator();
    ui.label("Engine target for rebuilds (optional):");
    ui.horizontal(|ui| {
        let selected = if state.engine.is_empty() {
            "No engine target".to_string()
        } else {
            crate::craft_engines::engine_by_id(&state.engine)
                .map(|e| e.display_name.to_string())
                .unwrap_or_else(|| state.engine.clone())
        };
        egui::ComboBox::from_id_salt("craft-engine")
            .selected_text(selected)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.engine, String::new(), "No engine target");
                for engine in crate::craft_engines::ENGINE_CATALOG {
                    ui.selectable_value(
                        &mut state.engine,
                        engine.id.to_string(),
                        engine.display_name,
                    );
                }
            });
        if ui.button("Refresh engines").clicked() {
            state.engine_line = match handle_action("engines", &json!({})) {
                Ok(value) => value["engines"]
                    .as_array()
                    .map(|engines| {
                        engines
                            .iter()
                            .map(|engine| {
                                let discovery = &engine["discovery"];
                                format!(
                                    "{}: {}",
                                    engine["display_name"].as_str().unwrap_or("?"),
                                    if discovery["installed"].as_bool().unwrap_or(false) {
                                        format!(
                                            "{} (via {})",
                                            discovery["path"].as_str().unwrap_or("?"),
                                            discovery["source"].as_str().unwrap_or("?"),
                                        )
                                    } else {
                                        "not found".to_string()
                                    }
                                )
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default(),
                Err(e) => format!("Engine catalog failed: {e}"),
            };
        }
    });
    if !state.engine_line.is_empty() {
        ui.small(state.engine_line.clone());
    }
    ui.horizontal(|ui| {
        ui.checkbox(
            &mut state.download_confirm,
            "Download STANBEYOND Spark v0.1.2 from GitHub into the KeimKern engine store",
        );
        if ui
            .add_enabled(
                state.download_confirm && !state.busy,
                egui::Button::new("Download Spark"),
            )
            .clicked()
        {
            state.busy = true;
            state.message =
                "Downloading STANBEYOND Spark (explicit action; never auto-installed or run)…"
                    .to_string();
            std::thread::spawn(|| {
                let text = match handle_action(
                    "engine_download",
                    &json!({ "confirm": true, "engine": "spark" }),
                ) {
                    Ok(value) => format!(
                        "Spark {} downloaded to {} (sha256 {}, checksum verified: {}).                          It was not installed or run.",
                        value["asset"].as_str().unwrap_or("?"),
                        value["download"]["path"].as_str().unwrap_or("?"),
                        value["download"]["sha256"].as_str().unwrap_or("?"),
                        value["download"]["checksum_verified"],
                    ),
                    Err(e) => format!("Spark download failed: {e}"),
                };
                if let Ok(mut state) = panel_state().lock() {
                    state.message = text;
                    state.busy = false;
                    state.download_confirm = false;
                }
            });
        }
    });

    ui.separator();
    ui.label("Rebuild: study a target and build it in a project folder.");
    ui.horizontal(|ui| {
        ui.label("Target (URL, absolute path, or -):");
        ui.text_edit_singleline(&mut state.target);
    });
    ui.label("Request:");
    ui.text_edit_multiline(&mut state.request);
    ui.horizontal(|ui| {
        ui.radio_value(&mut state.deep, false, "Clean-room (default)");
        ui.radio_value(&mut state.deep, true, "Deep");
        ui.add(egui::Slider::new(&mut state.rounds, 1..=6).text("rounds"));
    });
    if state.deep {
        ui.colored_label(
            egui::Color32::from_rgb(244, 190, 90),
            "Deep mode lets Craft Anything read the target's code, files and page source.",
        );
        ui.checkbox(
            &mut state.deep_acknowledged,
            "I understand and acknowledge Deep mode for this run",
        );
    }
    ui.horizontal(|ui| {
        ui.label("Project folder (optional):");
        ui.text_edit_singleline(&mut state.project_folder);
    });
    ui.horizontal(|ui| {
        ui.label("Existing files:");
        ui.radio_value(&mut state.existing, String::new(), "none/new");
        ui.radio_value(&mut state.existing, "edit".to_string(), "edit in place");
        ui.radio_value(
            &mut state.existing,
            "start-from".to_string(),
            "start from material",
        );
    });
    ui.horizontal(|ui| {
        ui.label("Continue in existing project (optional):");
        ui.text_edit_singleline(&mut state.continue_in);
    });
    let start_enabled = !state.deep || state.deep_acknowledged;
    if ui
        .add_enabled(start_enabled, egui::Button::new("Start rebuild"))
        .clicked()
    {
        let mut args = json!({
            "target": state.target,
            "request": state.request,
            "mode": if state.deep { "deep" } else { "clean_room" },
            "deep_acknowledged": state.deep_acknowledged,
            "rounds": state.rounds,
        });
        if !state.project_folder.trim().is_empty() {
            args["project_folder"] = json!(state.project_folder.trim());
            if !state.existing.is_empty() {
                args["existing"] = json!(state.existing);
            }
        }
        if !state.continue_in.trim().is_empty() {
            args["continue_in"] = json!(state.continue_in.trim());
        }
        if !state.engine.is_empty() {
            args["engine"] = json!(state.engine);
        }
        match handle_action("rebuild_start", &args) {
            Ok(value) => {
                state.job_id = value["job"]["job_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                state.job_line = format!(
                    "Job {} {} ({} mode, {} rounds)",
                    state.job_id,
                    value["job"]["status"].as_str().unwrap_or("?"),
                    value["job"]["mode"].as_str().unwrap_or("?"),
                    value["job"]["rounds"],
                );
                state.message =
                    "Rebuild started. Refresh logs for progress and questions.".to_string();
            }
            Err(e) => state.message = format!("Could not start rebuild: {e}"),
        }
    }
    if !state.job_id.is_empty() {
        ui.label(state.job_line.clone());
        ui.horizontal(|ui| {
            if ui.button("Refresh status + logs").clicked() {
                match handle_action(
                    "job_logs",
                    &json!({ "job_id": state.job_id, "log_limit": 200 }),
                ) {
                    Ok(value) => {
                        state.job_line = format!(
                            "Job {} {} (exit {:?}, answers sent {})",
                            state.job_id,
                            value["job"]["status"].as_str().unwrap_or("?"),
                            value["job"]["exit_code"],
                            value["job"]["answers_sent"],
                        );
                        state.logs = value["job"]["logs"]
                            .as_array()
                            .map(|lines| {
                                lines
                                    .iter()
                                    .filter_map(Value::as_str)
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            })
                            .unwrap_or_default();
                    }
                    Err(e) => state.message = format!("Job lookup failed: {e}"),
                }
            }
            if ui.button("Cancel job").clicked() {
                match handle_action("job_cancel", &json!({ "job_id": state.job_id })) {
                    Ok(value) => {
                        state.job_line = format!(
                            "Job {} {}",
                            state.job_id,
                            value["job"]["status"].as_str().unwrap_or("?"),
                        );
                    }
                    Err(e) => state.message = format!("Cancel failed: {e}"),
                }
            }
        });
        if !state.logs.is_empty() {
            egui::ScrollArea::vertical()
                .max_height(220.0)
                .show(ui, |ui| {
                    ui.monospace(state.logs.clone());
                });
        }
        ui.horizontal(|ui| {
            ui.label("Answer question / approval:");
            ui.text_edit_singleline(&mut state.answer);
            if ui.button("Send answer").clicked() {
                let answer = state.answer.clone();
                match handle_action(
                    "job_answer",
                    &json!({ "job_id": state.job_id, "answer": answer }),
                ) {
                    Ok(_) => {
                        state.answer.clear();
                        state.message = "Answer sent to the running rebuild.".to_string();
                    }
                    Err(e) => state.message = format!("Answer failed: {e}"),
                }
            }
        });
    }

    ui.separator();
    ui.label(format!(
        "Configure the {BACKEND_NAME} backend in Craft Anything's config.toml \
         (explicit action; foreign configs are refused, changes are backed up, \
         no key is stored):"
    ));
    ui.horizontal(|ui| {
        ui.label("Base URL (loopback):");
        ui.text_edit_singleline(&mut state.base_url);
        ui.label("Model:");
        ui.text_edit_singleline(&mut state.model);
    });
    if ui
        .button("Configure Orion-Synthexis backend in Craft Anything")
        .clicked()
    {
        let args = json!({ "base_url": state.base_url, "model": state.model });
        state.message = match handle_action("configure_backend", &args) {
            Ok(value) => format!(
                "Backend {} in {} (backup: {})",
                value["configure_action"].as_str().unwrap_or("configured"),
                value["config_path"].as_str().unwrap_or("?"),
                value["backup_path"].as_str().unwrap_or("none needed"),
            ),
            Err(e) => format!("Configure refused/failed: {e}"),
        };
    }
    if !state.message.is_empty() {
        ui.separator();
        egui::ScrollArea::vertical()
            .max_height(200.0)
            .show(ui, |ui| {
                ui.monospace(state.message.clone());
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::unique_temp_path;

    /// Serializes tests that mutate the process environment or use the
    /// shared job manager through `handle_action`.
    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = unique_temp_path(name);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[cfg(unix)]
    fn fake_sidecar() -> Sidecar {
        use std::os::unix::fs::PermissionsExt;
        let path = unique_temp_path("craft-anything-cli-fake");
        let script = r#"#!/bin/sh
MODE=""
case "$1" in
  --clean-room|--deep) MODE="$1"; shift ;;
esac
case "$1" in
  --version)
    echo "craft-anything-cli 0.8.0-fake"
    ;;
  doctor)
    echo '{"checks":[{"name":"install","status":"pass"}],"api_key":"sk-fakesecret123456789"}'
    echo "token=supersecretvalue" >&2
    ;;
  commands)
    echo '[{"name":"core_session_show"},{"name":"rebuild"}]'
    ;;
  mcp)
    while IFS= read -r line; do
      case "$line" in
        *'"method":"initialize"'*)
          echo '{"jsonrpc":"2.0","method":"notifications/progress","params":{}}'
          echo '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","serverInfo":{"name":"craft-anything-fake","version":"0.8.0"}}}'
          ;;
        *'"method":"notifications/initialized"'*)
          ;;
        *'"method":"tools/list"'*)
          echo '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"core_session_show"}]}}'
          ;;
        *'"method":"tools/call"'*)
          case "$line" in
            *huge*)
              printf '{"jsonrpc":"2.0","id":2,"result":{"blob":"'
              head -c 5000 /dev/zero | tr '\0' 'x'
              echo '"}}'
              ;;
            *)
              echo '{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"called ok api_key=sk-fakesecret123456789"}]}}'
              ;;
          esac
          ;;
      esac
    done
    ;;
  rebuild)
    echo "MODE=$MODE"
    for a in "$@"; do echo "ARG=$a"; done
    echo "api_key=sk-fakesecret123456789"
    echo "Question: pick a color?"
    IFS= read -r answer
    echo "ANSWER=$answer"
    case "$*" in
      *SLEEP*) sleep 30 ;;
    esac
    echo "rebuild done"
    ;;
  *)
    echo "unknown command: $*" >&2
    exit 2
    ;;
esac
"#;
        std::fs::write(&path, script).unwrap();
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&path, permissions).unwrap();
        Sidecar {
            path,
            source: "env",
        }
    }

    #[cfg(unix)]
    fn wait_for_job(job_id: &str, want_status: &str) -> Value {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let value =
                handle_action("job_logs", &json!({ "job_id": job_id, "log_limit": 200 })).unwrap();
            if value["job"]["status"] == want_status {
                return value;
            }
            assert!(
                Instant::now() < deadline,
                "job {job_id} never reached {want_status}: {value}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[cfg(unix)]
    fn wait_for_log(job_id: &str, needle: &str) -> Value {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let value =
                handle_action("job_logs", &json!({ "job_id": job_id, "log_limit": 200 })).unwrap();
            let logs = value["job"]["logs"].to_string();
            if logs.contains(needle) {
                return value;
            }
            assert!(
                Instant::now() < deadline,
                "job {job_id} logs never contained {needle:?}: {logs}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[test]
    fn contract_shape_and_attribution() {
        let definition = tool_definition();
        assert_eq!(definition["function"]["name"], "craft_anything");
        let actions = definition["function"]["parameters"]["properties"]["action"]["enum"]
            .as_array()
            .unwrap();
        assert_eq!(actions.len(), ACTIONS.len());
        assert_eq!(
            definition["attribution"]["upstream_license"],
            "MIT OR Apache-2.0"
        );
        let status = status_value();
        assert_eq!(status["default_mode"], "clean_room");
        assert_eq!(status["attribution"]["upstream_version"], "0.8.0");
        assert!(handle_action("nope", &json!({})).is_err());
    }

    #[test]
    fn redaction_covers_assignments_bearer_and_keys() {
        let text = "api_key=sk-fakesecret123456789 \"token\": \"abc123\" \
                    Authorization: Bearer xyz987 max_tokens: 42 tokens=7";
        let redacted = redact_secrets(text);
        assert!(!redacted.contains("sk-fakesecret"), "{redacted}");
        assert!(!redacted.contains("abc123"), "{redacted}");
        assert!(!redacted.contains("xyz987"), "{redacted}");
        assert!(redacted.contains("max_tokens: 42"), "{redacted}");
        let value = redact_value(&json!({
            "api_key": "sk-fakesecret123456789",
            "nested": { "note": "password=hunter2value" },
            "max_tokens": 42,
        }));
        let encoded = value.to_string();
        assert!(!encoded.contains("sk-fakesecret"), "{encoded}");
        assert!(!encoded.contains("hunter2value"), "{encoded}");
        assert_eq!(value["max_tokens"], 42);
    }

    #[test]
    fn rebuild_validation_and_argv() {
        // Clean-room default argv, `--` before positionals.
        let spec = build_rebuild_spec(&json!({
            "target": "https://example.com/app",
            "request": "rebuild it",
        }))
        .unwrap();
        assert_eq!(spec.mode, Mode::CleanRoom);
        assert_eq!(
            spec.argv,
            vec![
                "--clean-room",
                "rebuild",
                "--rounds",
                "2",
                "--",
                "https://example.com/app",
                "rebuild it",
            ]
        );
        // Deep requires explicit acknowledgement.
        let err = build_rebuild_spec(&json!({
            "target": "-", "request": "x", "mode": "deep",
        }))
        .unwrap_err();
        assert!(err.contains("deep_acknowledged"), "{err}");
        let deep = build_rebuild_spec(&json!({
            "target": "-", "request": "x", "mode": "deep",
            "deep_acknowledged": true, "rounds": 6,
        }))
        .unwrap();
        assert_eq!(deep.argv[0], "--deep");
        assert_eq!(deep.rounds, 6);
        // Limits and validation.
        for bad in [
            json!({ "target": "-", "request": "x", "rounds": 0 }),
            json!({ "target": "-", "request": "x", "rounds": 7 }),
            json!({ "target": "relative/path", "request": "x" }),
            json!({ "target": "--deep", "request": "x" }),
            json!({ "target": "-", "request": "   " }),
            json!({ "target": "-", "request": "x", "existing": "edit" }),
            json!({
                "target": "-", "request": "x",
                "project_folder": "/tmp/craft-a", "continue_in": "/tmp/craft-b",
            }),
            json!({ "target": "-", "request": "x", "mode": "sideways" }),
        ] {
            assert!(build_rebuild_spec(&bad).is_err(), "accepted {bad}");
        }
        // project-folder + existing edit argv.
        let dir = temp_dir("craft-project-folder");
        let project = dir.join("new-project");
        let spec = build_rebuild_spec(&json!({
            "target": "-",
            "request": "edit this",
            "project_folder": project.display().to_string(),
            "existing": "edit",
        }))
        .unwrap();
        assert!(spec.argv.windows(2).any(|w| w == ["--existing", "edit"]));
        assert!(spec.argv.windows(2).any(|w| w[0] == "--project-folder"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rebuild_code3d_brief_flows_into_request() {
        let spec = build_rebuild_spec(&json!({
            "target": "-",
            "request": "make a game with a chair asset",
            "code3d": true,
        }))
        .unwrap();
        assert!(spec.code3d);
        let sent = spec.argv.last().unwrap();
        assert!(sent.starts_with("make a game with a chair asset"), "{sent}");
        assert!(sent.contains("code-in-3D"), "{sent}");
        assert!(sent.contains("fal.ai"), "{sent}");
        assert!(sent.contains("Do NOT require or default to"), "{sent}");
        // asset3d language form; unknown language rejected; default off.
        let spec = build_rebuild_spec(&json!({
            "target": "-", "request": "x", "asset3d": {"language": "threejs"},
        }))
        .unwrap();
        assert!(spec.code3d);
        assert!(spec.argv.last().unwrap().contains("threejs"));
        assert!(build_rebuild_spec(&json!({
            "target": "-", "request": "x", "asset3d": {"language": "nope"},
        }))
        .is_err());
        let spec = build_rebuild_spec(&json!({ "target": "-", "request": "plain" })).unwrap();
        assert!(!spec.code3d);
        assert_eq!(spec.argv.last().unwrap(), "plain");
    }

    #[test]
    fn rebuild_engine_selection_flows_into_request() {
        // Spark: brief appended to the Craft request, engine recorded.
        let spec = build_rebuild_spec(&json!({
            "target": "-",
            "request": "make a coin-collecting platformer",
            "engine": "spark",
        }))
        .unwrap();
        assert_eq!(spec.engine.map(|e| e.id), Some("spark"));
        assert_eq!(spec.request, "make a coin-collecting platformer");
        let sent = spec.argv.last().unwrap();
        assert!(
            sent.starts_with("make a coin-collecting platformer"),
            "{sent}"
        );
        for needle in [
            "STANBEYOND Spark",
            "stanbeyond-1",
            "scripts/main.lua",
            "scripts/main.basic",
            "--mcp-stdio",
            "get_lua_reference",
            "run_play_test",
            "no node graph",
        ] {
            assert!(sent.contains(needle), "request missing {needle:?}: {sent}");
        }
        // Display-name alias works; other engines brief too.
        let spec = build_rebuild_spec(&json!({
            "target": "-", "request": "x", "engine": "STANBEYOND Spark",
        }))
        .unwrap();
        assert_eq!(spec.engine.map(|e| e.id), Some("spark"));
        let spec = build_rebuild_spec(&json!({
            "target": "-", "request": "x", "engine": "godot",
        }))
        .unwrap();
        assert!(spec.argv.last().unwrap().contains("project.godot"));
        // No engine: request untouched. Unknown engine: rejected.
        let spec = build_rebuild_spec(&json!({ "target": "-", "request": "plain" })).unwrap();
        assert_eq!(spec.argv.last().unwrap(), "plain");
        assert!(spec.engine.is_none());
        assert!(build_rebuild_spec(&json!({
            "target": "-", "request": "x", "engine": "cryengine",
        }))
        .is_err());
        // Catalog/download/scaffold actions are part of the contract.
        for action in ["engines", "engine_download", "engine_scaffold"] {
            assert!(ACTIONS.contains(&action), "{action}");
        }
        let engines = handle_action("engines", &json!({})).unwrap();
        assert_eq!(engines["engines"].as_array().unwrap().len(), 5);
        // Download/scaffold refuse without confirm at the core layer too.
        let err = handle_action("engine_download", &json!({ "engine": "spark" })).unwrap_err();
        assert!(err.contains("confirm=true"), "{err}");
        let err = handle_action("engine_scaffold", &json!({ "path": "/tmp/x" })).unwrap_err();
        assert!(err.contains("confirm=true"), "{err}");
        // Status carries the engine summary.
        let status = status_value();
        assert_eq!(
            status["engines"]["spark"]["display_name"],
            "STANBEYOND Spark"
        );
        assert!(status["engines"]["ids"]
            .as_array()
            .unwrap()
            .iter()
            .any(|id| id == "spark"));
    }

    #[test]
    fn mcp_call_and_timeout_limits() {
        assert!(validate_mcp_call(&json!({ "tool": "bad name!" })).is_err());
        assert!(validate_mcp_call(&json!({ "tool": "ok_tool", "arguments": [1] })).is_err());
        let huge = json!({ "tool": "ok_tool", "arguments": { "blob": "x".repeat(70_000) } });
        assert!(validate_mcp_call(&huge).is_err());
        assert!(timeout_arg(&json!({ "timeout_secs": 0 }), 20, 60).is_err());
        assert!(timeout_arg(&json!({ "timeout_secs": 61 }), 20, 60).is_err());
        assert!(handle_action("job_logs", &json!({ "job_id": "x", "log_limit": 501 })).is_err());
        let long_answer = "x".repeat(MAX_ANSWER_CHARS + 1);
        assert!(handle_action(
            "job_answer",
            &json!({ "job_id": "x", "answer": long_answer })
        )
        .is_err());
    }

    #[cfg(unix)]
    #[test]
    fn discovery_env_doctor_and_commands_with_fake_sidecar() {
        let _guard = env_lock();
        let fake = fake_sidecar();
        let previous = std::env::var_os(ENV_BIN);
        std::env::set_var(ENV_BIN, &fake.path);
        let status = handle_action("status", &json!({})).unwrap();
        assert_eq!(status["available"], true);
        assert_eq!(status["sidecar"]["source"], "env");
        let doctor = handle_action("doctor", &json!({})).unwrap();
        assert!(doctor["version"]["stdout"]
            .as_str()
            .unwrap()
            .contains("0.8.0-fake"));
        assert_eq!(doctor["doctor"]["json"]["checks"][0]["status"], "pass");
        let encoded = doctor.to_string();
        assert!(!encoded.contains("sk-fakesecret"), "{encoded}");
        assert!(!encoded.contains("supersecretvalue"), "{encoded}");
        let commands = handle_action("commands", &json!({})).unwrap();
        assert_eq!(commands["json"][0]["name"], "core_session_show");
        match previous {
            Some(value) => std::env::set_var(ENV_BIN, value),
            None => std::env::remove_var(ENV_BIN),
        }
        let _ = std::fs::remove_file(&fake.path);
    }

    #[cfg(unix)]
    #[test]
    fn mcp_tools_and_call_with_fake_sidecar() {
        let fake = fake_sidecar();
        let tools = mcp_exchange(&fake, &json!({}), None).unwrap();
        assert_eq!(tools["mode"], "clean_room");
        assert_eq!(tools["protocol_version"], "2025-03-26");
        assert_eq!(tools["server_info"]["name"], "craft-anything-fake");
        assert_eq!(tools["tools"]["tools"][0]["name"], "core_session_show");
        assert!(tools["notifications_seen"].as_u64().unwrap() >= 1);
        let call = mcp_exchange(
            &fake,
            &json!({}),
            Some(("core_session_show".to_string(), json!({}))),
        )
        .unwrap();
        let encoded = call.to_string();
        assert!(encoded.contains("called ok"), "{encoded}");
        assert!(!encoded.contains("sk-fakesecret"), "{encoded}");
        // Deep without acknowledgement is refused before spawning.
        assert!(mcp_exchange(&fake, &json!({ "mode": "deep" }), None).is_err());
        // Oversized MCP line is refused.
        let err = mcp_exchange_with_limits(
            &fake,
            &json!({}),
            Some(("huge_tool".to_string(), json!({}))),
            1024,
        )
        .unwrap_err();
        assert!(err.contains("limit"), "{err}");
        let _ = std::fs::remove_file(&fake.path);
    }

    #[cfg(unix)]
    #[test]
    fn rebuild_job_answer_logs_and_exit() {
        let _guard = env_lock();
        let fake = fake_sidecar();
        let previous = std::env::var_os(ENV_BIN);
        std::env::set_var(ENV_BIN, &fake.path);
        let started = handle_action(
            "rebuild_start",
            &json!({ "target": "-", "request": "make a thing", "rounds": 1 }),
        )
        .unwrap();
        let job_id = started["job"]["job_id"].as_str().unwrap().to_string();
        assert_eq!(started["job"]["mode"], "clean_room");
        let logs = wait_for_log(&job_id, "Question: pick a color?");
        let encoded = logs.to_string();
        assert!(encoded.contains("MODE=--clean-room"), "{encoded}");
        assert!(encoded.contains("ARG=--rounds"), "{encoded}");
        assert!(!encoded.contains("sk-fakesecret"), "{encoded}");
        handle_action("job_answer", &json!({ "job_id": job_id, "answer": "blue" })).unwrap();
        let done = wait_for_job(&job_id, "exited");
        assert_eq!(done["job"]["exit_code"], 0);
        assert!(done["job"]["logs"].to_string().contains("ANSWER=blue"));
        assert_eq!(done["job"]["answers_sent"], 1);
        let list = handle_action("job_list", &json!({})).unwrap();
        assert!(list["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|job| job["job_id"] == job_id));
        // Answering a finished job is refused.
        assert!(
            handle_action("job_answer", &json!({ "job_id": job_id, "answer": "late" })).is_err()
        );
        match previous {
            Some(value) => std::env::set_var(ENV_BIN, value),
            None => std::env::remove_var(ENV_BIN),
        }
        let _ = std::fs::remove_file(&fake.path);
    }

    #[cfg(unix)]
    #[test]
    fn rebuild_job_cancel() {
        let _guard = env_lock();
        let fake = fake_sidecar();
        let previous = std::env::var_os(ENV_BIN);
        std::env::set_var(ENV_BIN, &fake.path);
        let started = handle_action(
            "rebuild_start",
            &json!({
                "target": "-", "request": "SLEEP please",
                "mode": "deep", "deep_acknowledged": true,
            }),
        )
        .unwrap();
        let job_id = started["job"]["job_id"].as_str().unwrap().to_string();
        let logs = wait_for_log(&job_id, "Question: pick a color?");
        assert!(logs["job"]["logs"].to_string().contains("MODE=--deep"));
        handle_action("job_answer", &json!({ "job_id": job_id, "answer": "red" })).unwrap();
        let cancelled = handle_action("job_cancel", &json!({ "job_id": job_id })).unwrap();
        assert_eq!(cancelled["job"]["status"], "cancelled");
        match previous {
            Some(value) => std::env::set_var(ENV_BIN, value),
            None => std::env::remove_var(ENV_BIN),
        }
        let _ = std::fs::remove_file(&fake.path);
    }

    #[test]
    fn project_state_parses_manifest_inbox_checks_app() {
        let dir = temp_dir("craft-project-state");
        std::fs::write(
            dir.join("craft.json"),
            json!({
                "version": 3,
                "name": "demo",
                "request": "rebuild the demo",
                "status": "building",
                "stack": "Rust",
                "target": { "kind": "none" },
                "created_ms": 1,
                "updated_ms": 2,
                "checks": [{ "round": 1, "similarity": 71.0, "passed": true, "note": "close" }],
                "last_reply": "working on it",
            })
            .to_string(),
        )
        .unwrap();
        std::fs::create_dir_all(dir.join("inbox")).unwrap();
        std::fs::write(
            dir.join("inbox").join("q1.json"),
            json!({ "kind": "question", "question": "red or blue?", "status": "pending" })
                .to_string(),
        )
        .unwrap();
        std::fs::create_dir_all(dir.join("checks").join("round-1")).unwrap();
        std::fs::write(dir.join("checks").join("round-1").join("note.txt"), "ok").unwrap();
        std::fs::create_dir_all(dir.join("app")).unwrap();
        std::fs::write(dir.join("app").join("index.html"), "<html></html>").unwrap();

        let state = handle_action(
            "project_state",
            &json!({ "path": dir.display().to_string() }),
        )
        .unwrap();
        assert_eq!(state["is_craft_project"], true);
        assert_eq!(state["manifest"]["name"], "demo");
        assert_eq!(state["manifest"]["checks_total"], 1);
        assert_eq!(state["manifest"]["recent_checks"][0]["passed"], true);
        assert_eq!(state["inbox"]["pending"][0]["question"], "red or blue?");
        assert_eq!(state["checks"]["rounds"][0]["name"], "round-1");
        assert_eq!(state["app"]["present"], true);
        assert!(state["app"]["entries_seen"].as_u64().unwrap() >= 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn project_state_refuses_symlinked_manifest() {
        let outside = temp_dir("craft-outside");
        let secret_manifest = outside.join("craft.json");
        std::fs::write(&secret_manifest, "{\"name\":\"outside\"}").unwrap();
        let dir = temp_dir("craft-symlink-project");
        std::os::unix::fs::symlink(&secret_manifest, dir.join("craft.json")).unwrap();
        let state = handle_action(
            "project_state",
            &json!({ "path": dir.display().to_string() }),
        )
        .unwrap();
        assert_eq!(state["is_craft_project"], false);
        assert!(state["manifest_error"]
            .as_str()
            .unwrap()
            .contains("symlink"));
        assert!(!state.to_string().contains("outside\""));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn configure_backend_create_update_refuse_and_backup() {
        let dir = temp_dir("craft-configure");
        let config = dir.join("config.toml");
        // Absent file: created with marker + backend, no key.
        let created = handle_action(
            "configure_backend",
            &json!({ "config_path": config.display().to_string() }),
        )
        .unwrap();
        assert_eq!(created["configure_action"], "created");
        assert_eq!(created["key_stored"], false);
        let text = std::fs::read_to_string(&config).unwrap();
        assert!(text.contains(CONFIG_MARKER_START), "{text}");
        assert!(text.contains("name = \"Orion-Synthexis\""), "{text}");
        assert!(text.contains("kind = \"openai_compatible\""), "{text}");
        assert!(text.contains(DEFAULT_BASE_URL), "{text}");
        assert!(!text.contains("api_key"), "{text}");
        // Marker file: updated in place, backup taken first.
        let updated = handle_action(
            "configure_backend",
            &json!({
                "config_path": config.display().to_string(),
                "model": "orion-synthexis-v2",
                "base_url": "http://localhost:9999/v1",
            }),
        )
        .unwrap();
        assert_eq!(updated["configure_action"], "updated_marker_block");
        let backup = updated["backup_path"].as_str().unwrap();
        let backup_text = std::fs::read_to_string(backup).unwrap();
        assert!(backup_text.contains(DEFAULT_MODEL), "{backup_text}");
        let text = std::fs::read_to_string(&config).unwrap();
        assert!(text.contains("orion-synthexis-v2"), "{text}");
        assert!(text.contains("http://localhost:9999/v1"), "{text}");

        // Foreign config: refused, byte-identical afterwards.
        let foreign = dir.join("foreign.toml");
        let foreign_text = "[ai]\nfallback_chain = [\"Claude\"]\n\n[[ai.backends]]\n\
                            name = \"Claude\"\nkind = \"anthropic\"\nmodel = \"claude\"\n";
        std::fs::write(&foreign, foreign_text).unwrap();
        let err = handle_action(
            "configure_backend",
            &json!({ "config_path": foreign.display().to_string() }),
        )
        .unwrap_err();
        assert!(err.contains("refusing to overwrite"), "{err}");
        assert_eq!(std::fs::read_to_string(&foreign).unwrap(), foreign_text);

        // Our backend without marker: merged, other content preserved.
        let ours = dir.join("ours.toml");
        std::fs::write(
            &ours,
            "[ai]\nfallback_chain = [\"Orion-Synthexis\"]\n\n[[ai.backends]]\n\
             name = \"Orion-Synthexis\"\nkind = \"openai_compatible\"\n\
             model = \"old-model\"\nbase_url = \"http://127.0.0.1:1111/v1\"\n",
        )
        .unwrap();
        let merged = handle_action(
            "configure_backend",
            &json!({ "config_path": ours.display().to_string() }),
        )
        .unwrap();
        assert_eq!(merged["configure_action"], "merged_existing_backend");
        assert!(merged["backup_path"].as_str().is_some());
        let text = std::fs::read_to_string(&ours).unwrap();
        assert!(text.contains("fallback_chain"), "{text}");
        assert!(text.contains(DEFAULT_MODEL), "{text}");
        assert!(!text.contains("old-model"), "{text}");

        // Non-loopback base URL and any key are refused (key never echoed).
        assert!(handle_action(
            "configure_backend",
            &json!({
                "config_path": config.display().to_string(),
                "base_url": "https://example.com/v1",
            }),
        )
        .is_err());
        let err = handle_action(
            "configure_backend",
            &json!({
                "config_path": config.display().to_string(),
                "api_key": "sk-should-not-echo-123456",
            }),
        )
        .unwrap_err();
        assert!(!err.contains("sk-should-not-echo"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
