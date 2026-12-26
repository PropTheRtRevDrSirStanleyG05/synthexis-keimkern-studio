//! Tool sandbox + MCP + verified-vs-pending ledger.
//!
//! Every tool action is born PENDING in the ledger and becomes
//! VERIFIED only after execution succeeds AND a post-check passes
//! (exit status 0 for exec; re-read hash match for writes). Anything
//! else is FAILED or REJECTED (never ran). Callers must use
//! `verified_output()` / `Ledger::is_verified` — pending output is
//! not trustworthy by construction (fail closed).
//!
//! Isolation: allowlisted argv-only commands (no shell ever) inside a
//! filesystem jail (temp dir bound as /work). On Linux with bubblewrap
//! available: `--unshare-all` (no network, own pid/mount/user ns),
//! host filesystem hidden except read-only /usr, jail bound at /work,
//! cleared environment. If bubblewrap is missing and
//! `require_namespace` is set (default), exec fails closed rather
//! than silently downgrading. The existing sandbox.rs remains the
//! project-check runner (cargo/browser QA on a disposable copy);
//! this module is the generic agent tool surface.
//!
//! Separate-process harness (used by `code_verify`): the trusted
//! harness/evaluator and the untrusted candidate run in *different*
//! processes, driven by this supervisor over pipes. The per-job
//! nonce is generated here (OS randomness), held only in supervisor
//! + evaluator memory, and never written to a file, environment, or
//! command line the candidate can read; candidate stdout is drained
//! as untrusted noise and is never parsed for a verdict. Setsid
//! grandchildren are bounded three ways: the worker/supervisor shim
//! marks itself a child subreaper (orphans reparent to it, not to
//! init), the supervisor tracks descendants via /proc during the
//! run, and every exit path sweeps + SIGKILLs tracked descendants
//! (start-time verified against pid reuse) before returning.
//! Output is capped per stream with a hard flood limit that kills
//! the tree; joins are bounded so a pipe-holding grandchild cannot
//! hang the supervisor, and partial output is preserved.
//!
//! Honest bound: this is process isolation, NOT a kernel sandbox.
//! Without bubblewrap the candidate runs as the same user and can
//! read same-user files outside the jail, signal same-user
//! processes (which fails verification closed but can deny
//! service), and use the network. What it cannot do is read the
//! nonce/spec from files, env, or cmdline (they are never placed
//! there), forge the harness attestation, or leave a setsid
//! grandchild running past the bounded sweep on Linux.
//!
//! MCP: minimal JSON-RPC 2.0 surface — initialize,
//! notifications/initialized, ping, tools/list, tools/call — over
//! in-process calls or line-delimited stdio. Tools: sandbox_exec,
//! sandbox_read, sandbox_write, sandbox_list, ledger_status. This
//! complements mcp.rs (project-context tools); it does not replace it.
//!
//! Standalone (std only): `rustc --edition 2021 --test
//! --cfg keim_standalone src/tool_sandbox.rs`.
//! Integration: `pub mod tool_sandbox;` + `tool_sandbox_panel(ui,
//! &sandbox)`; ledger counts feed combined::AgentEntry
//! verified_claims/pending_claims via `Ledger::counts()`.

use std::collections::HashMap;
use std::io::{BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ ledger

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionStatus {
    Pending,
    Verified,
    Failed,
    Rejected,
}
impl ActionStatus {
    pub fn name(self) -> &'static str {
        match self {
            ActionStatus::Pending => "pending",
            ActionStatus::Verified => "verified",
            ActionStatus::Failed => "failed",
            ActionStatus::Rejected => "rejected",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ActionRecord {
    pub id: u64,
    pub kind: String,
    pub description: String,
    pub status: ActionStatus,
    pub evidence: String,
    pub created_seq: u64,
    pub resolved_seq: Option<u64>,
}

/// Verified-vs-pending ledger. Transitions are one-way out of
/// Pending; verifying an unknown or already-resolved action is an
/// error (fail closed), never a silent no-op.
#[derive(Default)]
pub struct Ledger {
    records: Vec<ActionRecord>,
    seq: u64,
    next_id: u64,
}

impl Ledger {
    pub fn new() -> Self {
        Ledger::default()
    }

    pub fn begin(&mut self, kind: &str, description: &str) -> u64 {
        self.seq += 1;
        self.next_id += 1;
        let id = self.next_id;
        self.records.push(ActionRecord {
            id,
            kind: kind.to_string(),
            description: description.chars().take(240).collect(),
            status: ActionStatus::Pending,
            evidence: String::new(),
            created_seq: self.seq,
            resolved_seq: None,
        });
        id
    }

    fn resolve(&mut self, id: u64, status: ActionStatus, evidence: &str) -> Result<(), String> {
        let rec = self
            .records
            .iter_mut()
            .find(|r| r.id == id)
            .ok_or_else(|| format!("unknown ledger action {id}"))?;
        if rec.status != ActionStatus::Pending {
            return Err(format!(
                "ledger action {id} already resolved as {}; refusing re-resolution",
                rec.status.name()
            ));
        }
        self.seq += 1;
        rec.status = status;
        rec.evidence = evidence.chars().take(480).collect();
        rec.resolved_seq = Some(self.seq);
        Ok(())
    }

    pub fn verify(&mut self, id: u64, evidence: &str) -> Result<(), String> {
        if evidence.trim().is_empty() {
            return Err("verification requires evidence".into());
        }
        self.resolve(id, ActionStatus::Verified, evidence)
    }
    pub fn fail(&mut self, id: u64, reason: &str) -> Result<(), String> {
        self.resolve(id, ActionStatus::Failed, reason)
    }
    pub fn reject(&mut self, id: u64, reason: &str) -> Result<(), String> {
        self.resolve(id, ActionStatus::Rejected, reason)
    }

    pub fn is_verified(&self, id: u64) -> bool {
        self.records
            .iter()
            .any(|r| r.id == id && r.status == ActionStatus::Verified)
    }
    pub fn status(&self, id: u64) -> Option<ActionStatus> {
        self.records.iter().find(|r| r.id == id).map(|r| r.status)
    }
    /// (verified, pending, failed, rejected)
    pub fn counts(&self) -> (usize, usize, usize, usize) {
        let mut c = (0, 0, 0, 0);
        for r in &self.records {
            match r.status {
                ActionStatus::Verified => c.0 += 1,
                ActionStatus::Pending => c.1 += 1,
                ActionStatus::Failed => c.2 += 1,
                ActionStatus::Rejected => c.3 += 1,
            }
        }
        c
    }
    pub fn records(&self) -> &[ActionRecord] {
        &self.records
    }
    pub fn panel_lines(&self) -> Vec<String> {
        let (v, p, f, r) = self.counts();
        let mut lines = vec![format!(
            "Ledger: {v} verified · {p} pending · {f} failed · {r} rejected"
        )];
        for rec in self.records.iter().rev().take(10) {
            lines.push(format!(
                "  #{} [{}] {} {}",
                rec.id,
                rec.status.name(),
                rec.kind,
                rec.description
            ));
        }
        lines
    }
}

// ----------------------------------------------------------------- sandbox

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isolation {
    /// bubblewrap namespaces: no network, host fs hidden, jail=/work.
    Namespace,
    /// cwd jail + cleared env only (only when explicitly allowed).
    CwdJailOnly,
    /// Refused before execution.
    None,
}
impl Isolation {
    pub fn name(self) -> &'static str {
        match self {
            Isolation::Namespace => "bwrap-namespace(no-net)",
            Isolation::CwdJailOnly => "cwd-jail-only",
            Isolation::None => "none(rejected)",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SandboxConfig {
    pub allowlist: Vec<String>,
    pub timeout: Duration,
    pub max_output_bytes: usize,
    pub max_write_bytes: usize,
    /// No network by default; namespace mode enforces it. There is
    /// deliberately no "allow network" switch in v1: a tool that
    /// needs network is a different, explicitly reviewed surface.
    pub require_namespace: bool,
}
impl Default for SandboxConfig {
    fn default() -> Self {
        SandboxConfig {
            allowlist: [
                "echo", "cat", "ls", "pwd", "head", "wc", "grep", "true", "false", "sleep",
                "printf",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
            timeout: Duration::from_secs(10),
            max_output_bytes: 64 * 1024,
            max_write_bytes: 256 * 1024,
            require_namespace: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToolOutcome {
    pub ledger_id: u64,
    pub status: ActionStatus,
    pub isolation: Isolation,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub output_truncated: bool,
    pub timed_out: bool,
    /// Output exceeded the hard flood limit; tree was killed and
    /// the action failed (never verified).
    pub flood_killed: bool,
    /// Descendant processes (incl. setsid grandchildren) swept
    /// and killed before this outcome was returned.
    pub descendants_killed: usize,
    pub elapsed_ms: u128,
}

impl ToolOutcome {
    /// Fail-closed accessor: output is trustworthy only if verified.
    pub fn verified_output(&self) -> Option<&str> {
        if self.status == ActionStatus::Verified {
            Some(&self.stdout)
        } else {
            None
        }
    }
}

pub struct ToolSandbox {
    jail: PathBuf,
    owns_jail: bool,
    pub config: SandboxConfig,
    pub ledger: Ledger,
    bwrap: Option<PathBuf>,
}

fn find_bwrap() -> Option<PathBuf> {
    for cand in ["/usr/bin/bwrap", "/bin/bwrap", "/usr/local/bin/bwrap"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

impl ToolSandbox {
    /// Jail = fresh temp dir (removed on drop).
    pub fn new_temp(config: SandboxConfig) -> Result<Self, String> {
        let base = std::env::temp_dir().join(format!(
            "keimkern-tool-jail-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&base).map_err(|e| format!("create jail: {e}"))?;
        Ok(ToolSandbox {
            jail: base,
            owns_jail: true,
            config,
            ledger: Ledger::new(),
            bwrap: find_bwrap(),
        })
    }

    /// Jail = caller-supplied existing dir (not removed on drop).
    pub fn with_jail(jail: PathBuf, config: SandboxConfig) -> Result<Self, String> {
        let jail = jail.canonicalize().map_err(|e| format!("jail dir: {e}"))?;
        if !jail.is_dir() {
            return Err("jail must be a directory".into());
        }
        Ok(ToolSandbox {
            jail,
            owns_jail: false,
            config,
            ledger: Ledger::new(),
            bwrap: find_bwrap(),
        })
    }

    pub fn jail(&self) -> &Path {
        &self.jail
    }
    pub fn namespace_available(&self) -> bool {
        self.bwrap.is_some()
    }

    // ---- path / argv validation (escape attempts refused pre-exec)

    /// Resolve a jail-relative path. Refuses absolute paths, `..`,
    /// root/prefix components, and symlinks that escape the jail.
    pub fn resolve_in_jail(&self, rel: &str) -> Result<PathBuf, String> {
        if rel.is_empty() || rel.len() > 1024 {
            return Err("path empty or too long".into());
        }
        if rel.contains('\0') {
            return Err("path contains NUL".into());
        }
        let path = Path::new(rel);
        let mut out = self.jail.clone();
        for comp in path.components() {
            match comp {
                Component::Normal(part) => out.push(part),
                Component::CurDir => {}
                Component::ParentDir => {
                    return Err(format!("path escape refused: {rel:?} contains .."))
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(format!("absolute path refused: {rel:?}"))
                }
            }
        }
        // Symlink check: canonicalise the deepest existing ancestor
        // and require it to stay inside the canonical jail.
        let jail_canon = self
            .jail
            .canonicalize()
            .unwrap_or_else(|_| self.jail.clone());
        let mut ancestor = out.as_path();
        loop {
            if let Ok(canon) = ancestor.canonicalize() {
                if !canon.starts_with(&jail_canon) {
                    return Err(format!(
                        "symlink escape refused: {rel:?} resolves outside jail"
                    ));
                }
                break;
            }
            match ancestor.parent() {
                Some(p) if p.starts_with(&self.jail) || p == self.jail => ancestor = p,
                _ => break,
            }
        }
        Ok(out)
    }

    fn validate_argv(&self, argv: &[String]) -> Result<(), String> {
        let Some(cmd) = argv.first() else {
            return Err("empty argv".into());
        };
        if cmd.contains('/') || cmd.contains('\\') || cmd.contains('\0') {
            return Err(format!("command must be a bare allowlisted name: {cmd:?}"));
        }
        if !self.config.allowlist.iter().any(|a| a == cmd) {
            return Err(format!("command not allowlisted: {cmd:?}"));
        }
        for arg in &argv[1..] {
            if arg.len() > 4096 || arg.contains('\0') || arg.contains('\n') {
                return Err("argument too long or contains NUL/newline".into());
            }
            // No shell runs, so metachars would be inert; refuse them
            // anyway so intent is unambiguous and logs stay clean.
            if arg.chars().any(|c| ";|&><`$".contains(c)) {
                return Err(format!("shell metacharacter refused in argument: {arg:?}"));
            }
            if arg.starts_with('~') {
                return Err(format!("home expansion refused: {arg:?}"));
            }
            // Path-like args must stay in the jail. Flags (leading -)
            // and plain words are fine; anything with a slash or ..
            // is treated as a path and validated. Absolute paths are
            // refused even if they point into the jail on the host:
            // inside the namespace the jail is /work.
            if arg.contains('/') || arg == ".." || arg.contains("..") {
                if let Some(eq) = arg.find('=') {
                    // --flag=value form: validate the value part.
                    self.resolve_in_jail(&arg[eq + 1..])?;
                } else {
                    self.resolve_in_jail(arg)?;
                }
            }
        }
        Ok(())
    }

    // ---- tool operations (all ledger-tracked)

    pub fn exec(&mut self, argv: &[String]) -> ToolOutcome {
        let started = Instant::now();
        let desc = argv.join(" ");
        let id = self.ledger.begin("exec", &desc);
        let reject = |sb: &mut Self, reason: String| {
            let _ = sb.ledger.reject(id, &reason);
            ToolOutcome {
                ledger_id: id,
                status: ActionStatus::Rejected,
                isolation: Isolation::None,
                exit_code: None,
                stdout: String::new(),
                stderr: reason,
                output_truncated: false,
                timed_out: false,
                flood_killed: false,
                descendants_killed: 0,
                elapsed_ms: started.elapsed().as_millis(),
            }
        };
        if let Err(e) = self.validate_argv(argv) {
            return reject(self, e);
        }
        // Inner argv: the allowlisted command itself, optionally
        // inside the bubblewrap namespace. It is then run under a
        // separate supervisor shim process (when python3 is
        // available on unix) that marks itself a child subreaper,
        // so setsid grandchildren orphaned by the command reparent
        // to the shim — where the descendant sweep can kill them —
        // instead of escaping to init. The shim holds no secrets;
        // the command's env/cwd are inherited through it unchanged.
        let (inner_argv, isolation): (Vec<String>, Isolation) =
            match (&self.bwrap, self.config.require_namespace) {
                (Some(bwrap), _) => {
                    let mut a: Vec<String> = vec![
                        bwrap.to_string_lossy().into_owned(),
                        "--unshare-all".into(),
                        "--die-with-parent".into(),
                        "--clearenv".into(),
                        "--setenv".into(),
                        "PATH".into(),
                        "/usr/bin:/bin".into(),
                        "--setenv".into(),
                        "HOME".into(),
                        "/work".into(),
                        "--ro-bind".into(),
                        "/usr".into(),
                        "/usr".into(),
                        "--symlink".into(),
                        "usr/bin".into(),
                        "/bin".into(),
                        "--symlink".into(),
                        "usr/lib".into(),
                        "/lib".into(),
                        "--symlink".into(),
                        "usr/lib64".into(),
                        "/lib64".into(),
                        "--bind".into(),
                        self.jail.to_string_lossy().into_owned(),
                        "/work".into(),
                        "--chdir".into(),
                        "/work".into(),
                        "--".into(),
                        format!("/usr/bin/{}", argv[0]),
                    ];
                    a.extend(argv[1..].iter().cloned());
                    (a, Isolation::Namespace)
                }
                (None, true) => {
                    return reject(
                        self,
                        "bubblewrap unavailable and require_namespace=true; failing closed"
                            .into(),
                    )
                }
                (None, false) => (argv.to_vec(), Isolation::CwdJailOnly),
            };
        let shim_python = find_python3();
        let use_shim = cfg!(unix) && shim_python.is_some();
        let mut command = if use_shim {
            let mut c = Command::new(shim_python.as_ref().unwrap());
            c.args(["-I", "-"]).args(&inner_argv);
            c.stdin(Stdio::piped());
            c
        } else {
            let mut c = Command::new(&inner_argv[0]);
            c.args(&inner_argv[1..]);
            c.stdin(Stdio::null());
            c
        };
        command
            .current_dir(&self.jail)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &self.jail)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // Own process group so a timeout can kill the whole tree
        // (grandchildren included), not just the direct child.
        // Setsid escapees are caught by the subreaper shim +
        // supervisor descendant sweep in run_bounded.
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            command.process_group(0);
        }
        let mut child = match command.spawn() {
            Ok(c) => c,
            Err(e) => {
                let reason = format!("spawn failed: {e}");
                let _ = self.ledger.fail(id, &reason);
                return ToolOutcome {
                    ledger_id: id,
                    status: ActionStatus::Failed,
                    isolation,
                    exit_code: None,
                    stdout: String::new(),
                    stderr: reason,
                    output_truncated: false,
                    timed_out: false,
                    flood_killed: false,
                    descendants_killed: 0,
                    elapsed_ms: started.elapsed().as_millis(),
                };
            }
        };
        if use_shim {
            // Feed the supervisor shim script on stdin (it contains
            // no secrets) and close; the inner command gets
            // /dev/null as stdin from the shim.
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(SUPERVISOR_SHIM.as_bytes());
            }
        }
        let bounded = run_bounded(child, self.config.timeout, self.config.max_output_bytes);
        let status = if !bounded.timed_out && !bounded.flood_killed && bounded.exit_code == Some(0)
        {
            let _ = self.ledger.verify(
                id,
                &format!(
                    "exit 0 under {}; {} stdout bytes; {} descendants swept",
                    isolation.name(),
                    bounded.stdout.len(),
                    bounded.descendants_killed
                ),
            );
            ActionStatus::Verified
        } else {
            let reason = if bounded.timed_out {
                format!("timed out after {:?}", self.config.timeout)
            } else if bounded.flood_killed {
                "output flood contained (hard limit exceeded; tree killed)".to_string()
            } else {
                format!("exit code {:?}", bounded.exit_code)
            };
            let _ = self.ledger.fail(id, &reason);
            ActionStatus::Failed
        };
        ToolOutcome {
            ledger_id: id,
            status,
            isolation,
            exit_code: bounded.exit_code,
            stdout: bounded.stdout,
            stderr: bounded.stderr,
            output_truncated: bounded.truncated,
            timed_out: bounded.timed_out,
            flood_killed: bounded.flood_killed,
            descendants_killed: bounded.descendants_killed,
            elapsed_ms: started.elapsed().as_millis(),
        }
    }

    pub fn write_file(&mut self, rel: &str, contents: &str) -> ToolOutcome {
        let started = Instant::now();
        let id = self.ledger.begin("write", rel);
        let mut outcome = ToolOutcome {
            ledger_id: id,
            status: ActionStatus::Rejected,
            isolation: Isolation::Namespace,
            exit_code: None,
            stdout: String::new(),
            stderr: String::new(),
            output_truncated: false,
            timed_out: false,
            flood_killed: false,
            descendants_killed: 0,
            elapsed_ms: 0,
        };
        let path = match self.resolve_in_jail(rel) {
            Ok(p) => p,
            Err(e) => {
                let _ = self.ledger.reject(id, &e);
                outcome.stderr = e;
                outcome.elapsed_ms = started.elapsed().as_millis();
                return outcome;
            }
        };
        if contents.len() > self.config.max_write_bytes {
            let e = format!("write exceeds {} byte cap", self.config.max_write_bytes);
            let _ = self.ledger.reject(id, &e);
            outcome.stderr = e;
            outcome.elapsed_ms = started.elapsed().as_millis();
            return outcome;
        }
        if let Some(parent) = path.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                let _ = self.ledger.fail(id, &format!("mkdir: {e}"));
                outcome.status = ActionStatus::Failed;
                outcome.stderr = e.to_string();
                outcome.elapsed_ms = started.elapsed().as_millis();
                return outcome;
            }
            // Re-validate after mkdir (symlink race guard, best effort).
            if self.resolve_in_jail(rel).is_err() {
                let _ = self.ledger.reject(id, "path escaped jail after mkdir");
                outcome.stderr = "path escaped jail".into();
                outcome.elapsed_ms = started.elapsed().as_millis();
                return outcome;
            }
        }
        match std::fs::write(&path, contents) {
            Ok(()) => {
                // Post-check: re-read and compare hash before verifying.
                let ok = std::fs::read(&path)
                    .map(|b| fnv1a(&b) == fnv1a(contents.as_bytes()))
                    .unwrap_or(false);
                if ok {
                    let _ = self.ledger.verify(
                        id,
                        &format!("wrote {} bytes; re-read hash matches", contents.len()),
                    );
                    outcome.status = ActionStatus::Verified;
                    outcome.stdout = format!("wrote {} bytes to {rel}", contents.len());
                } else {
                    let _ = self.ledger.fail(id, "post-write re-read mismatch");
                    outcome.status = ActionStatus::Failed;
                    outcome.stderr = "post-write re-read mismatch".into();
                }
            }
            Err(e) => {
                let _ = self.ledger.fail(id, &format!("write: {e}"));
                outcome.status = ActionStatus::Failed;
                outcome.stderr = e.to_string();
            }
        }
        outcome.elapsed_ms = started.elapsed().as_millis();
        outcome
    }

    pub fn read_file(&mut self, rel: &str) -> ToolOutcome {
        let started = Instant::now();
        let id = self.ledger.begin("read", rel);
        let mut outcome = ToolOutcome {
            ledger_id: id,
            status: ActionStatus::Rejected,
            isolation: Isolation::Namespace,
            exit_code: None,
            stdout: String::new(),
            stderr: String::new(),
            output_truncated: false,
            timed_out: false,
            flood_killed: false,
            descendants_killed: 0,
            elapsed_ms: 0,
        };
        match self.resolve_in_jail(rel) {
            Err(e) => {
                let _ = self.ledger.reject(id, &e);
                outcome.stderr = e;
            }
            Ok(path) => match std::fs::read(&path) {
                Ok(bytes) => {
                    let truncated = bytes.len() > self.config.max_output_bytes;
                    let slice = &bytes[..bytes.len().min(self.config.max_output_bytes)];
                    outcome.stdout = String::from_utf8_lossy(slice).into_owned();
                    outcome.output_truncated = truncated;
                    let _ = self
                        .ledger
                        .verify(id, &format!("read {} bytes from jail", bytes.len()));
                    outcome.status = ActionStatus::Verified;
                }
                Err(e) => {
                    let _ = self.ledger.fail(id, &format!("read: {e}"));
                    outcome.status = ActionStatus::Failed;
                    outcome.stderr = e.to_string();
                }
            },
        }
        outcome.elapsed_ms = started.elapsed().as_millis();
        outcome
    }

    pub fn list_files(&mut self, rel: &str) -> ToolOutcome {
        let started = Instant::now();
        let id = self.ledger.begin("list", rel);
        let mut outcome = ToolOutcome {
            ledger_id: id,
            status: ActionStatus::Rejected,
            isolation: Isolation::Namespace,
            exit_code: None,
            stdout: String::new(),
            stderr: String::new(),
            output_truncated: false,
            timed_out: false,
            flood_killed: false,
            descendants_killed: 0,
            elapsed_ms: 0,
        };
        let dir = if rel.is_empty() || rel == "." {
            Ok(self.jail.clone())
        } else {
            self.resolve_in_jail(rel)
        };
        match dir {
            Err(e) => {
                let _ = self.ledger.reject(id, &e);
                outcome.stderr = e;
            }
            Ok(dir) => match std::fs::read_dir(&dir) {
                Ok(entries) => {
                    let mut names: Vec<String> = entries
                        .flatten()
                        .take(512)
                        .map(|e| {
                            let name = e.file_name().to_string_lossy().into_owned();
                            if e.path().is_dir() {
                                format!("{name}/")
                            } else {
                                name
                            }
                        })
                        .collect();
                    names.sort();
                    outcome.stdout = names.join("\n");
                    let _ = self
                        .ledger
                        .verify(id, &format!("listed {} entries", names.len()));
                    outcome.status = ActionStatus::Verified;
                }
                Err(e) => {
                    let _ = self.ledger.fail(id, &format!("list: {e}"));
                    outcome.status = ActionStatus::Failed;
                    outcome.stderr = e.to_string();
                }
            },
        }
        outcome.elapsed_ms = started.elapsed().as_millis();
        outcome
    }

    pub fn panel_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "Tool sandbox: jail {} · namespace {} · allowlist [{}] · timeout {:?} · network off",
            self.jail.display(),
            if self.namespace_available() {
                "bwrap"
            } else if self.config.require_namespace {
                "unavailable (fail-closed)"
            } else {
                "unavailable (cwd-jail only)"
            },
            self.config.allowlist.join(","),
            self.config.timeout,
        )];
        lines.extend(self.ledger.panel_lines());
        lines
    }
}

impl Drop for ToolSandbox {
    fn drop(&mut self) {
        if self.owns_jail {
            let _ = std::fs::remove_dir_all(&self.jail);
        }
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ------------------------------------------- bounded process machinery
//
// One containment core shared by tool exec and the separate-process
// harness: own process group, /proc descendant tracking during the
// run, start-time-verified descendant sweep on every exit path
// (setsid grandchildren included, via the subreaper shim/worker),
// per-stream output caps with a hard flood kill, and bounded joins
// that preserve partial output instead of hanging on a pipe held
// open by a grandchild.

/// Supervisor shim (python3, fed on stdin; contains no secrets).
/// Marks itself a child subreaper so orphaned setsid grandchildren
/// reparent here, runs the inner argv with /dev/null stdin,
/// forwards stdout/stderr by inheritance, sweeps descendants after
/// the inner command exits, and propagates its exit code/signal.
const SUPERVISOR_SHIM: &str = r#"
import os, sys
try:
    import ctypes
    ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)
except Exception:
    pass
argv = sys.argv[1:]
if not argv:
    sys.exit(127)
try:
    pid = os.fork()
except Exception:
    os.execvp(argv[0], argv)
if pid == 0:
    try:
        fd = os.open(os.devnull, os.O_RDONLY)
        os.dup2(fd, 0)
        os.execvp(argv[0], argv)
    except Exception as e:
        sys.stderr.write("sandbox supervisor: exec failed: %s\n" % (e,))
        os._exit(127)
status = 0
while True:
    try:
        _, status = os.waitpid(pid, 0)
        break
    except InterruptedError:
        continue
import time
deadline = time.time() + 2.0
while time.time() < deadline:
    ppids = {}
    try:
        entries = os.listdir("/proc")
    except Exception:
        break
    for d in entries:
        if not d.isdigit():
            continue
        try:
            with open("/proc/" + d + "/stat", "rb") as f:
                data = f.read()
            ppids[int(d)] = int(data.rsplit(b") ", 1)[1].split()[1])
        except Exception:
            continue
    kids = []
    frontier = [os.getpid()]
    seen = set(frontier)
    while frontier:
        cur = frontier.pop()
        for child_pid, ppid in ppids.items():
            if ppid == cur and child_pid not in seen:
                seen.add(child_pid)
                kids.append(child_pid)
                frontier.append(child_pid)
    if not kids:
        break
    for k in kids:
        try:
            os.kill(k, 9)
        except Exception:
            pass
    while True:
        try:
            done, _ = os.waitpid(-1, os.WNOHANG)
            if done <= 0:
                break
        except Exception:
            break
    time.sleep(0.01)
if os.WIFEXITED(status):
    sys.exit(os.WEXITSTATUS(status))
if os.WIFSIGNALED(status):
    sig = os.WTERMSIG(status)
    import signal
    signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)
sys.exit(1)
"#;

fn find_python3() -> Option<PathBuf> {
    for cand in ["/usr/bin/python3", "/bin/python3", "/usr/local/bin/python3"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Per-job nonce from OS randomness (128-bit default use). Never
/// placed in a file, environment, or command line; held only in
/// supervisor + evaluator memory. Fallback (no /dev/urandom, e.g.
/// Windows) mixes time/pid/counter/address — weaker, and only used
/// where the OS source is unavailable.
pub(crate) fn random_nonce_hex(nbytes: usize) -> String {
    let mut buf = vec![0u8; nbytes];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_ok();
    if !filled {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let mut state = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0))
            ^ (u64::from(std::process::id()) << 32)
            ^ COUNTER.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
            ^ (buf.as_ptr() as u64);
        for b in buf.iter_mut() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = (state >> 32) as u8;
        }
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

fn signal_pid(pid: u32, sig: i32) {
    #[cfg(unix)]
    unsafe {
        kill(pid as i32, sig);
    }
    #[cfg(not(unix))]
    {
        let _ = (pid, sig);
    }
}

/// Kill the child's whole process group (unix). The child is
/// spawned with `process_group(0)`, so its pid is the pgid.
/// Grandchildren that called setsid escape the group; the
/// descendant sweep below is what bounds those.
fn kill_process_group(child: &Child) {
    #[cfg(unix)]
    unsafe {
        kill(-(child.id() as i32), 9);
    }
    #[cfg(not(unix))]
    {
        let _ = child;
    }
}

/// (ppid, starttime) from /proc/<pid>/stat. Starttime distinguishes
/// a tracked descendant from an unrelated process that later
/// reused its pid.
fn proc_ppid_starttime(pid: u32) -> Option<(u32, u64)> {
    let data = std::fs::read(format!("/proc/{pid}/stat")).ok()?;
    let text = String::from_utf8_lossy(&data);
    let rest = text.rsplit(") ").next()?;
    let fields: Vec<&str> = rest.split_whitespace().collect();
    // fields[0]=state(3) fields[1]=ppid(4) fields[19]=starttime(22)
    let ppid: u32 = fields.get(1)?.parse().ok()?;
    let starttime: u64 = fields.get(19)?.parse().ok()?;
    Some((ppid, starttime))
}

/// All current descendants of `root` as pid -> starttime (Linux
/// /proc; empty elsewhere, where only group kill applies).
fn descendant_snapshot(root: u32) -> HashMap<u32, u64> {
    let mut ppids: HashMap<u32, u32> = HashMap::new();
    let mut starts: HashMap<u32, u64> = HashMap::new();
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(pid) = name.to_str().and_then(|n| n.parse::<u32>().ok()) else {
                continue;
            };
            if let Some((ppid, start)) = proc_ppid_starttime(pid) {
                ppids.insert(pid, ppid);
                starts.insert(pid, start);
            }
        }
    }
    let mut out: HashMap<u32, u64> = HashMap::new();
    let mut frontier = vec![root];
    while let Some(cur) = frontier.pop() {
        for (pid, ppid) in &ppids {
            if *ppid == cur && *pid != root && !out.contains_key(pid) {
                out.insert(*pid, starts.get(pid).copied().unwrap_or(0));
                frontier.push(*pid);
            }
        }
    }
    out
}

/// Merge a fresh descendant snapshot into `tracked`, then SIGKILL
/// every tracked pid whose starttime still matches (pid-reuse
/// guard). Returns how many were signalled. Repeated briefly so
/// grandchildren spawned during the sweep are caught too.
fn sweep_descendants(root: u32, tracked: &mut HashMap<u32, u64>) -> usize {
    let mut signalled: std::collections::HashSet<u32> =
        std::collections::HashSet::new();
    for _ in 0..3 {
        for (pid, start) in descendant_snapshot(root) {
            tracked.entry(pid).or_insert(start);
        }
        let mut signalled_any = false;
        for (pid, start) in tracked.iter() {
            if *pid == root || *pid == std::process::id() {
                continue;
            }
            match proc_ppid_starttime(*pid) {
                Some((_, cur_start)) if cur_start == *start => {
                    signal_pid(*pid, 9);
                    signalled.insert(*pid);
                    signalled_any = true;
                }
                _ => {}
            }
        }
        if !signalled_any {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    signalled.len()
}

struct BoundedOutcome {
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
    truncated: bool,
    timed_out: bool,
    flood_killed: bool,
    descendants_killed: usize,
}

/// Hard flood limit: stored output is capped at `cap` per stream,
/// but a process may legitimately produce somewhat more than the
/// cap before exiting. Beyond this total it is killed as a flood
/// (CPU/pipe abuse) and the run fails, never verifies.
fn flood_hard_limit(cap: usize) -> u64 {
    (cap as u64).saturating_mul(128).max(8 * 1024 * 1024)
}

fn run_bounded(mut child: Child, timeout: Duration, cap: usize) -> BoundedOutcome {
    enum Chunk {
        Out(Vec<u8>),
        Err(Vec<u8>),
        Done(bool), // true = stdout
    }
    let (tx, rx) = std::sync::mpsc::channel::<Chunk>();
    let spawn_reader = |pipe: Option<Box<dyn Read + Send>>, is_out: bool| {
        let tx = tx.clone();
        std::thread::spawn(move || {
            if let Some(mut p) = pipe {
                let mut buf = [0u8; 8192];
                loop {
                    match p.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            let chunk = buf[..n].to_vec();
                            let msg = if is_out {
                                Chunk::Out(chunk)
                            } else {
                                Chunk::Err(chunk)
                            };
                            if tx.send(msg).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
            let _ = tx.send(Chunk::Done(is_out));
        });
    };
    spawn_reader(
        child
            .stdout
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
        true,
    );
    spawn_reader(
        child
            .stderr
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
        false,
    );
    drop(tx);

    let root = child.id();
    let mut tracked: HashMap<u32, u64> = HashMap::new();
    let mut out_buf: Vec<u8> = Vec::new();
    let mut err_buf: Vec<u8> = Vec::new();
    let mut out_total: u64 = 0;
    let mut err_total: u64 = 0;
    let mut done = (false, false);
    let hard = flood_hard_limit(cap);
    let started = Instant::now();
    let mut last_scan = Instant::now() - Duration::from_millis(20);
    let mut exit_code: Option<i32> = None;
    let mut timed_out = false;
    let mut flood_killed = false;
    let mut descendants_killed = 0usize;

    // Phase 1: until the child exits, times out, or floods.
    loop {
        match rx.recv_timeout(Duration::from_millis(5)) {
            Ok(Chunk::Out(bytes)) => {
                out_total += bytes.len() as u64;
                if out_buf.len() < cap {
                    let keep = (cap - out_buf.len()).min(bytes.len());
                    out_buf.extend_from_slice(&bytes[..keep]);
                }
            }
            Ok(Chunk::Err(bytes)) => {
                err_total += bytes.len() as u64;
                if err_buf.len() < cap {
                    let keep = (cap - err_buf.len()).min(bytes.len());
                    err_buf.extend_from_slice(&bytes[..keep]);
                }
            }
            Ok(Chunk::Done(is_out)) => {
                if is_out {
                    done.0 = true;
                } else {
                    done.1 = true;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                done = (true, true);
            }
        }
        if last_scan.elapsed() >= Duration::from_millis(10) {
            last_scan = Instant::now();
            for (pid, start) in descendant_snapshot(root) {
                tracked.entry(pid).or_insert(start);
            }
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code();
                break;
            }
            Ok(None) => {
                if out_total + err_total > hard {
                    flood_killed = true;
                    descendants_killed += sweep_descendants(root, &mut tracked);
                    kill_process_group(&child);
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                if started.elapsed() >= timeout {
                    timed_out = true;
                    descendants_killed += sweep_descendants(root, &mut tracked);
                    kill_process_group(&child);
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
            }
            Err(_) => {
                descendants_killed += sweep_descendants(root, &mut tracked);
                kill_process_group(&child);
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
        }
    }
    // Phase 2: child is done/killed. Sweep any surviving
    // descendants (setsid grandchildren holding pipes or running
    // daemons) before returning — even on a clean exit 0 — then
    // drain remaining pipe chunks under a bounded grace so partial
    // output is preserved and a pipe-holder cannot hang us.
    descendants_killed += sweep_descendants(root, &mut tracked);
    kill_process_group(&child);
    let grace_deadline = Instant::now() + Duration::from_millis(500);
    while !(done.0 && done.1) && Instant::now() < grace_deadline {
        let wait = grace_deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(wait) {
            Ok(Chunk::Out(bytes)) => {
                out_total += bytes.len() as u64;
                if out_buf.len() < cap {
                    let keep = (cap - out_buf.len()).min(bytes.len());
                    out_buf.extend_from_slice(&bytes[..keep]);
                }
            }
            Ok(Chunk::Err(bytes)) => {
                err_total += bytes.len() as u64;
                if err_buf.len() < cap {
                    let keep = (cap - err_buf.len()).min(bytes.len());
                    err_buf.extend_from_slice(&bytes[..keep]);
                }
            }
            Ok(Chunk::Done(is_out)) => {
                if is_out {
                    done.0 = true;
                } else {
                    done.1 = true;
                }
            }
            Err(_) => break,
        }
    }
    BoundedOutcome {
        exit_code: if timed_out || flood_killed {
            None
        } else {
            exit_code
        },
        stdout: String::from_utf8_lossy(&out_buf).into_owned(),
        stderr: String::from_utf8_lossy(&err_buf).into_owned(),
        truncated: out_total > cap as u64 || err_total > cap as u64,
        timed_out,
        flood_killed,
        descendants_killed,
    }
}

// -------------------------------------- separate-process harness plumbing
//
// A HarnessProcess is one side of the code_verify split: either the
// trusted evaluator (holds spec + nonce, candidate code never runs
// there) or the untrusted candidate worker (holds candidate code,
// never sees spec/nonce). Protocol is JSON lines on stdin/stdout;
// stderr is drained capped as untrusted noise. The supervisor
// (this process) mediates and is the only attester.

pub(crate) enum HarnessLine {
    Line(String),
    TooLong,
    Closed,
}

pub(crate) enum HarnessRecv {
    Line(String),
    TooLong,
    Closed,
    Timeout,
    Flood,
}

const HARNESS_LINE_CAP: usize = 512 * 1024;

pub(crate) struct HarnessProcess {
    child: Child,
    stdin: Option<std::process::ChildStdin>,
    lines: std::sync::mpsc::Receiver<HarnessLine>,
    stderr_state: std::sync::Arc<std::sync::Mutex<(Vec<u8>, u64)>>,
    stdout_total: std::sync::Arc<std::sync::atomic::AtomicU64>,
    stderr_done: std::sync::Arc<std::sync::atomic::AtomicBool>,
    tracked: HashMap<u32, u64>,
    last_scan: Instant,
    output_cap: usize,
    pub(crate) descendants_killed: usize,
    exit_code: Option<Option<i32>>,
}

impl HarnessProcess {
    pub(crate) fn spawn(
        argv: &[String],
        cwd: &Path,
        output_cap: usize,
    ) -> Result<Self, String> {
        let mut command = Command::new(&argv[0]);
        command
            .args(&argv[1..])
            .current_dir(cwd)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            command.process_group(0);
        }
        let mut child = command
            .spawn()
            .map_err(|e| format!("sandbox unavailable: {e}"))?;
        let stdin = child.stdin.take();
        let (line_tx, line_rx) = std::sync::mpsc::channel::<HarnessLine>();
        let stdout_total = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        if let Some(mut pipe) = child.stdout.take() {
            let total = stdout_total.clone();
            std::thread::spawn(move || {
                let mut pending: Vec<u8> = Vec::new();
                let mut buf = [0u8; 8192];
                loop {
                    match pipe.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            total.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                            pending.extend_from_slice(&buf[..n]);
                            while let Some(pos) = pending.iter().position(|b| *b == b'\n') {
                                let line: Vec<u8> = pending.drain(..=pos).collect();
                                let msg = if line.len() > HARNESS_LINE_CAP {
                                    HarnessLine::TooLong
                                } else {
                                    HarnessLine::Line(
                                        String::from_utf8_lossy(&line).trim_end().to_string(),
                                    )
                                };
                                if line_tx.send(msg).is_err() {
                                    return;
                                }
                            }
                            if pending.len() > HARNESS_LINE_CAP {
                                // Unterminated over-long line: report
                                // once and drop the buffer; caller
                                // kills the process (fail closed).
                                if line_tx.send(HarnessLine::TooLong).is_err() {
                                    return;
                                }
                                pending.clear();
                            }
                        }
                        Err(_) => break,
                    }
                }
                if !pending.is_empty() && pending.len() <= HARNESS_LINE_CAP {
                    let _ = line_tx.send(HarnessLine::Line(
                        String::from_utf8_lossy(&pending).trim_end().to_string(),
                    ));
                }
                let _ = line_tx.send(HarnessLine::Closed);
            });
        }
        let stderr_state =
            std::sync::Arc::new(std::sync::Mutex::new((Vec::new(), 0u64)));
        let stderr_done =
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        if let Some(mut pipe) = child.stderr.take() {
            let state = stderr_state.clone();
            let done_flag = stderr_done.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 8192];
                loop {
                    match pipe.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            if let Ok(mut guard) = state.lock() {
                                guard.1 += n as u64;
                                if guard.0.len() < output_cap {
                                    let keep =
                                        (output_cap - guard.0.len()).min(n);
                                    guard.0.extend_from_slice(&buf[..keep]);
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                done_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            });
        } else {
            stderr_done.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(HarnessProcess {
            child,
            stdin,
            lines: line_rx,
            stderr_state,
            stdout_total,
            stderr_done,
            tracked: HashMap::new(),
            last_scan: Instant::now() - Duration::from_millis(20),
            output_cap,
            descendants_killed: 0,
            exit_code: None,
        })
    }

    pub(crate) fn send_line(&mut self, line: &str) -> Result<(), String> {
        let stdin = self.stdin.as_mut().ok_or("harness stdin closed")?;
        stdin
            .write_all(line.as_bytes())
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush())
            .map_err(|e| format!("harness write failed: {e}"))
    }

    fn scan_descendants(&mut self) {
        if self.last_scan.elapsed() >= Duration::from_millis(10) {
            self.last_scan = Instant::now();
            for (pid, start) in descendant_snapshot(self.child.id()) {
                self.tracked.entry(pid).or_insert(start);
            }
        }
    }

    pub(crate) fn flooded(&self) -> bool {
        let stderr_total = self
            .stderr_state
            .lock()
            .map(|g| g.1)
            .unwrap_or(0);
        let stdout_total = self
            .stdout_total
            .load(std::sync::atomic::Ordering::Relaxed);
        stderr_total + stdout_total > flood_hard_limit(self.output_cap)
    }

    pub(crate) fn stderr_snapshot(&self) -> String {
        self.stderr_state
            .lock()
            .map(|g| String::from_utf8_lossy(&g.0).into_owned())
            .unwrap_or_default()
    }

    /// Receive one protocol line before `deadline`, tracking
    /// descendants and checking the flood limit while waiting.
    pub(crate) fn recv_line(&mut self, deadline: Instant) -> HarnessRecv {
        loop {
            if self.flooded() {
                return HarnessRecv::Flood;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return HarnessRecv::Timeout;
            }
            match self
                .lines
                .recv_timeout(remaining.min(Duration::from_millis(10)))
            {
                Ok(HarnessLine::Line(line)) => return HarnessRecv::Line(line),
                Ok(HarnessLine::TooLong) => return HarnessRecv::TooLong,
                Ok(HarnessLine::Closed) => return HarnessRecv::Closed,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    self.scan_descendants();
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return HarnessRecv::Closed;
                }
            }
        }
    }

    /// Sweep descendants, kill the group + child, bounded wait.
    pub(crate) fn kill_tree(&mut self) {
        self.stdin.take();
        self.descendants_killed +=
            sweep_descendants(self.child.id(), &mut self.tracked);
        kill_process_group(&self.child);
        let _ = self.child.kill();
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    self.exit_code = Some(status.code());
                    break;
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                _ => break,
            }
        }
        // Final sweep: orphans may have reparented to the (now
        // dead) worker's subreaper slot or been tracked already.
        self.descendants_killed +=
            sweep_descendants(self.child.id(), &mut self.tracked);
    }

    /// Close stdin, wait up to `grace` for a clean exit, then
    /// sweep descendants regardless. Returns the exit code.
    pub(crate) fn finish(mut self, grace: Duration) -> Option<i32> {
        self.stdin.take();
        let deadline = Instant::now() + grace;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    self.exit_code = Some(status.code());
                    break;
                }
                Ok(None) if Instant::now() < deadline => {
                    self.scan_descendants();
                    std::thread::sleep(Duration::from_millis(5));
                }
                _ => {
                    self.kill_tree();
                    break;
                }
            }
        }
        self.descendants_killed +=
            sweep_descendants(self.child.id(), &mut self.tracked);
        kill_process_group(&self.child);
        // Bounded drain so stderr evidence is complete-ish without
        // hanging on a pipe-holding grandchild (already swept).
        let drain_deadline = Instant::now() + Duration::from_millis(300);
        while !self.stderr_done.load(std::sync::atomic::Ordering::Relaxed)
            && Instant::now() < drain_deadline
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.exit_code.flatten()
    }
}

impl Drop for HarnessProcess {
    fn drop(&mut self) {
        // Never leak a live harness/candidate tree.
        if self.exit_code.is_none() {
            if let Ok(None) = self.child.try_wait() {
                self.kill_tree();
            }
        }
    }
}

/// Standalone GUI panel (wired by integrator; see module docs).
#[cfg(not(keim_standalone))]
pub fn tool_sandbox_panel(ui: &mut eframe::egui::Ui, sandbox: &ToolSandbox) {
    ui.heading("Tool sandbox + ledger");
    ui.small(
        "Allowlisted argv-only tools in a no-network jail; every action pending until verified.",
    );
    for line in sandbox.panel_lines() {
        ui.monospace(line);
    }
}

// ------------------------------------------------------------- minimal JSON
// Dependency-free JSON value/parser/serializer for the MCP surface.

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn to_string_compact(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }
    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 9e15 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
            Json::Str(s) => write_json_str(s, out),
            Json::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(k, out);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn parse_json(text: &str) -> Result<Json, String> {
    let bytes: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    let value = parse_value(&bytes, &mut pos, 0)?;
    skip_ws(&bytes, &mut pos);
    if pos != bytes.len() {
        return Err("trailing characters after JSON value".into());
    }
    Ok(value)
}

fn skip_ws(b: &[char], pos: &mut usize) {
    while *pos < b.len() && b[*pos].is_whitespace() {
        *pos += 1;
    }
}

fn parse_value(b: &[char], pos: &mut usize, depth: usize) -> Result<Json, String> {
    if depth > 64 {
        return Err("JSON nesting too deep".into());
    }
    skip_ws(b, pos);
    match b.get(*pos) {
        None => Err("unexpected end of JSON".into()),
        Some('{') => {
            *pos += 1;
            let mut pairs = Vec::new();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&'}') {
                *pos += 1;
                return Ok(Json::Obj(pairs));
            }
            loop {
                skip_ws(b, pos);
                let key = match parse_value(b, pos, depth + 1)? {
                    Json::Str(s) => s,
                    _ => return Err("object key must be a string".into()),
                };
                skip_ws(b, pos);
                if b.get(*pos) != Some(&':') {
                    return Err("expected ':' in object".into());
                }
                *pos += 1;
                let value = parse_value(b, pos, depth + 1)?;
                pairs.push((key, value));
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(',') => *pos += 1,
                    Some('}') => {
                        *pos += 1;
                        return Ok(Json::Obj(pairs));
                    }
                    _ => return Err("expected ',' or '}' in object".into()),
                }
            }
        }
        Some('[') => {
            *pos += 1;
            let mut items = Vec::new();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&']') {
                *pos += 1;
                return Ok(Json::Arr(items));
            }
            loop {
                items.push(parse_value(b, pos, depth + 1)?);
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(',') => *pos += 1,
                    Some(']') => {
                        *pos += 1;
                        return Ok(Json::Arr(items));
                    }
                    _ => return Err("expected ',' or ']' in array".into()),
                }
            }
        }
        Some('"') => Ok(Json::Str(parse_json_string(b, pos)?)),
        Some('t') => parse_lit(b, pos, "true", Json::Bool(true)),
        Some('f') => parse_lit(b, pos, "false", Json::Bool(false)),
        Some('n') => parse_lit(b, pos, "null", Json::Null),
        Some(c) if *c == '-' || c.is_ascii_digit() => {
            let start = *pos;
            while *pos < b.len() && (b[*pos].is_ascii_digit() || "-+.eE".contains(b[*pos])) {
                *pos += 1;
            }
            let text: String = b[start..*pos].iter().collect();
            text.parse::<f64>()
                .map(Json::Num)
                .map_err(|_| format!("invalid number {text:?}"))
        }
        Some(c) => Err(format!("unexpected character {c:?} in JSON")),
    }
}

fn parse_lit(b: &[char], pos: &mut usize, lit: &str, value: Json) -> Result<Json, String> {
    for expected in lit.chars() {
        if b.get(*pos) != Some(&expected) {
            return Err(format!("invalid literal, expected {lit}"));
        }
        *pos += 1;
    }
    Ok(value)
}

fn parse_json_string(b: &[char], pos: &mut usize) -> Result<String, String> {
    // b[*pos] == '"'
    *pos += 1;
    let mut out = String::new();
    loop {
        match b.get(*pos) {
            None => return Err("unterminated string".into()),
            Some('"') => {
                *pos += 1;
                return Ok(out);
            }
            Some('\\') => {
                *pos += 1;
                match b.get(*pos) {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('b') => out.push('\u{0008}'),
                    Some('f') => out.push('\u{000c}'),
                    Some('u') => {
                        let hex: String = b
                            .get(*pos + 1..*pos + 5)
                            .ok_or("short \\u escape")?
                            .iter()
                            .collect();
                        let code = u32::from_str_radix(&hex, 16).map_err(|_| "bad \\u escape")?;
                        *pos += 4;
                        // Surrogate pairs: combine when present.
                        if (0xD800..0xDC00).contains(&code)
                            && b.get(*pos + 1) == Some(&'\\')
                            && b.get(*pos + 2) == Some(&'u')
                        {
                            let hex2: String = b
                                .get(*pos + 3..*pos + 7)
                                .ok_or("short surrogate")?
                                .iter()
                                .collect();
                            let low =
                                u32::from_str_radix(&hex2, 16).map_err(|_| "bad surrogate")?;
                            *pos += 6;
                            let combined = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            out.push(char::from_u32(combined).unwrap_or('\u{fffd}'));
                        } else {
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                    }
                    _ => return Err("bad string escape".into()),
                }
                *pos += 1;
            }
            Some(c) => {
                out.push(*c);
                *pos += 1;
            }
        }
    }
}

// --------------------------------------------------------------------- MCP

pub const MCP_PROTOCOL_VERSION: &str = "2025-06-18";
const MAX_MCP_MESSAGE_BYTES: usize = 256 * 1024;

fn rpc_result(id: Json, result: Json) -> String {
    Json::Obj(vec![
        ("jsonrpc".into(), Json::Str("2.0".into())),
        ("id".into(), id),
        ("result".into(), result),
    ])
    .to_string_compact()
}
fn rpc_error(id: Json, code: i64, message: &str) -> String {
    Json::Obj(vec![
        ("jsonrpc".into(), Json::Str("2.0".into())),
        ("id".into(), id),
        (
            "error".into(),
            Json::Obj(vec![
                ("code".into(), Json::Num(code as f64)),
                ("message".into(), Json::Str(message.into())),
            ]),
        ),
    ])
    .to_string_compact()
}

pub struct McpToolServer {
    pub sandbox: ToolSandbox,
    initialized: bool,
    ready: bool,
}

impl McpToolServer {
    pub fn new(sandbox: ToolSandbox) -> Self {
        McpToolServer {
            sandbox,
            initialized: false,
            ready: false,
        }
    }

    fn tool_definitions(&self) -> Json {
        let tool = |name: &str, desc: &str, props: Vec<(&str, &str)>, required: Vec<&str>| {
            Json::Obj(vec![
                ("name".into(), Json::Str(name.into())),
                ("description".into(), Json::Str(desc.into())),
                (
                    "inputSchema".into(),
                    Json::Obj(vec![
                        ("type".into(), Json::Str("object".into())),
                        (
                            "properties".into(),
                            Json::Obj(
                                props
                                    .into_iter()
                                    .map(|(k, t)| {
                                        (
                                            k.to_string(),
                                            Json::Obj(vec![("type".into(), Json::Str(t.into()))]),
                                        )
                                    })
                                    .collect(),
                            ),
                        ),
                        (
                            "required".into(),
                            Json::Arr(required.into_iter().map(|r| Json::Str(r.into())).collect()),
                        ),
                        ("additionalProperties".into(), Json::Bool(false)),
                    ]),
                ),
            ])
        };
        Json::Arr(vec![
            tool(
                "sandbox_exec",
                "Run an allowlisted argv-only command in the no-network jail. Result is ledger-tracked; trust only status=verified.",
                vec![("argv", "array")],
                vec!["argv"],
            ),
            tool(
                "sandbox_read",
                "Read a jail-relative file (bounded). Absolute/traversal/symlink escapes refused.",
                vec![("path", "string")],
                vec!["path"],
            ),
            tool(
                "sandbox_write",
                "Write a jail-relative file (bounded); verified by re-read hash.",
                vec![("path", "string"), ("contents", "string")],
                vec!["path", "contents"],
            ),
            tool(
                "sandbox_list",
                "List a jail-relative directory.",
                vec![("path", "string")],
                vec![],
            ),
            tool(
                "ledger_status",
                "Verified/pending/failed/rejected counts and recent actions.",
                vec![],
                vec![],
            ),
        ])
    }

    fn call_tool(&mut self, params: &Json) -> Json {
        let name = params.get("name").and_then(Json::as_str).unwrap_or("");
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or(Json::Obj(vec![]));
        let outcome = match name {
            "sandbox_exec" => {
                let argv: Vec<String> = match args.get("argv") {
                    Some(Json::Arr(items)) => items
                        .iter()
                        .filter_map(|i| i.as_str().map(|s| s.to_string()))
                        .collect(),
                    _ => Vec::new(),
                };
                if argv.is_empty() {
                    return tool_error("sandbox_exec requires argv: string[]");
                }
                self.sandbox.exec(&argv)
            }
            "sandbox_read" => match args.get("path").and_then(Json::as_str) {
                Some(p) => self.sandbox.read_file(p),
                None => return tool_error("sandbox_read requires path"),
            },
            "sandbox_write" => {
                match (
                    args.get("path").and_then(Json::as_str),
                    args.get("contents").and_then(Json::as_str),
                ) {
                    (Some(p), Some(c)) => self.sandbox.write_file(p, c),
                    _ => return tool_error("sandbox_write requires path and contents"),
                }
            }
            "sandbox_list" => {
                let p = args.get("path").and_then(Json::as_str).unwrap_or(".");
                self.sandbox.list_files(p)
            }
            "ledger_status" => {
                let (v, p, f, r) = self.sandbox.ledger.counts();
                let structured = Json::Obj(vec![
                    ("verified".into(), Json::Num(v as f64)),
                    ("pending".into(), Json::Num(p as f64)),
                    ("failed".into(), Json::Num(f as f64)),
                    ("rejected".into(), Json::Num(r as f64)),
                    (
                        "panel".into(),
                        Json::Arr(
                            self.sandbox
                                .ledger
                                .panel_lines()
                                .into_iter()
                                .map(Json::Str)
                                .collect(),
                        ),
                    ),
                ]);
                return tool_success(structured);
            }
            _ => return tool_error(&format!("unknown tool {name:?}")),
        };
        let structured = Json::Obj(vec![
            ("ledger_id".into(), Json::Num(outcome.ledger_id as f64)),
            ("status".into(), Json::Str(outcome.status.name().into())),
            (
                "isolation".into(),
                Json::Str(outcome.isolation.name().into()),
            ),
            (
                "exit_code".into(),
                outcome
                    .exit_code
                    .map(|c| Json::Num(c as f64))
                    .unwrap_or(Json::Null),
            ),
            ("stdout".into(), Json::Str(outcome.stdout.clone())),
            ("stderr".into(), Json::Str(outcome.stderr.clone())),
            ("timed_out".into(), Json::Bool(outcome.timed_out)),
            (
                "output_truncated".into(),
                Json::Bool(outcome.output_truncated),
            ),
        ]);
        if outcome.status == ActionStatus::Verified {
            tool_success(structured)
        } else {
            // Non-verified outcomes are tool errors: a client that
            // only checks isError still fails closed.
            Json::Obj(vec![
                (
                    "content".into(),
                    Json::Arr(vec![Json::Obj(vec![
                        ("type".into(), Json::Str("text".into())),
                        (
                            "text".into(),
                            Json::Str(format!(
                                "action {} {}: {}",
                                outcome.ledger_id,
                                outcome.status.name(),
                                outcome.stderr
                            )),
                        ),
                    ])]),
                ),
                ("structuredContent".into(), structured),
                ("isError".into(), Json::Bool(true)),
            ])
        }
    }

    /// Handle one JSON-RPC message; None = notification, no reply.
    pub fn handle_message(&mut self, text: &str) -> Option<String> {
        if text.len() > MAX_MCP_MESSAGE_BYTES {
            return Some(rpc_error(Json::Null, -32700, "message too large"));
        }
        let msg = match parse_json(text) {
            Ok(m) => m,
            Err(_) => return Some(rpc_error(Json::Null, -32700, "parse error")),
        };
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
        if msg.get("jsonrpc").and_then(Json::as_str) != Some("2.0") {
            return Some(rpc_error(
                id.unwrap_or(Json::Null),
                -32600,
                "invalid JSON-RPC 2.0 request",
            ));
        }
        let Some(id) = id else {
            if method == "notifications/initialized" && self.initialized {
                self.ready = true;
            }
            return None;
        };
        let params = msg.get("params").cloned().unwrap_or(Json::Obj(vec![]));
        Some(match method {
            "initialize" => {
                self.initialized = true;
                rpc_result(
                    id,
                    Json::Obj(vec![
                        (
                            "protocolVersion".into(),
                            Json::Str(MCP_PROTOCOL_VERSION.into()),
                        ),
                        (
                            "capabilities".into(),
                            Json::Obj(vec![("tools".into(), Json::Obj(vec![]))]),
                        ),
                        (
                            "serverInfo".into(),
                            Json::Obj(vec![
                                ("name".into(), Json::Str("keimkern-tool-sandbox".into())),
                                ("version".into(), Json::Str("0.1.0".into())),
                            ]),
                        ),
                        (
                            "instructions".into(),
                            Json::Str("Allowlisted tools in a no-network jail. Every action is pending until verified in the ledger; non-verified results return isError=true.".into()),
                        ),
                    ]),
                )
            }
            "ping" => rpc_result(id, Json::Obj(vec![])),
            "tools/list" if self.ready => rpc_result(
                id,
                Json::Obj(vec![("tools".into(), self.tool_definitions())]),
            ),
            "tools/call" if self.ready => rpc_result(id, self.call_tool(&params)),
            "tools/list" | "tools/call" => rpc_error(
                id,
                -32002,
                "complete MCP initialization before calling tools",
            ),
            _ => rpc_error(id, -32601, "method not found"),
        })
    }

    /// Line-delimited stdio transport (one JSON-RPC message per line).
    pub fn serve_stdio<R: BufRead, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> std::io::Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            if let Some(reply) = self.handle_message(line.trim()) {
                writer.write_all(reply.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        Ok(())
    }
}

fn tool_success(structured: Json) -> Json {
    Json::Obj(vec![
        (
            "content".into(),
            Json::Arr(vec![Json::Obj(vec![
                ("type".into(), Json::Str("text".into())),
                ("text".into(), Json::Str(structured.to_string_compact())),
            ])]),
        ),
        ("structuredContent".into(), structured),
        ("isError".into(), Json::Bool(false)),
    ])
}
fn tool_error(message: &str) -> Json {
    Json::Obj(vec![
        (
            "content".into(),
            Json::Arr(vec![Json::Obj(vec![
                ("type".into(), Json::Str("text".into())),
                ("text".into(), Json::Str(message.into())),
            ])]),
        ),
        ("isError".into(), Json::Bool(true)),
    ])
}

/// In-process MCP client (same protocol surface as stdio).
pub struct McpToolClient {
    server: McpToolServer,
    next_id: u64,
}
impl McpToolClient {
    pub fn new(server: McpToolServer) -> Self {
        McpToolClient { server, next_id: 0 }
    }
    fn request(&mut self, method: &str, params: Json) -> Result<Json, String> {
        self.next_id += 1;
        let msg = Json::Obj(vec![
            ("jsonrpc".into(), Json::Str("2.0".into())),
            ("id".into(), Json::Num(self.next_id as f64)),
            ("method".into(), Json::Str(method.into())),
            ("params".into(), params),
        ])
        .to_string_compact();
        let reply = self
            .server
            .handle_message(&msg)
            .ok_or("no reply from MCP server")?;
        let parsed = parse_json(&reply)?;
        if let Some(err) = parsed.get("error") {
            return Err(format!("MCP error: {}", err.to_string_compact()));
        }
        parsed
            .get("result")
            .cloned()
            .ok_or_else(|| "MCP reply missing result".to_string())
    }
    pub fn initialize(&mut self) -> Result<Json, String> {
        let result = self.request(
            "initialize",
            Json::Obj(vec![(
                "protocolVersion".into(),
                Json::Str(MCP_PROTOCOL_VERSION.into()),
            )]),
        )?;
        let note = Json::Obj(vec![
            ("jsonrpc".into(), Json::Str("2.0".into())),
            (
                "method".into(),
                Json::Str("notifications/initialized".into()),
            ),
        ])
        .to_string_compact();
        let _ = self.server.handle_message(&note);
        Ok(result)
    }
    pub fn list_tools(&mut self) -> Result<Vec<String>, String> {
        let result = self.request("tools/list", Json::Obj(vec![]))?;
        match result.get("tools") {
            Some(Json::Arr(tools)) => Ok(tools
                .iter()
                .filter_map(|t| t.get("name").and_then(Json::as_str).map(|s| s.to_string()))
                .collect()),
            _ => Err("tools/list missing tools".into()),
        }
    }
    pub fn call_tool(&mut self, name: &str, arguments: Json) -> Result<Json, String> {
        self.request(
            "tools/call",
            Json::Obj(vec![
                ("name".into(), Json::Str(name.into())),
                ("arguments".into(), arguments),
            ]),
        )
    }
    pub fn server_mut(&mut self) -> &mut McpToolServer {
        &mut self.server
    }
}

// Keep HashMap import used on all cfgs (ledger index is Vec by design).
#[allow(dead_code)]
fn _unused(_: &HashMap<String, String>) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn sandbox() -> ToolSandbox {
        ToolSandbox::new_temp(SandboxConfig::default()).unwrap()
    }
    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn ledger_is_fail_closed() {
        let mut ledger = Ledger::new();
        let id = ledger.begin("exec", "echo hi");
        assert!(!ledger.is_verified(id));
        assert_eq!(ledger.counts(), (0, 1, 0, 0));
        assert!(ledger.verify(id, "").is_err()); // evidence required
        assert!(ledger.verify(9999, "nope").is_err()); // unknown id
        ledger.verify(id, "exit 0").unwrap();
        assert!(ledger.is_verified(id));
        assert!(ledger.verify(id, "again").is_err()); // no re-resolution
        assert!(ledger.fail(id, "late").is_err());
        let id2 = ledger.begin("exec", "rm x");
        ledger.reject(id2, "not allowlisted").unwrap();
        assert_eq!(ledger.counts(), (1, 0, 0, 1));
    }

    #[test]
    fn allowlisted_exec_runs_in_jail_and_verifies() {
        let mut sb = sandbox();
        if !sb.namespace_available() {
            // Fail-closed default: exec must be rejected, not downgraded.
            let out = sb.exec(&argv(&["echo", "hi"]));
            assert_eq!(out.status, ActionStatus::Rejected);
            return;
        }
        let out = sb.exec(&argv(&["pwd"]));
        assert_eq!(out.status, ActionStatus::Verified);
        assert_eq!(out.isolation, Isolation::Namespace);
        assert_eq!(out.verified_output().unwrap().trim(), "/work");
        let out = sb.exec(&argv(&["echo", "hello-jail"]));
        assert_eq!(out.verified_output().unwrap().trim(), "hello-jail");
        assert!(sb.ledger.is_verified(out.ledger_id));
        // Host filesystem is hidden inside the namespace.
        let out = sb.exec(&argv(&["ls", "."]));
        assert_eq!(out.status, ActionStatus::Verified);
        assert!(!out.stdout.contains("etc"));
    }

    #[test]
    fn escape_attempts_are_refused_and_rejected() {
        let mut sb = sandbox();
        for bad in [
            argv(&["rm", "-rf", "."]),              // not allowlisted
            argv(&["sh", "-c", "echo hi"]),         // no shell
            argv(&["curl", "https://example.com"]), // no network tool
            argv(&["/usr/bin/echo", "hi"]),         // bare name only
            argv(&["cat", "/etc/passwd"]),          // absolute path
            argv(&["cat", "../secret"]),            // traversal
            argv(&["cat", "a/../../secret"]),       // nested traversal
            argv(&["echo", "hi; rm x"]),            // metachar
            argv(&["echo", "$(whoami)"]),           // substitution
            argv(&["cat", "~/secret"]),             // home expansion
        ] {
            let out = sb.exec(&bad);
            assert_eq!(out.status, ActionStatus::Rejected, "argv={bad:?}");
            assert!(out.verified_output().is_none());
            assert_eq!(
                sb.ledger.status(out.ledger_id),
                Some(ActionStatus::Rejected)
            );
        }
        // File-tool escapes.
        assert_eq!(sb.read_file("/etc/passwd").status, ActionStatus::Rejected);
        assert_eq!(sb.read_file("../outside").status, ActionStatus::Rejected);
        assert_eq!(
            sb.write_file("../evil.txt", "x").status,
            ActionStatus::Rejected
        );
        assert_eq!(
            sb.write_file("/tmp/evil.txt", "x").status,
            ActionStatus::Rejected
        );
        let (_, pending, _, rejected) = sb.ledger.counts();
        assert_eq!(pending, 0);
        assert!(rejected >= 14);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_is_refused() {
        let mut sb = sandbox();
        std::os::unix::fs::symlink("/etc", sb.jail().join("link")).unwrap();
        assert_eq!(sb.read_file("link/passwd").status, ActionStatus::Rejected);
        assert_eq!(
            sb.write_file("link/evil", "x").status,
            ActionStatus::Rejected
        );
        assert_eq!(
            sb.exec(&argv(&["cat", "link/passwd"])).status,
            ActionStatus::Rejected
        );
    }

    #[test]
    fn write_read_list_roundtrip_verified() {
        let mut sb = sandbox();
        let out = sb.write_file("notes/a.txt", "keimkern jail note");
        assert_eq!(out.status, ActionStatus::Verified);
        let out = sb.read_file("notes/a.txt");
        assert_eq!(out.verified_output().unwrap(), "keimkern jail note");
        let out = sb.list_files(".");
        assert!(out.verified_output().unwrap().contains("notes/"));
        if sb.namespace_available() {
            let out = sb.exec(&argv(&["cat", "notes/a.txt"]));
            assert_eq!(out.verified_output().unwrap(), "keimkern jail note");
        }
        assert_eq!(sb.read_file("missing.txt").status, ActionStatus::Failed);
    }

    #[test]
    fn timeout_kills_and_fails() {
        let mut config = SandboxConfig::default();
        config.timeout = Duration::from_millis(150);
        let mut sb = ToolSandbox::new_temp(config).unwrap();
        if !sb.namespace_available() {
            return; // fail-closed path covered elsewhere
        }
        let out = sb.exec(&argv(&["sleep", "5"]));
        assert_eq!(out.status, ActionStatus::Failed);
        assert!(out.timed_out);
        assert!(out.elapsed_ms < 3000, "elapsed={}", out.elapsed_ms);
    }

    #[test]
    fn nonzero_exit_is_failed_not_verified() {
        let mut sb = sandbox();
        if !sb.namespace_available() {
            return;
        }
        let out = sb.exec(&argv(&["false"]));
        assert_eq!(out.status, ActionStatus::Failed);
        assert_eq!(out.exit_code, Some(1));
        assert!(out.verified_output().is_none());
    }

    #[test]
    fn output_is_capped() {
        let mut config = SandboxConfig::default();
        config.max_output_bytes = 64;
        let mut sb = ToolSandbox::new_temp(config).unwrap();
        sb.write_file("big.txt", &"x".repeat(5000));
        let out = sb.read_file("big.txt");
        assert_eq!(out.stdout.len(), 64);
        assert!(out.output_truncated);
    }

    #[test]
    fn json_roundtrip() {
        let v = parse_json(r#"{"a":[1,2.5,"x\ny",true,null],"b":{"c":"é😀"}}"#).unwrap();
        let text = v.to_string_compact();
        assert_eq!(parse_json(&text).unwrap(), v);
        assert!(parse_json("{bad").is_err());
        assert!(parse_json("{} extra").is_err());
    }

    #[test]
    fn mcp_in_process_client_server() {
        let mut client = McpToolClient::new(McpToolServer::new(sandbox()));
        // Tools before initialize: refused.
        assert!(client.list_tools().is_err());
        let init = client.initialize().unwrap();
        assert_eq!(
            init.get("protocolVersion").and_then(Json::as_str),
            Some(MCP_PROTOCOL_VERSION)
        );
        let tools = client.list_tools().unwrap();
        assert_eq!(
            tools,
            vec![
                "sandbox_exec",
                "sandbox_read",
                "sandbox_write",
                "sandbox_list",
                "ledger_status"
            ]
        );
        let write = client
            .call_tool(
                "sandbox_write",
                parse_json(r#"{"path":"mcp.txt","contents":"via mcp"}"#).unwrap(),
            )
            .unwrap();
        assert_eq!(write.get("isError"), Some(&Json::Bool(false)));
        let read = client
            .call_tool("sandbox_read", parse_json(r#"{"path":"mcp.txt"}"#).unwrap())
            .unwrap();
        let structured = read.get("structuredContent").unwrap();
        assert_eq!(
            structured.get("status").and_then(Json::as_str),
            Some("verified")
        );
        assert_eq!(
            structured.get("stdout").and_then(Json::as_str),
            Some("via mcp")
        );
        // Escape via MCP: isError true, ledger rejected.
        let bad = client
            .call_tool(
                "sandbox_read",
                parse_json(r#"{"path":"/etc/passwd"}"#).unwrap(),
            )
            .unwrap();
        assert_eq!(bad.get("isError"), Some(&Json::Bool(true)));
        let ledger = client
            .call_tool("ledger_status", Json::Obj(vec![]))
            .unwrap();
        let counts = ledger.get("structuredContent").unwrap();
        assert_eq!(counts.get("verified"), Some(&Json::Num(2.0)));
        assert_eq!(counts.get("rejected"), Some(&Json::Num(1.0)));
        assert_eq!(counts.get("pending"), Some(&Json::Num(0.0)));
    }

    #[test]
    fn mcp_stdio_and_protocol_errors() {
        let mut server = McpToolServer::new(sandbox());
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"nope/nope\"}\n",
            "not json\n",
            "{\"jsonrpc\":\"1.0\",\"id\":4,\"method\":\"ping\"}\n",
        );
        let mut reader = std::io::Cursor::new(input.as_bytes());
        let mut out: Vec<u8> = Vec::new();
        server.serve_stdio(&mut reader, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 5); // notification gets no reply
        assert!(lines[1].contains("sandbox_exec"));
        assert!(lines[2].contains("-32601"));
        assert!(lines[3].contains("-32700"));
        assert!(lines[4].contains("-32600"));
    }
    #[cfg(unix)]
    #[test]
    fn run_bounded_kills_grandchildren_and_does_not_hang_on_pipe() {
        use std::os::unix::process::CommandExt as _;
        // Child spawns a grandchild holding stdout, then waits:
        // timeout must kill the whole group and return promptly
        // (previously join() hung until the grandchild exited).
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "sleep 30 & echo started; wait"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        let child = cmd.spawn().expect("spawn sh");
        let started = Instant::now();
        let bounded = run_bounded(child, Duration::from_millis(300), 4096);
        assert!(bounded.timed_out);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "grandchild pipe hung run_bounded: {:?}",
            started.elapsed()
        );

        // Child exits immediately but a grandchild keeps the pipe
        // open: bounded join returns within the grace window and
        // partial output written before exit is preserved.
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "sleep 3 & echo hi; exit 0"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        let child = cmd.spawn().expect("spawn sh");
        let started = Instant::now();
        let bounded = run_bounded(child, Duration::from_secs(10), 4096);
        assert_eq!(bounded.exit_code, Some(0));
        assert!(!bounded.timed_out);
        assert!(
            bounded.stdout.contains("hi"),
            "partial output lost: {:?}",
            bounded.stdout
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "pipe-holding grandchild hung join: {:?}",
            started.elapsed()
        );
    }

    fn python_sandbox(timeout_ms: u64) -> Option<ToolSandbox> {
        find_python3()?;
        let config = SandboxConfig {
            allowlist: vec!["python3".to_string()],
            timeout: Duration::from_millis(timeout_ms),
            require_namespace: false,
            ..SandboxConfig::default()
        };
        // Force cwd-jail mode: with bubblewrap the pid namespace
        // already bounds grandchildren and /tmp markers are not
        // visible inside; these tests target the shim+sweep path.
        let mut sb = ToolSandbox::new_temp(config).ok()?;
        sb.bwrap = None;
        Some(sb)
    }

    #[cfg(unix)]
    #[test]
    fn setsid_grandchild_is_swept_after_clean_exit() {
        // Candidate spawns a setsid grandchild that would write a
        // marker after 0.8s, then exits 0. The subreaper shim +
        // descendant sweep must kill the grandchild before exec
        // returns, so the marker never appears.
        let Some(mut sb) = python_sandbox(10_000) else {
            eprintln!("tool_sandbox: python3 unavailable, skipping");
            return;
        };
        let marker = std::env::temp_dir().join(format!(
            "keimkern-setsid-marker-{}-{}",
            std::process::id(),
            random_nonce_hex(6)
        ));
        let script = format!(
            "import os, subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.8); open({marker:?}, \\'w\\').write(\\'escaped\\')'], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\nprint('spawned')\n",
            marker = marker.to_string_lossy()
        );
        assert_eq!(sb.write_file("spawn.py", &script).status, ActionStatus::Verified);
        let out = sb.exec(&argv(&["python3", "spawn.py"]));
        assert_eq!(out.status, ActionStatus::Verified, "stderr={}", out.stderr);
        std::thread::sleep(Duration::from_millis(1_400));
        assert!(
            !marker.exists(),
            "setsid grandchild survived the sweep and wrote {marker:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn setsid_grandchild_and_hang_are_contained() {
        // Candidate spawns a setsid grandchild (marker after 0.8s)
        // and then hangs: timeout must fail the action (never
        // verified), return promptly, and sweep the grandchild.
        let Some(mut sb) = python_sandbox(600) else {
            eprintln!("tool_sandbox: python3 unavailable, skipping");
            return;
        };
        let marker = std::env::temp_dir().join(format!(
            "keimkern-setsid-hang-marker-{}-{}",
            std::process::id(),
            random_nonce_hex(6)
        ));
        let script = format!(
            "import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.8); open({marker:?}, \\'w\\').write(\\'escaped\\')'], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\ntime.sleep(30)\n",
            marker = marker.to_string_lossy()
        );
        assert_eq!(sb.write_file("hang.py", &script).status, ActionStatus::Verified);
        let started = Instant::now();
        let out = sb.exec(&argv(&["python3", "hang.py"]));
        assert_eq!(out.status, ActionStatus::Failed);
        assert!(out.timed_out);
        assert!(out.verified_output().is_none());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "hang not contained promptly: {:?}",
            started.elapsed()
        );
        std::thread::sleep(Duration::from_millis(1_200));
        assert!(
            !marker.exists(),
            "setsid grandchild survived timeout sweep and wrote {marker:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn output_flood_is_killed_and_not_verified() {
        let Some(mut sb) = python_sandbox(20_000) else {
            eprintln!("tool_sandbox: python3 unavailable, skipping");
            return;
        };
        let script = "import sys\nchunk = 'x' * 65536\nfor _ in range(2000):\n    sys.stdout.write(chunk)\n    sys.stdout.flush()\n";
        assert_eq!(sb.write_file("flood.py", script).status, ActionStatus::Verified);
        let started = Instant::now();
        let out = sb.exec(&argv(&["python3", "flood.py"]));
        assert_eq!(out.status, ActionStatus::Failed, "stdout len {}", out.stdout.len());
        assert!(out.flood_killed);
        assert!(out.output_truncated);
        assert!(out.stdout.len() <= 64 * 1024);
        assert!(out.verified_output().is_none());
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "flood not contained promptly: {:?}",
            started.elapsed()
        );
    }
}
