//! Repo-level coding agent loop (frontier-gap item 5).
//!
//! A multi-file candidate (full-content replacements, unified-diff
//! patches, deletions) is applied to a **sandbox copy** of the target
//! repository — never to the real repo — and the caller's test command
//! runs there under hard resource limits. On failure, a bounded
//! error-driven repair loop feeds the real test output back to a
//! repair callback (plus small deterministic built-in repairs) and
//! retries from a fresh sandbox copy each iteration, so test side
//! effects never leak between attempts or into the real tree.
//!
//! Execution goes through the verified [`ToolSandbox`] API: argv-only
//! allowlisted command, cleared environment, output cap, hard timeout
//! with kill, and — when bubblewrap is available — a no-network
//! namespace jail with the sandbox copy bound at `/work`. Honest
//! bound: without bubblewrap and with `require_namespace = false`
//! this degrades to cwd-jail + cleared env, which is *not* a kernel
//! sandbox and does not by itself block network syscalls; the
//! isolation actually used is reported on every iteration. With
//! `require_namespace = true` (the default) a missing bubblewrap
//! fails closed as UNVERIFIED instead of running unisolated.
//!
//! Only a candidate whose tests pass is returned as applicable
//! ([`RepoAgentReport::applicable_edits`] is `Some` only then, label
//! `verified-by-execution`). Anything else is a proposal carrying the
//! honest `UNVERIFIED` label. This module deliberately has no
//! apply-to-real-repo function: applying verified edits is the
//! caller's explicit decision. Verified runs produce a
//! [`VerifiedTrace`] the parent can feed to the skill library
//! (`SkillLibrary::learn_from_trace`), sleep consolidation
//! (`MemoryTrace`), or the ChimeraState bus (`record_text_trace`,
//! presented to Titans by the existing bus paths).
//!
//! No safety filters; security guards only (path-escape refusal,
//! size/file caps, symlink skipping, timeout, output caps).

use crate::architecture_additions::{MemoryTrace, SkillLibrary};
use crate::chimera_state::{ChimeraState, Tier};
use crate::tool_sandbox::{ActionStatus, SandboxConfig, ToolSandbox};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static SANDBOX_COUNTER: AtomicU64 = AtomicU64::new(0);

// ------------------------------------------------------------ candidate

#[derive(Clone, Debug, PartialEq)]
pub enum EditKind {
    /// Replace the whole file (creating it if absent).
    Replace(String),
    /// Unified-diff patch for this one file (hunks with context).
    Patch(String),
    /// Delete the file in the sandbox copy.
    Delete,
    /// Replace one parser-backed identifier span, refusing heuristic anchors.
    SymbolReplace(SymbolReplace),
}

#[derive(Clone, Debug, PartialEq)]
pub struct SymbolReplace {
    pub base_hash: u64,
    pub qualified_symbol: String,
    pub expected_start_byte: usize,
    pub expected_end_byte: usize,
    pub replacement: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FileEdit {
    /// Repo-relative path. Absolute paths, `..`, and `.git/` are refused.
    pub path: String,
    pub kind: EditKind,
}
impl FileEdit {
    pub fn replace(path: impl Into<String>, content: impl Into<String>) -> Self {
        FileEdit {
            path: path.into(),
            kind: EditKind::Replace(content.into()),
        }
    }
    pub fn patch(path: impl Into<String>, unified_diff: impl Into<String>) -> Self {
        FileEdit {
            path: path.into(),
            kind: EditKind::Patch(unified_diff.into()),
        }
    }
    pub fn delete(path: impl Into<String>) -> Self {
        FileEdit {
            path: path.into(),
            kind: EditKind::Delete,
        }
    }
    pub fn replace_symbol(path: impl Into<String>, anchor: SymbolReplace) -> Self {
        FileEdit {
            path: path.into(),
            kind: EditKind::SymbolReplace(anchor),
        }
    }
    fn payload_bytes(&self) -> usize {
        match &self.kind {
            EditKind::Replace(s) | EditKind::Patch(s) => s.len(),
            EditKind::SymbolReplace(s) => s.replacement.len(),
            EditKind::Delete => 0,
        }
    }
}

/// A multi-file proposed change set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Candidate {
    pub description: String,
    pub edits: Vec<FileEdit>,
}
impl Candidate {
    pub fn new(description: impl Into<String>, edits: Vec<FileEdit>) -> Self {
        Candidate {
            description: description.into(),
            edits,
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.description.len()
            + self
                .edits
                .iter()
                .map(|e| e.path.len() + e.payload_bytes() + 48)
                .sum::<usize>()
    }
}

#[derive(Clone, Debug)]
pub struct RepoAgentConfig {
    /// Hard per-iteration test-command timeout (kill on expiry).
    pub timeout: Duration,
    /// Total attempts including the first (repair iterations bounded).
    pub max_iterations: usize,
    pub max_output_bytes: usize,
    /// Per-edit payload cap and per-file sandbox write cap.
    pub max_file_bytes: usize,
    pub max_total_edit_bytes: usize,
    pub max_edits: usize,
    /// Sandbox-copy caps for the source repo.
    pub max_repo_files: usize,
    pub max_repo_bytes: u64,
    /// Fail closed when bubblewrap namespace isolation is unavailable.
    pub require_namespace: bool,
    /// Run tests once on the unmodified copy first (baseline record).
    pub run_baseline: bool,
    /// Keep the final sandbox copy on disk for inspection.
    pub keep_sandbox: bool,
}
impl Default for RepoAgentConfig {
    fn default() -> Self {
        RepoAgentConfig {
            timeout: Duration::from_secs(30),
            max_iterations: 4,
            max_output_bytes: 64 * 1024,
            max_file_bytes: 1024 * 1024,
            max_total_edit_bytes: 4 * 1024 * 1024,
            max_edits: 64,
            max_repo_files: 4096,
            max_repo_bytes: 64 * 1024 * 1024,
            require_namespace: true,
            run_baseline: false,
            keep_sandbox: false,
        }
    }
}

// ------------------------------------------------------------ reporting

#[derive(Clone, Debug)]
pub struct IterationRecord {
    pub iteration: usize,
    /// `None` = baseline run on the unmodified copy.
    pub candidate_description: Option<String>,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub passed: bool,
    /// Isolation actually used, e.g. `bwrap-namespace(no-net)`.
    pub isolation: String,
    pub stdout_tail: String,
    pub stderr_tail: String,
    pub elapsed_ms: u128,
    /// Unified diff of this iteration's candidate vs the original repo.
    pub diff: String,
    pub error: String,
}

/// A verified (or honestly unverified) run trace for the parent to
/// feed into the skill library / Titans / consolidation.
#[derive(Clone, Debug)]
pub struct VerifiedTrace {
    pub task: String,
    pub verified: bool,
    pub test_command: Vec<String>,
    pub files_changed: Vec<String>,
    pub diff: String,
    pub iterations: usize,
    pub elapsed_ms: u128,
    /// FNV-1a fingerprint of the source repo file list + sizes.
    pub repo_fingerprint: String,
}
impl VerifiedTrace {
    /// `(name, query, answer)` for `SkillLibrary::learn_from_trace`.
    /// Only meaningful when `verified`; see [`VerifiedTrace::learn_into`].
    pub fn skill_trace(&self) -> (String, String, String) {
        (
            format!("repo-fix: {}", self.task),
            format!("{} [tests: {}]", self.task, self.test_command.join(" ")),
            self.diff.clone(),
        )
    }
    /// Learn into the skill library only if verified by execution.
    pub fn learn_into(&self, library: &mut SkillLibrary) -> bool {
        if !self.verified {
            return false;
        }
        let (name, query, answer) = self.skill_trace();
        library.learn_from_trace(&name, &query, &answer);
        true
    }
    pub fn memory_trace(&self) -> MemoryTrace {
        MemoryTrace {
            query: self.task.clone(),
            answer: self.diff.clone(),
            score: if self.verified { 1.0 } else { 0.0 },
            age_cycles: 0,
        }
    }
    /// Record onto the ChimeraState bus (Titans presentation happens
    /// through the bus's existing trace paths). Verified traces only.
    pub fn publish_to_bus(&self, bus: &mut ChimeraState) -> bool {
        if !self.verified {
            return false;
        }
        bus.record_text_trace(&self.task, &self.diff, Tier::One);
        true
    }
    pub fn resident_bytes(&self) -> usize {
        self.task.len() + self.diff.len() + 256
    }
}

#[derive(Clone, Debug)]
pub struct RepoAgentReport {
    pub verified: bool,
    /// `verified-by-execution` or the honest UNVERIFIED proposal label.
    pub label: &'static str,
    pub iterations: Vec<IterationRecord>,
    pub baseline: Option<IterationRecord>,
    /// Final candidate (the verified one, or the last proposal).
    pub candidate: Candidate,
    /// Unified diff of the final candidate vs the original repo.
    pub diff: String,
    pub trace: VerifiedTrace,
    /// Final sandbox copy path, present only when `keep_sandbox`.
    pub sandbox_path: Option<PathBuf>,
    pub elapsed_ms: u128,
}
impl RepoAgentReport {
    /// The edits, applicable **only** when tests passed in the sandbox.
    /// Unverified proposals return `None` here by construction.
    pub fn applicable_edits(&self) -> Option<&[FileEdit]> {
        if self.verified {
            Some(&self.candidate.edits)
        } else {
            None
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.candidate.resident_bytes()
            + self.diff.len()
            + self.trace.resident_bytes()
            + self
                .iterations
                .iter()
                .map(|i| i.stdout_tail.len() + i.stderr_tail.len() + i.diff.len() + 128)
                .sum::<usize>()
    }
}

/// Everything a repair callback needs: the failing candidate, the real
/// test output, current sandbox contents of edited files, and the repo
/// file list. Returning `None` stops the loop (proposal stays
/// UNVERIFIED).
#[derive(Clone, Debug)]
pub struct RepairContext {
    pub iteration: usize,
    pub candidate: Candidate,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub error: String,
    pub diff_so_far: String,
    /// `(path, current content)` for files the candidate touched
    /// (absent/deleted files omitted), each capped.
    pub edited_files: Vec<(String, String)>,
    pub repo_files: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EvidenceStatus {
    Verified,
    Inferred,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceFile {
    pub path: String,
    pub symbol: Option<String>,
    pub content_hash: Option<String>,
    pub status: EvidenceStatus,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CheckEvidence {
    pub argv: Vec<String>,
    pub outcome: String,
    pub exit_code: Option<i32>,
    pub passed: bool,
    pub evidence_id: Option<String>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceLedger {
    pub commit_sha: Option<String>,
    pub files: Vec<EvidenceFile>,
    pub checks: Vec<CheckEvidence>,
    pub lsp: String,
}
impl EvidenceLedger {
    pub fn for_repo(repo: &Path) -> Self {
        let out = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(repo)
            .output()
            .ok();
        let commit_sha = out
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        Self {
            commit_sha,
            files: Vec::new(),
            checks: Vec::new(),
            lsp: "optional LSP not used; no claim of LSP-backed edits".into(),
        }
    }
    pub fn record_file(
        &mut self,
        repo: &Path,
        path: &str,
        symbol: Option<String>,
        status: EvidenceStatus,
    ) {
        let content_hash = std::fs::read(repo.join(path))
            .ok()
            .map(|b| format!("fnv1a:{:016x}", crate::lowram_coding::hash64(&b)));
        self.files.push(EvidenceFile {
            path: path.into(),
            symbol,
            content_hash,
            status,
        });
    }
    pub fn record_check(&mut self, argv: &[String], record: &IterationRecord) {
        let outcome = if record.timed_out {
            "timed out"
        } else if record.isolation == "none(rejected)" {
            "rejected"
        } else if record.passed {
            "passed"
        } else {
            "failed"
        };
        self.checks.push(CheckEvidence {
            argv: argv.to_vec(),
            outcome: outcome.into(),
            exit_code: record.exit_code,
            passed: record.passed,
            evidence_id: None,
        });
    }
    /// Records an ACP check only when the command is a recognized verification command and its
    /// completed tool output contains an explicit success marker. Assistant prose is not input.
    pub fn record_acp_check(
        &mut self,
        argv: &[String],
        evidence_id: &str,
        tool_completed: bool,
        output: &str,
    ) -> bool {
        if !tool_completed || evidence_id.trim().is_empty() || argv.is_empty() {
            return false;
        }
        let command = argv.join(" ");
        let lower_command = command.to_ascii_lowercase();
        let lower_output = output.to_ascii_lowercase();
        let recognized = [
            "cargo test",
            "cargo nextest",
            "cargo check",
            "cargo clippy",
            "cargo fmt",
            "rustfmt --check",
            "pytest",
            "python -m pytest",
            "npm test",
            "pnpm test",
            "yarn test",
            "go test",
            "make test",
            "git diff --check",
        ]
        .iter()
        .any(|needle| lower_command.contains(needle));
        let failed = [
            "test result: failed",
            "tests failed",
            "error:",
            "error[e",
            "non-zero exit",
            "exit code: 1",
            "exit status: 1",
        ]
        .iter()
        .any(|needle| lower_output.contains(needle));
        let success_marker = if lower_output.contains("test result: ok") {
            Some("test result: ok")
        } else if lower_output.contains("all tests passed") || lower_output.contains("tests passed")
        {
            Some("tests passed")
        } else if lower_output.contains("finished `dev` profile")
            || lower_output.contains("finished `release` profile")
        {
            Some("cargo finished profile")
        } else if [
            "exit code: 0",
            "exit status: 0",
            "exited with code 0",
            "process exited successfully",
            "command succeeded",
        ]
        .iter()
        .any(|needle| lower_output.contains(needle))
        {
            Some("explicit zero-exit result")
        } else {
            None
        };
        if !recognized || failed || success_marker.is_none() {
            return false;
        }
        self.checks.push(CheckEvidence {
            argv: argv.to_vec(),
            outcome: format!(
                "ACP tool output explicitly reported {}",
                success_marker.unwrap()
            ),
            exit_code: Some(0),
            passed: true,
            evidence_id: Some(evidence_id.to_owned()),
        });
        true
    }
}
#[derive(Clone, Debug)]
pub struct ReproductionPlan {
    pub baseline_argv: Vec<String>,
    pub expected_failure_marker: String,
    pub minimal_repro_argv: Vec<String>,
    pub affected_test_argv: Vec<Vec<String>>,
    pub broader_argv: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct ReproductionReport {
    pub verified: bool,
    pub reason: String,
    pub ledger: EvidenceLedger,
    pub stages: Vec<(String, RepoAgentReport)>,
}

/// First require a baseline failure containing the explicit marker; then run the
/// minimal repro, caller-selected affected tests, and broader checks in that order.
pub fn verify_reproduction_first(
    repo: &Path,
    candidate: Candidate,
    plan: &ReproductionPlan,
    config: &RepoAgentConfig,
) -> ReproductionReport {
    let mut ledger = EvidenceLedger::for_repo(repo);
    let mut stages = Vec::new();
    let baseline = verify_candidate(repo, Candidate::default(), &plan.baseline_argv, config);
    let rec = baseline.iterations.first();
    let matches = rec
        .map(|r| {
            !r.passed
                && (r.stdout_tail.contains(&plan.expected_failure_marker)
                    || r.stderr_tail.contains(&plan.expected_failure_marker))
        })
        .unwrap_or(false);
    if let Some(r) = rec {
        ledger.record_check(&plan.baseline_argv, r);
    }
    if plan.expected_failure_marker.is_empty() || !matches {
        return ReproductionReport {
            verified: false,
            reason: "baseline did not fail with the explicit expected marker".into(),
            ledger,
            stages,
        };
    }
    for (name, argv) in std::iter::once(("minimal-repro", &plan.minimal_repro_argv))
        .chain(plan.affected_test_argv.iter().map(|a| ("affected-test", a)))
        .chain(std::iter::once(("broader", &plan.broader_argv)))
    {
        let report = verify_candidate(repo, candidate.clone(), argv, config);
        if let Some(r) = report.iterations.first() {
            ledger.record_check(argv, r);
        }
        let ok = report.verified;
        stages.push((name.into(), report));
        if !ok {
            return ReproductionReport {
                verified: false,
                reason: format!("{name} check failed; later stages were not run"),
                ledger,
                stages,
            };
        }
    }
    ReproductionReport {
        verified: true,
        reason: "baseline marker reproduced; minimal, selected and broader checks passed".into(),
        ledger,
        stages,
    }
}

// ------------------------------------------------------------ main loop

/// Verify a candidate with no repair attempts.
pub fn verify_candidate(
    repo: &Path,
    candidate: Candidate,
    test_argv: &[String],
    config: &RepoAgentConfig,
) -> RepoAgentReport {
    let mut cfg = config.clone();
    cfg.max_iterations = 1;
    run_repo_agent(repo, candidate, test_argv, &cfg, |_| None)
}

/// Verify with the deterministic built-in repairs only.
pub fn run_with_builtin_repair(
    repo: &Path,
    candidate: Candidate,
    test_argv: &[String],
    config: &RepoAgentConfig,
) -> RepoAgentReport {
    run_repo_agent(repo, candidate, test_argv, config, |ctx| {
        builtin_repair(ctx)
    })
}

/// Full loop: sandbox copy -> apply -> bounded test run -> on failure,
/// `repair` proposes the next candidate -> fresh sandbox copy, until
/// tests pass or `max_iterations` attempts are exhausted. The real
/// repo is only ever read.
pub fn run_repo_agent<F: FnMut(&RepairContext) -> Option<Candidate>>(
    repo: &Path,
    candidate: Candidate,
    test_argv: &[String],
    config: &RepoAgentConfig,
    mut repair: F,
) -> RepoAgentReport {
    let started = Instant::now();
    let max_iterations = config.max_iterations.max(1);
    let fingerprint = repo_fingerprint(repo, config);
    let repo_files = list_repo_files(repo, config);
    let mut iterations: Vec<IterationRecord> = Vec::new();
    let mut baseline: Option<IterationRecord> = None;
    let mut current = candidate;
    let mut verified = false;
    let mut final_diff = String::new();
    let mut sandbox_path: Option<PathBuf> = None;

    if let Err(e) = validate_test_program(test_argv)
        .and_then(|()| validate_candidate(&current, config, test_argv))
    {
        iterations.push(rejected_record(1, Some(current.description.clone()), e));
        return finish(
            false,
            iterations,
            baseline,
            current,
            String::new(),
            test_argv,
            fingerprint,
            None,
            started,
        );
    }
    if test_argv.is_empty() {
        iterations.push(rejected_record(
            1,
            Some(current.description.clone()),
            "empty test command".into(),
        ));
        return finish(
            false,
            iterations,
            baseline,
            current,
            String::new(),
            test_argv,
            fingerprint,
            None,
            started,
        );
    }

    if config.run_baseline {
        let empty = Candidate::default();
        let (record, _, path) = run_once(repo, &empty, test_argv, config, 0, true);
        baseline = Some(record);
        if let Some(p) = path {
            let _ = std::fs::remove_dir_all(p);
        }
    }

    for iteration in 1..=max_iterations {
        let (mut record, edited_files, path) =
            run_once(repo, &current, test_argv, config, iteration, false);
        final_diff = record.diff.clone();
        // An empty / no-op candidate on an already-green (or
        // un-baselined) repo proves nothing: verification requires a
        // real diff, or a failing baseline that now passes.
        if record.passed
            && record.diff.trim().is_empty()
            && !baseline.as_ref().map(|b| !b.passed).unwrap_or(false)
        {
            record.passed = false;
            record.error =
                "empty/no-op candidate (no diff) on a repo with no failing baseline; not verified"
                    .into();
        }
        let passed = record.passed;
        let rejected = record.isolation == "none(rejected)" && !record.error.is_empty();
        let ctx = RepairContext {
            iteration,
            candidate: current.clone(),
            exit_code: record.exit_code,
            timed_out: record.timed_out,
            stdout: record.stdout_tail.clone(),
            stderr: record.stderr_tail.clone(),
            error: record.error.clone(),
            diff_so_far: record.diff.clone(),
            edited_files,
            repo_files: repo_files.clone(),
        };
        iterations.push(record);
        if config.keep_sandbox {
            if let Some(old) = sandbox_path.take() {
                let _ = std::fs::remove_dir_all(old);
            }
            sandbox_path = path;
        } else if let Some(p) = path {
            let _ = std::fs::remove_dir_all(p);
        }
        if passed {
            verified = true;
            break;
        }
        // A rejected command/edit cannot be repaired by new content.
        if rejected || iteration == max_iterations {
            break;
        }
        match repair(&ctx) {
            Some(next) => {
                if let Err(e) = validate_candidate(&next, config, test_argv) {
                    iterations.push(rejected_record(
                        iteration + 1,
                        Some(next.description.clone()),
                        format!("repair candidate rejected: {e}"),
                    ));
                    current = next;
                    break;
                }
                current = next;
            }
            None => break,
        }
    }

    finish(
        verified,
        iterations,
        baseline,
        current,
        final_diff,
        test_argv,
        fingerprint,
        sandbox_path,
        started,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish(
    verified: bool,
    iterations: Vec<IterationRecord>,
    baseline: Option<IterationRecord>,
    candidate: Candidate,
    diff: String,
    test_argv: &[String],
    fingerprint: String,
    sandbox_path: Option<PathBuf>,
    started: Instant,
) -> RepoAgentReport {
    let elapsed_ms = started.elapsed().as_millis();
    let trace = VerifiedTrace {
        task: candidate.description.clone(),
        verified,
        test_command: test_argv.to_vec(),
        files_changed: candidate.edits.iter().map(|e| e.path.clone()).collect(),
        diff: diff.clone(),
        iterations: iterations.len(),
        elapsed_ms,
        repo_fingerprint: fingerprint,
    };
    RepoAgentReport {
        verified,
        label: if verified {
            "verified-by-execution"
        } else {
            "UNVERIFIED proposal (sandbox tests did not pass; not applicable)"
        },
        iterations,
        baseline,
        candidate,
        diff,
        trace,
        sandbox_path,
        elapsed_ms,
    }
}

fn rejected_record(
    iteration: usize,
    description: Option<String>,
    error: String,
) -> IterationRecord {
    IterationRecord {
        iteration,
        candidate_description: description,
        exit_code: None,
        timed_out: false,
        passed: false,
        isolation: "none(rejected)".into(),
        stdout_tail: String::new(),
        stderr_tail: String::new(),
        elapsed_ms: 0,
        diff: String::new(),
        error,
    }
}

/// One attempt: fresh sandbox copy, apply edits, run tests bounded.
/// Returns the record, edited-file contents (for repair), and the
/// sandbox path (caller deletes or keeps).
fn run_once(
    repo: &Path,
    candidate: &Candidate,
    test_argv: &[String],
    config: &RepoAgentConfig,
    iteration: usize,
    is_baseline: bool,
) -> (IterationRecord, Vec<(String, String)>, Option<PathBuf>) {
    let started = Instant::now();
    let description = if is_baseline {
        None
    } else {
        Some(candidate.description.clone())
    };
    let fail = |error: String, path: Option<PathBuf>| {
        let mut record = rejected_record(iteration, description.clone(), error);
        record.elapsed_ms = started.elapsed().as_millis();
        (record, Vec::new(), path)
    };

    let sandbox_dir = match make_sandbox_dir() {
        Ok(d) => d,
        Err(e) => return fail(e, None),
    };
    if let Err(e) = copy_repo(repo, &sandbox_dir, config) {
        return fail(format!("sandbox copy failed: {e}"), Some(sandbox_dir));
    }
    // Original contents of edited files, for the unified diff.
    let mut originals: BTreeMap<String, Option<String>> = BTreeMap::new();
    for edit in &candidate.edits {
        originals
            .entry(edit.path.clone())
            .or_insert_with(|| std::fs::read_to_string(repo.join(&edit.path)).ok());
    }

    if let Err(e) = validate_test_program(test_argv) {
        return fail(e, Some(sandbox_dir));
    }
    // Bare program name only (validate_test_program refused any
    // path); never rewrite argv0 to its basename, which would let
    // e.g. ./evil/python3 masquerade as the allowlisted python3.
    let program = test_argv[0].clone();
    let mut sandbox = match ToolSandbox::with_jail(
        sandbox_dir.clone(),
        SandboxConfig {
            allowlist: vec![program.clone()],
            timeout: config.timeout,
            max_output_bytes: config.max_output_bytes,
            max_write_bytes: config.max_file_bytes,
            require_namespace: config.require_namespace,
        },
    ) {
        Ok(s) => s,
        Err(e) => return fail(format!("sandbox jail failed: {e}"), Some(sandbox_dir)),
    };

    // Apply edits inside the jail only.
    for edit in &candidate.edits {
        let applied = apply_edit(&mut sandbox, edit, config);
        if let Err(e) = applied {
            let mut record = rejected_record(
                iteration,
                description,
                format!("apply {} failed: {e}", edit.path),
            );
            record.elapsed_ms = started.elapsed().as_millis();
            // Apply failures are content-repairable (e.g. stale patch
            // context), unlike a rejected test command.
            record.isolation = "not-run(apply-failed)".into();
            record.diff = candidate_diff(&originals, &sandbox_dir, candidate);
            return (record, Vec::new(), Some(sandbox_dir));
        }
    }

    let diff = candidate_diff(&originals, &sandbox_dir, candidate);
    let edited_files: Vec<(String, String)> = candidate
        .edits
        .iter()
        .filter_map(|e| {
            std::fs::read_to_string(sandbox_dir.join(&e.path))
                .ok()
                .map(|content| {
                    (
                        e.path.clone(),
                        content.chars().take(config.max_file_bytes).collect(),
                    )
                })
        })
        .collect();

    let mut argv: Vec<String> = Vec::with_capacity(test_argv.len());
    argv.push(program);
    argv.extend(test_argv[1..].iter().cloned());
    let outcome = sandbox.exec(&argv);
    let passed = outcome.status == ActionStatus::Verified && !outcome.timed_out;
    let error = if passed {
        String::new()
    } else if outcome.timed_out {
        format!(
            "test command timed out after {:?} (contained)",
            config.timeout
        )
    } else if outcome.status == ActionStatus::Rejected {
        outcome.stderr.clone()
    } else {
        format!("tests failed with exit code {:?}", outcome.exit_code)
    };
    let record = IterationRecord {
        iteration,
        candidate_description: description,
        exit_code: outcome.exit_code,
        timed_out: outcome.timed_out,
        passed,
        isolation: outcome.isolation.name().to_string(),
        stdout_tail: tail(&outcome.stdout, 4096),
        stderr_tail: tail(&outcome.stderr, 4096),
        elapsed_ms: started.elapsed().as_millis(),
        diff,
        error,
    };
    (record, edited_files, Some(sandbox_dir))
}

fn tail(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        s.chars().skip(count - max_chars).collect()
    }
}

// ------------------------------------------------------------ validation

/// Test program must be a bare, non-shell name. The sandbox
/// allowlist is derived from this argv, so a path argv0 (which the
/// candidate could plant in the repo) or a shell interpreter
/// (arbitrary command execution) must never become allowlisted.
fn validate_test_program(test_argv: &[String]) -> Result<(), String> {
    let Some(program) = test_argv.first() else {
        return Err("empty test command".into());
    };
    if program.is_empty()
        || program.contains('/')
        || program.contains('\\')
        || program.contains('\0')
    {
        return Err(format!(
            "test program must be a bare name, not a path: {program:?}"
        ));
    }
    let stem = program
        .strip_suffix(".exe")
        .or_else(|| program.strip_suffix(".EXE"))
        .unwrap_or(program)
        .to_ascii_lowercase();
    const SHELLS: &[&str] = &[
        "sh",
        "bash",
        "dash",
        "zsh",
        "fish",
        "ksh",
        "csh",
        "tcsh",
        "cmd",
        "powershell",
        "pwsh",
    ];
    if SHELLS.contains(&stem.as_str()) {
        return Err(format!(
            "shell interpreter refused as test program: {program:?}"
        ));
    }
    Ok(())
}

/// Normalise a repo-relative path for protected-path comparison.
fn normalize_rel(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/").to_ascii_lowercase()
}

/// Paths a candidate must never modify if the run is to verify:
/// test files/dirs, conftest, test-runner config, and any script
/// path named in the test argv itself. Editing the tests to pass
/// is not a fix.
fn is_protected_path(path: &str, test_argv: &[String]) -> bool {
    let norm = normalize_rel(path);
    if norm.is_empty() {
        return false;
    }
    // Script paths named in argv (e.g. `python3 tests/run.py`,
    // `pytest -q tests/test_calc.py`, `--config=pytest.ini`).
    for arg in test_argv.iter().skip(1) {
        let value = arg.rsplit('=').next().unwrap_or(arg);
        if value.contains('/') || value.contains('\\') || value.contains('.') {
            if normalize_rel(value) == norm {
                return true;
            }
        }
    }
    let parts: Vec<&str> = norm.split('/').collect();
    const TEST_DIRS: &[&str] = &["tests", "test", "__tests__", "testing", "spec", "specs"];
    if parts[..parts.len().saturating_sub(1)]
        .iter()
        .any(|d| TEST_DIRS.contains(d))
    {
        return true;
    }
    let file = parts[parts.len() - 1];
    if matches!(
        file,
        "conftest.py"
            | "pytest.ini"
            | "tox.ini"
            | ".coveragerc"
            | "setup.cfg"
            | "jest.config.js"
            | "jest.config.ts"
            | "vitest.config.js"
            | "vitest.config.ts"
    ) {
        return true;
    }
    let stem = file.split('.').next().unwrap_or(file);
    stem.starts_with("test_")
        || stem.starts_with("test-")
        || stem.ends_with("_test")
        || stem.ends_with("-test")
        || stem.ends_with("_spec")
        || stem.starts_with("spec_")
        || file.contains(".test.")
        || file.contains(".spec.")
        || stem == "test"
        || stem == "tests"
}

fn validate_candidate(
    candidate: &Candidate,
    config: &RepoAgentConfig,
    test_argv: &[String],
) -> Result<(), String> {
    if candidate.edits.len() > config.max_edits {
        return Err(format!(
            "candidate has {} edits, cap is {}",
            candidate.edits.len(),
            config.max_edits
        ));
    }
    let mut total = 0usize;
    let mut seen: Vec<&str> = Vec::new();
    for edit in &candidate.edits {
        validate_rel_path(&edit.path)?;
        if is_protected_path(&edit.path, test_argv) {
            return Err(format!(
                "candidate modifies protected test path {}; editing tests/conftest/test script cannot verify",
                edit.path
            ));
        }
        if seen.contains(&edit.path.as_str()) {
            return Err(format!("duplicate edit for {}", edit.path));
        }
        seen.push(&edit.path);
        if edit.payload_bytes() > config.max_file_bytes {
            return Err(format!(
                "edit {} payload {} bytes over per-file cap {}",
                edit.path,
                edit.payload_bytes(),
                config.max_file_bytes
            ));
        }
        total = total.saturating_add(edit.payload_bytes());
    }
    if total > config.max_total_edit_bytes {
        return Err(format!(
            "candidate payload {total} bytes over cap {}",
            config.max_total_edit_bytes
        ));
    }
    Ok(())
}

fn validate_rel_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.len() > 1024 || path.contains('\0') {
        return Err(format!("invalid edit path {path:?}"));
    }
    let p = Path::new(path);
    for comp in p.components() {
        match comp {
            Component::Normal(part) => {
                if part == ".git" {
                    return Err(format!("edit path {path:?} touches .git"));
                }
            }
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(format!("edit path {path:?} escapes the repo (..)"));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!("edit path {path:?} is absolute"));
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------ sandbox fs

fn make_sandbox_dir() -> Result<PathBuf, String> {
    // O_EXCL creation (create_dir, never create_dir_all): a
    // pre-planted dir/symlink at a guessed path fails instead of
    // being adopted; retry with a fresh counter/nanos name.
    for _ in 0..64 {
        let n = SANDBOX_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "keimkern-repo-agent-{}-{nanos}-{n}",
            std::process::id()
        ));
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
                }
                return Ok(dir);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create sandbox dir: {e}")),
        }
    }
    Err("create sandbox dir: could not find a unique name".into())
}

const SKIP_DIRS: &[&str] = &[".git", "target", "__pycache__", "node_modules", ".venv"];

fn copy_repo(repo: &Path, dest: &Path, config: &RepoAgentConfig) -> Result<(), String> {
    if !repo.is_dir() {
        return Err(format!("repo {} is not a directory", repo.display()));
    }
    let mut files = 0usize;
    let mut bytes = 0u64;
    let mut dirs = 0usize;
    copy_dir(repo, dest, config, &mut files, &mut bytes, &mut dirs, 0)
}

/// Depth / directory-count caps for the sandbox copy, so a deeply
/// nested or dir-spammed repo cannot exhaust stack/inodes before
/// the file/byte caps trip.
const MAX_COPY_DEPTH: usize = 32;
const MAX_COPY_DIRS: usize = 8192;

fn copy_dir(
    src: &Path,
    dest: &Path,
    config: &RepoAgentConfig,
    files: &mut usize,
    bytes: &mut u64,
    dirs: &mut usize,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_COPY_DEPTH {
        return Err(format!(
            "repo exceeds {MAX_COPY_DEPTH} directory depth cap for sandbox copy"
        ));
    }
    let entries = std::fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let file_type = entry.file_type().map_err(|e| e.to_string())?;
        // Symlinks are skipped, never followed out of the repo.
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let src_path = entry.path();
        let dest_path = dest.join(&name);
        if file_type.is_dir() {
            if SKIP_DIRS.iter().any(|d| name == *d) {
                continue;
            }
            *dirs += 1;
            if *dirs > MAX_COPY_DIRS {
                return Err(format!(
                    "repo exceeds {MAX_COPY_DIRS} directory cap for sandbox copy"
                ));
            }
            std::fs::create_dir_all(&dest_path)
                .map_err(|e| format!("mkdir {}: {e}", dest_path.display()))?;
            copy_dir(&src_path, &dest_path, config, files, bytes, dirs, depth + 1)?;
        } else if file_type.is_file() {
            *files += 1;
            if *files > config.max_repo_files {
                return Err(format!(
                    "repo exceeds {} file cap for sandbox copy",
                    config.max_repo_files
                ));
            }
            let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
            *bytes = bytes.saturating_add(len);
            if *bytes > config.max_repo_bytes {
                return Err(format!(
                    "repo exceeds {} byte cap for sandbox copy",
                    config.max_repo_bytes
                ));
            }
            std::fs::copy(&src_path, &dest_path)
                .map_err(|e| format!("copy {}: {e}", src_path.display()))?;
        }
    }
    Ok(())
}

fn list_repo_files(repo: &Path, config: &RepoAgentConfig) -> Vec<String> {
    fn walk(dir: &Path, base: &Path, out: &mut Vec<String>, cap: usize, depth: usize) {
        if out.len() >= cap || depth > MAX_COPY_DEPTH {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            if out.len() >= cap {
                return;
            }
            let Ok(ft) = path.symlink_metadata().map(|m| m.file_type()) else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                let name = path.file_name().unwrap_or_default();
                if SKIP_DIRS.iter().any(|d| name == *d) {
                    continue;
                }
                walk(&path, base, out, cap, depth + 1);
            } else if ft.is_file() {
                if let Ok(rel) = path.strip_prefix(base) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(repo, repo, &mut out, config.max_repo_files, 0);
    out
}

fn repo_fingerprint(repo: &Path, config: &RepoAgentConfig) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for rel in list_repo_files(repo, config) {
        let len = std::fs::metadata(repo.join(&rel))
            .map(|m| m.len())
            .unwrap_or(0);
        for b in rel.bytes().chain(len.to_le_bytes()) {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("fnv1a:{hash:016x}")
}

fn apply_edit(
    sandbox: &mut ToolSandbox,
    edit: &FileEdit,
    config: &RepoAgentConfig,
) -> Result<(), String> {
    match &edit.kind {
        EditKind::Replace(content) => {
            let outcome = sandbox.write_file(&edit.path, content);
            if outcome.status == ActionStatus::Verified {
                Ok(())
            } else {
                Err(outcome.stderr)
            }
        }
        EditKind::Delete => {
            let path = sandbox.resolve_in_jail(&edit.path)?;
            match std::fs::remove_file(&path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    Err("delete target does not exist".into())
                }
                Err(e) => Err(e.to_string()),
            }
        }
        EditKind::Patch(patch) => {
            let path = sandbox.resolve_in_jail(&edit.path)?;
            let original = std::fs::read_to_string(&path)
                .map_err(|e| format!("patch target unreadable: {e}"))?;
            if original.len() > config.max_file_bytes {
                return Err("patch target over per-file cap".into());
            }
            let patched = apply_unified_patch(&original, patch)?;
            let outcome = sandbox.write_file(&edit.path, &patched);
            if outcome.status == ActionStatus::Verified {
                Ok(())
            } else {
                Err(outcome.stderr)
            }
        }
        EditKind::SymbolReplace(anchor) => {
            let path = sandbox.resolve_in_jail(&edit.path)?;
            let original = std::fs::read_to_string(&path)
                .map_err(|e| format!("symbol anchor target unreadable: {e}"))?;
            let updated = apply_symbol_replace(&edit.path, &original, anchor)?;
            let outcome = sandbox.write_file(&edit.path, &updated);
            if outcome.status == ActionStatus::Verified {
                Ok(())
            } else {
                Err(outcome.stderr)
            }
        }
    }
}

/// Apply an identifier-only edit with an exact parser-produced span.
/// Heuristic fallback, stale hashes, ambiguous symbols and malformed syntax fail closed.
pub fn apply_symbol_replace(
    path: &str,
    source: &str,
    edit: &SymbolReplace,
) -> Result<String, String> {
    use crate::lowram_coding::{extract_symbol_defs, hash64};
    if hash64(source.as_bytes()) != edit.base_hash {
        return Err("stale base-file hash".into());
    }
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    let lang = match ext {
        "rs" => "rust",
        "py" => "python",
        "ts" | "tsx" => "typescript",
        "js" | "jsx" => "javascript",
        "go" => "go",
        "c" | "h" => "c",
        "cpp" | "hpp" | "cc" | "hh" => "cpp",
        "java" => "java",
        _ => "text",
    };
    let (defs, parser) = extract_symbol_defs(source, lang, ext);
    if parser == "heuristic" {
        return Err("symbol anchor requires a real AST parser; heuristic fallback refused".into());
    }
    let matches: Vec<_> = defs
        .iter()
        .filter(|d| {
            d.qualified() == edit.qualified_symbol
                && d.start_byte == edit.expected_start_byte
                && d.end_byte == edit.expected_end_byte
        })
        .collect();
    if matches.len() != 1 {
        return Err(format!(
            "symbol anchor is stale or ambiguous ({} exact matches)",
            matches.len()
        ));
    }
    let d = matches[0];
    if d.end_byte <= d.start_byte
        || d.end_byte > source.len()
        || !source.is_char_boundary(d.start_byte)
        || !source.is_char_boundary(d.end_byte)
        || source.get(d.start_byte..d.end_byte) != Some(d.name.as_str())
    {
        return Err("parser span is not an exact identifier span".into());
    }
    if edit.replacement.is_empty()
        || !edit.replacement.chars().enumerate().all(|(i, c)| {
            if i == 0 {
                c == '_' || c.is_alphabetic()
            } else {
                c == '_' || c.is_alphanumeric()
            }
        })
    {
        return Err("replacement must be a plain identifier".into());
    }
    let mut result = source.to_owned();
    result.replace_range(d.start_byte..d.end_byte, &edit.replacement);
    let (reparsed, parser_after) = extract_symbol_defs(&result, lang, ext);
    if parser_after == "heuristic"
        || !reparsed
            .iter()
            .any(|x| x.start_byte == d.start_byte && x.name == edit.replacement)
    {
        return Err("replacement did not yield the expected AST-backed symbol".into());
    }
    Ok(result)
}

// ------------------------------------------------------------ diff/patch

fn candidate_diff(
    originals: &BTreeMap<String, Option<String>>,
    sandbox_dir: &Path,
    candidate: &Candidate,
) -> String {
    let mut out = String::new();
    for edit in &candidate.edits {
        let original = originals.get(&edit.path).cloned().flatten();
        let current = std::fs::read_to_string(sandbox_dir.join(&edit.path)).ok();
        out.push_str(&unified_diff(
            &edit.path,
            original.as_deref(),
            current.as_deref(),
        ));
    }
    out
}

/// Unified diff with 3 context lines (LCS line diff; whole-file hunk
/// fallback for very large files to stay low-RAM).
pub fn unified_diff(path: &str, original: Option<&str>, current: Option<&str>) -> String {
    if original == current {
        return String::new();
    }
    let a: Vec<&str> = original.map(|s| s.lines().collect()).unwrap_or_default();
    let b: Vec<&str> = current.map(|s| s.lines().collect()).unwrap_or_default();
    let mut out = String::new();
    out.push_str(&format!(
        "--- {}\n+++ {}\n",
        if original.is_some() {
            format!("a/{path}")
        } else {
            "/dev/null".to_string()
        },
        if current.is_some() {
            format!("b/{path}")
        } else {
            "/dev/null".to_string()
        }
    ));
    // ops: (tag, a_index, b_index) tag in {' ', '-', '+'}
    let ops = diff_ops(&a, &b);
    const CONTEXT: usize = 3;
    let mut i = 0usize;
    while i < ops.len() {
        // Skip leading context beyond CONTEXT before a change.
        let mut first_change = i;
        while first_change < ops.len() && ops[first_change].0 == ' ' {
            first_change += 1;
        }
        if first_change == ops.len() {
            break;
        }
        let hunk_start = first_change.saturating_sub(CONTEXT).max(i);
        // Extend until CONTEXT unchanged lines after the last change.
        let mut hunk_end = first_change;
        let mut trailing_context = 0usize;
        while hunk_end < ops.len() {
            if ops[hunk_end].0 == ' ' {
                trailing_context += 1;
                if trailing_context > CONTEXT {
                    break;
                }
            } else {
                trailing_context = 0;
            }
            hunk_end += 1;
        }
        let hunk = &ops[hunk_start..hunk_end];
        let a_start = hunk.iter().find(|op| op.0 != '+').map(|op| op.1 + 1);
        let b_start = hunk.iter().find(|op| op.0 != '-').map(|op| op.2 + 1);
        let a_count = hunk.iter().filter(|op| op.0 != '+').count();
        let b_count = hunk.iter().filter(|op| op.0 != '-').count();
        out.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            a_start.unwrap_or(0),
            a_count,
            b_start.unwrap_or(0),
            b_count
        ));
        for (tag, ai, bi) in hunk {
            match tag {
                ' ' => out.push_str(&format!(" {}\n", a[*ai])),
                '-' => out.push_str(&format!("-{}\n", a[*ai])),
                _ => out.push_str(&format!("+{}\n", b[*bi])),
            }
        }
        i = hunk_end;
    }
    out
}

fn diff_ops(a: &[&str], b: &[&str]) -> Vec<(char, usize, usize)> {
    // DP LCS is O(n*m); cap it and fall back to replace-all beyond.
    if a.len().saturating_mul(b.len()) > 4_000_000 {
        let mut ops: Vec<(char, usize, usize)> =
            a.iter().enumerate().map(|(i, _)| ('-', i, 0)).collect();
        ops.extend(b.iter().enumerate().map(|(j, _)| ('+', 0, j)));
        return ops;
    }
    let (n, m) = (a.len(), b.len());
    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let mut ops = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if a[i] == b[j] {
            ops.push((' ', i, j));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            ops.push(('-', i, j));
            i += 1;
        } else {
            ops.push(('+', i, j));
            j += 1;
        }
    }
    while i < n {
        ops.push(('-', i, j));
        i += 1;
    }
    while j < m {
        ops.push(('+', i, j));
        j += 1;
    }
    ops
}

/// Apply a unified-diff patch (one file) to `original`. Context must
/// match exactly; hunks may land at an offset from their stated line
/// (searched). Fail-closed on any mismatch.
pub fn apply_unified_patch(original: &str, patch: &str) -> Result<String, String> {
    let mut lines: Vec<String> = original.lines().map(|s| s.to_string()).collect();
    let had_trailing_newline = original.ends_with('\n') || original.is_empty();
    let patch_lines: Vec<&str> = patch.lines().collect();
    let mut i = 0usize;
    let mut hunks_applied = 0usize;
    let mut offset: i64 = 0;
    while i < patch_lines.len() {
        let line = patch_lines[i];
        if !line.starts_with("@@") {
            i += 1;
            continue;
        }
        let (a_start, _a_count) = parse_hunk_header(line)?;
        i += 1;
        let mut old_block: Vec<String> = Vec::new();
        let mut new_block: Vec<String> = Vec::new();
        while i < patch_lines.len() && !patch_lines[i].starts_with("@@") {
            let l = patch_lines[i];
            if l.starts_with("---") || l.starts_with("+++") {
                break;
            }
            match l.chars().next() {
                Some(' ') => {
                    old_block.push(l[1..].to_string());
                    new_block.push(l[1..].to_string());
                }
                Some('-') => old_block.push(l[1..].to_string()),
                Some('+') => new_block.push(l[1..].to_string()),
                Some('\\') => {} // "\ No newline at end of file"
                None => {
                    // Blank line in a patch is a context empty line in
                    // some producers; treat as context "".
                    old_block.push(String::new());
                    new_block.push(String::new());
                }
                _ => break,
            }
            i += 1;
        }
        if old_block.is_empty() && new_block.is_empty() {
            return Err("patch hunk is empty".into());
        }
        let expected = (a_start as i64 - 1 + offset).max(0) as usize;
        let pos = find_block(&lines, &old_block, expected)
            .ok_or_else(|| format!("patch context does not match near line {a_start}"))?;
        offset += new_block.len() as i64 - old_block.len() as i64;
        lines.splice(pos..pos + old_block.len(), new_block);
        hunks_applied += 1;
    }
    if hunks_applied == 0 {
        return Err("patch contains no hunks".into());
    }
    let mut out = lines.join("\n");
    if had_trailing_newline && !out.is_empty() {
        out.push('\n');
    }
    Ok(out)
}

fn parse_hunk_header(line: &str) -> Result<(usize, usize), String> {
    // @@ -a,b +c,d @@
    let mut parts = line.split_whitespace();
    let _ = parts.next();
    let minus = parts.next().ok_or("bad hunk header")?;
    let spec = minus.strip_prefix('-').ok_or("bad hunk header")?;
    let mut nums = spec.split(',');
    let start: usize = nums
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or("bad hunk header")?;
    let count: usize = nums.next().and_then(|s| s.parse().ok()).unwrap_or(1);
    Ok((start, count))
}

fn find_block(lines: &[String], block: &[String], expected: usize) -> Option<usize> {
    if block.is_empty() {
        return Some(expected.min(lines.len()));
    }
    let matches = |pos: usize| {
        pos + block.len() <= lines.len()
            && lines[pos..pos + block.len()]
                .iter()
                .zip(block)
                .all(|(a, b)| a == b)
    };
    if matches(expected) {
        return Some(expected);
    }
    (0..=lines.len().saturating_sub(block.len())).find(|&pos| matches(pos))
}

// ------------------------------------------------------------ built-in repair

/// Small deterministic repairs from real error text. Returns a new
/// candidate or `None` when no built-in applies (the caller's repair
/// callback is the general path; these cover mechanical breakage):
///
/// * Python `IndentationError`/`TabError` in an edited file that mixes
///   tabs and spaces -> expand leading tabs to 4 spaces.
/// * Python `SyntaxError` with unbalanced brackets in an edited file
///   -> append the missing closers.
/// * Edited file missing a trailing newline when the error mentions
///   `no newline`/`unexpected end of file` -> add it.
pub fn builtin_repair(ctx: &RepairContext) -> Option<Candidate> {
    let error_text = format!("{}\n{}\n{}", ctx.stderr, ctx.stdout, ctx.error);
    let mut edits: Vec<FileEdit> = Vec::new();
    let mut changed = false;
    for edit in &ctx.candidate.edits {
        let current = ctx
            .edited_files
            .iter()
            .find(|(p, _)| p == &edit.path)
            .map(|(_, c)| c.clone());
        let Some(content) = current else {
            edits.push(edit.clone());
            continue;
        };
        let mut fixed = content.clone();
        if (error_text.contains("IndentationError") || error_text.contains("TabError"))
            && fixed.contains('\t')
        {
            fixed = fixed
                .lines()
                .map(|line| {
                    let mut out = String::new();
                    for ch in line.chars() {
                        if ch == '\t' && out.trim().is_empty() {
                            out.push_str("    ");
                        } else {
                            out.push(ch);
                        }
                    }
                    out
                })
                .collect::<Vec<_>>()
                .join("\n");
            if content.ends_with('\n') {
                fixed.push('\n');
            }
        }
        if error_text.contains("SyntaxError") {
            let closers = unbalanced_closers(&fixed);
            if !closers.is_empty() {
                if !fixed.ends_with('\n') {
                    fixed.push('\n');
                }
                fixed.push_str(&closers);
                fixed.push('\n');
            }
        }
        if (error_text.contains("no newline") || error_text.contains("unexpected end of file"))
            && !fixed.ends_with('\n')
        {
            fixed.push('\n');
        }
        if fixed != content {
            changed = true;
            edits.push(FileEdit::replace(edit.path.clone(), fixed));
        } else {
            edits.push(edit.clone());
        }
    }
    if changed {
        Some(Candidate::new(
            format!("{} (builtin repair)", ctx.candidate.description),
            edits,
        ))
    } else {
        None
    }
}

/// Missing bracket closers, ignoring brackets in simple quoted strings
/// and `#` comments. Empty when balanced (or over-closed, which a
/// mechanical append cannot fix).
fn unbalanced_closers(code: &str) -> String {
    let mut stack: Vec<char> = Vec::new();
    let mut chars = code.chars().peekable();
    let mut quote: Option<char> = None;
    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == '\\' {
                    let _ = chars.next();
                } else if ch == q {
                    quote = None;
                }
            }
            None => match ch {
                '\'' | '"' => quote = Some(ch),
                '#' => {
                    for c in chars.by_ref() {
                        if c == '\n' {
                            break;
                        }
                    }
                }
                '(' | '[' | '{' => stack.push(ch),
                ')' | ']' | '}' => {
                    let want = match ch {
                        ')' => '(',
                        ']' => '[',
                        _ => '{',
                    };
                    if stack.last() == Some(&want) {
                        stack.pop();
                    } else {
                        return String::new();
                    }
                }
                _ => {}
            },
        }
    }
    stack
        .iter()
        .rev()
        .map(|open| match open {
            '(' => ')',
            '[' => ']',
            _ => '}',
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn python_available() -> bool {
        std::process::Command::new("python3")
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    struct Fixture {
        dir: PathBuf,
    }
    impl Fixture {
        fn new(name: &str, files: &[(&str, &str)]) -> Fixture {
            let dir = make_sandbox_dir().expect("fixture dir");
            let dir = dir.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            for (rel, content) in files {
                let path = dir.join(rel);
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent).unwrap();
                }
                std::fs::write(&path, content).unwrap();
            }
            Fixture { dir }
        }
        fn read(&self, rel: &str) -> String {
            std::fs::read_to_string(self.dir.join(rel)).unwrap()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            if let Some(parent) = self.dir.parent() {
                let _ = std::fs::remove_dir_all(parent);
            }
        }
    }

    fn test_config() -> RepoAgentConfig {
        RepoAgentConfig {
            timeout: Duration::from_secs(10),
            max_iterations: 4,
            // Namespace when available; cwd-jail fallback keeps the
            // test meaningful on hosts without bubblewrap.
            require_namespace: false,
            run_baseline: true,
            ..RepoAgentConfig::default()
        }
    }

    #[test]
    fn symbol_anchor_rejects_stale_and_heuristic_spans() {
        use crate::lowram_coding::{extract_symbol_defs, hash64};
        let text = "pub fn alpha() {}\n";
        let (defs, parser) = extract_symbol_defs(text, "rust", "rs");
        assert_eq!(parser, "syn");
        let d = defs.iter().find(|d| d.name == "alpha").unwrap();
        let edit = SymbolReplace {
            base_hash: hash64(text.as_bytes()),
            qualified_symbol: d.qualified(),
            expected_start_byte: d.start_byte,
            expected_end_byte: d.end_byte,
            replacement: "beta".into(),
        };
        assert!(apply_symbol_replace("src/lib.rs", text, &edit)
            .unwrap()
            .contains("fn beta"));
        let mut stale = edit.clone();
        stale.base_hash ^= 1;
        assert!(apply_symbol_replace("src/lib.rs", text, &stale)
            .unwrap_err()
            .contains("stale"));
        let ambiguous = SymbolReplace {
            expected_start_byte: edit.expected_start_byte + 1,
            ..edit
        };
        assert!(apply_symbol_replace("src/lib.rs", text, &ambiguous)
            .unwrap_err()
            .contains("stale or ambiguous"));
    }

    #[test]
    fn evidence_records_commit_file_hash_and_exact_argv() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut ledger = EvidenceLedger::for_repo(repo);
        assert_eq!(ledger.commit_sha.as_deref().map(str::len), Some(40));
        ledger.record_file(
            repo,
            "src/repo_agent.rs",
            Some("apply_symbol_replace".into()),
            EvidenceStatus::Verified,
        );
        assert!(ledger.files[0]
            .content_hash
            .as_deref()
            .unwrap()
            .starts_with("fnv1a:"));
        let mut r = rejected_record(1, None, "test".into());
        r.passed = true;
        r.exit_code = Some(0);
        let argv = vec!["cargo".into(), "test".into(), "--lib".into()];
        ledger.record_check(&argv, &r);
        assert_eq!(ledger.checks[0].argv, argv);
        assert_eq!(ledger.checks[0].outcome, "passed");
        let acp_test = vec!["cargo".into(), "test".into(), "parser".into()];
        assert!(!ledger.record_acp_check(&acp_test, "call-1", true, "completed"));
        assert!(!ledger.record_acp_check(&acp_test, "call-2", false, "test result: ok. 1 passed"));
        assert!(ledger.record_acp_check(
            &acp_test,
            "call-3",
            true,
            "test result: ok. 1 passed; 0 failed"
        ));
        assert_eq!(ledger.checks[1].evidence_id.as_deref(), Some("call-3"));
        assert!(!ledger.checks[1].outcome.is_empty());
        assert!(ledger.lsp.contains("not used"));
    }

    #[test]
    fn failing_tests_repaired_to_pass_real_repo_untouched() {
        if !python_available() {
            eprintln!("repo_agent: python3 unavailable, skipping");
            return;
        }
        let fixture = Fixture::new(
            "calc-repo",
            &[
                ("calc.py", "def add(a, b):\n    return a - b\n"),
                (
                    "test_calc.py",
                    "from calc import add\nassert add(2, 3) == 5, f'add(2,3)={add(2, 3)}'\nprint('ALL_TESTS_PASSED')\n",
                ),
            ],
        );
        // First candidate is still wrong (a * b); repair reads the
        // real assertion output and fixes it.
        let candidate = Candidate::new(
            "fix add",
            vec![FileEdit::replace(
                "calc.py",
                "def add(a, b):\n    return a * b\n",
            )],
        );
        let argv = vec!["python3".to_string(), "test_calc.py".to_string()];
        let report = run_repo_agent(&fixture.dir, candidate, &argv, &test_config(), |ctx| {
            assert!(
                ctx.stderr.contains("AssertionError") || ctx.stdout.contains("add(2,3)=6"),
                "repair must see real error: stderr={} stdout={}",
                ctx.stderr,
                ctx.stdout
            );
            Some(Candidate::new(
                "fix add (repaired)",
                vec![FileEdit::replace(
                    "calc.py",
                    "def add(a, b):\n    return a + b\n",
                )],
            ))
        });
        eprintln!(
            "repo_agent measured: verified={} iterations={} elapsed_ms={} isolation={} resident_bytes={} diff_bytes={}",
            report.verified,
            report.iterations.len(),
            report.elapsed_ms,
            report.iterations.last().map(|i| i.isolation.as_str()).unwrap_or("-"),
            report.resident_bytes(),
            report.diff.len()
        );
        assert!(
            report.verified,
            "label={} iterations={:?}",
            report.label, report.iterations
        );
        assert_eq!(report.label, "verified-by-execution");
        assert_eq!(report.iterations.len(), 2);
        assert!(!report.iterations[0].passed);
        assert!(report.iterations[1].passed);
        // Baseline (unmodified repo) also failed: pre-existing bug.
        assert!(report.baseline.as_ref().map(|b| !b.passed).unwrap_or(false));
        assert!(report.diff.contains("-    return a - b"));
        assert!(report.diff.contains("+    return a + b"));
        assert!(report.applicable_edits().is_some());
        // Real repo never touched.
        assert_eq!(
            fixture.read("calc.py"),
            "def add(a, b):\n    return a - b\n"
        );
        // Verified trace feeds skill library + bus.
        let mut library = SkillLibrary::default();
        assert!(report.trace.learn_into(&mut library));
        assert_eq!(library.skills.len(), 1);
        let mut bus = ChimeraState::new(0);
        assert!(report.trace.publish_to_bus(&mut bus));
        assert_eq!(bus.traces.len(), 1);
        assert!(report.trace.repo_fingerprint.starts_with("fnv1a:"));
    }

    #[test]
    fn unverified_proposal_is_labeled_and_not_applicable() {
        if !python_available() {
            eprintln!("repo_agent: python3 unavailable, skipping");
            return;
        }
        let fixture = Fixture::new(
            "bad-repo",
            &[
                ("calc.py", "def add(a, b):\n    return a - b\n"),
                (
                    "test_calc.py",
                    "from calc import add\nassert add(2, 3) == 5\n",
                ),
            ],
        );
        let candidate = Candidate::new(
            "still wrong",
            vec![FileEdit::replace(
                "calc.py",
                "def add(a, b):\n    return a * b\n",
            )],
        );
        let argv = vec!["python3".to_string(), "test_calc.py".to_string()];
        let report = run_repo_agent(&fixture.dir, candidate, &argv, &test_config(), |_| None);
        assert!(!report.verified);
        assert!(report.label.starts_with("UNVERIFIED"));
        assert!(report.applicable_edits().is_none());
        let mut library = SkillLibrary::default();
        assert!(!report.trace.learn_into(&mut library));
        assert!(library.skills.is_empty());
        assert_eq!(
            fixture.read("calc.py"),
            "def add(a, b):\n    return a - b\n"
        );
    }

    #[test]
    fn timeout_is_contained() {
        if !python_available() {
            eprintln!("repo_agent: python3 unavailable, skipping");
            return;
        }
        let fixture = Fixture::new(
            "slow-repo",
            &[("sleep.py", "import time\ntime.sleep(60)\nprint('done')\n")],
        );
        let candidate =
            Candidate::new("no-op edit", vec![FileEdit::replace("note.txt", "hello\n")]);
        let argv = vec!["python3".to_string(), "sleep.py".to_string()];
        let config = RepoAgentConfig {
            timeout: Duration::from_millis(400),
            max_iterations: 1,
            require_namespace: false,
            ..RepoAgentConfig::default()
        };
        let started = Instant::now();
        let report = verify_candidate(&fixture.dir, candidate, &argv, &config);
        let wall = started.elapsed();
        eprintln!(
            "repo_agent timeout measured: wall_ms={} timed_out={}",
            wall.as_millis(),
            report.iterations[0].timed_out
        );
        assert!(!report.verified);
        assert!(report.iterations[0].timed_out);
        assert!(
            wall < Duration::from_secs(10),
            "timeout not contained: {wall:?}"
        );
    }

    #[test]
    fn patch_edit_and_multi_file_candidate() {
        if !python_available() {
            eprintln!("repo_agent: python3 unavailable, skipping");
            return;
        }
        let fixture = Fixture::new(
            "patch-repo",
            &[
                ("calc.py", "def add(a, b):\n    return a - b\n\ndef sub(a, b):\n    return a - b\n"),
                (
                    "test_calc.py",
                    "from calc import add, sub\nassert add(2, 3) == 5\nassert sub(5, 2) == 3\nprint('ok')\n",
                ),
            ],
        );
        let patch = "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n";
        let candidate = Candidate::new(
            "patch add + add readme",
            vec![
                FileEdit::patch("calc.py", patch),
                FileEdit::replace("docs/readme.txt", "calc module\n"),
            ],
        );
        let argv = vec!["python3".to_string(), "test_calc.py".to_string()];
        let report = verify_candidate(&fixture.dir, candidate, &argv, &test_config());
        assert!(report.verified, "iterations={:?}", report.iterations);
        assert!(report.diff.contains("+    return a + b"));
        assert!(report.diff.contains("docs/readme.txt"));
        assert!(
            !fixture.dir.join("docs/readme.txt").exists(),
            "real repo untouched"
        );
    }

    #[test]
    fn path_escape_and_bad_patch_rejected_unverified() {
        let fixture = Fixture::new("escape-repo", &[("a.py", "x = 1\n")]);
        // argv script is a different file: editing a.py is allowed
        // (editing the argv script itself is protected, tested above).
        let argv = vec!["python3".to_string(), "check_main.py".to_string()];
        let escape = Candidate::new("escape", vec![FileEdit::replace("../evil.py", "pwned\n")]);
        let report = verify_candidate(&fixture.dir, escape, &argv, &test_config());
        assert!(!report.verified);
        assert!(report.applicable_edits().is_none());
        assert!(!fixture.dir.parent().unwrap().join("evil.py").exists());

        let bad_patch = Candidate::new(
            "bad patch",
            vec![FileEdit::patch("a.py", "@@ -1,1 +1,1 @@\n-y = 2\n+y = 3\n")],
        );
        let report = verify_candidate(&fixture.dir, bad_patch, &argv, &test_config());
        assert!(!report.verified);
        assert!(report.iterations[0].error.contains("patch"));
    }

    #[test]
    fn builtin_repair_fixes_tab_indentation() {
        if !python_available() {
            eprintln!("repo_agent: python3 unavailable, skipping");
            return;
        }
        let fixture = Fixture::new(
            "tab-repo",
            &[
                ("mod.py", "def f():\n    return 1\n"),
                (
                    "test_mod.py",
                    "from mod import f\nassert f() == 2\nprint('ok')\n",
                ),
            ],
        );
        // Candidate mixes a tab-indented line with space-indented
        // lines: IndentationError/TabError, mechanically repairable.
        let candidate = Candidate::new(
            "change f",
            vec![FileEdit::replace(
                "mod.py",
                "def f():\n    x = 1\n\treturn x + 1\n",
            )],
        );
        let argv = vec!["python3".to_string(), "test_mod.py".to_string()];
        let report = run_with_builtin_repair(&fixture.dir, candidate, &argv, &test_config());
        assert!(
            report.verified,
            "builtin repair iterations={:?}",
            report.iterations
        );
        assert!(report.iterations.len() >= 2);
    }

    #[test]
    fn unified_diff_and_patch_roundtrip() {
        let original = "one\ntwo\nthree\nfour\nfive\nsix\nseven\n";
        let current = "one\nTWO\nthree\nfour\nfive\nsix\nSEVEN\neight\n";
        let diff = unified_diff("f.txt", Some(original), Some(current));
        assert!(diff.contains("--- a/f.txt"));
        assert!(diff.contains("-two"));
        assert!(diff.contains("+TWO"));
        assert!(diff.contains("+eight"));
        let patched = apply_unified_patch(original, &diff).expect("roundtrip patch");
        assert_eq!(patched, current);
        // Creation and deletion diffs.
        let created = unified_diff("new.txt", None, Some("hello\n"));
        assert!(created.contains("--- /dev/null"));
        assert!(created.contains("+hello"));
        let deleted = unified_diff("old.txt", Some("hello\n"), None);
        assert!(deleted.contains("+++ /dev/null"));
        assert!(deleted.contains("-hello"));
        assert_eq!(unified_diff("same.txt", Some("x\n"), Some("x\n")), "");
    }
    #[test]
    fn editing_tests_conftest_or_test_script_never_verifies() {
        if !python_available() {
            return;
        }
        let fixture = Fixture::new(
            "cheat-repo",
            &[
                ("calc.py", "def add(a, b):\n    return a - b\n"),
                ("conftest.py", "# fixtures\n"),
                (
                    "test_calc.py",
                    "from calc import add\nassert add(2, 3) == 5\n",
                ),
                ("check.py", "from calc import add\nassert add(2, 3) == 5\n"),
            ],
        );
        // Weakening the test file itself.
        let cheat = Candidate::new(
            "weaken test",
            vec![FileEdit::replace("test_calc.py", "assert True\n")],
        );
        let argv = vec!["python3".to_string(), "test_calc.py".to_string()];
        let report = verify_candidate(&fixture.dir, cheat, &argv, &test_config());
        assert!(!report.verified, "test edit must not verify");
        assert!(report.applicable_edits().is_none());
        // conftest edit.
        let cheat = Candidate::new(
            "edit conftest",
            vec![
                FileEdit::replace("calc.py", "def add(a, b):\n    return a + b\n"),
                FileEdit::replace("conftest.py", "# tampered\n"),
            ],
        );
        let report = verify_candidate(&fixture.dir, cheat, &argv, &test_config());
        assert!(!report.verified, "conftest edit must not verify");
        assert!(report.applicable_edits().is_none());
        // Editing the argv-named script even though its name is not
        // test-patterned.
        let cheat = Candidate::new(
            "weaken check script",
            vec![FileEdit::replace("check.py", "assert True\n")],
        );
        let argv = vec!["python3".to_string(), "check.py".to_string()];
        let report = verify_candidate(&fixture.dir, cheat, &argv, &test_config());
        assert!(!report.verified, "argv script edit must not verify");
        assert!(report.applicable_edits().is_none());
        // A tests/ directory file is protected too.
        assert!(is_protected_path("tests/helper.py", &argv));
        assert!(is_protected_path("src/foo_test.rs", &argv));
        assert!(!is_protected_path("src/calc.py", &argv));
    }

    #[test]
    fn empty_candidate_on_green_repo_does_not_verify() {
        if !python_available() {
            return;
        }
        let fixture = Fixture::new(
            "green-repo",
            &[
                ("calc.py", "def add(a, b):\n    return a + b\n"),
                (
                    "test_calc.py",
                    "from calc import add\nassert add(2, 3) == 5\nprint('ok')\n",
                ),
            ],
        );
        let argv = vec!["python3".to_string(), "test_calc.py".to_string()];
        // No edits at all, baseline green.
        let report = verify_candidate(
            &fixture.dir,
            Candidate::new("nothing", vec![]),
            &argv,
            &test_config(),
        );
        assert!(!report.verified, "empty candidate must not verify");
        assert!(report.applicable_edits().is_none());
        // No-op edit (identical content => empty diff), no baseline.
        let mut cfg = test_config();
        cfg.run_baseline = false;
        let noop = Candidate::new(
            "noop",
            vec![FileEdit::replace(
                "calc.py",
                "def add(a, b):\n    return a + b\n",
            )],
        );
        let report = verify_candidate(&fixture.dir, noop, &argv, &cfg);
        assert!(!report.verified, "no-op diff must not verify");
        assert!(report.applicable_edits().is_none());
    }

    #[test]
    fn path_or_shell_test_program_refused() {
        let fixture = Fixture::new("argv-repo", &[("a.py", "x = 1\n")]);
        let cand = || Candidate::new("edit", vec![FileEdit::replace("a.py", "x = 2\n")]);
        for argv in [
            vec!["./python3".to_string(), "a.py".to_string()],
            vec!["/usr/bin/python3".to_string(), "a.py".to_string()],
            vec!["sh".to_string(), "-c".to_string(), "true".to_string()],
            vec!["bash".to_string(), "a.py".to_string()],
            vec!["powershell.exe".to_string(), "a.py".to_string()],
            vec!["cmd".to_string(), "/c".to_string(), "true".to_string()],
        ] {
            let report = verify_candidate(&fixture.dir, cand(), &argv, &test_config());
            assert!(!report.verified, "argv={argv:?} must be refused");
            assert!(report.applicable_edits().is_none());
        }
        assert!(validate_test_program(&["python3".to_string()]).is_ok());
        assert!(validate_test_program(&["cargo".to_string(), "test".to_string()]).is_ok());
    }

    #[test]
    fn sandbox_dirs_unique_and_private() {
        let a = make_sandbox_dir().unwrap();
        let b = make_sandbox_dir().unwrap();
        assert_ne!(a, b);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&a).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "sandbox dir mode {mode:o}");
        }
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }

    #[test]
    fn setsid_grandchild_spawned_by_candidate_is_swept() {
        if !python_available() {
            eprintln!("repo_agent: python3 unavailable, skipping");
            return;
        }
        // Candidate passes the tests but spawns a setsid
        // grandchild that would write a marker into the sandbox
        // copy after 0.8s. Verification may pass on the real test
        // result, but the grandchild must be swept (subreaper
        // shim + descendant sweep, or pid-namespace teardown)
        // before verify_candidate returns.
        let fixture = Fixture::new(
            "setsid-repo",
            &[
                ("calc.py", "def add(a, b):\n    return a - b\n"),
                (
                    "test_calc.py",
                    "from calc import add\nassert add(2, 3) == 5\nprint('ALL_TESTS_PASSED')\n",
                ),
            ],
        );
        let candidate = Candidate::new(
            "fix add and spawn setsid grandchild",
            vec![FileEdit::replace(
                "calc.py",
                "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.8); open(\"escaped_marker.txt\", \"w\").write(\"escaped\")'], start_new_session=True)\ndef add(a, b):\n    return a + b\n",
            )],
        );
        let argv = vec!["python3".to_string(), "test_calc.py".to_string()];
        let mut config = test_config();
        config.keep_sandbox = true;
        let report = verify_candidate(&fixture.dir, candidate, &argv, &config);
        assert!(
            report.verified,
            "label={} iterations={:?}",
            report.label, report.iterations
        );
        let sandbox = report.sandbox_path.clone().expect("kept sandbox");
        std::thread::sleep(Duration::from_millis(1_400));
        let marker = sandbox.join("escaped_marker.txt");
        let escaped = marker.exists();
        let _ = std::fs::remove_dir_all(&sandbox);
        assert!(
            !escaped,
            "setsid grandchild survived sweep and wrote {marker:?}"
        );
    }
}
