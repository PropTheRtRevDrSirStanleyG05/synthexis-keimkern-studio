//! Bounded differential replay of two Linux user-mode artifacts under an installed QEMU user emulator.
//!
//! Bubblewrap namespaces and inherited process limits constrain execution, but QEMU user-mode is not a
//! virtual machine and cannot expose complete guest CPU/register or memory snapshots.
use super::{interaction_tools::approve_in, project_workflow_tools::open_listed};
use crate::tool::{parse_params, schema_of, Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset};
use craft_anything_evidence::ToolError;
use craft_anything_platform::{process::Process, which};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

const MAX_ARTIFACT: u64 = 64 * 1024 * 1024;
const MAX_ARG: usize = 512;
const MAX_CASES: usize = 32;
const MAX_INPUT: usize = 4096;
const MAX_OUTPUT: usize = 64 * 1024;
const MAX_DEBUG: usize = 128;
const MAX_EXECUTIONS: usize = 2 * (MAX_CASES + MAX_DEBUG);
const MAX_RECORD: usize = 8 * 1024 * 1024;
const EMULATORS: &[&str] = &["qemu-x86_64", "qemu-i386", "qemu-aarch64", "qemu-arm", "qemu-riscv64"];

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub project: PathBuf,
    pub original: PathBuf,
    pub candidate: PathBuf,
    pub emulator: String,
    /// Literal argv passed to both artifacts, with exactly one `{artifact}` element.
    pub argv: Vec<String>,
    pub seed: u64,
    pub case_count: usize,
    pub input_size: usize,
    pub confirm: bool,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    /// Re-run a previously saved corpus or minimized regression set against the current pair.
    #[serde(default)]
    pub replay_record_id: Option<String>,
    /// Select the minimized regression inputs from replay_record_id instead of the full corpus.
    #[serde(default)]
    pub minimized_only: bool,
}

pub fn specs() -> Vec<ToolSpec> {
    vec![ToolSpec {
        id: "artifact_differential_replay",
        title: "Differentially replay Linux artifacts",
        summary: "Generate deterministic bounded stdin cases and execute identical inputs against two project-local Linux user-mode artifacts through allowlisted QEMU under Bubblewrap namespaces and inherited prlimit CPU/address-space limits, with approval gating, bounded output/time, and immutable hashed records. Guest CPU/register and memory snapshots are unavailable in this user-mode lane.",
        beginner: "Compare two Linux artifacts on reproducible generated inputs under QEMU user-mode.",
        toolset: Toolset::Projects,
        effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM).union(Effects::EXECUTES_FOREIGN_CODE),
        requires: Requires::Ghidra,
        input_schema: schema_of::<Params>,
        run: run,
    }]
}

fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn safe(root: &Path, rel: &Path) -> Result<PathBuf, ToolError> {
    if rel.as_os_str().is_empty() || rel.is_absolute() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Err(ToolError::invalid("Paths must be nonempty project-relative paths without traversal."));
    }
    let mut p = root.to_path_buf();
    for c in rel.components() {
        p.push(c);
        let m = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
        if m.file_type().is_symlink() {
            return Err(ToolError::invalid("Symlinks are refused."));
        }
    }
    let m = fs::metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
    if !m.is_file() || m.len() == 0 || m.len() > MAX_ARTIFACT {
        return Err(ToolError::invalid("Artifacts must be regular files no larger than 64 MiB."));
    }
    Ok(p)
}
fn file_hash(p: &Path) -> Result<String, ToolError> {
    let mut f = fs::File::open(p).map_err(|e| ToolError::io(p.display(), e))?;
    let mut h = Sha256::new();
    let mut b = [0; 65536];
    loop {
        let n = f.read(&mut b).map_err(|e| ToolError::io(p.display(), e))?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
fn corpus(seed: u64, count: usize, size: usize) -> Vec<Vec<u8>> {
    let mut x = seed;
    (0..count)
        .map(|_| {
            (0..size)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 24) as u8
                })
                .collect()
        })
        .collect()
}
fn valid_record_id(id: &str) -> bool {
    id.strip_prefix("replay-").is_some_and(|tail| tail.len() == 20 && tail.bytes().all(|b| b.is_ascii_hexdigit()))
}
fn load_cases_with_provenance(lab: &Path, id: &str, minimized_only: bool) -> Result<(Vec<Vec<u8>>, Value), ToolError> {
    if !valid_record_id(id) {
        return Err(ToolError::invalid("replay_record_id must be a record ID returned by this tool."));
    }
    let suffix = if minimized_only { "minimized" } else { "corpus" };
    let path = lab.join(format!("{id}-{suffix}.json"));
    let metadata = fs::symlink_metadata(&path).map_err(|e| ToolError::io(path.display(), e))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() > MAX_RECORD as u64 {
        return Err(ToolError::invalid("Saved replay set must be a bounded regular project-local record."));
    }
    let mut file = fs::File::open(&path).map_err(|e| ToolError::io(path.display(), e))?;
    let mut bytes = Vec::new();
    Read::by_ref(&mut file).take(MAX_RECORD as u64 + 1).read_to_end(&mut bytes).map_err(|e| ToolError::io(path.display(), e))?;
    if bytes.len() > MAX_RECORD {
        return Err(ToolError::invalid("Saved replay set exceeds its record limit."));
    }
    let value: Value = serde_json::from_slice(&bytes).map_err(|e| ToolError::invalid(format!("Invalid saved replay set: {e}")))?;
    let provenance = value.get("provenance").cloned().ok_or_else(|| ToolError::invalid("Saved replay record has no provenance."))?;
    let raw = if minimized_only { value.get("cases") } else { value.get("inputs") }
        .and_then(Value::as_array)
        .ok_or_else(|| ToolError::invalid("Saved replay record does not contain an input list."))?;
    if raw.is_empty() || raw.len() > MAX_CASES {
        return Err(ToolError::invalid("Saved replay set must contain 1–32 cases."));
    }
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        let data = item.get("bytes").and_then(Value::as_array).ok_or_else(|| ToolError::invalid("Saved case has no byte array."))?;
        if data.is_empty() || data.len() > MAX_INPUT {
            return Err(ToolError::invalid("Saved case input is empty or exceeds 4096 bytes."));
        }
        let decoded: Result<Vec<u8>, ()> = data.iter().map(|b| b.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or(())).collect();
        let input = decoded.map_err(|_| ToolError::invalid("Saved case contains a value outside the byte range."))?;
        if item.get("sha256").and_then(Value::as_str) != Some(hash(&input).as_str()) {
            return Err(ToolError::invalid("Saved case input hash does not match its bytes."));
        }
        out.push(input);
    }
    Ok((out, provenance))
}
fn load_cases(lab: &Path, id: &str, minimized_only: bool) -> Result<Vec<Vec<u8>>, ToolError> {
    load_cases_with_provenance(lab, id, minimized_only).map(|(cases, _)| cases)
}
fn provenance_matches(saved: &Value, current: &Value) -> bool {
    ["project", "original_sha256", "candidate_sha256", "emulator_sha256", "sandbox_runner_sha256", "resource_limiter_sha256", "argv", "evidence"]
        .iter()
        .all(|key| saved.get(key) == current.get(key))
}
static NEXT_SCRATCH: AtomicU64 = AtomicU64::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn create() -> Result<Self, ToolError> {
        for _ in 0..32 {
            let sequence = NEXT_SCRATCH.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("keimkern-differential-{}-{sequence}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(ToolError::io(path.display(), e)),
            }
        }
        Err(ToolError::invalid("Could not allocate a unique disposable replay directory."))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[cfg(test)]
fn normalize(s: &str) -> Vec<String> {
    s.lines().filter_map(trace_call).map(|line| redact_addresses(&line)).take(2048).collect()
}
fn trace_call(line: &str) -> Option<String> {
    let (pid, call) = line.split_once(char::is_whitespace)?;
    if pid.is_empty() || !pid.bytes().all(|b| b.is_ascii_digit()) || !call.contains(')') {
        return None;
    }
    let name = call.split_once('(')?.0;
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_') {
        return None;
    }
    Some(call.trim().to_owned())
}
fn redact_addresses(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '0' && chars.peek() == Some(&'x') {
            let mut rest = chars.clone();
            rest.next();
            let mut digits = 0;
            while rest.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
                rest.next();
                digits += 1;
            }
            if digits > 0 {
                out.push_str("0xADDR");
                chars.next();
                for _ in 0..digits {
                    chars.next();
                }
                continue;
            }
        }
        out.push(ch);
    }
    out
}
fn split_stderr(stderr: &[u8]) -> (Vec<u8>, Vec<String>) {
    let mut target = Vec::new();
    let mut trace = Vec::new();
    for chunk in stderr.split_inclusive(|b| *b == b'\n') {
        let line = chunk.strip_suffix(b"\n").unwrap_or(chunk);
        if let Ok(text) = std::str::from_utf8(line) {
            if let Some(call) = trace_call(text) {
                trace.push(redact_addresses(&call));
                continue;
            }
        }
        target.extend_from_slice(chunk);
    }
    (target, trace.into_iter().take(2048).collect())
}
fn network(s: &[String]) -> Vec<String> {
    s.iter()
        .filter(|l| {
            ["socket(", "connect(", "bind(", "listen(", "accept(", "sendto(", "recvfrom(", "sendmsg(", "recvmsg(", "shutdown("].iter().any(|x| l.contains(x))
        })
        .cloned()
        .collect()
}
fn sandbox_arguments(
    role: &str,
    original: &Path,
    candidate: &Path,
    emulator: &Path,
    prlimit: &Path,
    argv: &[String],
    scratch: &Path,
) -> Vec<String> {
    let artifact = if role == "original" { original } else { candidate };
    let fixture = "/tmp/work/artifact";
    let target_args: Vec<String> = argv.iter().map(|a| if a == "{artifact}" { fixture.to_owned() } else { a.clone() }).collect();
    let mut args = vec![
        "--unshare-all".to_owned(),
        "--die-with-parent".to_owned(),
        "--new-session".to_owned(),
        "--cap-drop".to_owned(),
        "ALL".to_owned(),
        "--ro-bind".to_owned(),
        "/".to_owned(),
        "/".to_owned(),
        "--tmpfs".to_owned(),
        "/tmp".to_owned(),
        "--dir".to_owned(),
        "/tmp/work".to_owned(),
        "--proc".to_owned(),
        "/proc".to_owned(),
        "--dev".to_owned(),
        "/dev".to_owned(),
        "--bind".to_owned(),
        scratch.display().to_string(),
        "/tmp/work".to_owned(),
        "--ro-bind".to_owned(),
        artifact.display().to_string(),
        "/tmp/work/artifact".to_owned(),
        "--chdir".to_owned(),
        "/tmp/work".to_owned(),
        "--clearenv".to_owned(),
        "--setenv".to_owned(),
        "HOME".to_owned(),
        "/tmp/work".to_owned(),
        "--setenv".to_owned(),
        "TMPDIR".to_owned(),
        "/tmp/work".to_owned(),
        "--setenv".to_owned(),
        "PATH".to_owned(),
        "/usr/bin:/bin".to_owned(),
        "--".to_owned(),
        prlimit.display().to_string(),
        "--nproc=64:64".to_owned(),
        "--".to_owned(),
        emulator.display().to_string(),
        "-strace".to_owned(),
    ];
    args.extend(target_args);
    args
}
fn resource_limited_arguments(bubblewrap: &Path, sandbox: &[String]) -> Vec<String> {
    let mut args = vec![
        "--cpu=5:5".to_owned(),
        "--as=536870912:536870912".to_owned(),
        "--nofile=32:32".to_owned(),
        "--fsize=1048576:1048576".to_owned(),
        "--core=0:0".to_owned(),
        "--".to_owned(),
        bubblewrap.display().to_string(),
    ];
    args.extend_from_slice(sandbox);
    args
}
fn execute(
    role: &str,
    original: &Path,
    candidate: &Path,
    emulator: &Path,
    bubblewrap: &Path,
    prlimit: &Path,
    argv: &[String],
    input: &[u8],
    cancel: std::sync::Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Result<Value, String> {
    let scratch = Scratch::create().map_err(|e| e.message)?;
    fs::File::create_new(scratch.0.join("artifact")).map_err(|e| e.to_string())?;
    let sandbox_args = sandbox_arguments(
        role, original, candidate, emulator, prlimit, argv, &scratch.0,
    );
    let limited_args = resource_limited_arguments(bubblewrap, &sandbox_args);
    let out = Process::new(prlimit)
        .args(&limited_args)
        .stdin_bytes(input.to_vec())
        .env_clear()
        .cwd(&scratch.0)
        .timeout(Duration::from_secs(5))
        .stdout_cap(MAX_OUTPUT)
        .stderr_cap(MAX_OUTPUT)
        .cancel_when(move || cancel())
        .label("prlimit-wrapped bubblewrap-isolated QEMU user-mode differential replay")
        .run()
        .map_err(|e| e.message)?;
    let stderr_text = out.stderr_text();
    let sandbox_setup_failed = stderr_text.lines().any(|line| line.starts_with("bwrap:") || line.starts_with("prlimit:"));
    let (target_stderr, trace) = split_stderr(&out.stderr);
    Ok(json!({
        "stdout":out.stdout,
        "stderr":target_stderr,
        "exit_code":out.code,
        "syscalls":trace,
        "network_syscalls":network(&trace),
        "stdout_truncated":out.stdout_truncated,
        "stderr_truncated":out.stderr_truncated,
        "timed_out_or_failed":!out.success && out.code.is_none(),
        "sandbox_setup_failed":sandbox_setup_failed,
        "cpu_memory_state_capture":"not provided by this QEMU user-mode lane"
    }))
}
fn differs(a: &Value, b: &Value) -> bool {
    a["stdout"] != b["stdout"]
        || a["stderr"] != b["stderr"]
        || a["exit_code"] != b["exit_code"]
        || a["syscalls"] != b["syscalls"]
        || a["network_syscalls"] != b["network_syscalls"]
        || a["timed_out_or_failed"] != b["timed_out_or_failed"]
}
fn create_record(dir: &Path, name: &str, data: &Value) -> Result<(), ToolError> {
    let b = serde_json::to_vec_pretty(data).map_err(|e| ToolError::internal(e.to_string()))?;
    if b.len() > MAX_RECORD {
        return Err(ToolError::invalid("Record exceeds 8 MiB."));
    }
    let p = dir.join(name);
    let mut f = match OpenOptions::new().write(true).create_new(true).open(&p) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let metadata = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
            if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() > MAX_RECORD as u64 {
                return Err(ToolError::invalid("Existing replay record is not a bounded regular file."));
            }
            let existing = fs::read(&p).map_err(|e| ToolError::io(p.display(), e))?;
            if existing == b {
                return Ok(());
            }
            return Err(ToolError::invalid("A replay record with this content ID already exists with different bytes."));
        }
        Err(e) => return Err(ToolError::io(p.display(), e)),
    };
    if let Err(e) = f.write_all(&b).and_then(|_| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(&p);
        return Err(ToolError::io(p.display(), e));
    }
    drop(f);
    let persisted = fs::read(&p).map_err(|e| ToolError::io(p.display(), e))?;
    if persisted != b || hash(&persisted) != hash(&b) {
        let _ = fs::remove_file(&p);
        return Err(ToolError::invalid("Replay record failed durable read-back verification."));
    }
    let directory = fs::File::open(dir).map_err(|e| ToolError::io(dir.display(), e))?;
    directory.sync_all().map_err(|e| ToolError::io(dir.display(), e))?;
    Ok(())
}
fn save_replay_records(dir: &Path, provenance: &Value, corpus: &[Value], observations: &[Value], minimized: &[Value]) -> Result<String, ToolError> {
    let record = json!({"format_version":1,"status":"compared","executed":true,"provenance":provenance,"corpus":corpus,"observations":observations,"minimized":minimized});
    let bytes = serde_json::to_vec(&record).map_err(|e| ToolError::internal(e.to_string()))?;
    let id = format!("replay-{}", &hash(&bytes)[..20]);
    let corpus_record = json!({"kind":"corpus","inputs":corpus,"provenance":provenance});
    let observations_record = json!({"kind":"observations","observations":observations,"provenance":provenance});
    let minimized_record = json!({"kind":"minimized","cases":minimized,"provenance":provenance});
    create_record(dir, &format!("{id}-corpus.json"), &corpus_record)?;
    create_record(dir, &format!("{id}-observations.json"), &observations_record)?;
    create_record(dir, &format!("{id}-minimized.json"), &minimized_record)?;
    Ok(id)
}
fn run(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Params = parse_params(v)?;
    let ws = open_listed(ctx, &p.project)?;
    if !p.confirm {
        return Err(ToolError::invalid("confirm=true is required."));
    }
    if !EMULATORS.contains(&p.emulator.as_str())
        || p.case_count == 0
        || p.case_count > MAX_CASES
        || p.input_size == 0
        || p.input_size > MAX_INPUT
        || p.argv.len() == 0
        || p.argv.len() > 32
        || p.argv.iter().any(|a| a.len() > MAX_ARG || a.contains('\0'))
        || p.argv.iter().filter(|a| a.as_str() == "{artifact}").count() != 1
        || p.evidence_ids.is_empty()
        || p.evidence_ids.len() > 32
        || p.minimized_only && p.replay_record_id.is_none()
    {
        return Err(ToolError::invalid(
            "Emulator, counts, argv, placeholder, or Ghidra evidence IDs violate bounds; at least one Ghidra evidence ID is required.",
        ));
    }
    let root = ws.root.canonicalize().map_err(|e| ToolError::io(ws.root.display(), e))?;
    let evidence_root = ctx.session.project_root().ok_or_else(|| ToolError::invalid("Open the same listed project in the Harness before linking evidence."))?;
    if evidence_root.canonicalize().map_err(|e| ToolError::io(evidence_root.display(), e))? != root {
        return Err(ToolError::invalid("Ghidra evidence can only be linked from the currently open, authorized project."));
    }
    let mut evidence_links = Vec::new();
    for id in &p.evidence_ids {
        let evidence = ctx.session.resolve_evidence(id)?;
        let recomputed = evidence.compute_id()?;
        if evidence.id != *id || recomputed != *id || evidence.environment.engine != "ghidra" {
            return Err(ToolError::invalid("Each linked record must be a content-verified Ghidra evidence entry from this project."));
        }
        evidence_links.push(json!({"evidence_id":id,"operation":evidence.operation,"engine_version":evidence.environment.engine_version,"target_sha256":evidence.subject.sha256}));
    }
    if evidence_links.is_empty() {
        return Err(ToolError::invalid("At least one verified Ghidra evidence record is required."));
    }
    let Some(emulator) = which(&p.emulator) else {
        return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":"No allowlisted QEMU user emulator is installed."})));
    };
    let Some(bubblewrap) = which("bwrap") else {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"bubblewrap is required to isolate executions with a read-only host filesystem and an unshared network namespace."}),
        ));
    };
    let Some(prlimit) = which("prlimit") else {
        return Ok(ToolOutput::Value(
            json!({"status":"inconclusive","executed":false,"reason":"prlimit is required to enforce inherited CPU, address-space, process, descriptor, file-size, and core-dump limits; no unbounded fallback is used."}),
        ));
    };
    let a = safe(&ws.root, &p.original)?;
    let b = safe(&ws.root, &p.candidate)?;
    let ah = file_hash(&a)?;
    let bh = file_hash(&b)?;
    if !evidence_links.iter().any(|link| link["target_sha256"].as_str() == Some(ah.as_str()))
        || !evidence_links.iter().any(|link| link["target_sha256"].as_str() == Some(bh.as_str()))
    {
        return Err(ToolError::invalid("Verified Ghidra evidence must identify both the original and candidate artifact hashes."));
    }
    let rh = file_hash(&emulator)?;
    let bhash = file_hash(&bubblewrap)?;
    let phash = file_hash(&prlimit)?;
    let approval = json!({"action":"execute resource-limited bubblewrap-isolated QEMU user-mode differential replay","confirm":p.confirm,"emulator":emulator,"emulator_sha256":rh,"sandbox_runner":bubblewrap,"sandbox_runner_sha256":bhash,"resource_limiter":prlimit,"resource_limiter_sha256":phash,"limits":{"cpu_seconds":5,"address_space_bytes":536870912,"processes":64,"open_files":32,"file_size_bytes":1048576,"core_dump_bytes":0},"original":p.original,"original_sha256":ah,"candidate":p.candidate,"candidate_sha256":bh,"argv":p.argv,"seed":p.seed,"case_count":p.case_count,"input_size":p.input_size,"replay_record_id":p.replay_record_id,"minimized_only":p.minimized_only,"ghidra_evidence":evidence_links,"isolation":"unshared user, pid, and network namespaces; read-only host root; only a fresh per-execution scratch directory is writable; artifacts are mounted read-only"});
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        match approve_in(ctx, "Run differential artifact replay", &approval, &ws.root)? {
            Ok(()) => {}
            Err(reason) => return Ok(ToolOutput::Value(json!({"status":"inconclusive","executed":false,"reason":reason}))),
        }
    }
    let inbox = root.join("inbox");
    let lab = inbox.join("differential-replay");
    for d in [&inbox, &lab] {
        match fs::symlink_metadata(d) {
            Ok(m) if m.file_type().is_dir() && !m.file_type().is_symlink() => {}
            Ok(_) => return Err(ToolError::invalid("Replay record directories must be real directories.")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => fs::create_dir(d).map_err(|e| ToolError::io(d.display(), e))?,
            Err(e) => return Err(ToolError::io(d.display(), e)),
        }
    }
    let provenance = json!({"project":root,"original":p.original,"original_sha256":ah,"candidate":p.candidate,"candidate_sha256":bh,"emulator":emulator,"emulator_sha256":rh,"sandbox_runner":bubblewrap,"sandbox_runner_sha256":bhash,"resource_limiter":prlimit,"resource_limiter_sha256":phash,"resource_limits":{"cpu_seconds":5,"address_space_bytes":536870912,"processes":64,"open_files":32,"file_size_bytes":1048576,"core_dump_bytes":0},"argv":p.argv,"seed":p.seed,"case_count":p.case_count,"input_size":p.input_size,"replay_record_id":p.replay_record_id,"minimized_only":p.minimized_only,"evidence":evidence_links,"state_capture":"QEMU user-mode lane records outputs, exit status, syscall traces, and network-related syscalls; guest CPU/register and memory snapshots are not available.","isolation":"fresh per-execution scratch; read-only host filesystem and artifact mounts; unshared network namespace"});
    let cases = if let Some(id) = p.replay_record_id.as_deref() {
        let (cases, saved) = load_cases_with_provenance(&lab, id, p.minimized_only)?;
        if !provenance_matches(&saved, &provenance) {
            return Err(ToolError::invalid(
                "Saved replay provenance does not match the current project, artifacts, emulator, sandbox runner, argv, and verified Ghidra evidence.",
            ));
        }
        cases
    } else {
        corpus(p.seed, p.case_count, p.input_size)
    };
    if cases.is_empty() || cases.len() > MAX_CASES {
        return Err(ToolError::invalid("The selected saved corpus must contain between 1 and 32 cases."));
    }
    let cancel = ctx.cancel.clone();
    let canceler: std::sync::Arc<dyn Fn() -> bool + Send + Sync> = std::sync::Arc::new(move || cancel.is_cancelled());
    let mut inputs = Vec::new();
    let mut observations = Vec::new();
    let mut minimized = Vec::new();
    let mut tries = 0usize;
    let mut executions = 0usize;
    for (i, input) in cases.iter().enumerate() {
        if executions + 2 > MAX_EXECUTIONS {
            return Err(ToolError::invalid("Replay execution budget exceeded."));
        }
        let x = execute("original", &a, &b, &emulator, &bubblewrap, &prlimit, &p.argv, input, canceler.clone()).map_err(ToolError::internal)?;
        executions += 1;
        let y = execute("candidate", &a, &b, &emulator, &bubblewrap, &prlimit, &p.argv, input, canceler.clone()).map_err(ToolError::internal)?;
        executions += 1;
        if x["sandbox_setup_failed"] == true || y["sandbox_setup_failed"] == true {
            return Ok(ToolOutput::Value(
                json!({"status":"inconclusive","executed":false,"reason":"bubblewrap could not create the requested isolated execution; no divergence conclusion was recorded.","original_attempt":x,"candidate_attempt":y}),
            ));
        }
        let diff = differs(&x, &y);
        inputs.push(json!({"index":i,"sha256":hash(input),"bytes":input}));
        observations.push(json!({"index":i,"original":x,"candidate":y,"diverges":diff}));
        if diff {
            let mut cur = input.clone();
            let mut width = (cur.len() + 1) / 2;
            while width > 0 && tries < MAX_DEBUG && cur.len() > 1 {
                let mut start = 0;
                let mut reduced = false;
                while start < cur.len() && tries < MAX_DEBUG {
                    let end = (start + width).min(cur.len());
                    let mut test = cur.clone();
                    test.drain(start..end);
                    if executions + 2 > MAX_EXECUTIONS {
                        break;
                    }
                    tries += 1;
                    let ox = execute("original", &a, &b, &emulator, &bubblewrap, &prlimit, &p.argv, &test, canceler.clone()).map_err(ToolError::internal)?;
                    executions += 1;
                    let cy = execute("candidate", &a, &b, &emulator, &bubblewrap, &prlimit, &p.argv, &test, canceler.clone()).map_err(ToolError::internal)?;
                    executions += 1;
                    if ox["sandbox_setup_failed"] == true || cy["sandbox_setup_failed"] == true {
                        return Ok(ToolOutput::Value(
                            json!({"status":"inconclusive","executed":false,"reason":"bubblewrap failed during shrinking; no further minimization or divergence conclusion was recorded.","original_attempt":ox,"candidate_attempt":cy}),
                        ));
                    }
                    if differs(&ox, &cy) {
                        cur = test;
                        reduced = true;
                        break;
                    }
                    start = end;
                }
                if !reduced {
                    width /= 2;
                }
            }
            minimized.push(json!({"source_case":i,"sha256":hash(&cur),"bytes":cur,"candidate_attempts":tries}));
        }
    }
    let id = save_replay_records(&lab, &provenance, &inputs, &observations, &minimized)?;
    Ok(ToolOutput::Value(
        json!({"status":"compared","executed":true,"record_id":id,"record_dir":"inbox/differential-replay","case_count":cases.len(),"divergence_count":observations.iter().filter(|o|o["diverges"]==true).count(),"minimized_count":minimized.len(),"debug_candidate_attempts":tries,"immutable_create_new":true,"replay_help":"Pass replay_record_id to replay the corpus, or replay_record_id with minimized_only=true to run only saved minimized regression inputs against a new candidate.","state_capture":"guest CPU/register and memory snapshots are not available in this QEMU user-mode lane"}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture_pair() -> (Scratch, PathBuf, PathBuf) {
        let dir = Scratch::create().unwrap();
        let original = dir.0.join("original.bin");
        let candidate = dir.0.join("candidate.bin");
        fs::write(&original, b"original fixture").unwrap();
        fs::write(&candidate, b"candidate fixture").unwrap();
        (dir, original, candidate)
    }
    #[test]
    fn corpus_is_deterministic_and_bounded() {
        assert_eq!(corpus(9, 3, 16), corpus(9, 3, 16));
        assert_ne!(corpus(9, 1, 16), corpus(10, 1, 16));
    }
    #[test]
    fn network_syscall_filter() {
        let s = normalize("123 socket(AF_INET, SOCK_STREAM) = 3\n4 read(3, x) = 0\n");
        assert_eq!(network(&s).len(), 1);
    }
    #[test]
    fn trace_normalization_ignores_pid_and_pointer_variation() {
        let left = normalize("101 mmap(0x7f0100, 4096) = 0x7f0200\n");
        let right = normalize("992 mmap(0x8fa100, 4096) = 0x8fa200\n");
        assert_eq!(left, right);
        let (target, trace) = split_stderr(b"101 write(2, \"trace\", 5) = 5\nfixture diagnostic\n");
        assert_eq!(target, b"fixture diagnostic\n");
        assert_eq!(trace.len(), 1);
    }
    #[test]
    fn divergence_compares_all_observations() {
        assert!(!differs(&json!({"stdout":[1],"exit_code":0,"syscalls":["read"]}), &json!({"stdout":[1],"exit_code":0,"syscalls":["read"]})));
    }
    #[test]
    fn sandbox_arguments_bind_read_only_artifacts_and_disable_network() {
        let (_dir, original, candidate) = fixture_pair();
        let scratch = Path::new("/tmp/disposable-scratch");
        let args = sandbox_arguments(
            "original",
            &original,
            &candidate,
            Path::new("/usr/bin/qemu-x86_64"),
            Path::new("/usr/bin/prlimit"),
            &["{artifact}".to_owned(), "--version".to_owned()],
            scratch,
        );
        assert!(args.windows(1).any(|w| w == ["--unshare-all"]));
        let limited = resource_limited_arguments(Path::new("/usr/bin/bwrap"), &args);
        assert!(limited.contains(&"--cpu=5:5".to_owned()));
        assert!(limited.contains(&"--as=536870912:536870912".to_owned()));
        assert!(limited
            .iter()
            .take_while(|arg| arg.as_str() != "--")
            .all(|arg| arg.as_str() != "--nproc=64:64"));
        assert!(limited.contains(&"--nofile=32:32".to_owned()));
        assert!(limited.contains(&"--fsize=1048576:1048576".to_owned()));
        assert!(limited.contains(&"--core=0:0".to_owned()));
        assert_eq!(limited[5..8], ["--", "/usr/bin/bwrap", "--unshare-all"]);
        assert!(args.windows(4).any(|w| {
            w[0] == "/usr/bin/prlimit"
                && w[1] == "--nproc=64:64"
                && w[2] == "--"
                && w[3] == "/usr/bin/qemu-x86_64"
        }));
        assert!(!args.iter().any(|a| a == "--rlimit"));
        assert!(args.windows(3).any(|w| w == ["--ro-bind", original.to_str().unwrap(), "/tmp/work/artifact"]));
        assert!(args.contains(&"/tmp/work/artifact".to_owned()));
        assert!(!args.iter().any(|a| a == "--share-net"));
        assert_eq!(args.last().map(String::as_str), Some("--version"));
    }
    #[test]
    fn saved_corpus_and_minimized_cases_load_from_disposable_records() {
        let (dir, _, _) = fixture_pair();
        let id = "replay-0123456789abcdef0123";
        let bytes = vec![0, 3, 255];
        let provenance = json!({"fixture":true});
        fs::write(
            dir.0.join(format!("{id}-corpus.json")),
            serde_json::to_vec(&json!({"inputs":[{"bytes":bytes,"sha256":hash(&bytes)}],"provenance":provenance})).unwrap(),
        )
        .unwrap();
        fs::write(
            dir.0.join(format!("{id}-minimized.json")),
            serde_json::to_vec(&json!({"cases":[{"bytes":bytes,"sha256":hash(&bytes)}],"provenance":provenance})).unwrap(),
        )
        .unwrap();
        assert_eq!(load_cases(&dir.0, id, false).unwrap(), vec![bytes.clone()]);
        assert_eq!(load_cases(&dir.0, id, true).unwrap(), vec![bytes]);
    }
    #[test]
    fn saved_case_hash_tampering_is_rejected() {
        let (dir, _, _) = fixture_pair();
        let id = "replay-0123456789abcdef0123";
        fs::write(dir.0.join(format!("{id}-corpus.json")), br#"{"inputs":[{"bytes":[1,2,3],"sha256":"bad"}]}"#).unwrap();
        assert!(load_cases(&dir.0, id, false).is_err());
    }
    #[test]
    fn record_creation_is_immutable_and_read_back_verified() {
        let (dir, _, _) = fixture_pair();
        let record = json!({"status":"compared","provenance":{"fixture":true}});
        create_record(&dir.0, "record.json", &record).unwrap();
        let expected = serde_json::to_vec_pretty(&record).unwrap();
        assert_eq!(fs::read(dir.0.join("record.json")).unwrap(), expected);
        assert!(create_record(&dir.0, "record.json", &json!({"different":true})).is_err());
    }
    #[test]
    fn saved_replay_provenance_must_match_execution_identity() {
        let saved = json!({"project":"/tmp/project","original_sha256":"a","candidate_sha256":"b","emulator_sha256":"c","sandbox_runner_sha256":"d","resource_limiter_sha256":"p","argv":["{artifact}"],"evidence":[{"evidence_id":"e1"}]});
        assert!(provenance_matches(&saved, &saved));
        let mut changed = saved.clone();
        changed["candidate_sha256"] = json!("changed");
        assert!(!provenance_matches(&saved, &changed));
        changed = saved.clone();
        changed["argv"] = json!(["{artifact}", "different"]);
        assert!(!provenance_matches(&saved, &changed));
        changed = saved.clone();
        changed["evidence"] = json!([]);
        assert!(!provenance_matches(&saved, &changed));
    }
    #[test]
    fn disposable_elf_runs_and_replays_under_qemu_with_provenance() {
        if std::env::consts::ARCH != "x86_64" {
            eprintln!("skipped: end-to-end fixture test currently requires an x86_64 host");
            return;
        }
        let (Some(emulator), Some(bubblewrap), Some(prlimit), Some(compiler)) = (which("qemu-x86_64"), which("bwrap"), which("prlimit"), which("cc")) else {
            eprintln!("skipped: qemu-x86_64, bubblewrap, prlimit, and a C compiler are required for this integration test");
            return;
        };
        let root = Scratch::create().unwrap();
        let source = root.0.join("fixture.c");
        let original = root.0.join("original");
        let candidate = root.0.join("candidate");
        fs::write(
            &source,
            br#"
#include <stdio.h>
#include <sys/resource.h>
int main(void) {
    struct rlimit limit;
    if (getrlimit(RLIMIT_NPROC, &limit) != 0) return 3;
    printf("nproc:%llu:%llu%c", (unsigned long long)limit.rlim_cur, (unsigned long long)limit.rlim_max, 10);
    unsigned char b[4096];
    size_t n = fread(b, 1, sizeof b, stdin);
    printf("%zu:", n);
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
    putchar(10);
    return ferror(stdin) ? 2 : 0;
}
"#,
        )
        .unwrap();
        let static_build = std::process::Command::new(&compiler).args(["-static", "-O2", "-o"]).arg(&original).arg(&source).output().unwrap();
        let build = if static_build.status.success() {
            static_build
        } else {
            std::process::Command::new(&compiler).args(["-O2", "-o"]).arg(&original).arg(&source).output().unwrap()
        };
        assert!(build.status.success(), "disposable C fixture failed to compile: {}", String::from_utf8_lossy(&build.stderr));
        fs::copy(&original, &candidate).unwrap();
        let original_hash = file_hash(&original).unwrap();
        let candidate_hash = file_hash(&candidate).unwrap();
        assert_eq!(original_hash, candidate_hash, "integration fixture pair must be hash-matched");
        let input = vec![0, 17, 34, 51, 255];
        let argv = vec!["{artifact}".to_owned()];
        let cancel: std::sync::Arc<dyn Fn() -> bool + Send + Sync> = std::sync::Arc::new(|| false);
        let first_original = execute("original", &original, &candidate, &emulator, &bubblewrap, &prlimit, &argv, &input, cancel.clone()).unwrap();
        let first_candidate = execute("candidate", &original, &candidate, &emulator, &bubblewrap, &prlimit, &argv, &input, cancel.clone()).unwrap();
        assert_ne!(first_original["sandbox_setup_failed"], true, "bubblewrap setup failed: {}", first_original["stderr"]);
        assert_ne!(first_candidate["sandbox_setup_failed"], true, "bubblewrap setup failed: {}", first_candidate["stderr"]);
        assert_eq!(first_original["exit_code"], 0);
        assert_eq!(first_candidate["exit_code"], 0);
        assert_eq!(first_original["stdout"], first_candidate["stdout"]);
        let stdout_text = |observation: &Value| {
            let bytes = observation["stdout"]
                .as_array()
                .unwrap()
                .iter()
                .map(|byte| byte.as_u64().unwrap() as u8)
                .collect::<Vec<_>>();
            String::from_utf8(bytes).unwrap()
        };
        let original_stdout = stdout_text(&first_original);
        let candidate_stdout = stdout_text(&first_candidate);
        assert!(
            original_stdout.starts_with("nproc:64:64\n"),
            "QEMU target must observe RLIMIT_NPROC=64:64: {}",
            original_stdout
        );
        assert!(
            candidate_stdout.starts_with("nproc:64:64\n"),
            "QEMU target must observe RLIMIT_NPROC=64:64: {}",
            candidate_stdout
        );
        assert!(!first_original["syscalls"].as_array().unwrap().is_empty(), "QEMU syscall trace should be captured");
        assert!(!differs(&first_original, &first_candidate), "identical fixture pair must not diverge");

        let lab = root.0.join("differential-replay");
        fs::create_dir(&lab).unwrap();
        let inputs = vec![json!({"index":0,"sha256":hash(&input),"bytes":input.clone()})];
        let observations = vec![json!({"index":0,"original":first_original,"candidate":first_candidate,"diverges":false})];
        let provenance = json!({"test_fixture_only":true,"original_sha256":original_hash,"candidate_sha256":candidate_hash,"emulator_sha256":file_hash(&emulator).unwrap(),"sandbox_runner_sha256":file_hash(&bubblewrap).unwrap(),"resource_limiter_sha256":file_hash(&prlimit).unwrap(),"fixture_evidence":{"target_sha256":original_hash}});
        let record_id = save_replay_records(&lab, &provenance, &inputs, &observations, &[]).unwrap();
        let loaded = load_cases(&lab, &record_id, false).unwrap();
        assert_eq!(loaded, vec![input.clone()]);
        let saved_observations: Value = serde_json::from_slice(&fs::read(lab.join(format!("{record_id}-observations.json"))).unwrap()).unwrap();
        assert_eq!(saved_observations["provenance"]["original_sha256"], original_hash);
        assert_eq!(saved_observations["provenance"]["candidate_sha256"], candidate_hash);
        let replay_original = execute("original", &original, &candidate, &emulator, &bubblewrap, &prlimit, &argv, &loaded[0], cancel.clone()).unwrap();
        let replay_candidate = execute("candidate", &original, &candidate, &emulator, &bubblewrap, &prlimit, &argv, &loaded[0], cancel).unwrap();
        assert_ne!(replay_original["sandbox_setup_failed"], true);
        assert_ne!(replay_candidate["sandbox_setup_failed"], true);
        assert!(!differs(&replay_original, &replay_candidate), "saved-corpus replay must remain equivalent");
    }
}
