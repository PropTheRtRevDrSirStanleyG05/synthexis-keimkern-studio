//! Project-local, append-only reverse evidence graphs and deterministic replay checks.
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use crate::workspace::Workspace;
use craft_anything_evidence::ToolError;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

const DIR: &str = "reverse-evidence-graph";
const ARTIFACT_LIMIT: u64 = 16 * 1024 * 1024;
const JSON_LIMIT: usize = 256 * 1024;
const RECORD_LIMIT: u64 = 1024 * 1024;
const MAX_RECORDS: usize = 4096;
const GRAPH_BYTES_LIMIT: u64 = 64 * 1024 * 1024;

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub project: PathBuf,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Hypothesis {
    pub project: PathBuf,
    pub id: String,
    pub kind: String,
    pub target_binary: PathBuf,
    pub statement: String,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub project: PathBuf,
    pub hypothesis_id: String,
    pub id: String,
    pub family: String,
    #[serde(default)]
    pub path: Option<PathBuf>,
    /// Optional existing Harness evidence ledger ID. When supplied, it takes precedence over path.
    #[serde(default)]
    pub harness_evidence_id: Option<String>,
    pub locator: String,
    pub tool: String,
    pub version: String,
    pub summary: String,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub project: PathBuf,
    pub hypothesis_id: String,
    pub id: String,
    pub input: Value,
    pub expected: Value,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Verify {
    pub project: PathBuf,
    pub hypothesis_id: String,
    pub case_id: String,
    pub actual: Value,
}
pub const HYPOTHESIS_TOOL: &str = "reverse_evidence_hypothesis_add";
pub const EVIDENCE_TOOL: &str = "reverse_evidence_evidence_add";
pub const CASE_TOOL: &str = "reverse_evidence_replay_case_add";
pub const VERIFY_TOOL: &str = "reverse_evidence_replay_verify";
pub const SUMMARY_TOOL: &str = "reverse_evidence_graph_summary";
pub fn specs() -> Vec<ToolSpec> {
    vec![
        spec(
            HYPOTHESIS_TOOL,
            "Add reverse-evidence hypothesis",
            "Append a function or struct hypothesis tied to a project-local target binary fingerprint.",
            schema_of::<Hypothesis>,
            hypothesis_add,
            Effects::WRITES_FILESYSTEM,
        ),
        spec(
            EVIDENCE_TOOL,
            "Link reverse evidence",
            "Append provenance for authenticated Harness evidence linked to a hypothesis; caller-described artifacts are not accepted.",
            schema_of::<Evidence>,
            evidence_add,
            Effects::WRITES_FILESYSTEM,
        ),
        spec(
            CASE_TOOL,
            "Add replay case",
            "Append bounded JSON input and expected output only after all three authenticated evidence families are linked; execution remains unavailable.",
            schema_of::<Case>,
            case_add,
            Effects::WRITES_FILESYSTEM,
        ),
        spec(
            VERIFY_TOOL,
            "Verify replay output",
            "Revalidate provenance and structurally compare caller-provided JSON with a saved expected value without persisting actual data; no executor is available.",
            schema_of::<Verify>,
            verify,
            Effects::READ_ONLY,
        ),
        spec(
            SUMMARY_TOOL,
            "Summarize reverse-evidence graph",
            "Read-only counts and evidence coverage for this project's reverse-evidence graph.",
            schema_of::<Project>,
            summary,
            Effects::READ_ONLY,
        ),
    ]
}
fn spec(id: &'static str, title: &'static str, summary: &'static str, input_schema: fn() -> Value, run: crate::tool::ToolFn, effects: Effects) -> ToolSpec {
    ToolSpec { id, title, summary, beginner: summary, toolset: Toolset::Projects, effects, requires: Requires::Ghidra, input_schema, run }
}
fn graph_dir(ws: &Workspace, create: bool) -> Result<Option<PathBuf>, ToolError> {
    let root = ws.root.canonicalize().map_err(|e| ToolError::io(ws.root.display(), e))?;
    let inbox = root.join("inbox");
    let graph = inbox.join(DIR);
    for d in [&inbox, &graph] {
        match fs::symlink_metadata(d) {
            Ok(m) if m.file_type().is_dir() && !m.file_type().is_symlink() => {}
            Ok(_) => return Err(ToolError::invalid("Graph directories must be real project-local directories.")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !create => return Ok(None),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => fs::create_dir(d).map_err(|x| ToolError::io(d.display(), x))?,
            Err(e) => return Err(ToolError::io(d.display(), e)),
        }
        if !d.canonicalize().map_err(|e| ToolError::io(d.display(), e))?.starts_with(&root) {
            return Err(ToolError::invalid("Graph storage must stay inside the project."));
        }
    }
    Ok(Some(graph))
}
fn id_ok(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
fn record_path(dir: &Path, kind: &str, id: &str) -> PathBuf {
    dir.join(format!("{kind}-{id}.json"))
}
fn write_new(dir: &Path, kind: &str, id: &str, value: &Value) -> Result<(), ToolError> {
    if !id_ok(id) {
        return Err(ToolError::invalid("IDs must be 1–64 ASCII letters, digits, underscores, or hyphens."));
    }
    let mut sealed = value.clone();
    {
        let obj = sealed.as_object_mut().ok_or_else(|| ToolError::invalid("Graph records must be JSON objects."))?;
        obj.remove("integrity_sha256");
    }
    let payload = serde_json::to_vec(&sealed).map_err(|e| ToolError::internal(e.to_string()))?;
    sealed
        .as_object_mut()
        .ok_or_else(|| ToolError::invalid("Graph records must be JSON objects."))?
        .insert("integrity_sha256".into(), Value::String(format!("{:x}", Sha256::digest(&payload))));
    let bytes = serde_json::to_vec_pretty(&sealed).map_err(|e| ToolError::internal(e.to_string()))?;
    if bytes.len() > JSON_LIMIT {
        return Err(ToolError::invalid("JSON record exceeds the 256 KB limit."));
    }
    let p = record_path(dir, kind, id);
    let mut count = 0_usize;
    let mut total = 0_u64;
    for entry in fs::read_dir(dir).map_err(|e| ToolError::io(dir.display(), e))? {
        let entry = entry.map_err(|e| ToolError::io(dir.display(), e))?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|e| ToolError::io(path.display(), e))?;
        if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() > RECORD_LIMIT {
            return Err(ToolError::invalid("Graph directory contains an unbounded or non-regular record."));
        }
        count += 1;
        total = total.saturating_add(metadata.len());
        if count >= MAX_RECORDS || total.saturating_add(bytes.len() as u64) > GRAPH_BYTES_LIMIT {
            return Err(ToolError::new(craft_anything_evidence::ErrorCode::OverLimit, "Graph exceeds its 4096-record or 64 MiB storage limit."));
        }
    }
    let mut f = OpenOptions::new().write(true).create_new(true).open(&p).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            ToolError::invalid("That record ID already exists; graph records are append-only.")
        } else {
            ToolError::io(p.display(), e)
        }
    })?;
    f.write_all(&bytes).and_then(|_| f.sync_all()).map_err(|e| ToolError::io(p.display(), e))
}
fn read_record(dir: &Path, kind: &str, id: &str) -> Result<Value, ToolError> {
    if !id_ok(id) {
        return Err(ToolError::invalid("Invalid record ID."));
    }
    let p = record_path(dir, kind, id);
    let m = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
    if !m.file_type().is_file() || m.file_type().is_symlink() || m.len() > RECORD_LIMIT {
        return Err(ToolError::invalid("Graph record is not a bounded regular file."));
    }
    let mut file = fs::File::open(&p).map_err(|e| ToolError::io(p.display(), e))?;
    let mut bytes = Vec::new();
    Read::by_ref(&mut file).take(RECORD_LIMIT + 1).read_to_end(&mut bytes).map_err(|e| ToolError::io(p.display(), e))?;
    if bytes.len() as u64 > RECORD_LIMIT {
        return Err(ToolError::invalid("Graph record grew beyond its read limit."));
    }
    let value: Value = serde_json::from_slice(&bytes).map_err(|e| ToolError::invalid(format!("Invalid graph record: {e}")))?;
    if value.get("format_version").and_then(Value::as_u64) != Some(1) {
        return Err(ToolError::invalid("Unsupported or missing graph record schema version."));
    }
    let digest = value
        .get("integrity_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| ToolError::invalid("Graph record has no integrity digest; legacy or modified records cannot be trusted."))?;
    let mut payload = value.clone();
    payload.as_object_mut().ok_or_else(|| ToolError::invalid("Graph record must be a JSON object."))?.remove("integrity_sha256");
    let encoded = serde_json::to_vec(&payload).map_err(|e| ToolError::internal(e.to_string()))?;
    let actual = format!("{:x}", Sha256::digest(&encoded));
    if digest != actual {
        return Err(ToolError::invalid("Graph record integrity check failed; refusing modified evidence."));
    }
    Ok(value)
}
fn safe_project_path(root: &Path, given: &Path) -> Result<PathBuf, ToolError> {
    if given.is_absolute() || given.components().any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_))) {
        return Err(ToolError::invalid("Artifact paths must be project-relative and may not traverse outside the project."));
    }
    let root = root.canonicalize().map_err(|e| ToolError::io(root.display(), e))?;
    let full = root.join(given);
    let mut current = root.clone();
    for c in given.components() {
        if let Component::Normal(n) = c {
            current.push(n);
            let m = fs::symlink_metadata(&current).map_err(|e| ToolError::io(current.display(), e))?;
            if m.file_type().is_symlink() {
                return Err(ToolError::invalid("Symlink artifacts and path components are not accepted."));
            }
        }
    }
    let full = full.canonicalize().map_err(|e| ToolError::io(full.display(), e))?;
    if !full.starts_with(&root) {
        return Err(ToolError::invalid("Artifact must remain inside the project."));
    }
    Ok(full)
}
fn artifact_matches(p: &Path, expected_sha256: &str, expected_size: u64) -> Result<bool, ToolError> {
    let (sha256, size) = hash_file(p)?;
    Ok(sha256 == expected_sha256 && size == expected_size)
}
fn hash_file(p: &Path) -> Result<(String, u64), ToolError> {
    let m = fs::symlink_metadata(p).map_err(|e| ToolError::io(p.display(), e))?;
    if !m.file_type().is_file() || m.file_type().is_symlink() || m.len() == 0 || m.len() > ARTIFACT_LIMIT {
        return Err(ToolError::invalid("Evidence and target files must be regular, non-empty files no larger than 16 MiB."));
    }
    let mut f = fs::File::open(p).map_err(|e| ToolError::io(p.display(), e))?;
    let mut h = Sha256::new();
    let mut b = [0; 65536];
    let mut size = 0;
    loop {
        let n = f.read(&mut b).map_err(|e| ToolError::io(p.display(), e))?;
        if n == 0 {
            break;
        }
        size += n as u64;
        if size > ARTIFACT_LIMIT {
            return Err(ToolError::invalid("Artifact exceeds the 16 MiB limit."));
        }
        h.update(&b[..n]);
    }
    Ok((format!("{:x}", h.finalize()), size))
}
fn verified_ghidra_target(engine: &str, analyzed_sha256: Option<&str>, expected_sha256: &str) -> bool {
    engine == "ghidra" && !expected_sha256.is_empty() && analyzed_sha256 == Some(expected_sha256)
}
fn app(ctx: &mut Ctx<'_>, project: &PathBuf) -> Result<Workspace, ToolError> {
    open_listed(ctx, project)
}
fn hypothesis_add(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Hypothesis = parse_params(v)?;
    if !id_ok(&p.id) || !matches!(p.kind.as_str(), "function" | "struct") || p.statement.trim().is_empty() || p.statement.len() > 4096 {
        return Err(ToolError::invalid("Use a valid ID and kind 'function' or 'struct'."));
    }
    let ws = app(ctx, &p.project)?;
    let file = safe_project_path(&ws.root, &p.target_binary)?;
    let (hash, size) = hash_file(&file)?;
    let rel = p.target_binary;
    let dir = graph_dir(&ws, true)?.unwrap();
    let val = json!({"format_version":1,"id":p.id,"kind":p.kind,"statement":p.statement,"target_binary":{"path":rel,"sha256":hash,"size":size}});
    write_new(&dir, "hypothesis", &p.id, &val)?;
    Ok(ToolOutput::Value(json!({"record":val,"created":true})))
}
fn evidence_add(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Evidence = parse_params(v)?;
    if !id_ok(&p.id) || !id_ok(&p.hypothesis_id) || !matches!(p.family.as_str(), "ghidra_static" | "runtime_trace" | "network_capture") {
        return Err(ToolError::invalid("Invalid ID or evidence family."));
    }
    let ws = app(ctx, &p.project)?;
    let dir = graph_dir(&ws, true)?.unwrap();
    let hypothesis = read_record(&dir, "hypothesis", &p.hypothesis_id)?;
    let target_sha256 =
        hypothesis["target_binary"]["sha256"].as_str().ok_or_else(|| ToolError::invalid("Hypothesis has no verified target artifact identity."))?;
    let evidence_id = p.harness_evidence_id.as_deref().ok_or_else(|| {
        ToolError::invalid("Evidence acquisition requires a saved Harness evidence ID; caller-described artifacts and tool metadata are not authenticated.")
    })?;
    let (hash, size, source) = {
        let session_root =
            ctx.session.project_root().ok_or_else(|| ToolError::invalid("Open the same project in the Harness to link a Harness evidence ID."))?;
        let expected = ws.root.canonicalize().map_err(|e| ToolError::io(ws.root.display(), e))?;
        let active = session_root.canonicalize().map_err(|e| ToolError::io(session_root.display(), e))?;
        if active != expected {
            return Err(ToolError::invalid("Harness evidence can only be linked from the currently open, authorized project."));
        }
        let ev = ctx.session.resolve_evidence(evidence_id)?;
        let recomputed = ev.compute_id()?;
        if ev.id != evidence_id || recomputed != evidence_id || !ev.verify() {
            return Err(ToolError::invalid("Harness evidence record failed its content identity check."));
        }
        if ev.environment.clean_room {
            return Err(ToolError::invalid("Clean Room evidence is outside this Ghidra Deep-mode workflow."));
        }
        if ev.operation.trim().is_empty() || ev.environment.engine_version.as_deref().unwrap_or("").trim().is_empty() {
            return Err(ToolError::invalid("Harness evidence must identify its producing operation and tool version."));
        }
        if p.family == "ghidra_static" && !verified_ghidra_target(&ev.environment.engine, ev.subject.sha256.as_deref(), target_sha256) {
            return Err(ToolError::invalid(
                "Ghidra evidence must be a content-verified session result whose analyzed target hash matches the hypothesis artifact.",
            ));
        }
        (
            recomputed.clone(),
            0u64,
            json!({"harness_evidence_id":evidence_id,"operation":ev.operation,"engine":ev.environment.engine,"engine_version":ev.environment.engine_version,"target_sha256":ev.subject.sha256,"record_digest":recomputed,"links":ev.links,"result_sha256":format!("{:x}",Sha256::digest(canonical(&ev.result)?))}),
        )
    };
    if p.locator.len() > 2048 || p.tool.len() > 256 || p.version.len() > 128 || p.summary.len() > 4096 {
        return Err(ToolError::invalid("Evidence metadata exceeds its size limit."));
    }
    if p.family == "ghidra_static" && source["engine"] != "ghidra" {
        return Err(ToolError::invalid("Static evidence must originate from the Ghidra Deep engine."));
    }
    let tool = source["engine"].as_str().unwrap_or("unknown");
    let version = source["engine_version"].as_str().unwrap_or("unknown");
    let val = json!({"format_version":1,"id":p.id,"hypothesis_id":p.hypothesis_id,"family":p.family,"target_sha256":target_sha256,"source":source,"sha256":hash,"size":size,"locator":p.locator,"tool":tool,"version":version,"summary":p.summary,"provenance_note":"Tool identity, output identity, target hash, and evidence links are bound to a verified Harness evidence record"});
    write_new(&dir, "evidence", &p.id, &val)?;
    Ok(ToolOutput::Value(json!({"record":val,"created":true})))
}
fn coverage(dir: &Path, hypothesis_id: &str) -> Result<Vec<String>, ToolError> {
    let mut out = Vec::new();
    let mut scanned = 0_usize;
    let mut total = 0_u64;
    for entry in fs::read_dir(dir).map_err(|e| ToolError::io(dir.display(), e))? {
        let entry = entry.map_err(|e| ToolError::io(dir.display(), e))?;
        scanned += 1;
        if scanned > MAX_RECORDS {
            return Err(ToolError::new(craft_anything_evidence::ErrorCode::OverLimit, "Graph record scan exceeds its 4096-entry limit."));
        }
        let n = entry.file_name().to_string_lossy().to_string();
        if !n.starts_with("evidence-") || !n.ends_with(".json") {
            continue;
        }
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|e| ToolError::io(path.display(), e))?;
        if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() > RECORD_LIMIT {
            return Err(ToolError::invalid("Evidence graph entry is not a bounded regular file."));
        }
        total = total.saturating_add(metadata.len());
        if total > GRAPH_BYTES_LIMIT {
            return Err(ToolError::new(craft_anything_evidence::ErrorCode::OverLimit, "Evidence graph scan exceeds 64 MiB."));
        }
        let evidence_id = n.trim_start_matches("evidence-").trim_end_matches(".json");
        let x = read_record(dir, "evidence", evidence_id)?;
        if x["hypothesis_id"] == hypothesis_id {
            if let Some(f) = x["family"].as_str() {
                if !out.iter().any(|s| s == f) {
                    out.push(f.to_string())
                }
            }
        }
    }
    out.sort();
    Ok(out)
}
fn case_add(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Case = parse_params(v)?;
    if !id_ok(&p.id) || !id_ok(&p.hypothesis_id) {
        return Err(ToolError::invalid("Invalid case or hypothesis ID."));
    }
    let ws = app(ctx, &p.project)?;
    let dir = graph_dir(&ws, true)?.unwrap();
    let _ = read_record(&dir, "hypothesis", &p.hypothesis_id)?;
    let cov = coverage(&dir, &p.hypothesis_id)?;
    let needed = ["ghidra_static", "runtime_trace", "network_capture"];
    if needed.iter().any(|x| !cov.iter().any(|f| f == x)) {
        return Err(ToolError::invalid("Replay cases require linked Ghidra static, runtime trace, and network capture evidence."));
    }
    let input = canonical(&p.input)?;
    let expected = canonical(&p.expected)?;
    if input.len().saturating_add(expected.len()) > JSON_LIMIT {
        return Err(ToolError::invalid("Combined replay input and expected JSON exceed the 256 KB limit."));
    }
    let mut evidence_refs = Vec::new();
    for family in ["ghidra_static", "runtime_trace", "network_capture"] {
        let mut found = None;
        let mut scanned = 0_usize;
        for entry in fs::read_dir(&dir).map_err(|e| ToolError::io(dir.display(), e))? {
            let entry = entry.map_err(|e| ToolError::io(dir.display(), e))?;
            scanned += 1;
            if scanned > MAX_RECORDS {
                return Err(ToolError::new(craft_anything_evidence::ErrorCode::OverLimit, "Evidence snapshot scan exceeds its 4096-entry limit."));
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("evidence-") && name.ends_with(".json") {
                let evidence_id = name.trim_start_matches("evidence-").trim_end_matches(".json");
                let record = read_record(&dir, "evidence", evidence_id)?;
                if record["hypothesis_id"] == p.hypothesis_id && record["family"] == family {
                    found =
                        Some(json!({"id":evidence_id,"sha256":record["sha256"],"tool":record["tool"],"version":record["version"],"source":record["source"]}));
                    break;
                }
            }
        }
        evidence_refs.push(found.ok_or_else(|| ToolError::invalid("Required evidence family disappeared during case creation."))?);
    }
    let val = json!({"format_version":1,"id":p.id,"hypothesis_id":p.hypothesis_id,"input":p.input,"expected":p.expected,"evidence_refs":evidence_refs});
    write_new(&dir, "case", &p.id, &val)?;
    Ok(ToolOutput::Value(json!({"record":val,"created":true})))
}
fn canonical(v: &Value) -> Result<Vec<u8>, ToolError> {
    let b = serde_json::to_vec(v).map_err(|e| ToolError::internal(e.to_string()))?;
    if b.len() > JSON_LIMIT {
        return Err(ToolError::invalid("JSON value exceeds the 256 KB limit."));
    }
    Ok(b)
}
fn verify(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Verify = parse_params(v)?;
    let ws = app(ctx, &p.project)?;
    let dir = graph_dir(&ws, false)?.ok_or_else(|| ToolError::invalid("No graph exists."))?;
    let case = read_record(&dir, "case", &p.case_id)?;
    if case["hypothesis_id"] != p.hypothesis_id {
        return Err(ToolError::invalid("Case does not belong to the requested hypothesis."));
    }
    let hypothesis = read_record(&dir, "hypothesis", &p.hypothesis_id)?;
    let target_rel = hypothesis["target_binary"]["path"].as_str().ok_or_else(|| ToolError::invalid("Hypothesis target path is missing."))?;
    let target_file = safe_project_path(&ws.root, Path::new(target_rel))?;
    let expected_hash = hypothesis["target_binary"]["sha256"].as_str().ok_or_else(|| ToolError::invalid("Hypothesis target hash is missing."))?;
    let expected_size = hypothesis["target_binary"]["size"].as_u64().ok_or_else(|| ToolError::invalid("Hypothesis target size is missing."))?;
    if !artifact_matches(&target_file, expected_hash, expected_size)? {
        return Err(ToolError::invalid("Original target artifact changed since hypothesis acquisition; replay is refused."));
    }
    let refs = case["evidence_refs"].as_array().ok_or_else(|| ToolError::invalid("Replay case has no bound evidence identities."))?;
    for reference in refs {
        let evidence_id = reference["id"].as_str().ok_or_else(|| ToolError::invalid("Replay case contains an invalid evidence reference."))?;
        let saved = read_record(&dir, "evidence", evidence_id)?;
        if saved["hypothesis_id"] != p.hypothesis_id
            || saved["sha256"] != reference["sha256"]
            || saved["tool"] != reference["tool"]
            || saved["version"] != reference["version"]
            || saved["source"] != reference["source"]
        {
            return Err(ToolError::invalid("Replay evidence identity no longer matches the case snapshot."));
        }
        let source_id =
            saved["source"]["harness_evidence_id"].as_str().ok_or_else(|| ToolError::invalid("Replay evidence lacks authenticated Harness provenance."))?;
        let current = ctx.session.resolve_evidence(source_id)?;
        if !current.verify()
            || current.compute_id()? != source_id
            || saved["source"]["result_sha256"] != format!("{:x}", Sha256::digest(canonical(&current.result)?))
        {
            return Err(ToolError::invalid("Harness evidence output changed or is no longer verifiable."));
        }
    }
    let expected = canonical(&case["expected"])?;
    let actual = canonical(&p.actual)?;
    Ok(ToolOutput::Value(
        json!({"comparison":"structural_json_only; deterministic execution unavailable","executed":false,"status":if expected==actual{"match"}else{"mismatch"},"expected_sha256":format!("{:x}",Sha256::digest(expected)),"actual_sha256":format!("{:x}",Sha256::digest(actual)),"pointer":"","actual_persisted":false}),
    ))
}
fn summary(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Project = parse_params(v)?;
    let ws = app(ctx, &p.project)?;
    let Some(dir) = graph_dir(&ws, false)? else { return Ok(ToolOutput::Value(json!({"hypotheses":0,"evidence":0,"cases":0,"graphs_present":false}))) };
    let mut hs = 0;
    let mut es = 0;
    let mut cs = 0;
    let mut items = Vec::new();
    let mut scanned = 0_usize;
    for e in fs::read_dir(&dir).map_err(|x| ToolError::io(dir.display(), x))? {
        let e = e.map_err(|x| ToolError::io(dir.display(), x))?;
        scanned += 1;
        if scanned > MAX_RECORDS {
            return Err(ToolError::new(craft_anything_evidence::ErrorCode::OverLimit, "Graph summary exceeds its 4096-entry limit."));
        }
        let n = e.file_name().to_string_lossy().to_string();
        if n.starts_with("hypothesis-") {
            hs += 1;
            let id = n.trim_start_matches("hypothesis-").trim_end_matches(".json");
            items.push(json!({"hypothesis_id":id,"evidence_families":coverage(&dir,id)?}));
        } else if n.starts_with("evidence-") {
            es += 1
        } else if n.starts_with("case-") {
            cs += 1
        }
    }
    Ok(ToolOutput::Value(
        json!({"hypotheses":hs,"evidence":es,"cases":cs,"items":items,"graphs_present":true,"provenance_note":"linked evidence is accepted only from content-verified Harness records"}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_is_structural_and_deterministic() {
        let a = json!({"x":[1,true]});
        let b = json!({"x":[1,true]});
        assert_eq!(canonical(&a).unwrap(), canonical(&b).unwrap());
        assert_ne!(canonical(&a).unwrap(), canonical(&json!({"x":[true,1]})).unwrap());
    }
    #[test]
    fn create_new_never_overwrites() {
        let t = tempfile::tempdir().unwrap();
        let v = json!({"format_version":1,"value":1});
        write_new(t.path(), "case", "one", &v).unwrap();
        assert!(write_new(t.path(), "case", "one", &json!({"format_version":1,"value":2})).is_err());
        assert_eq!(read_record(t.path(), "case", "one").unwrap()["value"], v["value"]);
    }
    #[test]
    fn record_tampering_is_rejected() {
        let t = tempfile::tempdir().unwrap();
        write_new(t.path(), "evidence", "one", &json!({"format_version":1,"id":"one","family":"runtime_trace"})).unwrap();
        let path = record_path(t.path(), "evidence", "one");
        let mut record: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        record["family"] = json!("network_capture");
        fs::write(&path, serde_json::to_vec(&record).unwrap()).unwrap();
        assert!(read_record(t.path(), "evidence", "one").is_err());
    }
    #[test]
    fn unsupported_record_schema_is_rejected_even_with_valid_digest() {
        let t = tempfile::tempdir().unwrap();
        write_new(t.path(), "hypothesis", "future", &json!({"format_version":2,"id":"future"})).unwrap();
        assert!(read_record(t.path(), "hypothesis", "future").unwrap_err().to_string().contains("schema version"));
    }
    #[test]
    fn synthetic_ghidra_evidence_must_match_engine_and_target() {
        let digest = format!("{:x}", Sha256::digest(b"synthetic-analyzed-binary"));
        assert!(verified_ghidra_target("ghidra", Some(&digest), &digest));
        assert!(!verified_ghidra_target("ghidra", None, &digest));
        assert!(!verified_ghidra_target("caller-label", Some(&digest), &digest));
        assert!(!verified_ghidra_target("ghidra", Some("different-target"), &digest));
    }
    #[test]
    fn original_artifact_tampering_invalidates_bound_provenance() {
        let t = tempfile::tempdir().unwrap();
        let f = t.path().join("target.bin");
        fs::write(&f, b"original target").unwrap();
        let (sha256, size) = hash_file(&f).unwrap();
        assert!(artifact_matches(&f, &sha256, size).unwrap());
        fs::write(&f, b"tampered target").unwrap();
        assert!(!artifact_matches(&f, &sha256, size).unwrap());
    }
    #[test]
    fn evidence_fingerprint_has_path_and_hash() {
        let t = tempfile::tempdir().unwrap();
        let f = t.path().join("evidence.txt");
        fs::write(&f, b"trace").unwrap();
        let (h, n) = hash_file(&f).unwrap();
        assert_eq!(n, 5);
        assert_eq!(h, format!("{:x}", Sha256::digest(b"trace")));
    }
    #[test]
    fn coverage_requires_all_families() {
        let t = tempfile::tempdir().unwrap();
        for (id, f) in [("a", "ghidra_static"), ("b", "runtime_trace")] {
            write_new(t.path(), "evidence", id, &json!({"format_version":1,"hypothesis_id":"h","family":f})).unwrap();
        }
        let c = coverage(t.path(), "h").unwrap();
        assert!(!["ghidra_static", "runtime_trace", "network_capture"].iter().all(|f| c.iter().any(|x| x == f)));
        write_new(t.path(), "evidence", "c", &json!({"format_version":1,"hypothesis_id":"h","family":"network_capture"})).unwrap();
        assert_eq!(coverage(t.path(), "h").unwrap().len(), 3);
    }
}
