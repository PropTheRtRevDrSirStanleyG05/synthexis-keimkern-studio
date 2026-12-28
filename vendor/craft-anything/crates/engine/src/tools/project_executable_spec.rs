//! Project-scoped, deterministic executable specifications over declared project files.
//!
//! The evaluator supports only bounded file-existence, literal-text, and JSON-Pointer assertions.
//! It does not execute project code, invoke a shell, access the network, or rewrite project files.

use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_evidence::{ErrorCode, ToolError};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::{Component, Path, PathBuf};

const STORAGE: &str = "executable-specs";
const MAX_CHECKS: usize = 128;
const MAX_TEXT: usize = 4096;
const MAX_FILE: u64 = 1024 * 1024;
const MAX_RECORD: usize = 512 * 1024;

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// A project folder shown by project_list or opened in the Harness.
    pub project: PathBuf,
    /// Stable, human-readable identifier for this specification.
    pub spec_id: String,
    pub goal: String,
    pub checks: Vec<Check>,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Check {
    pub id: String,
    pub assertion: Assertion,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Assertion {
    FileExists { path: PathBuf },
    FileContains { path: PathBuf, text: String },
    JsonPointerEquals { path: PathBuf, pointer: String, expected: Value },
}

#[derive(Debug, Serialize)]
struct SpecRecord<'a> {
    format_version: u32,
    spec_id: &'a str,
    goal: &'a str,
    checks: &'a [Check],
}

pub const TOOL: &str = "project_executable_spec_run";

pub fn specs() -> Vec<ToolSpec> {
    vec![ToolSpec {
        id: TOOL,
        title: "Run executable project specification",
        summary: "Evaluate a bounded project-scoped specification using file-existence, literal-text, and JSON-Pointer assertions against regular files beneath the generated app directory. Saves content-addressed immutable specification and result records. It does not execute project code, access the network, or change app files.",
        beginner: "Checks a small set of explicit project-file requirements and saves the result.",
        toolset: Toolset::Projects,
        effects: Effects::READ_ONLY.union(Effects::WRITES_FILESYSTEM),
        requires: Requires::Nothing,
        input_schema: schema_of::<Params>,
        run,
    }]
}

fn err(message: impl Into<String>) -> ToolError {
    ToolError::invalid(message)
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn valid_id(value: &str) -> bool {
    !value.is_empty() && value.len() <= 64 && value.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn safe_relative(path: &Path) -> bool {
    !path.as_os_str().is_empty() && path.components().all(|part| matches!(part, Component::Normal(_)))
}

fn validate(p: &Params) -> Result<(), ToolError> {
    if !valid_id(&p.spec_id) || p.goal.trim().is_empty() || p.goal.len() > MAX_TEXT {
        return Err(err("spec_id must be a bounded ASCII identifier and goal must contain 1–4096 bytes."));
    }
    if p.checks.is_empty() || p.checks.len() > MAX_CHECKS {
        return Err(ToolError::new(ErrorCode::OverLimit, "An executable specification must contain 1–128 checks."));
    }
    let mut ids = std::collections::BTreeSet::new();
    for check in &p.checks {
        if !valid_id(&check.id) || !ids.insert(check.id.as_str()) {
            return Err(err("Check IDs must be unique bounded ASCII identifiers."));
        }
        let (path, size_ok) = match &check.assertion {
            Assertion::FileExists { path } => (path, true),
            Assertion::FileContains { path, text } => (path, !text.is_empty() && text.len() <= MAX_TEXT),
            Assertion::JsonPointerEquals { path, pointer, expected } => {
                let expected_size = serde_json::to_vec(expected).map_err(|e| err(e.to_string()))?.len();
                (path, pointer.len() <= MAX_TEXT && (pointer.is_empty() || pointer.starts_with('/')) && expected_size <= MAX_TEXT * 4)
            }
        };
        if !safe_relative(path) || !size_ok {
            return Err(err("Check paths must be safe project-relative paths; assertion payloads must remain within their documented bounds."));
        }
    }
    let encoded = serde_json::to_vec(p).map_err(|e| err(e.to_string()))?;
    if encoded.len() > MAX_RECORD {
        return Err(ToolError::new(ErrorCode::OverLimit, "Executable specification exceeds 512 KiB."));
    }
    Ok(())
}

fn safe_file(app: &Path, rel: &Path) -> Result<Option<PathBuf>, ToolError> {
    if !safe_relative(rel) {
        return Err(err("Assertion path must be a nonempty project-relative path without traversal."));
    }
    let mut full = app.to_path_buf();
    let parts: Vec<_> = rel.components().collect();
    for (index, part) in parts.iter().enumerate() {
        full.push(part.as_os_str());
        match std::fs::symlink_metadata(&full) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(err("Executable-spec assertions refuse symlinks."));
                }
                if index + 1 < parts.len() && !metadata.is_dir() {
                    return Err(err("An assertion path component is not a directory."));
                }
                if index + 1 == parts.len() {
                    if !metadata.is_file() {
                        return Ok(None);
                    }
                    if metadata.len() > MAX_FILE {
                        return Err(ToolError::new(ErrorCode::OverLimit, "Assertion files are limited to 1 MiB."));
                    }
                    return Ok(Some(full));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(ToolError::io(full.display(), e)),
        }
    }
    Ok(None)
}

fn evaluate(app: &Path, checks: &[Check]) -> Result<Vec<Value>, ToolError> {
    let mut rows = Vec::with_capacity(checks.len());
    for check in checks {
        let (path, passed, file_sha256, detail) = match &check.assertion {
            Assertion::FileExists { path } => {
                let found = safe_file(app, path)?.is_some();
                (path, found, None, if found { "regular file exists" } else { "regular file is missing" })
            }
            Assertion::FileContains { path, text } => {
                let Some(full) = safe_file(app, path)? else {
                    rows.push(json!({"id":check.id,"passed":false,"detail":"regular file is missing"}));
                    continue;
                };
                let bytes = std::fs::read(&full).map_err(|e| ToolError::io(full.display(), e))?;
                let digest = sha(&bytes);
                let found = std::str::from_utf8(&bytes).is_ok_and(|s| s.contains(text));
                (path, found, Some(digest), if found { "literal text found" } else { "literal text not found or file is not UTF-8" })
            }
            Assertion::JsonPointerEquals { path, pointer, expected } => {
                let Some(full) = safe_file(app, path)? else {
                    rows.push(json!({"id":check.id,"passed":false,"detail":"regular file is missing or is not a file"}));
                    continue;
                };
                let bytes = std::fs::read(&full).map_err(|e| ToolError::io(full.display(), e))?;
                let digest = sha(&bytes);
                let actual: Result<Value, _> = serde_json::from_slice(&bytes);
                let found = actual.as_ref().ok().and_then(|value| value.pointer(pointer)) == Some(expected);
                (path, found, Some(digest), if found { "JSON Pointer equals expected value" } else { "JSON is invalid, pointer is absent, or value differs" })
            }
        };
        rows.push(json!({"id":check.id,"path":path,"passed":passed,"file_sha256":file_sha256,"detail":detail}));
    }
    Ok(rows)
}

fn ensure_storage(root: &Path) -> Result<PathBuf, ToolError> {
    let root = root.canonicalize().map_err(|e| ToolError::io(root.display(), e))?;
    let inbox = root.join("inbox");
    let dir = inbox.join(STORAGE);
    for path in [&inbox, &dir] {
        match std::fs::symlink_metadata(path) {
            Ok(metadata) if metadata.file_type().is_dir() && !metadata.file_type().is_symlink() => {}
            Ok(_) => return Err(err("Executable-spec storage paths must be real project-local directories.")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir(path).map_err(|e| ToolError::io(path.display(), e))?,
            Err(e) => return Err(ToolError::io(path.display(), e)),
        }
        if !path.canonicalize().map_err(|e| ToolError::io(path.display(), e))?.starts_with(&root) {
            return Err(err("Executable-spec storage escaped the project root."));
        }
    }
    Ok(dir)
}

fn save_immutable(dir: &Path, name: &str, bytes: &[u8]) -> Result<bool, ToolError> {
    let path = dir.join(name);
    let mut file = match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let metadata = std::fs::symlink_metadata(&path).map_err(|e| ToolError::io(path.display(), e))?;
            if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.len() > MAX_RECORD as u64 {
                return Err(err("Existing executable-spec record is not a bounded regular file."));
            }
            if std::fs::read(&path).map_err(|e| ToolError::io(path.display(), e))? == bytes {
                return Ok(false);
            }
            return Err(err("An executable-spec content ID already exists with different bytes; it was not replaced."));
        }
        Err(e) => return Err(ToolError::io(path.display(), e)),
    };
    if let Err(e) = std::io::Write::write_all(&mut file, bytes).and_then(|_| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(&path);
        return Err(ToolError::io(path.display(), e));
    }
    Ok(true)
}

fn run(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: Params = parse_params(params)?;
    validate(&p)?;
    let ws = open_listed(ctx, &p.project)?;
    let spec = SpecRecord { format_version: 1, spec_id: &p.spec_id, goal: &p.goal, checks: &p.checks };
    let spec_bytes = serde_json::to_vec_pretty(&spec).map_err(|e| ToolError::internal(e.to_string()))?;
    let spec_hash = sha(&spec_bytes);
    let app = ws.app_dir();
    let results = evaluate(&app, &p.checks)?;
    let passed = results.iter().filter(|row| row["passed"] == true).count();
    let report = json!({"format_version":1,"spec_id":p.spec_id,"goal":p.goal,"spec_sha256":spec_hash,"project":ws.root,"checks":results,"passed":passed,"total":p.checks.len(),"status":if passed == p.checks.len() {"pass"} else {"fail"},"execution":"declarative file assertions only; no project code executed"});
    let report_bytes = serde_json::to_vec_pretty(&report).map_err(|e| ToolError::internal(e.to_string()))?;
    if report_bytes.len() > MAX_RECORD {
        return Err(ToolError::new(ErrorCode::OverLimit, "Executable-spec result exceeds 512 KiB."));
    }
    let run_hash = sha(&report_bytes);
    let dir = ensure_storage(&ws.root)?;
    let spec_created = save_immutable(&dir, &format!("spec-{}-{spec_hash}.json", p.spec_id), &spec_bytes)?;
    let result_created = save_immutable(&dir, &format!("run-{}-{run_hash}.json", p.spec_id), &report_bytes)?;
    Ok(ToolOutput::Value(
        json!({"status":report["status"],"spec_id":p.spec_id,"spec_sha256":spec_hash,"run_sha256":run_hash,"passed":passed,"total":p.checks.len(),"spec_created":spec_created,"result_created":result_created,"result_path":dir.join(format!("run-{}-{run_hash}.json", p.spec_id)),"checks":report["checks"],"project_code_executed":false}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::{TargetRef, Workspace};
    use crate::{CallOptions, Caller, Engine};
    use serde_json::json;

    fn engine_for(dir: &Path, project: &Path) -> Engine {
        let mut session = crate::testing::session();
        session.settings.projects_dir = Some(dir.to_path_buf());
        session.settings.remember_project(project);
        Engine::new(session)
    }

    #[test]
    fn validates_bounds_and_project_relative_paths() {
        let p = Params {
            project: PathBuf::from("project"),
            spec_id: "smoke".into(),
            goal: "check output".into(),
            checks: vec![Check { id: "bad".into(), assertion: Assertion::FileExists { path: PathBuf::from("../outside") } }],
        };
        assert!(validate(&p).is_err());
    }

    #[test]
    fn runs_project_spec_and_saves_content_addressed_provenance_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::create(dir.path(), "Executable spec", "Disposable executable-spec fixture", TargetRef::None).unwrap();
        std::fs::create_dir_all(ws.app_dir().join("src")).unwrap();
        std::fs::write(ws.app_dir().join("src/lib.rs"), "pub fn answer() -> u8 { 42 }\n").unwrap();
        std::fs::write(ws.app_dir().join("contract.json"), br#"{"api":{"version":1,"ready":true}}"#).unwrap();
        let engine = engine_for(dir.path(), &ws.root);
        let params = json!({"project":ws.root,"spec_id":"basic-contract","goal":"verify source and JSON contract","checks":[
            {"id":"source-file","assertion":{"kind":"file_exists","path":"src/lib.rs"}},
            {"id":"function-text","assertion":{"kind":"file_contains","path":"src/lib.rs","text":"answer() -> u8 { 42 }"}},
            {"id":"api-version","assertion":{"kind":"json_pointer_equals","path":"contract.json","pointer":"/api/version","expected":1}},
            {"id":"ready","assertion":{"kind":"json_pointer_equals","path":"contract.json","pointer":"/api/ready","expected":true}}
        ]});
        let result = engine.call(TOOL, params.clone(), CallOptions::new(Caller::Cli)).unwrap().to_json()["result"].clone();
        assert_eq!(result["status"], "pass", "{result}");
        assert_eq!(result["passed"], 4);
        assert_eq!(result["project_code_executed"], false);
        let path = PathBuf::from(result["result_path"].as_str().unwrap());
        assert!(path.is_file());
        let saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved["spec_sha256"], result["spec_sha256"]);
        assert_eq!(saved["status"], "pass");
        let repeat = engine.call(TOOL, params, CallOptions::new(Caller::Cli)).unwrap().to_json()["result"].clone();
        assert_eq!(repeat["run_sha256"], result["run_sha256"]);
        assert_eq!(repeat["result_created"], false);
    }

    #[test]
    fn failed_assertions_are_recorded_without_exposing_file_contents() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::create(dir.path(), "Executable spec", "Disposable failure fixture", TargetRef::None).unwrap();
        std::fs::create_dir_all(ws.app_dir()).unwrap();
        std::fs::write(ws.app_dir().join("private.json"), br#"{"token":"fixture-only-secret"}"#).unwrap();
        let engine = engine_for(dir.path(), &ws.root);
        let result = engine
            .call(
                TOOL,
                json!({"project":ws.root,"spec_id":"must-fail","goal":"detect a mismatch","checks":[
                    {"id":"missing-value","assertion":{"kind":"json_pointer_equals","path":"private.json","pointer":"/token","expected":"not-the-token"}}
                ]}),
                CallOptions::new(Caller::Cli),
            )
            .unwrap()
            .to_json()["result"]
            .clone();
        assert_eq!(result["status"], "fail");
        assert_eq!(result.to_string().contains("fixture-only-secret"), false);
        assert!(Path::new(result["result_path"].as_str().unwrap()).is_file());
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlinked_assertion_paths() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let app = dir.path().join("app");
        std::fs::create_dir(&app).unwrap();
        let outside = dir.path().join("outside");
        std::fs::write(&outside, b"fixture").unwrap();
        symlink(&outside, app.join("linked")).unwrap();
        let checks = vec![Check { id: "link".into(), assertion: Assertion::FileExists { path: PathBuf::from("linked") } }];
        assert!(evaluate(&app, &checks).is_err());
    }
}
