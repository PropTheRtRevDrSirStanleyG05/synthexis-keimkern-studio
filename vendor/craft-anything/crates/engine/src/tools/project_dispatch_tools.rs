//! Disposable detached worktrees for bounded fresh-session tasks.
//! This safely prepares a handoff, but the current engine API has no external-agent session launcher.
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_evidence::{ErrorCode, ToolError};
use craft_anything_platform::process::Process;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};
const MAX_PACKET: usize = 64 * 1024;
const META_DIR: &str = ".keimkern-dispatch";
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrepareParams {
    pub project: PathBuf,
    pub task_id: String,
    pub base_commit: String,
    pub packet: Value,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CleanupParams {
    pub project: PathBuf,
    pub task_id: String,
}
pub fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            id: "project_dispatch_prepare",
            title: "Prepare isolated fresh-task worktree",
            summary: "Validate a bounded handoff, require an unchanged clean project at the exact base commit, and create a detached disposable worktree with a private packet. Prepares dispatch but does not launch an agent session or alter the main checkout's branch or commit.",
            beginner: "Prepares an isolated worktree and task handoff for a fresh session.",
            toolset: Toolset::Projects,
            effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM),
            requires: Requires::Nothing,
            input_schema: schema_of::<PrepareParams>,
            run: prepare,
        },
        ToolSpec {
            id: "project_dispatch_cleanup",
            title: "Clean up isolated task worktree",
            summary: "Remove only a registered dispatch worktree that is still clean. Any uncommitted or untracked output prevents cleanup; preserve and review it manually.",
            beginner: "Removes a clean disposable task worktree without discarding work.",
            toolset: Toolset::Projects,
            effects: Effects::LAUNCHES_PROCESS.union(Effects::WRITES_FILESYSTEM),
            requires: Requires::Nothing,
            input_schema: schema_of::<CleanupParams>,
            run: cleanup,
        },
    ]
}
fn git(root: &Path, args: &[&str]) -> Result<String, ToolError> {
    let out = Process::new("git").args(args).cwd(root).timeout(Duration::from_secs(30)).stdout_cap(64 * 1024).stderr_cap(16 * 1024).run_checked()?;
    Ok(out.stdout_text().trim().to_owned())
}
fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 48 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
fn roots(ctx: &Ctx<'_>, project: &Path) -> Result<(PathBuf, PathBuf), ToolError> {
    let ws = open_listed(ctx, project)?;
    let root = ws.root.canonicalize().map_err(|e| ToolError::io(project.display(), e))?;
    let common = git(&root, &["rev-parse", "--path-format=absolute", "--git-common-dir"])?;
    let meta = PathBuf::from(common).join(META_DIR);
    fs::create_dir_all(&meta).map_err(|e| ToolError::io(meta.display(), e))?;
    if fs::symlink_metadata(&meta).map_err(|e| ToolError::io(meta.display(), e))?.file_type().is_symlink() {
        return Err(ToolError::invalid("Dispatch metadata directory may not be a symlink."));
    }
    Ok((root, meta))
}
fn validate_packet(v: &Value) -> Result<(), ToolError> {
    let o = v.as_object().ok_or_else(|| ToolError::invalid("Task packet must be a JSON object."))?;
    for key in ["objective", "base_commit", "isolated_workspace", "integration_owner"] {
        if !o.get(key).and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty() && s.len() <= 4096) {
            return Err(ToolError::invalid(format!("Task packet needs a non-empty bounded `{key}`.")));
        }
    }
    for key in ["scope", "acceptance_criteria", "allowed_tools"] {
        if !o
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty() && a.len() <= 128 && a.iter().all(|v| v.as_str().is_some_and(|s| !s.trim().is_empty() && s.len() <= 4096)))
        {
            return Err(ToolError::invalid(format!("Task packet `{key}` must be a bounded non-empty string array.")));
        }
    }
    if o.get("clean_or_accounted_for_start").and_then(Value::as_bool) != Some(true)
        || o.get("preserve_uncommitted_output").and_then(Value::as_bool) != Some(true)
    {
        return Err(ToolError::invalid("Packet must confirm a clean/accounted start and preservation of all uncommitted output."));
    }
    Ok(())
}
fn create_new(path: &Path, bytes: &[u8]) -> Result<(), ToolError> {
    let mut f = fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| ToolError::io(path.display(), e))?;
    f.write_all(bytes).and_then(|_| f.sync_all()).map_err(|e| ToolError::io(path.display(), e))
}
fn prepare(ctx: &mut Ctx<'_>, value: Value) -> Result<ToolOutput, ToolError> {
    let p: PrepareParams = parse_params(value)?;
    if !valid_id(&p.task_id) {
        return Err(ToolError::invalid("task_id must be 1–48 ASCII letters, digits, '-' or '_' characters."));
    }
    if p.base_commit.len() != 40 && p.base_commit.len() != 64 {
        return Err(ToolError::invalid("base_commit must be a full 40- or 64-character object id."));
    }
    validate_packet(&p.packet)?;
    let packet = serde_json::to_vec_pretty(&p.packet).map_err(|e| ToolError::invalid(e.to_string()))?;
    if packet.len() > MAX_PACKET {
        return Err(ToolError::new(ErrorCode::OverLimit, "Handoff packet exceeds 64 KiB."));
    }
    if p.packet.get("base_commit").and_then(Value::as_str) != Some(&p.base_commit) {
        return Err(ToolError::invalid("Packet base_commit must exactly match the requested base_commit."));
    }
    let (root, meta) = roots(ctx, &p.project)?;
    if git(&root, &["rev-parse", "HEAD"])? != p.base_commit {
        return Err(ToolError::invalid("Project HEAD differs from requested base; refusing stale dispatch."));
    }
    if !git(&root, &["status", "--porcelain", "--untracked-files=all"])?.is_empty() {
        return Err(ToolError::invalid("Project has uncommitted or untracked changes; account for and preserve them before dispatch."));
    }
    if git(&root, &["rev-parse", "--verify", &format!("{}^{{commit}}", p.base_commit)])? != p.base_commit {
        return Err(ToolError::invalid("base_commit is not a fully resolved commit id."));
    }
    let wt = meta.join(&p.task_id);
    let packet_file = meta.join(format!("{}.json", p.task_id));
    let marker = meta.join(format!("{}.worktree", p.task_id));
    if wt.exists() || packet_file.exists() || marker.exists() {
        return Err(ToolError::invalid("Task id already exists; refusing to overwrite handoff or worktree."));
    }
    create_new(&packet_file, &packet)?;
    let add = Process::new("git")
        .args(["worktree", "add", "--detach", wt.to_str().ok_or_else(|| ToolError::invalid("Worktree path is not valid Unicode."))?, &p.base_commit])
        .cwd(&root)
        .timeout(Duration::from_secs(60))
        .stdout_cap(64 * 1024)
        .stderr_cap(16 * 1024)
        .run_checked();
    if let Err(e) = add {
        let _ = fs::remove_file(&packet_file);
        return Err(e);
    }
    let marker_data = json!({"format_version":1,"task_id":p.task_id,"base_commit":p.base_commit,"worktree":wt,"main_checkout":root});
    if let Err(e) = create_new(&marker, &serde_json::to_vec_pretty(&marker_data).unwrap_or_default()) {
        return Err(ToolError::internal(format!(
            "Worktree created at {} but registration failed: {}. Preserve it and inspect `git worktree list` before recovery.",
            wt.display(),
            e.message
        )));
    }
    Ok(ToolOutput::Value(
        json!({"prepared":true,"session_started":false,"worktree":wt,"packet":packet_file,"base_commit":p.base_commit,"main_checkout_unchanged":true,"next_step":"Start a genuinely fresh agent session using this worktree and packet; do not resume another task's conversation."}),
    ))
}
fn cleanup(ctx: &mut Ctx<'_>, value: Value) -> Result<ToolOutput, ToolError> {
    let p: CleanupParams = parse_params(value)?;
    if !valid_id(&p.task_id) {
        return Err(ToolError::invalid("Invalid task_id."));
    }
    let (root, meta) = roots(ctx, &p.project)?;
    let marker = meta.join(format!("{}.worktree", p.task_id));
    let data: Value = serde_json::from_slice(&fs::read(&marker).map_err(|e| ToolError::io(marker.display(), e))?)
        .map_err(|e| ToolError::invalid(format!("Invalid dispatch marker: {e}")))?;
    if data.get("format_version").and_then(Value::as_u64) != Some(1)
        || data.get("main_checkout").and_then(Value::as_str) != Some(root.to_str().unwrap_or_default())
        || data.get("task_id").and_then(Value::as_str) != Some(&p.task_id)
    {
        return Err(ToolError::invalid("Dispatch marker does not match this project and task id."));
    }
    let wt = PathBuf::from(data.get("worktree").and_then(Value::as_str).ok_or_else(|| ToolError::invalid("Marker lacks worktree path."))?);
    let parent = wt.parent().ok_or_else(|| ToolError::invalid("Invalid worktree path."))?.canonicalize().map_err(|e| ToolError::io(wt.display(), e))?;
    if parent != meta.canonicalize().map_err(|e| ToolError::io(meta.display(), e))? || wt.file_name().and_then(|s| s.to_str()) != Some(&p.task_id) {
        return Err(ToolError::invalid("Worktree path is outside managed directory."));
    }
    let listing = git(&root, &["worktree", "list", "--porcelain"])?;
    if !listing.lines().any(|l| l.strip_prefix("worktree ") == Some(wt.to_str().unwrap_or_default())) {
        return Err(ToolError::invalid("Registered worktree is absent from Git; preserve metadata and investigate."));
    }
    if !git(&wt, &["status", "--porcelain", "--untracked-files=all"])?.is_empty() {
        return Err(ToolError::invalid("Worktree has uncommitted or untracked output; cleanup refused. Preserve and review it manually."));
    }
    Process::new("git").args(["worktree", "remove", wt.to_str().unwrap_or_default()]).cwd(&root).timeout(Duration::from_secs(60)).run_checked()?;
    Ok(ToolOutput::Value(json!({"removed":true,"worktree":wt,"handoff_preserved":meta.join(format!("{}.json",p.task_id))})))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn task_ids_are_safe_path_components() {
        assert!(valid_id("parse-adapter_2"));
        for bad in ["", "..", "a/b", "a\\b", "é", "a "] {
            assert!(!valid_id(bad), "{bad:?}");
        }
    }
    #[test]
    fn packet_requires_scope_and_preservation() {
        let mut p = json!({"objective":"x","scope":["src/a.rs"],"acceptance_criteria":["test"],"allowed_tools":["cargo test"],"base_commit":"abc","isolated_workspace":"worktree","integration_owner":"owner","clean_or_accounted_for_start":true,"preserve_uncommitted_output":true});
        assert!(validate_packet(&p).is_ok());
        p["preserve_uncommitted_output"] = json!(false);
        assert!(validate_packet(&p).is_err());
        p["preserve_uncommitted_output"] = json!(true);
        p["scope"] = json!([]);
        assert!(validate_packet(&p).is_err());
    }
}
