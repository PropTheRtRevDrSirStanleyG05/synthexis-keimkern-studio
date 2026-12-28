//! Fetch a source template from GitHub without invoking its generator or project code.
//!
//! Only HTTPS GitHub repositories are accepted. Git is invoked with a fixed argv, hooks and
//! submodules disabled, a cleared environment, and no checkout. Files are read from Git objects
//! and copied as ordinary files; symlinks, submodules, unsafe paths and oversized trees are refused.
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_evidence::{ErrorCode, ToolError};
use craft_anything_platform::process::Process;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

const TOOL: &str = "project_remote_scaffold_acquire";
const TREE_MAX: usize = 1024;
const FILE_MAX: u64 = 2 * 1024 * 1024;
const TOTAL_MAX: u64 = 20 * 1024 * 1024;
const OUTPUT_MAX: usize = 4 * 1024 * 1024;
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// Project folder shown by project_list or opened in the Harness.
    pub project: PathBuf,
    /// HTTPS URL of a public GitHub repository (github.com/owner/repository only).
    pub repository: String,
    /// Relative subdirectory inside the repository; empty selects the repository root.
    #[serde(default)]
    pub subdirectory: String,
    /// Destination folder name, one plain path segment.
    pub name: String,
}
pub fn specs() -> Vec<ToolSpec> {
    vec![ToolSpec {
        id: TOOL,
        title: "Acquire remote project scaffold",
        summary: "Copy bounded plain files from a public GitHub repository into this listed project. Uses fixed Git commands, does not run generators, hooks, scripts, build steps, or install SDKs, and refuses symlinks, submodules, unsafe paths, existing destinations, and oversized templates.",
        beginner: "Copies template files from a GitHub repository without running them.",
        toolset: Toolset::Projects,
        effects: Effects::WRITES_FILESYSTEM.union(Effects::LAUNCHES_PROCESS).union(Effects::ACCESSES_NETWORK),
        requires: Requires::Nothing,
        input_schema: schema_of::<Params>,
        run: acquire,
    }]
}

fn validate_repository(input: &str) -> Result<String, ToolError> {
    let s = input.strip_prefix("https://github.com/").ok_or_else(|| ToolError::invalid("Only an HTTPS github.com/owner/repository URL is accepted."))?;
    if s.contains(['?', '#', '@', ':', '\\']) || s.split('/').count() != 2 {
        return Err(ToolError::invalid(
            "Repository must contain exactly an owner and repository path, without credentials, query, fragment, branch, or extra path.",
        ));
    }
    let mut parts = s.split('/');
    let owner = parts.next().unwrap_or_default();
    let mut repo = parts.next().unwrap_or_default();
    repo = repo.strip_suffix(".git").unwrap_or(repo);
    for segment in [owner, repo] {
        if segment.is_empty()
            || segment.len() > 100
            || !segment.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
            || segment == "."
            || segment == ".."
        {
            return Err(ToolError::invalid("Repository owner and name must be plain GitHub path segments."));
        }
    }
    Ok(format!("https://github.com/{owner}/{repo}.git"))
}
fn safe_relative(input: &str, allow_empty: bool) -> Result<PathBuf, ToolError> {
    if input.is_empty() && allow_empty {
        return Ok(PathBuf::new());
    }
    let path = Path::new(input);
    if path.is_absolute() || path.components().any(|c| !matches!(c, Component::Normal(_))) || input.contains('\\') {
        return Err(ToolError::invalid("Subdirectory must be a safe relative path using normal path segments only."));
    }
    Ok(path.to_path_buf())
}
fn run_git(ctx: &Ctx<'_>, git: &Path, cwd: &Path, args: &[String], label: &'static str) -> Result<craft_anything_platform::process::Output, ToolError> {
    let cancel = ctx.cancel.clone();
    let mut p = Process::new(git).env_clear();
    if let Some(path) = std::env::var_os("PATH") {
        p = p.env("PATH", path);
    }
    p = p.env("HOME", cwd).env("XDG_CONFIG_HOME", cwd).env("GIT_CONFIG_NOSYSTEM", "1").env("GIT_TERMINAL_PROMPT", "0");
    p.args(args)
        .cwd(cwd)
        .timeout(Duration::from_secs(5 * 60))
        .stdout_cap(OUTPUT_MAX)
        .stderr_cap(OUTPUT_MAX)
        .cancel_when(move || cancel.is_cancelled())
        .label(label)
        .run()
}
fn acquire(ctx: &mut Ctx<'_>, value: serde_json::Value) -> Result<ToolOutput, ToolError> {
    let p: Params = parse_params(value)?;
    let repository = validate_repository(&p.repository)?;
    let subdir = safe_relative(&p.subdirectory, true)?;
    let name = safe_relative(&p.name, false)?;
    if name.components().count() != 1 || p.name.len() > 64 || p.name.starts_with('.') {
        return Err(ToolError::invalid("Destination name must be one non-hidden path segment of at most 64 bytes."));
    }
    let ws = open_listed(ctx, &p.project)?;
    let git = craft_anything_platform::which::which("git").ok_or_else(|| {
        ToolError::new(ErrorCode::FeatureMissing, "Git is not installed; no tool was installed.").with_remediation("Install Git yourself and retry.")
    })?;
    let parent = ws.root.join("inbox/remote-scaffolds");
    ensure_dir(&ws.root, &ws.root.join("inbox"))?;
    ensure_dir(&ws.root, &parent)?;
    let dest = parent.join(&name);
    if std::fs::symlink_metadata(&dest).is_ok() {
        return Err(ToolError::invalid("The scaffold destination already exists; it will not be replaced."));
    }
    let temp = parent.join(format!(
        ".fetch-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()
    ));
    std::fs::create_dir(&temp).map_err(|e| ToolError::io(temp.display(), e))?;
    let result = (|| {
        ctx.report(Some(0.1), "Fetching Git objects from the validated GitHub repository…");
        let clone_args = vec![
            "-c".into(),
            "core.hooksPath=/dev/null".into(),
            "-c".into(),
            "protocol.ext.allow=never".into(),
            "-c".into(),
            "protocol.file.allow=never".into(),
            "clone".into(),
            "--depth".into(),
            "1".into(),
            "--no-checkout".into(),
            "--no-tags".into(),
            "--filter=blob:none".into(),
            repository.clone(),
            temp.join("repo").to_string_lossy().into_owned(),
        ];
        let out = run_git(ctx, &git, &temp, &clone_args, "remote scaffold fetch")?;
        if !out.success {
            return Err(ToolError::new(ErrorCode::ProgramFailed, "Git could not fetch the template repository.").with_remediation(out.end_text()));
        }
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::new(ErrorCode::Cancelled, "Remote scaffold acquisition was cancelled."));
        }
        let repo = temp.join("repo");
        let list_args = vec![
            "-c".into(),
            "core.hooksPath=/dev/null".into(),
            "-C".into(),
            repo.to_string_lossy().into_owned(),
            "ls-tree".into(),
            "-rz".into(),
            "--full-tree".into(),
            "HEAD".into(),
        ];
        let tree = run_git(ctx, &git, &temp, &list_args, "remote scaffold tree listing")?;
        if !tree.success {
            return Err(ToolError::new(ErrorCode::ProgramFailed, "Git could not inspect the fetched template tree.").with_remediation(tree.end_text()));
        }
        let root = std::str::from_utf8(&tree.stdout).map_err(|_| ToolError::invalid("Repository tree listing is not valid UTF-8."))?;
        let mut files = Vec::new();
        let mut total = 0u64;
        for record in root.split('\0').filter(|v| !v.is_empty()) {
            let (meta, path) = record.split_once('\t').ok_or_else(|| ToolError::invalid("Malformed repository tree entry."))?;
            let mut fields = meta.split_whitespace();
            let mode = fields.next().unwrap_or("");
            let kind = fields.next().unwrap_or("");
            let oid = fields.next().unwrap_or("");
            let path = safe_relative(path, false)?;
            let Some(relative) = path.strip_prefix(&subdir).ok() else {
                continue;
            };
            if relative.as_os_str().is_empty() {
                continue;
            }
            if kind == "tree" {
                continue;
            }
            if mode != "100644" && mode != "100755" || kind != "blob" || oid.len() != 40 || !oid.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(ToolError::invalid("Template contains a symlink, submodule, or unsupported Git object; acquisition was refused."));
            }
            if files.len() >= TREE_MAX {
                return Err(ToolError::new(ErrorCode::OverLimit, "Template exceeds the 1,024-file limit."));
            }
            files.push((relative.to_path_buf(), oid.to_string()));
        }
        if files.is_empty() {
            return Err(ToolError::new(ErrorCode::NotFound, "No regular files were found at that repository path."));
        }
        let staging = temp.join("staging");
        std::fs::create_dir(&staging).map_err(|e| ToolError::io(staging.display(), e))?;
        for (index, (relative, oid)) in files.iter().enumerate() {
            if ctx.cancel.is_cancelled() {
                return Err(ToolError::new(ErrorCode::Cancelled, "Remote scaffold acquisition was cancelled."));
            }
            let show_args = vec![
                "-c".into(),
                "core.hooksPath=/dev/null".into(),
                "-C".into(),
                repo.to_string_lossy().into_owned(),
                "cat-file".into(),
                "blob".into(),
                oid.clone(),
            ];
            let blob = run_git(ctx, &git, &temp, &show_args, "remote scaffold file read")?;
            if !blob.success {
                return Err(ToolError::new(ErrorCode::ProgramFailed, "Git could not read a template file."));
            }
            if blob.stdout.len() as u64 > FILE_MAX {
                return Err(ToolError::new(ErrorCode::OverLimit, "A template file exceeds the 2 MiB per-file limit."));
            }
            total = total.saturating_add(blob.stdout.len() as u64);
            if total > TOTAL_MAX {
                return Err(ToolError::new(ErrorCode::OverLimit, "Template exceeds the 20 MiB total file limit."));
            }
            let target = staging.join(relative);
            if let Some(dir) = target.parent() {
                std::fs::create_dir_all(dir).map_err(|e| ToolError::io(dir.display(), e))?;
            }
            std::fs::write(&target, &blob.stdout).map_err(|e| ToolError::io(target.display(), e))?;
            ctx.report(Some(0.2 + 0.7 * (index + 1) as f32 / files.len() as f32), format!("Acquired file {} of {}…", index + 1, files.len()));
        }
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::new(ErrorCode::Cancelled, "Remote scaffold acquisition was cancelled."));
        }
        match std::fs::rename(&staging, &dest) {
            Ok(()) => Ok(
                json!({"status":"acquired","repository":repository,"subdirectory":p.subdirectory,"destination":dest,"files":files.len(),"bytes":total,"executed_template_code":false,"installed_tools":false}),
            ),
            Err(e) if std::fs::symlink_metadata(&dest).is_ok() => {
                Err(ToolError::invalid("A destination appeared during acquisition; no files were overwritten."))
            }
            Err(e) => Err(ToolError::io(dest.display(), e)),
        }
    })();
    let _ = std::fs::remove_dir_all(&temp);
    let _ = ctx.report(Some(1.0), "Remote scaffold acquisition finished.");
    result.map(ToolOutput::Value)
}
fn ensure_dir(root: &Path, path: &Path) -> Result<(), ToolError> {
    match std::fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_dir() && !m.file_type().is_symlink() => Ok(()),
        Ok(_) => Err(ToolError::invalid("Scaffold storage path contains a non-directory or symbolic link.")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir(path).map_err(|e| ToolError::io(path.display(), e))?;
            let canonical_root = root.canonicalize().map_err(|e| ToolError::io(root.display(), e))?;
            let canonical = path.canonicalize().map_err(|e| ToolError::io(path.display(), e))?;
            if !canonical.starts_with(canonical_root) {
                return Err(ToolError::invalid("Scaffold storage escaped the project."));
            }
            Ok(())
        }
        Err(e) => Err(ToolError::io(path.display(), e)),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accepts_only_simple_https_github_repository_urls() {
        assert_eq!(validate_repository("https://github.com/acme/demo").unwrap(), "https://github.com/acme/demo.git");
        assert_eq!(validate_repository("https://github.com/acme/demo.git").unwrap(), "https://github.com/acme/demo.git");
        for s in [
            "http://github.com/a/b",
            "https://evil.example/a/b",
            "https://user@github.com/a/b",
            "https://github.com/a/b/tree/main",
            "https://github.com/a/b?x=1",
            "https://github.com/a/../b",
        ] {
            assert!(validate_repository(s).is_err(), "{s}");
        }
    }
    #[test]
    fn subdirectory_accepts_normal_segments_only() {
        assert_eq!(safe_relative("templates/rust", true).unwrap(), PathBuf::from("templates/rust"));
        for s in ["../escape", "/absolute", "a/../b", "a\\b"] {
            assert!(safe_relative(s, false).is_err(), "{s}");
        }
        assert!(safe_relative("", true).unwrap().as_os_str().is_empty());
    }
}
