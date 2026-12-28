//! Acquire a public GitHub template with an already-installed `degit` executable.
//!
//! `degit --no-actions` performs its documented source acquisition while disabling template actions.
//! Its `user/repo/subdirectory` source syntax is documented at
//! <https://github.com/Rich-Harris/degit/blob/master/docs/USAGE.md#clone-a-subdirectory>.
//! The fetched tree is staged, checked for plain regular files and size/path limits, then atomically
//! moved into the project's remote-scaffolds inbox. No project-root paths are overwritten.
use super::interaction_tools::approve_in;
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_evidence::{ErrorCode, ToolError};
use craft_anything_platform::process::Process;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

const TOOL: &str = "project_remote_scaffold_acquire";
const TREE_MAX: usize = 1024;
const FILE_MAX: u64 = 2 * 1024 * 1024;
const TOTAL_MAX: u64 = 20 * 1024 * 1024;
const OUTPUT_MAX: usize = 1024 * 1024;

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// Project folder shown by project_list or opened in the Harness.
    pub project: PathBuf,
    /// HTTPS URL of a public GitHub repository (github.com/owner/repository only). Uses the installed `degit` executable and network access; no package installation occurs.
    pub repository: String,
    /// Relative repository subdirectory to acquire; empty selects the repository root. `degit` uses its default branch when no branch is specified.
    #[serde(default)]
    pub subdirectory: String,
    /// Destination folder name, one plain path segment. Template actions are disabled with `--no-actions`.
    pub name: String,
}

pub fn specs() -> Vec<ToolSpec> {
    vec![ToolSpec {
        id: TOOL,
        title: "Acquire remote project scaffold",
        summary: "Acquire a public GitHub template with already-installed degit, with template actions disabled. Stages and validates plain files before copying into the listed project's inbox; does not execute generator or project code, install tools, or overwrite existing paths.",
        beginner: "Downloads a template into the project inbox without running its scripts.",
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
    let repo_part = parts.next().unwrap_or_default();
    let repo = repo_part.strip_suffix(".git").unwrap_or(repo_part);
    for segment in [owner, repo] {
        if segment.is_empty()
            || segment.len() > 100
            || !segment.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            || segment == "."
            || segment == ".."
        {
            return Err(ToolError::invalid("Repository owner and name must be plain GitHub path segments."));
        }
    }
    Ok(format!("{owner}/{repo}"))
}

fn safe_relative(input: &str, allow_empty: bool) -> Result<PathBuf, ToolError> {
    if input.is_empty() && allow_empty {
        return Ok(PathBuf::new());
    }
    let path = Path::new(input);
    if input.len() > 240
        || path.is_absolute()
        || path.components().any(|c| !matches!(c, Component::Normal(_)))
        || input.contains('\\')
        || input.split('/').any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(ToolError::invalid("Subdirectory must be a safe relative path using normal path segments only."));
    }
    Ok(path.to_path_buf())
}

fn validate_destination_name(input: &str) -> Result<PathBuf, ToolError> {
    let path = safe_relative(input, false)?;
    if path.components().count() != 1 || input.len() > 64 || input.starts_with('.') {
        return Err(ToolError::invalid("Destination name must be one non-hidden path segment of at most 64 bytes."));
    }
    if input.ends_with('.') || input.ends_with(' ') {
        return Err(ToolError::invalid("Destination name cannot end in a dot or space."));
    }

    // Windows reserves these device basenames even when a filename has an extension.
    let basename = input.split('.').next().unwrap_or(input).to_ascii_uppercase();
    let reserved =
        matches!(basename.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$" | "CLOCK$" | "COM¹" | "COM²" | "COM³" | "LPT¹" | "LPT²" | "LPT³")
            || (1..=9).any(|digit| basename == format!("COM{digit}") || basename == format!("LPT{digit}"));
    if reserved {
        return Err(ToolError::invalid("Destination name cannot use a Windows-reserved device basename."));
    }
    if !input.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')) {
        return Err(ToolError::invalid("Destination name must use only ASCII letters, digits, dots, hyphens, and underscores."));
    }
    Ok(path)
}

fn acquire(ctx: &mut Ctx<'_>, value: serde_json::Value) -> Result<ToolOutput, ToolError> {
    let p: Params = parse_params(value)?;
    let repository = validate_repository(&p.repository)?;
    let subdir = safe_relative(&p.subdirectory, true)?;
    let name = validate_destination_name(&p.name)?;
    let ws = open_listed(ctx, &p.project)?;
    // Require the exact executable. Never fall back to npx, npm, cargo installs, shells, or git.
    let degit = craft_anything_platform::which::which("degit").ok_or_else(|| {
        ToolError::new(ErrorCode::FeatureMissing, "The exact `degit` executable is not installed; no tool was installed.")
            .with_remediation("Install degit yourself and retry.")
    })?;
    let destination = ws.root.join("inbox").join("remote-scaffolds").join(&name);
    let approval = json!({
        "action": "acquire a remote project scaffold",
        "repository": repository,
        "subdirectory": p.subdirectory,
        "destination": destination,
        "executable": degit,
        "network_access": true,
        "template_actions_enabled": false,
        "limits": {"files": TREE_MAX, "file_bytes": FILE_MAX, "total_bytes": TOTAL_MAX},
    });
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        if let Err(reason) = approve_in(ctx, "Acquire remote scaffold", &approval, &ws.root)? {
            return Ok(ToolOutput::Value(json!({
                "status": "not_acquired",
                "approved": false,
                "network_accessed": false,
                "reason": reason,
            })));
        }
    }
    let inbox = ws.root.join("inbox");
    ensure_dir(&ws.root, &inbox)?;
    let parent = inbox.join("remote-scaffolds");
    ensure_dir(&ws.root, &parent)?;
    let dest = parent.join(&name);
    if std::fs::symlink_metadata(&dest).is_ok() {
        return Err(ToolError::invalid("The scaffold destination already exists; it will not be replaced."));
    }
    let temp = parent.join(format!(
        ".degit-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()
    ));
    std::fs::create_dir(&temp).map_err(|e| ToolError::io(temp.display(), e))?;
    let result = (|| {
        // degit receives its documented `owner/repo[/subdirectory]` source syntax,
        // not the HTTPS repository URL and not a branch suffix.
        let source = if subdir.as_os_str().is_empty() { repository.clone() } else { format!("{repository}/{}", subdir.to_string_lossy()) };
        ctx.report(Some(0.1), "Acquiring template with degit (network access; template actions disabled)…");
        let cancel = ctx.cancel.clone();
        let out = run_degit(&degit, &source, &temp, move || cancel.is_cancelled())?;
        if !out.success {
            return Err(ToolError::new(ErrorCode::ProgramFailed, "degit could not acquire the template.").with_remediation(out.end_text()));
        }
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::new(ErrorCode::Cancelled, "Remote scaffold acquisition was cancelled."));
        }
        let acquired = temp.join("acquired");
        let staging = temp.join("staging");
        std::fs::create_dir(&staging).map_err(|e| ToolError::io(staging.display(), e))?;
        let (count, bytes) = copy_checked(&acquired, &staging, ctx)?;
        if count == 0 {
            return Err(ToolError::new(ErrorCode::NotFound, "degit produced no regular template files."));
        }
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::new(ErrorCode::Cancelled, "Remote scaffold acquisition was cancelled."));
        }
        match publish_no_replace(&staging, &dest) {
            Ok(()) => Ok(
                json!({"status":"acquired","repository":p.repository,"subdirectory":p.subdirectory,"destination":dest,"files":count,"bytes":bytes,"acquisition_tool":"degit","network_accessed":true,"template_actions_enabled":false,"executed_template_code":false,"installed_tools":false}),
            ),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                Err(ToolError::invalid("A destination appeared during acquisition; no files were overwritten."))
            }
            Err(e) => Err(ToolError::io(dest.display(), e)),
        }
    })();
    let _ = std::fs::remove_dir_all(&temp);
    let _ = ctx.report(Some(1.0), "Remote scaffold acquisition finished.");
    result.map(ToolOutput::Value)
}

/// Reserve the final name atomically (unlike Unix rename, create_dir never replaces an existing
/// destination), then move validated entries into the directory we own. This works across targets.
fn publish_no_replace(staging: &Path, dest: &Path) -> std::io::Result<()> {
    std::fs::create_dir(dest)?;
    let result = (|| {
        for entry in std::fs::read_dir(staging)? {
            let entry = entry?;
            std::fs::rename(entry.path(), dest.join(entry.file_name()))?;
        }
        Ok(())
    })();
    if result.is_err() {
        // Remove only our reservation and only if empty; never recursively erase concurrent data.
        let _ = std::fs::remove_dir(dest);
    }
    result
}

fn run_degit(
    program: &Path,
    source: &str,
    temp: &Path,
    cancelled: impl Fn() -> bool + Send + Sync + 'static,
) -> Result<craft_anything_platform::process::Output, ToolError> {
    Process::new(program.as_os_str())
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", temp)
        .env("XDG_CACHE_HOME", temp.join("cache"))
        .args([OsStr::new(source), OsStr::new("acquired"), OsStr::new("--no-actions")])
        .cwd(temp)
        .timeout(Duration::from_secs(5 * 60))
        .stdout_cap(OUTPUT_MAX)
        .stderr_cap(OUTPUT_MAX)
        .cancel_when(cancelled)
        .label("degit template acquisition")
        .run()
}

fn copy_checked(source: &Path, target: &Path, ctx: &Ctx<'_>) -> Result<(usize, u64), ToolError> {
    let meta = std::fs::symlink_metadata(source).map_err(|e| ToolError::io(source.display(), e))?;
    if !meta.file_type().is_dir() || meta.file_type().is_symlink() {
        return Err(ToolError::invalid("degit output is not a plain directory."));
    }
    let mut stack = vec![(source.to_path_buf(), target.to_path_buf())];
    let mut files = 0usize;
    let mut total = 0u64;
    while let Some((from, to)) = stack.pop() {
        for entry in std::fs::read_dir(&from).map_err(|e| ToolError::io(from.display(), e))? {
            if ctx.cancel.is_cancelled() {
                return Err(ToolError::new(ErrorCode::Cancelled, "Remote scaffold acquisition was cancelled."));
            }
            let entry = entry.map_err(|e| ToolError::io(from.display(), e))?;
            let name = entry.file_name();
            if name.to_string_lossy().contains(['/', '\\']) || name == "." || name == ".." {
                return Err(ToolError::invalid("Template contains an unsafe path."));
            }
            let src = entry.path();
            let dst = to.join(&name);
            let m = std::fs::symlink_metadata(&src).map_err(|e| ToolError::io(src.display(), e))?;
            if m.file_type().is_symlink() {
                return Err(ToolError::invalid("Template contains a symbolic link; acquisition was refused."));
            }
            if m.is_dir() {
                std::fs::create_dir(&dst).map_err(|e| ToolError::io(dst.display(), e))?;
                stack.push((src, dst));
            } else if m.is_file() {
                files += 1;
                if files > TREE_MAX {
                    return Err(ToolError::new(ErrorCode::OverLimit, "Template exceeds the 1,024-file limit."));
                }
                if m.len() > FILE_MAX {
                    return Err(ToolError::new(ErrorCode::OverLimit, "A template file exceeds the 2 MiB per-file limit."));
                }
                total = total.saturating_add(m.len());
                if total > TOTAL_MAX {
                    return Err(ToolError::new(ErrorCode::OverLimit, "Template exceeds the 20 MiB total file limit."));
                }
                std::fs::copy(&src, &dst).map_err(|e| ToolError::io(dst.display(), e))?;
            } else {
                return Err(ToolError::invalid("Template contains a non-regular file; acquisition was refused."));
            }
        }
    }
    Ok((files, total))
}

fn ensure_dir(root: &Path, path: &Path) -> Result<(), ToolError> {
    match std::fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_dir() && !m.file_type().is_symlink() => Ok(()),
        Ok(_) => Err(ToolError::invalid("Scaffold storage path contains a non-directory or symbolic link.")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir(path).map_err(|e| ToolError::io(path.display(), e))?;
            let root = root.canonicalize().map_err(|e| ToolError::io(root.display(), e))?;
            let canonical = path.canonicalize().map_err(|e| ToolError::io(path.display(), e))?;
            if !canonical.starts_with(root) {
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
        assert_eq!(validate_repository("https://github.com/acme/demo").unwrap(), "acme/demo");
        assert_eq!(validate_repository("https://github.com/acme/demo.git").unwrap(), "acme/demo");
        assert!(validate_repository("https://github.com/acme/demo/").is_err());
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
    fn destination_names_reject_windows_device_basenames_including_extensions() {
        for name in [
            "CON",
            "con.txt",
            "PRN.log",
            "aux.backup.tar",
            "NUL.json",
            "COM1",
            "com9.txt",
            "LPT1",
            "lpt9.log",
            "CONIN$",
            "CONOUT$.txt",
            "CLOCK$",
            "COM¹",
            "LPT³.backup",
        ] {
            assert!(validate_destination_name(name).is_err(), "{name}");
        }
        assert!(validate_destination_name("CONsole").is_ok());
        assert!(validate_destination_name("COM10").is_ok());
    }
    #[test]
    fn destination_names_reject_windows_trailing_dot_and_space_aliases() {
        for name in ["project.", "project "] {
            assert!(validate_destination_name(name).is_err(), "{name}");
        }
        assert!(validate_destination_name("project").is_ok());
        assert!(validate_destination_name("project.tar.gz").is_ok());
    }
    #[test]
    fn subdirectory_accepts_normal_segments_only() {
        assert_eq!(safe_relative("templates/rust", true).unwrap(), PathBuf::from("templates/rust"));
        for s in ["../escape", "/absolute", "a/../b", "a\\b"] {
            assert!(safe_relative(s, false).is_err(), "{s}");
        }
        assert!(safe_relative("", true).unwrap().as_os_str().is_empty());
        assert!(safe_relative(&"a".repeat(241), true).is_err());
    }
    #[test]
    fn copies_only_bounded_regular_files_and_refuses_symlinks() {
        let base = std::env::temp_dir().join(format!("scaffold-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let src = base.join("src");
        let dst = base.join("dst");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir(&dst).unwrap();
        std::fs::write(src.join("README.md"), b"template").unwrap();
        let token = crate::tool::CancelToken::default();
        let mut session = crate::session::Session::default();
        let ctx = Ctx { tool: TOOL, session: &mut session, cancel: token, progress: &|_| {}, caller: crate::tool::Caller::Mcp };
        assert_eq!(copy_checked(&src, &dst, &ctx).unwrap(), (1, 8));
        assert_eq!(std::fs::read(dst.join("README.md")).unwrap(), b"template");
        let _ = std::fs::remove_dir_all(base);
    }

    struct Temp(PathBuf);
    impl Temp {
        fn new(label: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "remote-scaffold-{label}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
            ));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(unix)]
    fn fake_degit(body: &str) -> (Temp, PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        let t = Temp::new("fake");
        let exe = t.0.join("degit");
        std::fs::write(&exe, format!("#!/bin/sh\nprintf '%s\\n' \"$#|$1|$2|$3|$PWD|$HOME|$XDG_CACHE_HOME|${{SECRET:-unset}}\"\nprintf 'PATH:%s\\n' \"$PATH\"\n{body}\n")).unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o700)).unwrap();
        (t, exe)
    }

    #[cfg(unix)]
    #[test]
    fn run_degit_passes_argv_cwd_and_restricted_environment() {
        let (t, exe) = fake_degit("mkdir acquired; echo ok > acquired/file");
        let temp = t.0.join("work");
        std::fs::create_dir(&temp).unwrap();
        let out = run_degit(&exe, "acme/repo/templates/app", &temp, || false).unwrap();
        assert!(out.success);
        let args = String::from_utf8_lossy(&out.stdout);
        assert!(args.contains("3|acme/repo/templates/app|acquired|--no-actions|"));
        assert!(args.contains(&format!("|{}|{}|{}|unset", temp.display(), temp.display(), temp.join("cache").display())));
        assert!(args.lines().any(|line| line == format!("PATH:{}", std::env::var("PATH").unwrap())));
    }

    #[cfg(unix)]
    #[test]
    fn run_degit_failure_cancellation_and_output_caps() {
        let (t, e) = fake_degit("printf failure >&2; exit 7");
        let out = run_degit(&e, "a/b", &t.0, || false).unwrap();
        assert!(!out.success);
        assert!(out.end_text().contains("failure"));
        let (t, e) = fake_degit("head -c 1200000 /dev/zero; head -c 1200000 /dev/zero >&2");
        let out = run_degit(&e, "a/b", &t.0, || false).unwrap();
        assert!(out.stdout_truncated && out.stderr_truncated);
        assert!(out.stdout.len() <= OUTPUT_MAX && out.stderr.len() <= OUTPUT_MAX);
        let (t, e) = fake_degit("sleep 30");
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let f = flag.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            f.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        assert!(run_degit(&e, "a/b", &t.0, move || flag.load(std::sync::atomic::Ordering::SeqCst)).is_err());
    }

    #[test]
    fn publish_rejects_existing_and_concurrent_destinations() {
        let t = Temp::new("race");
        let stage = t.0.join("stage");
        std::fs::create_dir(&stage).unwrap();
        std::fs::write(stage.join("new"), b"new").unwrap();
        let dest = t.0.join("dest");
        std::fs::create_dir(&dest).unwrap();
        std::fs::write(dest.join("old"), b"old").unwrap();
        assert_eq!(publish_no_replace(&stage, &dest).unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(dest.join("old")).unwrap(), b"old");
        std::fs::remove_dir_all(&dest).unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
        let mut threads = Vec::new();
        for n in 0..2 {
            let b = barrier.clone();
            let s = stage.clone();
            let d = dest.clone();
            let f = stage.join(format!("f{n}"));
            std::fs::write(f, b"x").unwrap();
            threads.push(std::thread::spawn(move || {
                b.wait();
                publish_no_replace(&s, &d)
            }));
        }
        barrier.wait();
        let results: Vec<_> = threads.into_iter().map(|x| x.join().unwrap()).collect();
        assert_eq!(results.iter().filter(|x| x.is_ok()).count(), 1);
        assert!(dest.is_dir());
    }

    #[cfg(unix)]
    #[test]
    fn copy_rejects_symlink_and_oversized_file() {
        use std::os::unix::fs::symlink;
        let t = Temp::new("unsafe");
        let src = t.0.join("src");
        let dst = t.0.join("dst");
        std::fs::create_dir(&src).unwrap();
        std::fs::create_dir(&dst).unwrap();
        symlink("/etc/passwd", src.join("link")).unwrap();
        let mut session = crate::session::Session::default();
        let ctx = Ctx { tool: TOOL, session: &mut session, cancel: crate::tool::CancelToken::default(), progress: &|_| {}, caller: crate::tool::Caller::Mcp };
        assert!(copy_checked(&src, &dst, &ctx).is_err());
        std::fs::remove_file(src.join("link")).unwrap();
        std::fs::write(src.join("large"), vec![0; (FILE_MAX + 1) as usize]).unwrap();
        assert!(copy_checked(&src, &dst, &ctx).is_err());
    }
}
