//! Explicit create-only templates for project-visible living progress and decision records.
//! Initialization never overwrites an existing document and runs only when called directly.
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const PROGRESS_TEMPLATE: &str = r#"# Project progress

> Derived working notes, not the source of truth. Verify repository state and cited evidence before relying on this file.

## Current state
- Evidence as of: YYYY-MM-DD
- Branch / base commit / current commit: UNKNOWN — fill from the checked-out repository
- Worktree status: UNKNOWN — inspect before editing
- Feature status: Not assessed

## Recent verified work
- None recorded. Add 2–5 concise items with exact commit/checkpoint and evidence.

## Validation
- Not assessed. Record exact command, pass/fail/not-run, and relevant environment caveat.

## Risks and blockers
- None recorded; assess before work.

## Next actions
1. Verify branch, HEAD, worktree status, and this file's freshness.
2. Map a bounded scope and choose one small, independently verifiable step.

## Update rules
- Do not treat this file or Git history alone as proof. Link claims to observed commands, paths/lines, or immutable commits.
- Preserve human edits. If stale or conflicting, propose a diff/merge instead of overwriting.
- Keep secrets, credentials, private communications, and personal facts out of project-visible notes.
"#;

pub const DECISIONS_TEMPLATE: &str = r#"# Decisions

An index of durable, architecturally significant decisions. Keep one topic per record; do not use this file as a task log.

| ID | Decision | Status | Date | Record |
| --- | --- | --- | --- | --- |
| — | No decisions recorded yet | — | — | — |

## New decision record template

Create a separate Markdown file for each decision using the next zero-padded ID (for example, `docs/decisions/0001-short-title.md`). Update this index and link the record.

```markdown
# NNNN. Present-tense decision title

- Status: Proposed | Accepted | Deprecated | Superseded
- Date: YYYY-MM-DD

## Context
Problem, constraints, and evidence.

## Decision
The chosen direction and its boundaries.

## Alternatives considered
Options rejected and why.

## Consequences
Benefits, costs, and trade-offs.

## Evidence
Commits, issues, tests, benchmarks, or source documentation.

## Supersedes / superseded by
Links, or `None`.
```

## Maintenance
- Check repository identity, branch, HEAD, and worktree status before trusting linked records.
- Preserve decision history: change status and link superseding records instead of silently erasing rationale.
- Never put credentials, secrets, private personal facts, or private communications in these project-visible files.
"#;

/// Create root-level `PROGRESS.md` and `DECISIONS.md`, refusing any existing path.
pub fn initialize(project_root: impl AsRef<Path>) -> Result<Value, String> {
    let root = fs::canonicalize(project_root.as_ref())
        .map_err(|error| format!("Cannot resolve project root: {error}"))?;
    if !root.is_dir() {
        return Err("Project root must be a directory.".into());
    }
    let files = [
        ("PROGRESS.md", PROGRESS_TEMPLATE),
        ("DECISIONS.md", DECISIONS_TEMPLATE),
    ];
    for (relative, _) in files {
        match fs::symlink_metadata(root.join(relative)) {
            Ok(_) => {
                return Err(format!(
                    "Refusing to overwrite existing {}.",
                    root.join(relative).display()
                ))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "Cannot inspect {}: {error}",
                    root.join(relative).display()
                ))
            }
        }
    }
    let mut created: Vec<(PathBuf, &'static str)> = Vec::new();
    for (relative, contents) in files {
        let path = root.join(relative);
        let write_result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            file.write_all(contents.as_bytes())?;
            file.sync_all()
        })();
        if let Err(error) = write_result {
            for (created_path, expected) in created.iter().rev() {
                if fs::read(created_path).ok().as_deref() == Some(expected.as_bytes()) {
                    let _ = fs::remove_file(created_path);
                }
            }
            return Err(format!("Could not create {}: {error}", path.display()));
        }
        created.push((path, contents));
    }
    Ok(json!({
        "created": ["PROGRESS.md", "DECISIONS.md"],
        "written": true,
        "overwrite": false,
        "template_version": 1,
        "note": "Replace UNKNOWN fields only after checking repository evidence; updates remain user-reviewed."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "workflow-docs-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn initializes_both_documents_as_explicit_templates() {
        let temp = Temp::new();
        let result = initialize(&temp.0).unwrap();
        assert_eq!(result["overwrite"], false);
        assert_eq!(
            fs::read_to_string(temp.0.join("PROGRESS.md")).unwrap(),
            PROGRESS_TEMPLATE
        );
        assert_eq!(
            fs::read_to_string(temp.0.join("DECISIONS.md")).unwrap(),
            DECISIONS_TEMPLATE
        );
    }

    #[test]
    fn refuses_any_existing_document_without_changing_it_or_the_other_path() {
        let temp = Temp::new();
        fs::write(temp.0.join("PROGRESS.md"), "owner-edited").unwrap();
        assert!(initialize(&temp.0)
            .unwrap_err()
            .contains("Refusing to overwrite"));
        assert_eq!(
            fs::read_to_string(temp.0.join("PROGRESS.md")).unwrap(),
            "owner-edited"
        );
        assert!(!temp.0.join("DECISIONS.md").exists());
    }

    #[cfg(unix)]
    #[test]
    fn refuses_document_symlinks() {
        let temp = Temp::new();
        let elsewhere = temp.0.join("outside");
        fs::write(&elsewhere, "keep").unwrap();
        std::os::unix::fs::symlink(&elsewhere, temp.0.join("PROGRESS.md")).unwrap();
        assert!(initialize(&temp.0)
            .unwrap_err()
            .contains("Refusing to overwrite"));
        assert_eq!(fs::read_to_string(elsewhere).unwrap(), "keep");
    }
}
