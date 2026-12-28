//! Local-only deterministic scaffold planning and create-only application.
//! No remote fetching, template hooks, package installs, command execution, or overwrite mode exists.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_FILES: usize = 512;
pub const MAX_FILE_BYTES: usize = 1024 * 1024;
pub const MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;
const PROVENANCE_PATH: &str = ".scaffold/provenance.json";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TemplateFile {
    pub path: String,
    pub contents: Vec<u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScaffoldPlan {
    pub project_root: String,
    pub template_id: String,
    pub requested_ref: String,
    pub resolved_revision: String,
    pub destination: String,
    pub files: Vec<TemplateFile>,
    pub content_sha256: String,
}

fn safe_relative(path: &str) -> Result<PathBuf, String> {
    if path.is_empty() || path.len() > 4096 || path.contains('\\') {
        return Err(
            "Template and destination paths must be bounded, non-empty POSIX-relative paths."
                .into(),
        );
    }
    let parsed = Path::new(path);
    if parsed.is_absolute()
        || parsed
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(format!("Unsafe relative path `{path}`."));
    }
    for component in parsed.components() {
        let name = component.as_os_str().to_string_lossy();
        let lower = name.to_ascii_lowercase();
        if lower == ".git"
            || lower == ".localloop"
            || lower == ".scaffold"
            || lower == ".env"
            || lower.starts_with(".env.")
            || lower.contains("credential")
            || lower.contains("secret")
        {
            return Err(format!("Reserved or sensitive path component `{name}`."));
        }
    }
    Ok(parsed.to_path_buf())
}

fn canonical_project(root: &Path) -> Result<PathBuf, String> {
    let canonical =
        fs::canonicalize(root).map_err(|error| format!("Cannot resolve project root: {error}"))?;
    if !canonical.is_dir() {
        return Err("Project root must be a directory.".into());
    }
    Ok(canonical)
}

fn validate_metadata(
    template_id: &str,
    requested_ref: &str,
    resolved_revision: &str,
) -> Result<(), String> {
    for (name, value) in [
        ("template_id", template_id),
        ("requested_ref", requested_ref),
        ("resolved_revision", resolved_revision),
    ] {
        if value.trim().is_empty() || value.len() > 512 {
            return Err(format!(
                "`{name}` must be a non-empty value no longer than 512 bytes."
            ));
        }
    }
    Ok(())
}

fn validate_template_files(files: &[TemplateFile]) -> Result<(), String> {
    if files.is_empty() || files.len() > MAX_FILES {
        return Err(format!("Template must contain 1 to {MAX_FILES} files."));
    }
    let mut names = BTreeSet::new();
    let mut total = 0usize;
    for file in files {
        let relative = safe_relative(&file.path)?;
        if file.path == PROVENANCE_PATH {
            return Err(format!(
                "Template may not supply reserved provenance path {PROVENANCE_PATH}."
            ));
        }
        if !names.insert(relative) {
            return Err(format!("Duplicate template path `{}`.", file.path));
        }
        if file.contents.len() > MAX_FILE_BYTES {
            return Err(format!(
                "Template file `{}` exceeds the {}-byte limit.",
                file.path, MAX_FILE_BYTES
            ));
        }
        total = total
            .checked_add(file.contents.len())
            .ok_or("Template size overflow.")?;
    }
    if total > MAX_TOTAL_BYTES {
        return Err(format!(
            "Template exceeds the {}-byte total limit.",
            MAX_TOTAL_BYTES
        ));
    }
    Ok(())
}

fn digest(
    project_root: &str,
    destination: &str,
    template_id: &str,
    requested_ref: &str,
    resolved_revision: &str,
    files: &[TemplateFile],
) -> String {
    let mut ordered = files.iter().collect::<Vec<_>>();
    ordered.sort_by(|left, right| left.path.cmp(&right.path));
    let mut bytes = Vec::new();
    for field in [
        project_root.as_bytes(),
        destination.as_bytes(),
        template_id.as_bytes(),
        requested_ref.as_bytes(),
        resolved_revision.as_bytes(),
    ] {
        bytes.extend_from_slice(&(field.len() as u64).to_le_bytes());
        bytes.extend_from_slice(field);
    }
    for file in ordered {
        bytes.extend_from_slice(&(file.path.len() as u64).to_le_bytes());
        bytes.extend_from_slice(file.path.as_bytes());
        bytes.extend_from_slice(&(file.contents.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&file.contents);
    }
    crate::update_channel::sha256_hex(&bytes)
}

fn destination_path(root: &Path, destination: &str) -> Result<(PathBuf, PathBuf), String> {
    let relative = safe_relative(destination)?;
    let target = root.join(relative);
    let parent = target
        .parent()
        .ok_or("Destination must have an existing project-relative parent.")?;
    let canonical_parent = fs::canonicalize(parent)
        .map_err(|error| format!("Destination parent must already exist: {error}"))?;
    if !canonical_parent.starts_with(root) {
        return Err("Destination parent resolves outside the selected project.".into());
    }
    let metadata = fs::symlink_metadata(&target);
    match metadata {
        Ok(_) => {
            return Err(format!(
                "Destination already exists; refusing to overwrite {}.",
                target.display()
            ))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Cannot inspect destination: {error}")),
    }
    Ok((target, canonical_parent))
}

/// Build a deterministic preview. The destination and all of its parents must already be safe.
pub fn plan(
    project_root: impl AsRef<Path>,
    destination: &str,
    template_id: &str,
    requested_ref: &str,
    resolved_revision: &str,
    files: Vec<TemplateFile>,
) -> Result<ScaffoldPlan, String> {
    let root = canonical_project(project_root.as_ref())?;
    let project_root = root.to_string_lossy().into_owned();
    let _ = destination_path(&root, destination)?;
    validate_metadata(template_id, requested_ref, resolved_revision)?;
    validate_template_files(&files)?;
    let content_sha256 = digest(
        &project_root,
        destination,
        template_id,
        requested_ref,
        resolved_revision,
        &files,
    );
    Ok(ScaffoldPlan {
        project_root,
        template_id: template_id.to_owned(),
        requested_ref: requested_ref.to_owned(),
        resolved_revision: resolved_revision.to_owned(),
        destination: destination.to_owned(),
        files,
        content_sha256,
    })
}

fn create_staged_file(stage: &Path, relative: &str, contents: &[u8]) -> Result<(), String> {
    let relative = safe_relative(relative)?;
    let path = stage.join(relative);
    let parent = path.parent().ok_or("Template file has no parent.")?;
    fs::create_dir_all(parent)
        .map_err(|error| format!("Cannot create staged directory: {error}"))?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|error| format!("Cannot create staged file {}: {error}", path.display()))?;
    file.write_all(contents)
        .map_err(|error| format!("Cannot write staged file {}: {error}", path.display()))?;
    file.sync_all()
        .map_err(|error| format!("Cannot sync staged file {}: {error}", path.display()))
}

fn create_provenance(stage: &Path, contents: &[u8]) -> Result<(), String> {
    let directory = stage.join(".scaffold");
    fs::create_dir(&directory)
        .map_err(|error| format!("Cannot create provenance directory: {error}"))?;
    let path = directory.join("provenance.json");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|error| format!("Cannot create provenance file: {error}"))?;
    file.write_all(contents)
        .map_err(|error| format!("Cannot write provenance file: {error}"))?;
    file.sync_all()
        .map_err(|error| format!("Cannot sync provenance file: {error}"))
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple",
    target_os = "redox"
))]
fn publish_staged_directory(stage: &Path, target: &Path) -> io::Result<()> {
    rustix::fs::renameat_with(
        rustix::fs::CWD,
        stage,
        rustix::fs::CWD,
        target,
        rustix::fs::RenameFlags::NOREPLACE,
    )
    .map_err(io::Error::from)
}

#[cfg(target_os = "windows")]
fn publish_staged_directory(stage: &Path, target: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let stage: Vec<u16> = stage.as_os_str().encode_wide().chain(Some(0)).collect();
    let target: Vec<u16> = target.as_os_str().encode_wide().chain(Some(0)).collect();
    // Omitting MOVEFILE_REPLACE_EXISTING makes the same-volume move fail if target appeared.
    let moved = unsafe {
        windows_sys::Win32::Storage::FileSystem::MoveFileExW(stage.as_ptr(), target.as_ptr(), 0)
    };
    if moved == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple",
    target_os = "redox",
    target_os = "windows"
)))]
fn publish_staged_directory(_stage: &Path, _target: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Atomic no-replace directory publication is unsupported on this platform.",
    ))
}

/// Apply only a previously previewed plan whose digest is supplied back exactly by the caller.
/// The destination is created by a same-filesystem directory rename and must not exist.
pub fn apply(
    project_root: impl AsRef<Path>,
    plan: &ScaffoldPlan,
    approved_digest: &str,
) -> Result<Value, String> {
    let root = canonical_project(project_root.as_ref())?;
    let canonical_root = root.to_string_lossy().into_owned();
    if plan.project_root != canonical_root {
        return Err(
            "Scaffold plan belongs to a different canonical project root; re-preview there.".into(),
        );
    }
    safe_relative(&plan.destination)?;
    validate_metadata(
        &plan.template_id,
        &plan.requested_ref,
        &plan.resolved_revision,
    )?;
    validate_template_files(&plan.files)?;
    let expected = digest(
        &plan.project_root,
        &plan.destination,
        &plan.template_id,
        &plan.requested_ref,
        &plan.resolved_revision,
        &plan.files,
    );
    if plan.content_sha256 != expected || approved_digest != expected {
        return Err(
            "Scaffold plan digest mismatch; re-preview and explicitly approve the exact file plan."
                .into(),
        );
    }
    let (target, parent) = destination_path(&root, &plan.destination)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let stage = parent.join(format!(".keimkern-scaffold-{}-{nanos}", std::process::id()));
    fs::create_dir(&stage).map_err(|error| format!("Cannot create staging directory: {error}"))?;
    let build = (|| {
        for file in &plan.files {
            create_staged_file(&stage, &file.path, &file.contents)?;
        }
        let mut paths = plan
            .files
            .iter()
            .map(|file| file.path.clone())
            .collect::<Vec<_>>();
        paths.sort();
        let provenance = json!({
            "format_version": 1,
            "generator": "keimkern-local-scaffold",
            "template_id": plan.template_id,
            "requested_ref": plan.requested_ref,
            "resolved_revision": plan.resolved_revision,
            "content_sha256": expected,
            "files": {"count": plan.files.len(), "paths": paths},
            "network_fetch": false,
            "hooks_executed": false,
            "commands_executed": false
        });
        create_provenance(
            &stage,
            serde_json::to_vec_pretty(&provenance)
                .map_err(|error| error.to_string())?
                .as_slice(),
        )?;
        if fs::symlink_metadata(&target).is_ok() {
            return Err(format!(
                "Destination appeared during planning; refusing to overwrite {}.",
                target.display()
            ));
        }
        publish_staged_directory(&stage, &target)
            .map_err(|error| format!("Cannot atomically publish staged directory: {error}"))?;
        Ok(())
    })();
    if let Err(error) = build {
        let _ = fs::remove_dir_all(&stage);
        return Err(error);
    }
    Ok(json!({
        "destination": plan.destination,
        "content_sha256": expected,
        "files_created": plan.files.len(),
        "provenance": format!("{}/{}", plan.destination, PROVENANCE_PATH),
        "applied": true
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
                "scaffold-{}-{}",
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

    fn sample() -> Vec<TemplateFile> {
        vec![
            TemplateFile {
                path: "src/main.rs".into(),
                contents: b"fn main() {}\n".to_vec(),
            },
            TemplateFile {
                path: "README.md".into(),
                contents: b"# New project\n".to_vec(),
            },
        ]
    }

    #[test]
    fn preview_is_deterministic_and_does_not_write() {
        let temp = Temp::new();
        let a = plan(&temp.0, "new", "starter", "main", "0123", sample()).unwrap();
        let b = plan(&temp.0, "new", "starter", "main", "0123", sample()).unwrap();
        let different_destination =
            plan(&temp.0, "other", "starter", "main", "0123", sample()).unwrap();
        assert_eq!(a.content_sha256, b.content_sha256);
        assert_ne!(a.content_sha256, different_destination.content_sha256);
        assert!(!temp.0.join("new").exists());
        let other_project = Temp::new();
        assert!(apply(&other_project.0, &a, &a.content_sha256)
            .unwrap_err()
            .contains("different canonical project root"));
    }

    #[test]
    fn apply_requires_exact_digest_and_creates_provenance_without_overwriting() {
        let temp = Temp::new();
        let plan = plan(&temp.0, "new", "starter", "main", "0123", sample()).unwrap();
        assert!(apply(&temp.0, &plan, "wrong").is_err());
        let result = apply(&temp.0, &plan, &plan.content_sha256).unwrap();
        assert_eq!(result["applied"], true);
        assert_eq!(
            fs::read_to_string(temp.0.join("new/src/main.rs")).unwrap(),
            "fn main() {}\n"
        );
        assert!(temp.0.join("new/.scaffold/provenance.json").is_file());
        assert!(apply(&temp.0, &plan, &plan.content_sha256)
            .unwrap_err()
            .contains("refusing to overwrite"));
    }

    #[test]
    fn apply_revalidates_public_plan_bounds_before_staging() {
        let temp = Temp::new();
        let original = plan(&temp.0, "new", "starter", "main", "0123", sample()).unwrap();
        let reseal = |plan: &mut ScaffoldPlan| {
            plan.content_sha256 = digest(
                &plan.project_root,
                &plan.destination,
                &plan.template_id,
                &plan.requested_ref,
                &plan.resolved_revision,
                &plan.files,
            );
        };

        let mut oversized = original.clone();
        oversized.files[0].contents = vec![0; MAX_FILE_BYTES + 1];
        reseal(&mut oversized);
        assert!(apply(&temp.0, &oversized, &oversized.content_sha256)
            .unwrap_err()
            .contains("exceeds"));

        let mut duplicate = original.clone();
        duplicate.files.push(duplicate.files[0].clone());
        reseal(&mut duplicate);
        assert!(apply(&temp.0, &duplicate, &duplicate.content_sha256)
            .unwrap_err()
            .contains("Duplicate"));

        let mut reserved = original.clone();
        reserved.files[0].path = PROVENANCE_PATH.into();
        reseal(&mut reserved);
        assert!(apply(&temp.0, &reserved, &reserved.content_sha256).is_err());

        let mut too_many = original.clone();
        too_many.files = vec![
            TemplateFile {
                path: "file.txt".into(),
                contents: vec![]
            };
            MAX_FILES + 1
        ];
        reseal(&mut too_many);
        assert!(apply(&temp.0, &too_many, &too_many.content_sha256)
            .unwrap_err()
            .contains("files"));
        assert!(!temp.0.join("new").exists());
    }

    #[test]
    fn staged_publish_does_not_replace_a_destination_that_appears_late() {
        let temp = Temp::new();
        let stage = temp.0.join(".stage");
        let target = temp.0.join("new");
        fs::create_dir(&stage).unwrap();
        fs::write(stage.join("staged.txt"), "staged").unwrap();
        fs::create_dir(&target).unwrap();
        fs::write(target.join("concurrent.txt"), "keep").unwrap();

        assert!(publish_staged_directory(&stage, &target).is_err());
        assert_eq!(
            fs::read_to_string(target.join("concurrent.txt")).unwrap(),
            "keep"
        );
        assert!(!target.join("staged.txt").exists());
        assert_eq!(
            fs::read_to_string(stage.join("staged.txt")).unwrap(),
            "staged"
        );
    }

    #[test]
    fn rejects_traversal_duplicates_sensitive_paths_and_existing_destinations() {
        let temp = Temp::new();
        let bad = vec![TemplateFile {
            path: "../outside".into(),
            contents: vec![],
        }];
        assert!(plan(&temp.0, "new", "starter", "main", "0123", bad).is_err());
        let sensitive = vec![TemplateFile {
            path: ".env.local".into(),
            contents: vec![],
        }];
        assert!(plan(&temp.0, "new", "starter", "main", "0123", sensitive).is_err());
        fs::create_dir(temp.0.join("new")).unwrap();
        assert!(plan(&temp.0, "new", "starter", "main", "0123", sample())
            .unwrap_err()
            .contains("already exists"));
    }

    #[cfg(unix)]
    #[test]
    fn refuses_destination_parent_symlink_escape() {
        let temp = Temp::new();
        let outside = Temp::new();
        std::os::unix::fs::symlink(&outside.0, temp.0.join("linked")).unwrap();
        assert!(plan(&temp.0, "linked/new", "starter", "main", "0123", sample()).is_err());
    }
}
