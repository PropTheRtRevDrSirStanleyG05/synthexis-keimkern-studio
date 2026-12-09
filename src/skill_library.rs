use crate::training::{self, SeededContextModel};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_SKILL_NAME_BYTES: usize = 48;
const MAX_LIBRARY_SCAN_ENTRIES: usize = 256;
const MAX_DISPLAYED_SKILLS: usize = 64;

/// Resolve the platform-local directory used for model-only skill snapshots.
pub fn default_skill_library_dir() -> Result<PathBuf, String> {
    #[cfg(target_os = "windows")]
    {
        let data_home = env::var_os("LOCALAPPDATA")
            .or_else(|| env::var_os("APPDATA"))
            .ok_or_else(|| {
                "Could not find the Windows user application-data folder.".to_string()
            })?;
        Ok(PathBuf::from(data_home)
            .join("Synthexis KeimKern Studio")
            .join("skills"))
    }

    #[cfg(target_os = "macos")]
    {
        let home = env::var_os("HOME")
            .ok_or_else(|| "Could not find the current user's home folder.".to_string())?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("Synthexis KeimKern Studio")
            .join("skills"))
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let data_home = env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute());
        if let Some(data_home) = data_home {
            Ok(data_home.join("synthexis-keimkern-studio").join("skills"))
        } else {
            let home = env::var_os("HOME")
                .ok_or_else(|| "Could not find the current user's home folder.".to_string())?;
            Ok(PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("synthexis-keimkern-studio")
                .join("skills"))
        }
    }

    #[cfg(not(any(unix, target_os = "windows")))]
    {
        Err("The local Skill Library path is not configured for this platform.".to_string())
    }
}

/// Normalize a user-provided skill label into a path-safe, portable filename stem.
pub fn normalize_skill_name(name: &str) -> Result<String, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err(
            "Enter a skill name using letters, numbers, spaces, hyphens, or underscores.".into(),
        );
    }

    let mut normalized = String::new();
    let mut previous_separator = false;
    for character in name.chars() {
        if character.is_ascii_alphanumeric() {
            normalized.push(character.to_ascii_lowercase());
            previous_separator = false;
        } else if character.is_ascii_whitespace() || matches!(character, '-' | '_') {
            if !normalized.is_empty() && !previous_separator {
                normalized.push(if character == '_' { '_' } else { '-' });
            }
            previous_separator = true;
        } else {
            return Err(
                "Skill names may use only ASCII letters, numbers, spaces, hyphens, or underscores."
                    .into(),
            );
        }
    }
    while normalized.ends_with(['-', '_']) {
        normalized.pop();
    }
    if normalized.is_empty() || normalized.len() > MAX_SKILL_NAME_BYTES {
        return Err(format!(
            "Skill names must normalize to 1–{MAX_SKILL_NAME_BYTES} characters."
        ));
    }
    Ok(normalized)
}

/// Save an immutable numbered model checkpoint under a user-facing skill name.
pub fn lock_model_snapshot(
    library_dir: &Path,
    name: &str,
    model: &SeededContextModel,
) -> Result<PathBuf, String> {
    let base_path = skill_base_path(library_dir, name)?;
    fs::create_dir_all(library_dir)
        .map_err(|error| format!("Could not create the local Skill Library: {error}"))?;
    training::save_versioned_checkpoint(&base_path, model)
}

/// Load the most recent model-only snapshot stored under `name`.
pub fn load_latest_model_snapshot(
    library_dir: &Path,
    name: &str,
) -> Result<(PathBuf, SeededContextModel), String> {
    let base_path = skill_base_path(library_dir, name)?;
    training::load_latest_versioned_checkpoint(&base_path)
}

/// List base names in the local library; snapshot-version files are grouped by their base name.
pub fn list_skill_names(library_dir: &Path) -> Result<Vec<String>, String> {
    let entries = match fs::read_dir(library_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("Could not scan the local Skill Library: {error}")),
    };

    let mut names = BTreeSet::new();
    for (index, entry) in entries.enumerate() {
        if index >= MAX_LIBRARY_SCAN_ENTRIES {
            return Err(format!(
                "The Skill Library exceeds its {MAX_LIBRARY_SCAN_ENTRIES}-entry scan limit."
            ));
        }
        let entry =
            entry.map_err(|error| format!("Could not scan the local Skill Library: {error}"))?;
        let file_type = entry
            .file_type()
            .map_err(|error| format!("Could not inspect a Skill Library entry: {error}"))?;
        if file_type.is_symlink() || !file_type.is_file() {
            continue;
        }
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        if is_numbered_snapshot_stem(stem) {
            continue;
        }
        if normalize_skill_name(stem).is_ok_and(|normalized| normalized == stem) {
            names.insert(stem.to_string());
        }
    }

    Ok(names.into_iter().take(MAX_DISPLAYED_SKILLS).collect())
}

fn skill_base_path(library_dir: &Path, name: &str) -> Result<PathBuf, String> {
    let normalized = normalize_skill_name(name)?;
    Ok(library_dir.join(format!("{normalized}.json")))
}

fn is_numbered_snapshot_stem(stem: &str) -> bool {
    stem.rsplit_once(".v")
        .and_then(|(_, version)| version.parse::<usize>().ok())
        .is_some_and(|version| version >= 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temporary_library() -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "synthexis-skill-library-{}-{nonce}",
            std::process::id()
        ))
    }

    fn test_model() -> SeededContextModel {
        SeededContextModel {
            seed: 7,
            rank: 1,
            context_length: 1,
            context_buckets: 2,
            vocabulary: vec!["<unk>".to_string(), "a".to_string()],
            coefficients: vec![0.1, -0.2],
            bias: vec![0.0, 0.3],
            ttt_e2e: false,
            recurrent: None,
            media_projectors: None,
            tokenizer: None,
        }
    }

    #[test]
    fn skill_names_are_portable_and_reject_path_components() {
        assert_eq!(
            normalize_skill_name("Rust Coding Helper").unwrap(),
            "rust-coding-helper"
        );
        assert_eq!(
            normalize_skill_name("core_model_v2").unwrap(),
            "core_model_v2"
        );
        assert!(normalize_skill_name("../outside").is_err());
        assert!(normalize_skill_name("two/parts").is_err());
        assert!(normalize_skill_name(" ").is_err());
        assert!(normalize_skill_name(&"x".repeat(MAX_SKILL_NAME_BYTES + 1)).is_err());
    }

    #[test]
    fn skill_library_keeps_versions_and_loads_the_latest_model_only_snapshot() {
        let library = temporary_library();
        let original = test_model();
        let first_path = lock_model_snapshot(&library, "Coding Helper", &original).unwrap();
        let updated = SeededContextModel {
            seed: 9,
            ..original.clone()
        };
        let second_path = lock_model_snapshot(&library, "Coding Helper", &updated).unwrap();
        let (latest_path, loaded) = load_latest_model_snapshot(&library, "coding-helper").unwrap();

        assert!(first_path.is_file());
        assert_eq!(second_path, library.join("coding-helper.v2.json"));
        assert_eq!(latest_path, second_path);
        assert_eq!(loaded, updated);
        assert_eq!(training::load_checkpoint(&first_path).unwrap(), original);
        assert_eq!(list_skill_names(&library).unwrap(), vec!["coding-helper"]);

        fs::remove_dir_all(library).unwrap();
    }

    #[test]
    fn listing_a_missing_library_returns_an_empty_list_without_creating_it() {
        let library = temporary_library();
        assert!(list_skill_names(&library).unwrap().is_empty());
        assert!(!library.exists());
    }
}
