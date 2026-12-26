use crate::chimera_state::{ChimeraState, Tier, TierWeights};
use crate::keimkern::{KeimModel, KeimState};
use crate::training::{self, SeededContextModel};
use std::io::Write;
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


// ------------------------------------------------- Lock Skill Chimera bundle
// A3: Tier 2 seeded base + low-rank Titans residual (keimkern.rs core)
// saved in Lock Skill snapshots, together with the ChimeraState bus.
//
// Bundle layout for version N (commit marker written LAST):
//   <name>[.vN].json                 trainer checkpoint v34, OR a
//                                    core-only manifest JSON
//   <name>[.vN].json.keim.ckpt       KEIMKRN9 core checkpoint (sidecar)
//   <name>[.vN].json.keimstate       KEIMST6 session recurrence (KEIMST1-5 load) (sidecar)
//   <name>[.vN].json.keimbus         KEIMBUS1 ChimeraState bus (sidecar)
//   <name>[.vN].json.tierweights     KEIMWGT1 Tier2 weights (sidecar)
//   <name>[.vN].json.lockmeta.json   sidecar lengths + CRC-32 (sidecar)
// Sidecars + manifest are written first (create_new, immutable); the
// commit JSON is renamed into place last, so a crash mid-lock leaves
// only orphan sidecars for an uncommitted version, which load ignores
// (it loads the highest committed version). Existing model-only
// snapshots (no sidecars) load unchanged with `core: None`. Sidecars
// present but corrupt/mismatched fail closed — never silently dropped.

const MAX_SIDECAR_BYTES: usize = 512 * 1024 * 1024;
const CORE_ONLY_FORMAT: &str = "synthexis-lock-skill-core-only";

#[derive(Clone)]
pub struct LockedCoreSnapshot {
    pub model: KeimModel,
    pub state: KeimState,
    pub bus: ChimeraState,
    pub weights: TierWeights,
}

#[derive(Clone)]
pub struct LockedChimeraSnapshot {
    pub path: PathBuf,
    pub version: usize,
    /// Trainer model; None for core-only snapshots.
    pub model: Option<SeededContextModel>,
    /// Core Chimera bundle; None for legacy model-only snapshots.
    pub core: Option<LockedCoreSnapshot>,
}

fn version_file_name(stem: &str, version: usize) -> String {
    if version == 1 {
        format!("{stem}.json")
    } else {
        format!("{stem}.v{version}.json")
    }
}

fn existing_versions(library_dir: &Path, stem: &str) -> Result<Vec<usize>, String> {
    let entries = match fs::read_dir(library_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("Could not scan the local Skill Library: {error}")),
    };
    let mut versions = Vec::new();
    for (index, entry) in entries.enumerate() {
        if index >= 20_000 {
            return Err("The Skill Library exceeds its 20,000-entry scan limit.".into());
        }
        let entry = entry.map_err(|e| format!("Could not scan the local Skill Library: {e}"))?;
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if name == format!("{stem}.json") {
            versions.push(1);
        } else if let Some(rest) = name
            .strip_prefix(&format!("{stem}.v"))
            .and_then(|rest| rest.strip_suffix(".json"))
        {
            if let Ok(version) = rest.parse::<usize>() {
                if (2..=10_000).contains(&version) {
                    versions.push(version);
                }
            }
        }
    }
    versions.sort_unstable();
    versions.dedup();
    Ok(versions)
}

fn write_create_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("Could not create snapshot sidecar {}: {e}", path.display()))?;
    if let Err(error) = file.write_all(bytes).and_then(|_| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(format!("Could not write snapshot sidecar {}: {error}", path.display()));
    }
    Ok(())
}

fn sidecar_path(commit_path: &Path, suffix: &str) -> PathBuf {
    let mut name = commit_path.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    commit_path.with_file_name(name)
}

/// Lock a snapshot bundle: trainer model (optional) + core Chimera
/// model/state (optional), at least one required. When core is
/// present its Titans residual, session recurrence, ChimeraState bus
/// and TierWeights are saved as verified sidecars.
pub fn lock_chimera_snapshot(
    library_dir: &Path,
    name: &str,
    trainer: Option<&SeededContextModel>,
    core: Option<(&KeimModel, &KeimState)>,
) -> Result<PathBuf, String> {
    if trainer.is_none() && core.is_none() {
        return Err("Train or load a model before locking a snapshot.".into());
    }
    let stem = normalize_skill_name(name)?;
    fs::create_dir_all(library_dir)
        .map_err(|error| format!("Could not create the local Skill Library: {error}"))?;
    for _ in 0..100 {
        let next = existing_versions(library_dir, &stem)?
            .last()
            .map_or(1, |v| v.saturating_add(1));
        if next > 10_000 {
            return Err("Persistent snapshot version limit reached (10,000 files).".into());
        }
        let commit_path = library_dir.join(version_file_name(&stem, next));
        if commit_path.exists() {
            continue;
        }
        // Sidecars first; any AlreadyExists means a racing lock took
        // this version — retry with the next version number.
        let mut manifest_entries: Vec<(String, usize, u32)> = Vec::new();
        let mut write_sidecar = |suffix: &str, bytes: &[u8]| -> Result<bool, String> {
            if bytes.len() > MAX_SIDECAR_BYTES {
                return Err(format!("Snapshot sidecar {suffix} exceeds the 512 MiB cap."));
            }
            let path = sidecar_path(&commit_path, suffix);
            match write_create_new(&path, bytes) {
                Ok(()) => {
                    manifest_entries.push((
                        suffix.to_string(),
                        bytes.len(),
                        crate::session_state::crc32(bytes),
                    ));
                    Ok(true)
                }
                Err(error) if path.exists() => {
                    let _ = error;
                    Ok(false)
                }
                Err(error) => Err(error),
            }
        };
        let mut allocated = true;
        if let Some((model, state)) = core {
            // Core checkpoint via its own atomic writer to a temp
            // name, then create_new-copy into the sidecar slot.
            let tmp_ckpt = library_dir.join(format!(".lock-tmp-{}-{next}.ckpt", std::process::id()));
            let ckpt_result = crate::keimkern::save_checkpoint(model, &tmp_ckpt.to_string_lossy())
                .map_err(|e| format!("Could not save core checkpoint for Lock Skill: {e}"))
                .and_then(|_| {
                    fs::read(&tmp_ckpt)
                        .map_err(|e| format!("Could not read core checkpoint for Lock Skill: {e}"))
                });
            let _ = fs::remove_file(&tmp_ckpt);
            let ckpt_bytes = ckpt_result?;
            let mut bus = ChimeraState::new(model.cfg.hidden);
            bus.capture_core(model, state, Tier::Two);
            let weights = TierWeights::capture_tier2(model);
            for (suffix, bytes) in [
                (".keim.ckpt", ckpt_bytes),
                (".keimstate", state.to_bytes(model)),
                (".keimbus", bus.to_bytes()),
                (".tierweights", weights.to_bytes()),
            ] {
                if !write_sidecar(suffix, &bytes)? {
                    allocated = false;
                    break;
                }
            }
            if allocated {
                let manifest = serde_json::json!({
                    "format": "synthexis-lock-skill-manifest",
                    "version": next,
                    "core": true,
                    "trainer": trainer.is_some(),
                    "sidecars": manifest_entries.iter().map(|(suffix, len, crc)| {
                        serde_json::json!({"suffix": suffix, "bytes": len, "crc32": format!("{crc:08x}")})
                    }).collect::<Vec<_>>(),
                });
                let manifest_bytes = serde_json::to_vec_pretty(&manifest)
                    .map_err(|e| format!("Could not encode Lock Skill manifest: {e}"))?;
                let manifest_path = sidecar_path(&commit_path, ".lockmeta.json");
                if manifest_path.exists() {
                    allocated = false;
                } else {
                    write_create_new(&manifest_path, &manifest_bytes)?;
                }
            }
        }
        if !allocated {
            continue;
        }
        // Commit marker last, via temp + rename.
        let tmp_commit = library_dir.join(format!(".lock-tmp-{}-{next}.json", std::process::id()));
        let commit_result = match trainer {
            Some(model) => training::save_checkpoint(&tmp_commit, model),
            None => {
                let manifest = serde_json::json!({
                    "format": CORE_ONLY_FORMAT,
                    "version": next,
                    "core": true,
                    "trainer": false,
                });
                serde_json::to_vec_pretty(&manifest)
                    .map_err(|e| format!("Could not encode core-only Lock Skill manifest: {e}"))
                    .and_then(|bytes| {
                        fs::write(&tmp_commit, bytes)
                            .map_err(|e| format!("Could not write Lock Skill manifest: {e}"))
                    })
            }
        };
        if let Err(error) = commit_result {
            let _ = fs::remove_file(&tmp_commit);
            return Err(error);
        }
        if commit_path.exists() {
            let _ = fs::remove_file(&tmp_commit);
            continue;
        }
        fs::rename(&tmp_commit, &commit_path)
            .map_err(|e| format!("Could not commit Lock Skill snapshot: {e}"))?;
        return Ok(commit_path);
    }
    Err("Could not allocate a unique Lock Skill snapshot version.".into())
}

fn read_sidecar_verified(
    commit_path: &Path,
    manifest: &serde_json::Value,
    suffix: &str,
) -> Result<Vec<u8>, String> {
    let entry = manifest
        .get("sidecars")
        .and_then(|v| v.as_array())
        .and_then(|items| {
            items
                .iter()
                .find(|item| item.get("suffix").and_then(|v| v.as_str()) == Some(suffix))
        })
        .ok_or_else(|| format!("Lock Skill manifest is missing sidecar {suffix}"))?;
    let want_len = entry
        .get("bytes")
        .and_then(|v| v.as_u64())
        .ok_or("Lock Skill manifest sidecar length invalid")? as usize;
    let want_crc = entry
        .get("crc32")
        .and_then(|v| v.as_str())
        .ok_or("Lock Skill manifest sidecar crc invalid")?;
    let path = sidecar_path(commit_path, suffix);
    let bytes = fs::read(&path)
        .map_err(|e| format!("Lock Skill sidecar {} unreadable: {e}", path.display()))?;
    if bytes.len() != want_len || bytes.len() > MAX_SIDECAR_BYTES {
        return Err(format!("Lock Skill sidecar {suffix} length mismatch"));
    }
    if format!("{:08x}", crate::session_state::crc32(&bytes)) != want_crc {
        return Err(format!("Lock Skill sidecar {suffix} CRC mismatch"));
    }
    Ok(bytes)
}

/// Load the latest committed snapshot bundle. Legacy model-only
/// snapshots load with `core: None`; corrupt sidecars fail closed.
pub fn load_latest_chimera_snapshot(
    library_dir: &Path,
    name: &str,
) -> Result<LockedChimeraSnapshot, String> {
    let stem = normalize_skill_name(name)?;
    let version = existing_versions(library_dir, &stem)?
        .pop()
        .ok_or_else(|| "No Lock Skill snapshots were found for that name.".to_string())?;
    let commit_path = library_dir.join(version_file_name(&stem, version));
    let commit_bytes = fs::read(&commit_path)
        .map_err(|e| format!("Could not read Lock Skill snapshot: {e}"))?;
    let is_core_only = serde_json::from_slice::<serde_json::Value>(&commit_bytes)
        .ok()
        .and_then(|v| {
            v.get("format")
                .and_then(|f| f.as_str())
                .map(|f| f == CORE_ONLY_FORMAT)
        })
        .unwrap_or(false);
    let model = if is_core_only {
        None
    } else {
        Some(training::load_checkpoint(&commit_path)?)
    };
    let manifest_path = sidecar_path(&commit_path, ".lockmeta.json");
    if !manifest_path.exists() {
        if is_core_only {
            return Err("Core-only Lock Skill snapshot is missing its manifest sidecar.".into());
        }
        return Ok(LockedChimeraSnapshot {
            path: commit_path,
            version,
            model,
            core: None,
        });
    }
    let manifest_bytes = fs::read(&manifest_path)
        .map_err(|e| format!("Could not read Lock Skill manifest: {e}"))?;
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("Lock Skill manifest is not valid JSON: {e}"))?;
    if manifest.get("format").and_then(|v| v.as_str()) != Some("synthexis-lock-skill-manifest") {
        return Err("Lock Skill manifest format invalid.".into());
    }
    let ckpt_bytes = read_sidecar_verified(&commit_path, &manifest, ".keim.ckpt")?;
    let state_bytes = read_sidecar_verified(&commit_path, &manifest, ".keimstate")?;
    let bus_bytes = read_sidecar_verified(&commit_path, &manifest, ".keimbus")?;
    let weights_bytes = read_sidecar_verified(&commit_path, &manifest, ".tierweights")?;
    // Core checkpoint load goes through the validated KEIMKRN reader.
    let tmp_ckpt = std::env::temp_dir().join(format!(
        "synthexis-lock-load-{}-{version}.ckpt",
        std::process::id()
    ));
    fs::write(&tmp_ckpt, &ckpt_bytes)
        .map_err(|e| format!("Could not stage Lock Skill core checkpoint: {e}"))?;
    let core_model = crate::keimkern::load_checkpoint(&tmp_ckpt.to_string_lossy())
        .map_err(|e| format!("Lock Skill core checkpoint invalid: {e}"));
    let _ = fs::remove_file(&tmp_ckpt);
    let core_model = core_model?;
    let state = KeimState::from_bytes(&core_model, &state_bytes)
        .map_err(|e| format!("Lock Skill core state invalid: {e}"))?;
    let bus = ChimeraState::from_bytes(&bus_bytes)
        .map_err(|e| format!("Lock Skill ChimeraState bus invalid: {e}"))?;
    let weights = TierWeights::from_bytes(&weights_bytes)
        .map_err(|e| format!("Lock Skill TierWeights invalid: {e}"))?;
    if weights != TierWeights::capture_tier2(&core_model) {
        return Err("Lock Skill TierWeights do not match the core checkpoint residual.".into());
    }
    // Bus must agree with the session state it was captured from.
    let mut probe_model = core_model.clone();
    let mut probe_state = probe_model.new_state(0);
    bus.apply_core(&mut probe_model, &mut probe_state)
        .map_err(|e| format!("Lock Skill bus does not apply to core: {e}"))?;
    if probe_state.export_core_state(&probe_model).titans
        != state.export_core_state(&core_model).titans
    {
        return Err("Lock Skill bus Titans state disagrees with session state.".into());
    }
    Ok(LockedChimeraSnapshot {
        path: commit_path,
        version,
        model,
        core: Some(LockedCoreSnapshot {
            model: core_model,
            state,
            bus,
            weights,
        }),
    })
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
    fn core_test_model() -> (KeimModel, KeimState) {
        let model = KeimModel::new(crate::keimkern::KeimConfig {
            vocab: 64,
            hidden: 32,
            layers: 2,
            loops: 2,
            heads: 4,
            ..crate::keimkern::KeimConfig::default()
        });
        let mut state = model.new_state(0);
        crate::chimera_state::absorb_through_chimera(
            &model,
            &mut state,
            "zebra quasar nebula striped cosmic cloud",
        );
        // Teach core Titans an associative pair for recall evidence.
        let key = crate::chimera_state::project_up(
            &crate::pseudo_brain::bundle("zebra quasar"),
            model.cfg.hidden,
        );
        let value = crate::chimera_state::project_up(
            &crate::pseudo_brain::bundle("striped cosmic"),
            model.cfg.hidden,
        );
        for _ in 0..40 {
            state.titans_present(&key, &value);
        }
        (model, state)
    }

    fn trainer_chimera_model() -> SeededContextModel {
        let draft = crate::architecture::ArchitectureDraft::chimera_starter();
        let runnable = draft.runnable_architecture().expect("starter runnable");
        let composition = training::RecurrentCompositionConfig::from(&runnable);
        let mut model = test_model();
        model.vocabulary = vec!["<unk>".into(), "a".into(), "b".into()];
        model.rank = composition.readout_rank;
        model.coefficients = vec![0.19; model.context_buckets * model.rank];
        model.bias = vec![0.0; model.vocabulary.len()];
        model.recurrent = Some(training::initialize_recurrent_mixer_with_composition(
            0xc41a_3e2a,
            model.vocabulary.len(),
            &composition,
        ));
        model
    }

    #[test]
    fn lock_skill_bundle_restores_titans_residual_and_recall() {
        let library = temporary_library();
        let trainer = trainer_chimera_model();
        // Trainer Titans present in the snapshot model.
        assert!(trainer
            .recurrent
            .as_ref()
            .unwrap()
            .additional_layers
            .iter()
            .any(|layer| layer.titans.is_some()));
        let (model, mut state) = core_test_model();
        let key = crate::chimera_state::project_up(
            &crate::pseudo_brain::bundle("zebra quasar"),
            model.cfg.hidden,
        );
        let value = crate::chimera_state::project_up(
            &crate::pseudo_brain::bundle("striped cosmic"),
            model.cfg.hidden,
        );
        let loss_locked = state.titans_loss(&key, &value).unwrap();
        let residual_locked = model.titans_weights().unwrap().2;
        let path =
            lock_chimera_snapshot(&library, "Chimera Helper", Some(&trainer), Some((&model, &state)))
                .unwrap();
        assert!(path.is_file());
        // Mutate live state + model residual away from the snapshot.
        for _ in 0..40 {
            let other = crate::chimera_state::project_up(
                &crate::pseudo_brain::bundle("unrelated noise"),
                model.cfg.hidden,
            );
            state.titans_present(&key, &other);
        }
        let loss_mutated = state.titans_loss(&key, &value).unwrap();
        assert!(loss_mutated > loss_locked, "mutation must hurt recall");
        // Restore: residual, bus and recall back to snapshot values.
        let loaded = load_latest_chimera_snapshot(&library, "chimera-helper").unwrap();
        assert_eq!(loaded.version, 1);
        assert_eq!(loaded.model.as_ref().unwrap(), &trainer);
        let core = loaded.core.expect("core bundle present");
        assert_eq!(core.model.titans_weights().unwrap().2, residual_locked);
        let loss_restored = core.state.titans_loss(&key, &value).unwrap();
        assert!(
            (loss_restored - loss_locked).abs() < 1e-6,
            "recall restored: locked {loss_locked} restored {loss_restored}"
        );
        assert_eq!(core.bus.dim, model.cfg.hidden);
        assert_eq!(core.weights, TierWeights::capture_tier2(&core.model));
        fs::remove_dir_all(library).unwrap();
    }

    #[test]
    fn lock_skill_legacy_core_only_corrupt_and_orphan() {
        let library = temporary_library();
        // Legacy model-only snapshot loads with core: None.
        lock_model_snapshot(&library, "Legacy Helper", &test_model()).unwrap();
        let legacy = load_latest_chimera_snapshot(&library, "legacy-helper").unwrap();
        assert!(legacy.model.is_some());
        assert!(legacy.core.is_none());
        // Core-only snapshot (no trainer model).
        let (model, state) = core_test_model();
        lock_chimera_snapshot(&library, "Core Only", None, Some((&model, &state))).unwrap();
        let core_only = load_latest_chimera_snapshot(&library, "core-only").unwrap();
        assert!(core_only.model.is_none());
        assert!(core_only.core.is_some());
        // Orphan sidecars for an uncommitted version are ignored.
        fs::write(library.join("core-only.v99.json.keimbus"), b"orphan").unwrap();
        let still = load_latest_chimera_snapshot(&library, "core-only").unwrap();
        assert_eq!(still.version, 1);
        // Corrupt committed sidecar fails closed.
        let bus_path = library.join("core-only.json.keimbus");
        let mut bytes = fs::read(&bus_path).unwrap();
        bytes[16] ^= 0xff;
        fs::write(&bus_path, bytes).unwrap();
        assert!(load_latest_chimera_snapshot(&library, "core-only").is_err());
        fs::remove_dir_all(library).unwrap();
    }

    #[test]
    fn trainer_titans_rma_jepa_ema_sync_through_bus() {
        let mut trainer = trainer_chimera_model();
        let mut bus = ChimeraState::new(0);
        assert!(bus.capture_trainer(&trainer));
        let core = bus.core.as_ref().unwrap();
        assert!(core.titans.is_some(), "trainer Titans on bus");
        assert!(core.rma.is_some(), "trainer RMA on bus");
        assert!(core.jepa_ema.is_some(), "trainer JEPA EMA on bus");
        // Mutate trainer Titans online state, then bus restores it.
        let locked_block = core.titans.as_ref().unwrap().memory_block.clone();
        {
            let mixer = trainer.recurrent.as_mut().unwrap();
            let memory = mixer
                .additional_layers
                .iter_mut()
                .find_map(|layer| layer.titans.as_mut())
                .unwrap();
            let mut block = memory.online_memory_params();
            for v in block.iter_mut() {
                *v += 0.5;
            }
            let momentum = memory.momentum();
            memory
                .set_online_state(&block, &momentum, 0.0, 99, 99)
                .unwrap();
        }
        bus.apply_trainer(&mut trainer).unwrap();
        let mixer = trainer.recurrent.as_ref().unwrap();
        let memory = mixer
            .additional_layers
            .iter()
            .find_map(|layer| layer.titans.as_ref())
            .unwrap();
        assert_eq!(memory.online_memory_params(), locked_block);
    }

}
