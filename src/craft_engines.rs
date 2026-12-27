//! Game-engine catalog for Craft Anything rebuilds.
//!
//! KeimKern's Craft surface can target a specific engine: Unity, Unreal
//! Engine, Godot, Rust (native), or STANBEYOND Spark. The catalog is
//! descriptive for Unity/Unreal/Godot/Rust (user-installed; KeimKern
//! never downloads or installs them) and fully wired for STANBEYOND
//! Spark v0.1.2 (Stanley's own engine, MIT OR Apache-2.0):
//!
//! - discovery via `$KEIMKERN_SPARK_BIN`, then the KeimKern engine
//!   store, then `PATH` (`stanbeyond-spark` / `stanbeyond-engine`);
//! - an explicit, confirm-gated download of the platform-appropriate
//!   GitHub release asset (Windows `.exe`, Linux AppImage preferred
//!   portable; the `.deb` and Android `.apk` are listed and may be
//!   fetched only when explicitly named, and are never installed);
//! - checksum verification against the GitHub release metadata digest
//!   when one is published, otherwise the SHA-256 is recorded beside
//!   the asset; size-capped, HTTPS GitHub only, atomic write;
//! - a downloaded asset is NEVER executed or installed automatically.
//!   The only execution is an explicit bounded `--version` probe the
//!   caller asks for (`engines` with `probe: true`).
//!
//! Engine selection flows into Craft rebuilds as a structured brief
//! appended to the request (project format, scripting, MCP guidance,
//! scaffold layout, check step), is recorded on the job, and is
//! selectable in the GUI panel. `engine_scaffold` writes a minimal
//! Spark project (project/scene JSON, Lua + STANBEYOND Basic starter
//! scripts, mods/addons/scripts folders) into a new/empty folder.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const SPARK_ID: &str = "spark";
pub const SPARK_DISPLAY_NAME: &str = "STANBEYOND Spark";
pub const SPARK_VERSION: &str = "0.1.2";
pub const SPARK_RELEASE_TAG: &str = "v0.1.2";
pub const SPARK_REPO: &str = "PropTheRtRevDrSirStanleyG05/stanbeyond-spark";
pub const SPARK_ENV_BIN: &str = "KEIMKERN_SPARK_BIN";
pub const ENGINE_STORE_ENV: &str = "KEIMKERN_ENGINE_STORE";
/// Hard cap for one downloaded Spark asset (the v0.1.2 assets are far
/// below this; the cap exists so a wrong/huge response fails closed).
const MAX_SPARK_ASSET_BYTES: u64 = 512 * 1024 * 1024;
const MAX_RELEASE_METADATA_BYTES: u64 = 2 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
/// Hosts a Spark download may touch: the pinned GitHub URLs plus the
/// hosts GitHub redirects release downloads to. Nothing else.
const GITHUB_HOSTS: &[&str] = &[
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
];

#[derive(Debug, Clone, Copy)]
pub struct EngineInfo {
    pub id: &'static str,
    pub display_name: &'static str,
    pub kind: &'static str,
    pub platforms: &'static [&'static str],
    pub scripting: &'static str,
    pub project_format: &'static str,
    /// Executable names probed on PATH (never executed by discovery).
    pub binary_names: &'static [&'static str],
    pub guidance: &'static str,
    /// KeimKern can fetch this engine itself (Spark only).
    pub downloadable: bool,
}

pub const ENGINE_CATALOG: &[EngineInfo] = &[
    EngineInfo {
        id: "unity",
        display_name: "Unity",
        kind: "game-engine",
        platforms: &["windows", "macos", "linux"],
        scripting: "C#",
        project_format: "Unity project (Assets/, Packages/, ProjectSettings/)",
        binary_names: &["Unity", "Unity.exe", "unity-editor"],
        guidance: "Build as a Unity project: C# MonoBehaviour scripts under Assets/Scripts, \
                   scenes under Assets/Scenes, prefabs for reusable objects. Check step: \
                   open the project in the Unity Editor, confirm the Console is error-free, \
                   and run the main scene in Play mode. KeimKern does not download or \
                   install Unity; it must already be installed by the user.",
        downloadable: false,
    },
    EngineInfo {
        id: "unreal",
        display_name: "Unreal Engine",
        kind: "game-engine",
        platforms: &["windows", "macos", "linux"],
        scripting: "C++ and Blueprint",
        project_format: "Unreal project (.uproject, Content/, Source/)",
        binary_names: &["UnrealEditor", "UnrealEditor.exe"],
        guidance: "Build as an Unreal Engine project: a .uproject file, Content/ assets and \
                   maps, C++ under Source/ (Blueprints where visual logic fits). Check step: \
                   open the .uproject in Unreal Editor, compile, and Play In Editor. \
                   KeimKern does not download or install Unreal Engine; it must already be \
                   installed by the user.",
        downloadable: false,
    },
    EngineInfo {
        id: "godot",
        display_name: "Godot",
        kind: "game-engine",
        platforms: &["windows", "macos", "linux", "android"],
        scripting: "GDScript (and C# in .NET builds)",
        project_format: "Godot project (project.godot, .tscn scenes, .gd scripts)",
        binary_names: &["godot", "godot.exe", "Godot"],
        guidance: "Build as a Godot project: project.godot at the root, .tscn scenes, \
                   GDScript .gd files. Check step: run `godot --headless --check-only` \
                   (or open the project and press Play) and fix every parser/runtime error. \
                   KeimKern does not download or install Godot; it must already be \
                   installed by the user.",
        downloadable: false,
    },
    EngineInfo {
        id: "rust",
        display_name: "Rust",
        kind: "native-language",
        platforms: &["windows", "macos", "linux", "android"],
        scripting: "Rust (Cargo)",
        project_format: "Cargo workspace (Cargo.toml, src/)",
        binary_names: &["cargo", "cargo.exe"],
        guidance: "Build as a native Rust project: Cargo.toml + src/, no engine runtime. \
                   Check step: `cargo check --all-targets` and the project's tests must \
                   pass. KeimKern does not download or install Rust; the toolchain must \
                   already be installed by the user.",
        downloadable: false,
    },
    EngineInfo {
        id: SPARK_ID,
        display_name: SPARK_DISPLAY_NAME,
        kind: "game-engine",
        platforms: &["windows", "linux", "android"],
        scripting: "Lua and STANBEYOND Basic (both first-class); visual scripting is \
                    dropdown/checkbox When / If / Do event rows, never a node graph",
        project_format: "Spark project JSON (format \"stanbeyond-1\": project.json with \
                         scenes[] of objects/events) plus scripts/, mods/, addons/ folders",
        binary_names: &[
            "stanbeyond-spark",
            "stanbeyond-spark.exe",
            "stanbeyond-engine",
            "stanbeyond-engine.exe",
        ],
        guidance: "Build as a STANBEYOND Spark project: project.json (format \
                   \"stanbeyond-1\") holding scenes with objects and linear When / If / Do \
                   event rows (dropdowns and checkboxes only, no node graph), gameplay \
                   scripts in scripts/ as Lua (.lua) and/or STANBEYOND Basic (.basic), \
                   data packs in mods/ and addons/. Spark ships an MCP server \
                   (`stanbeyond-engine --mcp-stdio`, or `--mcp-http [ADDR]` on localhost): \
                   call get_lua_reference / get_basic_reference before writing code, use \
                   create_object / set_property / add_event_row / run_lua / run_basic / \
                   create_script to build the scene, and list_objects to inspect it. \
                   Check step: `stanbeyond-engine --version`, open the project \
                   (`--project project.json`), and run the MCP run_play_test tool (or Play \
                   in the editor) until it passes with no script errors. There is no \
                   macOS target. KeimKern can download Spark v0.1.2 from GitHub on \
                   explicit request (engine_download, confirm=true); it never installs \
                   or runs the download automatically.",
        downloadable: true,
    },
];

pub fn engine_by_id(id: &str) -> Option<&'static EngineInfo> {
    ENGINE_CATALOG.iter().find(|engine| engine.id == id)
}

/// Normalize a user/model-supplied engine name to a catalog id.
/// Accepts ids, display names and common aliases, case-insensitively.
pub fn normalize_engine_id(raw: &str) -> Option<&'static str> {
    let key = raw.trim().to_ascii_lowercase().replace(['_', ' '], "-");
    let key = key.trim_matches('-');
    match key {
        "unity" => Some("unity"),
        "unreal" | "unreal-engine" | "ue" | "ue5" => Some("unreal"),
        "godot" => Some("godot"),
        "rust" | "cargo" => Some("rust"),
        "spark" | "stanbeyond-spark" | "stanbeyond-engine" => Some(SPARK_ID),
        _ => None,
    }
}

/// Parse the optional `engine` / `engine_id` argument shared by
/// rebuild_start, engine_download and engine_scaffold.
pub fn parse_engine_arg(args: &Value) -> Result<Option<&'static EngineInfo>, String> {
    let raw = match args.get("engine").or_else(|| args.get("engine_id")) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) if s.trim().is_empty() => return Ok(None),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("engine must be a string".to_string()),
    };
    match normalize_engine_id(&raw) {
        Some(id) => Ok(engine_by_id(id)),
        None => Err(format!(
            "unknown engine {raw:?}; expected one of {}",
            ENGINE_CATALOG
                .iter()
                .map(|e| e.id)
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

// ---------------------------------------------------------------------------
// Spark release assets.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct SparkAsset {
    pub name: &'static str,
    pub platform: &'static str,
    pub kind: &'static str,
    /// Chosen automatically for its platform by engine_download.
    pub platform_default: bool,
    pub note: &'static str,
}

pub const SPARK_ASSETS: &[SparkAsset] = &[
    SparkAsset {
        name: "stanbeyond-spark.exe",
        platform: "windows",
        kind: "executable",
        platform_default: true,
        note: "Windows editor/engine executable; downloaded only, never run automatically.",
    },
    SparkAsset {
        name: "STANBEYOND-Spark-0.1.2-x86_64.AppImage",
        platform: "linux",
        kind: "appimage",
        platform_default: true,
        note: "Linux portable AppImage (preferred); downloaded only, never run automatically.",
    },
    SparkAsset {
        name: "stanbeyond-spark_0.1.2_amd64.deb",
        platform: "linux",
        kind: "debian-package",
        platform_default: false,
        note: "Debian package; listed for completeness, fetched only when explicitly \
               named, and never installed by KeimKern.",
    },
    SparkAsset {
        name: "stanbeyond-spark-release.apk",
        platform: "android",
        kind: "android-package",
        platform_default: false,
        note: "Android package; listed for completeness, fetched only when explicitly \
               named, and never installed by KeimKern.",
    },
];

pub fn spark_asset_by_name(name: &str) -> Option<&'static SparkAsset> {
    SPARK_ASSETS.iter().find(|asset| asset.name == name)
}

/// The asset engine_download picks for an OS when none is named.
/// `os` is a `std::env::consts::OS` value. No macOS target exists.
pub fn default_spark_asset(os: &str) -> Option<&'static SparkAsset> {
    SPARK_ASSETS
        .iter()
        .find(|asset| asset.platform == os && asset.platform_default)
}

pub fn spark_asset_url(asset_name: &str) -> String {
    format!("https://github.com/{SPARK_REPO}/releases/download/{SPARK_RELEASE_TAG}/{asset_name}")
}

fn spark_release_metadata_url() -> String {
    format!("https://api.github.com/repos/{SPARK_REPO}/releases/tags/{SPARK_RELEASE_TAG}")
}

/// A download URL is acceptable only as the exact pinned GitHub
/// release URL for a known asset. Caller-supplied URLs are never used.
fn validate_spark_download_url(url: &str, asset: &SparkAsset) -> Result<(), String> {
    if url == spark_asset_url(asset.name) {
        Ok(())
    } else {
        Err(format!(
            "refusing non-pinned Spark download URL {url:?} (expected the GitHub \
             {SPARK_RELEASE_TAG} release asset {})",
            asset.name
        ))
    }
}

// ---------------------------------------------------------------------------
// Engine store + Spark discovery (env / store / PATH; never executes).
// ---------------------------------------------------------------------------

pub fn engine_store_dir() -> PathBuf {
    if let Ok(dir) = std::env::var(ENGINE_STORE_ENV) {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir.trim());
        }
    }
    if cfg!(windows) {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("keimkern").join("engines");
            }
        }
    } else if cfg!(target_os = "macos") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("keimkern")
                .join("engines");
        }
    } else {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg.trim()).join("keimkern").join("engines");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("keimkern")
                .join("engines");
        }
    }
    PathBuf::from(".keimkern").join("engines")
}

fn spark_store_dir_in(store: &Path) -> PathBuf {
    store.join(SPARK_ID).join(SPARK_VERSION)
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[derive(Debug, Clone, Default)]
pub struct SparkDiscovery {
    pub path: Option<PathBuf>,
    /// "env" | "store" | "path"
    pub source: Option<&'static str>,
    pub env_error: Option<String>,
    pub store_dir: PathBuf,
    /// Recorded download metadata from the store, when present.
    pub download_record: Option<Value>,
}

fn read_download_record(store: &Path) -> Option<Value> {
    let path = spark_store_dir_in(store).join("spark-download.json");
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() > 64 * 1024 {
        return None;
    }
    serde_json::from_slice(&bytes).ok()
}

/// Injectable discovery core (tests pass fixtures; production gathers
/// env/store/PATH). An explicitly set but unusable env var fails
/// closed instead of silently falling through, matching the Craft
/// sidecar discovery contract.
fn discover_spark_in(env_bin: Option<&str>, store: &Path, path_dirs: &[PathBuf]) -> SparkDiscovery {
    let mut found = SparkDiscovery {
        store_dir: spark_store_dir_in(store),
        download_record: read_download_record(store),
        ..SparkDiscovery::default()
    };
    if let Some(raw) = env_bin.map(str::trim).filter(|s| !s.is_empty()) {
        let path = PathBuf::from(raw);
        let path = if path.is_absolute() {
            path
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(&path))
                .unwrap_or(path)
        };
        if is_executable_file(&path) {
            found.path = Some(path);
            found.source = Some("env");
        } else {
            found.env_error = Some(format!(
                "{SPARK_ENV_BIN} is set to {} but that is not an executable file; \
                 fix it or unset it to use store/PATH discovery",
                path.display()
            ));
        }
        return found;
    }
    // KeimKern engine store: a previously downloaded asset.
    let store_dir = spark_store_dir_in(store);
    for asset in SPARK_ASSETS.iter().filter(|a| a.platform_default) {
        let candidate = store_dir.join(asset.name);
        if is_executable_file(&candidate) {
            found.path = Some(candidate);
            found.source = Some("store");
            return found;
        }
    }
    for name in ["stanbeyond-spark", "stanbeyond-engine"] {
        let candidate = store_dir.join(name);
        if is_executable_file(&candidate) {
            found.path = Some(candidate);
            found.source = Some("store");
            return found;
        }
    }
    // PATH.
    let spark = engine_by_id(SPARK_ID).expect("catalog contains spark");
    for dir in path_dirs {
        if dir.as_os_str().is_empty() {
            continue;
        }
        for name in spark.binary_names {
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                found.path = Some(candidate);
                found.source = Some("path");
                return found;
            }
        }
    }
    found
}

pub fn discover_spark() -> SparkDiscovery {
    let env_bin = std::env::var(SPARK_ENV_BIN).ok();
    let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).collect())
        .unwrap_or_default();
    discover_spark_in(env_bin.as_deref(), &engine_store_dir(), &path_dirs)
}

fn discover_on_path(names: &[&str]) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        for name in names {
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

fn spark_discovery_value(found: &SparkDiscovery) -> Value {
    json!({
        "installed": found.path.is_some(),
        "path": found.path.as_ref().map(|p| p.display().to_string()),
        "source": found.source,
        "env_var": SPARK_ENV_BIN,
        "env_error": found.env_error,
        "store_dir": found.store_dir.display().to_string(),
        "download_record": found.download_record,
        "version_known": SPARK_VERSION,
        "download": {
            "available": true,
            "action": "engine_download",
            "requires": "confirm=true",
            "release": format!("https://github.com/{SPARK_REPO}/releases/tag/{SPARK_RELEASE_TAG}"),
            "assets": SPARK_ASSETS.iter().map(|asset| json!({
                "name": asset.name,
                "platform": asset.platform,
                "kind": asset.kind,
                "platform_default": asset.platform_default,
                "url": spark_asset_url(asset.name),
                "note": asset.note,
            })).collect::<Vec<_>>(),
            "note": "Explicit download only; checksum-verified when GitHub publishes a \
                     digest, otherwise the SHA-256 is recorded. The asset is never \
                     installed or executed automatically. No macOS target.",
        },
    })
}

/// `engines` action: the catalog with per-engine discovery. Read-only;
/// nothing is executed unless the caller passes `probe: true`, which
/// runs one bounded `stanbeyond-engine --version` on the discovered
/// Spark binary (never on a fresh download unless it is the
/// discovered store binary and the caller explicitly probes).
pub fn engines_value(args: &Value) -> Result<Value, String> {
    let probe = args.get("probe").and_then(Value::as_bool).unwrap_or(false);
    let spark = discover_spark();
    let mut engines: Vec<Value> = Vec::new();
    for engine in ENGINE_CATALOG {
        let mut value = json!({
            "id": engine.id,
            "display_name": engine.display_name,
            "kind": engine.kind,
            "platforms": engine.platforms,
            "scripting": engine.scripting,
            "project_format": engine.project_format,
            "binary_names": engine.binary_names,
            "guidance": engine.guidance,
            "downloadable_by_keimkern": engine.downloadable,
        });
        if engine.id == SPARK_ID {
            value["discovery"] = spark_discovery_value(&spark);
            if probe {
                value["version_probe"] = match (&spark.path, &spark.env_error) {
                    (Some(path), _) => probe_spark_version(path),
                    (None, Some(error)) => json!({ "ok": false, "error": error }),
                    (None, None) => json!({
                        "ok": false,
                        "error": "STANBEYOND Spark not found (env/store/PATH); nothing to probe",
                    }),
                };
            }
        } else {
            let found = discover_on_path(engine.binary_names);
            value["discovery"] = json!({
                "installed": found.is_some(),
                "path": found.map(|p| p.display().to_string()),
                "source": "path",
                "note": "User-installed engine; KeimKern does not download or install it.",
            });
        }
        engines.push(value);
    }
    Ok(json!({
        "engines": engines,
        "engine_ids": ENGINE_CATALOG.iter().map(|e| e.id).collect::<Vec<_>>(),
        "rebuild_arg": "pass \"engine\": \"<id>\" to rebuild_start to target an engine",
        "probe_ran": probe,
    }))
}

fn probe_spark_version(path: &Path) -> Value {
    match crate::craft_anything::run_bounded_path(
        path,
        &["--version".to_string()],
        Duration::from_secs(5),
        4096,
    ) {
        Ok(out) => json!({
            "ok": out.exit_code == Some(0) && !out.timed_out,
            "path": path.display().to_string(),
            "exit_code": out.exit_code,
            "timed_out": out.timed_out,
            "stdout": out.stdout.trim(),
            "stderr": out.stderr.trim(),
        }),
        Err(error) => json!({ "ok": false, "path": path.display().to_string(), "error": error }),
    }
}

// ---------------------------------------------------------------------------
// Engine brief appended to a Craft rebuild request.
// ---------------------------------------------------------------------------

/// Structured brief that makes the engine selection part of the Craft
/// request itself (Craft Anything has no engine flag): target engine,
/// project format/scaffold, scripting, MCP guidance and the check
/// step the build must pass before it counts as Ready.
pub fn engine_brief(engine: &EngineInfo, spark: &SparkDiscovery) -> String {
    let mut brief = format!(
        "\n\n[KeimKern engine target]\n\
         Engine: {} (id: {})\n\
         Project format: {}\n\
         Scripting: {}\n\
         Guidance: {}",
        engine.display_name, engine.id, engine.project_format, engine.scripting, engine.guidance
    );
    if engine.id == SPARK_ID {
        brief.push_str(
            "\nScaffold: project.json at the project root (format \"stanbeyond-1\", \
             scenes[] with objects[] and events[]), scripts/main.lua and/or \
             scripts/main.basic, and mods/, addons/, scripts/ folders. Visual scripting \
             is linear When / If / Do event rows with dropdown/checkbox values only — \
             never a node graph.\n\
             MCP: Spark's own MCP server is `stanbeyond-engine --mcp-stdio` (or \
             `--mcp-http [ADDR]`, localhost). Before writing code call \
             get_lua_reference and/or get_basic_reference; build with create_object, \
             set_property, add_event_row, run_lua, run_basic, create_script; inspect \
             with list_objects.\n\
             Check step (must pass before Ready): `stanbeyond-engine --version` prints \
             the Spark version, the project opens with `--project project.json`, and \
             the MCP run_play_test tool (or Play in the editor) runs the main scene \
             with no Lua/Basic errors.",
        );
        match &spark.path {
            Some(path) => brief.push_str(&format!(
                "\nInstalled Spark binary on this machine: {} (via {}).",
                path.display(),
                spark.source.unwrap_or("discovery")
            )),
            None => brief.push_str(
                "\nSTANBEYOND Spark is not installed on this machine yet (not found via \
                 KEIMKERN_SPARK_BIN, the KeimKern engine store, or PATH). Build the \
                 project files anyway; the user can fetch Spark with the KeimKern \
                 engine_download action (confirm=true) or install it themselves. Do \
                 not download or run anything yourself.",
            ),
        }
        if let Some(error) = &spark.env_error {
            brief.push_str(&format!("\nSpark discovery warning: {error}"));
        }
    }
    brief
}

// ---------------------------------------------------------------------------
// Explicit Spark download (confirm-gated by the API layer and again
// here; HTTPS GitHub only; size-capped; atomic; never executed).
// ---------------------------------------------------------------------------

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

struct AssetMetadata {
    size: Option<u64>,
    sha256: Option<String>,
}

/// Extract one asset's size/digest from GitHub release metadata.
/// `Ok(None)` = metadata parsed but the asset is not in the release
/// (fail closed upstream); digest is `sha256:<hex>` when published.
fn parse_release_metadata(bytes: &[u8], asset_name: &str) -> Result<Option<AssetMetadata>, String> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("GitHub release metadata is not valid JSON: {e}"))?;
    let assets = value
        .get("assets")
        .and_then(Value::as_array)
        .ok_or_else(|| "GitHub release metadata has no assets array".to_string())?;
    for asset in assets {
        if asset.get("name").and_then(Value::as_str) == Some(asset_name) {
            let sha256 = asset
                .get("digest")
                .and_then(Value::as_str)
                .and_then(|d| d.strip_prefix("sha256:"))
                .map(|hex| hex.to_ascii_lowercase())
                .filter(|hex| crate::update_channel::is_sha256_hex(hex));
            return Ok(Some(AssetMetadata {
                size: asset.get("size").and_then(Value::as_u64),
                sha256,
            }));
        }
    }
    Ok(None)
}

/// Atomically install downloaded bytes into the store: write a
/// `.part` file in the destination directory, verify size/checksum,
/// then rename over the destination. A checksum mismatch deletes the
/// partial and leaves any existing file untouched.
fn install_downloaded(
    bytes: &[u8],
    dest_dir: &Path,
    asset: &SparkAsset,
    expected_sha256: Option<&str>,
    expected_size: Option<u64>,
    replace: bool,
) -> Result<Value, String> {
    if bytes.is_empty() {
        return Err("downloaded Spark asset is empty; refusing".to_string());
    }
    if bytes.len() as u64 > MAX_SPARK_ASSET_BYTES {
        return Err(format!(
            "downloaded Spark asset is {} bytes, over the {MAX_SPARK_ASSET_BYTES}-byte cap",
            bytes.len()
        ));
    }
    if let Some(size) = expected_size {
        if bytes.len() as u64 != size {
            return Err(format!(
                "Spark asset size mismatch: got {} bytes, GitHub metadata says {size}",
                bytes.len()
            ));
        }
    }
    let sha256 = crate::update_channel::sha256_hex(bytes);
    let checksum_verified = match expected_sha256 {
        Some(expected) => {
            if sha256 != expected {
                return Err(format!(
                    "Spark asset SHA-256 mismatch: got {sha256}, GitHub metadata says \
                     {expected}; refusing to keep the download"
                ));
            }
            true
        }
        None => false,
    };
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("could not create engine store {}: {e}", dest_dir.display()))?;
    if let Ok(meta) = std::fs::symlink_metadata(dest_dir) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "engine store {} is a symlink; refusing",
                dest_dir.display()
            ));
        }
    }
    let dest = dest_dir.join(asset.name);
    if let Ok(meta) = std::fs::symlink_metadata(&dest) {
        if meta.file_type().is_symlink() {
            return Err(format!("{} is a symlink; refusing", dest.display()));
        }
        if meta.is_file() && !replace {
            let (existing_sha, existing_size) = crate::update_channel::sha256_file(&dest)?;
            if existing_sha == sha256 {
                return Ok(json!({
                    "already_present": true,
                    "path": dest.display().to_string(),
                    "sha256": existing_sha,
                    "size_bytes": existing_size,
                    "checksum_verified": checksum_verified,
                }));
            }
            return Err(format!(
                "{} already exists with different contents (sha256 {existing_sha}); \
                 pass replace=true to overwrite it",
                dest.display()
            ));
        }
    }
    let part = dest_dir.join(format!(".{}.part-{}", asset.name, std::process::id()));
    let write_result = (|| -> Result<(), String> {
        let mut file = std::fs::File::create(&part)
            .map_err(|e| format!("could not write {}: {e}", part.display()))?;
        use std::io::Write;
        file.write_all(bytes)
            .map_err(|e| format!("could not write {}: {e}", part.display()))?;
        file.sync_all()
            .map_err(|e| format!("could not sync {}: {e}", part.display()))?;
        drop(file);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Portable executables (AppImage) need the exec bit to be
            // usable later; setting it is not executing the asset.
            if asset.kind == "appimage" || asset.kind == "executable" {
                let _ = std::fs::set_permissions(&part, std::fs::Permissions::from_mode(0o755));
            }
        }
        std::fs::rename(&part, &dest)
            .map_err(|e| format!("could not move {} into place: {e}", dest.display()))
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    write_result?;
    let record = json!({
        "engine": SPARK_ID,
        "display_name": SPARK_DISPLAY_NAME,
        "version": SPARK_VERSION,
        "release_tag": SPARK_RELEASE_TAG,
        "asset": asset.name,
        "platform": asset.platform,
        "kind": asset.kind,
        "url": spark_asset_url(asset.name),
        "path": dest.display().to_string(),
        "sha256": sha256,
        "size_bytes": bytes.len(),
        "checksum_verified": checksum_verified,
        "checksum_source": if checksum_verified { "github-release-metadata" } else { "recorded-at-download" },
        "downloaded_ms": now_ms(),
        "executed": false,
        "installed": false,
    });
    let record_path = dest_dir.join("spark-download.json");
    if let Ok(text) = serde_json::to_string_pretty(&record) {
        let _ = std::fs::write(&record_path, text);
    }
    Ok(json!({
        "already_present": false,
        "path": dest.display().to_string(),
        "sha256": record["sha256"],
        "size_bytes": bytes.len(),
        "checksum_verified": checksum_verified,
        "record_path": record_path.display().to_string(),
        "record": record,
    }))
}

/// Download core with an injectable fetcher (tests use fixtures; no
/// real download runs in tests). `fetch(url, max_bytes)`.
fn download_spark_with<F>(args: &Value, os: &str, store: &Path, fetch: F) -> Result<Value, String>
where
    F: Fn(&str, u64) -> Result<Vec<u8>, String>,
{
    if args.get("confirm").and_then(Value::as_bool) != Some(true) {
        return Err(
            "engine_download requires explicit confirm=true; nothing was downloaded".to_string(),
        );
    }
    if let Some(engine) = parse_engine_arg(args)? {
        if engine.id != SPARK_ID {
            return Err(format!(
                "KeimKern only downloads STANBEYOND Spark; {} is user-installed and is \
                 never downloaded or installed by KeimKern",
                engine.display_name
            ));
        }
    }
    let asset = match args.get("asset").and_then(Value::as_str) {
        Some(name) => spark_asset_by_name(name.trim()).ok_or_else(|| {
            format!(
                "unknown Spark asset {name:?}; expected one of {}",
                SPARK_ASSETS
                    .iter()
                    .map(|a| a.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?,
        None => default_spark_asset(os).ok_or_else(|| {
            format!(
                "no STANBEYOND Spark {SPARK_RELEASE_TAG} asset for platform {os:?} \
                 (Windows exe, Linux AppImage/deb, Android apk; no macOS target). \
                 Name an asset explicitly to fetch it anyway; it will not be installed."
            )
        })?,
    };
    let url = spark_asset_url(asset.name);
    validate_spark_download_url(&url, asset)?;
    // Best-effort release metadata for size + checksum. Metadata
    // failure does not block the pinned-URL download; the SHA-256 is
    // then recorded instead of verified. Metadata that parses but
    // lacks the asset fails closed (the release changed under us).
    let mut metadata_note = "github-release-metadata";
    let metadata = match fetch(&spark_release_metadata_url(), MAX_RELEASE_METADATA_BYTES) {
        Ok(bytes) => match parse_release_metadata(&bytes, asset.name)? {
            Some(meta) => Some(meta),
            None => {
                return Err(format!(
                    "asset {} is not in the GitHub {SPARK_RELEASE_TAG} release metadata; \
                     refusing to download",
                    asset.name
                ));
            }
        },
        Err(_) => {
            metadata_note = "metadata-unavailable-sha256-recorded";
            None
        }
    };
    if let Some(size) = metadata.as_ref().and_then(|m| m.size) {
        if size == 0 || size > MAX_SPARK_ASSET_BYTES {
            return Err(format!(
                "GitHub metadata size for {} is {size} bytes, outside the \
                 1..={MAX_SPARK_ASSET_BYTES} cap; refusing",
                asset.name
            ));
        }
    }
    let bytes = fetch(&url, MAX_SPARK_ASSET_BYTES)?;
    let replace = args
        .get("replace")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let installed = install_downloaded(
        &bytes,
        &spark_store_dir_in(store),
        asset,
        metadata.as_ref().and_then(|m| m.sha256.as_deref()),
        metadata.as_ref().and_then(|m| m.size),
        replace,
    )?;
    Ok(json!({
        "engine": SPARK_ID,
        "display_name": SPARK_DISPLAY_NAME,
        "version": SPARK_VERSION,
        "asset": asset.name,
        "platform": asset.platform,
        "kind": asset.kind,
        "url": url,
        "metadata": metadata_note,
        "download": installed,
        "executed": false,
        "installed": false,
        "note": "Downloaded into the KeimKern engine store only. KeimKern never \
                 installs or runs it automatically; discovery now finds it via the \
                 store, and an explicit engines probe=true runs --version.",
    }))
}

fn https_fetch(url: &str, max_bytes: u64) -> Result<Vec<u8>, String> {
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("bad download URL: {e}"))?;
    if parsed.scheme() != "https"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || !parsed
            .host_str()
            .is_some_and(|host| GITHUB_HOSTS.contains(&host))
    {
        return Err(format!(
            "refusing non-GitHub or non-HTTPS download URL {url:?}"
        ));
    }
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(600))
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            let url = attempt.url();
            if url.scheme() != "https"
                || !url.username().is_empty()
                || url.password().is_some()
                || !url
                    .host_str()
                    .is_some_and(|host| GITHUB_HOSTS.contains(&host))
            {
                return attempt.error("Spark download redirects must stay on HTTPS GitHub hosts");
            }
            if attempt.previous().len() >= MAX_REDIRECTS {
                return attempt.error("Spark download redirect limit exceeded");
            }
            attempt.follow()
        }))
        .build()
        .map_err(|e| format!("could not create HTTPS client: {e}"))?;
    let response = client
        .get(url)
        .header(reqwest::header::USER_AGENT, "Synthexis-KeimKern-Studio")
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .map_err(|e| format!("could not fetch {url}: {e}"))?;
    if !response.status().is_success() {
        return Err(format!(
            "GitHub returned HTTP {} for {url}",
            response.status()
        ));
    }
    if response.url().scheme() != "https"
        || !response
            .url()
            .host_str()
            .is_some_and(|host| GITHUB_HOSTS.contains(&host))
    {
        return Err("GitHub response did not remain on an HTTPS GitHub host".to_string());
    }
    if response
        .content_length()
        .is_some_and(|length| length > max_bytes)
    {
        return Err(format!(
            "GitHub response exceeds the {max_bytes}-byte limit"
        ));
    }
    use std::io::Read;
    let mut bytes = Vec::new();
    response
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| format!("could not read GitHub response: {e}"))?;
    if bytes.len() as u64 > max_bytes {
        return Err(format!(
            "GitHub response exceeds the {max_bytes}-byte limit"
        ));
    }
    Ok(bytes)
}

/// `engine_download` action (Spark only, confirm=true).
pub fn engine_download_value(args: &Value) -> Result<Value, String> {
    if cfg!(target_os = "android") {
        return Err(
            "Android: KeimKern does not download or install the Spark APK; the asset is \
             listed in the engines catalog for manual installation."
                .to_string(),
        );
    }
    download_spark_with(args, std::env::consts::OS, &engine_store_dir(), https_fetch)
}

// ---------------------------------------------------------------------------
// Spark project scaffold (explicit, confirm-gated, new/empty folder).
// ---------------------------------------------------------------------------

/// `engine_scaffold` action: write a minimal Spark project into a
/// new or empty folder. Other engines are guidance-only (their
/// project layouts belong to their own editors/toolchains).
pub fn engine_scaffold_value(args: &Value) -> Result<Value, String> {
    if args.get("confirm").and_then(Value::as_bool) != Some(true) {
        return Err(
            "engine_scaffold requires explicit confirm=true; nothing was written".to_string(),
        );
    }
    let engine = parse_engine_arg(args)?
        .unwrap_or_else(|| engine_by_id(SPARK_ID).expect("catalog contains spark"));
    if engine.id != SPARK_ID {
        return Err(format!(
            "engine_scaffold only writes STANBEYOND Spark projects; for {} follow the \
             catalog guidance in the engines action",
            engine.display_name
        ));
    }
    let raw = args
        .get("path")
        .or_else(|| args.get("project_folder"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "engine_scaffold requires a path (absolute project folder)".to_string())?;
    let dir = PathBuf::from(raw);
    if !dir.is_absolute() {
        return Err("engine_scaffold path must be an absolute path".to_string());
    }
    if let Ok(meta) = std::fs::symlink_metadata(&dir) {
        if meta.file_type().is_symlink() {
            return Err(format!("{} is a symlink; refusing", dir.display()));
        }
        if !meta.is_dir() {
            return Err(format!("{} exists and is not a directory", dir.display()));
        }
        let mut entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("could not read {}: {e}", dir.display()))?;
        if entries.next().is_some() {
            return Err(format!(
                "{} is not empty; engine_scaffold only writes into a new or empty folder",
                dir.display()
            ));
        }
    } else if let Some(parent) = dir.parent() {
        if !parent.is_dir() {
            return Err(format!(
                "engine_scaffold parent {} does not exist",
                parent.display()
            ));
        }
    }
    let name = args
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Spark Project");
    if name.chars().count() > 128 || name.chars().any(|c| c.is_control()) {
        return Err("engine_scaffold name must be 1-128 printable characters".to_string());
    }
    let project = json!({
        "format": "stanbeyond-1",
        "name": name,
        "version": "0.1.0",
        "scenes": [{
            "name": "Main",
            "objects": [],
            "events": [],
            "background": [0.08, 0.09, 0.12],
        }],
    });
    let files: Vec<(PathBuf, String)> = vec![
        (
            dir.join("project.json"),
            serde_json::to_string_pretty(&project).unwrap_or_default(),
        ),
        (
            dir.join("scripts").join("main.lua"),
            "-- STANBEYOND Spark starter script (Lua).\n\
             -- Call the MCP get_lua_reference tool for the full Lua engine API.\n\
             -- Example: create_object(\"Hero\", \"sprite\", 0, 0, 0)\n"
                .to_string(),
        ),
        (
            dir.join("scripts").join("main.basic"),
            "' STANBEYOND Spark starter script (STANBEYOND Basic).\n\
             ' Call the MCP get_basic_reference tool for the full Basic reference.\n\
             ' Example: CREATE SPRITE \"Hero\"\n"
                .to_string(),
        ),
        (
            dir.join("README-keimkern-spark.md"),
            format!(
                "# {name} — STANBEYOND Spark project\n\n\
                 Scaffolded by Synthexis KeimKern Studio for STANBEYOND Spark \
                 v{SPARK_VERSION}.\n\n\
                 - `project.json` — project/scene JSON (format `stanbeyond-1`); scenes \
                 hold objects and linear When / If / Do event rows (dropdowns and \
                 checkboxes, no node graph).\n\
                 - `scripts/` — Lua (`.lua`) and STANBEYOND Basic (`.basic`) scripts.\n\
                 - `mods/`, `addons/` — data packs and behaviours.\n\n\
                 Open with `stanbeyond-engine --project project.json`, or drive it \
                 through Spark's MCP server: `stanbeyond-engine --mcp-stdio` (call \
                 `get_lua_reference` / `get_basic_reference` first, build with \
                 `create_object` / `set_property` / `add_event_row` / `run_lua` / \
                 `run_basic`, check with `run_play_test`).\n"
            ),
        ),
    ];
    std::fs::create_dir_all(dir.join("scripts"))
        .and_then(|_| std::fs::create_dir_all(dir.join("mods")))
        .and_then(|_| std::fs::create_dir_all(dir.join("addons")))
        .map_err(|e| {
            format!(
                "could not create scaffold folders in {}: {e}",
                dir.display()
            )
        })?;
    let mut written: Vec<String> = Vec::new();
    for (path, contents) in &files {
        std::fs::write(path, contents)
            .map_err(|e| format!("could not write {}: {e}", path.display()))?;
        written.push(path.display().to_string());
    }
    let spark = discover_spark();
    Ok(json!({
        "engine": SPARK_ID,
        "display_name": SPARK_DISPLAY_NAME,
        "project_folder": dir.display().to_string(),
        "project_name": name,
        "files_written": written,
        "folders": ["scripts", "mods", "addons"],
        "spark_discovery": spark_discovery_value(&spark),
        "next_steps": "Open the project in STANBEYOND Spark (--project project.json) or \
                       start its MCP server (--mcp-stdio); check with run_play_test.",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::unique_temp_path;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = unique_temp_path(name);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[cfg(unix)]
    fn make_executable(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, "#!/bin/sh\necho fake\n").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn catalog_lists_all_five_engines_with_spark_wired() {
        let ids: Vec<&str> = ENGINE_CATALOG.iter().map(|e| e.id).collect();
        assert_eq!(ids, vec!["unity", "unreal", "godot", "rust", "spark"]);
        let spark = engine_by_id("spark").unwrap();
        assert_eq!(spark.display_name, "STANBEYOND Spark");
        assert!(spark.downloadable);
        assert!(spark.guidance.contains("--mcp-stdio"));
        assert!(spark.guidance.contains("no node graph"));
        for engine in ENGINE_CATALOG.iter().filter(|e| e.id != "spark") {
            assert!(!engine.downloadable, "{}", engine.id);
        }
        // Aliases normalize; unknown engines are rejected.
        assert_eq!(normalize_engine_id("STANBEYOND Spark"), Some("spark"));
        assert_eq!(normalize_engine_id("stanbeyond-engine"), Some("spark"));
        assert_eq!(normalize_engine_id("Unreal Engine"), Some("unreal"));
        assert_eq!(normalize_engine_id("cryengine"), None);
        assert!(parse_engine_arg(&json!({ "engine": "cryengine" })).is_err());
        assert_eq!(
            parse_engine_arg(&json!({ "engine": "Spark" }))
                .unwrap()
                .unwrap()
                .id,
            "spark"
        );
        assert!(parse_engine_arg(&json!({})).unwrap().is_none());
    }

    #[test]
    fn spark_assets_platform_defaults_and_pinned_urls() {
        assert_eq!(
            default_spark_asset("windows").unwrap().name,
            "stanbeyond-spark.exe"
        );
        assert_eq!(
            default_spark_asset("linux").unwrap().name,
            "STANBEYOND-Spark-0.1.2-x86_64.AppImage",
            "Linux prefers the portable AppImage over the .deb"
        );
        assert!(default_spark_asset("macos").is_none(), "no macOS target");
        assert!(
            default_spark_asset("android").is_none(),
            "APK is never a default"
        );
        let names: Vec<&str> = SPARK_ASSETS.iter().map(|a| a.name).collect();
        assert!(names.contains(&"stanbeyond-spark_0.1.2_amd64.deb"));
        assert!(names.contains(&"stanbeyond-spark-release.apk"));
        let asset = default_spark_asset("linux").unwrap();
        assert_eq!(
            spark_asset_url(asset.name),
            "https://github.com/PropTheRtRevDrSirStanleyG05/stanbeyond-spark/releases/download/v0.1.2/STANBEYOND-Spark-0.1.2-x86_64.AppImage"
        );
        assert!(validate_spark_download_url(&spark_asset_url(asset.name), asset).is_ok());
        assert!(validate_spark_download_url("https://example.com/evil.AppImage", asset).is_err());
        assert!(validate_spark_download_url(
            "http://github.com/PropTheRtRevDrSirStanleyG05/stanbeyond-spark/releases/download/v0.1.2/STANBEYOND-Spark-0.1.2-x86_64.AppImage",
            asset
        )
        .is_err());
    }

    #[cfg(unix)]
    #[test]
    fn spark_discovery_env_store_path_fixtures() {
        let store = temp_dir("spark-store");
        let path_dir = temp_dir("spark-path");
        // Nothing anywhere.
        let found = discover_spark_in(None, &store, &[path_dir.clone()]);
        assert!(found.path.is_none());
        // PATH hit (stanbeyond-engine name).
        make_executable(&path_dir.join("stanbeyond-engine"));
        let found = discover_spark_in(None, &store, &[path_dir.clone()]);
        assert_eq!(found.source, Some("path"));
        // Store hit wins over PATH.
        let store_bin_dir = spark_store_dir_in(&store);
        std::fs::create_dir_all(&store_bin_dir).unwrap();
        make_executable(&store_bin_dir.join("STANBEYOND-Spark-0.1.2-x86_64.AppImage"));
        let found = discover_spark_in(None, &store, &[path_dir.clone()]);
        assert_eq!(found.source, Some("store"));
        // Env wins over both.
        let env_bin = path_dir.join("my-spark");
        make_executable(&env_bin);
        let found = discover_spark_in(Some(env_bin.to_str().unwrap()), &store, &[path_dir.clone()]);
        assert_eq!(found.source, Some("env"));
        assert_eq!(found.path.as_deref(), Some(env_bin.as_path()));
        // Unusable env fails closed instead of falling through.
        let found = discover_spark_in(
            Some("/nonexistent/stanbeyond-spark"),
            &store,
            &[path_dir.clone()],
        );
        assert!(found.path.is_none());
        assert!(found.env_error.unwrap().contains(SPARK_ENV_BIN));
        let _ = std::fs::remove_dir_all(&store);
        let _ = std::fs::remove_dir_all(&path_dir);
    }

    #[test]
    fn download_confirm_gate_and_engine_scope() {
        let store = temp_dir("spark-dl-gate");
        let fetch = |_: &str, _: u64| -> Result<Vec<u8>, String> {
            panic!("fetcher must not run without confirm")
        };
        let err = download_spark_with(&json!({}), "linux", &store, fetch).unwrap_err();
        assert!(err.contains("confirm=true"), "{err}");
        let err = download_spark_with(
            &json!({ "confirm": true, "engine": "unity" }),
            "linux",
            &store,
            fetch,
        )
        .unwrap_err();
        assert!(err.contains("only downloads STANBEYOND Spark"), "{err}");
        // No macOS default asset.
        let err =
            download_spark_with(&json!({ "confirm": true }), "macos", &store, fetch).unwrap_err();
        assert!(err.contains("no macOS target"), "{err}");
        let _ = std::fs::remove_dir_all(&store);
    }

    #[test]
    fn download_with_fake_fetcher_verifies_checksum_and_writes_atomically() {
        let store = temp_dir("spark-dl-ok");
        let payload = b"fake-appimage-bytes".to_vec();
        let sha = crate::update_channel::sha256_hex(&payload);
        let metadata = serde_json::to_vec(&json!({
            "assets": [{
                "name": "STANBEYOND-Spark-0.1.2-x86_64.AppImage",
                "size": payload.len(),
                "digest": format!("sha256:{sha}"),
            }]
        }))
        .unwrap();
        let payload_clone = payload.clone();
        let fetch = move |url: &str, _max: u64| -> Result<Vec<u8>, String> {
            if url.starts_with("https://api.github.com/") {
                Ok(metadata.clone())
            } else {
                assert!(url.starts_with("https://github.com/"), "{url}");
                Ok(payload_clone.clone())
            }
        };
        let value = download_spark_with(
            &json!({ "confirm": true, "engine": "spark" }),
            "linux",
            &store,
            fetch,
        )
        .unwrap();
        assert_eq!(value["asset"], "STANBEYOND-Spark-0.1.2-x86_64.AppImage");
        assert_eq!(value["download"]["checksum_verified"], true);
        assert_eq!(value["download"]["sha256"], sha);
        assert_eq!(value["executed"], false);
        assert_eq!(value["installed"], false);
        let dest = spark_store_dir_in(&store).join("STANBEYOND-Spark-0.1.2-x86_64.AppImage");
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        // No partial left behind; record written beside the asset.
        let names: Vec<String> = std::fs::read_dir(spark_store_dir_in(&store))
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(!names.iter().any(|n| n.contains(".part-")), "{names:?}");
        assert!(names.contains(&"spark-download.json".to_string()));
        // Discovery now finds it via the store (exec bit set on unix).
        #[cfg(unix)]
        {
            let found = discover_spark_in(None, &store, &[]);
            assert_eq!(found.source, Some("store"));
            assert_eq!(found.download_record.unwrap()["sha256"], sha);
        }
        let _ = std::fs::remove_dir_all(&store);
    }

    #[test]
    fn download_checksum_mismatch_and_missing_metadata_paths() {
        let store = temp_dir("spark-dl-bad");
        // Checksum mismatch: refused, nothing kept.
        let metadata = serde_json::to_vec(&json!({
            "assets": [{
                "name": "stanbeyond-spark.exe",
                "size": 4,
                "digest": format!("sha256:{}", "0".repeat(64)),
            }]
        }))
        .unwrap();
        let fetch = move |url: &str, _max: u64| -> Result<Vec<u8>, String> {
            if url.starts_with("https://api.github.com/") {
                Ok(metadata.clone())
            } else {
                Ok(b"evil".to_vec())
            }
        };
        let err =
            download_spark_with(&json!({ "confirm": true }), "windows", &store, fetch).unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "{err}");
        assert!(!spark_store_dir_in(&store)
            .join("stanbeyond-spark.exe")
            .exists());
        // Metadata unavailable: pinned URL still fetched, SHA recorded.
        let fetch = |url: &str, _max: u64| -> Result<Vec<u8>, String> {
            if url.starts_with("https://api.github.com/") {
                Err("offline".to_string())
            } else {
                Ok(b"apk-bytes".to_vec())
            }
        };
        let value = download_spark_with(
            &json!({ "confirm": true, "asset": "stanbeyond-spark-release.apk" }),
            "linux",
            &store,
            fetch,
        )
        .unwrap();
        assert_eq!(value["metadata"], "metadata-unavailable-sha256-recorded");
        assert_eq!(value["download"]["checksum_verified"], false);
        assert_eq!(
            value["download"]["sha256"],
            crate::update_channel::sha256_hex(b"apk-bytes")
        );
        // Metadata parses but asset missing: fail closed.
        let metadata = serde_json::to_vec(&json!({ "assets": [] })).unwrap();
        let fetch = move |url: &str, _max: u64| -> Result<Vec<u8>, String> {
            if url.starts_with("https://api.github.com/") {
                Ok(metadata.clone())
            } else {
                panic!("asset fetch must not run when metadata lacks the asset")
            }
        };
        let err =
            download_spark_with(&json!({ "confirm": true }), "linux", &store, fetch).unwrap_err();
        assert!(err.contains("not in the GitHub"), "{err}");
        let _ = std::fs::remove_dir_all(&store);
    }

    #[test]
    fn install_downloaded_size_cap_and_replace_rules() {
        let dir = temp_dir("spark-install");
        let asset = default_spark_asset("linux").unwrap();
        // Size mismatch vs metadata.
        assert!(install_downloaded(b"abc", &dir, asset, None, Some(9), false).is_err());
        // Empty refused.
        assert!(install_downloaded(b"", &dir, asset, None, None, false).is_err());
        let first = install_downloaded(b"one", &dir, asset, None, None, false).unwrap();
        assert_eq!(first["already_present"], false);
        // Same bytes again: already present, no error.
        let again = install_downloaded(b"one", &dir, asset, None, None, false).unwrap();
        assert_eq!(again["already_present"], true);
        // Different bytes without replace: refused.
        assert!(install_downloaded(b"two", &dir, asset, None, None, false).is_err());
        // With replace: overwritten.
        let replaced = install_downloaded(b"two", &dir, asset, None, None, true).unwrap();
        assert_eq!(replaced["already_present"], false);
        assert_eq!(std::fs::read(dir.join(asset.name)).unwrap(), b"two");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn brief_carries_spark_mcp_scaffold_and_check_guidance() {
        let spark = engine_by_id("spark").unwrap();
        let missing = SparkDiscovery::default();
        let brief = engine_brief(spark, &missing);
        for needle in [
            "STANBEYOND Spark",
            "stanbeyond-1",
            "scripts/main.lua",
            "scripts/main.basic",
            "--mcp-stdio",
            "get_lua_reference",
            "get_basic_reference",
            "run_play_test",
            "no node graph",
            "not installed",
            "engine_download",
        ] {
            assert!(brief.contains(needle), "brief missing {needle:?}:\n{brief}");
        }
        let installed = SparkDiscovery {
            path: Some(PathBuf::from("/opt/spark/stanbeyond-engine")),
            source: Some("path"),
            ..SparkDiscovery::default()
        };
        let brief = engine_brief(spark, &installed);
        assert!(brief.contains("/opt/spark/stanbeyond-engine"), "{brief}");
        // Non-Spark briefs stay descriptive.
        let godot = engine_by_id("godot").unwrap();
        let brief = engine_brief(godot, &missing);
        assert!(
            brief.contains("Godot") && brief.contains("project.godot"),
            "{brief}"
        );
    }

    #[test]
    fn scaffold_writes_spark_project_and_refuses_nonempty() {
        let base = temp_dir("spark-scaffold");
        let project = base.join("my-game");
        // Confirm gate.
        assert!(engine_scaffold_value(&json!({
            "path": project.display().to_string(),
        }))
        .is_err());
        let value = engine_scaffold_value(&json!({
            "confirm": true,
            "engine": "spark",
            "path": project.display().to_string(),
            "name": "My Game",
        }))
        .unwrap();
        assert_eq!(value["engine"], "spark");
        let project_json: Value =
            serde_json::from_slice(&std::fs::read(project.join("project.json")).unwrap()).unwrap();
        assert_eq!(project_json["format"], "stanbeyond-1");
        assert_eq!(project_json["name"], "My Game");
        assert_eq!(project_json["scenes"][0]["name"], "Main");
        assert!(project.join("scripts/main.lua").is_file());
        assert!(project.join("scripts/main.basic").is_file());
        assert!(project.join("mods").is_dir());
        assert!(project.join("addons").is_dir());
        // Second run into the now non-empty folder is refused.
        assert!(engine_scaffold_value(&json!({
            "confirm": true,
            "path": project.display().to_string(),
        }))
        .is_err());
        // Non-Spark scaffold is guidance-only.
        let other = base.join("unity-game");
        let err = engine_scaffold_value(&json!({
            "confirm": true, "engine": "unity",
            "path": other.display().to_string(),
        }))
        .unwrap_err();
        assert!(err.contains("only writes STANBEYOND Spark"), "{err}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn engines_value_shape_without_probe() {
        let value = engines_value(&json!({})).unwrap();
        assert_eq!(value["probe_ran"], false);
        let engines = value["engines"].as_array().unwrap();
        assert_eq!(engines.len(), 5);
        let spark = engines.iter().find(|e| e["id"] == "spark").unwrap();
        assert_eq!(spark["display_name"], "STANBEYOND Spark");
        assert_eq!(spark["downloadable_by_keimkern"], true);
        assert_eq!(
            spark["discovery"]["download"]["assets"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert!(spark.get("version_probe").is_none());
    }
}
