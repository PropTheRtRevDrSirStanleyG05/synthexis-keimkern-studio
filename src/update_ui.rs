//! Signed OTA catalog UI plus repository-merged community-pack sync.
//!
//! Signed catalog checks and downloads happen only after an explicit user action;
//! merged knowledge sync has its own disclosed, default-on device preference.
//! Every asset defaults to opted out. Accepted files live in an OTA-specific
//! data directory; they are never merged into private memory or checkpoints.
use crate::community_contributions::{
    ContributionStore, KnowledgeContributionPack, KnowledgePackImportSummary,
};
use crate::community_knowledge::{CommunityKnowledgeStore, InstallAction, InstallSummary};
use crate::public_ota;
use crate::update_channel::{self, DownloadProgress};
use crate::update_security::{
    self, UpdateAsset, UpdateAssetKind, VerifiedCatalog, MAX_CATALOG_BYTES,
};
use egui_37 as egui;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_CATALOG_URL: &str = "https://github.com/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio/releases/latest/download/update-catalog.json";
const DOWNLOAD_CHUNK_BYTES: usize = 256 * 1024;
const MAX_PREFERENCE_BYTES: u64 = 64 * 1024;
const MERGED_MAIN_SYNC_INTERVAL: Duration = Duration::from_secs(6 * 60 * 60);

fn default_merged_main_sync_enabled() -> bool {
    true
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdatePreferences {
    opted_in_asset_ids: BTreeSet<String>,
    #[serde(default = "default_merged_main_sync_enabled")]
    merged_main_sync_enabled: bool,
}

enum UpdateEvent {
    Catalog(Result<VerifiedCatalog, String>),
    MergedMainSync(Result<usize, String>),
    DownloadProgress {
        id: String,
        progress: DownloadProgress,
    },
    DownloadFinished {
        id: String,
        catalog: VerifiedCatalog,
        asset: UpdateAsset,
        result: Result<String, String>,
    },
}

pub struct UpdateUiState {
    catalog_url: String,
    verified_catalog: Option<VerifiedCatalog>,
    opted_in_asset_ids: BTreeSet<String>,
    status: String,
    merged_main_sync_enabled: bool,
    merged_main_sync_busy: bool,
    merged_main_sync_status: String,
    last_merged_main_sync_attempt: Option<Instant>,
    busy: bool,
    active_download_id: Option<String>,
    progress: Option<DownloadProgress>,
    ready_knowledge_import: Option<(VerifiedCatalog, UpdateAsset, PathBuf)>,
    community_store: Option<CommunityKnowledgeStore>,
    community_store_error: Option<String>,
    sender: Sender<UpdateEvent>,
    receiver: Receiver<UpdateEvent>,
}

impl Default for UpdateUiState {
    fn default() -> Self {
        let (sender, receiver) = mpsc::channel();
        let (opted_in_asset_ids, merged_main_sync_enabled, status) = load_preferences();
        let (community_store, community_store_error) = match CommunityKnowledgeStore::load_default()
        {
            Ok(store) => (Some(store), None),
            Err(error) => (None, Some(error)),
        };
        let state = Self {
            catalog_url: DEFAULT_CATALOG_URL.to_string(),
            verified_catalog: None,
            opted_in_asset_ids,
            merged_main_sync_enabled,
            merged_main_sync_busy: false,
            merged_main_sync_status: String::new(),
            last_merged_main_sync_attempt: None,
            status,
            busy: false,
            active_download_id: None,
            progress: None,
            ready_knowledge_import: None,
            community_store,
            community_store_error,
            sender,
            receiver,
        };
        state
    }
}

impl UpdateUiState {
    pub fn render_panel(
        &mut self,
        ui: &mut egui::Ui,
        context: &egui::Context,
        contributions: &mut ContributionStore,
        contribution_status: &mut String,
    ) {
        self.poll_events();
        ui.heading("Merged community-pack sync");
        ui.label("With automatic sync on, this device checks the public repository when this panel is first opened and then every six hours while the panel is open. Merged repository packs are imported without a signed release catalog. The app validates pack schemas and declared local-verifier attestation fields, but does not rerun the original answer verifier; maintainer review and merge approve the content. Active records provide exact-question retrieval, not shared model-weight training. Sync downloads public pack files only and never uploads chats, local models, or private checkpoints.");
        let mut sync_enabled = self.merged_main_sync_enabled;
        if ui
            .checkbox(
                &mut sync_enabled,
                "Automatically sync merged community packs on this device (default on)",
            )
            .changed()
        {
            self.merged_main_sync_enabled = sync_enabled;
            match save_preferences(&self.opted_in_asset_ids, self.merged_main_sync_enabled) {
                Ok(()) if sync_enabled => {
                    self.merged_main_sync_status =
                        "Automatic merged-pack sync enabled on this device.".into();
                    self.start_merged_main_sync();
                }
                Ok(()) => {
                    self.merged_main_sync_status =
                        "Automatic merged-pack sync disabled; installed packs remain until removed or retracted by a manual sync.".into();
                }
                Err(error) => {
                    self.merged_main_sync_status = format!(
                        "Preference applies for this session but could not be saved: {error}"
                    );
                    if sync_enabled {
                        self.start_merged_main_sync();
                    }
                }
            }
        }
        if self.merged_main_sync_enabled
            && !self.busy
            && self
                .last_merged_main_sync_attempt
                .map_or(true, |last| last.elapsed() >= MERGED_MAIN_SYNC_INTERVAL)
        {
            self.start_merged_main_sync();
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.busy, egui::Button::new("Sync merged packs now"))
                .clicked()
            {
                self.start_merged_main_sync();
            }
            if self.merged_main_sync_busy {
                ui.label("Fetching and validating merged packs…");
            }
        });
        if !self.merged_main_sync_status.is_empty() {
            ui.label(&self.merged_main_sync_status);
        }
        ui.separator();
        ui.heading("Signed library updates");
        ui.label("Check for a signed release catalog when you choose. Each checkpoint or Pseudo-AI pack stays opted out until you enable it.");
        ui.label("Verified files stay separate from private memory and checkpoints. You can install a signed pack into local exact-question Pseudo-AI knowledge (not model weights), or separately stage verifier-passed records in the unchecked contribution review queue.");
        ui.horizontal(|ui| {
            ui.label("Catalog URL:");
            ui.add_enabled(
                !self.busy,
                egui::TextEdit::singleline(&mut self.catalog_url).desired_width(420.0),
            );
            if ui
                .add_enabled(!self.busy, egui::Button::new("Check signed catalog"))
                .clicked()
            {
                self.start_catalog_check();
            }
        });
        if !self.status.is_empty() {
            ui.label(&self.status);
        }
        let catalog_active = self.verified_catalog.as_ref().is_some_and(|catalog| {
            unix_now()
                .ok()
                .is_some_and(|now| update_security::validate_catalog(&catalog.catalog, now).is_ok())
        });
        if self.verified_catalog.is_some() && !catalog_active {
            ui.colored_label(
                egui::Color32::LIGHT_RED,
                "This verified catalog has expired; check again before downloading or installing.",
            );
        }
        if let Some(verified) = &self.verified_catalog {
            let current_catalog = verified.clone();
            ui.separator();
            ui.horizontal(|ui| {
                ui.strong(format!("{} channel", verified.catalog.channel));
                ui.label(format!("catalog v{}", verified.catalog.version));
                ui.label(format!("trusted key {}", verified.key_id));
            });
            ui.small(format!(
                "Issued {} · expires {} · app version {}",
                verified.catalog.issued_at_unix,
                verified.catalog.expires_at_unix,
                env!("CARGO_PKG_VERSION")
            ));
            let assets = verified.catalog.assets.clone();
            let mut download = None;
            egui::ScrollArea::vertical()
                .id_salt("signed-update-assets")
                .max_height(420.0)
                .show(ui, |ui| {
                    for asset in assets {
                        ui.push_id(&asset.id, |ui| {
                            ui.group(|ui| {
                                let compatible = update_security::app_version_compatible(
                                    &asset.compatibility.min_app_version,
                                    env!("CARGO_PKG_VERSION"),
                                );
                                let mut opted_in = self.opted_in_asset_ids.contains(&asset.id);
                                ui.horizontal(|ui| {
                                    ui.strong(format!(
                                        "{} · {}",
                                        asset.kind.label(),
                                        asset.version
                                    ));
                                    ui.label(format!(
                                        "{:.2} MiB",
                                        asset.size_bytes as f64 / 1_048_576.0
                                    ));
                                });
                                ui.label(format!("{}", asset.notes));
                                ui.small(format!(
                                    "License: {} · requires app {} or newer",
                                    asset.license, asset.compatibility.min_app_version
                                ));
                                if !compatible {
                                    ui.colored_label(
                                        egui::Color32::LIGHT_RED,
                                        "Not compatible with this app version",
                                    );
                                }
                                let checkbox = ui.add_enabled(
                                    compatible && catalog_active && !self.busy,
                                    egui::Checkbox::new(&mut opted_in, "Opt in to this asset"),
                                );
                                if checkbox.changed() {
                                    if opted_in {
                                        self.opted_in_asset_ids.insert(asset.id.clone());
                                    } else {
                                        self.opted_in_asset_ids.remove(&asset.id);
                                    }
                                    match save_preferences(
                                        &self.opted_in_asset_ids,
                                        self.merged_main_sync_enabled,
                                    ) {
                                        Ok(()) => {
                                            self.status = if opted_in {
                                                format!(
                                                    "Opted into {} updates on this device.",
                                                    asset.id
                                                )
                                            } else {
                                                format!(
                                                    "Opted out of {} updates on this device.",
                                                    asset.id
                                                )
                                            };
                                        }
                                        Err(error) => {
                                            self.status = format!(
                                                "Could not save update preference: {error}"
                                            );
                                        }
                                    }
                                }
                                if opted_in && compatible {
                                    if ui
                                        .add_enabled(
                                            !self.busy && catalog_active,
                                            egui::Button::new("Download and verify"),
                                        )
                                        .clicked()
                                    {
                                        download = Some((current_catalog.clone(), asset.clone()));
                                    }
                                }
                            });
                        });
                    }
                });
            if let Some((catalog, asset)) = download {
                self.start_download(catalog, asset);
            }
        }
        if let Some((catalog, asset, path)) = self.ready_knowledge_import.clone() {
            let staged_catalog_active = unix_now().ok().is_some_and(|now| {
                update_security::validate_catalog(&catalog.catalog, now).is_ok()
                    && catalog
                        .catalog
                        .assets
                        .iter()
                        .any(|candidate| candidate == &asset)
            });
            ui.separator();
            ui.strong(format!("Verified community pack ready: {}", asset.id));
            ui.small(format!(
                "{} v{} · {}",
                asset.kind.label(),
                asset.version,
                path.display()
            ));
            ui.label("Install explicitly to make records with valid verifier-pass attestations available to local Pseudo-AI. The importer checks these fields but does not rerun the original answer verifier; review the content before installing. The separate review-queue import remains unchecked and does not install or upload anything.");
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        staged_catalog_active && !self.busy && self.community_store.is_some(),
                        egui::Button::new("Install into local Pseudo-AI"),
                    )
                    .clicked()
                {
                    self.install_staged_community_pack(&catalog, &asset, &path);
                }
                if ui
                    .add_enabled(
                        staged_catalog_active && contributions.is_enabled() && !self.busy,
                        egui::Button::new("Import into contribution review queue"),
                    )
                    .clicked()
                {
                    match import_downloaded_knowledge_pack(&catalog, &asset, &path, contributions) {
                        Ok(summary) => {
                            let message = format_import_summary(&asset.id, summary);
                            match contributions.save_default() {
                                Ok(()) => {
                                    *contribution_status = message.clone();
                                    self.status = message;
                                }
                                Err(error) => {
                                    let message = format!(
                                        "{message} Queue changes are active for this session but could not be saved: {error}"
                                    );
                                    *contribution_status = message.clone();
                                    self.status = message;
                                }
                            }
                        }
                        Err(error) => {
                            self.status = format!("Could not import {}: {error}", asset.id);
                        }
                    }
                }
            });
        }
        self.render_installed_community_packs(ui);
        if let (Some(id), Some(progress)) = (&self.active_download_id, &self.progress) {
            ui.label(format!(
                "Downloading {id}: {} / {} bytes{}",
                progress.downloaded_bytes,
                progress.total_bytes,
                if progress.complete {
                    " · validating"
                } else {
                    ""
                }
            ));
            ui.add(
                egui::ProgressBar::new(if progress.total_bytes == 0 {
                    0.0
                } else {
                    progress.downloaded_bytes as f32 / progress.total_bytes as f32
                })
                .show_percentage(),
            );
        }
        if self.busy {
            context.request_repaint_after(Duration::from_millis(200));
        }
    }

    fn start_catalog_check(&mut self) {
        let parsed = match reqwest::Url::parse(self.catalog_url.trim()) {
            Ok(url)
                if url.scheme() == "https"
                    && url.host_str().is_some()
                    && url.username().is_empty()
                    && url.password().is_none() =>
            {
                url
            }
            _ => {
                self.status =
                    "Catalog URL must be HTTPS and must not contain embedded credentials.".into();
                return;
            }
        };
        self.busy = true;
        self.status = "Fetching and verifying signed catalog…".into();
        let sender = self.sender.clone();
        thread::spawn(move || {
            let result = (|| {
                let trusted = update_security::compiled_trusted_keys()?;
                let response = https_client()?
                    .get(parsed)
                    .send()
                    .map_err(|error| format!("catalog request failed: {error}"))?;
                if response.url().scheme() != "https" {
                    return Err("catalog request redirected to a non-HTTPS URL".into());
                }
                if !response.status().is_success() {
                    return Err(format!("catalog server returned {}", response.status()));
                }
                let mut bytes = Vec::new();
                response
                    .take(MAX_CATALOG_BYTES as u64 + 1)
                    .read_to_end(&mut bytes)
                    .map_err(|error| format!("could not read catalog: {error}"))?;
                if bytes.len() > MAX_CATALOG_BYTES {
                    return Err("signed catalog exceeds the 1 MiB limit".into());
                }
                let json =
                    std::str::from_utf8(&bytes).map_err(|_| "signed catalog is not valid UTF-8")?;
                update_security::verify_signed_catalog(json, &trusted, unix_now()?)
            })();
            let _ = sender.send(UpdateEvent::Catalog(result));
        });
    }

    fn start_merged_main_sync(&mut self) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.merged_main_sync_busy = true;
        self.last_merged_main_sync_attempt = Some(Instant::now());
        self.merged_main_sync_status =
            "Syncing merged repository packs into local Pseudo-AI retrieval…".into();
        let sender = self.sender.clone();
        thread::spawn(move || {
            let _ = sender.send(UpdateEvent::MergedMainSync(
                public_ota::sync_merged_main_knowledge_once(),
            ));
        });
    }

    fn start_download(&mut self, catalog: VerifiedCatalog, asset: UpdateAsset) {
        if self.busy || !self.opted_in_asset_ids.contains(&asset.id) {
            return;
        }
        let now = match unix_now() {
            Ok(now) => now,
            Err(error) => {
                self.status = format!("Cannot download {}: {error}", asset.id);
                return;
            }
        };
        if let Err(error) = validate_catalog_asset(&catalog, &asset, now) {
            self.status = format!("Cannot download {}: {error}", asset.id);
            return;
        }
        self.busy = true;
        self.active_download_id = Some(asset.id.clone());
        self.progress = None;
        self.status = format!("Preparing verified download for {}…", asset.id);
        let sender = self.sender.clone();
        thread::spawn(move || {
            let id = asset.id.clone();
            let result = download_asset(&catalog, &asset, &sender);
            let _ = sender.send(UpdateEvent::DownloadFinished {
                id,
                catalog,
                asset,
                result,
            });
        });
    }

    fn poll_events(&mut self) {
        loop {
            match self.receiver.try_recv() {
                Ok(UpdateEvent::Catalog(result)) => {
                    self.busy = false;
                    match result {
                        Ok(catalog) => {
                            let compatible_count = catalog
                                .catalog
                                .assets
                                .iter()
                                .filter(|asset| {
                                    update_security::app_version_compatible(
                                        &asset.compatibility.min_app_version,
                                        env!("CARGO_PKG_VERSION"),
                                    )
                                })
                                .count();
                            self.status = format!(
                                "Verified signed catalog: {} compatible assets in {} channel.",
                                compatible_count, catalog.catalog.channel
                            );
                            self.verified_catalog = Some(catalog);
                        }
                        Err(error) => self.status = format!("Catalog check failed: {error}"),
                    }
                }
                Ok(UpdateEvent::MergedMainSync(result)) => {
                    self.busy = false;
                    self.merged_main_sync_busy = false;
                    match result {
                        Ok(changed) => {
                            match CommunityKnowledgeStore::load_default() {
                                Ok(store) => {
                                    self.community_store = Some(store);
                                    self.community_store_error = None;
                                }
                                Err(error) => {
                                    self.community_store = None;
                                    self.community_store_error = Some(error.clone());
                                }
                            }
                            self.merged_main_sync_status = format!(
                                "Merged-pack sync complete: {changed} pack install, update, or retraction change(s). Active knowledge is exact-question retrieval only."
                            );
                        }
                        Err(error) => {
                            self.merged_main_sync_status =
                                format!("Merged-pack sync failed; existing local packs were retained: {error}");
                        }
                    }
                }
                Ok(UpdateEvent::DownloadProgress { id, progress }) => {
                    self.active_download_id = Some(id);
                    self.progress = Some(progress);
                }
                Ok(UpdateEvent::DownloadFinished {
                    id,
                    catalog,
                    asset,
                    result,
                }) => {
                    self.busy = false;
                    self.active_download_id = None;
                    self.progress = None;
                    self.status = match result {
                        Ok(path) => {
                            if asset.kind == UpdateAssetKind::PseudoAiKnowledgePack {
                                self.ready_knowledge_import =
                                    Some((catalog, asset, PathBuf::from(&path)));
                            }
                            format!("Verified {id}; saved separately at {path}")
                        }
                        Err(error) => format!("Download of {id} failed: {error}"),
                    };
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
    }

    fn install_staged_community_pack(
        &mut self,
        catalog: &VerifiedCatalog,
        asset: &UpdateAsset,
        path: &Path,
    ) {
        let Some(current_store) = self.community_store.as_ref() else {
            self.status = format!(
                "Cannot install community knowledge because the local store could not be loaded: {}",
                self.community_store_error.as_deref().unwrap_or("unknown store error")
            );
            return;
        };
        let mut proposed = current_store.clone();
        match install_downloaded_community_pack(catalog, asset, path, &mut proposed) {
            Ok(summary) => match proposed.save_default() {
                Ok(()) => {
                    let action = match summary.action {
                        InstallAction::Installed => "Installed",
                        InstallAction::Updated => "Updated",
                        InstallAction::AlreadyInstalled => "Already installed",
                    };
                    self.status = format!(
                        "{action} {} v{} into local Pseudo-AI: {} attested record(s) active; {} unverified record(s) retained but inactive.",
                        asset.id,
                        asset.version,
                        summary.active_records,
                        summary.held_unverified_records
                    );
                    self.community_store = Some(proposed);
                    self.community_store_error = None;
                }
                Err(error) => {
                    self.status = format!(
                        "Validated {} but could not save the local community store; it was not activated: {error}",
                        asset.id
                    );
                }
            },
            Err(error) => {
                self.status = format!("Could not install {}: {error}", asset.id);
            }
        }
    }

    fn render_installed_community_packs(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.heading("Installed community knowledge");
        ui.small("Merged-main packs can be reimported on the next automatic sync while sync is enabled; turn sync off before removing one to keep the local removal.");
        if let Some(error) = &self.community_store_error {
            ui.colored_label(
                egui::Color32::LIGHT_RED,
                format!("Local community store unavailable: {error}"),
            );
            return;
        }
        let installed = self
            .community_store
            .as_ref()
            .map(|store| {
                store
                    .installed_packs()
                    .map(|pack| (pack.id.clone(), pack.version.clone(), pack.records.len()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if installed.is_empty() {
            ui.label("No community knowledge packs are installed.");
            return;
        }
        let mut remove = None;
        for (id, version, records) in installed {
            ui.horizontal(|ui| {
                ui.label(format!("{id} v{version} · {records} stored records"));
                if ui.button("Remove").clicked() {
                    remove = Some(id.clone());
                }
            });
        }
        if let Some(id) = remove {
            let Some(current_store) = self.community_store.as_ref() else {
                return;
            };
            let mut proposed = current_store.clone();
            if proposed.remove_pack(&id) {
                match proposed.save_default() {
                    Ok(()) => {
                        self.community_store = Some(proposed);
                        self.status = format!("Removed community pack {id} from local Pseudo-AI.");
                    }
                    Err(error) => {
                        self.status =
                            format!("Could not save removal of community pack {id}: {error}");
                    }
                }
            }
        }
    }
}

fn import_downloaded_knowledge_pack(
    catalog: &VerifiedCatalog,
    asset: &UpdateAsset,
    path: &Path,
    contributions: &mut ContributionStore,
) -> Result<KnowledgePackImportSummary, String> {
    validate_catalog_asset(catalog, asset, unix_now()?)?;
    if asset.kind != UpdateAssetKind::PseudoAiKnowledgePack {
        return Err("selected asset is not a Pseudo-AI knowledge pack".into());
    }
    update_channel::verify_file(path, &asset.sha256, Some(asset.size_bytes))?;
    validate_downloaded_asset(asset, path)?;
    let json = fs::read_to_string(path)
        .map_err(|error| format!("could not read downloaded knowledge pack: {error}"))?;
    let pack = KnowledgeContributionPack::parse(&json)?;
    contributions.import_knowledge_pack(&pack)
}

fn format_import_summary(asset_id: &str, summary: KnowledgePackImportSummary) -> String {
    format!(
        "Imported {} verifier-passed record(s) from {asset_id} into the local review queue; skipped {} unverified, {} duplicate, and {} over-limit record(s). Imported records remain unchecked.",
        summary.added, summary.skipped_unverified, summary.skipped_duplicate, summary.skipped_limit
    )
}

fn https_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(90))
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 5 || attempt.url().scheme() != "https" {
                attempt.stop()
            } else {
                attempt.follow()
            }
        }))
        .build()
        .map_err(|error| format!("could not create HTTPS client: {error}"))
}

fn unix_now() -> Result<u64, String> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|error| format!("system clock is before the Unix epoch: {error}"))
}

fn storage_root() -> Result<PathBuf, String> {
    #[cfg(target_os = "windows")]
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("APPDATA"))
        .map(PathBuf::from);
    #[cfg(target_os = "macos")]
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|home| home.join("Library").join("Application Support"));
    #[cfg(all(unix, not(target_os = "macos")))]
    let base = absolute_xdg_data_home(std::env::var_os("XDG_DATA_HOME").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share")));
    base.map(|base| base.join("synthexis-keimkern-studio").join("ota"))
        .ok_or_else(|| "could not determine this user's application data directory".into())
}

fn preferences_path() -> Result<PathBuf, String> {
    Ok(storage_root()?.join("preferences.json"))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn absolute_xdg_data_home(path: Option<PathBuf>) -> Option<PathBuf> {
    path.filter(|path| path.is_absolute())
}

fn load_preferences() -> (BTreeSet<String>, bool, String) {
    let path = match preferences_path() {
        Ok(path) => path,
        Err(error) => {
            return (
                BTreeSet::new(),
                default_merged_main_sync_enabled(),
                format!("Update opt-ins default off: {error}"),
            )
        }
    };
    let Ok(metadata) = fs::metadata(&path) else {
        return (
            BTreeSet::new(),
            default_merged_main_sync_enabled(),
            "Per-asset update opt-ins default off on this device.".into(),
        );
    };
    if metadata.len() > MAX_PREFERENCE_BYTES {
        return (
            BTreeSet::new(),
            default_merged_main_sync_enabled(),
            "Saved update opt-ins exceed the size limit; all assets default to opted out.".into(),
        );
    }
    let parsed = fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<UpdatePreferences>(&bytes).ok());
    match parsed {
        Some(preferences)
            if preferences.opted_in_asset_ids.len() <= update_security::MAX_CATALOG_ASSETS
                && preferences
                    .opted_in_asset_ids
                    .iter()
                    .all(|id| safe_asset_id(id)) =>
        {
            (
                preferences.opted_in_asset_ids,
                preferences.merged_main_sync_enabled,
                "Per-asset update opt-ins loaded; assets not selected remain opted out.".into(),
            )
        }
        _ => (
            BTreeSet::new(),
            default_merged_main_sync_enabled(),
            "Saved update opt-ins are invalid; all assets default to opted out.".into(),
        ),
    }
}

fn save_preferences(ids: &BTreeSet<String>, merged_main_sync_enabled: bool) -> Result<(), String> {
    if ids.len() > update_security::MAX_CATALOG_ASSETS || ids.iter().any(|id| !safe_asset_id(id)) {
        return Err("asset selection is invalid".into());
    }
    let path = preferences_path()?;
    let json = serde_json::to_vec_pretty(&UpdatePreferences {
        opted_in_asset_ids: ids.clone(),
        merged_main_sync_enabled,
    })
    .map_err(|error| error.to_string())?;
    crate::atomic_file::write_atomic(&path, &json).map_err(|error| error.to_string())
}

fn safe_asset_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn safe_version(version: &str) -> String {
    version
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .take(64)
        .collect()
}

fn download_asset(
    catalog: &VerifiedCatalog,
    asset: &UpdateAsset,
    sender: &Sender<UpdateEvent>,
) -> Result<String, String> {
    validate_catalog_asset(catalog, asset, unix_now()?)?;
    let root = storage_root()?;
    let downloads = root.join("downloads");
    fs::create_dir_all(&downloads).map_err(|error| error.to_string())?;
    let extension = match asset.kind {
        UpdateAssetKind::ChimeraCheckpoint => "keimkern",
        UpdateAssetKind::PseudoAiKnowledgePack => "json",
    };
    let filename = format!(
        "{}-{}-{}.{}",
        asset.id,
        safe_version(&asset.version),
        &asset.sha256[..12],
        extension
    );
    let destination = downloads.join(filename);
    if destination.exists() {
        update_channel::verify_file(&destination, &asset.sha256, Some(asset.size_bytes))?;
        validate_downloaded_asset(asset, &destination)?;
        validate_catalog_asset(catalog, asset, unix_now()?)?;
        return Ok(destination.display().to_string());
    }
    let staged = downloads.join(format!("{}-{}.verify", asset.id, &asset.sha256[..12]));
    let _ = fs::remove_file(&staged);
    let mut source = update_channel::open_source(&asset.url)?;
    loop {
        let progress = match update_channel::download_resumable(
            &mut *source,
            &staged,
            asset.size_bytes,
            &asset.sha256,
            DOWNLOAD_CHUNK_BYTES,
            Some(1),
        ) {
            Ok(progress) => progress,
            Err(error) => {
                let _ = fs::remove_file(staged.with_extension("bad"));
                return Err(error);
            }
        };
        let complete = progress.complete;
        let _ = sender.send(UpdateEvent::DownloadProgress {
            id: asset.id.clone(),
            progress,
        });
        if complete {
            break;
        }
    }
    if let Err(error) = validate_downloaded_asset(asset, &staged) {
        let _ = fs::remove_file(&staged);
        return Err(error);
    }
    if let Err(error) = validate_catalog_asset(catalog, asset, unix_now()?) {
        let _ = fs::remove_file(&staged);
        return Err(error);
    }
    fs::rename(&staged, &destination).map_err(|error| error.to_string())?;
    Ok(destination.display().to_string())
}

fn validate_catalog_asset(
    catalog: &VerifiedCatalog,
    asset: &UpdateAsset,
    now_unix: u64,
) -> Result<(), String> {
    update_security::validate_catalog(&catalog.catalog, now_unix)?;
    if !catalog
        .catalog
        .assets
        .iter()
        .any(|candidate| candidate == asset)
    {
        return Err("asset is not present in the current verified catalog".into());
    }
    update_security::validate_asset(asset)?;
    if !update_security::app_version_compatible(
        &asset.compatibility.min_app_version,
        env!("CARGO_PKG_VERSION"),
    ) {
        return Err("asset is not compatible with this app version".into());
    }
    Ok(())
}

fn install_downloaded_community_pack(
    catalog: &VerifiedCatalog,
    asset: &UpdateAsset,
    path: &Path,
    store: &mut CommunityKnowledgeStore,
) -> Result<InstallSummary, String> {
    let now = unix_now()?;
    validate_catalog_asset(catalog, asset, now)?;
    if asset.kind != UpdateAssetKind::PseudoAiKnowledgePack {
        return Err("selected asset is not a Pseudo-AI knowledge pack".into());
    }
    update_channel::verify_file(path, &asset.sha256, Some(asset.size_bytes))?;
    validate_downloaded_asset(asset, path)?;
    let bytes = fs::read(path)
        .map_err(|error| format!("could not read staged community knowledge pack: {error}"))?;
    store.install_catalog_pack(catalog, asset, &bytes, now)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn relative_xdg_data_home_is_ignored() {
        assert_eq!(
            absolute_xdg_data_home(Some(PathBuf::from("relative-data"))),
            None
        );
        assert_eq!(
            absolute_xdg_data_home(Some(PathBuf::from("/tmp/xdg-data"))),
            Some(PathBuf::from("/tmp/xdg-data"))
        );
    }

    fn temp_asset_file(bytes: &[u8]) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "keimkern-ota-validation-{}-{nonce}.tmp",
            std::process::id()
        ));
        fs::write(&path, bytes).unwrap();
        path
    }

    fn test_asset(kind: UpdateAssetKind, size_bytes: u64) -> UpdateAsset {
        UpdateAsset {
            id: "ota-fixture".into(),
            kind,
            version: "1.0.0".into(),
            url: "https://example.invalid/asset".into(),
            sha256: "a".repeat(64),
            size_bytes,
            license: "MIT".into(),
            notes: String::new(),
            compatibility: update_security::AssetCompatibility {
                min_app_version: "0.2.0".into(),
                checkpoint_magic: (kind == UpdateAssetKind::ChimeraCheckpoint)
                    .then(|| "KEIMKRN8".into()),
                knowledge_pack_format: (kind == UpdateAssetKind::PseudoAiKnowledgePack)
                    .then(|| update_security::KNOWLEDGE_PACK_FORMAT.into()),
            },
        }
    }

    fn verified_test_catalog(asset: UpdateAsset) -> VerifiedCatalog {
        let now = unix_now().unwrap();
        let catalog = update_security::UpdateCatalog {
            format: update_security::CATALOG_FORMAT.into(),
            version: 1,
            channel: "stable".into(),
            issued_at_unix: now.saturating_sub(1),
            expires_at_unix: now + 3600,
            assets: vec![asset],
        };
        let payload = serde_json::to_string(&catalog).unwrap();
        let seed = "42".repeat(32);
        let (public_key, _) = update_security::derive_public_key_hex(&seed).unwrap();
        let trusted = update_security::TrustedUpdateKeys::from_public_key_hex(&public_key).unwrap();
        let signed = update_security::sign_catalog_payload(&payload, &seed).unwrap();
        update_security::verify_signed_catalog(&signed, &trusted, now).unwrap()
    }

    #[test]
    fn checkpoint_header_must_match_supported_catalog_compatibility() {
        let valid_path = temp_asset_file(b"KEIMKRN8checkpoint body");
        let valid_asset = test_asset(
            UpdateAssetKind::ChimeraCheckpoint,
            fs::metadata(&valid_path).unwrap().len(),
        );
        assert!(validate_downloaded_asset(&valid_asset, &valid_path).is_ok());
        fs::remove_file(valid_path).unwrap();

        let invalid_path = temp_asset_file(b"KEIMKRN7checkpoint body");
        let invalid_asset = test_asset(
            UpdateAssetKind::ChimeraCheckpoint,
            fs::metadata(&invalid_path).unwrap().len(),
        );
        assert!(validate_downloaded_asset(&invalid_asset, &invalid_path).is_err());
        fs::remove_file(invalid_path).unwrap();
    }

    #[test]
    fn knowledge_pack_must_pass_the_shared_structural_validator() {
        let pack = r#"{"format":"synthexis-pseudo-ai-knowledge-v1","version":1,"records":[{"question":"How?","answer":"Test it.","source":"human_authored","provenance":"reviewed fixture","evidence":["fixture evidence"],"caveats":"Test only.","verification":{"status":"candidate_unverified"}}]}"#;
        let valid_path = temp_asset_file(pack.as_bytes());
        let valid_asset = test_asset(
            UpdateAssetKind::PseudoAiKnowledgePack,
            fs::metadata(&valid_path).unwrap().len(),
        );
        assert!(validate_downloaded_asset(&valid_asset, &valid_path).is_ok());
        fs::remove_file(valid_path).unwrap();

        let invalid_path = temp_asset_file(b"{\"format\":\"wrong\"}");
        let invalid_asset = test_asset(
            UpdateAssetKind::PseudoAiKnowledgePack,
            fs::metadata(&invalid_path).unwrap().len(),
        );
        assert!(validate_downloaded_asset(&invalid_asset, &invalid_path).is_err());
        fs::remove_file(invalid_path).unwrap();
    }

    #[test]
    fn verified_ota_knowledge_pack_imports_locally_and_rechecks_hash() {
        let pack = KnowledgeContributionPack {
            format: crate::community_contributions::KNOWLEDGE_PACK_FORMAT.into(),
            version: 1,
            records: vec![crate::community_contributions::KnowledgePackRecord {
                question: "What does the fixture prove?".into(),
                answer: "Only its stated assertion.".into(),
                source: "frontier_agent".into(),
                provenance: "Included in a signed OTA fixture.".into(),
                evidence: vec!["tests::ota_fixture".into()],
                caveats: "Does not generalize beyond the fixture.".into(),
                verification: crate::community_contributions::KnowledgeVerification {
                    status: "local_verifier_passed".into(),
                    verifier_id: Some(crate::community_contributions::KNOWLEDGE_VERIFIER_ID.into()),
                    score: Some(0.96),
                },
            }],
        };
        let bytes = pack.to_json().unwrap().into_bytes();
        let path = temp_asset_file(&bytes);
        let mut asset = test_asset(UpdateAssetKind::PseudoAiKnowledgePack, bytes.len() as u64);
        asset.sha256 = update_channel::sha256_hex(&bytes);
        let catalog = verified_test_catalog(asset.clone());
        let mut contributions = ContributionStore::default();

        let summary =
            import_downloaded_knowledge_pack(&catalog, &asset, &path, &mut contributions).unwrap();
        assert_eq!(summary.added, 1);
        let imported = &contributions.knowledge_records()[0];
        assert_eq!(imported.source.as_str(), "frontier_agent");
        assert_eq!(imported.provenance, "Included in a signed OTA fixture.");
        assert!(!imported.selected);

        fs::write(&path, b"tampered").unwrap();
        assert!(
            import_downloaded_knowledge_pack(&catalog, &asset, &path, &mut contributions).is_err()
        );
        assert_eq!(contributions.knowledge_records().len(), 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn verified_ota_pack_installs_into_active_community_store_and_rechecks_hash() {
        let pack = KnowledgeContributionPack {
            format: crate::community_contributions::KNOWLEDGE_PACK_FORMAT.into(),
            version: 1,
            records: vec![crate::community_contributions::KnowledgePackRecord {
                question: "What does the fixture prove?".into(),
                answer: "Only its stated assertion.".into(),
                source: "frontier_agent".into(),
                provenance: "Included in a signed OTA fixture.".into(),
                evidence: vec!["tests::ota_fixture".into()],
                caveats: "Does not generalize beyond the fixture.".into(),
                verification: crate::community_contributions::KnowledgeVerification {
                    status: "local_verifier_passed".into(),
                    verifier_id: Some(crate::community_contributions::KNOWLEDGE_VERIFIER_ID.into()),
                    score: Some(0.96),
                },
            }],
        };
        let bytes = pack.to_json().unwrap().into_bytes();
        let path = temp_asset_file(&bytes);
        let mut asset = test_asset(UpdateAssetKind::PseudoAiKnowledgePack, bytes.len() as u64);
        asset.sha256 = update_channel::sha256_hex(&bytes);
        let catalog = verified_test_catalog(asset.clone());
        let mut store = CommunityKnowledgeStore::default();

        let summary =
            install_downloaded_community_pack(&catalog, &asset, &path, &mut store).unwrap();
        assert_eq!(summary.active_records, 1);
        assert_eq!(
            store.answer("what does the fixture prove?").unwrap().text,
            "Only its stated assertion."
        );

        let store_path = temp_asset_file(b"existing file replaced atomically");
        store.save(&store_path).unwrap();
        let persisted = CommunityKnowledgeStore::load(&store_path).unwrap();
        assert_eq!(
            persisted
                .answer("What does the fixture prove?")
                .unwrap()
                .text,
            "Only its stated assertion."
        );
        fs::remove_file(store_path).unwrap();

        fs::write(&path, b"tampered").unwrap();
        assert!(install_downloaded_community_pack(&catalog, &asset, &path, &mut store).is_err());
        assert_eq!(
            store.answer("What does the fixture prove?").unwrap().text,
            "Only its stated assertion."
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn expired_catalog_cannot_download_install_or_import_a_staged_pack() {
        let asset = test_asset(UpdateAssetKind::PseudoAiKnowledgePack, 1);
        let mut catalog = verified_test_catalog(asset.clone());
        let now = unix_now().unwrap();
        catalog.catalog.expires_at_unix = now;
        assert!(validate_catalog_asset(&catalog, &asset, now).is_err());

        let (sender, _receiver) = mpsc::channel();
        assert!(download_asset(&catalog, &asset, &sender).is_err());
        let mut store = CommunityKnowledgeStore::default();
        assert!(install_downloaded_community_pack(
            &catalog,
            &asset,
            Path::new("unused-staged-pack.json"),
            &mut store
        )
        .is_err());
        let mut contributions = ContributionStore::default();
        assert!(import_downloaded_knowledge_pack(
            &catalog,
            &asset,
            Path::new("unused-staged-pack.json"),
            &mut contributions
        )
        .is_err());
        assert_eq!(store.installed_pack_count(), 0);
        assert!(contributions.knowledge_records().is_empty());
    }
}

fn validate_downloaded_asset(asset: &UpdateAsset, path: &Path) -> Result<(), String> {
    let metadata = fs::metadata(path).map_err(|error| error.to_string())?;
    if metadata.len() != asset.size_bytes {
        return Err("downloaded asset size does not match its signed catalog entry".into());
    }
    match asset.kind {
        UpdateAssetKind::ChimeraCheckpoint => {
            let expected = asset
                .compatibility
                .checkpoint_magic
                .as_deref()
                .ok_or("signed checkpoint asset has no required magic")?;
            if !matches!(
                expected,
                "KEIMKRN2"
                    | "KEIMKRN3"
                    | "KEIMKRN4"
                    | "KEIMKRN5"
                    | "KEIMKRN6"
                    | "KEIMKRN7"
                    | "KEIMKRN8"
            ) {
                return Err("checkpoint format is not supported by this app".into());
            }
            let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
            let mut actual = [0u8; 8];
            file.read_exact(&mut actual)
                .map_err(|_| "checkpoint is shorter than its format header")?;
            if actual.as_slice() != expected.as_bytes() {
                return Err(
                    "checkpoint header does not match the signed compatibility declaration".into(),
                );
            }
            Ok(())
        }
        UpdateAssetKind::PseudoAiKnowledgePack => {
            if metadata.len() > update_security::MAX_KNOWLEDGE_PACK_BYTES {
                return Err("Pseudo-AI knowledge pack exceeds the supported 2 MiB limit".into());
            }
            if asset.compatibility.knowledge_pack_format.as_deref()
                != Some(update_security::KNOWLEDGE_PACK_FORMAT)
            {
                return Err("knowledge-pack format does not match the supported format".into());
            }
            let json = fs::read_to_string(path)
                .map_err(|error| format!("knowledge pack is not UTF-8 JSON: {error}"))?;
            let pack = KnowledgeContributionPack::parse(&json)?;
            if pack.records.is_empty() {
                return Err("Pseudo-AI knowledge pack contains no records".into());
            }
            Ok(())
        }
    }
}
