use crate::{
    api, code3d, craft_engines, escalation,
    fim::{FimRequest, FimSuggestion},
    fim_http::JsonFimAdapter,
    fresh_dispatch::{self, DispatchEvent, DispatchHandle, DispatchRequest},
    orchestrator_board::OrchestratorBoard,
    pseudo_ai,
};
use craft_anything_ai::AiHub;
use craft_anything_engine::Engine;
use craft_anything_ui_egui::KeimKernExtension as CraftExtension;
use egui_37::{ComboBox, Ui};
use serde_json::{json, Value};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

const MAX_ANDROID_GLB_BYTES: usize = 12 * 1024 * 1024;
const GLB_BASE64_PREFIX: &str = "KEIMKERN_GLTF_BASE64\n";

const FIM_LANGUAGES: &[&str] = &[
    "auto",
    "text",
    "rust",
    "python",
    "javascript",
    "typescript",
    "json",
    "html",
    "css",
    "markdown",
    "gdscript",
];

fn char_index_to_byte_offset(text: &str, char_index: usize) -> usize {
    text.char_indices()
        .nth(char_index)
        .map(|(byte_offset, _)| byte_offset)
        .unwrap_or(text.len())
}

fn selection_to_byte_range(text: &str, primary: usize, secondary: usize) -> Range<usize> {
    let start = char_index_to_byte_offset(text, primary.min(secondary));
    let end = char_index_to_byte_offset(text, primary.max(secondary));
    start..end
}

fn resolve_fim_language(selected: &str, path: Option<&Path>) -> String {
    if selected != "auto" {
        return selected.to_owned();
    }
    let extension = path
        .and_then(Path::extension)
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "rs" => "rust",
        "py" => "python",
        "js" | "jsx" | "mjs" => "javascript",
        "ts" | "tsx" => "typescript",
        "json" => "json",
        "html" | "htm" => "html",
        "css" => "css",
        "md" | "markdown" => "markdown",
        "gd" | "gdscript" => "gdscript",
        _ => "text",
    }
    .to_owned()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Overview,
    PseudoAi,
    Api,
    Model3d,
    Spark,
    Fim,
    Dispatch,
    Orchestrator,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SceneProvider {
    Pseudo,
    NoAuth,
    Byok,
}

struct GeneratedModel {
    bytes: Arc<Vec<u8>>,
    language: String,
    provider: String,
    objects: usize,
    triangles: usize,
}

struct PendingDispatchApproval {
    tool: String,
    input: Value,
    reply: SyncSender<bool>,
}

pub struct KeimKernCraftExtension {
    page: Page,
    pseudo_query: String,
    pseudo_answer: Option<String>,
    pseudo_status: String,
    pseudo_rx: Option<Receiver<Result<String, String>>>,
    api_addr: String,
    api_token: String,
    api_escalation_enabled: bool,
    api_noauth_enabled: bool,
    api_byok_enabled: bool,
    api_chimera_enabled: bool,
    api_gguf_enabled: bool,
    api_checkpoint: String,
    api_noauth_endpoint: String,
    api_noauth_model: String,
    api_byok_endpoint: String,
    api_byok_model: String,
    api_byok_key_env: String,
    api_byok_separate_models: bool,
    api_byok_planning_model: String,
    api_byok_acting_model: String,
    api_byok_vision_model: String,
    api_send_images_to_byok: bool,
    api_send_local_vision_summary_to_noauth: bool,
    api_gguf_model_path: String,
    api_gguf_planning_path: String,
    api_gguf_vision_path: String,
    api_gguf_mmproj_path: String,
    api_gguf_separate_models: bool,
    api_server: Option<api::ApiServer>,
    api_start_rx: Option<Receiver<Result<api::ApiServer, String>>>,
    api_status: String,
    scene_prompt: String,
    scene_language: usize,
    scene_provider: SceneProvider,
    scene_endpoint: String,
    scene_model: String,
    scene_key_env: String,
    scene_remote_disclosure: bool,
    scene_busy: bool,
    scene_rx: Option<Receiver<Result<GeneratedModel, String>>>,
    generated: Option<GeneratedModel>,
    scene_status: String,
    scene_save_rx: Option<Receiver<Result<Option<String>, String>>>,
    android_save_rx: Option<Receiver<Result<Vec<PathBuf>, String>>>,
    spark_project_name: String,
    spark_folder_name: String,
    spark_busy: bool,
    spark_rx: Option<Receiver<Result<String, String>>>,
    spark_status: String,
    fim_enabled: bool,
    fim_path: Option<PathBuf>,
    fim_text: String,
    fim_selection: Range<usize>,
    fim_language: String,
    fim_version: u64,
    fim_model: String,
    fim_endpoint: String,
    fim_key_env: String,
    fim_open_rx: Option<Receiver<Result<(PathBuf, String), String>>>,
    fim_rx: Option<Receiver<Result<FimSuggestion, String>>>,
    fim_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    fim_suggestion: Option<FimSuggestion>,
    fim_status: String,
    fim_dirty: bool,
    fim_provider_generation: u64,
    fim_provider_identity: (String, String, String),
    fim_undo: Option<(String, u64)>,
    dispatch_engine: Option<Arc<Engine>>,
    dispatch_hub: Option<Arc<AiHub>>,
    dispatch_session_factory: Option<fresh_dispatch::SessionFactory>,
    dispatch_project: String,
    dispatch_objective: String,
    dispatch_scope: String,
    dispatch_criteria: String,
    dispatch_backend_index: usize,
    dispatch_handle: Option<DispatchHandle>,
    dispatch_status: String,
    dispatch_task_id: Option<String>,
    dispatch_worktree: Option<PathBuf>,
    dispatch_packet: Option<PathBuf>,
    dispatch_answer: String,
    dispatch_detail: Option<String>,
    dispatch_success: Option<bool>,
    dispatch_cancelled: bool,
    dispatch_handoff: Option<crate::project_memory::TypedHandoff>,
    dispatch_handoff_persisted: Option<bool>,
    dispatch_handoff_error: Option<String>,
    dispatch_approval: Option<PendingDispatchApproval>,
    orchestrator: OrchestratorBoard,
}

impl Default for KeimKernCraftExtension {
    fn default() -> Self {
        Self {
            page: Page::Overview,
            pseudo_query: String::new(),
            pseudo_answer: None,
            pseudo_status: String::new(),
            pseudo_rx: None,
            api_addr: "127.0.0.1:8765".into(),
            api_token: String::new(),
            api_escalation_enabled: false,
            api_noauth_enabled: true,
            api_byok_enabled: false,
            api_chimera_enabled: false,
            api_gguf_enabled: false,
            api_checkpoint: "keimkern-scaled.ckpt".into(),
            api_noauth_endpoint: "https://text.pollinations.ai/openai".into(),
            api_noauth_model: "openai".into(),
            api_byok_endpoint: "https://api.openai.com/v1".into(),
            api_byok_model: String::new(),
            api_byok_key_env: "OPENAI_API_KEY".into(),
            api_byok_separate_models: false,
            api_byok_planning_model: String::new(),
            api_byok_acting_model: String::new(),
            api_byok_vision_model: String::new(),
            api_send_images_to_byok: false,
            api_send_local_vision_summary_to_noauth: false,
            api_gguf_model_path: String::new(),
            api_gguf_planning_path: String::new(),
            api_gguf_vision_path: String::new(),
            api_gguf_mmproj_path: String::new(),
            api_gguf_separate_models: false,
            api_server: None,
            api_start_rx: None,
            api_status: "Stopped".into(),
            scene_prompt: String::new(),
            scene_language: 0,
            scene_provider: SceneProvider::Pseudo,
            scene_endpoint: "https://text.pollinations.ai/openai".into(),
            scene_model: "openai".into(),
            scene_key_env: "OPENAI_API_KEY".into(),
            scene_remote_disclosure: false,
            scene_busy: false,
            scene_rx: None,
            generated: None,
            scene_status: String::new(),
            scene_save_rx: None,
            android_save_rx: None,
            spark_project_name: "Spark Project".into(),
            spark_folder_name: "spark-project".into(),
            spark_busy: false,
            spark_rx: None,
            spark_status: String::new(),
            fim_enabled: false,
            fim_path: None,
            fim_text: String::new(),
            fim_selection: 0..0,
            fim_language: "auto".into(),
            fim_version: 1,
            fim_model: "local-fim-model".into(),
            fim_endpoint: "http://127.0.0.1:8766/v1/fim".into(),
            fim_key_env: "KEIMKERN_FIM_API_KEY".into(),
            fim_open_rx: None,
            fim_rx: None,
            fim_cancel: None,
            fim_suggestion: None,
            fim_status: "Disabled".into(),
            fim_dirty: false,
            fim_provider_generation: 0,
            fim_provider_identity: (String::new(), String::new(), String::new()),
            fim_undo: None,
            dispatch_engine: None,
            dispatch_hub: None,
            dispatch_session_factory: None,
            dispatch_project: String::new(),
            dispatch_objective: String::new(),
            dispatch_scope: String::new(),
            dispatch_criteria: String::new(),
            dispatch_backend_index: 0,
            dispatch_handle: None,
            dispatch_status: "Not started".into(),
            dispatch_task_id: None,
            dispatch_worktree: None,
            dispatch_packet: None,
            dispatch_answer: String::new(),
            dispatch_detail: None,
            dispatch_success: None,
            dispatch_cancelled: false,
            dispatch_handoff: None,
            dispatch_handoff_persisted: None,
            dispatch_handoff_error: None,
            dispatch_approval: None,
            orchestrator: OrchestratorBoard::default(),
        }
    }
}

impl KeimKernCraftExtension {
    pub fn with_runtime(
        mut self,
        engine: Arc<Engine>,
        hub: Arc<AiHub>,
        session_factory: fresh_dispatch::SessionFactory,
    ) -> Self {
        self.dispatch_engine = Some(engine);
        self.dispatch_hub = Some(hub);
        self.dispatch_session_factory = Some(session_factory);
        self
    }

    fn poll_jobs(&mut self, ui: &Ui) {
        if let Some(rx) = &self.pseudo_rx {
            match rx.try_recv() {
                Ok(Ok(answer)) => {
                    self.pseudo_answer = Some(answer);
                    self.pseudo_status.clear();
                    self.pseudo_rx = None;
                    ui.ctx().request_repaint();
                }
                Ok(Err(error)) => {
                    self.pseudo_status = error;
                    self.pseudo_rx = None;
                    ui.ctx().request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.pseudo_status = "Pseudo-AI worker stopped unexpectedly.".into();
                    self.pseudo_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.api_start_rx {
            match rx.try_recv() {
                Ok(Ok(server)) => {
                    let addr = server.addr;
                    self.api_server = Some(server);
                    let backend = if self.api_chimera_enabled {
                        "Chimera"
                    } else {
                        "Pseudo-AI only"
                    };
                    self.api_status = format!("Running at http://{addr} ({backend})");
                    self.api_start_rx = None;
                    ui.ctx().request_repaint();
                }
                Ok(Err(error)) => {
                    self.api_status = format!("Could not start API: {error}");
                    self.api_start_rx = None;
                    ui.ctx().request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.api_status = "API startup worker stopped unexpectedly.".into();
                    self.api_start_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.scene_rx {
            match rx.try_recv() {
                Ok(Ok(model)) => {
                    self.scene_status = format!(
                        "Validated {} · {} object(s) · {} triangles · {} provider",
                        model.language, model.objects, model.triangles, model.provider
                    );
                    self.generated = Some(model);
                    self.scene_busy = false;
                    self.scene_rx = None;
                    ui.ctx().request_repaint();
                }
                Ok(Err(error)) => {
                    self.scene_status = format!("3D generation failed: {error}");
                    self.scene_busy = false;
                    self.scene_rx = None;
                    ui.ctx().request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.scene_status = "3D generation worker stopped unexpectedly.".into();
                    self.scene_busy = false;
                    self.scene_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.scene_save_rx {
            match rx.try_recv() {
                Ok(Ok(Some(path))) => {
                    self.scene_status = format!("Exported GLB to {}", path);
                    self.scene_save_rx = None;
                    ui.ctx().request_repaint();
                }
                Ok(Ok(None)) => {
                    self.scene_status = "Export cancelled.".into();
                    self.scene_save_rx = None;
                }
                Ok(Err(error)) => {
                    self.scene_status = format!("Could not export GLB: {error}");
                    self.scene_save_rx = None;
                }
                Err(TryRecvError::Disconnected) => {
                    self.scene_status = "GLB export worker stopped unexpectedly.".into();
                    self.scene_save_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.android_save_rx {
            match rx.try_recv() {
                Ok(Ok(paths)) => {
                    let backup = paths
                        .first()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "app-private backup unavailable".into());
                    self.scene_status = format!(
                        "Exported GLB through Android's document provider. Local backup: {backup}"
                    );
                    self.android_save_rx = None;
                    ui.ctx().request_repaint();
                }
                Ok(Err(error)) => {
                    self.scene_status = format!("Could not export GLB: {error}");
                    self.android_save_rx = None;
                }
                Err(TryRecvError::Disconnected) => {
                    self.scene_status =
                        "Android document-provider request stopped unexpectedly.".into();
                    self.android_save_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.fim_open_rx {
            match rx.try_recv() {
                Ok(result) => {
                    self.fim_open_rx = None;
                    match result {
                        Ok((path, text)) => {
                            if let Some(cancel) = &self.fim_cancel {
                                cancel.store(true, std::sync::atomic::Ordering::Release);
                            }
                            self.fim_path = Some(path);
                            self.fim_text = text;
                            let end = self.fim_text.len();
                            self.fim_selection = end..end;
                            self.fim_version = self.fim_version.wrapping_add(1);
                            self.fim_suggestion = None;
                            self.fim_dirty = false;
                            self.fim_status = "File opened".into();
                        }
                        Err(error) => self.fim_status = error,
                    }
                    ui.ctx().request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.fim_open_rx = None;
                    self.fim_status = "Android file-open worker stopped unexpectedly.".into();
                    ui.ctx().request_repaint();
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.spark_rx {
            match rx.try_recv() {
                Ok(Ok(status)) => {
                    self.spark_status = status;
                    self.spark_busy = false;
                    self.spark_rx = None;
                    ui.ctx().request_repaint();
                }
                Ok(Err(error)) => {
                    self.spark_status = error;
                    self.spark_busy = false;
                    self.spark_rx = None;
                    ui.ctx().request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.spark_status = "Spark task stopped unexpectedly.".into();
                    self.spark_busy = false;
                    self.spark_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
    }

    fn poll_fim(&mut self, ui: &Ui) {
        if let Some(rx) = &self.fim_rx {
            match rx.try_recv() {
                Ok(Ok(s)) => {
                    let cancelled = self
                        .fim_cancel
                        .as_ref()
                        .is_some_and(|cancel| cancel.load(std::sync::atomic::Ordering::Acquire));
                    let doc = self
                        .fim_path
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    if !cancelled
                        && self.fim_enabled
                        && s.document_id == doc
                        && s.document_version == self.fim_version
                        && s.capability_generation == self.fim_provider_generation
                    {
                        self.fim_suggestion = Some(s);
                        self.fim_status = "Provisional suggestion ready".into();
                    } else if !cancelled {
                        self.fim_status = "Stale FIM response discarded".into();
                    }
                    self.fim_rx = None;
                    self.fim_cancel = None;
                    ui.ctx().request_repaint();
                }
                Ok(Err(e)) => {
                    let cancelled = self
                        .fim_cancel
                        .as_ref()
                        .is_some_and(|cancel| cancel.load(std::sync::atomic::Ordering::Acquire));
                    if !cancelled {
                        self.fim_status = format!("FIM error: {e}");
                    }
                    self.fim_rx = None;
                    self.fim_cancel = None;
                    ui.ctx().request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.fim_status = "FIM worker stopped unexpectedly".into();
                    self.fim_rx = None;
                    self.fim_cancel = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
    }

    fn poll_dispatch(&mut self, ui: &Ui) {
        let mut finished = false;
        loop {
            let event = match self.dispatch_handle.as_ref() {
                Some(handle) => handle.events.try_recv(),
                None => break,
            };
            match event {
                Ok(DispatchEvent::Status(status)) => self.dispatch_status = status,
                Ok(DispatchEvent::Prepared {
                    task_id,
                    worktree,
                    packet,
                }) => {
                    self.dispatch_task_id = Some(task_id);
                    self.dispatch_worktree = Some(worktree);
                    self.dispatch_packet = Some(packet);
                    self.dispatch_status =
                        "Detached worktree prepared; starting a fresh ACP session.".into();
                }
                Ok(DispatchEvent::AssistantText(text)) => self.dispatch_answer.push_str(&text),
                Ok(DispatchEvent::HandoffReady {
                    handoff,
                    persisted,
                    persistence_error,
                }) => {
                    self.dispatch_handoff = Some(handoff);
                    self.dispatch_handoff_persisted = Some(persisted);
                    self.dispatch_handoff_error = persistence_error;
                }
                Ok(DispatchEvent::ApprovalNeeded { tool, input, reply }) => {
                    if let Some(previous) = self
                        .dispatch_approval
                        .replace(PendingDispatchApproval { tool, input, reply })
                    {
                        let _ = previous.reply.send(false);
                    }
                    self.dispatch_status =
                        "A one-time ACP tool approval is waiting for you.".into();
                }
                Ok(DispatchEvent::Finished {
                    task_id,
                    worktree,
                    success,
                    cancelled,
                    answer,
                    detail,
                }) => {
                    self.dispatch_task_id = Some(task_id);
                    if !worktree.as_os_str().is_empty() {
                        self.dispatch_worktree = Some(worktree);
                    }
                    self.dispatch_success = Some(success);
                    self.dispatch_cancelled = cancelled;
                    self.dispatch_answer = answer;
                    self.dispatch_detail = detail;
                    self.dispatch_status = if cancelled {
                        "Cancelled; the detached worktree is preserved for review.".into()
                    } else if success {
                        "Fresh ACP session completed.".into()
                    } else {
                        "Fresh ACP session did not complete successfully.".into()
                    };
                    finished = true;
                    break;
                }
                Err(TryRecvError::Disconnected) => {
                    self.dispatch_status = "Dispatch worker stopped unexpectedly.".into();
                    self.dispatch_detail =
                        Some("No final result was received from the worker.".into());
                    finished = true;
                    break;
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        if finished {
            self.dispatch_handle = None;
            if let Some(pending) = self.dispatch_approval.take() {
                let _ = pending.reply.send(false);
            }
        } else if self.dispatch_handle.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
    }

    fn start_dispatch(&mut self) {
        if self.dispatch_handle.is_some() {
            return;
        }
        let Some(engine) = self.dispatch_engine.as_ref().map(Arc::clone) else {
            self.dispatch_status = "Dispatch runtime is unavailable.".into();
            return;
        };
        let Some(hub) = self.dispatch_hub.as_ref().map(Arc::clone) else {
            self.dispatch_status = "AI backend configuration is unavailable.".into();
            return;
        };
        let Some(session_factory) = self.dispatch_session_factory.as_ref().map(Arc::clone) else {
            self.dispatch_status = "App-injected session factory is unavailable.".into();
            return;
        };
        let Some(backend) = fresh_dispatch::candidates(&hub)
            .into_iter()
            .nth(self.dispatch_backend_index)
        else {
            self.dispatch_status =
                "Choose an enabled local ACP backend that supports clean-room builder access."
                    .into();
            return;
        };
        let request = DispatchRequest {
            project: PathBuf::from(self.dispatch_project.trim()),
            backend,
            objective: self.dispatch_objective.clone(),
            scope: fresh_dispatch::lines(&self.dispatch_scope),
            acceptance_criteria: fresh_dispatch::lines(&self.dispatch_criteria),
        };
        match fresh_dispatch::start(engine, session_factory, request) {
            Ok(handle) => {
                self.dispatch_handle = Some(handle);
                self.dispatch_status = "Dispatch worker started.".into();
                self.dispatch_task_id = None;
                self.dispatch_worktree = None;
                self.dispatch_packet = None;
                self.dispatch_answer.clear();
                self.dispatch_detail = None;
                self.dispatch_success = None;
                self.dispatch_cancelled = false;
                self.dispatch_handoff = None;
                self.dispatch_handoff_persisted = None;
                self.dispatch_handoff_error = None;
                self.dispatch_approval = None;
            }
            Err(error) => self.dispatch_status = error,
        }
    }

    fn dispatch(&mut self, ui: &mut Ui) {
        ui.heading("Fresh-session worktree dispatch");
        ui.label("Prepares a detached worktree from a clean or accounted-for project state, then starts a new ACP builder session with no conversation resume.");
        ui.label("Direct ACP file access is limited to declared paths. Shell, network, and other ACP requests require one-time approval. A Git worktree is not an OS sandbox; review results before integrating them.");
        ui.separator();

        let candidates = self
            .dispatch_hub
            .as_ref()
            .map(|hub| fresh_dispatch::candidates(hub))
            .unwrap_or_default();
        if candidates.is_empty() {
            ui.label("No enabled local ACP backend with clean-room builder access is configured.");
        } else {
            self.dispatch_backend_index = self.dispatch_backend_index.min(candidates.len() - 1);
            let selected = candidates[self.dispatch_backend_index].config.model.clone();
            ComboBox::from_id_salt("keimkern-fresh-dispatch-backend")
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    for (index, candidate) in candidates.iter().enumerate() {
                        ui.selectable_value(
                            &mut self.dispatch_backend_index,
                            index,
                            candidate.config.model.as_str(),
                        );
                    }
                });
        }

        ui.label("Project directory");
        ui.add(
            egui_37::TextEdit::singleline(&mut self.dispatch_project)
                .hint_text("Absolute path to an existing Git project"),
        );
        ui.label("Task objective");
        ui.add(egui_37::TextEdit::multiline(&mut self.dispatch_objective).desired_rows(4));
        ui.label("Allowed project-relative paths (one per line)");
        ui.add(
            egui_37::TextEdit::multiline(&mut self.dispatch_scope)
                .desired_rows(3)
                .hint_text("src/module.rs\ntests"),
        );
        ui.label("Acceptance criteria (one per line)");
        ui.add(egui_37::TextEdit::multiline(&mut self.dispatch_criteria).desired_rows(3));

        let running = self.dispatch_handle.is_some();
        let mut start = false;
        let mut cancel = false;
        ui.horizontal(|ui| {
            start = ui
                .add_enabled(
                    !running && !candidates.is_empty(),
                    egui_37::Button::new("Prepare and start fresh task"),
                )
                .clicked();
            cancel = ui
                .add_enabled(running, egui_37::Button::new("Cancel"))
                .clicked();
        });
        if start {
            self.start_dispatch();
        }
        if cancel {
            if let Some(handle) = &self.dispatch_handle {
                handle.cancel();
            }
            self.dispatch_status =
                "Cancellation requested; any prepared worktree will be preserved.".into();
        }

        ui.separator();
        ui.label(format!("Status: {}", self.dispatch_status));
        if let Some(task_id) = &self.dispatch_task_id {
            ui.monospace(format!("Task: {task_id}"));
        }
        if let Some(worktree) = &self.dispatch_worktree {
            ui.monospace(format!("Worktree: {}", worktree.display()));
        }
        if let Some(packet) = &self.dispatch_packet {
            ui.monospace(format!("Packet: {}", packet.display()));
        }
        if let Some(detail) = &self.dispatch_detail {
            ui.label(detail);
        }
        if let Some(success) = self.dispatch_success {
            ui.label(if self.dispatch_cancelled {
                "Result: cancelled"
            } else if success {
                "Result: completed"
            } else {
                "Result: unsuccessful"
            });
        }
        if let Some(handoff) = &self.dispatch_handoff {
            ui.group(|ui| {
                ui.strong("Evidence-backed typed handoff");
                ui.label(format!("Goal: {}", handoff.goal));
                ui.label("Constraints / acceptance:");
                for constraint in handoff.constraints.iter().take(8) {
                    ui.label(format!("• {constraint}"));
                }
                if handoff.constraints.len() > 8 {
                    ui.label(format!("…and {} more", handoff.constraints.len() - 8));
                }
                ui.label(format!(
                    "{} changed file(s); {} verified check(s)",
                    handoff.changed_files.len(),
                    handoff.verified_checks.len()
                ));
                for path in handoff.changed_files.iter().take(8) {
                    ui.monospace(path);
                }
                if handoff.changed_files.len() > 8 {
                    ui.label(format!("…and {} more", handoff.changed_files.len() - 8));
                }
                for check in &handoff.verified_checks {
                    ui.label(format!("Verified: {} — {}", check.command, check.result));
                }
                if let Some(blocker) = &handoff.open_blocker {
                    ui.label(format!("Open blocker: {blocker}"));
                }
                ui.label(format!("Next action: {}", handoff.next_action));
                if self.dispatch_handoff_persisted == Some(true) {
                    ui.label("Saved to project memory.");
                } else if let Some(error) = &self.dispatch_handoff_error {
                    ui.label(format!("Project-memory handoff was not saved: {error}"));
                }
            });
        }

        let mut approval_choice = None;
        if let Some(approval) = self.dispatch_approval.as_ref() {
            ui.group(|ui| {
                ui.strong(format!("One-time approval requested: {}", approval.tool));
                ui.label("Review the exact ACP request before choosing. Approval applies only to this request.");
                let payload = serde_json::to_string_pretty(&approval.input)
                    .unwrap_or_else(|_| approval.input.to_string());
                egui_37::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                    ui.monospace(payload);
                });
                ui.horizontal(|ui| {
                    if ui.button("Allow once").clicked() {
                        approval_choice = Some(true);
                    }
                    if ui.button("Deny").clicked() {
                        approval_choice = Some(false);
                    }
                });
            });
        }
        if let Some(allowed) = approval_choice {
            if let Some(approval) = self.dispatch_approval.take() {
                let _ = approval.reply.send(allowed);
            }
            self.dispatch_status = if allowed {
                "One-time request approved.".into()
            } else {
                "One-time request denied.".into()
            };
        }

        if !self.dispatch_answer.is_empty() {
            ui.label("Assistant result");
            ui.add(
                egui_37::TextEdit::multiline(&mut self.dispatch_answer)
                    .desired_rows(10)
                    .interactive(false),
            );
        }
    }

    fn orchestrator(&mut self, ui: &mut Ui) {
        let engine = self.dispatch_engine.as_ref();
        let hub = self.dispatch_hub.as_ref();
        self.orchestrator.show(ui, engine, hub);
    }

    fn nav(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            for (page, label) in [
                (Page::Overview, "Overview"),
                (Page::PseudoAi, "Pseudo-AI"),
                (Page::Api, "API"),
                (Page::Model3d, "3D Studio"),
                (Page::Spark, "Spark Engine"),
                (Page::Fim, "FIM Editor"),
                (Page::Dispatch, "Fresh Dispatch"),
                (Page::Orchestrator, "Orchestrator"),
            ] {
                ui.selectable_value(&mut self.page, page, label);
            }
        });
        ui.separator();
    }

    fn overview(&self, ui: &mut Ui) {
        ui.heading("KeimKern tools in Craft Anything");
        ui.label("This is the actual Craft Anything application shell: use its Home and Make flows, projects, and workbench. KeimKern's Pseudo-AI, local API, universal 3D tools, and Spark support live here as an integrated extension.");
        ui.add_space(8.0);
        ui.label("Choose a tool above. Remote providers stay opt-in; local Pseudo-AI and the loopback API keep work on this device.");
    }

    fn fim(&mut self, ui: &mut Ui) {
        ui.heading("FIM editor · dedicated JSON protocol");
        ui.label("Opt-in only: requests use separate prefix/suffix fields on the dedicated JSON FIM protocol; never chat or chat fallback.");
        if ui
            .checkbox(&mut self.fim_enabled, "Enable dedicated FIM requests")
            .changed()
            && !self.fim_enabled
        {
            if let Some(cancel) = &self.fim_cancel {
                cancel.store(true, std::sync::atomic::Ordering::Release);
            }
            self.fim_suggestion = None;
            self.fim_status = "FIM disabled; in-flight result will be discarded".into();
        }
        if ui
            .add_enabled(
                self.fim_open_rx.is_none(),
                egui_37::Button::new("Open local source file…"),
            )
            .clicked()
        {
            #[cfg(not(target_os = "android"))]
            if let Some(path) = rfd_17::FileDialog::new().pick_file() {
                match std::fs::read_to_string(&path) {
                    Ok(text) => {
                        if let Some(c) = &self.fim_cancel {
                            c.store(true, std::sync::atomic::Ordering::Release);
                        }
                        self.fim_path = Some(path);
                        self.fim_text = text;
                        let end = self.fim_text.len();
                        self.fim_selection = end..end;
                        self.fim_version = self.fim_version.wrapping_add(1);
                        self.fim_suggestion = None;
                        self.fim_dirty = false;
                        self.fim_status = "File opened".into();
                    }
                    Err(e) => self.fim_status = format!("Could not open file: {e}"),
                }
            }
            #[cfg(target_os = "android")]
            {
                let request = crate::android_picker::PickerRequest {
                    mode: crate::android_picker::MODE_FILE,
                    mime_types: "*/*".into(),
                    allow_multiple: false,
                    title: "Open source file for FIM".into(),
                    suggested_name: String::new(),
                    destination_directory: String::new(),
                    save_payload: String::new(),
                    backup_path: String::new(),
                };
                match crate::android_picker::start_picker(request) {
                    Ok(picker_rx) => {
                        let (tx, rx) = mpsc::channel();
                        std::thread::spawn(move || {
                            let result = picker_rx
                                .recv()
                                .map_err(|_| {
                                    "Android document picker stopped before returning a file."
                                        .to_owned()
                                })
                                .and_then(|selection| selection)
                                .and_then(|paths| {
                                    let path = paths.into_iter().next().ok_or_else(|| {
                                        "No source file was selected for FIM.".to_owned()
                                    })?;
                                    let text = std::fs::read_to_string(&path)
                                        .map_err(|error| format!("Could not open file: {error}"))?;
                                    Ok((path, text))
                                });
                            let _ = tx.send(result);
                        });
                        self.fim_open_rx = Some(rx);
                        self.fim_status = "Waiting for Android document selection…".into();
                    }
                    Err(error) => self.fim_status = format!("Could not open file: {error}"),
                }
            }
        }
        if let Some(path) = &self.fim_path {
            ui.label(path.display().to_string());
        }
        ui.horizontal(|ui| {
            ui.label("Backend: keimkern-dedicated-json-fim");
            ui.label("Model");
            ui.text_edit_singleline(&mut self.fim_model);
        });
        ui.horizontal(|ui| {
            ui.label("Dedicated FIM JSON endpoint");
            ui.text_edit_singleline(&mut self.fim_endpoint);
        });
        ui.horizontal(|ui| {
            ui.label("Credential environment-variable name");
            ui.text_edit_singleline(&mut self.fim_key_env);
        });
        let provider_identity = (
            self.fim_model.clone(),
            self.fim_endpoint.clone(),
            self.fim_key_env.clone(),
        );
        if self.fim_provider_identity != provider_identity {
            self.fim_provider_identity = provider_identity;
            self.fim_provider_generation = self.fim_provider_generation.wrapping_add(1);
            self.fim_suggestion = None;
            if let Some(cancel) = &self.fim_cancel {
                cancel.store(true, std::sync::atomic::Ordering::Release);
            }
            self.fim_status =
                "Provider settings changed; in-flight result will be discarded".into();
        }
        ComboBox::from_label("Language")
            .selected_text(&self.fim_language)
            .show_ui(ui, |ui| {
                for language in FIM_LANGUAGES {
                    ui.selectable_value(&mut self.fim_language, (*language).to_owned(), *language);
                }
            });
        let editor = egui_37::TextEdit::multiline(&mut self.fim_text)
            .code_editor()
            .desired_rows(16)
            .show(ui);
        let editor_changed = editor.response.changed();
        if let Some(cursor_range) = editor.cursor_range {
            self.fim_selection = selection_to_byte_range(
                &self.fim_text,
                cursor_range.primary.index.into(),
                cursor_range.secondary.index.into(),
            );
        } else if editor_changed {
            let end = self.fim_text.len();
            self.fim_selection = end..end;
        }
        if editor_changed {
            self.fim_version = self.fim_version.wrapping_add(1);
            self.fim_dirty = true;
            self.fim_suggestion = None;
            if let Some(c) = &self.fim_cancel {
                c.store(true, std::sync::atomic::Ordering::Release);
            }
        }
        let busy = self.fim_rx.is_some();
        if ui
            .add_enabled(
                self.fim_enabled && self.fim_path.is_some() && !busy,
                egui_37::Button::new(if self.fim_selection.start == self.fim_selection.end {
                    "Generate at cursor"
                } else {
                    "Replace selection with generated text"
                }),
            )
            .clicked()
        {
            let doc = self
                .fim_path
                .as_ref()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let req = FimRequest::from_document(
                self.fim_version,
                doc,
                self.fim_version,
                &self.fim_text,
                self.fim_selection.clone(),
                resolve_fim_language(&self.fim_language, self.fim_path.as_deref()),
                self.fim_provider_generation,
            );
            match req.and_then(|r| {
                JsonFimAdapter::new(
                    "keimkern-dedicated-json-fim",
                    self.fim_model.clone(),
                    &self.fim_endpoint,
                    Some(&self.fim_key_env),
                    self.fim_provider_generation,
                )
                .map(|a| (a, r))
            }) {
                Err(e) => self.fim_status = e,
                Ok((adapter, request)) => {
                    let (tx, rx) = mpsc::channel();
                    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
                    self.fim_cancel = Some(cancel.clone());
                    self.fim_rx = Some(rx);
                    self.fim_status = "Generating off UI thread…".into();
                    let spawn_result = std::thread::Builder::new()
                        .name("keimkern-fim".into())
                        .spawn(move || {
                            let result = if cancel.load(std::sync::atomic::Ordering::Acquire) {
                                Err("FIM request cancelled.".into())
                            } else {
                                crate::fim::request_cancellable(&adapter, &request, cancel.as_ref())
                            };
                            let _ = tx.send(result);
                        });
                    if let Err(error) = spawn_result {
                        self.fim_rx = None;
                        self.fim_cancel = None;
                        self.fim_status = format!("Could not start FIM worker: {error}");
                    }
                }
            }
        }
        if ui
            .add_enabled(busy, egui_37::Button::new("Cancel"))
            .clicked()
        {
            if let Some(c) = &self.fim_cancel {
                c.store(true, std::sync::atomic::Ordering::Release);
            }
            self.fim_status = "Cancellation requested".into();
        }
        if let Some(s) = &self.fim_suggestion {
            ui.group(|ui| {
                ui.label("Provisional suggestion · not inserted");
                ui.monospace(&s.text);
            });
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    self.fim_suggestion.is_some(),
                    egui_37::Button::new("Accept as one editor replacement"),
                )
                .clicked()
            {
                if let Some(s) = self.fim_suggestion.take() {
                    let doc = self
                        .fim_path
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    if s.document_id == doc
                        && s.document_version == self.fim_version
                        && s.capability_generation == self.fim_provider_generation
                        && s.replacement.end <= self.fim_text.len()
                        && self.fim_text.is_char_boundary(s.replacement.start)
                        && self.fim_text.is_char_boundary(s.replacement.end)
                    {
                        let previous = self.fim_text.clone();
                        let caret = s.replacement.start + s.text.len();
                        self.fim_text.replace_range(s.replacement, &s.text);
                        self.fim_selection = caret..caret;
                        self.fim_version = self.fim_version.wrapping_add(1);
                        self.fim_undo = Some((previous, self.fim_version));
                        self.fim_dirty = true;
                        self.fim_status = "Accepted as one replacement; save explicitly".into();
                    } else {
                        self.fim_status = "Stale suggestion discarded".into();
                    }
                }
            }
            if ui
                .add_enabled(
                    self.fim_suggestion.is_some(),
                    egui_37::Button::new("Dismiss"),
                )
                .clicked()
            {
                self.fim_suggestion = None;
                self.fim_status = "Suggestion dismissed".into();
            }
            if ui
                .add_enabled(
                    self.fim_undo.is_some(),
                    egui_37::Button::new("Undo accepted suggestion"),
                )
                .clicked()
            {
                if let Some((previous, accepted_version)) = self.fim_undo.take() {
                    if self.fim_version == accepted_version {
                        self.fim_text = previous;
                        let end = self.fim_text.len();
                        self.fim_selection = end..end;
                        self.fim_version = self.fim_version.wrapping_add(1);
                        self.fim_dirty = true;
                        self.fim_status = "Accepted suggestion undone".into();
                    } else {
                        self.fim_status =
                            "Undo unavailable after subsequent document changes".into();
                    }
                }
            }
            if ui
                .add_enabled(
                    self.fim_dirty && self.fim_path.is_some(),
                    egui_37::Button::new("Save to source file"),
                )
                .clicked()
            {
                if let Some(p) = &self.fim_path {
                    match std::fs::write(p, self.fim_text.as_bytes()) {
                        Ok(()) => {
                            self.fim_dirty = false;
                            self.fim_status = format!("Saved {}", p.display());
                        }
                        Err(e) => self.fim_status = format!("Could not save file: {e}"),
                    }
                }
            }
        });
        ui.label(&self.fim_status);
    }

    fn pseudo_ai(&mut self, ui: &mut Ui) {
        ui.heading("Pseudo-AI");
        ui.label("Local symbolic, deterministic, and probabilistic mechanisms answer first. External providers remain optional and require explicit selection.");
        ui.add_space(6.0);
        ui.add(
            egui_37::TextEdit::multiline(&mut self.pseudo_query)
                .hint_text("Ask a question or request a supported task…")
                .desired_rows(4),
        );
        let running = self.pseudo_rx.is_some();
        if ui
            .add_enabled(
                !running && !self.pseudo_query.trim().is_empty(),
                egui_37::Button::new(if running {
                    "Working…"
                } else {
                    "Ask local Pseudo-AI"
                }),
            )
            .clicked()
        {
            let question = self.pseudo_query.clone();
            let (tx, rx) = mpsc::channel();
            self.pseudo_rx = Some(rx);
            self.pseudo_status = "Running locally…".into();
            let _ = std::thread::Builder::new().name("keimkern-pseudo-ui".into()).spawn(move || {
                let mut engine = pseudo_ai::PseudoEngine::with_builtins();
                let _ = engine.load_community_knowledge_default();
                let answer = engine.answer_with_community_knowledge(&question)
                    .map(|answer| format!("{}\n\nMechanism: {} · confidence {:.0}%", answer.text, answer.mechanism, answer.confidence * 100.0))
                    .unwrap_or_else(|| "Pseudo-AI did not find a sufficiently grounded answer for this request.".into());
                let _ = tx.send(Ok(answer));
            });
        }
        if !self.pseudo_status.is_empty() {
            ui.label(&self.pseudo_status);
        }
        if let Some(answer) = &self.pseudo_answer {
            ui.separator();
            ui.label(answer);
        }
    }

    fn api(&mut self, ui: &mut Ui) {
        ui.heading("Local API · Chimera and Pseudo-AI");
        ui.label("Choose the local model backend. Pseudo-AI works without a checkpoint; Chimera loads a saved checkpoint. The default binds to loopback without authentication; non-loopback access requires a long bearer token.");
        ui.horizontal(|ui| {
            ui.label("Bind address");
            ui.text_edit_singleline(&mut self.api_addr);
        });
        ui.horizontal(|ui| {
            ui.label("Bearer token (optional on loopback)");
            ui.add(egui_37::TextEdit::singleline(&mut self.api_token).password(true));
        });
        let backend_editable = self.api_server.is_none() && self.api_start_rx.is_none();
        ui.add_enabled_ui(backend_editable, |ui| {
            ComboBox::from_label("KeimKern backend")
                .selected_text(if self.api_gguf_enabled { "GGUF + Chimera" } else if self.api_chimera_enabled { "Chimera checkpoint" } else { "Pseudo-AI" })
                .show_ui(ui, |ui| {
                    if ui.selectable_label(!self.api_chimera_enabled && !self.api_gguf_enabled, "Pseudo-AI").clicked() {
                        self.api_chimera_enabled = false; self.api_gguf_enabled = false;
                    }
                    if ui.selectable_label(self.api_chimera_enabled && !self.api_gguf_enabled, "Chimera checkpoint").clicked() {
                        self.api_chimera_enabled = true; self.api_gguf_enabled = false;
                    }
                    if ui.selectable_label(self.api_gguf_enabled, "GGUF + Chimera (final tier)").clicked() {
                        self.api_chimera_enabled = true; self.api_gguf_enabled = true;
                    }
                });
            if self.api_chimera_enabled {
                ui.horizontal(|ui| {
                    ui.label("Chimera checkpoint path");
                    ui.text_edit_singleline(&mut self.api_checkpoint);
                });
                ui.label("Use a saved checkpoint with a BPE tokenizer and trained JEPA predictor.");
            }
            if self.api_gguf_enabled {
                ui.label("GGUF is the final offline escalation tier. Choose a text model; vision also needs its compatible mmproj file.");
                ui.horizontal(|ui| {
                    ui.label("Acting GGUF model");
                    ui.text_edit_singleline(&mut self.api_gguf_model_path);
                    #[cfg(not(target_os = "android"))]
                    if ui.button("Browse…").clicked() {
                        if let Some(path) = rfd_17::FileDialog::new().add_filter("GGUF model", &["gguf"]).pick_file() {
                            self.api_gguf_model_path = path.to_string_lossy().into_owned();
                        }
                    }
                });
                ui.checkbox(&mut self.api_gguf_separate_models, "Use a different GGUF model for planning");
                if self.api_gguf_separate_models {
                    ui.horizontal(|ui| {
                        ui.label("Planning GGUF model");
                        ui.text_edit_singleline(&mut self.api_gguf_planning_path);
                        #[cfg(not(target_os = "android"))]
                        if ui.button("Browse…").clicked() {
                            if let Some(path) = rfd_17::FileDialog::new().add_filter("GGUF model", &["gguf"]).pick_file() {
                                self.api_gguf_planning_path = path.to_string_lossy().into_owned();
                            }
                        }
                    });
                }
            }
            if self.api_gguf_enabled || (self.api_escalation_enabled && self.api_noauth_enabled) {
                ui.separator();
                if self.api_gguf_enabled {
                    ui.label("Local Vision Sub-Agent for GGUF and No-Auth image preprocessing; the final GGUF tier defaults to its acting model when no separate vision model is selected.");
                } else {
                    ui.label("No-Auth image turns use this on-device Vision Sub-Agent before the text provider. Select a GGUF vision model and compatible mmproj; this does not enable GGUF as the final tier.");
                }
                ui.horizontal(|ui| {
                    ui.label("Local Vision Sub-Agent GGUF model (optional)");
                    ui.text_edit_singleline(&mut self.api_gguf_vision_path);
                    #[cfg(not(target_os = "android"))]
                    if ui.button("Browse…").clicked() {
                        if let Some(path) = rfd_17::FileDialog::new().add_filter("GGUF model", &["gguf"]).pick_file() {
                            self.api_gguf_vision_path = path.to_string_lossy().into_owned();
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Local vision mmproj GGUF");
                    ui.text_edit_singleline(&mut self.api_gguf_mmproj_path);
                    #[cfg(not(target_os = "android"))]
                    if ui.button("Browse…").clicked() {
                        if let Some(path) = rfd_17::FileDialog::new().add_filter("GGUF mmproj", &["gguf"]).pick_file() {
                            self.api_gguf_mmproj_path = path.to_string_lossy().into_owned();
                        }
                    }
                });
            }
        });
        ui.checkbox(
            &mut self.api_escalation_enabled,
            "Allow explicitly configured outbound No-Auth/BYOK provider escalation",
        );
        if self.api_escalation_enabled {
            ui.label("Order: Pseudo-AI → No-Auth → BYOK → local GGUF. No-Auth stays a text model; images are analyzed locally first. Raw images never go to No-Auth, and sending local image observations requires separate consent.");
            ui.checkbox(&mut self.api_noauth_enabled, "Use No-Auth text provider before BYOK");
            if self.api_noauth_enabled {
                ui.horizontal(|ui| { ui.label("No-Auth endpoint"); ui.text_edit_singleline(&mut self.api_noauth_endpoint); });
                ui.horizontal(|ui| { ui.label("No-Auth model"); ui.text_edit_singleline(&mut self.api_noauth_model); });
                let has_local_vision_model = !self.api_gguf_vision_path.trim().is_empty()
                    || (self.api_gguf_enabled && !self.api_gguf_model_path.trim().is_empty());
                let has_local_vision_pair = has_local_vision_model
                    && !self.api_gguf_mmproj_path.trim().is_empty();
                if !has_local_vision_pair {
                    self.api_send_local_vision_summary_to_noauth = false;
                }
                ui.add_enabled_ui(has_local_vision_pair, |ui| {
                    ui.checkbox(
                        &mut self.api_send_local_vision_summary_to_noauth,
                        "Allow local vision observations to be included in No-Auth prompts",
                    );
                });
                ui.label("Off by default: local observations stay on-device for Pseudo-AI's final composition. On sends only the local text summary; raw image bytes/URLs remain local.");
            }
            ui.checkbox(&mut self.api_byok_enabled, "Enable BYOK escalation after No-Auth");
            if self.api_byok_enabled {
                ui.horizontal(|ui| { ui.label("BYOK endpoint"); ui.text_edit_singleline(&mut self.api_byok_endpoint); });
                ui.add_enabled_ui(!self.api_byok_separate_models, |ui| {
                    ui.horizontal(|ui| { ui.label("BYOK model (shared planning + acting mode)"); ui.text_edit_singleline(&mut self.api_byok_model); });
                });
                ui.horizontal(|ui| {
                    ui.label("API-key environment variable name");
                    ui.text_edit_singleline(&mut self.api_byok_key_env);
                });
                ui.checkbox(&mut self.api_byok_separate_models, "Use different BYOK models for planning and acting");
                if self.api_byok_separate_models {
                    ui.horizontal(|ui| { ui.label("Planning model ID"); ui.text_edit_singleline(&mut self.api_byok_planning_model); });
                    ui.horizontal(|ui| { ui.label("Acting model ID"); ui.text_edit_singleline(&mut self.api_byok_acting_model); });
                }
                ui.horizontal(|ui| { ui.label("Vision Sub-Agent model ID (optional)"); ui.text_edit_singleline(&mut self.api_byok_vision_model); });
                if self.api_byok_vision_model.trim().is_empty() {
                    self.api_send_images_to_byok = false;
                }
                ui.add_enabled_ui(!self.api_byok_vision_model.trim().is_empty(), |ui| {
                    ui.checkbox(&mut self.api_send_images_to_byok, "Allow attached image data to be sent to this BYOK Vision Sub-Agent");
                });
                ui.label("Image sharing is a separate opt-in. Only inline images on the latest user message are forwarded; no remote URLs or prior-turn images.");
            }
        }
        ui.horizontal(|ui| {
            if self.api_server.is_none() && self.api_start_rx.is_none() {
                if ui.button("Start local API").clicked() {
                    let mut config = api::ApiConfig::default();
                    config.addr = self.api_addr.trim().to_string();
                    config.token =
                        (!self.api_token.trim().is_empty()).then(|| self.api_token.clone());
                    config.gguf_task_models = api::GgufTaskModels {
                        separate_planning_acting: self.api_gguf_enabled && self.api_gguf_separate_models,
                        planning_model_path: (self.api_gguf_enabled && self.api_gguf_separate_models && !self.api_gguf_planning_path.trim().is_empty())
                            .then(|| self.api_gguf_planning_path.trim().to_string()),
                        acting_model_path: (self.api_gguf_enabled && !self.api_gguf_model_path.trim().is_empty())
                            .then(|| self.api_gguf_model_path.trim().to_string()),
                        vision_model_path: (!self.api_gguf_vision_path.trim().is_empty())
                            .then(|| self.api_gguf_vision_path.trim().to_string()),
                        vision_mmproj_path: (!self.api_gguf_mmproj_path.trim().is_empty())
                            .then(|| self.api_gguf_mmproj_path.trim().to_string()),
                    };
                    if self.api_gguf_enabled {
                        config.backend = api::BackendMode::Gguf;
                        config.checkpoint = self.api_checkpoint.trim().to_string();
                        config.gguf_model_path = (!self.api_gguf_model_path.trim().is_empty()).then(|| self.api_gguf_model_path.trim().to_string());
                    } else if self.api_chimera_enabled {
                        config.backend = api::BackendMode::Chimera;
                        config.checkpoint = self.api_checkpoint.trim().to_string();
                    } else {
                        config.backend = api::BackendMode::PseudoOnly;
                    }
                    config.escalation.enabled = self.api_escalation_enabled && (self.api_noauth_enabled || self.api_byok_enabled);
                    config.escalation.send_context = false;
                    config.escalation.send_images_to_byok = self.api_escalation_enabled && self.api_byok_enabled && self.api_send_images_to_byok;
                    config.escalation.send_local_vision_summary_to_noauth = self.api_escalation_enabled
                        && self.api_noauth_enabled
                        && self.api_send_local_vision_summary_to_noauth;
                    if self.api_escalation_enabled {
                        config.escalation.providers.clear();
                        if self.api_noauth_enabled {
                            config.escalation.providers.push(escalation::ProviderConfig {
                                name: "ui-noauth".into(),
                                kind: escalation::ProviderKind::NoAuth,
                                base_url: self.api_noauth_endpoint.trim().to_string(),
                                model: self.api_noauth_model.trim().to_string(),
                                api_key_env: None,
                                enabled: true,
                                task_models: None,
                            });
                        }
                        if self.api_byok_enabled {
                            config.escalation.providers.push(escalation::ProviderConfig {
                                name: "ui-byok".into(),
                                kind: escalation::ProviderKind::Byok,
                                base_url: self.api_byok_endpoint.trim().to_string(),
                                model: if self.api_byok_separate_models {
                                    self.api_byok_acting_model.trim().to_string()
                                } else {
                                    self.api_byok_model.trim().to_string()
                                },
                                api_key_env: Some(self.api_byok_key_env.trim().to_string()),
                                enabled: true,
                                task_models: Some(escalation::ByokTaskModels {
                                    mode: if self.api_byok_separate_models { escalation::PlanActMode::Separate } else { escalation::PlanActMode::Shared },
                                    planning_model: self.api_byok_separate_models.then(|| self.api_byok_planning_model.trim().to_string()),
                                    acting_model: self.api_byok_separate_models.then(|| self.api_byok_acting_model.trim().to_string()),
                                    vision_model: (!self.api_byok_vision_model.trim().is_empty()).then(|| self.api_byok_vision_model.trim().to_string()),
                                }),
                            });
                        }
                    }
                    let (tx, rx) = mpsc::channel();
                    self.api_start_rx = Some(rx);
                    self.api_status = "Starting…".into();
                    let _ = std::thread::Builder::new()
                        .name("keimkern-api-ui".into())
                        .spawn(move || {
                            let _ = tx.send(api::start_server(&config));
                        });
                }
            } else if self.api_server.is_some() && ui.button("Stop local API").clicked() {
                if let Some(server) = self.api_server.take() {
                    let _ = std::thread::Builder::new()
                        .name("keimkern-api-stop".into())
                        .spawn(move || server.stop());
                }
                self.api_status = "Stopped".into();
            }
            ui.label(&self.api_status);
        });
    }

    fn model3d(&mut self, ui: &mut Ui) {
        ui.heading("Universal code-in-3D");
        ui.label("Choose a code dialect; KeimKern interprets it in a bounded local sandbox, validates the mesh, and exports GLB. Pseudo-AI is local. No-Auth and BYOK are optional outbound choices.");
        ui.add(
            egui_37::TextEdit::multiline(&mut self.scene_prompt)
                .hint_text("Describe a hard-surface or stylized 3D asset and its dimensions…")
                .desired_rows(3),
        );
        ComboBox::from_label("Scene language")
            .selected_text(
                code3d::SceneLanguage::ALL
                    .get(self.scene_language)
                    .map(|lang| lang.id())
                    .unwrap_or("keim-scene"),
            )
            .show_ui(ui, |ui| {
                for (index, language) in code3d::SceneLanguage::ALL.iter().enumerate() {
                    ui.selectable_value(&mut self.scene_language, index, language.id());
                }
            });
        ComboBox::from_label("Code provider")
            .selected_text(match self.scene_provider {
                SceneProvider::Pseudo => "Local Pseudo-AI",
                SceneProvider::NoAuth => "No-Auth API",
                SceneProvider::Byok => "BYOK API",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut self.scene_provider,
                    SceneProvider::Pseudo,
                    "Local Pseudo-AI",
                );
                ui.selectable_value(
                    &mut self.scene_provider,
                    SceneProvider::NoAuth,
                    "No-Auth API",
                );
                ui.selectable_value(&mut self.scene_provider, SceneProvider::Byok, "BYOK API");
            });
        if self.scene_provider != SceneProvider::Pseudo {
            ui.horizontal(|ui| {
                ui.label("OpenAI-compatible endpoint");
                ui.text_edit_singleline(&mut self.scene_endpoint);
            });
            ui.horizontal(|ui| {
                ui.label("Model");
                ui.text_edit_singleline(&mut self.scene_model);
            });
            if self.scene_provider == SceneProvider::Byok {
                ui.horizontal(|ui| {
                    ui.label("API-key environment variable name");
                    ui.text_edit_singleline(&mut self.scene_key_env);
                });
            }
            ui.checkbox(&mut self.scene_remote_disclosure, "I understand the current 3D prompt will be sent to this endpoint; session history and private memory are not attached.");
        }
        let language = code3d::SceneLanguage::ALL
            .get(self.scene_language)
            .copied()
            .unwrap_or(code3d::SceneLanguage::KeimScene);
        ui.horizontal(|ui| {
            let running = self.scene_busy;
            if ui
                .add_enabled(
                    !running
                        && !self.scene_prompt.trim().is_empty()
                        && (self.scene_provider == SceneProvider::Pseudo
                            || self.scene_remote_disclosure),
                    egui_37::Button::new(if running {
                        "Generating…"
                    } else {
                        "Generate and validate"
                    }),
                )
                .clicked()
            {
                self.start_scene_generation(language);
            }
            if self.generated.is_some()
                && ui
                    .add_enabled(
                        self.scene_save_rx.is_none() && self.android_save_rx.is_none(),
                        egui_37::Button::new("Export GLB"),
                    )
                    .clicked()
            {
                self.start_glb_export();
            }
        });
        if !self.scene_status.is_empty() {
            ui.label(&self.scene_status);
        }
        if let Some(model) = &self.generated {
            ui.label(format!(
                "Ready: {} · {} bytes · {} objects · {} triangles",
                model.language,
                model.bytes.len(),
                model.objects,
                model.triangles
            ));
        }
    }

    fn start_scene_generation(&mut self, language: code3d::SceneLanguage) {
        let prompt = self.scene_prompt.trim().to_string();
        let provider = self.scene_provider;
        let endpoint = self.scene_endpoint.trim().to_string();
        let model = self.scene_model.trim().to_string();
        let key_env = self.scene_key_env.trim().to_string();
        let (tx, rx) = mpsc::channel();
        self.scene_busy = true;
        self.generated = None;
        self.scene_status = "Generating and validating locally…".into();
        self.scene_rx = Some(rx);
        let _ = std::thread::Builder::new()
            .name("keimkern-code3d-ui".into())
            .spawn(move || {
                let provider: Box<dyn code3d::SceneCodeProvider + Send> = match provider {
                    SceneProvider::Pseudo => Box::new(code3d::PseudoSceneProvider { language }),
                    SceneProvider::NoAuth | SceneProvider::Byok => {
                        let kind = if provider == SceneProvider::NoAuth {
                            escalation::ProviderKind::NoAuth
                        } else {
                            escalation::ProviderKind::Byok
                        };
                        let config = escalation::ProviderConfig {
                            name: if provider == SceneProvider::NoAuth {
                                "ui-noauth-3d"
                            } else {
                                "ui-byok-3d"
                            }
                            .into(),
                            kind,
                            base_url: endpoint,
                            model,
                            api_key_env: (kind == escalation::ProviderKind::Byok)
                                .then_some(key_env),
                            enabled: true,
                            task_models: None,
                        };
                        Box::new(code3d::HttpSceneProvider {
                            inner: escalation::HttpProvider {
                                config,
                                timeout_secs: 90,
                                max_tokens: 4096,
                            },
                            kind: if provider == SceneProvider::NoAuth {
                                code3d::ProviderKind3d::Tier2NoAuth
                            } else {
                                code3d::ProviderKind3d::Tier2Byok
                            },
                        })
                    }
                };
                let request = code3d::GenerateRequest {
                    prompt,
                    language,
                    face_budget: 200_000,
                    repair_rounds: 2,
                    name: Some("KeimKern Asset".into()),
                    timeout: Duration::from_secs(180),
                };
                let result =
                    code3d::generate_with_repair(&*provider, &request).and_then(|outcome| {
                        let bytes = code3d::export_glb(&outcome.built, &outcome.provenance)?;
                        let objects = outcome.built.nodes.len();
                        let triangles = outcome
                            .built
                            .nodes
                            .iter()
                            .map(|node| node.mesh.indices.len() / 3)
                            .sum();
                        Ok(GeneratedModel {
                            bytes: Arc::new(bytes),
                            language: language.id().into(),
                            provider: provider.provider_name().into(),
                            objects,
                            triangles,
                        })
                    });
                let _ = tx.send(result);
            });
    }

    fn start_glb_export(&mut self) {
        let Some(model) = self.generated.as_ref() else {
            return;
        };
        #[cfg(target_os = "android")]
        {
            if model.bytes.len() > MAX_ANDROID_GLB_BYTES {
                self.scene_status = format!(
                    "This GLB is {} bytes; Android document export is capped at {} bytes. Reduce complexity and generate again.",
                    model.bytes.len(),
                    MAX_ANDROID_GLB_BYTES
                );
                return;
            }
            let payload = format!(
                "{}{}",
                GLB_BASE64_PREFIX,
                code3d::base64_encode(&model.bytes)
            );
            let request = crate::android_picker::PickerRequest {
                mode: crate::android_picker::MODE_SAVE,
                mime_types: "model/gltf-binary".into(),
                allow_multiple: false,
                title: "Export KeimKern 3D asset".into(),
                suggested_name: "keimkern-asset.glb".into(),
                destination_directory: String::new(),
                save_payload: payload,
                backup_path: String::new(),
            };
            match crate::android_picker::start_picker(request) {
                Ok(rx) => {
                    self.android_save_rx = Some(rx);
                    self.scene_status = "Choose where to save the GLB…".into();
                }
                Err(error) => {
                    self.scene_status = format!("Could not open Android document provider: {error}")
                }
            }
        }
        #[cfg(not(target_os = "android"))]
        {
            let bytes = Arc::clone(&model.bytes);
            let (tx, rx) = mpsc::channel();
            self.scene_save_rx = Some(rx);
            self.scene_status = "Choose where to save the GLB…".into();
            let _ = std::thread::Builder::new()
                .name("keimkern-glb-export".into())
                .spawn(move || {
                    let result = rfd_17::FileDialog::new()
                        .set_title("Export KeimKern 3D asset")
                        .add_filter("glTF Binary", &["glb"])
                        .set_file_name("keimkern-asset.glb")
                        .save_file()
                        .map(|path| {
                            std::fs::write(&path, bytes.as_slice())
                                .map(|()| path.display().to_string())
                                .map_err(|error| error.to_string())
                        })
                        .transpose();
                    let _ = tx.send(result);
                });
        }
    }

    fn spark(&mut self, ui: &mut Ui) {
        ui.heading("STANBEYOND Spark");
        ui.label("Spark is a selectable Craft Anything game-engine target. KeimKern's pinned Spark catalog, discovery, download, and empty-folder scaffold stay available here. Downloads are stored as assets only; they are not silently installed or executed.");
        let found = craft_engines::discover_spark();
        if let Some(path) = &found.path {
            ui.label(format!(
                "Discovered at {} (source: {})",
                path.display(),
                found.source.unwrap_or("unknown")
            ));
        } else {
            ui.label(format!(
                "Not installed. Checked env, KeimKern engine store, and PATH. Store: {}",
                found.store_dir.display()
            ));
        }
        if let Some(error) = &found.env_error {
            ui.colored_label(egui_37::Color32::RED, error);
        }
        ui.horizontal(|ui| {
            ui.label("Project name");
            ui.text_edit_singleline(&mut self.spark_project_name);
        });
        ui.horizontal(|ui| {
            ui.label("Project folder name");
            ui.text_edit_singleline(&mut self.spark_folder_name);
        });
        ui.horizontal(|ui| {
            let busy = self.spark_busy;
            #[cfg(not(target_os = "android"))]
            if ui
                .add_enabled(!busy, egui_37::Button::new("Download Spark asset"))
                .clicked()
            {
                self.start_spark_download();
            }
            #[cfg(target_os = "android")]
            ui.add_enabled(
                false,
                egui_37::Button::new("Download unavailable on Android"),
            );
            if ui
                .add_enabled(
                    !busy && safe_folder_name(&self.spark_folder_name),
                    egui_37::Button::new("Create starter project"),
                )
                .clicked()
            {
                self.start_spark_scaffold();
            }
        });
        if !self.spark_status.is_empty() {
            ui.label(&self.spark_status);
        }
        ui.label("Spark scripts are Lua or STANBEYOND Basic. 3D scene code options include Spark Lua and Basic, plus OpenSCAD, CadQuery, Blender Python, Three.js, Babylon.js, and glTF.");
    }

    fn start_spark_download(&mut self) {
        let (tx, rx) = mpsc::channel();
        self.spark_rx = Some(rx);
        self.spark_busy = true;
        self.spark_status =
            "Downloading the pinned Spark asset; no installer or binary is being run…".into();
        let _ = std::thread::Builder::new()
            .name("keimkern-spark-download".into())
            .spawn(move || {
                let result = craft_engines::engine_download_value(
                    &json!({"engine":"spark", "confirm":true}),
                )
                .and_then(|value| {
                    serde_json::to_string_pretty(&value).map_err(|error| error.to_string())
                });
                let _ = tx.send(result);
            });
    }

    fn start_spark_scaffold(&mut self) {
        let project_name = self.spark_project_name.trim().to_string();
        let folder_name = self.spark_folder_name.trim().to_string();
        let (tx, rx) = mpsc::channel();
        self.spark_rx = Some(rx);
        self.spark_busy = true;
        self.spark_status = "Choose a parent folder for the new Spark project…".into();
        let _ = std::thread::Builder::new()
            .name("keimkern-spark-scaffold".into())
            .spawn(move || {
                #[cfg(target_os = "android")]
                let result = android_spark_scaffold(&project_name, &folder_name);
                #[cfg(not(target_os = "android"))]
                let result = {
                    let Some(parent) = rfd_17::FileDialog::new()
                        .set_title("Choose parent folder for Spark project")
                        .pick_folder()
                    else {
                        let _ = tx.send(Ok("Project creation cancelled.".into()));
                        return;
                    };
                    let target = parent.join(&folder_name);
                    craft_engines::engine_scaffold_value(&json!({
                        "engine":"spark", "confirm":true, "path":target,
                        "name":project_name,
                    }))
                    .and_then(|value| {
                        serde_json::to_string_pretty(&value).map_err(|error| error.to_string())
                    })
                };
                let _ = tx.send(result);
            });
    }
}

#[cfg(target_os = "android")]
fn android_spark_scaffold(project_name: &str, folder_name: &str) -> Result<String, String> {
    use std::time::{SystemTime, UNIX_EPOCH};

    if !safe_folder_name(folder_name) {
        return Err("The Spark project folder name is invalid.".into());
    }
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let temporary =
        std::env::temp_dir().join(format!("keimkern-spark-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&temporary)
        .map_err(|error| format!("Could not prepare the Spark starter: {error}"))?;
    let project = temporary.join(folder_name);
    let payload_result: std::result::Result<String, String> = (|| {
        craft_engines::engine_scaffold_value(&json!({
            "engine": "spark",
            "confirm": true,
            "path": project.to_string_lossy(),
            "name": project_name,
        }))?;
        let read = |relative: &str| {
            std::fs::read_to_string(project.join(relative)).map_err(|error| error.to_string())
        };
        let payload = json!({
            "folder_name": folder_name,
            "directories": ["scripts", "mods", "addons"],
            "files": [
                {"path": "project.json", "content": read("project.json")?},
                {"path": "scripts/main.lua", "content": read("scripts/main.lua")?},
                {"path": "scripts/main.basic", "content": read("scripts/main.basic")?},
                {"path": "README-keimkern-spark.md", "content": read("README-keimkern-spark.md")?},
            ],
        })
        .to_string();
        if payload.len() > 128 * 1024 {
            return Err("The Spark starter exceeds the Android document-provider limit.".into());
        }
        Ok(payload)
    })();
    let _ = std::fs::remove_dir_all(&temporary);
    let payload = payload_result?;
    let receiver = crate::android_picker::start_picker(crate::android_picker::PickerRequest {
        mode: crate::android_picker::MODE_CREATE_TREE,
        mime_types: "*/*".into(),
        allow_multiple: false,
        title: "Choose where to create the Spark project".into(),
        suggested_name: folder_name.into(),
        destination_directory: String::new(),
        save_payload: payload,
        backup_path: String::new(),
    })?;
    let selected = receiver
        .recv()
        .map_err(|error| format!("Android folder selection failed: {error}"))??;
    match selected.first() {
        Some(path) => Ok(format!(
            "Created Spark starter project at {}",
            path.display()
        )),
        None => Ok("Project creation cancelled.".into()),
    }
}

fn safe_folder_name(value: &str) -> bool {
    let path = Path::new(value.trim());
    !value.trim().is_empty()
        && path.components().count() == 1
        && path
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
        && !value.chars().any(char::is_control)
}

impl CraftExtension for KeimKernCraftExtension {
    fn titlebar_control(&mut self, ui: &mut Ui) {
        let selected = self.page == Page::Orchestrator;
        let response = ui.selectable_label(selected, "Orchestrator");
        response.widget_info(|| {
            egui_37::WidgetInfo::selected(
                egui_37::Role::Button,
                true,
                selected,
                "Orchestrator mode",
            )
        });
        if response
            .on_hover_text("Open the native Orchestrator taskboard")
            .clicked()
        {
            self.page = if selected {
                Page::Overview
            } else {
                Page::Orchestrator
            };
        }
    }

    fn show(&mut self, ui: &mut Ui) {
        self.poll_jobs(ui);
        self.poll_fim(ui);
        self.poll_dispatch(ui);
        ui.heading("KeimKern");
        self.nav(ui);
        match self.page {
            Page::Overview => self.overview(ui),
            Page::PseudoAi => self.pseudo_ai(ui),
            Page::Api => self.api(ui),
            Page::Model3d => self.model3d(ui),
            Page::Spark => self.spark(ui),
            Page::Fim => self.fim(ui),
            Page::Dispatch => self.dispatch(ui),
            Page::Orchestrator => self.orchestrator(ui),
        }
        if self.pseudo_rx.is_some()
            || self.api_start_rx.is_some()
            || self.scene_busy
            || self.spark_busy
            || self.fim_open_rx.is_some()
            || self.fim_rx.is_some()
            || self.dispatch_handle.is_some()
            || self.orchestrator.worker_is_running()
        {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
    }

    fn open_spark_setup(&mut self) {
        self.page = Page::Spark;
    }
}

impl Drop for KeimKernCraftExtension {
    fn drop(&mut self) {
        if let Some(cancel) = &self.fim_cancel {
            cancel.store(true, std::sync::atomic::Ordering::Release);
        }
        if let Some(handle) = &self.dispatch_handle {
            handle.cancel();
        }
        if let Some(approval) = self.dispatch_approval.take() {
            let _ = approval.reply.send(false);
        }
        if let Some(server) = self.api_server.take() {
            let _ = std::thread::Builder::new()
                .name("keimkern-api-shutdown".into())
                .spawn(move || server.stop());
        }
    }
}
