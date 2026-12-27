use crate::{api, code3d, craft_engines, escalation, pseudo_ai};
use craft_anything_ui_egui::KeimKernExtension as CraftExtension;
use egui_37::{ComboBox, Ui};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

const MAX_ANDROID_GLB_BYTES: usize = 12 * 1024 * 1024;
const GLB_BASE64_PREFIX: &str = "KEIMKERN_GLTF_BASE64\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Overview,
    PseudoAi,
    Api,
    Model3d,
    Spark,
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

pub struct KeimKernCraftExtension {
    page: Page,
    pseudo_query: String,
    pseudo_answer: Option<String>,
    pseudo_status: String,
    pseudo_rx: Option<Receiver<Result<String, String>>>,
    api_addr: String,
    api_token: String,
    api_escalation_enabled: bool,
    api_provider: usize,
    api_chimera_enabled: bool,
    api_checkpoint: String,
    api_endpoint: String,
    api_model: String,
    api_key_env: String,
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
            api_provider: 0,
            api_chimera_enabled: false,
            api_checkpoint: "keimkern-scaled.ckpt".into(),
            api_endpoint: "https://text.pollinations.ai/openai".into(),
            api_model: "openai".into(),
            api_key_env: "OPENAI_API_KEY".into(),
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
        }
    }
}

impl KeimKernCraftExtension {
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
                    let backend = if self.api_chimera_enabled { "Chimera" } else { "Pseudo-AI only" };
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
                    let backup = paths.first().map(|p| p.display().to_string()).unwrap_or_else(|| "app-private backup unavailable".into());
                    self.scene_status = format!("Exported GLB through Android's document provider. Local backup: {backup}");
                    self.android_save_rx = None;
                    ui.ctx().request_repaint();
                }
                Ok(Err(error)) => {
                    self.scene_status = format!("Could not export GLB: {error}");
                    self.android_save_rx = None;
                }
                Err(TryRecvError::Disconnected) => {
                    self.scene_status = "Android document-provider request stopped unexpectedly.".into();
                    self.android_save_rx = None;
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

    fn nav(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            for (page, label) in [
                (Page::Overview, "Overview"),
                (Page::PseudoAi, "Pseudo-AI"),
                (Page::Api, "API"),
                (Page::Model3d, "3D Studio"),
                (Page::Spark, "Spark Engine"),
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

    fn pseudo_ai(&mut self, ui: &mut Ui) {
        ui.heading("Pseudo-AI");
        ui.label("Local symbolic, deterministic, and probabilistic mechanisms answer first. External providers remain optional and require explicit selection.");
        ui.add_space(6.0);
        ui.add(egui_37::TextEdit::multiline(&mut self.pseudo_query).hint_text("Ask a question or request a supported task…").desired_rows(4));
        let running = self.pseudo_rx.is_some();
        if ui.add_enabled(!running && !self.pseudo_query.trim().is_empty(), egui_37::Button::new(if running { "Working…" } else { "Ask local Pseudo-AI" })).clicked() {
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
            ComboBox::from_label("KeimKern backend").selected_text(if self.api_chimera_enabled { "Chimera checkpoint" } else { "Pseudo-AI" }).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.api_chimera_enabled, false, "Pseudo-AI");
                ui.selectable_value(&mut self.api_chimera_enabled, true, "Chimera checkpoint");
            });
            if self.api_chimera_enabled {
                ui.horizontal(|ui| {
                    ui.label("Chimera checkpoint path");
                    ui.text_edit_singleline(&mut self.api_checkpoint);
                });
                ui.label("Use a saved checkpoint with a BPE tokenizer and trained JEPA predictor.");
            }
        });
        ui.checkbox(&mut self.api_escalation_enabled, "Allow explicitly configured outbound No-Auth/BYOK provider escalation");
        if self.api_escalation_enabled {
            ui.label("Disclosure: when enabled, a prompt may be sent to the selected endpoint. Session context remains off by default; BYOK secrets are read only from the named environment variable and are not saved here.");
            ComboBox::from_label("Provider type").selected_text(if self.api_provider == 0 { "No-Auth" } else { "BYOK" }).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.api_provider, 0, "No-Auth");
                ui.selectable_value(&mut self.api_provider, 1, "BYOK");
            });
            ui.horizontal(|ui| { ui.label("OpenAI-compatible endpoint"); ui.text_edit_singleline(&mut self.api_endpoint); });
            ui.horizontal(|ui| { ui.label("Model"); ui.text_edit_singleline(&mut self.api_model); });
            if self.api_provider == 1 {
                ui.horizontal(|ui| { ui.label("API-key environment variable name"); ui.text_edit_singleline(&mut self.api_key_env); });
            }
        }
        ui.horizontal(|ui| {
            if self.api_server.is_none() && self.api_start_rx.is_none() {
                if ui.button("Start local API").clicked() {
                    let mut config = api::ApiConfig::default();
                    config.addr = self.api_addr.trim().to_string();
                    config.token = (!self.api_token.trim().is_empty()).then(|| self.api_token.clone());
                    if self.api_chimera_enabled {
                        config.backend = api::BackendMode::Chimera;
                        config.checkpoint = self.api_checkpoint.trim().to_string();
                    } else {
                        config.backend = api::BackendMode::PseudoOnly;
                    }
                    config.escalation.enabled = self.api_escalation_enabled;
                    config.escalation.send_context = false;
                    if self.api_escalation_enabled {
                        let kind = if self.api_provider == 0 { escalation::ProviderKind::NoAuth } else { escalation::ProviderKind::Byok };
                        config.escalation.providers = vec![escalation::ProviderConfig {
                            name: if self.api_provider == 0 { "ui-noauth" } else { "ui-byok" }.into(),
                            kind,
                            base_url: self.api_endpoint.trim().to_string(),
                            model: self.api_model.trim().to_string(),
                            api_key_env: (kind == escalation::ProviderKind::Byok).then(|| self.api_key_env.trim().to_string()),
                            enabled: true,
                        }];
                    } else {
                        config.escalation.enabled = false;
                    }
                    let (tx, rx) = mpsc::channel();
                    self.api_start_rx = Some(rx);
                    self.api_status = "Starting…".into();
                    let _ = std::thread::Builder::new().name("keimkern-api-ui".into()).spawn(move || {
                        let _ = tx.send(api::start_server(&config));
                    });
                }
            } else if self.api_server.is_some() && ui.button("Stop local API").clicked() {
                if let Some(server) = self.api_server.take() {
                    let _ = std::thread::Builder::new().name("keimkern-api-stop".into()).spawn(move || server.stop());
                }
                self.api_status = "Stopped".into();
            }
            ui.label(&self.api_status);
        });
    }

    fn model3d(&mut self, ui: &mut Ui) {
        ui.heading("Universal code-in-3D");
        ui.label("Choose a code dialect; KeimKern interprets it in a bounded local sandbox, validates the mesh, and exports GLB. Pseudo-AI is local. No-Auth and BYOK are optional outbound choices.");
        ui.add(egui_37::TextEdit::multiline(&mut self.scene_prompt).hint_text("Describe a hard-surface or stylized 3D asset and its dimensions…").desired_rows(3));
        ComboBox::from_label("Scene language").selected_text(code3d::SceneLanguage::ALL.get(self.scene_language).map(|lang| lang.id()).unwrap_or("keim-scene")).show_ui(ui, |ui| {
            for (index, language) in code3d::SceneLanguage::ALL.iter().enumerate() {
                ui.selectable_value(&mut self.scene_language, index, language.id());
            }
        });
        ComboBox::from_label("Code provider").selected_text(match self.scene_provider { SceneProvider::Pseudo => "Local Pseudo-AI", SceneProvider::NoAuth => "No-Auth API", SceneProvider::Byok => "BYOK API" }).show_ui(ui, |ui| {
            ui.selectable_value(&mut self.scene_provider, SceneProvider::Pseudo, "Local Pseudo-AI");
            ui.selectable_value(&mut self.scene_provider, SceneProvider::NoAuth, "No-Auth API");
            ui.selectable_value(&mut self.scene_provider, SceneProvider::Byok, "BYOK API");
        });
        if self.scene_provider != SceneProvider::Pseudo {
            ui.horizontal(|ui| { ui.label("OpenAI-compatible endpoint"); ui.text_edit_singleline(&mut self.scene_endpoint); });
            ui.horizontal(|ui| { ui.label("Model"); ui.text_edit_singleline(&mut self.scene_model); });
            if self.scene_provider == SceneProvider::Byok {
                ui.horizontal(|ui| { ui.label("API-key environment variable name"); ui.text_edit_singleline(&mut self.scene_key_env); });
            }
            ui.checkbox(&mut self.scene_remote_disclosure, "I understand the current 3D prompt will be sent to this endpoint; session history and private memory are not attached.");
        }
        let language = code3d::SceneLanguage::ALL.get(self.scene_language).copied().unwrap_or(code3d::SceneLanguage::KeimScene);
        ui.horizontal(|ui| {
            let running = self.scene_busy;
            if ui.add_enabled(!running && !self.scene_prompt.trim().is_empty() && (self.scene_provider == SceneProvider::Pseudo || self.scene_remote_disclosure), egui_37::Button::new(if running { "Generating…" } else { "Generate and validate" })).clicked() {
                self.start_scene_generation(language);
            }
            if self.generated.is_some() && ui.add_enabled(self.scene_save_rx.is_none() && self.android_save_rx.is_none(), egui_37::Button::new("Export GLB")).clicked() {
                self.start_glb_export();
            }
        });
        if !self.scene_status.is_empty() {
            ui.label(&self.scene_status);
        }
        if let Some(model) = &self.generated {
            ui.label(format!("Ready: {} · {} bytes · {} objects · {} triangles", model.language, model.bytes.len(), model.objects, model.triangles));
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
        let _ = std::thread::Builder::new().name("keimkern-code3d-ui".into()).spawn(move || {
            let provider: Box<dyn code3d::SceneCodeProvider + Send> = match provider {
                SceneProvider::Pseudo => Box::new(code3d::PseudoSceneProvider { language }),
                SceneProvider::NoAuth | SceneProvider::Byok => {
                    let kind = if provider == SceneProvider::NoAuth { escalation::ProviderKind::NoAuth } else { escalation::ProviderKind::Byok };
                    let config = escalation::ProviderConfig {
                        name: if provider == SceneProvider::NoAuth { "ui-noauth-3d" } else { "ui-byok-3d" }.into(),
                        kind,
                        base_url: endpoint,
                        model,
                        api_key_env: (kind == escalation::ProviderKind::Byok).then_some(key_env),
                        enabled: true,
                    };
                    Box::new(code3d::HttpSceneProvider {
                        inner: escalation::HttpProvider { config, timeout_secs: 90, max_tokens: 4096 },
                        kind: if provider == SceneProvider::NoAuth { code3d::ProviderKind3d::Tier2NoAuth } else { code3d::ProviderKind3d::Tier2Byok },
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
            let result = code3d::generate_with_repair(&*provider, &request).and_then(|outcome| {
                let bytes = code3d::export_glb(&outcome.built, &outcome.provenance)?;
                let objects = outcome.built.nodes.len();
                let triangles = outcome.built.nodes.iter().map(|node| node.mesh.indices.len() / 3).sum();
                Ok(GeneratedModel { bytes: Arc::new(bytes), language: language.id().into(), provider: provider.provider_name().into(), objects, triangles })
            });
            let _ = tx.send(result);
        });
    }

    fn start_glb_export(&mut self) {
        let Some(model) = self.generated.as_ref() else { return; };
        #[cfg(target_os = "android")]
        {
            if model.bytes.len() > MAX_ANDROID_GLB_BYTES {
                self.scene_status = format!("This GLB is {} bytes; Android document export is capped at {} bytes. Reduce complexity and generate again.", model.bytes.len(), MAX_ANDROID_GLB_BYTES);
                return;
            }
            let payload = format!("{}{}", GLB_BASE64_PREFIX, code3d::base64_encode(&model.bytes));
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
                Err(error) => self.scene_status = format!("Could not open Android document provider: {error}"),
            }
        }
        #[cfg(not(target_os = "android"))]
        {
            let bytes = Arc::clone(&model.bytes);
            let (tx, rx) = mpsc::channel();
            self.scene_save_rx = Some(rx);
            self.scene_status = "Choose where to save the GLB…".into();
            let _ = std::thread::Builder::new().name("keimkern-glb-export".into()).spawn(move || {
                let result = rfd_17::FileDialog::new()
                    .set_title("Export KeimKern 3D asset")
                    .add_filter("glTF Binary", &["glb"])
                    .set_file_name("keimkern-asset.glb")
                    .save_file()
                    .map(|path| {
                        std::fs::write(&path, bytes.as_slice()).map(|()| path.display().to_string()).map_err(|error| error.to_string())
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
            ui.label(format!("Discovered at {} (source: {})", path.display(), found.source.unwrap_or("unknown")));
        } else {
            ui.label(format!("Not installed. Checked env, KeimKern engine store, and PATH. Store: {}", found.store_dir.display()));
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
            if ui.add_enabled(!busy, egui_37::Button::new("Download Spark asset")).clicked() {
                self.start_spark_download();
            }
            #[cfg(target_os = "android")]
            ui.add_enabled(false, egui_37::Button::new("Download unavailable on Android"));
            if ui.add_enabled(!busy && safe_folder_name(&self.spark_folder_name), egui_37::Button::new("Create starter project")).clicked() {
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
        self.spark_status = "Downloading the pinned Spark asset; no installer or binary is being run…".into();
        let _ = std::thread::Builder::new().name("keimkern-spark-download".into()).spawn(move || {
            let result = craft_engines::engine_download_value(&json!({"engine":"spark", "confirm":true}))
                .and_then(|value| serde_json::to_string_pretty(&value).map_err(|error| error.to_string()));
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
        let _ = std::thread::Builder::new().name("keimkern-spark-scaffold".into()).spawn(move || {
            #[cfg(target_os = "android")]
            let result = android_spark_scaffold(&project_name, &folder_name);
            #[cfg(not(target_os = "android"))]
            let result = {
            let Some(parent) = rfd_17::FileDialog::new().set_title("Choose parent folder for Spark project").pick_folder() else {
                let _ = tx.send(Ok("Project creation cancelled.".into()));
                return;
            };
            let target = parent.join(&folder_name);
            craft_engines::engine_scaffold_value(&json!({
                "engine":"spark", "confirm":true, "path":target,
                "name":project_name,
            }))
            .and_then(|value| serde_json::to_string_pretty(&value).map_err(|error| error.to_string()))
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
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or_default();
    let temporary = std::env::temp_dir().join(format!("keimkern-spark-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&temporary).map_err(|error| format!("Could not prepare the Spark starter: {error}"))?;
    let project = temporary.join(folder_name);
    let payload_result: std::result::Result<String, String> = (|| {
        craft_engines::engine_scaffold_value(&json!({
            "engine": "spark",
            "confirm": true,
            "path": project.to_string_lossy(),
            "name": project_name,
        }))?;
        let read = |relative: &str| std::fs::read_to_string(project.join(relative)).map_err(|error| error.to_string());
        let payload = json!({
            "folder_name": folder_name,
            "directories": ["scripts", "mods", "addons"],
            "files": [
                {"path": "project.json", "content": read("project.json")?},
                {"path": "scripts/main.lua", "content": read("scripts/main.lua")?},
                {"path": "scripts/main.basic", "content": read("scripts/main.basic")?},
                {"path": "README-keimkern-spark.md", "content": read("README-keimkern-spark.md")?},
            ],
        }).to_string();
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
    let selected = receiver.recv().map_err(|error| format!("Android folder selection failed: {error}"))??;
    match selected.first() {
        Some(path) => Ok(format!("Created Spark starter project at {}", path.display())),
        None => Ok("Project creation cancelled.".into()),
    }
}

fn safe_folder_name(value: &str) -> bool {
    let path = Path::new(value.trim());
    !value.trim().is_empty()
        && path.components().count() == 1
        && path.components().all(|component| matches!(component, std::path::Component::Normal(_)))
        && !value.chars().any(char::is_control)
}

impl CraftExtension for KeimKernCraftExtension {
    fn show(&mut self, ui: &mut Ui) {
        self.poll_jobs(ui);
        ui.heading("KeimKern");
        self.nav(ui);
        match self.page {
            Page::Overview => self.overview(ui),
            Page::PseudoAi => self.pseudo_ai(ui),
            Page::Api => self.api(ui),
            Page::Model3d => self.model3d(ui),
            Page::Spark => self.spark(ui),
        }
        if self.pseudo_rx.is_some() || self.api_start_rx.is_some() || self.scene_busy || self.spark_busy {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
    }

    fn open_spark_setup(&mut self) {
        self.page = Page::Spark;
    }
}

impl Drop for KeimKernCraftExtension {
    fn drop(&mut self) {
        if let Some(server) = self.api_server.take() {
            let _ = std::thread::Builder::new().name("keimkern-api-shutdown".into()).spawn(move || server.stop());
        }
    }
}
