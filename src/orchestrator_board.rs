use craft_anything_ai::orchestrator::worker::{OrchestratorRuntime, WorkerSnapshot, WorkerStatus};
use craft_anything_ai::orchestrator::{
    self, ContextInput, Mission, Plan, Policy, Role, Task, TaskStatus,
};
use craft_anything_ai::{AiHub, BackendEntry, BackendKind};
use craft_anything_engine::evidence::{ErrorCode, ToolError};
use craft_anything_engine::workspace::Workspace;
use craft_anything_engine::Engine;
use egui_37::{ComboBox, Ui};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Deserialize)]
struct PlanTaskInput {
    id: String,
    title: String,
    spec: String,
    role: Role,
    #[serde(default)]
    assigned_model: Option<String>,
    #[serde(default)]
    target_paths: Vec<String>,
    #[serde(default)]
    depends_on: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointRecord {
    id: String,
    task_id: String,
    path: String,
    created_unix_ms: u128,
    existed: bool,
}

pub struct OrchestratorBoard {
    project: String,
    mission_id: String,
    goal: String,
    max_parallel: u8,
    supervised: bool,
    plan_json: String,
    evidence_ids: String,
    evidence_summaries: String,
    failure_note: String,
    selected_task: String,
    packet: Option<String>,
    packet_task_id: Option<String>,
    mission: Option<Mission>,
    runtime: Option<Arc<OrchestratorRuntime>>,
    workers: Vec<WorkerSnapshot>,
    checkpoints: Vec<CheckpointRecord>,
    restore_confirmation: Option<String>,
    status: String,
}

impl Default for OrchestratorBoard {
    fn default() -> Self {
        Self {
            project: String::new(),
            mission_id: String::new(),
            goal: String::new(),
            max_parallel: 1,
            supervised: true,
            plan_json: "[\n  {\n    \"id\": \"task-1\",\n    \"title\": \"First bounded task\",\n    \"spec\": \"Describe one change and its acceptance checks\",\n    \"role\": \"builder\",\n    \"target_paths\": [\"src/example.rs\"],\n    \"depends_on\": []\n  }\n]".into(),
            evidence_ids: String::new(),
            evidence_summaries: String::new(),
            failure_note: String::new(),
            selected_task: String::new(),
            packet: None,
            packet_task_id: None,
            mission: None,
            runtime: None,
            workers: Vec::new(),
            checkpoints: Vec::new(),
            restore_confirmation: None,
            status: "Load a Craft project to begin.".into(),
        }
    }
}

impl OrchestratorBoard {
    pub fn worker_is_running(&self) -> bool {
        self.workers.iter().any(|worker| {
            matches!(
                worker.status,
                WorkerStatus::Running | WorkerStatus::WaitingConsent
            )
        })
    }

    pub fn show(&mut self, ui: &mut Ui, engine: Option<&Arc<Engine>>, hub: Option<&Arc<AiHub>>) {
        if let (Some(engine), Some(hub)) = (engine, hub) {
            self.runtime
                .get_or_insert_with(|| OrchestratorRuntime::install(engine, hub));
        }
        self.poll_workers();
        if self.worker_is_running() {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }
        ui.heading("Orchestrator taskboard");
        ui.label("Create a bounded task DAG, review its policy, and run fresh, task-scoped workers with live inspection.");
        ui.label("Workers run concurrently up to the mission limit, use file inspection and scoped writes only, and cannot run arbitrary build commands. Every write needs approval and creates a recoverable checkpoint first.");
        ui.separator();
        ui.label("Craft project directory");
        ui.add(
            egui_37::TextEdit::singleline(&mut self.project)
                .hint_text("Path to a folder with craft.json"),
        );
        let mut action = None;
        ui.horizontal(|ui| {
            if ui.button("Load mission").clicked() {
                action = Some(BoardAction::Load);
            }
            if ui.button("Create plan").clicked() {
                action = Some(BoardAction::Create);
            }
        });
        ui.label(format!("Status: {}", self.status));
        ui.separator();
        ui.collapsing("Plan authoring", |ui| {
            ui.label("Mission ID");
            ui.add(egui_37::TextEdit::singleline(&mut self.mission_id).hint_text("Generated if blank"));
            ui.label("Mission goal");
            ui.add(egui_37::TextEdit::multiline(&mut self.goal).desired_rows(2));
            ui.horizontal(|ui| {
                ui.label("Maximum parallel tasks");
                ui.add(egui_37::DragValue::new(&mut self.max_parallel).range(1..=16));
                ui.checkbox(&mut self.supervised, "Require approval before execution");
            });
            ui.label("Tasks (JSON array with id, title, spec, role, target_paths and depends_on)");
            ui.add(egui_37::TextEdit::multiline(&mut self.plan_json).desired_rows(9).code_editor());
            ui.label("Role values: architect, analyst, builder, verifier. Role models snapshot from the existing AI role settings; a configured local endpoint is preferred when no explicit role assignment exists.");
        });
        if let Some(mission) = &self.mission {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.strong(format!(
                    "{} · {:?} · {:?}",
                    mission.id, mission.phase, mission.status
                ));
                ui.label(format!("{} task(s)", mission.tasks.len()));
                ui.label(format!(
                    "model turns {}/{} · tokens {}/{}",
                    mission.model_turns_used,
                    mission.policy.max_total_turns,
                    mission.tokens_used,
                    mission.policy.max_total_tokens
                ));
                ui.label(format!("parallel limit {}", mission.policy.max_parallel));
            });
            ui.label(format!("Goal: {}", mission.goal));
            ui.label(format!(
                "Inherited policy: Clean Room={} · Deep={}",
                mission.policy.clean_room, mission.policy.deep_mode
            ));
            egui_37::ScrollArea::vertical()
                .max_height(240.0)
                .show(ui, |ui| {
                    for task in &mission.tasks {
                        ui.group(|ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.strong(format!("{} · {:?}", task.id, task.status));
                                ui.label(format!("{:?}", task.role));
                                ui.label(
                                    task.assigned_model
                                        .as_deref()
                                        .unwrap_or("model not assigned"),
                                );
                                ui.label(format!("attempts {}", task.attempts));
                                ui.label(format!(
                                    "{} turns · {} tokens{}",
                                    task.model_turns_used,
                                    task.tokens_used,
                                    if task.token_usage_unknown {
                                        " · usage unknown"
                                    } else {
                                        ""
                                    }
                                ));
                            });
                            ui.label(&task.title);
                            if !task.target_paths.is_empty() {
                                ui.monospace(task.target_paths.join(", "));
                            }
                            if !task.depends_on.is_empty() {
                                ui.label(format!("Depends on: {}", task.depends_on.join(", ")));
                            }
                            if let Some(failure) = &task.last_check_failure {
                                ui.label(format!("Latest check failure: {failure}"));
                            }
                        });
                    }
                });
            if !mission.plan_approved {
                if ui.button("Approve plan").clicked() {
                    action = Some(BoardAction::Approve);
                }
            }
            let running = mission
                .tasks
                .iter()
                .filter(|task| task.status == TaskStatus::Running)
                .map(|task| task.id.clone())
                .collect::<Vec<_>>();
            let ready = mission.ready_tasks().unwrap_or_default();
            if !ready.is_empty() {
                if self.selected_task.is_empty()
                    || !ready.iter().any(|id| id == &self.selected_task)
                {
                    self.selected_task = ready[0].clone();
                }
                ComboBox::from_id_salt("orchestrator-ready-task")
                    .selected_text(self.selected_task.clone())
                    .show_ui(ui, |ui| {
                        for id in &ready {
                            ui.selectable_value(&mut self.selected_task, id.clone(), id);
                        }
                    });
                ui.label("Saved Evidence IDs (one per line; the packet includes only verified compact citations; use core_evidence_browse for paged details)");
                ui.add(egui_37::TextEdit::multiline(&mut self.evidence_ids).desired_rows(2));
                ui.label("Additional evidence notes (one per line; treated as untrusted data)");
                ui.add(egui_37::TextEdit::multiline(&mut self.evidence_summaries).desired_rows(3));
                if ui.button("Start all dependency-ready workers").clicked() {
                    action = Some(BoardAction::StartWorker);
                }
            }
            if !running.is_empty() {
                if self.selected_task.is_empty()
                    || !running.iter().any(|id| id == &self.selected_task)
                {
                    self.selected_task = running[0].clone();
                }
                ComboBox::from_id_salt("orchestrator-running-task")
                    .selected_text(self.selected_task.clone())
                    .show_ui(ui, |ui| {
                        for id in &running {
                            ui.selectable_value(&mut self.selected_task, id.clone(), id);
                        }
                    });
                ui.label("Worker / verifier summary or check note (kept as untrusted data in later packets)");
                ui.add(
                    egui_37::TextEdit::singleline(&mut self.failure_note)
                        .hint_text("If failed, describe the repeated check failure"),
                );
                let can_record_pass = self.workers.iter().any(|worker| {
                    worker.task_id == self.selected_task && worker.status == WorkerStatus::Completed
                });
                let can_record_failure = self.workers.iter().any(|worker| {
                    worker.task_id == self.selected_task
                        && matches!(
                            worker.status,
                            WorkerStatus::Completed | WorkerStatus::Failed
                        )
                });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(can_record_pass, egui_37::Button::new("Record pass"))
                        .clicked()
                    {
                        action = Some(BoardAction::Pass);
                    }
                    if ui
                        .add_enabled(can_record_failure, egui_37::Button::new("Record failure"))
                        .clicked()
                    {
                        action = Some(BoardAction::Fail);
                    }
                });
            }
            if mission
                .tasks
                .iter()
                .all(|task| task.status == TaskStatus::Succeeded)
                && !mission.tasks.is_empty()
            {
                if ui.button("Synthesize completed mission").clicked() {
                    action = Some(BoardAction::Synthesize);
                }
            }
            self.show_worker(ui);
        }
        if let Some(action) = action {
            self.apply(action, engine, hub);
        }
    }

    fn project_root(&self) -> Result<PathBuf, String> {
        let path = Path::new(self.project.trim());
        if path.as_os_str().is_empty() {
            return Err("Choose a project directory first.".into());
        }
        Workspace::open(path)
            .map(|workspace| workspace.root)
            .map_err(|error| error.message)
    }

    fn apply(
        &mut self,
        action: BoardAction,
        engine: Option<&Arc<Engine>>,
        hub: Option<&Arc<AiHub>>,
    ) {
        let result = match action {
            BoardAction::Load => self.load(),
            BoardAction::Create => self.create(engine, hub),
            BoardAction::Approve => self.approve(),
            BoardAction::StartWorker => self.start_worker(engine),
            BoardAction::Pass => self.complete(true),
            BoardAction::Fail => self.complete(false),
            BoardAction::Synthesize => self.synthesize(),
        };
        match result {
            Ok(message) => self.status = message,
            Err(error) => self.status = error,
        }
    }

    fn start_worker(&mut self, engine: Option<&Arc<Engine>>) -> Result<String, String> {
        let root = self.project_root()?;
        let mission = self
            .mission
            .as_ref()
            .ok_or_else(|| "Load or create a mission first.".to_owned())?;
        let runtime = self
            .runtime
            .as_ref()
            .ok_or_else(|| "The shared worker runtime is unavailable.".to_owned())?;
        let mut evidence = Vec::new();
        let ids = self
            .evidence_ids
            .lines()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .collect::<Vec<_>>();
        if ids.len() > mission.policy.max_evidence_items as usize {
            return Err(format!(
                "Use at most {} Evidence IDs for this mission.",
                mission.policy.max_evidence_items
            ));
        }
        if !ids.is_empty() {
            let engine =
                engine.ok_or_else(|| "The active Evidence store is unavailable.".to_owned())?;
            let session = engine.session();
            for evidence_id in ids {
                let record = session
                    .resolve_evidence(evidence_id)
                    .map_err(|error| error.message)?;
                if !record.verify() {
                    return Err(format!(
                        "Evidence record {evidence_id} failed its content check."
                    ));
                }
                evidence.push(format!(
                    "CITATION {}: {}. Use core_evidence_browse for paged detail.",
                    record.id,
                    record.summary_view()
                ));
            }
        }
        evidence.extend(
            self.evidence_summaries
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(str::to_owned)
                .take(mission.policy.max_evidence_items as usize - evidence.len()),
        );
        self.workers = runtime
            .start_ready(&root, &mission.id, &evidence)
            .map_err(|e| e.to_string())?;
        Ok(format!(
            "Started dependency-ready workers up to the mission parallel limit ({}).",
            mission.policy.max_parallel
        ))
    }

    fn poll_workers(&mut self) {
        let (Ok(root), Some(mission), Some(runtime)) = (
            self.project_root(),
            self.mission.as_ref(),
            self.runtime.as_ref(),
        ) else {
            return;
        };
        match runtime.poll(&root, &mission.id) {
            Ok(snapshots) => self.workers = snapshots,
            Err(error) => self.status = format!("Worker runtime poll failed: {error}"),
        }
        if let Ok(root) = self.project_root() {
            self.checkpoints = load_checkpoints(&root, &mission.id);
        }
    }

    fn show_worker(&mut self, ui: &mut Ui) {
        ui.separator();
        ui.heading("Live workers");
        let mut choice: Option<(String, String, String, bool)> = None;
        let mut stop = Vec::new();
        let mut resume = Vec::new();
        for worker in &self.workers {
            ui.group(|ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!(
                        "{} · attempt {} · {:?}",
                        worker.task_id, worker.attempt, worker.status
                    ));
                    ui.label(&worker.backend);
                    if let Some(tool) = &worker.active_tool {
                        ui.monospace(tool);
                    }
                });
                ui.label(&worker.status_detail);
                if let Some(status) = worker.qa_status {
                    ui.label(format!("QA: {:?}", status));
                }
                if let Some(fingerprint) = &worker.qa_fingerprint {
                    ui.monospace(format!(
                        "QA inputs: sha256 {} · {} file(s) · {} bytes",
                        fingerprint.sha256, fingerprint.files, fingerprint.bytes
                    ));
                }
                if let Some(path) = &worker.qa_report_path {
                    ui.label(format!("QA report: {path}"));
                }
                if let Some(consent) = &worker.pending_consent {
                    ui.group(|ui| {
                        let is_qa = consent.tool == "orchestrator_qa_run";
                        ui.strong(format!(
                            "{}: {}",
                            if is_qa {
                                "Isolated QA approval"
                            } else {
                                "Explicit write approval"
                            },
                            consent.title
                        ));
                        ui.label(format!("{} · {}", consent.tool, consent.explanation));
                        if ui
                            .button(if is_qa {
                                "Approve one QA run"
                            } else {
                                "Approve this write"
                            })
                            .clicked()
                        {
                            choice = Some((
                                worker.task_id.clone(),
                                consent.call_id.clone(),
                                consent.tool.clone(),
                                true,
                            ));
                        }
                        if ui
                            .button(if is_qa {
                                "Deny QA run"
                            } else {
                                "Deny this write"
                            })
                            .clicked()
                        {
                            choice = Some((
                                worker.task_id.clone(),
                                consent.call_id.clone(),
                                consent.tool.clone(),
                                false,
                            ));
                        }
                    });
                }
                let mut output = worker.output.clone();
                ui.add(
                    egui_37::TextEdit::multiline(&mut output)
                        .desired_rows(7)
                        .interactive(false)
                        .code_editor(),
                );
                if worker.status == WorkerStatus::Running && ui.button("Stop worker").clicked() {
                    stop.push(worker.task_id.clone());
                }
                if worker.status == WorkerStatus::Interrupted
                    && ui.button("Resume worker").clicked()
                {
                    resume.push(worker.task_id.clone());
                }
            });
        }
        if let (Ok(root), Some(mission), Some(runtime)) = (
            self.project_root(),
            self.mission.as_ref(),
            self.runtime.as_ref(),
        ) {
            for task in stop {
                let _ = runtime.stop(&root, &mission.id, &task);
            }
            for task in resume {
                let _ = runtime.resume(&root, &mission.id, &task);
            }
            if let Some((task, call, tool, allow)) = choice {
                let result = if tool == "orchestrator_qa_run" {
                    runtime.answer_qa_consent(&root, &mission.id, &task, &call, allow)
                } else {
                    runtime.answer_consent(&root, &mission.id, &task, &call, allow)
                };
                if let Err(error) = result {
                    self.status = error.to_string();
                }
            }
        }
        if self.workers.is_empty() {
            ui.label("No worker snapshots. Checkpoints remain available for review and confirmed restore.");
        }
        let checkpoints = self.checkpoints.clone();
        let mut prepare_restore = None;
        let mut restore_now = None;
        if !checkpoints.is_empty() {
            ui.collapsing("Pre-write checkpoints", |ui| {
                for checkpoint in checkpoints.iter().take(20) {
                    ui.horizontal_wrapped(|ui| {
                        ui.monospace(format!(
                            "{} · {} · {}",
                            checkpoint.id, checkpoint.task_id, checkpoint.path
                        ));
                        if self.restore_confirmation.as_deref() == Some(checkpoint.id.as_str()) {
                            ui.label("Restore this exact prior file state?");
                            if ui.button("Confirm restore").clicked() {
                                restore_now = Some(checkpoint.clone());
                            }
                            if ui.button("Cancel").clicked() {
                                self.restore_confirmation = None;
                            }
                        } else if ui.button("Prepare restore…").clicked() {
                            prepare_restore = Some(checkpoint.id.clone());
                        }
                    });
                }
            });
        }
        if let Some(id) = prepare_restore {
            self.restore_confirmation = Some(id);
        }
        if let Some(checkpoint) = restore_now {
            let result = self.project_root().and_then(|root| {
                let mission = self
                    .mission
                    .as_ref()
                    .ok_or_else(|| "Load a mission first.".to_owned())?;
                let task = mission
                    .tasks
                    .iter()
                    .find(|task| task.id == checkpoint.task_id)
                    .ok_or_else(|| "Checkpoint task is not in the loaded mission.".to_owned())?;
                if !target_path_allowed(&checkpoint.path, &task.target_paths) {
                    return Err("Checkpoint path is outside its task's declared targets.".into());
                }
                restore_checkpoint(&root, &mission.id, &checkpoint).map_err(|e| e.message)
            });
            self.status = result
                .map(|()| {
                    format!(
                        "Restored {} from checkpoint {}.",
                        checkpoint.path, checkpoint.id
                    )
                })
                .unwrap_or_else(|e| e);
            self.restore_confirmation = None;
            if let (Ok(root), Some(mission)) = (self.project_root(), self.mission.as_ref()) {
                self.checkpoints = load_checkpoints(&root, &mission.id);
            }
        }
    }

    fn load(&mut self) -> Result<String, String> {
        if self.worker_is_running() {
            return Err("Record the current task result before loading another mission.".into());
        }
        let root = self.project_root()?;
        let mission = orchestrator::load_mission(&root).map_err(|error| error.to_string())?;
        self.checkpoints = load_checkpoints(&root, &mission.id);
        self.mission_id = mission.id.clone();
        self.goal = mission.goal.clone();
        self.selected_task.clear();
        self.mission = Some(mission);
        self.packet = None;
        self.packet_task_id = None;
        self.workers.clear();
        self.restore_confirmation = None;
        Ok("Mission loaded from the project-local orchestrator state.".into())
    }

    fn create(
        &mut self,
        engine: Option<&Arc<Engine>>,
        hub: Option<&Arc<AiHub>>,
    ) -> Result<String, String> {
        if self.worker_is_running() {
            return Err("Record the current task result before creating another mission.".into());
        }
        let root = self.project_root()?;
        if root.join("orchestrator").join("mission.json").exists() {
            return Err(
                "A mission already exists here; load it or use a separate Craft project.".into(),
            );
        }
        let inputs: Vec<PlanTaskInput> = serde_json::from_str(&self.plan_json)
            .map_err(|error| format!("Tasks JSON: {error}"))?;
        let mut policy = inherited_policy(engine);
        policy.max_parallel = self.max_parallel.clamp(1, 16);
        policy.supervised = self.supervised;
        let id = if self.mission_id.trim().is_empty() {
            format!("mission-{}", timestamp_millis())
        } else {
            self.mission_id.trim().to_owned()
        };
        let mut mission = Mission::new(id, self.goal.trim().to_owned(), policy)
            .map_err(|error| error.to_string())?;
        let tasks = inputs
            .into_iter()
            .map(|input| Task {
                assigned_model: input
                    .assigned_model
                    .or_else(|| configured_model(hub, input.role)),
                id: input.id,
                title: input.title,
                spec: input.spec,
                role: input.role,
                target_paths: input.target_paths,
                depends_on: input.depends_on,
                status: TaskStatus::Pending,
                attempts: 0,
                last_check_failure: None,
                identical_check_failures: 0,
                model_turns_used: 0,
                tokens_used: 0,
                token_usage_unknown: false,
                reserved_model_turns: 0,
                reserved_tokens: 0,
            })
            .collect();
        mission
            .install_plan(Plan { tasks })
            .map_err(|error| error.to_string())?;
        orchestrator::create_mission(&root, &mission).map_err(|error| error.to_string())?;
        self.mission_id = mission.id.clone();
        self.mission = Some(mission);
        self.packet = None;
        self.packet_task_id = None;
        self.workers.clear();
        self.checkpoints.clear();
        Ok("Plan created and saved. Review and approve it before claiming tasks.".into())
    }

    fn approve(&mut self) -> Result<String, String> {
        let root = self.project_root()?;
        let (mission, ()) = orchestrator::update_mission(&root, |mission| {
            mission.approve_plan().map_err(Into::into)
        })
        .map_err(|error| error.to_string())?;
        self.mission = Some(mission);
        Ok("Plan approved.".into())
    }

    fn complete(&mut self, success: bool) -> Result<String, String> {
        let root = self.project_root()?;
        let mission = self
            .mission
            .as_ref()
            .ok_or_else(|| "Load or create a mission first.".to_owned())?;
        let id = self.selected_task.clone();
        let worker = self
            .workers
            .iter()
            .find(|w| w.task_id == id)
            .ok_or_else(|| "Select a task with a completed worker first.".to_owned())?;
        let recordable = if success {
            worker.status == WorkerStatus::Completed
        } else {
            matches!(
                worker.status,
                WorkerStatus::Completed | WorkerStatus::Failed
            )
        };
        if !recordable {
            return Err(
                "Pass needs completed output; failure can be recorded only after a worker finishes or fails.".into(),
            );
        }
        let runtime = self
            .runtime
            .as_ref()
            .ok_or_else(|| "The shared worker runtime is unavailable.".to_owned())?;
        runtime
            .record_result(
                &root,
                &mission.id,
                &id,
                success,
                (!success).then_some(self.failure_note.as_str()),
                &self.failure_note,
            )
            .map_err(|e| e.to_string())?;
        self.mission = Some(orchestrator::load_mission(&root).map_err(|e| e.to_string())?);
        self.packet = None;
        self.packet_task_id = None;
        self.failure_note.clear();
        Ok(if success {
            format!("Recorded {id} as passed.")
        } else {
            format!("Recorded {id} as failed; retry or Architect replan state updated.")
        })
    }

    fn synthesize(&mut self) -> Result<String, String> {
        let root = self.project_root()?;
        let (mission, ()) = orchestrator::update_mission(&root, |mission| {
            mission.begin_synthesis().map_err(Into::into)
        })
        .map_err(|error| error.to_string())?;
        self.mission = Some(mission);
        Ok("Mission synthesized; all tasks are recorded as passed.".into())
    }
}

#[derive(Clone, Copy)]
enum BoardAction {
    Load,
    Create,
    Approve,
    StartWorker,
    Pass,
    Fail,
    Synthesize,
}

fn inherited_policy(engine: Option<&Arc<Engine>>) -> Policy {
    let mut policy = Policy::default();
    if let Some(engine) = engine {
        let session = engine.session();
        policy.clean_room = session.clean_room();
        policy.deep_mode = !policy.clean_room && session.settings.deep_mode;
    }
    policy
}

fn configured_model(hub: Option<&Arc<AiHub>>, role: Role) -> Option<String> {
    let hub = hub?;
    let config = hub.config();
    let (key, ai_role) = match role {
        Role::Architect => ("lead", craft_anything_ai::Role::Lead),
        Role::Analyst => ("worker", craft_anything_ai::Role::Worker),
        Role::Builder => ("builder", craft_anything_ai::Role::Builder),
        Role::Verifier => ("reviewer", craft_anything_ai::Role::Reviewer),
    };
    let explicit = config
        .roles
        .get(key)
        .and_then(|name| config.get(name))
        .filter(|entry| entry.config.enabled);
    let local = config
        .enabled()
        .find(|entry| entry.config.kind == BackendKind::OpenaiCompatible);
    explicit
        .or(local)
        .or_else(|| config.backend_for(ai_role))
        .map(|entry| format!("{} / {}", entry.config.name, entry.config.model))
}

fn role_instructions(role: Role) -> &'static str {
    match role {
        Role::Architect => {
            "Planner: split only the assigned bounded task into safe, testable work; request replan rather than broaden scope."
        }
        Role::Analyst => {
            "Analyst: inspect only allowed inputs and return concise, source-cited findings; do not implement code."
        }
        Role::Builder => {
            "Builder: make only the assigned change within target paths and return changed files plus checks."
        }
        Role::Verifier => {
            "Verifier: independently check the assigned result against its acceptance criteria and report evidence."
        }
    }
}

fn timestamp_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default()
}

static CHECKPOINT_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn target_path_allowed(path: &str, targets: &[String]) -> bool {
    if orchestrator::validate_target_path(path).is_err() {
        return false;
    }
    targets.iter().any(|target| {
        let directory = target.ends_with('/');
        let target = target.trim_end_matches('/');
        path == target || directory && path.starts_with(&format!("{target}/"))
    })
}

fn resolve_worker_path(root: &Path, rel: &str, for_write: bool) -> Result<PathBuf, ToolError> {
    orchestrator::validate_target_path(rel)
        .map_err(|error| ToolError::invalid(error.to_string()))?;
    let workspace = Workspace::open(root)?;
    let root = root
        .canonicalize()
        .map_err(|error| ToolError::io(root.display(), error))?;
    let root_path = root.join(rel);
    let app_path = workspace.app_dir().join(rel);
    let starts_with_app = rel.split('/').next() == Some("app");
    let path = if workspace.manifest.app_in_root || root_path.exists() || starts_with_app {
        root_path
    } else {
        let app_parent = app_path.parent().is_some_and(Path::is_dir);
        let root_parent = root_path.parent().is_some_and(Path::is_dir);
        if app_path.exists() || for_write && app_parent && !root_parent {
            app_path
        } else {
            root_path
        }
    };
    let mut ancestor = path.as_path();
    while !ancestor.exists() {
        ancestor = ancestor
            .parent()
            .ok_or_else(|| ToolError::invalid("The target path has no existing project parent."))?;
    }
    let canonical_ancestor = ancestor
        .canonicalize()
        .map_err(|error| ToolError::io(ancestor.display(), error))?;
    if !canonical_ancestor.starts_with(&root) {
        return Err(ToolError::new(
            ErrorCode::NoPermission,
            "The target resolves outside the project.",
        ));
    }
    let resolved = if path.exists() {
        path.canonicalize()
            .map_err(|error| ToolError::io(path.display(), error))?
    } else {
        canonical_ancestor.join(path.strip_prefix(ancestor).unwrap_or(Path::new("")))
    };
    if !resolved.starts_with(&root) {
        return Err(ToolError::new(
            ErrorCode::NoPermission,
            "The target resolves outside the project.",
        ));
    }
    Ok(resolved)
}

fn safe_component(value: &str) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in value.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let clean: String = value
        .chars()
        .take(48)
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    format!(
        "{}-{hash:016x}",
        if clean.is_empty() { "item" } else { &clean }
    )
}

fn valid_checkpoint_id(value: &str) -> bool {
    let Some((timestamp, sequence)) = value.split_once('-') else {
        return false;
    };
    !timestamp.is_empty()
        && !sequence.is_empty()
        && timestamp.bytes().all(|byte| byte.is_ascii_hexdigit())
        && sequence.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn checkpoints_dir(root: &Path, mission_id: &str) -> PathBuf {
    root.join(".craft")
        .join("orchestrator")
        .join("checkpoints")
        .join(safe_component(mission_id))
}

fn create_checkpoint(
    root: &Path,
    mission_id: &str,
    task_id: &str,
    path: &Path,
) -> Result<String, ToolError> {
    const MAX_CHECKPOINTED_BYTES: u64 = 16 * 1024 * 1024;
    let root = root
        .canonicalize()
        .map_err(|error| ToolError::io(root.display(), error))?;
    let path = path
        .canonicalize()
        .or_else(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                Ok(path.to_path_buf())
            } else {
                Err(error)
            }
        })
        .map_err(|error| ToolError::io(path.display(), error))?;
    let rel = path.strip_prefix(&root).map_err(|_| {
        ToolError::new(
            ErrorCode::NoPermission,
            "The checkpoint target is outside the project.",
        )
    })?;
    let rel = rel.to_string_lossy().replace('\\', "/");
    orchestrator::validate_target_path(&rel)
        .map_err(|error| ToolError::invalid(error.to_string()))?;
    let base = checkpoints_dir(&root, mission_id).join(safe_component(task_id));
    let existing = std::fs::read_dir(&base)
        .map(|entries| entries.count())
        .unwrap_or(0);
    if existing >= 256 {
        return Err(ToolError::new(
            ErrorCode::OverLimit,
            "This task has reached its 256-write checkpoint limit.",
        ));
    }
    let created_unix_ms = timestamp_millis();
    let sequence = CHECKPOINT_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let id = format!("{created_unix_ms:x}-{sequence:x}");
    let dir = base.join(&id);
    std::fs::create_dir_all(&dir).map_err(|error| ToolError::io(dir.display(), error))?;
    let existed = path.is_file();
    if existed {
        let size = std::fs::metadata(&path)
            .map_err(|error| ToolError::io(path.display(), error))?
            .len();
        if size > MAX_CHECKPOINTED_BYTES {
            let _ = std::fs::remove_dir_all(&dir);
            return Err(ToolError::new(
                ErrorCode::OverLimit,
                "The pre-write file is larger than the 16 MiB checkpoint limit.",
            ));
        }
        let backup = dir.join("original.bin");
        let mut output = std::fs::File::create(&backup)
            .map_err(|error| ToolError::io(backup.display(), error))?;
        let bytes = std::fs::read(&path).map_err(|error| ToolError::io(path.display(), error))?;
        std::io::Write::write_all(&mut output, &bytes)
            .map_err(|error| ToolError::io(backup.display(), error))?;
        output
            .sync_all()
            .map_err(|error| ToolError::io(backup.display(), error))?;
    }
    let record = CheckpointRecord {
        id: id.clone(),
        task_id: task_id.into(),
        path: rel,
        created_unix_ms,
        existed,
    };
    let metadata = dir.join("checkpoint.json");
    let bytes = serde_json::to_vec_pretty(&record)
        .map_err(|error| ToolError::internal(error.to_string()))?;
    let mut output = std::fs::File::create(&metadata)
        .map_err(|error| ToolError::io(metadata.display(), error))?;
    std::io::Write::write_all(&mut output, &bytes)
        .map_err(|error| ToolError::io(metadata.display(), error))?;
    output
        .sync_all()
        .map_err(|error| ToolError::io(metadata.display(), error))?;
    Ok(id)
}

fn load_checkpoints(root: &Path, mission_id: &str) -> Vec<CheckpointRecord> {
    let mut records = Vec::new();
    let Ok(tasks) = std::fs::read_dir(checkpoints_dir(root, mission_id)) else {
        return records;
    };
    for task in tasks.flatten() {
        let Ok(checkpoints) = std::fs::read_dir(task.path()) else {
            continue;
        };
        for entry in checkpoints.flatten() {
            let metadata = entry.path().join("checkpoint.json");
            let Ok(bytes) = std::fs::read(metadata) else {
                continue;
            };
            let Ok(record) = serde_json::from_slice::<CheckpointRecord>(&bytes) else {
                continue;
            };
            if valid_checkpoint_id(&record.id)
                && orchestrator::validate_target_path(&record.path).is_ok()
            {
                records.push(record);
            }
        }
    }
    records.sort_by_key(|record| std::cmp::Reverse(record.created_unix_ms));
    records.truncate(256);
    records
}

fn restore_checkpoint(
    root: &Path,
    mission_id: &str,
    record: &CheckpointRecord,
) -> Result<(), ToolError> {
    if !valid_checkpoint_id(&record.id) {
        return Err(ToolError::invalid("The checkpoint ID is invalid."));
    }
    let path = resolve_worker_path(root, &record.path, true)?;
    let dir = checkpoints_dir(root, mission_id)
        .join(safe_component(&record.task_id))
        .join(&record.id);
    if record.existed {
        let backup = dir.join("original.bin");
        let bytes =
            std::fs::read(&backup).map_err(|error| ToolError::io(backup.display(), error))?;
        let parent = path
            .parent()
            .ok_or_else(|| ToolError::invalid("The restore target has no parent directory."))?;
        std::fs::create_dir_all(parent).map_err(|error| ToolError::io(parent.display(), error))?;
        let temp = path.with_extension("orchestrator-restore.tmp");
        let mut output =
            std::fs::File::create(&temp).map_err(|error| ToolError::io(temp.display(), error))?;
        std::io::Write::write_all(&mut output, &bytes)
            .map_err(|error| ToolError::io(temp.display(), error))?;
        output
            .sync_all()
            .map_err(|error| ToolError::io(temp.display(), error))?;
        std::fs::rename(&temp, &path).map_err(|error| ToolError::io(path.display(), error))?;
    } else if path.exists() {
        std::fs::remove_file(&path).map_err(|error| ToolError::io(path.display(), error))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_project() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "keimkern-orchestrator-checkpoint-{}-{}-{}",
            std::process::id(),
            timestamp_millis(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("craft.json"), r#"{
            "name":"Test","request":"Test project","target":{"kind":"website","url":"https://example.com"},
            "stack":"","status":"ready","note":"","created_ms":1700000000000,"updated_ms":1700000000000,
            "checks":[],"agent_session":"test","allowed_actions":[],"last_reply":""
        }"#).unwrap();
        root
    }

    #[test]
    fn target_path_allowlist_rejects_parent_traversal_and_unlisted_paths() {
        let targets = vec!["src/main.rs".to_owned(), "tests/".to_owned()];
        assert!(target_path_allowed("src/main.rs", &targets));
        assert!(target_path_allowed("tests/orchestrator.rs", &targets));
        assert!(!target_path_allowed("src/../secret.rs", &targets));
        assert!(!target_path_allowed("README.md", &targets));
    }

    #[cfg(unix)]
    #[test]
    fn worker_path_resolver_rejects_symlink_escape() {
        let root = test_project();
        let outside = root.with_extension("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("src")).unwrap();
        assert!(resolve_worker_path(&root, "src/secret.txt", true).is_err());
        let _ = std::fs::remove_dir_all(root);
        let _ = std::fs::remove_dir_all(outside);
    }

    #[test]
    fn checkpoint_restore_recovers_the_pre_write_file() {
        let root = test_project();
        let source = root.join("src/main.rs");
        std::fs::create_dir_all(source.parent().unwrap()).unwrap();
        std::fs::write(&source, "before\n").unwrap();
        let id = create_checkpoint(&root, "mission-test", "task-test", &source).unwrap();
        assert!(valid_checkpoint_id(&id));
        let checkpoints = load_checkpoints(&root, "mission-test");
        assert_eq!(checkpoints.len(), 1);
        assert_eq!(checkpoints[0].path, "src/main.rs");
        std::fs::write(&source, "after\n").unwrap();
        restore_checkpoint(&root, "mission-test", &checkpoints[0]).unwrap();
        assert_eq!(std::fs::read_to_string(&source).unwrap(), "before\n");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn checkpoint_id_cannot_escape_its_storage_directory() {
        let root = test_project();
        let record = CheckpointRecord {
            id: "../../outside".into(),
            task_id: "task-test".into(),
            path: "src/main.rs".into(),
            created_unix_ms: 1,
            existed: false,
        };
        assert!(restore_checkpoint(&root, "mission-test", &record).is_err());
        let _ = std::fs::remove_dir_all(root);
    }
}
