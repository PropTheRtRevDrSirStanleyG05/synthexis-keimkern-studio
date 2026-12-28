use craft_anything_ai::agent::{EngineHost, ExecutionBudget, LoopConfig, ToolHost};
use craft_anything_ai::orchestrator::{
    self, ContextInput, Mission, Plan, Policy, Role, Task, TaskStatus,
};
use craft_anything_ai::{AgentEvent, AiHub, BackendEntry, BackendKind, Conversation};
use craft_anything_engine::evidence::{ErrorCode, ToolError};
use craft_anything_engine::inbox::InboxDir;
use craft_anything_engine::workspace::Workspace;
use craft_anything_engine::{CancelToken, Engine, ToolOutput, Toolset};
use egui_37::{ComboBox, Ui};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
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

struct WorkerConsent {
    call_id: String,
    tool: String,
    title: String,
    explanation: String,
}

struct WorkerRun {
    task_id: String,
    conversation: craft_anything_ai::agent::ApiConversation,
    status: String,
    output: String,
    backend: String,
    active_tool: Option<String>,
    pending_consent: Option<WorkerConsent>,
    done: bool,
}

struct CheckpointingWorkerHost {
    base: EngineHost,
    root: PathBuf,
    mission_id: String,
    task_id: String,
    target_paths: Vec<String>,
    allow_writes: bool,
}

impl ToolHost for CheckpointingWorkerHost {
    fn tools(&self, enabled: &BTreeSet<Toolset>) -> Vec<craft_anything_ai::model::ToolDef> {
        const READ_ONLY: &[&str] = &["build_files_list", "build_file_read", "build_files_search"];
        const WRITES: &[&str] = &["build_file_write", "build_file_edit"];
        self.base
            .tools(enabled)
            .into_iter()
            .filter(|tool| {
                READ_ONLY.contains(&tool.name.as_str())
                    || self.allow_writes && WRITES.contains(&tool.name.as_str())
            })
            .collect()
    }

    fn toolset_of(&self, id: &str) -> Option<Toolset> {
        self.base.toolset_of(id)
    }

    fn toolsets(&self) -> Vec<Toolset> {
        vec![Toolset::Build]
    }

    fn call(
        &self,
        id: &str,
        input: Value,
        consent: bool,
        cancel: CancelToken,
    ) -> Result<ToolOutput, ToolError> {
        const READ_ONLY: &[&str] = &["build_files_list", "build_file_read", "build_files_search"];
        let is_write = matches!(id, "build_file_write" | "build_file_edit");
        if !READ_ONLY.contains(&id) && !(self.allow_writes && is_write) {
            return Err(ToolError::new(
                ErrorCode::NoPermission,
                "This task worker is not allowed to use that tool.",
            ));
        }
        if !is_write {
            return self.base.call(id, input, false, cancel);
        }
        let rel = input
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::invalid("A project-relative path is required."))?;
        if !target_path_allowed(rel, &self.target_paths) {
            return Err(ToolError::new(
                ErrorCode::NoPermission,
                format!("{rel} is outside this task's declared target paths."),
            ));
        }
        if !consent {
            return Err(ToolError::new(ErrorCode::ConsentRequired, format!("Approve the write to {rel}. A durable checkpoint of the current file will be saved before the change.")));
        }
        let path = resolve_worker_path(&self.root, rel, id == "build_file_write")?;
        let checkpoint_id = create_checkpoint(&self.root, &self.mission_id, &self.task_id, &path)?;
        match self.base.call(id, input, true, cancel)? {
            ToolOutput::Value(mut value) => {
                if let Some(object) = value.as_object_mut() {
                    object.insert("pre_write_checkpoint".into(), json!(checkpoint_id));
                }
                Ok(ToolOutput::Value(value))
            }
            output => Ok(output),
        }
    }

    fn journal(&self, kind: &str, entry: Value) {
        self.base.journal(kind, entry);
    }

    fn project_root(&self) -> Option<PathBuf> {
        Some(self.root.clone())
    }

    fn investigation(&self) -> String {
        "Isolated Orchestrator task worker: shared investigation history is not included.".into()
    }

    fn clean_room(&self) -> bool {
        self.base.clean_room()
    }

    fn title(&self, id: &str) -> String {
        self.base.title(id)
    }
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
    worker: Option<WorkerRun>,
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
            worker: None,
            checkpoints: Vec::new(),
            restore_confirmation: None,
            status: "Load a Craft project to begin.".into(),
        }
    }
}

impl OrchestratorBoard {
    pub fn worker_is_running(&self) -> bool {
        self.worker.as_ref().is_some_and(|worker| !worker.done)
    }

    pub fn show(&mut self, ui: &mut Ui, engine: Option<&Arc<Engine>>, hub: Option<&Arc<AiHub>>) {
        self.poll_worker();
        if self.worker.as_ref().is_some_and(|worker| !worker.done) {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }
        ui.heading("Orchestrator taskboard");
        ui.label("Create a bounded task DAG, review its policy, and run fresh, task-scoped workers with live inspection.");
        ui.label("Workers are sequential, limited to file inspection and scoped writes, and cannot run arbitrary build commands. Every write needs approval and creates a recoverable checkpoint first.");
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
            if running.is_empty() && !ready.is_empty() {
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
                if ui.button("Claim task and build fresh packet").clicked() {
                    action = Some(BoardAction::Claim);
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
                let can_rebuild = self.worker.is_none();
                if ui
                    .add_enabled(
                        can_rebuild,
                        egui_37::Button::new("Rebuild fresh packet for recovered task"),
                    )
                    .clicked()
                {
                    action = Some(BoardAction::Claim);
                }
                ui.label("Worker / verifier summary or check note (kept as untrusted data in later packets)");
                ui.add(
                    egui_37::TextEdit::singleline(&mut self.failure_note)
                        .hint_text("If failed, describe the repeated check failure"),
                );
                let can_record_result = !self.worker_is_running();
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(can_record_result, egui_37::Button::new("Record pass"))
                        .clicked()
                    {
                        action = Some(BoardAction::Pass);
                    }
                    if ui
                        .add_enabled(can_record_result, egui_37::Button::new("Record failure"))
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
            if let Some(packet) = &self.packet {
                ui.label("Fresh task context packet");
                ui.add(
                    egui_37::TextEdit::multiline(&mut packet.clone())
                        .desired_rows(12)
                        .interactive(false)
                        .code_editor(),
                );
                let can_start = self.packet_task_id.as_deref() == Some(self.selected_task.as_str())
                    && self.worker.is_none();
                if ui
                    .add_enabled(can_start, egui_37::Button::new("Start isolated worker"))
                    .clicked()
                {
                    action = Some(BoardAction::StartWorker);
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
            BoardAction::Claim => self.claim(engine),
            BoardAction::StartWorker => self.start_worker(engine, hub),
            BoardAction::Pass => self.complete(true),
            BoardAction::Fail => self.complete(false),
            BoardAction::Synthesize => self.synthesize(),
        };
        match result {
            Ok(message) => self.status = message,
            Err(error) => self.status = error,
        }
    }

    fn start_worker(
        &mut self,
        _engine: Option<&Arc<Engine>>,
        hub: Option<&Arc<AiHub>>,
    ) -> Result<String, String> {
        if self.worker.is_some() {
            return Err("Record the current task result before starting another worker.".into());
        }
        let packet = self
            .packet
            .clone()
            .ok_or_else(|| "Claim a task and build its fresh packet first.".to_owned())?;
        if self.packet_task_id.as_deref() != Some(self.selected_task.as_str()) {
            return Err(
                "The selected task does not match the prepared packet. Claim it again.".into(),
            );
        }
        let mission = self
            .mission
            .clone()
            .ok_or_else(|| "Load or create a mission first.".to_owned())?;
        let task = mission
            .tasks
            .iter()
            .find(|task| task.id == self.selected_task)
            .cloned()
            .ok_or_else(|| "Selected task was not found.".to_owned())?;
        let (max_model_turns, max_tokens) = mission
            .remaining_budget(&task.id)
            .map_err(|error| error.to_string())?;
        let hub = hub.ok_or_else(|| "The AI backend hub is unavailable.".to_owned())?;
        let task_hub = hub.for_orchestrator_task(mission.policy.deep_mode);
        let config = task_hub.config();
        let entry = selected_worker_backend(&config, &task).ok_or_else(|| {
            "No enabled native API backend is assigned to this task role.".to_owned()
        })?;
        if entry.config.kind == BackendKind::AgentCli {
            return Err("Select a native API backend for this Orchestrator worker; CLI workers are out of scope.".into());
        }
        let project_root = self.project_root()?;
        let workspace = Workspace::open(&project_root).map_err(|error| error.message)?;
        let worker_engine = task_hub.engine.clone();
        worker_engine
            .session()
            .ext
            .insert(Arc::new(InboxDir(workspace.inbox_dir())));
        let host = Arc::new(CheckpointingWorkerHost {
            base: EngineHost(worker_engine),
            root: workspace.root.clone(),
            mission_id: mission.id.clone(),
            task_id: task.id.clone(),
            target_paths: task.target_paths.clone(),
            allow_writes: task.role == Role::Builder,
        });
        let budget = ExecutionBudget {
            max_model_turns,
            max_tokens,
            max_identical_tool_calls: 3,
        };
        let config = LoopConfig {
            deep: mission.policy.deep_mode,
            execution_budget: Some(budget),
            fresh: true,
            ..LoopConfig::default()
        };
        let mut conversation = task_hub
            .start_orchestrator_worker(entry, host, config)
            .map_err(|error| error.message)?;
        conversation.send(&packet);
        let backend = format!("{} / {}", entry.config.name, entry.config.model);
        self.worker = Some(WorkerRun {
            task_id: task.id.clone(),
            conversation,
            status: "Starting fresh task conversation…".into(),
            output: String::new(),
            backend,
            active_tool: None,
            pending_consent: None,
            done: false,
        });
        Ok(format!(
            "Started isolated worker for {} using {}.",
            task.id,
            task.assigned_model
                .as_deref()
                .unwrap_or("the selected role backend")
        ))
    }

    fn poll_worker(&mut self) {
        let events = self
            .worker
            .as_mut()
            .map(|worker| worker.conversation.poll())
            .unwrap_or_default();
        for event in events {
            let mut persist = false;
            match event {
                AgentEvent::TextDelta { text } => {
                    if let Some(worker) = &mut self.worker {
                        append_bounded(&mut worker.output, &text, 16 * 1024);
                        worker.status = "Generating task result".into();
                    }
                }
                AgentEvent::Status { text } => {
                    if let Some(worker) = &mut self.worker {
                        worker.status = text;
                    }
                }
                AgentEvent::ModelRequestStarted { backend } => {
                    if let Some(worker) = &mut self.worker {
                        worker.backend = backend;
                        worker.status = "Waiting for model response".into();
                    }
                    if let (Some(mission), Some(worker)) = (&mut self.mission, &self.worker) {
                        if mission.record_model_request(&worker.task_id).is_ok() {
                            persist = true;
                        }
                    }
                }
                AgentEvent::ModelUsage {
                    input_tokens,
                    output_tokens,
                    tokens_unknown,
                } => {
                    if let Some(worker) = &mut self.worker {
                        worker.status = if tokens_unknown {
                            "Stopped: token usage was not reported".into()
                        } else {
                            format!("Used {input_tokens} input and {output_tokens} output tokens")
                        };
                    }
                    if let (Some(mission), Some(worker)) = (&mut self.mission, &self.worker) {
                        if mission
                            .record_token_usage(
                                &worker.task_id,
                                input_tokens,
                                output_tokens,
                                tokens_unknown,
                            )
                            .is_ok()
                        {
                            persist = true;
                        }
                    }
                }
                AgentEvent::ToolStarted { tool, input, .. } => {
                    if let Some(worker) = &mut self.worker {
                        worker.active_tool = Some(format!("{tool}: {}", input));
                        worker.status = "Running an allowed task tool".into();
                    }
                }
                AgentEvent::ToolFinished {
                    tool, ok, summary, ..
                } => {
                    if let Some(worker) = &mut self.worker {
                        worker.active_tool = None;
                        worker.status = if ok {
                            format!("{tool}: {summary}")
                        } else {
                            format!("Tool failed: {summary}")
                        };
                    }
                    if let (Ok(root), Some(mission)) = (self.project_root(), self.mission.as_ref())
                    {
                        self.checkpoints = load_checkpoints(&root, &mission.id);
                    }
                }
                AgentEvent::ConsentNeeded {
                    call_id,
                    tool,
                    title,
                    explanation,
                } => {
                    if let Some(worker) = &mut self.worker {
                        worker.status = "Waiting for your approval before a file write".into();
                        worker.pending_consent = Some(WorkerConsent {
                            call_id,
                            tool,
                            title,
                            explanation,
                        });
                    }
                }
                AgentEvent::Error { message, .. } => {
                    if let Some(worker) = &mut self.worker {
                        worker.status = message;
                    }
                }
                AgentEvent::TurnDone { .. } => {
                    if let Some(worker) = &mut self.worker {
                        worker.done = true;
                        worker.active_tool = None;
                    }
                }
                _ => {}
            }
            if persist {
                if let (Ok(root), Some(mission)) = (self.project_root(), self.mission.as_ref()) {
                    if let Err(error) = orchestrator::save_mission(&root, mission) {
                        self.status = format!("Could not persist worker budget: {error}");
                    }
                }
            }
        }
    }

    fn show_worker(&mut self, ui: &mut Ui) {
        ui.separator();
        ui.heading("Live worker inspection");
        let mut consent_choice: Option<(String, bool)> = None;
        if let Some(worker) = self.worker.as_mut() {
            ui.label(format!(
                "Task {} · {} · {}",
                worker.task_id, worker.backend, worker.status
            ));
            if let Some(tool) = &worker.active_tool {
                ui.monospace(tool);
            }
            if let Some(consent) = &worker.pending_consent {
                ui.group(|ui| {
                    ui.strong(format!("Approval required: {}", consent.title));
                    ui.label(format!("Tool: {}", consent.tool));
                    ui.label(&consent.explanation);
                    ui.horizontal(|ui| {
                        if ui.button("Approve this write").clicked() {
                            consent_choice = Some((consent.call_id.clone(), true));
                        }
                        if ui.button("Deny this write").clicked() {
                            consent_choice = Some((consent.call_id.clone(), false));
                        }
                    });
                });
            }
            ui.add(
                egui_37::TextEdit::multiline(&mut worker.output)
                    .desired_rows(8)
                    .interactive(false)
                    .code_editor(),
            );
            if !worker.done && ui.button("Stop worker").clicked() {
                worker.conversation.stop();
            }
            if worker.done {
                ui.label(
                "Worker finished. Review changed files and checks, then record pass or failure.",
            );
            }
            if let Some((call_id, approved)) = consent_choice {
                if let Some(worker) = self.worker.as_mut() {
                    worker.conversation.answer_consent(&call_id, approved);
                    worker.pending_consent = None;
                    worker.status = if approved {
                        "Write approved; checkpoint is created before the change"
                    } else {
                        "Write denied"
                    }
                    .into();
                }
            }
        } else {
            ui.label("No worker is active. Checkpoints remain available for review and confirmed restore.");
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
                restore_checkpoint(&root, &mission.id, &checkpoint).map_err(|error| error.message)
            });
            self.status = result
                .map(|()| {
                    format!(
                        "Restored {} from checkpoint {}.",
                        checkpoint.path, checkpoint.id
                    )
                })
                .unwrap_or_else(|error| error);
            self.restore_confirmation = None;
            if let (Ok(root), Some(mission)) = (self.project_root(), self.mission.as_ref()) {
                self.checkpoints = load_checkpoints(&root, &mission.id);
            }
        }
    }

    fn load(&mut self) -> Result<String, String> {
        if self.worker.is_some() {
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
        self.worker = None;
        self.restore_confirmation = None;
        Ok("Mission loaded from the project-local orchestrator state.".into())
    }

    fn create(
        &mut self,
        engine: Option<&Arc<Engine>>,
        hub: Option<&Arc<AiHub>>,
    ) -> Result<String, String> {
        if self.worker.is_some() {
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
            })
            .collect();
        mission
            .install_plan(Plan { tasks })
            .map_err(|error| error.to_string())?;
        orchestrator::save_mission(&root, &mission).map_err(|error| error.to_string())?;
        self.mission_id = mission.id.clone();
        self.mission = Some(mission);
        self.packet = None;
        self.packet_task_id = None;
        self.worker = None;
        self.checkpoints.clear();
        Ok("Plan created and saved. Review and approve it before claiming tasks.".into())
    }

    fn approve(&mut self) -> Result<String, String> {
        let root = self.project_root()?;
        let mission = self
            .mission
            .as_mut()
            .ok_or_else(|| "Load or create a mission first.".to_owned())?;
        mission.approve_plan().map_err(|error| error.to_string())?;
        orchestrator::save_mission(&root, mission).map_err(|error| error.to_string())?;
        Ok("Plan approved.".into())
    }

    fn claim(&mut self, engine: Option<&Arc<Engine>>) -> Result<String, String> {
        if self.worker.as_ref().is_some_and(|worker| !worker.done) {
            return Err(
                "A task worker is already running; this board schedules workers sequentially."
                    .into(),
            );
        }
        let root = self.project_root()?;
        let mission = self
            .mission
            .as_mut()
            .ok_or_else(|| "Load or create a mission first.".to_owned())?;
        let id = if self.selected_task.is_empty() {
            mission
                .ready_tasks()
                .map_err(|error| error.to_string())?
                .first()
                .cloned()
                .ok_or_else(|| "No dependency-ready task is available.".to_owned())?
        } else {
            self.selected_task.clone()
        };
        let task = mission
            .tasks
            .iter()
            .find(|task| task.id == id)
            .cloned()
            .ok_or_else(|| "Selected task was not found.".to_owned())?;
        let running_ids = mission
            .tasks
            .iter()
            .filter(|candidate| candidate.status == TaskStatus::Running)
            .map(|candidate| candidate.id.as_str())
            .collect::<Vec<_>>();
        let recovering = task.status == TaskStatus::Running && self.worker.is_none();
        if task.status == TaskStatus::Running && !recovering {
            return Err("This task already has a worker in the current session; review it or record its result.".into());
        }
        if task.status != TaskStatus::Running && !running_ids.is_empty() {
            return Err("Finish or recover the running task before claiming another task.".into());
        }
        if recovering && running_ids.iter().any(|running_id| *running_id != id) {
            return Err("Recover one persisted running task at a time.".into());
        }
        let role_instructions = role_instructions(task.role);
        let evidence_ids = self
            .evidence_ids
            .lines()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .collect::<Vec<_>>();
        if evidence_ids.len() > mission.policy.max_evidence_items as usize {
            return Err(format!(
                "Use at most {} Evidence IDs for this mission.",
                mission.policy.max_evidence_items
            ));
        }
        let mut evidence = Vec::new();
        if !evidence_ids.is_empty() {
            let engine =
                engine.ok_or_else(|| "The active Evidence store is unavailable.".to_owned())?;
            let session = engine.session();
            for evidence_id in evidence_ids {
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
        let packet = orchestrator::build_task_context(ContextInput {
            role_instructions,
            task: &task,
            policy: &mission.policy,
            mission_summary: &mission.rolling_summary,
            evidence_summaries: &evidence,
        })
        .map_err(|error| error.to_string())?;
        if !recovering {
            mission.start_task(&id).map_err(|error| error.to_string())?;
        }
        orchestrator::save_mission(&root, mission).map_err(|error| error.to_string())?;
        self.selected_task = id.clone();
        self.packet = Some(packet);
        self.packet_task_id = Some(id.clone());
        self.worker = None;
        Ok(if recovering {
            format!("Rebuilt a fresh context packet for recovered task {id}; previous conversation state was not restored.")
        } else {
            format!("Claimed {id}; isolated context packet is ready for a worker.")
        })
    }

    fn complete(&mut self, success: bool) -> Result<String, String> {
        if self.worker_is_running() {
            return Err("Wait for the task worker to stop before recording its result.".into());
        }
        let root = self.project_root()?;
        let mission = self
            .mission
            .as_mut()
            .ok_or_else(|| "Load or create a mission first.".to_owned())?;
        let id = self.selected_task.clone();
        mission
            .complete_task(
                &id,
                success,
                (!success).then_some(self.failure_note.as_str()),
            )
            .map_err(|error| error.to_string())?;
        let summary = serde_json::to_string(&serde_json::json!({
            "task_id": id.chars().take(64).collect::<String>(),
            "status": if success { "succeeded" } else { "failed" },
            "worker_or_verifier_summary": self.failure_note.chars().take(400).collect::<String>(),
        }))
        .map_err(|error| format!("Could not encode the task summary: {error}"))?;
        mission
            .update_summary(&summary)
            .map_err(|error| error.to_string())?;
        orchestrator::save_mission(&root, mission).map_err(|error| error.to_string())?;
        self.packet = None;
        self.packet_task_id = None;
        self.worker = None;
        self.failure_note.clear();
        Ok(if success {
            format!("Recorded {id} as passed.")
        } else {
            format!("Recorded {id} as failed; retry or Architect replan state updated.")
        })
    }

    fn synthesize(&mut self) -> Result<String, String> {
        let root = self.project_root()?;
        let mission = self
            .mission
            .as_mut()
            .ok_or_else(|| "Load or create a mission first.".to_owned())?;
        mission
            .begin_synthesis()
            .map_err(|error| error.to_string())?;
        orchestrator::save_mission(&root, mission).map_err(|error| error.to_string())?;
        Ok("Mission synthesized; all tasks are recorded as passed.".into())
    }
}

#[derive(Clone, Copy)]
enum BoardAction {
    Load,
    Create,
    Approve,
    Claim,
    StartWorker,
    Pass,
    Fail,
    Synthesize,
}

fn selected_worker_backend<'a>(
    config: &'a craft_anything_ai::AiConfig,
    task: &Task,
) -> Option<&'a BackendEntry> {
    let assigned = task.assigned_model.as_deref().and_then(|assigned| {
        config
            .get(assigned)
            .filter(|entry| entry.config.enabled && entry.config.kind != BackendKind::AgentCli)
            .or_else(|| {
                assigned.split_once(" / ").and_then(|(name, model)| {
                    config.get(name).filter(|entry| {
                        entry.config.enabled
                            && entry.config.model == model
                            && entry.config.kind != BackendKind::AgentCli
                    })
                })
            })
    });
    let role = match task.role {
        Role::Architect => craft_anything_ai::Role::Lead,
        Role::Analyst => craft_anything_ai::Role::Worker,
        Role::Builder => craft_anything_ai::Role::Builder,
        Role::Verifier => craft_anything_ai::Role::Reviewer,
    };
    assigned.or_else(|| {
        config
            .backend_for(role)
            .filter(|entry| entry.config.kind != BackendKind::AgentCli)
    })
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

fn append_bounded(output: &mut String, chunk: &str, max_bytes: usize) {
    let remaining = max_bytes.saturating_sub(output.len());
    if remaining == 0 {
        return;
    }
    let accepted = chunk
        .char_indices()
        .take_while(|(offset, _)| *offset < remaining)
        .map(|(offset, character)| offset + character.len_utf8())
        .last()
        .unwrap_or(0);
    output.push_str(&chunk[..accepted]);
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
