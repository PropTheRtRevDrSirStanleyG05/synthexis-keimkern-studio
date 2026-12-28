use craft_anything_ai::orchestrator::{
    self, ContextInput, Mission, Plan, Policy, Role, Task, TaskStatus,
};
use craft_anything_ai::{AiHub, BackendKind};
use craft_anything_engine::workspace::Workspace;
use craft_anything_engine::Engine;
use egui_37::{ComboBox, Ui};
use serde::Deserialize;
use std::path::{Path, PathBuf};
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
    mission: Option<Mission>,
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
            mission: None,
            status: "Load a Craft project to begin.".into(),
        }
    }
}

impl OrchestratorBoard {
    pub fn show(&mut self, ui: &mut Ui, engine: Option<&Arc<Engine>>, hub: Option<&Arc<AiHub>>) {
        ui.heading("Orchestrator taskboard");
        ui.label("Create and persist a bounded task DAG, review its policy, and hand a fresh task packet to a worker. This board manages mission state; it does not spawn worker agents yet.");
        ui.label("Default scheduling is sequential for small local models. Task paths must be project-relative and disjoint unless dependency-ordered.");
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
                    "turn budget {}/{}",
                    mission.turns_used, mission.policy.max_total_turns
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
                if ui.button("Claim task and build fresh packet").clicked() {
                    action = Some(BoardAction::Claim);
                }
            }
            let running = mission
                .tasks
                .iter()
                .filter(|task| task.status == TaskStatus::Running)
                .map(|task| task.id.clone())
                .collect::<Vec<_>>();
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
                ui.horizontal(|ui| {
                    if ui.button("Record pass").clicked() {
                        action = Some(BoardAction::Pass);
                    }
                    if ui.button("Record failure").clicked() {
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
            }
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
            BoardAction::Pass => self.complete(true),
            BoardAction::Fail => self.complete(false),
            BoardAction::Synthesize => self.synthesize(),
        };
        match result {
            Ok(message) => self.status = message,
            Err(error) => self.status = error,
        }
    }

    fn load(&mut self) -> Result<String, String> {
        let root = self.project_root()?;
        let mission = orchestrator::load_mission(&root).map_err(|error| error.to_string())?;
        self.mission_id = mission.id.clone();
        self.goal = mission.goal.clone();
        self.selected_task.clear();
        self.mission = Some(mission);
        self.packet = None;
        Ok("Mission loaded from the project-local orchestrator state.".into())
    }

    fn create(
        &mut self,
        engine: Option<&Arc<Engine>>,
        hub: Option<&Arc<AiHub>>,
    ) -> Result<String, String> {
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
            })
            .collect();
        mission
            .install_plan(Plan { tasks })
            .map_err(|error| error.to_string())?;
        orchestrator::save_mission(&root, &mission).map_err(|error| error.to_string())?;
        self.mission_id = mission.id.clone();
        self.mission = Some(mission);
        self.packet = None;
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
        mission.start_task(&id).map_err(|error| error.to_string())?;
        orchestrator::save_mission(&root, mission).map_err(|error| error.to_string())?;
        self.packet = Some(packet);
        Ok(format!(
            "Claimed {id}; isolated context packet is ready for a worker."
        ))
    }

    fn complete(&mut self, success: bool) -> Result<String, String> {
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
