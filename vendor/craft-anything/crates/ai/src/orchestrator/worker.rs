//! Shared, task-scoped Orchestrator worker execution for the app and MCP surfaces.
//!
//! Workers receive a fresh engine session, a bounded task packet, and only file inspection plus
//! explicitly approved writes inside declared target paths. The runtime keeps an attempt-specific
//! transcript/result pair in the project and holds an OS lock while that attempt is active.

use super::{ContextInput, Mission, Role, Task, TaskStatus};
use crate::agent::{ApiConversation, EngineHost, ExecutionBudget, LoopConfig, ToolHost};
use crate::model::ToolDef;
use crate::{AgentEvent, AiHub, BackendEntry, BackendKind, Conversation};
use craft_anything_engine::evidence::{ErrorCode, ToolError};
use craft_anything_engine::inbox::InboxDir;
use craft_anything_engine::workspace::Workspace;
use craft_anything_engine::{CancelToken, Engine, ToolOutput, Toolset};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

const WORKER_SCHEMA: u32 = 1;
const MAX_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_EVENT_BYTES: usize = 2048;
const MAX_CHECKPOINTED_BYTES: u64 = 16 * 1024 * 1024;
const QA_TOOL: &str = "orchestrator_qa_run";
const MAX_QA_REPORT_BYTES: u64 = 512 * 1024;
const QA_TOOL_OUTPUT_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerStatus {
    Running,
    WaitingConsent,
    Completed,
    Failed,
    Interrupted,
    RecoveryBlocked,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerConsent {
    pub call_id: String,
    pub tool: String,
    pub title: String,
    pub explanation: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerSnapshot {
    pub mission_id: String,
    pub task_id: String,
    pub attempt: u8,
    pub role: Role,
    pub status: WorkerStatus,
    pub status_detail: String,
    pub backend: String,
    pub output: String,
    pub active_tool: Option<String>,
    pub pending_consent: Option<WorkerConsent>,
    pub target_paths: Vec<String>,
    pub transcript_path: String,
    pub result_path: String,
    #[serde(default)]
    pub qa_report_path: Option<String>,
    #[serde(default)]
    pub qa_status: Option<super::qa::QaStatus>,
    #[serde(default)]
    pub qa_fingerprint: Option<super::qa::InputFingerprint>,
    pub updated_unix_ms: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorkerManifest {
    schema_version: u32,
    project_root: String,
    clean_room: bool,
    deep_mode: bool,
    snapshot: WorkerSnapshot,
}

struct WorkerRun {
    conversation: ApiConversation,
    snapshot: WorkerSnapshot,
    last_error: Option<String>,
    stop_requested: bool,
    manifest_path: PathBuf,
    absolute_result_path: PathBuf,
    _lease: File,
}

/// Shared app/MCP runtime. The hub is weak to avoid a cycle through `Session::ext`.
pub struct OrchestratorRuntime {
    hub: Weak<AiHub>,
    jobs: Mutex<std::collections::BTreeMap<String, WorkerRun>>,
    scheduler: Mutex<()>,
}

impl OrchestratorRuntime {
    /// Attach or return the one runtime shared by the app's tools and taskboard.
    pub fn install(engine: &Arc<Engine>, hub: &Arc<AiHub>) -> Arc<Self> {
        let mut session = engine.session();
        if let Some(runtime) = session.ext.get::<Self>() {
            return runtime;
        }
        let runtime = Arc::new(Self { hub: Arc::downgrade(hub), jobs: Mutex::new(std::collections::BTreeMap::new()), scheduler: Mutex::new(()) });
        session.ext.insert(Arc::clone(&runtime));
        runtime
    }

    pub fn from_engine(engine: &Arc<Engine>) -> Option<Arc<Self>> {
        engine.session().ext.get::<Self>()
    }

    /// Start as many dependency-ready tasks as configured slots allow.
    pub fn start_ready(&self, project: &Path, mission_id: &str, evidence: &[String]) -> Result<Vec<WorkerSnapshot>, ToolError> {
        let _schedule = self.scheduler.lock().unwrap_or_else(PoisonError::into_inner);
        let root = Workspace::open(project)?.root;
        let _ = self.poll_locked(&root, mission_id)?;
        let hub = self.hub.upgrade().ok_or_else(|| ToolError::unavailable("The AI backend hub is no longer available."))?;
        let mut started = Vec::new();
        loop {
            let mission = super::load_mission(&root).map_err(orchestrator_error)?;
            check_mission_id(&mission, mission_id)?;
            if !mission.plan_approved {
                return if started.is_empty() { Err(ToolError::invalid("Approve the orchestration plan before launching workers.")) } else { Ok(started) };
            }
            let running = mission.tasks.iter().filter(|task| task.status == TaskStatus::Running).count();
            if running >= mission.policy.max_parallel as usize {
                break;
            }
            let Some(task_id) = mission.ready_tasks().map_err(orchestrator_error)?.into_iter().find(|id| !self.has_job(&root, mission_id, id)) else {
                break;
            };
            let task = mission
                .tasks
                .iter()
                .find(|task| task.id == task_id)
                .cloned()
                .ok_or_else(|| ToolError::invalid("A ready task disappeared from the mission."))?;
            let snapshot = self.launch_one(&root, &mission, task, evidence, &hub)?;
            started.push(snapshot);
        }
        Ok(started)
    }

    /// Drain live events, persist them, recover valid interrupted process state, and return snapshots.
    pub fn poll(&self, project: &Path, mission_id: &str) -> Result<Vec<WorkerSnapshot>, ToolError> {
        let _schedule = self.scheduler.lock().unwrap_or_else(PoisonError::into_inner);
        let root = Workspace::open(project)?.root;
        self.poll_locked(&root, mission_id)
    }

    pub fn snapshots(&self, project: &Path, mission_id: &str) -> Result<Vec<WorkerSnapshot>, ToolError> {
        let root = Workspace::open(project)?.root;
        let mut snapshots = read_snapshots(&root, mission_id)?;
        let jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        for run in jobs.values().filter(|run| run.snapshot.mission_id == mission_id && path_belongs_to(&run.snapshot.transcript_path, &root)) {
            if let Some(saved) = snapshots.iter_mut().find(|saved| saved.task_id == run.snapshot.task_id && saved.attempt == run.snapshot.attempt) {
                *saved = run.snapshot.clone();
            } else {
                snapshots.push(run.snapshot.clone());
            }
        }
        snapshots.sort_by(|left, right| left.task_id.cmp(&right.task_id).then(left.attempt.cmp(&right.attempt)));
        Ok(snapshots)
    }

    pub fn answer_consent(&self, project: &Path, mission_id: &str, task_id: &str, call_id: &str, allow: bool) -> Result<WorkerSnapshot, ToolError> {
        self.answer_consent_for(project, mission_id, task_id, call_id, allow, &["build_file_write", "build_file_edit"])
    }

    pub fn answer_qa_consent(&self, project: &Path, mission_id: &str, task_id: &str, call_id: &str, allow: bool) -> Result<WorkerSnapshot, ToolError> {
        self.answer_consent_for(project, mission_id, task_id, call_id, allow, &[QA_TOOL])
    }

    fn answer_consent_for(
        &self,
        project: &Path,
        mission_id: &str,
        task_id: &str,
        call_id: &str,
        allow: bool,
        permitted_tools: &[&str],
    ) -> Result<WorkerSnapshot, ToolError> {
        let root = Workspace::open(project)?.root;
        let key = job_key(&root, mission_id, task_id);
        let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        let run = jobs.get_mut(&key).ok_or_else(|| ToolError::unavailable("No live worker is waiting for approval."))?;
        let pending = run.snapshot.pending_consent.as_ref().ok_or_else(|| ToolError::invalid("This worker has no pending approval."))?;
        if pending.call_id != call_id {
            return Err(ToolError::invalid("The approval does not match this worker's pending action."));
        }
        if !permitted_tools.contains(&pending.tool.as_str()) {
            return Err(ToolError::invalid("Use the approval action that matches the pending worker tool."));
        }
        let tool = pending.tool.clone();
        run.conversation.answer_consent(call_id, allow);
        run.snapshot.pending_consent = None;
        run.snapshot.status = WorkerStatus::Running;
        run.snapshot.status_detail = if allow {
            if tool == QA_TOOL { "One isolated offline Cargo test run was approved." } else { "Write approved; checkpoint will be created before the change." }
        } else {
            "Worker action denied."
        }
        .into();
        persist_run(run, &root)?;
        Ok(run.snapshot.clone())
    }

    pub fn stop(&self, project: &Path, mission_id: &str, task_id: &str) -> Result<WorkerSnapshot, ToolError> {
        let root = Workspace::open(project)?.root;
        let key = job_key(&root, mission_id, task_id);
        let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        let run = jobs.get_mut(&key).ok_or_else(|| ToolError::unavailable("No live worker is active for this task."))?;
        run.stop_requested = true;
        run.conversation.stop();
        run.snapshot.status_detail = "Stopping; transcript and completed work are retained.".into();
        persist_run(run, &root)?;
        Ok(run.snapshot.clone())
    }

    /// Explicitly resume a previously interrupted or crash-recovered attempt after validating its metadata.
    pub fn resume(&self, project: &Path, mission_id: &str, task_id: &str) -> Result<WorkerSnapshot, ToolError> {
        let _schedule = self.scheduler.lock().unwrap_or_else(PoisonError::into_inner);
        let root = Workspace::open(project)?.root;
        let key = job_key(&root, mission_id, task_id);
        {
            let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(run) = jobs.get(&key) {
                if run.conversation.is_busy() {
                    return Err(ToolError::invalid("This worker is still running."));
                }
                jobs.remove(&key);
            }
        }
        self.resume_existing(&root, mission_id, task_id)
    }

    /// Record the worker result only after its run has finished; writes an outcome beside the transcript.
    pub fn record_result(
        &self,
        project: &Path,
        mission_id: &str,
        task_id: &str,
        success: bool,
        failure_note: Option<&str>,
        summary: &str,
    ) -> Result<Mission, ToolError> {
        let root = Workspace::open(project)?.root;
        let snapshots = self.snapshots(&root, mission_id)?;
        let snapshot = snapshots
            .into_iter()
            .filter(|snapshot| snapshot.task_id == task_id)
            .max_by_key(|snapshot| snapshot.attempt)
            .ok_or_else(|| ToolError::invalid("No persisted worker result exists for this task."))?;
        if !matches!(snapshot.status, WorkerStatus::Completed | WorkerStatus::Failed) {
            return Err(ToolError::invalid("Wait for the worker to finish before recording its result."));
        }
        if snapshot.status == WorkerStatus::Failed && success {
            return Err(ToolError::invalid("A worker that failed before returning a result cannot be recorded as a pass."));
        }
        let current_mission = super::load_mission(&root).map_err(orchestrator_error)?;
        check_mission_id(&current_mission, mission_id)?;
        let current_task = current_mission
            .tasks
            .iter()
            .find(|task| task.id == task_id)
            .cloned()
            .ok_or_else(|| ToolError::invalid("Task was not found in the saved mission."))?;
        if current_task.role != snapshot.role || current_task.target_paths != snapshot.target_paths {
            return Err(ToolError::invalid("The saved worker role or declared targets no longer match the mission."));
        }
        let qa_report = if success && current_task.role == Role::Verifier {
            Some(validate_qa_report_for_result(&root, &current_mission, &current_task, &snapshot)?)
        } else {
            None
        };
        let qa_evidence = qa_report.as_ref().map(|report| {
            json!({
                "status": report.status,
                "recipe": report.recipe,
                "manifest_path": report.manifest_path,
                "attempt": report.attempt,
                "input_fingerprint": report.input_fingerprint,
                "report_path": snapshot.qa_report_path,
            })
        });
        let (mission, ()) = super::update_mission(&root, |mission| {
            check_mission_id(mission, mission_id).map_err(|error| super::OrchestratorError::Invalid(error.message))?;
            let task = mission.tasks.iter().find(|task| task.id == task_id).ok_or_else(|| super::OrchestratorError::NotFound(task_id.to_string()))?;
            if task.status != TaskStatus::Running
                || task.attempts != snapshot.attempt
                || task.role != snapshot.role
                || task.target_paths != snapshot.target_paths
            {
                return Err(super::OrchestratorError::InvalidTransition("task status does not match the saved worker attempt".into()));
            }
            mission.complete_task(task_id, success, if success { None } else { failure_note })?;
            let compact = serde_json::to_string(&json!({
                "task_id": task_id.chars().take(64).collect::<String>(),
                "worker_status": format!("{:?}", snapshot.status).to_ascii_lowercase(),
                "recorded_status": if success { "succeeded" } else { "failed" },
                "qa_evidence": qa_evidence,
                "summary": bounded(summary, 400),
            }))
            .map_err(|error| super::OrchestratorError::Json(error.to_string()))?;
            mission.update_summary(&compact)?;
            Ok(())
        })
        .map_err(orchestrator_error)?;
        let outcome = json!({"task_id": task_id, "success": success, "failure_note": failure_note.map(|note| bounded(note, 400)), "summary": bounded(summary, 400), "qa_evidence": qa_evidence, "worker": snapshot});
        let (_, _, result_path) = worker_paths(&root, mission_id, task_id, snapshot.attempt)?;
        atomic_json(&result_path, &outcome)?;
        let key = job_key(&root, mission_id, task_id);
        self.jobs.lock().unwrap_or_else(PoisonError::into_inner).remove(&key);
        Ok(mission)
    }

    pub fn has_active(&self, project: &Path, mission_id: &str) -> bool {
        let Ok(root) = project.canonicalize() else { return false };
        let jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        jobs.values().any(|run| run.snapshot.mission_id == mission_id && path_belongs_to(&run.snapshot.transcript_path, &root) && run.conversation.is_busy())
    }

    fn launch_one(&self, root: &Path, mission: &Mission, task: Task, evidence: &[String], hub: &Arc<AiHub>) -> Result<WorkerSnapshot, ToolError> {
        check_mission_id(mission, &mission.id)?;
        let task_hub = hub.for_orchestrator_task(mission.policy.deep_mode);
        let config = task_hub.config();
        let entry = selected_worker_backend(&config, &task)
            .ok_or_else(|| ToolError::unavailable("No enabled native API backend is assigned to this task role."))?
            .clone();
        let instruction = role_instructions(task.role, &mission.goal);
        let packet = super::build_task_context(ContextInput {
            role_instructions: &instruction,
            task: &task,
            policy: &mission.policy,
            mission_summary: &mission.rolling_summary,
            evidence_summaries: evidence,
        })
        .map_err(orchestrator_error)?;
        let attempt = task.attempts.saturating_add(1);
        let workspace = Workspace::open(root)?;
        let (attempt_dir, transcript_path, result_path) = worker_paths(root, &mission.id, &task.id, attempt)?;
        ensure_project_dir(root, &attempt_dir)?;
        let lease = acquire_lease(&attempt_dir.join("attempt.lock"))?;
        let snapshot = WorkerSnapshot {
            mission_id: mission.id.clone(),
            task_id: task.id.clone(),
            attempt,
            role: task.role,
            status: WorkerStatus::Running,
            status_detail: "Starting isolated worker.".into(),
            backend: format!("{} / {}", entry.config.name, entry.config.model),
            output: String::new(),
            active_tool: None,
            pending_consent: None,
            target_paths: task.target_paths.clone(),
            transcript_path: relative_to(root, &transcript_path)?,
            result_path: relative_to(root, &result_path)?,
            qa_report_path: Some(relative_to(root, &attempt_dir.join("qa-report.json"))?),
            qa_status: None,
            qa_fingerprint: None,
            updated_unix_ms: timestamp_millis(),
        };
        let (reserved_mission, budget) = super::update_mission(root, |current| {
            check_mission_id(current, &mission.id).map_err(|error| super::OrchestratorError::Invalid(error.message))?;
            let current_task =
                current.tasks.iter().find(|candidate| candidate.id == task.id).ok_or_else(|| super::OrchestratorError::NotFound(task.id.clone()))?;
            if current_task.status != TaskStatus::Pending || !current.ready_tasks()?.iter().any(|id| id == &task.id) {
                return Err(super::OrchestratorError::InvalidTransition("task is no longer dependency-ready".into()));
            }
            if current.tasks.iter().filter(|candidate| candidate.status == TaskStatus::Running).count() >= current.policy.max_parallel as usize {
                return Err(super::OrchestratorError::BudgetExceeded);
            }
            current.start_task(&task.id)?;
            current.remaining_budget(&task.id)
        })
        .map_err(orchestrator_error)?;
        let reservation = budget;
        if reserved_mission.tasks.iter().find(|candidate| candidate.id == task.id).is_none_or(|candidate| candidate.attempts != attempt) {
            let _ = rollback_unstarted(root, &mission.id, &task.id, attempt);
            return Err(ToolError::invalid("The task attempt changed while the worker was being prepared."));
        }
        let worker_engine = task_hub.engine.clone();
        worker_engine.session().ext.insert(Arc::new(InboxDir(workspace.inbox_dir())));
        let host: Arc<dyn ToolHost> = Arc::new(ScopedWorkerHost {
            base: EngineHost(worker_engine),
            root: root.to_path_buf(),
            mission_id: mission.id.clone(),
            task_id: task.id.clone(),
            role: task.role,
            attempt,
            target_paths: task.target_paths.clone(),
            qa_report_path: attempt_dir.join("qa-report.json"),
            allow_writes: task.role == Role::Builder,
        });
        let mission_id_for_hook = mission.id.clone();
        let task_id_for_hook = task.id.clone();
        let project_root_for_request = root.to_path_buf();
        let model_request_hook = Arc::new(move |_backend: &str| {
            super::update_mission(&project_root_for_request, |current| {
                check_mission_task_attempt(current, &mission_id_for_hook, &task_id_for_hook, attempt)?;
                current.record_model_request(&task_id_for_hook)
            })
            .map(|_| ())
            .map_err(|error| error.to_string())
        });
        let mission_id_for_usage = mission.id.clone();
        let task_id_for_usage = task.id.clone();
        let project_root_for_usage = root.to_path_buf();
        let model_usage_hook = Arc::new(move |input: u64, output: u64, unknown: bool| {
            super::update_mission(&project_root_for_usage, |current| {
                check_mission_task_attempt(current, &mission_id_for_usage, &task_id_for_usage, attempt)?;
                current.record_token_usage(&task_id_for_usage, input, output, unknown)
            })
            .map(|_| ())
            .map_err(|error| error.to_string())
        });
        let cfg = LoopConfig {
            deep: mission.policy.deep_mode,
            execution_budget: Some(ExecutionBudget { max_model_turns: reservation.0, max_tokens: reservation.1, max_identical_tool_calls: 3 }),
            transcript: Some(transcript_path.clone()),
            fresh: true,
            model_request_hook: Some(model_request_hook),
            model_usage_hook: Some(model_usage_hook),
            ..LoopConfig::default()
        };
        let conversation = match task_hub.start_orchestrator_worker(&entry, host, cfg) {
            Ok(conversation) => conversation,
            Err(error) => {
                let _ = rollback_unstarted(root, &mission.id, &task.id, attempt);
                return Err(error);
            }
        };
        let mut run = WorkerRun {
            conversation,
            snapshot: snapshot.clone(),
            last_error: None,
            stop_requested: false,
            manifest_path: attempt_dir.join("worker.json"),
            absolute_result_path: result_path,
            _lease: lease,
        };
        if let Err(error) = persist_run(&mut run, root) {
            let _ = rollback_unstarted(root, &mission.id, &task.id, attempt);
            return Err(error);
        }
        run.conversation.send(&packet);
        let key = job_key(root, &mission.id, &task.id);
        self.jobs.lock().unwrap_or_else(PoisonError::into_inner).insert(key, run);
        Ok(snapshot)
    }

    fn poll_locked(&self, root: &Path, mission_id: &str) -> Result<Vec<WorkerSnapshot>, ToolError> {
        let root = root.canonicalize().map_err(|error| ToolError::io(root.display(), error))?;
        {
            let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
            for run in jobs.values_mut().filter(|run| run.snapshot.mission_id == mission_id && path_belongs_to(&run.snapshot.transcript_path, &root)) {
                let events = run.conversation.poll();
                for event in events {
                    match event {
                        AgentEvent::TextDelta { text } => {
                            append_bounded(&mut run.snapshot.output, &text, MAX_OUTPUT_BYTES);
                            run.snapshot.status_detail = "Generating task result.".into();
                        }
                        AgentEvent::Status { text } => run.snapshot.status_detail = bounded(&text, MAX_EVENT_BYTES),
                        AgentEvent::ModelRequestStarted { backend } => {
                            run.snapshot.backend = bounded(&backend, MAX_EVENT_BYTES);
                            run.snapshot.status_detail = "Waiting for model response.".into();
                        }
                        AgentEvent::ModelUsage { tokens_unknown, input_tokens, output_tokens } => {
                            run.snapshot.status_detail = if tokens_unknown {
                                "Provider usage was not reported; the mission budget is blocked.".into()
                            } else {
                                format!("Recorded {input_tokens} input and {output_tokens} output tokens.")
                            };
                        }
                        AgentEvent::ToolStarted { tool, input, .. } => {
                            run.snapshot.active_tool = Some(bounded(&format!("{tool}: {input}"), MAX_EVENT_BYTES));
                            run.snapshot.status_detail = "Running an allowed task file tool.".into();
                        }
                        AgentEvent::ToolFinished { tool, ok, summary, .. } => {
                            run.snapshot.active_tool = None;
                            run.snapshot.status_detail = bounded(&format!("{tool}: {summary}"), MAX_EVENT_BYTES);
                            if !ok {
                                run.last_error = Some(run.snapshot.status_detail.clone());
                            }
                        }
                        AgentEvent::ConsentNeeded { call_id, tool, title, explanation } => {
                            run.snapshot.pending_consent = Some(WorkerConsent { call_id, tool, title, explanation });
                            run.snapshot.status = WorkerStatus::WaitingConsent;
                            run.snapshot.status_detail = "Waiting for approval before a target file write.".into();
                        }
                        AgentEvent::Error { message, .. } => {
                            run.last_error = Some(bounded(&message, MAX_EVENT_BYTES));
                            run.snapshot.status = WorkerStatus::Failed;
                            run.snapshot.status_detail = bounded(&message, MAX_EVENT_BYTES);
                        }
                        AgentEvent::TurnDone { backend, .. } => {
                            run.snapshot.backend = bounded(&backend, MAX_EVENT_BYTES);
                            run.snapshot.active_tool = None;
                            run.snapshot.pending_consent = None;
                            run.snapshot.status = if run.stop_requested {
                                WorkerStatus::Interrupted
                            } else if run.last_error.is_some() {
                                WorkerStatus::Failed
                            } else {
                                WorkerStatus::Completed
                            };
                            if run.stop_requested {
                                run.snapshot.status_detail = "Worker stopped; its transcript is recoverable.".into();
                            } else if run.last_error.is_none() {
                                run.snapshot.status_detail = "Worker finished; review its result before recording the task outcome.".into();
                            }
                        }
                        _ => {}
                    }
                }
                let _ = hydrate_qa_snapshot(&root, &mut run.snapshot);
                run.snapshot.updated_unix_ms = timestamp_millis();
                persist_run(run, &root)?;
            }
        }
        let mission = super::load_mission(&root).map_err(orchestrator_error)?;
        check_mission_id(&mission, mission_id)?;
        for task in mission.tasks.iter().filter(|task| task.status == TaskStatus::Running) {
            if self.has_job(&root, mission_id, &task.id) {
                continue;
            }
            let existing = match load_attempt_manifest(&root, mission_id, &task.id, task.attempts) {
                Ok(existing) => existing,
                Err(error) => {
                    let mut snapshot = blocked_snapshot(&root, &mission, task);
                    snapshot.status_detail =
                        bounded(&format!("Worker metadata is unreadable; the attempt was not restarted: {}", error.message), MAX_EVENT_BYTES);
                    let (attempt_dir, _, _) = worker_paths(&root, mission_id, &task.id, task.attempts)?;
                    ensure_project_dir(&root, &attempt_dir)?;
                    write_manifest(&attempt_dir.join("worker.json"), &root, mission.policy.clean_room, mission.policy.deep_mode, &snapshot)?;
                    continue;
                }
            };
            match existing {
                Some(mut manifest) if matches!(manifest.snapshot.status, WorkerStatus::Running | WorkerStatus::WaitingConsent) => {
                    let (_, transcript_path, _) = worker_paths(&root, mission_id, &task.id, task.attempts)?;
                    let attempt_dir = transcript_path.parent().ok_or_else(|| ToolError::invalid("The worker transcript path has no attempt directory."))?;
                    let invalid = validate_manifest(&manifest, &root, &mission, task).err();
                    if let Some(error) = invalid {
                        manifest.snapshot.status = WorkerStatus::RecoveryBlocked;
                        manifest.snapshot.pending_consent = None;
                        manifest.snapshot.status_detail =
                            bounded(&format!("Saved attempt metadata no longer matches the mission: {}", error.message), MAX_EVENT_BYTES);
                        write_manifest(&attempt_dir.join("worker.json"), &root, mission.policy.clean_room, mission.policy.deep_mode, &manifest.snapshot)?;
                    } else if !transcript_path.is_file() {
                        manifest.snapshot.status = WorkerStatus::RecoveryBlocked;
                        manifest.snapshot.pending_consent = None;
                        manifest.snapshot.status_detail = "The worker transcript is missing; this attempt cannot be resumed safely.".into();
                        write_manifest(&attempt_dir.join("worker.json"), &root, mission.policy.clean_room, mission.policy.deep_mode, &manifest.snapshot)?;
                    } else if let Ok(lease) = acquire_lease(&attempt_dir.join("attempt.lock")) {
                        drop(lease);
                        manifest.snapshot.status = WorkerStatus::Interrupted;
                        manifest.snapshot.pending_consent = None;
                        manifest.snapshot.status_detail = "The previous worker process ended; its saved transcript can be resumed explicitly.".into();
                        write_manifest(&attempt_dir.join("worker.json"), &root, mission.policy.clean_room, mission.policy.deep_mode, &manifest.snapshot)?;
                    }
                }
                Some(_) => {}
                None => {
                    let mut snapshot = blocked_snapshot(&root, &mission, task);
                    snapshot.status_detail = "Mission marks this task running, but its attempt manifest is missing or unreadable; it was not restarted.".into();
                    let (attempt_dir, _, _) = worker_paths(&root, mission_id, &task.id, task.attempts)?;
                    ensure_project_dir(&root, &attempt_dir)?;
                    write_manifest(&attempt_dir.join("worker.json"), &root, mission.policy.clean_room, mission.policy.deep_mode, &snapshot)?;
                }
            }
        }
        self.snapshots(&root, mission_id)
    }

    fn resume_existing(&self, root: &Path, mission_id: &str, task_id: &str) -> Result<WorkerSnapshot, ToolError> {
        let hub = self.hub.upgrade().ok_or_else(|| ToolError::unavailable("The AI backend hub is no longer available."))?;
        let mission = super::load_mission(root).map_err(orchestrator_error)?;
        check_mission_id(&mission, mission_id)?;
        let task = mission.tasks.iter().find(|task| task.id == task_id).cloned().ok_or_else(|| ToolError::invalid("Task was not found."))?;
        if task.status != TaskStatus::Running {
            return Err(ToolError::invalid("Only a running task attempt can be resumed."));
        }
        let manifest = load_attempt_manifest(root, mission_id, task_id, task.attempts)?
            .ok_or_else(|| ToolError::invalid("The worker attempt manifest is missing or unreadable; the task was not restarted."))?;
        validate_manifest(&manifest, root, &mission, &task)?;
        if !matches!(manifest.snapshot.status, WorkerStatus::Running | WorkerStatus::WaitingConsent | WorkerStatus::Interrupted) {
            return Err(ToolError::invalid("This worker has already finished; review and record its result instead."));
        }
        let (_, transcript_path, result_path) = worker_paths(root, mission_id, task_id, task.attempts)?;
        if !transcript_path.is_file() {
            return Err(ToolError::invalid("The saved transcript is missing; this worker cannot be resumed safely."));
        }
        let (max_model_turns, max_tokens) = mission.remaining_budget(task_id).map_err(orchestrator_error)?;
        let task_hub = hub.for_orchestrator_task(mission.policy.deep_mode);
        let config = task_hub.config();
        let entry = selected_worker_backend(&config, &task).ok_or_else(|| ToolError::unavailable("The saved worker backend is no longer enabled."))?.clone();
        let backend = format!("{} / {}", entry.config.name, entry.config.model);
        if backend != manifest.snapshot.backend {
            return Err(ToolError::invalid("The configured worker backend changed since this attempt; replan or restore its original backend."));
        }
        let workspace = Workspace::open(root)?;
        let worker_engine = task_hub.engine.clone();
        worker_engine.session().ext.insert(Arc::new(InboxDir(workspace.inbox_dir())));
        let attempt = task.attempts;
        let attempt_dir = transcript_path.parent().ok_or_else(|| ToolError::invalid("The worker transcript path has no attempt directory."))?;
        let host: Arc<dyn ToolHost> = Arc::new(ScopedWorkerHost {
            base: EngineHost(worker_engine),
            root: root.to_path_buf(),
            mission_id: mission.id.clone(),
            task_id: task.id.clone(),
            role: task.role,
            attempt,
            target_paths: task.target_paths.clone(),
            qa_report_path: attempt_dir.join("qa-report.json"),
            allow_writes: task.role == Role::Builder,
        });
        ensure_project_dir(root, attempt_dir)?;
        let lease = acquire_lease(&attempt_dir.join("attempt.lock"))?;
        let mission_id_for_hook = mission.id.clone();
        let task_id_for_hook = task.id.clone();
        let project_root_for_request = root.to_path_buf();
        let request_hook = Arc::new(move |_backend: &str| {
            super::update_mission(&project_root_for_request, |current| {
                check_mission_task_attempt(current, &mission_id_for_hook, &task_id_for_hook, attempt)?;
                current.record_model_request(&task_id_for_hook)
            })
            .map(|_| ())
            .map_err(|error| error.to_string())
        });
        let mission_id_for_usage = mission.id.clone();
        let task_id_for_usage = task.id.clone();
        let project_root_for_usage = root.to_path_buf();
        let usage_hook = Arc::new(move |input: u64, output: u64, unknown: bool| {
            super::update_mission(&project_root_for_usage, |current| {
                check_mission_task_attempt(current, &mission_id_for_usage, &task_id_for_usage, attempt)?;
                current.record_token_usage(&task_id_for_usage, input, output, unknown)
            })
            .map(|_| ())
            .map_err(|error| error.to_string())
        });
        let cfg = LoopConfig {
            deep: mission.policy.deep_mode,
            fresh: false,
            transcript: Some(transcript_path.clone()),
            execution_budget: Some(ExecutionBudget { max_model_turns, max_tokens, max_identical_tool_calls: 3 }),
            model_request_hook: Some(request_hook),
            model_usage_hook: Some(usage_hook),
            ..LoopConfig::default()
        };
        let mut conversation = task_hub.resume_orchestrator_worker(&entry, host, cfg)?;
        conversation
            .send("Continue only this assigned task from the saved transcript. Preserve its declared target paths and do not repeat work already completed.");
        let mut snapshot = manifest.snapshot;
        snapshot.status = WorkerStatus::Running;
        snapshot.pending_consent = None;
        snapshot.status_detail = "Resuming the saved task transcript with the remaining budget.".into();
        snapshot.backend = backend;
        snapshot.updated_unix_ms = timestamp_millis();
        let mut run = WorkerRun {
            conversation,
            snapshot,
            last_error: None,
            stop_requested: false,
            manifest_path: attempt_dir.join("worker.json"),
            absolute_result_path: result_path,
            _lease: lease,
        };
        persist_run(&mut run, root)?;
        let returned = run.snapshot.clone();
        self.jobs.lock().unwrap_or_else(PoisonError::into_inner).insert(job_key(root, mission_id, task_id), run);
        Ok(returned)
    }

    fn has_job(&self, root: &Path, mission_id: &str, task_id: &str) -> bool {
        let key = job_key(root, mission_id, task_id);
        self.jobs.lock().unwrap_or_else(PoisonError::into_inner).get(&key).is_some_and(|run| run.conversation.is_busy())
    }
}

struct ScopedWorkerHost {
    base: EngineHost,
    root: PathBuf,
    mission_id: String,
    task_id: String,
    role: Role,
    attempt: u8,
    target_paths: Vec<String>,
    qa_report_path: PathBuf,
    allow_writes: bool,
}

fn qa_tool_def() -> ToolDef {
    ToolDef {
        name: QA_TOOL.into(),
        description: "Run the one fixed QA recipe: `cargo test --workspace --locked --offline` for a declared Cargo manifest and adjacent declared Cargo.lock. No shell, executable string, or network access is available. Project build scripts and tests run only from a read-only snapshot of declared paths in a resource-limited Linux Bubblewrap sandbox; execution requires explicit approval. The report is attempt-bound and a Verifier cannot pass without a current matching passing report.".into(),
        schema: json!({
            "type": "object",
            "properties": {
                "manifest_path": { "type": "string", "description": "Project-relative Cargo.toml path, explicitly within this task's declared target paths." }
            },
            "required": ["manifest_path"],
            "additionalProperties": false
        }),
    }
}

impl ToolHost for ScopedWorkerHost {
    fn tools(&self, enabled: &BTreeSet<Toolset>) -> Vec<crate::model::ToolDef> {
        const READ_ONLY: &[&str] = &["build_files_list", "build_file_read", "build_files_search"];
        const WRITES: &[&str] = &["build_file_write", "build_file_edit"];
        let mut tools = self
            .base
            .tools(enabled)
            .into_iter()
            .filter(|tool| READ_ONLY.contains(&tool.name.as_str()) || self.allow_writes && WRITES.contains(&tool.name.as_str()))
            .collect::<Vec<_>>();
        if self.role == Role::Verifier {
            tools.push(qa_tool_def());
        }
        tools
    }
    fn toolset_of(&self, id: &str) -> Option<Toolset> {
        if id == QA_TOOL { Some(Toolset::Build) } else { self.base.toolset_of(id) }
    }
    fn toolsets(&self) -> Vec<Toolset> {
        vec![Toolset::Build]
    }
    fn call(&self, id: &str, input: Value, consent: bool, cancel: CancelToken) -> Result<ToolOutput, ToolError> {
        const READ_ONLY: &[&str] = &["build_files_list", "build_file_read", "build_files_search"];
        let is_write = matches!(id, "build_file_write" | "build_file_edit");
        if id == QA_TOOL {
            return self.run_qa(input, consent, cancel);
        }
        if !READ_ONLY.contains(&id) && !(self.allow_writes && is_write) {
            return Err(ToolError::new(ErrorCode::NoPermission, "This task worker is not allowed to use that tool."));
        }
        if !is_write {
            let rel = input
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| ToolError::invalid("This read tool requires an explicit project-relative path inside the task's declared targets."))?;
            ensure_resolved_path_in_scope(&self.root, rel, &self.target_paths)?;
            return self.base.call(id, input, false, cancel);
        }
        let rel = input.get("path").and_then(Value::as_str).ok_or_else(|| ToolError::invalid("A project-relative path is required."))?;
        if !target_path_allowed(rel, &self.target_paths) {
            return Err(ToolError::new(ErrorCode::NoPermission, format!("{rel} is outside this task's declared target paths.")));
        }
        if !consent {
            return Err(ToolError::new(
                ErrorCode::ConsentRequired,
                format!("Approve the write to {rel}. A durable checkpoint will be saved before the change."),
            ));
        }
        let path = resolve_worker_path(&self.root, rel, id == "build_file_write")?;
        ensure_resolved_path_in_scope(&self.root, rel, &self.target_paths)?;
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
        if id == QA_TOOL { "Run isolated Cargo tests".into() } else { self.base.title(id) }
    }
}

impl ScopedWorkerHost {
    fn run_qa(&self, input: Value, consent: bool, cancel: CancelToken) -> Result<ToolOutput, ToolError> {
        if self.role != Role::Verifier {
            return Err(ToolError::new(ErrorCode::NoPermission, "Only a Verifier task can run automatic QA."));
        }
        let manifest_path = input.get("manifest_path").and_then(Value::as_str).ok_or_else(|| ToolError::invalid("manifest_path is required."))?;
        super::validate_target_path(manifest_path).map_err(|error| ToolError::invalid(error.to_string()))?;
        if Path::new(manifest_path).file_name().and_then(|name| name.to_str()) != Some("Cargo.toml") || !target_path_allowed(manifest_path, &self.target_paths)
        {
            return Err(ToolError::new(ErrorCode::NoPermission, "The Cargo.toml must be inside this Verifier task's declared target paths."));
        }
        let parent = Path::new(manifest_path).parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new(""));
        let lock_path = parent.join("Cargo.lock").to_string_lossy().replace('\\', "/");
        if !target_path_allowed(&lock_path, &self.target_paths) {
            return Err(ToolError::new(ErrorCode::NoPermission, "Declare the adjacent Cargo.lock inside this Verifier task's target paths before running QA."));
        }
        if !consent {
            return Err(ToolError::new(
                ErrorCode::ConsentRequired,
                "Approve one isolated offline Cargo test run. Project build scripts and tests will run on a read-only declared-path snapshot, with no network, isolated home, temporary-storage, CPU, address-space, process, time, and output limits.",
            ));
        }
        let mission = super::load_mission(&self.root).map_err(orchestrator_error)?;
        check_mission_task_attempt(&mission, &self.mission_id, &self.task_id, self.attempt).map_err(orchestrator_error)?;
        if self.qa_report_path.exists() {
            return Err(ToolError::invalid("This worker attempt already has a QA report; retry the task to run QA on a new attempt."));
        }
        let marker_path = self.qa_report_path.with_extension("running");
        let mut marker = OpenOptions::new().write(true).create_new(true).open(&marker_path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                ToolError::invalid("A QA run has already started for this worker attempt.")
            } else {
                ToolError::io(marker_path.display(), error)
            }
        })?;
        marker.write_all(b"isolated Cargo QA started\n").map_err(|error| ToolError::io(marker_path.display(), error))?;
        marker.sync_all().map_err(|error| ToolError::io(marker_path.display(), error))?;
        let report = super::qa::run_cargo_tests(&self.root, &self.mission_id, &self.task_id, self.attempt, &self.target_paths, manifest_path, &cancel)?;
        let mission = super::load_mission(&self.root).map_err(orchestrator_error)?;
        check_mission_task_attempt(&mission, &self.mission_id, &self.task_id, self.attempt).map_err(orchestrator_error)?;
        atomic_json(&self.qa_report_path, &report)?;
        Ok(ToolOutput::Value(json!({
            "status": report.status,
            "recipe": report.recipe,
            "manifest_path": report.manifest_path,
            "attempt": report.attempt,
            "input_fingerprint": report.input_fingerprint,
            "exit_code": report.exit_code,
            "stdout": bounded(&report.stdout, QA_TOOL_OUTPUT_BYTES),
            "stderr": bounded(&report.stderr, QA_TOOL_OUTPUT_BYTES),
            "output_truncated": report.output_truncated,
            "reason": report.reason,
            "report_path": relative_to(&self.root, &self.qa_report_path)?,
        })))
    }
}

fn ensure_resolved_path_in_scope(root: &Path, rel: &str, targets: &[String]) -> Result<(), ToolError> {
    if !target_path_allowed(rel, targets) {
        return Err(ToolError::new(ErrorCode::NoPermission, format!("{rel} is outside this task's declared target paths.")));
    }
    let resolved = resolve_worker_path(root, rel, false)?;
    let root = root.canonicalize().map_err(|error| ToolError::io(root.display(), error))?;
    let actual = resolved
        .strip_prefix(&root)
        .map_err(|_| ToolError::new(ErrorCode::NoPermission, "The resolved file is outside the project."))?
        .to_string_lossy()
        .replace('\\', "/");
    let app_relative = actual.strip_prefix("app/");
    if target_path_allowed(&actual, targets) || app_relative.is_some_and(|path| target_path_allowed(path, targets)) {
        Ok(())
    } else {
        Err(ToolError::new(ErrorCode::NoPermission, format!("The resolved file for {rel} is outside this task's declared target paths.")))
    }
}

fn selected_worker_backend<'a>(config: &'a crate::AiConfig, task: &Task) -> Option<&'a BackendEntry> {
    let assigned = task.assigned_model.as_deref().and_then(|assigned| {
        config.get(assigned).filter(|entry| entry.config.enabled && entry.config.kind != BackendKind::AgentCli).or_else(|| {
            assigned.split_once(" / ").and_then(|(name, model)| {
                config.get(name).filter(|entry| entry.config.enabled && entry.config.model == model && entry.config.kind != BackendKind::AgentCli)
            })
        })
    });
    let role = match task.role {
        Role::Architect => crate::Role::Lead,
        Role::Analyst => crate::Role::Worker,
        Role::Builder => crate::Role::Builder,
        Role::Verifier => crate::Role::Reviewer,
    };
    assigned.or_else(|| config.backend_for(role).filter(|entry| entry.config.kind != BackendKind::AgentCli))
}

fn role_instructions(role: Role, goal: &str) -> String {
    let prompt = match role {
        Role::Architect => "Planner: split only the assigned bounded task into safe, testable work; request replan rather than broaden scope.",
        Role::Analyst => "Analyst: inspect allowed inputs and return concise, source-cited findings; do not implement code.",
        Role::Builder => "Builder: make only the assigned change within target paths and return changed files plus checks.",
        Role::Verifier => "Verifier: independently check the assigned result against its acceptance criteria and report evidence.",
    };
    format!("{prompt}\nMission goal: {}", bounded(goal, super::MAX_TEXT_BYTES / 2))
}

fn check_mission_id(mission: &Mission, expected: &str) -> Result<(), ToolError> {
    if mission.id != expected {
        return Err(ToolError::invalid("The project contains a different orchestration mission."));
    }
    Ok(())
}

fn check_mission_task_attempt(mission: &Mission, mission_id: &str, task_id: &str, attempt: u8) -> Result<(), super::OrchestratorError> {
    if mission.id != mission_id {
        return Err(super::OrchestratorError::Invalid("worker mission changed".into()));
    }
    let task = mission.tasks.iter().find(|task| task.id == task_id).ok_or_else(|| super::OrchestratorError::NotFound(task_id.to_string()))?;
    if task.status != TaskStatus::Running || task.attempts != attempt {
        return Err(super::OrchestratorError::InvalidTransition("worker attempt is no longer current".into()));
    }
    Ok(())
}

fn rollback_unstarted(root: &Path, mission_id: &str, task_id: &str, attempt: u8) -> Result<(), ToolError> {
    super::update_mission(root, |mission| {
        check_mission_task_attempt(mission, mission_id, task_id, attempt)?;
        let task = mission.tasks.iter_mut().find(|task| task.id == task_id).ok_or_else(|| super::OrchestratorError::NotFound(task_id.to_string()))?;
        task.status = TaskStatus::Pending;
        task.attempts = task.attempts.saturating_sub(1);
        task.reserved_model_turns = 0;
        task.reserved_tokens = 0;
        mission.status = super::Status::Ready;
        Ok(())
    })
    .map(|_| ())
    .map_err(orchestrator_error)
}

fn worker_root(root: &Path, mission_id: &str) -> PathBuf {
    root.join(".craft").join("orchestrator").join("workers").join(safe_component(mission_id))
}
fn worker_paths(root: &Path, mission_id: &str, task_id: &str, attempt: u8) -> Result<(PathBuf, PathBuf, PathBuf), ToolError> {
    let dir = worker_root(root, mission_id).join(safe_component(task_id)).join(format!("attempt-{attempt}"));
    let transcript = dir.join("transcript.json");
    let result = dir.join("result.json");
    Ok((dir, transcript, result))
}
fn relative_to(root: &Path, path: &Path) -> Result<String, ToolError> {
    path.strip_prefix(root)
        .map(|relative| relative.to_string_lossy().replace('\\', "/"))
        .map_err(|_| ToolError::new(ErrorCode::NoPermission, "The worker artifact path escaped the project."))
}
fn path_belongs_to(relative: &str, root: &Path) -> bool {
    Path::new(relative).components().all(|component| matches!(component, std::path::Component::Normal(_))) && root.join(relative).starts_with(root)
}
fn ensure_project_dir(root: &Path, path: &Path) -> Result<(), ToolError> {
    let root = root.canonicalize().map_err(|error| ToolError::io(root.display(), error))?;
    let mut ancestor = path;
    while !ancestor.exists() {
        ancestor = ancestor.parent().ok_or_else(|| ToolError::invalid("Worker storage has no existing project parent."))?;
    }
    let canonical_ancestor = ancestor.canonicalize().map_err(|error| ToolError::io(ancestor.display(), error))?;
    if !canonical_ancestor.starts_with(&root) {
        return Err(ToolError::new(ErrorCode::NoPermission, "Worker storage resolves outside the project."));
    }
    fs::create_dir_all(path).map_err(|error| ToolError::io(path.display(), error))?;
    let canonical = path.canonicalize().map_err(|error| ToolError::io(path.display(), error))?;
    if !canonical.starts_with(&root) {
        return Err(ToolError::new(ErrorCode::NoPermission, "Worker storage resolves outside the project."));
    }
    Ok(())
}
fn acquire_lease(path: &Path) -> Result<File, ToolError> {
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path).map_err(|error| ToolError::io(path.display(), error))?;
    file.try_lock()
        .map_err(|error| ToolError::new(ErrorCode::NoPermission, format!("This worker attempt is already active in another app or MCP session: {error}")))?;
    Ok(file)
}
fn atomic_json(path: &Path, value: &impl Serialize) -> Result<(), ToolError> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|error| ToolError::internal(error.to_string()))?;
    let parent = path.parent().ok_or_else(|| ToolError::invalid("Worker artifact has no parent directory."))?;
    let temp = parent.join(format!("{}.tmp-{}", path.file_name().and_then(|name| name.to_str()).unwrap_or("worker"), std::process::id()));
    let mut output = File::create(&temp).map_err(|error| ToolError::io(temp.display(), error))?;
    output.write_all(&bytes).map_err(|error| ToolError::io(temp.display(), error))?;
    output.sync_all().map_err(|error| ToolError::io(temp.display(), error))?;
    drop(output);
    fs::rename(&temp, path).map_err(|error| ToolError::io(path.display(), error))?;
    if let Ok(directory) = File::open(parent) {
        let _ = directory.sync_all();
    }
    Ok(())
}
fn write_manifest(path: &Path, root: &Path, clean_room: bool, deep_mode: bool, snapshot: &WorkerSnapshot) -> Result<(), ToolError> {
    atomic_json(
        path,
        &WorkerManifest { schema_version: WORKER_SCHEMA, project_root: root.to_string_lossy().into_owned(), clean_room, deep_mode, snapshot: snapshot.clone() },
    )
}
fn persist_run(run: &mut WorkerRun, root: &Path) -> Result<(), ToolError> {
    run.snapshot.updated_unix_ms = timestamp_millis();
    let mission = super::load_mission(root).map_err(orchestrator_error)?;
    let path = worker_paths(root, &run.snapshot.mission_id, &run.snapshot.task_id, run.snapshot.attempt)?.0.join("worker.json");
    write_manifest(&path, root, mission.policy.clean_room, mission.policy.deep_mode, &run.snapshot)?;
    run.manifest_path = path;
    if matches!(run.snapshot.status, WorkerStatus::Completed | WorkerStatus::Failed) {
        atomic_json(&run.absolute_result_path, &run.snapshot)?;
    }
    Ok(())
}
fn load_attempt_manifest(root: &Path, mission_id: &str, task_id: &str, attempt: u8) -> Result<Option<WorkerManifest>, ToolError> {
    let path = worker_paths(root, mission_id, task_id, attempt)?.0.join("worker.json");
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(ToolError::io(path.display(), error)),
    };
    let manifest: WorkerManifest = serde_json::from_slice(&bytes).map_err(|error| ToolError::invalid(format!("The worker manifest is unreadable: {error}")))?;
    if manifest.schema_version != WORKER_SCHEMA {
        return Err(ToolError::invalid("Unsupported worker manifest version."));
    }
    Ok(Some(manifest))
}
fn validate_manifest(manifest: &WorkerManifest, root: &Path, mission: &Mission, task: &Task) -> Result<(), ToolError> {
    let (_, expected_transcript, expected_result) = worker_paths(root, &mission.id, &task.id, task.attempts)?;
    let (attempt_dir, _, _) = worker_paths(root, &mission.id, &task.id, task.attempts)?;
    let expected_transcript = relative_to(root, &expected_transcript)?;
    let expected_result = relative_to(root, &expected_result)?;
    let expected_qa_report = relative_to(root, &attempt_dir.join("qa-report.json"))?;
    if manifest.project_root != root.to_string_lossy()
        || manifest.snapshot.mission_id != mission.id
        || manifest.snapshot.task_id != task.id
        || manifest.snapshot.attempt != task.attempts
        || manifest.snapshot.role != task.role
        || manifest.snapshot.target_paths != task.target_paths
        || manifest.clean_room != mission.policy.clean_room
        || manifest.deep_mode != mission.policy.deep_mode
        || Path::new(&manifest.snapshot.transcript_path) != Path::new(&expected_transcript)
        || Path::new(&manifest.snapshot.result_path) != Path::new(&expected_result)
        || manifest.snapshot.qa_report_path.as_deref().is_some_and(|saved| Path::new(saved) != Path::new(&expected_qa_report))
        || !path_belongs_to(&manifest.snapshot.transcript_path, root)
        || !path_belongs_to(&manifest.snapshot.result_path, root)
        || manifest.snapshot.status_detail.len() > MAX_EVENT_BYTES
        || manifest.snapshot.output.len() > MAX_OUTPUT_BYTES
        || manifest.snapshot.attempt == 0
        || (manifest.snapshot.status == WorkerStatus::WaitingConsent) != manifest.snapshot.pending_consent.is_some()
    {
        return Err(ToolError::invalid("The saved worker attempt no longer matches its mission, task, attempt, mode, or declared targets."));
    }
    Ok(())
}

fn read_qa_report(root: &Path, mission: &Mission, task: &Task, snapshot: &WorkerSnapshot) -> Result<super::qa::QaReport, ToolError> {
    let (attempt_dir, _, _) = worker_paths(root, &mission.id, &task.id, task.attempts)?;
    let path = attempt_dir.join("qa-report.json");
    let expected_relative = relative_to(root, &path)?;
    if snapshot.qa_report_path.as_deref() != Some(expected_relative.as_str()) {
        return Err(ToolError::invalid("The saved QA report path does not match this worker attempt."));
    }
    let metadata = fs::symlink_metadata(&path).map_err(|error| ToolError::io(path.display(), error))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() > MAX_QA_REPORT_BYTES {
        return Err(ToolError::new(ErrorCode::NoPermission, "The QA report is not a bounded regular file for this attempt."));
    }
    let bytes = fs::read(&path).map_err(|error| ToolError::io(path.display(), error))?;
    serde_json::from_slice(&bytes).map_err(|error| ToolError::invalid(format!("The persisted QA report is unreadable: {error}")))
}

fn validate_qa_report_for_result(root: &Path, mission: &Mission, task: &Task, snapshot: &WorkerSnapshot) -> Result<super::qa::QaReport, ToolError> {
    if task.role != Role::Verifier
        || task.status != TaskStatus::Running
        || task.attempts == 0
        || task.attempts != snapshot.attempt
        || snapshot.role != Role::Verifier
        || snapshot.mission_id != mission.id
        || snapshot.task_id != task.id
        || snapshot.target_paths != task.target_paths
    {
        return Err(ToolError::invalid("QA evidence does not match the active Verifier task and worker attempt."));
    }
    let report = read_qa_report(root, mission, task, snapshot)?;
    let manifest = Path::new(&report.manifest_path);
    let manifest_parent = manifest.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new(""));
    let lock_path = manifest_parent.join("Cargo.lock").to_string_lossy().replace('\\', "/");
    let fingerprint = report.input_fingerprint.as_ref().ok_or_else(|| ToolError::invalid("The QA report has no declared-input fingerprint."))?;
    if report.schema_version != 1
        || report.mission_id != mission.id
        || report.task_id != task.id
        || report.attempt != task.attempts
        || report.target_paths != task.target_paths
        || report.recipe != "cargo_test_workspace_locked_offline"
        || report.status != super::qa::QaStatus::Passed
        || report.exit_code != Some(0)
        || manifest.file_name().and_then(|name| name.to_str()) != Some("Cargo.toml")
        || !target_path_allowed(&report.manifest_path, &task.target_paths)
        || !target_path_allowed(&lock_path, &task.target_paths)
        || report.network != "unshared network namespace"
        || report.filesystem != "declared source snapshot read-only; bounded temporary storage writable"
    {
        return Err(ToolError::invalid("The QA report is not a passing fixed-recipe report for this mission, task, attempt, and declared scope."));
    }
    let current = super::qa::fingerprint_declared(root, &task.target_paths)?;
    if &current != fingerprint {
        return Err(ToolError::invalid("Declared project inputs changed after QA; run the fixed QA recipe again on this attempt before recording a pass."));
    }
    Ok(report)
}

fn hydrate_qa_snapshot(root: &Path, snapshot: &mut WorkerSnapshot) -> Result<(), ToolError> {
    let (attempt_dir, _, _) = worker_paths(root, &snapshot.mission_id, &snapshot.task_id, snapshot.attempt)?;
    snapshot.qa_report_path = Some(relative_to(root, &attempt_dir.join("qa-report.json"))?);
    snapshot.qa_status = None;
    snapshot.qa_fingerprint = None;
    let Ok(metadata) = fs::symlink_metadata(attempt_dir.join("qa-report.json")) else { return Ok(()) };
    if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() > MAX_QA_REPORT_BYTES {
        return Ok(());
    }
    let bytes = fs::read(attempt_dir.join("qa-report.json")).map_err(|error| ToolError::io(attempt_dir.display(), error))?;
    let Ok(report) = serde_json::from_slice::<super::qa::QaReport>(&bytes) else { return Ok(()) };
    if report.mission_id == snapshot.mission_id
        && report.task_id == snapshot.task_id
        && report.attempt == snapshot.attempt
        && report.target_paths == snapshot.target_paths
    {
        snapshot.qa_status = Some(report.status);
        snapshot.qa_fingerprint = report.input_fingerprint;
    }
    Ok(())
}

fn read_snapshots(root: &Path, mission_id: &str) -> Result<Vec<WorkerSnapshot>, ToolError> {
    let base = worker_root(root, mission_id);
    let mut out = Vec::new();
    let tasks = match fs::read_dir(&base) {
        Ok(tasks) => tasks,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(error) => return Err(ToolError::io(base.display(), error)),
    };
    for task_entry in tasks.flatten() {
        let attempts = match fs::read_dir(task_entry.path()) {
            Ok(attempts) => attempts,
            Err(_) => continue,
        };
        for attempt_entry in attempts.flatten() {
            let path = attempt_entry.path().join("worker.json");
            let Ok(bytes) = fs::read(&path) else { continue };
            let Ok(manifest) = serde_json::from_slice::<WorkerManifest>(&bytes) else { continue };
            if manifest.schema_version == WORKER_SCHEMA && manifest.snapshot.mission_id == mission_id {
                let mut snapshot = manifest.snapshot;
                let _ = hydrate_qa_snapshot(root, &mut snapshot);
                out.push(snapshot);
            }
        }
    }
    Ok(out)
}
fn blocked_snapshot(root: &Path, mission: &Mission, task: &Task) -> WorkerSnapshot {
    let (_, transcript, result) = worker_paths(root, &mission.id, &task.id, task.attempts)
        .unwrap_or_else(|_| (root.to_path_buf(), root.join("missing-transcript"), root.join("missing-result")));
    WorkerSnapshot {
        mission_id: mission.id.clone(),
        task_id: task.id.clone(),
        attempt: task.attempts,
        role: task.role,
        status: WorkerStatus::RecoveryBlocked,
        status_detail: "No matching worker record was found; automatic restart was refused.".into(),
        backend: task.assigned_model.clone().unwrap_or_default(),
        output: String::new(),
        active_tool: None,
        pending_consent: None,
        target_paths: task.target_paths.clone(),
        transcript_path: relative_to(root, &transcript).unwrap_or_default(),
        result_path: relative_to(root, &result).unwrap_or_default(),
        qa_report_path: worker_paths(root, &mission.id, &task.id, task.attempts)
            .ok()
            .and_then(|(dir, _, _)| relative_to(root, &dir.join("qa-report.json")).ok()),
        qa_status: None,
        qa_fingerprint: None,
        updated_unix_ms: timestamp_millis(),
    }
}
fn job_key(root: &Path, mission_id: &str, task_id: &str) -> String {
    format!("{}\0{}\0{}", root.display(), safe_component(mission_id), safe_component(task_id))
}
fn orchestrator_error(error: super::OrchestratorError) -> ToolError {
    ToolError::invalid(error.to_string())
}
fn safe_component(value: &str) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in value.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let clean: String = value.chars().take(48).map(|ch| if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' { ch } else { '_' }).collect();
    format!("{}-{hash:016x}", if clean.is_empty() { "item" } else { &clean })
}
fn target_path_allowed(path: &str, targets: &[String]) -> bool {
    if super::validate_target_path(path).is_err() {
        return false;
    }
    targets.iter().any(|target| {
        let directory = target.ends_with('/');
        let target = target.trim_end_matches('/');
        path == target || directory && path.starts_with(&format!("{target}/"))
    })
}
fn resolve_worker_path(root: &Path, rel: &str, for_write: bool) -> Result<PathBuf, ToolError> {
    super::validate_target_path(rel).map_err(|error| ToolError::invalid(error.to_string()))?;
    let workspace = Workspace::open(root)?;
    let root = root.canonicalize().map_err(|error| ToolError::io(root.display(), error))?;
    let root_path = root.join(rel);
    let app_path = workspace.app_dir().join(rel);
    let starts_with_app = rel.split('/').next() == Some("app");
    let path = if workspace.manifest.app_in_root || root_path.exists() || starts_with_app {
        root_path
    } else {
        let app_parent = app_path.parent().is_some_and(Path::is_dir);
        let root_parent = root_path.parent().is_some_and(Path::is_dir);
        if app_path.exists() || for_write && app_parent && !root_parent { app_path } else { root_path }
    };
    let mut ancestor = path.as_path();
    while !ancestor.exists() {
        ancestor = ancestor.parent().ok_or_else(|| ToolError::invalid("The target path has no existing project parent."))?;
    }
    let canonical_ancestor = ancestor.canonicalize().map_err(|error| ToolError::io(ancestor.display(), error))?;
    if !canonical_ancestor.starts_with(&root) {
        return Err(ToolError::new(ErrorCode::NoPermission, "The target resolves outside the project."));
    }
    let resolved = if path.exists() {
        path.canonicalize().map_err(|error| ToolError::io(path.display(), error))?
    } else {
        canonical_ancestor.join(path.strip_prefix(ancestor).unwrap_or(Path::new("")))
    };
    if !resolved.starts_with(&root) {
        return Err(ToolError::new(ErrorCode::NoPermission, "The target resolves outside the project."));
    }
    Ok(resolved)
}

#[derive(Debug, Serialize, Deserialize)]
struct CheckpointRecord {
    id: String,
    task_id: String,
    path: String,
    created_unix_ms: u128,
    existed: bool,
}
static CHECKPOINT_SEQUENCE: AtomicU64 = AtomicU64::new(0);
fn checkpoints_dir(root: &Path, mission_id: &str) -> PathBuf {
    root.join(".craft").join("orchestrator").join("checkpoints").join(safe_component(mission_id))
}
fn create_checkpoint(root: &Path, mission_id: &str, task_id: &str, path: &Path) -> Result<String, ToolError> {
    let root = root.canonicalize().map_err(|error| ToolError::io(root.display(), error))?;
    let path = path
        .canonicalize()
        .or_else(|error| if error.kind() == std::io::ErrorKind::NotFound { Ok(path.to_path_buf()) } else { Err(error) })
        .map_err(|error| ToolError::io(path.display(), error))?;
    let rel = path
        .strip_prefix(&root)
        .map_err(|_| ToolError::new(ErrorCode::NoPermission, "The checkpoint target is outside the project."))?
        .to_string_lossy()
        .replace('\\', "/");
    super::validate_target_path(&rel).map_err(|error| ToolError::invalid(error.to_string()))?;
    let base = checkpoints_dir(&root, mission_id).join(safe_component(task_id));
    if fs::read_dir(&base).map(|entries| entries.count()).unwrap_or(0) >= 256 {
        return Err(ToolError::new(ErrorCode::OverLimit, "This task has reached its 256-write checkpoint limit."));
    }
    let created_unix_ms = timestamp_millis();
    let id = format!("{:x}-{:x}", created_unix_ms, CHECKPOINT_SEQUENCE.fetch_add(1, Ordering::Relaxed));
    let dir = base.join(&id);
    ensure_project_dir(&root, &dir)?;
    let existed = path.is_file();
    if existed {
        let size = fs::metadata(&path).map_err(|error| ToolError::io(path.display(), error))?.len();
        if size > MAX_CHECKPOINTED_BYTES {
            let _ = fs::remove_dir_all(&dir);
            return Err(ToolError::new(ErrorCode::OverLimit, "The pre-write file is larger than the 16 MiB checkpoint limit."));
        }
        let backup = dir.join("original.bin");
        let bytes = fs::read(&path).map_err(|error| ToolError::io(path.display(), error))?;
        let mut output = File::create(&backup).map_err(|error| ToolError::io(backup.display(), error))?;
        output.write_all(&bytes).map_err(|error| ToolError::io(backup.display(), error))?;
        output.sync_all().map_err(|error| ToolError::io(backup.display(), error))?;
    }
    let record = CheckpointRecord { id: id.clone(), task_id: task_id.into(), path: rel, created_unix_ms, existed };
    atomic_json(&dir.join("checkpoint.json"), &record)?;
    Ok(id)
}
fn timestamp_millis() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|duration| duration.as_millis()).unwrap_or_default()
}
fn append_bounded(output: &mut String, chunk: &str, max_bytes: usize) {
    let remaining = max_bytes.saturating_sub(output.len());
    if remaining == 0 {
        return;
    }
    let accepted =
        chunk.char_indices().take_while(|(offset, _)| *offset < remaining).map(|(offset, character)| offset + character.len_utf8()).last().unwrap_or(0);
    output.push_str(&chunk[..accepted]);
}
fn bounded(text: &str, max_bytes: usize) -> String {
    let end = text.char_indices().take_while(|(offset, _)| *offset < max_bytes).map(|(offset, character)| offset + character.len_utf8()).last().unwrap_or(0);
    text[..end].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_storage_components_and_relations_are_safe() {
        assert_ne!(safe_component("../same"), safe_component("same"));
        assert!(path_belongs_to(".craft/orchestrator/workers/mission/task/transcript.json", Path::new("/tmp/project")));
        assert!(!path_belongs_to("../outside", Path::new("/tmp/project")));
    }

    #[test]
    fn target_writes_require_explicit_file_or_directory_scope() {
        assert!(target_path_allowed("src/main.rs", &["src/main.rs".into()]));
        assert!(target_path_allowed("src/main.rs", &["src/".into()]));
        assert!(!target_path_allowed("src/main.rs", &["src".into()]));
        assert!(!target_path_allowed("../outside", &["src/".into()]));
    }

    #[test]
    fn resolved_path_scope_rejects_symlink_escape_from_declared_targets() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = Workspace::create(temp.path(), "scope fixture", "path scope", craft_anything_engine::workspace::TargetRef::None).unwrap();
        fs::create_dir_all(workspace.app_dir().join("src")).unwrap();
        fs::write(workspace.app_dir().join("src/lib.rs"), "pub fn value() -> u8 { 1 }\n").unwrap();
        fs::write(workspace.app_dir().join("README.md"), "outside declared target\n").unwrap();
        assert!(ensure_resolved_path_in_scope(&workspace.root, "src/lib.rs", &["src/".into()]).is_ok());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(workspace.app_dir().join("README.md"), workspace.app_dir().join("src/escape.md")).unwrap();
            assert!(ensure_resolved_path_in_scope(&workspace.root, "src/escape.md", &["src/".into()]).is_err());
        }
    }

    #[test]
    fn verifier_pass_requires_current_attempt_bound_qa_fingerprint() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = Workspace::create(temp.path(), "qa validator fixture", "attempt-bound QA", craft_anything_engine::workspace::TargetRef::None).unwrap();
        fs::create_dir_all(workspace.app_dir().join("src")).unwrap();
        fs::write(workspace.app_dir().join("Cargo.toml"), "[package]\nname = \"qa-fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(workspace.app_dir().join("Cargo.lock"), "version = 4\n\n[[package]]\nname = \"qa-fixture\"\nversion = \"0.1.0\"\n").unwrap();
        fs::write(workspace.app_dir().join("src/lib.rs"), "pub fn value() -> u8 { 1 }\n").unwrap();
        let targets = vec!["app/".into()];
        let mut mission = Mission::new("m".into(), "verify project".into(), super::super::Policy::default()).unwrap();
        let task = Task {
            id: "verify".into(),
            title: "verify".into(),
            spec: "run declared Cargo tests".into(),
            role: Role::Verifier,
            assigned_model: None,
            target_paths: targets.clone(),
            depends_on: vec![],
            status: TaskStatus::Running,
            attempts: 1,
            last_check_failure: None,
            identical_check_failures: 0,
            model_turns_used: 0,
            tokens_used: 0,
            token_usage_unknown: false,
            reserved_model_turns: 1,
            reserved_tokens: 10,
        };
        mission.tasks.push(task.clone());
        let fingerprint = super::super::qa::fingerprint_declared(&workspace.root, &targets).unwrap();
        let (attempt_dir, transcript, result) = worker_paths(&workspace.root, "m", "verify", 1).unwrap();
        let snapshot = WorkerSnapshot {
            mission_id: "m".into(),
            task_id: "verify".into(),
            attempt: 1,
            role: Role::Verifier,
            status: WorkerStatus::Completed,
            status_detail: String::new(),
            backend: "local / verifier".into(),
            output: String::new(),
            active_tool: None,
            pending_consent: None,
            target_paths: targets.clone(),
            transcript_path: relative_to(&workspace.root, &transcript).unwrap(),
            result_path: relative_to(&workspace.root, &result).unwrap(),
            qa_report_path: Some(relative_to(&workspace.root, &attempt_dir.join("qa-report.json")).unwrap()),
            qa_status: Some(super::super::qa::QaStatus::Passed),
            qa_fingerprint: Some(fingerprint.clone()),
            updated_unix_ms: 1,
        };
        let report = super::super::qa::QaReport {
            schema_version: 1,
            mission_id: "m".into(),
            task_id: "verify".into(),
            attempt: 1,
            status: super::super::qa::QaStatus::Passed,
            recipe: "cargo_test_workspace_locked_offline".into(),
            manifest_path: "app/Cargo.toml".into(),
            target_paths: targets,
            input_fingerprint: Some(fingerprint),
            exit_code: Some(0),
            stdout: "test result: ok".into(),
            stderr: String::new(),
            output_truncated: false,
            duration_ms: 1,
            reason: None,
            network: "unshared network namespace".into(),
            filesystem: "declared source snapshot read-only; bounded temporary storage writable".into(),
        };
        ensure_project_dir(&workspace.root, &attempt_dir).unwrap();
        atomic_json(&attempt_dir.join("qa-report.json"), &report).unwrap();
        assert!(validate_qa_report_for_result(&workspace.root, &mission, &task, &snapshot).is_ok());
        fs::write(workspace.app_dir().join("src/lib.rs"), "pub fn value() -> u8 { 2 }\n").unwrap();
        assert!(validate_qa_report_for_result(&workspace.root, &mission, &task, &snapshot).is_err());
    }

    #[test]
    fn manifest_rejects_attempt_mode_or_target_changes() {
        let root = Path::new("/tmp/project");
        let mut mission = Mission::new("m".into(), "goal".into(), super::super::Policy::default()).unwrap();
        let task = Task {
            id: "t".into(),
            title: "task".into(),
            spec: "spec".into(),
            role: Role::Builder,
            assigned_model: None,
            target_paths: vec!["src/main.rs".into()],
            depends_on: vec![],
            status: TaskStatus::Running,
            attempts: 1,
            last_check_failure: None,
            identical_check_failures: 0,
            model_turns_used: 0,
            tokens_used: 0,
            token_usage_unknown: false,
            reserved_model_turns: 1,
            reserved_tokens: 10,
        };
        mission.tasks.push(task.clone());
        let (_, transcript, result) = worker_paths(root, "m", "t", 1).unwrap();
        let transcript_path = relative_to(root, &transcript).unwrap();
        let result_path = relative_to(root, &result).unwrap();
        let snapshot = WorkerSnapshot {
            mission_id: "m".into(),
            task_id: "t".into(),
            attempt: 1,
            role: Role::Builder,
            status: WorkerStatus::Interrupted,
            status_detail: String::new(),
            backend: "local / model".into(),
            output: String::new(),
            active_tool: None,
            pending_consent: None,
            target_paths: task.target_paths.clone(),
            transcript_path,
            result_path,
            qa_report_path: Some(relative_to(root, &worker_paths(root, "m", "t", 1).unwrap().0.join("qa-report.json")).unwrap()),
            qa_status: None,
            qa_fingerprint: None,
            updated_unix_ms: 1,
        };
        let mut manifest = WorkerManifest {
            schema_version: WORKER_SCHEMA,
            project_root: root.to_string_lossy().into_owned(),
            clean_room: mission.policy.clean_room,
            deep_mode: mission.policy.deep_mode,
            snapshot,
        };
        assert!(validate_manifest(&manifest, root, &mission, &task).is_ok(), "a matching worker attempt can resume");

        manifest.snapshot.attempt = 2;
        assert!(validate_manifest(&manifest, root, &mission, &task).is_err(), "a changed attempt cannot resume");
        manifest.snapshot.attempt = 1;

        manifest.deep_mode = !manifest.deep_mode;
        assert!(validate_manifest(&manifest, root, &mission, &task).is_err(), "a changed mode cannot resume");
        manifest.deep_mode = mission.policy.deep_mode;

        manifest.snapshot.target_paths = vec!["src/other.rs".into()];
        assert!(validate_manifest(&manifest, root, &mission, &task).is_err(), "changed target paths cannot resume");
    }
}
