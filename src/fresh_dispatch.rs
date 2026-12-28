use craft_anything_ai::{
    cli_agents::{
        acp::{acp_args, key_auth_method, Approver},
        adapter_for, program_of, Access, Builder, CliSpec,
    },
    AgentEvent, AiHub, BackendConfig, BackendEntry, BackendKind, BackendOptions, Conversation,
};
use craft_anything_engine::{
    CallOptions, Caller, CancelToken, Consent, Engine, Progress, ToolOutput,
};
use craft_anything_platform::process::Process;
use serde_json::{json, Value};
use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::fs::File;
use std::{
    fs,
    path::{Component, Path, PathBuf},
    sync::{
        mpsc::{self, Receiver, SyncSender},
        Arc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MAX_PACKET_BYTES: usize = 64 * 1024;
const MAX_TEXT_BYTES: usize = 128 * 1024;
const MAX_STATUS_BYTES: usize = 2048;
const MAX_UI_EVENTS: usize = 512;
const MAX_PENDING_TOOLS: usize = 128;
const MAX_CHANGED_FILES: usize = 128;
const APPROVAL_POLL: Duration = Duration::from_millis(100);

pub type SessionFactory = Arc<dyn Fn(CliSpec, Approver) -> Box<dyn Conversation> + Send + Sync>;

pub struct DispatchRequest {
    pub project: PathBuf,
    pub backend: BackendEntry,
    pub objective: String,
    pub scope: Vec<String>,
    pub acceptance_criteria: Vec<String>,
}

pub enum DispatchEvent {
    Status(String),
    Prepared {
        task_id: String,
        worktree: PathBuf,
        packet: PathBuf,
    },
    AssistantText(String),
    HandoffReady {
        handoff: crate::project_memory::TypedHandoff,
        persisted: bool,
        persistence_error: Option<String>,
    },
    ApprovalNeeded {
        tool: String,
        input: Value,
        reply: SyncSender<bool>,
    },
    Finished {
        task_id: String,
        worktree: PathBuf,
        success: bool,
        cancelled: bool,
        answer: String,
        detail: Option<String>,
    },
}

struct PendingToolCall {
    tool: String,
    command: String,
}

pub struct DispatchHandle {
    pub events: Receiver<DispatchEvent>,
    cancel: CancelToken,
}

impl DispatchHandle {
    pub fn cancel(&self) {
        self.cancel.cancel();
    }
}

pub fn candidates(hub: &AiHub) -> Vec<BackendEntry> {
    hub.config()
        .backends
        .into_iter()
        .filter(is_candidate)
        .collect()
}

pub fn is_candidate(entry: &BackendEntry) -> bool {
    if !entry.config.enabled
        || entry.config.kind != BackendKind::AgentCli
        || entry.config.ssh_host.as_deref().is_some_and(|host| !host.trim().is_empty())
        || entry.options.acp == Some(false)
        || acp_args(&entry.config.model).is_none()
        // The existing builder factory cannot access AiHub's OS-keychain value for ACP host-auth.
        || key_auth_method(&entry.config.model).is_some()
    {
        return false;
    }
    adapter_for(&entry.config.model)
        .validate_access(Access::CleanRoomBuild)
        .is_ok()
}

pub fn lines(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

pub fn validate_request(request: &DispatchRequest) -> Result<Vec<PathBuf>, String> {
    if request.objective.trim().is_empty() || request.objective.len() > 4096 {
        return Err("Enter an objective between 1 and 4,096 bytes.".into());
    }
    if request.scope.is_empty() || request.scope.len() > 128 {
        return Err("Scope needs 1–128 relative paths.".into());
    }
    if request.acceptance_criteria.is_empty() || request.acceptance_criteria.len() > 128 {
        return Err("Acceptance criteria need 1–128 non-empty lines.".into());
    }
    if request
        .acceptance_criteria
        .iter()
        .any(|line| line.trim().is_empty() || line.len() > 4096)
    {
        return Err("Each acceptance criterion must be non-empty and at most 4,096 bytes.".into());
    }
    if !is_candidate(&request.backend) {
        return Err(
            "Choose an enabled local ACP agent that supports clean-room builder access.".into(),
        );
    }
    if request.backend.config.model == "devin" {
        return Err("This launcher cannot pass the host-held ACP key; sign in through another supported local ACP CLI.".into());
    }
    let mut scope = Vec::with_capacity(request.scope.len());
    for item in &request.scope {
        if item.len() > 4096 || item.trim().is_empty() {
            return Err("Each scope path must be non-empty and at most 4,096 bytes.".into());
        }
        let path = Path::new(item.trim());
        if path.is_absolute()
            || item.contains('\\')
            || item.contains(':')
            || item.chars().any(char::is_control)
            || path
                .components()
                .any(|component| !matches!(component, Component::Normal(_)))
        {
            return Err(format!(
                "Scope path must be a safe project-relative path: {item}"
            ));
        }
        scope.push(path.to_path_buf());
    }
    Ok(scope)
}

pub fn start(
    engine: Arc<Engine>,
    session_factory: SessionFactory,
    request: DispatchRequest,
) -> Result<DispatchHandle, String> {
    let scope_paths = validate_request(&request)?;
    let (tx, events) = mpsc::channel();
    let cancel = CancelToken::default();
    let worker_cancel = cancel.clone();
    thread::Builder::new()
        .name("keimkern-fresh-dispatch".into())
        .spawn(move || {
            run(
                engine,
                session_factory,
                request,
                scope_paths,
                worker_cancel,
                tx,
            )
        })
        .map_err(|error| format!("Could not start fresh dispatch worker: {error}"))?;
    Ok(DispatchHandle { events, cancel })
}

fn run(
    engine: Arc<Engine>,
    session_factory: SessionFactory,
    request: DispatchRequest,
    scope_paths: Vec<PathBuf>,
    cancel: CancelToken,
    tx: mpsc::Sender<DispatchEvent>,
) {
    let task_id = new_task_id();
    let status = |message: String| {
        let _ = tx.send(DispatchEvent::Status(bound_text(
            &message,
            MAX_STATUS_BYTES,
        )));
    };
    status("Checking the project and preparing a detached worktree…".into());
    if cancel.is_cancelled() {
        send_finished(
            &tx,
            &task_id,
            None,
            false,
            true,
            String::new(),
            Some("Cancelled before preparation.".into()),
        );
        return;
    }

    let project = match request.project.canonicalize() {
        Ok(project) => project,
        Err(error) => {
            send_finished(
                &tx,
                &task_id,
                None,
                false,
                false,
                String::new(),
                Some(format!("Project path could not be opened: {error}")),
            );
            return;
        }
    };
    let project_identity = match project_identity_token(&project) {
        Ok(identity) => identity,
        Err(error) => {
            send_finished(
                &tx,
                &task_id,
                None,
                false,
                false,
                String::new(),
                Some(error),
            );
            return;
        }
    };
    let base_commit = match git_text(&project, &["rev-parse", "HEAD"]) {
        Ok(commit) => commit,
        Err(error) => {
            send_finished(
                &tx,
                &task_id,
                None,
                false,
                false,
                String::new(),
                Some(error),
            );
            return;
        }
    };
    if let Err(error) = ensure_project_identity(&project, &project_identity, "after reading HEAD") {
        send_finished(
            &tx,
            &task_id,
            None,
            false,
            false,
            String::new(),
            Some(error),
        );
        return;
    }
    let Some(project_text) = project.to_str() else {
        send_finished(
            &tx,
            &task_id,
            None,
            false,
            false,
            String::new(),
            Some("Project path is not representable as Unicode.".into()),
        );
        return;
    };

    let scope_text: Vec<String> = request
        .scope
        .iter()
        .map(|path| path.trim().to_owned())
        .collect();
    let packet = json!({
        "objective": request.objective.trim(),
        "base_commit": base_commit.clone(),
        "isolated_workspace": "A detached disposable Git worktree; the original branch remains unchanged.",
        "integration_owner": "The user reviews and integrates results. This launcher does not commit, push, merge, tag, or release.",
        "scope": scope_text.clone(),
        "acceptance_criteria": request.acceptance_criteria.clone(),
        "completion_handoff": {
            "fields": ["goal", "constraints", "changed_files", "verified_checks", "open_blocker", "next_action"],
            "evidence_policy": "The host derives changed_files from git. verified_checks require completed ACP check-tool evidence with an explicit success marker; assistant prose is never verification evidence."
        },
        "allowed_tools": [
            "Direct ACP Read/Write requests are allowed only for declared scope paths inside the worktree.",
            "ACP shell, network, and other requests require one-time user approval with the exact request shown.",
            "Clean-room MCP is started without a project path; it is not an OS sandbox."
        ],
        "clean_or_accounted_for_start": true,
        "preserve_uncommitted_output": true
    });
    let packet_size = serde_json::to_vec(&packet)
        .map(|bytes| bytes.len())
        .unwrap_or(usize::MAX);
    if packet_size > MAX_PACKET_BYTES {
        send_finished(
            &tx,
            &task_id,
            None,
            false,
            false,
            String::new(),
            Some("Task packet exceeds 64 KiB.".into()),
        );
        return;
    }
    let progress_tx = tx.clone();
    let progress = move |progress: Progress| {
        let _ = progress_tx.send(DispatchEvent::Status(bound_text(
            &progress.message,
            MAX_STATUS_BYTES,
        )));
    };
    let call = CallOptions::new(Caller::Ui)
        .with_consent(Consent::Granted)
        .with_cancel(cancel.clone())
        .with_progress(&progress);
    if let Err(error) = ensure_project_identity(&project, &project_identity, "before preparation") {
        send_finished(
            &tx,
            &task_id,
            None,
            false,
            false,
            String::new(),
            Some(error),
        );
        return;
    }
    let prepared = engine.call(
        "project_dispatch_prepare",
        json!({
            "project": project_text,
            "task_id": task_id.clone(),
            "base_commit": base_commit.clone(),
            "packet": packet.clone(),
            "project_identity": project_identity.clone()
        }),
        call,
    );
    let value = match prepared {
        Ok(ToolOutput::Value(value)) => value,
        Ok(_) => {
            send_finished(
                &tx,
                &task_id,
                None,
                false,
                false,
                String::new(),
                Some("Worktree preparation returned an unexpected result.".into()),
            );
            return;
        }
        Err(error) => {
            send_finished(
                &tx,
                &task_id,
                None,
                false,
                cancel.is_cancelled(),
                String::new(),
                Some(error.message),
            );
            return;
        }
    };
    let worktree = value
        .get("worktree")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let packet_file = value
        .get("packet")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let worktree_identity = value
        .get("worktree_identity")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let (Some(worktree), Some(packet_file), Some(worktree_identity)) =
        (worktree, packet_file, worktree_identity)
    else {
        send_finished(
            &tx,
            &task_id,
            None,
            false,
            false,
            String::new(),
            Some("Prepared worktree response omitted its registered paths.".into()),
        );
        return;
    };
    if let Err(error) = ensure_project_identity(&project, &project_identity, "after preparation") {
        send_finished(
            &tx,
            &task_id,
            Some(worktree),
            false,
            false,
            String::new(),
            Some(format!(
                "{error} Any prepared worktree is preserved for review."
            )),
        );
        return;
    }
    if cancel.is_cancelled() {
        send_finished(
            &tx,
            &task_id,
            Some(worktree),
            false,
            true,
            String::new(),
            Some("Cancelled after worktree preparation; the worktree is preserved.".into()),
        );
        return;
    }
    let pinned_worktree = match pin_worktree(&worktree, &worktree_identity) {
        Ok(pin) => pin,
        Err(error) => {
            send_finished(
                &tx,
                &task_id,
                Some(worktree),
                false,
                false,
                String::new(),
                Some(error),
            );
            return;
        }
    };
    if tx
        .send(DispatchEvent::Prepared {
            task_id: task_id.clone(),
            worktree: worktree.clone(),
            packet: packet_file,
        })
        .is_err()
    {
        send_finished(
            &tx,
            &task_id,
            Some(worktree),
            false,
            true,
            String::new(),
            Some("Dispatch UI closed; the prepared worktree is preserved.".into()),
        );
        return;
    }

    if let Err(error) = program_of(&request.backend.config, &request.backend.options) {
        send_finished(
            &tx,
            &task_id,
            Some(worktree),
            false,
            false,
            String::new(),
            Some(error.message),
        );
        return;
    }
    let inbox = match create_inbox(&worktree, &task_id) {
        Ok(path) => path,
        Err(error) => {
            send_finished(
                &tx,
                &task_id,
                Some(worktree),
                false,
                false,
                String::new(),
                Some(error),
            );
            return;
        }
    };
    let preamble = format!(
        "You are a fresh coding session working in the detached task worktree. No earlier agent conversation may be resumed. Use only the task packet's declared scope. Direct ACP file reads/writes outside that scope are denied. Shell, network, and other ACP requests are shown to the user for one-time approval; a Git worktree is not an OS sandbox. Do not commit, push, merge, tag, or release. The host will create the final typed handoff from repository state and tool evidence; do not claim a check passed unless its completed tool output explicitly demonstrates success.\n\nTask packet:\n{}",
        serde_json::to_string_pretty(&packet).unwrap_or_else(|_| "{}".into())
    );
    let approver = scoped_approver(worktree.clone(), scope_paths, cancel.clone(), tx.clone());
    let spec = fresh_cli_spec(
        request.backend.config,
        request.backend.options,
        pinned_worktree.spawn_cwd.clone(),
        inbox,
        preamble,
    );
    let mut conversation = invoke_session_factory(&session_factory, spec, approver);
    status("Starting a fresh Clean-room builder session in the detached worktree…".into());
    let prompt = format!(
        "Objective:\n{}\n\nDeclared scope:\n{}\n\nAcceptance criteria:\n{}\n\nWork only within this task's detached worktree. Do not commit, push, merge, tag, or release.",
        request.objective.trim(),
        scope_text
            .iter()
            .map(|s| format!("- {s}"))
            .collect::<Vec<_>>()
            .join("\n"),
        request
            .acceptance_criteria
            .iter()
            .map(|s| format!("- {s}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    conversation.send(&prompt);
    // ACP spawn is synchronous in send(); release the pin after it returns.
    drop(pinned_worktree);

    let mut answer = String::new();
    let mut pending_text = String::new();
    let mut detail = None;
    let mut success = false;
    let mut cancelled = false;
    let mut turn_done = false;
    let mut emitted_events = 0usize;
    let mut last_text_emit = Instant::now();
    let mut last_status_emit = Instant::now() - Duration::from_secs(1);
    let mut output_truncated = false;
    let mut pending_tool_calls = BTreeMap::<String, PendingToolCall>::new();
    let mut evidence_ledger = crate::repo_agent::EvidenceLedger::for_repo(&worktree);
    loop {
        if cancel.is_cancelled() {
            cancelled = true;
            conversation.stop();
            status("Cancellation requested; the task worktree will be kept for review.".into());
            let deadline = Instant::now() + Duration::from_secs(5);
            while conversation.is_busy() && Instant::now() < deadline {
                let events = conversation.poll();
                consume_events(
                    events,
                    &mut conversation,
                    &worktree,
                    &scope_text,
                    &mut pending_tool_calls,
                    &mut evidence_ledger,
                    &cancel,
                    &tx,
                    &mut answer,
                    &mut pending_text,
                    &mut detail,
                    &mut turn_done,
                    &mut emitted_events,
                    &mut last_text_emit,
                    &mut last_status_emit,
                    &mut output_truncated,
                );
                thread::sleep(Duration::from_millis(25));
            }
            break;
        }
        let events = conversation.poll();
        consume_events(
            events,
            &mut conversation,
            &worktree,
            &scope_text,
            &mut pending_tool_calls,
            &mut evidence_ledger,
            &cancel,
            &tx,
            &mut answer,
            &mut pending_text,
            &mut detail,
            &mut turn_done,
            &mut emitted_events,
            &mut last_text_emit,
            &mut last_status_emit,
            &mut output_truncated,
        );
        if turn_done || !conversation.is_busy() {
            success = turn_done && detail.is_none();
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    if !pending_text.is_empty() {
        let _ = tx.send(DispatchEvent::AssistantText(pending_text));
    }
    if cancelled && detail.is_none() {
        detail = Some("Task stopped; worktree preserved.".into());
    } else if !cancelled && !turn_done && detail.is_none() {
        detail = Some("ACP session ended without a final result.".into());
    }
    let handoff = build_handoff(
        &worktree,
        &task_id,
        &base_commit,
        request.objective.trim(),
        &scope_text,
        &request.acceptance_criteria,
        success,
        cancelled,
        detail.as_deref(),
        &mut evidence_ledger,
    );
    let (persisted, persistence_error) = match crate::project_memory::ProjectMemory::open(&project)
        .and_then(|memory| memory.save_handoff(handoff.clone()))
    {
        Ok(()) => (true, None),
        Err(error) => (
            false,
            Some(format!("Project-memory save failed: {error:?}")),
        ),
    };
    let _ = tx.send(DispatchEvent::HandoffReady {
        handoff,
        persisted,
        persistence_error,
    });
    send_finished(
        &tx,
        &task_id,
        Some(worktree),
        success,
        cancelled,
        answer,
        detail,
    );
}

fn fresh_cli_spec(
    config: BackendConfig,
    mut options: BackendOptions,
    worktree: PathBuf,
    inbox: PathBuf,
    preamble: String,
) -> CliSpec {
    options.acp = Some(true);
    let mut spec = CliSpec::new(config, options, false, Some(worktree));
    spec.builder = Some(Builder {
        investigation: None,
        inbox,
    });
    spec.resume = None;
    spec.deep = false;
    spec.preamble = Some(preamble);
    spec.key = None;
    spec
}

struct PinnedWorktree {
    #[cfg(target_os = "linux")]
    _directory: File,
    #[cfg(windows)]
    _directory: keimkern_windows_directory_identity::PinnedDirectory,
    spawn_cwd: PathBuf,
}

#[cfg(target_os = "linux")]
fn pin_worktree(path: &Path, expected: &str) -> Result<PinnedWorktree, String> {
    use std::os::fd::AsRawFd;
    let canonical = path
        .canonicalize()
        .map_err(|e| format!("Could not canonicalize prepared worktree: {e}"))?;
    let directory =
        File::open(&canonical).map_err(|e| format!("Could not pin prepared worktree: {e}"))?;
    let metadata = directory
        .metadata()
        .map_err(|e| format!("Could not inspect pinned worktree: {e}"))?;
    let actual = identity_from_metadata(&canonical, metadata)?;
    if actual != expected {
        return Err("Prepared worktree identity mismatch; refusing to launch.".into());
    }
    let spawn_cwd = PathBuf::from(format!("/proc/self/fd/{}", directory.as_raw_fd()));
    if !spawn_cwd.exists() {
        return Err("Linux procfs fd paths are unavailable; refusing mutable-path launch.".into());
    }
    Ok(PinnedWorktree {
        _directory: directory,
        spawn_cwd,
    })
}

#[cfg(windows)]
fn pin_worktree(path: &Path, expected: &str) -> Result<PinnedWorktree, String> {
    let canonical = path
        .canonicalize()
        .map_err(|e| format!("Could not canonicalize prepared worktree: {e}"))?;
    let directory = keimkern_windows_directory_identity::open_pinned_directory(&canonical)
        .map_err(|e| format!("Could not pin prepared worktree without delete sharing: {e}"))?;
    let actual = windows_identity_value(&canonical, directory.identity())?;
    let actual =
        serde_json::to_string(&actual).map_err(|e| format!("Could not encode identity: {e}"))?;
    if actual != expected {
        return Err("Prepared worktree identity mismatch; refusing to launch.".into());
    }
    Ok(PinnedWorktree {
        _directory: directory,
        spawn_cwd: canonical,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn pin_worktree(_path: &Path, _expected: &str) -> Result<PinnedWorktree, String> {
    Err("Pinned worktree cwd is unavailable on this platform; Fresh Dispatch is disabled.".into())
}

#[cfg(target_os = "linux")]
fn identity_from_metadata(canonical: &Path, metadata: fs::Metadata) -> Result<String, String> {
    if !metadata.is_dir() {
        return Err("Prepared worktree identity is not a directory.".into());
    }
    let path = canonical
        .to_str()
        .ok_or_else(|| "Worktree path is not representable as Unicode.".to_owned())?;
    use std::os::unix::fs::MetadataExt;
    let identity = json!({"format":1,"path":path,"platform":"unix","device":metadata.dev(),"inode":metadata.ino()});
    serde_json::to_string(&identity).map_err(|e| format!("Could not encode identity: {e}"))
}

#[cfg(windows)]
fn windows_identity_value(
    canonical: &Path,
    identity: keimkern_windows_directory_identity::DirectoryIdentity,
) -> Result<Value, String> {
    let path = canonical
        .to_str()
        .ok_or_else(|| "Worktree path is not representable as Unicode.".to_owned())?;
    Ok(
        json!({"format":1,"path":path,"platform":"windows","volume_serial":identity.volume_serial_number,"file_index":identity.file_index}),
    )
}

fn invoke_session_factory(
    factory: &SessionFactory,
    spec: CliSpec,
    approver: Approver,
) -> Box<dyn Conversation> {
    factory(spec, approver)
}

fn project_identity_token(root: &Path) -> Result<String, String> {
    let canonical = root
        .canonicalize()
        .map_err(|error| format!("Could not canonicalize project root: {error}"))?;
    let metadata = fs::metadata(&canonical)
        .map_err(|error| format!("Could not inspect project root identity: {error}"))?;
    if !metadata.is_dir() {
        return Err("Project root identity is not a directory; refusing dispatch.".into());
    }
    #[cfg(unix)]
    let path = canonical
        .to_str()
        .ok_or_else(|| "Project root path is not representable as Unicode.".to_owned())?;
    #[cfg(unix)]
    let identity = {
        use std::os::unix::fs::MetadataExt;
        json!({"format":1,"path":path,"platform":"unix","device":metadata.dev(),"inode":metadata.ino()})
    };
    #[cfg(windows)]
    let identity = {
        let pinned = keimkern_windows_directory_identity::open_pinned_directory(&canonical)
            .map_err(|error| format!("Could not inspect Windows project-root identity: {error}"))?;
        windows_identity_value(&canonical, pinned.identity())?
    };
    #[cfg(not(any(unix, windows)))]
    return Err(
        "Project-root identity checks are unsupported on this platform; dispatch is disabled."
            .into(),
    );
    #[cfg(any(unix, windows))]
    serde_json::to_string(&identity)
        .map_err(|error| format!("Could not encode project-root identity: {error}"))
}

fn ensure_project_identity(root: &Path, expected: &str, stage: &str) -> Result<(), String> {
    let actual = project_identity_token(root)?;
    if actual != expected {
        return Err(format!(
            "Project-root identity changed {stage}; dispatch stopped before launching the session."
        ));
    }
    Ok(())
}

fn is_shell_tool(tool: &str) -> bool {
    let tool = tool.to_ascii_lowercase();
    ["bash", "shell", "terminal", "command"]
        .iter()
        .any(|needle| tool.contains(needle))
}

fn command_from_input(input: &Value) -> Option<String> {
    let command = input.get("command")?.as_str()?.trim();
    if command.is_empty() || command.len() > 4096 || command.contains('\0') {
        return None;
    }
    Some(command.to_owned())
}

fn build_handoff(
    worktree: &Path,
    task_id: &str,
    base_commit: &str,
    goal: &str,
    scope: &[String],
    acceptance_criteria: &[String],
    success: bool,
    cancelled: bool,
    detail: Option<&str>,
    evidence_ledger: &mut crate::repo_agent::EvidenceLedger,
) -> crate::project_memory::TypedHandoff {
    let (changed_files, changed_error) = match git_changed_files(worktree, base_commit) {
        Ok(files) => (files, None),
        Err(error) => (
            Vec::new(),
            Some(format!("Changed-file evidence unavailable: {error}")),
        ),
    };
    for path in &changed_files {
        evidence_ledger.record_file(
            worktree,
            path,
            None,
            crate::repo_agent::EvidenceStatus::Verified,
        );
    }
    let verified_checks: Vec<crate::project_memory::HandoffCheckEvidence> = evidence_ledger
        .checks
        .iter()
        .filter(|check| check.passed)
        .filter_map(|check| {
            let evidence_id = check.evidence_id.as_ref()?;
            let command = check.argv.join(" ");
            if command.trim().is_empty() {
                return None;
            }
            Some(crate::project_memory::HandoffCheckEvidence {
                command,
                result: check.outcome.clone(),
                evidence_id: evidence_id.clone(),
            })
        })
        .take(MAX_CHANGED_FILES)
        .collect();
    let mut constraints = scope.to_vec();
    constraints.extend(acceptance_criteria.iter().cloned());
    let mut blockers = Vec::new();
    if let Some(detail) = detail.filter(|_| !success || cancelled) {
        blockers.push(detail.to_owned());
    } else if cancelled {
        blockers.push("Dispatch was cancelled; the worktree is preserved.".into());
    } else if !success {
        blockers.push("Dispatch ended without a successful final turn.".into());
    }
    if let Some(error) = changed_error {
        blockers.push(error);
    }
    if success && verified_checks.is_empty() {
        blockers.push("No completed ACP check call produced an explicit success marker.".into());
    }
    let open_blocker = if blockers.is_empty() {
        None
    } else {
        Some(bound_text(&blockers.join("; "), 4096))
    };
    let next_action = if cancelled {
        "Review the preserved worktree and decide whether to resume or discard it."
    } else if open_blocker.is_some() {
        "Resolve the recorded blocker and rerun focused checks before integration."
    } else {
        "Review changed files and verified check evidence before integrating."
    };
    crate::project_memory::TypedHandoff {
        task_id: task_id.to_owned(),
        base_commit: base_commit.to_owned(),
        goal: goal.to_owned(),
        constraints,
        changed_files,
        verified_checks,
        open_blocker,
        next_action: next_action.to_owned(),
    }
}

fn git_changed_files(worktree: &Path, base_commit: &str) -> Result<Vec<String>, String> {
    fn names(root: &Path, args: &[&str]) -> Result<Vec<String>, String> {
        let output = Process::new("git")
            .args(args)
            .cwd(root)
            .timeout(Duration::from_secs(30))
            .stdout_cap(128 * 1024)
            .stderr_cap(8 * 1024)
            .run_checked()
            .map_err(|error| error.message)?;
        let text = output.stdout_text();
        let mut paths = Vec::new();
        for path in text.split('\0').filter(|path| !path.is_empty()) {
            let relative = Path::new(path);
            if relative.is_absolute()
                || path.contains('\\')
                || path.contains(':')
                || path.chars().any(char::is_control)
                || relative
                    .components()
                    .any(|component| !matches!(component, Component::Normal(_)))
            {
                return Err("Git returned a non-relative or unsupported path".into());
            }
            if paths.len() >= MAX_CHANGED_FILES {
                return Err("Changed-file list exceeds the handoff limit".into());
            }
            paths.push(path.to_owned());
        }
        Ok(paths)
    }
    let tracked = names(worktree, &["diff", "--name-only", "-z", base_commit, "--"])?;
    let untracked = names(
        worktree,
        &["ls-files", "--others", "--exclude-standard", "-z"],
    )?;
    let mut paths = tracked;
    paths.extend(untracked);
    paths.sort();
    paths.dedup();
    if paths.len() > MAX_CHANGED_FILES {
        return Err("Changed-file list exceeds the handoff limit".into());
    }
    Ok(paths)
}

fn consume_events(
    events: Vec<AgentEvent>,
    conversation: &mut Box<dyn Conversation>,
    worktree: &Path,
    scope_text: &[String],
    pending_tool_calls: &mut BTreeMap<String, PendingToolCall>,
    evidence_ledger: &mut crate::repo_agent::EvidenceLedger,
    cancel: &CancelToken,
    tx: &mpsc::Sender<DispatchEvent>,
    answer: &mut String,
    pending_text: &mut String,
    detail: &mut Option<String>,
    turn_done: &mut bool,
    emitted_events: &mut usize,
    last_text_emit: &mut Instant,
    last_status_emit: &mut Instant,
    output_truncated: &mut bool,
) {
    for event in events {
        match event {
            AgentEvent::TextDelta { text } => {
                let remaining = MAX_TEXT_BYTES.saturating_sub(answer.len());
                let accepted = utf8_prefix(&text, remaining);
                answer.push_str(accepted);
                pending_text.push_str(accepted);
                if accepted.len() < text.len() {
                    *output_truncated = true;
                }
                if pending_text.len() >= 4096
                    || last_text_emit.elapsed() >= Duration::from_millis(120)
                {
                    let _ = tx.send(DispatchEvent::AssistantText(std::mem::take(pending_text)));
                    *last_text_emit = Instant::now();
                }
            }
            AgentEvent::Status { text } => {
                if last_status_emit.elapsed() >= Duration::from_millis(120)
                    && *emitted_events < MAX_UI_EVENTS
                {
                    let _ = tx.send(DispatchEvent::Status(bound_text(&text, MAX_STATUS_BYTES)));
                    *last_status_emit = Instant::now();
                    *emitted_events += 1;
                }
            }
            AgentEvent::ToolStarted {
                call_id,
                tool,
                input,
            } => {
                if pending_tool_calls.len() < MAX_PENDING_TOOLS && is_shell_tool(&tool) {
                    if let Some(command) = command_from_input(&input) {
                        pending_tool_calls.insert(
                            call_id,
                            PendingToolCall {
                                tool: tool.clone(),
                                command,
                            },
                        );
                    }
                }
                if *emitted_events < MAX_UI_EVENTS {
                    let _ = tx.send(DispatchEvent::Status(bound_text(
                        &format!("ACP requested {tool}"),
                        MAX_STATUS_BYTES,
                    )));
                    *emitted_events += 1;
                }
            }
            AgentEvent::ToolFinished {
                call_id,
                tool,
                ok,
                summary,
                ..
            } => {
                if let Some(started) = pending_tool_calls.remove(&call_id) {
                    if is_shell_tool(&started.tool) {
                        let argv = vec![started.command];
                        evidence_ledger.record_acp_check(&argv, &call_id, ok, &summary);
                    }
                }
                if *emitted_events < MAX_UI_EVENTS {
                    let word = if ok { "completed" } else { "failed" };
                    let _ = tx.send(DispatchEvent::Status(format!("ACP {tool} request {word}")));
                    *emitted_events += 1;
                }
            }
            AgentEvent::Error { message, .. } => {
                *detail = Some(bound_text(&message, MAX_STATUS_BYTES));
                if *emitted_events < MAX_UI_EVENTS {
                    let _ = tx.send(DispatchEvent::Status(format!(
                        "ACP error: {}",
                        bound_text(&message, MAX_STATUS_BYTES)
                    )));
                    *emitted_events += 1;
                }
            }
            AgentEvent::ConsentNeeded {
                call_id,
                tool,
                title,
                explanation,
            } => {
                let message = format!(
                    "Denied ACP consent prompt from {tool}: this event does not expose full request arguments. {title} — {explanation}"
                );
                let _ = tx.send(DispatchEvent::Status(bound_text(
                    &message,
                    MAX_STATUS_BYTES,
                )));
                conversation.answer_consent(&call_id, false);
            }
            AgentEvent::TurnDone { .. } => *turn_done = true,
            AgentEvent::PlanUpdated { .. }
            | AgentEvent::Output { .. }
            | AgentEvent::PlanUsage { .. }
            | AgentEvent::ModelRequestStarted { .. }
            | AgentEvent::ModelUsage { .. }
            | AgentEvent::Raw { .. } => {}
        }
    }
    if *output_truncated && *emitted_events < MAX_UI_EVENTS {
        let _ = tx.send(DispatchEvent::Status(
            "Assistant output reached the 128 KiB display cap.".into(),
        ));
        *emitted_events += 1;
        *output_truncated = false;
    }
    let _ = (worktree, scope_text);
}

fn scoped_approver(
    worktree: PathBuf,
    scope: Vec<PathBuf>,
    cancel: CancelToken,
    tx: mpsc::Sender<DispatchEvent>,
) -> Approver {
    Arc::new(move |tool, input| {
        if cancel.is_cancelled() {
            return false;
        }
        if tool == "TodoWrite" {
            return true;
        }
        if tool == "Read" || tool == "Write" {
            let path = input
                .get("file_path")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let allowed = path_in_scope(&worktree, &scope, path);
            if !allowed {
                let _ = tx.send(DispatchEvent::Status(bound_text(
                    &format!("Denied out-of-scope ACP {tool} request: {path}"),
                    MAX_STATUS_BYTES,
                )));
            }
            return allowed;
        }
        request_approval(&tx, tool, input.clone(), &cancel)
    })
}

fn request_approval(
    tx: &mpsc::Sender<DispatchEvent>,
    tool: &str,
    input: Value,
    cancel: &CancelToken,
) -> bool {
    let (reply, response) = mpsc::sync_channel(1);
    if tx
        .send(DispatchEvent::ApprovalNeeded {
            tool: tool.to_owned(),
            input,
            reply,
        })
        .is_err()
    {
        return false;
    }
    loop {
        if cancel.is_cancelled() {
            return false;
        }
        match response.recv_timeout(APPROVAL_POLL) {
            Ok(allowed) => return allowed,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return false,
        }
    }
}

pub fn path_in_scope(root: &Path, scope: &[PathBuf], raw: &str) -> bool {
    if raw.trim().is_empty() {
        return false;
    }
    let Ok(root) = root.canonicalize() else {
        return false;
    };
    let requested = Path::new(raw);
    if requested
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return false;
    }
    let candidate = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        root.join(requested)
    };
    if !candidate.starts_with(&root) {
        return false;
    }
    let resolved = if fs::symlink_metadata(&candidate).is_ok() {
        let Ok(path) = candidate.canonicalize() else {
            return false;
        };
        path
    } else {
        let Some(file_name) = candidate.file_name() else {
            return false;
        };
        let Some(parent) = candidate.parent() else {
            return false;
        };
        let Ok(parent) = parent.canonicalize() else {
            return false;
        };
        if !parent.starts_with(&root) {
            return false;
        }
        parent.join(file_name)
    };
    if !resolved.starts_with(&root) {
        return false;
    }
    let Ok(relative) = resolved.strip_prefix(&root) else {
        return false;
    };
    scope
        .iter()
        .any(|allowed| relative == allowed || relative.starts_with(allowed))
}

fn git_text(root: &Path, args: &[&str]) -> Result<String, String> {
    let output = Process::new("git")
        .args(args)
        .cwd(root)
        .timeout(Duration::from_secs(30))
        .stdout_cap(8 * 1024)
        .stderr_cap(8 * 1024)
        .run_checked()
        .map_err(|error| error.message)?;
    Ok(output.stdout_text().trim().to_owned())
}

fn create_inbox(worktree: &Path, task_id: &str) -> Result<PathBuf, String> {
    let parent = worktree
        .parent()
        .ok_or_else(|| "Prepared worktree has no managed parent directory.".to_owned())?;
    let path = parent.join(format!("{task_id}.inbox"));
    fs::create_dir(&path).map_err(|error| {
        format!(
            "Could not create fresh ACP inbox {}: {error}",
            path.display()
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700))
            .map_err(|error| format!("Could not restrict ACP inbox permissions: {error}"))?;
    }
    Ok(path)
}

fn new_task_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    format!("dispatch-{}-{nanos}", std::process::id())
}

fn send_finished(
    tx: &mpsc::Sender<DispatchEvent>,
    task_id: &str,
    worktree: Option<PathBuf>,
    success: bool,
    cancelled: bool,
    answer: String,
    detail: Option<String>,
) {
    let worktree = worktree.unwrap_or_default();
    let _ = tx.send(DispatchEvent::Finished {
        task_id: task_id.to_owned(),
        worktree,
        success,
        cancelled,
        answer: bound_text(&answer, MAX_TEXT_BYTES),
        detail: detail.map(|text| bound_text(&text, MAX_STATUS_BYTES)),
    });
}

fn bound_text(text: &str, max: usize) -> String {
    text[..utf8_prefix(text, max).len()].to_owned()
}

fn utf8_prefix(text: &str, max: usize) -> &str {
    let mut end = text.len().min(max);
    while !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    &text[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    struct IdleConversation;

    impl Conversation for IdleConversation {
        fn send(&mut self, _text: &str) {}
        fn poll(&mut self) -> Vec<AgentEvent> {
            Vec::new()
        }
        fn answer_consent(&mut self, _call_id: &str, _allow: bool) {}
        fn stop(&mut self) {}
        fn is_busy(&self) -> bool {
            false
        }
    }

    fn test_root() -> PathBuf {
        let path = std::env::temp_dir().join(format!("keimkern-dispatch-test-{}", new_task_id()));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn file_scope_allows_declared_paths_and_new_children_only() {
        let root = test_root();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/lib.rs"), "pub fn answer() {}\n").unwrap();
        let scope = vec![PathBuf::from("src")];

        assert!(path_in_scope(&root, &scope, "src/lib.rs"));
        assert!(path_in_scope(&root, &scope, "src/new.rs"));
        assert!(path_in_scope(
            &root,
            &scope,
            root.join("src/lib.rs").to_str().unwrap()
        ));
        assert!(!path_in_scope(&root, &scope, "../outside.txt"));
        assert!(!path_in_scope(&root, &scope, "tests/main.rs"));

        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn file_scope_rejects_symlink_escape() {
        let root = test_root();
        let outside = test_root();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(outside.join("secret.txt"), "outside").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("src/external")).unwrap();

        assert!(!path_in_scope(
            &root,
            &[PathBuf::from("src")],
            "src/external/secret.txt"
        ));

        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(outside).unwrap();
    }

    #[test]
    fn approval_event_preserves_exact_tool_input_and_reply() {
        let root = test_root();
        let (tx, rx) = mpsc::channel();
        let approver = scoped_approver(
            root.clone(),
            vec![PathBuf::from("src")],
            CancelToken::default(),
            tx,
        );
        let expected = json!({"command": "cargo test -p sample"});
        let worker = thread::spawn(move || approver("Bash", &expected));

        let event = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        match event {
            DispatchEvent::ApprovalNeeded { tool, input, reply } => {
                assert_eq!(tool, "Bash");
                assert_eq!(input, json!({"command": "cargo test -p sample"}));
                reply.send(true).unwrap();
            }
            _ => panic!("expected one-time approval event"),
        }
        assert!(worker.join().unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cancellation_denies_a_pending_approval() {
        let cancel = CancelToken::default();
        let worker_cancel = cancel.clone();
        let (tx, rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            request_approval(
                &tx,
                "Bash",
                json!({"command": "git status --short"}),
                &worker_cancel,
            )
        });

        let event = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let reply = match event {
            DispatchEvent::ApprovalNeeded { tool, reply, .. } => {
                assert_eq!(tool, "Bash");
                reply
            }
            _ => panic!("expected one-time approval event"),
        };
        cancel.cancel();
        assert!(!worker.join().unwrap());
        drop(reply);
    }

    #[test]
    fn bounded_text_stops_at_a_valid_utf8_boundary() {
        assert_eq!(bound_text("a🧪b", 3), "a");
        assert_eq!(
            lines(" src/lib.rs \n\n tests \n"),
            vec!["src/lib.rs".to_owned(), "tests".to_owned()]
        );
    }

    #[cfg(unix)]
    #[test]
    fn changed_file_inventory_comes_from_git_not_assistant_text() {
        fn git(root: &Path, args: &[&str]) -> String {
            let output = std::process::Command::new("git")
                .args(args)
                .current_dir(root)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_owned()
        }
        let root = test_root();
        git(&root, &["init", "-q"]);
        fs::write(root.join("tracked.txt"), "base\n").unwrap();
        git(&root, &["add", "tracked.txt"]);
        git(
            &root,
            &[
                "-c",
                "user.name=Fresh Dispatch Test",
                "-c",
                "user.email=fresh-dispatch@example.test",
                "commit",
                "-qm",
                "base",
            ],
        );
        let base = git(&root, &["rev-parse", "HEAD"]);
        fs::write(root.join("tracked.txt"), "changed\n").unwrap();
        fs::write(root.join("new.txt"), "new\n").unwrap();
        assert_eq!(
            git_changed_files(&root, &base).unwrap(),
            vec!["new.txt".to_owned(), "tracked.txt".to_owned()]
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn handoff_keeps_check_claims_empty_without_tool_evidence() {
        let root = test_root();
        let mut ledger = crate::repo_agent::EvidenceLedger::for_repo(&root);
        let handoff = build_handoff(
            &root,
            "dispatch-test",
            "base",
            "Test the change",
            &["src/lib.rs".into()],
            &["the focused test passes".into()],
            true,
            false,
            None,
            &mut ledger,
        );
        assert!(handoff.verified_checks.is_empty());
        assert!(handoff
            .open_blocker
            .as_deref()
            .unwrap()
            .contains("No completed ACP check call"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn injected_session_factory_receives_a_fresh_clean_room_worktree_spec() {
        let worktree = test_root();
        let inbox = worktree.join("dispatch.inbox");
        let config = BackendConfig {
            name: "test backend".into(),
            kind: BackendKind::AgentCli,
            model: "codex".into(),
            base_url: None,
            ssh_host: None,
            enabled: true,
        };
        let spec = fresh_cli_spec(
            config,
            BackendOptions::default(),
            worktree.clone(),
            inbox.clone(),
            "fresh task".into(),
        );
        let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let factory_called = Arc::clone(&called);
        let expected_worktree = worktree.clone();
        let expected_inbox = inbox.clone();
        let factory: SessionFactory = Arc::new(move |spec, _approver| {
            factory_called.store(true, std::sync::atomic::Ordering::Release);
            assert_eq!(spec.project.as_deref(), Some(expected_worktree.as_path()));
            assert!(
                spec.resume.is_none(),
                "a dispatched session must never resume"
            );
            assert!(!spec.deep, "Fresh Dispatch must use Clean-room mode");
            assert_eq!(spec.options.acp, Some(true));
            let builder = spec.builder.expect("builder mode must be enabled");
            assert_eq!(builder.inbox, expected_inbox);
            Box::new(IdleConversation)
        });
        let _conversation = invoke_session_factory(&factory, spec, Arc::new(|_tool, _input| false));
        assert!(called.load(std::sync::atomic::Ordering::Acquire));
        fs::remove_dir_all(worktree).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinned_worktree_cwd_survives_path_replacement_and_rejects_mismatch() {
        let original = test_root();
        let replacement = original.with_extension("replacement");
        fs::write(original.join("marker"), "original").unwrap();
        let identity = project_identity_token(&original).unwrap();
        let pin = pin_worktree(&original, &identity).unwrap();
        assert!(pin_worktree(&original, "not-the-identity").is_err());
        fs::rename(&original, &replacement).unwrap();
        fs::create_dir(&original).unwrap();
        fs::write(original.join("marker"), "replacement").unwrap();
        let output = std::process::Command::new("cat")
            .arg("marker")
            .current_dir(&pin.spawn_cwd)
            .output()
            .unwrap();
        assert!(output.status.success());
        assert_eq!(String::from_utf8_lossy(&output.stdout), "original");
        drop(pin);
        fs::remove_dir_all(original).unwrap();
        fs::remove_dir_all(replacement).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn pinned_worktree_denies_rename_until_the_child_cwd_is_spawned() {
        let original = test_root();
        let replacement = original.with_extension("replacement");
        fs::write(original.join("marker"), "original").unwrap();
        let identity = project_identity_token(&original).unwrap();
        let pin = pin_worktree(&original, &identity).unwrap();
        assert!(pin_worktree(&original, "not-the-identity").is_err());
        assert!(fs::rename(&original, &replacement).is_err());
        drop(pin);
        fs::rename(&original, &replacement).unwrap();
        fs::remove_dir_all(replacement).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn project_identity_detects_replacement_at_the_same_path() {
        let root = test_root();
        let moved = root.with_extension("moved");
        let identity = project_identity_token(&root).unwrap();
        fs::rename(&root, &moved).unwrap();
        fs::create_dir(&root).unwrap();
        assert!(ensure_project_identity(&root, &identity, "in the race test").is_err());
        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(moved).unwrap();
    }
}
