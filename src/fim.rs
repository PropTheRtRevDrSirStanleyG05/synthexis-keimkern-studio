//! Capability-negotiated fill-in-the-middle contracts and an opt-in editor surface.
//! FIM is isolated from chat/tool orchestration and never applies edits automatically.
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

pub const DEFAULT_MAX_CONTEXT_BYTES: usize = 64 * 1024;
pub const DEFAULT_MAX_SUGGESTION_BYTES: usize = 16 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FimCapability {
    /// Exact backend deployment identity; family/model-name guesses are not accepted.
    pub backend_id: String,
    pub model_id: String,
    /// Exact adapter/endpoint that has been verified to accept separate prefix and suffix.
    pub adapter_id: String,
    pub generation: u64,
    pub supports_infill: bool,
    pub max_context_bytes: usize,
    pub max_suggestion_bytes: usize,
}
impl FimCapability {
    pub fn unavailable(
        backend_id: impl Into<String>,
        model_id: impl Into<String>,
        generation: u64,
    ) -> Self {
        Self {
            backend_id: backend_id.into(),
            model_id: model_id.into(),
            adapter_id: String::new(),
            generation,
            supports_infill: false,
            max_context_bytes: 0,
            max_suggestion_bytes: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FimRequest {
    pub request_id: u64,
    pub document_id: String,
    pub document_version: u64,
    /// Exact selected/replacement range; zero-width means insertion at cursor.
    pub replacement: Range<usize>,
    pub prefix: String,
    pub suffix: String,
    pub language: String,
    pub capability_generation: u64,
}
impl FimRequest {
    pub fn from_document(
        request_id: u64,
        document_id: impl Into<String>,
        document_version: u64,
        document: &str,
        replacement: Range<usize>,
        language: impl Into<String>,
        capability_generation: u64,
    ) -> Result<Self, String> {
        if replacement.start > replacement.end
            || replacement.end > document.len()
            || !document.is_char_boundary(replacement.start)
            || !document.is_char_boundary(replacement.end)
        {
            return Err(
                "Replacement range must be ordered UTF-8 character boundaries inside the document."
                    .into(),
            );
        }
        let prefix = document[..replacement.start].to_owned();
        let suffix = document[replacement.end..].to_owned();
        Ok(Self {
            request_id,
            document_id: document_id.into(),
            document_version,
            replacement,
            prefix,
            suffix,
            language: language.into(),
            capability_generation,
        })
    }
    pub fn validate_for(&self, capability: &FimCapability) -> Result<(), String> {
        if !capability.supports_infill || capability.adapter_id.trim().is_empty() {
            return Err(
                "This exact backend/model has not advertised a compatible FIM endpoint.".into(),
            );
        }
        if self.capability_generation != capability.generation {
            return Err("FIM capability changed after the request was created.".into());
        }
        if self.prefix.len().saturating_add(self.suffix.len()) > capability.max_context_bytes
            || self.prefix.len().saturating_add(self.suffix.len()) > DEFAULT_MAX_CONTEXT_BYTES
        {
            return Err("FIM context exceeds the negotiated or application byte limit.".into());
        }
        if self.language.len() > 64 || self.document_id.is_empty() || self.document_id.len() > 512 {
            return Err("FIM request metadata exceeds its bounded field limits.".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FimSuggestion {
    pub request_id: u64,
    pub document_id: String,
    pub document_version: u64,
    pub replacement: Range<usize>,
    pub capability_generation: u64,
    pub text: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditorIdentity<'a> {
    pub document_id: &'a str,
    pub document_version: u64,
    pub capability_generation: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditProposal {
    pub request_id: u64,
    pub replacement: Range<usize>,
    pub text: String,
}
impl FimSuggestion {
    pub fn proposal_if_current(&self, current: EditorIdentity<'_>) -> Result<EditProposal, String> {
        if self.document_id != current.document_id
            || self.document_version != current.document_version
            || self.capability_generation != current.capability_generation
        {
            return Err(
                "Discarding stale FIM output: document or backend capability changed.".into(),
            );
        }
        if self.text.len() > DEFAULT_MAX_SUGGESTION_BYTES {
            return Err("FIM suggestion exceeds the application byte limit.".into());
        }
        Ok(EditProposal {
            request_id: self.request_id,
            replacement: self.replacement.clone(),
            text: self.text.clone(),
        })
    }
}

/// Provider contract for a dedicated infill endpoint. Implementations must preserve separate prefix/suffix,
/// call `emit` only with decoded completion text (not protocol framing), and stop promptly on cancellation.
pub trait FimProvider: Send + Sync {
    fn capability(&self) -> &FimCapability;
    fn stream(
        &self,
        request: &FimRequest,
        cancelled: &AtomicBool,
        emit: &mut dyn FnMut(&str) -> Result<(), String>,
    ) -> Result<(), String>;
}
/// Compatibility adapter for providers that can return a complete result in one operation.
pub trait FimAdapter: Sync {
    fn capability(&self) -> &FimCapability;
    fn complete(&self, request: &FimRequest) -> Result<String, String>;
    fn complete_cancellable(
        &self,
        request: &FimRequest,
        cancelled: &AtomicBool,
    ) -> Result<String, String> {
        if cancelled.load(Ordering::Acquire) {
            return Err("FIM request cancelled.".into());
        }
        let result = self.complete(request)?;
        if cancelled.load(Ordering::Acquire) {
            Err("FIM request cancelled.".into())
        } else {
            Ok(result)
        }
    }
}
struct AdapterStream<'a, A>(&'a A);
impl<A: FimAdapter + Sync> FimProvider for AdapterStream<'_, A> {
    fn capability(&self) -> &FimCapability {
        self.0.capability()
    }
    fn stream(
        &self,
        request: &FimRequest,
        cancelled: &AtomicBool,
        emit: &mut dyn FnMut(&str) -> Result<(), String>,
    ) -> Result<(), String> {
        if cancelled.load(Ordering::Acquire) {
            return Err("FIM request cancelled.".into());
        }
        let text = self.0.complete_cancellable(request, cancelled)?;
        if !cancelled.load(Ordering::Acquire) && !text.is_empty() {
            emit(&text)?;
        }
        if cancelled.load(Ordering::Acquire) {
            Err("FIM request cancelled.".into())
        } else {
            Ok(())
        }
    }
}
fn run_provider(
    provider: &impl FimProvider,
    request: &FimRequest,
    cancelled: &AtomicBool,
    mut emit: impl FnMut(&str) -> Result<(), String>,
) -> Result<FimSuggestion, String> {
    let capability = provider.capability();
    request.validate_for(capability)?;
    let mut text = String::new();
    provider.stream(request, cancelled, &mut |chunk| {
        if cancelled.load(Ordering::Acquire) {
            return Err("FIM request cancelled.".into());
        }
        if text.len().saturating_add(chunk.len())
            > capability
                .max_suggestion_bytes
                .min(DEFAULT_MAX_SUGGESTION_BYTES)
        {
            return Err("FIM adapter returned a suggestion beyond the negotiated limit.".into());
        }
        text.push_str(chunk);
        emit(chunk)
    })?;
    if cancelled.load(Ordering::Acquire) {
        return Err("FIM request cancelled.".into());
    }
    Ok(FimSuggestion {
        request_id: request.request_id,
        document_id: request.document_id.clone(),
        document_version: request.document_version,
        replacement: request.replacement.clone(),
        capability_generation: request.capability_generation,
        text,
    })
}
pub fn request_stream(
    provider: &impl FimProvider,
    request: &FimRequest,
    cancelled: &AtomicBool,
    emit: impl FnMut(&str) -> Result<(), String>,
) -> Result<FimSuggestion, String> {
    run_provider(provider, request, cancelled, emit)
}
pub fn request(adapter: &impl FimAdapter, request: &FimRequest) -> Result<FimSuggestion, String> {
    run_provider(
        &AdapterStream(adapter),
        request,
        &AtomicBool::new(false),
        |_| Ok(()),
    )
}

pub fn request_cancellable(
    adapter: &impl FimAdapter,
    request: &FimRequest,
    cancelled: &AtomicBool,
) -> Result<FimSuggestion, String> {
    run_provider(&AdapterStream(adapter), request, cancelled, |_| Ok(()))
}

/// User-owned, opt-in provider settings; credentials are referenced by environment-variable name only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FimEditorConfig {
    pub enabled: bool,
    pub backend_id: String,
    pub model_id: String,
    pub endpoint: String,
    pub api_key_env: String,
}
impl Default for FimEditorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend_id: String::new(),
            model_id: String::new(),
            endpoint: String::new(),
            api_key_env: String::new(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FimUiStatus {
    Idle,
    Ready,
    Generating,
    Suggested,
    Cancelled,
    Error(String),
}
#[derive(Default)]
pub struct FimEditorState {
    pub config: FimEditorConfig,
    pub document_id: String,
    pub document_version: u64,
    pub language: String,
    pub text: String,
    pub status: Option<FimUiStatus>,
    pub suggestion: Option<FimSuggestion>,
    next_request_id: u64,
    cancelled: std::sync::Arc<AtomicBool>,
}
impl FimEditorState {
    pub fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.suggestion = None;
        self.status = Some(FimUiStatus::Cancelled);
    }
    pub fn invalidate(&mut self, document_id: &str, version: u64) {
        if document_id != self.document_id || version != self.document_version {
            self.cancel();
            self.document_id = document_id.into();
            self.document_version = version;
        }
    }
    /// Runs through the host-selected provider; call on a worker thread for network providers.
    pub fn generate(
        &mut self,
        provider: &impl FimProvider,
        replacement: Range<usize>,
    ) -> Result<(), String> {
        if !self.config.enabled {
            return Err("FIM autocomplete is disabled in settings.".into());
        }
        self.cancelled.store(false, Ordering::Release);
        self.suggestion = None;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        let request = FimRequest::from_document(
            self.next_request_id,
            self.document_id.clone(),
            self.document_version,
            &self.text,
            replacement,
            self.language.clone(),
            provider.capability().generation,
        )?;
        self.status = Some(FimUiStatus::Generating);
        match request_stream(provider, &request, &self.cancelled, |_| Ok(())) {
            Ok(suggestion) => {
                self.suggestion = Some(suggestion);
                self.status = Some(FimUiStatus::Suggested);
                Ok(())
            }
            Err(error) => {
                self.status = Some(if self.cancelled.load(Ordering::Acquire) {
                    FimUiStatus::Cancelled
                } else {
                    FimUiStatus::Error(error.clone())
                });
                Err(error)
            }
        }
    }
    /// Accept only returns an edit transaction; host must apply it as one undoable user-initiated edit.
    pub fn accept(&mut self, capability_generation: u64) -> Result<EditProposal, String> {
        let suggestion = self
            .suggestion
            .take()
            .ok_or("No FIM suggestion to accept.")?;
        suggestion.proposal_if_current(EditorIdentity {
            document_id: &self.document_id,
            document_version: self.document_version,
            capability_generation,
        })
    }
    pub fn dismiss(&mut self) {
        self.suggestion = None;
        self.status = Some(FimUiStatus::Idle);
    }
}
/// Render the opt-in FIM editor. Provider execution remains host-driven; this UI cannot silently call chat.
pub fn fim_editor_panel(
    ui: &mut egui_37::Ui,
    state: &mut FimEditorState,
    capability: Option<&FimCapability>,
) {
    ui.heading("FIM editor (experimental)");
    ui.checkbox(
        &mut state.config.enabled,
        "Enable fill-in-the-middle suggestions",
    );
    ui.horizontal(|ui| {
        ui.label("Backend");
        ui.text_edit_singleline(&mut state.config.backend_id);
        ui.label("Model");
        ui.text_edit_singleline(&mut state.config.model_id);
    });
    ui.horizontal(|ui| {
        ui.label("Dedicated infill endpoint");
        ui.text_edit_singleline(&mut state.config.endpoint);
    });
    ui.horizontal(|ui| {
        ui.label("API key environment variable");
        ui.text_edit_singleline(&mut state.config.api_key_env);
    });
    ui.add(
        egui_37::TextEdit::multiline(&mut state.text)
            .code_editor()
            .desired_rows(12),
    );
    let ready = state.config.enabled
        && capability.is_some_and(|cap| {
            cap.supports_infill
                && !cap.adapter_id.trim().is_empty()
                && cap.backend_id == state.config.backend_id
                && cap.model_id == state.config.model_id
        });
    if !ready {
        ui.small("Unavailable: select a provider that explicitly advertises FIM for this exact backend/model. FIM never falls back to chat.");
    }
    if let Some(status) = &state.status {
        ui.label(match status {
            FimUiStatus::Idle => "Idle",
            FimUiStatus::Ready => "Ready",
            FimUiStatus::Generating => "Generating…",
            FimUiStatus::Suggested => "Suggestion ready (not inserted)",
            FimUiStatus::Cancelled => "Cancelled",
            FimUiStatus::Error(error) => error,
        });
    }
    if let Some(suggestion) = &state.suggestion {
        ui.group(|ui| {
            ui.label("Provisional suggestion");
            ui.monospace(&suggestion.text);
        });
    }
    ui.horizontal(|ui| {
        if ui.button("Dismiss").clicked() {
            state.dismiss();
        }
        if ui.button("Cancel").clicked() {
            state.cancel();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    struct EchoAdapter(FimCapability);
    impl FimAdapter for EchoAdapter {
        fn capability(&self) -> &FimCapability {
            &self.0
        }
        fn complete(&self, request: &FimRequest) -> Result<String, String> {
            Ok(format!("{}|{}", request.prefix, request.suffix))
        }
    }
    struct ChunkProvider(FimCapability);
    impl FimProvider for ChunkProvider {
        fn capability(&self) -> &FimCapability {
            &self.0
        }
        fn stream(
            &self,
            _: &FimRequest,
            cancelled: &AtomicBool,
            emit: &mut dyn FnMut(&str) -> Result<(), String>,
        ) -> Result<(), String> {
            for chunk in ["abc", "def"] {
                if cancelled.load(Ordering::Acquire) {
                    return Err("FIM request cancelled.".into());
                }
                emit(chunk)?;
            }
            Ok(())
        }
    }
    fn capability() -> FimCapability {
        FimCapability {
            backend_id: "local-test-backend".into(),
            model_id: "exact-model-deployment".into(),
            adapter_id: "documented-test-adapter-v1".into(),
            generation: 7,
            supports_infill: true,
            max_context_bytes: DEFAULT_MAX_CONTEXT_BYTES,
            max_suggestion_bytes: DEFAULT_MAX_SUGGESTION_BYTES,
        }
    }
    #[test]
    fn keeps_unicode_prefix_suffix_and_replacement_range_lossless() {
        let document = "fn café() { old(); }";
        let start = document.find("old").unwrap();
        let end = start + "old()".len();
        let request =
            FimRequest::from_document(1, "file.rs", 4, document, start..end, "rust", 7).unwrap();
        assert_eq!(request.prefix, "fn café() { ");
        assert_eq!(request.suffix, "; }");
        assert!(FimRequest::from_document(2, "file.rs", 4, document, 7..7, "rust", 7).is_err());
    }
    #[test]
    fn unsupported_and_stale_capabilities_fail_closed() {
        let req = FimRequest::from_document(1, "file.rs", 1, "ab", 1..1, "text", 3).unwrap();
        assert!(req
            .validate_for(&FimCapability::unavailable("backend", "model", 3))
            .is_err());
        let mut cap = capability();
        cap.generation = 4;
        assert!(req.validate_for(&cap).unwrap_err().contains("changed"));
    }
    #[test]
    fn suggestions_are_proposals_and_stale_results_are_discarded() {
        let cap = capability();
        let req =
            FimRequest::from_document(8, "file.rs", 2, "left right", 4..5, "rust", 7).unwrap();
        let suggestion = request(&EchoAdapter(cap), &req).unwrap();
        assert!(suggestion
            .proposal_if_current(EditorIdentity {
                document_id: "file.rs",
                document_version: 3,
                capability_generation: 7
            })
            .is_err());
        let proposal = suggestion
            .proposal_if_current(EditorIdentity {
                document_id: "file.rs",
                document_version: 2,
                capability_generation: 7,
            })
            .unwrap();
        assert_eq!(proposal.replacement, 4..5);
        assert_eq!(proposal.text, "left|right");
    }
    #[test]
    fn streaming_accumulates_chunks_enforces_limit_and_handles_cancellation() {
        let provider = ChunkProvider(capability());
        let req = FimRequest::from_document(1, "x", 2, "xy", 1..1, "rust", 7).unwrap();
        let mut chunks = String::new();
        let result = request_stream(&provider, &req, &AtomicBool::new(false), |chunk| {
            chunks.push_str(chunk);
            Ok(())
        })
        .unwrap();
        assert_eq!(chunks, "abcdef");
        assert_eq!(result.text, chunks);
        let cancelled = AtomicBool::new(true);
        assert!(request_stream(&provider, &req, &cancelled, |_| Ok(()))
            .unwrap_err()
            .contains("cancelled"));
    }
    #[test]
    fn editor_is_opt_in_stale_safe_and_explicitly_accepted() {
        let provider = ChunkProvider(capability());
        let mut editor = FimEditorState {
            config: FimEditorConfig {
                enabled: true,
                backend_id: provider.0.backend_id.clone(),
                model_id: provider.0.model_id.clone(),
                ..Default::default()
            },
            document_id: "a.rs".into(),
            document_version: 1,
            language: "rust".into(),
            text: "xy".into(),
            ..Default::default()
        };
        editor.generate(&provider, 1..1).unwrap();
        let proposal = editor.accept(7).unwrap();
        assert_eq!(proposal.text, "abcdef");
        assert!(editor.suggestion.is_none());
        editor.generate(&provider, 1..1).unwrap();
        editor.invalidate("a.rs", 2);
        assert!(editor.suggestion.is_none());
        assert!(editor.accept(7).is_err());
    }
}
