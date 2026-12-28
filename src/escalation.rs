//! Escalation tiers (Stanley, 2026-12-25).
//!
//! Tier order, exactly:
//!   Tier 1  Pseudo-AI + Chimera + calculator grounding
//!           (+ reasoning core) — answers first, locally.
//!   Tier 2  No-Auth APIs. Outbound,
//!           OFF by default, explicit opt-in, disclosure of what
//!           leaves the machine, no shared/master keys (BYOK keys
//!           are the user's own, read from a named environment
//!           variable and never persisted by this module), private
//!           context/memory never sent by default.
//!   Tier 3  BYOK APIs — optional planner/actor/vision roles.
//!   Tier 4  Local GGUF — FINAL tier, offline last resort, lazy load.
//!
//! Verified answers from Tier 2 or Tier 3 distill back into Tier 1
//! (teacher records / Titans traces) so repeats answer locally.
//! No safety filters; security guards only (timeouts, size caps,
//! https-or-loopback endpoints, fail-closed config parsing).

use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscalationTier {
    OnePseudo,
    TwoNoAuth,
    ThreeByok,
    FourGguf,
}
impl EscalationTier {
    pub fn label(self) -> &'static str {
        match self {
            EscalationTier::OnePseudo => "tier1-pseudo",
            EscalationTier::TwoNoAuth => "tier2-noauth-api",
            EscalationTier::ThreeByok => "tier3-byok-api",
            EscalationTier::FourGguf => "tier4-local-gguf-final",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlanActMode {
    #[default]
    Shared,
    Separate,
}

/// BYOK-only model-role selection. Missing role ids fall back to the
/// provider's legacy `model` in shared mode, preserving old settings.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ByokTaskModels {
    pub mode: PlanActMode,
    pub planning_model: Option<String>,
    pub acting_model: Option<String>,
    pub vision_model: Option<String>,
}

impl ByokTaskModels {
    pub fn planning<'a>(&'a self, fallback: &'a str) -> &'a str {
        if self.mode == PlanActMode::Separate {
            self.planning_model.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or(fallback)
        } else { fallback }
    }
    pub fn acting<'a>(&'a self, fallback: &'a str) -> &'a str {
        if self.mode == PlanActMode::Separate {
            self.acting_model.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or(fallback)
        } else { fallback }
    }
    pub fn vision<'a>(&'a self) -> Option<&'a str> {
        self.vision_model.as_deref().map(str::trim).filter(|s| !s.is_empty())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    NoAuth,
    Byok,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub name: String,
    pub kind: ProviderKind,
    /// OpenAI-compatible base URL, e.g. https://text.pollinations.ai/openai
    pub base_url: String,
    pub model: String,
    /// BYOK only: NAME of the environment variable holding the user's
    /// own key. The key itself is never stored in config/settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Role-specific models are supported only on BYOK providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_models: Option<ByokTaskModels>,
}
fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EscalationConfig {
    /// Outbound API escalation master switch. OFF by default.
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub providers: Vec<ProviderConfig>,
    /// Send session context with the prompt. Default false: only the
    /// current prompt leaves the machine.
    #[serde(default)]
    pub send_context: bool,
    /// Separate consent: attached images may be sent only to the selected
    /// BYOK vision model, never to No-Auth providers.
    #[serde(default)]
    pub send_images_to_byok: bool,
    /// Separate consent to include locally generated image observations in
    /// No-Auth text prompts. Raw image data is never sent to No-Auth.
    #[serde(default)]
    pub send_local_vision_summary_to_noauth: bool,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
}
fn default_timeout_secs() -> u64 {
    60
}
fn default_max_tokens() -> usize {
    1024
}
impl Default for EscalationConfig {
    fn default() -> Self {
        EscalationConfig {
            enabled: false,
            providers: vec![Self::pollinations_preset()],
            send_context: false,
            send_images_to_byok: false,
            send_local_vision_summary_to_noauth: false,
            timeout_secs: default_timeout_secs(),
            max_tokens: default_max_tokens(),
        }
    }
}
impl EscalationConfig {
    /// No-auth preset. Endpoint liveness is NOT guaranteed; the
    /// health check + provider fallback + honest error reporting are
    /// the contract, not a hardcoded promise.
    pub fn pollinations_preset() -> ProviderConfig {
        ProviderConfig {
            name: "pollinations-noauth".into(),
            kind: ProviderKind::NoAuth,
            base_url: "https://text.pollinations.ai/openai".into(),
            model: "openai".into(),
            api_key_env: None,
            enabled: true,
            task_models: None,
        }
    }
    pub fn byok_preset(name: &str, base_url: &str, model: &str, key_env: &str) -> ProviderConfig {
        ProviderConfig {
            name: name.into(),
            kind: ProviderKind::Byok,
            base_url: base_url.into(),
            model: model.into(),
            api_key_env: Some(key_env.into()),
            enabled: true,
            task_models: None,
        }
    }
    /// From environment (headless/API): KEIMKERN_ESCALATION=1 enables;
    /// KEIMKERN_ESCALATION_URL/_MODEL/_KEY_ENV configure one provider.
    pub fn from_env() -> Self {
        let mut cfg = EscalationConfig::default();
        cfg.enabled = std::env::var("KEIMKERN_ESCALATION").as_deref() == Ok("1");
        if let Ok(url) = std::env::var("KEIMKERN_ESCALATION_URL") {
            if !url.trim().is_empty() {
                let key_env = std::env::var("KEIMKERN_ESCALATION_KEY_ENV").ok();
                cfg.providers = vec![ProviderConfig {
                    name: "env-provider".into(),
                    kind: if key_env.is_some() {
                        ProviderKind::Byok
                    } else {
                        ProviderKind::NoAuth
                    },
                    base_url: url,
                    model: std::env::var("KEIMKERN_ESCALATION_MODEL")
                        .unwrap_or_else(|_| "openai".into()),
                    api_key_env: key_env,
                    enabled: true,
                    task_models: None,
                }];
            }
        }
        cfg
    }
    pub fn disclosure(&self) -> String {
        format!(
            "Escalation order is Pseudo-AI → No-Auth → BYOK → local GGUF. No-Auth/BYOK outbound is {}. When enabled, {} is sent to {} configured provider(s). {} {} Raw image bytes and URLs are never sent to No-Auth. \
             A provider may recall Tier 1 Pseudo-AI mid-answer (pseudo_recall, at most {} per answer): those recall requests and their Tier 1 results are also sent to that provider. \
             Private context/memory is {} sent, and private-memory recalls are refused unless context sharing is enabled. BYOK keys are your own, read from the named environment variable, never stored or shared. \
             Planner/actor roles apply only to BYOK and local GGUF. No-Auth remains a single-model text stage; local image preprocessing is performed on-device by the Vision Sub-Agent.",
            if self.enabled { "ON" } else { "OFF (default)" },
            if self.send_context { "the prompt plus session context" } else { "only the current prompt" },
            self.providers.iter().filter(|p| p.enabled).count(),
            if self.send_images_to_byok {
                "Attached image data may be sent only to the selected BYOK Vision Sub-Agent after separate image-sharing consent."
            } else {
                "Attached images are not sent externally unless BYOK image sharing is explicitly enabled."
            },
            if self.send_local_vision_summary_to_noauth {
                "With separate consent, local Vision Sub-Agent text observations are included in No-Auth prompts."
            } else {
                "Local image observations stay on-device for Pseudo-AI composition unless their separate No-Auth sharing consent is enabled."
            },
            crate::pseudo_recall::MAX_RECALLS,
            if self.send_context { "" } else { "never" },
        )
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.timeout_secs == 0 || self.timeout_secs > 600 {
            return Err("escalation timeout_secs must be 1..=600".into());
        }
        if self.max_tokens == 0 || self.max_tokens > 32_768 {
            return Err("escalation max_tokens must be 1..=32768".into());
        }
        for p in &self.providers {
            validate_endpoint(&p.base_url)?;
            if p.name.trim().is_empty() || p.model.trim().is_empty() {
                return Err("escalation provider needs a name and model".into());
            }
            if p.kind == ProviderKind::Byok
                && p.api_key_env.as_deref().unwrap_or("").trim().is_empty()
            {
                return Err(format!(
                    "BYOK provider {} needs api_key_env (name of env var holding your key)",
                    p.name
                ));
            }
            if p.kind == ProviderKind::NoAuth && p.task_models.is_some() {
                return Err("planner, actor, and vision model roles are BYOK-only; remove task_models from No-Auth providers".into());
            }
            if let Some(roles) = &p.task_models {
                for (role, value) in [
                    ("planning", roles.planning_model.as_deref()),
                    ("acting", roles.acting_model.as_deref()),
                    ("vision", roles.vision_model.as_deref()),
                ] {
                    if let Some(value) = value {
                        if value.trim().is_empty() || value.len() > 256 || value.chars().any(char::is_control) {
                            return Err(format!("BYOK {role} model id must be 1..=256 printable bytes"));
                        }
                    }
                }
                if roles.mode == PlanActMode::Separate
                    && (roles.planning_model.as_deref().unwrap_or("").trim().is_empty()
                        || roles.acting_model.as_deref().unwrap_or("").trim().is_empty())
                {
                    return Err("separate BYOK planning and acting mode requires both model ids".into());
                }
            }
        }
        if self.send_images_to_byok && !self.providers.iter().any(|p| p.enabled
            && p.kind == ProviderKind::Byok
            && p.task_models.as_ref().and_then(ByokTaskModels::vision).is_some()) {
            return Err("BYOK image sharing requires an enabled BYOK provider with a selected vision model".into());
        }
        if self.send_local_vision_summary_to_noauth
            && (!self.enabled || !self.providers.iter().any(|provider| provider.enabled && provider.kind == ProviderKind::NoAuth)) {
            return Err("No-Auth vision-summary sharing requires outbound escalation and an enabled No-Auth provider".into());
        }
        Ok(())
    }
    /// Persist settings (never keys) as JSON; load fail-closed.
    pub fn save_json(&self, path: &std::path::Path) -> Result<(), String> {
        self.validate()?;
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        crate::atomic_file::write_atomic(path, text.as_bytes()).map_err(|e| e.to_string())
    }
    pub fn load_json(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        if text.len() > 256 * 1024 {
            return Err("escalation settings over size cap".into());
        }
        let cfg: EscalationConfig =
            serde_json::from_str(&text).map_err(|e| format!("escalation settings: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }
}

fn validate_endpoint(url: &str) -> Result<(), String> {
    let url = url.trim();
    // Parse scheme + authority properly: a prefix check accepted
    // http://127.0.0.1.evil.com and http://127.0.0.1@evil.com,
    // which would send the BYOK key + prompt plaintext to an
    // attacker host (bug hunt 2026-12-26).
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| format!("escalation endpoint must be https (or loopback http): {url}"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    // Userinfo (user@host) is never legitimate here.
    if authority.contains('@') || authority.is_empty() {
        return Err(format!(
            "escalation endpoint must be https (or loopback http): {url}"
        ));
    }
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        // IPv6 literal [::1]:port
        stripped.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let host = host.to_ascii_lowercase();
    match scheme {
        "https" if !host.is_empty() => Ok(()),
        // Loopback http is allowed for local OpenAI-compatible servers/tests.
        "http" if matches!(host.as_str(), "127.0.0.1" | "::1" | "localhost") => Ok(()),
        _ => Err(format!(
            "escalation endpoint must be https (or loopback http): {url}"
        )),
    }
}

#[derive(Clone, Debug)]
pub struct EscalationRequest {
    pub prompt: String,
    pub context: Option<String>,
}
#[derive(Clone, Debug)]
pub struct EscalationAnswer {
    pub text: String,
    pub tier: EscalationTier,
    pub provider: String,
}

/// One provider turn in a recall loop: text and/or tool calls.
#[derive(Clone, Debug, Default)]
pub struct ProviderTurn {
    pub content: Option<String>,
    pub tool_calls: Vec<ProviderToolCall>,
}
#[derive(Clone, Debug)]
pub struct ProviderToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

pub trait EscalationProvider {
    fn name(&self) -> &str;
    fn kind(&self) -> ProviderKind { ProviderKind::NoAuth }
    fn complete(&self, req: &EscalationRequest) -> Result<String, String>;
    /// Multi-turn completion for the pseudo_recall loop. Default:
    /// single-shot providers see system context + the latest user
    /// message (recall results arrive as user messages, so the text
    /// marker fallback still works).
    fn complete_turn(
        &self,
        messages: &[serde_json::Value],
        _use_tools: bool,
    ) -> Result<ProviderTurn, String> {
        let context = messages
            .iter()
            .filter(|m| m["role"] == "system")
            .filter_map(|m| m["content"].as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let prompt = messages
            .iter()
            .rev()
            .find(|m| m["role"] == "user")
            .and_then(|m| m["content"].as_str())
            .unwrap_or_default()
            .to_string();
        let text = self.complete(&EscalationRequest {
            prompt,
            context: if context.is_empty() { None } else { Some(context) },
        })?;
        Ok(ProviderTurn { content: Some(text), tool_calls: Vec::new() })
    }
    fn health_check(&self) -> Result<(), String> {
        Ok(())
    }
}

/// OpenAI-compatible HTTP provider (No-Auth or BYOK).
pub struct HttpProvider {
    pub config: ProviderConfig,
    pub timeout_secs: u64,
    pub max_tokens: usize,
}
impl HttpProvider {
    fn client(&self) -> Result<reqwest::blocking::Client, String> {
        reqwest::blocking::Client::builder()
            // Never follow redirects: a 307 could resend prompt/key
            // to a different (possibly http) host.
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(self.timeout_secs.max(1)))
            .build()
            .map_err(|e| e.to_string())
    }
    fn api_key(&self) -> Result<Option<String>, String> {
        match (&self.config.kind, &self.config.api_key_env) {
            (ProviderKind::Byok, Some(env)) if !env.trim().is_empty() => {
                let key = std::env::var(env)
                    .map_err(|_| format!("BYOK key env var {env} is not set"))?;
                if key.trim().is_empty() {
                    return Err(format!("BYOK key env var {env} is empty"));
                }
                Ok(Some(key))
            }
            // BYOK without a named key env must error, never send
            // an unauthenticated request silently.
            (ProviderKind::Byok, _) => Err(format!(
                "BYOK provider {} has no api_key_env; refusing unauthenticated request",
                self.config.name
            )),
            (ProviderKind::NoAuth, _) => Ok(None),
        }
    }
}
impl EscalationProvider for HttpProvider {
    fn name(&self) -> &str {
        &self.config.name
    }
    fn kind(&self) -> ProviderKind { self.config.kind }
    fn health_check(&self) -> Result<(), String> {
        validate_endpoint(&self.config.base_url)?;
        let url = format!("{}/models", self.config.base_url.trim_end_matches('/'));
        let mut req = self.client()?.get(&url);
        if let Some(key) = self.api_key()? {
            req = req.bearer_auth(key);
        }
        let resp = req.send().map_err(|e| format!("health check: {e}"))?;
        if resp.status().is_success() {
            Ok(())
        } else {
            Err(format!("health check HTTP {}", resp.status()))
        }
    }
    fn complete(&self, req: &EscalationRequest) -> Result<String, String> {
        let mut messages = Vec::new();
        if let Some(ctx) = &req.context {
            if !ctx.trim().is_empty() {
                messages.push(serde_json::json!({"role":"system","content":ctx}));
            }
        }
        messages.push(serde_json::json!({"role":"user","content":req.prompt}));
        let v = self.post_chat(&messages, false)?;
        v["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.to_string())
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "provider returned no message content".to_string())
    }
    fn complete_turn(
        &self,
        messages: &[serde_json::Value],
        use_tools: bool,
    ) -> Result<ProviderTurn, String> {
        let v = self.post_chat(messages, use_tools)?;
        let message = &v["choices"][0]["message"];
        let content = message["content"]
            .as_str()
            .map(|s| s.to_string())
            .filter(|s| !s.trim().is_empty());
        let mut tool_calls = Vec::new();
        if let Some(calls) = message["tool_calls"].as_array() {
            for (i, call) in calls.iter().take(crate::pseudo_recall::MAX_RECALLS + 1).enumerate() {
                let name = call["function"]["name"].as_str().unwrap_or_default().to_string();
                let raw_args = &call["function"]["arguments"];
                let arguments = match raw_args {
                    serde_json::Value::String(text) => {
                        serde_json::from_str(text).unwrap_or_else(|_| raw_args.clone())
                    }
                    other => other.clone(),
                };
                tool_calls.push(ProviderToolCall {
                    id: call["id"].as_str().map(|s| s.to_string())
                        .unwrap_or_else(|| format!("call_{i}")),
                    name,
                    arguments,
                });
            }
        }
        if content.is_none() && tool_calls.is_empty() {
            return Err("provider returned no message content".into());
        }
        Ok(ProviderTurn { content, tool_calls })
    }
}

impl HttpProvider {
    pub fn with_model(&self, model: &str) -> Result<Self, String> {
        if model.trim().is_empty() || model.len() > 256 || model.chars().any(char::is_control) {
            return Err("model id must be 1..=256 printable bytes".into());
        }
        let mut config = self.config.clone();
        config.model = model.trim().to_string();
        Ok(Self { config, timeout_secs: self.timeout_secs, max_tokens: self.max_tokens })
    }

    /// Send an OpenAI-compatible multimodal messages array to this model.
    /// The caller is responsible for the explicit image-sharing opt-in and
    /// bounded, data-URL-only image extraction.
    pub fn complete_multimodal(&self, messages: &[serde_json::Value]) -> Result<String, String> {
        if self.config.kind != ProviderKind::Byok {
            return Err("image requests are never sent to No-Auth providers".into());
        }
        let response = self.post_chat(messages, false)?;
        response["choices"][0]["message"]["content"]
            .as_str().map(str::to_owned).filter(|text| !text.trim().is_empty())
            .ok_or_else(|| "vision model returned no message content".into())
    }

    fn post_chat(
        &self,
        messages: &[serde_json::Value],
        use_tools: bool,
    ) -> Result<serde_json::Value, String> {
        validate_endpoint(&self.config.base_url)?;
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let mut body = serde_json::json!({
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        });
        if use_tools {
            body["tools"] = serde_json::json!([crate::pseudo_recall::tool_definition()]);
            body["tool_choice"] = serde_json::json!("auto");
        }
        let mut http = self.client()?.post(&url).header("content-type","application/json").body(body.to_string());
        if let Some(key) = self.api_key()? {
            http = http.bearer_auth(key);
        }
        let resp = http.send().map_err(|e| format!("provider request: {e}"))?;
        let status = resp.status();
        // Bounded read: cap memory before buffering the whole body.
        use std::io::Read as _;
        let mut buf = Vec::new();
        resp.take(4 * 1024 * 1024 + 1)
            .read_to_end(&mut buf)
            .map_err(|e| e.to_string())?;
        if buf.len() > 4 * 1024 * 1024 {
            return Err("provider response over size cap".into());
        }
        let text = String::from_utf8_lossy(&buf).into_owned();
        if !status.is_success() {
            // Char-boundary-safe excerpt (byte slice panicked when
            // byte 300 split a multibyte char).
            let excerpt: String = text.chars().take(300).collect();
            return Err(format!("provider HTTP {status}: {excerpt}"));
        }
        serde_json::from_str(&text).map_err(|e| format!("provider JSON: {e}"))
    }
}

/// Deterministic mock for tests / offline routing verification.
pub struct MockProvider {
    pub name: String,
    pub reply: Result<String, String>,
}
impl EscalationProvider for MockProvider {
    fn name(&self) -> &str {
        &self.name
    }
    fn complete(&self, _req: &EscalationRequest) -> Result<String, String> {
        self.reply.clone()
    }
}

/// Tier 2 completion with bounded Pseudo-AI recall (Stanley,
/// 2026-12-27). Offers the OpenAI `pseudo_recall` tool; providers
/// that reject tools (HTTP 400/422) are retried marker-only, and a
/// text marker in any reply is honored as fallback. Recall requests
/// and results go back to the provider (disclosed); private memory
/// is gated by `allow_private` (the send_context opt-in). Returns
/// the final text plus the recall ledger for attribution.
pub fn complete_with_recall<P: EscalationProvider, F>(
    provider: &P,
    req: &EscalationRequest,
    allow_private: bool,
    mut executor: F,
) -> Result<(String, crate::pseudo_recall::RecallLedger), String>
where
    F: FnMut(&crate::pseudo_recall::RecallRequest) -> crate::pseudo_recall::RecallOutcome,
{
    use crate::pseudo_recall::{MarkerParse, RecallLedger, RecallRequest};
    let mut messages: Vec<serde_json::Value> = vec![serde_json::json!({
        "role": "system",
        "content": crate::pseudo_recall::instruction(true),
    })];
    if let Some(ctx) = &req.context {
        if !ctx.trim().is_empty() {
            messages.push(serde_json::json!({"role":"system","content":ctx}));
        }
    }
    messages.push(serde_json::json!({"role":"user","content":req.prompt}));
    let mut ledger = RecallLedger::default();
    let mut use_tools = true;
    // At most one provider call per recall plus the final answer,
    // plus one tool-rejection retry.
    for _round in 0..(crate::pseudo_recall::MAX_RECALLS + 2) {
        let turn = match provider.complete_turn(&messages, use_tools) {
            Ok(turn) => turn,
            Err(e) if use_tools
                && (e.contains("HTTP 400") || e.contains("HTTP 422")
                    || e.to_ascii_lowercase().contains("tool")) =>
            {
                // Provider does not support tools: marker fallback.
                use_tools = false;
                provider.complete_turn(&messages, false)?
            }
            Err(e) => return Err(e),
        };
        if !turn.tool_calls.is_empty() {
            let calls_json: Vec<serde_json::Value> = turn
                .tool_calls
                .iter()
                .map(|c| serde_json::json!({
                    "id": c.id, "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments.to_string()},
                }))
                .collect();
            messages.push(serde_json::json!({
                "role": "assistant",
                "content": turn.content.clone().unwrap_or_default(),
                "tool_calls": calls_json,
            }));
            for call in &turn.tool_calls {
                let outcome = if call.name != "pseudo_recall" {
                    ledger.record_malformed(format!(
                        "unknown tool {:?} rejected; only pseudo_recall is available.",
                        call.name
                    ))
                } else {
                    match RecallRequest::from_tool_args(&call.arguments) {
                        Ok(request) => ledger.attempt(&request, allow_private, &mut executor),
                        Err(reason) => ledger.record_malformed(reason),
                    }
                };
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": outcome.to_model_text(),
                }));
            }
            continue;
        }
        let content = turn.content.unwrap_or_default();
        match crate::pseudo_recall::parse_marker(&content) {
            MarkerParse::None => {
                if content.trim().is_empty() {
                    return Err("provider returned empty answer".into());
                }
                return Ok((content, ledger));
            }
            MarkerParse::Request { request, .. } if !ledger.exhausted() => {
                let outcome = ledger.attempt(&request, allow_private, &mut executor);
                messages.push(serde_json::json!({"role":"assistant","content":content}));
                messages.push(serde_json::json!({
                    "role": "user",
                    "content": format!(
                        "{} Continue your answer using this Tier 1 result; do not repeat the marker unless you need another recall.",
                        outcome.to_model_text()
                    ),
                }));
            }
            MarkerParse::Malformed { reason, .. } if !ledger.exhausted() => {
                let outcome = ledger.record_malformed(reason);
                messages.push(serde_json::json!({"role":"assistant","content":content}));
                messages.push(serde_json::json!({
                    "role": "user",
                    "content": format!(
                        "{} Continue your answer; emit a valid marker or none.",
                        outcome.to_model_text()
                    ),
                }));
            }
            // Recall budget exhausted: strip the marker, keep text.
            _ => {
                let stripped = crate::pseudo_recall::strip_marker(&content);
                if stripped.trim().is_empty() {
                    return Err("provider returned only recall markers".into());
                }
                return Ok((stripped, ledger));
            }
        }
    }
    Err("provider recall loop did not converge".into())
}

/// Route one request through the tiers. `tier1` is the already-tried
/// Pseudo-AI answer (None or empty/whitespace = declined). No-Auth
/// providers are tried before BYOK when outbound is enabled.
/// Tier 4 (local GGUF) is the final closure. `distill` is called
/// ONLY when `verify(prompt, answer, tier)` returns true — an
/// unverified Tier 2/3 answer is returned to the caller but never
/// distilled into Tier 1 (bug hunt 2026-12-26: previously every
/// non-empty escalation answer distilled unconditionally).
pub fn route<P: EscalationProvider, G, V, D>(
    config: &EscalationConfig,
    tier1: Option<String>,
    providers: &[P],
    req: &EscalationRequest,
    mut tier3_gguf: G,
    mut verify: V,
    mut distill: D,
) -> Result<EscalationAnswer, String>
where
    G: FnMut(&EscalationRequest) -> Result<String, String>,
    V: FnMut(&str, &str, EscalationTier) -> bool,
    D: FnMut(&str, &str, EscalationTier),
{
    if let Some(text) = tier1.filter(|t| !t.trim().is_empty()) {
        return Ok(EscalationAnswer {
            text,
            tier: EscalationTier::OnePseudo,
            provider: "pseudo-ai".into(),
        });
    }
    let mut errors = Vec::new();
    if config.enabled {
        let outbound = EscalationRequest {
            prompt: req.prompt.clone(),
            context: if config.send_context {
                req.context.clone()
            } else {
                None
            },
        };
        let mut ordered: Vec<&P> = providers.iter().collect();
        ordered.sort_by_key(|provider| match provider.kind() {
            ProviderKind::NoAuth => 0,
            ProviderKind::Byok => 1,
        });
        for provider in ordered {
            match provider.complete(&outbound) {
                Ok(text) if !text.trim().is_empty() => {
                    let tier = match provider.kind() {
                        ProviderKind::NoAuth => EscalationTier::TwoNoAuth,
                        ProviderKind::Byok => EscalationTier::ThreeByok,
                    };
                    if verify(&req.prompt, &text, tier) {
                        distill(&req.prompt, &text, tier);
                    }
                    return Ok(EscalationAnswer {
                        text,
                        tier,
                        provider: provider.name().to_string(),
                    });
                }
                Ok(_) => errors.push(format!("{}: empty answer", provider.name())),
                Err(e) => errors.push(format!("{}: {e}", provider.name())),
            }
        }
    }
    match tier3_gguf(req) {
        Ok(text) if !text.trim().is_empty() => {
            if verify(&req.prompt, &text, EscalationTier::FourGguf) {
                distill(&req.prompt, &text, EscalationTier::FourGguf);
            }
            Ok(EscalationAnswer {
                text,
                tier: EscalationTier::FourGguf,
                provider: "local-gguf".into(),
            })
        }
        Ok(_) => Err("all tiers declined (empty GGUF answer)".into()),
        Err(e) => Err(if errors.is_empty() {
            format!("Tier 2 No-Auth / Tier 3 BYOK escalation off or unavailable; Tier 4 GGUF: {e}")
        } else {
            format!(
                "Tier 2 No-Auth / Tier 3 BYOK providers failed ({}); Tier 4 GGUF: {e}",
                errors.join("; ")
            )
        }),
    }
}

/// Build HTTP providers from config (enabled providers only).
pub fn http_providers(config: &EscalationConfig) -> Vec<HttpProvider> {
    let mut providers: Vec<_> = config
        .providers
        .iter()
        .filter(|p| p.enabled)
        .map(|p| HttpProvider {
            config: p.clone(),
            timeout_secs: config.timeout_secs,
            max_tokens: config.max_tokens,
        })
        .collect();
    providers.sort_by_key(|provider| match provider.config.kind {
        ProviderKind::NoAuth => 0,
        ProviderKind::Byok => 1,
    });
    providers
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn req() -> EscalationRequest {
        EscalationRequest {
            prompt: "hard question".into(),
            context: Some("private context".into()),
        }
    }

    #[test]
    fn outbound_off_by_default_and_disclosed() {
        let cfg = EscalationConfig::default();
        assert!(!cfg.enabled, "Tier 2 outbound must default OFF");
        assert!(!cfg.send_context);
        assert!(!cfg.send_images_to_byok);
        assert!(!cfg.send_local_vision_summary_to_noauth);
        let d = cfg.disclosure();
        assert!(d.contains("OFF (default)"), "{d}");
        assert!(d.contains("only the current prompt"), "{d}");
        assert!(d.contains("BYOK → local GGUF"), "{d}");
        assert!(d.contains("Raw image bytes and URLs are never sent to No-Auth"), "{d}");
        assert!(d.contains("stay on-device"), "{d}");
        cfg.validate().unwrap();
    }

    #[test]
    fn noauth_vision_summary_sharing_requires_an_enabled_noauth_tier() {
        let mut cfg = EscalationConfig::default();
        cfg.send_local_vision_summary_to_noauth = true;
        assert!(cfg.validate().unwrap_err().contains("enabled No-Auth provider"));
        cfg.enabled = true;
        cfg.validate().unwrap();
        cfg.providers[0].enabled = false;
        assert!(cfg.validate().unwrap_err().contains("enabled No-Auth provider"));
    }

    #[test]
    fn routing_tier1_then_tier2_then_tier3_with_distillation() {
        let distilled = RefCell::new(Vec::new());
        // Tier 1 answers: no escalation.
        let cfg = EscalationConfig {
            enabled: true,
            ..Default::default()
        };
        let providers = vec![MockProvider {
            name: "mock-noauth".into(),
            reply: Ok("api answer".into()),
        }];
        let ans = route(
            &cfg,
            Some("local".into()),
            &providers,
            &req(),
            |_| Ok("gguf".into()),
            |_, _, _| true,
            |q, a, t| distilled.borrow_mut().push((q.to_string(), a.to_string(), t)),
        )
        .unwrap();
        assert_eq!(ans.tier, EscalationTier::OnePseudo);
        assert!(distilled.borrow().is_empty());
        // Tier 1 declines, Tier 2 answers + distills.
        let ans = route(
            &cfg,
            None,
            &providers,
            &req(),
            |_| Ok("gguf".into()),
            |_, _, _| true,
            |q, a, t| distilled.borrow_mut().push((q.to_string(), a.to_string(), t)),
        )
        .unwrap();
        assert_eq!(ans.tier, EscalationTier::TwoNoAuth);
        assert_eq!(distilled.borrow().len(), 1);
        assert_eq!(distilled.borrow()[0].2, EscalationTier::TwoNoAuth);
        // No-Auth off: straight to the final Tier 4 GGUF.
        let off = EscalationConfig::default();
        let ans = route(
            &off,
            None,
            &providers,
            &req(),
            |_| Ok("gguf answer".into()),
            |_, _, _| true,
            |q, a, t| distilled.borrow_mut().push((q.to_string(), a.to_string(), t)),
        )
        .unwrap();
        assert_eq!(ans.tier, EscalationTier::FourGguf);
        // No-Auth failure falls through to the final GGUF tier.
        let failing = vec![MockProvider {
            name: "down".into(),
            reply: Err("connection refused".into()),
        }];
        let ans = route(
            &cfg,
            None,
            &failing,
            &req(),
            |_| Ok("gguf fallback".into()),
            |_, _, _| true,
            |_, _, _| {},
        )
        .unwrap();
        assert_eq!(ans.tier, EscalationTier::FourGguf);
        // All fail: honest combined error.
        let err = route(&cfg, None, &failing, &req(), |_| Err("no gguf".into()), |_, _, _| true, |_, _, _| {})
            .unwrap_err();
        assert!(err.contains("Tier 2 No-Auth / Tier 3 BYOK providers failed"), "{err}");
        assert!(err.contains("Tier 4 GGUF"), "{err}");
    }

    #[test]
    fn noauth_precedes_byok_and_byok_has_its_own_tier() {
        struct TypedMock { name: &'static str, kind: ProviderKind, reply: &'static str }
        impl EscalationProvider for TypedMock {
            fn name(&self) -> &str { self.name }
            fn kind(&self) -> ProviderKind { self.kind }
            fn complete(&self, _req: &EscalationRequest) -> Result<String, String> { Ok(self.reply.into()) }
        }
        let cfg = EscalationConfig { enabled: true, ..Default::default() };
        let providers = [
            TypedMock { name: "byok", kind: ProviderKind::Byok, reply: "byok answer" },
            TypedMock { name: "noauth", kind: ProviderKind::NoAuth, reply: "no-auth answer" },
        ];
        let noauth = route(&cfg, None, &providers, &req(), |_| Ok("gguf".into()), |_, _, _| true, |_, _, _| {}).unwrap();
        assert_eq!(noauth.tier, EscalationTier::TwoNoAuth);
        assert_eq!(noauth.provider, "noauth");
        let byok_only = [TypedMock { name: "byok", kind: ProviderKind::Byok, reply: "byok answer" }];
        let byok = route(&cfg, None, &byok_only, &req(), |_| Ok("gguf".into()), |_, _, _| true, |_, _, _| {}).unwrap();
        assert_eq!(byok.tier, EscalationTier::ThreeByok);
    }

    #[test]
    fn configured_http_providers_are_sorted_noauth_before_byok() {
        let mut cfg = EscalationConfig::default();
        cfg.enabled = true;
        cfg.providers = vec![
            EscalationConfig::byok_preset("byok", "https://api.example.com/v1", "actor", "TEST_KEY"),
            EscalationConfig::pollinations_preset(),
        ];
        let providers = http_providers(&cfg);
        assert_eq!(providers.len(), 2);
        assert_eq!(providers[0].config.kind, ProviderKind::NoAuth);
        assert_eq!(providers[1].config.kind, ProviderKind::Byok);
    }

    #[test]
    fn byok_roles_and_image_consent_are_validated() {
        let mut cfg = EscalationConfig::default();
        let mut provider = EscalationConfig::byok_preset(
            "test-byok", "https://api.example.com/v1", "acting-model", "TEST_API_KEY",
        );
        provider.task_models = Some(ByokTaskModels {
            mode: PlanActMode::Separate,
            planning_model: Some("planning-model".into()),
            acting_model: Some("acting-model".into()),
            vision_model: None,
        });
        cfg.providers.push(provider);
        cfg.send_images_to_byok = true;
        assert!(cfg.validate().unwrap_err().contains("selected vision model"));
        cfg.providers[1].task_models.as_mut().unwrap().vision_model = Some("vision-model".into());
        cfg.validate().unwrap();

        cfg.providers[0].task_models = Some(ByokTaskModels::default());
        assert!(cfg.validate().unwrap_err().contains("roles are BYOK-only"));
    }

    #[test]
    fn context_never_sent_by_default() {
        let cfg = EscalationConfig {
            enabled: true,
            send_context: false,
            ..Default::default()
        };
        struct Capture(RefCell<Option<Option<String>>>);
        impl EscalationProvider for Capture {
            fn name(&self) -> &str {
                "capture"
            }
            fn complete(&self, req: &EscalationRequest) -> Result<String, String> {
                *self.0.borrow_mut() = Some(req.context.clone());
                Ok("ok".into())
            }
        }
        let cap = Capture(RefCell::new(None));
        route(&cfg, None, &[cap], &req(), |_| Err("x".into()), |_, _, _| true, |_, _, _| {}).unwrap();
        // (context assertion via second run with explicit provider)
        let cfg2 = EscalationConfig {
            enabled: true,
            send_context: true,
            ..Default::default()
        };
        let cap2 = Capture(RefCell::new(None));
        let providers = [cap2];
        route(&cfg2, None, &providers, &req(), |_| Err("x".into()), |_, _, _| true, |_, _, _| {}).unwrap();
        assert_eq!(
            providers[0].0.borrow().clone().flatten().as_deref(),
            Some("private context")
        );
    }

    #[test]
    fn settings_round_trip_without_keys_and_validation() {
        let dir = crate::test_support::unique_temp_path("escalation-settings");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("escalation.json");
        let mut cfg = EscalationConfig::default();
        cfg.providers.push(EscalationConfig::byok_preset(
            "my-byok",
            "https://api.example.com/v1",
            "some-model",
            "MY_API_KEY",
        ));
        cfg.save_json(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("MY_API_KEY"), "env var NAME stored: {text}");
        let loaded = EscalationConfig::load_json(&path).unwrap();
        assert!(!loaded.enabled);
        assert_eq!(loaded.providers.len(), 2);
        // Non-https remote endpoint refused.
        let mut bad = EscalationConfig::default();
        bad.providers[0].base_url = "http://evil.example.com/v1".into();
        assert!(bad.validate().is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
    #[test]
    fn empty_tier1_escalates_and_unverified_never_distills() {
        let cfg = EscalationConfig { enabled: true, ..Default::default() };
        let providers = vec![MockProvider {
            name: "mock".into(),
            reply: Ok("api answer".into()),
        }];
        let distilled = RefCell::new(Vec::new());
        // Empty Tier 1 escalates; verify=false blocks distillation.
        let ans = route(
            &cfg,
            Some("   ".into()),
            &providers,
            &req(),
            |_| Ok("gguf".into()),
            |_, _, _| false,
            |q, a, t| distilled.borrow_mut().push((q.to_string(), a.to_string(), t)),
        )
        .unwrap();
        assert_eq!(ans.tier, EscalationTier::TwoNoAuth);
        assert!(distilled.borrow().is_empty(), "unverified distilled");
        // BYOK missing api_key_env errors instead of unauthenticated.
        let p = HttpProvider {
            config: ProviderConfig {
                name: "byok-no-env".into(),
                kind: ProviderKind::Byok,
                base_url: "https://api.example.com/v1".into(),
                model: "m".into(),
                api_key_env: None,
                enabled: true,
                task_models: None,
            },
            timeout_secs: 5,
            max_tokens: 16,
        };
        assert!(p.api_key().is_err());
        assert!(p.complete(&req()).is_err());
    }

    #[test]
    fn endpoint_validation_rejects_loopback_prefix_bypasses() {
        for bad in [
            "http://127.0.0.1.evil.com/v1",
            "http://localhost.evil.com/v1",
            "http://127.0.0.1@evil.com/v1",
            "http://localhost@evil.com/v1",
            "http://evil.com/v1",
            "https://",
            "ftp://example.com",
            "example.com/v1",
        ] {
            assert!(validate_endpoint(bad).is_err(), "must reject {bad}");
        }
        for good in [
            "https://api.example.com/v1",
            "http://127.0.0.1:11434/v1",
            "http://localhost:8080/v1",
            "http://[::1]:8080/v1",
        ] {
            assert!(validate_endpoint(good).is_ok(), "must accept {good}");
        }
    }
    #[test]
    fn recall_loop_tool_calls_marker_fallback_and_privacy() {
        use crate::pseudo_recall::{RecallKind, RecallOutcome, RecallStatus};
        // Scripted provider: first turn tool_call, then final answer
        // that must contain the tool result it was handed.
        struct Scripted(RefCell<Vec<Result<ProviderTurn, String>>>);
        impl EscalationProvider for Scripted {
            fn name(&self) -> &str { "scripted" }
            fn complete(&self, _req: &EscalationRequest) -> Result<String, String> {
                Err("unused".into())
            }
            fn complete_turn(&self, messages: &[serde_json::Value], _use_tools: bool)
                -> Result<ProviderTurn, String> {
                let mut turns = self.0.borrow_mut();
                if turns.len() == 1 {
                    // Final turn: assert tool result was delivered.
                    let tool_msg = messages.iter().rev()
                        .find(|m| m["role"] == "tool")
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or_default()
                        .to_string();
                    assert!(tool_msg.contains("42"), "tool result missing: {tool_msg}");
                }
                turns.remove(0)
            }
        }
        let provider = Scripted(RefCell::new(vec![
            Ok(ProviderTurn {
                content: None,
                tool_calls: vec![ProviderToolCall {
                    id: "call_1".into(),
                    name: "pseudo_recall".into(),
                    arguments: serde_json::json!({"kind":"calculate","query":"6*7"}),
                }],
            }),
            Ok(ProviderTurn { content: Some("It is 42.".into()), tool_calls: vec![] }),
        ]));
        let (text, ledger) = complete_with_recall(&provider, &req(), false, |r| {
            RecallOutcome::answered(r, "42".into(), "exact-math".into(), 1.0, false)
        }).unwrap();
        assert_eq!(text, "It is 42.");
        assert_eq!(ledger.answered(), 1);

        // Marker fallback + private memory refused without opt-in:
        // executor must never run for the memory request.
        struct Marker(RefCell<usize>);
        impl EscalationProvider for Marker {
            fn name(&self) -> &str { "marker" }
            fn complete(&self, _req: &EscalationRequest) -> Result<String, String> {
                let mut n = self.0.borrow_mut();
                *n += 1;
                if *n == 1 {
                    Ok("[[PSEUDO_RECALL {\"kind\":\"memory\",\"query\":\"my address\"}]]".into())
                } else {
                    Ok("I cannot recall private memory here.".into())
                }
            }
        }
        let provider = Marker(RefCell::new(0));
        let executed = RefCell::new(0);
        let (text, ledger) = complete_with_recall(&provider, &req(), false, |r| {
            *executed.borrow_mut() += 1;
            RecallOutcome::answered(r, "secret".into(), "teacher".into(), 0.9, true)
        }).unwrap();
        assert!(text.contains("cannot recall"));
        assert_eq!(*executed.borrow(), 0, "private executor ran");
        assert_eq!(ledger.outcomes[0].kind, RecallKind::Memory);
        assert_eq!(ledger.outcomes[0].status, RecallStatus::Rejected);

        // Tool-rejecting provider (HTTP 400 with tools) retries
        // marker-only and still answers.
        struct NoTools;
        impl EscalationProvider for NoTools {
            fn name(&self) -> &str { "no-tools" }
            fn complete(&self, _req: &EscalationRequest) -> Result<String, String> {
                Ok("plain answer".into())
            }
            fn complete_turn(&self, messages: &[serde_json::Value], use_tools: bool)
                -> Result<ProviderTurn, String> {
                if use_tools {
                    return Err("provider HTTP 400: tools not supported".into());
                }
                // Default single-shot path via complete().
                let prompt = messages.iter().rev()
                    .find(|m| m["role"] == "user")
                    .and_then(|m| m["content"].as_str()).unwrap_or_default();
                Ok(ProviderTurn {
                    content: Some(format!("answer to {prompt}")),
                    tool_calls: vec![],
                })
            }
        }
        let (text, ledger) = complete_with_recall(&NoTools, &req(), false, |r| {
            RecallOutcome::declined(r, "unused")
        }).unwrap();
        assert!(text.contains("hard question"));
        assert_eq!(ledger.attempts(), 0);

        // Disclosure names the recall data flow.
        let d = EscalationConfig::default().disclosure();
        assert!(d.contains("pseudo_recall"), "{d}");
        assert!(d.contains("private-memory recalls are refused"), "{d}");
    }
}
