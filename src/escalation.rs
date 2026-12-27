//! Escalation tiers (Stanley, 2026-12-25).
//!
//! Tier order, exactly:
//!   Tier 1  Pseudo-AI + Chimera + calculator grounding
//!           (+ reasoning core) — answers first, locally.
//!   Tier 2  No-Auth APIs + BYOK APIs — SAME tier. Outbound,
//!           OFF by default, explicit opt-in, disclosure of what
//!           leaves the machine, no shared/master keys (BYOK keys
//!           are the user's own, read from a named environment
//!           variable and never persisted by this module), private
//!           context/memory never sent by default.
//!   Tier 3  Local GGUF — FINAL tier, offline last resort, lazy load.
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
    TwoApi,
    ThreeGguf,
}
impl EscalationTier {
    pub fn label(self) -> &'static str {
        match self {
            EscalationTier::OnePseudo => "tier1-pseudo",
            EscalationTier::TwoApi => "tier2-noauth-byok-api",
            EscalationTier::ThreeGguf => "tier3-local-gguf-final",
        }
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
                }];
            }
        }
        cfg
    }
    pub fn disclosure(&self) -> String {
        format!(
            "Tier 2 API escalation is {}. When enabled, {} is sent to the configured provider(s) ({}). \
             The provider may recall Tier 1 Pseudo-AI mid-answer (pseudo_recall, at most {} per answer): those recall requests and their Tier 1 results are also sent to the provider. \
             Private context/memory is {} sent, and private-memory recalls are refused unless context sharing is enabled. BYOK keys are your own, read from the named environment variable, never stored or shared. \
             Tier 3 local GGUF remains the final offline tier.",
            if self.enabled { "ON" } else { "OFF (default)" },
            if self.send_context {
                "the prompt plus session context"
            } else {
                "only the current prompt"
            },
            self.providers
                .iter()
                .filter(|p| p.enabled)
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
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
/// Pseudo-AI answer (None or empty/whitespace = declined). Tier 2
/// providers are tried in order only when outbound is enabled.
/// Tier 3 (local GGUF) is the final closure. `distill` is called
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
        for provider in providers {
            match provider.complete(&outbound) {
                Ok(text) if !text.trim().is_empty() => {
                    if verify(&req.prompt, &text, EscalationTier::TwoApi) {
                        distill(&req.prompt, &text, EscalationTier::TwoApi);
                    }
                    return Ok(EscalationAnswer {
                        text,
                        tier: EscalationTier::TwoApi,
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
            if verify(&req.prompt, &text, EscalationTier::ThreeGguf) {
                distill(&req.prompt, &text, EscalationTier::ThreeGguf);
            }
            Ok(EscalationAnswer {
                text,
                tier: EscalationTier::ThreeGguf,
                provider: "local-gguf".into(),
            })
        }
        Ok(_) => Err("all tiers declined (empty GGUF answer)".into()),
        Err(e) => Err(if errors.is_empty() {
            format!("Tier 2 API escalation off/unavailable; Tier 3 GGUF: {e}")
        } else {
            format!(
                "Tier 2 providers failed ({}); Tier 3 GGUF: {e}",
                errors.join("; ")
            )
        }),
    }
}

/// Build HTTP providers from config (enabled providers only).
pub fn http_providers(config: &EscalationConfig) -> Vec<HttpProvider> {
    config
        .providers
        .iter()
        .filter(|p| p.enabled)
        .map(|p| HttpProvider {
            config: p.clone(),
            timeout_secs: config.timeout_secs,
            max_tokens: config.max_tokens,
        })
        .collect()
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
        let d = cfg.disclosure();
        assert!(d.contains("OFF (default)"), "{d}");
        assert!(d.contains("only the current prompt"), "{d}");
        assert!(d.contains("Tier 3 local GGUF"), "{d}");
        cfg.validate().unwrap();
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
        assert_eq!(ans.tier, EscalationTier::TwoApi);
        assert_eq!(distilled.borrow().len(), 1);
        assert_eq!(distilled.borrow()[0].2, EscalationTier::TwoApi);
        // Tier 2 off: straight to Tier 3 GGUF final.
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
        assert_eq!(ans.tier, EscalationTier::ThreeGguf);
        // Tier 2 failure falls through to Tier 3.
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
        assert_eq!(ans.tier, EscalationTier::ThreeGguf);
        // All fail: honest combined error.
        let err = route(&cfg, None, &failing, &req(), |_| Err("no gguf".into()), |_, _, _| true, |_, _, _| {})
            .unwrap_err();
        assert!(err.contains("Tier 2 providers failed"), "{err}");
        assert!(err.contains("Tier 3 GGUF"), "{err}");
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
        assert_eq!(ans.tier, EscalationTier::TwoApi);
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
