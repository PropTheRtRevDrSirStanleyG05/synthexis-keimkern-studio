//! Local OpenAI-compatible HTTP API for Orion-Synthexis combined
//! intelligence: pseudo-AI/conversational cascade tiers answer first,
//! KeimKern core generation only on escalation (see
//! docs/orion-synthexis-api.md).
//!
//! Std-only HTTP/1.1 server (no new dependencies): `GET /health`,
//! `GET /v1/models`, `POST /v1/chat/completions` (JSON + SSE streaming),
//! `POST /v1/completions`. Binds localhost by default; LAN bind is opt-in
//! and should be paired with `--token`. Role selection: model ids
//! `keimkern`, `keimkern-chat`, `keimkern-code`, `keimkern-tool`,
//! `keimkern-text`, or an explicit `"role"` field in the request body.
//! Chimera state is shared per (model id, session id) across pseudo
//! and generated tiers (src/session_state.rs): pseudo turns absorb
//! into the recurrence, generation inherits it, verifier-passed
//! generated answers feed pseudo memory. Constant-size state, no KV
//! growth; generation serialized behind a mutex.

pub use crate::pseudo_ai;
#[path = "pseudo_more_ml.rs"]
pub mod pseudo_more_ml;
#[path = "pseudo_more_symbolic.rs"]
pub mod pseudo_more_symbolic;
#[path = "pseudo_more_media.rs"]
pub mod pseudo_more_media;
pub use crate::conversational;
pub use crate::natural_intent;
pub use crate::pseudo_tools;
use conversational::ConversationalEngine;
use pseudo_ai::PseudoEngine;
use crate::session_state::{
    apply_snapshot, snapshot_engine, SessionStore, UnifiedSession,
};
use std::collections::HashMap;
use crate::cascade::{rule_answer, ExactCache};
use crate::core_multimodal::{
    base64_decode, generate_with_media, project_audio_bytes, project_image_bytes, CoreMediaToken,
};
use crate::keimkern::{
    load_checkpoint, KeimModel, KeimState, SamplingParams, ROLE_CHAT,
    ROLE_CODE, ROLE_TEXT, ROLE_TOOL,
};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
pub struct ApiConfig {
    /// Bind address, e.g. "127.0.0.1:8765" (default) or "0.0.0.0:8765" (LAN).
    pub addr: String,
    pub checkpoint: String,
    /// Optional bearer token; required on every request when set.
    pub token: Option<String>,
    /// Optional directory for unified-session persistence
    /// (KEIMSES1 files); env KEIMKERN_SESSION_DIR also honored.
    pub session_dir: Option<String>,
    /// Directory of seeded experts (.keimseed/.keimnsd), scanned
    /// header-only at startup for /v1/orion-synthexis/experts.
    /// Env KEIMKERN_LIBRARY_DIR also honored; otherwise a few
    /// conventional locations are probed (see resolve_library_dir).
    pub library_dir: Option<String>,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            addr: "127.0.0.1:8765".to_string(),
            checkpoint: "keimkern-scaled.ckpt".to_string(),
            token: None,
            session_dir: None,
            library_dir: None,
        }
    }
}

pub struct ApiServer {
    pub addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ApiServer {
    pub fn stop(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Wake the accept loop so it can observe shutdown.
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Default)]
struct ApiStats {
    requests: u64,
    expert_wakes: u64,
    tiers: HashMap<String, u64>,
}
struct Shared {
    model: Mutex<KeimModel>,
    checkpoint: String,
    token: Option<String>,
    pseudo: Mutex<PseudoEngine>,
    pseudo_symbolic: Mutex<pseudo_more_symbolic::SymbolicEngine>,
    /// Adaptive tool planner for natural tool routes (plan only;
    /// execution stays sandbox/MCP-owned).
    tools: Mutex<pseudo_tools::ToolRouter>,
    cache: Mutex<ExactCache>,
    sessions: Mutex<HashMap<String, ConversationalEngine>>,
    /// Unified pseudo<->real session state per (model id, session id).
    store: Mutex<SessionStore>,
    stats: Mutex<ApiStats>,
    library_dir: Option<String>,
    library_error: Option<String>,
    experts: Vec<ExpertInfo>,
}
impl Shared {
    fn record(&self, tier: &str, expert_wakes: u64) {
        let mut st = self.stats.lock().unwrap();
        st.requests += 1;
        st.expert_wakes += expert_wakes;
        *st.tiers.entry(tier.to_string()).or_insert(0) += 1;
    }
    fn pseudo_bytes(&self) -> usize {
        self.pseudo.lock().unwrap().resident_bytes()
            + self.pseudo_symbolic.lock().unwrap().resident_bytes()
            + pseudo_more_ml::resident_bytes()
            + pseudo_more_media::resident_bytes()
            + natural_intent::resident_bytes()
            + self.tools.lock().unwrap().resident_bytes()
            + self.cache.lock().unwrap().bytes
    }
    /// Round-2 pseudo mechanisms (symbolic/ML/media); spam/abuse
    /// filters excluded per Stanley 2026-12-12.
    fn pseudo_more(&self, query: &str)
        -> Option<(String, f32, &'static str)> {
        if let Some(a) = self.pseudo_symbolic.lock().unwrap()
            .answer(query) {
            return Some((a.text, a.confidence, a.mechanism)); }
        if let Some(a) = pseudo_more_ml::answer(query) {
            return Some((a.text, a.confidence, a.mechanism)); }
        pseudo_more_media::answer(query)
            .map(|a| (a.text, a.confidence, a.mechanism))
    }
}


/// One seeded expert in the library directory. Header-only metadata:
/// scanning never loads weights, so listing/selecting a multi-GB
/// flagship costs kilobytes of RAM (docs/demo.md).
#[derive(Clone, Debug)]
struct ExpertInfo {
    id: String,
    file: String,
    path: String,
    kind: &'static str, // "keimseed" | "keimnsd-native"
    bytes: u64,
    tensors: Option<usize>,
    layers: Option<usize>,
    hidden: Option<usize>,
    weights: Option<u64>,
    mlp_only: bool,
    conductor_compatible: bool,
    runnable_via: &'static str,
    run_command: String,
    error: Option<String>,
}
impl ExpertInfo {
    fn to_json(&self) -> Value {
        json!({
            "id": self.id, "file": self.file, "path": self.path,
            "kind": self.kind, "bytes": self.bytes,
            "gib": (self.bytes as f64 / 1073741824.0 * 1000.0).round() / 1000.0,
            "tensors": self.tensors, "layers": self.layers,
            "hidden": self.hidden, "weights": self.weights,
            "approx_bpw": self.weights.filter(|w| *w > 0)
                .map(|w| (self.bytes as f64 * 8.0 / w as f64 * 1000.0).round() / 1000.0),
            "mlp_only": self.mlp_only,
            "conductor_compatible": self.conductor_compatible,
            "runnable_via": self.runnable_via,
            "run_command": self.run_command,
            "error": self.error,
        })
    }
}

fn resolve_library_dir(config: &ApiConfig) -> Option<String> {
    if let Some(d) = &config.library_dir { return Some(d.clone()); }
    if let Ok(d) = std::env::var("KEIMKERN_LIBRARY_DIR") {
        if !d.is_empty() { return Some(d); }
    }
    let mut cands = vec!["seedify-library".to_string(),
                         "../seedify-library".to_string()];
    if let Ok(home) = std::env::var("HOME") {
        cands.push(format!("{home}/workspace/seedify-library"));
    }
    cands.into_iter().find(|d| std::path::Path::new(d).is_dir())
}

/// Cheap .keimnsd header peek: magic/version + tensor count via seek
/// past the metadata section (open_native_seed would read up to
/// 64 MiB of front matter per file; listing must stay near-free).
fn native_tensor_count(path: &str) -> Result<usize, String> {
    use std::io::{Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut head = [0u8; 28];
    f.read_exact(&mut head).map_err(|e| e.to_string())?;
    if &head[..8] != b"KEIMNSD1" { return Err("bad KEIMNSD1 magic".into()); }
    let meta_len = u64::from_le_bytes(head[20..28].try_into().unwrap());
    f.seek(SeekFrom::Start(28 + meta_len)).map_err(|e| e.to_string())?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(n) as usize)
}

fn scan_library(dir: &str) -> Result<Vec<ExpertInfo>, String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read library dir {dir}: {e}"))?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".keimseed") || n.ends_with(".keimnsd"))
        .collect();
    names.sort();
    let mut out = Vec::new();
    for file in names {
        let path = format!("{}/{}", dir.trim_end_matches('/'), file);
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let id = file.trim_end_matches(".keimseed")
                     .trim_end_matches(".keimnsd").to_string();
        let mut info = ExpertInfo {
            id: id.clone(), file: file.clone(), path: path.clone(),
            kind: if file.ends_with(".keimnsd") { "keimnsd-native" } else { "keimseed" },
            bytes, tensors: None, layers: None, hidden: None,
            weights: None, mlp_only: false, conductor_compatible: false,
            runnable_via: "unavailable", run_command: String::new(),
            error: None,
        };
        if info.kind == "keimnsd-native" {
            match native_tensor_count(&path) {
                Ok(n) => info.tensors = Some(n),
                Err(e) => info.error = Some(e),
            }
            if id.to_ascii_lowercase().contains("bitnet") {
                info.runnable_via = "native-bitnet-runner";
                info.run_command = format!(
                    "rustc --edition=2021 -O examples/native_export.rs -o /tmp/native_export && /tmp/native_export run-bitnet {path} \"The capital of France is\" 16");
            } else {
                // No Bonsai/Maple native runner is claimed
                // (docs/native-runners.md): exact/stock GGUF export
                // is the runnable path.
                info.runnable_via = "gguf-export (no native runner claimed)";
                info.run_command = format!(
                    "rustc --edition=2021 -O examples/native_export.rs -o /tmp/native_export && /tmp/native_export export {path} /tmp/{id}.gguf stock");
            }
        } else {
            match crate::seedify::open_seed_file(&path) {
                Ok(seed) => {
                    info.tensors = Some(seed.tensors.len());
                    let mut weights: u64 = 0;
                    let mut max_layer: Option<usize> = None;
                    let (mut has_mlp, mut has_attn_or_embed) = (false, false);
                    for t in &seed.tensors {
                        weights = weights.saturating_add(
                            t.shape.iter().fold(1u64, |a, d| a.saturating_mul(*d as u64)));
                        let n = t.name.to_ascii_lowercase();
                        if n.contains("ffn") || n.contains("mlp") { has_mlp = true; }
                        if n.contains("attn") || n.contains("embed")
                            || n.contains("token_embd") || n.contains("lm_head")
                            || n == "output.weight" { has_attn_or_embed = true; }
                        for prefix in ["blk.", "model.layers."] {
                            if let Some(rest) = n.strip_prefix(prefix) {
                                if let Some((num, _)) = rest.split_once('.') {
                                    if let Ok(l) = num.parse::<usize>() {
                                        max_layer = Some(max_layer.map_or(l, |m: usize| m.max(l)));
                                    }
                                }
                            }
                        }
                        if (n.ends_with("output_norm.weight")
                            || n.ends_with("ffn_norm.weight")
                            || n.ends_with("post_attention_layernorm.weight"))
                            && t.shape.len() == 1 {
                            info.hidden = Some(t.shape[0]);
                        }
                    }
                    info.weights = Some(weights);
                    info.layers = max_layer.map(|l| l + 1);
                    info.mlp_only = has_mlp && !has_attn_or_embed;
                    info.conductor_compatible = seed.tensors.iter().any(|t| {
                        t.name == "blk.0.ffn_gate.weight"
                            || t.name == "blk.0.ffn_gate_exps.weight"
                            || t.name == "model.layers.0.mlp.gate_proj.weight"
                    });
                    if info.conductor_compatible {
                        info.runnable_via = "conductor-host (streamed MLP expert)";
                        info.run_command = format!(
                            "cargo run --release --example conductor_host -- gen --expert {path} --mix 2 --alpha 0.1 --max-new 8");
                    } else {
                        info.runnable_via = "seed-archive (no conductor MLP layout)";
                        info.run_command = format!(
                            "cargo run --release --bin keimseed -- info --input {path}");
                    }
                }
                Err(e) => info.error = Some(e),
            }
        }
        out.push(info);
    }
    Ok(out)
}

/// Single-best expert selection (Stanley: blend only when needed).
/// Explicit id wins; else keyword match on the id; else the largest
/// conductor-compatible MLP expert within the byte budget (flagship
/// first), falling back to the largest expert of any kind in budget.
/// Selection loads no weights.
fn select_expert<'a>(experts: &'a [ExpertInfo], body: &Value)
    -> Result<(&'a ExpertInfo, String, Vec<&'a ExpertInfo>), String> {
    if experts.is_empty() {
        return Err("no seeded experts in library (set --library DIR or KEIMKERN_LIBRARY_DIR)".into());
    }
    if let Some(want) = body.get("expert_id").and_then(Value::as_str) {
        let hit = experts.iter().find(|e| e.id == want || e.file == want)
            .ok_or_else(|| format!("unknown expert_id {want:?}"))?;
        return Ok((hit, "explicit expert_id".into(), Vec::new()));
    }
    let max_bytes = body.get("max_bytes").and_then(Value::as_u64);
    let in_budget = |e: &ExpertInfo| max_bytes.map_or(true, |m| e.bytes <= m);
    let query = body.get("query").and_then(Value::as_str).unwrap_or("")
        .to_ascii_lowercase();
    let tokens: Vec<&str> = query.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 3).collect();
    let scored: Vec<(i64, &ExpertInfo)> = experts.iter()
        .filter(|e| in_budget(e) && e.error.is_none())
        .map(|e| {
            let id = e.id.to_ascii_lowercase();
            let mut score: i64 = tokens.iter()
                .filter(|t| id.contains(**t)).count() as i64 * 1000;
            if e.conductor_compatible && e.mlp_only { score += 100; }
            else if e.conductor_compatible { score += 50; }
            // Largest-first tiebreak, capped so keywords dominate.
            score += ((e.bytes / 100_000_000).min(40)) as i64;
            (score, e)
        }).collect();
    if scored.is_empty() {
        return Err("no expert within max_bytes budget".into());
    }
    let mut ranked = scored;
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.id.cmp(&b.1.id)));
    let reason = if tokens.iter().any(|t| ranked[0].1.id.to_ascii_lowercase().contains(t)) {
        format!("keyword match for query {query:?}, single-best")
    } else if ranked[0].1.mlp_only && ranked[0].1.conductor_compatible {
        "largest conductor-compatible MLP expert in budget, single-best".into()
    } else {
        "largest expert in budget, single-best".into()
    };
    let alternates = ranked.iter().skip(1).take(3).map(|(_, e)| *e).collect();
    Ok((ranked[0].1, reason, alternates))
}

/// Load the checkpoint and start serving on a background thread.
pub fn start_server(config: &ApiConfig) -> Result<ApiServer, String> {
    let model = load_checkpoint(&config.checkpoint)
        .map_err(|e| format!("could not load checkpoint {}: {e}", config.checkpoint))?;
    if model.tokenizer.is_none() {
        return Err(format!(
            "checkpoint {} has no BPE tokenizer; cannot serve",
            config.checkpoint
        ));
    }
    // LAN bind (phone-as-client use case) requires a bearer token: an
    // unauthenticated API on the network is never the right default.
    let bind_ip: std::net::IpAddr = config
        .addr
        .rsplit_once(':')
        .and_then(|(host, _)| host.parse().ok())
        .unwrap_or(std::net::IpAddr::from([127, 0, 0, 1]));
    if !bind_ip.is_loopback() && config.token.as_deref().unwrap_or("").is_empty() {
        return Err(format!(
            "refusing LAN bind {} without a bearer token — set --token (phone clients send Authorization: Bearer <token>)",
            config.addr
        ));
    }
    let listener = TcpListener::bind(&config.addr)
        .map_err(|e| format!("could not bind {}: {e}", config.addr))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?;
    let library_dir = resolve_library_dir(config);
    let (experts, library_error) = match &library_dir {
        Some(dir) => match scan_library(dir) {
            Ok(list) => (list, None),
            Err(e) => (Vec::new(), Some(e)),
        },
        None => (Vec::new(), Some(
            "no library dir found (set --library DIR or KEIMKERN_LIBRARY_DIR)".to_string())),
    };
    let shared = Arc::new(Shared {
        model: Mutex::new(model),
        checkpoint: config.checkpoint.clone(),
        token: config.token.clone(),
        pseudo: Mutex::new(PseudoEngine::with_builtins()),
        pseudo_symbolic: Mutex::new(
            pseudo_more_symbolic::SymbolicEngine::new()),
        tools: Mutex::new(pseudo_tools::ToolRouter::with_builtins()),
        cache: Mutex::new(ExactCache::new(256 * 1024)),
        sessions: Mutex::new(HashMap::new()),
        store: Mutex::new(SessionStore::new(
            crate::session_state::MAX_SESSIONS,
            config.session_dir.clone()
                .or_else(|| std::env::var("KEIMKERN_SESSION_DIR").ok())
                .map(std::path::PathBuf::from),
        )),
        stats: Mutex::new(ApiStats::default()),
        library_dir, library_error, experts,
    });
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = shutdown.clone();
    let handle = std::thread::Builder::new()
        .name("keimkern-api".to_string())
        .spawn(move || {
            for stream in listener.incoming() {
                if flag.load(Ordering::SeqCst) {
                    break;
                }
                match stream {
                    Ok(stream) => {
                        let shared = shared.clone();
                        std::thread::spawn(move || {
                            let _ = handle_conn(stream, &shared);
                        });
                    }
                    Err(_) => break,
                }
            }
        })
        .map_err(|e| format!("could not spawn API thread: {e}"))?;
    Ok(ApiServer {
        addr,
        shutdown,
        handle: Some(handle),
    })
}

/// Blocking serve for CLI/headless mode.
pub fn serve(config: &ApiConfig) -> Result<(), String> {
    let server = start_server(config)?;
    println!(
        "KeimKern API serving checkpoint {} at http://{} (OpenAI-compatible: /v1/models, /v1/chat/completions, /v1/completions)",
        config.checkpoint, server.addr
    );
    if !server.addr.ip().is_loopback() {
        eprintln!(
            "WARNING: bound to non-loopback address {}; anyone on the network can call this API{}.",
            server.addr,
            if config.token.is_some() {
                " (bearer token required)"
            } else {
                " with NO authentication — set a token"
            }
        );
    }
    // Park until killed (Ctrl-C / SIGTERM).
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

fn role_from(model_id: &str, body: &Value) -> usize {
    if let Some(role) = body.get("role").and_then(Value::as_str) {
        return match role {
            "code" => ROLE_CODE,
            "tool" => ROLE_TOOL,
            "text" => ROLE_TEXT,
            _ => ROLE_CHAT,
        };
    }
    match model_id {
        "keimkern-code" => ROLE_CODE,
        "keimkern-tool" => ROLE_TOOL,
        "keimkern-text" => ROLE_TEXT,
        _ => ROLE_CHAT,
    }
}

fn sampling_from(body: &Value) -> SamplingParams {
    let mut p = SamplingParams::default();
    if let Some(t) = body.get("temperature").and_then(Value::as_f64) {
        p.temperature = t as f32;
    }
    if let Some(t) = body.get("top_p").and_then(Value::as_f64) {
        p.top_p = t as f32;
    }
    if let Some(t) = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_u64)
    {
        p.max_tokens = (t as usize).clamp(1, 4096);
    }
    if let Some(t) = body.get("seed").and_then(Value::as_u64) {
        p.seed = t;
    }
    if let Some(stop) = body.get("stop") {
        let stops: Vec<String> = match stop {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect(),
            _ => Vec::new(),
        };
        if !stops.is_empty() {
            p.stop = stops;
        }
    }
    p
}

/// Flatten OpenAI chat messages into the transcript format the core was
/// trained on ("User: ...\nAssistant: ...").
fn chat_prompt(body: &Value) -> Result<String, String> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("request body needs a \"messages\" array")?;
    let mut prompt = String::new();
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = match msg.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        };
        match role {
            "system" => prompt.push_str(&format!("{content}\n")),
            "assistant" => prompt.push_str(&format!("Assistant: {content}\n")),
            "tool" => prompt.push_str(&format!("Tool: {content}\n")),
            _ => prompt.push_str(&format!("User: {content}\n")),
        }
    }
    prompt.push_str("Assistant: ");
    Ok(prompt)
}

/// Extract OpenAI-style media content parts and project them encoder-free
/// into core hidden space (core_multimodal): `image_url` with a
/// `data:image/...;base64,...` URL, and `input_audio` with base64 WAV
/// `data`. Remote URLs are refused (no fetching in the API path).
fn media_tokens(body: &Value, seed: u64, hidden: usize) -> Result<Vec<CoreMediaToken>, String> {
    let mut tokens = Vec::new();
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return Ok(tokens);
    };
    for msg in messages {
        let Some(parts) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("image_url") => {
                    let url = part
                        .get("image_url")
                        .and_then(|v| v.get("url"))
                        .and_then(Value::as_str)
                        .ok_or("image_url part needs image_url.url")?;
                    let b64 = url
                        .split_once(";base64,")
                        .map(|(_, b)| b)
                        .ok_or("only data:image/...;base64 URLs are accepted (no remote fetch)")?;
                    let bytes = base64_decode(b64)?;
                    tokens.extend(project_image_bytes(&bytes, seed, hidden)?);
                }
                Some("input_audio") => {
                    let data = part
                        .get("input_audio")
                        .and_then(|v| v.get("data"))
                        .and_then(Value::as_str)
                        .ok_or("input_audio part needs input_audio.data (base64 WAV)")?;
                    let bytes = base64_decode(data)?;
                    tokens.extend(project_audio_bytes(&bytes, seed, hidden)?);
                }
                _ => {}
            }
        }
    }
    Ok(tokens)
}

// ---------- Orion-Synthexis cascade (pseudo-AI first) ----------

pub struct CascadeHit {
    pub text: String,
    pub tier: &'static str,
    pub mechanism: String,
    pub confidence: f32,
    pub bytes_touched: usize,
}

fn last_user_query(body: &Value) -> Option<String> {
    body.get("messages")?.as_array()?.iter().rev()
        .find(|m| m.get("role").and_then(Value::as_str) != Some("assistant"))
        .and_then(|m| match m.get("content") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Array(parts)) => Some(parts.iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>().join("")),
            _ => None,
        })
        .filter(|s| !s.trim().is_empty())
}

fn has_media(body: &Value) -> bool {
    body.get("messages").and_then(Value::as_array).map(|msgs| {
        msgs.iter().any(|m| m.get("content").and_then(Value::as_array)
            .map(|parts| parts.iter().any(|p| matches!(
                p.get("type").and_then(Value::as_str),
                Some("image_url") | Some("input_audio"))))
            .unwrap_or(false))
    }).unwrap_or(false)
}

fn session_id(body: &Value) -> String {
    body.get("session_id").and_then(Value::as_str)
        .or_else(|| body.get("user").and_then(Value::as_str))
        .unwrap_or("default").to_string()
}


/// Engine map key: dialogue engines are per (model id, session id),
/// same keying as the unified session store.
fn engine_key(model_id: &str, session: &str) -> String {
    format!("{model_id}\u{0}{session}")
}

/// Sync conversational engine <-> unified session dialogue snapshot:
/// store -> engine before a turn (restored/persisted state and
/// verifier-learned Q&A from generated turns become retrievable),
/// engine -> store after (slots/pending form/topic survive).
fn engine_for<'a>(shared: &'a Shared,
                  sessions: &'a mut HashMap<String, ConversationalEngine>,
                  model_id: &str, session: &str)
    -> &'a mut ConversationalEngine {
    let key = engine_key(model_id, session);
    if sessions.len() >= 64 && !sessions.contains_key(&key) {
        sessions.clear(); // bounded; unified store is LRU + persisted
    }
    let engine = sessions.entry(key)
        .or_insert_with(|| ConversationalEngine::new("Orion-Synthexis"));
    let snap = {
        let mut store = shared.store.lock().unwrap();
        store.get_or_insert(model_id, session).dialogue.clone()
    };
    // Only overwrite a fresh engine or merge learned Q&A: applying a
    // stale snapshot over a live engine would rewind pending forms.
    if engine.state.turns == 0 && snap.turns > 0 {
        apply_snapshot(engine, &snap);
    } else {
        for (q, a) in &snap.verified_qa {
            engine.retrieval.learn_verified(q, a);
        }
    }
    engine
}

fn sync_engine_to_store(shared: &Shared, model_id: &str, session: &str,
                        engine: &ConversationalEngine) {
    let snap = snapshot_engine(engine);
    let mut store = shared.store.lock().unwrap();
    let unified = store.get_or_insert(model_id, session);
    // Preserve verified Q&A learned from generated turns that the
    // engine may not have merged yet.
    let mut merged = snap;
    for qa in &unified.dialogue.verified_qa {
        if !merged.verified_qa.iter()
            .any(|(q, _)| q.eq_ignore_ascii_case(&qa.0)) {
            merged.verified_qa.push(qa.clone());
        }
    }
    unified.dialogue = merged;
    let snapshot = unified.clone();
    store.persist(&snapshot);
}

/// Restore the session Chimera recurrence (fresh state when absent or
/// corrupt — fail closed, never half-apply).
fn restore_chimera(model: &KeimModel, session: &UnifiedSession, role: usize)
    -> KeimState {
    session.chimera.as_ref()
        .and_then(|b| KeimState::from_bytes(model, b).ok())
        .unwrap_or_else(|| model.new_state(role))
}

/// Pseudo turn -> Chimera: absorb the transcript delta into the
/// shared recurrence and record the turn in unified memory.
fn absorb_pseudo_turn(shared: &Shared, model_id: &str, session: &str,
                      role: usize, transcript_after: &str,
                      query: &str, hit: &CascadeHit) {
    let (delta, chimera_bytes) = {
        let mut store = shared.store.lock().unwrap();
        let unified = store.get_or_insert(model_id, session);
        (unified.prompt_delta(transcript_after), unified.chimera.clone())
    };
    let model = shared.model.lock().unwrap();
    let probe = UnifiedSession {
        chimera: chimera_bytes,
        ..UnifiedSession::new(session, model_id)
    };
    let mut state = restore_chimera(&model, &probe, role);
    let tokens = model.absorb_text(&mut state, &delta);
    let bytes = state.to_bytes(&model);
    drop(model);
    let mut store = shared.store.lock().unwrap();
    let unified = store.get_or_insert(model_id, session);
    unified.chimera = Some(bytes);
    unified.mark_absorbed(transcript_after, tokens);
    unified.record_pseudo(query, &hit.text, hit.tier, &hit.mechanism);
    let snapshot = unified.clone();
    store.persist(&snapshot);
}

/// Generated turn -> unified session: store recurrence, verifier
/// decides whether the answer feeds pseudo memory. Returns learned.
fn finalize_generated(shared: &Shared, model_id: &str, session: &str,
                      transcript_after: &str, query: &str, answer: &str,
                      chimera_bytes: Vec<u8>, tokens: usize) -> bool {
    let (score, _why) = verify_candidate(shared, query, answer);
    let mut store = shared.store.lock().unwrap();
    let unified = store.get_or_insert(model_id, session);
    unified.chimera = Some(chimera_bytes);
    unified.mark_absorbed(transcript_after, tokens);
    let learned = unified.record_generated(query, answer, score);
    let snapshot = unified.clone();
    store.persist(&snapshot);
    learned
}

fn session_attribution(shared: &Shared, model_id: &str, session: &str)
    -> Value {
    let mut store = shared.store.lock().unwrap();
    let s = store.get_or_insert(model_id, session);
    json!({
        "session_id": s.id, "model_id": s.model_id,
        "chimera_bytes": s.chimera.as_ref().map_or(0, |b| b.len()),
        "chimera_tokens_absorbed": s.chimera_tokens_absorbed,
        "pseudo_turns": s.pseudo_turns,
        "generated_turns": s.generated_turns,
        "verified_qa": s.dialogue.verified_qa.len(),
        "facts": s.facts.len(),
        "resident_bytes": s.resident_bytes(),
    })
}

/// Cache -> rules -> pseudo-AI -> conversational. None = escalate to
/// generation. Exact/deterministic tiers only; every hit is attributed.
fn cascade_try(shared: &Shared, query: &str, model_id: &str,
               session: &str) -> Option<CascadeHit> {
    let bytes = shared.pseudo_bytes();
    if let Some(a) = shared.cache.lock().unwrap().get(query) {
        return Some(CascadeHit { text: a.to_string(), tier: "cache",
            mechanism: "exact-cache".into(), confidence: 1.0,
            bytes_touched: bytes });
    }
    if let Some((a, c)) = rule_answer(query) {
        return Some(CascadeHit { text: a, tier: "rules",
            mechanism: "rule-engine".into(), confidence: c,
            bytes_touched: bytes });
    }
    // Explicit tool-scope natural routes preempt direct pseudo
    // (local BM25 must not answer "search the web for X").
    if let Some(r) = natural_intent::route(query) {
        if r.target == natural_intent::Target::Tool
            && r.confidence >= 0.90 {
            let plan = shared.tools.lock().unwrap()
                .plan(&r.canonical);
            if plan.ready() {
                let steps: Vec<String> = plan.steps.iter()
                    .map(|st| st.to_json()).collect();
                let text = format!("tool plan (not executed): {}",
                                   steps.join("; "));
                shared.cache.lock().unwrap().put(query, &text);
                return Some(CascadeHit { text, tier: "pseudo-ai",
                    mechanism: format!(
                        "natural:{}:tool-planner", r.intent),
                    confidence: r.confidence,
                    bytes_touched: bytes });
            }
        }
    }
    if let Some(a) = shared.pseudo.lock().unwrap().answer(query) {
        if a.confidence >= 0.8 {
            shared.cache.lock().unwrap().put(query, &a.text);
            return Some(CascadeHit { text: a.text, tier: "pseudo-ai",
                mechanism: a.mechanism.to_string(),
                confidence: a.confidence, bytes_touched: bytes });
        }
    }
    if let Some((text, confidence, mechanism)) =
        shared.pseudo_more(query) {
        if confidence >= 0.8 {
            shared.cache.lock().unwrap().put(query, &text);
            return Some(CascadeHit { text, tier: "pseudo-ai",
                mechanism: mechanism.to_string(),
                confidence, bytes_touched: bytes });
        }
    }
    // Natural intent routing: direct shapes declined, so rewrite
    // a natural request into its canonical payload shape and
    // re-dispatch. Dialogue routes go to the session engine below
    // with the canonical shape; tool routes only plan (labelled).
    if let Some(r) = natural_intent::route(query) {
        use natural_intent::Target;
        let routed: Option<(String, f32, String, &'static str)> =
            match r.target {
                Target::Pseudo => shared.pseudo.lock().unwrap()
                    .answer(&r.canonical)
                    .map(|a| (a.text, a.confidence,
                              format!("natural:{}:{}", r.intent,
                                      a.mechanism), "pseudo-ai")),
                Target::PseudoMore => shared.pseudo_more(&r.canonical)
                    .map(|(t, c, m)| (t, c,
                        format!("natural:{}:{}", r.intent, m),
                        "pseudo-ai")),
                Target::Tool => {
                    let plan = shared.tools.lock().unwrap()
                        .plan(&r.canonical);
                    if plan.ready() {
                        let steps: Vec<String> = plan.steps.iter()
                            .map(|st| st.to_json()).collect();
                        Some((format!(
                            "tool plan (not executed): {}",
                            steps.join("; ")), 1.0,
                            format!("natural:{}:tool-planner",
                                    r.intent), "pseudo-ai"))
                    } else { None }
                }
                Target::Dialogue => None, // handled below
            };
        if let Some((text, conf, mechanism, tier)) = routed {
            let conf = conf.min(r.confidence);
            if conf >= 0.8 {
                shared.cache.lock().unwrap().put(query, &text);
                return Some(CascadeHit { text, tier, mechanism,
                    confidence: conf, bytes_touched: bytes });
            }
        }
        if r.target == Target::Dialogue {
            let mut sessions = shared.sessions.lock().unwrap();
            let engine = engine_for(shared, &mut sessions,
                                    model_id, session);
            let conv_bytes = engine.resident_bytes();
            let answer = engine.respond(&r.canonical);
            sync_engine_to_store(shared, model_id, session, engine);
            if let Some(a) = answer {
                return Some(CascadeHit { text: a.text,
                    tier: "conversational",
                    mechanism: format!("natural:{}:{}:{}",
                        r.intent, a.mechanism, a.intent.name()),
                    confidence: a.confidence.min(r.confidence),
                    bytes_touched: bytes + conv_bytes });
            }
        }
    }
    let mut sessions = shared.sessions.lock().unwrap();
    let engine = engine_for(shared, &mut sessions, model_id, session);
    let conv_bytes = engine.resident_bytes();
    let answer = engine.respond(query);
    sync_engine_to_store(shared, model_id, session, engine);
    if let Some(a) = answer {
        return Some(CascadeHit { text: a.text, tier: "conversational",
            mechanism: format!("{}:{}", a.mechanism, a.intent.name()),
            confidence: a.confidence,
            bytes_touched: bytes + conv_bytes });
    }
    None
}

fn attribution(hit: Option<&CascadeHit>, expert_wakes: u64,
               resident_bytes: usize, latency_us: u128) -> Value {
    match hit {
        Some(h) => json!({
            "service": "orion-synthexis", "tier": h.tier,
            "mechanism": h.mechanism, "confidence": h.confidence,
            "expert_wakes": expert_wakes,
            "resident_bytes": resident_bytes,
            "bytes_touched": h.bytes_touched,
            "latency_us": latency_us as u64,
        }),
        None => json!({
            "service": "orion-synthexis", "tier": "keimkern-core",
            "mechanism": "generated", "confidence": null,
            "expert_wakes": expert_wakes,
            "resident_bytes": resident_bytes,
            "bytes_touched": resident_bytes,
            "latency_us": latency_us as u64,
        }),
    }
}

/// Deterministic verifier: exact pseudo answer match, JSON/schema and
/// citation validity, code-oracle cleanliness. Neutral 0.5 when no
/// deterministic check applies (labeled, never dressed as certainty).
fn verify_candidate(shared: &Shared, query: &str, cand: &str) -> (f32, String) {
    // Natural requests verify against their canonical mechanism.
    let canonical = natural_intent::route(query)
        .filter(|r| r.target == natural_intent::Target::Pseudo)
        .map(|r| r.canonical);
    let query_owned;
    let query = match &canonical {
        Some(c) if shared.pseudo.lock().unwrap()
            .answer(query).is_none() => {
            query_owned = c.clone();
            &query_owned
        }
        _ => query,
    };
    if let Some(a) = shared.pseudo.lock().unwrap().answer(query) {
        let norm = |s: &str| s.trim().trim_end_matches('.').to_lowercase();
        if norm(cand) == norm(&a.text) {
            return (1.0, format!("exact-{}", a.mechanism));
        }
        if cand.contains(&a.text) {
            return (0.9, format!("contains-{}", a.mechanism));
        }
        return (0.1, format!("mismatch-{}", a.mechanism));
    }
    let issues = pseudo_ai::check_citations(cand);
    if cand.contains("[") && !issues.is_empty() {
        return (0.3, "citation-issues".into());
    }
    if cand.trim().is_empty() { return (0.0, "empty".into()); }
    (0.5, "no-deterministic-check".into())
}

fn tools_list() -> Value {
    let tool = |name: &str, desc: &str, props: Value, req: Value| json!({
        "type": "function",
        "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props,
                           "required": req}}});
    let q = json!({"query": {"type": "string"}});
    json!({"object": "list", "service": "orion-synthexis", "data": [
        tool("pseudo_answer", "Full pseudo-AI cascade (symbolic, units/dates, extraction, templates, BM25, dictionary/KG, code oracles, planners, schema, citations); declines instead of guessing", q.clone(), json!(["query"])),
        tool("symbolic_math", "Exact symbolic math / unit / date arithmetic", q.clone(), json!(["query"])),
        tool("extract", "Extract emails/urls/ips/hex/dates/numbers/tags from text",
            json!({"kind": {"type": "string"}, "text": {"type": "string"}}), json!(["kind", "text"])),
        tool("search_bm25", "BM25 search over supplied documents",
            json!({"query": {"type": "string"}, "documents": {"type": "array", "items": {"type": "string"}}}), json!(["query", "documents"])),
        tool("template_fill", "Fill a named template/macro with slots (never executes)",
            json!({"name": {"type": "string"}, "slots": {"type": "object"}}), json!(["name"])),
        tool("dialogue", "Conversational pseudo-AI turn (dialogue state, slot filling, retrieval, smalltalk)",
            json!({"message": {"type": "string"}, "session_id": {"type": "string"}}), json!(["message"])),
        tool("verify", "Deterministic verifier score for candidate answers",
            json!({"query": {"type": "string"}, "candidates": {"type": "array", "items": {"type": "string"}}}), json!(["query", "candidates"])),
        tool("grammar_fix", "Rule-based grammar fix", json!({"text": {"type": "string"}}), json!(["text"])),
        tool("lint_code", "Code-oracle lint checks", json!({"code": {"type": "string"}}), json!(["code"])),
        tool("validate_json", "JSON-schema validation (subset)",
            json!({"value": {}, "schema": {}}), json!(["value", "schema"])),
        tool("check_citations", "Citation consistency checks", json!({"text": {"type": "string"}}), json!(["text"])),
        tool("summarize", "Extractive summary", json!({"text": {"type": "string"}}), json!(["text"])),
        tool("classify_intent", "Intent + sentiment classification", q.clone(), json!(["query"])),
        tool("session_state", "Inspect unified pseudo<->real session state (Chimera bytes/tokens, dialogue slots/topic, facts, verified Q&A, counters)",
            json!({"session_id": {"type": "string"}, "model_id": {"type": "string"}}), json!([])),
        tool("session_fact", "Remember a fact in unified session memory (visible to pseudo tiers and generator digest)",
            json!({"key": {"type": "string"}, "value": {"type": "string"}, "session_id": {"type": "string"}, "model_id": {"type": "string"}}), json!(["key", "value"])),
        tool("session_reset", "Reset unified session state for (model_id, session_id)",
            json!({"session_id": {"type": "string"}, "model_id": {"type": "string"}}), json!([])),
        tool("natural_route", "Natural-language intent routing into pseudo payload mechanisms: returns intent, target tier, canonical shape and confidence, or declined (fail-upward/anti-hijack); routing only, tool routes plan and never execute", q.clone(), json!(["query"])),
        tool("pseudo_more", "Round-2 pseudo-AI: FSM dialogue, regex/program synthesis, SAT/SMT, minimax, expert systems, workflow, SQL, music, chemistry, anomaly/forecast/recommend/language/topics/kmeans/pca/pagerank/ppm/genetic, CV, audio fingerprint, data cleaning, charts, physics; declines instead of guessing", q, json!(["query"])),
    ]})
}

/// Explicit tool dispatch shared by /tools/call and named endpoints.
/// Returns (result JSON, tier, mechanism).
fn call_tool(shared: &Shared, name: &str, args: &Value)
    -> Result<(Value, &'static str, String), String> {
    let s = |k: &str| args.get(k).and_then(Value::as_str)
        .map(str::to_string).ok_or_else(|| format!("missing string field {k}"));
    match name {
        "pseudo_answer" | "symbolic_math" => {
            let query = s("query").or_else(|_| s("expression"))?;
            let direct = shared.pseudo.lock().unwrap().answer(&query);
            let routed = if direct.is_none() {
                natural_intent::route(&query)
                    .filter(|r| r.target
                        == natural_intent::Target::Pseudo)
                    .and_then(|r| shared.pseudo.lock().unwrap()
                        .answer(&r.canonical)
                        .map(|a| (a, r)))
            } else { None };
            match direct.map(|a| (a, None))
                .or_else(|| routed.map(|(a, r)| (a, Some(r)))) {
                Some((a, route)) => Ok((json!({"answered": true,
                    "text": a.text,
                    "confidence": route.as_ref()
                        .map(|r| a.confidence.min(r.confidence))
                        .unwrap_or(a.confidence),
                    "mechanism": a.mechanism,
                    "route": route.as_ref().map(|r| json!({
                        "intent": r.intent,
                        "target": r.target.name(),
                        "canonical": r.canonical,
                        "confidence": r.confidence}))}),
                    "pseudo-ai", a.mechanism.to_string())),
                None => Ok((json!({"answered": false, "text": null,
                    "escalate": "orion-synthexis generation"}),
                    "pseudo-ai", "declined".into())),
            }
        }
        "extract" => {
            let items = pseudo_ai::extract(&s("kind")?, &s("text")?);
            Ok((json!({"items": items}), "pseudo-ai", "extraction".into()))
        }
        "search_bm25" => {
            let query = s("query")?;
            let docs: Vec<String> = args.get("documents")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str)
                    .map(str::to_string).collect())
                .unwrap_or_default();
            let mut bm25 = pseudo_ai::Bm25::default();
            for d in &docs { bm25.add(d); }
            let hits: Vec<Value> = bm25.search(&query).into_iter()
                .map(|(i, score)| json!({"index": i, "score": score,
                    "document": docs.get(i)}))
                .collect();
            Ok((json!({"hits": hits, "bytes": bm25.bytes()}),
                "pseudo-ai", "bm25".into()))
        }
        "template_fill" => {
            let name = s("name")?;
            let mut slot_args = String::new();
            if let Some(obj) = args.get("slots").and_then(Value::as_object) {
                for (k, v) in obj {
                    let v = v.as_str().map(str::to_string)
                        .unwrap_or_else(|| v.to_string());
                    slot_args.push_str(&format!("{k}={v} "));
                }
            }
            let query = format!("template {name} {}", slot_args.trim());
            match shared.pseudo.lock().unwrap().answer(&query) {
                Some(a) => Ok((json!({"answered": true, "text": a.text}),
                    "pseudo-ai", a.mechanism.to_string())),
                None => Err(format!("unknown template {name}")),
            }
        }
        "dialogue" => {
            let message = s("message")?;
            let session = args.get("session_id").and_then(Value::as_str)
                .unwrap_or("default").to_string();
            let model_id = args.get("model_id").and_then(Value::as_str)
                .unwrap_or("orion-synthexis").to_string();
            let mut sessions = shared.sessions.lock().unwrap();
            let engine = engine_for(shared, &mut sessions,
                                    &model_id, &session);
            let answer = engine.respond(&message);
            sync_engine_to_store(shared, &model_id, &session, engine);
            match answer {
                Some(a) => Ok((json!({"answered": true, "text": a.text,
                    "confidence": a.confidence, "mechanism": a.mechanism,
                    "intent": a.intent.name()}),
                    "conversational", a.mechanism.to_string())),
                None => Ok((json!({"answered": false, "text": null,
                    "escalate": "orion-synthexis generation"}),
                    "conversational", "declined".into())),
            }
        }
        "verify" => {
            let query = s("query")?;
            let cands: Vec<String> = args.get("candidates")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str)
                    .map(str::to_string).collect())
                .unwrap_or_default();
            let scored: Vec<Value> = cands.iter().map(|c| {
                let (score, why) = verify_candidate(shared, &query, c);
                json!({"candidate": c, "score": score, "reason": why})
            }).collect();
            let best = scored.iter().enumerate()
                .max_by(|a, b| a.1["score"].as_f64().unwrap_or(0.0)
                    .partial_cmp(&b.1["score"].as_f64().unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i);
            Ok((json!({"scored": scored, "best_index": best}),
                "pseudo-ai", "verifier".into()))
        }
        "grammar_fix" => Ok((json!({"text": pseudo_ai::grammar_fix(&s("text")?)}),
            "pseudo-ai", "grammar".into())),
        "lint_code" => {
            let issues = pseudo_ai::lint_code(&s("code")?);
            Ok((json!({"issues": issues, "clean": issues.is_empty()}),
                "pseudo-ai", "code-oracle".into()))
        }
        "validate_json" => {
            let value = args.get("value").ok_or("missing value")?;
            let schema = args.get("schema").ok_or("missing schema")?;
            let v = pseudo_ai::parse_json(&value.to_string())
                .ok_or("value is not valid JSON")?;
            let sc = pseudo_ai::parse_json(&schema.to_string())
                .ok_or("schema is not valid JSON")?;
            let errors = pseudo_ai::validate_schema(&v, &sc, "$");
            Ok((json!({"valid": errors.is_empty(), "errors": errors}),
                "pseudo-ai", "json-schema".into()))
        }
        "check_citations" => {
            let issues = pseudo_ai::check_citations(&s("text")?);
            Ok((json!({"issues": issues, "ok": issues.is_empty()}),
                "pseudo-ai", "citation".into()))
        }
        "summarize" => {
            let text = s("text")?;
            match conversational::extractive_summary(&text, 2) {
                Some(summary) => Ok((json!({"answered": true,
                    "text": summary}), "conversational",
                    "extractive-summary".into())),
                None => Ok((json!({"answered": false, "text": null}),
                    "conversational", "declined".into())),
            }
        }
        "classify_intent" => {
            let query = s("query")?;
            let classifier = conversational::IntentClassifier::with_builtins();
            let (intent, confidence) = classifier.classify(&query);
            Ok((json!({"intent": intent.name(), "confidence": confidence,
                "sentiment": conversational::sentiment(&query),
                "topic": conversational::detect_topic(&query)}),
                "conversational", "intent-classifier".into()))
        }
        "natural_route" => {
            let query = s("query")?;
            match natural_intent::route(&query) {
                Some(r) => Ok((json!({"routed": true,
                    "intent": r.intent, "target": r.target.name(),
                    "canonical": r.canonical,
                    "confidence": r.confidence,
                    "reason": r.reason,
                    "executed": false}),
                    "pseudo-ai",
                    format!("natural-route:{}", r.intent))),
                None => Ok((json!({"routed": false,
                    "decline_reason":
                        natural_intent::decline_reason(&query),
                    "escalate": "orion-synthexis generation"}),
                    "pseudo-ai", "natural-route-declined".into())),
            }
        }
        "pseudo_more" => {
            let query = s("query")?;
            match shared.pseudo_more(&query) {
                Some((text, confidence, mechanism)) =>
                    Ok((json!({"answered": true, "text": text,
                        "confidence": confidence,
                        "mechanism": mechanism}),
                        "pseudo-ai", mechanism.to_string())),
                None => Ok((json!({"answered": false, "text": null,
                    "escalate": "orion-synthexis generation"}),
                    "pseudo-ai", "declined".into())),
            }
        }
        "session_state" | "session_fact" | "session_reset" => {
            let session = args.get("session_id").and_then(Value::as_str)
                .unwrap_or("default").to_string();
            let model_id = args.get("model_id").and_then(Value::as_str)
                .unwrap_or("orion-synthexis").to_string();
            let mut store = shared.store.lock().unwrap();
            if name == "session_reset" {
                let fresh = UnifiedSession::new(&session, &model_id);
                let slot = store.get_or_insert(&model_id, &session);
                *slot = fresh;
                let snapshot = slot.clone();
                store.persist(&snapshot);
                // Drop the live dialogue engine too.
                drop(store);
                shared.sessions.lock().unwrap()
                    .remove(&engine_key(&model_id, &session));
                return Ok((json!({"reset": true, "session_id": session,
                    "model_id": model_id}),
                    "pseudo-ai", "session-reset".into()));
            }
            let unified = store.get_or_insert(&model_id, &session);
            if name == "session_fact" {
                unified.remember_fact(&s("key")?, &s("value")?);
                let snapshot = unified.clone();
                store.persist(&snapshot);
            }
            let unified = store.get_or_insert(&model_id, &session);
            Ok((json!({
                "session_id": unified.id, "model_id": unified.model_id,
                "chimera_bytes": unified.chimera.as_ref()
                    .map_or(0, |b| b.len()),
                "chimera_tokens_absorbed":
                    unified.chimera_tokens_absorbed,
                "pseudo_turns": unified.pseudo_turns,
                "generated_turns": unified.generated_turns,
                "verifier_pass": unified.verifier_pass,
                "verifier_fail": unified.verifier_fail,
                "last_tier": unified.last_tier,
                "last_mechanism": unified.last_mechanism,
                "user_name": unified.dialogue.user_name,
                "topic": unified.dialogue.topic_stack.last(),
                "slots": unified.dialogue.slots.iter()
                    .map(|(k, v)| json!({"key": k, "value": v}))
                    .collect::<Vec<_>>(),
                "pending_form": unified.dialogue.pending_form
                    .as_ref().map(|(n, _)| n.clone()),
                "facts": unified.facts.iter()
                    .map(|(k, v)| json!({"key": k, "value": v}))
                    .collect::<Vec<_>>(),
                "verified_qa": unified.dialogue.verified_qa.len(),
                "ttt_updates": unified.ttt_updates,
                "jepa_energy_ema": unified.jepa_energy_ema,
                "resident_bytes": unified.resident_bytes(),
            }), "pseudo-ai", "session-state".into()))
        }
        _ => Err(format!("unknown tool {name}")),
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Internal Server Error",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json(stream: &mut TcpStream, status: u16, value: &Value) -> std::io::Result<()> {
    write_response(
        stream,
        status,
        "application/json",
        value.to_string().as_bytes(),
    )
}

fn error_json(stream: &mut TcpStream, status: u16, message: &str) -> std::io::Result<()> {
    write_json(
        stream,
        status,
        &json!({"error": {"message": message, "type": "keimkern_error", "code": status}}),
    )
}

fn handle_conn(mut stream: TcpStream, shared: &Shared) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let path = path.split('?').next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    let mut authorization: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            match name.trim().to_ascii_lowercase().as_str() {
                "content-length" => content_length = value.trim().parse().unwrap_or(0),
                "authorization" => authorization = Some(value.trim().to_string()),
                _ => {}
            }
        }
    }
    if content_length > 4 * 1024 * 1024 {
        return error_json(&mut stream, 400, "request body too large (4 MiB cap)");
    }
    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body_bytes)?;
    }

    if let Some(token) = &shared.token {
        let ok = authorization
            .as_deref()
            .map(|a| a == format!("Bearer {token}") || a == token.as_str())
            .unwrap_or(false);
        if !ok {
            return error_json(&mut stream, 401, "missing or invalid bearer token");
        }
    }

    match (method.as_str(), path.as_str()) {
        ("OPTIONS", _) => write_response(&mut stream, 200, "text/plain", b""),
        ("GET", "/health") | ("GET", "/") => {
            let (learned, state_bytes) = {
                let model = shared.model.lock().unwrap();
                (model.learned_bytes(), model.state_bytes_per_agent())
            };
            let (requests, expert_wakes, tiers) = {
                let st = shared.stats.lock().unwrap();
                (st.requests, st.expert_wakes, st.tiers.clone())
            };
            write_json(
                &mut stream,
                200,
                &json!({
                    "status": "ok",
                    "service": "orion-synthexis-api",
                    "checkpoint": shared.checkpoint,
                    "learned_bytes": learned,
                    "state_bytes_per_agent": state_bytes,
                    "pseudo_resident_bytes": shared.pseudo_bytes(),
                    "requests": requests,
                    "expert_wakes": expert_wakes,
                    "tiers": tiers,
                    "library_dir": shared.library_dir,
                    "library_error": shared.library_error,
                    "expert_count": shared.experts.len(),
                    "library_bytes": shared.experts.iter().map(|e| e.bytes).sum::<u64>(),
                    "experts_url": "/v1/orion-synthexis/experts",
                }),
            )
        }
        ("GET", "/v1/models") => {
            let created = now_unix();
            let data: Vec<Value> = [
                "orion-synthexis",
                "orion-synthexis-pseudo",
                "keimkern",
                "keimkern-chat",
                "keimkern-code",
                "keimkern-tool",
                "keimkern-text",
            ]
            .iter()
            .map(|id| {
                json!({"id": id, "object": "model", "created": created, "owned_by": "orion-synthexis"})
            })
            .collect();
            write_json(&mut stream, 200, &json!({"object": "list", "data": data}))
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let body: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => return error_json(&mut stream, 400, &format!("invalid JSON: {e}")),
            };
            let chat = path.contains("chat");
            let model_id = body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("keimkern")
                .to_string();
            let prompt = if chat {
                match chat_prompt(&body) {
                    Ok(p) => p,
                    Err(e) => return error_json(&mut stream, 400, &e),
                }
            } else {
                match body.get("prompt") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(a)) => a
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(""),
                    _ => return error_json(&mut stream, 400, "request body needs a \"prompt\" string"),
                }
            };
            let role = role_from(&model_id, &body);
            let params = sampling_from(&body);
            let stream_mode = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
            let id = format!("chatcmpl-orion-synthexis-{}", now_unix());
            let created = now_unix();

            // Orion-Synthexis cascade: pseudo-AI/conversational tiers
            // first; generation (expert wake) only on escalation.
            // Opt out with "cascade": false. Media always generates.
            let cascade_enabled = chat
                && body.get("cascade").and_then(Value::as_bool).unwrap_or(true)
                && !has_media(&body);
            let pseudo_only = model_id == "orion-synthexis-pseudo"
                || body.get("pseudo_only").and_then(Value::as_bool).unwrap_or(false);
            if cascade_enabled {
                if let Some(query) = last_user_query(&body) {
                    let t0 = std::time::Instant::now();
                    let sid = session_id(&body);
                    let hit = cascade_try(shared, &query, &model_id, &sid);
                    let latency_us = t0.elapsed().as_micros();
                    if let Some(hit) = hit {
                        shared.record(hit.tier, 0);
                        // Pseudo turn absorbs into the shared Chimera
                        // recurrence the generator later inherits.
                        if body.get("session_state")
                            .and_then(Value::as_bool).unwrap_or(true) {
                            let transcript =
                                format!("{prompt}{}\n", hit.text);
                            absorb_pseudo_turn(shared, &model_id, &sid,
                                role, &transcript, &query, &hit);
                        }
                        let mut meta = attribution(Some(&hit), 0,
                            shared.pseudo_bytes(), latency_us);
                        meta["session"] =
                            session_attribution(shared, &model_id, &sid);
                        if stream_mode {
                            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n")?;
                            let chunk = json!({"id": id, "object": "chat.completion.chunk",
                                "created": created, "model": model_id,
                                "choices": [{"index": 0, "delta": {"role": "assistant",
                                    "content": hit.text}, "finish_reason": null}],
                                "orion_synthexis": meta});
                            let last = json!({"id": id, "object": "chat.completion.chunk",
                                "created": created, "model": model_id,
                                "choices": [{"index": 0, "delta": {},
                                    "finish_reason": "stop"}]});
                            write!(stream, "data: {chunk}\r\n\r\ndata: {last}\r\n\r\ndata: [DONE]\r\n\r\n")?;
                            return stream.flush();
                        }
                        return write_json(&mut stream, 200, &json!({
                            "id": id, "object": "chat.completion",
                            "created": created, "model": model_id,
                            "choices": [{"index": 0,
                                "message": {"role": "assistant",
                                    "content": hit.text},
                                "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 0,
                                "completion_tokens": 0, "total_tokens": 0},
                            "orion_synthexis": meta,
                        }));
                    }
                    if pseudo_only {
                        shared.record("pseudo-ai-declined", 0);
                        let meta = json!({"service": "orion-synthexis",
                            "tier": "pseudo-ai", "mechanism": "declined",
                            "expert_wakes": 0, "escalated": true,
                            "resident_bytes": shared.pseudo_bytes(),
                            "latency_us": latency_us as u64});
                        return write_json(&mut stream, 200, &json!({
                            "id": id, "object": "chat.completion",
                            "created": created, "model": model_id,
                            "choices": [{"index": 0,
                                "message": {"role": "assistant",
                                    "content": "No deterministic tier can answer that exactly; escalate to orion-synthexis generation."},
                                "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 0,
                                "completion_tokens": 0, "total_tokens": 0},
                            "orion_synthexis": meta,
                        }));
                    }
                }
            }

            let model = shared.model.lock().unwrap();
            let media = match media_tokens(&body, model.cfg.seed, model.cfg.hidden) {
                Ok(m) => m,
                Err(e) => return error_json(&mut stream, 400, &e),
            };
            let media_count = media.len();
            // Real tier inherits the unified session: restore Chimera
            // recurrence, step only the unabsorbed prompt delta, and
            // prepend the pseudo-gathered context digest on a fresh
            // recurrence. Opt out with "session_state": false.
            let sid = session_id(&body);
            let session_state_on = chat && body.get("session_state")
                .and_then(Value::as_bool).unwrap_or(true);
            let (mut state, gen_prompt) = if session_state_on {
                let (delta, digest, chimera_bytes) = {
                    let mut store = shared.store.lock().unwrap();
                    let unified = store.get_or_insert(&model_id, &sid);
                    (unified.prompt_delta(&prompt),
                     if unified.chimera.is_none() {
                         unified.context_digest()
                     } else { String::new() },
                     unified.chimera.clone())
                };
                let probe = UnifiedSession {
                    chimera: chimera_bytes,
                    ..UnifiedSession::new(&sid, &model_id)
                };
                let state = restore_chimera(&model, &probe, role);
                let gen_prompt = if delta.is_empty() {
                    format!("{digest}Assistant: ")
                } else {
                    format!("{digest}{delta}")
                };
                (state, gen_prompt)
            } else {
                (model.new_state(role), prompt.clone())
            };
            let prompt_tokens = model
                .tokenizer
                .as_ref()
                .map(|t| t.encode(&gen_prompt).len())
                .unwrap_or(0);

            if stream_mode {
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\n\r\n"
                )?;
                // Role chunk first, OpenAI-style.
                let first = if chat {
                    json!({"id": id, "object": "chat.completion.chunk", "created": created,
                           "model": model_id,
                           "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]})
                } else {
                    json!({"id": id, "object": "text_completion", "created": created,
                           "model": model_id,
                           "choices": [{"index": 0, "text": "", "finish_reason": null}]})
                };
                write!(stream, "data: {first}\r\n\r\n")?;
                stream.flush()?;
                let mut write_failed = false;
                let report = {
                    let stream_ref = &mut stream;
                    generate_with_media(&model, &mut state, Some(role), &media, &gen_prompt, &params, |piece| {
                        let chunk = if chat {
                            json!({"id": id, "object": "chat.completion.chunk", "created": created,
                                   "model": model_id,
                                   "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]})
                        } else {
                            json!({"id": id, "object": "text_completion", "created": created,
                                   "model": model_id,
                                   "choices": [{"index": 0, "text": piece, "finish_reason": null}]})
                        };
                        if write!(stream_ref, "data: {chunk}\r\n\r\n").is_err()
                            || stream_ref.flush().is_err()
                        {
                            write_failed = true;
                            return false;
                        }
                        true
                    })
                };
                if write_failed {
                    return Ok(());
                }
                let finish = if report.stopped_by.starts_with("stop") {
                    "stop"
                } else {
                    "length"
                };
                if session_state_on {
                    let chimera_bytes = state.to_bytes(&model);
                    let transcript =
                        format!("{prompt}{}\n", report.text);
                    let query = last_user_query(&body).unwrap_or_default();
                    finalize_generated(shared, &model_id, &sid,
                        &transcript, &query, &report.text, chimera_bytes,
                        prompt_tokens + report.tokens);
                }
                shared.record("keimkern-core", 1);
                let last = if chat {
                    json!({"id": id, "object": "chat.completion.chunk", "created": created,
                           "model": model_id,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                           "orion_synthexis": attribution(None, 1,
                               shared.pseudo_bytes() + report.state_bytes, 0)})
                } else {
                    json!({"id": id, "object": "text_completion", "created": created,
                           "model": model_id,
                           "choices": [{"index": 0, "text": "", "finish_reason": finish}]})
                };
                write!(stream, "data: {last}\r\n\r\ndata: [DONE]\r\n\r\n")?;
                stream.flush()
            } else {
                let report = generate_with_media(
                    &model,
                    &mut state,
                    Some(role),
                    &media,
                    &gen_prompt,
                    &params,
                    |_| true,
                );
                let finish = if report.stopped_by.starts_with("stop") {
                    "stop"
                } else {
                    "length"
                };
                let learned = if session_state_on {
                    let chimera_bytes = state.to_bytes(&model);
                    let transcript =
                        format!("{prompt}{}\n", report.text);
                    let query = last_user_query(&body).unwrap_or_default();
                    finalize_generated(shared, &model_id, &sid,
                        &transcript, &query, &report.text, chimera_bytes,
                        prompt_tokens + report.tokens)
                } else { false };
                shared.record("keimkern-core", 1);
                let usage = json!({
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": report.tokens,
                    "total_tokens": prompt_tokens + report.tokens,
                });
                let value = if chat {
                    json!({
                        "id": id, "object": "chat.completion", "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": report.text},
                            "finish_reason": finish,
                        }],
                        "usage": usage,
                        "keimkern": {"tok_per_sec": report.tok_per_sec, "state_bytes": report.state_bytes, "media_tokens": media_count},
                        "orion_synthexis": {
                            "service": "orion-synthexis",
                            "tier": "keimkern-core",
                            "mechanism": "generated",
                            "expert_wakes": 1,
                            "learned_to_pseudo_memory": learned,
                            "session": session_attribution(
                                shared, &model_id, &sid),
                        },
                    })
                } else {
                    json!({
                        "id": id, "object": "text_completion", "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "text": report.text, "finish_reason": finish}],
                        "usage": usage,
                        "keimkern": {"tok_per_sec": report.tok_per_sec, "state_bytes": report.state_bytes, "media_tokens": media_count},
                    })
                };
                write_json(&mut stream, 200, &value)
            }
        }

        ("GET", "/v1/orion-synthexis/tools") => {
            write_json(&mut stream, 200, &tools_list())
        }
        ("GET", "/v1/orion-synthexis/tiers") => {
            let (requests, expert_wakes, tiers) = {
                let st = shared.stats.lock().unwrap();
                (st.requests, st.expert_wakes, st.tiers.clone())
            };
            write_json(&mut stream, 200, &json!({
                "service": "orion-synthexis",
                "tiers": [
                    {"tier": "cache", "kind": "pseudo-ai"},
                    {"tier": "rules", "kind": "pseudo-ai"},
                    {"tier": "pseudo-ai", "kind": "pseudo-ai",
                     "mechanisms": ["symbolic-math", "units", "dates",
                        "extraction", "template", "macro", "bm25",
                        "dictionary", "knowledge-graph", "spell",
                        "grammar", "code-oracle", "planner",
                        "rule-engine", "decision-tree", "compression",
                        "calendar", "contacts", "json-schema",
                        "citation", "patch", "fsm-dialogue",
                        "regex-synthesis", "program-synthesis",
                        "sat-smt", "minimax-tictactoe",
                        "expert-system", "workflow-rules",
                        "sql-template", "music-theory", "chemistry",
                        "anomaly-detection", "forecasting",
                        "collaborative-filtering", "language-id",
                        "lda-topics", "kmeans", "pca",
                        "pagerank-graph", "ppm-prediction",
                        "genetic-programming", "classical-cv",
                        "audio-fingerprint", "data-cleaning",
                        "chart-gen", "physics-sim"]},
                    {"tier": "conversational", "kind": "pseudo-ai",
                     "mechanisms": ["dialogue-state", "slot-filling",
                        "retrieval-dialogue", "smalltalk", "markov",
                        "extractive-qa", "extractive-summary",
                        "paraphrase-template", "intent-classifier"]},
                    {"tier": "keimkern-core", "kind": "generated",
                     "note": "escalation; seeded experts join this tier at integration"},
                ],
                "pseudo_resident_bytes": shared.pseudo_bytes(),
                "requests": requests, "expert_wakes": expert_wakes,
                "tier_counts": tiers,
            }))
        }
        ("GET", "/v1/orion-synthexis/experts") => {
            let t0 = std::time::Instant::now();
            shared.record("seeded-experts", 0);
            write_json(&mut stream, 200, &json!({
                "object": "orion_synthexis.experts",
                "library_dir": shared.library_dir,
                "library_error": shared.library_error,
                "count": shared.experts.len(),
                "library_bytes": shared.experts.iter().map(|e| e.bytes).sum::<u64>(),
                "note": "header-only scan; listing/selection loads no weights. \
                         Seeded experts run via conductor-host/native-export \
                         (run_command per expert), not inside this API process; \
                         in-API generation tier is keimkern-core.",
                "data": shared.experts.iter().map(|e| e.to_json()).collect::<Vec<_>>(),
                "orion_synthexis": {
                    "service": "orion-synthexis", "tier": "seeded-experts",
                    "mechanism": "library-header-scan", "expert_wakes": 0,
                    "resident_bytes": shared.pseudo_bytes(),
                    "latency_us": t0.elapsed().as_micros() as u64,
                },
            }))
        }
        ("POST", "/v1/orion-synthexis/experts/select")
        | ("POST", "/v1/orion-synthexis/experts") => {
            let body: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => return error_json(&mut stream, 400,
                    &format!("invalid JSON: {e}")),
            };
            let t0 = std::time::Instant::now();
            match select_expert(&shared.experts, &body) {
                Ok((hit, reason, alternates)) => {
                    shared.record("seeded-experts", 0);
                    write_json(&mut stream, 200, &json!({
                        "object": "orion_synthexis.expert_selection",
                        "selected": hit.to_json(),
                        "reason": reason,
                        "alternates": alternates.iter().map(|e| e.to_json()).collect::<Vec<_>>(),
                        "policy": "single-best; blend only when needed",
                        "note": "selection loads no weights; run via selected.run_command",
                        "orion_synthexis": {
                            "service": "orion-synthexis", "tier": "seeded-experts",
                            "mechanism": "single-best-selection", "expert_wakes": 0,
                            "resident_bytes": shared.pseudo_bytes(),
                            "latency_us": t0.elapsed().as_micros() as u64,
                        },
                    }))
                }
                Err(e) => error_json(&mut stream, 400, &e),
            }
        }
        ("POST", path) if path.starts_with("/v1/orion-synthexis/") => {
            let body: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => return error_json(&mut stream, 400,
                    &format!("invalid JSON: {e}")),
            };
            let endpoint = path.trim_start_matches("/v1/orion-synthexis/");
            let (tool, args): (String, Value) = match endpoint {
                "tools/call" => {
                    let name = body.get("tool")
                        .or_else(|| body.get("name"))
                        .and_then(Value::as_str).unwrap_or("")
                        .to_string();
                    let args = body.get("arguments")
                        .or_else(|| body.get("args"))
                        .cloned().unwrap_or_else(|| body.clone());
                    // OpenAI tool-call arguments may be a JSON string.
                    let args = match &args {
                        Value::String(text) => serde_json::from_str(text)
                            .unwrap_or_else(|_| json!({})),
                        other => other.clone(),
                    };
                    (name, args)
                }
                "pseudo" => ("pseudo_answer".into(), body.clone()),
                "symbolic" => ("symbolic_math".into(), body.clone()),
                "search" => ("search_bm25".into(), body.clone()),
                "templates" => ("template_fill".into(), body.clone()),
                "dialogue" => ("dialogue".into(), body.clone()),
                "verifier" => ("verify".into(), body.clone()),
                "extract" => ("extract".into(), body.clone()),
                "grammar" => ("grammar_fix".into(), body.clone()),
                "lint" => ("lint_code".into(), body.clone()),
                "validate" => ("validate_json".into(), body.clone()),
                "citations" => ("check_citations".into(), body.clone()),
                "summarize" => ("summarize".into(), body.clone()),
                "intent" => ("classify_intent".into(), body.clone()),
                "session" => ("session_state".into(), body.clone()),
                "session/fact" => ("session_fact".into(), body.clone()),
                "session/reset" => ("session_reset".into(), body.clone()),
                "more" => ("pseudo_more".into(), body.clone()),
                "route" => ("natural_route".into(), body.clone()),
                other => return error_json(&mut stream, 404,
                    &format!("unknown orion-synthexis endpoint {other}")),
            };
            let t0 = std::time::Instant::now();
            match call_tool(shared, &tool, &args) {
                Ok((result, tier, mechanism)) => {
                    shared.record(tier, 0);
                    write_json(&mut stream, 200, &json!({
                        "object": "orion_synthexis.tool_result",
                        "tool": tool, "result": result,
                        "orion_synthexis": {
                            "service": "orion-synthexis", "tier": tier,
                            "mechanism": mechanism, "expert_wakes": 0,
                            "resident_bytes": shared.pseudo_bytes(),
                            "latency_us": t0.elapsed().as_micros() as u64,
                        },
                    }))
                }
                Err(e) => error_json(&mut stream, 400, &e),
            }
        }
        ("GET", _) | ("POST", _) => error_json(&mut stream, 404, "unknown route"),
        _ => error_json(&mut stream, 405, "method not allowed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keimkern::{save_checkpoint, train_tokenizer, KeimConfig};

    fn tiny_checkpoint() -> String {
        let text = "User: Hi there. Assistant: Hello. How can I help? \
                    Q: 2+3= A: 5 Q: 4+4= A: 8 code patch tool call text chat"
            .repeat(20);
        let tok = train_tokenizer(&text, 256).expect("tokenizer");
        let mut cfg = KeimConfig {
            vocab: tok.vocabulary().len(),
            hidden: 32,
            layers: 2,
            basis_k: 2,
            rank: 4,
            emb_dim: 8,
            loops: 1,
            heads: 4,
            ..Default::default()
        };
        cfg.alpha_hyper_rank = 0;
        let mut model = KeimModel::new(cfg);
        model.tokenizer = Some(tok);
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "keimkern-api-test-{}-{}.ckpt",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        save_checkpoint(&model, path.to_str().unwrap()).expect("save");
        path.to_string_lossy().into_owned()
    }

    fn http(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream.write_all(request.as_bytes()).expect("write");
        let mut response = String::new();
        stream.read_to_string(&mut response).expect("read");
        response
    }

    #[test]
    fn api_models_chat_completions_and_streaming() {
        let ckpt = tiny_checkpoint();
        let server = start_server(&ApiConfig {
            addr: "127.0.0.1:0".to_string(),
            checkpoint: ckpt.clone(),
            token: None, ..Default::default()
        })
        .expect("start server");
        let addr = server.addr;

        let models = http(addr, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(models.contains("200 OK"), "{models}");
        assert!(models.contains("keimkern-code"), "{models}");

        let body = json!({
            "model": "keimkern-chat",
            "messages": [{"role": "user", "content": "Hi there"}],
            "max_tokens": 8, "temperature": 0.0,
        })
        .to_string();
        let resp = http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        );
        assert!(resp.contains("200 OK"), "{resp}");
        assert!(resp.contains("chat.completion"), "{resp}");
        assert!(resp.contains("\"usage\""), "{resp}");

        let body = json!({
            "model": "keimkern", "prompt": "Q: 2+3=\nA: ",
            "max_tokens": 4, "temperature": 0.0, "stream": true,
        })
        .to_string();
        let resp = http(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        );
        assert!(resp.contains("text/event-stream"), "{resp}");
        assert!(resp.contains("[DONE]"), "{resp}");

        server.stop();
        let _ = std::fs::remove_file(ckpt);
    }

    #[test]
    fn api_token_auth_and_role_selection() {
        assert_eq!(role_from("keimkern-code", &json!({})), ROLE_CODE);
        assert_eq!(role_from("keimkern", &json!({"role": "tool"})), ROLE_TOOL);
        assert_eq!(role_from("keimkern-text", &json!({})), ROLE_TEXT);
        assert_eq!(role_from("keimkern", &json!({})), ROLE_CHAT);

        let ckpt = tiny_checkpoint();
        let server = start_server(&ApiConfig {
            addr: "127.0.0.1:0".to_string(),
            checkpoint: ckpt.clone(),
            token: Some("secret-token".to_string()),
            ..Default::default()
        })
        .expect("start server");
        let addr = server.addr;
        let denied = http(addr, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(denied.contains("401"), "{denied}");
        let allowed = http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer secret-token\r\n\r\n",
        );
        assert!(allowed.contains("200 OK"), "{allowed}");
        server.stop();
        let _ = std::fs::remove_file(ckpt);
    }

    #[test]
    fn api_chat_with_image_part() {
        // 48x48 red PNG, base64 via a tiny encoder-free fixture: build
        // with the image crate, encode base64 manually.
        let img = image::RgbImage::from_pixel(48, 48, image::Rgb([200, 30, 30]));
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        let bytes = buf.into_inner();
        const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64 = String::new();
        for trio in bytes.chunks(3) {
            let mut acc = 0u32;
            for i in 0..3 {
                acc = (acc << 8) | *trio.get(i).unwrap_or(&0) as u32;
            }
            for i in 0..4 {
                if i <= trio.len() {
                    b64.push(B64[((acc >> (18 - 6 * i)) & 63) as usize] as char);
                } else {
                    b64.push('=');
                }
            }
        }
        let ckpt = tiny_checkpoint();
        let server = start_server(&ApiConfig {
            addr: "127.0.0.1:0".to_string(),
            checkpoint: ckpt.clone(),
            token: None, ..Default::default()
        })
        .expect("start server");
        let addr = server.addr;
        let body = json!({
            "model": "keimkern-chat",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe this"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}},
            ]}],
            "max_tokens": 4, "temperature": 0.0,
        })
        .to_string();
        let resp = http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        );
        assert!(resp.contains("200 OK"), "{resp}");
        assert!(resp.contains("\"media_tokens\":1"), "{resp}");
        server.stop();
        let _ = std::fs::remove_file(ckpt);
    }

    #[test]
    fn chat_prompt_flattens_messages() {
        let prompt = chat_prompt(&json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Name?"},
        ]}))
        .unwrap();
        assert_eq!(
            prompt,
            "Be brief.\nUser: Hi\nAssistant: Hello\nUser: Name?\nAssistant: "
        );
    }
    fn post(addr: SocketAddr, path: &str, body: Value) -> String {
        let body = body.to_string();
        http(addr, &format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(), body))
    }

    #[test]
    fn api_cascade_pseudo_first_with_attribution() {
        let ckpt = tiny_checkpoint();
        let server = start_server(&ApiConfig {
            addr: "127.0.0.1:0".to_string(),
            checkpoint: ckpt.clone(), token: None,
            ..Default::default()
        }).expect("start server");
        let addr = server.addr;

        let models = http(addr, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(models.contains("orion-synthexis"), "{models}");

        // Symbolic math resolves pseudo, zero expert wakes.
        let resp = post(addr, "/v1/chat/completions", json!({
            "model": "orion-synthexis",
            "messages": [{"role": "user", "content": "what is sqrt(144) + 2^3"}],
        }));
        assert!(resp.contains("\"content\":\"20\""), "{resp}");
        assert!(resp.contains("\"tier\":\"pseudo-ai\""), "{resp}");
        assert!(resp.contains("\"mechanism\":\"symbolic-math\""), "{resp}");
        assert!(resp.contains("\"expert_wakes\":0"), "{resp}");

        // Conversational greeting, session state.
        let resp = post(addr, "/v1/chat/completions", json!({
            "model": "orion-synthexis", "session_id": "s1",
            "messages": [{"role": "user", "content": "hello there"}],
        }));
        assert!(resp.contains("Hello"), "{resp}");
        assert!(resp.contains("\"expert_wakes\":0"), "{resp}");

        // Pseudo-only declines instead of generating.
        let resp = post(addr, "/v1/chat/completions", json!({
            "model": "orion-synthexis-pseudo",
            "messages": [{"role": "user",
                "content": "explain quantum entanglement in depth"}],
        }));
        assert!(resp.contains("\"escalated\":true"), "{resp}");
        assert!(resp.contains("\"expert_wakes\":0"), "{resp}");

        // Streaming pseudo answer is one SSE chunk + DONE.
        let resp = post(addr, "/v1/chat/completions", json!({
            "model": "orion-synthexis", "stream": true,
            "messages": [{"role": "user", "content": "15% of 200"}],
        }));
        assert!(resp.contains("text/event-stream"), "{resp}");
        assert!(resp.contains("\"content\":\"30\""), "{resp}");
        assert!(resp.contains("[DONE]"), "{resp}");

        // Natural phrasing routes into pseudo payload mechanisms.
        let resp = post(addr, "/v1/chat/completions", json!({
            "model": "orion-synthexis",
            "messages": [{"role": "user",
                "content": "could you check the spelling of teh recieve?"}],
        }));
        assert!(resp.contains("\"content\":\"the receive\""), "{resp}");
        assert!(resp.contains("natural:spell:spell"), "{resp}");
        assert!(resp.contains("\"expert_wakes\":0"), "{resp}");
        // Anti-hijack: discussing spellcheck must not route; the
        // pseudo-only model escalates instead of spellchecking.
        let resp = post(addr, "/v1/chat/completions", json!({
            "model": "orion-synthexis-pseudo",
            "messages": [{"role": "user",
                "content": "what does spellcheck mean?"}],
        }));
        assert!(resp.contains("\"escalated\":true"), "{resp}");
        // Route endpoint exposes intent/canonical/confidence.
        let resp = post(addr, "/v1/orion-synthexis/route", json!({
            "query": "find outliers in 1,1,1,50,1,1"}));
        assert!(resp.contains("\"intent\":\"anomalies\""), "{resp}");
        assert!(resp.contains("anomalies: 1,1,1,50,1,1"), "{resp}");

        // Explicit endpoints + tools.
        let resp = post(addr, "/v1/orion-synthexis/symbolic",
            json!({"query": "convert 5 km to miles"}));
        assert!(resp.contains("3.106856 miles"), "{resp}");
        let resp = post(addr, "/v1/orion-synthexis/search", json!({
            "query": "ownership borrowing",
            "documents": ["rust ownership and borrowing rules",
                          "cooking pasta with tomato sauce"]}));
        assert!(resp.contains("\"index\":0"), "{resp}");
        let resp = post(addr, "/v1/orion-synthexis/templates", json!({
            "name": "greeting",
            "slots": {"name": "Stanley", "place": "home"}}));
        assert!(resp.contains("Hello Stanley, welcome to home."), "{resp}");
        let resp = post(addr, "/v1/orion-synthexis/verifier", json!({
            "query": "what is sqrt(144) + 2^3",
            "candidates": ["21", "20"]}));
        assert!(resp.contains("\"best_index\":1"), "{resp}");
        assert!(resp.contains("exact-symbolic-math"), "{resp}");
        let resp = post(addr, "/v1/orion-synthexis/tools/call", json!({
            "tool": "extract",
            "arguments": "{\"kind\":\"emails\",\"text\":\"write a@b.com today\"}"}));
        assert!(resp.contains("a@b.com"), "{resp}");
        let tools = http(addr,
            "GET /v1/orion-synthexis/tools HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(tools.contains("pseudo_answer"), "{tools}");
        assert!(tools.contains("classify_intent"), "{tools}");
        let tiers = http(addr,
            "GET /v1/orion-synthexis/tiers HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(tiers.contains("\"expert_wakes\":0"), "{tiers}");
        assert!(tiers.contains("conversational"), "{tiers}");

        server.stop();
        let _ = std::fs::remove_file(ckpt);
    }

    #[test]
    fn api_pseudo_endpoints_require_token_when_set() {
        let ckpt = tiny_checkpoint();
        let server = start_server(&ApiConfig {
            addr: "127.0.0.1:0".to_string(),
            checkpoint: ckpt.clone(),
            token: Some("secret-token".to_string()),
            ..Default::default()
        }).expect("start server");
        let addr = server.addr;
        let denied = post(addr, "/v1/orion-synthexis/pseudo",
            json!({"query": "15% of 200"}));
        assert!(denied.contains("401"), "{denied}");
        let body = json!({"query": "15% of 200"}).to_string();
        let allowed = http(addr, &format!(
            "POST /v1/orion-synthexis/pseudo HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(), body));
        assert!(allowed.contains("\"text\":\"30\""), "{allowed}");
        server.stop();
        let _ = std::fs::remove_file(ckpt);
    }

    #[test]
    fn api_unified_session_pseudo_then_generated() {
        let ckpt = tiny_checkpoint();
        let server = start_server(&ApiConfig {
            addr: "127.0.0.1:0".to_string(),
            checkpoint: ckpt.clone(),
            token: None, ..Default::default()
        }).expect("start server");
        let addr = server.addr;
        // Pseudo turn under the shared model id absorbs into Chimera.
        let resp = post(addr, "/v1/chat/completions", json!({
            "model": "orion-synthexis", "session_id": "uni1",
            "messages": [{"role": "user",
                          "content": "15% of 200"}],
            "max_tokens": 8, "temperature": 0.0}));
        assert!(resp.contains("\"expert_wakes\":0"), "{resp}");
        assert!(resp.contains("\"pseudo_turns\":1"), "{resp}");
        assert!(!resp.contains("\"chimera_bytes\":0"), "{resp}");
        // Fact into unified memory.
        let resp = post(addr, "/v1/orion-synthexis/session/fact", json!({
            "session_id": "uni1", "key": "project", "value": "KeimKern"}));
        assert!(resp.contains("KeimKern"), "{resp}");
        // Generated turn inherits the same session recurrence.
        let resp = post(addr, "/v1/chat/completions", json!({
            "model": "orion-synthexis", "session_id": "uni1",
            "cascade": false,
            "messages": [
                {"role": "user", "content": "15% of 200"},
                {"role": "assistant", "content": "30"},
                {"role": "user", "content": "tell me more"}],
            "max_tokens": 4, "temperature": 0.0}));
        assert!(resp.contains("\"expert_wakes\":1"), "{resp}");
        assert!(resp.contains("\"generated_turns\":1"), "{resp}");
        assert!(resp.contains("\"pseudo_turns\":1"), "{resp}");
        // Inspect + reset.
        let resp = post(addr, "/v1/orion-synthexis/session",
            json!({"session_id": "uni1"}));
        assert!(resp.contains("\"verified_qa\":1"), "{resp}");
        let resp = post(addr, "/v1/orion-synthexis/session/reset",
            json!({"session_id": "uni1"}));
        assert!(resp.contains("\"reset\":true"), "{resp}");
        let resp = post(addr, "/v1/orion-synthexis/session",
            json!({"session_id": "uni1"}));
        assert!(resp.contains("\"pseudo_turns\":0"), "{resp}");
        server.stop();
        let _ = std::fs::remove_file(ckpt);
    }
    #[test]
    fn api_experts_scan_and_single_best_selection() {
        // Temp library: one valid MLP-only .keimseed (header-built),
        // one native .keimnsd header, one corrupt seed, one ignored file.
        let dir = std::env::temp_dir().join(format!(
            "keimkern-api-lib-{}-{}", std::process::id(), now_unix()));
        std::fs::create_dir_all(&dir).unwrap();
        // v2 header: block16 basis3 cand256 coeff4 -> bytes/block =
        // ceil((8+8+3*4)/8)=4; tensors: norm raw 64, gate [128,64]
        // numel 8192 -> 512 blocks * 4 = 2048 bytes payload.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"KEIMSEED");
        for v in [2u32, 16, 3, 256, 4] { buf.extend_from_slice(&v.to_le_bytes()); }
        buf.extend_from_slice(&7u64.to_le_bytes()); // master seed
        buf.extend_from_slice(&2u64.to_le_bytes()); // tensor count
        let header_len = buf.len()
            + (4 + 18 + 4 + 8 + 1 + 8 + 8)   // output_norm.weight [64]
            + (4 + 21 + 4 + 16 + 1 + 8 + 8); // blk.0.ffn_gate.weight [128,64]
        let mut tensor = |buf: &mut Vec<u8>, name: &str, shape: &[u64],
                          raw: u8, offset: u64, byte_len: u64| {
            buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for d in shape { buf.extend_from_slice(&d.to_le_bytes()); }
            buf.push(raw);
            buf.extend_from_slice(&offset.to_le_bytes());
            buf.extend_from_slice(&byte_len.to_le_bytes());
        };
        tensor(&mut buf, "output_norm.weight", &[64], 1,
               header_len as u64, 128);
        tensor(&mut buf, "blk.0.ffn_gate.weight", &[128, 64], 0,
               (header_len + 128) as u64, 2048);
        buf.resize(header_len + 128 + 2048, 0);
        std::fs::write(dir.join("Tiny-mlp.keimseed"), &buf).unwrap();
        let mut nsd = Vec::new();
        nsd.extend_from_slice(b"KEIMNSD1");
        nsd.extend_from_slice(&1u32.to_le_bytes());
        nsd.extend_from_slice(&0u64.to_le_bytes());
        nsd.extend_from_slice(&0u64.to_le_bytes()); // meta_len
        nsd.extend_from_slice(&3u64.to_le_bytes()); // tensors
        std::fs::write(dir.join("BitNet-tiny.keimnsd"), &nsd).unwrap();
        std::fs::write(dir.join("Broken.keimseed"), b"nope").unwrap();
        std::fs::write(dir.join("notes.txt"), b"ignored").unwrap();

        let ckpt = tiny_checkpoint();
        let server = start_server(&ApiConfig {
            addr: "127.0.0.1:0".to_string(),
            checkpoint: ckpt.clone(),
            library_dir: Some(dir.to_string_lossy().into_owned()),
            ..Default::default()
        }).expect("start server");
        let addr = server.addr;
        let list = http(addr, "GET /v1/orion-synthexis/experts HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(list.contains("\"count\":3"), "{list}");
        assert!(list.contains("\"id\":\"Tiny-mlp\""), "{list}");
        assert!(list.contains("\"mlp_only\":true"), "{list}");
        assert!(list.contains("\"conductor_compatible\":true"), "{list}");
        assert!(list.contains("\"hidden\":64"), "{list}");
        assert!(list.contains("native-bitnet-runner"), "{list}");
        // Single-best default: conductor MLP expert beats native/corrupt.
        let sel = post(addr, "/v1/orion-synthexis/experts/select", json!({}));
        assert!(sel.contains("\"id\":\"Tiny-mlp\""), "{sel}");
        assert!(sel.contains("\"expert_wakes\":0"), "{sel}");
        // Explicit id + keyword + budget + unknown id.
        let sel = post(addr, "/v1/orion-synthexis/experts/select",
            json!({"expert_id": "BitNet-tiny"}));
        assert!(sel.contains("explicit expert_id"), "{sel}");
        let sel = post(addr, "/v1/orion-synthexis/experts/select",
            json!({"query": "bitnet ternary"}));
        assert!(sel.contains("\"id\":\"BitNet-tiny\""), "{sel}");
        let sel = post(addr, "/v1/orion-synthexis/experts/select",
            json!({"max_bytes": 10}));
        assert!(sel.contains("400"), "{sel}");
        let sel = post(addr, "/v1/orion-synthexis/experts/select",
            json!({"expert_id": "nope"}));
        assert!(sel.contains("unknown expert_id"), "{sel}");
        server.stop();
        let _ = std::fs::remove_file(ckpt);
        let _ = std::fs::remove_dir_all(dir);
    }
}
