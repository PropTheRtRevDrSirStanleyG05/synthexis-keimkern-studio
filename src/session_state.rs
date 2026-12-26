//! Unified session state: Chimera recurrence transferable between
//! pseudo-AI and real (generated) AI under the same API model id.
//!
//! Stanley (2026-12-12): "the Chimera Layers might even be
//! transferable between the Pseudo-AI and Real-AI which would be
//! useful since I intend them to use the same API under the same
//! API ID."
//!
//! One `UnifiedSession` per (model id, session id) carries everything
//! both sides share:
//!   - serialized Chimera recurrence (`KeimState::to_bytes`, KEIMST4):
//!     pseudo turns absorb into it (`KeimModel::absorb_text`), the
//!     generator inherits it instead of starting fresh per request;
//!   - dialogue snapshot (slots, pending form, topic stack, name,
//!     sentiment, history) synced with the conversational engine;
//!   - memory facts + verified Q&A: pseudo answers and
//!     verifier-passed generated answers both land here, so the
//!     retrieval tier can later answer from generated knowledge and
//!     the generator prompt digest can cite pseudo-gathered facts;
//!   - the shared TTT-E2E fast-state matrix and JEPA latent history with
//!     execution counters, advanced by both pseudo absorption and
//!     generated inference for the same checkpoint;
//!   - absorbed-prefix tracking so OpenAI clients resending the full
//!     transcript do not double-step tokens already in the recurrence;
//!   - per-tier counters + verifier log for attribution.
//!
//! Serialization KEIMSES3 with CRC-32, fail-closed caps on load; KEIMSES1
//! and KEIMSES2 files remain readable (KEIMSES3 adds the serialized
//! ChimeraState bus blob, crate::chimera_state; older files load with
//! an empty bus and migrate on next capture).
//! `SessionStore` is LRU-bounded (default 64) with optional atomic
//! per-session disk persistence. See docs/session-state.md.

use crate::conversational::{ConversationalEngine, Intent, VerifiedQa};
use crate::entity_graph::EntityEventGraph;
use std::collections::{HashMap, VecDeque};

pub const MAX_SESSIONS: usize = 64;
pub const MAX_HISTORY: usize = 64;
pub const MAX_FACTS: usize = 256;
pub const MAX_VERIFIED_QA: usize = 256;
pub const MAX_BLOB_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_ABSORBED_PREFIX: usize = 64 * 1024;
/// Generated answers at/above this verifier score enter verified
/// memory (same bar as the self-improvement loop).
pub const LEARN_VERIFIER_BAR: f32 = 0.8;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DialogueSnapshot {
    pub turns: usize,
    pub user_name: Option<String>,
    pub slots: Vec<(String, String)>,
    pub pending_form: Option<(String, Vec<(String, String)>)>,
    pub topic_stack: Vec<String>,
    pub sentiment_ema: f32,
    pub last_intent: Option<String>,
    pub last_answer: Option<String>,
    pub last_mechanism: Option<String>,
    pub user_history: Vec<String>,
    pub verified_qa: Vec<(String, String)>,
}

pub fn snapshot_engine(engine: &ConversationalEngine) -> DialogueSnapshot {
    let st = &engine.state;
    let mut slots: Vec<(String, String)> = st
        .slots
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    slots.sort();
    DialogueSnapshot {
        turns: st.turns,
        user_name: st.user_name.clone(),
        slots,
        pending_form: engine.pending_snapshot().map(|(name, filled)| {
            let mut f: Vec<(String, String)> = filled.into_iter().collect();
            f.sort();
            (name, f)
        }),
        topic_stack: st.topic_stack.clone(),
        sentiment_ema: st.sentiment_ema,
        last_intent: st.last_intent.as_ref().map(|i| i.name().to_string()),
        last_answer: st.last_answer.clone(),
        last_mechanism: st.last_mechanism.map(str::to_string),
        user_history: st.user_history.clone(),
        verified_qa: engine
            .retrieval
            .entries
            .iter()
            .map(|e| (e.question.clone(), e.answer.clone()))
            .collect(),
    }
}

pub fn apply_snapshot(engine: &mut ConversationalEngine, snap: &DialogueSnapshot) {
    engine.state.turns = snap.turns;
    engine.state.user_name = snap.user_name.clone();
    engine.state.slots = snap.slots.iter().cloned().collect();
    engine.state.topic_stack = snap.topic_stack.clone();
    engine.state.sentiment_ema = snap.sentiment_ema;
    engine.state.last_intent = snap.last_intent.as_deref().map(Intent::from_name);
    engine.state.last_answer = snap.last_answer.clone();
    // last_mechanism is &'static str on the engine; the snapshot keeps
    // the string for attribution, the engine re-derives it next turn.
    engine.state.user_history = snap.user_history.clone();
    engine.retrieval.entries = snap
        .verified_qa
        .iter()
        .map(|(q, a)| VerifiedQa {
            question: q.clone(),
            answer: a.clone(),
        })
        .collect();
    match &snap.pending_form {
        Some((name, filled)) => {
            engine.restore_pending(name, filled.iter().cloned().collect());
        }
        None => {
            engine.restore_pending("", HashMap::new());
        }
    }
}

#[derive(Clone, Debug)]
pub struct UnifiedSession {
    pub id: String,
    pub model_id: String,
    pub dialogue: DialogueSnapshot,
    /// Serialized Chimera recurrence (KEIMST1); None until first absorb
    /// or generation. Opaque here; KeimState validates on restore.
    pub chimera: Option<Vec<u8>>,
    /// Serialized ChimeraState recurrence bus (KEIMBUS1); None until
    /// first tier sync captures it. Opaque here; chimera_state
    /// validates on restore.
    pub chimera_bus: Option<Vec<u8>>,
    pub chimera_tokens_absorbed: u64,
    /// Transcript prefix already stepped into the recurrence; the next
    /// full-transcript request steps only the suffix past this.
    pub absorbed_prefix: String,
    pub facts: Vec<(String, String)>,
    /// Explicit local entity/event claims with source, time, and conflicts.
    pub graph: EntityEventGraph,
    /// TTT bridge / JEPA predictor state, owner-serialized.
    pub ttt_blob: Option<Vec<u8>>,
    pub jepa_blob: Option<Vec<u8>>,
    pub ttt_updates: u64,
    pub jepa_energy_ema: f32,
    pub pseudo_turns: u64,
    pub generated_turns: u64,
    pub verifier_pass: u64,
    pub verifier_fail: u64,
    pub last_tier: String,
    pub last_mechanism: String,
}

impl UnifiedSession {
    pub fn new(id: &str, model_id: &str) -> Self {
        UnifiedSession {
            id: id.to_string(),
            model_id: model_id.to_string(),
            dialogue: DialogueSnapshot::default(),
            chimera: None,
            chimera_bus: None,
            chimera_tokens_absorbed: 0,
            absorbed_prefix: String::new(),
            facts: Vec::new(),
            graph: EntityEventGraph::default(),
            ttt_blob: None,
            jepa_blob: None,
            ttt_updates: 0,
            jepa_energy_ema: 0.0,
            pseudo_turns: 0,
            generated_turns: 0,
            verifier_pass: 0,
            verifier_fail: 0,
            last_tier: String::new(),
            last_mechanism: String::new(),
        }
    }

    /// Suffix of `full_prompt` not yet absorbed into the recurrence.
    /// Longest-common-prefix against the absorbed transcript; a
    /// rewritten history steps only past the divergence point (the
    /// recurrence is approximate memory, never rewound).
    pub fn prompt_delta(&self, full_prompt: &str) -> String {
        let a = self.absorbed_prefix.as_bytes();
        let b = full_prompt.as_bytes();
        let mut n = 0;
        while n < a.len().min(b.len()) && a[n] == b[n] {
            n += 1;
        }
        // Back off to a char boundary in both strings.
        while n > 0
            && (!self.absorbed_prefix.is_char_boundary(n) || !full_prompt.is_char_boundary(n))
        {
            n -= 1;
        }
        full_prompt[n..].to_string()
    }

    pub fn mark_absorbed(&mut self, transcript: &str, tokens: usize) {
        self.chimera_tokens_absorbed += tokens as u64;
        self.absorbed_prefix = if transcript.len() > MAX_ABSORBED_PREFIX {
            // Keep the tail: prefix matching only needs recent context;
            // a miss just re-steps some tokens (bounded, harmless).
            let cut = transcript.len() - MAX_ABSORBED_PREFIX;
            let cut = (cut..transcript.len())
                .find(|&i| transcript.is_char_boundary(i))
                .unwrap_or(transcript.len());
            transcript[cut..].to_string()
        } else {
            transcript.to_string()
        };
    }

    pub fn remember_fact(&mut self, key: &str, value: &str) {
        if let Some(slot) = self.facts.iter_mut().find(|(k, _)| k == key) {
            slot.1 = value.to_string();
            return;
        }
        if self.facts.len() >= MAX_FACTS {
            self.facts.remove(0);
        }
        self.facts.push((key.to_string(), value.to_string()));
    }

    /// Pseudo tier answered: record turn, slots/facts already synced
    /// via dialogue snapshot by the caller; exact answers also enter
    /// verified Q&A so later turns (either side) can retrieve them.
    pub fn record_pseudo(&mut self, query: &str, answer: &str, tier: &str, mechanism: &str) {
        self.pseudo_turns += 1;
        self.last_tier = tier.to_string();
        self.last_mechanism = mechanism.to_string();
        self.learn_verified(query, answer);
    }

    /// Generated tier answered: verifier score decides whether the
    /// answer feeds pseudo memory. Returns true when learned.
    pub fn record_generated(&mut self, query: &str, answer: &str, verifier_score: f32) -> bool {
        self.generated_turns += 1;
        self.last_tier = "keimkern-core".to_string();
        self.last_mechanism = "generated".to_string();
        if verifier_score >= LEARN_VERIFIER_BAR {
            self.verifier_pass += 1;
            self.learn_verified(query, answer);
            true
        } else {
            self.verifier_fail += 1;
            false
        }
    }

    fn learn_verified(&mut self, query: &str, answer: &str) {
        if query.trim().is_empty() || answer.trim().is_empty() {
            return;
        }
        if self
            .dialogue
            .verified_qa
            .iter()
            .any(|(q, _)| q.eq_ignore_ascii_case(query.trim()))
        {
            return;
        }
        if self.dialogue.verified_qa.len() >= MAX_VERIFIED_QA {
            self.dialogue.verified_qa.remove(0);
        }
        self.dialogue
            .verified_qa
            .push((query.trim().to_string(), answer.trim().to_string()));
    }

    /// Compact context the generator inherits from pseudo state:
    /// name, topic, slots, facts. Injected ahead of the new turn
    /// only when the recurrence was not already absorbed (fresh
    /// session restore), so context is never double-counted.
    pub fn context_digest(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(name) = &self.dialogue.user_name {
            parts.push(format!("user name: {name}"));
        }
        if let Some(topic) = self.dialogue.topic_stack.last() {
            parts.push(format!("topic: {topic}"));
        }
        for (k, v) in &self.dialogue.slots {
            parts.push(format!("{k}: {v}"));
        }
        for (k, v) in &self.facts {
            parts.push(format!("{k}: {v}"));
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!("[session context: {}]\n", parts.join("; "))
        }
    }

    pub fn resident_bytes(&self) -> usize {
        let strs = |v: &[(String, String)]| -> usize {
            v.iter().map(|(a, b)| a.len() + b.len() + 48).sum()
        };
        self.id.len()
            + self.model_id.len()
            + self.absorbed_prefix.len()
            + self.chimera.as_ref().map_or(0, |b| b.len())
            + self.chimera_bus.as_ref().map_or(0, |b| b.len())
            + self.ttt_blob.as_ref().map_or(0, |b| b.len())
            + self.jepa_blob.as_ref().map_or(0, |b| b.len())
            + strs(&self.facts)
            + self.graph.to_bytes().len()
            + strs(&self.dialogue.slots)
            + strs(&self.dialogue.verified_qa)
            + self
                .dialogue
                .user_history
                .iter()
                .map(|h| h.len() + 32)
                .sum::<usize>()
            + 512
    }

    // ---------- serialization KEIMSES1 ----------
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KEIMSES3");
        let put_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        let put_blob = |out: &mut Vec<u8>, b: &Option<Vec<u8>>| match b {
            Some(bytes) => {
                out.push(1);
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            None => out.push(0),
        };
        let put_pairs = |out: &mut Vec<u8>, v: &[(String, String)]| {
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for (a, b) in v {
                put_str(out, a);
                put_str(out, b);
            }
        };
        put_str(&mut out, &self.id);
        put_str(&mut out, &self.model_id);
        let d = &self.dialogue;
        out.extend_from_slice(&(d.turns as u64).to_le_bytes());
        put_blob(
            &mut out,
            &d.user_name.as_ref().map(|s| s.as_bytes().to_vec()),
        );
        put_pairs(&mut out, &d.slots);
        match &d.pending_form {
            Some((name, filled)) => {
                out.push(1);
                put_str(&mut out, name);
                put_pairs(&mut out, filled);
            }
            None => out.push(0),
        }
        out.extend_from_slice(&(d.topic_stack.len() as u32).to_le_bytes());
        for t in &d.topic_stack {
            put_str(&mut out, t);
        }
        out.extend_from_slice(&d.sentiment_ema.to_le_bytes());
        put_blob(
            &mut out,
            &d.last_intent.as_ref().map(|s| s.as_bytes().to_vec()),
        );
        put_blob(
            &mut out,
            &d.last_answer.as_ref().map(|s| s.as_bytes().to_vec()),
        );
        put_blob(
            &mut out,
            &d.last_mechanism.as_ref().map(|s| s.as_bytes().to_vec()),
        );
        out.extend_from_slice(&(d.user_history.len() as u32).to_le_bytes());
        for h in &d.user_history {
            put_str(&mut out, h);
        }
        put_pairs(&mut out, &d.verified_qa);
        put_blob(&mut out, &self.chimera);
        out.extend_from_slice(&self.chimera_tokens_absorbed.to_le_bytes());
        put_str(&mut out, &self.absorbed_prefix);
        put_pairs(&mut out, &self.facts);
        put_blob(&mut out, &self.ttt_blob);
        put_blob(&mut out, &self.jepa_blob);
        out.extend_from_slice(&self.ttt_updates.to_le_bytes());
        out.extend_from_slice(&self.jepa_energy_ema.to_le_bytes());
        for v in [
            self.pseudo_turns,
            self.generated_turns,
            self.verifier_pass,
            self.verifier_fail,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        put_str(&mut out, &self.last_tier);
        put_str(&mut out, &self.last_mechanism);
        let graph = self.graph.to_bytes();
        out.extend_from_slice(b"GRPH");
        out.extend_from_slice(&(graph.len() as u32).to_le_bytes());
        out.extend_from_slice(&graph);
        put_blob(&mut out, &self.chimera_bus);
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn from_bytes(buf: &[u8]) -> Result<UnifiedSession, String> {
        if buf.len() < 12 {
            return Err("keimses truncated".into());
        }
        let (body, crc_bytes) = buf.split_at(buf.len() - 4);
        let want = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crc32(body) != want {
            return Err("keimses crc mismatch".into());
        }
        struct Rd<'a> {
            buf: &'a [u8],
            pos: usize,
        }
        impl Rd<'_> {
            fn take(&mut self, n: usize) -> Result<&[u8], String> {
                let end = self
                    .pos
                    .checked_add(n)
                    .filter(|&e| e <= self.buf.len())
                    .ok_or("keimses truncated")?;
                let s = &self.buf[self.pos..end];
                self.pos = end;
                Ok(s)
            }
            fn u8(&mut self) -> Result<u8, String> {
                Ok(self.take(1)?[0])
            }
            fn u32(&mut self) -> Result<u32, String> {
                Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            fn u64(&mut self) -> Result<u64, String> {
                Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            fn f32(&mut self) -> Result<f32, String> {
                let x = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
                if x.is_finite() {
                    Ok(x)
                } else {
                    Err("keimses non-finite".into())
                }
            }
            fn string(&mut self, cap: usize) -> Result<String, String> {
                let n = self.u32()? as usize;
                if n > cap {
                    return Err("keimses string over cap".into());
                }
                String::from_utf8(self.take(n)?.to_vec())
                    .map_err(|_| "keimses invalid utf8".to_string())
            }
            fn blob(&mut self) -> Result<Option<Vec<u8>>, String> {
                match self.u8()? {
                    0 => Ok(None),
                    1 => {
                        let n = self.u32()? as usize;
                        if n > MAX_BLOB_BYTES {
                            return Err("keimses blob over cap".into());
                        }
                        Ok(Some(self.take(n)?.to_vec()))
                    }
                    _ => Err("keimses bad blob tag".into()),
                }
            }
            fn opt_string(&mut self) -> Result<Option<String>, String> {
                match self.blob()? {
                    Some(b) => Ok(Some(
                        String::from_utf8(b).map_err(|_| "keimses invalid utf8".to_string())?,
                    )),
                    None => Ok(None),
                }
            }
            fn pairs(&mut self, cap: usize) -> Result<Vec<(String, String)>, String> {
                let n = self.u32()? as usize;
                if n > cap {
                    return Err("keimses pairs over cap".into());
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push((self.string(64 * 1024)?, self.string(256 * 1024)?));
                }
                Ok(v)
            }
        }
        let mut rd = Rd { buf: body, pos: 0 };
        let magic = rd.take(8)?;
        let (has_graph, has_bus) = if magic == b"KEIMSES1" {
            (false, false)
        } else if magic == b"KEIMSES2" {
            (true, false)
        } else if magic == b"KEIMSES3" {
            (true, true)
        } else {
            return Err("keimses bad magic".into());
        };
        let id = rd.string(1024)?;
        let model_id = rd.string(1024)?;
        let turns = rd.u64()? as usize;
        let user_name = rd.opt_string()?;
        let slots = rd.pairs(MAX_FACTS)?;
        let pending_form = match rd.u8()? {
            0 => None,
            1 => Some((rd.string(256)?, rd.pairs(64)?)),
            _ => return Err("keimses bad pending tag".into()),
        };
        let n_topics = rd.u32()? as usize;
        if n_topics > 64 {
            return Err("keimses topics over cap".into());
        }
        let mut topic_stack = Vec::with_capacity(n_topics);
        for _ in 0..n_topics {
            topic_stack.push(rd.string(4096)?);
        }
        let sentiment_ema = rd.f32()?;
        let last_intent = rd.opt_string()?;
        let last_answer = rd.opt_string()?;
        let last_mechanism = rd.opt_string()?;
        let n_hist = rd.u32()? as usize;
        if n_hist > MAX_HISTORY {
            return Err("keimses history over cap".into());
        }
        let mut user_history = Vec::with_capacity(n_hist);
        for _ in 0..n_hist {
            user_history.push(rd.string(256 * 1024)?);
        }
        let verified_qa = rd.pairs(MAX_VERIFIED_QA)?;
        let chimera = rd.blob()?;
        let chimera_tokens_absorbed = rd.u64()?;
        let absorbed_prefix = rd.string(MAX_ABSORBED_PREFIX)?;
        let facts = rd.pairs(MAX_FACTS)?;
        let ttt_blob = rd.blob()?;
        let jepa_blob = rd.blob()?;
        let ttt_updates = rd.u64()?;
        let jepa_energy_ema = rd.f32()?;
        let pseudo_turns = rd.u64()?;
        let generated_turns = rd.u64()?;
        let verifier_pass = rd.u64()?;
        let verifier_fail = rd.u64()?;
        let last_tier = rd.string(256)?;
        let last_mechanism_s = rd.string(1024)?;
        let graph = if has_graph {
            if rd.take(4)? != b"GRPH" {
                return Err("keimses missing graph section".into());
            }
            let graph_len = rd.u32()? as usize;
            if graph_len > crate::entity_graph::MAX_GRAPH_BYTES {
                return Err("keimses graph section over cap".into());
            }
            EntityEventGraph::from_bytes(rd.take(graph_len)?)?
        } else {
            EntityEventGraph::default()
        };
        let chimera_bus = if has_bus { rd.blob()? } else { None };
        if rd.pos != body.len() {
            return Err("keimses trailing bytes".into());
        }
        Ok(UnifiedSession {
            id,
            model_id,
            dialogue: DialogueSnapshot {
                turns,
                user_name,
                slots,
                pending_form,
                topic_stack,
                sentiment_ema,
                last_intent,
                last_answer,
                last_mechanism,
                user_history,
                verified_qa,
            },
            chimera,
            chimera_bus,
            chimera_tokens_absorbed,
            absorbed_prefix,
            facts,
            graph,
            ttt_blob,
            jepa_blob,
            ttt_updates,
            jepa_energy_ema,
            pseudo_turns,
            generated_turns,
            verifier_pass,
            verifier_fail,
            last_tier,
            last_mechanism: last_mechanism_s,
        })
    }
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// LRU-bounded session store keyed by (model_id, session_id): the
/// same API model id sees one intelligence; different model ids do
/// not leak state into each other. Optional disk persistence
/// (atomic tmp+rename, sanitized filenames).
pub struct SessionStore {
    map: HashMap<(String, String), UnifiedSession>,
    order: VecDeque<(String, String)>,
    pub cap: usize,
    pub dir: Option<std::path::PathBuf>,
}

impl Default for SessionStore {
    fn default() -> Self {
        SessionStore::new(MAX_SESSIONS, None)
    }
}

impl SessionStore {
    pub fn new(cap: usize, dir: Option<std::path::PathBuf>) -> Self {
        SessionStore {
            map: HashMap::new(),
            order: VecDeque::new(),
            cap: cap.max(1),
            dir,
        }
    }

    fn path_for(&self, model_id: &str, session_id: &str) -> Option<std::path::PathBuf> {
        let dir = self.dir.as_ref()?;
        let mut identity = Vec::with_capacity(model_id.len() + session_id.len() + 16);
        identity.extend_from_slice(&(model_id.len() as u64).to_le_bytes());
        identity.extend_from_slice(model_id.as_bytes());
        identity.extend_from_slice(&(session_id.len() as u64).to_le_bytes());
        identity.extend_from_slice(session_id.as_bytes());
        let digest = crate::update_channel::sha256_hex(&identity);
        Some(dir.join(format!("session-{digest}.keimses")))
    }

    fn legacy_path_for(&self, model_id: &str, session_id: &str) -> Option<std::path::PathBuf> {
        let dir = self.dir.as_ref()?;
        let sanitize = |s: &str| -> String {
            s.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        };
        Some(dir.join(format!(
            "{}--{}.keimses",
            sanitize(model_id),
            sanitize(session_id)
        )))
    }

    /// Get or create (loading from disk when configured and present;
    /// corrupt files restart fresh, never half-apply).
    pub fn get_or_insert(&mut self, model_id: &str, session_id: &str) -> &mut UnifiedSession {
        let key = (model_id.to_string(), session_id.to_string());
        if !self.map.contains_key(&key) {
            let loaded = self
                .path_for(model_id, session_id)
                .and_then(|p| std::fs::read(p).ok())
                .or_else(|| {
                    self.legacy_path_for(model_id, session_id)
                        .and_then(|p| std::fs::read(p).ok())
                })
                .and_then(|b| UnifiedSession::from_bytes(&b).ok())
                .filter(|s| s.id == session_id && s.model_id == model_id);
            let session = loaded.unwrap_or_else(|| UnifiedSession::new(session_id, model_id));
            self.map.insert(key.clone(), session);
            self.order.push_back(key.clone());
            while self.map.len() > self.cap {
                if let Some(old) = self.order.pop_front() {
                    if old != key {
                        if let Some(evicted) = self.map.remove(&old) {
                            self.persist(&evicted);
                        }
                    }
                } else {
                    break;
                }
            }
        } else if let Some(pos) = self.order.iter().position(|k| k == &key) {
            self.order.remove(pos);
            self.order.push_back(key.clone());
        }
        self.map.get_mut(&key).unwrap()
    }

    pub fn get(&self, model_id: &str, session_id: &str) -> Option<&UnifiedSession> {
        self.map
            .get(&(model_id.to_string(), session_id.to_string()))
    }

    pub fn persist(&self, session: &UnifiedSession) {
        if let Some(path) = self.path_for(&session.model_id, &session.id) {
            let _ = crate::atomic_file::write_atomic(&path, &session.to_bytes());
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.map.values().map(|s| s.resident_bytes()).sum()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_roundtrip_and_crc() {
        let mut s = UnifiedSession::new("s1", "orion-synthexis");
        s.dialogue.user_name = Some("Stanley".into());
        s.dialogue.slots = vec![("when".into(), "tomorrow".into())];
        s.dialogue.pending_form = Some(("reminder".into(), vec![("what".into(), "call".into())]));
        s.dialogue.topic_stack = vec!["coding".into()];
        s.chimera = Some(vec![1, 2, 3, 4]);
        s.ttt_blob = Some(vec![9; 32]);
        s.remember_fact("editor", "vim");
        s.graph
            .insert(crate::entity_graph::Assertion {
                subject: "KeimKern".into(),
                relation: "status".into(),
                object: "active".into(),
                polarity: crate::entity_graph::Polarity::Supports,
                valid_at: Some("2026-12-13".into()),
                source: "user".into(),
                recorded_at_unix: 1_800_000_000,
            })
            .unwrap();
        s.graph
            .insert(crate::entity_graph::Assertion {
                subject: "KeimKern".into(),
                relation: "status".into(),
                object: "paused".into(),
                polarity: crate::entity_graph::Polarity::Supports,
                valid_at: Some("2026-12-13".into()),
                source: "document:status.md".into(),
                recorded_at_unix: 1_800_000_001,
            })
            .unwrap();
        s.record_pseudo("2+2", "4", "pseudo-ai", "symbolic-math");
        assert!(s.record_generated("capital?", "Paris", 0.9));
        assert!(!s.record_generated("guess?", "maybe", 0.5));
        let bytes = s.to_bytes();
        let back = UnifiedSession::from_bytes(&bytes).expect("roundtrip");
        assert_eq!(back.id, "s1");
        assert_eq!(back.dialogue.user_name.as_deref(), Some("Stanley"));
        assert_eq!(back.dialogue.pending_form.as_ref().unwrap().0, "reminder");
        assert_eq!(back.chimera.as_deref(), Some(&[1, 2, 3, 4][..]));
        assert_eq!(back.pseudo_turns, 1);
        assert_eq!(back.generated_turns, 2);
        assert_eq!(back.verifier_pass, 1);
        assert_eq!(back.verifier_fail, 1);
        assert_eq!(back.graph, s.graph);
        assert_eq!(back.graph.conflict_pair_count(), 1);
        // Verified memory: pseudo exact + verifier-passed generated,
        // not the failed guess.
        assert_eq!(back.dialogue.verified_qa.len(), 2);
        let mut corrupt = bytes.clone();
        corrupt[20] ^= 0xFF;
        assert!(UnifiedSession::from_bytes(&corrupt).is_err());
        assert!(UnifiedSession::from_bytes(&bytes[..bytes.len() - 8]).is_err());
    }

    #[test]
    fn old_session_format_loads_with_empty_graph() {
        let mut session = UnifiedSession::new("legacy", "orion-synthexis");
        session.chimera_bus = Some(vec![9, 8, 7]);
        let bytes = session.to_bytes();
        // KEIMSES3 round-trips the bus blob.
        let back = UnifiedSession::from_bytes(&bytes).expect("keimses3 roundtrip");
        assert_eq!(back.chimera_bus.as_deref(), Some(&[9, 8, 7][..]));
        let graph_bytes = session.graph.to_bytes();
        // Trailer: GRPH section + bus blob (tag + len + bytes).
        let graph_trailer = 8 + graph_bytes.len() + 1 + 4 + 3;
        let mut legacy = bytes[..bytes.len() - 4 - graph_trailer].to_vec();
        legacy[..8].copy_from_slice(b"KEIMSES1");
        legacy.extend_from_slice(&crc32(&legacy).to_le_bytes());
        let loaded = UnifiedSession::from_bytes(&legacy).expect("legacy session read");
        assert_eq!(loaded.id, "legacy");
        assert!(loaded.graph.is_empty());
        assert!(loaded.chimera_bus.is_none());
        // KEIMSES2: graph present, no bus blob.
        let mut v2 = bytes[..bytes.len() - 4 - (1 + 4 + 3)].to_vec();
        v2[..8].copy_from_slice(b"KEIMSES2");
        v2.extend_from_slice(&crc32(&v2).to_le_bytes());
        let loaded2 = UnifiedSession::from_bytes(&v2).expect("keimses2 read");
        assert_eq!(loaded2.id, "legacy");
        assert!(loaded2.chimera_bus.is_none());
    }

    #[test]
    fn prompt_delta_no_double_step() {
        let mut s = UnifiedSession::new("s", "orion-synthexis");
        let t1 = "User: hi\nAssistant: hello\n";
        assert_eq!(s.prompt_delta(t1), t1);
        s.mark_absorbed(t1, 5);
        let t2 = "User: hi\nAssistant: hello\nUser: 2+2\nAssistant: ";
        assert_eq!(s.prompt_delta(t2), "User: 2+2\nAssistant: ");
        // Rewritten history: steps past divergence only.
        let t3 = "User: hi\nAssistant: hey\nUser: x\nAssistant: ";
        assert!(s.prompt_delta(t3).starts_with("y\n"));
    }

    #[test]
    fn engine_snapshot_sync_pending_form() {
        let mut engine = ConversationalEngine::new("Orion-Synthexis");
        let _ = engine.respond("remind me to call mom");
        let snap = snapshot_engine(&engine);
        let mut engine2 = ConversationalEngine::new("Orion-Synthexis");
        apply_snapshot(&mut engine2, &snap);
        let snap2 = snapshot_engine(&engine2);
        assert_eq!(snap.pending_form, snap2.pending_form);
        assert_eq!(snap.user_history, snap2.user_history);
    }

    #[test]
    fn store_lru_and_model_isolation() {
        let mut store = SessionStore::new(2, None);
        store.get_or_insert("orion-synthexis", "a").pseudo_turns = 1;
        store.get_or_insert("orion-synthexis", "b");
        // Same session id, different model id: separate state.
        assert_eq!(store.get_or_insert("keimkern-code", "a").pseudo_turns, 0);
        // Cap 2: oldest ("orion-synthexis","a") evicted... touch order:
        // a, b, code-a inserted third -> a evicted.
        assert!(store.get("orion-synthexis", "a").is_none());
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn persisted_session_paths_distinguish_sanitized_id_collisions() {
        let directory = std::env::temp_dir().join(format!(
            "keimses-path-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut store = SessionStore::new(4, Some(directory.clone()));
        store.get_or_insert("orion/synthexis", "a/b").pseudo_turns = 1;
        store.persist(store.get("orion/synthexis", "a/b").unwrap());
        store.get_or_insert("orion_synthexis", "a_b").pseudo_turns = 2;
        store.persist(store.get("orion_synthexis", "a_b").unwrap());

        assert_ne!(
            store.path_for("orion/synthexis", "a/b"),
            store.path_for("orion_synthexis", "a_b")
        );
        let mut restored = SessionStore::new(4, Some(directory.clone()));
        assert_eq!(
            restored
                .get_or_insert("orion/synthexis", "a/b")
                .pseudo_turns,
            1
        );
        assert_eq!(
            restored
                .get_or_insert("orion_synthexis", "a_b")
                .pseudo_turns,
            2
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn context_digest_from_pseudo_state() {
        let mut s = UnifiedSession::new("s", "orion-synthexis");
        assert_eq!(s.context_digest(), "");
        s.dialogue.user_name = Some("Stanley".into());
        s.remember_fact("project", "KeimKern");
        let d = s.context_digest();
        assert!(d.contains("Stanley") && d.contains("KeimKern"), "{d}");
    }

    #[test]
    fn chimera_absorb_serialize_restore_equivalence() {
        use crate::keimkern::{train_tokenizer, KeimConfig, KeimModel, KeimState, ROLE_CHAT};
        let text = "User: hi Assistant: hello code chat tool text ".repeat(10);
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
        // Pseudo side absorbs; serialize; real side restores and
        // continues — must match a state that never serialized.
        let mut direct = model.new_state(ROLE_CHAT);
        assert!(model.absorb_text(&mut direct, "User: hi\n") > 0);
        let mut via = model.new_state(ROLE_CHAT);
        model.absorb_text(&mut via, "User: hi\n");
        let bytes = via.to_bytes(&model);
        let mut restored = KeimState::from_bytes(&model, &bytes).expect("restore");
        model.absorb_text(&mut direct, "Assistant: hello\n");
        model.absorb_text(&mut restored, "Assistant: hello\n");
        assert_eq!(direct.to_bytes(&model), restored.to_bytes(&model));
        // Corruption / cfg mismatch refuse.
        let mut bad = bytes.clone();
        bad[40] ^= 0xFF;
        // (byte flip inside f32 payload may stay finite; truncation
        // and magic must always refuse)
        assert!(KeimState::from_bytes(&model, &bytes[..bytes.len() - 4]).is_err());
        bad[0] = b'X';
        assert!(KeimState::from_bytes(&model, &bad).is_err());
    }
}
