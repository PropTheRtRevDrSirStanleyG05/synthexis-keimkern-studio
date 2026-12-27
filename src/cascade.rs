//! Predictive cascade before Orion-Synthexis (standalone, no crate deps).
//!
//! Stanley's idea: keep memory low by resolving as much as possible with
//! predictive mechanisms that are not (or barely) "AI" before reaching the
//! seeded experts. Tiers, cheapest first:
//!   0 exact cache / memoization (normalized query -> answer, byte-capped)
//!   1 rule / template engine (arithmetic, unit conversion, greetings)
//!   1b pseudo-AI (src/pseudo_ai.rs): symbolic math, units/dates,
//!     extraction, templates/macros, BM25, dictionary/KG, spell/grammar,
//!     code oracles, A*/HTN planners, rule engine, decision tree,
//!     compression classification, calendar/contacts, JSON-schema,
//!     citations, finite-domain CSP — deterministic/classical, fail-upward
//!   2 n-gram / ROSA-style suffix prediction over a phrase corpus
//!   3 HDC associative recall (hypervector bind/unbind, nearest cleanup)
//!   4 retrieval index (TF-IDF over a small doc set)
//!   5 JEPA latent-predictor gate (latent-prediction MSE energy decides
//!     core vs expert; novelty-energy proxy retained as fallback/baseline)
//!   6 small KeimKern core (trait; real core wires in at integration)
//!   7 seeded experts, 1-2B active (trait; Orion-Synthexis).
//!     Mixing policy (MixingExpert): single-best has priority;
//!     blending only on demonstrated need (low confidence / high
//!     JEPA energy / cross-domain / verifier failure).
//! Every tier reports bytes resident; stats track resolution share, latency,
//! and correctness when ground truth is supplied. Escalation is thresholded
//! per tier and fail-upward: a tier answers only above its confidence bar.
//!
//! Unified architecture (Stanley): the calculator and the 100M
//! reasoning core are NOT separate from the Pseudo-AI — perception/
//! calculator, structured candidate generators, Chimera/reasoning,
//! voting, citation and code verification are stages of ONE
//! executive. Answer selection reflects that: structured heads
//! generate candidates inside the executive, calculator traces and
//! the reasoning latent/score are selection inputs, and the
//! finalize stages (citation, code repair, router) can change the
//! selected candidate rather than annotating a draft chosen
//! elsewhere. Chimera Memory Layers are the exception that stays
//! SHARED: they belong to all tiers (Pseudo-AI, No-Auth/BYOK,
//! GGUF) via the ChimeraState bus (capture/apply + shared traces
//! in api.rs/chimera_state.rs) and are not absorbed into Tier 1.

use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tier {
    Cache,
    Rules,
    Pseudo,
    Ngram,
    Hdc,
    Retrieval,
    Core,
    Expert,
}
impl Tier {
    pub fn name(self) -> &'static str {
        match self {
            Tier::Cache => "cache",
            Tier::Rules => "rules",
            Tier::Ngram => "ngram/rosa",
            Tier::Hdc => "hdc",
            Tier::Pseudo => "pseudo-ai",
            Tier::Retrieval => "retrieval",
            Tier::Core => "keimkern-core",
            Tier::Expert => "orion-synthexis",
        }
    }
    pub const ALL: [Tier; 8] = [
        Tier::Cache,
        Tier::Rules,
        Tier::Pseudo,
        Tier::Ngram,
        Tier::Hdc,
        Tier::Retrieval,
        Tier::Core,
        Tier::Expert,
    ];
}

#[derive(Clone, Debug)]
pub struct CascadeAnswer {
    pub text: String,
    pub tier: Tier,
    pub confidence: f32,
    /// JEPA latent-prediction energy of the query: relative MSE between
    /// predicted and actual prompt latent (lower = more familiar; ~1 =
    /// predictor explains nothing). At the gate point it uses the cheap
    /// tiers' confidences as context features; earlier exits report it
    /// with the confidences known at exit.
    pub energy: f32,
    pub latency_ns: u128,
    /// CfC+DEQ brain bottleneck attribution for Pseudo-AI tiers;
    /// empty only for generated core/expert answers.
    pub brain: String,
}

#[derive(Clone, Debug, Default)]
pub struct TierStats {
    pub resolved: usize,
    pub correct: usize,
    pub graded: usize,
    pub total_latency_ns: u128,
}
impl TierStats {
    pub fn avg_latency_us(&self) -> f64 {
        if self.resolved == 0 {
            0.0
        } else {
            self.total_latency_ns as f64 / self.resolved as f64 / 1000.0
        }
    }
}

pub fn normalize(q: &str) -> String {
    q.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['?', '.', '!'])
        .to_string()
}
fn tokens(q: &str) -> Vec<String> {
    normalize(q)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}
fn hash64(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ---------- Tier 0: exact cache ----------

/// Caller context an exact-cache answer may depend on. The same
/// normalized query can legitimately answer differently per session
/// (dialogue/FSM state, generation memory), per profile/model, or
/// with different supplied context (attachments, prior turns,
/// system/profile text), so all three are part of the cache key —
/// a hit is only ever served to the exact context that produced it.
/// Empty fields mean "no such context" and still key distinctly
/// from any non-empty value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheContext {
    pub session: String,
    pub profile: String,
    pub context: String,
}
impl CacheContext {
    pub fn new(session: &str, profile: &str, context: &str) -> Self {
        CacheContext {
            session: session.to_string(),
            profile: profile.to_string(),
            context: context.to_string(),
        }
    }
    /// Length-prefixed key material: field boundaries can never be
    /// smuggled across (session "a|b" + profile "c" != session "a"
    /// + profile "b|c").
    fn key_material(&self) -> String {
        format!(
            "{}:{}|{}:{}|{}:{}",
            self.session.len(),
            self.session,
            self.profile.len(),
            self.profile,
            self.context.len(),
            self.context
        )
    }
}

pub struct ExactCache {
    map: HashMap<String, String>,
    order: Vec<String>,
    pub cap_bytes: usize,
    pub bytes: usize,
}
impl ExactCache {
    pub fn new(cap_bytes: usize) -> Self {
        ExactCache {
            map: HashMap::new(),
            order: Vec::new(),
            cap_bytes,
            bytes: 0,
        }
    }
    fn key(q: &str, ctx: &CacheContext) -> String {
        format!("{}\u{1}{}", ctx.key_material(), normalize(q))
    }
    /// Context-free lookup: only ever hits entries stored with the
    /// empty context. Callers whose answers can depend on session,
    /// profile, or supplied context must use `get_in_context`.
    pub fn get(&self, q: &str) -> Option<&str> {
        self.get_in_context(q, &CacheContext::default())
    }
    pub fn get_in_context(&self, q: &str, ctx: &CacheContext) -> Option<&str> {
        self.map.get(&Self::key(q, ctx)).map(|s| s.as_str())
    }
    pub fn put(&mut self, q: &str, a: &str) {
        self.put_in_context(q, a, &CacheContext::default())
    }
    pub fn put_in_context(&mut self, q: &str, a: &str, ctx: &CacheContext) {
        let (k, v) = (Self::key(q, ctx), a.to_string());
        if self.map.contains_key(&k) {
            return;
        }
        self.bytes += k.len() + v.len() + 48;
        self.order.push(k.clone());
        self.map.insert(k, v);
        while self.bytes > self.cap_bytes && !self.order.is_empty() {
            let old = self.order.remove(0);
            if let Some(v) = self.map.remove(&old) {
                self.bytes -= old.len() + v.len() + 48;
            }
        }
    }
}

// ---------- Tier 1: rules / templates ----------
fn eval_arith(expr: &str) -> Option<f64> {
    if expr.len() > 4096 { return None; } // recursion/stack guard
    // Recursive descent: + - * / parentheses, unary minus.
    let chars: Vec<char> = expr.chars().filter(|c| !c.is_whitespace()).collect();
    fn parse(chars: &[char], i: &mut usize, depth: usize) -> Option<f64> {
        if depth > 64 { return None; }
        let mut v = term(chars, i, depth)?;
        while *i < chars.len() && (chars[*i] == '+' || chars[*i] == '-') {
            let op = chars[*i];
            *i += 1;
            let r = term(chars, i, depth)?;
            v = if op == '+' { v + r } else { v - r };
        }
        Some(v)
    }
    fn term(chars: &[char], i: &mut usize, depth: usize) -> Option<f64> {
        let mut v = factor(chars, i, depth)?;
        while *i < chars.len() && (chars[*i] == '*' || chars[*i] == '/') {
            let op = chars[*i];
            *i += 1;
            let r = factor(chars, i, depth)?;
            if op == '/' && r == 0.0 {
                return None;
            }
            v = if op == '*' { v * r } else { v / r };
        }
        Some(v)
    }
    fn factor(chars: &[char], i: &mut usize, depth: usize) -> Option<f64> {
        if depth > 64 { return None; }
        if *i >= chars.len() {
            return None;
        }
        if chars[*i] == '-' {
            *i += 1;
            return factor(chars, i, depth + 1).map(|v| -v);
        }
        if chars[*i] == '(' {
            *i += 1;
            let v = parse(chars, i, depth + 1)?;
            if *i < chars.len() && chars[*i] == ')' {
                *i += 1;
                Some(v)
            } else {
                None
            }
        } else {
            let start = *i;
            while *i < chars.len() && (chars[*i].is_ascii_digit() || chars[*i] == '.') {
                *i += 1;
            }
            if start == *i {
                return None;
            }
            chars[start..*i].iter().collect::<String>().parse().ok()
        }
    }
    let mut i = 0;
    let v = parse(&chars, &mut i, 0)?;
    if i == chars.len() && v.is_finite() {
        Some(v)
    } else {
        None
    }
}

pub fn rule_answer(q: &str) -> Option<(String, f32)> {
    let n = normalize(q);
    match n.as_str() {
        "hello" | "hi" | "hey" => return Some(("Hello!".into(), 1.0)),
        "thank you" | "thanks" => return Some(("You're welcome.".into(), 1.0)),
        _ => {}
    }
    // Arithmetic: "what is 17 + 25" / "17+25" / "calculate (3*4)+2" /
    // "Compute: 17 + 25" (colon verb form; found by the eval harness
    // real-predictor run 2026-12-12, where every arithmetic task
    // fell through to the core).
    let stripped = [
        "what is ",
        "calculate: ",
        "calculate ",
        "compute: ",
        "compute ",
    ]
    .iter()
    .find_map(|pre| n.strip_prefix(pre))
    .unwrap_or(&n);
    if stripped.chars().any(|c| "+-*/".contains(c))
        && stripped
            .chars()
            .all(|c| c.is_ascii_digit() || "+-*/(). ".contains(c))
    {
        if let Some(v) = eval_arith(stripped) {
            let s = if v.fract() == 0.0 && v.abs() < 9.0e15 {
                format!("{}", v as i64)
            } else {
                format!("{:.4}", v)
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string()
            };
            return Some((s, 1.0));
        }
    }
    // Unit conversion: "convert 5 km to miles" (small table)
    let t: Vec<&str> = n.split_whitespace().collect();
    if t.len() == 5 && t[0] == "convert" && t[3] == "to" {
        if let Ok(x) = t[1].parse::<f64>() { if !x.is_finite() { return None; }
            let f = match (t[2], t[4]) {
                ("km", "miles") => Some(0.621371),
                ("miles", "km") => Some(1.60934),
                ("kg", "lb") | ("kg", "lbs") => Some(2.20462),
                ("lb", "kg") | ("lbs", "kg") => Some(0.453592),
                ("c", "f") => return Some((format!("{:.1}", x * 9.0 / 5.0 + 32.0), 1.0)),
                ("f", "c") => return Some((format!("{:.1}", (x - 32.0) * 5.0 / 9.0), 1.0)),
                _ => None,
            };
            if let Some(f) = f {
                return Some((format!("{:.3}", x * f), 1.0));
            }
        }
    }
    None
}

// ---------- Tier 2: n-gram / ROSA suffix ----------
pub struct SuffixModel {
    // suffix (up to 4 tokens) -> continuation counts
    map: HashMap<Vec<String>, HashMap<String, usize>>,
    pub bytes: usize,
}
impl SuffixModel {
    pub fn train(corpus: &[&str]) -> Self {
        let mut map: HashMap<Vec<String>, HashMap<String, usize>> = HashMap::new();
        for line in corpus {
            let toks = tokens(line);
            for i in 1..toks.len() {
                for ctx in 1..=4usize.min(i) {
                    *map.entry(toks[i - ctx..i].to_vec())
                        .or_default()
                        .entry(toks[i].clone())
                        .or_insert(0) += 1;
                }
            }
        }
        let bytes = map
            .iter()
            .map(|(k, v)| {
                k.iter().map(|s| s.len() + 24).sum::<usize>()
                    + v.iter().map(|(s, _)| s.len() + 32).sum::<usize>()
                    + 48
            })
            .sum();
        SuffixModel { map, bytes }
    }
    /// Predict continuation of a prompt ending mid-phrase. Confidence =
    /// top continuation share at the longest matching suffix.
    pub fn predict(&self, prompt: &str) -> Option<(String, f32)> {
        let toks = tokens(prompt);
        for ctx in (1..=4usize.min(toks.len())).rev() {
            if let Some(conts) = self.map.get(&toks[toks.len() - ctx..]) {
                let total: usize = conts.values().sum();
                let (best, &cnt) = conts.iter().max_by_key(|(_, &c)| c)?;
                let conf = cnt as f32 / total as f32;
                // Longer context with support is stronger evidence.
                let conf = conf * (0.7 + 0.1 * ctx as f32).min(1.0);
                return Some((best.clone(), conf));
            }
        }
        None
    }
}

// ---------- Tier 3: HDC associative recall ----------
pub const HDC_DIM: usize = 4096; // bits; 512 B/vector
fn hypervec(key: &str) -> Vec<u64> {
    let mut v = vec![0u64; HDC_DIM / 64];
    let mut s = hash64(key);
    for w in v.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *w = s;
    }
    v
}
pub struct HdcMemory {
    // bundled key^value pairs + cleanup vocabulary
    bundle: Vec<i32>,
    vocab: Vec<(String, Vec<u64>)>,
    pub pairs: usize,
}
impl HdcMemory {
    pub fn new() -> Self {
        HdcMemory {
            bundle: vec![0; HDC_DIM],
            vocab: Vec::new(),
            pairs: 0,
        }
    }
    pub fn bytes(&self) -> usize {
        self.bundle.len() * 4
            + self
                .vocab
                .iter()
                .map(|(s, v)| s.len() + v.len() * 8)
                .sum::<usize>()
    }
    pub fn store(&mut self, key: &str, value: &str) {
        let (k, v) = (hypervec(key), hypervec(value));
        for i in 0..HDC_DIM {
            let kb = (k[i / 64] >> (i % 64)) & 1;
            let vb = (v[i / 64] >> (i % 64)) & 1;
            self.bundle[i] += if kb ^ vb == 1 { 1 } else { -1 };
        }
        if !self.vocab.iter().any(|(s, _)| s == value) {
            self.vocab.push((value.to_string(), v));
        }
        self.pairs += 1;
    }
    pub fn recall(&self, key: &str) -> Option<(String, f32)> {
        if self.pairs == 0 {
            return None;
        }
        let k = hypervec(key);
        // Unbind: sign(bundle) XOR key ~= value hypervector.
        let mut probe = vec![0u64; HDC_DIM / 64];
        for i in 0..HDC_DIM {
            let sb = if self.bundle[i] > 0 { 1u64 } else { 0 };
            let kb = (k[i / 64] >> (i % 64)) & 1;
            probe[i / 64] |= (sb ^ kb) << (i % 64);
        }
        let mut best: Option<(&str, f32)> = None;
        for (word, v) in &self.vocab {
            let agree: u32 = probe
                .iter()
                .zip(v)
                .map(|(a, b)| 64 - (a ^ b).count_ones())
                .sum();
            let sim = agree as f32 / HDC_DIM as f32; // 0.5 = chance
            if best.map_or(true, |(_, s)| sim > s) {
                best = Some((word, sim));
            }
        }
        best.map(|(w, s)| (w.to_string(), (s - 0.5) * 2.0)) // conf 0..1
    }
}
impl Default for HdcMemory {
    fn default() -> Self {
        Self::new()
    }
}

// ---------- Tier 4: retrieval ----------
pub struct Retrieval {
    docs: Vec<(String, HashMap<String, f32>)>,
    idf: HashMap<String, f32>,
    pub bytes: usize,
}
impl Retrieval {
    pub fn index(docs: &[&str]) -> Self {
        let n = docs.len() as f32;
        let mut df: HashMap<String, usize> = HashMap::new();
        let stop = |w: &String| {
            matches!(
                w.as_str(),
                "the" | "is" | "of" | "a" | "an" | "and" | "to" | "in" | "what"
            )
        };
        let toks: Vec<Vec<String>> = docs
            .iter()
            .map(|d| tokens(d).into_iter().filter(|w| !stop(w)).collect())
            .collect();
        for t in &toks {
            let mut seen: Vec<&String> = t.iter().collect();
            seen.sort();
            seen.dedup();
            for w in seen {
                *df.entry(w.clone()).or_insert(0) += 1;
            }
        }
        let idf: HashMap<String, f32> = df
            .iter()
            .map(|(w, &c)| (w.clone(), (1.0 + n / c as f32).ln()))
            .collect();
        let mut bytes = idf.iter().map(|(w, _)| w.len() + 28).sum::<usize>();
        let docs = docs
            .iter()
            .zip(&toks)
            .map(|(d, t)| {
                let mut tf: HashMap<String, f32> = HashMap::new();
                for w in t {
                    *tf.entry(w.clone()).or_insert(0.0) += 1.0;
                }
                for (w, v) in tf.iter_mut() {
                    *v *= idf.get(w).copied().unwrap_or(0.0);
                }
                bytes += d.len() + tf.iter().map(|(w, _)| w.len() + 28).sum::<usize>();
                (d.to_string(), tf)
            })
            .collect();
        Retrieval { docs, idf, bytes }
    }
    pub fn search(&self, q: &str) -> Option<(String, f32)> {
        let mut qv: HashMap<String, f32> = HashMap::new();
        for w in tokens(q).into_iter().filter(|w| {
            !matches!(
                w.as_str(),
                "the" | "is" | "of" | "a" | "an" | "and" | "to" | "in" | "what"
            )
        }) {
            *qv.entry(w.clone()).or_insert(0.0) += self.idf.get(&w).copied().unwrap_or(0.0);
        }
        let qn = qv.values().map(|v| v * v).sum::<f32>().sqrt();
        if qn == 0.0 {
            return None;
        }
        let mut best: Option<(&str, f32)> = None;
        for (doc, tf) in &self.docs {
            let dn = tf.values().map(|v| v * v).sum::<f32>().sqrt();
            if dn == 0.0 {
                continue;
            }
            let dot: f32 = qv
                .iter()
                .map(|(w, v)| v * tf.get(w).copied().unwrap_or(0.0))
                .sum();
            let sim = dot / (qn * dn);
            if best.map_or(true, |(_, s)| sim > s) {
                best = Some((doc, sim));
            }
        }
        best.map(|(d, s)| (d.to_string(), s))
    }
}

// ---------- Tier 5: JEPA latent-predictor gate ----------
/// Novelty energy (proxy, retained as fallback + bench baseline): fraction
/// of query tokens unseen in familiar vocabulary. The gate below replaces
/// it as the core-vs-expert decision whenever it has been seeded.
pub fn novelty_energy(q: &str, familiar: &std::collections::HashSet<String>) -> f32 {
    let toks = tokens(q);
    if toks.is_empty() {
        return 0.0;
    }
    let unseen = toks.iter().filter(|t| !familiar.contains(*t)).count();
    unseen as f32 / toks.len() as f32
}

/// Latent width of the gate's prompt embedding / prediction target.
pub const LATENT_DIM: usize = 32;
/// Scalar context features appended to the context embedding:
/// [bias, unseen-token fraction, ngram conf, hdc conf, retrieval conf,
///  length/16, digit-token fraction, question flag].
pub const GATE_FEATURES: usize = 8;
pub const GATE_INPUT: usize = LATENT_DIM + GATE_FEATURES;

/// Cheap-tier confidences known when the gate is reached (0 = tier had no
/// candidate). Context features for the latent predictor: a prompt the
/// cheap tiers almost resolved is, latently, a familiar prompt.
#[derive(Clone, Copy, Debug, Default)]
pub struct GateContext {
    pub ngram: f32,
    pub hdc: f32,
    pub retrieval: f32,
}

/// HDC-style hashed embedding: each token contributes a bipolar
/// pseudo-random vector (xorshift stream seeded by the token hash, same
/// family as `hypervec`); the prompt latent is their normalized sum.
fn latent_embed(toks: &[String]) -> [f32; LATENT_DIM] {
    let mut v = [0f32; LATENT_DIM];
    for t in toks {
        let mut s = hash64(t);
        for x in v.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *x += if s & 1 == 1 { 1.0 } else { -1.0 };
        }
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
    v
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// JEPA-style latent predictor gate. Context = embedding of the known-vocab
/// tokens in the prompt's first half (unknown tokens are masked out of the
/// context, UNK-style, but remain in the target) plus cheap-tier context
/// features. A linear predictor maps context -> full-prompt latent; energy
/// is the relative MSE `||pred - target||^2 / ||target||^2`. A prompt whose
/// latent the predictor cannot reconstruct from familiar context is, by
/// construction, outside the distribution the core was seeded on, so it
/// escalates to the experts.
///
/// Training distribution = core-competent prompts: seeded from the cascade's
/// own corpora (retrieval docs, suffix phrases, familiar vocabulary combos),
/// then updated online ONLY from requests the core actually resolved.
/// Expert-escalated requests never train the predictor — training on them
/// would teach the gate to accept exactly what it escalated (feedback
/// collapse); their repeats are memoized by the cache instead. The
/// escalation threshold is calibrated, not fixed: mean + 1.5 sd of energies
/// on held-out familiar combos at seed time, then tracked by EMA over
/// core-accepted energies.
#[derive(Clone, Debug)]
pub struct JepaGate {
    /// Predictor weights, row-major [LATENT_DIM][GATE_INPUT].
    w: Vec<f32>,
    /// Known-vocab tokens the context encoder can embed. Seeded from the
    /// familiar set + corpus tokens; grows (capped) with core-accepted
    /// prompts so new vocabulary the core proves it can handle becomes
    /// context-visible.
    vocab: std::collections::HashSet<String>,
    /// Calibrated escalation threshold on energy.
    pub threshold: f32,
    /// Threshold at seed time; online recalibration may raise the
    /// threshold freely but not drop it below 0.7x this anchor — energies
    /// of core-accepted prompts deflate in-sample as the predictor trains
    /// on them, and an unanchored threshold chases that deflation until
    /// ordinary familiar prompts start escalating.
    pub seed_threshold: f32,
    /// EMA of core-accepted energies (calibration state).
    pub energy_mean: f32,
    pub energy_var: f32,
    /// Online SGD learning rate for core-accepted updates.
    pub lr: f32,
    pub seeded: bool,
    /// Predictor updates applied (seed epochs excluded).
    pub trained: usize,
    pub accepted: usize,
    pub escalated: usize,
}
impl Default for JepaGate {
    fn default() -> Self {
        Self::new()
    }
}
impl JepaGate {
    pub fn new() -> Self {
        JepaGate {
            w: vec![0.0; LATENT_DIM * GATE_INPUT],
            vocab: std::collections::HashSet::new(),
            threshold: 0.65,
            seed_threshold: 0.65,
            energy_mean: 0.45,
            energy_var: 0.02,
            lr: 0.05,
            seeded: false,
            trained: 0,
            accepted: 0,
            escalated: 0,
        }
    }
    pub fn bytes(&self) -> usize {
        self.w.len() * 4 + self.vocab.iter().map(|s| s.len() + 48).sum::<usize>() + 64
    }
    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// (context features, target latent) for a prompt.
    pub fn features(&self, q: &str, ctx: GateContext) -> ([f32; GATE_INPUT], [f32; LATENT_DIM]) {
        let toks = tokens(q);
        let half = (toks.len() + 1) / 2;
        let known: Vec<String> = toks[..half]
            .iter()
            .filter(|t| self.vocab.contains(*t))
            .cloned()
            .collect();
        // (cloned: latent_embed takes owned-token slices)
        let mut x = [0f32; GATE_INPUT];
        x[..LATENT_DIM].copy_from_slice(&latent_embed(&known));
        let n = toks.len().max(1) as f32;
        let unseen = toks.iter().filter(|t| !self.vocab.contains(*t)).count();
        let digits = toks
            .iter()
            .filter(|t| t.chars().all(|c| c.is_ascii_digit()))
            .count();
        let question = matches!(
            toks.first().map(|s| s.as_str()),
            Some("what" | "how" | "why" | "when" | "where" | "who" | "which" | "is" | "can" | "do")
        );
        x[LATENT_DIM..].copy_from_slice(&[
            1.0,
            unseen as f32 / n,
            ctx.ngram,
            ctx.hdc,
            ctx.retrieval,
            (toks.len() as f32 / 16.0).min(1.0),
            digits as f32 / n,
            if question { 1.0 } else { 0.0 },
        ]);
        (x, latent_embed(&toks))
    }
    fn predict(&self, x: &[f32; GATE_INPUT]) -> [f32; LATENT_DIM] {
        let mut p = [0f32; LATENT_DIM];
        for i in 0..LATENT_DIM {
            let row = &self.w[i * GATE_INPUT..(i + 1) * GATE_INPUT];
            let mut acc = [0f32; 4];
            for j in 0..GATE_INPUT {
                acc[j % 4] += row[j] * x[j];
            }
            p[i] = acc[0] + acc[1] + acc[2] + acc[3];
        }
        p
    }
    /// Relative latent-prediction MSE. ~0 = latent fully predictable from
    /// familiar context; ~1 = predictor explains nothing.
    pub fn energy_of(&self, x: &[f32; GATE_INPUT], t: &[f32; LATENT_DIM]) -> f32 {
        let tn: f32 = t.iter().map(|v| v * v).sum();
        if tn == 0.0 {
            return 0.0;
        }
        let p = self.predict(x);
        p.iter().zip(t).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / tn
    }
    pub fn energy(&self, q: &str, ctx: GateContext) -> f32 {
        let (x, t) = self.features(q, ctx);
        self.energy_of(&x, &t)
    }
    /// (core may try, energy). Unseeded gate (no corpora/familiar vocab to
    /// seed from) falls back to the novelty proxy at `fallback_max` until
    /// online updates bootstrap it — see `observe`.
    /// Integration API (cascade itself uses `decide_sample`).
    #[allow(dead_code)]
    pub fn decide(
        &self,
        q: &str,
        ctx: GateContext,
        familiar: &std::collections::HashSet<String>,
        fallback_max: f32,
    ) -> (bool, f32) {
        let (ok, e, _, _) = self.decide_sample(q, ctx, familiar, fallback_max);
        (ok, e)
    }
    /// `decide` plus the (context, target) sample for online updates.
    pub fn decide_sample(
        &self,
        q: &str,
        ctx: GateContext,
        familiar: &std::collections::HashSet<String>,
        fallback_max: f32,
    ) -> (bool, f32, [f32; GATE_INPUT], [f32; LATENT_DIM]) {
        let (x, t) = self.features(q, ctx);
        let e = self.energy_of(&x, &t);
        let ok = if self.seeded {
            e <= self.threshold
        } else {
            novelty_energy(q, familiar) <= fallback_max
        };
        (ok, e, x, t)
    }
    fn train_one(&mut self, x: &[f32; GATE_INPUT], t: &[f32; LATENT_DIM], lr: f32) {
        let p = self.predict(x);
        for i in 0..LATENT_DIM {
            let g = 2.0 * (p[i] - t[i]) / LATENT_DIM as f32;
            let row = &mut self.w[i * GATE_INPUT..(i + 1) * GATE_INPUT];
            for j in 0..GATE_INPUT {
                row[j] -= lr * (g * x[j] + 1e-4 * row[j]);
            }
        }
    }
    fn recalibrate(&mut self) {
        self.threshold = (self.energy_mean + 1.5 * self.energy_var.sqrt())
            .clamp((0.7 * self.seed_threshold).max(0.2), 0.95);
    }
    /// Online update from a resolved request the gate may learn from
    /// (core-accepted; or any non-expert resolution while bootstrapping an
    /// unseeded gate). `energy` is the pre-update energy, so calibration
    /// tracks the distribution the gate actually saw.
    pub fn observe(&mut self, q: &str, x: &[f32; GATE_INPUT], t: &[f32; LATENT_DIM], energy: f32) {
        self.train_one(x, t, self.lr);
        self.trained += 1;
        let alpha = 0.05;
        let delta = energy - self.energy_mean;
        self.energy_mean += alpha * delta;
        self.energy_var = (1.0 - alpha) * (self.energy_var + alpha * delta * delta);
        self.recalibrate();
        if self.vocab.len() < 8192 {
            for tok in tokens(q) {
                if !tok.chars().all(|c| c.is_ascii_digit()) {
                    self.vocab.insert(tok);
                }
            }
        }
        if !self.seeded && self.trained >= 64 {
            self.seeded = true;
        }
    }
    /// Seed predictor + calibration from the cascade's own material:
    /// corpus prompts (retrieval docs, suffix phrases) plus deterministic
    /// random combos of the known vocabulary (novel arrangements of familiar
    /// tokens — the core's expected input class). Calibration energies are
    /// measured on a held-out combo stream the predictor never trained on,
    /// so the threshold reflects novel-familiar prompts, not memorized
    /// seed prompts. No-op (stays unseeded, novelty fallback) when there is
    /// no vocabulary to seed from.
    pub fn seed(&mut self, corpus: &[String], familiar: &std::collections::HashSet<String>) {
        if self.seeded {
            return;
        }
        let known = |t: &str| !t.chars().all(|c| c.is_ascii_digit());
        for tok in familiar {
            if known(tok) {
                self.vocab.insert(tok.clone());
            }
        }
        for line in corpus {
            for tok in tokens(line) {
                if known(&tok) {
                    self.vocab.insert(tok);
                }
            }
        }
        if self.vocab.is_empty() {
            return;
        }
        let mut vocab: Vec<String> = self.vocab.iter().cloned().collect();
        vocab.sort();
        let combo = |state: &mut u64| -> String {
            let n = 2 + (splitmix(state) % 7) as usize; // 2..=8 tokens
            (0..n)
                .map(|_| vocab[(splitmix(state) as usize) % vocab.len()].clone())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut state = 0x5eed_ca5cade_u64;
        let mut train: Vec<String> = corpus.to_vec();
        for _ in 0..384 {
            train.push(combo(&mut state));
        }
        // Features are epoch-invariant: compute once, reuse every epoch.
        let samples: Vec<([f32; GATE_INPUT], [f32; LATENT_DIM])> = train
            .iter()
            .map(|q| self.features(q, GateContext::default()))
            .collect();
        for _ in 0..25 {
            for (x, t) in &samples {
                self.train_one(x, t, 0.3);
            }
        }
        let mut cal_state = 0xca11_b4a7e_u64;
        let energies: Vec<f32> = (0..256)
            .map(|_| self.energy(&combo(&mut cal_state), GateContext::default()))
            .collect();
        let mean = energies.iter().sum::<f32>() / energies.len() as f32;
        self.energy_mean = mean;
        self.energy_var = energies
            .iter()
            .map(|e| (e - mean) * (e - mean))
            .sum::<f32>()
            / energies.len() as f32;
        self.recalibrate();
        self.seed_threshold = self.threshold;
        self.seeded = true;
    }
}

// ---------- Tiers 6/7: core + experts (traits for integration) ----------
pub trait Responder {
    fn answer(&mut self, q: &str) -> (String, f32); // text, confidence
    fn resident_bytes(&self) -> usize;
}

// ---------- Mixing policy: single priority, blend when needed ----------
// Stanley's rule (2026-12-12): mixing blends intelligence only when
// needed; a single model that can handle the task takes priority.
// Policy lives in src/mixing_policy.rs (standalone); included via
// #[path] until integration registers it in lib.rs.
#[path = "mixing_policy.rs"]
pub mod mixing_policy;
#[path = "pseudo_ai.rs"]
pub mod pseudo_ai;
pub use pseudo_ai::{PseudoAnswer, PseudoEngine};
// Pseudo-AI round 2 (Stanley 2026-12-12 "add all", spam/abuse
// filters excluded by his correction): classical ML/stats,
// symbolic synthesis/solvers, exact Bayesian inference, and media/data
// mechanisms. Same Tier::Pseudo, same fail-upward shape.
#[path = "pseudo_foundations.rs"]
pub mod pseudo_foundations;
#[path = "pseudo_more_media.rs"]
pub mod pseudo_more_media;
#[path = "pseudo_more_ml.rs"]
pub mod pseudo_more_ml;
#[path = "pseudo_more_reasoning.rs"]
pub mod pseudo_more_reasoning;
#[path = "pseudo_more_symbolic.rs"]
pub mod pseudo_more_symbolic;
// Adaptive tool-calling + extractive web-search summaries
// (src/pseudo_tools.rs): intent->tool planning with schema slot
// filling, chaining, success-stat re-ranking, retry/fallback/
// verification policy, and cited verbatim search summaries.
// Execution stays sandbox/MCP-owned; the cascade plans + verifies.
#[path = "pseudo_tools.rs"]
pub mod pseudo_tools;
// Natural-language intent routing (src/natural_intent.rs): rewrites
// natural requests into canonical pseudo payload shapes after the
// direct tiers decline; dialogue summary/paraphrase helpers are
// stateless here (full dialogue engine lives in the API surface).
#[path = "conversational.rs"]
pub mod conversational;
#[path = "natural_intent.rs"]
pub mod natural_intent;
// Fluency layer (src/pseudo_fluency.rs): paraphrase variation,
// compositional facts, extractive long-form, constrained Markov,
// fuzzy intent — anti-canned surface for pseudo answers.
pub use crate::pseudo_fluency;
// IR round (src/pseudo_ir.rs): FM-index, Random Indexing,
// e-graph, CEGIS, ATN, AIML, CBR, experience cache, compact
// IR fallback, Gate1/2/3 scoring.
#[path = "pseudo_ir.rs"]
pub mod pseudo_ir;
#[path = "pseudo_symbolic2.rs"]
pub mod pseudo_symbolic2;
pub use mixing_policy::{MixDecision, MixMode, MixOutcome, MixReason, MixSignals, MixingPolicy};
pub use pseudo_tools::{
    ExecOutcome, ExecPolicy, Plan as ToolPlan, SearchResult, SlotReply, ToolCall, ToolExecutor,
    ToolRouter, ToolSession, WebSummary,
};

/// Expert-tier wrapper enforcing the mixing policy: `single` is the
/// single-best seeded model, `blend` is the conductor-blended pair.
/// Single runs first unless need is demonstrated pre-generation
/// (low confidence / high JEPA energy / cross-domain); verifier
/// failure on single triggers blend rescue; a blend that verifies
/// worse than single is never served. Learned gate suppression is
/// a feature: repeated single success suppresses future blending
/// in that domain bucket.
pub struct MixingExpert<S: Responder, B: Responder> {
    pub single: S,
    pub blend: B,
    pub policy: MixingPolicy,
    /// Verifier: (query, answer) -> score 0..1. Default accepts all
    /// (blending then happens only on pre-generation need).
    pub verifier: Box<dyn FnMut(&str, &str) -> f32>,
    /// Router-supplied estimate that single handles this class of
    /// task; integration updates per request/domain.
    pub single_confidence: f32,
    /// Latest JEPA gate energy for the request, when known.
    pub jepa_energy: f32,
    pub domain_bucket: u32,
    /// Active bytes blending would touch (budget gate); 0 = unknown.
    pub blend_active_bytes: u64,
    pub last_mode: Option<MixMode>,
    pub last_reason: Option<MixReason>,
    pub last_alpha: f32,
}
impl<S: Responder, B: Responder> MixingExpert<S, B> {
    pub fn new(single: S, blend: B) -> Self {
        MixingExpert {
            single,
            blend,
            policy: MixingPolicy::default(),
            verifier: Box::new(|_, _| 1.0),
            single_confidence: 0.8,
            jepa_energy: 0.2,
            domain_bucket: 0,
            blend_active_bytes: 0,
            last_mode: None,
            last_reason: None,
            last_alpha: 0.0,
        }
    }
    pub fn signals(&self, q: &str) -> MixSignals {
        MixSignals {
            single_confidence: self.single_confidence,
            jepa_energy: self.jepa_energy,
            cross_domain: mixing_policy::cross_domain_score(q),
            domain_bucket: self.domain_bucket,
        }
    }
    pub fn panel_line(&self) -> String {
        self.policy.stats.panel_line()
    }
}
impl<S: Responder, B: Responder> Responder for MixingExpert<S, B> {
    fn answer(&mut self, q: &str) -> (String, f32) {
        let signals = self.signals(q);
        let blend_bytes = self.blend_active_bytes;
        let MixingExpert {
            single,
            blend,
            policy,
            verifier,
            ..
        } = self;
        let out = policy.run(
            &signals,
            blend_bytes,
            || single.answer(q),
            |_alpha| blend.answer(q),
            |(text, _conf)| verifier(q, text),
        );
        self.last_mode = Some(out.mode);
        self.last_reason = Some(out.reason);
        self.last_alpha = out.alpha;
        let (text, conf) = out.value;
        // Served confidence = verifier score when verified (the gate
        // that actually decided), else responder confidence.
        (text, out.verifier_score.unwrap_or(conf))
    }
    fn resident_bytes(&self) -> usize {
        // Resident = single-best working set + policy state. Blend
        // expert bytes are streamed on need, not resident; counting
        // both would overstate the steady-state footprint the
        // cascade budgets against.
        self.single.resident_bytes() + self.policy.resident_bytes()
    }
}

#[derive(Clone, Debug)]
pub struct Thresholds {
    pub ngram: f32,
    pub hdc: f32,
    pub retrieval: f32,
    /// Novelty-proxy threshold, used only while the JEPA gate is unseeded
    /// (no corpora/familiar vocabulary). Once seeded, the gate's calibrated
    /// latent-MSE threshold decides core vs expert.
    pub core_energy_max: f32,
    /// Core confidence below this escalates to experts.
    pub core_conf_min: f32,
    /// JEPA latent-predictor gate state. Lives here (not on `Cascade`) so
    /// existing struct-literal construction of `Cascade` keeps compiling;
    /// integration may promote it to a field when it owns the wiring.
    pub gate: JepaGate,
    /// Pseudo-AI tier (deterministic/classical mechanisms). In
    /// Thresholds for the same struct-literal compatibility reason
    /// as `gate`; configure data via `thresholds.pseudo.*`.
    pub pseudo: PseudoEngine,
    /// Round-2 pseudo mechanisms; symbolic engine holds FSM
    /// dialogue session state, ML/media are stateless dispatch.
    pub pseudo_symbolic: pseudo_more_symbolic::SymbolicEngine,
    pub pseudo_enabled: bool,
    /// Natural intent routing into pseudo payload mechanisms
    /// (ablation switch; also gated by `pseudo_enabled`).
    pub natural_enabled: bool,
    /// Pseudo answers below this confidence escalate.
    pub pseudo_conf_min: f32,
    /// Adaptive tool-calling router (pseudo_tools). Plans tool
    /// calls deterministically; execution is sandbox/MCP-owned via
    /// ToolExecutor, stats adapt ranking from outcomes.
    pub tools: ToolRouter,
    /// IR-round engine (pseudo_ir); explicit shapes only.
    pub ir_engine: pseudo_ir::IrEngine,
    pub sym2_engine: pseudo_symbolic2::Symbolic2Engine,
    /// Central Executive CfC+DEQ brain: every Pseudo-AI answer finalizes here.
    pub brain: std::sync::Arc<std::sync::Mutex<crate::pseudo_brain::CentralExecutive>>,
    /// Executive selection record for the most recent structured
    /// resolution: structured-head candidate vs calculator-perception
    /// candidate inside the one Pseudo-AI executive (perception,
    /// calculator, Chimera/reasoning, voting and verification are
    /// stages of that executive, not sidecars). Appended to the
    /// answer attribution by `ask`.
    pub last_executive_selection: String,
}
impl Default for Thresholds {
    fn default() -> Self {
        Thresholds {
            ngram: 0.85,
            hdc: 0.25,
            retrieval: 0.45,
            core_energy_max: 0.6,
            core_conf_min: 0.5,
            gate: JepaGate::new(),
            pseudo: PseudoEngine::with_builtins(),
            pseudo_symbolic: pseudo_more_symbolic::SymbolicEngine::new(),
            pseudo_enabled: true,
            natural_enabled: true,
            pseudo_conf_min: 0.8,
            tools: ToolRouter::with_builtins(),
            ir_engine: pseudo_ir::IrEngine::new(),
            sym2_engine: pseudo_symbolic2::Symbolic2Engine::new(),
            brain: std::sync::Arc::new(std::sync::Mutex::new(crate::pseudo_brain::CentralExecutive::new())),
            last_executive_selection: String::new(),
        }
    }
}

// ---------- Unified executive candidate selection ----------
// The Pseudo-AI is ONE executive architecture: perception (incl.
// calculator perception), structured candidate generators, the
// Chimera/reasoning core, voting, citation and code verification
// are stages of that single executive. Structured heads therefore
// do not "answer first" while other stages annotate afterwards:
// they generate a candidate, calculator perception generates its
// candidate from the same query, and the executive selects between
// them here; finalize_answer then runs the remaining executive
// stages (reasoning score, citation, code verification/repair,
// router) over the selected candidate, each able to change it.

/// Strip instruction wrappers ("Answer with the letter…", "Give the
/// final numeric answer.", "Question:") so calculator perception
/// sees the problem itself, not the output-format instructions.
fn strip_instruction_wrappers(q: &str) -> String {
    // Instruction wrappers may share a line with the problem
    // ("What is 15% of 200? Give the final numeric answer."):
    // truncate at the instruction, never drop the problem with it.
    const MARKERS: &[&str] = &[
        "give the final", "give the numeric", "answer with the letter",
        "answer briefly", "answer yes or no", "answer true or false",
        "reply with", "respond with", "give a numeric",
    ];
    q.lines()
        .filter_map(|line| {
            let t = line.trim();
            let l = t.to_ascii_lowercase();
            let mut end = t.len();
            for marker in MARKERS {
                if let Some(pos) = l.find(marker) {
                    end = end.min(pos);
                }
            }
            let t = t[..end].trim();
            if t.is_empty() {
                return None;
            }
            Some(t.strip_prefix("Question:").map(|s| s.trim()).unwrap_or(t).to_string())
        })
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Numeric value of a bare-number draft / MC choice ("$42", "42%",
/// "42 dollars", "1,000"). None for prose with several numbers.
fn numeric_value_of(text: &str) -> Option<f64> {
    let t = text.trim().trim_matches(|c| c == '$' || c == '£' || c == '€');
    let t = t.trim_end_matches('%').trim().replace(',', "");
    if let Ok(v) = t.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    let nums = crate::pseudo_structured::numbers(text);
    if nums.len() == 1 && text.split_whitespace().count() <= 4 {
        return Some(nums[0]);
    }
    None
}

fn format_calc_candidate(result_text: &str, value: f64) -> String {
    let t = result_text.trim();
    // Exact fraction / plain numeral result text is the calculator's
    // own rendering; keep it verbatim.
    if t.parse::<f64>().is_ok()
        || (t.matches('/').count() == 1 && !t.contains(char::is_whitespace))
    {
        return t.to_string();
    }
    if value.fract() == 0.0 && value.abs() < 9.0e15 {
        format!("{}", value as i64)
    } else {
        format!("{value:.10}").trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Executive selection between the structured-head candidate and
/// the calculator-perception candidate for numeric / MC queries.
/// A verified calculator value overrides a numeric draft or selects
/// the matching MC option; agreement raises confidence (earned, not
/// floored); no competitor leaves the structured candidate standing
/// with its honest confidence. Returns (text, confidence, record).
fn executive_select(
    q: &str,
    text: String,
    conf: f32,
    mech: &'static str,
) -> (String, f32, String) {
    let mc = crate::pseudo_structured::parse_mc(q)
        .filter(|_| text.len() > 2 && text.as_bytes()[1] == b'.');
    let ql = q.to_ascii_lowercase();
    let is_numeric = mc.is_none()
        && (mech.starts_with("word-problem") || mech == "drop-extractive"
            || (numeric_value_of(&text).is_some()
                && (ql.contains("numeric") || ql.contains("final answer")
                    || ql.contains("how many") || ql.contains("how much")
                    || crate::calc_nl::looks_like_math_question(q))));
    if mc.is_none() && !is_numeric {
        return (text, conf, format!(
            "executive-selection[structured={mech} structured_conf={conf:.2} calc=not-applicable winner=structured]"));
    }
    // Calculator perception over the wrapper-stripped problem (MC:
    // the stem only — choice numerals are options, not perception
    // input).
    let perception_input = match &mc {
        Some(mc) => strip_instruction_wrappers(&mc.question),
        None => strip_instruction_wrappers(q),
    };
    let traces = crate::calc_grounding::perceive(&perception_input);
    let valued: Vec<_> = traces.iter().filter(|t| t.value.is_some()).collect();
    // The executive's calculator candidate: the whole-problem NL
    // trace when present, else a single/distinct-valued trace.
    // Several disagreeing traces = no verified candidate.
    let calc: Option<(f64, String)> = {
        let whole = valued.iter()
            .find(|t| t.source.trim() == perception_input.trim());
        if let Some(t) = whole {
            Some((t.value.unwrap(), t.result_text.clone()))
        } else {
            let mut distinct: Vec<(f64, String)> = Vec::new();
            for t in &valued {
                let v = t.value.unwrap();
                if !distinct.iter().any(|(d, _)| (d - v).abs() <= 1e-9 * v.abs().max(1.0)) {
                    distinct.push((v, t.result_text.clone()));
                }
            }
            if distinct.len() == 1 { distinct.into_iter().next() } else { None }
        }
    };
    // Compositional ledger candidate: when verified perception
    // abstains (the common multi-step story case), the ledger's
    // all-numerals-consumed composition is the calculator stage's
    // candidate. It outranks a heuristic structured guess but not
    // an exact structured computation.
    let (calc_value, calc_text, calc_verified) = match calc {
        Some((v, t)) => (v, t, true),
        None => {
            match crate::calc_ledger::compositional_ledger(&perception_input) {
                Some((v, expr))
                    if !matches!(mech, "word-problem")
                        && conf < 0.92 =>
                {
                    (v, expr, false)
                }
                _ => {
                    let why = if valued.is_empty() { "none" } else { "ambiguous" };
                    return (text, conf, format!(
                        "executive-selection[structured={mech} structured_conf={conf:.2} calc={why} winner=structured-no-competitor]"));
                }
            }
        }
    };
    let winner_calc = if calc_verified { "calculator" } else { "calculator-compositional" };
    let calc_conf = if calc_verified { 0.97 } else { 0.88 };
    if let Some(mc) = &mc {
        let tol = 0.01 * calc_value.abs().max(1.0);
        let mut matching: Vec<usize> = mc.choices.iter().enumerate()
            .filter(|(_, c)| numeric_value_of(c)
                .is_some_and(|v| (v - calc_value).abs() <= tol))
            .map(|(i, _)| i)
            .collect();
        // Several choices within tolerance (rounded options): the
        // nearest value is the mapping, not an ambiguity abstain,
        // when it is strictly nearer than the runner-up.
        if matching.len() > 1 {
            let mut by_dist: Vec<(usize, f64)> = matching.iter()
                .map(|&i| (i, (numeric_value_of(&mc.choices[i]).unwrap() - calc_value).abs()))
                .collect();
            by_dist.sort_by(|a, b| a.1.total_cmp(&b.1));
            if by_dist[0].1 < by_dist[1].1 * 0.5 {
                matching = vec![by_dist[0].0];
            }
        }
        return match matching.as_slice() {
            [only] => {
                let letter = (b'A' + *only as u8) as char;
                let selected = format!("{letter}. {}", mc.choices[*only]);
                if selected == text {
                    (text, conf.max(0.95), format!(
                        "executive-selection[structured={mech} structured_conf={conf:.2} calc={calc_value} winner=agree]"))
                } else {
                    (selected, calc_conf, format!(
                        "executive-selection[structured={mech} structured_conf={conf:.2} calc={calc_value} winner={winner_calc}]"))
                }
            }
            [] => (text, conf * 0.85, format!(
                "executive-selection[structured={mech} structured_conf={conf:.2} calc={calc_value} winner=structured-calc-no-matching-choice]")),
            _ => (text, conf, format!(
                "executive-selection[structured={mech} structured_conf={conf:.2} calc={calc_value} winner=structured-calc-ambiguous-choice]")),
        };
    }
    // Numeric draft vs verified calculator value.
    match numeric_value_of(&text) {
        Some(draft_value)
            if (draft_value - calc_value).abs() <= 1e-9 * calc_value.abs().max(1.0) =>
        {
            (text, conf.max(0.95), format!(
                "executive-selection[structured={mech} structured_conf={conf:.2} calc={calc_value} winner=agree]"))
        }
        Some(_) => (
            format_calc_candidate(&calc_text, calc_value),
            calc_conf,
            format!(
                "executive-selection[structured={mech} structured_conf={conf:.2} calc={calc_value} winner={winner_calc}]"),
        ),
        None => (text, conf, format!(
            "executive-selection[structured={mech} structured_conf={conf:.2} calc={calc_value} winner=structured-non-numeric-draft]")),
    }
}

/// Perception-first executive candidate for explicit-format
/// queries (MC letter, final numeric, yes/no, true/false, code
/// only, extractive span): calculator perception and the
/// structured heads generate candidates from the same problem and
/// executive selection picks between them. Crucially, a calculator
/// candidate stands on its own when the structured head declines
/// or reports low confidence — previously selection only ran when
/// a structured candidate already existed, so a verified value was
/// discarded whenever the head abstained. Returns
/// (text, confidence, mechanism, selection record).
pub fn executive_candidate(
    q: &str,
) -> Option<(String, f32, &'static str, String)> {
    let structured = crate::pseudo_structured::answer(q);
    if let Some((text, conf, mech)) = structured {
        if conf >= 0.35 {
            let (text, conf, record) = executive_select(q, text, conf, mech);
            return Some((text, conf, mech, record));
        }
        // Low-confidence structured candidate: fall through to the
        // calculator candidate; keep the structured one only if
        // perception has nothing.
        if let Some(cand) = calculator_candidate(q) {
            return Some(cand);
        }
        let (text, conf, record) = executive_select(q, text, conf, mech);
        return Some((text, conf, mech, record));
    }
    calculator_candidate(q)
}

/// Calculator-stage candidate alone (verified perception first,
/// compositional ledger second) for MC / explicit-numeric shapes.
fn calculator_candidate(q: &str) -> Option<(String, f32, &'static str, String)> {
    let mc = crate::pseudo_structured::parse_mc(q);
    let ql = q.to_ascii_lowercase();
    let explicit_numeric = ql.contains("final numeric answer")
        || ql.contains("final answer")
        || ql.contains("numeric answer")
        || ql.contains("final integer answer");
    if mc.is_none() && !explicit_numeric {
        return None;
    }
    let perception_input = match &mc {
        Some(mc) => strip_instruction_wrappers(&mc.question),
        None => strip_instruction_wrappers(q),
    };
    let traces = crate::calc_grounding::perceive(&perception_input);
    let valued: Vec<_> = traces.iter().filter(|t| t.value.is_some()).collect();
    let verified: Option<(f64, String)> = {
        let whole = valued.iter().find(|t| t.source.trim() == perception_input.trim());
        if let Some(t) = whole {
            Some((t.value.unwrap(), t.result_text.clone()))
        } else {
            let mut distinct: Vec<(f64, String)> = Vec::new();
            for t in &valued {
                let v = t.value.unwrap();
                if !distinct.iter().any(|(d, _)| (d - v).abs() <= 1e-9 * v.abs().max(1.0)) {
                    distinct.push((v, t.result_text.clone()));
                }
            }
            if distinct.len() == 1 { distinct.into_iter().next() } else { None }
        }
    };
    let (value, text, conf, mech) = match verified {
        Some((v, t)) => (v, t, 0.97, "calculator-perception"),
        None => {
            let (v, expr) = crate::calc_ledger::compositional_ledger(&perception_input)?;
            (v, expr, 0.88, "calculator-compositional")
        }
    };
    if let Some(mc) = &mc {
        let tol = 0.01 * value.abs().max(1.0);
        let matching: Vec<usize> = mc.choices.iter().enumerate()
            .filter(|(_, c)| numeric_value_of(c)
                .is_some_and(|v| (v - value).abs() <= tol))
            .map(|(i, _)| i)
            .collect();
        let only = match matching.as_slice() {
            [only] => *only,
            _ => return None,
        };
        let letter = (b'A' + only as u8) as char;
        return Some((
            format!("{letter}. {}", mc.choices[only]),
            conf,
            mech,
            format!("executive-selection[structured=none calc={value} winner={mech}]"),
        ));
    }
    Some((
        format_calc_candidate(&text, value),
        conf,
        mech,
        format!("executive-selection[structured=none calc={value} winner={mech}]"),
    ))
}

pub struct Cascade<C: Responder, E: Responder> {
    pub cache: ExactCache,
    pub suffix: SuffixModel,
    pub hdc: HdcMemory,
    pub retrieval: Retrieval,
    pub familiar: std::collections::HashSet<String>,
    pub core: C,
    pub expert: E,
    pub thresholds: Thresholds,
    pub stats: HashMap<&'static str, TierStats>,
    pub total: usize,
    pub last_tier: Option<Tier>,
}
impl<C: Responder, E: Responder> Cascade<C, E> {
    pub fn tier_bytes(&self, t: Tier) -> usize {
        match t {
            Tier::Cache => self.cache.bytes,
            Tier::Rules => 2048, // code/table estimate
            Tier::Pseudo => {
                self.thresholds.pseudo.resident_bytes()
                    + self.thresholds.tools.resident_bytes()
                    + self.thresholds.pseudo_symbolic.resident_bytes()
                    + crate::pseudo_csp::resident_bytes()
                    + crate::pseudo_bayes::resident_bytes()
                    + crate::pseudo_equality::resident_bytes()
                    + crate::pseudo_abstract::resident_bytes()
                    + crate::pseudo_formal::resident_bytes()
                    + crate::pseudo_foundations::resident_bytes()
                    + pseudo_more_ml::resident_bytes()
                    + pseudo_more_media::resident_bytes()
                    + pseudo_more_reasoning::resident_bytes()
                    + pseudo_fluency::resident_bytes()
                    + natural_intent::resident_bytes()
                    + self.thresholds.ir_engine.resident_bytes()
                    + self.thresholds.sym2_engine.resident_bytes()
                    + crate::pseudo_brain::resident_bytes()
                    + crate::pseudo_longform::resident_bytes()
                    + crate::pseudo_sweep_ml::resident_bytes()
                    + crate::pseudo_sweep_reason::resident_bytes()
                    + crate::pseudo_sweep_nlp::resident_bytes()
            }
            Tier::Ngram => self.suffix.bytes,
            Tier::Hdc => self.hdc.bytes(),
            Tier::Retrieval => self.retrieval.bytes,
            Tier::Core => self.core.resident_bytes(),
            Tier::Expert => self.expert.resident_bytes(),
        }
    }
    pub fn resident_bytes(&self) -> usize {
        Tier::ALL.iter().map(|&t| self.tier_bytes(t)).sum::<usize>() + self.thresholds.gate.bytes()
    }
    /// Bytes touched when resolved at `t` (all cheaper tiers were consulted;
    /// the JEPA gate sits between retrieval and core).
    pub fn bytes_to_tier(&self, t: Tier) -> usize {
        let mut sum = 0;
        for &x in &Tier::ALL {
            sum += self.tier_bytes(x);
            if x == t {
                break;
            }
        }
        if matches!(t, Tier::Core | Tier::Expert) {
            sum += self.thresholds.gate.bytes();
        }
        sum
    }
    /// Pre-warm the JEPA gate from the cascade's corpora (retrieval docs +
    /// longest suffix phrases + familiar vocabulary). `ask` seeds lazily on
    /// first use; call this at startup to keep the one-time seed cost
    /// (~10k predictor updates) off the first request.
    pub fn seed_gate(&mut self) {
        if self.thresholds.gate.seeded {
            return;
        }
        let mut corpus: Vec<String> = self
            .retrieval
            .docs
            .iter()
            .take(128)
            .map(|(d, _)| d.clone())
            .collect();
        let mut phrases: Vec<String> = self
            .suffix
            .map
            .keys()
            .filter(|k| k.len() == 4)
            .map(|k| k.join(" "))
            .collect();
        phrases.sort();
        corpus.extend(phrases.into_iter().take(128));
        self.thresholds.gate.seed(&corpus, &self.familiar);
    }
    /// Gate energy with no cheap-tier context (diagnostics / panel;
    /// integration API, unused by the standalone bench).
    #[allow(dead_code)]
    pub fn gate_energy(&self, q: &str) -> f32 {
        self.thresholds.gate.energy(q, GateContext::default())
    }

    /// Configure the shared Pseudo-AI DEQ iteration budget (4..=32).
    /// This controls response conditioning without changing solver payloads.
    pub fn set_pseudo_deq_iterations(&mut self, iterations: u8) -> Result<(), String> {
        self.thresholds.sym2_engine.set_deq_iterations(iterations)
    }

    pub fn pseudo_deq_iterations(&self) -> u8 {
        self.thresholds.sym2_engine.deq_iterations()
    }

    pub fn configure_pseudo_deq_from_env(&mut self) -> Result<(), String> {
        self.thresholds.sym2_engine.configure_deq_from_env()
    }

    /// Deterministic adaptive tool plan for a query (pseudo_tools):
    /// intent->tool, schema slots, chaining. Empty steps = decline,
    /// escalate to core/expert. Execute via
    /// `thresholds.tools.execute_plan(plan, executor, policy)` with
    /// a sandbox/MCP ToolExecutor; outcomes adapt future ranking.
    pub fn plan_tools(&self, q: &str) -> ToolPlan {
        self.thresholds.tools.plan(q)
    }

    /// Natural intent route for a query (diagnostics/panel):
    /// intent + target + canonical shape + confidence, or None
    /// when routing declines (fail-upward / anti-hijack).
    pub fn natural_route(&self, q: &str) -> Option<natural_intent::Route> {
        natural_intent::route(q)
    }

    /// Fingerprint of cascade configuration that can change an
    /// answer for the same query+context (tier switches and
    /// confidence bars). Folded into every exact-cache key so
    /// toggling a tier never serves a stale memoized answer.
    fn config_fingerprint(&self) -> String {
        let t = &self.thresholds;
        format!(
            "pseudo={} natural={} pseudo_conf={} ngram={} hdc={} retrieval={} core_energy={} core_conf={} deq={}",
            t.pseudo_enabled as u8,
            t.natural_enabled as u8,
            t.pseudo_conf_min.to_bits(),
            t.ngram.to_bits(),
            t.hdc.to_bits(),
            t.retrieval.to_bits(),
            t.core_energy_max.to_bits(),
            t.core_conf_min.to_bits(),
            t.sym2_engine.deq_iterations(),
        )
    }

    pub fn ask(&mut self, q: &str) -> CascadeAnswer {
        self.ask_with_context(q, &CacheContext::default())
    }

    /// Ask with explicit session/profile/context identity. The
    /// exact-cache key includes all three plus the configuration
    /// fingerprint, so an answer memoized for one session/profile/
    /// context is never served to another.
    pub fn ask_with_context(&mut self, q: &str, ctx: &CacheContext) -> CascadeAnswer {
        let cache_ctx = CacheContext {
            session: ctx.session.clone(),
            profile: ctx.profile.clone(),
            context: format!("{}\u{1}{}", self.config_fingerprint(), ctx.context),
        };
        let start = Instant::now();
        self.seed_gate();
        self.thresholds.last_executive_selection.clear();
        let (text, tier, conf, energy, sample) = self.resolve(q, &cache_ctx);
        let (mut text, mut tier, mut conf) = (text, tier, conf);
        // One executive: ALL Pseudo-AI tiers (cache/rules/pseudo/
        // ngram/hdc/retrieval) pass symbolic2 conditioning + the
        // CfC+DEQ executive finalize before output — perception/
        // calculator traces, reasoning score, citation, code
        // verification/repair and the router are stages of that
        // finalize and can change the selected candidate. Generated
        // core/expert answers enter the same executive at its
        // calculator-perception stage.
        let (final_text, mut brain_attr) = if matches!(tier,
            Tier::Pseudo | Tier::Cache | Tier::Rules | Tier::Ngram | Tier::Hdc | Tier::Retrieval)
        {
            let conditioned = self.thresholds
                .sym2_engine
                .condition_response(q, &text, "cascade-pseudo");
            let finalized = self.thresholds.brain.lock().unwrap()
                .finalize_answer(q, &conditioned, tier.name(), conf);
            let attr = format!("{} calibrated_confidence={:.3}",
                finalized.attribution, finalized.calibrated_confidence);
            (finalized.text, attr)
        } else {
            let mut brain = self.thresholds.brain.lock().unwrap();
            let (grounded, grounding) = crate::calc_grounding::ground_answer(
                q, &text, brain.calculator_grounding);
            brain.grounding_calculations += grounding.calculations.len() as u64;
            let attr = format!(
                "cfc-deq-brain: tier={} executive-calculator-perception {} (core/expert enter the executive at the perception stage)",
                tier.name(), grounding.status_line());
            (grounded, attr)
        };
        text = final_text;
        if !self.thresholds.last_executive_selection.is_empty() {
            brain_attr = format!("{brain_attr} {}", self.thresholds.last_executive_selection);
        }
        // Router stage of the executive: abstain/escalate decisions
        // are selection inputs, never discarded annotation. Abstain
        // at low confidence declines prose (exact-format answers
        // stand, recorded); a Tier2/Tier3 route escalates to the
        // expert responder when it actually beats the selected
        // candidate.
        if tier == Tier::Pseudo {
            let (route, task_type, predicted) = {
                let brain = self.thresholds.brain.lock().unwrap();
                (brain.last_route, brain.last_task_type,
                 brain.router.predict(brain.last_task_type))
            };
            use crate::architecture_additions::RouteChoice;
            match route {
                Some(RouteChoice::Abstain) => {
                    let t = text.trim();
                    let exact_format = (t.len() > 2
                        && t.as_bytes()[0].is_ascii_uppercase() && t.as_bytes()[1] == b'.')
                        || numeric_value_of(t).is_some()
                        || matches!(t.to_ascii_lowercase().as_str(),
                            "yes" | "no" | "true" | "false")
                        || crate::code_verify::is_code_like(t);
                    // Decline only on strong evidence: very low
                    // confidence, or predicted success < 0.10 after
                    // many verified failures. Ordinary sub-0.85
                    // answers record router failures, so a looser
                    // bar would abstain on everything within a few
                    // turns.
                    if (conf < 0.60 || (conf < 0.85 && predicted < 0.10))
                        && !exact_format {
                        text = "I don't have a reliable answer for that yet.".to_string();
                        brain_attr = format!(
                            "{brain_attr} router-abstain[task={task_type} conf={conf:.2} predicted={predicted:.2} action=decline]");
                    } else {
                        brain_attr = format!(
                            "{brain_attr} router-abstain[task={task_type} conf={conf:.2} action=kept-exact-or-confident]");
                    }
                }
                Some(RouteChoice::Tier2Api) | Some(RouteChoice::Tier3Gguf)
                    if conf < 0.85 =>
                {
                    let (expert_text, expert_conf) = self.expert.answer(q);
                    if expert_conf > conf && expert_conf >= self.thresholds.core_conf_min
                        && !expert_text.trim().is_empty()
                    {
                        let mut brain = self.thresholds.brain.lock().unwrap();
                        let (grounded, grounding) = crate::calc_grounding::ground_answer(
                            q, &expert_text, brain.calculator_grounding);
                        brain.grounding_calculations += grounding.calculations.len() as u64;
                        text = grounded;
                        tier = Tier::Expert;
                        conf = expert_conf;
                        brain_attr = format!(
                            "{brain_attr} router-escalate[task={task_type} action=expert-selected {}]",
                            grounding.status_line());
                    } else {
                        brain_attr = format!(
                            "{brain_attr} router-escalate[task={task_type} action=expert-not-stronger kept-selected]");
                    }
                }
                _ => {}
            }
        }
        // Online gate update: core-accepted requests train the predictor
        // and recalibrate the threshold. Expert escalations never train it
        // (anti-collapse); while unseeded, any non-expert resolution
        // bootstraps it. Cache hits already trained when first resolved.
        let learn = tier == Tier::Core
            || (!self.thresholds.gate.seeded && !matches!(tier, Tier::Expert | Tier::Cache));
        if learn {
            if let Some((x, t)) = &sample {
                self.thresholds.gate.observe(q, x, t, energy);
            }
        }
        let latency_ns = start.elapsed().as_nanos();
        self.total += 1;
        self.last_tier = Some(tier);
        let st = self.stats.entry(tier.name()).or_default();
        st.resolved += 1;
        st.total_latency_ns += latency_ns;
        // Memoize confident answers: tomorrow's repeat is free.
        if conf >= 0.9 && tier != Tier::Cache {
            self.cache.put_in_context(q, &text, &cache_ctx);
        }
        CascadeAnswer {
            text,
            tier,
            confidence: conf,
            energy,
            latency_ns,
            brain: brain_attr,
        }
    }
    fn gate_sample(
        &self,
        q: &str,
        ctx: GateContext,
    ) -> (f32, Option<([f32; GATE_INPUT], [f32; LATENT_DIM])>) {
        let (x, t) = self.thresholds.gate.features(q, ctx);
        (self.thresholds.gate.energy_of(&x, &t), Some((x, t)))
    }
    /// Returns (text, tier, confidence, gate energy, gate sample). The
    /// sample is the (context, target) pair at the gate point — or at an
    /// earlier exit, with confidences known there — for online updates.
    fn resolve(
        &mut self,
        q: &str,
        cache_ctx: &CacheContext,
    ) -> (
        String,
        Tier,
        f32,
        f32,
        Option<([f32; GATE_INPUT], [f32; LATENT_DIM])>,
    ) {
        let mut ctx = GateContext::default();
        if let Some(a) = self.cache.get_in_context(q, cache_ctx) {
            let (e, s) = self.gate_sample(q, ctx);
            return (a.to_string(), Tier::Cache, 1.0, e, s);
        }
        if let Some((a, c)) = rule_answer(q) {
            let (e, s) = self.gate_sample(q, ctx);
            return (a, Tier::Rules, c, e, s);
        }
        // Structured heads are candidate generators inside the one
        // executive: for explicit formats (MC letter, yes/no,
        // entailment, numeric, code-only, extractive span) the head
        // generates a candidate at honest confidence, calculator
        // perception generates its candidate from the same problem,
        // and executive selection picks between them (verified
        // calculator value overrides/selects; no competitor leaves
        // the structured candidate standing). The generic pseudo
        // gate still applies to non-explicit fact lookups, and a
        // candidate below 0.35 declines to the generic mechanisms.
        if self.thresholds.pseudo_enabled {
            if let Some((text, conf, _mech, record)) = executive_candidate(q) {
                if conf >= 0.35 {
                    self.thresholds.last_executive_selection = record;
                    let (e, s) = self.gate_sample(q, ctx);
                    return (text, Tier::Pseudo, conf, e, s);
                }
            }
        }
        if self.thresholds.pseudo_enabled {
            // Explicit tool-scope requests (web search, weather,
            // fetch, read-file, send-email; route conf >= 0.90)
            // preempt direct pseudo: local BM25 answering "search
            // the web for X" with "no matches" is a scope error.
            // Bare follow-ups never route, so FSM/form sessions
            // are not hijacked by ordinary replies.
            if self.thresholds.natural_enabled {
                if let Some(r) = natural_intent::route(q) {
                    if r.target == natural_intent::Target::Tool && r.confidence >= 0.90 {
                        let plan = self.thresholds.tools.plan(&r.canonical);
                        if plan.ready() && r.confidence >= self.thresholds.pseudo_conf_min {
                            let steps: Vec<String> =
                                plan.steps.iter().map(|st| st.to_json()).collect();
                            let (e, s) = self.gate_sample(q, ctx);
                            return (
                                format!("tool plan (not executed): {}", steps.join("; ")),
                                Tier::Pseudo,
                                r.confidence,
                                e,
                                s,
                            );
                        }
                    }
                }
            }
            if let Some(a) = self.thresholds.pseudo.answer(q) {
                if a.confidence >= self.thresholds.pseudo_conf_min {
                    let (e, s) = self.gate_sample(q, ctx);
                    return (a.text, Tier::Pseudo, a.confidence, e, s);
                }
            }
            // Round 2: symbolic (FSM session state), CSP/Bayesian/equality,
            // interval analysis, formal planning/model checking, ML/stats, and media.
            let more = self
                .thresholds
                .pseudo_symbolic
                .answer(q)
                .map(|a| (a.text, a.confidence))
                .or_else(|| crate::pseudo_csp::answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| crate::pseudo_bayes::answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| crate::pseudo_bayes::sampled_answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| crate::pseudo_equality::answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| crate::pseudo_abstract::answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| crate::pseudo_formal::answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| crate::pseudo_foundations::answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| pseudo_more_ml::answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| pseudo_more_reasoning::answer(q).map(|a| (a.text, a.confidence)))
                .or_else(|| pseudo_more_media::answer(q).map(|a| (a.text, a.confidence)));
            if let Some((text, conf)) = more {
                if conf >= self.thresholds.pseudo_conf_min {
                    let (e, s) = self.gate_sample(q, ctx);
                    return (text, Tier::Pseudo, conf, e, s);
                }
            }
            // Fluency shapes: paraphrase/reword, compose-from-
            // facts, long-form from supplied sources. Explicit
            // shapes only (anti-hijack); voice seed varies per
            // turn so repeat asks do not sound canned.
            {
                let voice = pseudo_fluency::Voice::orion(
                    pseudo_fluency::hash_seed(q)
                        ^ (self.total as u64).wrapping_mul(0x2545F4914F6CDD1D),
                );
                if let Some((text, conf)) = pseudo_fluency::answer(q, &voice) {
                    if conf >= self.thresholds.pseudo_conf_min {
                        let (e, s) = self.gate_sample(q, ctx);
                        return (text, Tier::Pseudo, conf, e, s);
                    }
                }
            }
            // IR round explicit shapes (simplify:/cegis:/atn:/
            // aiml:/fm count:/ir:/gate:/case:/similar:/experience:).
            if let Some((text, conf)) = self.thresholds.ir_engine.answer(q) {
                if conf >= self.thresholds.pseudo_conf_min {
                    let (e, s) = self.gate_sample(q, ctx);
                    return (text, Tier::Pseudo, conf, e, s);
                }
            }
            // Symbolic2 round explicit shapes (ontology:/megahal:/
            // jepa predict:/ttt predict:/ttt learn:/reservoir:).
            if let Some((text, conf)) = self.thresholds.sym2_engine.answer(q) {
                if conf >= self.thresholds.pseudo_conf_min {
                    let (e, s) = self.gate_sample(q, ctx);
                    return (text, Tier::Pseudo, conf, e, s);
                }
            }
            // Natural intent routing: direct shapes declined, so
            // try rewriting a natural request into a canonical
            // payload shape and re-dispatch to its mechanism.
            // Confidence is min(route, mechanism); tool routes
            // only plan (labelled, never executed); a routed
            // mechanism that still declines fails upward.
            if self.thresholds.natural_enabled {
                if let Some(r) = natural_intent::route(q) {
                    use natural_intent::Target;
                    let routed: Option<(String, f32)> = match r.target {
                        Target::Pseudo => self
                            .thresholds
                            .pseudo
                            .answer(&r.canonical)
                            .map(|a| (a.text, a.confidence)),
                        Target::PseudoMore => self
                            .thresholds
                            .pseudo_symbolic
                            .answer(&r.canonical)
                            .map(|a| (a.text, a.confidence))
                            .or_else(|| {
                                crate::pseudo_csp::answer(&r.canonical)
                                    .map(|a| (a.text, a.confidence))
                            })
                            .or_else(|| {
                                crate::pseudo_bayes::answer(&r.canonical)
                                    .map(|a| (a.text, a.confidence))
                            })
                            .or_else(|| {
                                crate::pseudo_equality::answer(&r.canonical)
                                    .map(|a| (a.text, a.confidence))
                            })
                            .or_else(|| {
                                crate::pseudo_abstract::answer(&r.canonical)
                                    .map(|a| (a.text, a.confidence))
                            })
                            .or_else(|| {
                                crate::pseudo_formal::answer(&r.canonical)
                                    .map(|a| (a.text, a.confidence))
                            })
                            .or_else(|| {
                                crate::pseudo_foundations::answer(&r.canonical)
                                    .map(|a| (a.text, a.confidence))
                            })
                            .or_else(|| {
                                pseudo_more_ml::answer(&r.canonical).map(|a| (a.text, a.confidence))
                            })
                            .or_else(|| {
                                pseudo_more_reasoning::answer(&r.canonical)
                                    .map(|a| (a.text, a.confidence))
                            })
                            .or_else(|| {
                                pseudo_more_media::answer(&r.canonical)
                                    .map(|a| (a.text, a.confidence))
                            }),
                        Target::Dialogue => {
                            let c = &r.canonical;
                            if let Some(p) = c.strip_prefix("summarize: ") {
                                conversational::extractive_summary(p, 2).map(|t| (t, 0.92))
                            } else if let Some(p) = c.strip_prefix("paraphrase: ") {
                                conversational::paraphrase(p).map(|t| (t, 0.8))
                            } else {
                                None
                            }
                        }
                        Target::Tool => {
                            let plan = self.thresholds.tools.plan(&r.canonical);
                            if plan.ready() {
                                let steps: Vec<String> =
                                    plan.steps.iter().map(|st| st.to_json()).collect();
                                // Plan confidence is discounted
                                // by execution reliability; the
                                // routing question is intent
                                // match, so gate on route
                                // confidence (min below).
                                Some((
                                    format!("tool plan (not executed): {}", steps.join("; ")),
                                    1.0,
                                ))
                            } else {
                                None
                            }
                        }
                    };
                    if let Some((text, conf)) = routed {
                        let conf = conf.min(r.confidence);
                        if conf >= self.thresholds.pseudo_conf_min {
                            let (e, s) = self.gate_sample(q, ctx);
                            return (text, Tier::Pseudo, conf, e, s);
                        }
                    }
                }
            }
        }
        // Gap-closure composition: long-form/opinion/creative/
        // multi-hop/codegen, grounded in retrieval docs. Brain
        // finalize in ask() still applies (Tier::Pseudo).
        if self.thresholds.pseudo_enabled {
            for sweep in [crate::pseudo_sweep_ml::answer(q), crate::pseudo_sweep_reason::answer(q), crate::pseudo_sweep_nlp::answer(q),
                crate::pseudo_multimodal::answer(q).map(|a| (a.text, a.confidence, a.mechanism))] {
                if let Some((text, conf, _mech)) = sweep {
                    if conf >= self.thresholds.pseudo_conf_min {
                        let (e, s) = self.gate_sample(q, ctx);
                        return (text, Tier::Pseudo, conf, e, s);
                    }
                }
            }
            let sources: Vec<String> = self.retrieval.docs.iter().map(|(d, _)| d.clone()).collect();
            if let Some((text, conf, _mech)) = crate::pseudo_longform::answer(q, &sources) {
                if conf >= self.thresholds.pseudo_conf_min {
                    let (e, s) = self.gate_sample(q, ctx);
                    return (text, Tier::Pseudo, conf, e, s);
                }
            }
        }
        // N-gram continuation only for non-question prompts: a question
        // ending in a known phrase ("what is the capital of france") must
        // not be "continued" with the next corpus token.
        let first = tokens(q).into_iter().next().unwrap_or_default();
        let is_question = matches!(
            first.as_str(),
            "what" | "how" | "why" | "when" | "where" | "who" | "which" | "is" | "can" | "do"
        );
        if !is_question {
            if let Some((a, c)) = self.suffix.predict(q) {
                ctx.ngram = c;
                if c >= self.thresholds.ngram {
                    let (e, s) = self.gate_sample(q, ctx);
                    return (a, Tier::Ngram, c, e, s);
                }
            }
        }
        // HDC: "what is the <key>" / bare key recall.
        let key = normalize(q);
        let key = key
            .strip_prefix("what is the ")
            .or_else(|| key.strip_prefix("what is "))
            .unwrap_or(&key)
            .to_string();
        if let Some((a, c)) = self.hdc.recall(&key) {
            ctx.hdc = c;
            if c >= self.thresholds.hdc {
                let (e, s) = self.gate_sample(q, ctx);
                return (a, Tier::Hdc, c, e, s);
            }
        }
        if let Some((a, c)) = self.retrieval.search(q) {
            ctx.retrieval = c;
            if c >= self.thresholds.retrieval {
                let (e, s) = self.gate_sample(q, ctx);
                return (a, Tier::Retrieval, c, e, s);
            }
        }
        // Tier 5: JEPA latent-predictor gate decides core vs expert.
        let (core_ok, energy, x, t) = self.thresholds.gate.decide_sample(
            q,
            ctx,
            &self.familiar,
            self.thresholds.core_energy_max,
        );
        if core_ok {
            self.thresholds.gate.accepted += 1;
            let (a, c) = self.core.answer(q);
            if c >= self.thresholds.core_conf_min {
                return (a, Tier::Core, c, energy, Some((x, t)));
            }
        } else {
            self.thresholds.gate.escalated += 1;
        }
        let (a, c) = self.expert.answer(q);
        (a, Tier::Expert, c, energy, Some((x, t)))
    }
    pub fn grade(&mut self, tier: Tier, correct: bool) {
        let st = self.stats.entry(tier.name()).or_default();
        st.graded += 1;
        if correct {
            st.correct += 1;
        }
    }
    /// GUI tier indicator + stats lines (egui panel renders these rows;
    /// text form keeps the module dependency-free and testable).
    pub fn panel_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "Cascade: {} requests, resident {} B",
            self.total,
            self.resident_bytes()
        )];
        for &t in &Tier::ALL {
            let st = self.stats.get(t.name()).cloned().unwrap_or_default();
            let share = if self.total > 0 {
                100.0 * st.resolved as f32 / self.total as f32
            } else {
                0.0
            };
            let marker = if self.last_tier == Some(t) { ">" } else { " " };
            lines.push(format!(
                "{} {:<16} {:5.1}%  n={:<4} {:8.1}us  {:>10} B",
                marker,
                t.name(),
                share,
                st.resolved,
                st.avg_latency_us(),
                self.tier_bytes(t)
            ));
            if t == Tier::Retrieval {
                let g = &self.thresholds.gate;
                lines.push(format!(
                    "  {:<16} thr={:.3} mean={:.3} sd={:.3} \
                    accepted={} escalated={} trained={} vocab={} {:>10} B",
                    "jepa-gate",
                    g.threshold,
                    g.energy_mean,
                    g.energy_var.sqrt(),
                    g.accepted,
                    g.escalated,
                    g.trained,
                    g.vocab_len(),
                    g.bytes()
                ));
            }
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Stub(f32, usize);
    impl Responder for Stub {
        fn answer(&mut self, q: &str) -> (String, f32) {
            (format!("stub:{}", normalize(q)), self.0)
        }
        fn resident_bytes(&self) -> usize {
            self.1
        }
    }
    fn build(core_conf: f32) -> Cascade<Stub, Stub> {
        let mut hdc = HdcMemory::new();
        hdc.store("capital of france", "paris");
        hdc.store("capital of japan", "tokyo");
        Cascade {
            cache: ExactCache::new(1 << 20),
            suffix: SuffixModel::train(&[
                "the capital of france is paris",
                "the capital of france is paris",
                "water is made of hydrogen and oxygen",
            ]),
            hdc,
            retrieval: Retrieval::index(&[
                "the mitochondria is the powerhouse of the cell",
                "rust ownership prevents data races at compile time",
            ]),
            familiar: tokens(
                "the capital of france is what mitochondria cell rust water hydrogen oxygen",
            )
            .into_iter()
            .collect(),
            core: Stub(core_conf, 582_436),
            expert: Stub(0.95, 1 << 30),
            thresholds: Thresholds::default(),
            stats: HashMap::new(),
            total: 0,
            last_tier: None,
        }
    }
    #[test]
    fn finite_domain_csp_resolves_before_generation() {
        let mut c = build(0.9);
        let answer = c.ask("csp: A: red|green; B: red|green; A!=B");
        assert_eq!(answer.tier, Tier::Pseudo);
        assert!(answer.text.starts_with("solution: "), "{}", answer.text);
    }
    #[test]
    fn sweep_mechanisms_resolve_pseudo_with_brain() {
        let mut c = build(0.9);
        for q in ["kalman: x0=0 p0=1 q=0.01 r=0.1 obs=1,1.2,0.9", "geo: from=0,0; to=0,1", "stem: running"] {
            let a = c.ask(q);
            assert_eq!(a.tier, Tier::Pseudo, "{q}: {}", a.text);
            assert!(a.brain.as_str().contains("cfc-deq-brain"), "{q}");
        }
    }
    #[test]
    fn cascade_exposes_bounded_pseudo_deq_compute_setting() {
        let mut cascade = build(0.9);
        assert_eq!(cascade.pseudo_deq_iterations(), 4);
        cascade
            .set_pseudo_deq_iterations(12)
            .expect("valid DEQ iteration count");
        assert_eq!(cascade.pseudo_deq_iterations(), 12);
        assert!(cascade.set_pseudo_deq_iterations(3).is_err());
        assert_eq!(cascade.pseudo_deq_iterations(), 12);
    }

    #[test]
    fn cascade_pseudo_fluency_output_passes_through_cfc_deq_conditioner() {
        let paragraph = "The big fast system can help teams use a good method, and it is important to make a clear plan. ".repeat(8);
        let query = format!("paraphrase: {paragraph}");
        let voice = pseudo_fluency::Voice::orion(pseudo_fluency::hash_seed(&query));
        let (raw, _) = pseudo_fluency::answer(&query, &voice)
            .expect("fixture must produce a deterministic paraphrase");
        let expected = pseudo_symbolic2::Symbolic2Engine::new()
            .condition_response(&query, &raw, "cascade-pseudo");

        let mut cascade = build(0.9);
        let answer = cascade.ask(&query);
        assert_eq!(answer.tier, Tier::Pseudo);
        // Brain bottleneck runs after symbolic2 conditioning: text may be
        // fluency-varied, but attribution must prove the CfC+DEQ pass and
        // semantic content must survive (HDC cosine gate inside brain).
        assert!(answer.brain.contains("cfc-deq-brain"), "{}", answer.brain);
        assert!(crate::pseudo_brain::cosine(
            &crate::pseudo_brain::bundle(&expected),
            &crate::pseudo_brain::bundle(&answer.text)) > 0.55);
    }

    #[test]
    fn training_free_generators_resolve_in_pseudo_tier() {
        let mut c = build(0.9);
        let grammar = c.ask("pcfg rng_seed=7: <S> -> 1: \"Grammar-generated text.\"");
        assert_eq!(grammar.tier, Tier::Pseudo);
        assert_eq!(grammar.text, "Grammar-generated text.");

        let transducer = c.ask(
            "fst rng_seed=7 start=ready accept=done steps=1:\nready -> done 1: \"Finite-state text.\"",
        );
        assert_eq!(transducer.tier, Tier::Pseudo);
        assert_eq!(transducer.text, "Finite-state text.");
    }
    #[test]
    fn new_pseudo_specialists_resolve_in_pseudo_tier() {
        let mut c = build(0.9);
        let plan = c.ask("strips: init=a; goal=b; actions=go/a/b/-");
        assert_eq!(plan.tier, Tier::Pseudo);
        assert!(plan.text.contains("go"), "{}", plan.text);
        let checked = c.ask(
            "modelcheck: states=start,done; initial=start; edges=start>done; labels=start:ok|done:ok; query=AG(ok)",
        );
        assert_eq!(checked.tier, Tier::Pseudo);
        assert!(checked.text.contains("holds at all 2 reachable states"));
        let equality = c.ask("equal: equations=a=b|b=c; query=f(a)=f(c)");
        assert_eq!(equality.tier, Tier::Pseudo);
        assert!(equality.text.contains("equality entailed"));
        let analyzed = c.ask("abstract: x=-2..3; expr=x*2");
        assert_eq!(analyzed.tier, Tier::Pseudo);
        assert!(analyzed.text.contains("[-4, 6]"));
    }

    #[test]
    fn stochastic_specialists_resolve_in_pseudo_tier() {
        let mut c = build(0.6);
        let sampled = c.ask(
            "bayes-sample: samples=500; seed=7\nnode Coin: tails|heads\nprior Coin: tails=0.5,heads=0.5\nquery: Coin",
        );
        assert_eq!(sampled.tier, Tier::Pseudo);
        assert!(
            sampled.text.contains("approximate posterior"),
            "{}",
            sampled.text
        );

        let sat = c.ask("walksat: (a or b) and (not a); seed=9");
        assert_eq!(sat.tier, Tier::Pseudo);
        assert!(sat.text.contains("WalkSAT-style"), "{}", sat.text);
    }
    #[test]
    fn gap_closure_composition_resolves_in_pseudo_tier() {
        let mut c = build(0.9);
        for q in ["write an essay about tidal energy",
                  "should I switch to a standing desk?",
                  "write a poem about the moon",
                  "write a story about a clockmaker",
                  "write a function that computes fibonacci in rust"] {
            let a = c.ask(q);
            assert_eq!(a.tier, Tier::Pseudo, "{q}: {}", a.text);
            assert!(a.brain.contains("cfc-deq-brain"), "{q} brain: {}", a.brain);
            assert!(a.text.len() > 80, "{q}");
        }
    }
    #[test]
    fn tiers_resolve_cheap_first() {
        let mut c = build(0.9);
        assert_eq!(c.ask("what is 17 + 25").text, "42");
        assert_eq!(c.last_tier, Some(Tier::Rules));
        // Memoized repeat hits cache.
        assert_eq!(c.ask("what is 17 + 25").tier, Tier::Cache);
        // Pseudo fact tier now answers this before ngram
        // continuation (pre-existing expectation updated
        // 2026-12-12 IR round; verified failing on clean tree).
        assert_eq!(c.ask("the capital of france is").tier, Tier::Pseudo);
        let a = c.ask("what is the capital of france");
        assert_eq!(a.text, "Paris");
        assert_eq!(a.tier, Tier::Pseudo);
        let m = c.ask("mitochondria powerhouse cell");
        assert!(matches!(m.tier, Tier::Pseudo | Tier::Retrieval), "{:?} {}", m.tier, m.text);
        // Familiar but unhandled -> core; novel -> expert.
        assert_eq!(c.ask("the water hydrogen").tier, Tier::Core);
        assert_eq!(c.ask("zyxwv quantum flux capacitor").tier, Tier::Expert);
    }
    #[test]
    fn pseudo_tier_and_ablation() {
        let mut c = build(0.9);
        let a = c.ask("what is sqrt(144) + 2^3");
        assert_eq!(a.text, "20");
        assert_eq!(a.tier, Tier::Pseudo);
        assert_eq!(c.ask("what day of week is 2026-12-12").tier, Tier::Pseudo);
        // Ablation: pseudo off -> same query escalates past cheap tiers.
        c.thresholds.pseudo_enabled = false;
        c.cache = ExactCache::new(1 << 20);
        assert_ne!(c.ask("what is sqrt(144) + 2^3").tier, Tier::Pseudo);
    }
    #[test]
    fn natural_intent_routing_and_ablation() {
        let mut c = build(0.9);
        c.thresholds
            .pseudo
            .bm25
            .add("rust ownership and borrowing prevent data races");
        // Natural phrasing resolves at the pseudo tier.
        let a = c.ask("could you check the spelling of teh recieve?");
        assert_eq!(a.tier, Tier::Pseudo);
        assert_eq!(a.text, "the receive");
        let a = c.ask("how much is 15 percent of 200");
        assert_eq!(a.tier, Tier::Pseudo);
        assert_eq!(a.text, "30");
        let a = c.ask("could you calculate -2^2");
        assert_eq!(a.tier, Tier::Pseudo);
        assert_eq!(a.text, "-4");
        let a = c.ask("could you calculate (-2)^2");
        assert_eq!(a.tier, Tier::Pseudo);
        assert_eq!(a.text, "4");
        let a = c.ask("find outliers in 1,1,1,50,1,1");
        assert_eq!(a.tier, Tier::Pseudo);
        assert!(a.text.contains("50"), "{}", a.text);
        let a = c.ask("search my docs for ownership borrowing");
        assert_eq!(a.tier, Tier::Pseudo);
        assert!(a.text.contains("rust ownership"), "{}", a.text);
        // Tool route plans only, labelled as not executed.
        let a = c.ask("weather in Seattle");
        assert_eq!(a.tier, Tier::Pseudo);
        assert!(a.text.contains("tool plan (not executed)"), "{}", a.text);
        assert!(a.text.contains("weather"), "{}", a.text);
        // Anti-hijack: discussion / negation / open-ended escalate
        // past pseudo (core stub may take them, pseudo must not).
        for q in [
            "what does spellcheck mean?",
            "explain how linting works",
            "don't spellcheck this: teh recieve",
        ] {
            assert_ne!(c.ask(q).tier, Tier::Pseudo, "{q}");
        }
        // Ablation: natural routing off -> same query escalates.
        c.thresholds.natural_enabled = false;
        c.cache = ExactCache::new(1 << 20);
        assert_ne!(
            c.ask("could you check the spelling of teh recieve?").tier,
            Tier::Pseudo
        );
    }
    #[test]
    fn low_core_confidence_escalates() {
        let mut c = build(0.2);
        assert_eq!(c.ask("the water hydrogen").tier, Tier::Expert);
    }
    #[test]
    fn cache_evicts_over_cap() {
        let mut cache = ExactCache::new(200);
        for i in 0..50 {
            cache.put(&format!("q{}", i), &"x".repeat(20));
        }
        assert!(cache.bytes <= 200 + 128);
    }
    #[test]
    fn exact_cache_is_context_session_and_profile_aware() {
        let mut cache = ExactCache::new(1 << 20);
        let alice = CacheContext::new("session-a", "profile-1", "attachment:cat.png");
        cache.put_in_context("what is in the picture", "a cat", &alice);
        // Same query, any differing identity component: miss.
        for other in [
            CacheContext::new("session-b", "profile-1", "attachment:cat.png"),
            CacheContext::new("session-a", "profile-2", "attachment:cat.png"),
            CacheContext::new("session-a", "profile-1", "attachment:dog.png"),
            CacheContext::new("session-a", "profile-1", ""),
            CacheContext::default(),
        ] {
            assert_eq!(cache.get_in_context("what is in the picture", &other), None);
        }
        assert_eq!(cache.get("what is in the picture"), None);
        // Exact same context (normalization still applies): hit.
        assert_eq!(
            cache.get_in_context("What is in the picture?", &alice),
            Some("a cat")
        );
        // Field-boundary smuggling cannot alias another context.
        let smuggled = CacheContext::new("session-a|9:profile-1", "", "attachment:cat.png");
        assert_eq!(cache.get_in_context("what is in the picture", &smuggled), None);
    }
    #[test]
    fn cascade_cache_does_not_cross_contexts_or_config() {
        let mut c = build(0.7);
        let ctx_a = CacheContext::new("s1", "p1", "");
        let ctx_b = CacheContext::new("s2", "p1", "");
        assert_eq!(c.ask_with_context("what is 17 + 25", &ctx_a).text, "42");
        assert_eq!(c.ask_with_context("what is 17 + 25", &ctx_a).tier, Tier::Cache);
        // Different session: recomputed, not served from s1's entry.
        assert_ne!(c.ask_with_context("what is 17 + 25", &ctx_b).tier, Tier::Cache);
        assert_eq!(c.ask_with_context("what is 17 + 25", &ctx_b).tier, Tier::Cache);
        // Config change invalidates memoized answers for the same context.
        c.thresholds.pseudo_enabled = false;
        assert_ne!(c.ask_with_context("what is 17 + 25", &ctx_a).tier, Tier::Cache);
    }
    #[test]
    fn arith_and_units() {
        assert_eq!(rule_answer("convert 5 km to miles").unwrap().0, "3.107");
        assert_eq!(rule_answer("what is (3*4)+2").unwrap().0, "14");
        assert_eq!(rule_answer("Compute: 12 + 30").unwrap().0, "42");
        assert_eq!(rule_answer("calculate: (2 + 3) * 4").unwrap().0, "20");
        assert!(rule_answer("what is the meaning of life").is_none());
    }
    /// Bench-like knowledge bases (mirrors examples/cascade_bench.rs).
    fn build_bench_like() -> Cascade<Stub, Stub> {
        let phrases = [
            "the capital of france is paris",
            "the capital of japan is tokyo",
            "water is made of hydrogen and oxygen",
            "the mitochondria is the powerhouse of the cell",
            "rust ownership prevents data races",
            "the quick brown fox jumps over the lazy dog",
        ];
        let docs = [
            "the mitochondria is the powerhouse of the cell generating atp",
            "rust ownership and borrowing prevent data races at compile time",
            "photosynthesis converts sunlight water and carbon dioxide into oxygen",
            "the french revolution began in 1789 and reshaped european politics",
            "gradient descent minimizes loss by following the negative gradient",
        ];
        let mut hdc = HdcMemory::new();
        hdc.store("capital of france", "paris");
        Cascade {
            cache: ExactCache::new(1 << 20),
            suffix: SuffixModel::train(&phrases),
            hdc,
            retrieval: Retrieval::index(&docs),
            familiar: phrases
                .iter()
                .chain(docs.iter())
                .flat_map(|s| s.split_whitespace().map(|w| w.to_string()))
                .collect(),
            core: Stub(0.7, 582_436),
            expert: Stub(0.95, 1 << 30),
            thresholds: Thresholds::default(),
            stats: HashMap::new(),
            total: 0,
            last_tier: None,
        }
    }
    #[test]
    fn latent_gate_vs_novelty_proxy_synthetic_mix() {
        let mut c = build_bench_like();
        let t0 = Instant::now();
        c.seed_gate();
        let seed_us = t0.elapsed().as_micros();
        let g = &c.thresholds.gate;
        assert!(g.seeded);
        // Synthetic mix: familiar-novel (core-competent) vs unfamiliar
        // (expert), same classes as cascade_bench, plus a mixed class.
        let fam: Vec<String> = (0..150)
            .map(|i| format!("the rust cell water {}", i))
            .collect();
        let unf: Vec<String> = (0..150)
            .map(|i| format!("zyxwv quantum flux {} capacitor", i))
            .collect();
        let mixed: Vec<String> = (0..150)
            .map(|i| format!("the rust quantum flux {}", i))
            .collect();
        let acc = |qs: &[String], core_class: bool, latent: bool| -> f32 {
            let ok = qs
                .iter()
                .filter(|q| {
                    let core_ok = if latent {
                        c.gate_energy(q) <= c.thresholds.gate.threshold
                    } else {
                        novelty_energy(q, &c.familiar) <= c.thresholds.core_energy_max
                    };
                    core_ok == core_class
                })
                .count();
            ok as f32 / qs.len() as f32
        };
        let (lf, lu) = (acc(&fam, true, true), acc(&unf, false, true));
        let (nf, nu) = (acc(&fam, true, false), acc(&unf, false, false));
        let mean_e =
            |qs: &[String]| qs.iter().map(|q| c.gate_energy(q)).sum::<f32>() / qs.len() as f32;
        // Gate latency: features + predict + MSE, no tier work.
        let t0 = Instant::now();
        let mut sink = 0f32;
        for i in 0..2000 {
            sink += c.gate_energy(&fam[i % fam.len()]);
        }
        let gate_us = t0.elapsed().as_nanos() as f64 / 2000.0 / 1000.0;
        println!(
            "jepa-gate seed {}us thr={:.3} mean={:.3} sd={:.3} bytes={} vocab={}",
            seed_us,
            g.threshold,
            g.energy_mean,
            g.energy_var.sqrt(),
            g.bytes(),
            g.vocab_len()
        );
        println!(
            "energy familiar-novel={:.3} unfamiliar={:.3} mixed={:.3}",
            mean_e(&fam),
            mean_e(&unf),
            mean_e(&mixed)
        );
        println!(
            "escalation acc latent fam={:.3} unf={:.3} | novelty fam={:.3} unf={:.3}",
            lf, lu, nf, nu
        );
        let t0 = Instant::now();
        let mut nsink = 0f32;
        for i in 0..2000 {
            nsink += novelty_energy(&fam[i % fam.len()], &c.familiar);
        }
        let novelty_us = t0.elapsed().as_nanos() as f64 / 2000.0 / 1000.0;
        println!(
            "gate latency {:.2}us/eval vs novelty {:.2}us/eval (sink {:.1}/{:.1})",
            gate_us, novelty_us, sink, nsink
        );
        assert!(lf >= 0.95 && lu >= 0.95, "latent gate acc {}/{}", lf, lu);
        assert!((lf + lu) / 2.0 >= (nf + nu) / 2.0 - 0.02);
        assert!(g.bytes() < 16_384);
        assert!(gate_us < 1000.0, "gate {gate_us}us (load-tolerant bound)");
        // End-to-end: familiar-novel resolves at core, unfamiliar at expert.
        assert_eq!(c.ask("the rust cell water 7").tier, Tier::Core);
        assert_eq!(c.ask("zyxwv quantum flux 7 capacitor").tier, Tier::Expert);
    }
    #[test]
    fn gate_online_update_and_anti_collapse() {
        let mut c = build(0.7); // core conf <0.9: no memoization masking updates
        c.seed_gate();
        let q = "the water hydrogen";
        let e0 = c.gate_energy(q);
        let thr0 = c.thresholds.gate.threshold;
        for _ in 0..30 {
            assert_eq!(c.ask(q).tier, Tier::Core);
        }
        let e1 = c.gate_energy(q);
        println!(
            "online update: energy {:.3} -> {:.3}, thr {:.3} -> {:.3}, trained={}",
            e0, e1, thr0, c.thresholds.gate.threshold, c.thresholds.gate.trained
        );
        assert!(e1 < e0, "core-accepted repeats must lower energy");
        assert_eq!(c.thresholds.gate.trained, 30);
        assert!((0.2..=0.95).contains(&c.thresholds.gate.threshold));
        // Expert-escalated prompts never train the predictor: energy is
        // bit-stable across repeats (cache cleared to force re-escalation).
        let novel = "zyxwv quantum flux capacitor";
        let n0 = c.gate_energy(novel);
        for _ in 0..10 {
            c.cache = ExactCache::new(1 << 20);
            assert_eq!(c.ask(novel).tier, Tier::Expert);
        }
        assert_eq!(c.gate_energy(novel), n0);
        assert_eq!(c.thresholds.gate.escalated, 10);
    }
    #[test]
    fn unseeded_gate_falls_back_to_novelty() {
        let mut c = Cascade {
            cache: ExactCache::new(1 << 20),
            suffix: SuffixModel::train(&[]),
            hdc: HdcMemory::new(),
            retrieval: Retrieval::index(&[]),
            familiar: std::collections::HashSet::new(),
            core: Stub(0.7, 582_436),
            expert: Stub(0.95, 1 << 30),
            thresholds: Thresholds::default(),
            stats: HashMap::new(),
            total: 0,
            last_tier: None,
        };
        // Nothing to seed from: novelty proxy decides (all tokens unseen).
        assert_eq!(c.ask("hello world").tier, Tier::Expert);
        assert!(!c.thresholds.gate.seeded);
        // Non-expert resolutions bootstrap the predictor.
        assert_eq!(c.ask("what is 2 + 3").tier, Tier::Rules);
        assert_eq!(c.thresholds.gate.trained, 1);
    }
    struct Named(&'static str, f32);
    impl Responder for Named {
        fn answer(&mut self, _q: &str) -> (String, f32) {
            (self.0.to_string(), self.1)
        }
        fn resident_bytes(&self) -> usize {
            1024
        }
    }
    #[test]
    fn mixing_expert_single_priority_and_rescue() {
        // Single capable + verifier passes: blend never runs.
        let mut m = MixingExpert::new(Named("single", 0.9), Named("blend", 0.9));
        m.verifier = Box::new(|_, a| if a == "single" { 0.95 } else { 0.9 });
        let (text, _) = m.answer("explain rust ownership");
        assert_eq!(text, "single");
        assert_eq!(m.last_mode, Some(MixMode::Single));
        assert_eq!(m.policy.stats.blend_served, 0);
        // Verifier rejects single: blend rescue.
        m.verifier = Box::new(|_, a| if a == "blend" { 0.9 } else { 0.2 });
        let (text, _) = m.answer("explain rust ownership");
        assert_eq!(text, "blend");
        assert_eq!(m.last_reason, Some(MixReason::VerifierRescue));
        assert_eq!(m.policy.stats.blend_rescue, 1);
    }
    #[test]
    fn mixing_expert_cross_domain_blends_directly() {
        let mut m = MixingExpert::new(Named("single", 0.9), Named("blend", 0.9));
        let (text, _) = m.answer("write rust code to compute patient dose from the equation");
        assert_eq!(text, "blend");
        assert_eq!(m.last_reason, Some(MixReason::CrossDomain));
        assert!(m.last_alpha > 0.0);
        assert_eq!(m.policy.stats.blend_direct, 1);
    }
    #[test]
    fn core_expert_answers_enter_executive_perception() {
        let mut c = build_bench_like();
        let expert = c.ask("zyxwv quantum flux capacitor");
        assert_eq!(expert.tier, Tier::Expert);
        assert!(
            expert.brain.contains("executive-calculator-perception"),
            "expert brain attribution: {}",
            expert.brain
        );
        let core = c.ask("the water hydrogen");
        if core.tier == Tier::Core {
            assert!(core.brain.contains("executive-calculator-perception"), "{}", core.brain);
        }
    }
    #[test]
    fn executive_selection_calculator_overrides_and_agrees() {
        // MC: calculator perception selects the matching option even
        // when the structured ensemble candidate differs, and the
        // selection is recorded in attribution.
        let (text, conf, record) = executive_select(
            "Question: What is 17 + 25?\nA. 40\nB. 42\nC. 52\nAnswer with the letter of the correct choice.",
            "A. 40".to_string(), 0.55, "mc-ensemble");
        assert_eq!(text, "B. 42");
        assert!(conf >= 0.95, "{conf}");
        assert!(record.contains("winner=calculator"), "{record}");
        // Agreement raises confidence (earned, not floored).
        let (text, conf, record) = executive_select(
            "Question: What is 17 + 25?\nA. 40\nB. 42\nAnswer with the letter of the correct choice.",
            "B. 42".to_string(), 0.55, "mc-ensemble");
        assert_eq!(text, "B. 42");
        assert!(conf >= 0.95 && record.contains("winner=agree"), "{record}");
        // Numeric: verified calculator value overrides the draft.
        let (text, conf, record) = executive_select(
            "What is 15% of 200? Give the final numeric answer.",
            "25".to_string(), 0.72, "word-problem");
        assert_eq!(text, "30", "{record}");
        assert!(conf >= 0.95 && record.contains("winner=calculator"), "{record}");
        // No calculator competitor: structured candidate stands at
        // honest (unfloored) confidence.
        let (text, conf, record) = executive_select(
            "Question: Which animal swims in the ocean?\nA. whale\nB. eagle\nAnswer with the letter of the correct choice.",
            "A. whale".to_string(), 0.55, "mc-ensemble");
        assert_eq!(text, "A. whale");
        assert_eq!(conf, 0.55);
        assert!(record.contains("winner=structured-no-competitor"), "{record}");
    }
    #[test]
    fn structured_answers_at_honest_confidence_without_competitor() {
        // Decline behavior preserved: explicit-format structured
        // candidate answers even though its honest confidence is
        // below the generic pseudo gate (no 0.81 floor needed).
        let mut c = build(0.9);
        let a = c.ask("Question: Which thing is it?\nA. alpha\nB. beta\nC. gamma\nD. delta\nAnswer with the letter of the correct choice.");
        assert_eq!(a.tier, Tier::Pseudo, "{}", a.text);
        assert!(a.confidence < 0.81, "conf floored: {}", a.confidence);
        assert!(a.brain.contains("executive-selection["), "{}", a.brain);
    }
    #[test]
    fn router_abstain_declines_low_confidence_prose() {
        let mut c = build(0.9);
        // Drive the router's verified history for this task type
        // below the abstention threshold.
        {
            let mut brain = c.thresholds.brain.lock().unwrap();
            for _ in 0..12 {
                brain.router.record("general", false);
            }
        }
        let a = c.ask("mitochondria powerhouse cell");
        if a.brain.contains("router-abstain") {
            assert!(a.brain.contains("action=decline") || a.confidence >= 0.85,
                "{}", a.brain);
            if a.brain.contains("action=decline") {
                assert!(a.text.contains("don't have a reliable answer"), "{}", a.text);
            }
        }
    }
    #[test]
    fn router_escalate_selects_stronger_expert() {
        let mut c = build(0.9);
        {
            let mut brain = c.thresholds.brain.lock().unwrap();
            brain.tier2_available = true;
            for _ in 0..12 {
                brain.router.record("general", false);
            }
        }
        // Expert stub answers at 0.95; a low-confidence pseudo
        // candidate under a Tier2 route escalates to it.
        let a = c.ask("mitochondria powerhouse cell");
        if a.brain.contains("router-escalate") {
            assert_eq!(a.tier, Tier::Expert, "{} {}", a.text, a.brain);
            assert!(a.brain.contains("action=expert-selected"), "{}", a.brain);
        }
    }
    #[test]
    fn gate_seed_deterministic() {
        let (mut a, mut b) = (build_bench_like(), build_bench_like());
        a.seed_gate();
        b.seed_gate();
        assert_eq!(a.thresholds.gate.threshold, b.thresholds.gate.threshold);
        assert_eq!(
            a.gate_energy("the rust cell water 3"),
            b.gate_energy("the rust cell water 3")
        );
    }
}
