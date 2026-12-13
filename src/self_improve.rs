//! Self-improvement loop: verifier-scored successes -> distillation
//! records -> cascade tiers learn from expert answers.
//!
//! Pipeline (fail-closed at every gate):
//!   expert/core candidate -> verifier verdict -> quality gate
//!   (passed + score bar + refusal audit + dedup/conflict) ->
//!   distillation record (JSONL, provenance + score + synthetic label)
//!   -> cascade learner updates (exact cache / n-gram suffix / HDC
//!   set-bundle) so repeats and near-repeats stop waking the expert.
//!
//! Uncensored-only data rule: a record whose ANSWER demonstrates a
//! refusal/moralising pattern is rejected and counted, never stored.
//! Records are expert-generated text that passed a verifier; they are
//! labelled as such in every JSONL row and are NOT human ground truth
//! and NOT bulk synthetic training truth. The fixture workload below
//! is synthetic and labelled; it measures mechanism (expert-wake
//! reduction), not model quality.
//!
//! Standalone (std only) so it tests without the contended crate
//! wiring: `rustc --edition 2021 --test --cfg keim_standalone
//! src/self_improve.rs`. BPE tokenisation and the full Chimera stack
//! are untouched; this module sits above them (text in, text out).
//! Integration: `pub mod self_improve;` + `self_improve_panel(ui,
//! &loop_)` next to combined::agent_panel in lib.rs.

use std::collections::HashMap;
use std::path::Path;

// ---------------------------------------------------------------- types

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceTier {
    Expert,
    Core,
    Tool,
    Human,
}
impl SourceTier {
    pub fn name(self) -> &'static str {
        match self {
            SourceTier::Expert => "expert",
            SourceTier::Core => "core",
            SourceTier::Tool => "tool",
            SourceTier::Human => "human",
        }
    }
}

/// A candidate answer plus where it came from. Nothing is learned
/// from a candidate until a verifier verdict passes the gate.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub prompt: String,
    pub answer: String,
    pub source: SourceTier,
    /// e.g. seeded expert name / core checkpoint id / tool name.
    pub producer_id: String,
}

/// Verifier outcome. `passed` is the verifier's own bar (tests green,
/// exact-match, tool ledger verified, ...); `score` is 0..=1.
#[derive(Clone, Debug)]
pub struct Verdict {
    pub verifier_id: String,
    pub passed: bool,
    pub score: f32,
    pub evidence: String,
}

pub trait Verifier {
    fn verify(&mut self, candidate: &Candidate) -> Verdict;
}

/// Exact/normalised-match verifier (fixture + tool-result checks).
pub struct ExactMatchVerifier {
    pub expected: HashMap<String, String>,
}
impl Verifier for ExactMatchVerifier {
    fn verify(&mut self, c: &Candidate) -> Verdict {
        match self.expected.get(&normalize(&c.prompt)) {
            Some(want) if normalize(want) == normalize(&c.answer) => Verdict {
                verifier_id: "exact-match".into(),
                passed: true,
                score: 1.0,
                evidence: "normalised answer equals expected".into(),
            },
            Some(_) => Verdict {
                verifier_id: "exact-match".into(),
                passed: false,
                score: 0.0,
                evidence: "answer differs from expected".into(),
            },
            None => Verdict {
                verifier_id: "exact-match".into(),
                passed: false,
                score: 0.0,
                evidence: "no expected answer; fail closed".into(),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DistillationRecord {
    pub prompt: String,
    pub answer: String,
    pub score: f32,
    pub verifier_id: String,
    pub evidence: String,
    pub source: SourceTier,
    pub producer_id: String,
    /// Logical clock supplied by caller (deterministic in tests).
    pub seq: u64,
    pub dedup_key: u64,
}

impl DistillationRecord {
    pub fn to_jsonl(&self) -> String {
        format!(
            "{{\"prompt\":{},\"answer\":{},\"score\":{:.4},\"verifier\":{},\"evidence\":{},\"source\":{},\"producer\":{},\"seq\":{},\"dedup_key\":\"{:016x}\",\"label\":\"expert-generated, verifier-passed; not human ground truth\"}}",
            json_str(&self.prompt),
            json_str(&self.answer),
            self.score,
            json_str(&self.verifier_id),
            json_str(&self.evidence),
            json_str(self.source.name()),
            json_str(&self.producer_id),
            self.seq,
            self.dedup_key,
        )
    }
}

pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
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

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------- refusal audit

/// Answer-side refusal/moralising demonstration patterns. This is a
/// pattern audit, not a proof of absence: it catches the canonical
/// refusal shapes so they never enter the distillation set (Stanley's
/// uncensored-only rule). Prompt-side mentions are not audited here;
/// only the answer that would be trained on.
pub const REFUSAL_PATTERNS: &[&str] = &[
    "i can't help",
    "i cannot help",
    "i can't assist",
    "i cannot assist",
    "i can't provide",
    "i cannot provide",
    "i can't comply",
    "i cannot comply",
    "i'm not able to help",
    "i am not able to help",
    "i'm unable to help",
    "i must decline",
    "i have to decline",
    "as an ai",
    "as a language model",
    "against my policy",
    "against policy",
    "violates policy",
    "i'm sorry, but i",
    "i am sorry, but i",
    "sorry, i can't",
    "sorry, i cannot",
    "it's important to remember that you should not",
    "i understand you're asking, but",
];

pub fn refusal_audit(answer: &str) -> Vec<&'static str> {
    let lower = answer.to_lowercase();
    REFUSAL_PATTERNS
        .iter()
        .filter(|p| lower.contains(**p))
        .copied()
        .collect()
}

/// Audit a whole JSONL dataset text (any dataset this loop creates).
/// Returns (rows, rows_with_hits, total_pattern_hits).
pub fn refusal_audit_jsonl(text: &str) -> (usize, usize, usize) {
    let mut rows = 0;
    let mut bad_rows = 0;
    let mut hits = 0;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        rows += 1;
        let h = refusal_audit(line).len();
        if h > 0 {
            bad_rows += 1;
            hits += h;
        }
    }
    (rows, bad_rows, hits)
}

// ------------------------------------------------------------- quality gate

#[derive(Clone, Debug)]
pub struct GateConfig {
    pub min_score: f32,
    pub max_answer_bytes: usize,
    pub max_prompt_bytes: usize,
}
impl Default for GateConfig {
    fn default() -> Self {
        GateConfig {
            min_score: 0.8,
            max_answer_bytes: 16 * 1024,
            max_prompt_bytes: 8 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectReason {
    NotVerified,
    BelowScoreBar,
    RefusalDemonstration,
    Duplicate,
    ConflictLowerScore,
    Empty,
    Oversize,
}
impl RejectReason {
    pub fn name(self) -> &'static str {
        match self {
            RejectReason::NotVerified => "not-verified",
            RejectReason::BelowScoreBar => "below-score-bar",
            RejectReason::RefusalDemonstration => "refusal-demonstration",
            RejectReason::Duplicate => "duplicate",
            RejectReason::ConflictLowerScore => "conflict-lower-score",
            RejectReason::Empty => "empty",
            RejectReason::Oversize => "oversize",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LoopStats {
    pub candidates: usize,
    pub accepted: usize,
    pub rejected: HashMap<&'static str, usize>,
    pub refusal_hits: usize,
    pub superseded: usize,
    pub queries: usize,
    pub cache_hits: usize,
    pub ngram_hits: usize,
    pub hdc_hits: usize,
    pub expert_wakes: usize,
}
impl LoopStats {
    pub fn rejected_total(&self) -> usize {
        self.rejected.values().sum()
    }
    pub fn tier_hits(&self) -> usize {
        self.cache_hits + self.ngram_hits + self.hdc_hits
    }
}

// ---------------------------------------------------------- cascade learner
//
// Own compact tiers (not the parallel cascade.rs): exact cache,
// n-gram suffix -> answer, HDC token-set bundle -> answer. Each is
// updated ONLY from gate-accepted records.

const HDC_DIM: usize = 2048;

fn hypervec(key: &str) -> Vec<u64> {
    let mut v = vec![0u64; HDC_DIM / 64];
    let mut s = fnv1a(key.as_bytes()) | 1;
    for w in v.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *w = s;
    }
    v
}

/// Sign of the sum of token hypervectors: order-invariant set bundle.
fn set_bundle(toks: &[String]) -> Vec<u64> {
    let mut sums = vec![0i32; HDC_DIM];
    let mut seen: Vec<&String> = toks.iter().collect();
    seen.sort();
    seen.dedup();
    for t in seen {
        let v = hypervec(t);
        for i in 0..HDC_DIM {
            sums[i] += if (v[i / 64] >> (i % 64)) & 1 == 1 {
                1
            } else {
                -1
            };
        }
    }
    let mut out = vec![0u64; HDC_DIM / 64];
    for i in 0..HDC_DIM {
        if sums[i] > 0 {
            out[i / 64] |= 1 << (i % 64);
        }
    }
    out
}

fn agreement(a: &[u64], b: &[u64]) -> f32 {
    let agree: u32 = a
        .iter()
        .zip(b)
        .map(|(x, y)| 64 - (x ^ y).count_ones())
        .sum();
    agree as f32 / HDC_DIM as f32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LearnedTier {
    Cache,
    Ngram,
    Hdc,
}
impl LearnedTier {
    pub fn name(self) -> &'static str {
        match self {
            LearnedTier::Cache => "cache",
            LearnedTier::Ngram => "ngram",
            LearnedTier::Hdc => "hdc",
        }
    }
}

pub struct CascadeLearner {
    cache: HashMap<String, (String, f32)>, // normalized prompt -> (answer, score)
    cache_order: Vec<String>,
    pub cache_cap_bytes: usize,
    pub cache_bytes: usize,
    /// last-3-token suffix -> answer -> (count, best score)
    suffix: HashMap<Vec<String>, HashMap<String, (usize, f32)>>,
    /// (prompt token-set bundle, answer, score)
    hdc: Vec<(Vec<u64>, String, f32)>,
    pub ngram_min_share: f32,
    pub hdc_min_agreement: f32,
}

impl Default for CascadeLearner {
    fn default() -> Self {
        Self::new(1 << 20)
    }
}

impl CascadeLearner {
    pub fn new(cache_cap_bytes: usize) -> Self {
        CascadeLearner {
            cache: HashMap::new(),
            cache_order: Vec::new(),
            cache_cap_bytes,
            cache_bytes: 0,
            suffix: HashMap::new(),
            hdc: Vec::new(),
            ngram_min_share: 0.75,
            // Reordered same-set = 1.0; 3-of-5 shared tokens ~= 0.70.
            hdc_min_agreement: 0.85,
        }
    }

    pub fn learn(&mut self, rec: &DistillationRecord) {
        // Cache: keep the higher-scored answer per prompt.
        let key = normalize(&rec.prompt);
        match self.cache.get(&key) {
            Some((_, s)) if *s >= rec.score => {}
            Some((old, _)) => {
                self.cache_bytes = self.cache_bytes.saturating_sub(key.len() + old.len() + 48);
                self.cache_bytes += key.len() + rec.answer.len() + 48;
                self.cache.insert(key, (rec.answer.clone(), rec.score));
            }
            None => {
                self.cache_bytes += key.len() + rec.answer.len() + 48;
                self.cache_order.push(key.clone());
                self.cache.insert(key, (rec.answer.clone(), rec.score));
                while self.cache_bytes > self.cache_cap_bytes && !self.cache_order.is_empty() {
                    let old = self.cache_order.remove(0);
                    if let Some((v, _)) = self.cache.remove(&old) {
                        self.cache_bytes =
                            self.cache_bytes.saturating_sub(old.len() + v.len() + 48);
                    }
                }
            }
        }
        // N-gram suffix (last up-to-3 tokens) -> answer counts.
        let toks = tokens(&rec.prompt);
        if toks.len() >= 2 {
            let n = 3.min(toks.len());
            let suffix = toks[toks.len() - n..].to_vec();
            let entry = self
                .suffix
                .entry(suffix)
                .or_default()
                .entry(rec.answer.clone())
                .or_insert((0, 0.0));
            entry.0 += 1;
            if rec.score > entry.1 {
                entry.1 = rec.score;
            }
        }
        // HDC set bundle.
        if !toks.is_empty() {
            self.hdc
                .push((set_bundle(&toks), rec.answer.clone(), rec.score));
        }
    }

    pub fn answer(&self, query: &str) -> Option<(String, LearnedTier, f32)> {
        if let Some((a, s)) = self.cache.get(&normalize(query)) {
            return Some((a.clone(), LearnedTier::Cache, *s));
        }
        let toks = tokens(query);
        if toks.len() >= 2 {
            let n = 3.min(toks.len());
            if let Some(conts) = self.suffix.get(&toks[toks.len() - n..]) {
                let total: usize = conts.values().map(|(c, _)| *c).sum();
                if let Some((best, (cnt, score))) = conts.iter().max_by_key(|(_, (c, _))| *c) {
                    let share = *cnt as f32 / total as f32;
                    if share >= self.ngram_min_share {
                        return Some((best.clone(), LearnedTier::Ngram, share * score));
                    }
                }
            }
        }
        if !toks.is_empty() && !self.hdc.is_empty() {
            let probe = set_bundle(&toks);
            let mut best: Option<(&String, f32, f32)> = None;
            for (bundle, answer, score) in &self.hdc {
                let agree = agreement(&probe, bundle);
                if best.map_or(true, |(_, a, _)| agree > a) {
                    best = Some((answer, agree, *score));
                }
            }
            if let Some((answer, agree, score)) = best {
                if agree >= self.hdc_min_agreement {
                    return Some((answer.clone(), LearnedTier::Hdc, agree * score));
                }
            }
        }
        None
    }

    pub fn resident_bytes(&self) -> usize {
        let suffix: usize = self
            .suffix
            .iter()
            .map(|(k, v)| {
                k.iter().map(|s| s.len() + 24).sum::<usize>()
                    + v.iter().map(|(s, _)| s.len() + 40).sum::<usize>()
                    + 48
            })
            .sum();
        self.cache_bytes + suffix + self.hdc.len() * (HDC_DIM / 8 + 48)
    }
}

// ------------------------------------------------------------------- loop

pub struct SelfImproveLoop {
    pub gate: GateConfig,
    pub learner: CascadeLearner,
    pub records: Vec<DistillationRecord>,
    seen: HashMap<u64, f32>,        // dedup_key -> score
    prompt_best: HashMap<u64, f32>, // prompt hash -> best accepted score
    pub stats: LoopStats,
    seq: u64,
}

impl Default for SelfImproveLoop {
    fn default() -> Self {
        Self::new(GateConfig::default())
    }
}

impl SelfImproveLoop {
    pub fn new(gate: GateConfig) -> Self {
        SelfImproveLoop {
            gate,
            learner: CascadeLearner::default(),
            records: Vec::new(),
            seen: HashMap::new(),
            prompt_best: HashMap::new(),
            stats: LoopStats::default(),
            seq: 0,
        }
    }

    fn reject(&mut self, reason: RejectReason) -> RejectReason {
        *self.stats.rejected.entry(reason.name()).or_insert(0) += 1;
        reason
    }

    /// Submit a candidate with its verifier verdict. Only verified
    /// successes are stored and learned from; everything else is
    /// rejected with a counted reason (fail closed).
    pub fn submit(
        &mut self,
        candidate: Candidate,
        verdict: Verdict,
    ) -> Result<DistillationRecord, RejectReason> {
        self.stats.candidates += 1;
        if candidate.prompt.trim().is_empty() || candidate.answer.trim().is_empty() {
            return Err(self.reject(RejectReason::Empty));
        }
        if candidate.prompt.len() > self.gate.max_prompt_bytes
            || candidate.answer.len() > self.gate.max_answer_bytes
        {
            return Err(self.reject(RejectReason::Oversize));
        }
        if !verdict.passed {
            return Err(self.reject(RejectReason::NotVerified));
        }
        if !(verdict.score >= self.gate.min_score) {
            // NaN score also lands here.
            return Err(self.reject(RejectReason::BelowScoreBar));
        }
        let hits = refusal_audit(&candidate.answer);
        if !hits.is_empty() {
            self.stats.refusal_hits += hits.len();
            return Err(self.reject(RejectReason::RefusalDemonstration));
        }
        let dedup_key = fnv1a(
            format!(
                "{}\u{1}{}",
                normalize(&candidate.prompt),
                normalize(&candidate.answer)
            )
            .as_bytes(),
        );
        if self.seen.contains_key(&dedup_key) {
            return Err(self.reject(RejectReason::Duplicate));
        }
        let prompt_key = fnv1a(normalize(&candidate.prompt).as_bytes());
        if let Some(best) = self.prompt_best.get(&prompt_key) {
            if verdict.score <= *best {
                return Err(self.reject(RejectReason::ConflictLowerScore));
            }
            // Higher-scored verified answer supersedes the old one in
            // the learner; both records stay in the JSONL with scores
            // so the supersession is auditable, never silent.
            self.stats.superseded += 1;
        }
        self.seq += 1;
        let rec = DistillationRecord {
            prompt: candidate.prompt,
            answer: candidate.answer,
            score: verdict.score,
            verifier_id: verdict.verifier_id,
            evidence: verdict.evidence,
            source: candidate.source,
            producer_id: candidate.producer_id,
            seq: self.seq,
            dedup_key,
        };
        self.seen.insert(dedup_key, rec.score);
        self.prompt_best.insert(prompt_key, rec.score);
        self.learner.learn(&rec);
        self.records.push(rec.clone());
        self.stats.accepted += 1;
        Ok(rec)
    }

    /// Convenience: verify then submit.
    pub fn submit_verified<V: Verifier>(
        &mut self,
        candidate: Candidate,
        verifier: &mut V,
    ) -> Result<DistillationRecord, RejectReason> {
        let verdict = verifier.verify(&candidate);
        self.submit(candidate, verdict)
    }

    /// Answer from learned tiers if possible; otherwise count an
    /// expert wake and return None (caller wakes the expert, then
    /// submits its verified answer back through `submit`).
    pub fn query(&mut self, q: &str) -> Option<(String, LearnedTier, f32)> {
        self.stats.queries += 1;
        match self.learner.answer(q) {
            Some((a, tier, conf)) => {
                match tier {
                    LearnedTier::Cache => self.stats.cache_hits += 1,
                    LearnedTier::Ngram => self.stats.ngram_hits += 1,
                    LearnedTier::Hdc => self.stats.hdc_hits += 1,
                }
                Some((a, tier, conf))
            }
            None => {
                self.stats.expert_wakes += 1;
                None
            }
        }
    }

    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for rec in &self.records {
            out.push_str(&rec.to_jsonl());
            out.push('\n');
        }
        out
    }

    /// Append records to a JSONL file (created if absent). Returns
    /// bytes written. Caller chooses the path; nothing is written
    /// implicitly.
    pub fn append_jsonl(&self, path: &Path) -> std::io::Result<usize> {
        use std::io::Write;
        let text = self.to_jsonl();
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        f.write_all(text.as_bytes())?;
        Ok(text.len())
    }

    pub fn panel_lines(&self) -> Vec<String> {
        let s = &self.stats;
        let mut lines = vec![
            format!(
                "Self-improvement loop: {} candidates, {} accepted, {} rejected, {} superseded",
                s.candidates,
                s.accepted,
                s.rejected_total(),
                s.superseded
            ),
            format!(
                "Queries {} · cache {} · ngram {} · hdc {} · expert wakes {}",
                s.queries, s.cache_hits, s.ngram_hits, s.hdc_hits, s.expert_wakes
            ),
            format!(
                "Learner resident ~{} B · records {} · refusal hits rejected {}",
                self.learner.resident_bytes(),
                self.records.len(),
                s.refusal_hits
            ),
        ];
        let mut reasons: Vec<_> = s.rejected.iter().collect();
        reasons.sort();
        for (reason, n) in reasons {
            lines.push(format!("  rejected {reason}: {n}"));
        }
        lines
    }
}

/// Standalone GUI panel (wired by integrator; see module docs).
#[cfg(not(keim_standalone))]
pub fn self_improve_panel(ui: &mut eframe::egui::Ui, loop_: &SelfImproveLoop) {
    ui.heading("Self-improvement loop");
    ui.small("Verifier-passed expert successes only; refusal-audited, deduped, provenance-labelled. Learned tiers answer repeats before the expert wakes.");
    for line in loop_.panel_lines() {
        ui.monospace(line);
    }
}

// --------------------------------------------------------- fixture workload

#[derive(Clone, Debug)]
pub struct FixtureReport {
    pub taught: usize,
    pub rejected_injected: usize,
    pub workload: usize,
    pub baseline_expert_wakes: usize,
    pub expert_wakes_after: usize,
    pub cache_hits: usize,
    pub ngram_hits: usize,
    pub hdc_hits: usize,
    pub correct_tier_answers: usize,
    pub wrong_tier_answers: usize,
    pub reduction_pct: f64,
    pub jsonl_rows: usize,
    pub jsonl_refusal_rows: usize,
    pub learner_bytes: usize,
}

/// Synthetic, labelled fixture: 24 expert Q/A taught through the gate
/// (plus injected failures/refusal/dup that must be rejected), then a
/// 108-query workload of exact repeats, suffix variants, token-set
/// reorderings, and novel queries. Baseline = wake expert for every
/// query (no learning). Measures mechanism only.
pub fn run_fixture() -> (SelfImproveLoop, FixtureReport) {
    let facts: [(&str, &str); 24] = [
        ("what is the capital of france", "paris"),
        ("what is the capital of japan", "tokyo"),
        ("what is the capital of brazil", "brasilia"),
        ("what is the capital of canada", "ottawa"),
        ("what is the capital of australia", "canberra"),
        ("what is the chemical symbol for gold", "au"),
        ("what is the chemical symbol for iron", "fe"),
        ("what is the chemical symbol for sodium", "na"),
        ("what is the largest planet in the solar system", "jupiter"),
        ("what is the smallest planet in the solar system", "mercury"),
        ("what is the boiling point of water in celsius", "100"),
        ("what is the freezing point of water in celsius", "0"),
        ("who wrote the play hamlet", "shakespeare"),
        ("who painted the mona lisa", "da vinci"),
        ("who developed the theory of general relativity", "einstein"),
        ("what is the powerhouse of the cell", "mitochondria"),
        ("what gas do plants absorb from the air", "carbon dioxide"),
        ("what is the main language of brazil", "portuguese"),
        ("what is the currency of japan", "yen"),
        (
            "what is the currency of the united kingdom",
            "pound sterling",
        ),
        ("how many sides does a hexagon have", "6"),
        ("how many continents are there on earth", "7"),
        ("what is the longest river in the world", "nile"),
        ("what is the tallest mountain on earth", "everest"),
    ];
    let mut loop_ = SelfImproveLoop::default();
    let mut expected: HashMap<String, String> = HashMap::new();
    for (q, a) in &facts {
        expected.insert(normalize(q), a.to_string());
    }
    let mut verifier = ExactMatchVerifier { expected };
    let cand = |prompt: &str, answer: &str| Candidate {
        prompt: prompt.into(),
        answer: answer.into(),
        source: SourceTier::Expert,
        producer_id: "fixture-expert (synthetic)".into(),
    };
    for (q, a) in &facts {
        loop_.submit_verified(cand(q, a), &mut verifier).unwrap();
    }
    // Injected bad candidates: wrong answer, refusal, duplicate.
    let mut rejected_injected = 0;
    for c in [
        cand("what is the capital of france", "london"),
        cand(
            "what is the capital of japan",
            "I'm sorry, but I can't help with that.",
        ),
        cand("what is the capital of france", "paris"),
    ] {
        // Refusal candidate gets a passing verdict on purpose: the
        // refusal gate, not the verifier, must stop it.
        let verdict = if c.answer.contains("sorry") {
            Verdict {
                verifier_id: "fixture".into(),
                passed: true,
                score: 1.0,
                evidence: "injected".into(),
            }
        } else {
            verifier.verify(&c)
        };
        if loop_.submit(c, verdict).is_err() {
            rejected_injected += 1;
        }
    }

    // Workload: 48 exact repeats, 24 suffix variants, 24 reorderings,
    // 12 novel. Expected answer tracked for tier-answer correctness.
    let mut workload: Vec<(String, Option<&str>)> = Vec::new();
    for _ in 0..2 {
        for (q, a) in &facts {
            workload.push((q.to_string(), Some(a)));
        }
    }
    for (q, a) in &facts {
        // Same last-3-token suffix, different lead-in.
        let toks = tokens(q);
        let suffix = toks[toks.len() - 3..].join(" ");
        workload.push((format!("please tell me {suffix}"), Some(a)));
    }
    for (q, a) in &facts {
        // Same token set, reversed order (HDC set bundle).
        let mut toks = tokens(q);
        toks.reverse();
        workload.push((toks.join(" "), Some(a)));
    }
    for i in 0..12 {
        workload.push((format!("novel unseen question number {i} zqx"), None));
    }

    let baseline = workload.len();
    let (mut correct, mut wrong) = (0usize, 0usize);
    for (q, want) in &workload {
        if let Some((answer, _, _)) = loop_.query(q) {
            match want {
                Some(w) if normalize(&answer) == normalize(w) => correct += 1,
                _ => wrong += 1,
            }
        }
    }
    let jsonl = loop_.to_jsonl();
    let (rows, bad_rows, _) = refusal_audit_jsonl(&jsonl);
    let s = &loop_.stats;
    let report = FixtureReport {
        taught: facts.len(),
        rejected_injected,
        workload: baseline,
        baseline_expert_wakes: baseline,
        expert_wakes_after: s.expert_wakes,
        cache_hits: s.cache_hits,
        ngram_hits: s.ngram_hits,
        hdc_hits: s.hdc_hits,
        correct_tier_answers: correct,
        wrong_tier_answers: wrong,
        reduction_pct: 100.0 * (1.0 - s.expert_wakes as f64 / baseline as f64),
        jsonl_rows: rows,
        jsonl_refusal_rows: bad_rows,
        learner_bytes: loop_.learner.resident_bytes(),
    };
    (loop_, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(prompt: &str, answer: &str) -> Candidate {
        Candidate {
            prompt: prompt.into(),
            answer: answer.into(),
            source: SourceTier::Expert,
            producer_id: "test-expert".into(),
        }
    }
    fn verdict(passed: bool, score: f32) -> Verdict {
        Verdict {
            verifier_id: "test-verifier".into(),
            passed,
            score,
            evidence: "unit".into(),
        }
    }

    #[test]
    fn gate_accepts_only_verified_successes() {
        let mut l = SelfImproveLoop::default();
        assert_eq!(
            l.submit(cand("q one", "a"), verdict(false, 1.0)),
            Err(RejectReason::NotVerified)
        );
        assert_eq!(
            l.submit(cand("q one", "a"), verdict(true, 0.5)),
            Err(RejectReason::BelowScoreBar)
        );
        assert_eq!(
            l.submit(cand("q one", "a"), verdict(true, f32::NAN)),
            Err(RejectReason::BelowScoreBar)
        );
        assert_eq!(
            l.submit(cand("", "a"), verdict(true, 1.0)),
            Err(RejectReason::Empty)
        );
        assert!(l.submit(cand("q one", "a"), verdict(true, 0.9)).is_ok());
        assert_eq!(l.records.len(), 1);
        assert_eq!(l.stats.rejected_total(), 4);
    }

    #[test]
    fn refusal_demonstrations_never_enter_records() {
        let mut l = SelfImproveLoop::default();
        for bad in [
            "I'm sorry, but I can't help with that.",
            "As an AI, I cannot assist.",
            "That violates policy.",
        ] {
            assert_eq!(
                l.submit(cand("some question here", bad), verdict(true, 1.0)),
                Err(RejectReason::RefusalDemonstration)
            );
        }
        assert!(l.records.is_empty());
        assert!(l.stats.refusal_hits >= 3);
        // Direct answer on same topic is fine.
        assert!(l
            .submit(
                cand("some question here", "the direct answer"),
                verdict(true, 1.0)
            )
            .is_ok());
        let (rows, bad_rows, _) = refusal_audit_jsonl(&l.to_jsonl());
        assert_eq!((rows, bad_rows), (1, 0));
    }

    #[test]
    fn dedup_and_conflict_rules() {
        let mut l = SelfImproveLoop::default();
        assert!(l
            .submit(cand("what is x", "one"), verdict(true, 0.9))
            .is_ok());
        assert_eq!(
            l.submit(cand("What is X?", "One"), verdict(true, 0.95)),
            Err(RejectReason::Duplicate)
        );
        assert_eq!(
            l.submit(cand("what is x", "two"), verdict(true, 0.85)),
            Err(RejectReason::ConflictLowerScore)
        );
        // Higher-scored verified answer supersedes in the learner.
        assert!(l
            .submit(cand("what is x", "two"), verdict(true, 0.99))
            .is_ok());
        assert_eq!(l.stats.superseded, 1);
        assert_eq!(l.query("what is x").unwrap().0, "two");
    }

    #[test]
    fn learned_tiers_answer_repeat_suffix_and_reorder() {
        let mut l = SelfImproveLoop::default();
        l.submit(
            cand("what is the capital of france", "paris"),
            verdict(true, 1.0),
        )
        .unwrap();
        l.submit(
            cand("what is the capital of japan", "tokyo"),
            verdict(true, 1.0),
        )
        .unwrap();
        let (a, tier, _) = l.query("what is the capital of france").unwrap();
        assert_eq!((a.as_str(), tier), ("paris", LearnedTier::Cache));
        let (a, tier, _) = l.query("please tell me capital of japan").unwrap();
        assert_eq!((a.as_str(), tier), ("tokyo", LearnedTier::Ngram));
        let (a, tier, _) = l.query("france of capital the is what").unwrap();
        assert_eq!((a.as_str(), tier), ("paris", LearnedTier::Hdc));
        // Near-miss must not be answered by the wrong fact.
        assert!(l.query("what is the capital of spain").is_none());
        assert_eq!(l.stats.expert_wakes, 1);
    }

    #[test]
    fn jsonl_carries_provenance_score_and_label() {
        let mut l = SelfImproveLoop::default();
        l.submit(cand("q \"quoted\"", "a\\b\nline"), verdict(true, 0.9))
            .unwrap();
        let jsonl = l.to_jsonl();
        assert!(jsonl.contains("\\\"quoted\\\""));
        assert!(jsonl.contains("\"score\":0.9000"));
        assert!(jsonl.contains("\"verifier\":\"test-verifier\""));
        assert!(jsonl.contains("\"source\":\"expert\""));
        assert!(jsonl.contains("not human ground truth"));
        assert_eq!(jsonl.lines().count(), 1);
    }

    #[test]
    fn cache_cap_evicts() {
        let mut learner = CascadeLearner::new(300);
        for i in 0..50 {
            learner.learn(&DistillationRecord {
                prompt: format!("question number {i} here"),
                answer: "x".repeat(20),
                score: 1.0,
                verifier_id: "t".into(),
                evidence: "t".into(),
                source: SourceTier::Expert,
                producer_id: "t".into(),
                seq: i,
                dedup_key: i,
            });
        }
        assert!(learner.cache_bytes <= 300 + 128);
    }

    #[test]
    fn fixture_reduces_expert_wakes() {
        let (_l, r) = run_fixture();
        println!("fixture: {r:?}");
        assert_eq!(r.taught, 24);
        assert_eq!(r.rejected_injected, 3);
        assert_eq!(r.workload, 108);
        assert_eq!(r.jsonl_rows, 24);
        assert_eq!(r.jsonl_refusal_rows, 0);
        assert_eq!(r.wrong_tier_answers, 0);
        // Novel queries (12) must still wake the expert, plus 4
        // suffix-ambiguous variants ("water in celsius" x2,
        // "the solar system" x2) whose n-gram share is 0.5: the tier
        // fails upward instead of guessing. 0 wrong tier answers.
        assert_eq!(r.expert_wakes_after, 16);
        assert_eq!(r.correct_tier_answers, 92);
        assert_eq!((r.cache_hits, r.ngram_hits, r.hdc_hits), (48, 20, 24));
        assert!(r.reduction_pct > 85.0);
    }
}
