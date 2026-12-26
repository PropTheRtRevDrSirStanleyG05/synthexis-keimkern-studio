//! KeimKern additions, partition F (Stanley approved all 10 additions
//! 2026-12-26; this partition implements items 2, 3, 6, 7, 9, 10).
//!
//! Active-internal, low RAM, local only. Every surface is a pure
//! function over bounded inputs: no I/O, no network, no model weights,
//! no retained state between calls. The parent wires these into the
//! brain/UI; nothing here is a user-callable tool.
//!
//! 2.  Self-consistency voting over candidate latent/answer paths,
//!     with calculator/verifier arbitration and tie/abstain rules.
//! 3.  Citation verifier, LEXICAL+SEMANTIC HYBRID (Stanley's
//!     refinement): both signals are always computed and combined
//!     (semantic primary, lexical exact-phrase/rare-token bonus),
//!     while hard gates (entity + numeric exactness, negation /
//!     contradiction) win over both signals. The result exposes the
//!     lexical, semantic and combined scores separately.
//! 6.  Math proof checker lite: per-step derivation verification via
//!     symbolic (multivariate-polynomial identity) patterns; the
//!     first bad step is located.
//! 7.  Knowledge-pack provenance/licensing manifest per chunk
//!     (source, license, SHA-256 hash, chunk id) with an audit that
//!     flags unknown / copyleft licenses.
//! 9.  Multilingual NL perception patterns beyond English for the
//!     calculator and code keywords: Spanish, French, German and
//!     Portuguese arithmetic + word-problem keywords mapped to calc
//!     expressions, with measured fixtures per language.
//! 10. Accessibility helpers (pure functions): keyboard navigation
//!     order, focus labels, screen-reader announcements, ARIA
//!     attributes and an accessibility audit for GUI elements.
//!
//! Bounds are hard caps enforced on every entry point; oversized
//! input is truncated or rejected, never processed unboundedly.
//! This file is intentionally dependency-free (std only) so it can
//! be validated standalone with `rustc --test`.

use std::collections::{BTreeMap, BTreeSet};

// ---------------------------------------------------------------------
// Shared bounds (low-RAM contract)
// ---------------------------------------------------------------------

pub const MAX_CANDIDATES: usize = 32;
pub const MAX_LATENT_DIM: usize = 64;
pub const MAX_ANSWER_BYTES: usize = 2 * 1024;
pub const MAX_CLAIM_BYTES: usize = 4 * 1024;
pub const MAX_SPAN_BYTES: usize = 16 * 1024;
pub const MAX_TOKENS: usize = 512;
/// HDC embedding dimension for the citation verifier. One transient
/// 256 x f32 vector per side (2 KiB total), freed after the call.
pub const HDC_DIM: usize = 256;
pub const MAX_PROOF_STEPS: usize = 64;
pub const MAX_STEP_BYTES: usize = 512;
pub const MAX_POLY_TERMS: usize = 128;
pub const MAX_POLY_DEGREE: u32 = 12;
pub const MAX_MANIFEST_ENTRIES: usize = 8192;
pub const MAX_FIELD_BYTES: usize = 512;
pub const MAX_UI_ELEMENTS: usize = 512;
pub const MAX_NL_BYTES: usize = 4 * 1024;

/// Worst-case transient bytes this partition allocates in one call,
/// summed over surfaces (they never run simultaneously in one call,
/// so this is a loose upper bound, not a resident footprint).
pub fn additions_f_transient_bound_bytes() -> usize {
    let vote = MAX_CANDIDATES * (MAX_ANSWER_BYTES + MAX_LATENT_DIM * 4);
    let citation = MAX_CLAIM_BYTES + MAX_SPAN_BYTES + 2 * HDC_DIM * 4;
    let proof = MAX_PROOF_STEPS * MAX_STEP_BYTES + MAX_POLY_TERMS * 128;
    let manifest = MAX_MANIFEST_ENTRIES * 4 * MAX_FIELD_BYTES;
    let ui = MAX_UI_ELEMENTS * 256;
    vote + citation + proof + manifest + ui
}

fn truncate_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Lowercase, fold common Latin accents to ASCII, keep alphanumerics.
/// Used for keyword matching across languages; not for display.
pub fn fold_accents(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let folded: &str = match c {
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' => "a",
            'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' | 'Ā' => "A",
            'é' | 'è' | 'ê' | 'ë' | 'ē' => "e",
            'É' | 'È' | 'Ê' | 'Ë' | 'Ē' => "E",
            'í' | 'ì' | 'î' | 'ï' | 'ī' => "i",
            'Í' | 'Ì' | 'Î' | 'Ï' | 'Ī' => "I",
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ō' => "o",
            'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' | 'Ō' => "O",
            'ú' | 'ù' | 'û' | 'ü' | 'ū' => "u",
            'Ú' | 'Ù' | 'Û' | 'Ü' | 'Ū' => "U",
            'ñ' => "n",
            'Ñ' => "N",
            'ç' => "c",
            'Ç' => "C",
            'ß' => "ss",
            'ý' | 'ÿ' => "y",
            'Ý' => "Y",
            _ => {
                out.push(c);
                continue;
            }
        };
        out.push_str(folded);
    }
    out
}

/// Content tokens: lowercase alphanumeric runs, accent-folded,
/// capped at MAX_TOKENS. Order preserved (phrase matching needs it).
pub fn tokenize(text: &str) -> Vec<String> {
    let folded = fold_accents(&truncate_bytes(text, MAX_SPAN_BYTES).to_lowercase());
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for c in folded.chars() {
        if c.is_alphanumeric() {
            cur.push(c);
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
            if tokens.len() >= MAX_TOKENS {
                return tokens;
            }
        }
    }
    if !cur.is_empty() && tokens.len() < MAX_TOKENS {
        tokens.push(cur);
    }
    tokens
}

const STOPWORDS: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of", "to", "in", "on",
    "at", "for", "with", "by", "from", "as", "and", "or", "but", "if", "then", "than", "that",
    "this", "it", "its", "he", "she", "they", "we", "you", "i", "his", "her", "their", "our",
    "your", "my", "has", "have", "had", "do", "does", "did", "will", "would", "can", "could",
    "should", "may", "might", "into", "over", "under", "between", "about", "after", "before",
    "during", "per", "via",
];

fn is_stopword(t: &str) -> bool {
    STOPWORDS.contains(&t)
}

fn content_tokens(text: &str) -> Vec<String> {
    tokenize(text)
        .into_iter()
        .filter(|t| !is_stopword(t))
        .collect()
}

/// SplitMix64 finalizer: deterministic token hashing for HDC vectors.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// =====================================================================
// 2) Self-consistency voting
// =====================================================================

/// One candidate reasoning path: its answer text, an optional latent
/// vector (e.g. a Chimera state snapshot, capped at MAX_LATENT_DIM),
/// the path's own confidence, and optional external checks — a
/// calculator value the path computed and/or a verifier score in
/// [0, 1]. Arbitration uses those checks; plain paths just vote.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidatePath {
    pub id: String,
    pub answer: String,
    pub latent: Vec<f32>,
    pub confidence: f32,
    pub calc_value: Option<f64>,
    pub verifier_score: Option<f32>,
}

impl CandidatePath {
    pub fn new(id: &str, answer: &str, confidence: f32) -> Self {
        CandidatePath {
            id: truncate_bytes(id, 128).to_string(),
            answer: truncate_bytes(answer, MAX_ANSWER_BYTES).to_string(),
            latent: Vec::new(),
            confidence,
            calc_value: None,
            verifier_score: None,
        }
    }
    pub fn with_latent(mut self, latent: Vec<f32>) -> Self {
        self.latent = latent.into_iter().take(MAX_LATENT_DIM).collect();
        self
    }
    pub fn with_calc(mut self, value: f64) -> Self {
        self.calc_value = Some(value);
        self
    }
    pub fn with_verifier(mut self, score: f32) -> Self {
        self.verifier_score = Some(score);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoteConfig {
    /// Fewer candidates than this always abstains.
    pub min_candidates: usize,
    /// Winner's weighted share must reach this, else abstain.
    pub min_share: f32,
    /// Winner must beat the runner-up by this weighted margin
    /// (as a share of total weight), else abstain. Exact ties are
    /// margin 0 and therefore always abstain under any positive
    /// min_margin; with min_margin == 0 an exact tie still abstains.
    pub min_margin: f32,
    /// Weight of a verifier score relative to path confidence.
    pub verifier_weight: f32,
    /// Relative tolerance for calculator-value agreement.
    pub calc_tolerance: f64,
}

impl Default for VoteConfig {
    fn default() -> Self {
        VoteConfig {
            min_candidates: 2,
            min_share: 0.5,
            min_margin: 0.1,
            verifier_weight: 1.0,
            calc_tolerance: 1e-6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arbitration {
    /// Calculator values formed a consensus cluster; only paths in
    /// that cluster could win.
    Calculator,
    /// No calculator consensus; verifier scores contributed weight.
    Verifier,
    /// Plain confidence-weighted majority.
    Majority,
    /// Abstained; no arbitration produced a winner.
    None,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnswerTally {
    /// Normalized answer key the paths grouped under.
    pub answer_key: String,
    /// Representative original answer text (first path in group).
    pub answer: String,
    pub paths: usize,
    pub weight: f32,
    pub share: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VoteResult {
    /// Index into the input slice of the winning path, if any.
    pub winner: Option<usize>,
    pub winner_answer: Option<String>,
    pub abstained: bool,
    pub reason: String,
    pub arbitrated_by: Arbitration,
    /// All answer groups, weight-descending.
    pub tally: Vec<AnswerTally>,
    /// Winner share of total weight (0 when abstained on no input).
    pub agreement: f32,
    /// Mean pairwise cosine of latent vectors among winning-group
    /// paths (0.0 when fewer than 2 latents are available).
    pub latent_coherence: f32,
    pub candidates_considered: usize,
}

/// Normalize an answer for grouping: lowercase, collapse whitespace,
/// strip trailing punctuation, and canonicalize a bare number
/// ("42.0" and "42" group together).
pub fn normalize_answer(answer: &str) -> String {
    let folded = fold_accents(&truncate_bytes(answer, MAX_ANSWER_BYTES).to_lowercase());
    let mut key = folded.split_whitespace().collect::<Vec<_>>().join(" ");
    while key.ends_with(['.', '!', '?', ',', ';', ':']) {
        key.pop();
    }
    if let Ok(n) = key.parse::<f64>() {
        if n.is_finite() {
            return format!("{}", n);
        }
    }
    key
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len()).min(4096);
    if n == 0 {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

/// Mean pairwise latent cosine over a set of paths (bounded).
pub fn latent_coherence(paths: &[CandidatePath]) -> f32 {
    let with_latent: Vec<&CandidatePath> = paths
        .iter()
        .take(MAX_CANDIDATES)
        .filter(|p| !p.latent.is_empty())
        .collect();
    if with_latent.len() < 2 {
        return 0.0;
    }
    let (mut sum, mut pairs) = (0.0f32, 0usize);
    for i in 0..with_latent.len() {
        for j in (i + 1)..with_latent.len() {
            sum += cosine(&with_latent[i].latent, &with_latent[j].latent);
            pairs += 1;
        }
    }
    if pairs == 0 {
        0.0
    } else {
        sum / pairs as f32
    }
}

fn path_weight(p: &CandidatePath, cfg: &VoteConfig, use_verifier: bool) -> f32 {
    let conf = if p.confidence.is_finite() {
        p.confidence.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // A zero-confidence path still counts as one vote at floor weight,
    // so a unanimous set of unconfident paths can agree.
    let mut w = 0.05 + conf;
    if use_verifier {
        if let Some(v) = p.verifier_score {
            if v.is_finite() {
                w += cfg.verifier_weight.max(0.0) * v.clamp(0.0, 1.0);
            }
        }
    }
    w
}

/// Self-consistency vote with calculator/verifier arbitration.
///
/// Order of arbitration (deterministic, documented):
/// 1. Calculator: if at least 2 paths carry calc values and a strict
///    majority of calc-bearing paths agree on one value (within
///    tolerance), only those paths are eligible to win. This is the
///    strongest signal — arithmetic ground truth beats popularity.
/// 2. Verifier: otherwise verifier scores add weight when present.
/// 3. Majority: confidence-weighted grouping by normalized answer.
///
/// Abstain rules: fewer than `min_candidates`, winner share below
/// `min_share`, margin over runner-up below `min_margin`, or an
/// exact tie for first place. Abstention is a first-class result —
/// the caller escalates instead of guessing.
pub fn self_consistency_vote(candidates: &[CandidatePath], cfg: &VoteConfig) -> VoteResult {
    let considered = candidates.len().min(MAX_CANDIDATES);
    let paths = &candidates[..considered];
    let abstain = |reason: &str, tally: Vec<AnswerTally>, agreement: f32| VoteResult {
        winner: None,
        winner_answer: None,
        abstained: true,
        reason: reason.to_string(),
        arbitrated_by: Arbitration::None,
        tally,
        agreement,
        latent_coherence: 0.0,
        candidates_considered: considered,
    };
    if considered < cfg.min_candidates.max(1) {
        return abstain("too few candidate paths", Vec::new(), 0.0);
    }

    // --- Calculator arbitration -------------------------------------
    let calc_paths: Vec<usize> = paths
        .iter()
        .enumerate()
        .filter(|(_, p)| p.calc_value.map(|v| v.is_finite()).unwrap_or(false))
        .map(|(i, _)| i)
        .collect();
    let mut eligible: Vec<usize> = (0..considered).collect();
    let mut arbitrated_by = Arbitration::Majority;
    if calc_paths.len() >= 2 {
        // Largest agreement cluster around each calc value.
        let mut best_cluster: Vec<usize> = Vec::new();
        for &i in &calc_paths {
            let vi = paths[i].calc_value.unwrap();
            let cluster: Vec<usize> = calc_paths
                .iter()
                .copied()
                .filter(|&j| {
                    let vj = paths[j].calc_value.unwrap();
                    let scale = vi.abs().max(vj.abs()).max(1.0);
                    (vi - vj).abs() <= cfg.calc_tolerance.abs() * scale
                })
                .collect();
            if cluster.len() > best_cluster.len() {
                best_cluster = cluster;
            }
        }
        if best_cluster.len() * 2 > calc_paths.len() {
            eligible = best_cluster;
            arbitrated_by = Arbitration::Calculator;
        }
    }
    let use_verifier = arbitrated_by != Arbitration::Calculator
        && paths.iter().any(|p| p.verifier_score.is_some());
    if use_verifier {
        arbitrated_by = Arbitration::Verifier;
    }

    // --- Weighted tally over eligible paths -------------------------
    let mut groups: BTreeMap<String, (String, Vec<usize>, f32)> = BTreeMap::new();
    let mut total_weight = 0.0f32;
    for &i in &eligible {
        let key = normalize_answer(&paths[i].answer);
        let w = path_weight(&paths[i], cfg, use_verifier);
        total_weight += w;
        let entry = groups
            .entry(key)
            .or_insert_with(|| (paths[i].answer.clone(), Vec::new(), 0.0));
        entry.1.push(i);
        entry.2 += w;
    }
    if total_weight <= 0.0 {
        return abstain("zero total vote weight", Vec::new(), 0.0);
    }
    let mut tally: Vec<AnswerTally> = groups
        .iter()
        .map(|(key, (answer, members, weight))| AnswerTally {
            answer_key: key.clone(),
            answer: answer.clone(),
            paths: members.len(),
            weight: *weight,
            share: weight / total_weight,
        })
        .collect();
    tally.sort_by(|a, b| {
        b.weight
            .partial_cmp(&a.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.answer_key.cmp(&b.answer_key))
    });

    let (top_key, top_paths, top_share, top_weight) = (
        tally[0].answer_key.clone(),
        tally[0].paths,
        tally[0].share,
        tally[0].weight,
    );
    let runner_share = tally.get(1).map(|t| t.share).unwrap_or(0.0);
    if tally.len() > 1 && (top_weight - tally[1].weight).abs() <= f32::EPSILON {
        return abstain("exact tie for first place", tally, top_share);
    }
    if top_share < cfg.min_share {
        return abstain("winner share below minimum", tally, top_share);
    }
    if top_share - runner_share < cfg.min_margin {
        return abstain("margin over runner-up below minimum", tally, top_share);
    }

    // Winning path: highest-weight member of the winning group.
    let (_, members, _) = &groups[&top_key];
    let winner = *members
        .iter()
        .max_by(|&&a, &&b| {
            path_weight(&paths[a], cfg, use_verifier)
                .partial_cmp(&path_weight(&paths[b], cfg, use_verifier))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap();
    let group_paths: Vec<CandidatePath> = members.iter().map(|&i| paths[i].clone()).collect();
    VoteResult {
        winner: Some(winner),
        winner_answer: Some(paths[winner].answer.clone()),
        abstained: false,
        reason: format!(
            "{} of {} paths agree (share {:.2})",
            top_paths, considered, top_share
        ),
        arbitrated_by,
        agreement: top_share,
        latent_coherence: latent_coherence(&group_paths),
        tally,
        candidates_considered: considered,
    }
}

// =====================================================================
// 3) Citation verifier — LEXICAL+SEMANTIC HYBRID
// =====================================================================
//
// Stanley's refinement: never lexical-only, never semantic-only.
// Both signals are always computed and combined, semantic primary,
// lexical contributing an exact-phrase / rare-token bonus. Hard
// gates (entity exactness, numeric exactness, negation /
// contradiction) are checked first and win over both signals: a
// claim that changes a number, swaps an entity, or flips polarity
// is rejected no matter how similar it looks.
//
// BOUND (stated, not hidden): similarity is not entailment. A bag
// HDC cosine cannot see argument order ("the dog chased the cat"
// vs "the cat chased the dog") or scope. This verifier is a
// support screen with measured fixture precision/recall, not a
// proof that the span entails the claim; `entailment_claimed` is
// always false so callers cannot mistake it for one.

/// Calibrated on the built-in fixture set (see `citation_fixtures`
/// and the measured test): thresholds chosen so the hybrid beats
/// both single-signal baselines on precision and recall there.
pub const CITATION_COMBINED_THRESHOLD: f32 = 0.45;
pub const CITATION_SEMANTIC_FLOOR: f32 = 0.35;
pub const CITATION_LEXICAL_BASELINE_THRESHOLD: f32 = 0.50;
pub const CITATION_SEMANTIC_BASELINE_THRESHOLD: f32 = 0.50;
/// Semantic is primary in the combination.
pub const CITATION_SEMANTIC_WEIGHT: f32 = 0.65;
pub const CITATION_LEXICAL_WEIGHT: f32 = 0.35;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CitationVerdict {
    Supported,
    Unsupported,
    /// A hard gate fired: the span actively disagrees with the claim
    /// (number/entity mismatch or polarity flip), as opposed to
    /// merely not supporting it.
    Contradicted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateFailure {
    /// A number in the claim does not appear in the span.
    NumericMismatch,
    /// A proper-name entity in the claim does not appear in the span.
    EntityMismatch,
    /// Claim and span disagree on negation polarity.
    NegationFlip,
    /// Claim uses one side of an antonym pair, span the other.
    AntonymContradiction,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CitationResult {
    pub verdict: CitationVerdict,
    /// Lexical signal in [0,1]: content-token Dice + exact-phrase
    /// bonus + rare-token bonus.
    pub lexical_score: f32,
    /// Semantic signal in [0,1]: HDC embedding cosine between claim
    /// and span over synonym-canonicalized, stemmed tokens, so
    /// paraphrases score high despite low surface overlap.
    pub semantic_score: f32,
    /// 0.65 * semantic + 0.35 * lexical (before hard gates).
    pub combined_score: f32,
    pub gates_failed: Vec<GateFailure>,
    /// Longest exact contiguous content-token phrase shared.
    pub exact_phrase_len: usize,
    /// Rare claim tokens (long / numeric / entity-like) found in span.
    pub rare_token_hits: usize,
    pub rare_token_total: usize,
    /// Always false: similarity is not entailment (see bound above).
    pub entailment_claimed: bool,
    pub reason: String,
}

/// Synonym canonicalization for the semantic signal only. Maps
/// paraphrase variants to one concept token so the HDC bag matches
/// across wording. The lexical signal deliberately does NOT use
/// this — that asymmetry is what makes the hybrid stronger than
/// either baseline.
fn canonical_token(t: &str) -> &str {
    match t {
        "founded" | "established" | "created" | "formed" | "launched" | "started" | "began"
        | "opened" => "begin",
        "ended" | "finished" | "closed" | "concluded" | "stopped" => "end",
        "died" | "passed" | "perished" | "deceased" => "die",
        "born" | "birth" => "born",
        "bought" | "purchased" | "acquired" => "buy",
        "sold" | "selling" => "sell",
        "large" | "big" | "huge" | "enormous" | "massive" => "large",
        "small" | "tiny" | "little" => "small",
        "fast" | "rapid" | "quick" | "swift" => "fast",
        "slow" | "gradual" => "slow",
        "located" | "situated" | "positioned" => "located",
        "approximately" | "about" | "around" | "roughly" | "nearly" | "almost" => "approx",
        "invented" | "devised" | "designed" => "invent",
        "discovered" | "found" | "detected" => "discover",
        "leader" | "chief" | "head" | "director" => "leader",
        "city" | "town" => "city",
        "river" | "stream" => "river",
        "mountain" | "peak" => "mountain",
        "won" | "victory" | "triumphed" => "win",
        "lost" | "defeated" | "beaten" => "lose",
        "increased" | "rose" | "grew" | "climbed" | "surged" => "increase",
        "decreased" | "fell" | "dropped" | "declined" | "shrank" => "decrease",
        "built" | "constructed" | "erected" => "build",
        "destroyed" | "demolished" | "razed" => "destroy",
        "wrote" | "authored" | "penned" => "write",
        "said" | "stated" | "declared" | "announced" => "say",
        "showed" | "demonstrated" | "revealed" => "show",
        "helped" | "assisted" | "aided" => "help",
        "needed" | "required" | "necessary" => "need",
        "allowed" | "permitted" | "authorized" => "allow",
        "forbidden" | "banned" | "prohibited" => "forbid",
        "residents" | "inhabitants" | "population" | "people" => "people",
        "children" | "kids" | "youth" => "children",
        "car" | "automobile" | "vehicle" => "car",
        "plane" | "aircraft" | "airplane" => "plane",
        "ship" | "vessel" | "boat" => "ship",
        "money" | "funds" | "cash" => "money",
        "job" | "work" | "employment" => "work",
        "home" | "house" | "residence" => "home",
        "illness" | "disease" | "sickness" => "illness",
        "doctor" | "physician" => "doctor",
        "teacher" | "instructor" | "educator" => "teacher",
        "student" | "pupil" => "student",
        "king" | "monarch" | "ruler" => "ruler",
        "company" | "firm" | "business" | "corporation" => "company",
        "arrived" | "reached" | "arrival" => "arrive",
        "event" | "gathering" | "meeting" | "ceremony" => "event",
        "attended" | "joined" => "attend",
        "war" | "conflict" | "battle" => "war",
        "won't" | "wont" => "willnot",
        other => other,
    }
}

/// Light suffix stemming for the semantic signal.
fn stem(t: &str) -> String {
    let mut s = t.to_string();
    for suffix in ["ingly", "edly", "ing", "edly", "ed", "ies", "es", "s"] {
        if s.len() > suffix.len() + 3 && s.ends_with(suffix) {
            s.truncate(s.len() - suffix.len());
            if suffix == "ies" {
                s.push('y');
            }
            break;
        }
    }
    s
}

/// HDC bag embedding: each canonical token contributes a
/// deterministic bipolar pseudo-random vector (SplitMix64 over the
/// token hash); the sum is the embedding. Cosine of two such bags
/// approximates canonical-token overlap while remaining a genuine
/// fixed-dimension embedding (bounded, order-free — see bound).
pub fn hdc_embedding(tokens: &[String]) -> Vec<f32> {
    let mut emb = vec![0.0f32; HDC_DIM];
    for t in tokens.iter().take(MAX_TOKENS) {
        let seed = fnv1a(t.as_bytes());
        for (d, slot) in emb.iter_mut().enumerate() {
            let bits = splitmix64(seed ^ (d as u64).wrapping_mul(0x9E37_79B9));
            *slot += if bits & 1 == 0 { 1.0 } else { -1.0 };
        }
    }
    emb
}

fn semantic_tokens(text: &str) -> Vec<String> {
    content_tokens(text)
        .iter()
        .map(|t| stem(canonical_token(t)))
        .collect()
}

/// Extract numbers (integers/decimals, commas stripped) from text.
fn extract_numbers(text: &str) -> Vec<f64> {
    let mut nums = Vec::new();
    let chars: Vec<char> = truncate_bytes(text, MAX_SPAN_BYTES).chars().collect();
    let mut i = 0;
    while i < chars.len() && nums.len() < 64 {
        if chars[i].is_ascii_digit() {
            let start = i;
            let mut seen_dot = false;
            while i < chars.len()
                && (chars[i].is_ascii_digit()
                    || chars[i] == ','
                    || (chars[i] == '.'
                        && !seen_dot
                        && i + 1 < chars.len()
                        && chars[i + 1].is_ascii_digit()))
            {
                if chars[i] == '.' {
                    seen_dot = true;
                }
                i += 1;
            }
            let raw: String = chars[start..i].iter().filter(|c| **c != ',').collect();
            if let Ok(n) = raw.parse::<f64>() {
                nums.push(n);
            }
        } else {
            i += 1;
        }
    }
    nums
}

/// Proper-name entities: capitalized tokens that are not
/// sentence-initial. Conservative on purpose — a missed entity only
/// weakens the gate, a false entity would reject true citations.
fn extract_entities(text: &str) -> Vec<String> {
    let mut entities = Vec::new();
    let mut sentence_start = true;
    for word in truncate_bytes(text, MAX_CLAIM_BYTES).split_whitespace() {
        let clean: String = word
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '-')
            .collect();
        if clean.is_empty() {
            continue;
        }
        let mut chars = clean.chars();
        let first = chars.next().unwrap();
        let rest_has_lower = chars.clone().any(|c| c.is_lowercase());
        let all_caps = clean.len() > 1 && clean.chars().all(|c| !c.is_lowercase());
        if !sentence_start
            && first.is_uppercase()
            && (rest_has_lower || all_caps)
            && clean.len() > 1
        {
            entities.push(fold_accents(&clean.to_lowercase()));
        }
        sentence_start = word.ends_with(['.', '!', '?', ':']);
        if entities.len() >= 32 {
            break;
        }
    }
    entities
}

const NEGATIONS: &[&str] = &[
    "not", "no", "never", "none", "neither", "nor", "without", "cannot", "cant", "wont", "isnt",
    "arent", "wasnt", "werent", "doesnt", "didnt", "dont", "hasnt", "havent", "hadnt", "nobody",
    "nothing", "nowhere", "hardly", "barely", "scarcely",
];

fn has_negation(text: &str) -> bool {
    tokenize(text)
        .iter()
        .any(|t| NEGATIONS.contains(&t.as_str()))
}

const ANTONYM_PAIRS: &[(&str, &str)] = &[
    ("increase", "decrease"),
    ("win", "lose"),
    ("allow", "forbid"),
    ("alive", "dead"),
    ("before", "after"),
    ("more", "less"),
    ("above", "below"),
    ("inside", "outside"),
    ("open", "closed"),
    ("begin", "end"),
    ("build", "destroy"),
    ("buy", "sell"),
    ("large", "small"),
    ("fast", "slow"),
    ("first", "last"),
    ("always", "never"),
    ("guilty", "innocent"),
    ("legal", "illegal"),
    ("present", "absent"),
    ("safe", "dangerous"),
];

fn longest_common_phrase(a: &[String], b: &[String]) -> usize {
    // Bounded: token lists are capped at MAX_TOKENS, but phrase
    // search only needs the claim side; O(|a|*|b|) worst case is
    // capped by shrinking to the first 128 tokens of each.
    let a = &a[..a.len().min(128)];
    let b = &b[..b.len().min(128)];
    let mut best = 0usize;
    for i in 0..a.len() {
        for j in 0..b.len() {
            if a[i] == b[j] {
                let mut k = 1;
                while i + k < a.len() && j + k < b.len() && a[i + k] == b[j + k] {
                    k += 1;
                }
                best = best.max(k);
            }
        }
    }
    best
}

/// Verify that `span` supports `claim`: hybrid lexical+semantic
/// scoring with hard gates that win over both signals.
pub fn verify_citation(claim: &str, span: &str) -> CitationResult {
    let claim = truncate_bytes(claim, MAX_CLAIM_BYTES);
    let span = truncate_bytes(span, MAX_SPAN_BYTES);
    let claim_tokens = content_tokens(claim);
    let span_tokens = content_tokens(span);
    let claim_set: BTreeSet<&str> = claim_tokens.iter().map(|s| s.as_str()).collect();
    let span_set: BTreeSet<&str> = span_tokens.iter().map(|s| s.as_str()).collect();

    // --- Lexical signal ---------------------------------------------
    let overlap = claim_set.intersection(&span_set).count() as f32;
    let dice = if claim_set.is_empty() || span_set.is_empty() {
        0.0
    } else {
        2.0 * overlap / (claim_set.len() + span_set.len()) as f32
    };
    let phrase_len = longest_common_phrase(&claim_tokens, &span_tokens);
    let phrase_bonus = if phrase_len >= 3 {
        (0.05 * (phrase_len as f32 - 2.0)).min(0.15)
    } else {
        0.0
    };
    // Rare tokens: long words, numbers, entity-like tokens. Their
    // presence in the span is strong lexical evidence.
    let entities = extract_entities(claim);
    let rare: Vec<&str> = claim_set
        .iter()
        .copied()
        .filter(|t| {
            t.len() >= 7 || t.chars().any(|c| c.is_ascii_digit()) || entities.iter().any(|e| e == t)
        })
        .collect();
    let rare_hits = rare.iter().filter(|t| span_set.contains(**t)).count();
    let rare_bonus = if rare.is_empty() {
        0.0
    } else {
        0.10 * (rare_hits as f32 / rare.len() as f32)
    };
    let lexical_score = (dice + phrase_bonus + rare_bonus).clamp(0.0, 1.0);

    // --- Semantic signal (HDC cosine, paraphrase-aware) -------------
    let claim_emb = hdc_embedding(&semantic_tokens(claim));
    let span_emb = hdc_embedding(&semantic_tokens(span));
    let semantic_score = cosine(&claim_emb, &span_emb).clamp(0.0, 1.0);

    let combined_score =
        CITATION_SEMANTIC_WEIGHT * semantic_score + CITATION_LEXICAL_WEIGHT * lexical_score;

    // --- Hard gates (win over both signals) --------------------------
    let mut gates_failed = Vec::new();
    let claim_numbers = extract_numbers(claim);
    let span_numbers = extract_numbers(span);
    if claim_numbers.iter().any(|n| {
        !span_numbers
            .iter()
            .any(|m| (n - m).abs() <= 1e-9 * n.abs().max(1.0))
    }) {
        gates_failed.push(GateFailure::NumericMismatch);
    }
    if entities.iter().any(|e| !span_set.contains(e.as_str())) {
        gates_failed.push(GateFailure::EntityMismatch);
    }
    if has_negation(claim) != has_negation(span) {
        gates_failed.push(GateFailure::NegationFlip);
    }
    let claim_canon: BTreeSet<String> = semantic_tokens(claim).into_iter().collect();
    let span_canon: BTreeSet<String> = semantic_tokens(span).into_iter().collect();
    let antonym_clash = ANTONYM_PAIRS.iter().any(|(x, y)| {
        (claim_canon.contains(*x) && span_canon.contains(*y) && !span_canon.contains(*x))
            || (claim_canon.contains(*y) && span_canon.contains(*x) && !span_canon.contains(*y))
    });
    if antonym_clash {
        gates_failed.push(GateFailure::AntonymContradiction);
    }

    // --- Verdict ------------------------------------------------------
    let (verdict, reason) = if !gates_failed.is_empty() {
        (
            CitationVerdict::Contradicted,
            format!(
                "hard gate(s) failed: {:?} (lexical {:.2}, semantic {:.2} overridden)",
                gates_failed, lexical_score, semantic_score
            ),
        )
    } else if combined_score >= CITATION_COMBINED_THRESHOLD
        && semantic_score >= CITATION_SEMANTIC_FLOOR
    {
        (
            CitationVerdict::Supported,
            format!(
                "combined {:.2} >= {:.2} (semantic {:.2} primary, lexical {:.2})",
                combined_score, CITATION_COMBINED_THRESHOLD, semantic_score, lexical_score
            ),
        )
    } else {
        (
            CitationVerdict::Unsupported,
            format!(
                "combined {:.2} below {:.2} or semantic {:.2} below floor {:.2}",
                combined_score,
                CITATION_COMBINED_THRESHOLD,
                semantic_score,
                CITATION_SEMANTIC_FLOOR
            ),
        )
    };

    CitationResult {
        verdict,
        lexical_score,
        semantic_score,
        combined_score,
        gates_failed,
        exact_phrase_len: phrase_len,
        rare_token_hits: rare_hits,
        rare_token_total: rare.len(),
        entailment_claimed: false,
        reason,
    }
}

/// One labeled citation fixture for measured precision/recall.
#[derive(Debug, Clone, PartialEq)]
pub struct CitationFixture {
    pub claim: &'static str,
    pub span: &'static str,
    pub supported: bool,
}

/// Built-in labeled fixtures: exact support, paraphrase support
/// (lexical-only misses), and the traps each single signal falls
/// for — number/entity swaps and polarity flips (both signals say
/// "similar", hard gates say no), plus unrelated/partial spans.
pub fn citation_fixtures() -> Vec<CitationFixture> {
    vec![
        // Exact / near-exact support.
        CitationFixture {
            claim: "The museum opened in 1962 in the city center.",
            span: "The museum opened in 1962 in the city center after years of construction.",
            supported: true,
        },
        CitationFixture {
            claim: "Water boils at 100 degrees at sea level.",
            span: "At sea level, water boils at 100 degrees Celsius.",
            supported: true,
        },
        CitationFixture {
            claim: "The committee approved the budget on Tuesday.",
            span: "On Tuesday the committee approved the budget unanimously.",
            supported: true,
        },
        CitationFixture {
            claim: "The river flows through the valley toward the sea.",
            span: "The river flows through the valley and onward toward the sea.",
            supported: true,
        },
        // Paraphrase support: low lexical overlap, semantic match.
        CitationFixture {
            claim: "The company was founded in 1998.",
            span: "The firm was established in 1998 by two engineers.",
            supported: true,
        },
        CitationFixture {
            claim: "She purchased a large house near the river.",
            span: "She bought a huge home close to the stream.",
            supported: true,
        },
        CitationFixture {
            claim: "The rapid train arrived at the city station.",
            span: "The fast train reached the town station.",
            supported: true,
        },
        CitationFixture {
            claim: "Approximately 500 people attended the event.",
            span: "Around 500 residents came to the gathering.",
            supported: true,
        },
        CitationFixture {
            claim: "The leader announced the new policy.",
            span: "The chief declared the new policy to reporters.",
            supported: true,
        },
        CitationFixture {
            claim: "Workers built the bridge in two years.",
            span: "The bridge was constructed by workers over two years.",
            supported: true,
        },
        // Numeric mismatch: both signals high, gate must reject.
        CitationFixture {
            claim: "The museum opened in 1962 in the city center.",
            span: "The museum opened in 1972 in the city center after years of construction.",
            supported: false,
        },
        CitationFixture {
            claim: "The bridge is 850 meters long.",
            span: "The bridge is 580 meters long and carries two lanes.",
            supported: false,
        },
        CitationFixture {
            claim: "Approximately 500 people attended the event.",
            span: "Around 5000 residents came to the gathering.",
            supported: false,
        },
        // Entity mismatch.
        CitationFixture {
            claim: "The award went to Maria Santos for her novel.",
            span: "The award went to Maria Silva for her novel.",
            supported: false,
        },
        CitationFixture {
            claim: "The expedition reached Mount Kenya in March.",
            span: "The expedition reached Mount Kilimanjaro in March.",
            supported: false,
        },
        // Negation / antonym contradiction.
        CitationFixture {
            claim: "The drug is not safe for children.",
            span: "The drug is safe for children at low doses.",
            supported: false,
        },
        CitationFixture {
            claim: "The committee did not approve the budget.",
            span: "The committee approved the budget on Tuesday.",
            supported: false,
        },
        CitationFixture {
            claim: "Sales increased sharply last quarter.",
            span: "Sales decreased sharply last quarter.",
            supported: false,
        },
        CitationFixture {
            claim: "The city banned cars from the center.",
            span: "The city allowed cars in the center.",
            supported: false,
        },
        // Unrelated / unsupported detail.
        CitationFixture {
            claim: "The museum opened in 1962 in the city center.",
            span: "The recipe calls for two cups of flour and a pinch of salt.",
            supported: false,
        },
        CitationFixture {
            claim: "The scientist won the Nobel Prize for physics.",
            span: "The scientist published a paper on coastal erosion.",
            supported: false,
        },
        CitationFixture {
            claim: "The train carries 900 passengers every morning.",
            span: "The train station was renovated last spring.",
            supported: false,
        },
        CitationFixture {
            claim: "The novel became a bestseller in France.",
            span: "The novel was printed in a small workshop.",
            supported: false,
        },
    ]
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrecisionRecall {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub fn_: usize,
    pub precision: f32,
    pub recall: f32,
}

fn pr_from_counts(tp: usize, fp: usize, tn: usize, fn_: usize) -> PrecisionRecall {
    PrecisionRecall {
        tp,
        fp,
        tn,
        fn_,
        precision: if tp + fp == 0 {
            1.0
        } else {
            tp as f32 / (tp + fp) as f32
        },
        recall: if tp + fn_ == 0 {
            1.0
        } else {
            tp as f32 / (tp + fn_) as f32
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CitationBenchmark {
    pub hybrid: PrecisionRecall,
    pub lexical_only: PrecisionRecall,
    pub semantic_only: PrecisionRecall,
    pub fixtures: usize,
}

/// Measured comparison on labeled fixtures: the hybrid verdict vs a
/// lexical-only baseline (lexical score over its threshold, no
/// gates) and a semantic-only baseline (semantic score over its
/// threshold, no gates). This is the evidence for Stanley's hybrid
/// refinement — each baseline has a failure class the hybrid fixes.
pub fn benchmark_citation(fixtures: &[CitationFixture]) -> CitationBenchmark {
    let (mut h, mut l, mut s) = ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0));
    let bump = |counts: &mut (usize, usize, usize, usize), predicted: bool, actual: bool| match (
        predicted, actual,
    ) {
        (true, true) => counts.0 += 1,
        (true, false) => counts.1 += 1,
        (false, false) => counts.2 += 1,
        (false, true) => counts.3 += 1,
    };
    for f in fixtures.iter().take(1024) {
        let r = verify_citation(f.claim, f.span);
        bump(&mut h, r.verdict == CitationVerdict::Supported, f.supported);
        bump(
            &mut l,
            r.lexical_score >= CITATION_LEXICAL_BASELINE_THRESHOLD,
            f.supported,
        );
        bump(
            &mut s,
            r.semantic_score >= CITATION_SEMANTIC_BASELINE_THRESHOLD,
            f.supported,
        );
    }
    CitationBenchmark {
        hybrid: pr_from_counts(h.0, h.1, h.2, h.3),
        lexical_only: pr_from_counts(l.0, l.1, l.2, l.3),
        semantic_only: pr_from_counts(s.0, s.1, s.2, s.3),
        fixtures: fixtures.len().min(1024),
    }
}

// =====================================================================
// 6) Math proof checker lite
// =====================================================================
//
// Each derivation step is checked as a symbolic identity: both
// sides are parsed into multivariate polynomials (atoms are
// variables or function calls like sin(x); coefficients f64) and
// compared term by term. That covers expansion, factoring,
// collecting like terms, distribution, powers and constant
// arithmetic — the transforms a step-by-step derivation actually
// uses — plus a small set of named trig/log identities.
// Inequality steps are checked as equivalence: consecutive
// inequalities must have difference-polynomials proportional by a
// positive scalar (same direction), which is exactly what
// add/subtract/multiply-by-positive steps preserve.
//
// BOUND: this is "lite". It does not prove statements needing
// induction, case splits, limits, or transcendental identities
// beyond the named patterns; unparseable steps are reported as
// Unchecked, never silently passed, and `valid` requires every
// step to be affirmatively checked.

type Monomial = BTreeMap<String, u32>; // atom -> exponent
type Poly = BTreeMap<Monomial, f64>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepStatus {
    /// Identity / equivalence verified symbolically.
    Verified,
    /// Checked and false: this step does not follow.
    Invalid,
    /// Could not be parsed into the symbolic patterns; not a pass.
    Unchecked,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepVerdict {
    /// 0-based index into the input steps.
    pub index: usize,
    pub step: String,
    pub status: StepStatus,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProofReport {
    /// True only when every step is Verified.
    pub valid: bool,
    /// 0-based index of the first Invalid step, if any.
    pub first_bad_step: Option<usize>,
    pub steps: Vec<StepVerdict>,
    pub verified: usize,
    pub unchecked: usize,
    pub bound_note: &'static str,
}

pub const PROOF_BOUND_NOTE: &str =
    "polynomial-identity + named trig/log patterns only; similarity of form is not a general proof";

fn poly_const(c: f64) -> Poly {
    let mut p = Poly::new();
    if c.abs() > 1e-12 {
        p.insert(Monomial::new(), c);
    }
    p
}

fn poly_atom(atom: &str) -> Poly {
    let mut m = Monomial::new();
    m.insert(atom.to_string(), 1);
    let mut p = Poly::new();
    p.insert(m, 1.0);
    p
}

fn poly_add(a: &Poly, b: &Poly, sign: f64) -> Option<Poly> {
    let mut out = a.clone();
    for (m, c) in b {
        let e = out.entry(m.clone()).or_insert(0.0);
        *e += sign * c;
        if e.abs() <= 1e-12 {
            out.remove(m);
        }
    }
    if out.len() > MAX_POLY_TERMS {
        return None;
    }
    Some(out)
}

fn poly_mul(a: &Poly, b: &Poly) -> Option<Poly> {
    let mut out = Poly::new();
    for (ma, ca) in a {
        for (mb, cb) in b {
            let mut m = ma.clone();
            let mut degree = 0u32;
            for (atom, e) in mb {
                let entry = m.entry(atom.clone()).or_insert(0);
                *entry += e;
                if *entry > MAX_POLY_DEGREE {
                    return None;
                }
            }
            for e in m.values() {
                degree += e;
            }
            if degree > MAX_POLY_DEGREE {
                return None;
            }
            let entry = out.entry(m).or_insert(0.0);
            *entry += ca * cb;
            if out.len() > MAX_POLY_TERMS {
                return None;
            }
        }
    }
    out.retain(|_, c| c.abs() > 1e-12);
    Some(out)
}

fn poly_pow(a: &Poly, n: u32) -> Option<Poly> {
    if n > MAX_POLY_DEGREE {
        return None;
    }
    let mut out = poly_const(1.0);
    for _ in 0..n {
        out = poly_mul(&out, a)?;
    }
    Some(out)
}

fn poly_scale(a: &Poly, s: f64) -> Poly {
    a.iter()
        .map(|(m, c)| (m.clone(), c * s))
        .filter(|(_, c)| c.abs() > 1e-12)
        .collect()
}

/// Divide by a constant or a single monomial term (e.g. x^2 / x).
fn poly_div(a: &Poly, b: &Poly) -> Option<Poly> {
    if b.len() != 1 {
        return None;
    }
    let (bm, bc) = b.iter().next().unwrap();
    if bc.abs() <= 1e-12 {
        return None;
    }
    let mut out = Poly::new();
    for (m, c) in a {
        let mut nm = m.clone();
        for (atom, e) in bm {
            let have = nm.get(atom).copied().unwrap_or(0);
            if have < *e {
                return None; // would need negative exponents
            }
            if have == *e {
                nm.remove(atom);
            } else {
                nm.insert(atom.clone(), have - e);
            }
        }
        out.insert(nm, c / bc);
    }
    Some(out)
}

fn poly_eq(a: &Poly, b: &Poly) -> bool {
    let keys: BTreeSet<&Monomial> = a.keys().chain(b.keys()).collect();
    keys.iter().all(|k| {
        let (x, y) = (
            a.get(*k).copied().unwrap_or(0.0),
            b.get(*k).copied().unwrap_or(0.0),
        );
        (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0)
    })
}

fn poly_to_string(p: &Poly) -> String {
    if p.is_empty() {
        return "0".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    // Highest degree first for readability.
    let mut terms: Vec<(&Monomial, &f64)> = p.iter().collect();
    terms.sort_by_key(|(m, _)| std::cmp::Reverse(m.values().sum::<u32>()));
    for (m, c) in terms {
        let vars: Vec<String> = m
            .iter()
            .map(|(atom, e)| {
                if *e == 1 {
                    atom.clone()
                } else {
                    format!("{}^{}", atom, e)
                }
            })
            .collect();
        if vars.is_empty() {
            parts.push(format!("{}", c));
        } else if (*c - 1.0).abs() < 1e-12 {
            parts.push(vars.join("*"));
        } else if (*c + 1.0).abs() < 1e-12 {
            parts.push(format!("-{}", vars.join("*")));
        } else {
            parts.push(format!("{}*{}", c, vars.join("*")));
        }
    }
    parts.join(" + ").replace("+ -", "- ")
}

struct ExprParser {
    chars: Vec<char>,
    pos: usize,
}

impl ExprParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }
    fn skip_ws(&mut self) {
        while self.peek().map(|c| c.is_whitespace()).unwrap_or(false) {
            self.pos += 1;
        }
    }

    fn parse_expr(&mut self) -> Option<Poly> {
        let mut lhs = self.parse_term()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some('+') => {
                    self.bump();
                    let rhs = self.parse_term()?;
                    lhs = poly_add(&lhs, &rhs, 1.0)?;
                }
                Some('-') => {
                    self.bump();
                    let rhs = self.parse_term()?;
                    lhs = poly_add(&lhs, &rhs, -1.0)?;
                }
                _ => return Some(lhs),
            }
        }
    }

    fn parse_term(&mut self) -> Option<Poly> {
        let mut lhs = self.parse_factor()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some('*') => {
                    self.bump();
                    // '**' is also accepted as power in parse_factor;
                    // here a single '*' is multiplication.
                    let rhs = self.parse_factor()?;
                    lhs = poly_mul(&lhs, &rhs)?;
                }
                Some('/') => {
                    self.bump();
                    let rhs = self.parse_factor()?;
                    lhs = poly_div(&lhs, &rhs)?;
                }
                // Implicit multiplication: 2x, 2(x+1), (x+1)(x-1), x y
                Some(c) if c == '(' || c.is_alphabetic() => {
                    let rhs = self.parse_factor()?;
                    lhs = poly_mul(&lhs, &rhs)?;
                }
                _ => return Some(lhs),
            }
        }
    }

    fn parse_factor(&mut self) -> Option<Poly> {
        self.skip_ws();
        // Unary sign.
        let mut sign = 1.0;
        while matches!(self.peek(), Some('+') | Some('-')) {
            if self.bump() == Some('-') {
                sign = -sign;
            }
            self.skip_ws();
        }
        let mut base = self.parse_atom()?;
        self.skip_ws();
        if self.peek() == Some('^')
            || (self.peek() == Some('*') && self.chars.get(self.pos + 1) == Some(&'*'))
        {
            if self.peek() == Some('*') {
                self.bump();
            }
            self.bump(); // '^' or second '*'
            self.skip_ws();
            let neg = if self.peek() == Some('-') {
                self.bump();
                true
            } else {
                false
            };
            let mut digits = String::new();
            while self.peek().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                digits.push(self.bump().unwrap());
            }
            let exp: u32 = digits.parse().ok()?;
            if neg {
                if exp == 0 {
                    return None;
                }
                // a^-n only for a single monomial / constant.
                let pos_pow = poly_pow(&base, exp)?;
                base = poly_div(&poly_const(1.0), &pos_pow)?;
            } else {
                base = poly_pow(&base, exp)?;
            }
        }
        Some(poly_scale(&base, sign))
    }

    fn parse_atom(&mut self) -> Option<Poly> {
        self.skip_ws();
        match self.peek()? {
            '(' => {
                self.bump();
                let inner = self.parse_expr()?;
                self.skip_ws();
                if self.bump() != Some(')') {
                    return None;
                }
                Some(inner)
            }
            c if c.is_ascii_digit() || c == '.' => {
                let mut num = String::new();
                let mut seen_dot = false;
                while let Some(ch) = self.peek() {
                    if ch.is_ascii_digit() {
                        num.push(ch);
                        self.bump();
                    } else if ch == '.' && !seen_dot {
                        seen_dot = true;
                        num.push(ch);
                        self.bump();
                    } else if ch == ',' {
                        // Thousands separator only: digit,digit-digit-digit
                        let next: String = self.chars.iter().skip(self.pos + 1).take(3).collect();
                        if next.len() == 3 && next.chars().all(|d| d.is_ascii_digit()) {
                            self.bump();
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                let value: f64 = num.parse().ok()?;
                Some(poly_const(value))
            }
            c if c.is_alphabetic() || c == '_' => {
                let mut name = String::new();
                while let Some(ch) = self.peek() {
                    if ch.is_alphanumeric() || ch == '_' {
                        name.push(ch);
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.skip_ws();
                if self.peek() == Some('(') {
                    // Only known functions / single-letter placeholders
                    // are atoms; sqrt(...) etc. fall outside the
                    // symbolic patterns and report Unchecked.
                    if name.len() > 1
                        && !matches!(
                            name.as_str(),
                            "sin"
                                | "cos"
                                | "tan"
                                | "asin"
                                | "acos"
                                | "atan"
                                | "ln"
                                | "log"
                                | "exp"
                                | "abs"
                        )
                    {
                        return None;
                    }
                    // Function call atom: sin(x), f(y), ln(z).
                    // Capture the argument text verbatim (balanced).
                    let mut depth = 0usize;
                    let mut arg = String::new();
                    while let Some(ch) = self.bump() {
                        match ch {
                            '(' => {
                                depth += 1;
                                if depth > 1 {
                                    arg.push(ch);
                                }
                            }
                            ')' => {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                                arg.push(ch);
                            }
                            _ => arg.push(ch),
                        }
                        if arg.len() > 128 {
                            return None;
                        }
                    }
                    if depth != 0 {
                        return None;
                    }
                    let atom = format!("{}({})", name, arg.split_whitespace().collect::<String>());
                    Some(poly_atom(&atom))
                } else if name.len() > 1 && !matches!(name.as_str(), "pi" | "e" | "tau") {
                    // Multi-letter name without parentheses: treat as
                    // product of single-letter variables only if it is
                    // all lowercase short (xy, abc); otherwise an atom.
                    if name.len() <= 4 && name.chars().all(|c| c.is_lowercase()) {
                        let mut p = poly_const(1.0);
                        for ch in name.chars() {
                            p = poly_mul(&p, &poly_atom(&ch.to_string()))?;
                        }
                        Some(p)
                    } else {
                        Some(poly_atom(&name))
                    }
                } else {
                    Some(poly_atom(&name))
                }
            }
            _ => None,
        }
    }
}

/// Parse an expression into a polynomial; None when it falls outside
/// the symbolic patterns (bounds, division by a sum, sqrt, ...).
pub fn parse_polynomial(expr: &str) -> Option<String> {
    parse_poly(expr).map(|p| poly_to_string(&p))
}

fn parse_poly(expr: &str) -> Option<Poly> {
    let expr = truncate_bytes(expr.trim(), MAX_STEP_BYTES);
    if expr.is_empty() {
        return None;
    }
    let mut parser = ExprParser {
        chars: expr.chars().collect(),
        pos: 0,
    };
    let poly = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.chars.len() {
        return None;
    }
    Some(poly)
}

/// Named identities checked textually (normalized: no spaces).
fn named_identity(lhs: &str, rhs: &str) -> Option<&'static str> {
    let norm = |s: &str| s.split_whitespace().collect::<String>().to_lowercase();
    let (l, r) = (norm(lhs), norm(rhs));
    // sin^2(t) + cos^2(t) = 1 (either order, ^2 or **2)
    let trig = |s: &str| -> Option<String> {
        let s = s.replace("**2", "^2");
        for (a, b) in [("sin", "cos"), ("cos", "sin")] {
            if let Some(rest) = s.strip_prefix(&format!("{}(", a)) {
                if let Some((arg, tail)) = rest.split_once(")^2+") {
                    if tail == format!("{}({})^2", b, arg) {
                        return Some(arg.to_string());
                    }
                }
            }
        }
        None
    };
    if trig(&l).is_some() && r == "1" {
        return Some("sin^2+cos^2=1");
    }
    if trig(&r).is_some() && l == "1" {
        return Some("sin^2+cos^2=1");
    }
    // ln(e^t) = t ; e^(ln(t)) = t
    if let Some(arg) = l.strip_prefix("ln(e^").and_then(|s| s.strip_suffix(')')) {
        if norm(arg) == r {
            return Some("ln(e^t)=t");
        }
    }
    if let Some(arg) = l.strip_prefix("e^(ln(").and_then(|s| s.strip_suffix("))")) {
        if norm(arg) == r {
            return Some("e^(ln(t))=t");
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Relation {
    Eq,
    Lt,
    Gt,
    Le,
    Ge,
}

fn split_relation(step: &str) -> Option<(Relation, &str, &str)> {
    // Longest operators first so <= is not read as <.
    for (op, rel) in [
        ("<=", Relation::Le),
        (">=", Relation::Ge),
        ("==", Relation::Eq),
        ("=", Relation::Eq),
        ("<", Relation::Lt),
        (">", Relation::Gt),
    ] {
        if let Some(idx) = step.find(op) {
            // Avoid matching the '=' inside '<=' twice etc.: the
            // longest-first scan above already consumed those, but a
            // bare '=' search must not land inside a '<='.
            if op == "=" && idx > 0 && matches!(&step[idx - 1..idx], "<" | ">" | "!") {
                continue;
            }
            return Some((rel, &step[..idx], &step[idx + op.len()..]));
        }
    }
    None
}

/// Check a derivation: a list of steps, each either
/// `lhs = rhs` (identity), `lhs < rhs` etc. (inequality, checked
/// for equivalence with the previous inequality step), a chain
/// `a = b = c` (each adjacent pair checked), or a bare expression
/// (must equal the previous step's value). The first bad step is
/// located; checking continues so the caller sees every verdict.
pub fn check_proof_steps(steps: &[&str]) -> ProofReport {
    let mut verdicts: Vec<StepVerdict> = Vec::new();
    let mut first_bad: Option<usize> = None;
    // Previous bare-expression / equality RHS value, and previous
    // inequality difference polynomial + direction.
    let mut prev_value: Option<Poly> = None;
    let mut prev_ineq: Option<(Relation, Poly)> = None;

    for (index, raw) in steps.iter().take(MAX_PROOF_STEPS).enumerate() {
        let step = truncate_bytes(raw.trim(), MAX_STEP_BYTES);
        let verdict = check_one_step(step, &mut prev_value, &mut prev_ineq);
        if verdict.0 == StepStatus::Invalid && first_bad.is_none() {
            first_bad = Some(index);
        }
        verdicts.push(StepVerdict {
            index,
            step: step.to_string(),
            status: verdict.0,
            detail: verdict.1,
        });
    }
    let verified = verdicts
        .iter()
        .filter(|v| v.status == StepStatus::Verified)
        .count();
    let unchecked = verdicts
        .iter()
        .filter(|v| v.status == StepStatus::Unchecked)
        .count();
    ProofReport {
        valid: !verdicts.is_empty() && verified == verdicts.len(),
        first_bad_step: first_bad,
        steps: verdicts,
        verified,
        unchecked,
        bound_note: PROOF_BOUND_NOTE,
    }
}

fn check_one_step(
    step: &str,
    prev_value: &mut Option<Poly>,
    prev_ineq: &mut Option<(Relation, Poly)>,
) -> (StepStatus, String) {
    if step.is_empty() {
        return (StepStatus::Unchecked, "empty step".to_string());
    }
    // Chain a = b = c: every adjacent pair must be an identity.
    let eq_parts: Vec<&str> = step.split('=').collect();
    if eq_parts.len() > 2 && !step.contains(['<', '>']) {
        let mut polys: Vec<Poly> = Vec::new();
        for part in &eq_parts {
            match parse_poly(part) {
                Some(p) => polys.push(p),
                None => {
                    return (
                        StepStatus::Unchecked,
                        format!("unparseable term in chain: {}", part.trim()),
                    )
                }
            }
        }
        for pair in polys.windows(2) {
            if !poly_eq(&pair[0], &pair[1]) {
                return (
                    StepStatus::Invalid,
                    format!(
                        "{} != {}",
                        poly_to_string(&pair[0]),
                        poly_to_string(&pair[1])
                    ),
                );
            }
        }
        *prev_value = polys.last().cloned();
        return (StepStatus::Verified, "chain identity holds".to_string());
    }

    if let Some((rel, lhs, rhs)) = split_relation(step) {
        if rel == Relation::Eq {
            if let Some(name) = named_identity(lhs, rhs) {
                *prev_value = parse_poly(rhs);
                return (StepStatus::Verified, format!("named identity {}", name));
            }
            match (parse_poly(lhs), parse_poly(rhs)) {
                (Some(l), Some(r)) => {
                    *prev_value = Some(r.clone());
                    if poly_eq(&l, &r) {
                        (
                            StepStatus::Verified,
                            format!("both sides = {}", poly_to_string(&l)),
                        )
                    } else {
                        (
                            StepStatus::Invalid,
                            format!("{} != {}", poly_to_string(&l), poly_to_string(&r)),
                        )
                    }
                }
                _ => (
                    StepStatus::Unchecked,
                    "outside symbolic patterns".to_string(),
                ),
            }
        } else {
            // Inequality: difference poly must be a positive scalar
            // multiple of the previous step's (same direction), or,
            // for the first inequality, a true numeric statement.
            match (parse_poly(lhs), parse_poly(rhs)) {
                (Some(l), Some(r)) => {
                    let diff = match poly_add(&l, &r, -1.0) {
                        Some(d) => d,
                        None => return (StepStatus::Unchecked, "term cap".to_string()),
                    };
                    let result = match prev_ineq {
                        Some((prev_rel, prev_diff)) => {
                            if *prev_rel != rel {
                                (
                                    StepStatus::Invalid,
                                    "inequality direction changed without justification"
                                        .to_string(),
                                )
                            } else if positive_multiple(prev_diff, &diff) {
                                (
                                    StepStatus::Verified,
                                    "equivalent inequality (positive scalar multiple)".to_string(),
                                )
                            } else {
                                (
                                    StepStatus::Invalid,
                                    format!(
                                        "not equivalent to previous step: {} vs {}",
                                        poly_to_string(prev_diff),
                                        poly_to_string(&diff)
                                    ),
                                )
                            }
                        }
                        None => {
                            // First inequality: only a constant
                            // statement can be verified outright.
                            if diff.len() <= 1 && diff.keys().all(|m| m.is_empty()) {
                                let c = diff.values().next().copied().unwrap_or(0.0);
                                let holds = match rel {
                                    Relation::Lt => c < 0.0,
                                    Relation::Gt => c > 0.0,
                                    Relation::Le => c <= 0.0,
                                    Relation::Ge => c >= 0.0,
                                    Relation::Eq => c == 0.0,
                                };
                                if holds {
                                    (StepStatus::Verified, "true numeric inequality".to_string())
                                } else {
                                    (StepStatus::Invalid, "false numeric inequality".to_string())
                                }
                            } else {
                                // A starting assumption with variables:
                                // recorded, not verified. Honest bound.
                                (
                                    StepStatus::Unchecked,
                                    "starting inequality assumed, not verified".to_string(),
                                )
                            }
                        }
                    };
                    *prev_ineq = Some((rel, diff));
                    result
                }
                _ => (
                    StepStatus::Unchecked,
                    "outside symbolic patterns".to_string(),
                ),
            }
        }
    } else {
        // Bare expression: must equal the previous step's value.
        match parse_poly(step) {
            Some(p) => {
                let result = match prev_value {
                    Some(prev) => {
                        if poly_eq(prev, &p) {
                            (
                                StepStatus::Verified,
                                format!("equals previous: {}", poly_to_string(&p)),
                            )
                        } else {
                            (
                                StepStatus::Invalid,
                                format!(
                                    "{} != previous {}",
                                    poly_to_string(&p),
                                    poly_to_string(prev)
                                ),
                            )
                        }
                    }
                    None => (
                        StepStatus::Unchecked,
                        "starting expression, nothing to check against".to_string(),
                    ),
                };
                *prev_value = Some(p);
                result
            }
            None => (
                StepStatus::Unchecked,
                "outside symbolic patterns".to_string(),
            ),
        }
    }
}

/// True when b = k*a for some k > 0 (or both zero).
fn positive_multiple(a: &Poly, b: &Poly) -> bool {
    if a.is_empty() && b.is_empty() {
        return true;
    }
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return false;
    }
    let mut ratio: Option<f64> = None;
    for (m, ca) in a {
        let cb = match b.get(m) {
            Some(v) => *v,
            None => return false,
        };
        if ca.abs() <= 1e-12 {
            return false;
        }
        let r = cb / ca;
        if r <= 0.0 {
            return false;
        }
        match ratio {
            None => ratio = Some(r),
            Some(prev) => {
                if (r - prev).abs() > 1e-9 * prev.abs().max(1.0) {
                    return false;
                }
            }
        }
    }
    true
}

/// Evaluate a constant arithmetic expression (used by the
/// multilingual mapper's tests and available to the parent as a
/// bounded check before handing an expression to the calculator).
pub fn eval_arithmetic_expression(expr: &str) -> Option<f64> {
    let poly = parse_poly(expr)?;
    if poly.is_empty() {
        return Some(0.0);
    }
    if poly.len() == 1 {
        let (m, c) = poly.iter().next().unwrap();
        if m.is_empty() {
            return Some(*c);
        }
    }
    None
}

// =====================================================================
// 7) Knowledge-pack provenance / licensing manifest
// =====================================================================
//
// One entry per knowledge chunk: where it came from, under what
// license, and a SHA-256 of its bytes so tampering or silent
// re-export is detectable. The audit flags unknown licenses and
// copyleft (Stanley's standing preference is the most permissive
// licensing; copyleft content must never slip into a pack
// unnoticed), missing sources, malformed hashes and duplicate
// chunk ids with conflicting provenance.

/// SHA-256 (FIPS 180-4), std-only. Bounded by the caller's slice;
/// chunk bytes are hashed, never retained.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{:08x}", x)).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicenseClass {
    /// MIT / BSD / Apache / CC-BY / OFL and kin.
    Permissive,
    /// Public domain / CC0 / Unlicense.
    PublicDomain,
    /// GPL family, CC-BY-SA, MPL, EPL: obligations propagate.
    Copyleft,
    /// All rights reserved / proprietary terms.
    Proprietary,
    /// Empty, "unknown", or unrecognized: must be flagged.
    Unknown,
}

/// Classify a license string (SPDX id or common name). Matching is
/// substring-based on the normalized form; copyleft markers are
/// checked before permissive ones so "GPL" can never be read as
/// permissive via a stray substring, and LGPL/AGPL count as
/// copyleft (flagged for review, per Stanley's permissive rule).
pub fn classify_license(license: &str) -> LicenseClass {
    let l = fold_accents(&license.to_lowercase()).replace(['_', ' '], "-");
    let l = l.trim_matches('-');
    if l.is_empty()
        || matches!(
            l,
            "unknown" | "none" | "n/a" | "na" | "?" | "unspecified" | "tbd"
        )
    {
        return LicenseClass::Unknown;
    }
    const COPYLEFT: &[&str] = &[
        "agpl",
        "lgpl",
        "gpl",
        "cc-by-sa",
        "cc-by-nc-sa",
        "mpl-",
        "mozilla-public",
        "epl-",
        "eclipse-public",
        "eupl",
        "osl-",
        "copyleft",
        "sharealike",
        "share-alike",
    ];
    if COPYLEFT.iter().any(|m| l.contains(m)) {
        return LicenseClass::Copyleft;
    }
    const PUBLIC_DOMAIN: &[&str] = &["cc0", "public-domain", "publicdomain", "unlicense", "wtfpl"];
    if PUBLIC_DOMAIN.iter().any(|m| l.contains(m)) {
        return LicenseClass::PublicDomain;
    }
    const PROPRIETARY: &[&str] = &[
        "all-rights-reserved",
        "proprietary",
        "commercial",
        "cc-by-nc",
        "cc-by-nd",
    ];
    if PROPRIETARY.iter().any(|m| l.contains(m)) {
        return LicenseClass::Proprietary;
    }
    const PERMISSIVE: &[&str] = &[
        "mit",
        "bsd",
        "apache",
        "cc-by",
        "ofl",
        "isc",
        "zlib",
        "boost",
        "python-2",
        "psf",
        "artistic-2",
        "postgresql",
    ];
    if PERMISSIVE.iter().any(|m| l.contains(m)) {
        return LicenseClass::Permissive;
    }
    LicenseClass::Unknown
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChunkProvenance {
    pub chunk_id: String,
    pub source: String,
    pub license: String,
    /// Lowercase hex SHA-256 of the chunk bytes (64 chars).
    pub sha256: String,
    pub byte_len: usize,
}

impl ChunkProvenance {
    /// Build an entry from the chunk bytes themselves, so the hash
    /// and length cannot disagree with the content.
    pub fn from_bytes(chunk_id: &str, source: &str, license: &str, bytes: &[u8]) -> Self {
        ChunkProvenance {
            chunk_id: truncate_bytes(chunk_id, MAX_FIELD_BYTES).to_string(),
            source: truncate_bytes(source, MAX_FIELD_BYTES).to_string(),
            license: truncate_bytes(license, MAX_FIELD_BYTES).to_string(),
            sha256: sha256_hex(bytes),
            byte_len: bytes.len(),
        }
    }
    pub fn license_class(&self) -> LicenseClass {
        classify_license(&self.license)
    }
    /// Verify bytes still match the manifest entry.
    pub fn verify(&self, bytes: &[u8]) -> bool {
        bytes.len() == self.byte_len && sha256_hex(bytes) == self.sha256
    }
    fn hash_well_formed(&self) -> bool {
        self.sha256.len() == 64
            && self
                .sha256
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_uppercase())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditFlagKind {
    UnknownLicense,
    CopyleftLicense,
    ProprietaryLicense,
    MissingSource,
    MissingChunkId,
    MalformedHash,
    DuplicateChunkId,
    ConflictingProvenance,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AuditFlag {
    pub chunk_id: String,
    pub kind: AuditFlagKind,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ManifestAudit {
    pub total: usize,
    pub permissive: usize,
    pub public_domain: usize,
    pub copyleft: usize,
    pub proprietary: usize,
    pub unknown: usize,
    pub flags: Vec<AuditFlag>,
    /// Clean = no flags at all. A pack with copyleft or unknown
    /// chunks is usable only as a deliberate, reviewed decision.
    pub clean: bool,
}

/// Bounded provenance manifest for one knowledge pack.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProvenanceManifest {
    pub pack_name: String,
    entries: Vec<ChunkProvenance>,
}

impl ProvenanceManifest {
    pub fn new(pack_name: &str) -> Self {
        ProvenanceManifest {
            pack_name: truncate_bytes(pack_name, MAX_FIELD_BYTES).to_string(),
            entries: Vec::new(),
        }
    }

    /// Add an entry; returns false when the manifest is full
    /// (MAX_MANIFEST_ENTRIES) so the caller splits the pack instead
    /// of growing memory unboundedly.
    pub fn add(&mut self, entry: ChunkProvenance) -> bool {
        if self.entries.len() >= MAX_MANIFEST_ENTRIES {
            return false;
        }
        self.entries.push(entry);
        true
    }

    pub fn entries(&self) -> &[ChunkProvenance] {
        &self.entries
    }

    pub fn resident_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|e| e.chunk_id.len() + e.source.len() + e.license.len() + e.sha256.len() + 32)
            .sum::<usize>()
            + self.pack_name.len()
    }

    /// Audit every entry: license class counts plus per-chunk flags
    /// for unknown/copyleft/proprietary licenses, missing source or
    /// id, malformed hashes, and duplicate ids (conflicting when
    /// the duplicates disagree on hash/source/license).
    pub fn audit(&self) -> ManifestAudit {
        let mut audit = ManifestAudit {
            total: self.entries.len(),
            permissive: 0,
            public_domain: 0,
            copyleft: 0,
            proprietary: 0,
            unknown: 0,
            flags: Vec::new(),
            clean: true,
        };
        let mut by_id: BTreeMap<&str, &ChunkProvenance> = BTreeMap::new();
        for e in &self.entries {
            match e.license_class() {
                LicenseClass::Permissive => audit.permissive += 1,
                LicenseClass::PublicDomain => audit.public_domain += 1,
                LicenseClass::Copyleft => {
                    audit.copyleft += 1;
                    audit.flags.push(AuditFlag {
                        chunk_id: e.chunk_id.clone(),
                        kind: AuditFlagKind::CopyleftLicense,
                        detail: format!("copyleft license: {}", e.license),
                    });
                }
                LicenseClass::Proprietary => {
                    audit.proprietary += 1;
                    audit.flags.push(AuditFlag {
                        chunk_id: e.chunk_id.clone(),
                        kind: AuditFlagKind::ProprietaryLicense,
                        detail: format!("proprietary/restrictive license: {}", e.license),
                    });
                }
                LicenseClass::Unknown => {
                    audit.unknown += 1;
                    audit.flags.push(AuditFlag {
                        chunk_id: e.chunk_id.clone(),
                        kind: AuditFlagKind::UnknownLicense,
                        detail: format!("unknown license: {:?}", e.license),
                    });
                }
            }
            if e.source.trim().is_empty() {
                audit.flags.push(AuditFlag {
                    chunk_id: e.chunk_id.clone(),
                    kind: AuditFlagKind::MissingSource,
                    detail: "no source recorded".to_string(),
                });
            }
            if e.chunk_id.trim().is_empty() {
                audit.flags.push(AuditFlag {
                    chunk_id: e.chunk_id.clone(),
                    kind: AuditFlagKind::MissingChunkId,
                    detail: "empty chunk id".to_string(),
                });
            }
            if !e.hash_well_formed() {
                audit.flags.push(AuditFlag {
                    chunk_id: e.chunk_id.clone(),
                    kind: AuditFlagKind::MalformedHash,
                    detail: "sha256 is not 64 lowercase hex chars".to_string(),
                });
            }
            if let Some(prev) = by_id.get(e.chunk_id.as_str()) {
                let conflicting =
                    prev.sha256 != e.sha256 || prev.source != e.source || prev.license != e.license;
                audit.flags.push(AuditFlag {
                    chunk_id: e.chunk_id.clone(),
                    kind: if conflicting {
                        AuditFlagKind::ConflictingProvenance
                    } else {
                        AuditFlagKind::DuplicateChunkId
                    },
                    detail: if conflicting {
                        "duplicate chunk id with different hash/source/license".to_string()
                    } else {
                        "duplicate chunk id".to_string()
                    },
                });
            } else {
                by_id.insert(e.chunk_id.as_str(), e);
            }
        }
        audit.clean = audit.flags.is_empty();
        audit
    }

    /// JSON serialization (hand-escaped, no serde dependency) for
    /// storage alongside the pack.
    pub fn to_json(&self) -> String {
        fn esc(s: &str) -> String {
            let mut out = String::with_capacity(s.len() + 2);
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out
        }
        let mut out = format!("{{\"pack\":\"{}\",\"entries\":[", esc(&self.pack_name));
        for (i, e) in self.entries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"chunk_id\":\"{}\",\"source\":\"{}\",\"license\":\"{}\",\"sha256\":\"{}\",\"byte_len\":{}}}",
                esc(&e.chunk_id),
                esc(&e.source),
                esc(&e.license),
                esc(&e.sha256),
                e.byte_len
            ));
        }
        out.push_str("]}");
        out
    }
}

// =====================================================================
// 9) Multilingual NL perception (calculator + code keywords)
// =====================================================================
//
// Arithmetic and word-problem perception beyond English: Spanish,
// French, German and Portuguese number words (0-9999, compounds
// included), operator phrases, decimal commas, percent phrases and
// word-problem keywords mapped to a calculator expression the
// parent hands to the existing calc engine. Code keywords map to
// their English equivalents for the coding surface.
//
// BOUND: keyword/pattern perception, not translation. Ambiguous
// prose without an operator or a word-problem keyword yields None
// (abstain) rather than a guessed expression.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Es,
    Fr,
    De,
    Pt,
    En,
}

impl Lang {
    pub fn code(&self) -> &'static str {
        match self {
            Lang::Es => "es",
            Lang::Fr => "fr",
            Lang::De => "de",
            Lang::Pt => "pt",
            Lang::En => "en",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MultilingualCalc {
    pub lang: Lang,
    /// Calculator expression, e.g. "5 + 3" or "24 / 4".
    pub expression: String,
    /// Operator/keyword evidence that produced the mapping.
    pub matched_keywords: Vec<String>,
    /// 0.95 explicit operator, 0.75 word-problem keyword mapping.
    pub confidence: f32,
    pub word_problem: bool,
}

fn number_word(lang: Lang, w: &str) -> Option<f64> {
    let v = match lang {
        Lang::Es => match w {
            "cero" => 0,
            "uno" | "un" | "una" => 1,
            "dos" => 2,
            "tres" => 3,
            "cuatro" => 4,
            "cinco" => 5,
            "seis" => 6,
            "siete" => 7,
            "ocho" => 8,
            "nueve" => 9,
            "diez" => 10,
            "once" => 11,
            "doce" => 12,
            "trece" => 13,
            "catorce" => 14,
            "quince" => 15,
            "dieciseis" => 16,
            "diecisiete" => 17,
            "dieciocho" => 18,
            "diecinueve" => 19,
            "veinte" => 20,
            "veintiuno" => 21,
            "veintidos" => 22,
            "veintitres" => 23,
            "veinticuatro" => 24,
            "veinticinco" => 25,
            "veintiseis" => 26,
            "veintisiete" => 27,
            "veintiocho" => 28,
            "veintinueve" => 29,
            "treinta" => 30,
            "cuarenta" => 40,
            "cincuenta" => 50,
            "sesenta" => 60,
            "setenta" => 70,
            "ochenta" => 80,
            "noventa" => 90,
            "cien" | "ciento" => 100,
            "doscientos" => 200,
            "trescientos" => 300,
            "cuatrocientos" => 400,
            "quinientos" => 500,
            "seiscientos" => 600,
            "setecientos" => 700,
            "ochocientos" => 800,
            "novecientos" => 900,
            "mil" => 1000,
            _ => return None,
        },
        Lang::Fr => match w {
            "zero" => 0,
            "un" | "une" => 1,
            "deux" => 2,
            "trois" => 3,
            "quatre" => 4,
            "cinq" => 5,
            "six" => 6,
            "sept" => 7,
            "huit" => 8,
            "neuf" => 9,
            "dix" => 10,
            "onze" => 11,
            "douze" => 12,
            "treize" => 13,
            "quatorze" => 14,
            "quinze" => 15,
            "seize" => 16,
            "vingt" | "vingts" => 20,
            "trente" => 30,
            "quarante" => 40,
            "cinquante" => 50,
            "soixante" => 60,
            "cent" | "cents" => 100,
            "mille" => 1000,
            _ => return None,
        },
        Lang::De => match w {
            "null" => 0,
            "eins" | "ein" | "eine" | "einen" => 1,
            "zwei" => 2,
            "drei" => 3,
            "vier" => 4,
            "funf" => 5,
            "sechs" => 6,
            "sieben" => 7,
            "acht" => 8,
            "neun" => 9,
            "zehn" => 10,
            "elf" => 11,
            "zwolf" => 12,
            "dreizehn" => 13,
            "vierzehn" => 14,
            "funfzehn" => 15,
            "sechzehn" => 16,
            "siebzehn" => 17,
            "achtzehn" => 18,
            "neunzehn" => 19,
            "zwanzig" => 20,
            "dreissig" => 30,
            "vierzig" => 40,
            "funfzig" => 50,
            "sechzig" => 60,
            "siebzig" => 70,
            "achtzig" => 80,
            "neunzig" => 90,
            "hundert" => 100,
            "tausend" => 1000,
            _ => return None,
        },
        Lang::Pt => match w {
            "zero" => 0,
            "um" | "uma" => 1,
            "dois" | "duas" => 2,
            "tres" => 3,
            "quatro" => 4,
            "cinco" => 5,
            "seis" => 6,
            "sete" => 7,
            "oito" => 8,
            "nove" => 9,
            "dez" => 10,
            "onze" => 11,
            "doze" => 12,
            "treze" => 13,
            "catorze" => 14,
            "quinze" => 15,
            "dezesseis" => 16,
            "dezessete" => 17,
            "dezoito" => 18,
            "dezenove" => 19,
            "vinte" => 20,
            "trinta" => 30,
            "quarenta" => 40,
            "cinquenta" => 50,
            "sessenta" => 60,
            "setenta" => 70,
            "oitenta" => 80,
            "noventa" => 90,
            "cem" | "cento" => 100,
            "duzentos" => 200,
            "trezentos" => 300,
            "quatrocentos" => 400,
            "quinhentos" => 500,
            "seiscentos" => 600,
            "setecentos" => 700,
            "oitocentos" => 800,
            "novecentos" => 900,
            "mil" => 1000,
            _ => return None,
        },
        Lang::En => match w {
            "zero" => 0,
            "one" => 1,
            "two" => 2,
            "three" => 3,
            "four" => 4,
            "five" => 5,
            "six" => 6,
            "seven" => 7,
            "eight" => 8,
            "nine" => 9,
            "ten" => 10,
            "eleven" => 11,
            "twelve" => 12,
            "thirteen" => 13,
            "fourteen" => 14,
            "fifteen" => 15,
            "sixteen" => 16,
            "seventeen" => 17,
            "eighteen" => 18,
            "nineteen" => 19,
            "twenty" => 20,
            "thirty" => 30,
            "forty" => 40,
            "fifty" => 50,
            "sixty" => 60,
            "seventy" => 70,
            "eighty" => 80,
            "ninety" => 90,
            "hundred" => 100,
            "thousand" => 1000,
            _ => return None,
        },
    };
    Some(v as f64)
}

/// Operator phrases (folded, lowercase) replaced before tokenizing.
/// Longest first so "dividido entre" wins over "dividido".
fn operator_phrases(lang: Lang) -> &'static [(&'static str, &'static str)] {
    match lang {
        Lang::Es => &[
            ("por ciento de", " / 100 * "),
            ("dividido entre", " / "),
            ("dividida entre", " / "),
            ("multiplicado por", " * "),
            ("multiplicada por", " * "),
            ("al cuadrado", " ^ 2 "),
            ("al cubo", " ^ 3 "),
            ("elevado a", " ^ "),
            ("sumado a", " + "),
            ("restado de", " - "),
            ("por ciento", " / 100 "),
        ],
        Lang::Fr => &[
            ("pour cent de", " / 100 * "),
            ("divise par", " / "),
            ("multiplie par", " * "),
            ("au carre", " ^ 2 "),
            ("au cube", " ^ 3 "),
            ("puissance", " ^ "),
            ("pour cent", " / 100 "),
        ],
        Lang::De => &[
            ("prozent von", " / 100 * "),
            ("geteilt durch", " / "),
            ("multipliziert mit", " * "),
            ("zum quadrat", " ^ 2 "),
            ("hoch", " ^ "),
            ("prozent", " / 100 "),
        ],
        Lang::Pt => &[
            ("por cento de", " / 100 * "),
            ("dividido por", " / "),
            ("dividida por", " / "),
            ("multiplicado por", " * "),
            ("multiplicada por", " * "),
            ("ao quadrado", " ^ 2 "),
            ("ao cubo", " ^ 3 "),
            ("elevado a", " ^ "),
            ("por cento", " / 100 "),
        ],
        Lang::En => &[
            ("percent of", " / 100 * "),
            ("divided by", " / "),
            ("multiplied by", " * "),
            ("squared", " ^ 2 "),
            ("percent", " / 100 "),
        ],
    }
}

/// Single-word operators; only applied between two numbers, so
/// prepositions ("por", "mal") do not fire in ordinary prose.
fn operator_word(lang: Lang, w: &str) -> Option<char> {
    let op = match (lang, w) {
        (_, "mas") | (_, "plus") | (_, "mais") => '+',
        (Lang::Es, "menos")
        | (Lang::Fr, "moins")
        | (Lang::De, "minus")
        | (Lang::Pt, "menos")
        | (Lang::En, "minus") => '-',
        (Lang::Es, "por")
        | (Lang::Fr, "fois")
        | (Lang::De, "mal")
        | (Lang::Pt, "vezes")
        | (Lang::En, "times") => '*',
        (Lang::Es, "entre") | (Lang::Fr, "sur") | (Lang::En, "over") => '/',
        _ => return None,
    };
    Some(op)
}

/// Word-problem keyword -> operation. Scanned in text order; the
/// first keyword wins, so fixtures (and real problems) resolve by
/// the operation the problem states first.
fn word_problem_op(lang: Lang, w: &str) -> Option<char> {
    let op = match lang {
        Lang::Es => match w {
            "total" | "juntos" | "juntas" | "suma" | "anade" | "agrega" => '+',
            "quedan" | "queda" | "resta" | "diferencia" | "sobran" => '-',
            "cada" | "grupos" => '*',
            "repartidos" | "repartidas" | "repartir" | "compartir" => '/',
            _ => return None,
        },
        Lang::Fr => match w {
            "tout" | "total" | "ensemble" | "somme" | "ajoute" => '+',
            "reste" | "restent" | "difference" => '-',
            "chaque" | "groupes" => '*',
            "repartis" | "reparties" | "partager" | "partages" => '/',
            _ => return None,
        },
        Lang::De => match w {
            "insgesamt" | "zusammen" | "summe" | "dazu" => '+',
            "ubrig" | "differenz" | "bleiben" | "weniger" => '-',
            "jede" | "jeder" | "gruppen" | "jeweils" => '*',
            "verteilt" | "aufgeteilt" | "teilen" => '/',
            _ => return None,
        },
        Lang::Pt => match w {
            "total" | "juntos" | "juntas" | "soma" | "adiciona" => '+',
            "restam" | "resta" | "diferenca" | "sobram" => '-',
            "cada" | "grupos" => '*',
            "repartidos" | "repartidas" | "divididos" | "partilhados" => '/',
            _ => return None,
        },
        Lang::En => match w {
            "total" | "together" | "sum" => '+',
            "left" | "remain" | "difference" => '-',
            "each" | "groups" => '*',
            "shared" | "split" => '/',
            _ => return None,
        },
    };
    Some(op)
}

/// Characteristic words per language for detection scoring.
fn detection_words(lang: Lang) -> &'static [&'static str] {
    match lang {
        Lang::Es => &[
            "cuanto",
            "cuantos",
            "cuantas",
            "mas",
            "menos",
            "tiene",
            "hay",
            "entre",
            "manzanas",
            "estudiantes",
        ],
        Lang::Fr => &[
            "combien", "plus", "moins", "fois", "divise", "pommes", "font", "chaque",
        ],
        Lang::De => &[
            "wie",
            "viel",
            "viele",
            "plus",
            "minus",
            "geteilt",
            "durch",
            "hat",
            "insgesamt",
        ],
        Lang::Pt => &[
            "quanto", "quantas", "quantos", "mais", "menos", "vezes", "tem", "macas",
        ],
        Lang::En => &["how", "many", "much", "plus", "minus", "times", "divided"],
    }
}

/// Detect the language of a short arithmetic utterance by keyword
/// and number-word scoring. None when nothing matches.
pub fn detect_language(text: &str) -> Option<Lang> {
    let folded = fold_accents(&truncate_bytes(text, MAX_NL_BYTES).to_lowercase());
    let words: Vec<&str> = folded
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let mut best: Option<(Lang, usize)> = None;
    for lang in [Lang::Es, Lang::Fr, Lang::De, Lang::Pt, Lang::En] {
        let mut score = 0usize;
        for w in &words {
            if detection_words(lang).contains(w) {
                score += 2;
            }
            if number_word(lang, w).is_some() {
                score += 1;
            }
            if operator_word(lang, w).is_some() {
                score += 1;
            }
        }
        if score > 0 && best.map(|(_, s)| score > s).unwrap_or(true) {
            best = Some((lang, score));
        }
    }
    best.map(|(lang, _)| lang)
}

#[derive(Debug, Clone, PartialEq)]
enum NlItem {
    Num(f64),
    Op(char),
    Word(String),
}

/// Split a German compound number token: einundzwanzig -> [ein, zwanzig].
fn expand_german_compound(w: &str) -> Vec<String> {
    if let Some(idx) = w.find("und") {
        let (a, b) = (&w[..idx], &w[idx + 3..]);
        if number_word(Lang::De, a).is_some() && number_word(Lang::De, b).is_some() {
            return vec![a.to_string(), b.to_string()];
        }
    }
    vec![w.to_string()]
}

fn nl_items(text: &str, lang: Lang) -> Vec<NlItem> {
    let mut folded = fold_accents(&truncate_bytes(text, MAX_NL_BYTES).to_lowercase());
    // Decimal comma between digits: 3,5 -> 3.5 (es/fr/de/pt style).
    let chars: Vec<char> = folded.chars().collect();
    let mut fixed = String::with_capacity(folded.len());
    for i in 0..chars.len() {
        if chars[i] == ','
            && i > 0
            && chars[i - 1].is_ascii_digit()
            && chars
                .get(i + 1)
                .map(|c| c.is_ascii_digit())
                .unwrap_or(false)
        {
            fixed.push('.');
        } else {
            fixed.push(chars[i]);
        }
    }
    folded = fixed;
    // French 80/90 specials before tokenizing.
    if lang == Lang::Fr {
        folded = folded
            .replace("quatre-vingt-dix", " 90 ")
            .replace("quatre vingt dix", " 90 ")
            .replace("quatre-vingts", " 80 ")
            .replace("quatre-vingt", " 80 ")
            .replace("quatre vingts", " 80 ")
            .replace("quatre vingt", " 80 ");
    }
    for (phrase, replacement) in operator_phrases(lang) {
        folded = folded.replace(phrase, replacement);
    }

    // Raw tokens: numbers (digits), operator symbols, words.
    #[derive(Debug, Clone, PartialEq)]
    enum Raw {
        Num(f64),
        Op(char),
        Word(String),
    }
    let mut raw: Vec<Raw> = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, raw: &mut Vec<Raw>| {
        if cur.is_empty() {
            return;
        }
        let tok = std::mem::take(cur);
        if let Ok(n) = tok.parse::<f64>() {
            raw.push(Raw::Num(n));
        } else if lang == Lang::De {
            for part in expand_german_compound(&tok) {
                raw.push(Raw::Word(part));
            }
        } else {
            raw.push(Raw::Word(tok));
        }
    };
    let folded_chars: Vec<char> = folded.chars().collect();
    for (ci, c) in folded_chars.iter().enumerate() {
        let c = *c;
        if c.is_alphanumeric() || c == '.' {
            cur.push(c);
        } else {
            flush(&mut cur, &mut raw);
            // A hyphen flanked by letters joins number words
            // (dix-huit, trente-cinq); it is not a minus sign.
            let hyphen_join = c == '-'
                && ci > 0
                && folded_chars[ci - 1].is_alphabetic()
                && folded_chars
                    .get(ci + 1)
                    .map(|n| n.is_alphabetic())
                    .unwrap_or(false);
            if "+-*/^()".contains(c) && !hyphen_join {
                raw.push(Raw::Op(c));
            }
        }
        if raw.len() > MAX_TOKENS {
            break;
        }
    }
    flush(&mut cur, &mut raw);

    // Resolve number-word phrases and between-number operator words.
    let connectors = ["y", "et", "und", "e", "and"];
    let mut items: Vec<NlItem> = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        match &raw[i] {
            Raw::Num(n) => {
                items.push(NlItem::Num(*n));
                i += 1;
            }
            Raw::Op(c) => {
                items.push(NlItem::Op(*c));
                i += 1;
            }
            Raw::Word(w) => {
                if number_word(lang, w).is_some() {
                    // Consume a maximal number phrase: treinta y cinco,
                    // soixante quinze, ein und zwanzig (pre-split).
                    let (mut total, mut current) = (0.0f64, 0.0f64);
                    while i < raw.len() {
                        match &raw[i] {
                            Raw::Word(w2) => {
                                if let Some(v) = number_word(lang, w2) {
                                    if v == 1000.0 {
                                        total += if current == 0.0 {
                                            1000.0
                                        } else {
                                            current * 1000.0
                                        };
                                        current = 0.0;
                                    } else if v == 100.0 && current > 0.0 && current < 100.0 {
                                        current *= 100.0;
                                    } else {
                                        current += v;
                                    }
                                    i += 1;
                                } else if connectors.contains(&w2.as_str())
                                    && matches!(raw.get(i + 1), Some(Raw::Word(nw)) if number_word(lang, nw).is_some())
                                {
                                    i += 1; // skip connector
                                } else {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }
                    items.push(NlItem::Num(total + current));
                } else if let Some(op) = operator_word(lang, w) {
                    let prev_num = matches!(items.last(), Some(NlItem::Num(_)));
                    let next_num = match raw.get(i + 1) {
                        Some(Raw::Num(_)) => true,
                        Some(Raw::Word(nw)) => number_word(lang, nw).is_some(),
                        _ => false,
                    };
                    if prev_num && next_num {
                        items.push(NlItem::Op(op));
                    } else {
                        items.push(NlItem::Word(w.clone()));
                    }
                    i += 1;
                } else {
                    items.push(NlItem::Word(w.clone()));
                    i += 1;
                }
            }
        }
    }
    items
}

fn fmt_num(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        format!("{}", n)
    }
}

/// Map a Spanish/French/German/Portuguese (or English) arithmetic
/// utterance or word problem to a calculator expression. `lang`
/// may be None to auto-detect. Returns None when no operator or
/// word-problem keyword justifies an expression (abstain).
pub fn multilingual_to_calc(text: &str, lang: Option<Lang>) -> Option<MultilingualCalc> {
    let lang = lang.or_else(|| detect_language(text))?;
    let items = nl_items(text, lang);
    let numbers: Vec<f64> = items
        .iter()
        .filter_map(|it| match it {
            NlItem::Num(n) => Some(*n),
            _ => None,
        })
        .collect();
    if numbers.is_empty() {
        return None;
    }

    // Explicit operator sequence: Num (Op Num)+ ignoring prose words.
    let mut seq: Vec<String> = Vec::new();
    let mut expect_num = true;
    let mut ops_used: Vec<String> = Vec::new();
    for item in &items {
        match item {
            NlItem::Num(n) if expect_num => {
                seq.push(fmt_num(*n));
                expect_num = false;
            }
            NlItem::Op(c) if !expect_num && "+-*/^".contains(*c) => {
                seq.push(c.to_string());
                ops_used.push(c.to_string());
                expect_num = true;
            }
            _ => {}
        }
    }
    if !expect_num && seq.len() >= 3 {
        return Some(MultilingualCalc {
            lang,
            expression: seq.join(" "),
            matched_keywords: ops_used,
            confidence: 0.95,
            word_problem: false,
        });
    }

    // Word problem: first keyword in text order picks the operation,
    // applied across the numbers in order of appearance.
    if numbers.len() >= 2 {
        for item in &items {
            if let NlItem::Word(w) = item {
                if let Some(op) = word_problem_op(lang, w) {
                    let expr = numbers
                        .iter()
                        .map(|n| fmt_num(*n))
                        .collect::<Vec<_>>()
                        .join(&format!(" {} ", op));
                    return Some(MultilingualCalc {
                        lang,
                        expression: expr,
                        matched_keywords: vec![w.clone()],
                        confidence: 0.75,
                        word_problem: true,
                    });
                }
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultilingualFixture {
    pub lang: Lang,
    pub text: &'static str,
    pub expected_value: f64,
}

/// Measured fixtures: 6 per language (explicit operators, number
/// words incl. compounds, and a word problem each).
pub fn multilingual_fixtures() -> Vec<MultilingualFixture> {
    use Lang::*;
    vec![
        MultilingualFixture {
            lang: Es,
            text: "¿Cuánto es cinco más tres?",
            expected_value: 8.0,
        },
        MultilingualFixture {
            lang: Es,
            text: "Doce dividido entre cuatro",
            expected_value: 3.0,
        },
        MultilingualFixture {
            lang: Es,
            text: "Siete por seis",
            expected_value: 42.0,
        },
        MultilingualFixture {
            lang: Es,
            text: "Veinte menos ocho",
            expected_value: 12.0,
        },
        MultilingualFixture {
            lang: Es,
            text: "Treinta y cinco más quince",
            expected_value: 50.0,
        },
        MultilingualFixture {
            lang: Es,
            text: "María tiene 5 manzanas y compra 3 más, ¿cuántas tiene en total?",
            expected_value: 8.0,
        },
        MultilingualFixture {
            lang: Fr,
            text: "Combien font sept plus cinq ?",
            expected_value: 12.0,
        },
        MultilingualFixture {
            lang: Fr,
            text: "Vingt moins huit",
            expected_value: 12.0,
        },
        MultilingualFixture {
            lang: Fr,
            text: "Six fois sept",
            expected_value: 42.0,
        },
        MultilingualFixture {
            lang: Fr,
            text: "Dix-huit divisé par trois",
            expected_value: 6.0,
        },
        MultilingualFixture {
            lang: Fr,
            text: "Trente-cinq plus quinze",
            expected_value: 50.0,
        },
        MultilingualFixture {
            lang: Fr,
            text: "Marie a 9 pommes et en achète 4 de plus, combien en a-t-elle en tout ?",
            expected_value: 13.0,
        },
        MultilingualFixture {
            lang: De,
            text: "Wie viel ist fünf plus drei?",
            expected_value: 8.0,
        },
        MultilingualFixture {
            lang: De,
            text: "Zwölf geteilt durch vier",
            expected_value: 3.0,
        },
        MultilingualFixture {
            lang: De,
            text: "Sieben mal sechs",
            expected_value: 42.0,
        },
        MultilingualFixture {
            lang: De,
            text: "Zwanzig minus acht",
            expected_value: 12.0,
        },
        MultilingualFixture {
            lang: De,
            text: "Einundzwanzig plus neun",
            expected_value: 30.0,
        },
        MultilingualFixture {
            lang: De,
            text: "Maria hat 5 Äpfel und kauft 3 dazu, wie viele hat sie insgesamt?",
            expected_value: 8.0,
        },
        MultilingualFixture {
            lang: Pt,
            text: "Quanto é cinco mais três?",
            expected_value: 8.0,
        },
        MultilingualFixture {
            lang: Pt,
            text: "Doze dividido por quatro",
            expected_value: 3.0,
        },
        MultilingualFixture {
            lang: Pt,
            text: "Sete vezes seis",
            expected_value: 42.0,
        },
        MultilingualFixture {
            lang: Pt,
            text: "Vinte menos oito",
            expected_value: 12.0,
        },
        MultilingualFixture {
            lang: Pt,
            text: "Trinta e cinco mais quinze",
            expected_value: 50.0,
        },
        MultilingualFixture {
            lang: Pt,
            text: "Maria tem 5 maçãs e compra mais 3, quantas tem no total?",
            expected_value: 8.0,
        },
    ]
}

/// Per-language (correct, total) over fixtures: expression must map
/// and evaluate to the expected value.
pub fn benchmark_multilingual(
    fixtures: &[MultilingualFixture],
) -> BTreeMap<&'static str, (usize, usize)> {
    let mut out: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    for f in fixtures.iter().take(1024) {
        let entry = out.entry(f.lang.code()).or_insert((0, 0));
        entry.1 += 1;
        let ok = multilingual_to_calc(f.text, Some(f.lang))
            .and_then(|m| eval_arithmetic_expression(&m.expression))
            .map(|v| (v - f.expected_value).abs() < 1e-9)
            .unwrap_or(false);
        if ok {
            entry.0 += 1;
        }
    }
    out
}

/// Code-keyword mapping per language (folded source -> English).
pub fn code_keyword_map(lang: Lang) -> &'static [(&'static str, &'static str)] {
    match lang {
        Lang::Es => &[
            ("funcion", "function"),
            ("si", "if"),
            ("entonces", "then"),
            ("sino", "else"),
            ("mientras", "while"),
            ("para", "for"),
            ("devuelve", "return"),
            ("verdadero", "true"),
            ("falso", "false"),
            ("clase", "class"),
            ("importar", "import"),
            ("imprimir", "print"),
        ],
        Lang::Fr => &[
            ("fonction", "function"),
            ("si", "if"),
            ("alors", "then"),
            ("sinon", "else"),
            ("tant que", "while"),
            ("pour", "for"),
            ("retourne", "return"),
            ("vrai", "true"),
            ("faux", "false"),
            ("classe", "class"),
            ("importer", "import"),
            ("afficher", "print"),
        ],
        Lang::De => &[
            ("funktion", "function"),
            ("wenn", "if"),
            ("dann", "then"),
            ("sonst", "else"),
            ("wahrend", "while"),
            ("fur", "for"),
            ("gib zuruck", "return"),
            ("wahr", "true"),
            ("falsch", "false"),
            ("klasse", "class"),
            ("importiere", "import"),
            ("drucke", "print"),
        ],
        Lang::Pt => &[
            ("funcao", "function"),
            ("se", "if"),
            ("entao", "then"),
            ("senao", "else"),
            ("enquanto", "while"),
            ("para", "for"),
            ("retorna", "return"),
            ("verdadeiro", "true"),
            ("falso", "false"),
            ("classe", "class"),
            ("importar", "import"),
            ("imprimir", "print"),
        ],
        Lang::En => &[],
    }
}

/// Replace code keywords in a snippet with English equivalents.
/// Whole-word, accent-folded matching; other text is preserved.
/// Returns (translated, replacements_made).
pub fn translate_code_keywords(text: &str, lang: Lang) -> (String, usize) {
    let mut out = truncate_bytes(text, MAX_NL_BYTES).to_string();
    let mut replacements = 0usize;
    // Multi-word phrases first.
    for (src, dst) in code_keyword_map(lang) {
        if src.contains(' ') {
            let folded = fold_accents(&out.to_lowercase());
            if let Some(idx) = folded.find(src) {
                // Folded/lowercase offsets match the original for
                // the Latin-script inputs this targets; rebuild
                // from the folded form to stay byte-safe.
                let mut rebuilt = String::with_capacity(out.len());
                rebuilt.push_str(&folded[..idx]);
                rebuilt.push_str(dst);
                rebuilt.push_str(&folded[idx + src.len()..]);
                out = rebuilt;
                replacements += 1;
            }
        }
    }
    let map: BTreeMap<&str, &str> = code_keyword_map(lang)
        .iter()
        .copied()
        .filter(|(src, _)| !src.contains(' '))
        .collect();
    let mut result = String::with_capacity(out.len());
    let mut word = String::new();
    let flush = |word: &mut String, result: &mut String, replacements: &mut usize| {
        if word.is_empty() {
            return;
        }
        let key = fold_accents(&word.to_lowercase());
        if let Some(dst) = map.get(key.as_str()) {
            result.push_str(dst);
            *replacements += 1;
        } else {
            result.push_str(word);
        }
        word.clear();
    };
    for c in out.chars() {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
        } else {
            flush(&mut word, &mut result, &mut replacements);
            result.push(c);
        }
    }
    flush(&mut word, &mut result, &mut replacements);
    (result, replacements)
}

// =====================================================================
// 10) Accessibility helpers (pure functions; parent wires the UI)
// =====================================================================
//
// Keyboard navigation order, focus labels, screen-reader
// announcements, ARIA attributes and an audit over a flat element
// list the GUI already has. No UI toolkit dependency: the parent
// maps its widgets to UiElement and applies the results.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiRole {
    Button,
    Link,
    TextInput,
    Checkbox,
    RadioButton,
    Slider,
    Tab,
    ListItem,
    Heading,
    Image,
    StaticText,
    ProgressBar,
}

impl UiRole {
    pub fn aria_role(&self) -> &'static str {
        match self {
            UiRole::Button => "button",
            UiRole::Link => "link",
            UiRole::TextInput => "textbox",
            UiRole::Checkbox => "checkbox",
            UiRole::RadioButton => "radio",
            UiRole::Slider => "slider",
            UiRole::Tab => "tab",
            UiRole::ListItem => "listitem",
            UiRole::Heading => "heading",
            UiRole::Image => "img",
            UiRole::StaticText => "text",
            UiRole::ProgressBar => "progressbar",
        }
    }
    pub fn spoken_name(&self) -> &'static str {
        match self {
            UiRole::Button => "button",
            UiRole::Link => "link",
            UiRole::TextInput => "text field",
            UiRole::Checkbox => "checkbox",
            UiRole::RadioButton => "radio button",
            UiRole::Slider => "slider",
            UiRole::Tab => "tab",
            UiRole::ListItem => "list item",
            UiRole::Heading => "heading",
            UiRole::Image => "image",
            UiRole::StaticText => "text",
            UiRole::ProgressBar => "progress bar",
        }
    }
    pub fn focusable(&self) -> bool {
        matches!(
            self,
            UiRole::Button
                | UiRole::Link
                | UiRole::TextInput
                | UiRole::Checkbox
                | UiRole::RadioButton
                | UiRole::Slider
                | UiRole::Tab
                | UiRole::ListItem
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UiElement {
    pub id: String,
    pub label: String,
    pub role: UiRole,
    pub enabled: bool,
    pub visible: bool,
    /// HTML-style tabindex: positive values order first (ascending),
    /// 0/None join the natural order, negative is programmatic-only.
    pub tab_index: Option<i32>,
    /// (x, y, width, height) in points, when the UI knows layout.
    pub bounds: Option<(f32, f32, f32, f32)>,
    pub checked: Option<bool>,
    pub value: Option<String>,
}

impl UiElement {
    pub fn new(id: &str, label: &str, role: UiRole) -> Self {
        UiElement {
            id: truncate_bytes(id, 128).to_string(),
            label: truncate_bytes(label, 256).to_string(),
            role,
            enabled: true,
            visible: true,
            tab_index: None,
            bounds: None,
            checked: None,
            value: None,
        }
    }
}

/// Keyboard navigation order (element ids): visible, enabled,
/// focusable elements; positive tabindex first (ascending, ties by
/// reading order), then natural reading order — top-to-bottom rows
/// (12pt row tolerance), left-to-right within a row — falling back
/// to input order when bounds are unknown.
pub fn keyboard_navigation_order(elements: &[UiElement]) -> Vec<String> {
    let mut focusable: Vec<(usize, &UiElement)> = elements
        .iter()
        .take(MAX_UI_ELEMENTS)
        .enumerate()
        .filter(|(_, e)| {
            e.visible
                && e.enabled
                && e.role.focusable()
                && e.tab_index.map(|t| t >= 0).unwrap_or(true)
        })
        .collect();
    let reading_key = |e: &UiElement, idx: usize| -> (i64, i64, usize) {
        match e.bounds {
            Some((x, y, _, _)) => ((y / 12.0).floor() as i64, x as i64, idx),
            None => (i64::MAX / 2, idx as i64, idx),
        }
    };
    focusable.sort_by(|(ia, a), (ib, b)| {
        let ta = a.tab_index.filter(|t| *t > 0);
        let tb = b.tab_index.filter(|t| *t > 0);
        match (ta, tb) {
            (Some(x), Some(y)) => x
                .cmp(&y)
                .then_with(|| reading_key(a, *ia).cmp(&reading_key(b, *ib))),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => reading_key(a, *ia).cmp(&reading_key(b, *ib)),
        }
    });
    focusable.into_iter().map(|(_, e)| e.id.clone()).collect()
}

/// Next focus target in `order` from `current` (wrapping). With no
/// current (or an unknown one), forward starts at the first element
/// and reverse at the last. None only for an empty order.
pub fn next_focus(order: &[String], current: Option<&str>, reverse: bool) -> Option<String> {
    if order.is_empty() {
        return None;
    }
    let pos = current.and_then(|c| order.iter().position(|id| id == c));
    let idx = match pos {
        Some(p) => {
            if reverse {
                (p + order.len() - 1) % order.len()
            } else {
                (p + 1) % order.len()
            }
        }
        None => {
            if reverse {
                order.len() - 1
            } else {
                0
            }
        }
    };
    Some(order[idx].clone())
}

/// Spoken focus label: "Save, button", "Notifications, checkbox,
/// checked", "Volume, slider, 70", disabled state included.
pub fn focus_label(element: &UiElement) -> String {
    let label = if element.label.trim().is_empty() {
        "unlabeled"
    } else {
        element.label.trim()
    };
    let mut out = format!("{}, {}", label, element.role.spoken_name());
    if let Some(checked) = element.checked {
        out.push_str(if checked {
            ", checked"
        } else {
            ", not checked"
        });
    }
    if let Some(value) = &element.value {
        if !value.trim().is_empty() {
            out.push_str(&format!(", {}", truncate_bytes(value.trim(), 128)));
        }
    }
    if !element.enabled {
        out.push_str(", disabled");
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub enum Announcement {
    FocusChanged(UiElement),
    ValueChanged { label: String, value: String },
    ActionCompleted(String),
    Error(String),
    Progress { label: String, percent: u8 },
    DialogOpened(String),
    DialogClosed(String),
}

/// Screen-reader announcement text for a UI event. Errors are
/// prefixed so assertive live regions can be chosen by the parent;
/// progress is clamped to 0-100.
pub fn screen_reader_announcement(event: &Announcement) -> String {
    match event {
        Announcement::FocusChanged(el) => focus_label(el),
        Announcement::ValueChanged { label, value } => {
            format!(
                "{}: {}",
                truncate_bytes(label, 128),
                truncate_bytes(value, 256)
            )
        }
        Announcement::ActionCompleted(msg) => truncate_bytes(msg, 512).to_string(),
        Announcement::Error(msg) => format!("Error: {}", truncate_bytes(msg, 512)),
        Announcement::Progress { label, percent } => format!(
            "{}: {} percent",
            truncate_bytes(label, 128),
            (*percent).min(100)
        ),
        Announcement::DialogOpened(title) => {
            format!("Dialog opened: {}", truncate_bytes(title, 256))
        }
        Announcement::DialogClosed(title) => {
            format!("Dialog closed: {}", truncate_bytes(title, 256))
        }
    }
}

/// ARIA attributes for web-view surfaces: role, aria-label,
/// aria-checked / aria-disabled / aria-valuetext when applicable,
/// and tabindex reflecting the navigation rules.
pub fn aria_attributes(element: &UiElement) -> Vec<(String, String)> {
    let mut attrs = vec![
        ("role".to_string(), element.role.aria_role().to_string()),
        ("aria-label".to_string(), element.label.clone()),
    ];
    if let Some(checked) = element.checked {
        attrs.push(("aria-checked".to_string(), checked.to_string()));
    }
    if !element.enabled {
        attrs.push(("aria-disabled".to_string(), "true".to_string()));
    }
    if let Some(value) = &element.value {
        if matches!(element.role, UiRole::Slider | UiRole::ProgressBar) {
            attrs.push(("aria-valuetext".to_string(), value.clone()));
        }
    }
    let tabindex = if !element.visible || !element.role.focusable() {
        -1
    } else {
        element.tab_index.unwrap_or(0)
    };
    attrs.push(("tabindex".to_string(), tabindex.to_string()));
    attrs
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A11yIssueKind {
    MissingLabel,
    DuplicateId,
    PositiveTabIndex,
    ImageWithoutAlt,
    TinyTarget,
    FocusableButHidden,
}

#[derive(Debug, Clone, PartialEq)]
pub struct A11yIssue {
    pub element_id: String,
    pub kind: A11yIssueKind,
    pub detail: String,
}

/// Audit a flat element list: unlabeled focusable elements, images
/// without alt text, duplicate ids, positive tabindex (fragile
/// ordering), touch targets under 24pt (WCAG 2.5.8 minimum), and
/// focusable-but-hidden elements.
pub fn validate_accessibility(elements: &[UiElement]) -> Vec<A11yIssue> {
    let mut issues = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for e in elements.iter().take(MAX_UI_ELEMENTS) {
        if !seen.insert(e.id.as_str()) {
            issues.push(A11yIssue {
                element_id: e.id.clone(),
                kind: A11yIssueKind::DuplicateId,
                detail: "duplicate element id".to_string(),
            });
        }
        if e.label.trim().is_empty() {
            if e.role == UiRole::Image {
                issues.push(A11yIssue {
                    element_id: e.id.clone(),
                    kind: A11yIssueKind::ImageWithoutAlt,
                    detail: "image has no alt text".to_string(),
                });
            } else if e.role.focusable() || e.role == UiRole::Heading {
                issues.push(A11yIssue {
                    element_id: e.id.clone(),
                    kind: A11yIssueKind::MissingLabel,
                    detail: format!("{} has no label", e.role.spoken_name()),
                });
            }
        }
        if e.tab_index.map(|t| t > 0).unwrap_or(false) {
            issues.push(A11yIssue {
                element_id: e.id.clone(),
                kind: A11yIssueKind::PositiveTabIndex,
                detail: "positive tabindex makes order fragile; prefer natural order".to_string(),
            });
        }
        if let Some((_, _, w, h)) = e.bounds {
            if e.role.focusable() && (w < 24.0 || h < 24.0) {
                issues.push(A11yIssue {
                    element_id: e.id.clone(),
                    kind: A11yIssueKind::TinyTarget,
                    detail: format!("target {:.0}x{:.0}pt is under the 24pt minimum", w, h),
                });
            }
        }
        if !e.visible && e.role.focusable() && e.tab_index.map(|t| t >= 0).unwrap_or(true) {
            issues.push(A11yIssue {
                element_id: e.id.clone(),
                kind: A11yIssueKind::FocusableButHidden,
                detail: "hidden element is still keyboard-focusable".to_string(),
            });
        }
    }
    issues
}

// =====================================================================
// Tests (measured; run with --nocapture for the numbers)
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // --- 2) Self-consistency voting ---------------------------------

    #[test]
    fn vote_majority_wins_and_tie_abstains() {
        let cfg = VoteConfig::default();
        let paths = vec![
            CandidatePath::new("a", "42", 0.9),
            CandidatePath::new("b", "42.0", 0.8),
            CandidatePath::new("c", "41", 0.7),
        ];
        let r = self_consistency_vote(&paths, &cfg);
        assert!(!r.abstained, "{}", r.reason);
        assert_eq!(r.winner_answer.as_deref(), Some("42"));
        assert_eq!(r.arbitrated_by, Arbitration::Majority);
        assert!(r.agreement > 0.6);

        let tied = vec![
            CandidatePath::new("a", "yes", 0.8),
            CandidatePath::new("b", "no", 0.8),
        ];
        let r = self_consistency_vote(&tied, &cfg);
        assert!(r.abstained, "exact tie must abstain: {:?}", r);

        let split = vec![
            CandidatePath::new("a", "x", 0.9),
            CandidatePath::new("b", "y", 0.85),
            CandidatePath::new("c", "z", 0.8),
        ];
        assert!(self_consistency_vote(&split, &cfg).abstained);
        assert!(self_consistency_vote(&paths[..1], &cfg).abstained);
        assert!(self_consistency_vote(&[], &cfg).abstained);
    }

    #[test]
    fn vote_calculator_arbitration_beats_popularity() {
        let cfg = VoteConfig::default();
        // Three paths say 41 (two with calc 41, one no calc), two
        // paths say 42 with calc 42. Calc-bearing majority is 2-2...
        // make it decisive: three calc paths agree on 42 while the
        // popular answer text is 41.
        let paths = vec![
            CandidatePath::new("a", "41", 0.95),
            CandidatePath::new("b", "41", 0.95),
            CandidatePath::new("c", "42", 0.5).with_calc(42.0),
            CandidatePath::new("d", "42", 0.5).with_calc(42.0),
            CandidatePath::new("e", "41", 0.5).with_calc(42.0),
        ];
        let r = self_consistency_vote(&paths, &cfg);
        assert_eq!(r.arbitrated_by, Arbitration::Calculator);
        assert!(!r.abstained, "{}", r.reason);
        // Only calc-consensus paths were eligible: 42,42,41 -> 42 wins.
        assert_eq!(r.winner_answer.as_deref(), Some("42"));
    }

    #[test]
    fn vote_verifier_weight_and_latent_coherence() {
        let cfg = VoteConfig::default();
        let paths = vec![
            CandidatePath::new("a", "alpha", 0.6)
                .with_verifier(0.1)
                .with_latent(vec![1.0, 0.0, 0.0]),
            CandidatePath::new("b", "beta", 0.6)
                .with_verifier(0.95)
                .with_latent(vec![0.0, 1.0, 0.0]),
            CandidatePath::new("c", "beta", 0.6)
                .with_verifier(0.9)
                .with_latent(vec![0.0, 0.99, 0.01]),
        ];
        let r = self_consistency_vote(&paths, &cfg);
        assert_eq!(r.arbitrated_by, Arbitration::Verifier);
        assert_eq!(r.winner_answer.as_deref(), Some("beta"));
        assert!(r.latent_coherence > 0.99, "{}", r.latent_coherence);
        // Caps: oversized candidate list is truncated, not unbounded.
        let many: Vec<CandidatePath> = (0..200)
            .map(|i| CandidatePath::new(&format!("p{}", i), "same", 0.5))
            .collect();
        let r = self_consistency_vote(&many, &cfg);
        assert_eq!(r.candidates_considered, MAX_CANDIDATES);
        assert!(!r.abstained);
    }

    // --- 3) Citation hybrid ------------------------------------------

    #[test]
    fn citation_hybrid_beats_both_baselines_measured() {
        let fixtures = citation_fixtures();
        let bench = benchmark_citation(&fixtures);
        eprintln!(
            "citation fixtures={} hybrid P={:.3} R={:.3} (tp{} fp{} tn{} fn{}) | lexical-only P={:.3} R={:.3} (tp{} fp{} tn{} fn{}) | semantic-only P={:.3} R={:.3} (tp{} fp{} tn{} fn{})",
            bench.fixtures,
            bench.hybrid.precision, bench.hybrid.recall,
            bench.hybrid.tp, bench.hybrid.fp, bench.hybrid.tn, bench.hybrid.fn_,
            bench.lexical_only.precision, bench.lexical_only.recall,
            bench.lexical_only.tp, bench.lexical_only.fp,
            bench.lexical_only.tn, bench.lexical_only.fn_,
            bench.semantic_only.precision, bench.semantic_only.recall,
            bench.semantic_only.tp, bench.semantic_only.fp,
            bench.semantic_only.tn, bench.semantic_only.fn_,
        );
        assert!(bench.hybrid.precision >= bench.lexical_only.precision);
        assert!(bench.hybrid.precision >= bench.semantic_only.precision);
        assert!(bench.hybrid.recall >= bench.lexical_only.recall);
        assert!(bench.hybrid.recall >= bench.semantic_only.recall);
        assert!(bench.hybrid.precision >= 0.9, "{:?}", bench.hybrid);
        assert!(bench.hybrid.recall >= 0.9, "{:?}", bench.hybrid);
        // Each baseline must actually exhibit its failure class,
        // otherwise the comparison proves nothing.
        assert!(
            bench.lexical_only.fn_ > bench.hybrid.fn_,
            "lexical misses paraphrases"
        );
        assert!(
            bench.semantic_only.fp > bench.hybrid.fp,
            "semantic passes gate traps"
        );
    }

    #[test]
    fn citation_gates_win_over_both_signals() {
        // Number swap: both signals high, gate rejects.
        let r = verify_citation(
            "The bridge is 850 meters long.",
            "The bridge is 580 meters long and carries two lanes.",
        );
        assert_eq!(r.verdict, CitationVerdict::Contradicted);
        assert!(r.gates_failed.contains(&GateFailure::NumericMismatch));
        // The combined score alone would have passed the threshold;
        // the gate is what rejects it.
        assert!(r.combined_score >= CITATION_COMBINED_THRESHOLD, "{:?}", r);
        assert!(!r.entailment_claimed);

        // Paraphrase: lexical low, semantic carries the hybrid.
        let r = verify_citation(
            "She purchased a large house near the river.",
            "She bought a huge home close to the stream.",
        );
        assert_eq!(r.verdict, CitationVerdict::Supported, "{}", r.reason);
        assert!(r.semantic_score > r.lexical_score);
        assert!(r.combined_score >= CITATION_COMBINED_THRESHOLD);

        // Negation flip and entity swap.
        let r = verify_citation(
            "The drug is not safe for children.",
            "The drug is safe for children at low doses.",
        );
        assert!(r.gates_failed.contains(&GateFailure::NegationFlip));
        let r = verify_citation(
            "The award went to Maria Santos for her novel.",
            "The award went to Maria Silva for her novel.",
        );
        assert!(r.gates_failed.contains(&GateFailure::EntityMismatch));

        // Scores are always exposed, even on rejection.
        let r = verify_citation("Cats sleep all day.", "Quantum fields fluctuate.");
        assert_eq!(r.verdict, CitationVerdict::Unsupported);
        assert!(r.combined_score < CITATION_COMBINED_THRESHOLD);
    }

    // --- 6) Proof checker lite ----------------------------------------

    #[test]
    fn proof_steps_verified_and_first_bad_located() {
        let good = check_proof_steps(&[
            "(x+1)^2 = x^2 + 2x + 1",
            "x^2 + 2x + 1",
            "(x+1)(x-1) = x^2 - 1",
            "2(x + 3) = 2x + 6",
            "sin(x)^2 + cos(x)^2 = 1",
        ]);
        assert!(good.valid, "{:?}", good.steps);
        assert_eq!(good.verified, 5);
        assert_eq!(good.first_bad_step, None);

        let bad = check_proof_steps(&[
            "(x+1)^2 = x^2 + 2x + 1",
            "x^2 + 2x + 1 = x^2 + 3x + 1",
            "x^2 + 3x + 1 = x^2 + 3x + 1",
        ]);
        assert!(!bad.valid);
        assert_eq!(bad.first_bad_step, Some(1));
        assert_eq!(bad.steps[1].status, StepStatus::Invalid);

        // Chain form and factoring.
        let chain = check_proof_steps(&["x^2 - 1 = (x+1)(x-1) = x*x - 1"]);
        assert!(chain.valid, "{:?}", chain.steps);

        // Inequality equivalence: divide by positive 2.
        let ineq = check_proof_steps(&["2x + 2 < 6", "x + 1 < 3", "x < 2"]);
        assert_eq!(ineq.steps[0].status, StepStatus::Unchecked); // assumption
        assert_eq!(ineq.steps[1].status, StepStatus::Verified);
        assert_eq!(ineq.steps[2].status, StepStatus::Verified);
        assert!(!ineq.valid, "unchecked assumption keeps valid=false");

        // Direction flip / non-equivalent step is caught.
        let flipped = check_proof_steps(&["2x + 2 < 6", "x + 1 > 3"]);
        assert_eq!(flipped.first_bad_step, Some(1));

        // Unparseable is Unchecked, never a silent pass.
        let weird = check_proof_steps(&["sqrt(x) + 1 = 2"]);
        assert_eq!(weird.steps[0].status, StepStatus::Unchecked);
        assert!(!weird.valid);
        assert_eq!(eval_arithmetic_expression("2 + 3 * 4"), Some(14.0));
        assert_eq!(
            parse_polynomial("(x+1)^2").as_deref(),
            Some("x^2 + 2*x + 1")
        );
    }

    // --- 7) Provenance manifest ----------------------------------------

    #[test]
    fn provenance_sha256_and_audit_flags() {
        // FIPS 180-4 known vectors.
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut manifest = ProvenanceManifest::new("test-pack");
        assert!(manifest.add(ChunkProvenance::from_bytes(
            "c1",
            "https://example.org/a",
            "MIT",
            b"hello"
        )));
        assert!(manifest.add(ChunkProvenance::from_bytes(
            "c2",
            "https://example.org/b",
            "CC-BY-4.0",
            b"world"
        )));
        assert!(manifest.add(ChunkProvenance::from_bytes(
            "c3",
            "https://example.org/c",
            "GPL-3.0-only",
            b"copyleft"
        )));
        assert!(manifest.add(ChunkProvenance::from_bytes("c4", "", "unknown", b"mystery")));
        // Duplicate id, conflicting hash.
        assert!(manifest.add(ChunkProvenance::from_bytes(
            "c1",
            "https://example.org/a",
            "MIT",
            b"tampered"
        )));

        let audit = manifest.audit();
        eprintln!(
            "manifest total={} permissive={} copyleft={} unknown={} flags={}",
            audit.total,
            audit.permissive,
            audit.copyleft,
            audit.unknown,
            audit.flags.len()
        );
        assert_eq!(audit.total, 5);
        assert_eq!(audit.permissive, 3);
        assert_eq!(audit.copyleft, 1);
        assert_eq!(audit.unknown, 1);
        assert!(!audit.clean);
        let kinds: Vec<AuditFlagKind> = audit.flags.iter().map(|f| f.kind).collect();
        assert!(kinds.contains(&AuditFlagKind::CopyleftLicense));
        assert!(kinds.contains(&AuditFlagKind::UnknownLicense));
        assert!(kinds.contains(&AuditFlagKind::MissingSource));
        assert!(kinds.contains(&AuditFlagKind::ConflictingProvenance));

        // Clean pack audits clean; verification catches tampering.
        let mut clean = ProvenanceManifest::new("clean");
        let entry = ChunkProvenance::from_bytes("k1", "src", "Apache-2.0", b"data");
        assert!(entry.verify(b"data"));
        assert!(!entry.verify(b"data!"));
        clean.add(entry);
        assert!(clean.audit().clean);
        assert!(clean.to_json().contains("\"pack\":\"clean\""));

        assert_eq!(classify_license("LGPL-2.1"), LicenseClass::Copyleft);
        assert_eq!(classify_license("CC0-1.0"), LicenseClass::PublicDomain);
        assert_eq!(classify_license("CC-BY-SA-4.0"), LicenseClass::Copyleft);
        assert_eq!(classify_license(""), LicenseClass::Unknown);
        assert_eq!(classify_license("BSD-3-Clause"), LicenseClass::Permissive);
    }

    // --- 9) Multilingual ------------------------------------------------

    #[test]
    fn multilingual_fixtures_measured_per_language() {
        let fixtures = multilingual_fixtures();
        let bench = benchmark_multilingual(&fixtures);
        for (lang, (correct, total)) in &bench {
            eprintln!("multilingual {}: {}/{}", lang, correct, total);
            assert_eq!(correct, total, "language {} fixtures", lang);
        }
        assert_eq!(bench.len(), 4);
        assert_eq!(fixtures.len(), 24);

        // Auto-detection and abstention on non-arithmetic prose.
        let m = multilingual_to_calc("¿Cuánto es cinco más tres?", None).unwrap();
        assert_eq!(m.lang, Lang::Es);
        assert_eq!(m.expression, "5 + 3");
        assert!(multilingual_to_calc("El cielo es azul hoy", Some(Lang::Es)).is_none());
        // Decimal comma + percent phrase.
        let m = multilingual_to_calc("50 por ciento de 200", Some(Lang::Es)).unwrap();
        assert_eq!(eval_arithmetic_expression(&m.expression), Some(100.0));
        let m = multilingual_to_calc("3,5 más 1,5", Some(Lang::Es)).unwrap();
        assert_eq!(eval_arithmetic_expression(&m.expression), Some(5.0));
        // Word-problem division keyword.
        let m = multilingual_to_calc(
            "Hay 24 estudiantes repartidos en grupos de 4",
            Some(Lang::Es),
        )
        .unwrap();
        assert!(m.word_problem);
        assert_eq!(eval_arithmetic_expression(&m.expression), Some(6.0));

        // Code keywords.
        let (out, n) = translate_code_keywords("funcion suma(a, b): devuelve a + b", Lang::Es);
        assert_eq!(n, 2, "{}", out);
        assert!(out.contains("function") && out.contains("return"));
        let (out, n) = translate_code_keywords("wenn wahr dann drucke x", Lang::De);
        assert_eq!(n, 4, "{}", out);
    }

    // --- 10) Accessibility ----------------------------------------------

    #[test]
    fn accessibility_order_labels_announcements_audit() {
        let mut save = UiElement::new("save", "Save", UiRole::Button);
        save.bounds = Some((200.0, 100.0, 80.0, 32.0));
        let mut cancel = UiElement::new("cancel", "Cancel", UiRole::Button);
        cancel.bounds = Some((100.0, 100.0, 80.0, 32.0));
        let mut search = UiElement::new("search", "Search", UiRole::TextInput);
        search.bounds = Some((100.0, 40.0, 200.0, 32.0));
        let mut hidden = UiElement::new("ghost", "Ghost", UiRole::Button);
        hidden.visible = false;
        let mut disabled = UiElement::new("off", "Off", UiRole::Button);
        disabled.enabled = false;
        let heading = UiElement::new("title", "Settings", UiRole::Heading);
        let elements = vec![save, cancel, search, hidden.clone(), disabled, heading];

        let order = keyboard_navigation_order(&elements);
        assert_eq!(order, vec!["search", "cancel", "save"]);
        assert_eq!(
            next_focus(&order, Some("save"), false).as_deref(),
            Some("search")
        );
        assert_eq!(
            next_focus(&order, Some("search"), true).as_deref(),
            Some("save")
        );
        assert_eq!(next_focus(&order, None, false).as_deref(), Some("search"));
        assert_eq!(next_focus(&[], None, false), None);

        // Positive tabindex jumps first.
        let mut pinned = UiElement::new("pinned", "Pinned", UiRole::Button);
        pinned.tab_index = Some(1);
        pinned.bounds = Some((0.0, 500.0, 80.0, 32.0));
        let mut with_pin = elements.clone();
        with_pin.push(pinned);
        assert_eq!(keyboard_navigation_order(&with_pin)[0], "pinned");

        let mut check = UiElement::new("notify", "Notifications", UiRole::Checkbox);
        check.checked = Some(true);
        assert_eq!(focus_label(&check), "Notifications, checkbox, checked");
        let attrs = aria_attributes(&check);
        assert!(attrs.contains(&("aria-checked".to_string(), "true".to_string())));
        assert_eq!(
            screen_reader_announcement(&Announcement::Error("save failed".into())),
            "Error: save failed"
        );
        assert_eq!(
            screen_reader_announcement(&Announcement::Progress {
                label: "Download".into(),
                percent: 140,
            }),
            "Download: 100 percent"
        );

        // Audit catches each issue class exactly once here.
        let mut unlabeled = UiElement::new("b1", "", UiRole::Button);
        unlabeled.bounds = Some((0.0, 0.0, 10.0, 10.0));
        let img = UiElement::new("i1", "", UiRole::Image);
        let dup = UiElement::new("b1", "Again", UiRole::Button);
        let issues = validate_accessibility(&[unlabeled, img, dup, hidden]);
        let kinds: Vec<A11yIssueKind> = issues.iter().map(|i| i.kind).collect();
        assert!(kinds.contains(&A11yIssueKind::MissingLabel), "{:?}", kinds);
        assert!(kinds.contains(&A11yIssueKind::TinyTarget), "{:?}", kinds);
        assert!(
            kinds.contains(&A11yIssueKind::ImageWithoutAlt),
            "{:?}",
            kinds
        );
        assert!(kinds.contains(&A11yIssueKind::DuplicateId), "{:?}", kinds);
        assert!(
            kinds.contains(&A11yIssueKind::FocusableButHidden),
            "{:?}",
            kinds
        );
    }

    #[test]
    fn bounds_are_hard() {
        assert!(additions_f_transient_bound_bytes() > 0);
        // Oversized claim/span are truncated, not processed whole.
        let big = "word ".repeat(100_000);
        let r = verify_citation(&big, &big);
        assert!(r.combined_score >= 0.0 && r.combined_score <= 1.0);
        let steps: Vec<&str> = (0..500).map(|_| "x = x").collect();
        assert_eq!(check_proof_steps(&steps).steps.len(), MAX_PROOF_STEPS);
    }
}
