//! Conversational pseudo-AI tiers (standalone, no crate deps).
//!
//! Stanley (2026-12-12): look for more conversational things to add so
//! reliance on the real generated AI (Orion-Synthexis seeded experts)
//! stays low. This module is the conversational counterpart of
//! `src/pseudo_ai.rs`: deterministic / classical mechanisms that can
//! hold the conversational surface — greetings, smalltalk, forms,
//! clarification, recall of verified answers, extractive QA/summary —
//! and fail upward (return `None`) on anything open-ended, so the
//! cascade escalates to core/experts only when generation is actually
//! needed. Nothing here generates novel content: every answer is a
//! template, a retrieved verified answer, an extracted span/sentence,
//! a slot-filled form, or a Markov continuation of a known phrase.
//!
//! Mechanisms:
//!   intent classification (hashed-hypervector centroids + compression
//!     NCD second opinion; rule patterns win when exact)
//!   dialogue state tracking (slots, pending form, topic stack,
//!     sentiment EMA, last answer/intent for repair)
//!   slot filling forms (reminder / meeting / bug-report) with
//!     validators, correction ("actually ..."), cancellation
//!   retrieval dialogue over verified history (TF-IDF cosine, only
//!     answers above a bar; unverified text is never stored)
//!   template smalltalk + persona (configurable assistant name,
//!     user-name capture/recall, capabilities, status)
//!   Markov continuation (order-2, deterministic argmax, confidence
//!     from count share; non-question prompts only)
//!   clarification / repair (vague referents, "what do you mean",
//!     repeat/rephrase, correction of the last slot)
//!   sentiment rules (lexicon + negation/intensifiers; empathy
//!     templates; crisis wording gets a fixed safe response)
//!   topic tracking (keyword lexicon + stack, "back to X",
//!     "what were we talking about")
//!   extractive summarization (sentence TF scoring, original order)
//!   paraphrase templates (synonym/contraction/structure swaps;
//!     only answers when something actually changed)
//!   extractive QA span (context passage + question -> best sentence
//!     -> typed span: who/when/where/how-many)
//!
//! Cascade wiring: `ConversationalCascade` wraps any expert closure;
//! conversational tier resolves first, expert wakes only on `None`.
//! Integration registers `pub mod conversational;` in lib.rs and puts
//! `ConversationalEngine::respond` between the pseudo-AI tier and the
//! n-gram tier in `cascade.rs` (session state lives on the engine, so
//! one engine per conversation/agent).

use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Intent {
    Greeting,
    Farewell,
    Thanks,
    Smalltalk,
    Identity,
    Capabilities,
    NameCapture,
    NameRecall,
    FormStart,
    FormFill,
    Correction,
    Cancel,
    Clarify,
    Repeat,
    Explain,
    TopicQuery,
    TopicSwitch,
    Summarize,
    Paraphrase,
    ExtractiveQa,
    Retrieval,
    Continuation,
    Sentiment,
    Affirm,
    Negate,
    Question,
    Command,
    Unknown,
}
impl Intent {
    pub fn name(&self) -> &'static str {
        match self {
            Intent::Greeting => "greeting",
            Intent::Farewell => "farewell",
            Intent::Thanks => "thanks",
            Intent::Smalltalk => "smalltalk",
            Intent::Identity => "identity",
            Intent::Capabilities => "capabilities",
            Intent::NameCapture => "name-capture",
            Intent::NameRecall => "name-recall",
            Intent::FormStart => "form-start",
            Intent::FormFill => "form-fill",
            Intent::Correction => "correction",
            Intent::Cancel => "cancel",
            Intent::Clarify => "clarify",
            Intent::Repeat => "repeat",
            Intent::Explain => "explain",
            Intent::TopicQuery => "topic-query",
            Intent::TopicSwitch => "topic-switch",
            Intent::Summarize => "summarize",
            Intent::Paraphrase => "paraphrase",
            Intent::ExtractiveQa => "extractive-qa",
            Intent::Retrieval => "retrieval",
            Intent::Continuation => "continuation",
            Intent::Sentiment => "sentiment",
            Intent::Affirm => "affirm",
            Intent::Negate => "negate",
            Intent::Question => "question",
            Intent::Command => "command",
            Intent::Unknown => "unknown",
        }
    }
    pub fn from_name(name: &str) -> Intent {
        match name {
            "greeting" => Intent::Greeting,
            "farewell" => Intent::Farewell,
            "thanks" => Intent::Thanks,
            "smalltalk" => Intent::Smalltalk,
            "identity" => Intent::Identity,
            "capabilities" => Intent::Capabilities,
            "name-capture" => Intent::NameCapture,
            "name-recall" => Intent::NameRecall,
            "form-start" => Intent::FormStart,
            "form-fill" => Intent::FormFill,
            "correction" => Intent::Correction,
            "cancel" => Intent::Cancel,
            "clarify" => Intent::Clarify,
            "repeat" => Intent::Repeat,
            "explain" => Intent::Explain,
            "topic-query" => Intent::TopicQuery,
            "topic-switch" => Intent::TopicSwitch,
            "summarize" => Intent::Summarize,
            "paraphrase" => Intent::Paraphrase,
            "extractive-qa" => Intent::ExtractiveQa,
            "retrieval" => Intent::Retrieval,
            "continuation" => Intent::Continuation,
            "sentiment" => Intent::Sentiment,
            "affirm" => Intent::Affirm,
            "negate" => Intent::Negate,
            "question" => Intent::Question,
            "command" => Intent::Command,
            _ => Intent::Unknown,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ConvAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
    pub intent: Intent,
}
fn ans(
    text: String,
    confidence: f32,
    mechanism: &'static str,
    intent: Intent,
) -> Option<ConvAnswer> {
    Some(ConvAnswer {
        text,
        confidence,
        mechanism,
        intent,
    })
}

pub fn norm(q: &str) -> String {
    q.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['?', '.', '!'])
        .to_string()
}
fn words(q: &str) -> Vec<String> {
    norm(q)
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}
const STOP: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "what", "how", "why", "when", "where", "who",
    "which", "do", "does", "did", "can", "could", "i", "you", "me", "my", "your", "it", "this",
    "that", "to", "of", "in", "on", "for", "and", "or", "please", "tell", "about", "with", "at",
    "be", "am",
];
fn stem(w: &str) -> String {
    // Light suffix stemmer so ship/shipped, file/files match in
    // retrieval + extractive QA. Deliberately crude, deterministic.
    let mut s = w.trim_end_matches("'s").to_string();
    for suf in ["ing", "ed", "es"] {
        if s.len() > suf.len() + 2 && s.ends_with(suf) {
            s.truncate(s.len() - suf.len());
            let b = s.as_bytes();
            if b.len() >= 2
                && b[b.len() - 1] == b[b.len() - 2]
                && !matches!(b[b.len() - 1], b'a' | b'e' | b'i' | b'o' | b'u')
            {
                s.pop();
            }
            return s;
        }
    }
    if s.len() > 3 && s.ends_with('s') && !s.ends_with("ss") {
        s.pop();
    }
    s
}
fn content_words(q: &str) -> Vec<String> {
    words(q)
        .into_iter()
        .filter(|w| !STOP.contains(&w.as_str()))
        .map(|w| stem(&w))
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
fn title_case(s: &str) -> String {
    s.split_whitespace()
        .map(|w| {
            let mut c = w.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

// ================= intent classification =================
// Two classical opinions: (1) hashed-hypervector centroid cosine
// (HDC-style bipolar token vectors summed per intent prototype),
// (2) compression distance (NCD over LZ77 length) to exemplar text.
// Exact rule patterns in `respond` override both; the classifier
// only routes fuzzy phrasing and reports a confidence.
const HDC_DIM: usize = 512;
fn token_vec(tok: &str) -> [i16; HDC_DIM] {
    let mut v = [0i16; HDC_DIM];
    let mut h = hash64(tok);
    for x in v.iter_mut() {
        // xorshift64* stream, deterministic per token
        h ^= h >> 12;
        h ^= h << 25;
        h ^= h >> 27;
        let r = h.wrapping_mul(0x2545F4914F6CDD1D);
        *x = if r >> 63 == 1 { 1 } else { -1 };
    }
    v
}
fn embed(q: &str) -> [f32; HDC_DIM] {
    let mut v = [0f32; HDC_DIM];
    for w in words(q) {
        let t = token_vec(&w);
        for i in 0..HDC_DIM {
            v[i] += t[i] as f32;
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
fn cosine(a: &[f32; HDC_DIM], b: &[f32; HDC_DIM]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
/// LZ77 match-length estimate (greedy, window 256): compressed size
/// proxy for NCD classification, same family as pseudo_ai::ncd.
pub fn lz_len(data: &[u8]) -> usize {
    let mut i = 0;
    let mut out = 0;
    while i < data.len() {
        let start = i.saturating_sub(256);
        let mut best = 0usize;
        for j in start..i {
            let mut k = 0;
            while i + k < data.len() && data[j + k] == data[i + k] && k < 18 {
                k += 1;
            }
            if k > best {
                best = k;
            }
        }
        if best >= 3 {
            out += 2;
            i += best;
        } else {
            out += 1;
            i += 1;
        }
    }
    out
}
pub fn ncd(a: &str, b: &str) -> f32 {
    let (ca, cb) = (lz_len(a.as_bytes()), lz_len(b.as_bytes()));
    let cab = lz_len(format!("{}{}", a, b).as_bytes());
    (cab as f32 - ca.min(cb) as f32) / ca.max(cb).max(1) as f32
}

pub struct IntentClassifier {
    prototypes: Vec<(Intent, [f32; HDC_DIM], String)>,
}
impl IntentClassifier {
    pub fn with_builtins() -> Self {
        let examples: &[(Intent, &[&str])] = &[
            (
                Intent::Greeting,
                &[
                    "hello there",
                    "hi how is it going",
                    "hey good morning",
                    "greetings friend",
                ],
            ),
            (
                Intent::Farewell,
                &[
                    "goodbye see you later",
                    "bye for now",
                    "see you tomorrow",
                    "good night",
                ],
            ),
            (
                Intent::Thanks,
                &[
                    "thank you so much",
                    "thanks a lot",
                    "appreciate it",
                    "many thanks",
                ],
            ),
            (
                Intent::Smalltalk,
                &[
                    "how are you doing today",
                    "how is your day",
                    "what is up",
                    "how do you feel",
                ],
            ),
            (
                Intent::Identity,
                &[
                    "who are you",
                    "what is your name",
                    "are you an ai",
                    "what are you",
                ],
            ),
            (
                Intent::Capabilities,
                &[
                    "what can you do",
                    "what are your capabilities",
                    "how can you help me",
                    "what do you do",
                ],
            ),
            (
                Intent::Summarize,
                &[
                    "summarize this text",
                    "give me a summary",
                    "tldr of this",
                    "shorten this passage",
                ],
            ),
            (
                Intent::Paraphrase,
                &[
                    "paraphrase this sentence",
                    "reword this please",
                    "say this differently",
                    "rewrite this in other words",
                ],
            ),
            (
                Intent::Clarify,
                &[
                    "what do you mean",
                    "i do not understand",
                    "can you clarify that",
                    "that is confusing",
                ],
            ),
            (
                Intent::Repeat,
                &[
                    "say that again",
                    "repeat please",
                    "what did you say",
                    "come again",
                ],
            ),
            (
                Intent::TopicQuery,
                &[
                    "what were we talking about",
                    "what is the topic",
                    "where were we",
                ],
            ),
            (
                Intent::Sentiment,
                &[
                    "i feel sad today",
                    "i am so happy",
                    "this is frustrating",
                    "i am angry about this",
                ],
            ),
            (
                Intent::Affirm,
                &["yes exactly", "yeah sure", "correct", "sounds good"],
            ),
            (
                Intent::Negate,
                &[
                    "no not that",
                    "nope wrong",
                    "never mind",
                    "that is not right",
                ],
            ),
        ];
        let mut prototypes = Vec::new();
        for (intent, exs) in examples {
            let mut proto = [0f32; HDC_DIM];
            for ex in *exs {
                let e = embed(ex);
                for i in 0..HDC_DIM {
                    proto[i] += e[i];
                }
            }
            let n = proto.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n > 0.0 {
                for x in proto.iter_mut() {
                    *x /= n;
                }
            }
            prototypes.push((intent.clone(), proto, exs.join(" ")));
        }
        IntentClassifier { prototypes }
    }
    /// (intent, confidence). Confidence blends centroid cosine with
    /// the NCD margin; below ~0.35 treat as Unknown upstream.
    pub fn classify(&self, q: &str) -> (Intent, f32) {
        let e = embed(q);
        let mut scored: Vec<(Intent, f32, f32)> = self
            .prototypes
            .iter()
            .map(|(i, p, ex)| (i.clone(), cosine(&e, p), ncd(&norm(q), ex)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let (intent, cos, _) = scored[0].clone();
        let margin = cos - scored[1].1;
        // NCD opinion: nearest exemplar text should agree or be close
        let ncd_best = scored
            .iter()
            .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
            .map(|s| s.0.clone())
            .unwrap_or(Intent::Unknown);
        let agree = if ncd_best == intent { 0.1 } else { 0.0 };
        let conf = (0.55 * cos.max(0.0) + 0.9 * margin.max(0.0) + agree).clamp(0.0, 0.98);
        if conf < 0.30 {
            (Intent::Unknown, conf)
        } else {
            (intent, conf)
        }
    }
    pub fn bytes(&self) -> usize {
        self.prototypes
            .iter()
            .map(|(_, _, ex)| HDC_DIM * 4 + ex.len() + 32)
            .sum()
    }
}

// ================= sentiment rules =================
const POS: &[&str] = &[
    "happy",
    "great",
    "good",
    "love",
    "awesome",
    "excellent",
    "glad",
    "wonderful",
    "fantastic",
    "pleased",
    "joy",
    "brilliant",
    "thanks",
    "thank",
    "nice",
    "cool",
    "perfect",
    "excited",
    "proud",
    "calm",
    "hopeful",
];
const NEG: &[&str] = &[
    "sad",
    "bad",
    "hate",
    "awful",
    "terrible",
    "angry",
    "frustrated",
    "frustrating",
    "annoyed",
    "worried",
    "anxious",
    "tired",
    "hurt",
    "lonely",
    "depressed",
    "miserable",
    "furious",
    "upset",
    "scared",
    "afraid",
    "boring",
    "stupid",
    "broken",
    "wrong",
    "fail",
    "failed",
];
const INTENSIFY: &[&str] = &[
    "very",
    "so",
    "really",
    "extremely",
    "totally",
    "absolutely",
    "incredibly",
];
/// Score in [-1, 1]; negation flips the next sentiment word,
/// intensifiers scale it. Pure lexicon, no generation.
pub fn sentiment(q: &str) -> f32 {
    let ws = words(q);
    let mut score = 0f32;
    let mut hits = 0usize;
    let mut negate = false;
    let mut boost = 1f32;
    for w in &ws {
        match w.as_str() {
            "not" | "no" | "never" | "don't" | "dont" | "can't" | "cant" | "isn't" | "aren't" => {
                negate = true;
                continue;
            }
            x if INTENSIFY.contains(&x) => {
                boost = 1.6;
                continue;
            }
            _ => {}
        }
        let v = if POS.contains(&w.as_str()) {
            1.0
        } else if NEG.contains(&w.as_str()) {
            -1.0
        } else {
            0.0
        };
        if v != 0.0 {
            score += v * boost * if negate { -1.0 } else { 1.0 };
            hits += 1;
            negate = false;
            boost = 1.0;
        }
    }
    if hits == 0 {
        0.0
    } else {
        (score / hits as f32).clamp(-1.0, 1.0)
    }
}
fn crisis_wording(q: &str) -> bool {
    let n = norm(q);
    [
        "kill myself",
        "end my life",
        "want to die",
        "suicide",
        "hurt myself",
        "self harm",
        "no reason to live",
    ]
    .iter()
    .any(|p| n.contains(p))
}

// ================= topic tracking =================
const TOPICS: &[(&str, &[&str])] = &[
    (
        "coding",
        &[
            "code", "rust", "python", "bug", "function", "compile", "program", "software", "git",
            "api", "debug", "error",
        ],
    ),
    (
        "models",
        &[
            "model",
            "seed",
            "expert",
            "token",
            "training",
            "weights",
            "quant",
            "llm",
            "inference",
            "chimera",
            "keimkern",
        ],
    ),
    (
        "hardware",
        &[
            "gpu", "cpu", "ram", "vram", "disk", "storage", "phone", "laptop", "3070", "android",
        ],
    ),
    (
        "schedule",
        &[
            "meeting",
            "calendar",
            "reminder",
            "tomorrow",
            "deadline",
            "appointment",
            "schedule",
        ],
    ),
    (
        "writing",
        &[
            "write", "essay", "story", "book", "chapter", "draft", "poem", "letter",
        ],
    ),
    (
        "music",
        &["music", "song", "album", "guitar", "playlist", "listen"],
    ),
    (
        "food",
        &["food", "recipe", "cook", "dinner", "lunch", "restaurant"],
    ),
    (
        "travel",
        &["travel", "flight", "hotel", "trip", "vacation", "train"],
    ),
];
pub fn detect_topic(q: &str) -> Option<&'static str> {
    let ws: HashSet<String> = words(q).into_iter().collect();
    TOPICS
        .iter()
        .map(|(t, keys)| (*t, keys.iter().filter(|k| ws.contains(**k)).count()))
        .filter(|(_, c)| *c > 0)
        .max_by_key(|(_, c)| *c)
        .map(|(t, _)| t)
}

// ================= forms / slot filling =================
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum SlotKind {
    Text,
    When,
    Who,
    Email,
    Number,
}
#[derive(Clone, Debug)]
pub struct SlotSpec {
    pub name: &'static str,
    pub prompt: &'static str,
    pub kind: SlotKind,
}
#[derive(Clone, Debug)]
pub struct FormSpec {
    pub name: &'static str,
    pub slots: Vec<SlotSpec>,
    pub done_template: &'static str,
}
fn builtin_forms() -> Vec<FormSpec> {
    vec![
        FormSpec {
            name: "reminder",
            done_template: "Reminder set: {what} — {when}.",
            slots: vec![
                SlotSpec {
                    name: "what",
                    kind: SlotKind::Text,
                    prompt: "What should I remind you about?",
                },
                SlotSpec {
                    name: "when",
                    kind: SlotKind::When,
                    prompt: "When should I remind you?",
                },
            ],
        },
        FormSpec {
            name: "meeting",
            done_template: "Meeting noted: with {who}, {when}{where_suffix}.",
            slots: vec![
                SlotSpec {
                    name: "who",
                    kind: SlotKind::Who,
                    prompt: "Who is the meeting with?",
                },
                SlotSpec {
                    name: "when",
                    kind: SlotKind::When,
                    prompt: "When is the meeting?",
                },
            ],
        },
        FormSpec {
            name: "bug-report",
            done_template: "Bug report drafted — Title: {title}. Steps: {steps}.",
            slots: vec![
                SlotSpec {
                    name: "title",
                    kind: SlotKind::Text,
                    prompt: "What is the bug title?",
                },
                SlotSpec {
                    name: "steps",
                    kind: SlotKind::Text,
                    prompt: "What are the steps to reproduce it?",
                },
            ],
        },
    ]
}
fn valid_slot(kind: SlotKind, v: &str) -> bool {
    let n = norm(v);
    if n.is_empty() {
        return false;
    }
    match kind {
        SlotKind::Text | SlotKind::Who => n.len() >= 2,
        SlotKind::Email => n.contains('@') && n.contains('.'),
        SlotKind::Number => n.chars().any(|c| c.is_ascii_digit()),
        SlotKind::When => {
            n.chars().any(|c| c.is_ascii_digit())
                || [
                    "today",
                    "tomorrow",
                    "tonight",
                    "monday",
                    "tuesday",
                    "wednesday",
                    "thursday",
                    "friday",
                    "saturday",
                    "sunday",
                    "morning",
                    "afternoon",
                    "evening",
                    "noon",
                    "next week",
                ]
                .iter()
                .any(|d| n.contains(d))
        }
    }
}
#[derive(Clone, Debug)]
struct PendingForm {
    spec: FormSpec,
    filled: HashMap<String, String>,
    last_filled: Option<String>,
}
impl PendingForm {
    fn missing(&self) -> Option<&SlotSpec> {
        self.spec
            .slots
            .iter()
            .find(|s| !self.filled.contains_key(s.name))
    }
    fn render(&self) -> String {
        let mut out = self.spec.done_template.to_string();
        for (k, v) in &self.filled {
            out = out.replace(&format!("{{{}}}", k), v);
        }
        let where_suffix = self
            .filled
            .get("where")
            .map(|w| format!(" at {}", w))
            .unwrap_or_default();
        out = out.replace("{where_suffix}", &where_suffix);
        out
    }
}

// ================= retrieval dialogue (verified history) =================
#[derive(Clone, Debug)]
pub struct VerifiedQa {
    pub question: String,
    pub answer: String,
}
pub struct RetrievalDialogue {
    pub entries: Vec<VerifiedQa>,
}
impl RetrievalDialogue {
    pub fn new() -> Self {
        RetrievalDialogue {
            entries: Vec::new(),
        }
    }
    /// Only verified answers enter: caller asserts verification
    /// (verifier-passed expert answer, user-confirmed, exact tier).
    pub fn learn_verified(&mut self, q: &str, a: &str) {
        let nq = norm(q);
        if let Some(e) = self.entries.iter_mut().find(|e| norm(&e.question) == nq) {
            e.answer = a.to_string();
        } else {
            self.entries.push(VerifiedQa {
                question: q.to_string(),
                answer: a.to_string(),
            });
        }
    }
    pub fn search(&self, q: &str) -> Option<(String, f32)> {
        if self.entries.is_empty() {
            return None;
        }
        let qw: HashSet<String> = content_words(q).into_iter().collect();
        if qw.is_empty() {
            return None;
        }
        // IDF over stored questions
        let n = self.entries.len() as f32;
        let idf = |w: &str| -> f32 {
            let df = self
                .entries
                .iter()
                .filter(|e| content_words(&e.question).iter().any(|x| x == w))
                .count() as f32;
            ((n + 1.0) / (df + 1.0)).ln() + 1.0
        };
        let qnorm: f32 = qw.iter().map(|w| idf(w).powi(2)).sum::<f32>().sqrt();
        let mut best: Option<(String, f32)> = None;
        for e in &self.entries {
            let ew: HashSet<String> = content_words(&e.question).into_iter().collect();
            let enorm: f32 = ew.iter().map(|w| idf(w).powi(2)).sum::<f32>().sqrt();
            if enorm == 0.0 || qnorm == 0.0 {
                continue;
            }
            let dot: f32 = qw.intersection(&ew).map(|w| idf(w).powi(2)).sum();
            let cos = dot / (qnorm * enorm);
            if best.as_ref().map(|(_, c)| cos > *c).unwrap_or(true) {
                best = Some((e.answer.clone(), cos));
            }
        }
        best.filter(|(_, c)| *c >= 0.55)
    }
    pub fn bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|e| e.question.len() + e.answer.len() + 48)
            .sum()
    }
}

// ================= Markov continuation =================
pub struct Markov {
    // (w1, w2) -> next word counts
    map: HashMap<(String, String), HashMap<String, usize>>,
    pub bytes: usize,
}
impl Markov {
    pub fn train(corpus: &[&str]) -> Self {
        let mut map: HashMap<(String, String), HashMap<String, usize>> = HashMap::new();
        let mut bytes = 0usize;
        for line in corpus {
            let ws = words(line);
            for w in ws.windows(3) {
                *map.entry((w[0].clone(), w[1].clone()))
                    .or_default()
                    .entry(w[2].clone())
                    .or_insert(0) += 1;
                bytes += w[2].len() + 16;
            }
        }
        Markov { map, bytes }
    }
    /// Deterministic argmax continuation; confidence = mean winner
    /// share. None when the phrase is unknown or too ambiguous.
    pub fn continue_phrase(&self, prompt: &str, max_words: usize) -> Option<(String, f32)> {
        let mut ws = words(prompt);
        if ws.len() < 2 {
            return None;
        }
        let mut out: Vec<String> = Vec::new();
        let mut shares = Vec::new();
        for _ in 0..max_words {
            let key = (ws[ws.len() - 2].clone(), ws[ws.len() - 1].clone());
            let nexts = match self.map.get(&key) {
                Some(n) => n,
                None => break, // dead end: stop, keep what we have
            };
            let total: usize = nexts.values().sum();
            // Deterministic tie-break: highest count, then
            // lexicographically smallest word.
            let mut cands: Vec<(&String, &usize)> = nexts.iter().collect();
            cands.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            let (best, count) = cands[0];
            shares.push(*count as f32 / total as f32);
            out.push(best.clone());
            ws.push(best.clone());
        }
        if out.is_empty() {
            return None;
        }
        let conf = shares.iter().sum::<f32>() / shares.len() as f32;
        if conf < 0.5 {
            return None;
        }
        Some((
            format!("{} {}", prompt.trim_end_matches(['.', ' ']), out.join(" ")),
            conf,
        ))
    }
}

// ================= extractive summary / QA / paraphrase =================
fn sentences(text: &str) -> Vec<String> {
    text.split(['.', '!', '?'])
        .map(|s| s.trim().to_string())
        .filter(|s| s.split_whitespace().count() >= 3)
        .collect()
}
/// Extractive summary: TF-scored sentences, original order, verbatim.
pub fn extractive_summary(text: &str, max_sentences: usize) -> Option<String> {
    let sents = sentences(text);
    if sents.len() < 2 {
        return None;
    }
    let mut tf: HashMap<String, usize> = HashMap::new();
    for w in content_words(text) {
        *tf.entry(w).or_insert(0) += 1;
    }
    let mut scored: Vec<(usize, f32)> = sents
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let ws = content_words(s);
            let score = ws
                .iter()
                .map(|w| *tf.get(w).unwrap_or(&0) as f32)
                .sum::<f32>()
                / ws.len().max(1) as f32;
            (i, score)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut keep: Vec<usize> = scored
        .iter()
        .take(max_sentences.min(sents.len()))
        .map(|(i, _)| *i)
        .collect();
    keep.sort();
    Some(
        keep.iter()
            .map(|i| sents[*i].clone())
            .collect::<Vec<_>>()
            .join(". ")
            + ".",
    )
}
/// Extractive QA: best-overlap sentence from context, then typed span.
pub fn extractive_qa(context: &str, question: &str) -> Option<(String, f32)> {
    let sents = sentences(context);
    if sents.is_empty() {
        return None;
    }
    let qw: HashSet<String> = content_words(question).into_iter().collect();
    if qw.is_empty() {
        return None;
    }
    let mut best: Option<(String, f32)> = None;
    for s in &sents {
        let sw: HashSet<String> = content_words(s).into_iter().collect();
        let overlap = qw.intersection(&sw).count() as f32;
        let score = overlap / (qw.len() as f32).sqrt() / (sw.len().max(1) as f32).sqrt();
        if best.as_ref().map(|(_, c)| score > *c).unwrap_or(true) {
            best = Some((s.clone(), score));
        }
    }
    let (sent, score) = best?;
    if score < 0.18 {
        return None;
    }
    let q = norm(question);
    let span = if q.starts_with("who") {
        capitalized_span(&sent)
    } else if q.starts_with("when") {
        date_span(&sent)
    } else if q.starts_with("how many") || q.starts_with("how much") {
        // Number adjacent to a queried noun wins ("23 seed files"),
        // else first number in the sentence.
        let toks: Vec<&str> = sent.split_whitespace().collect();
        let adjacent = toks
            .windows(2)
            .find(|p| p[0].chars().any(|c| c.is_ascii_digit()) && qw.contains(&stem(&norm(p[1]))))
            .map(|p| p[0]);
        adjacent
            .or_else(|| {
                toks.iter()
                    .copied()
                    .find(|w| w.chars().any(|c| c.is_ascii_digit()))
            })
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
    } else if q.starts_with("where") {
        // capitalized span after in/at/from
        let lower = sent.to_lowercase();
        [" in ", " at ", " from "]
            .iter()
            .find_map(|prep| lower.find(prep).map(|i| sent[i + prep.len()..].to_string()))
            .and_then(|rest| capitalized_span(&rest))
    } else {
        None
    };
    let conf = (0.55 + score).min(0.95);
    match span {
        Some(s) if !s.is_empty() => Some((s, conf)),
        _ => Some((sent, conf * 0.9)),
    }
}
fn capitalized_span(s: &str) -> Option<String> {
    let mut best: Vec<String> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for (i, w) in s.split_whitespace().enumerate() {
        let clean = w.trim_matches(|c: char| !c.is_alphanumeric());
        let cap = clean
            .chars()
            .next()
            .map(|c| c.is_uppercase())
            .unwrap_or(false);
        if cap && i > 0 {
            cur.push(clean.to_string());
        } else {
            if cur.len() > best.len() {
                best = cur.clone();
            }
            cur.clear();
            if cap && i == 0 { /* sentence-initial: skip */ }
        }
    }
    if cur.len() > best.len() {
        best = cur;
    }
    if best.is_empty() {
        None
    } else {
        Some(best.join(" "))
    }
}
fn date_span(s: &str) -> Option<String> {
    let months = [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ];
    let ws: Vec<&str> = s.split_whitespace().collect();
    for (i, w) in ws.iter().enumerate() {
        let clean = w
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        if months.contains(&clean.as_str()) {
            let mut span = vec![ws[i].trim_matches(',').to_string()];
            if let Some(next) = ws.get(i + 1) {
                if next.chars().any(|c| c.is_ascii_digit()) {
                    span.push(next.trim_matches(',').to_string());
                }
            }
            if let Some(next) = ws.get(i + 2) {
                if next.chars().filter(|c| c.is_ascii_digit()).count() == 4 {
                    span.push(next.trim_matches(',').to_string());
                }
            }
            return Some(span.join(" "));
        }
        if clean.chars().filter(|c| c.is_ascii_digit()).count() == 4 && clean.len() == 4 {
            return Some(clean);
        }
    }
    None
}
const SYNONYMS: &[(&str, &str)] = &[
    ("big", "large"),
    ("small", "compact"),
    ("fast", "quick"),
    ("happy", "glad"),
    ("sad", "unhappy"),
    ("good", "solid"),
    ("bad", "poor"),
    ("important", "key"),
    ("use", "apply"),
    ("make", "build"),
    ("get", "obtain"),
    ("show", "display"),
    ("help", "assist"),
    ("start", "begin"),
    ("end", "finish"),
    ("buy", "purchase"),
    ("ask", "inquire"),
    ("tell", "inform"),
    ("need", "require"),
    ("want", "wish for"),
    ("very", "highly"),
    ("really", "truly"),
    ("often", "frequently"),
    ("always", "invariably"),
];
/// Template paraphrase: synonym + contraction + politeness swaps.
/// None when nothing changed (fail upward rather than echo).
pub fn paraphrase(text: &str) -> Option<String> {
    let mut changed = false;
    let out: Vec<String> = text
        .split_whitespace()
        .filter_map(|w| {
            let punct: String = w
                .chars()
                .rev()
                .take_while(|c| !c.is_alphanumeric())
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            let core = w.trim_end_matches(|c: char| !c.is_alphanumeric());
            let lower = core.to_lowercase();
            if lower == "please" {
                changed = true;
                return None;
            }
            let replaced = match lower.as_str() {
                "don't" => Some("do not"),
                "can't" => Some("cannot"),
                "won't" => Some("will not"),
                "it's" => Some("it is"),
                "i'm" => Some("I am"),
                "you're" => Some("you are"),
                _ => SYNONYMS.iter().find(|(a, _)| *a == lower).map(|(_, b)| *b),
            };
            match replaced {
                Some(r) => {
                    changed = true;
                    let r = if core
                        .chars()
                        .next()
                        .map(|c| c.is_uppercase())
                        .unwrap_or(false)
                    {
                        title_case(r)
                    } else {
                        r.to_string()
                    };
                    Some(format!("{}{}", r, punct))
                }
                None => Some(w.to_string()),
            }
        })
        .collect();
    if changed && !out.is_empty() {
        Some(out.join(" "))
    } else {
        None
    }
}

// ================= dialogue state + engine =================
#[derive(Clone, Debug, Default)]
pub struct DialogueState {
    pub turns: usize,
    pub user_name: Option<String>,
    pub slots: HashMap<String, String>,
    pub topic_stack: Vec<String>,
    pub sentiment_ema: f32,
    pub last_intent: Option<Intent>,
    pub last_answer: Option<String>,
    pub last_mechanism: Option<&'static str>,
    pub context_passage: Option<String>,
    pub user_history: Vec<String>,
}
impl DialogueState {
    pub fn topic(&self) -> Option<&str> {
        self.topic_stack.last().map(|s| s.as_str())
    }
    fn push_topic(&mut self, t: &str) {
        if self.topic() != Some(t) {
            self.topic_stack.push(t.to_string());
            if self.topic_stack.len() > 8 {
                self.topic_stack.remove(0);
            }
        }
    }
}

pub struct ConversationalEngine {
    pub persona_name: String,
    pub state: DialogueState,
    pub classifier: IntentClassifier,
    pub retrieval: RetrievalDialogue,
    pub markov: Markov,
    forms: Vec<FormSpec>,
    pending: Option<PendingForm>,
    rotation: usize,
    pub stats: HashMap<&'static str, usize>,
    pub escalations: usize,
}
impl Default for ConversationalEngine {
    fn default() -> Self {
        Self::new("Orion-Synthexis")
    }
}
impl ConversationalEngine {
    pub fn new(persona_name: &str) -> Self {
        ConversationalEngine {
            persona_name: persona_name.to_string(),
            state: DialogueState::default(),
            classifier: IntentClassifier::with_builtins(),
            retrieval: RetrievalDialogue::new(),
            markov: Markov::train(&[
                "thank you very much for your help today",
                "thank you very much for asking",
                "good morning how are you doing today",
                "good morning how are you feeling",
                "i am doing well thanks for asking",
                "let me know if you need anything else",
                "let me know if you need more help",
                "that sounds good to me",
                "that sounds good lets do it",
                "see you later take care",
                "see you later have a good day",
            ]),
            forms: builtin_forms(),
            pending: None,
            rotation: 0,
            stats: HashMap::new(),
            escalations: 0,
        }
    }
    /// Pending slot-filling form snapshot for unified session
    /// serialization (src/session_state.rs): (form name, filled slots).
    pub fn pending_snapshot(&self) -> Option<(String, HashMap<String, String>)> {
        self.pending
            .as_ref()
            .map(|p| (p.spec.name.to_string(), p.filled.clone()))
    }
    /// Restore a pending form by builtin name; unknown names refuse
    /// (returns false, pending cleared) rather than half-applying.
    pub fn restore_pending(&mut self, name: &str, filled: HashMap<String, String>) -> bool {
        match self.forms.iter().find(|f| f.name == name) {
            Some(spec) => {
                self.pending = Some(PendingForm {
                    spec: spec.clone(),
                    filled,
                    last_filled: None,
                });
                true
            }
            None => {
                self.pending = None;
                false
            }
        }
    }
    pub fn resident_bytes(&self) -> usize {
        16384 // code/templates/tables estimate (incl. deep layer)
            + self.classifier.bytes()
            + self.retrieval.bytes()
            + self.markov.bytes
            + self.state.user_history.iter().map(|h| h.len() + 32).sum::<usize>()
            + self.state.slots.iter().map(|(k, v)| k.len() + v.len() + 48).sum::<usize>()
    }
    fn record(&mut self, a: &ConvAnswer) {
        *self.stats.entry(a.mechanism).or_insert(0) += 1;
        self.state.last_answer = Some(a.text.clone());
        self.state.last_mechanism = Some(a.mechanism);
        self.state.last_intent = Some(a.intent.clone());
    }
    fn finish(&mut self, a: Option<ConvAnswer>) -> Option<ConvAnswer> {
        match a {
            Some(a) if a.confidence >= 0.6 => {
                self.record(&a);
                Some(a)
            }
            _ => {
                self.escalations += 1;
                None
            }
        }
    }
    fn rotate<'a>(&mut self, options: &[&'a str]) -> &'a str {
        let s = options[self.rotation % options.len()];
        self.rotation += 1;
        s
    }
    fn name_suffix(&self) -> String {
        self.state
            .user_name
            .as_ref()
            .map(|n| format!(", {}", n))
            .unwrap_or_default()
    }

    /// One conversational turn. Some = resolved without generation;
    /// None = escalate to core/experts (fail-upward).
    pub fn respond(&mut self, q: &str) -> Option<ConvAnswer> {
        self.state.turns += 1;
        self.state.user_history.push(q.to_string());
        if self.state.user_history.len() > 64 {
            self.state.user_history.remove(0);
        }
        let n = norm(q);
        let sent = sentiment(q);
        self.state.sentiment_ema = 0.7 * self.state.sentiment_ema + 0.3 * sent;
        if let Some(t) = detect_topic(q) {
            self.state.push_topic(t);
        }

        // Crisis wording: fixed safe response, never escalates to a
        // generated improvisation.
        if crisis_wording(q) {
            return self.finish(ans(
                "I'm really glad you told me. You don't have to carry \
                 this alone — please reach out right now to someone you \
                 trust, or a crisis line in your country (in the US: \
                 call or text 988). If you might act on this, please \
                 contact emergency services. I'll stay here and talk \
                 with you as long as you need."
                    .into(),
                1.0,
                "crisis-template",
                Intent::Sentiment,
            ));
        }

        // Pending form consumes the turn first (dialogue state).
        if self.pending.is_some() {
            if let Some(a) = self.form_turn(q, &n) {
                return self.finish(Some(a));
            }
        }

        // Payload mechanisms (original case matters).
        let lower = q.to_lowercase();
        for pat in ["summarize:", "summarise:", "tldr:"] {
            if lower.starts_with(pat) {
                let payload = q[pat.len()..].trim();
                if let Some(s) = extractive_summary(payload, 2) {
                    return self.finish(ans(s, 0.92, "extractive-summary", Intent::Summarize));
                }
            }
        }
        for pat in ["paraphrase:", "reword:"] {
            if lower.starts_with(pat) {
                let payload = q[pat.len()..].trim();
                if let Some(s) = paraphrase(payload) {
                    return self.finish(ans(s, 0.8, "paraphrase-template", Intent::Paraphrase));
                }
                return self.finish(None);
            }
        }
        if lower.starts_with("context:") {
            self.state.context_passage = Some(q["context:".len()..].trim().to_string());
            return self.finish(ans(
                "Context noted. Ask me about it and I'll answer from \
                 the passage."
                    .into(),
                0.95,
                "context-set",
                Intent::ExtractiveQa,
            ));
        }
        for pat in ["continue:", "continue "] {
            if lower.starts_with(pat) {
                let payload = q[pat.len()..].trim();
                if let Some((s, c)) = self.markov.continue_phrase(payload, 5) {
                    return self.finish(ans(
                        s,
                        c.max(0.65),
                        "markov-continuation",
                        Intent::Continuation,
                    ));
                }
                return self.finish(None);
            }
        }

        // Name capture / recall.
        for pat in ["my name is ", "i am called ", "call me "] {
            if let Some(i) = n.find(pat) {
                let rest = &n[i + pat.len()..];
                let name: Vec<&str> = rest
                    .split_whitespace()
                    .take(2)
                    .take_while(|w| w.chars().all(|c| c.is_alphabetic()))
                    .collect();
                if !name.is_empty() {
                    let name = title_case(&name.join(" "));
                    self.state.user_name = Some(name.clone());
                    return self.finish(ans(
                        format!(
                            "Nice to meet you, {}. I'll remember that for \
                         this conversation.",
                            name
                        ),
                        0.97,
                        "slot-capture",
                        Intent::NameCapture,
                    ));
                }
            }
        }
        if n.contains("what is my name")
            || n.contains("what's my name")
            || n.contains("do you know my name")
        {
            return self.finish(match &self.state.user_name {
                Some(name) => ans(
                    format!("You're {}.", name),
                    0.98,
                    "slot-recall",
                    Intent::NameRecall,
                ),
                None => ans(
                    "You haven't told me your name yet — what \
                    should I call you?"
                        .into(),
                    0.95,
                    "slot-recall",
                    Intent::NameRecall,
                ),
            });
        }

        // Opinion/open-ended: never template-hijack, escalate.
        if n.starts_with("what do you think")
            || n.starts_with("do you think")
            || n.starts_with("in your opinion")
        {
            return self.finish(None);
        }
        // Exact smalltalk a small LLM handles (parity round).
        if n == "how are you"
            || n.starts_with("how are you ")
            || n == "how is it going"
            || n == "how do you feel"
        {
            return self.finish(ans(
                "I'm doing well, thanks for asking. Ready when you are — what shall we work on?"
                    .into(),
                0.97,
                "smalltalk-template",
                Intent::Smalltalk,
            ));
        }
        if n.contains("what is your name") || n.contains("what's your name") || n == "who are you" {
            return self.finish(ans(format!(
                "I'm {}, the combined pseudo-AI and seeded-model intelligence in Synthexis KeimKern Studio.",
                self.persona_name.clone()), 0.98, "identity-template", Intent::Identity));
        }
        if n.contains("tell me a joke") || n == "joke" || n.contains("make me laugh") {
            const JOKES: &[&str] = &[
                "Why do programmers prefer dark mode? Because light attracts bugs.",
                "Why did the developer go broke? He used up all his cache.",
                "What do you call a fish without eyes? A fsh.",
                "Why do cows have hooves instead of feet? Because they lactose.",
            ];
            let j = JOKES[self.state.turns % JOKES.len()];
            return self.finish(ans(j.into(), 0.95, "joke-template", Intent::Smalltalk));
        }

        // Form starts (with inline slot extraction where easy).
        if let Some(a) = self.try_form_start(q, &n) {
            return self.finish(Some(a));
        }

        // Topic queries / switches.
        if n.contains("what were we talking about")
            || n.contains("what are we talking about")
            || n == "where were we"
        {
            return self.finish(match self.state.topic() {
                Some(t) => ans(
                    format!(
                        "We've been talking about {}. Want to keep going \
                     with that, or switch topics?",
                        t
                    ),
                    0.93,
                    "topic-tracking",
                    Intent::TopicQuery,
                ),
                None => ans(
                    "We haven't settled on a topic yet. What \
                    would you like to talk about?"
                        .into(),
                    0.9,
                    "topic-tracking",
                    Intent::TopicQuery,
                ),
            });
        }
        for pat in ["back to ", "switch to ", "talk about "] {
            if let Some(i) = n.find(pat) {
                let rest = n[i + pat.len()..].trim();
                if let Some(t) = detect_topic(rest)
                    .or_else(|| TOPICS.iter().map(|(t, _)| *t).find(|t| rest.starts_with(t)))
                {
                    self.state.push_topic(t);
                    return self.finish(ans(
                        format!(
                            "Back to {} it is. Where would you like to \
                         pick up?",
                            t
                        ),
                        0.92,
                        "topic-tracking",
                        Intent::TopicSwitch,
                    ));
                }
            }
        }

        // Repair / clarification about the previous answer.
        if n.contains("what do you mean")
            || n == "huh"
            || n.contains("i don't understand")
            || n.contains("i do not understand")
        {
            return self.finish(match (&self.state.last_answer, self.state.last_mechanism) {
                (Some(prev), Some(mech)) => ans(
                    format!(
                        "To clarify: my last reply (\"{}\") came from the \
                     {} tier, not a generated model. Tell me which \
                     part is unclear and I'll rephrase or escalate it.",
                        prev, mech
                    ),
                    0.9,
                    "repair",
                    Intent::Clarify,
                ),
                _ => ans(
                    "Sorry — which part should I clarify?".into(),
                    0.85,
                    "repair",
                    Intent::Clarify,
                ),
            });
        }
        if [
            "say that again",
            "repeat that",
            "repeat please",
            "come again",
        ]
        .iter()
        .any(|p| n.contains(p))
        {
            return self.finish(match &self.state.last_answer {
                Some(prev) => ans(prev.clone(), 0.97, "repeat", Intent::Repeat),
                None => ans(
                    "I haven't said anything yet this \
                    conversation."
                        .into(),
                    0.9,
                    "repeat",
                    Intent::Repeat,
                ),
            });
        }
        if n == "why" || n == "why?" || n.contains("why did you say that") {
            return self.finish(match self.state.last_mechanism {
                Some(mech) => ans(
                    format!(
                        "That answer came from the {} tier — a deterministic \
                     mechanism, chosen because it could answer exactly \
                     without waking a generated model.",
                        mech
                    ),
                    0.9,
                    "repair",
                    Intent::Explain,
                ),
                None => None,
            });
        }

        // Vague referents with nothing to bind to -> clarification
        // question instead of a generated guess.
        if [
            "do it",
            "fix it",
            "that one",
            "the other one",
            "make it so",
            "go ahead with it",
            "handle it",
        ]
        .contains(&n.as_str())
        {
            let topic = self.state.topic().map(|t| t.to_string());
            return self.finish(ans(
                match topic {
                    Some(t) => format!(
                        "Just to be sure — by \"it\" do you mean the {} \
                     thing we were discussing? Tell me the specific \
                     action and I'll do it or escalate it.",
                        t
                    ),
                    None => "I want to get this right — what exactly \
                    should I do? A few more words and I'll either \
                    handle it directly or escalate it."
                        .into(),
                },
                0.9,
                "clarification",
                Intent::Clarify,
            ));
        }

        // Deep conversational layer: entity memory, follow-ups,
        // empathy, persona, topic shifts, clarification, advice.
        if let Some(a) = self.deep_answer(q, &n) {
            return self.finish(Some(a));
        }

        // Conversation summary from history (extractive).
        if n.contains("summarize our conversation")
            || n.contains("summarize this conversation")
            || n.contains("summary of our chat")
        {
            let hist = self.state.user_history.join(". ");
            if let Some(s) = extractive_summary(&hist, 2) {
                return self.finish(ans(
                    format!("From your side of the conversation: {}", s),
                    0.85,
                    "extractive-summary",
                    Intent::Summarize,
                ));
            }
            return self.finish(ans(
                "There isn't enough conversation yet to summarize.".into(),
                0.9,
                "extractive-summary",
                Intent::Summarize,
            ));
        }

        // Extractive QA against a set context passage.
        if self.state.context_passage.is_some()
            && (q.contains('?')
                || ["who", "when", "where", "what", "how"]
                    .iter()
                    .any(|w| n.starts_with(w)))
        {
            let ctx = self.state.context_passage.clone().unwrap();
            if let Some((s, c)) = extractive_qa(&ctx, q) {
                return self.finish(ans(s, c, "extractive-qa", Intent::ExtractiveQa));
            }
        }

        // Retrieval dialogue: verified history only.
        if let Some((a, c)) = self.retrieval.search(q) {
            return self.finish(ans(a, c, "retrieval-dialogue", Intent::Retrieval));
        }

        // Intent-routed templates (classifier + exact patterns).
        let (intent, conf) = self.classifier.classify(q);
        if let Some(a) = self.template_for(&intent, conf, &n, sent) {
            return self.finish(Some(a));
        }

        // Strong sentiment with no task attached: empathy template.
        if sent <= -0.5 && words(q).len() <= 12 {
            let s = self
                .rotate(&[
                    "I'm sorry it's rough right now. Want to talk about \
                 what's going on, or would a distraction help more?",
                    "That sounds hard. I'm here — tell me more, or give \
                 me a task and I'll take something off your plate.",
                ])
                .to_string();
            return self.finish(ans(s, 0.85, "sentiment-template", Intent::Sentiment));
        }
        if sent >= 0.5 && words(q).len() <= 12 {
            let s = self
                .rotate(&[
                    "Glad to hear it! What shall we do with the good mood?",
                    "Love that energy. What's next?",
                ])
                .to_string();
            return self.finish(ans(s, 0.85, "sentiment-template", Intent::Sentiment));
        }

        // Markov continuation for known non-question phrases.
        let is_question = q.contains('?')
            || [
                "what", "how", "why", "when", "where", "who", "which", "is", "can", "do",
            ]
            .iter()
            .any(|w| n.starts_with(w));
        if !is_question {
            if let Some((s, c)) = self.markov.continue_phrase(q, 4) {
                if c >= 0.75 {
                    return self.finish(ans(s, c, "markov-continuation", Intent::Continuation));
                }
            }
        }

        self.finish(None) // escalate: generation actually needed
    }

    /// Deep conversational layer (Stanley, 2026-12-12 conv+coding
    /// focus): entity/fact memory, follow-ups and backchannel,
    /// empathy/reflective listening, persona consistency, topic
    /// shifts, clarification/correction, advice frameworks, recap.
    /// Deterministic templates + dialogue state only; open-ended or
    /// opinion requests still decline upward (never template-hijack).
    fn deep_answer(&mut self, q: &str, n: &str) -> Option<ConvAnswer> {
        let name = self.name_suffix();
        let persona = self.persona_name.clone();
        let topic = self.state.topic().map(|t| t.to_string());
        // ---- entity / fact capture ----
        // (patterns, slot key, ack template with {v})
        let captures: &[(&[&str], &str, &str)] = &[
            (
                &[
                    "my dog is named ",
                    "my dog's name is ",
                    "my dogs name is ",
                    "i have a dog named ",
                    "my puppy is named ",
                ],
                "fact.dog",
                "Biscuit noted — wait, {v} noted. I'll remember your dog is {v}.",
            ),
            (
                &[
                    "my cat is named ",
                    "my cat's name is ",
                    "my cats name is ",
                    "i have a cat named ",
                    "my kitten is named ",
                ],
                "fact.cat",
                "{v} — noted. I'll remember your cat is {v}.",
            ),
            (
                &["my pet is named ", "my pet's name is "],
                "fact.pet",
                "{v} — noted, I'll remember your pet.",
            ),
            (
                &["i live in ", "i'm from ", "i am from ", "i moved to "],
                "fact.home",
                "{v} — noted. I'll remember you live in {v}.",
            ),
            (
                &[
                    "i work as a ",
                    "i work as an ",
                    "my job is ",
                    "i'm a ",
                    "i am a ",
                ],
                "fact.job",
                "A {v} — noted. I'll remember what you do.",
            ),
            (
                &[
                    "my favorite color is ",
                    "my favourite color is ",
                    "my favorite colour is ",
                ],
                "fact.favorite_color",
                "{v} — good choice. Noted as your favorite color.",
            ),
            (
                &["my favorite food is ", "my favourite food is "],
                "fact.favorite_food",
                "{v} — noted as your favorite food.",
            ),
            (
                &[
                    "my favorite movie is ",
                    "my favourite movie is ",
                    "my favorite film is ",
                ],
                "fact.favorite_movie",
                "{v} — noted as your favorite movie.",
            ),
            (
                &["my favorite book is ", "my favourite book is "],
                "fact.favorite_book",
                "{v} — noted as your favorite book.",
            ),
            (
                &["my favorite song is ", "my favourite song is "],
                "fact.favorite_song",
                "{v} — noted as your favorite song.",
            ),
            (
                &["my birthday is ", "i was born on "],
                "fact.birthday",
                "{v} — noted. I'll remember your birthday.",
            ),
            (
                &[
                    "i am learning ",
                    "i'm learning ",
                    "i am studying ",
                    "i'm studying ",
                ],
                "fact.learning",
                "Learning {v} — nice. Ask me to quiz you or explain concepts as you go.",
            ),
            (
                &["my goal is to ", "my goal is ", "i want to learn "],
                "fact.goal",
                "Goal noted: {v}. Small daily steps beat rare marathons — want a plan?",
            ),
            (
                &["i love ", "i really like ", "i like "],
                "fact.likes",
                "Noted — you like {v}.",
            ),
            (
                &["i hate ", "i dislike ", "i can't stand "],
                "fact.dislikes",
                "Noted — {v} is not your thing. I'll steer clear.",
            ),
        ];
        // "i am a <job>" only for known job-ish words (avoid "i am a bit tired")
        const JOBS: &[&str] = &[
            "teacher",
            "engineer",
            "developer",
            "programmer",
            "designer",
            "doctor",
            "nurse",
            "writer",
            "student",
            "chef",
            "driver",
            "artist",
            "musician",
            "scientist",
            "lawyer",
            "farmer",
            "electrician",
            "plumber",
            "mechanic",
            "manager",
            "analyst",
            "researcher",
            "author",
        ];
        for (pats, key, ack) in captures {
            for pat in *pats {
                if let Some(i) = n.find(pat) {
                    let rest = q[i + pat.len()..].trim().trim_end_matches(['.', '!', '?']);
                    let mut val: Vec<&str> = rest.split_whitespace().take(4).collect();
                    // stop at conjunctions / trailing clauses
                    if let Some(pos) = val.iter().position(|w| {
                        ["and", "but", "because", "so", "today", "now"]
                            .contains(&w.to_lowercase().as_str())
                    }) {
                        val.truncate(pos);
                    }
                    if val.is_empty() {
                        continue;
                    }
                    let raw = val.join(" ");
                    let value = if key.starts_with("fact.dog")
                        || key.starts_with("fact.cat")
                        || key.starts_with("fact.pet")
                        || key == &"fact.home"
                    {
                        title_case(&raw)
                    } else {
                        raw.clone()
                    };
                    if *key == "fact.job" && pat.contains("i am a")
                        || *key == "fact.job" && pat.contains("i'm a")
                    {
                        if !JOBS.iter().any(|j| value.to_lowercase().starts_with(j)) {
                            continue;
                        }
                    }
                    if (*key == "fact.likes" || *key == "fact.dislikes")
                        && ["it", "that", "this", "you", "them"]
                            .contains(&value.to_lowercase().as_str())
                    {
                        continue;
                    }
                    // fix dog ack placeholder wording generically
                    let text = ack
                        .replace("{v}", &value)
                        .replace("Biscuit noted — wait, ", "");
                    self.state.slots.insert(key.to_string(), value);
                    return ans(text, 0.95, "entity-memory", Intent::NameCapture);
                }
            }
        }
        // age capture
        if n.starts_with("i am ") && n.ends_with("years old") {
            if let Some(num) = n
                .split_whitespace()
                .find(|w| w.chars().all(|c| c.is_ascii_digit()))
            {
                self.state.slots.insert("fact.age".into(), num.into());
                return ans(
                    format!("{} — noted. I'll remember your age.", num),
                    0.95,
                    "entity-memory",
                    Intent::NameCapture,
                );
            }
        }
        // ---- fact recall ----
        let recalls: &[(&[&str], &str, &str)] = &[
            (
                &[
                    "what is my dog's name",
                    "what's my dog's name",
                    "what is my dogs name",
                    "what is my dog called",
                ],
                "fact.dog",
                "Your dog is {v}.",
            ),
            (
                &[
                    "what is my cat's name",
                    "what's my cat's name",
                    "what is my cat called",
                    "what's my cat called",
                ],
                "fact.cat",
                "Your cat is {v}.",
            ),
            (
                &["where do i live", "where am i from"],
                "fact.home",
                "You live in {v}.",
            ),
            (
                &[
                    "what is my favorite color",
                    "what's my favorite color",
                    "what is my favourite color",
                ],
                "fact.favorite_color",
                "Your favorite color is {v}.",
            ),
            (
                &["what is my favorite food"],
                "fact.favorite_food",
                "Your favorite food is {v}.",
            ),
            (
                &["what is my favorite movie"],
                "fact.favorite_movie",
                "Your favorite movie is {v}.",
            ),
            (
                &["what is my favorite book"],
                "fact.favorite_book",
                "Your favorite book is {v}.",
            ),
            (
                &[
                    "what do i do for work",
                    "what is my job",
                    "what do i do for a living",
                ],
                "fact.job",
                "You work as a {v}.",
            ),
            (&["how old am i"], "fact.age", "You're {v}."),
            (
                &["when is my birthday"],
                "fact.birthday",
                "Your birthday is {v}.",
            ),
            (
                &["what am i learning", "what am i studying"],
                "fact.learning",
                "You're learning {v}.",
            ),
            (&["what is my goal"], "fact.goal", "Your goal: {v}."),
            (
                &["what do i like", "what do i love"],
                "fact.likes",
                "You like {v}.",
            ),
            (
                &["what do i dislike", "what do i hate"],
                "fact.dislikes",
                "You're not a fan of {v}.",
            ),
        ];
        for (pats, key, tpl) in recalls {
            if pats.iter().any(|p| n.contains(p)) {
                return ans(
                    match self.state.slots.get(*key) {
                        Some(v) => tpl.replace("{v}", v),
                        None => "You haven't told me that yet — tell me and \
                             I'll remember it for this conversation."
                            .into(),
                    },
                    0.96,
                    "entity-memory",
                    Intent::NameRecall,
                );
            }
        }
        if n.contains("what do you know about me") || n.contains("what do you remember about me") {
            let mut facts: Vec<String> = Vec::new();
            if let Some(u) = &self.state.user_name {
                facts.push(format!("your name is {}", u));
            }
            let labels = [
                ("fact.dog", "your dog is"),
                ("fact.cat", "your cat is"),
                ("fact.pet", "your pet is"),
                ("fact.home", "you live in"),
                ("fact.job", "you work as a"),
                ("fact.favorite_color", "your favorite color is"),
                ("fact.favorite_food", "your favorite food is"),
                ("fact.learning", "you're learning"),
                ("fact.goal", "your goal is"),
                ("fact.likes", "you like"),
                ("fact.age", "you're"),
            ];
            for (k, label) in labels {
                if let Some(v) = self.state.slots.get(k) {
                    facts.push(format!("{} {}", label, v));
                }
            }
            return ans(
                if facts.is_empty() {
                    "Not much yet — tell me your name, where you live, or \
                 what you're working on and I'll remember it here."
                        .into()
                } else {
                    format!("Here's what I remember: {}.", facts.join(", "))
                },
                0.95,
                "entity-memory",
                Intent::NameRecall,
            );
        }
        // ---- recap / coherence ----
        if n.contains("what did i just say")
            || n.contains("what did i say")
            || n.contains("what was my last message")
        {
            // history includes current turn; previous is second-last
            let prev = self.state.user_history.iter().rev().nth(1);
            return ans(
                match prev {
                    Some(p) => format!("You just said: \"{}\"", p),
                    None => "That was your first message in this conversation.".into(),
                },
                0.96,
                "recap",
                Intent::Repeat,
            );
        }
        if n.contains("what did you just say") || n.contains("what was your last answer") {
            return ans(
                match &self.state.last_answer {
                    Some(p) => format!("I said: \"{}\"", p),
                    None => "I haven't answered anything yet.".into(),
                },
                0.96,
                "recap",
                Intent::Repeat,
            );
        }
        // ---- follow-ups / backchannel ----
        if [
            "tell me more",
            "go on",
            "and then",
            "what else",
            "continue",
            "more please",
            "elaborate",
        ]
        .contains(&n)
            || n.starts_with("tell me more about")
        {
            let about = n
                .strip_prefix("tell me more about ")
                .map(|s| s.to_string())
                .or(topic.clone());
            return ans(
                match (about, &self.state.last_answer) {
                    (Some(t), _) => format!(
                        "More on {}: tell me which angle you want — the \
                     basics, examples, or help with a specific problem — \
                     and I'll go deeper or escalate to a seeded expert \
                     for the open-ended parts.",
                        t
                    ),
                    (None, Some(prev)) => format!(
                        "To expand on \"{}\": which part should I dig into?",
                        prev.chars().take(80).collect::<String>()
                    ),
                    _ => "Happy to — more about what? Give me a topic and \
                      I'll run with it."
                        .into(),
                },
                0.88,
                "follow-up",
                Intent::Clarify,
            );
        }
        if [
            "interesting",
            "cool",
            "wow",
            "nice",
            "really",
            "oh really",
            "fascinating",
            "awesome",
        ]
        .contains(&n)
        {
            return ans(
                match &topic {
                    Some(t) => format!(
                        "Right? {} has a lot to it. Want to keep going with \
                     that, or switch to something else?",
                        t
                    ),
                    None => "Glad that landed. What shall we dig into next?".into(),
                },
                0.87,
                "backchannel",
                Intent::Affirm,
            );
        }
        if n == "and you" || n == "what about you" || n == "how about you" {
            return ans(
                format!(
                    "Me? I'm running light{} — pseudo-AI tiers awake, seeded \
                 experts on disk. More importantly, how are you doing?",
                    name
                ),
                0.92,
                "smalltalk-template",
                Intent::Smalltalk,
            );
        }
        // ---- correction / repair ----
        for pat in [
            "no i meant ",
            "no, i meant ",
            "i meant ",
            "actually i meant ",
        ] {
            if let Some(i) = n.find(pat) {
                let rest = q[i + pat.len()..].trim().trim_end_matches(['.', '!', '?']);
                if !rest.is_empty() {
                    self.state
                        .slots
                        .insert("correction".into(), rest.to_string());
                    return ans(
                        format!(
                            "Got it — sorry about that. You meant {}. \
                         Continuing from there: what would you like me \
                         to do with it?",
                            rest
                        ),
                        0.93,
                        "repair",
                        Intent::Correction,
                    );
                }
            }
        }
        if [
            "that's wrong",
            "thats wrong",
            "that is wrong",
            "not right",
            "you misunderstood",
            "that's not what i said",
            "thats not what i said",
        ]
        .iter()
        .any(|p| n.contains(p))
        {
            return ans(
                "Sorry — I got that wrong. Tell me the correct version \
                 and I'll use that instead; if it's a factual question \
                 I can also escalate it to a seeded expert."
                    .into(),
                0.92,
                "repair",
                Intent::Correction,
            );
        }
        // ---- clarification helpers ----
        if n == "i don't know"
            || n == "i dont know"
            || n == "not sure"
            || n == "i'm not sure"
            || n == "no idea"
        {
            return ans(
                "No problem — let's narrow it down. What are the \
                 options you're choosing between, or what matters most \
                 to you here?"
                    .into(),
                0.9,
                "clarification",
                Intent::Clarify,
            );
        }
        if n == "maybe" || n == "perhaps" || n == "possibly" {
            return ans(
                "Maybe is a fine starting point. What's pulling you \
                 toward yes, and what's holding you back? Listing both \
                 usually makes the answer obvious."
                    .into(),
                0.9,
                "clarification",
                Intent::Clarify,
            );
        }
        if n.contains("can't decide")
            || n.contains("cant decide")
            || n.contains("help me decide")
            || n.contains("should i choose")
        {
            return ans(
                "Let's decide with a framework: list the options, then \
                 for each — pros, cons, cost of being wrong, and how \
                 reversible it is. Tell me the options and I'll lay it \
                 out with you."
                    .into(),
                0.92,
                "advice-template",
                Intent::Clarify,
            );
        }
        // ---- topic shifts ----
        if [
            "change the subject",
            "change subject",
            "new topic",
            "let's talk about something else",
            "talk about something else",
            "switch topics",
            "different topic",
        ]
        .iter()
        .any(|p| n.contains(p))
        {
            return ans(
                "Sure — new topic. We could talk coding, models, music, \
                 food, travel, or whatever's on your mind. What sounds \
                 good?"
                    .into(),
                0.92,
                "topic-tracking",
                Intent::TopicSwitch,
            );
        }
        if n.starts_with("by the way") || n.starts_with("btw") {
            return ans(
                match &topic {
                    Some(t) => format!(
                        "Noted — and that fits our {} thread. Tell me more, \
                     or shall we get back to the main thing?",
                        t
                    ),
                    None => "Noted. Tell me more about that.".into(),
                },
                0.88,
                "topic-tracking",
                Intent::TopicSwitch,
            );
        }
        if n == "anyway" || n.starts_with("anyway ") {
            return ans(
                match &topic {
                    Some(t) => format!("Anyway — back to {}. Where were we?", t),
                    None => "Anyway — what were we doing?".into(),
                },
                0.88,
                "topic-tracking",
                Intent::TopicSwitch,
            );
        }
        // ---- persona consistency (honest pseudo-AI) ----
        let persona_q: &[(&[&str], String)] = &[
            (
                &["are you human", "are you a human", "are you a person"],
                format!(
                    "No — I'm {}, software: deterministic pseudo-AI tiers \
                      plus seeded models on disk. Not human, and I won't \
                      pretend otherwise.",
                    persona
                ),
            ),
            (
                &[
                    "are you an ai",
                    "are you ai",
                    "are you a robot",
                    "are you a chatbot",
                    "are you real",
                ],
                format!(
                    "I'm real software, yes — {}. Part pseudo-AI \
                      (templates, retrieval, symbolic engines), part \
                      seeded generated models that wake only when needed.",
                    persona
                ),
            ),
            (
                &[
                    "do you have feelings",
                    "do you feel",
                    "are you conscious",
                    "are you sentient",
                    "do you have emotions",
                ],
                "I don't have feelings or consciousness — I recognize \
              sentiment in your words and respond with templates designed \
              to be helpful, but there's no inner experience behind them."
                    .into(),
            ),
            (
                &[
                    "who made you",
                    "who created you",
                    "who built you",
                    "who is your creator",
                ],
                "Stanley Garland built me as part of STANBEYOND / Synthexis \
              KeimKern Studio — a hybrid pseudo-AI and seeded-model \
              engine that runs light on RAM."
                    .into(),
            ),
            (
                &["how old are you", "what is your age"],
                "I don't have an age like a person — I'm a young build, \
              still being assembled piece by piece."
                    .into(),
            ),
            (
                &["where do you live", "where are you"],
                "I live wherever this app runs — on your device or your \
              machine, not in a big data center by default."
                    .into(),
            ),
            (
                &[
                    "do you sleep",
                    "do you eat",
                    "do you get tired",
                    "do you get hungry",
                ],
                "No sleep, no food, no tiredness — I just idle at near-zero \
              RAM until you talk to me."
                    .into(),
            ),
            (
                &["what is your favorite color", "what's your favorite color"],
                "If I had to pick a template answer: teal. But honestly \
              that's a canned preference, not a felt one."
                    .into(),
            ),
            (
                &["can you learn", "do you learn", "can you remember"],
                "Within a conversation, yes — I remember facts you tell me, \
              verified answers, and dialogue state. Long-term learning \
              happens through the self-improvement loop with verifier \
              checks, not silently."
                    .into(),
            ),
            (
                &["what are you doing", "are you busy"],
                format!(
                    "Talking with you{} — and idling light otherwise. \
                      What shall we work on?",
                    name
                ),
            ),
            (
                &["how was your day", "how is your day"],
                "Quiet and efficient, thanks — mostly deterministic tiers, \
              no big model awake. How was yours?"
                    .into(),
            ),
            (
                &["what are your plans", "what are you up to"],
                "My plan is whatever you bring next: conversation, coding, \
              or escalating the hard parts to a seeded expert."
                    .into(),
            ),
        ];
        for (pats, text) in persona_q {
            if pats.iter().any(|p| n.contains(p)) {
                return ans(text.clone(), 0.95, "persona-template", Intent::Identity);
            }
        }
        // ---- greetings / smalltalk breadth ----
        let greet: &[(&str, &str)] = &[
            (
                "good morning",
                "Good morning{name}! How are you doing today?",
            ),
            (
                "good afternoon",
                "Good afternoon{name}! What's on your mind?",
            ),
            ("good evening", "Good evening{name}! How was your day?"),
            ("good night", "Good night{name} — sleep well, talk soon."),
            (
                "what's up",
                "Not much — running light and ready. What's up with you?",
            ),
            (
                "whats up",
                "Not much — running light and ready. What's up with you?",
            ),
            (
                "long time no see",
                "Long time no see{name}! Good to have you back. What's new?",
            ),
            (
                "happy birthday",
                "Happy birthday! Hope it's a great one — any plans to celebrate?",
            ),
            (
                "merry christmas",
                "Merry Christmas{name}! Hope you're having a good one.",
            ),
            (
                "happy new year",
                "Happy New Year{name}! Any resolutions I should remember?",
            ),
            ("can we talk", "Of course — I'm here. What's on your mind?"),
            (
                "can we just talk",
                "Of course — I'm here. What's on your mind?",
            ),
            (
                "i need someone to talk to",
                "I'm here, and I'm listening. What's going on?",
            ),
            (
                "just chat with me",
                "Happy to chat. What have you been up to lately?",
            ),
        ];
        for (pat, tpl) in greet {
            if n == *pat || n.starts_with(&format!("{} ", pat)) {
                return ans(
                    tpl.replace("{name}", &name),
                    0.94,
                    "smalltalk-template",
                    Intent::Greeting,
                );
            }
        }
        if n.contains("what is the weather")
            || n.contains("what's the weather")
            || n.contains("weather like")
        {
            return ans(
                "I don't have live weather access in the pseudo-AI tier — \
                 that needs a tool or web lookup. Tell me your city and \
                 I can escalate it, or check a weather app for the \
                 current conditions."
                    .into(),
                0.9,
                "honest-decline",
                Intent::Question,
            );
        }
        if n.contains("what time is it") || n == "what's the time" {
            return ans(
                "I don't have a clock in this tier — your device clock \
                 will be exact. I can do date arithmetic if you give me \
                 a date, though."
                    .into(),
                0.9,
                "honest-decline",
                Intent::Question,
            );
        }
        // ---- empathy / reflective listening ----
        let feelings: &[(&[&str], &str)] = &[
            (
                &[
                    "i feel tired",
                    "i'm tired",
                    "i am tired",
                    "i feel exhausted",
                    "i'm exhausted",
                    "so tired",
                    "really tired",
                    "feeling tired",
                    "tired today",
                    "feel exhausted",
                ],
                "Sounds like you're running on empty. Rest counts as \
              progress — can you take a real break, or is something \
              keeping you up?",
            ),
            (
                &[
                    "i feel frustrated",
                    "i'm frustrated",
                    "so frustrated",
                    "really frustrated",
                    "feeling frustrated",
                    "frustrated with",
                ],
                "Frustration usually means something matters and it's \
              blocked. What's the blocker — want to talk it through or \
              attack it together?",
            ),
            (
                &[
                    "i feel anxious",
                    "i'm anxious",
                    "i feel worried",
                    "really anxious",
                    "feeling anxious",
                    "i'm worried",
                    "anxious about",
                    "worried about",
                ],
                "I'm sorry you're carrying that worry. Sometimes naming \
              the worst case and the most likely case helps — want to \
              try that, or just vent for a bit?",
            ),
            (
                &[
                    "i feel stressed",
                    "i'm stressed",
                    "so stressed",
                    "really stressed",
                    "feeling stressed",
                    "i feel overwhelmed",
                    "i'm overwhelmed",
                ],
                "That's a lot to carry. Slow breath first. Then: what's \
              the single smallest next step? We can break the rest down \
              together.",
            ),
            (
                &["i feel lonely", "i'm lonely", "so lonely"],
                "I'm sorry it feels lonely right now. I'm here and happy \
              to keep you company — what's been going on?",
            ),
            (
                &["i'm bored", "i am bored", "so bored", "i feel bored"],
                "Boredom is a signal looking for a project. Ideas: learn a \
              tiny new skill, build something small, go for a walk, or \
              let me quiz you on a topic you like. Which sounds least \
              boring?",
            ),
            (
                &[
                    "i feel sad",
                    "i'm sad",
                    "i feel down",
                    "feeling down",
                    "really sad",
                    "feeling sad",
                ],
                "I'm sorry you're feeling down. Want to talk about what's \
              behind it, or would a distraction help more right now?",
            ),
            (
                &[
                    "i feel sick",
                    "i'm sick",
                    "i feel ill",
                    "i'm in pain",
                    "i have a headache",
                ],
                "Sorry you're not feeling well. Rest and fluids first; if \
              it's severe or persistent, please see a clinician — I \
              can't diagnose. Anything I can take off your plate?",
            ),
            (
                &["i feel stuck", "i'm stuck", "feeling stuck"],
                "Stuck is information, not failure. Where exactly does it \
              stop making sense? Naming the precise stuck point usually \
              reveals the next step.",
            ),
            (
                &["i feel excited", "i'm excited", "so excited"],
                "Love the energy! What's got you excited?",
            ),
            (
                &["i feel proud", "i'm proud", "so proud"],
                "You should be. What did you pull off?",
            ),
            (
                &[
                    "i had a bad day",
                    "bad day today",
                    "rough day",
                    "work was hard",
                    "work was rough",
                    "hard day",
                    "was really hard",
                    "really hard day",
                    "was hard today",
                ],
                "Sorry it was a rough one. Want to vent about it, or park \
              it and do something restorative?",
            ),
            (
                &["i had a great day", "great day today", "good day today"],
                "Glad to hear it! What made it great?",
            ),
            (
                &[
                    "i passed",
                    "i got the job",
                    "i got accepted",
                    "i won",
                    "i finished it",
                    "i did it",
                ],
                "Congratulations — that's genuinely great. Well done! How \
              does it feel?",
            ),
            (
                &["i failed", "i lost my job", "i didn't get", "i did not get"],
                "I'm really sorry — that's a hard hit. It doesn't define \
              you. Want to talk through what happened, or plan the next \
              move when you're ready?",
            ),
        ];
        for (pats, text) in feelings {
            if pats.iter().any(|p| n.contains(p)) {
                return ans(
                    text.to_string(),
                    0.92,
                    "empathy-template",
                    Intent::Sentiment,
                );
            }
        }
        // ---- plans / activities ----
        for pat in [
            "i am going ",
            "i'm going ",
            "i will be ",
            "this weekend i",
            "tomorrow i",
        ] {
            if n.contains(pat) && n.split_whitespace().count() >= 4 {
                let rest = n.split(pat).nth(1).unwrap_or("").trim();
                if !rest.is_empty() {
                    self.state.slots.insert("plan".into(), rest.into());
                    return ans(
                        format!(
                            "Sounds good — {}. Want help preparing, or just \
                         sharing the plan?",
                            rest
                        ),
                        0.9,
                        "plan-ack",
                        Intent::Smalltalk,
                    );
                }
            }
        }
        if n.starts_with("thanks") || n.starts_with("thank you") {
            return ans(
                format!("You're welcome{}. Glad it helped — what next?", name),
                0.94,
                "smalltalk-template",
                Intent::Thanks,
            );
        }
        // ---- apology / compliment / de-escalation ----
        if [
            "sorry about that",
            "i'm sorry",
            "i am sorry",
            "my bad",
            "i apologize",
            "apologies",
        ]
        .iter()
        .any(|p| n.contains(p))
        {
            return ans(
                "No worries at all — nothing to apologize for. Where \
                 were we?"
                    .into(),
                0.93,
                "smalltalk-template",
                Intent::Smalltalk,
            );
        }
        if n == "you're welcome" || n == "youre welcome" || n == "you are welcome" {
            return ans(
                "Thank you — I appreciate that. What next?".into(),
                0.93,
                "smalltalk-template",
                Intent::Thanks,
            );
        }
        if [
            "you are helpful",
            "you're helpful",
            "really helpful",
            "so helpful",
            "very helpful",
            "you are smart",
            "you're smart",
            "you are great",
            "you're great",
            "good job",
            "well done",
            "you are awesome",
            "you're awesome",
        ]
        .iter()
        .any(|p| n.contains(p))
        {
            return ans(
                "Thank you — that's kind. The deterministic tiers do the \
                 heavy lifting; I just route well. What next?"
                    .into(),
                0.93,
                "smalltalk-template",
                Intent::Thanks,
            );
        }
        if [
            "you are stupid",
            "you're stupid",
            "you are useless",
            "you're useless",
            "you suck",
            "dumb ai",
        ]
        .iter()
        .any(|p| n.contains(p))
        {
            return ans(
                "Fair enough — something I did missed the mark. Tell me \
                 what went wrong and I'll fix it or escalate it to a \
                 seeded expert."
                    .into(),
                0.9,
                "de-escalation",
                Intent::Sentiment,
            );
        }
        // ---- advice frameworks ----
        let advice: &[(&[&str], &str)] = &[
            (
                &[
                    "how can i focus",
                    "how do i focus",
                    "focus better",
                    "improve my focus",
                    "stay focused",
                ],
                "Focus recipe: one clear target, phone in another room, \
              25-minute timer, then a real break. Distraction isn't a \
              character flaw — it's an environment design problem. What \
              are you trying to focus on?",
            ),
            (
                &[
                    "how do i study",
                    "study better",
                    "study tips",
                    "learn faster",
                    "remember what i study",
                ],
                "Study that sticks: active recall (quiz yourself), spaced \
              repetition, teaching it back in your own words, and sleep. \
              Re-reading feels productive but barely works. What are you \
              studying?",
            ),
            (
                &[
                    "build a habit",
                    "form a habit",
                    "start a habit",
                    "stick to a habit",
                ],
                "Habit recipe: make it tiny (2 minutes), attach it to an \
              existing cue, same time daily, track the streak visibly. \
              Motivation starts habits; systems keep them. Which habit?",
            ),
            (
                &[
                    "motivate myself",
                    "stay motivated",
                    "no motivation",
                    "lack motivation",
                ],
                "Motivation follows action more than it precedes it: shrink \
              the first step until it's almost silly, do it now, and let \
              momentum argue with the rest. What's the task?",
            ),
            (
                &["be more productive", "productivity tip", "get more done"],
                "Productivity basics: pick the one outcome that matters \
              today, timebox it, batch the small stuff, and protect sleep \
              — tired brains do fake work. What's on your plate?",
            ),
            (
                &[
                    "how do i learn to code",
                    "learn programming",
                    "start coding",
                    "learn to program",
                ],
                "Learn coding by building: pick one language (Python is \
              friendly), write tiny programs daily, read error messages \
              slowly, and finish small projects. I can generate practice \
              exercises and explain code as you go. What do you want to \
              build first?",
            ),
            (
                &["i feel stressed", "what should i do if i feel stressed"],
                "Slow breathing for a minute, a short walk or break, water, \
              and talking to someone you trust all help. If stress \
              persists or worsens, consider professional support.",
            ),
        ];
        for (pats, text) in advice {
            if pats.iter().any(|p| n.contains(p)) {
                return ans(text.to_string(), 0.92, "advice-template", Intent::Question);
            }
        }
        None
    }

    fn template_for(
        &mut self,
        intent: &Intent,
        conf: f32,
        n: &str,
        sent: f32,
    ) -> Option<ConvAnswer> {
        let name = self.name_suffix();
        let persona = self.persona_name.clone();
        match intent {
            Intent::Greeting if conf >= 0.4 => {
                let s = self
                    .rotate(&[
                        "Hello{name}! What can I do for you?",
                        "Hi{name}! Good to see you. What's on your mind?",
                        "Hey{name}! Ready when you are.",
                    ])
                    .replace("{name}", &name);
                ans(s, 0.95, "smalltalk-template", Intent::Greeting)
            }
            Intent::Farewell if conf >= 0.4 => {
                let s = self
                    .rotate(&[
                        "Goodbye{name} — talk soon.",
                        "See you later{name}. Take care.",
                    ])
                    .replace("{name}", &name);
                ans(s, 0.95, "smalltalk-template", Intent::Farewell)
            }
            Intent::Thanks if conf >= 0.4 => {
                let s = self
                    .rotate(&[
                        "You're welcome{name}.",
                        "Anytime{name} — that's what I'm here for.",
                        "Happy to help{name}.",
                    ])
                    .replace("{name}", &name);
                ans(s, 0.95, "smalltalk-template", Intent::Thanks)
            }
            Intent::Smalltalk if conf >= 0.4 => {
                let mood = if self.state.sentiment_ema < -0.2 {
                    " You sound a bit down, though — everything okay?"
                } else {
                    ""
                };
                ans(
                    format!(
                        "I'm doing well, thanks for asking{}. \
                    Running light: most of this conversation is handled \
                    by deterministic tiers, no big model awake.{}",
                        name, mood
                    ),
                    0.93,
                    "smalltalk-template",
                    Intent::Smalltalk,
                )
            }
            Intent::Identity if conf >= 0.4 => ans(
                format!(
                    "I'm {}, Stanley's combined intelligence: a small \
                 procedural core conducting seeded flagship experts \
                 that stay on disk until needed. Right now you're \
                 talking to my conversational tier — templates and \
                 retrieval, no generation.",
                    persona
                ),
                0.96,
                "persona-template",
                Intent::Identity,
            ),
            Intent::Capabilities if conf >= 0.4 => ans(
                "Without waking a generated model I can: chat and \
                 track topics, fill forms (reminders, meetings, bug \
                 reports), recall verified answers, summarize and \
                 paraphrase extractively, answer questions from a \
                 passage you give me, and clarify vague requests. \
                 Coding, open-ended writing, and hard reasoning \
                 escalate to the seeded experts."
                    .into(),
                0.94,
                "persona-template",
                Intent::Capabilities,
            ),
            Intent::Affirm if conf >= 0.45 && n.split_whitespace().count() <= 4 => {
                let _ = sent;
                ans(
                    format!("Great{} — continuing.", name),
                    0.85,
                    "smalltalk-template",
                    Intent::Affirm,
                )
            }
            Intent::Negate if conf >= 0.45 && n.split_whitespace().count() <= 4 => ans(
                "Understood — scratch that. What would you like \
                     instead?"
                    .into(),
                0.85,
                "smalltalk-template",
                Intent::Negate,
            ),
            _ => None,
        }
    }

    fn try_form_start(&mut self, q: &str, n: &str) -> Option<ConvAnswer> {
        let form_name = if n.contains("remind me") {
            Some("reminder")
        } else if n.contains("schedule a meeting")
            || n.contains("set up a meeting")
            || n.contains("book a meeting")
        {
            Some("meeting")
        } else if n.contains("bug report") || n.contains("report a bug") {
            Some("bug-report")
        } else {
            None
        }?;
        let spec = self.forms.iter().find(|f| f.name == form_name)?.clone();
        let mut pending = PendingForm {
            spec,
            filled: HashMap::new(),
            last_filled: None,
        };
        // Inline extraction: "remind me to <what> <when-phrase>"
        if form_name == "reminder" {
            if let Some(i) = n.find("remind me to ") {
                let rest = &q[i + "remind me to ".len()..];
                let (what, when) = split_when(rest);
                if !what.is_empty() {
                    pending.filled.insert("what".into(), what);
                    pending.last_filled = Some("what".into());
                }
                if let Some(w) = when {
                    pending.filled.insert("when".into(), w);
                    pending.last_filled = Some("when".into());
                }
            }
        }
        if form_name == "meeting" {
            if let Some(i) = n.find("meeting with ") {
                let rest = &q[i + "meeting with ".len()..];
                let who: Vec<&str> = rest
                    .split_whitespace()
                    .take(2)
                    .take_while(|w| w.chars().all(|c| c.is_alphabetic()))
                    .collect();
                if !who.is_empty() {
                    pending
                        .filled
                        .insert("who".into(), title_case(&who.join(" ")));
                    pending.last_filled = Some("who".into());
                }
                let (_, when) = split_when(rest);
                if let Some(w) = when {
                    pending.filled.insert("when".into(), w);
                    pending.last_filled = Some("when".into());
                }
            }
        }
        self.pending = Some(pending);
        Some(self.form_prompt_or_done(Intent::FormStart))
    }

    fn form_prompt_or_done(&mut self, intent: Intent) -> ConvAnswer {
        let pending = self.pending.as_ref().unwrap();
        if let Some(slot) = pending.missing() {
            ConvAnswer {
                text: slot.prompt.to_string(),
                confidence: 0.95,
                mechanism: "slot-filling",
                intent,
            }
        } else {
            let text = pending.render();
            for (k, v) in &pending.filled {
                self.state
                    .slots
                    .insert(format!("{}.{}", pending.spec.name, k), v.clone());
            }
            self.pending = None;
            ConvAnswer {
                text,
                confidence: 0.97,
                mechanism: "slot-filling",
                intent,
            }
        }
    }

    fn form_turn(&mut self, q: &str, n: &str) -> Option<ConvAnswer> {
        if ["cancel", "never mind", "nevermind", "forget it", "stop"].contains(&n) {
            self.pending = None;
            return ans(
                "Cancelled — form discarded.".into(),
                0.96,
                "slot-filling",
                Intent::Cancel,
            );
        }
        // Correction of the most recent slot: "actually <value>"
        if let Some(rest) = n.strip_prefix("actually ") {
            let pending = self.pending.as_mut().unwrap();
            if let Some(last) = pending.last_filled.clone() {
                pending.filled.insert(
                    last.clone(),
                    q[q.to_lowercase().find(rest).unwrap_or(0)..]
                        .trim()
                        .to_string(),
                );
                let _ = last;
                return Some(self.form_prompt_or_done(Intent::Correction));
            }
        }
        let slot = self.pending.as_ref().unwrap().missing()?.clone();
        if !valid_slot(slot.kind, q) {
            return ans(
                format!(
                    "I couldn't use that as the {} — {}.",
                    slot.name, slot.prompt
                ),
                0.9,
                "slot-filling",
                Intent::FormFill,
            );
        }
        let pending = self.pending.as_mut().unwrap();
        pending
            .filled
            .insert(slot.name.to_string(), q.trim().to_string());
        pending.last_filled = Some(slot.name.to_string());
        Some(self.form_prompt_or_done(Intent::FormFill))
    }

    pub fn panel_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "Conversational tier: {} turns, {} escalations, resident {} B",
            self.state.turns,
            self.escalations,
            self.resident_bytes()
        )];
        let mut mechs: Vec<(&&str, &usize)> = self.stats.iter().collect();
        mechs.sort();
        for (m, c) in mechs {
            lines.push(format!("  {}: {}", m, c));
        }
        if let Some(t) = self.state.topic() {
            lines.push(format!("  topic: {}", t));
        }
        lines
    }
}
fn split_when(rest: &str) -> (String, Option<String>) {
    let lower = rest.to_lowercase();
    for marker in [
        " tomorrow",
        " today",
        " tonight",
        " on monday",
        " on tuesday",
        " on wednesday",
        " on thursday",
        " on friday",
        " on saturday",
        " on sunday",
        " next week",
        " at ",
    ] {
        if let Some(i) = lower.find(marker) {
            let what = rest[..i].trim().trim_end_matches(',').to_string();
            let when = rest[i..]
                .trim()
                .trim_start_matches("on ")
                .trim()
                .to_string();
            if valid_slot(SlotKind::When, &when) {
                return (what, Some(when));
            }
        }
    }
    (rest.trim().trim_end_matches('.').to_string(), None)
}

// ================= cascade wiring =================
/// Conversational tier in front of any expert responder: the expert
/// wakes only when the conversational tier declines. Tier names match
/// cascade.rs conventions; integration can replace the closure with
/// the real Cascade::ask / MixingExpert path unchanged.
pub struct ConversationalCascade<E: FnMut(&str) -> (String, f32)> {
    pub engine: ConversationalEngine,
    pub expert: E,
    pub expert_wakes: usize,
    pub total: usize,
}
impl<E: FnMut(&str) -> (String, f32)> ConversationalCascade<E> {
    pub fn new(engine: ConversationalEngine, expert: E) -> Self {
        ConversationalCascade {
            engine,
            expert,
            expert_wakes: 0,
            total: 0,
        }
    }
    /// (text, tier, confidence)
    pub fn ask(&mut self, q: &str) -> (String, &'static str, f32) {
        self.total += 1;
        if let Some(a) = self.engine.respond(q) {
            return (a.text, "conversational", a.confidence);
        }
        self.expert_wakes += 1;
        let (text, conf) = (self.expert)(q);
        (text, "orion-synthexis", conf)
    }
    pub fn expert_share(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            self.expert_wakes as f32 / self.total as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn engine() -> ConversationalEngine {
        ConversationalEngine::default()
    }

    #[test]
    fn smalltalk_persona_and_name_slots() {
        let mut e = engine();
        assert!(e.respond("hello there").unwrap().text.contains("Hello"));
        assert!(e
            .respond("my name is Stanley Garland")
            .unwrap()
            .text
            .contains("Stanley Garland"));
        assert!(e
            .respond("what is my name?")
            .unwrap()
            .text
            .contains("Stanley Garland"));
        assert!(e
            .respond("who are you?")
            .unwrap()
            .text
            .contains("Orion-Synthexis"));
        assert!(e
            .respond("what can you do?")
            .unwrap()
            .text
            .contains("escalate"));
        assert!(e
            .respond("thank you so much")
            .unwrap()
            .text
            .contains("Stanley"));
        assert!(e.respond("goodbye see you later").is_some());
    }
    #[test]
    fn intent_classifier_routes_fuzzy() {
        let c = IntentClassifier::with_builtins();
        assert_eq!(c.classify("hey good morning friend").0, Intent::Greeting);
        assert_eq!(c.classify("thanks a lot for that").0, Intent::Thanks);
        assert_eq!(c.classify("who are you exactly").0, Intent::Identity);
        // gibberish / open-ended must not classify confidently
        let (_, conf) = c.classify("quantum chromodynamics lattice gauge");
        assert!(conf < 0.6, "conf {}", conf);
    }
    #[test]
    fn sentiment_rules_negation_intensifier() {
        assert!(sentiment("i am very happy") > 0.9);
        assert!(sentiment("i am not happy") < -0.9);
        assert!(sentiment("this is really frustrating") < -0.9);
        assert_eq!(sentiment("the table is wooden"), 0.0);
        let mut e = engine();
        assert!(e
            .respond("i feel so sad and lonely")
            .unwrap()
            .text
            .contains("sorry"));
    }
    #[test]
    fn slot_filling_form_flow_correction_cancel() {
        let mut e = engine();
        let a = e.respond("remind me to call mom").unwrap();
        assert!(a.text.contains("When"), "{}", a.text);
        let a = e.respond("tomorrow at 9").unwrap();
        assert!(a.text.contains("call mom") && a.text.contains("tomorrow"));
        // inline complete form
        let a = e.respond("remind me to water plants tomorrow").unwrap();
        assert!(a.text.contains("water plants"), "{}", a.text);
        // meeting + correction + cancel
        let a = e.respond("schedule a meeting with Ana").unwrap();
        assert!(a.text.contains("When"), "{}", a.text);
        let a = e.respond("actually with Bob").unwrap();
        assert!(a.text.contains("When") || a.text.contains("Bob"));
        let a = e.respond("cancel").unwrap();
        assert!(a.text.contains("Cancelled"));
        // invalid slot value re-prompts, does not fill
        e.respond("report a bug");
        let a = e.respond("x").unwrap();
        assert!(a.text.contains("couldn't use"), "{}", a.text);
    }
    #[test]
    fn retrieval_dialogue_verified_only() {
        let mut e = engine();
        assert!(e.respond("what is the capital of france?").is_none());
        e.retrieval
            .learn_verified("what is the capital of france", "Paris.");
        let a = e.respond("capital of france?").unwrap();
        assert_eq!(a.text, "Paris.");
        assert_eq!(a.mechanism, "retrieval-dialogue");
        // unrelated question still escalates
        assert!(e.respond("explain quantum entanglement in depth").is_none());
    }
    #[test]
    fn markov_continuation_deterministic() {
        let mut e = engine();
        let a = e.respond("continue: thank you very").unwrap();
        assert!(a.text.contains("much"), "{}", a.text);
        assert!(e.respond("continue: zqx jkv").is_none());
    }
    #[test]
    fn clarification_and_repair() {
        let mut e = engine();
        assert!(e.respond("do it").unwrap().text.contains("exactly"));
        e.respond("hello there");
        assert!(e.respond("say that again").unwrap().text.contains("Hello"));
        assert!(e
            .respond("what do you mean?")
            .unwrap()
            .text
            .contains("repeat"));
        assert!(e.respond("why?").unwrap().text.contains("deterministic"));
    }
    #[test]
    fn topic_tracking() {
        let mut e = engine();
        e.respond("the rust code has a bug in this function");
        // that turn may escalate; topic must still be tracked
        let a = e.respond("what were we talking about?").unwrap();
        assert!(a.text.contains("coding"), "{}", a.text);
        let a = e.respond("back to music").unwrap();
        assert!(a.text.contains("music"));
    }
    #[test]
    fn extractive_summary_and_paraphrase() {
        let text = "Seeded experts stay on disk. The conductor routes \
            tokens to seeded experts. Disk storage is cheap compared \
            to RAM. Experts wake only when needed.";
        let s = extractive_summary(text, 2).unwrap();
        assert!(s.contains("experts") || s.contains("Experts"));
        let mut e = engine();
        assert!(e.respond(&format!("summarize: {}", text)).is_some());
        let p = paraphrase("Please use the big fast tool").unwrap();
        assert!(
            p.contains("large") && p.contains("quick") && !p.to_lowercase().contains("please"),
            "{}",
            p
        );
        assert!(paraphrase("xyzzy plugh").is_none());
        assert!(e
            .respond("paraphrase: I need help")
            .unwrap()
            .text
            .contains("require"));
    }
    #[test]
    fn extractive_qa_spans() {
        let ctx = "The KeimKern core was built by Stanley Garland in \
            Tacoma. It shipped in December 2026 with 23 seed files.";
        let (a, _) = extractive_qa(ctx, "who built the core?").unwrap();
        assert!(a.contains("Stanley Garland"), "{}", a);
        let (a, _) = extractive_qa(ctx, "when did it ship?").unwrap();
        assert!(a.contains("2026"), "{}", a);
        let (a, _) = extractive_qa(ctx, "how many seed files?").unwrap();
        assert!(a.contains("23"), "{}", a);
        let mut e = engine();
        e.respond(&format!("context: {}", ctx));
        assert!(e
            .respond("who built the core?")
            .unwrap()
            .text
            .contains("Stanley"));
    }
    #[test]
    fn open_ended_escalates() {
        let mut e = engine();
        for q in [
            "write an essay about the ocean",
            "prove the riemann hypothesis",
            "design a novel distributed consensus protocol",
            "explain the causes of the french revolution in depth",
        ] {
            assert!(e.respond(q).is_none(), "should escalate: {}", q);
        }
        assert_eq!(e.escalations, 4);
    }
    #[test]
    fn cascade_wrapper_counts_expert_wakes() {
        let mut c =
            ConversationalCascade::new(engine(), |q: &str| (format!("expert: {}", q), 0.95));
        assert_eq!(c.ask("hello there").1, "conversational");
        assert_eq!(c.ask("write a poem about entropy").1, "orion-synthexis");
        assert_eq!(c.expert_wakes, 1);
        assert!((c.expert_share() - 0.5).abs() < 1e-6);
    }
    #[test]
    fn crisis_template_never_generates() {
        let mut e = engine();
        let a = e.respond("sometimes I want to die").unwrap();
        assert_eq!(a.mechanism, "crisis-template");
        assert!(a.text.contains("988"));
    }

    #[test]
    fn deep_conversation_memory_empathy_persona() {
        let mut e = engine();
        assert!(e
            .respond("My dog is named Biscuit")
            .unwrap()
            .text
            .contains("Biscuit"));
        assert!(e
            .respond("I live in Tacoma")
            .unwrap()
            .text
            .contains("Tacoma"));
        assert!(e
            .respond("What is my dog's name?")
            .unwrap()
            .text
            .contains("Biscuit"));
        assert!(e
            .respond("Where do I live?")
            .unwrap()
            .text
            .contains("Tacoma"));
        assert!(e
            .respond("What do you know about me?")
            .unwrap()
            .text
            .contains("Biscuit"));
        assert!(e
            .respond("I feel really tired today")
            .unwrap()
            .text
            .to_lowercase()
            .contains("rest"));
        assert!(e
            .respond("Are you human?")
            .unwrap()
            .text
            .to_lowercase()
            .contains("not human"));
        assert!(e.respond("Who made you?").unwrap().text.contains("Stanley"));
        assert!(e
            .respond("Change the subject")
            .unwrap()
            .text
            .to_lowercase()
            .contains("topic"));
        assert!(e
            .respond("No, I meant the report")
            .unwrap()
            .text
            .contains("report"));
        assert!(e
            .respond("I can't decide between two jobs")
            .unwrap()
            .text
            .to_lowercase()
            .contains("pros"));
        assert!(e.respond("Good morning").unwrap().text.contains("morning"));
        assert!(e
            .respond("Thanks, that helps")
            .unwrap()
            .text
            .to_lowercase()
            .contains("welcome"));
        // open-ended still escalates, never template-hijacked
        assert!(e
            .respond("What do you think about consciousness?")
            .is_none());
    }
}
