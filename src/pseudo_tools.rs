//! Pseudo-AI adaptive tool-calling + extractive web-search summaries.
//!
//! Stanley (2026-12-12): "Need Pseudo-AI methods for adaptive
//! Tool-Calling and making summaries from web search results too."
//!
//! Deterministic, no generation, no crate deps (standalone like
//! pseudo_ai.rs / conversational.rs; wired via #[path] in cascade.rs,
//! API seam functions at the bottom for api.rs registration):
//!
//! * Tool selection: intent keywords/phrases -> tool, scored and
//!   re-ranked adaptively from per-tool success statistics (Beta
//!   posterior reliability + UCB exploration bonus). A tool that
//!   keeps failing sinks; a proven tool rises. Stats serialize to a
//!   tiny text form for persistence across sessions.
//! * Schema slot filling: typed params (string/int/float/bool/date/
//!   url/email/path/enum), argument extraction (key=value, quoted,
//!   urls/emails/dates/numbers, "search for X", "weather in X"),
//!   validation with path-qualified errors, and a pending-call
//!   session that asks for missing slots one at a time.
//! * Chaining: "search for X and then summarize" / "A; then B"
//!   plans with $prev dataflow; implicit search->summarize chain.
//! * Execution policy: retry only transient errors on idempotent
//!   tools (deterministic backoff schedule recorded, never slept in
//!   tests), fallback tool on failure, result verification
//!   (nonempty, no error markers, numeric/citation shape per tool).
//!   Execution itself is a trait seam: the sandbox/MCP layer owns
//!   actually running things; this module decides and verifies.
//! * Web-search summaries: dedupe (normalized URL + near-duplicate
//!   title/snippet), sentence splitting, TF-IDF/BM25-style scoring
//!   against the query, MMR diversity selection, verbatim sentences
//!   with [n] citations + source list, contradiction flagging
//!   (negation flips and numeric conflicts on shared subject words).
//!   Fetching is a trait seam; HTML->text stripping included.
//!   Nothing is paraphrased: every summary sentence is quoted from
//!   a cited source, so it cannot hallucinate.

use std::collections::{HashMap, HashSet};

// ---------- shared text helpers ----------

pub fn tokens(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .collect()
}
const STOP: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for", "and", "or", "it",
    "its", "this", "that", "with", "as", "at", "by", "from", "be", "has", "have", "had", "will",
    "would", "can", "could", "should", "may", "might", "do", "does", "did",
];
pub fn content_tokens(s: &str) -> Vec<String> {
    tokens(s)
        .into_iter()
        .filter(|t| !STOP.contains(&t.as_str()) && t.len() > 2)
        .collect()
}
/// Light stem: trailing-s plural strip (events -> event).
fn stem(w: &str) -> String {
    let w = w.to_lowercase();
    if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") {
        w[..w.len() - 1].to_string()
    } else {
        w
    }
}
fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f32;
    inter / (a.len() + b.len() - inter as usize) as f32
}

// ---------- tool specs & calls ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    Str,
    Int,
    Float,
    Bool,
    Date,
    Url,
    Email,
    Path,
    Enum,
}
impl ParamKind {
    pub fn name(&self) -> &'static str {
        match self {
            ParamKind::Str => "string",
            ParamKind::Int => "integer",
            ParamKind::Float => "number",
            ParamKind::Bool => "boolean",
            ParamKind::Date => "date",
            ParamKind::Url => "url",
            ParamKind::Email => "email",
            ParamKind::Path => "path",
            ParamKind::Enum => "enum",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: String,
    pub kind: ParamKind,
    pub required: bool,
    pub choices: Vec<String>, // Enum only
    pub prompt: String,       // slot-filling question
}
impl ParamSpec {
    pub fn new(name: &str, kind: ParamKind, required: bool) -> Self {
        ParamSpec {
            name: name.into(),
            kind,
            required,
            choices: vec![],
            prompt: format!("What is the {name}?"),
        }
    }
    pub fn choices(mut self, c: &[&str]) -> Self {
        self.choices = c.iter().map(|s| s.to_string()).collect();
        self
    }
    pub fn prompt(mut self, p: &str) -> Self {
        self.prompt = p.into();
        self
    }
}

#[derive(Clone, Debug)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// Intent keywords/phrases; multi-word entries match as phrases.
    pub intents: Vec<String>,
    pub params: Vec<ParamSpec>,
    /// Tool to try when this one fails after retries.
    pub fallback: Option<String>,
    /// Safe to retry (no side effects / repeat-safe).
    pub idempotent: bool,
}
impl ToolSpec {
    pub fn new(name: &str, description: &str, intents: &[&str]) -> Self {
        ToolSpec {
            name: name.into(),
            description: description.into(),
            intents: intents.iter().map(|s| s.to_string()).collect(),
            params: vec![],
            fallback: None,
            idempotent: true,
        }
    }
    pub fn param(mut self, p: ParamSpec) -> Self {
        self.params.push(p);
        self
    }
    pub fn fallback(mut self, f: &str) -> Self {
        self.fallback = Some(f.into());
        self
    }
    pub fn non_idempotent(mut self) -> Self {
        self.idempotent = false;
        self
    }
    pub fn param_spec(&self, name: &str) -> Option<&ParamSpec> {
        self.params.iter().find(|p| p.name == name)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub tool: String,
    pub args: Vec<(String, String)>,
    pub confidence: f32,
    pub reason: String,
}
impl ToolCall {
    pub fn arg(&self, name: &str) -> Option<&str> {
        self.args
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
    pub fn set_arg(&mut self, name: &str, value: &str) {
        if let Some(e) = self.args.iter_mut().find(|(k, _)| k == name) {
            e.1 = value.into();
        } else {
            self.args.push((name.into(), value.into()));
        }
    }
    /// OpenAI-style function-call JSON (hand-rolled, no serde dep).
    pub fn to_json(&self) -> String {
        let args: Vec<String> = self
            .args
            .iter()
            .map(|(k, v)| format!("\"{}\":\"{}\"", json_escape(k), json_escape(v)))
            .collect();
        format!(
            "{{\"tool\":\"{}\",\"arguments\":{{{}}},\"confidence\":{:.3}}}",
            json_escape(&self.tool),
            args.join(","),
            self.confidence
        )
    }
}
pub fn json_escape(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            '"' => vec!['\\', '"'],
            '\\' => vec!['\\', '\\'],
            '\n' => vec!['\\', 'n'],
            '\r' => vec!['\\', 'r'],
            '\t' => vec!['\\', 't'],
            c if (c as u32) < 0x20 => format!("\\u{:04x}", c as u32).chars().collect(),
            c => vec![c],
        })
        .collect()
}

// ---------- validation ----------

pub fn valid_date(s: &str) -> bool {
    let p: Vec<&str> = s.split('-').collect();
    if p.len() != 3 {
        return false;
    }
    let (Ok(y), Ok(m), Ok(d)) = (
        p[0].parse::<i64>(),
        p[1].parse::<u32>(),
        p[2].parse::<u32>(),
    ) else {
        return false;
    };
    if !(1..=12).contains(&m) || d == 0 {
        return false;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let dim = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ][(m - 1) as usize];
    d <= dim
}
pub fn valid_url(s: &str) -> bool {
    (s.starts_with("http://") || s.starts_with("https://"))
        && s.split("://")
            .nth(1)
            .map(|r| r.contains('.') && !r.contains(char::is_whitespace))
            .unwrap_or(false)
}
pub fn valid_email(s: &str) -> bool {
    let mut it = s.split('@');
    matches!((it.next(), it.next(), it.next()),
        (Some(a), Some(b), None) if !a.is_empty() && b.contains('.')
            && !s.contains(char::is_whitespace))
}

/// Validate a call against its spec. Errors are path-qualified
/// ("query: required", "count: expected integer, got 'x'").
pub fn validate(spec: &ToolSpec, call: &ToolCall) -> Vec<String> {
    let mut errs = vec![];
    for p in &spec.params {
        match call.arg(&p.name) {
            None if p.required => errs.push(format!("{}: required", p.name)),
            None => {}
            Some(v) => {
                let ok = match p.kind {
                    ParamKind::Str | ParamKind::Path => !v.trim().is_empty(),
                    ParamKind::Int => v.trim().parse::<i64>().is_ok(),
                    ParamKind::Float => v.trim().parse::<f64>().is_ok(),
                    ParamKind::Bool => matches!(
                        v.trim().to_lowercase().as_str(),
                        "true" | "false" | "yes" | "no" | "1" | "0"
                    ),
                    ParamKind::Date => valid_date(v.trim()),
                    ParamKind::Url => valid_url(v.trim()),
                    ParamKind::Email => valid_email(v.trim()),
                    ParamKind::Enum => p.choices.iter().any(|c| c.eq_ignore_ascii_case(v.trim())),
                };
                if !ok {
                    errs.push(format!(
                        "{}: expected {}, got '{}'",
                        p.name,
                        p.kind.name(),
                        v
                    ));
                }
            }
        }
    }
    for (k, _) in &call.args {
        if spec.param_spec(k).is_none() {
            errs.push(format!("{k}: unknown argument"));
        }
    }
    errs
}

// ---------- argument extraction ----------

fn extract_kv(q: &str) -> Vec<(String, String)> {
    // Scan for word=value anywhere ("search query=keimkern count=5",
    // "to=a@b.com, subject=Hi"). Value runs to whitespace/comma/
    // semicolon, or to the closing quote when quoted.
    let mut out = vec![];
    let chars: Vec<char> = q.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_alphabetic() || chars[i] == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let key: String = chars[start..i].iter().collect::<String>().to_lowercase();
            if i < chars.len() && chars[i] == '=' && key.len() < 32 {
                i += 1;
                let value = if i < chars.len() && (chars[i] == '"' || chars[i] == '\'') {
                    let quote = chars[i];
                    i += 1;
                    let vs = i;
                    while i < chars.len() && chars[i] != quote {
                        i += 1;
                    }
                    let v: String = chars[vs..i].iter().collect();
                    i += 1;
                    v
                } else {
                    let vs = i;
                    while i < chars.len()
                        && !chars[i].is_whitespace()
                        && chars[i] != ','
                        && chars[i] != ';'
                    {
                        i += 1;
                    }
                    chars[vs..i].iter().collect::<String>()
                };
                if !value.is_empty() {
                    out.push((key, value));
                }
                continue;
            }
        } else {
            i += 1;
        }
    }
    out
}
fn first_quoted(q: &str) -> Option<String> {
    let start = q.find('"')?;
    let rest = &q[start + 1..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}
fn find_url(q: &str) -> Option<String> {
    q.split_whitespace()
        .map(|w| w.trim_matches(|c| matches!(c, '(' | ')' | '<' | '>' | ',' | ';')))
        .find(|w| valid_url(w))
        .map(|w| w.to_string())
}
fn find_email(q: &str) -> Option<String> {
    q.split_whitespace()
        .map(|w| w.trim_matches(|c| matches!(c, '(' | ')' | '<' | '>' | ',' | ';')))
        .find(|w| valid_email(w))
        .map(|w| w.to_string())
}
fn find_date(q: &str) -> Option<String> {
    q.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-'))
        .find(|w| valid_date(w))
        .map(|w| w.to_string())
}
fn find_number(q: &str) -> Option<String> {
    q.split_whitespace()
        .map(|w| w.trim_matches(|c: char| matches!(c, ',' | ';' | '?' | '!')))
        .find(|w| w.parse::<f64>().is_ok())
        .map(|w| w.to_string())
}
fn find_path(q: &str) -> Option<String> {
    q.split_whitespace()
        .map(|w| w.trim_matches(|c| matches!(c, '"' | '\'' | ',' | ';')))
        .find(|w| (w.contains('/') || w.contains('\\')) && !valid_url(w) && w.len() > 2)
        .map(|w| w.to_string())
}
/// Text after a trigger phrase ("search for", "look up", ...).
fn after_phrase<'a>(lower: &'a str, orig: &'a str, phrases: &[&str]) -> Option<String> {
    for ph in phrases {
        if let Some(pos) = lower.find(ph) {
            let rest = orig[pos + ph.len()..]
                .trim()
                .trim_start_matches(|c| c == ':' || c == ' ')
                .trim_end_matches(|c| c == '?' || c == '.');
            // Strip trailing chain clauses.
            let rest = rest
                .split(" and then ")
                .next()
                .unwrap_or(rest)
                .split(" then ")
                .next()
                .unwrap_or(rest)
                .trim();
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
        }
    }
    None
}

/// Fill a call's args from natural language + explicit key=value.
pub fn extract_args(spec: &ToolSpec, query: &str) -> Vec<(String, String)> {
    let lower = query.to_lowercase();
    let mut args: Vec<(String, String)> = vec![];
    let set = |args: &mut Vec<(String, String)>, k: &str, v: String| {
        if spec.param_spec(k).is_some() && !args.iter().any(|(ek, _)| ek == k) {
            args.push((k.into(), v));
        }
    };
    for (k, v) in extract_kv(query) {
        set(&mut args, &k, v);
    }
    for p in &spec.params {
        if args.iter().any(|(k, _)| k == &p.name) {
            continue;
        }
        let v = match p.kind {
            ParamKind::Url => find_url(query),
            ParamKind::Email => find_email(query),
            ParamKind::Date => find_date(query),
            ParamKind::Int | ParamKind::Float => find_number(query),
            ParamKind::Path => find_path(query),
            ParamKind::Bool => {
                if lower.contains(" yes") || lower.ends_with("yes") {
                    Some("true".into())
                } else if lower.contains(" no ") || lower.ends_with(" no") {
                    Some("false".into())
                } else {
                    None
                }
            }
            ParamKind::Enum => p
                .choices
                .iter()
                .find(|c| {
                    lower
                        .split(|ch: char| !ch.is_alphanumeric())
                        .any(|w| w == c.to_lowercase())
                })
                .cloned(),
            ParamKind::Str => {
                let named = match p.name.as_str() {
                    "query" | "q" | "search" => after_phrase(
                        &lower,
                        query,
                        &[
                            "search for",
                            "search",
                            "look up",
                            "lookup",
                            "find",
                            "google",
                            "query:",
                        ],
                    ),
                    "location" | "city" | "place" => {
                        after_phrase(&lower, query, &["weather in", "forecast for", " in "])
                            .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
                    }
                    "expression" | "expr" => after_phrase(
                        &lower,
                        query,
                        &["calculate", "compute", "what is", "evaluate"],
                    ),
                    "text" | "message" | "content" => first_quoted(query).or_else(|| {
                        after_phrase(&lower, query, &["summarize:", "summarise:", "text:"])
                    }),
                    "title" | "name" | "subject" => first_quoted(query),
                    _ => first_quoted(query),
                };
                named
            }
        };
        if let Some(v) = v {
            set(&mut args, &p.name, v);
        }
    }
    args
}

// ---------- adaptive router ----------

#[derive(Clone, Copy, Debug, Default)]
pub struct ToolStats {
    pub success: u32,
    pub failure: u32,
}
impl ToolStats {
    pub fn attempts(&self) -> u32 {
        self.success + self.failure
    }
    /// Beta(1,1) posterior mean.
    pub fn reliability(&self) -> f32 {
        (self.success as f32 + 1.0) / (self.attempts() as f32 + 2.0)
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub steps: Vec<ToolCall>,
    /// Required slots still missing on the (first) incomplete step.
    pub missing: Vec<String>,
    pub confidence: f32,
    pub reason: String,
}
impl Plan {
    pub fn ready(&self) -> bool {
        !self.steps.is_empty() && self.missing.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct ToolRouter {
    pub tools: Vec<ToolSpec>,
    pub stats: HashMap<String, ToolStats>,
    /// Below this intent score, decline (escalate to core/expert).
    pub min_score: f32,
}
impl Default for ToolRouter {
    fn default() -> Self {
        ToolRouter::with_builtins()
    }
}
impl ToolRouter {
    pub fn new() -> Self {
        ToolRouter {
            tools: vec![],
            stats: HashMap::new(),
            min_score: 0.35,
        }
    }
    pub fn register(&mut self, spec: ToolSpec) {
        if let Some(e) = self.tools.iter_mut().find(|t| t.name == spec.name) {
            *e = spec;
        } else {
            self.tools.push(spec);
        }
    }
    pub fn spec(&self, name: &str) -> Option<&ToolSpec> {
        self.tools.iter().find(|t| t.name == name)
    }

    pub fn with_builtins() -> Self {
        let mut r = ToolRouter::new();
        r.register(
            ToolSpec::new(
                "web_search",
                "Search the web for current information",
                &[
                    "search",
                    "look up",
                    "lookup",
                    "google",
                    "find online",
                    "latest",
                    "news about",
                    "what happened",
                ],
            )
            .param(
                ParamSpec::new("query", ParamKind::Str, true).prompt("What should I search for?"),
            )
            .param(ParamSpec::new("count", ParamKind::Int, false))
            .fallback("bm25_search"),
        );
        r.register(
            ToolSpec::new(
                "bm25_search",
                "Search local registered documents (offline fallback)",
                &["search documents", "search docs", "local search"],
            )
            .param(ParamSpec::new("query", ParamKind::Str, true)),
        );
        r.register(
            ToolSpec::new(
                "fetch_url",
                "Fetch a web page by URL",
                &["fetch", "open url", "download page", "get page", "visit"],
            )
            .param(ParamSpec::new("url", ParamKind::Url, true).prompt("Which URL should I fetch?"))
            .fallback("web_search"),
        );
        r.register(
            ToolSpec::new(
                "summarize_results",
                "Extractive summary of search results with citations",
                &["summarize", "summarise", "summary of", "tldr", "tl;dr"],
            )
            .param(ParamSpec::new("query", ParamKind::Str, false))
            .param(ParamSpec::new("text", ParamKind::Str, false)),
        );
        r.register(
            ToolSpec::new(
                "calculate",
                "Exact arithmetic",
                &["calculate", "compute", "evaluate", "how much is"],
            )
            .param(
                ParamSpec::new("expression", ParamKind::Str, true)
                    .prompt("What expression should I calculate?"),
            ),
        );
        r.register(
            ToolSpec::new(
                "weather",
                "Weather forecast for a place",
                &["weather", "forecast", "temperature in", "will it rain"],
            )
            .param(
                ParamSpec::new("location", ParamKind::Str, true).prompt("Weather for which place?"),
            )
            .param(ParamSpec::new("date", ParamKind::Date, false)),
        );
        r.register(
            ToolSpec::new(
                "send_email",
                "Send an email (sandbox-gated)",
                &["send email", "email to", "mail to"],
            )
            .param(
                ParamSpec::new("to", ParamKind::Email, true).prompt("Send to which email address?"),
            )
            .param(ParamSpec::new("subject", ParamKind::Str, true).prompt("What subject?"))
            .param(
                ParamSpec::new("text", ParamKind::Str, true).prompt("What should the message say?"),
            )
            .non_idempotent(),
        );
        r.register(
            ToolSpec::new(
                "read_file",
                "Read a local file",
                &["read file", "open file", "cat ", "show file"],
            )
            .param(ParamSpec::new("path", ParamKind::Path, true).prompt("Which file path?")),
        );
        r
    }

    /// Raw intent score 0..1 for one tool.
    pub fn intent_score(spec: &ToolSpec, query: &str) -> f32 {
        let lower = format!(" {} ", query.to_lowercase());
        let qtoks: HashSet<String> = content_tokens(query).into_iter().collect();
        let mut score = 0.0f32;
        for intent in &spec.intents {
            let il = intent.to_lowercase();
            if il.contains(' ') {
                if lower.contains(&il) {
                    score = score.max(0.9);
                }
            } else if qtoks.contains(&il) || lower.contains(&format!(" {il}")) {
                score = score.max(0.75);
            }
        }
        // Description overlap as weak evidence.
        let dtoks: HashSet<String> = content_tokens(&spec.description).into_iter().collect();
        if !dtoks.is_empty() {
            let ov = qtoks.intersection(&dtoks).count() as f32 / dtoks.len() as f32;
            score = score.max(ov * 0.6);
        }
        // Explicit tool name mention wins outright.
        if lower.contains(&spec.name.replace('_', " ")) || lower.contains(&spec.name) {
            score = score.max(0.95);
        }
        // Name-word coverage (stemmed): "events" matches list_events
        // over create_event; namespaced MCP names use the tool part.
        let tool_part = spec.name.rsplit("__").next().unwrap_or(&spec.name);
        let name_words: Vec<String> = tool_part
            .split(['_', '-'])
            .filter(|w| w.len() > 2)
            .map(|w| stem(w))
            .collect();
        if !name_words.is_empty() {
            let qstems: HashSet<String> = qtoks.iter().map(|t| stem(t)).collect();
            let hit = name_words.iter().filter(|w| qstems.contains(*w)).count() as f32;
            if hit > 0.0 {
                // Capped below a real intent match (0.75) so a
                // name-word coincidence never beats declared intent.
                score = score.max(0.5 + 0.2 * hit / name_words.len() as f32);
            }
        }
        score
    }

    /// Adaptive score: intent discounted by learned reliability,
    /// plus a small UCB exploration bonus so untried tools can
    /// prove themselves. This is the "adaptive" in tool-calling.
    pub fn adaptive_score(&self, spec: &ToolSpec, query: &str) -> f32 {
        let intent = Self::intent_score(spec, query);
        if intent <= 0.0 {
            return 0.0;
        }
        let st = self.stats.get(&spec.name).copied().unwrap_or_default();
        let total: u32 = self.stats.values().map(|s| s.attempts()).sum();
        let explore = if total > 0 {
            0.05 * (((total as f32 + 2.0).ln()) / (st.attempts() as f32 + 1.0))
                .sqrt()
                .min(1.0)
        } else {
            0.0
        };
        intent * (0.5 + 0.5 * st.reliability()) + explore
    }

    /// Ranked candidate tools for a query (best first). Required-
    /// slot fill is evidence: a tool whose required params the query
    /// already supplies beats a same-intent tool missing its slots
    /// (MCP get_forecast city=Tacoma over builtin weather).
    pub fn rank(&self, query: &str) -> Vec<(String, f32)> {
        let mut v: Vec<(String, f32)> = self
            .tools
            .iter()
            .map(|t| {
                let mut s = self.adaptive_score(t, query);
                if s > 0.0 {
                    let required: Vec<&ParamSpec> =
                        t.params.iter().filter(|p| p.required).collect();
                    if !required.is_empty() {
                        let args = extract_args(t, query);
                        let filled = required
                            .iter()
                            .filter(|p| args.iter().any(|(k, _)| k == &p.name))
                            .count() as f32;
                        s += 0.2 * filled / required.len() as f32;
                    }
                }
                (t.name.clone(), s)
            })
            .filter(|(_, s)| *s > 0.0)
            .collect();
        v.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        v
    }

    /// Plan a single tool call. Declines (empty steps) below the
    /// intent bar — fail upward to core/expert instead of guessing.
    pub fn plan_one(&self, query: &str) -> Plan {
        let ranked = self.rank(query);
        let Some((name, score)) = ranked.first() else {
            return Plan {
                steps: vec![],
                missing: vec![],
                confidence: 0.0,
                reason: "no tool intent matched".into(),
            };
        };
        if *score < self.min_score {
            return Plan {
                steps: vec![],
                missing: vec![],
                confidence: *score,
                reason: format!("best tool {name} score {score:.2} below bar"),
            };
        }
        let spec = self.spec(name).unwrap();
        let args = extract_args(spec, query);
        let call = ToolCall {
            tool: name.clone(),
            args,
            confidence: score.min(1.0),
            reason: format!(
                "intent->{name} adaptive {score:.2} \
                reliability {:.2}",
                self.stats.get(name).map(|s| s.reliability()).unwrap_or(0.5)
            ),
        };
        let missing: Vec<String> = spec
            .params
            .iter()
            .filter(|p| p.required && call.arg(&p.name).is_none())
            .map(|p| p.name.clone())
            .collect();
        Plan {
            steps: vec![call],
            missing,
            confidence: score.min(1.0),
            reason: format!("single tool {name}"),
        }
    }

    /// Plan a chain: explicit "then" segments, or implicit
    /// search->summarize. Later steps may reference $prev.
    pub fn plan(&self, query: &str) -> Plan {
        let lower = query.to_lowercase();
        let wants_summary = ["summarize", "summarise", "summary", "tldr"]
            .iter()
            .any(|w| lower.contains(w));
        let wants_search = [
            "search",
            "look up",
            "lookup",
            "find online",
            "latest",
            "news",
        ]
        .iter()
        .any(|w| lower.contains(w));
        if wants_search && wants_summary {
            let search_q = after_phrase(
                &lower,
                query,
                &["search for", "search", "look up", "lookup", "find"],
            )
            .map(|s| {
                s.replace("and summarize", "")
                    .replace("and summarise", "")
                    .trim()
                    .to_string()
            })
            .filter(|s| !s.is_empty());
            if let Some(q) = search_q {
                let steps = vec![
                    ToolCall {
                        tool: "web_search".into(),
                        args: vec![("query".into(), q.clone())],
                        confidence: 0.9,
                        reason: "chain: search".into(),
                    },
                    ToolCall {
                        tool: "summarize_results".into(),
                        args: vec![("query".into(), q), ("text".into(), "$prev".into())],
                        confidence: 0.9,
                        reason: "chain: summarize $prev".into(),
                    },
                ];
                return Plan {
                    steps,
                    missing: vec![],
                    confidence: 0.9,
                    reason: "implicit search->summarize chain".into(),
                };
            }
        }
        let segments: Vec<&str> = query
            .split(" and then ")
            .flat_map(|s| s.split("; then "))
            .flat_map(|s| s.split(" then "))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if segments.len() > 1 {
            let mut steps = vec![];
            let mut conf = 1.0f32;
            for seg in &segments {
                let p = self.plan_one(seg);
                if p.steps.is_empty() || !p.missing.is_empty() {
                    return Plan {
                        steps: vec![],
                        missing: p.missing,
                        confidence: p.confidence,
                        reason: format!("chain segment declined: {seg}"),
                    };
                }
                conf = conf.min(p.confidence);
                steps.extend(p.steps);
            }
            // Dataflow: a summarize/text step consumes $prev.
            for i in 1..steps.len() {
                if let Some(spec) = self.spec(&steps[i].tool.clone()) {
                    if spec.param_spec("text").is_some() && steps[i].arg("text").is_none() {
                        steps[i].set_arg("text", "$prev");
                    }
                }
            }
            return Plan {
                steps,
                missing: vec![],
                confidence: conf,
                reason: "explicit then-chain".into(),
            };
        }
        self.plan_one(query)
    }

    pub fn record(&mut self, tool: &str, success: bool) {
        let st = self.stats.entry(tool.into()).or_default();
        if success {
            st.success += 1;
        } else {
            st.failure += 1;
        }
    }
    /// Persist stats: "tool success failure" lines.
    pub fn stats_to_text(&self) -> String {
        let mut lines: Vec<String> = self
            .stats
            .iter()
            .map(|(k, v)| format!("{k} {} {}", v.success, v.failure))
            .collect();
        lines.sort();
        lines.join("\n")
    }
    pub fn stats_from_text(&mut self, text: &str) {
        for line in text.lines() {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() == 3 {
                if let (Ok(s), Ok(f)) = (p[1].parse(), p[2].parse()) {
                    self.stats.insert(
                        p[0].into(),
                        ToolStats {
                            success: s,
                            failure: f,
                        },
                    );
                }
            }
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.tools
            .iter()
            .map(|t| {
                t.name.len()
                    + t.description.len()
                    + t.intents.iter().map(|i| i.len() + 24).sum::<usize>()
                    + t.params.len() * 96
                    + 128
            })
            .sum::<usize>()
            + self.stats.len() * 64
    }
}

// ---------- slot-filling session ----------

#[derive(Clone, Debug, PartialEq)]
pub enum SlotReply {
    Ask(String),      // prompt for the next missing slot
    Ready(ToolCall),  // all required slots filled + valid
    Invalid(String),  // supplied value failed validation
    Declined(String), // no tool intent
}

/// Stateful pending-call slot filling (one conversation).
pub struct ToolSession {
    pub pending: Option<ToolCall>,
    pub missing: Vec<String>,
}
impl Default for ToolSession {
    fn default() -> Self {
        Self::new()
    }
}
impl ToolSession {
    pub fn new() -> Self {
        ToolSession {
            pending: None,
            missing: vec![],
        }
    }

    pub fn start(&mut self, router: &ToolRouter, query: &str) -> SlotReply {
        let plan = router.plan(query);
        if plan.steps.is_empty() {
            return SlotReply::Declined(plan.reason);
        }
        let call = plan.steps[0].clone();
        self.missing = plan.missing;
        self.pending = Some(call);
        self.next(router)
    }
    fn next(&mut self, router: &ToolRouter) -> SlotReply {
        let call = self.pending.clone().unwrap();
        if let Some(m) = self.missing.first() {
            let prompt = router
                .spec(&call.tool)
                .and_then(|s| s.param_spec(m))
                .map(|p| p.prompt.clone())
                .unwrap_or_else(|| format!("What is the {m}?"));
            return SlotReply::Ask(prompt);
        }
        self.pending = None;
        SlotReply::Ready(call)
    }
    /// Feed the user's answer to the pending slot prompt.
    pub fn fill(&mut self, router: &ToolRouter, answer: &str) -> SlotReply {
        let Some(mut call) = self.pending.clone() else {
            return SlotReply::Declined("no pending tool call".into());
        };
        let Some(slot) = self.missing.first().cloned() else {
            return self.next(router);
        };
        // Accept key=value for any missing slot, else bare value.
        let kv = extract_kv(answer);
        let (name, value) = kv
            .iter()
            .find(|(k, _)| self.missing.contains(k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .unwrap_or((slot.clone(), answer.trim().to_string()));
        if value.is_empty() || value.eq_ignore_ascii_case("cancel") {
            self.pending = None;
            self.missing.clear();
            return SlotReply::Declined("cancelled".into());
        }
        call.set_arg(&name, &value);
        if let Some(spec) = router.spec(&call.tool) {
            let errs: Vec<String> = validate(spec, &call)
                .into_iter()
                .filter(|e| e.starts_with(&format!("{name}:")))
                .collect();
            if !errs.is_empty() {
                return SlotReply::Invalid(errs.join("; "));
            }
        }
        self.pending = Some(call);
        self.missing.retain(|m| m != &name);
        self.next(router)
    }
}

// ---------- execution policy ----------

/// Execution seam: sandbox/MCP/API layer implements this. Returning
/// Err with a transient marker (timeout/429/503/temporary) enables
/// retry on idempotent tools.
pub trait ToolExecutor {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String>;
}
impl<F: FnMut(&ToolCall) -> Result<String, String>> ToolExecutor for F {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        self(call)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ExecPolicy {
    pub max_retries: u32,
    pub use_fallback: bool,
    pub verify: bool,
}
impl Default for ExecPolicy {
    fn default() -> Self {
        ExecPolicy {
            max_retries: 2,
            use_fallback: true,
            verify: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExecOutcome {
    pub text: String,
    pub tool_used: String,
    pub attempts: u32,
    pub fell_back: bool,
    pub verified: bool,
    pub backoff_ms: Vec<u64>, // schedule that would be slept
    pub log: Vec<String>,
}

fn is_transient(err: &str) -> bool {
    let e = err.to_lowercase();
    [
        "timeout",
        "timed out",
        "429",
        "503",
        "temporary",
        "temporarily",
        "connection reset",
        "try again",
    ]
    .iter()
    .any(|m| e.contains(m))
}

/// Deterministic result verification (no generation): nonempty, no
/// error markers, tool-shape checks (numeric for calculate,
/// citations for summarize_results, URL-ish for fetch).
pub fn verify_result(tool: &str, text: &str) -> (bool, String) {
    let t = text.trim();
    if t.is_empty() {
        return (false, "empty result".into());
    }
    let lower = t.to_lowercase();
    for m in [
        "error:",
        "exception",
        "traceback",
        "not found",
        "permission denied",
    ] {
        if lower.starts_with(m) || lower.contains(&format!("\n{m}")) {
            return (false, format!("error marker: {m}"));
        }
    }
    match tool {
        "calculate" => {
            let numeric = t.chars().any(|c| c.is_ascii_digit());
            (
                numeric,
                if numeric {
                    "numeric".into()
                } else {
                    "no number in result".into()
                },
            )
        }
        "summarize_results" => {
            let cited = t.contains('[') && t.contains(']');
            (
                cited,
                if cited {
                    "citations present".into()
                } else {
                    "summary without citations".into()
                },
            )
        }
        _ => (true, "shape ok".into()),
    }
}

impl ToolRouter {
    /// Execute a plan with retry/fallback/verification, recording
    /// success stats (the adaptation loop). $prev is substituted
    /// with the previous step's verified text.
    pub fn execute_plan<E: ToolExecutor>(
        &mut self,
        plan: &Plan,
        exec: &mut E,
        policy: ExecPolicy,
    ) -> Result<ExecOutcome, String> {
        if plan.steps.is_empty() {
            return Err("empty plan".into());
        }
        if !plan.missing.is_empty() {
            return Err(format!("missing slots: {}", plan.missing.join(", ")));
        }
        let mut prev = String::new();
        let mut total_attempts = 0u32;
        let mut log = vec![];
        let mut last: Option<ExecOutcome> = None;
        for step in &plan.steps {
            let mut call = step.clone();
            for (_, v) in call.args.iter_mut() {
                if v == "$prev" {
                    *v = prev.clone();
                }
            }
            if let Some(spec) = self.spec(&call.tool).cloned() {
                let errs = validate(&spec, &call);
                // $prev-substituted text may exceed Str checks only if empty.
                let hard: Vec<&String> = errs
                    .iter()
                    .filter(|e| !e.contains("unknown argument"))
                    .collect();
                if !hard.is_empty() {
                    return Err(format!(
                        "validation: {}",
                        hard.iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>()
                            .join("; ")
                    ));
                }
            }
            let out = self.execute_one(&call, exec, policy)?;
            total_attempts += out.attempts;
            log.extend(out.log.iter().cloned());
            prev = out.text.clone();
            last = Some(out);
        }
        let mut out = last.unwrap();
        out.attempts = total_attempts;
        out.log = log;
        Ok(out)
    }

    fn execute_one<E: ToolExecutor>(
        &mut self,
        call: &ToolCall,
        exec: &mut E,
        policy: ExecPolicy,
    ) -> Result<ExecOutcome, String> {
        let spec = self.spec(&call.tool).cloned();
        let idempotent = spec.as_ref().map(|s| s.idempotent).unwrap_or(false);
        let mut attempts = 0u32;
        let mut backoff = vec![];
        let mut log = vec![];
        let mut last_err = String::new();
        loop {
            attempts += 1;
            match exec.execute(call) {
                Ok(text) => {
                    let (ok, why) = if policy.verify {
                        verify_result(&call.tool, &text)
                    } else {
                        (true, "verify off".into())
                    };
                    log.push(format!("{} attempt {attempts}: ok ({why})", call.tool));
                    if ok || !policy.verify {
                        self.record(&call.tool, true);
                        return Ok(ExecOutcome {
                            text,
                            tool_used: call.tool.clone(),
                            attempts,
                            fell_back: false,
                            verified: ok,
                            backoff_ms: backoff,
                            log,
                        });
                    }
                    last_err = format!("verification failed: {why}");
                    self.record(&call.tool, false);
                    break;
                }
                Err(e) => {
                    log.push(format!("{} attempt {attempts}: err {e}", call.tool));
                    last_err = e.clone();
                    let can_retry =
                        idempotent && is_transient(&e) && attempts <= policy.max_retries;
                    if can_retry {
                        backoff.push(100u64 << (attempts - 1)); // 100,200,400
                        continue;
                    }
                    self.record(&call.tool, false);
                    break;
                }
            }
        }
        // Fallback tool, args filtered to its schema.
        if policy.use_fallback {
            if let Some(fb) = spec.as_ref().and_then(|s| s.fallback.clone()) {
                if let Some(fspec) = self.spec(&fb).cloned() {
                    let args: Vec<(String, String)> = call
                        .args
                        .iter()
                        .filter(|(k, _)| fspec.param_spec(k).is_some())
                        .cloned()
                        .collect();
                    let fcall = ToolCall {
                        tool: fb.clone(),
                        args,
                        confidence: call.confidence * 0.9,
                        reason: format!("fallback from {}", call.tool),
                    };
                    log.push(format!("falling back {} -> {fb}", call.tool));
                    match exec.execute(&fcall) {
                        Ok(text) => {
                            let (ok, _) = verify_result(&fb, &text);
                            self.record(&fb, ok);
                            if ok {
                                return Ok(ExecOutcome {
                                    text,
                                    tool_used: fb,
                                    attempts: attempts + 1,
                                    fell_back: true,
                                    verified: true,
                                    backoff_ms: backoff,
                                    log,
                                });
                            }
                            last_err = "fallback verification failed".into();
                        }
                        Err(e) => {
                            self.record(&fb, false);
                            last_err = format!("fallback {fb}: {e}");
                        }
                    }
                }
            }
        }
        Err(format!(
            "{} failed after {attempts} attempt(s): {last_err}",
            call.tool
        ))
    }
}

// ---------- extractive web-search summarization ----------

#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub body: String, // fetched page text, may be empty
}

/// Fetch seam: API/browser layer implements; failures keep snippet.
pub trait Fetcher {
    fn fetch(&mut self, url: &str) -> Result<String, String>;
}
impl<F: FnMut(&str) -> Result<String, String>> Fetcher for F {
    fn fetch(&mut self, url: &str) -> Result<String, String> {
        self(url)
    }
}

pub fn normalize_url(url: &str) -> String {
    let mut u = url.trim().to_lowercase();
    for p in ["https://", "http://"] {
        if let Some(r) = u.strip_prefix(p) {
            u = r.to_string();
        }
    }
    if let Some(r) = u.strip_prefix("www.") {
        u = r.to_string();
    }
    if let Some((base, query)) = u.clone().split_once('?') {
        let kept: Vec<&str> = query
            .split('&')
            .filter(|kv| !kv.starts_with("utm_") && !kv.starts_with("ref="))
            .collect();
        u = if kept.is_empty() {
            base.to_string()
        } else {
            format!("{base}?{}", kept.join("&"))
        };
    }
    u.trim_end_matches('/').to_string()
}

/// Strip HTML to text: drop script/style, tags -> space, decode the
/// common entities, collapse whitespace.
pub fn html_to_text(html: &str) -> String {
    let lower = html.to_lowercase();
    let mut out = String::with_capacity(html.len());
    let mut i = 0usize;
    let bytes = html.as_bytes();
    while i < html.len() {
        if lower[i..].starts_with("<script") || lower[i..].starts_with("<style") {
            let close = if lower[i..].starts_with("<script") {
                "</script>"
            } else {
                "</style>"
            };
            match lower[i..].find(close) {
                Some(end) => {
                    i += end + close.len();
                    continue;
                }
                None => break,
            }
        }
        if bytes[i] == b'<' {
            match html[i..].find('>') {
                Some(end) => {
                    out.push(' ');
                    i += end + 1;
                    continue;
                }
                None => break,
            }
        }
        // Copy one UTF-8 char.
        let ch_len = html[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        out.push_str(&html[i..i + ch_len]);
        i += ch_len;
    }
    let decoded = out
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ");
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        cur.push(*c);
        if matches!(c, '.' | '!' | '?') {
            let next_ok = chars.get(i + 1).map(|n| n.is_whitespace()).unwrap_or(true);
            // Avoid splitting decimals / abbreviations crudely.
            let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_digit = chars
                .get(i + 1)
                .map(|n| n.is_ascii_digit())
                .unwrap_or(false);
            if next_ok && !(prev_digit && next_digit) {
                let s = cur.trim().to_string();
                if s.len() >= 25 {
                    out.push(s);
                }
                cur.clear();
            }
        }
    }
    let s = cur.trim().to_string();
    if s.len() >= 25 {
        out.push(s);
    }
    out
}

/// Dedupe by normalized URL, then near-duplicate title+snippet
/// (Jaccard > 0.85), keeping the longest body. Returns (kept, dropped).
pub fn dedupe_results(results: Vec<SearchResult>) -> (Vec<SearchResult>, usize) {
    let mut kept: Vec<SearchResult> = vec![];
    let mut dropped = 0usize;
    for r in results {
        let nu = normalize_url(&r.url);
        let sig: HashSet<String> = content_tokens(&format!("{} {}", r.title, r.snippet))
            .into_iter()
            .collect();
        let dup = kept.iter().position(|k| {
            normalize_url(&k.url) == nu || {
                let ksig: HashSet<String> = content_tokens(&format!("{} {}", k.title, k.snippet))
                    .into_iter()
                    .collect();
                // Near-duplicate only when numbers also match: two
                // pages differing only in a figure are a potential
                // contradiction to flag, not a duplicate to drop.
                jaccard(&sig, &ksig) > 0.85
                    && numbers_in(&format!("{} {}", r.title, r.snippet))
                        == numbers_in(&format!("{} {}", k.title, k.snippet))
            }
        });
        match dup {
            Some(idx) => {
                dropped += 1;
                if r.body.len() > kept[idx].body.len() {
                    kept[idx].body = r.body;
                }
            }
            None => kept.push(r),
        }
    }
    (kept, dropped)
}

#[derive(Clone, Debug)]
pub struct WebSummary {
    /// Verbatim sentences with [n] citations, then source list.
    pub text: String,
    pub citations: Vec<(usize, String, String)>, // (n, title, url)
    pub contradictions: Vec<String>,
    pub sources_used: usize,
    pub duplicates_dropped: usize,
    pub sentences: usize,
}

/// Source-level provenance attached to a verbatim claim or evidence quote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimSourceEvidence {
    pub title: String,
    pub url: String,
    /// Approximate registrable-domain key; this groups likely siblings,
    /// but is not proof of ownership or editorial independence.
    pub publisher_key: Option<String>,
    pub quote: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimAssessment {
    /// At least one non-conflicting source from another publisher bucket.
    Corroborated,
    /// A source quote conflicts with the claim under lexical heuristics.
    Contested,
    /// Directly sourced, with no independent supporting source found.
    SingleSource,
}

impl ClaimAssessment {
    pub fn as_str(self) -> &'static str {
        match self {
            ClaimAssessment::Corroborated => "corroborated",
            ClaimAssessment::Contested => "contested",
            ClaimAssessment::SingleSource => "single_source",
        }
    }
}

/// Conservative use policy for one extractive claim. These are evidence
/// states, not calibrated probabilities or semantic-entailment judgments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimDisposition {
    /// Independent publisher buckets support the claim without a detected conflict.
    Answer,
    /// A traceable source exists, but independent corroboration was not found.
    Qualify,
    /// Do not choose a side when evidence conflicts or provenance is unusable.
    Abstain,
}

impl ClaimDisposition {
    pub fn as_str(self) -> &'static str {
        match self {
            ClaimDisposition::Answer => "answer",
            ClaimDisposition::Qualify => "qualify",
            ClaimDisposition::Abstain => "abstain",
        }
    }
}

/// Provenance and bounded lexical arbitration for one extractive summary
/// sentence. This is evidence mapping, not semantic entailment verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimEvidence {
    pub claim: String,
    pub provenance: ClaimSourceEvidence,
    pub supporting_sources: Vec<ClaimSourceEvidence>,
    pub conflicting_sources: Vec<ClaimSourceEvidence>,
    pub independent_supporters: usize,
    pub assessment: ClaimAssessment,
}

impl ClaimEvidence {
    /// Map existing evidence signals to an explicit answer/qualify/abstain
    /// action. Conflicts and missing traceable provenance take precedence;
    /// only independent corroboration permits an unqualified answer.
    pub fn disposition(&self) -> ClaimDisposition {
        if !valid_url(&self.provenance.url)
            || self.provenance.quote.trim().is_empty()
            || !self.conflicting_sources.is_empty()
            || self.assessment == ClaimAssessment::Contested
        {
            ClaimDisposition::Abstain
        } else if self.assessment == ClaimAssessment::Corroborated
            && self.independent_supporters > 0
        {
            ClaimDisposition::Answer
        } else {
            ClaimDisposition::Qualify
        }
    }
}

/// The existing summary plus opt-in structured, quote-level claim evidence.
#[derive(Clone, Debug)]
pub struct WebSummaryWithClaimEvidence {
    pub summary: WebSummary,
    pub claims: Vec<ClaimEvidence>,
}

fn numbers_in(s: &str) -> Vec<f64> {
    s.split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter_map(|w| w.parse::<f64>().ok())
        .collect()
}
fn is_negated(s: &str) -> bool {
    let l = format!(" {} ", s.to_lowercase());
    [
        " not ",
        " no ",
        " never ",
        "n't ",
        " fails ",
        " failed ",
        " cannot ",
        " won't ",
        " doesn't ",
        " isn't ",
        " aren't ",
    ]
    .iter()
    .any(|m| l.contains(m))
}

/// Contradiction flags over candidate sentences: shared subject
/// words (>=3 content tokens) with a negation flip, or differing
/// numbers. Flags quote both sides with citations — the reader
/// decides; the summarizer never silently picks a side.
fn find_contradictions(sents: &[(String, usize)]) -> Vec<String> {
    let mut out = vec![];
    for i in 0..sents.len() {
        for j in (i + 1)..sents.len() {
            let (a, ai) = &sents[i];
            let (b, bi) = &sents[j];
            if ai == bi {
                continue;
            }
            let at: HashSet<String> = content_tokens(a).into_iter().collect();
            let bt: HashSet<String> = content_tokens(b).into_iter().collect();
            let shared = at.intersection(&bt).count();
            if shared < 5 {
                continue;
            }
            if is_negated(a) != is_negated(b) {
                out.push(format!(
                    "negation conflict: \"{a}\" [{}] vs \
                    \"{b}\" [{}]",
                    ai + 1,
                    bi + 1
                ));
            } else {
                let (na, nb) = (numbers_in(a), numbers_in(b));
                if !na.is_empty()
                    && !nb.is_empty()
                    && na.iter().all(|x| nb.iter().all(|y| (x - y).abs() > 0.001))
                {
                    out.push(format!(
                        "numeric conflict: \"{a}\" [{}] vs \
                        \"{b}\" [{}]",
                        ai + 1,
                        bi + 1
                    ));
                }
            }
            if out.len() >= 5 {
                return out;
            }
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvidenceRelation {
    Support,
    Conflict,
}

/// Conservative lexical relation: conflicts reuse the existing negation /
/// number checks; support additionally requires substantial claim-token
/// coverage. It deliberately does not claim paraphrase or entailment ability.
fn evidence_relation(claim: &str, evidence: &str) -> Option<EvidenceRelation> {
    let claim_tokens: HashSet<String> = content_tokens(claim).into_iter().collect();
    let evidence_tokens: HashSet<String> = content_tokens(evidence).into_iter().collect();
    if claim_tokens.is_empty() || evidence_tokens.is_empty() {
        return None;
    }
    let shared = claim_tokens.intersection(&evidence_tokens).count();
    if shared < 5 {
        return None;
    }
    if is_negated(claim) != is_negated(evidence) {
        return Some(EvidenceRelation::Conflict);
    }
    let claim_numbers = numbers_in(claim);
    let evidence_numbers = numbers_in(evidence);
    if !claim_numbers.is_empty()
        && !evidence_numbers.is_empty()
        && claim_numbers
            .iter()
            .all(|x| evidence_numbers.iter().all(|y| (x - y).abs() > 0.001))
    {
        return Some(EvidenceRelation::Conflict);
    }
    if shared as f32 / claim_tokens.len() as f32 >= 0.5 {
        Some(EvidenceRelation::Support)
    } else {
        None
    }
}

fn source_evidence(result: &SearchResult, quote: &str) -> ClaimSourceEvidence {
    ClaimSourceEvidence {
        title: result.title.clone(),
        url: result.url.clone(),
        publisher_key: publisher_key(&result.url),
        quote: quote.to_string(),
    }
}

fn matching_evidence(
    claim: &str,
    primary_source: usize,
    candidates: &[(String, usize, usize)],
    sources: &[SearchResult],
    wanted: EvidenceRelation,
) -> Vec<ClaimSourceEvidence> {
    const MAX_MATCHES: usize = 5;
    let mut seen_urls = HashSet::new();
    let mut matches = Vec::new();
    for (quote, source_idx, _) in candidates {
        if *source_idx == primary_source || evidence_relation(claim, quote) != Some(wanted) {
            continue;
        }
        let url = &sources[*source_idx].url;
        let normalized = normalize_url(url);
        let identity = if normalized.is_empty() {
            format!("source-index:{source_idx}")
        } else {
            normalized
        };
        if seen_urls.insert(identity) {
            matches.push(source_evidence(&sources[*source_idx], quote));
            if matches.len() >= MAX_MATCHES {
                break;
            }
        }
    }
    matches
}

fn independent_supporter_count(
    provenance: &ClaimSourceEvidence,
    supporting: &[ClaimSourceEvidence],
) -> usize {
    let primary = provenance
        .publisher_key
        .clone()
        .unwrap_or_else(|| normalize_url(&provenance.url));
    let mut publishers = HashSet::new();
    for source in supporting {
        let publisher = source
            .publisher_key
            .clone()
            .unwrap_or_else(|| normalize_url(&source.url));
        if publisher != primary {
            publishers.insert(publisher);
        }
    }
    publishers.len()
}

/// Extractive summary: TF-IDF/BM25-style sentence scoring vs query,
/// MMR diversity, verbatim + cited. Declines (None) with no usable
/// sentences instead of generating filler.
pub fn summarize_results(
    query: &str,
    results: Vec<SearchResult>,
    max_sentences: usize,
) -> Option<WebSummary> {
    summarize_with_claim_evidence(query, results, max_sentences).map(|result| result.summary)
}

/// Additive evidence-rich variant of `summarize_results`. The quote-level
/// support/conflict links use bounded lexical checks and expose publisher
/// buckets so sibling domains do not appear to be independent corroborators.
pub fn summarize_with_claim_evidence(
    query: &str,
    results: Vec<SearchResult>,
    max_sentences: usize,
) -> Option<WebSummaryWithClaimEvidence> {
    let (kept, dropped) = dedupe_results(results);
    if kept.is_empty() {
        return None;
    }
    // Candidate sentences: (text, source_idx, position)
    let mut cands: Vec<(String, usize, usize)> = vec![];
    for (idx, r) in kept.iter().enumerate() {
        let text = if r.body.len() > r.snippet.len() {
            &r.body
        } else {
            &r.snippet
        };
        for (pos, s) in split_sentences(text).into_iter().enumerate() {
            cands.push((s, idx, pos));
        }
    }
    if cands.is_empty() {
        return None;
    }
    // IDF over candidate sentences.
    let n = cands.len() as f32;
    let mut df: HashMap<String, usize> = HashMap::new();
    let cand_toks: Vec<Vec<String>> = cands.iter().map(|(s, _, _)| content_tokens(s)).collect();
    for toks in &cand_toks {
        for t in toks.iter().collect::<HashSet<_>>() {
            *df.entry(t.clone()).or_default() += 1;
        }
    }
    let idf = |t: &str| -> f32 {
        let d = *df.get(t).unwrap_or(&0) as f32;
        ((n - d + 0.5) / (d + 0.5) + 1.0).ln().max(0.0)
    };
    let qtoks: HashSet<String> = content_tokens(query).into_iter().collect();
    let avg_len = cand_toks.iter().map(|t| t.len()).sum::<usize>() as f32 / n.max(1.0);
    let score = |i: usize| -> f32 {
        let toks = &cand_toks[i];
        if toks.is_empty() {
            return 0.0;
        }
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in toks {
            *tf.entry(t.as_str()).or_default() += 1;
        }
        // BM25 saturation (k1=1.5, b=0.75) over query terms, plus a
        // small centrality term (sum idf) and lead-position bonus.
        let len_norm = 1.0 - 0.75 + 0.75 * toks.len() as f32 / avg_len.max(1.0);
        let mut s = 0.0f32;
        for q in &qtoks {
            let f = *tf.get(q.as_str()).unwrap_or(&0) as f32;
            if f > 0.0 {
                s += idf(q) * (f * 2.5) / (f + 1.5 * len_norm);
            }
        }
        let centrality: f32 = tf.keys().map(|t| idf(t)).sum::<f32>() / (toks.len() as f32).sqrt();
        let pos_bonus = 1.0 / (1.0 + cands[i].2 as f32 * 0.5);
        s * 2.0 + centrality * 0.15 + pos_bonus * 0.3
    };
    let scores: Vec<f32> = (0..cands.len()).map(score).collect();
    let max_score = scores.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    // MMR selection (lambda 0.7 relevance / 0.3 diversity).
    let cand_sets: Vec<HashSet<String>> = cand_toks
        .iter()
        .map(|t| t.iter().cloned().collect())
        .collect();
    let mut selected: Vec<usize> = vec![];
    while selected.len() < max_sentences.min(cands.len()) {
        let mut best: Option<(usize, f32)> = None;
        for i in 0..cands.len() {
            if selected.contains(&i) {
                continue;
            }
            let sim = selected
                .iter()
                .map(|&j| jaccard(&cand_sets[i], &cand_sets[j]))
                .fold(0.0f32, f32::max);
            if sim > 0.8 {
                continue;
            } // near-duplicate sentence
            let mmr = 0.7 * (scores[i] / max_score) - 0.3 * sim;
            if best.map(|(_, bs)| mmr > bs).unwrap_or(true) {
                best = Some((i, mmr));
            }
        }
        match best {
            Some((i, _)) => selected.push(i),
            None => break,
        }
    }
    if selected.is_empty() {
        return None;
    }
    // Present in source order for readability.
    selected.sort_by_key(|&i| (cands[i].1, cands[i].2));
    let mut citations: Vec<(usize, String, String)> = vec![];
    let mut cite_no: HashMap<usize, usize> = HashMap::new();
    let mut lines = vec![];
    let mut claims = vec![];
    for &i in &selected {
        let src = cands[i].1;
        let no = *cite_no.entry(src).or_insert_with(|| {
            citations.push((
                citations.len() + 1,
                kept[src].title.clone(),
                kept[src].url.clone(),
            ));
            citations.len()
        });
        let claim = cands[i].0.clone();
        let provenance = source_evidence(&kept[src], &claim);
        let supporting_sources =
            matching_evidence(&claim, src, &cands, &kept, EvidenceRelation::Support);
        let conflicting_sources =
            matching_evidence(&claim, src, &cands, &kept, EvidenceRelation::Conflict);
        let independent_supporters = independent_supporter_count(&provenance, &supporting_sources);
        let assessment = if !conflicting_sources.is_empty() {
            ClaimAssessment::Contested
        } else if independent_supporters > 0 {
            ClaimAssessment::Corroborated
        } else {
            ClaimAssessment::SingleSource
        };
        claims.push(ClaimEvidence {
            claim: claim.clone(),
            provenance,
            supporting_sources,
            conflicting_sources,
            independent_supporters,
            assessment,
        });
        lines.push(format!("{claim} [{no}]"));
    }
    let sent_pairs: Vec<(String, usize)> =
        cands.iter().map(|(s, src, _)| (s.clone(), *src)).collect();
    let contradictions = find_contradictions(&sent_pairs);
    let mut text = lines.join(" ");
    if !contradictions.is_empty() {
        text.push_str("\nContradictions flagged:\n");
        for c in &contradictions {
            text.push_str(&format!("- {c}\n"));
        }
    }
    text.push_str("\nSources:\n");
    for (no, title, url) in &citations {
        text.push_str(&format!("[{no}] {title} — {url}\n"));
    }
    Some(WebSummaryWithClaimEvidence {
        summary: WebSummary {
            text: text.trim_end().to_string(),
            citations,
            contradictions,
            sources_used: kept.len(),
            duplicates_dropped: dropped,
            sentences: selected.len(),
        },
        claims,
    })
}

/// Fetch bodies for results lacking them, then summarize.
/// Returns (summary, fetched_ok, fetch_failed).
pub fn fetch_and_summarize<F: Fetcher>(
    query: &str,
    mut results: Vec<SearchResult>,
    fetcher: &mut F,
    max_sentences: usize,
) -> (Option<WebSummary>, usize, usize) {
    let (mut ok, mut failed) = (0usize, 0usize);
    for r in results.iter_mut() {
        if r.body.is_empty() && valid_url(&r.url) {
            match fetcher.fetch(&r.url) {
                Ok(html) => {
                    r.body = html_to_text(&html);
                    ok += 1;
                }
                Err(_) => failed += 1, // snippet still usable
            }
        }
    }
    (summarize_results(query, results, max_sentences), ok, failed)
}

// ---------- API seam (api.rs registration) ----------

/// Tool definitions for /tools/list, as JSON text (api.rs wraps in
/// its Value type). Names: plan_tool, summarize_web_results.
pub fn api_tool_definitions_json() -> String {
    "[{\"type\":\"function\",\"function\":{\"name\":\"plan_tool\",\
     \"description\":\"Deterministic adaptive tool-calling planner: \
     intent->tool, schema slot filling, chaining, success-stat \
     re-ranking; declines instead of guessing\",\
     \"parameters\":{\"type\":\"object\",\"properties\":\
     {\"query\":{\"type\":\"string\"}},\"required\":[\"query\"]}}},\
     {\"type\":\"function\",\"function\":{\"name\":\
     \"summarize_web_results\",\"description\":\"Extractive cited \
     summary of supplied web search results with dedupe and \
     contradiction flags and claim decisions (answer/qualify/abstain); \
     verbatim sentences, no generation\",\
     \"parameters\":{\"type\":\"object\",\"properties\":\
     {\"query\":{\"type\":\"string\"},\"results\":{\"type\":\"array\"}},\
     \"required\":[\"query\",\"results\"]}}}]"
        .to_string()
}

/// plan_tool dispatch: returns (json_text, tier, mechanism) in the
/// shape api.rs call_tool uses. Execution stays sandbox-owned.
pub fn api_plan_tool(router: &ToolRouter, query: &str) -> (String, &'static str, String) {
    let plan = router.plan(query);
    if plan.steps.is_empty() {
        return (
            format!(
                "{{\"declined\":true,\"reason\":\"{}\"}}",
                json_escape(&plan.reason)
            ),
            "pseudo-ai",
            "tool-planner".into(),
        );
    }
    let steps: Vec<String> = plan.steps.iter().map(|s| s.to_json()).collect();
    let missing: Vec<String> = plan
        .missing
        .iter()
        .map(|m| format!("\"{}\"", json_escape(m)))
        .collect();
    (
        format!(
            "{{\"steps\":[{}],\"missing\":[{}],\"ready\":{},\
        \"confidence\":{:.3},\"reason\":\"{}\"}}",
            steps.join(","),
            missing.join(","),
            plan.ready(),
            plan.confidence,
            json_escape(&plan.reason)
        ),
        "pseudo-ai",
        "tool-planner".into(),
    )
}

fn claim_source_json(source: &ClaimSourceEvidence) -> String {
    let publisher = source
        .publisher_key
        .as_ref()
        .map(|key| format!("\"{}\"", json_escape(key)))
        .unwrap_or_else(|| "null".into());
    format!(
        "{{\"title\":\"{}\",\"url\":\"{}\",\
        \"publisher_key\":{},\"quote\":\"{}\"}}",
        json_escape(&source.title),
        json_escape(&source.url),
        publisher,
        json_escape(&source.quote)
    )
}

fn claim_evidence_json(claims: &[ClaimEvidence]) -> String {
    let rows: Vec<String> = claims
        .iter()
        .map(|claim| {
            let supporting = claim
                .supporting_sources
                .iter()
                .map(claim_source_json)
                .collect::<Vec<_>>()
                .join(",");
            let conflicting = claim
                .conflicting_sources
                .iter()
                .map(claim_source_json)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{{\"claim\":\"{}\",\"assessment\":\"{}\",\
            \"decision\":\"{}\",\
            \"provenance\":{},\"supporting_sources\":[{}],\
            \"conflicting_sources\":[{}],\
            \"independent_supporters\":{}}}",
                json_escape(&claim.claim),
                claim.assessment.as_str(),
                claim.disposition().as_str(),
                claim_source_json(&claim.provenance),
                supporting,
                conflicting,
                claim.independent_supporters
            )
        })
        .collect();
    format!("[{}]", rows.join(","))
}

/// summarize_web_results dispatch over (title,url,snippet,body) rows.
pub fn api_summarize_web(
    query: &str,
    rows: Vec<(String, String, String, String)>,
    max_sentences: usize,
) -> (String, &'static str, String) {
    let results: Vec<SearchResult> = rows
        .into_iter()
        .map(|(title, url, snippet, body)| SearchResult {
            title,
            url,
            snippet,
            body,
        })
        .collect();
    match summarize_with_claim_evidence(query, results, max_sentences) {
        Some(result) => (
            format!(
                "{{\"summary\":\"{}\",\"sentences\":{},\
            \"sources_used\":{},\"duplicates_dropped\":{},\
            \"contradictions\":{},\"claim_evidence\":{}}}",
                json_escape(&result.summary.text),
                result.summary.sentences,
                result.summary.sources_used,
                result.summary.duplicates_dropped,
                result.summary.contradictions.len(),
                claim_evidence_json(&result.claims)
            ),
            "pseudo-ai",
            "web-summary".into(),
        ),
        None => (
            "{\"declined\":true,\"reason\":\"no usable sentences\"}".into(),
            "pseudo-ai",
            "web-summary".into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sr(title: &str, url: &str, snippet: &str) -> SearchResult {
        SearchResult {
            title: title.into(),
            url: url.into(),
            snippet: snippet.into(),
            body: String::new(),
        }
    }

    #[test]
    fn selection_and_extraction() {
        let r = ToolRouter::with_builtins();
        let p = r.plan("search for rust ownership rules");
        assert!(p.ready(), "{p:?}");
        assert_eq!(p.steps[0].tool, "web_search");
        assert_eq!(p.steps[0].arg("query"), Some("rust ownership rules"));
        let p = r.plan("fetch https://example.com/page");
        assert_eq!(p.steps[0].tool, "fetch_url");
        assert_eq!(p.steps[0].arg("url"), Some("https://example.com/page"));
        let p = r.plan("weather in Tacoma");
        assert_eq!(p.steps[0].tool, "weather");
        assert_eq!(p.steps[0].arg("location"), Some("Tacoma"));
        let p = r.plan("calculate 12 * 9 + 3");
        assert_eq!(p.steps[0].tool, "calculate");
        // Novel intent declines instead of guessing.
        assert!(r.plan("write a poem about the moon").steps.is_empty());
        // Explicit key=value wins.
        let p = r.plan("search query=keimkern count=5");
        assert_eq!(p.steps[0].arg("query"), Some("keimkern"));
        assert_eq!(p.steps[0].arg("count"), Some("5"));
    }

    #[test]
    fn slot_filling_and_validation() {
        let r = ToolRouter::with_builtins();
        let mut s = ToolSession::new();
        match s.start(&r, "send email") {
            SlotReply::Ask(q) => assert!(q.contains("email"), "{q}"),
            other => panic!("expected Ask, got {other:?}"),
        }
        // Invalid email rejected, slot stays pending.
        match s.fill(&r, "not-an-email") {
            SlotReply::Invalid(e) => assert!(e.contains("to:"), "{e}"),
            other => panic!("expected Invalid, got {other:?}"),
        }
        assert!(matches!(
            s.fill(&r, "stanley@example.com"),
            SlotReply::Ask(_)
        ));
        assert!(matches!(s.fill(&r, "Hello there"), SlotReply::Ask(_)));
        match s.fill(&r, "Body text here") {
            SlotReply::Ready(call) => {
                assert_eq!(call.tool, "send_email");
                assert_eq!(call.arg("to"), Some("stanley@example.com"));
                assert!(validate(r.spec("send_email").unwrap(), &call).is_empty());
            }
            other => panic!("expected Ready, got {other:?}"),
        }
        // Validation errors are path-qualified.
        let spec = r.spec("weather").unwrap().clone();
        let bad = ToolCall {
            tool: "weather".into(),
            args: vec![("date".into(), "2026-02-31".into())],
            confidence: 1.0,
            reason: String::new(),
        };
        let errs = validate(&spec, &bad);
        assert!(errs.iter().any(|e| e.starts_with("location:")), "{errs:?}");
        assert!(errs.iter().any(|e| e.starts_with("date:")), "{errs:?}");
    }

    #[test]
    fn chaining() {
        let r = ToolRouter::with_builtins();
        let p = r.plan("search for keimkern seedify and summarize");
        assert_eq!(p.steps.len(), 2, "{p:?}");
        assert_eq!(p.steps[0].tool, "web_search");
        assert_eq!(p.steps[1].tool, "summarize_results");
        assert_eq!(p.steps[1].arg("text"), Some("$prev"));
        let p = r.plan("search for rust traits then calculate 6 * 7");
        assert_eq!(p.steps.len(), 2, "{p:?}");
        assert_eq!(p.steps[1].tool, "calculate");
    }

    #[test]
    fn adaptive_reranking_and_stats() {
        let mut r = ToolRouter::new();
        for name in ["tool_a", "tool_b"] {
            r.register(
                ToolSpec::new(name, "do the thing", &["do thing"]).param(ParamSpec::new(
                    "query",
                    ParamKind::Str,
                    false,
                )),
            );
        }
        let before = r.rank("do thing please");
        assert_eq!(before.len(), 2);
        // tool_a fails repeatedly -> tool_b must outrank it.
        for _ in 0..10 {
            r.record("tool_a", false);
        }
        for _ in 0..10 {
            r.record("tool_b", true);
        }
        let after = r.rank("do thing please");
        assert_eq!(after[0].0, "tool_b", "{after:?}");
        assert!(after[0].1 > after[1].1);
        // Stats round-trip.
        let text = r.stats_to_text();
        let mut r2 = ToolRouter::new();
        r2.stats_from_text(&text);
        assert_eq!(r2.stats["tool_a"].failure, 10);
        assert_eq!(r2.stats["tool_b"].success, 10);
    }

    #[test]
    fn retry_fallback_verify() {
        let mut r = ToolRouter::with_builtins();
        // Transient failure then success: retried (idempotent).
        let mut n = 0;
        let plan = r.plan("search for rust");
        let out = r
            .execute_plan(
                &plan,
                &mut |_: &ToolCall| {
                    n += 1;
                    if n == 1 {
                        Err("503 temporary".into())
                    } else {
                        Ok("results here".into())
                    }
                },
                ExecPolicy::default(),
            )
            .unwrap();
        assert_eq!(out.attempts, 2);
        assert_eq!(out.backoff_ms, vec![100]);
        assert!(!out.fell_back && out.verified);
        // Hard failure: falls back web_search -> bm25_search.
        let out = r
            .execute_plan(
                &plan,
                &mut |c: &ToolCall| {
                    if c.tool == "web_search" {
                        Err("connection refused".into())
                    } else {
                        Ok("local results".into())
                    }
                },
                ExecPolicy::default(),
            )
            .unwrap();
        assert!(out.fell_back);
        assert_eq!(out.tool_used, "bm25_search");
        // Non-idempotent tool never retries.
        let mut s = ToolSession::new();
        s.start(&r, "send email to=a@b.com subject=Hi text=Body");
        let plan = Plan {
            steps: vec![ToolCall {
                tool: "send_email".into(),
                args: vec![
                    ("to".into(), "a@b.com".into()),
                    ("subject".into(), "Hi".into()),
                    ("text".into(), "Body".into()),
                ],
                confidence: 1.0,
                reason: String::new(),
            }],
            missing: vec![],
            confidence: 1.0,
            reason: String::new(),
        };
        let mut calls = 0;
        let res = r.execute_plan(
            &plan,
            &mut |_: &ToolCall| {
                calls += 1;
                Err("503 temporary".into())
            },
            ExecPolicy::default(),
        );
        assert!(res.is_err());
        assert_eq!(calls, 1, "non-idempotent must not retry");
        // Verification rejects error-shaped results.
        assert!(!verify_result("calculate", "error: boom").0);
        assert!(!verify_result("calculate", "no digits here").0);
        assert!(verify_result("calculate", "42").0);
        assert!(!verify_result("summarize_results", "uncited claim").0);
        assert!(verify_result("summarize_results", "claim [1]").0);
    }

    #[test]
    fn web_summary_dedupe_citations_contradictions() {
        let results = vec![
            sr(
                "KeimKern seeds",
                "https://example.com/a?utm_source=x",
                "KeimKern seedify reconstructs model weights from seeded \
                 basis tiles on demand. Inactive experts use no resident \
                 memory in the seeded library design.",
            ),
            // Same page, tracking params differ -> duplicate.
            sr(
                "KeimKern seeds",
                "https://www.example.com/a/",
                "KeimKern seedify reconstructs model weights from seeded \
                 basis tiles on demand.",
            ),
            sr(
                "Active cap",
                "https://example.org/b",
                "The active parameter cap keeps one to two billion \
                 parameters active per token during generation. Seeded \
                 experts stream from disk when the router selects them.",
            ),
            sr(
                "Skeptical take",
                "https://example.net/c",
                "Inactive experts use resident memory in the seeded \
                 library design according to critics of the approach.",
            ),
            sr(
                "Numbers",
                "https://example.net/d",
                "The seeded library holds 122 billion total parameters \
                 across all flagship experts combined today.",
            ),
            sr(
                "Other numbers",
                "https://example.net/e",
                "The seeded library holds 13 billion total parameters \
                 across all flagship experts combined today.",
            ),
        ];
        let s = summarize_results("seeded library inactive experts memory", results, 4)
            .expect("summary");
        assert_eq!(s.duplicates_dropped, 1, "{s:?}");
        assert!(s.text.contains("[1]"), "{}", s.text);
        assert!(s.text.contains("Sources:"), "{}", s.text);
        assert!(s.text.contains("example.com/a"), "{}", s.text);
        // Every summary sentence is verbatim from a source.
        assert!(
            s.text.contains("Inactive experts use no resident")
                || s.text.contains("active parameter cap"),
            "{}",
            s.text
        );
        assert!(
            !s.contradictions.is_empty(),
            "negation/numeric conflict must flag: {}",
            s.text
        );
        // Declines on empty input.
        assert!(summarize_results("x", vec![], 3).is_none());
    }

    #[test]
    fn claim_evidence_keeps_quotes_and_distinguishes_support_conflict_and_lineage() {
        let primary = sr("Mission report", "https://science.nasa.gov/atlas",
            "Project Atlas reached an orbital altitude of 540 kilometers during its first mission phase.");
        let support = sr("Telemetry note", "https://research.university.edu/atlas",
            "Project Atlas telemetry confirmed an orbital altitude of 540 kilometers during the initial mission phase.");
        let conflict = sr("Alternate report", "https://telemetry.other.org/atlas",
            "Project Atlas measured an orbital altitude of 620 kilometers during its first mission phase.");
        let result = summarize_with_claim_evidence(
            "Project Atlas orbital altitude kilometers mission phase",
            vec![primary, support, conflict],
            3,
        )
        .unwrap();
        let claim = result
            .claims
            .iter()
            .find(|c| c.provenance.url == "https://science.nasa.gov/atlas")
            .unwrap();
        assert_eq!(
            claim.provenance.quote, claim.claim,
            "provenance must retain the exact extractive sentence"
        );
        assert_eq!(claim.assessment, ClaimAssessment::Contested);
        assert_eq!(
            claim.disposition(),
            ClaimDisposition::Abstain,
            "conflicting evidence must block choosing a side"
        );
        assert_eq!(claim.supporting_sources.len(), 1);
        assert_eq!(claim.conflicting_sources.len(), 1);
        assert_eq!(claim.independent_supporters, 1);
        assert!(claim.conflicting_sources[0]
            .quote
            .contains("620 kilometers"));

        let sibling = sr("Sibling page", "https://docs.example.com/atlas",
            "Project Atlas telemetry confirmed an orbital altitude of 540 kilometers during its first mission phase.");
        let sibling_result = summarize_with_claim_evidence(
            "Project Atlas orbital altitude kilometers mission phase",
            vec![sr("Primary", "https://news.example.com/atlas",
                "Project Atlas reached an orbital altitude of 540 kilometers during its first mission phase."),
                sibling], 2).unwrap();
        let sibling_claim = sibling_result
            .claims
            .iter()
            .find(|c| c.provenance.url == "https://news.example.com/atlas")
            .unwrap();
        assert_eq!(sibling_claim.supporting_sources.len(), 1);
        assert_eq!(
            sibling_claim.independent_supporters, 0,
            "sibling subdomains should not count as independent corroboration"
        );
        assert_eq!(sibling_claim.assessment, ClaimAssessment::SingleSource);
        assert_eq!(
            sibling_claim.disposition(),
            ClaimDisposition::Qualify,
            "same-publisher support is not independent corroboration"
        );
    }

    #[test]
    fn claim_disposition_uses_only_bounded_evidence_states() {
        let provenance = ClaimSourceEvidence {
            title: "Primary".into(),
            url: "https://primary.example/fact".into(),
            publisher_key: Some("primary.example".into()),
            quote: "The source's exact claim quote.".into(),
        };
        let independent = ClaimSourceEvidence {
            title: "Independent".into(),
            url: "https://other.example/fact".into(),
            publisher_key: Some("other.example".into()),
            quote: "A supporting quote.".into(),
        };
        let supported = ClaimEvidence {
            claim: "The claim".into(),
            provenance: provenance.clone(),
            supporting_sources: vec![independent],
            conflicting_sources: vec![],
            independent_supporters: 1,
            assessment: ClaimAssessment::Corroborated,
        };
        assert_eq!(supported.disposition(), ClaimDisposition::Answer);
        assert_eq!(supported.disposition().as_str(), "answer");

        let limited = ClaimEvidence {
            claim: "The claim".into(),
            provenance: provenance.clone(),
            supporting_sources: vec![],
            conflicting_sources: vec![],
            independent_supporters: 0,
            assessment: ClaimAssessment::SingleSource,
        };
        assert_eq!(limited.disposition(), ClaimDisposition::Qualify);

        let untraceable = ClaimEvidence {
            claim: "The claim".into(),
            provenance: ClaimSourceEvidence {
                url: "not-a-url".into(),
                quote: String::new(),
                ..provenance
            },
            supporting_sources: vec![ClaimSourceEvidence {
                title: "Independent".into(),
                url: "https://other.example/fact".into(),
                publisher_key: Some("other.example".into()),
                quote: "A supporting quote.".into(),
            }],
            conflicting_sources: vec![],
            independent_supporters: 1,
            assessment: ClaimAssessment::Corroborated,
        };
        assert_eq!(
            untraceable.disposition(),
            ClaimDisposition::Abstain,
            "corroboration cannot rescue missing primary provenance"
        );
    }

    #[test]
    fn fetch_and_html() {
        let html = "<html><head><style>.x{}</style><script>evil()</script>\
            </head><body><h1>Title &amp; More</h1><p>Seeded weights are \
            generated on demand and discarded after use.</p></body></html>";
        let text = html_to_text(html);
        assert!(text.contains("Title & More"), "{text}");
        assert!(!text.contains("evil"), "{text}");
        assert!(!text.contains("<p>"), "{text}");
        let results = vec![sr("Page", "https://example.com/p", "short")];
        let (summary, ok, failed) = fetch_and_summarize(
            "seeded weights generated demand",
            results,
            &mut |_: &str| Ok(html.to_string()),
            2,
        );
        assert_eq!((ok, failed), (1, 0));
        assert!(summary.unwrap().text.contains("generated on demand"));
        // Fetch failure keeps snippet path alive.
        let results = vec![sr(
            "Page",
            "https://example.com/p",
            "Seeded weights are generated on demand and discarded \
             after every single use in this design.",
        )];
        let (summary, ok, failed) = fetch_and_summarize(
            "seeded weights",
            results,
            &mut |_: &str| Err("timeout".into()),
            2,
        );
        assert_eq!((ok, failed), (0, 1));
        assert!(summary.is_some());
    }

    #[test]
    fn api_seam() {
        let r = ToolRouter::with_builtins();
        let (json, tier, mech) = api_plan_tool(&r, "search for rust");
        assert_eq!(tier, "pseudo-ai");
        assert_eq!(mech, "tool-planner");
        assert!(json.contains("web_search"), "{json}");
        let (json, _, _) = api_plan_tool(&r, "write a poem about the moon");
        assert!(json.contains("declined"), "{json}");
        assert!(api_tool_definitions_json().contains("plan_tool"));
        assert!(api_tool_definitions_json().contains("abstain"));
        let (json, _, mech) = api_summarize_web(
            "seeded weights",
            vec![(
                "T".into(),
                "https://example.com".into(),
                "Seeded weights are generated on demand and discarded \
                 after use in the library."
                    .into(),
                String::new(),
            )],
            2,
        );
        assert_eq!(mech, "web-summary");
        assert!(json.contains("[1]"), "{json}");
        assert!(json.contains("\"claim_evidence\":["), "{json}");
        assert!(json.contains("\"assessment\":\"single_source\""), "{json}");
        assert!(json.contains("\"decision\":\"qualify\""), "{json}");
        assert!(
            parse_json(&json).is_ok(),
            "invalid evidence response JSON: {json}"
        );
    }
}

// ---------- MCP discovery, schema adaptation, verified chaining ----------
//
// Stanley (2026-12-12 21:17 PST): tool-calling, web-searching and MCP
// usage via tool calls is where much of the pseudo-AI's intelligence
// comes from. This layer makes discovered MCP tools first-class
// citizens of the adaptive router: tools/list JSON -> ToolSpec
// (schema adaptation), namespaced per server, planned/chained/
// verified exactly like builtins, executed only through the
// sandbox/MCP transport seam (this module never runs anything).

/// Minimal JSON value + parser (no serde dep, standalone module).
#[derive(Clone, Debug, PartialEq)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}
impl JVal {
    pub fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JVal::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JVal]> {
        match self {
            JVal::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    /// Render back to JSON text (for tools/call arguments).
    pub fn to_json(&self) -> String {
        match self {
            JVal::Null => "null".into(),
            JVal::Bool(b) => b.to_string(),
            JVal::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            JVal::Str(s) => format!("\"{}\"", json_escape(s)),
            JVal::Arr(a) => format!(
                "[{}]",
                a.iter().map(|v| v.to_json()).collect::<Vec<_>>().join(",")
            ),
            JVal::Obj(p) => format!(
                "{{{}}}",
                p.iter()
                    .map(|(k, v)| format!("\"{}\":{}", json_escape(k), v.to_json()))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }
}

pub fn parse_json(text: &str) -> Result<JVal, String> {
    let b: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    fn ws(b: &[char], i: &mut usize) {
        while *i < b.len() && b[*i].is_whitespace() {
            *i += 1;
        }
    }
    fn value(b: &[char], i: &mut usize) -> Result<JVal, String> {
        ws(b, i);
        match b.get(*i) {
            None => Err("unexpected end of JSON".into()),
            Some('{') => {
                *i += 1;
                let mut pairs = vec![];
                ws(b, i);
                if b.get(*i) == Some(&'}') {
                    *i += 1;
                    return Ok(JVal::Obj(pairs));
                }
                loop {
                    let k = match value(b, i)? {
                        JVal::Str(s) => s,
                        _ => return Err("object key must be string".into()),
                    };
                    ws(b, i);
                    if b.get(*i) != Some(&':') {
                        return Err("expected ':' in object".into());
                    }
                    *i += 1;
                    let v = value(b, i)?;
                    pairs.push((k, v));
                    ws(b, i);
                    match b.get(*i) {
                        Some(',') => {
                            *i += 1;
                        }
                        Some('}') => {
                            *i += 1;
                            break;
                        }
                        _ => return Err("expected ',' or '}'".into()),
                    }
                }
                Ok(JVal::Obj(pairs))
            }
            Some('[') => {
                *i += 1;
                let mut items = vec![];
                ws(b, i);
                if b.get(*i) == Some(&']') {
                    *i += 1;
                    return Ok(JVal::Arr(items));
                }
                loop {
                    items.push(value(b, i)?);
                    ws(b, i);
                    match b.get(*i) {
                        Some(',') => {
                            *i += 1;
                        }
                        Some(']') => {
                            *i += 1;
                            break;
                        }
                        _ => return Err("expected ',' or ']'".into()),
                    }
                }
                Ok(JVal::Arr(items))
            }
            Some('"') => {
                *i += 1;
                let mut s = String::new();
                loop {
                    match b.get(*i) {
                        None => return Err("unterminated string".into()),
                        Some('"') => {
                            *i += 1;
                            break;
                        }
                        Some('\\') => {
                            *i += 1;
                            match b.get(*i) {
                                Some('n') => s.push('\n'),
                                Some('t') => s.push('\t'),
                                Some('r') => s.push('\r'),
                                Some('b') => s.push('\u{8}'),
                                Some('f') => s.push('\u{c}'),
                                Some('u') => {
                                    let hex: String = b.iter().skip(*i + 1).take(4).collect();
                                    let cp = u32::from_str_radix(&hex, 16)
                                        .map_err(|_| "bad \\u escape")?;
                                    *i += 4;
                                    s.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                                }
                                Some(c) => s.push(*c),
                                None => return Err("bad escape".into()),
                            }
                            *i += 1;
                        }
                        Some(c) => {
                            s.push(*c);
                            *i += 1;
                        }
                    }
                }
                Ok(JVal::Str(s))
            }
            Some(c) if c.is_ascii_digit() || *c == '-' => {
                let start = *i;
                while *i < b.len()
                    && (b[*i].is_ascii_digit() || matches!(b[*i], '.' | 'e' | 'E' | '+' | '-'))
                {
                    *i += 1;
                }
                let s: String = b[start..*i].iter().collect();
                s.parse::<f64>()
                    .map(JVal::Num)
                    .map_err(|_| format!("bad number {s}"))
            }
            Some(_) => {
                let rest: String = b[*i..].iter().take(5).collect();
                if rest.starts_with("true") {
                    *i += 4;
                    Ok(JVal::Bool(true))
                } else if rest.starts_with("false") {
                    *i += 5;
                    Ok(JVal::Bool(false))
                } else if rest.starts_with("null") {
                    *i += 4;
                    Ok(JVal::Null)
                } else {
                    Err(format!("unexpected JSON at {}", *i))
                }
            }
        }
    }
    let v = value(&b, &mut i)?;
    ws(&b, &mut i);
    if i != b.len() {
        return Err("trailing data after JSON".into());
    }
    Ok(v)
}

/// Map a JSON-Schema property to a ParamSpec (schema adaptation):
/// type/format/enum/description -> kind/choices/prompt.
fn param_from_schema(name: &str, schema: &JVal, required: bool) -> ParamSpec {
    let choices: Vec<String> = schema
        .get("enum")
        .and_then(|e| e.as_arr())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let format = schema.get("format").and_then(|f| f.as_str()).unwrap_or("");
    let kind = if !choices.is_empty() {
        ParamKind::Enum
    } else {
        match schema.get("type").and_then(|t| t.as_str()) {
            Some("integer") => ParamKind::Int,
            Some("number") => ParamKind::Float,
            Some("boolean") => ParamKind::Bool,
            _ => match format {
                "date" | "date-time" => ParamKind::Date,
                "email" => ParamKind::Email,
                "uri" | "url" => ParamKind::Url,
                _ if name.contains("path") || name.contains("file") || name.contains("dir") => {
                    ParamKind::Path
                }
                _ => ParamKind::Str,
            },
        }
    };
    let mut p = ParamSpec::new(name, kind, required);
    p.choices = choices;
    if let Some(d) = schema.get("description").and_then(|d| d.as_str()) {
        if !d.is_empty() {
            p.prompt = format!("{d} ({name})?");
        }
    }
    p
}

/// Discover tools from an MCP tools/list response (accepts the full
/// JSON-RPC envelope, the result object, or a bare tools array).
/// Tools are namespaced `server__tool` so two servers can expose the
/// same tool name; intents derive from the tool name words.
/// Safety: a tool is idempotent only if annotations say readOnly;
/// destructive or unannotated tools are never auto-retried.
pub fn mcp_discover(server: &str, tools_list_json: &str) -> Result<Vec<ToolSpec>, String> {
    let root = parse_json(tools_list_json)?;
    let tools = root
        .get("result")
        .and_then(|r| r.get("tools"))
        .or_else(|| root.get("tools"))
        .or_else(|| {
            if root.as_arr().is_some() {
                Some(&root)
            } else {
                None
            }
        })
        .and_then(|t| t.as_arr())
        .ok_or("tools/list: no tools array")?;
    let mut specs = vec![];
    for t in tools {
        let Some(name) = t.get("name").and_then(|n| n.as_str()) else {
            continue;
        };
        let desc = t.get("description").and_then(|d| d.as_str()).unwrap_or("");
        let schema = t.get("inputSchema").cloned().unwrap_or(JVal::Obj(vec![]));
        let required: HashSet<String> = schema
            .get("required")
            .and_then(|r| r.as_arr())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let mut spec = ToolSpec::new(&format!("{server}__{name}"), desc, &[]);
        // Intents: name words (get_weather -> get, weather) + the
        // spaced full name as a phrase.
        let spaced = name.replace(['_', '-'], " ");
        spec.intents.push(spaced.clone());
        for w in spaced.split_whitespace() {
            if w.len() > 2 && !["get", "list", "the", "for"].contains(&w) {
                spec.intents.push(w.to_string());
            }
        }
        if let Some(props) = schema.get("properties") {
            if let JVal::Obj(pairs) = props {
                for (pname, pschema) in pairs {
                    spec.params
                        .push(param_from_schema(pname, pschema, required.contains(pname)));
                }
            }
        }
        let ann = t.get("annotations");
        let read_only = ann
            .and_then(|a| a.get("readOnlyHint"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let destructive = ann
            .and_then(|a| a.get("destructiveHint"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        spec.idempotent = read_only && !destructive;
        specs.push(spec);
    }
    if specs.is_empty() {
        return Err("tools/list: zero usable tools".into());
    }
    Ok(specs)
}

/// A catalog of MCP servers feeding one adaptive router. Planning,
/// slot filling, chaining and stats are shared with builtins; only
/// transport differs (sandbox/MCP client executes the JSON-RPC).
#[derive(Clone, Debug, Default)]
pub struct McpCatalog {
    pub router: ToolRouter,
    pub servers: Vec<String>,
    next_id: u64,
}
impl McpCatalog {
    pub fn new(with_builtins: bool) -> Self {
        McpCatalog {
            router: if with_builtins {
                ToolRouter::with_builtins()
            } else {
                ToolRouter::new()
            },
            servers: vec![],
            next_id: 1,
        }
    }
    /// Register a server's discovered tools. Returns tool count.
    pub fn register_server(
        &mut self,
        server: &str,
        tools_list_json: &str,
    ) -> Result<usize, String> {
        let specs = mcp_discover(server, tools_list_json)?;
        let n = specs.len();
        for s in specs {
            self.router.register(s);
        }
        if !self.servers.iter().any(|s| s == server) {
            self.servers.push(server.to_string());
        }
        Ok(n)
    }
    pub fn plan(&self, query: &str) -> Plan {
        self.router.plan(query)
    }
    pub fn resident_bytes(&self) -> usize {
        self.router.resident_bytes() + self.servers.iter().map(|s| s.len() + 24).sum::<usize>()
    }

    /// Build the JSON-RPC tools/call request for a planned call:
    /// namespace stripped, arguments typed per schema (int/float/
    /// bool unquoted, everything else string).
    pub fn build_call(&mut self, call: &ToolCall) -> String {
        let (server, tool) = match call.tool.split_once("__") {
            Some((s, t)) => (s.to_string(), t.to_string()),
            None => (String::new(), call.tool.clone()),
        };
        let spec = self.router.spec(&call.tool).cloned();
        let args: Vec<(String, JVal)> = call
            .args
            .iter()
            .map(|(k, v)| {
                let kind = spec.as_ref().and_then(|s| s.param_spec(k)).map(|p| p.kind);
                let val = match kind {
                    Some(ParamKind::Int) => v
                        .parse::<f64>()
                        .map(JVal::Num)
                        .unwrap_or(JVal::Str(v.clone())),
                    Some(ParamKind::Float) => v
                        .parse::<f64>()
                        .map(JVal::Num)
                        .unwrap_or(JVal::Str(v.clone())),
                    Some(ParamKind::Bool) => {
                        JVal::Bool(matches!(v.to_lowercase().as_str(), "true" | "yes" | "1"))
                    }
                    _ => JVal::Str(v.clone()),
                };
                (k.clone(), val)
            })
            .collect();
        let id = self.next_id;
        self.next_id += 1;
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"tools/call\",\
            \"params\":{{\"name\":\"{}\",\"arguments\":{},\
            \"_server\":\"{}\"}}}}",
            json_escape(&tool),
            JVal::Obj(args).to_json(),
            json_escape(&server)
        )
    }

    /// Parse a tools/call response: join text content blocks, honor
    /// isError, surface JSON-RPC errors. Returns (text, verified).
    pub fn parse_call_result(
        &self,
        tool: &str,
        response_json: &str,
    ) -> Result<(String, bool), String> {
        let root = parse_json(response_json)?;
        if let Some(err) = root.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("unknown MCP error");
            return Err(format!("MCP error: {msg}"));
        }
        let result = root.get("result").unwrap_or(&root);
        if result
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            let text = mcp_content_text(result);
            return Err(format!("tool error: {text}"));
        }
        let text = mcp_content_text(result);
        let (ok, _) = verify_result(tool, &text);
        Ok((text, ok))
    }

    /// Execute a plan through a transport seam (sandbox/MCP client):
    /// each step built, sent, parsed, verified before the next;
    /// $prev substituted; stats recorded (adaptation loop). A failed
    /// or unverified step stops the chain — never feeds garbage on.
    pub fn execute_plan<T: FnMut(&str) -> Result<String, String>>(
        &mut self,
        plan: &Plan,
        transport: &mut T,
    ) -> Result<Vec<String>, String> {
        if plan.steps.is_empty() {
            return Err("empty plan".into());
        }
        if !plan.missing.is_empty() {
            return Err(format!("missing slots: {}", plan.missing.join(", ")));
        }
        let mut prev = String::new();
        let mut outputs = vec![];
        for step in &plan.steps {
            let mut call = step.clone();
            for (_, v) in call.args.iter_mut() {
                if v == "$prev" {
                    *v = prev.clone();
                }
            }
            if let Some(spec) = self.router.spec(&call.tool).cloned() {
                let errs: Vec<String> = validate(&spec, &call)
                    .into_iter()
                    .filter(|e| !e.contains("unknown argument"))
                    .collect();
                if !errs.is_empty() {
                    return Err(format!("validation: {}", errs.join("; ")));
                }
            }
            let request = self.build_call(&call);
            let response = transport(&request).map_err(|e| {
                self.router.record(&call.tool, false);
                e
            })?;
            match self.parse_call_result(&call.tool, &response) {
                Ok((text, true)) => {
                    self.router.record(&call.tool, true);
                    prev = text.clone();
                    outputs.push(text);
                }
                Ok((text, false)) => {
                    self.router.record(&call.tool, false);
                    return Err(format!(
                        "{} result failed verification: {}",
                        call.tool,
                        text.chars().take(120).collect::<String>()
                    ));
                }
                Err(e) => {
                    self.router.record(&call.tool, false);
                    return Err(e);
                }
            }
        }
        Ok(outputs)
    }
}

fn mcp_content_text(result: &JVal) -> String {
    if let Some(content) = result.get("content").and_then(|c| c.as_arr()) {
        let parts: Vec<String> = content
            .iter()
            .filter_map(|block| match block.get("type").and_then(|t| t.as_str()) {
                Some("text") | None => block
                    .get("text")
                    .and_then(|t| t.as_str())
                    .map(|s| s.to_string()),
                Some(other) => Some(format!("[{other} content]")),
            })
            .collect();
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    if let Some(s) = result.get("structuredContent") {
        return s.to_json();
    }
    if let Some(s) = result.as_str() {
        return s.to_string();
    }
    result.to_json()
}

/// Context-aware reranking: recent successful tools in the same
/// domain get a boost, a just-failed tool is penalized, explicit
/// server mention ("via github") restricts to that server.
pub fn rank_with_context(
    router: &ToolRouter,
    query: &str,
    recent: &[(String, bool)],
    server_hint: Option<&str>,
) -> Vec<(String, f32)> {
    let lower = query.to_lowercase();
    let hint = server_hint.map(|s| s.to_lowercase()).or_else(|| {
        ["via ", "using ", "through "].iter().find_map(|p| {
            lower
                .split(p)
                .nth(1)
                .and_then(|r| r.split_whitespace().next())
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        })
    });
    let mut v: Vec<(String, f32)> = router
        .rank(query)
        .into_iter()
        .filter(|(name, _)| match &hint {
            Some(h) if !h.is_empty() => name.starts_with(&format!("{h}__")) || !name.contains("__"),
            _ => true,
        })
        .map(|(name, mut score)| {
            for (tool, ok) in recent.iter().rev().take(5) {
                if tool == &name {
                    score *= if *ok { 1.15 } else { 0.6 };
                    break;
                }
                // Same-server success: mild domain affinity.
                if *ok {
                    if let (Some((s1, _)), Some((s2, _))) =
                        (tool.split_once("__"), name.split_once("__"))
                    {
                        if s1 == s2 {
                            score *= 1.05;
                        }
                    }
                }
            }
            (name, score)
        })
        .collect();
    v.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    v
}

// ---------- web query planning / refinement / credibility ----------

#[derive(Clone, Debug, PartialEq)]
pub struct QueryVariant {
    pub query: String,
    pub purpose: &'static str, // exact|broad|fresh|official|filetype|synonym
}

const SYNONYMS: &[(&str, &str)] = &[
    ("price", "cost"),
    ("cost", "price"),
    ("buy", "purchase"),
    ("fix", "repair"),
    ("error", "bug"),
    ("fast", "performance"),
    ("cheap", "budget"),
    ("best", "top rated"),
    ("how to", "tutorial"),
    ("release date", "launch date"),
    ("specs", "specifications"),
];

/// Plan search queries from a natural question: strip question
/// scaffolding, preserve quoted phrases, add exact/official/fresh/
/// filetype/synonym variants only when the question signals them.
/// Deterministic; the search tool executes, pseudo-AI plans.
pub fn plan_queries(question: &str, year: Option<u32>) -> Vec<QueryVariant> {
    let lower = question.to_lowercase();
    let quoted: Vec<String> = question
        .split('"')
        .skip(1)
        .step_by(2)
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let mut core = lower.clone();
    for p in [
        "what is the",
        "what is",
        "what are",
        "how do i",
        "how to",
        "how does",
        "why does",
        "why is",
        "when does",
        "when is",
        "where is",
        "who is",
        "search for",
        "look up",
        "find me",
        "tell me about",
        "please",
        "?",
    ] {
        core = core.replace(p, " ");
    }
    let core = core.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: Vec<QueryVariant> = vec![];
    let push = |q: String, purpose: &'static str, out: &mut Vec<QueryVariant>| {
        let q = q.split_whitespace().collect::<Vec<_>>().join(" ");
        if !q.is_empty() && !out.iter().any(|v| v.query == q) {
            out.push(QueryVariant { query: q, purpose });
        }
    };
    if !quoted.is_empty() {
        push(
            format!("\"{}\" {}", quoted.join("\" \""), core),
            "exact",
            &mut out,
        );
    }
    push(core.clone(), "broad", &mut out);
    if ["latest", "newest", "recent", "current", "today", "news"]
        .iter()
        .any(|w| lower.contains(w))
    {
        let y = year.map(|y| y.to_string()).unwrap_or_default();
        push(format!("{core} {y}"), "fresh", &mut out);
    }
    if ["official", "documentation", "docs", "manual", "spec"]
        .iter()
        .any(|w| lower.contains(w))
    {
        push(
            format!("{core} official documentation"),
            "official",
            &mut out,
        );
    }
    if lower.contains("pdf") || lower.contains("paper") || lower.contains("whitepaper") {
        push(format!("{core} filetype:pdf"), "filetype", &mut out);
    }
    for (a, b) in SYNONYMS {
        if core.contains(a) {
            push(core.replace(a, b), "synonym", &mut out);
            break;
        }
    }
    // Negation: "X not Y" / "X without Y" -> -Y exclusion.
    for marker in [" not ", " without ", " excluding "] {
        if let Some((before, after)) = core.split_once(marker) {
            if let Some(term) = after.split_whitespace().next() {
                push(format!("{before} -{term}"), "broad", &mut out);
            }
            break;
        }
    }
    out.truncate(5);
    out
}

/// Refine after seeing results: too few -> broaden (drop longest
/// rare term); duplicate-heavy -> add distinguishing/official term;
/// contradictions -> official-source variant. Empty = good enough.
pub fn refine_queries(question: &str, results: &[SearchResult]) -> Vec<QueryVariant> {
    let base = plan_queries(question, None);
    let core = base
        .first()
        .map(|v| v.query.clone())
        .unwrap_or_else(|| question.to_string());
    let mut out = vec![];
    if results.len() < 3 {
        let mut terms: Vec<&str> = core.split_whitespace().collect();
        if terms.len() > 2 {
            // Drop the longest term (usually the over-specific one).
            let longest = terms
                .iter()
                .enumerate()
                .max_by_key(|(_, t)| t.len())
                .map(|(i, _)| i)
                .unwrap();
            terms.remove(longest);
            out.push(QueryVariant {
                query: terms.join(" "),
                purpose: "broad",
            });
        }
        out.push(QueryVariant {
            query: format!("{core} overview"),
            purpose: "broad",
        });
        return out;
    }
    let (kept, dropped) = dedupe_results(results.to_vec());
    if dropped * 2 >= results.len() {
        out.push(QueryVariant {
            query: format!("{core} official site"),
            purpose: "official",
        });
    }
    let sents: Vec<(String, usize)> = kept
        .iter()
        .enumerate()
        .flat_map(|(i, r)| split_sentences(&r.snippet).into_iter().map(move |s| (s, i)))
        .collect();
    if !find_contradictions(&sents).is_empty() {
        out.push(QueryVariant {
            query: format!("{core} site:.gov OR site:.edu"),
            purpose: "official",
        });
    }
    out
}

/// Source credibility 0..1 with reasons: domain tier, https,
/// clickbait markers, date/author signals. Heuristic triage, not
/// truth — low sources are deprioritized, never silently hidden
/// (scores travel with the summary).
pub fn score_source(result: &SearchResult) -> (f32, Vec<String>) {
    let url = result.url.to_lowercase();
    let host = url
        .split("://")
        .nth(1)
        .unwrap_or(&url)
        .split('/')
        .next()
        .unwrap_or("")
        .trim_start_matches("www.");
    let mut score = 0.45f32;
    let mut reasons = vec![];
    let tier = |score: &mut f32, reasons: &mut Vec<String>, delta: f32, why: &str| {
        *score += delta;
        reasons.push(format!("{why} {delta:+.2}"));
    };
    if host.ends_with(".gov") || host.ends_with(".mil") {
        tier(&mut score, &mut reasons, 0.30, "government domain");
    } else if host.ends_with(".edu") || host.ends_with(".ac.uk") {
        tier(&mut score, &mut reasons, 0.28, "academic domain");
    } else if host.ends_with(".org") {
        tier(&mut score, &mut reasons, 0.10, "nonprofit domain");
    }
    for (domain, delta, why) in [
        ("wikipedia.org", 0.18, "encyclopedia"),
        ("docs.rs", 0.20, "official docs"),
        ("developer.mozilla.org", 0.20, "official docs"),
        ("arxiv.org", 0.22, "preprint server"),
        ("github.com", 0.08, "code host"),
        ("reuters.com", 0.20, "wire service"),
        ("apnews.com", 0.20, "wire service"),
        ("bbc.com", 0.16, "public broadcaster"),
        ("medium.com", -0.05, "open publishing platform"),
        ("reddit.com", -0.08, "forum"),
        ("quora.com", -0.10, "Q&A forum"),
    ] {
        if host == domain || host.ends_with(&format!(".{domain}")) {
            tier(&mut score, &mut reasons, delta, why);
            break;
        }
    }
    if url.starts_with("https://") {
        tier(&mut score, &mut reasons, 0.03, "https");
    }
    let text = format!("{} {}", result.title, result.snippet).to_lowercase();
    for marker in [
        "you won't believe",
        "shocking",
        "miracle",
        "one weird trick",
        "click here",
        "!!!",
        "free money",
    ] {
        if text.contains(marker) {
            tier(&mut score, &mut reasons, -0.20, "clickbait marker");
            break;
        }
    }
    if text.contains("according to") || text.contains("study") || text.contains("researchers") {
        tier(&mut score, &mut reasons, 0.05, "attributed claims");
    }
    (score.clamp(0.0, 1.0), reasons)
}

/// Approximate a publisher's registrable domain for corroboration.
/// This small built-in suffix set groups common multi-label public
/// suffixes; it is a heuristic, not a full public-suffix database or
/// proof that two domains share ownership.
fn publisher_key(url: &str) -> Option<String> {
    let authority = url
        .trim()
        .split_once("://")?
        .1
        .split(|c: char| matches!(c, '/' | '?' | '#'))
        .next()?;
    let host_port = authority.rsplit('@').next()?;
    let host = if host_port.starts_with('[') {
        let end = host_port.find(']')?;
        &host_port[..=end]
    } else {
        host_port.split(':').next()?
    };
    let host = host
        .trim_end_matches('.')
        .trim_start_matches("www.")
        .to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    if host
        .trim_matches(['[', ']'])
        .parse::<std::net::IpAddr>()
        .is_ok()
    {
        return Some(host);
    }
    let labels: Vec<&str> = host.split('.').filter(|s| !s.is_empty()).collect();
    if labels.len() < 2 {
        return Some(host);
    }
    const MULTI_LABEL_SUFFIXES: &[&str] = &[
        "ac.uk",
        "co.uk",
        "gov.uk",
        "ltd.uk",
        "me.uk",
        "net.uk",
        "org.uk",
        "plc.uk",
        "sch.uk",
        "com.au",
        "net.au",
        "org.au",
        "edu.au",
        "gov.au",
        "asn.au",
        "id.au",
        "ac.nz",
        "co.nz",
        "govt.nz",
        "net.nz",
        "org.nz",
        "school.nz",
        "ac.jp",
        "co.jp",
        "ed.jp",
        "go.jp",
        "gr.jp",
        "ne.jp",
        "or.jp",
        "ac.kr",
        "co.kr",
        "go.kr",
        "ne.kr",
        "or.kr",
        "re.kr",
        "com.br",
        "edu.br",
        "gov.br",
        "net.br",
        "org.br",
        "com.cn",
        "edu.cn",
        "gov.cn",
        "net.cn",
        "org.cn",
        "com.sg",
        "edu.sg",
        "gov.sg",
        "net.sg",
        "org.sg",
        "com.mx",
        "edu.mx",
        "gob.mx",
        "org.mx",
        "com.tr",
        "edu.tr",
        "gov.tr",
        "net.tr",
        "org.tr",
        "co.in",
        "firm.in",
        "gen.in",
        "ind.in",
        "net.in",
        "org.in",
        "com.tw",
        "edu.tw",
        "gov.tw",
        "net.tw",
        "org.tw",
    ];
    let suffix = format!("{}.{}", labels[labels.len() - 2], labels[labels.len() - 1]);
    let keep = if MULTI_LABEL_SUFFIXES.contains(&suffix.as_str()) {
        3
    } else {
        2
    };
    Some(labels[labels.len().saturating_sub(keep)..].join("."))
}

/// Rank results by credibility (stable for equal scores).
pub fn rank_by_credibility(results: Vec<SearchResult>) -> Vec<(SearchResult, f32, Vec<String>)> {
    let mut scored: Vec<(usize, SearchResult, f32, Vec<String>)> = results
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let (s, why) = score_source(&r);
            (i, r, s, why)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    scored
        .into_iter()
        .map(|(_, r, s, why)| (r, s, why))
        .collect()
}

/// Credibility-aware synthesis: drop sources below the floor (unless
/// that empties the set), extractive summary, plus consensus signal
/// — how many distinct registrable-domain buckets support the top
/// numeric claim. The domain grouping is approximate, not ownership proof.
#[derive(Clone, Debug)]
pub struct WebSynthesis {
    pub summary: WebSummary,
    pub credibility: Vec<(String, f32, Vec<String>)>, // url, score, why
    pub dropped_low_credibility: usize,
    pub consensus_domains: usize,
    pub confidence: f32,
}
pub fn synthesize_answer(
    query: &str,
    results: Vec<SearchResult>,
    max_sentences: usize,
    credibility_floor: f32,
) -> Option<WebSynthesis> {
    let ranked = rank_by_credibility(results);
    let credibility: Vec<(String, f32, Vec<String>)> = ranked
        .iter()
        .map(|(r, s, why)| (r.url.clone(), *s, why.clone()))
        .collect();
    let total = ranked.len();
    let mut kept_scored: Vec<(SearchResult, f32)> = ranked
        .iter()
        .filter(|(_, s, _)| *s >= credibility_floor)
        .map(|(r, s, _)| (r.clone(), *s))
        .collect();
    let dropped = total - kept_scored.len();
    if kept_scored.is_empty() {
        kept_scored = ranked
            .iter()
            .take(3)
            .map(|(r, s, _)| (r.clone(), *s))
            .collect();
    }
    let kept: Vec<SearchResult> = kept_scored.iter().map(|(r, _)| r.clone()).collect();
    // Consensus: distinct publisher-domain buckets whose snippet shares
    // a number with the top retained source. Sibling subdomains do not
    // count as separate corroborators.
    let top_numbers = kept_scored
        .first()
        .map(|(r, _)| numbers_in(&r.snippet))
        .unwrap_or_default();
    let mut domains: HashSet<String> = HashSet::new();
    for (r, _) in &kept_scored {
        if !top_numbers.is_empty()
            && numbers_in(&r.snippet)
                .iter()
                .any(|n| top_numbers.iter().any(|t| (n - t).abs() < 0.001))
        {
            if let Some(publisher) = publisher_key(&r.url) {
                domains.insert(publisher);
            }
        }
    }
    let consensus = domains.len();
    let summary = summarize_results(query, kept, max_sentences)?;
    // Confidence reflects evidence that survived the credibility floor,
    // not low-rated results retained only in the diagnostic score list.
    // Count each approximate publisher bucket once so sibling hosts do
    // not inflate this component either.
    let mut publisher_credibility = HashMap::<String, f32>::new();
    for (r, score) in &kept_scored {
        if let Some(publisher) = publisher_key(&r.url) {
            publisher_credibility
                .entry(publisher)
                .and_modify(|best| *best = best.max(*score))
                .or_insert(*score);
        }
    }
    let avg_cred = if publisher_credibility.is_empty() {
        0.0
    } else {
        publisher_credibility.values().sum::<f32>() / publisher_credibility.len() as f32
    };
    let contradiction_penalty = (summary.contradictions.len() as f32 * 0.1).min(0.3);
    let confidence = (avg_cred * 0.6 + (consensus.min(4) as f32 / 4.0) * 0.4
        - contradiction_penalty)
        .clamp(0.0, 1.0);
    Some(WebSynthesis {
        summary,
        credibility,
        dropped_low_credibility: dropped,
        consensus_domains: consensus,
        confidence,
    })
}

/// API seam: mcp_discover + plan in api.rs (json, tier, mechanism)
/// shape. Registration is two match arms; transport stays sandbox.
pub fn api_mcp_plan(catalog: &McpCatalog, query: &str) -> (String, &'static str, String) {
    api_plan_tool(&catalog.router, query)
}

#[cfg(test)]
mod mcp_web_tests {
    use super::*;

    const GITHUB_TOOLS: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"tools":[
        {"name":"list_issues","description":"List issues in a repository",
         "inputSchema":{"type":"object","properties":{
           "owner":{"type":"string","description":"Repository owner"},
           "repo":{"type":"string"},"state":{"type":"string",
             "enum":["open","closed","all"]},
           "limit":{"type":"integer"}},
          "required":["owner","repo"]},
         "annotations":{"readOnlyHint":true}},
        {"name":"create_issue","description":"Create a new issue",
         "inputSchema":{"type":"object","properties":{
           "owner":{"type":"string"},"repo":{"type":"string"},
           "title":{"type":"string"},"body":{"type":"string"}},
          "required":["owner","repo","title"]},
         "annotations":{"destructiveHint":false}}]}}"#;
    const FS_TOOLS: &str = r#"{"tools":[
        {"name":"read_file","description":"Read a file from disk",
         "inputSchema":{"type":"object","properties":{
           "path":{"type":"string"}},"required":["path"]},
         "annotations":{"readOnlyHint":true}},
        {"name":"write_file","description":"Write contents to a file",
         "inputSchema":{"type":"object","properties":{
           "path":{"type":"string"},"contents":{"type":"string"}},
          "required":["path","contents"]},
         "annotations":{"destructiveHint":true}}]}"#;

    fn sr(title: &str, url: &str, snippet: &str) -> SearchResult {
        SearchResult {
            title: title.into(),
            url: url.into(),
            snippet: snippet.into(),
            body: String::new(),
        }
    }

    #[test]
    fn json_parser_roundtrip() {
        let v = parse_json(r#"{"a":[1,2.5,true,null,"x\ny"],"b":{"c":"é"}}"#).unwrap();
        assert_eq!(v.get("a").unwrap().as_arr().unwrap().len(), 5);
        assert_eq!(parse_json(&v.to_json()).unwrap(), v);
        assert!(parse_json("{bad").is_err());
        assert!(parse_json("{} extra").is_err());
    }

    #[test]
    fn mcp_discovery_schema_adaptation() {
        let specs = mcp_discover("github", GITHUB_TOOLS).unwrap();
        assert_eq!(specs.len(), 2);
        let list = &specs[0];
        assert_eq!(list.name, "github__list_issues");
        assert!(list.idempotent, "readOnly -> idempotent");
        assert!(!specs[1].idempotent, "unannotated write -> no retry");
        let state = list.param_spec("state").unwrap();
        assert_eq!(state.kind, ParamKind::Enum);
        assert_eq!(state.choices, vec!["open", "closed", "all"]);
        assert_eq!(list.param_spec("limit").unwrap().kind, ParamKind::Int);
        assert!(list.param_spec("owner").unwrap().required);
        assert!(!list.param_spec("limit").unwrap().required);
        let fs = mcp_discover("fs", FS_TOOLS).unwrap();
        assert_eq!(fs[0].param_spec("path").unwrap().kind, ParamKind::Path);
        assert!(!fs[1].idempotent, "destructive -> no retry");
        assert!(mcp_discover("x", "{}").is_err());
    }

    #[test]
    fn mcp_catalog_plan_build_parse_execute() {
        let mut cat = McpCatalog::new(true);
        assert_eq!(cat.register_server("github", GITHUB_TOOLS).unwrap(), 2);
        assert_eq!(cat.register_server("fs", FS_TOOLS).unwrap(), 2);
        // Routing: issues query lands on github tool, slots extracted.
        let plan = cat.plan("list issues owner=stanley repo=keimkern");
        assert_eq!(plan.steps[0].tool, "github__list_issues", "{plan:?}");
        assert!(plan.ready(), "{plan:?}");
        // Typed arguments in JSON-RPC request.
        let mut call = plan.steps[0].clone();
        call.set_arg("limit", "5");
        call.set_arg("state", "open");
        let req = cat.build_call(&call);
        let parsed = parse_json(&req).unwrap();
        assert_eq!(parsed.get("method").unwrap().as_str(), Some("tools/call"));
        let params = parsed.get("params").unwrap();
        assert_eq!(params.get("name").unwrap().as_str(), Some("list_issues"));
        assert_eq!(
            params.get("arguments").unwrap().get("limit"),
            Some(&JVal::Num(5.0))
        );
        // Execute through a fake transport; verify + stats adapt.
        let mut transport = |req: &str| -> Result<String, String> {
            assert!(req.contains("list_issues"));
            Ok(r#"{"jsonrpc":"2.0","id":1,"result":{"content":[
                {"type":"text","text":"3 open issues found in the repo."}],
                "isError":false}}"#
                .into())
        };
        let outs = cat.execute_plan(&plan, &mut transport).unwrap();
        assert!(outs[0].contains("3 open issues"));
        assert_eq!(cat.router.stats["github__list_issues"].success, 1);
        // Error responses stop the chain and record failure.
        let mut failing = |_: &str| -> Result<String, String> {
            Ok(r#"{"jsonrpc":"2.0","id":2,"error":{"code":-32000,
                "message":"rate limited"}}"#
                .into())
        };
        assert!(cat.execute_plan(&plan, &mut failing).is_err());
        assert_eq!(cat.router.stats["github__list_issues"].failure, 1);
    }

    #[test]
    fn mcp_chain_prev_and_verification_gate() {
        let mut cat = McpCatalog::new(false);
        cat.register_server("fs", FS_TOOLS).unwrap();
        cat.register_server("github", GITHUB_TOOLS).unwrap();
        let plan = Plan {
            steps: vec![
                ToolCall {
                    tool: "fs__read_file".into(),
                    args: vec![("path".into(), "notes.txt".into())],
                    confidence: 0.9,
                    reason: "t".into(),
                },
                ToolCall {
                    tool: "github__create_issue".into(),
                    args: vec![
                        ("owner".into(), "s".into()),
                        ("repo".into(), "r".into()),
                        ("title".into(), "$prev".into()),
                    ],
                    confidence: 0.9,
                    reason: "t".into(),
                },
            ],
            missing: vec![],
            confidence: 0.9,
            reason: "chain".into(),
        };
        let mut seen_title = String::new();
        let mut transport = |req: &str| -> Result<String, String> {
            if req.contains("read_file") {
                Ok(r#"{"result":{"content":[{"type":"text",
                    "text":"Bug: parser drops the last token."}]}}"#
                    .into())
            } else {
                seen_title = req.to_string();
                Ok(r#"{"result":{"content":[{"type":"text",
                    "text":"Issue created successfully number 42."}]}}"#
                    .into())
            }
        };
        let outs = cat.execute_plan(&plan, &mut transport).unwrap();
        assert_eq!(outs.len(), 2);
        assert!(
            seen_title.contains("parser drops"),
            "$prev substituted: {seen_title}"
        );
    }

    #[test]
    fn context_reranking() {
        let mut cat = McpCatalog::new(true);
        cat.register_server("fs", FS_TOOLS).unwrap();
        // Server hint restricts to fs + builtins.
        let ranked = rank_with_context(&cat.router, "read file via fs path=notes.txt", &[], None);
        assert!(ranked.iter().all(|(n, _)| !n.starts_with("github__")));
        // Recent failure penalizes.
        let base = rank_with_context(&cat.router, "read file path=x.txt", &[], None);
        let penalized = rank_with_context(
            &cat.router,
            "read file path=x.txt",
            &[("fs__read_file".into(), false)],
            None,
        );
        let get = |v: &[(String, f32)]| {
            v.iter()
                .find(|(n, _)| n == "fs__read_file")
                .map(|(_, s)| *s)
                .unwrap_or(0.0)
        };
        assert!(get(&penalized) < get(&base));
    }

    #[test]
    fn query_planning_and_refinement() {
        let plans = plan_queries("What is the latest price of the RTX 5070?", Some(2026));
        assert!(
            plans
                .iter()
                .any(|p| p.purpose == "fresh" && p.query.contains("2026")),
            "{plans:?}"
        );
        assert!(
            plans
                .iter()
                .any(|p| p.purpose == "synonym" && p.query.contains("cost")),
            "{plans:?}"
        );
        let exact = plan_queries(
            "search for \"seeded weight reconstruction\" papers pdf",
            None,
        );
        assert!(exact
            .iter()
            .any(|p| p.purpose == "exact" && p.query.contains("\"seeded weight reconstruction\"")));
        assert!(exact.iter().any(|p| p.purpose == "filetype"));
        let neg = plan_queries("rust async runtime not tokio", None);
        assert!(neg.iter().any(|p| p.query.contains("-tokio")), "{neg:?}");
        // Refinement: too few results broadens.
        let few = vec![sr("T", "https://a.com", "One result only here.")];
        let refined = refine_queries("obscure seeded reconstruction benchmark results", &few);
        assert!(!refined.is_empty());
        // Contradictions trigger official-source refinement.
        let contra = vec![
            sr(
                "A",
                "https://a.com",
                "The seeded model uses 4 gigabytes \
                of memory during inference on consumer hardware today.",
            ),
            sr(
                "B",
                "https://b.com",
                "The seeded model uses 9 gigabytes \
                of memory during inference on consumer hardware today.",
            ),
            sr(
                "C",
                "https://c.com",
                "Seeded models generate weights \
                on demand from compact coefficient streams stored locally.",
            ),
        ];
        let refined = refine_queries("seeded model memory", &contra);
        assert!(
            refined.iter().any(|p| p.purpose == "official"),
            "{refined:?}"
        );
    }

    #[test]
    fn credibility_and_synthesis() {
        let gov = sr(
            "Report",
            "https://www.nasa.gov/report",
            "According to researchers, the probe traveled 42 million \
             kilometers during its first year of operation in space.",
        );
        let blog = sr(
            "SHOCKING!!!",
            "http://random-blog.example.com/x",
            "You won't believe this miracle probe trick that traveled \
             99 million kilometers, click here to learn the secret now.",
        );
        let wiki = sr(
            "Probe",
            "https://en.wikipedia.org/wiki/Probe",
            "The probe traveled 42 million kilometers during its first \
             year, according to the mission summary published by agency.",
        );
        let (gs, _) = score_source(&gov);
        let (bs, _) = score_source(&blog);
        assert!(gs > 0.7 && bs < 0.35, "gov {gs} blog {bs}");
        let ranked = rank_by_credibility(vec![blog.clone(), wiki.clone(), gov.clone()]);
        assert!(ranked[0].0.url.contains("nasa.gov"));
        let synth =
            synthesize_answer("probe traveled kilometers", vec![blog, wiki, gov], 3, 0.35).unwrap();
        assert_eq!(synth.dropped_low_credibility, 1);
        assert_eq!(synth.consensus_domains, 2, "nasa + wikipedia agree on 42");
        assert!(synth.confidence > 0.5, "{}", synth.confidence);
        assert!(synth.summary.text.contains("[1]"));
    }

    #[test]
    fn synthesis_groups_sibling_hosts_as_one_publisher() {
        assert_eq!(
            publisher_key("https://news.example.co.uk/story"),
            publisher_key("https://www.example.co.uk/report")
        );
        let sibling_a = sr("Report A", "https://news.example.com/a",
            "Project Atlas recorded an orbital altitude of 540 kilometers during its first mission.");
        let sibling_b = sr("Report B", "https://docs.example.com/b",
            "Project Atlas telemetry listed an orbital altitude of 540 kilometers during the first mission phase.");
        let independent = sr("Independent", "https://science.other.net/c",
            "Project Atlas confirmed an orbital altitude of 540 kilometers in a separate mission summary.");
        let synth = synthesize_answer(
            "Project Atlas orbital altitude",
            vec![sibling_a, sibling_b, independent],
            3,
            0.0,
        )
        .unwrap();
        assert_eq!(
            synth.consensus_domains, 2,
            "two sibling hosts count as one publisher, plus one independent domain"
        );
    }

    #[test]
    fn excluded_low_credibility_sources_do_not_change_confidence() {
        let gov = sr("Report", "https://www.nasa.gov/report",
            "According to researchers, the probe traveled 42 million kilometers during its first year of operation in space.");
        let wiki = sr("Probe", "https://en.wikipedia.org/wiki/Probe",
            "The probe traveled 42 million kilometers during its first year, according to the mission summary published by agency.");
        let blog = sr("SHOCKING!!!", "http://random-blog.example.com/x",
            "You won't believe this miracle probe trick that traveled 99 million kilometers, click here to learn the secret now.");
        let base = synthesize_answer(
            "probe traveled kilometers",
            vec![gov.clone(), wiki.clone()],
            3,
            0.35,
        )
        .unwrap();
        let with_excluded =
            synthesize_answer("probe traveled kilometers", vec![gov, wiki, blog], 3, 0.35).unwrap();
        assert_eq!(with_excluded.dropped_low_credibility, 1);
        assert_eq!(
            with_excluded.confidence, base.confidence,
            "confidence must use retained evidence, not a rejected source's score"
        );
    }
}
