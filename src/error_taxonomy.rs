//! Benchmark error-taxonomy tooling (frontier-gap item 2).
//!
//! Parses benchmark result files, classifies every failure into one
//! deterministic category, and reports per-suite / per-category
//! breakdowns, run-to-run deltas, and next-mechanism recommendations
//! ranked by failure mass. No benchmark is run here; this consumes
//! result files produced elsewhere.
//!
//! Benchmark protocol (Stanley, 2026-12-25): no benchmark runs
//! before he says so. When authorised, the future protocol is a
//! pre-memory run at reasoning preset OFF (100M pure parameters)
//! and a post-memory run at preset 9B; this module then compares
//! the two result files via [`compare`]. Tests here use synthetic
//! fixtures only.
//!
//! ## Accepted input formats
//!
//! **JSONL** — one JSON object per line (a whole-file JSON array of
//! objects is also accepted by [`parse_auto`]):
//! ```json
//! {"suite":"gsm8k","question":"2+3?","expected":"5","predicted":"6",
//!  "correct":false,"latency_ms":812.5,"mechanism":"pseudo-ai"}
//! ```
//! **CSV-ish** — header row plus one record per line; delimiter is
//! auto-detected (comma, tab, or semicolon), fields may be
//! double-quoted (embedded delimiter and `""` escapes supported;
//! embedded newlines inside quotes are NOT supported). Without a
//! recognisable header, columns are assumed in the order
//! `suite,question,expected,predicted,correct,latency_ms,mechanism`.
//!
//! Field aliases (case-insensitive): suite|family|benchmark|dataset,
//! question|prompt|input, expected|answer|gold|target|reference,
//! predicted|prediction|output|response|actual,
//! correct|passed|is_correct|success, latency_ms|latency|duration_ms|
//! elapsed_ms|time_ms, mechanism|tier|model|method,
//! timed_out|timeout, error. Values may be strings, numbers, or
//! booleans; `correct` accepts true/false, 1/0, yes/no, pass/fail.
//! When `correct` is absent it is derived by normalised exact match
//! (trim, lowercase, collapse whitespace, strip trailing punctuation)
//! when `expected` is non-empty; otherwise the record is unscored.
//! Malformed lines never abort parsing: they are collected in
//! [`ParseOutcome::skipped`] with line number and reason.
//!
//! ## Classification rules (deterministic, first match wins)
//!
//! Correct records are never failures. For incorrect records (and
//! unscored records for rules 1–2 only):
//! 1. **Timeout** — `timed_out` flag, error text mentioning
//!    timeout/deadline, or `latency_ms` above the configured cap
//!    (default 30_000 ms).
//! 2. **Parse** — empty prediction, placeholder prediction
//!    (`null`/`nan`/`<error>`/…), error text mentioning parse/JSON
//!    decode, or expected answer is JSON but prediction is not.
//! 3. **Code** — suite/mechanism names a code benchmark
//!    (code/humaneval/mbpp/swe/patch/programming) or the error text
//!    mentions compile/test failure.
//! 4. **Retrieval** — mechanism names retrieval/rag/corpus/search, or
//!    the prediction reports no relevant context/results, or the
//!    question asks about a supplied passage/document and the answer
//!    hedges.
//! 5. **Arithmetic** — expected answer is purely numeric (or the
//!    suite/question is arithmetic-flavoured) and the predicted
//!    number differs from the expected number.
//! 6. **Format** — normalised prediction equals the expected answer,
//!    or the prediction contains the expected answer verbatim inside
//!    extra prose / an "Answer:" prefix / a markdown fence, or a
//!    multiple-choice letter is present but wrapped in extra text.
//! 7. **MissingKnowledge** — the prediction hedges ("I don't know",
//!    "unknown", …), the suite is factual/trivia/knowledge, or a
//!    short factual wh-question got a short entity-like answer.
//! 8. **Reasoning** — residual: everything else, including
//!    logic/multi-step suites. This is the honest default when no
//!    surface signal identifies a narrower cause.
//!
//! Heuristics are surface signals, not ground truth: a wrong entity
//! on a factual question is labelled MissingKnowledge even if the
//! true cause was reasoning. [`classify_with_reason`] returns the
//! exact rule that fired so reports stay auditable.

use crate::eval_harness::{EvalTask, FamilyScore, Prediction};
use std::collections::BTreeMap;
use std::path::Path;

/// One benchmark result row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BenchRecord {
    pub suite: String,
    pub question: String,
    pub expected: String,
    pub predicted: String,
    /// `None` = unscored (no expected answer and no supplied verdict).
    pub correct: Option<bool>,
    pub latency_ms: Option<f64>,
    pub mechanism: Option<String>,
    pub timed_out: bool,
    pub error: Option<String>,
}

impl BenchRecord {
    pub fn new(suite: &str, question: &str, expected: &str, predicted: &str) -> Self {
        let mut r = BenchRecord {
            suite: suite.to_string(),
            question: question.to_string(),
            expected: expected.to_string(),
            predicted: predicted.to_string(),
            ..Default::default()
        };
        r.derive_correct();
        r
    }
    /// Fill `correct` from normalised exact match when absent.
    pub fn derive_correct(&mut self) {
        if self.correct.is_none() && !self.expected.trim().is_empty() {
            self.correct = Some(normalize(&self.predicted) == normalize(&self.expected));
        }
    }
}

/// Adapter from the eval harness types (verified in eval_harness.rs):
/// suite = task family, expected = task answer, mechanism falls back
/// to the prediction tier.
pub fn record_from_eval(
    task: &EvalTask,
    prediction: &Prediction,
    correct: Option<bool>,
    latency_ms: Option<f64>,
) -> BenchRecord {
    let mut r = BenchRecord {
        suite: task.family.clone(),
        question: task.prompt.clone(),
        expected: task.answer.clone(),
        predicted: prediction.text.clone(),
        correct,
        latency_ms,
        mechanism: prediction
            .mechanism
            .clone()
            .or_else(|| prediction.tier.clone()),
        timed_out: false,
        error: None,
    };
    r.derive_correct();
    r
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParseIssue {
    pub line: usize,
    pub reason: String,
}

#[derive(Clone, Debug, Default)]
pub struct ParseOutcome {
    pub records: Vec<BenchRecord>,
    pub skipped: Vec<ParseIssue>,
}

/// Lowercase, collapse whitespace, strip surrounding quotes and
/// trailing sentence punctuation. Used for derived correctness and
/// format detection only — never mutates stored text.
pub fn normalize(s: &str) -> String {
    let lowered = s.trim().trim_matches('"').trim_matches('\'').to_lowercase();
    let collapsed = lowered.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .trim_end_matches(['.', '!', '?', ';', ':'])
        .trim()
        .to_string()
}

// ---------------------------------------------------------------- parsing

fn field<'a>(
    obj: &'a serde_json::Map<String, serde_json::Value>,
    names: &[&str],
) -> Option<&'a serde_json::Value> {
    obj.iter()
        .find(|(k, _)| names.contains(&k.to_ascii_lowercase().as_str()))
        .map(|(_, v)| v)
}

fn value_to_string(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn parse_correct_str(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "pass" | "passed" | "correct" => Some(true),
        "false" | "0" | "no" | "fail" | "failed" | "incorrect" => Some(false),
        _ => None,
    }
}

fn value_to_correct(v: &serde_json::Value) -> Option<bool> {
    match v {
        serde_json::Value::Bool(b) => Some(*b),
        serde_json::Value::Number(n) => n.as_f64().map(|x| x != 0.0),
        serde_json::Value::String(s) => parse_correct_str(s),
        _ => None,
    }
}

fn parse_latency_str(s: &str) -> Option<f64> {
    s.trim()
        .trim_end_matches("ms")
        .trim()
        .replace(',', "")
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite() && *x >= 0.0)
}

fn record_from_json(v: &serde_json::Value) -> Result<BenchRecord, String> {
    let obj = v.as_object().ok_or("not a JSON object")?;
    let get = |names: &[&str]| field(obj, names).map(value_to_string).unwrap_or_default();
    let mut r = BenchRecord {
        suite: {
            let s = get(&["suite", "family", "benchmark", "dataset"]);
            if s.trim().is_empty() {
                "unknown".to_string()
            } else {
                s
            }
        },
        question: get(&["question", "prompt", "input"]),
        expected: get(&["expected", "answer", "gold", "target", "reference"]),
        predicted: get(&["predicted", "prediction", "output", "response", "actual"]),
        correct: field(obj, &["correct", "passed", "is_correct", "success"])
            .and_then(value_to_correct),
        latency_ms: field(
            obj,
            &[
                "latency_ms",
                "latency",
                "duration_ms",
                "elapsed_ms",
                "time_ms",
            ],
        )
        .and_then(|v| match v {
            serde_json::Value::Number(n) => n.as_f64().filter(|x| x.is_finite() && *x >= 0.0),
            serde_json::Value::String(s) => parse_latency_str(s),
            _ => None,
        }),
        mechanism: {
            let m = get(&["mechanism", "tier", "model", "method"]);
            if m.trim().is_empty() {
                None
            } else {
                Some(m)
            }
        },
        timed_out: field(obj, &["timed_out", "timeout"])
            .and_then(value_to_correct)
            .unwrap_or(false),
        error: {
            let e = get(&["error"]);
            if e.trim().is_empty() {
                None
            } else {
                Some(e)
            }
        },
    };
    r.derive_correct();
    Ok(r)
}

/// Parse JSONL text. Blank lines are ignored; bad lines are reported
/// in `skipped`, never fatal.
pub fn parse_jsonl(text: &str) -> ParseOutcome {
    let mut out = ParseOutcome::default();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<serde_json::Value>(line)
            .map_err(|e| e.to_string())
            .and_then(|v| record_from_json(&v))
        {
            Ok(r) => out.records.push(r),
            Err(reason) => out.skipped.push(ParseIssue {
                line: i + 1,
                reason,
            }),
        }
    }
    out
}

/// Split one CSV-ish line honouring double quotes and `""` escapes.
fn split_csv_line(line: &str, delim: char) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.trim().is_empty() {
            in_quotes = true;
            cur.clear();
        } else if c == delim {
            fields.push(cur.trim().to_string());
            cur = String::new();
        } else {
            cur.push(c);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

fn canonical_column(name: &str) -> Option<&'static str> {
    match name.trim().to_ascii_lowercase().as_str() {
        "suite" | "family" | "benchmark" | "dataset" => Some("suite"),
        "question" | "prompt" | "input" => Some("question"),
        "expected" | "answer" | "gold" | "target" | "reference" => Some("expected"),
        "predicted" | "prediction" | "output" | "response" | "actual" => Some("predicted"),
        "correct" | "passed" | "is_correct" | "success" => Some("correct"),
        "latency_ms" | "latency" | "duration_ms" | "elapsed_ms" | "time_ms" => Some("latency_ms"),
        "mechanism" | "tier" | "model" | "method" => Some("mechanism"),
        "timed_out" | "timeout" => Some("timed_out"),
        "error" => Some("error"),
        _ => None,
    }
}

/// Parse CSV/TSV/semicolon text. See module docs for header rules.
pub fn parse_csv(text: &str) -> ParseOutcome {
    let mut out = ParseOutcome::default();
    let mut lines = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty());
    let Some((_, first)) = lines.next() else {
        return out;
    };
    let delim = ['\t', ';', ',']
        .into_iter()
        .max_by_key(|d| first.matches(*d).count())
        .unwrap_or(',');
    let first_fields = split_csv_line(first, delim);
    let header: Vec<Option<&'static str>> =
        first_fields.iter().map(|f| canonical_column(f)).collect();
    let has_header = header.iter().filter(|h| h.is_some()).count() >= 2;
    let columns: Vec<Option<&'static str>> = if has_header {
        header
    } else {
        [
            "suite",
            "question",
            "expected",
            "predicted",
            "correct",
            "latency_ms",
            "mechanism",
        ]
        .iter()
        .map(|c| Some(*c))
        .collect()
    };
    let mut rows: Vec<(usize, Vec<String>)> = Vec::new();
    if !has_header {
        rows.push((1, first_fields));
    }
    for (i, line) in lines {
        rows.push((i + 1, split_csv_line(line, delim)));
    }
    for (line_no, fields) in rows {
        if fields.iter().all(|f| f.is_empty()) {
            continue;
        }
        let mut r = BenchRecord {
            suite: "unknown".to_string(),
            ..Default::default()
        };
        for (idx, col) in columns.iter().enumerate() {
            let Some(col) = col else { continue };
            let Some(val) = fields.get(idx) else { continue };
            match *col {
                "suite" if !val.is_empty() => r.suite = val.clone(),
                "question" => r.question = val.clone(),
                "expected" => r.expected = val.clone(),
                "predicted" => r.predicted = val.clone(),
                "correct" => r.correct = parse_correct_str(val),
                "latency_ms" => r.latency_ms = parse_latency_str(val),
                "mechanism" if !val.is_empty() => r.mechanism = Some(val.clone()),
                "timed_out" => r.timed_out = parse_correct_str(val).unwrap_or(false),
                "error" if !val.is_empty() => r.error = Some(val.clone()),
                _ => {}
            }
        }
        if r.question.is_empty() && r.expected.is_empty() && r.predicted.is_empty() {
            out.skipped.push(ParseIssue {
                line: line_no,
                reason: "row has no question/expected/predicted".to_string(),
            });
            continue;
        }
        r.derive_correct();
        out.records.push(r);
    }
    out
}

/// Detect format: leading `[` = JSON array, leading `{` = JSONL,
/// otherwise CSV-ish.
pub fn parse_auto(text: &str) -> ParseOutcome {
    let trimmed = text.trim_start();
    if trimmed.starts_with('[') {
        let mut out = ParseOutcome::default();
        match serde_json::from_str::<Vec<serde_json::Value>>(trimmed) {
            Ok(items) => {
                for (i, item) in items.iter().enumerate() {
                    match record_from_json(item) {
                        Ok(r) => out.records.push(r),
                        Err(reason) => out.skipped.push(ParseIssue {
                            line: i + 1,
                            reason,
                        }),
                    }
                }
            }
            Err(e) => out.skipped.push(ParseIssue {
                line: 1,
                reason: e.to_string(),
            }),
        }
        out
    } else if trimmed.starts_with('{') {
        parse_jsonl(text)
    } else {
        parse_csv(text)
    }
}

/// Hard cap for `parse_file` input (bench result files are small;
/// refuse to load an unbounded file into memory).
pub const MAX_PARSE_FILE_BYTES: u64 = 64 * 1024 * 1024;

pub fn parse_file(path: &Path) -> Result<ParseOutcome, String> {
    use std::io::Read as _;
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("read {}: not a regular file", path.display()));
    }
    if meta.len() > MAX_PARSE_FILE_BYTES {
        return Err(format!(
            "read {}: {} bytes over {} byte cap",
            path.display(),
            meta.len(),
            MAX_PARSE_FILE_BYTES
        ));
    }
    // Bounded read as well, in case the file grows after stat.
    let file = std::fs::File::open(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_PARSE_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_PARSE_FILE_BYTES {
        return Err(format!(
            "read {}: over {} byte cap",
            path.display(),
            MAX_PARSE_FILE_BYTES
        ));
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    Ok(parse_auto(&text))
}

/// Serialise records back to the canonical JSONL format.
pub fn to_jsonl(records: &[BenchRecord]) -> String {
    let mut out = String::new();
    for r in records {
        let v = serde_json::json!({
            "suite": r.suite, "question": r.question, "expected": r.expected,
            "predicted": r.predicted, "correct": r.correct,
            "latency_ms": r.latency_ms.filter(|x| x.is_finite()), "mechanism": r.mechanism,
            "timed_out": r.timed_out, "error": r.error,
        });
        out.push_str(&v.to_string());
        out.push('\n');
    }
    out
}

// ------------------------------------------------------------ classification

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FailureCategory {
    Parse,
    MissingKnowledge,
    Reasoning,
    Arithmetic,
    Format,
    Retrieval,
    Code,
    Timeout,
}

impl FailureCategory {
    pub fn all() -> [FailureCategory; 8] {
        use FailureCategory::*;
        [
            Parse,
            MissingKnowledge,
            Reasoning,
            Arithmetic,
            Format,
            Retrieval,
            Code,
            Timeout,
        ]
    }
    pub fn as_str(&self) -> &'static str {
        use FailureCategory::*;
        match self {
            Parse => "parse",
            MissingKnowledge => "missing-knowledge",
            Reasoning => "reasoning",
            Arithmetic => "arithmetic",
            Format => "format",
            Retrieval => "retrieval",
            Code => "code",
            Timeout => "timeout",
        }
    }
    fn index(&self) -> usize {
        FailureCategory::all()
            .iter()
            .position(|c| c == self)
            .unwrap()
    }
}

#[derive(Clone, Debug)]
pub struct ClassifyConfig {
    /// Latency above this (ms) classifies an incorrect record as Timeout.
    pub latency_cap_ms: f64,
}
impl Default for ClassifyConfig {
    fn default() -> Self {
        ClassifyConfig {
            latency_cap_ms: 30_000.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Classification {
    pub category: FailureCategory,
    /// The exact deterministic rule that fired (auditable).
    pub rule: &'static str,
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

/// Extract numbers (handles thousands commas, decimals, %, leading -).
pub fn extract_numbers(s: &str) -> Vec<f64> {
    let chars: Vec<char> = s.chars().collect();
    let mut nums = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let starts = chars[i].is_ascii_digit()
            || (chars[i] == '-'
                && chars
                    .get(i + 1)
                    .map(|c| c.is_ascii_digit())
                    .unwrap_or(false)
                && (i == 0 || !chars[i - 1].is_ascii_alphanumeric()));
        if !starts {
            i += 1;
            continue;
        }
        let mut j = i;
        let mut text = String::new();
        if chars[j] == '-' {
            text.push('-');
            j += 1;
        }
        while j < chars.len()
            && (chars[j].is_ascii_digit()
                || chars[j] == ','
                || (chars[j] == '.'
                    && chars
                        .get(j + 1)
                        .map(|c| c.is_ascii_digit())
                        .unwrap_or(false)))
        {
            if chars[j] != ',' {
                text.push(chars[j]);
            }
            j += 1;
        }
        if let Ok(n) = text.parse::<f64>() {
            nums.push(n);
        }
        i = j.max(i + 1);
    }
    nums
}

fn is_purely_numeric(s: &str) -> bool {
    let t = s.trim().trim_end_matches('%').trim();
    !t.is_empty()
        && t.chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '-' | '+' | '/' | ' '))
        && t.chars().any(|c| c.is_ascii_digit())
}

/// Classify one record. `None` = not a failure (correct, or unscored
/// with no timeout/parse signal). Rules documented at module level.
pub fn classify_with_reason(r: &BenchRecord, cfg: &ClassifyConfig) -> Option<Classification> {
    use FailureCategory::*;
    if r.correct == Some(true) {
        return None;
    }
    let suite = r.suite.to_ascii_lowercase();
    let mech = r.mechanism.clone().unwrap_or_default().to_ascii_lowercase();
    let err = r.error.clone().unwrap_or_default().to_ascii_lowercase();
    let pred = r.predicted.trim();
    let pred_l = pred.to_ascii_lowercase();
    let question_l = r.question.to_ascii_lowercase();
    let mk = |category, rule| Some(Classification { category, rule });

    // 1. Timeout
    if r.timed_out {
        return mk(Timeout, "timed_out flag set");
    }
    if contains_any(&err, &["timeout", "timed out", "deadline"]) {
        return mk(Timeout, "error text mentions timeout/deadline");
    }
    if let Some(lat) = r.latency_ms.filter(|x| x.is_finite()) {
        if cfg.latency_cap_ms.is_finite() && lat > cfg.latency_cap_ms {
            return mk(Timeout, "latency_ms above configured cap");
        }
    }
    // 2. Parse
    if pred.is_empty() {
        return mk(Parse, "empty prediction");
    }
    if matches!(
        pred_l.as_str(),
        "null" | "none" | "nan" | "<error>" | "error" | "n/a" | "undefined"
    ) {
        return mk(Parse, "placeholder prediction");
    }
    if contains_any(
        &err,
        &["parse", "json decode", "invalid json", "unparseable"],
    ) {
        return mk(Parse, "error text mentions parse failure");
    }
    let expected_t = r.expected.trim();
    if (expected_t.starts_with('{') || expected_t.starts_with('['))
        && serde_json::from_str::<serde_json::Value>(expected_t).is_ok()
        && serde_json::from_str::<serde_json::Value>(pred).is_err()
    {
        return mk(Parse, "expected JSON but prediction is not JSON");
    }
    // Remaining rules need a definite failure.
    if r.correct != Some(false) {
        return None;
    }
    // 3. Code
    if contains_any(
        &suite,
        &["code", "humaneval", "mbpp", "swe", "patch", "programming"],
    ) || contains_any(&mech, &["code"])
        || contains_any(
            &err,
            &["compile", "test failed", "tests failed", "syntaxerror"],
        )
    {
        return mk(Code, "code suite/mechanism or compile/test error");
    }
    // 4. Retrieval
    if contains_any(&mech, &["retriev", "rag", "corpus", "search", "index"]) {
        return mk(Retrieval, "retrieval mechanism answered");
    }
    if contains_any(
        &pred_l,
        &[
            "no relevant",
            "no results",
            "not found in",
            "insufficient context",
            "no matching",
        ],
    ) {
        return mk(Retrieval, "prediction reports missing retrieved context");
    }
    let hedges = contains_any(
        &pred_l,
        &[
            "i don't know",
            "i do not know",
            "unknown",
            "not sure",
            "no information",
            "cannot determine",
            "can't determine",
        ],
    );
    if hedges
        && contains_any(
            &question_l,
            &["passage", "document", "context", "according to the text"],
        )
    {
        return mk(Retrieval, "hedged on a passage/document question");
    }
    // 5. Arithmetic
    let expected_nums = extract_numbers(&r.expected);
    let predicted_nums = extract_numbers(pred);
    let numeric_mismatch = match (expected_nums.last(), predicted_nums.last()) {
        (Some(e), Some(p)) => (e - p).abs() > 1e-9 * e.abs().max(1.0),
        _ => false,
    };
    let arithmetic_flavoured =
        contains_any(&suite, &["math", "arith", "gsm", "calc", "numeric", "aime"])
            || contains_any(
                &question_l,
                &[
                    "how many",
                    "how much",
                    "sum",
                    "product",
                    "calculate",
                    "compute",
                    "+",
                    "*",
                    "×",
                ],
            );
    // A wrong year/date on a factual item is missing knowledge, not
    // arithmetic, even though the expected answer is purely numeric.
    let factual_context = contains_any(
        &suite,
        &[
            "trivia",
            "factual",
            "knowledge",
            "mmlu",
            "history",
            "geography",
        ],
    ) || contains_any(&question_l, &["what year", "when did", "when was"]);
    if numeric_mismatch
        && (arithmetic_flavoured || (is_purely_numeric(&r.expected) && !factual_context))
    {
        return mk(Arithmetic, "numeric mismatch on numeric/arithmetic item");
    }
    // 6. Format
    let norm_pred = normalize(pred);
    let norm_expected = normalize(&r.expected);
    if !norm_expected.is_empty() && norm_pred == norm_expected {
        return mk(Format, "normalised prediction equals expected");
    }
    let stripped = pred_l
        .trim_start_matches("```")
        .trim()
        .strip_prefix("answer:")
        .unwrap_or(pred_l.trim())
        .trim()
        .trim_end_matches("```")
        .trim();
    if !norm_expected.is_empty()
        && (normalize(stripped) == norm_expected
            || (norm_expected.len() >= 2
                && norm_pred.contains(&norm_expected)
                && norm_pred.len() > norm_expected.len()))
    {
        return mk(
            Format,
            "expected answer present inside extra prose/wrapping",
        );
    }
    if norm_expected.len() == 1
        && norm_expected
            .chars()
            .next()
            .map(|c| c.is_ascii_alphabetic())
            .unwrap_or(false)
        && norm_pred.starts_with(&norm_expected)
    {
        return mk(Format, "multiple-choice letter wrapped in extra text");
    }
    // 7. Missing knowledge
    if hedges {
        return mk(MissingKnowledge, "prediction hedges / does not know");
    }
    if contains_any(
        &suite,
        &[
            "trivia",
            "factual",
            "knowledge",
            "mmlu",
            "openbook",
            "history",
            "geography",
        ],
    ) {
        return mk(MissingKnowledge, "factual/knowledge suite");
    }
    let factual_wh = [
        "who ",
        "when ",
        "where ",
        "what is the capital",
        "which country",
        "what year",
    ]
    .iter()
    .any(|p| question_l.starts_with(p) || question_l.contains(p));
    if factual_wh && pred.split_whitespace().count() <= 6 {
        return mk(
            MissingKnowledge,
            "short entity answer to factual wh-question",
        );
    }
    // 8. Reasoning (residual)
    mk(Reasoning, "residual: no narrower surface signal")
}

pub fn classify(r: &BenchRecord, cfg: &ClassifyConfig) -> Option<FailureCategory> {
    classify_with_reason(r, cfg).map(|c| c.category)
}

// ----------------------------------------------------------------- reports

#[derive(Clone, Debug, Default)]
pub struct SuiteStats {
    pub total: usize,
    pub correct: usize,
    pub incorrect: usize,
    pub unscored: usize,
    pub failures_by_category: [usize; 8],
    pub latency_count: usize,
    pub latency_sum_ms: f64,
    pub latency_max_ms: f64,
}
impl SuiteStats {
    pub fn accuracy(&self) -> Option<f64> {
        let scored = self.correct + self.incorrect;
        (scored > 0).then(|| self.correct as f64 / scored as f64)
    }
    pub fn mean_latency_ms(&self) -> Option<f64> {
        (self.latency_count > 0).then(|| self.latency_sum_ms / self.latency_count as f64)
    }
    /// Bridge to the eval harness aggregate type.
    pub fn family_score(&self) -> FamilyScore {
        FamilyScore {
            scored: self.correct + self.incorrect,
            correct: self.correct,
            unscored: self.unscored,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ClassifiedFailure {
    pub index: usize,
    pub suite: String,
    pub category: FailureCategory,
    pub rule: &'static str,
    pub question_preview: String,
    pub expected: String,
    pub predicted: String,
    pub mechanism: Option<String>,
    pub latency_ms: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct TaxonomyReport {
    pub total: usize,
    pub correct: usize,
    pub incorrect: usize,
    pub unscored: usize,
    pub per_suite: BTreeMap<String, SuiteStats>,
    pub per_category: [usize; 8],
    pub per_mechanism_failures: BTreeMap<String, usize>,
    pub failures: Vec<ClassifiedFailure>,
    pub latency_count: usize,
    pub latency_mean_ms: Option<f64>,
    pub latency_p95_ms: Option<f64>,
    pub latency_max_ms: Option<f64>,
}

impl TaxonomyReport {
    pub fn accuracy(&self) -> Option<f64> {
        let scored = self.correct + self.incorrect;
        (scored > 0).then(|| self.correct as f64 / scored as f64)
    }
    pub fn category_count(&self, c: FailureCategory) -> usize {
        self.per_category[c.index()]
    }
    pub fn category_share(&self, c: FailureCategory) -> f64 {
        if self.failures.is_empty() {
            0.0
        } else {
            self.category_count(c) as f64 / self.failures.len() as f64
        }
    }
}

fn preview(s: &str, max: usize) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        flat
    } else {
        format!("{}…", flat.chars().take(max).collect::<String>())
    }
}

pub fn analyze(records: &[BenchRecord], cfg: &ClassifyConfig) -> TaxonomyReport {
    let mut report = TaxonomyReport {
        total: records.len(),
        ..Default::default()
    };
    let mut latencies: Vec<f64> = Vec::new();
    for (index, r) in records.iter().enumerate() {
        let stats = report.per_suite.entry(r.suite.clone()).or_default();
        stats.total += 1;
        match r.correct {
            Some(true) => {
                report.correct += 1;
                stats.correct += 1;
            }
            Some(false) => {
                report.incorrect += 1;
                stats.incorrect += 1;
            }
            None => {
                report.unscored += 1;
                stats.unscored += 1;
            }
        }
        // Non-finite / negative latencies (NaN from a hand-built
        // record) are excluded, never sorted or summed.
        if let Some(lat) = r.latency_ms.filter(|x| x.is_finite() && *x >= 0.0) {
            latencies.push(lat);
            stats.latency_count += 1;
            stats.latency_sum_ms += lat;
            stats.latency_max_ms = stats.latency_max_ms.max(lat);
        }
        if let Some(c) = classify_with_reason(r, cfg) {
            report.per_category[c.category.index()] += 1;
            report
                .per_suite
                .get_mut(&r.suite)
                .unwrap()
                .failures_by_category[c.category.index()] += 1;
            *report
                .per_mechanism_failures
                .entry(r.mechanism.clone().unwrap_or_else(|| "(none)".to_string()))
                .or_insert(0) += 1;
            report.failures.push(ClassifiedFailure {
                index,
                suite: r.suite.clone(),
                category: c.category,
                rule: c.rule,
                question_preview: preview(&r.question, 80),
                expected: preview(&r.expected, 60),
                predicted: preview(&r.predicted, 60),
                mechanism: r.mechanism.clone(),
                latency_ms: r.latency_ms.filter(|x| x.is_finite() && *x >= 0.0),
            });
        }
    }
    report.latency_count = latencies.len();
    if !latencies.is_empty() {
        latencies.sort_by(|a, b| a.total_cmp(b));
        report.latency_mean_ms = Some(latencies.iter().sum::<f64>() / latencies.len() as f64);
        let p95_idx =
            ((latencies.len() as f64 * 0.95).ceil() as usize).clamp(1, latencies.len()) - 1;
        report.latency_p95_ms = Some(latencies[p95_idx]);
        report.latency_max_ms = latencies.last().copied();
    }
    report
}

fn pct(x: Option<f64>) -> String {
    x.map(|v| format!("{:.1}%", v * 100.0))
        .unwrap_or_else(|| "n/a".to_string())
}

impl TaxonomyReport {
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        s.push_str("# Error taxonomy report\n\n");
        s.push_str(&format!(
            "- Records: {} (correct {}, incorrect {}, unscored {})\n- Accuracy: {}\n- Failures classified: {}\n",
            self.total, self.correct, self.incorrect, self.unscored,
            pct(self.accuracy()), self.failures.len()
        ));
        if let (Some(mean), Some(p95), Some(max)) = (
            self.latency_mean_ms,
            self.latency_p95_ms,
            self.latency_max_ms,
        ) {
            s.push_str(&format!(
                "- Latency ms (n={}): mean {mean:.1}, p95 {p95:.1}, max {max:.1}\n",
                self.latency_count
            ));
        }
        s.push_str(
            "\n## Failures by category\n\n| Category | Failures | Share |\n|---|---:|---:|\n",
        );
        for c in FailureCategory::all() {
            s.push_str(&format!(
                "| {} | {} | {:.1}% |\n",
                c.as_str(),
                self.category_count(c),
                self.category_share(c) * 100.0
            ));
        }
        s.push_str("\n## Per suite\n\n| Suite | Total | Correct | Incorrect | Unscored | Accuracy | Mean latency ms |\n|---|---:|---:|---:|---:|---:|---:|\n");
        for (suite, st) in &self.per_suite {
            s.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} |\n",
                suite.replace('|', "\\|"),
                st.total,
                st.correct,
                st.incorrect,
                st.unscored,
                pct(st.accuracy()),
                st.mean_latency_ms()
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "n/a".into())
            ));
        }
        if !self.per_mechanism_failures.is_empty() {
            s.push_str("\n## Failures by mechanism\n\n");
            for (mech, n) in &self.per_mechanism_failures {
                s.push_str(&format!("- {mech}: {n}\n"));
            }
        }
        s.push_str("\n## Recommendations (ranked by failure mass)\n\n");
        for (i, rec) in recommendations(self).iter().enumerate() {
            s.push_str(&format!(
                "{}. **{}** — {} failures ({:.1}%): {}\n",
                i + 1,
                rec.category.as_str(),
                rec.failures,
                rec.share_of_failures * 100.0,
                rec.mechanism
            ));
        }
        s
    }

    pub fn to_plain(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "records={} correct={} incorrect={} unscored={} accuracy={} failures={}\n",
            self.total,
            self.correct,
            self.incorrect,
            self.unscored,
            pct(self.accuracy()),
            self.failures.len()
        ));
        for c in FailureCategory::all() {
            s.push_str(&format!(
                "category {}: {} ({:.1}%)\n",
                c.as_str(),
                self.category_count(c),
                self.category_share(c) * 100.0
            ));
        }
        for (suite, st) in &self.per_suite {
            s.push_str(&format!(
                "suite {suite}: total={} correct={} incorrect={} unscored={} accuracy={}\n",
                st.total,
                st.correct,
                st.incorrect,
                st.unscored,
                pct(st.accuracy())
            ));
        }
        for (i, rec) in recommendations(self).iter().enumerate() {
            s.push_str(&format!(
                "recommendation {}: {} ({} failures) -> {}\n",
                i + 1,
                rec.category.as_str(),
                rec.failures,
                rec.mechanism
            ));
        }
        s
    }
}

// ------------------------------------------------------------- comparison

#[derive(Clone, Debug)]
pub struct CategoryDelta {
    pub category: FailureCategory,
    pub previous: usize,
    pub current: usize,
    /// current - previous (negative = fewer failures = improvement).
    pub count_delta: i64,
    /// Share-of-failures change in percentage points.
    pub share_delta_pp: f64,
}

#[derive(Clone, Debug)]
pub struct SuiteDelta {
    pub suite: String,
    pub previous_accuracy: Option<f64>,
    pub current_accuracy: Option<f64>,
    pub accuracy_delta_pp: Option<f64>,
    pub previous_failures: usize,
    pub current_failures: usize,
}

#[derive(Clone, Debug)]
pub struct RunComparison {
    pub previous_total: usize,
    pub current_total: usize,
    pub accuracy_delta_pp: Option<f64>,
    pub per_category: Vec<CategoryDelta>,
    pub per_suite: Vec<SuiteDelta>,
}

pub fn compare(current: &TaxonomyReport, previous: &TaxonomyReport) -> RunComparison {
    let per_category = FailureCategory::all()
        .into_iter()
        .map(|c| CategoryDelta {
            category: c,
            previous: previous.category_count(c),
            current: current.category_count(c),
            count_delta: current.category_count(c) as i64 - previous.category_count(c) as i64,
            share_delta_pp: (current.category_share(c) - previous.category_share(c)) * 100.0,
        })
        .collect();
    let mut suites: Vec<String> = current.per_suite.keys().cloned().collect();
    for k in previous.per_suite.keys() {
        if !suites.contains(k) {
            suites.push(k.clone());
        }
    }
    suites.sort();
    let failures_of = |rep: &TaxonomyReport, suite: &str| {
        rep.per_suite
            .get(suite)
            .map(|st| st.failures_by_category.iter().sum())
            .unwrap_or(0)
    };
    let per_suite = suites
        .into_iter()
        .map(|suite| {
            let prev_acc = previous.per_suite.get(&suite).and_then(|s| s.accuracy());
            let cur_acc = current.per_suite.get(&suite).and_then(|s| s.accuracy());
            SuiteDelta {
                previous_failures: failures_of(previous, &suite),
                current_failures: failures_of(current, &suite),
                accuracy_delta_pp: match (cur_acc, prev_acc) {
                    (Some(c), Some(p)) => Some((c - p) * 100.0),
                    _ => None,
                },
                suite,
                previous_accuracy: prev_acc,
                current_accuracy: cur_acc,
            }
        })
        .collect();
    RunComparison {
        previous_total: previous.total,
        current_total: current.total,
        accuracy_delta_pp: match (current.accuracy(), previous.accuracy()) {
            (Some(c), Some(p)) => Some((c - p) * 100.0),
            _ => None,
        },
        per_category,
        per_suite,
    }
}

pub fn compare_records(
    current: &[BenchRecord],
    previous: &[BenchRecord],
    cfg: &ClassifyConfig,
) -> RunComparison {
    compare(&analyze(current, cfg), &analyze(previous, cfg))
}

impl RunComparison {
    pub fn to_markdown(&self) -> String {
        let mut s = String::from("# Run comparison (current vs previous)\n\n");
        s.push_str(&format!(
            "- Records: {} -> {}\n- Accuracy delta: {}\n\n",
            self.previous_total,
            self.current_total,
            self.accuracy_delta_pp
                .map(|d| format!("{d:+.1} pp"))
                .unwrap_or_else(|| "n/a".into())
        ));
        s.push_str("## Category deltas\n\n| Category | Previous | Current | Delta | Share delta |\n|---|---:|---:|---:|---:|\n");
        for d in &self.per_category {
            s.push_str(&format!(
                "| {} | {} | {} | {:+} | {:+.1} pp |\n",
                d.category.as_str(),
                d.previous,
                d.current,
                d.count_delta,
                d.share_delta_pp
            ));
        }
        s.push_str("\n## Suite deltas\n\n| Suite | Prev acc | Cur acc | Delta | Failures prev -> cur |\n|---|---:|---:|---:|---:|\n");
        for d in &self.per_suite {
            s.push_str(&format!(
                "| {} | {} | {} | {} | {} -> {} |\n",
                d.suite.replace('|', "\\|"),
                pct(d.previous_accuracy),
                pct(d.current_accuracy),
                d.accuracy_delta_pp
                    .map(|v| format!("{v:+.1} pp"))
                    .unwrap_or_else(|| "n/a".into()),
                d.previous_failures,
                d.current_failures
            ));
        }
        s
    }
    pub fn to_plain(&self) -> String {
        let mut s = format!(
            "records {} -> {}; accuracy delta {}\n",
            self.previous_total,
            self.current_total,
            self.accuracy_delta_pp
                .map(|d| format!("{d:+.1} pp"))
                .unwrap_or_else(|| "n/a".into())
        );
        for d in &self.per_category {
            s.push_str(&format!(
                "category {}: {} -> {} ({:+}, share {:+.1} pp)\n",
                d.category.as_str(),
                d.previous,
                d.current,
                d.count_delta,
                d.share_delta_pp
            ));
        }
        for d in &self.per_suite {
            s.push_str(&format!(
                "suite {}: accuracy {} -> {} ({}), failures {} -> {}\n",
                d.suite,
                pct(d.previous_accuracy),
                pct(d.current_accuracy),
                d.accuracy_delta_pp
                    .map(|v| format!("{v:+.1} pp"))
                    .unwrap_or_else(|| "n/a".into()),
                d.previous_failures,
                d.current_failures
            ));
        }
        s
    }
}

// ---------------------------------------------------------- recommendations

#[derive(Clone, Debug)]
pub struct Recommendation {
    pub category: FailureCategory,
    pub failures: usize,
    pub share_of_failures: f64,
    /// Next mechanism to build/strengthen for this category.
    pub mechanism: &'static str,
    pub rationale: &'static str,
}

fn mechanism_for(c: FailureCategory) -> (&'static str, &'static str) {
    use FailureCategory::*;
    match c {
        Parse => (
            "constrained output / parser-repair pass before scoring",
            "empty or unparseable outputs waste otherwise-solvable items",
        ),
        MissingKnowledge => (
            "knowledge-coverage ingestion for the missing topics + retrieval grounding",
            "the facts are absent, not misreasoned; add sources, then re-measure coverage",
        ),
        Reasoning => (
            "reasoning-core loop budget / self-consistency on multi-step items",
            "residual failures need deeper latent reasoning, not more facts",
        ),
        Arithmetic => (
            "calculator grounding with verification gate on numeric answers",
            "numeric slips are mechanically checkable and correctable",
        ),
        Format => (
            "answer-format normalisation / constrained short-answer decoding",
            "the right answer is present but wrapped wrongly for the scorer",
        ),
        Retrieval => (
            "multi-hop retrieval + corpus index quality (chunking, coverage)",
            "relevant context exists or should exist but is not being surfaced",
        ),
        Code => (
            "code execution verification loop (run, observe, repair)",
            "code failures are only visible by executing, not by inspection",
        ),
        Timeout => (
            "latency governor: lower preset / cache / early-exit on slow items",
            "items that time out score zero regardless of capability",
        ),
    }
}

/// Recommendations for categories with at least one failure, ranked
/// by failure mass (count desc, category order as tiebreak).
pub fn recommendations(report: &TaxonomyReport) -> Vec<Recommendation> {
    let mut recs: Vec<Recommendation> = FailureCategory::all()
        .into_iter()
        .filter(|c| report.category_count(*c) > 0)
        .map(|c| {
            let (mechanism, rationale) = mechanism_for(c);
            Recommendation {
                category: c,
                failures: report.category_count(c),
                share_of_failures: report.category_share(c),
                mechanism,
                rationale,
            }
        })
        .collect();
    recs.sort_by(|a, b| {
        b.failures
            .cmp(&a.failures)
            .then(a.category.index().cmp(&b.category.index()))
    });
    recs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(suite: &str, q: &str, expected: &str, predicted: &str) -> BenchRecord {
        BenchRecord::new(suite, q, expected, predicted)
    }

    #[test]
    fn jsonl_tolerant_aliases_and_skips() {
        let text = concat!(
            "{\"suite\":\"gsm8k\",\"question\":\"2+3?\",\"expected\":\"5\",\"predicted\":\"6\",\"correct\":false,\"latency_ms\":120,\"mechanism\":\"pseudo\"}\n",
            "\n",
            "not json at all\n",
            "{\"family\":\"trivia\",\"prompt\":\"Capital of France?\",\"answer\":\"Paris\",\"output\":\"Paris\"}\n",
            "{\"suite\":\"x\",\"question\":\"q\",\"expected\":42,\"predicted\":\"42\",\"passed\":\"yes\",\"duration_ms\":\"35ms\"}\n",
        );
        let out = parse_jsonl(text);
        assert_eq!(out.records.len(), 3);
        assert_eq!(out.skipped.len(), 1);
        assert_eq!(out.skipped[0].line, 3);
        assert_eq!(out.records[0].correct, Some(false));
        assert_eq!(out.records[1].suite, "trivia");
        assert_eq!(out.records[1].correct, Some(true)); // derived
        assert_eq!(out.records[2].expected, "42");
        assert_eq!(out.records[2].latency_ms, Some(35.0));
    }

    #[test]
    fn json_array_and_auto_detection() {
        let out = parse_auto(
            "[{\"suite\":\"a\",\"question\":\"q\",\"expected\":\"1\",\"predicted\":\"2\"}]",
        );
        assert_eq!(out.records.len(), 1);
        assert_eq!(out.records[0].correct, Some(false));
    }

    #[test]
    fn csv_quoted_header_and_tsv() {
        let csv = "suite,question,expected,predicted,correct,latency_ms,mechanism\n\
                   gsm8k,\"What is 1,000 + 2?\",1002,\"1,003\",false,50,pseudo\n\
                   trivia,Capital?,Paris,\"The answer is Paris.\",false,20,pseudo\n";
        let out = parse_csv(csv);
        assert_eq!(out.records.len(), 2, "{:?}", out.skipped);
        assert_eq!(out.records[0].question, "What is 1,000 + 2?");
        assert_eq!(out.records[0].predicted, "1,003");
        let tsv = "suite\tquestion\texpected\tpredicted\nmath\t2+2?\t4\t5\n";
        let out = parse_auto(tsv);
        assert_eq!(out.records.len(), 1);
        assert_eq!(out.records[0].correct, Some(false));
        // Headerless, assumed column order.
        let bare = parse_csv("math,2+2?,4,4,true,10,pseudo\n");
        assert_eq!(bare.records.len(), 1);
        assert_eq!(bare.records[0].correct, Some(true));
    }

    #[test]
    fn classify_each_category() {
        let cfg = ClassifyConfig::default();
        let cases: Vec<(BenchRecord, FailureCategory)> = vec![
            (rec("math", "2+2?", "4", ""), FailureCategory::Parse),
            (
                rec("tool_call", "call", "{\"a\":1}", "not json"),
                FailureCategory::Parse,
            ),
            (
                rec("trivia", "Who wrote Hamlet?", "Shakespeare", "I don't know"),
                FailureCategory::MissingKnowledge,
            ),
            (
                rec(
                    "logic",
                    "If all A are B and some B are C, are some A C?",
                    "not necessarily",
                    "yes definitely",
                ),
                FailureCategory::Reasoning,
            ),
            (
                rec("gsm8k", "How many apples, 3+4?", "7", "8"),
                FailureCategory::Arithmetic,
            ),
            (
                rec(
                    "trivia",
                    "Capital of France?",
                    "Paris",
                    "The answer is Paris.",
                ),
                FailureCategory::Format,
            ),
            (
                rec("mcq", "Pick one", "B", "B because it fits"),
                FailureCategory::Format,
            ),
            (
                rec("humaneval", "write f", "def f(): ...", "def f(): pass"),
                FailureCategory::Code,
            ),
        ];
        for (r, want) in &cases {
            assert_eq!(classify(r, &cfg), Some(*want), "{r:?}");
        }
        // Retrieval via mechanism and via missing-context text.
        let mut r = rec("qa", "According to the passage, when?", "1900", "unknown");
        r.mechanism = Some("retrieval-rag".into());
        assert_eq!(classify(&r, &cfg), Some(FailureCategory::Retrieval));
        let r = rec("qa", "When?", "1900", "No relevant results found");
        assert_eq!(classify(&r, &cfg), Some(FailureCategory::Retrieval));
        // Timeout via flag and via latency cap; correct beats timeout.
        let mut r = rec("math", "2+2?", "4", "5");
        r.timed_out = true;
        assert_eq!(classify(&r, &cfg), Some(FailureCategory::Timeout));
        let mut r = rec("math", "2+2?", "4", "5");
        r.latency_ms = Some(60_000.0);
        assert_eq!(classify(&r, &cfg), Some(FailureCategory::Timeout));
        let mut r = rec("math", "2+2?", "4", "4");
        r.latency_ms = Some(60_000.0);
        assert_eq!(classify(&r, &cfg), None);
        // Arithmetic precedence over missing-knowledge on numeric items,
        // and a wrong year on a factual item is NOT arithmetic.
        let r = rec("trivia", "What year did it happen?", "1969", "1970");
        assert_eq!(classify(&r, &cfg), Some(FailureCategory::MissingKnowledge));
    }

    fn fixture() -> Vec<BenchRecord> {
        let mut v = vec![
            rec("gsm8k", "3+4?", "7", "7"),
            rec("gsm8k", "5+5?", "10", "11"),
            rec("gsm8k", "6+6?", "12", "13"),
            rec(
                "trivia",
                "Capital of France?",
                "Paris",
                "The answer is Paris.",
            ),
            rec("trivia", "Who wrote Hamlet?", "Shakespeare", "I don't know"),
            rec("humaneval", "write f", "x", "y"),
            rec("logic", "syllogism", "no", "yes"),
        ];
        let mut slow = rec("gsm8k", "9+9?", "18", "17");
        slow.latency_ms = Some(45_000.0);
        v.push(slow);
        for r in &mut v {
            r.mechanism = Some("pseudo-ai".into());
            if r.latency_ms.is_none() {
                r.latency_ms = Some(100.0);
            }
        }
        v
    }

    #[test]
    fn analyze_reports_and_recommendations() {
        let report = analyze(&fixture(), &ClassifyConfig::default());
        assert_eq!(report.total, 8);
        assert_eq!(report.correct, 1);
        assert_eq!(report.incorrect, 7);
        assert_eq!(report.accuracy(), Some(0.125));
        assert_eq!(report.category_count(FailureCategory::Arithmetic), 2);
        assert_eq!(report.category_count(FailureCategory::Format), 1);
        assert_eq!(report.category_count(FailureCategory::Timeout), 1);
        assert_eq!(report.per_suite["gsm8k"].total, 4);
        assert_eq!(report.per_suite["gsm8k"].family_score().scored, 4);
        assert_eq!(report.latency_max_ms, Some(45_000.0));
        let recs = recommendations(&report);
        assert_eq!(recs[0].category, FailureCategory::Arithmetic);
        assert_eq!(recs[0].failures, 2);
        assert!(recs[0].mechanism.contains("calculator"));
        let md = report.to_markdown();
        assert!(md.contains("| arithmetic | 2 |"), "{md}");
        assert!(md.contains("## Per suite"));
        assert!(report.to_plain().contains("category arithmetic: 2"));
        eprintln!(
            "taxonomy fixture: acc={:?} failures={} top={} ({})",
            report.accuracy(),
            report.failures.len(),
            recs[0].category.as_str(),
            recs[0].failures
        );
    }

    #[test]
    fn comparison_deltas() {
        let previous = fixture();
        // Current run: arithmetic fixed (both now correct), trivia same.
        let mut current = fixture();
        current[1].predicted = "10".into();
        current[1].correct = Some(true);
        current[2].predicted = "12".into();
        current[2].correct = Some(true);
        let cmp = compare_records(&current, &previous, &ClassifyConfig::default());
        let arith = cmp
            .per_category
            .iter()
            .find(|d| d.category == FailureCategory::Arithmetic)
            .unwrap();
        assert_eq!(
            (arith.previous, arith.current, arith.count_delta),
            (2, 0, -2)
        );
        assert_eq!(cmp.accuracy_delta_pp, Some(25.0));
        let gsm = cmp.per_suite.iter().find(|d| d.suite == "gsm8k").unwrap();
        assert_eq!(gsm.previous_failures, 3); // 2 arithmetic + 1 timeout
        assert_eq!(gsm.current_failures, 1);
        assert!(cmp.to_markdown().contains("| arithmetic | 2 | 0 | -2 |"));
        assert!(cmp.to_plain().contains("category arithmetic: 2 -> 0 (-2"));
        eprintln!("comparison accuracy delta: {:?} pp", cmp.accuracy_delta_pp);
    }

    #[test]
    fn eval_adapter_and_jsonl_round_trip() {
        let task = EvalTask {
            id: "t1".into(),
            family: "math".into(),
            prompt: "2+2?".into(),
            answer: "4".into(),
            answer_json: None,
        };
        let pred = Prediction::tiered("5".into(), "pseudo", "chimera");
        let r = record_from_eval(&task, &pred, None, Some(12.0));
        assert_eq!(r.suite, "math");
        assert_eq!(r.correct, Some(false));
        assert_eq!(r.mechanism.as_deref(), Some("chimera"));
        let back = parse_jsonl(&to_jsonl(&[r.clone()]));
        assert_eq!(back.records, vec![r]);
    }

    #[test]
    fn numbers_extraction() {
        assert_eq!(
            extract_numbers("1,003 and -2.5 or 50%"),
            vec![1003.0, -2.5, 50.0]
        );
        assert!(extract_numbers("no numbers").is_empty());
    }
    #[test]
    fn nan_and_inf_latency_no_panic_and_excluded() {
        let mut records = vec![
            rec("s", "q1", "5", "6"),
            rec("s", "q2", "5", "6"),
            rec("s", "q3", "5", "6"),
            rec("s", "q4", "5", "5"),
        ];
        records[0].latency_ms = Some(f64::NAN);
        records[1].latency_ms = Some(f64::INFINITY);
        records[2].latency_ms = Some(-50.0);
        records[3].latency_ms = Some(120.0);
        records[3].correct = Some(true);
        let report = analyze(&records, &ClassifyConfig::default());
        assert_eq!(report.latency_count, 1);
        assert_eq!(report.latency_mean_ms, Some(120.0));
        assert_eq!(report.latency_max_ms, Some(120.0));
        assert_eq!(report.latency_p95_ms, Some(120.0));
        // NaN latency alone: no timeout classification, no panic.
        let mut r = rec("s", "q", "5", "6");
        r.latency_ms = Some(f64::NAN);
        assert_ne!(
            classify(&r, &ClassifyConfig::default()),
            Some(FailureCategory::Timeout)
        );
        // JSON number latency that overflows to inf is dropped.
        let out = parse_jsonl(
            "{\"suite\":\"s\",\"question\":\"q\",\"expected\":\"5\",\"predicted\":\"6\",\"latency_ms\":1e999}\n",
        );
        if let Some(first) = out.records.first() {
            assert!(first.latency_ms.map(|x| x.is_finite()).unwrap_or(true));
        }
        let _ = report.to_markdown();
        let _ = report.to_plain();
    }

    #[test]
    fn parse_file_size_cap() {
        let dir = std::env::temp_dir().join(format!(
            "keimkern-errtax-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let small = dir.join("small.jsonl");
        std::fs::write(
            &small,
            "{\"suite\":\"s\",\"question\":\"q\",\"expected\":\"5\",\"predicted\":\"5\"}\n",
        )
        .unwrap();
        assert_eq!(parse_file(&small).unwrap().records.len(), 1);
        // Sparse oversized file: rejected by size, not loaded.
        let big = dir.join("big.jsonl");
        let f = std::fs::File::create(&big).unwrap();
        f.set_len(MAX_PARSE_FILE_BYTES + 1).unwrap();
        drop(f);
        let err = parse_file(&big).unwrap_err();
        assert!(err.contains("cap"), "err={err}");
        assert!(parse_file(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

}
