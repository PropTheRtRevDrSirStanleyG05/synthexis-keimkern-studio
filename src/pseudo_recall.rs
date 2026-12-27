//! Pseudo-AI recall (Stanley, 2026-12-27): after escalation, Tier 2
//! (No-Auth/BYOK APIs) and Tier 3 (local GGUF) may call back into
//! Tier 1 mid-answer instead of only being verified/finalized after
//! the fact. The escalated tier requests an exact calculation,
//! retrieval, code verification, memory recall, structured solve, or
//! another Tier 1 mechanism; the harness runs it locally (Tier 1 +
//! shared Chimera brain bottleneck), returns the verified result (or
//! an honest decline), and the escalated tier continues.
//!
//! Bounds: at most [`MAX_RECALLS`] recall attempts per answer,
//! duplicate requests rejected without re-executing, malformed
//! requests count against the cap, query/result sizes capped.
//! Privacy: `memory` recalls (and any private-mechanism result) are
//! refused unless the caller explicitly allows private context —
//! for Tier 2 that is the existing `send_context` opt-in, because
//! recall requests and results are sent back to the provider.

use serde_json::{json, Value};

pub const MAX_RECALLS: usize = 4;
pub const MAX_RECALL_QUERY_CHARS: usize = 2_000;
pub const MAX_RECALL_RESULT_CHARS: usize = 8_000;
pub const MARKER_OPEN: &str = "[[PSEUDO_RECALL";
pub const MARKER_CLOSE: &str = "]]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallKind {
    Calculate,
    Retrieve,
    CodeVerify,
    Memory,
    Structured,
    General,
}
impl RecallKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "calculate" | "calc" | "math" => Some(Self::Calculate),
            "retrieve" | "retrieval" | "search" => Some(Self::Retrieve),
            "code_verify" | "code-verify" | "verify_code" => Some(Self::CodeVerify),
            "memory" | "recall_memory" => Some(Self::Memory),
            "structured" => Some(Self::Structured),
            "general" | "pseudo" | "answer" => Some(Self::General),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Calculate => "calculate",
            Self::Retrieve => "retrieve",
            Self::CodeVerify => "code_verify",
            Self::Memory => "memory",
            Self::Structured => "structured",
            Self::General => "general",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecallRequest {
    pub kind: RecallKind,
    pub query: String,
}
impl RecallRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.query.trim().is_empty() {
            return Err("pseudo_recall query is empty".into());
        }
        if self.query.chars().count() > MAX_RECALL_QUERY_CHARS {
            return Err(format!(
                "pseudo_recall query over {MAX_RECALL_QUERY_CHARS} chars"
            ));
        }
        Ok(())
    }
    fn dedupe_key(&self) -> String {
        format!(
            "{}:{}",
            self.kind.name(),
            self.query.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase()
        )
    }
    /// Parse OpenAI tool-call arguments (JSON string or object).
    pub fn from_tool_args(args: &Value) -> Result<Self, String> {
        let obj = match args {
            Value::String(s) => serde_json::from_str::<Value>(s)
                .map_err(|e| format!("pseudo_recall arguments are not JSON: {e}"))?,
            other => other.clone(),
        };
        let kind_raw = obj.get("kind").and_then(Value::as_str).unwrap_or("general");
        let kind = RecallKind::parse(kind_raw)
            .ok_or_else(|| format!("unknown pseudo_recall kind {kind_raw:?}"))?;
        let query = obj
            .get("query")
            .and_then(Value::as_str)
            .ok_or("pseudo_recall needs a string query")?
            .to_string();
        let req = Self { kind, query };
        req.validate()?;
        Ok(req)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallStatus {
    Answered,
    Declined,
    Rejected,
}
impl RecallStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Answered => "answered",
            Self::Declined => "declined",
            Self::Rejected => "rejected",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RecallOutcome {
    pub kind: RecallKind,
    pub query: String,
    pub status: RecallStatus,
    pub text: String,
    pub mechanism: String,
    pub confidence: Option<f32>,
    /// True when the result came from private/local memory; such
    /// results must never be sent to a Tier 2 provider unless the
    /// user explicitly enabled context sharing.
    pub private: bool,
}
impl RecallOutcome {
    pub fn answered(req: &RecallRequest, text: String, mechanism: String, confidence: f32, private: bool) -> Self {
        Self {
            kind: req.kind,
            query: req.query.clone(),
            status: RecallStatus::Answered,
            text: cap_chars(&text, MAX_RECALL_RESULT_CHARS),
            mechanism,
            confidence: Some(confidence),
            private,
        }
    }
    pub fn declined(req: &RecallRequest, mechanism: &str) -> Self {
        Self {
            kind: req.kind,
            query: req.query.clone(),
            status: RecallStatus::Declined,
            text: "Tier 1 Pseudo-AI declined: no exact/verified result for this sub-query. Continue without inventing one.".into(),
            mechanism: mechanism.into(),
            confidence: None,
            private: false,
        }
    }
    pub fn rejected(kind: RecallKind, query: String, reason: String) -> Self {
        Self {
            kind,
            query,
            status: RecallStatus::Rejected,
            text: reason,
            mechanism: "pseudo-recall-guard".into(),
            confidence: None,
            private: false,
        }
    }
    /// Text handed back to the escalated tier.
    pub fn to_model_text(&self) -> String {
        format!(
            "[pseudo_recall {} kind={} mechanism={}{}] {}",
            self.status.name(),
            self.kind.name(),
            self.mechanism,
            self.confidence.map(|c| format!(" confidence={c:.3}")).unwrap_or_default(),
            self.text
        )
    }
    pub fn to_meta(&self) -> Value {
        json!({
            "kind": self.kind.name(),
            "query": cap_chars(&self.query, 200),
            "status": self.status.name(),
            "mechanism": self.mechanism,
            "confidence": self.confidence,
            "private": self.private,
        })
    }
}

pub fn cap_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        s.chars().take(max).collect()
    }
}

/// Per-answer recall ledger: cap + dedupe + attribution.
#[derive(Clone, Debug, Default)]
pub struct RecallLedger {
    pub outcomes: Vec<RecallOutcome>,
    seen: Vec<String>,
}
impl RecallLedger {
    pub fn attempts(&self) -> usize {
        self.outcomes.len()
    }
    pub fn answered(&self) -> usize {
        self.outcomes.iter().filter(|o| o.status == RecallStatus::Answered).count()
    }
    pub fn exhausted(&self) -> bool {
        self.outcomes.len() >= MAX_RECALLS
    }
    fn record(&mut self, outcome: RecallOutcome) -> RecallOutcome {
        self.outcomes.push(outcome.clone());
        outcome
    }
    /// Record a malformed/unknown request; counts against the cap so
    /// a model emitting garbage markers cannot loop forever.
    pub fn record_malformed(&mut self, reason: String) -> RecallOutcome {
        if self.exhausted() {
            return RecallOutcome::rejected(
                RecallKind::General,
                String::new(),
                format!("pseudo_recall limit reached ({MAX_RECALLS} per answer); answer without further recalls."),
            );
        }
        self.record(RecallOutcome::rejected(RecallKind::General, String::new(), reason))
    }
    /// Execute one recall through `executor`, enforcing cap, dedupe,
    /// and the private-memory gate before the executor ever runs.
    pub fn attempt<F: FnMut(&RecallRequest) -> RecallOutcome>(
        &mut self,
        req: &RecallRequest,
        allow_private: bool,
        mut executor: F,
    ) -> RecallOutcome {
        if self.exhausted() {
            return RecallOutcome::rejected(
                req.kind,
                req.query.clone(),
                format!("pseudo_recall limit reached ({MAX_RECALLS} per answer); answer without further recalls."),
            );
        }
        if let Err(e) = req.validate() {
            return self.record(RecallOutcome::rejected(req.kind, req.query.clone(), e));
        }
        if req.kind == RecallKind::Memory && !allow_private {
            return self.record(RecallOutcome::rejected(
                req.kind,
                req.query.clone(),
                "private memory recall refused: context sharing is not enabled, so private memory is never sent to the escalated tier/provider.".into(),
            ));
        }
        let key = req.dedupe_key();
        if self.seen.contains(&key) {
            return self.record(RecallOutcome::rejected(
                req.kind,
                req.query.clone(),
                "duplicate pseudo_recall request rejected (loop prevention); use the earlier result.".into(),
            ));
        }
        self.seen.push(key);
        let outcome = executor(req);
        // Defense in depth: an executor must not leak a private
        // result into a no-private context even if it mislabels kind.
        let outcome = if outcome.private && !allow_private {
            RecallOutcome::rejected(
                req.kind,
                req.query.clone(),
                "private Tier 1 result withheld: context sharing is not enabled.".into(),
            )
        } else {
            outcome
        };
        self.record(outcome)
    }
    pub fn to_meta(&self) -> Value {
        json!({
            "attempts": self.attempts(),
            "answered": self.answered(),
            "limit": MAX_RECALLS,
            "recalls": self.outcomes.iter().map(RecallOutcome::to_meta).collect::<Vec<_>>(),
        })
    }
    pub fn attribution(&self) -> String {
        if self.outcomes.is_empty() {
            return "pseudo_recall=0".into();
        }
        let parts: Vec<String> = self
            .outcomes
            .iter()
            .map(|o| format!("{}:{}:{}", o.kind.name(), o.status.name(), o.mechanism))
            .collect();
        format!("pseudo_recall={} [{}]", self.outcomes.len(), parts.join(","))
    }
}

/// OpenAI function-tool definition offered to Tier 2 providers.
pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "pseudo_recall",
            "description": "Call back into the local Tier 1 Pseudo-AI (exact calculation, retrieval, code verification, structured solving, memory when permitted) mid-answer. Returns a verified result or an honest decline. At most 4 calls per answer; duplicates are rejected.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["calculate", "retrieve", "code_verify", "memory", "structured", "general"]},
                    "query": {"type": "string", "description": "Self-contained sub-query for Tier 1."}
                },
                "required": ["kind", "query"],
                "additionalProperties": false
            }
        }
    })
}

/// Instruction given to escalated tiers. `tool_calls` true when the
/// provider is offered the OpenAI tool; the text marker is always
/// available as fallback (and is the GGUF protocol).
pub fn instruction(tool_calls: bool) -> String {
    let how = if tool_calls {
        "call the pseudo_recall function tool, or emit exactly one marker line: [[PSEUDO_RECALL {\"kind\":\"calculate\",\"query\":\"...\"}]] and stop"
    } else {
        "emit exactly one marker line: [[PSEUDO_RECALL {\"kind\":\"calculate\",\"query\":\"...\"}]] and stop generating after it"
    };
    format!(
        "You are the escalated tier of Orion-Synthexis. Tier 1 Pseudo-AI already declined the whole request, but you may recall it mid-answer for exact sub-tasks: to do so, {how}. Kinds: calculate (exact math/units/dates), retrieve (local knowledge), code_verify (lint/verify code in query), structured (multiple-choice/classification/word-problem shapes), memory (only when permitted), general. The harness runs Tier 1 locally and returns a verified result or an honest decline; then continue your answer using it. At most {MAX_RECALLS} recalls per answer, no duplicates. Never invent a recall result, and never emit the marker in your final answer text."
    )
}

#[derive(Debug, PartialEq)]
pub enum MarkerParse {
    None,
    Request { prefix: String, request: RecallRequest },
    Malformed { prefix: String, reason: String },
}

/// Find the first recall marker. Anything after the marker is
/// discarded by callers (the model was told to stop there).
pub fn parse_marker(text: &str) -> MarkerParse {
    let Some(start) = text.find(MARKER_OPEN) else {
        return MarkerParse::None;
    };
    let prefix = text[..start].to_string();
    let rest = &text[start + MARKER_OPEN.len()..];
    let Some(end) = rest.find(MARKER_CLOSE) else {
        return MarkerParse::Malformed {
            prefix,
            reason: "unterminated pseudo_recall marker".into(),
        };
    };
    let inner = rest[..end].trim();
    let value: Value = match serde_json::from_str(inner) {
        Ok(v) => v,
        Err(e) => {
            return MarkerParse::Malformed {
                prefix,
                reason: format!("pseudo_recall marker is not valid JSON: {e}"),
            }
        }
    };
    match RecallRequest::from_tool_args(&value) {
        Ok(request) => MarkerParse::Request { prefix, request },
        Err(reason) => MarkerParse::Malformed { prefix, reason },
    }
}

/// Strip any marker (and everything after it) from final text.
pub fn strip_marker(text: &str) -> String {
    match text.find(MARKER_OPEN) {
        Some(start) => text[..start].trim_end().to_string(),
        None => text.to_string(),
    }
}

/// GGUF-style segment loop: `initial` is the first generated
/// segment; while it (or a continuation) ends in a recall marker,
/// execute the recall and ask `continue_fn(prefix, outcome)` for
/// the next segment. Bounded by the ledger cap; malformed markers
/// get one correction continuation each, also capped.
pub fn run_marker_segments<E, C>(
    initial: String,
    ledger: &mut RecallLedger,
    allow_private: bool,
    mut executor: E,
    mut continue_fn: C,
) -> Result<String, String>
where
    E: FnMut(&RecallRequest) -> RecallOutcome,
    C: FnMut(&str, &RecallOutcome) -> Result<String, String>,
{
    let mut prefix = String::new();
    let mut segment = initial;
    loop {
        match parse_marker(&segment) {
            MarkerParse::None => {
                prefix.push_str(&segment);
                return Ok(prefix);
            }
            MarkerParse::Request { prefix: seg_prefix, request } => {
                prefix.push_str(&seg_prefix);
                if ledger.exhausted() {
                    // Record nothing more; final text is the prefix.
                    return Ok(prefix.trim_end().to_string());
                }
                let outcome = ledger.attempt(&request, allow_private, &mut executor);
                segment = continue_fn(&prefix, &outcome)?;
            }
            MarkerParse::Malformed { prefix: seg_prefix, reason } => {
                prefix.push_str(&seg_prefix);
                if ledger.exhausted() {
                    return Ok(prefix.trim_end().to_string());
                }
                let outcome = ledger.record_malformed(format!(
                    "malformed pseudo_recall request rejected: {reason}. Emit exactly [[PSEUDO_RECALL {{\"kind\":\"calculate\",\"query\":\"...\"}}]] or answer without recall."
                ));
                segment = continue_fn(&prefix, &outcome)?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn answered_executor(req: &RecallRequest) -> RecallOutcome {
        RecallOutcome::answered(req, "42".into(), "exact-math".into(), 1.0, false)
    }

    #[test]
    fn marker_parse_valid_malformed_and_strip() {
        let text = "Working…\n[[PSEUDO_RECALL {\"kind\":\"calculate\",\"query\":\"6*7\"}]]\ntrailing guess";
        match parse_marker(text) {
            MarkerParse::Request { prefix, request } => {
                assert!(prefix.starts_with("Working"));
                assert_eq!(request.kind, RecallKind::Calculate);
                assert_eq!(request.query, "6*7");
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(parse_marker("[[PSEUDO_RECALL {nope}]]"), MarkerParse::Malformed { .. }));
        assert!(matches!(parse_marker("[[PSEUDO_RECALL {\"kind\":\"bogus\",\"query\":\"x\"}]]"), MarkerParse::Malformed { .. }));
        assert!(matches!(parse_marker("plain answer"), MarkerParse::None));
        assert_eq!(strip_marker(text), "Working…");
    }

    #[test]
    fn ledger_caps_dedupes_and_gates_private_memory() {
        let mut ledger = RecallLedger::default();
        let calls = RefCell::new(0);
        let mut exec = |req: &RecallRequest| {
            *calls.borrow_mut() += 1;
            answered_executor(req)
        };
        let req = RecallRequest { kind: RecallKind::Calculate, query: "6*7".into() };
        assert_eq!(ledger.attempt(&req, false, &mut exec).status, RecallStatus::Answered);
        // Duplicate (whitespace/case variant) rejected, not re-executed.
        let dup = RecallRequest { kind: RecallKind::Calculate, query: " 6*7 ".into() };
        assert_eq!(ledger.attempt(&dup, false, &mut exec).status, RecallStatus::Rejected);
        assert_eq!(*calls.borrow(), 1);
        // Memory refused without private permission, executor untouched.
        let mem = RecallRequest { kind: RecallKind::Memory, query: "my address".into() };
        let out = ledger.attempt(&mem, false, &mut exec);
        assert_eq!(out.status, RecallStatus::Rejected);
        assert!(out.text.contains("private memory"));
        assert_eq!(*calls.borrow(), 1);
        // Private result withheld even if executor mislabels kind.
        let leaky = RecallRequest { kind: RecallKind::General, query: "secret".into() };
        let out = ledger.attempt(&leaky, false, |r| {
            RecallOutcome::answered(r, "secret".into(), "teacher".into(), 0.9, true)
        });
        assert_eq!(out.status, RecallStatus::Rejected);
        assert!(!out.text.contains("secret\""));
        // Cap: attempts exhausted -> rejected without recording growth.
        assert!(ledger.exhausted());
        let before = ledger.attempts();
        let out = ledger.attempt(&RecallRequest { kind: RecallKind::General, query: "more".into() }, true, &mut exec);
        assert_eq!(out.status, RecallStatus::Rejected);
        assert_eq!(ledger.attempts(), before);
    }

    #[test]
    fn marker_segments_fake_gguf_continues_and_caps() {
        // Fake GGUF: first segment asks, continuation uses result.
        let mut ledger = RecallLedger::default();
        let segments = RefCell::new(vec![
            "The answer is 42.".to_string(),
        ]);
        let final_text = run_marker_segments(
            "Computing.\n[[PSEUDO_RECALL {\"kind\":\"calculate\",\"query\":\"6*7\"}]]".into(),
            &mut ledger,
            true,
            answered_executor,
            |prefix, outcome| {
                assert!(prefix.contains("Computing"));
                assert_eq!(outcome.text, "42");
                Ok(segments.borrow_mut().remove(0))
            },
        )
        .unwrap();
        assert!(final_text.contains("Computing."));
        assert!(final_text.contains("42"));
        assert!(!final_text.contains("PSEUDO_RECALL"));
        assert_eq!(ledger.answered(), 1);

        // A model that keeps asking (unique queries) is capped.
        let mut ledger = RecallLedger::default();
        let n = RefCell::new(0);
        let final_text = run_marker_segments(
            "[[PSEUDO_RECALL {\"kind\":\"general\",\"query\":\"q0\"}]]".into(),
            &mut ledger,
            true,
            answered_executor,
            |_prefix, _outcome| {
                let mut n = n.borrow_mut();
                *n += 1;
                Ok(format!("[[PSEUDO_RECALL {{\"kind\":\"general\",\"query\":\"q{}\"}}]]", *n))
            },
        )
        .unwrap();
        assert_eq!(ledger.attempts(), MAX_RECALLS);
        assert!(!final_text.contains("PSEUDO_RECALL"));
    }

    #[test]
    fn malformed_marker_gets_correction_then_answer() {
        let mut ledger = RecallLedger::default();
        let final_text = run_marker_segments(
            "[[PSEUDO_RECALL {bad json}]]".into(),
            &mut ledger,
            true,
            answered_executor,
            |_prefix, outcome| {
                assert_eq!(outcome.status, RecallStatus::Rejected);
                Ok("Final answer without recall.".into())
            },
        )
        .unwrap();
        assert_eq!(final_text, "Final answer without recall.");
        assert_eq!(ledger.attempts(), 1);
    }
}
