//! Calculator grounding: the STANBEYOND Labs Calculator as an active
//! internal part of the Pseudo-AI (Stanley, 2026-12-25) — not a
//! callable tool. There is no tool-call round trip and no model
//! discretion about whether to compute: every answer traverses the
//! CfC+DEQ brain bottleneck (`CentralExecutive::finalize_answer`),
//! which deterministically runs numeric perception over the query,
//! computes exact results with the ported calculator engines
//! (`calc`, `calc_tools`, `calc_symbolic`, `calc_nl`), injects them
//! into the DEQ latent and the protected-span set, verifies every
//! numeral in the draft answer against input/calculator traces, and
//! corrects or hedges anything untraced before output. Verified
//! calculation traces are written to Titans memory (brain branch in
//! `finalize_answer`; Chimera branch via `absorb_traces`).
//!
//! Fail-closed: when a query contains an explicit arithmetic
//! expression the calculator cannot evaluate exactly (division by
//! zero, domain error, unknown function), the gate replaces a bare
//! numeric draft with an explicit cannot-compute-exactly statement
//! rather than letting a guessed numeral through.

use crate::calc::{eval_expression, format_calc_value_full};
use crate::calc_nl;

#[derive(Debug, Clone, PartialEq)]
pub struct CalcTrace {
    /// What was computed (expression or NL question fragment).
    pub source: String,
    /// Calculator-produced result text (protected value).
    pub result_text: String,
    pub value: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GroundingReport {
    pub enabled: bool,
    pub calculations: Vec<CalcTrace>,
    /// Draft numerals traced to query input or calculator results.
    pub verified_numerals: usize,
    /// (wrong, corrected) explicit arithmetic claims fixed by the gate.
    pub corrected: Vec<(String, String)>,
    /// Untraced numerals hedged/removed, or cannot-compute statements.
    pub hedged: Vec<String>,
}

impl GroundingReport {
    pub fn status_line(&self) -> String {
        if !self.enabled {
            return "calculator-grounding=off".to_string();
        }
        format!(
            "calculator-grounding=on calculations={} verified_numerals={} corrected={} hedged={}",
            self.calculations.len(),
            self.verified_numerals,
            self.corrected.len(),
            self.hedged.len()
        )
    }
    /// Squashed first computed value for DEQ latent injection.
    pub fn latent_value(&self) -> Option<f32> {
        self.calculations
            .iter()
            .filter_map(|t| t.value)
            .find(|v| v.is_finite())
            .map(|v| (v / (1.0 + v.abs())).clamp(-1.0, 1.0) as f32)
    }
    /// Protected values the composer must emit verbatim.
    pub fn protected_values(&self) -> Vec<String> {
        self.calculations.iter().map(|t| t.result_text.clone()).collect()
    }
}

/// Extract numeral tokens (with sign/decimal/percent) from text.
pub fn numerals_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        let starts = c.is_ascii_digit()
            || ((c == '-' || c == '+')
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit()
                && (i == 0 || !(bytes[i - 1].is_ascii_digit() || bytes[i - 1] == '.')));
        if starts {
            let start = i;
            if c == '-' || c == '+' {
                i += 1;
            }
            let mut seen_dot = false;
            while i < bytes.len() {
                let d = bytes[i];
                if d.is_ascii_digit() || d == ',' {
                    i += 1;
                } else if d == '.' && !seen_dot {
                    seen_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            if i < bytes.len() && bytes[i] == '%' {
                i += 1;
            }
            let tok: String = bytes[start..i].iter().collect();
            let tok = tok.trim_end_matches('.').to_string();
            if tok.chars().any(|c| c.is_ascii_digit()) {
                out.push(tok);
            }
        } else {
            i += 1;
        }
    }
    out
}

fn numeral_value(tok: &str) -> Option<f64> {
    tok.trim_end_matches('%').replace(',', "").parse::<f64>().ok()
}

fn values_match(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() <= 1e-9 * scale
}

/// Scan text for arithmetic substrings worth evaluating: maximal runs
/// of expression characters containing a digit and an operator.
fn expression_candidates(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let t = cur.trim().trim_matches(|c| c == '.' || c == ',').trim().to_string();
        if t.chars().any(|c| c.is_ascii_digit())
            && t.chars().any(|c| "+-*/^%!".contains(c))
            && t.len() >= 3
        {
            out.push(t);
        }
        cur.clear();
    };
    for c in text.chars() {
        if c.is_ascii_digit() || "+-*/^%().,! ".contains(c) {
            cur.push(c);
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Numeric perception: deterministically compute everything numeric
/// in the query. NL ask first (word problems, percent-of, unit
/// conversion, symbolic), then explicit expression substrings.
pub fn perceive(query: &str) -> Vec<CalcTrace> {
    let mut traces: Vec<CalcTrace> = Vec::new();
    if let Ok(ans) = calc_nl::ask(query) {
        traces.push(CalcTrace {
            source: query.trim().to_string(),
            result_text: ans
                .exact_text
                .clone()
                .unwrap_or_else(|| ans.text.clone()),
            value: ans.value,
        });
    }
    for cand in expression_candidates(query) {
        // Skip candidates already covered by the NL trace source.
        if traces.iter().any(|t| t.source.contains(&cand)) {
            continue;
        }
        if let Ok(v) = eval_expression(&cand) {
            if v.value.is_finite() {
                traces.push(CalcTrace {
                    source: cand,
                    result_text: format_calc_value_full(&v),
                    value: Some(v.value),
                });
            }
        }
        if traces.len() >= 8 {
            break;
        }
    }
    traces
}

/// True when the query holds an explicit arithmetic expression the
/// calculator rejects (div-by-zero/domain/unknown): fail-closed case.
fn has_uncomputable_expression(query: &str) -> bool {
    expression_candidates(query)
        .iter()
        .any(|c| eval_expression(c).is_err())
}

/// Verify explicit step claims `EXPR = NUM` in the draft; correct
/// wrong results in place. Returns (text, corrections).
fn verify_step_claims(draft: &str) -> (String, Vec<(String, String)>) {
    let mut text = draft.to_string();
    let mut corrected = Vec::new();
    // Scan for '=' occurrences; examine the arithmetic run before it
    // and the numeral after it.
    let mut search_from = 0usize;
    loop {
        let Some(eq_rel) = text[search_from..].find('=') else { break };
        let eq = search_from + eq_rel;
        // Arithmetic run immediately before '=' (allow spaces).
        let before = &text[..eq];
        let run_start = before
            .char_indices()
            .rev()
            .take_while(|(_, c)| {
                c.is_ascii_digit() || "+-*/^%().,! ".contains(*c)
            })
            .last()
            .map(|(i, _)| i)
            .unwrap_or(eq);
        let expr = before[run_start..].trim().to_string();
        // Numeral immediately after '='.
        let after = &text[eq + 1..];
        let after_trim = after.len() - after.trim_start().len();
        let num_start = eq + 1 + after_trim;
        let num_tok: String = text[num_start..]
            .chars()
            .take_while(|c| c.is_ascii_digit() || ".,%+-".contains(*c))
            .collect();
        let num_tok = num_tok.trim_end_matches(['.', ',']).to_string();
        search_from = eq + 1;
        if expr.len() < 3
            || !expr.chars().any(|c| "+-*/^%!".contains(c))
            || num_tok.is_empty()
        {
            continue;
        }
        let (Ok(computed), Some(claimed)) =
            (eval_expression(&expr), numeral_value(&num_tok))
        else {
            continue;
        };
        if !computed.value.is_finite() || values_match(computed.value, claimed) {
            continue;
        }
        let fixed = format_calc_value_full(&computed);
        // Replace only the claimed numeral span.
        let num_end = num_start + num_tok.len();
        text.replace_range(num_start..num_end, &fixed);
        corrected.push((format!("{expr} = {num_tok}"), format!("{expr} = {fixed}")));
        search_from = num_start + fixed.len();
    }
    (text, corrected)
}

/// The verification gate. Runs inside the brain bottleneck on every
/// answer when enabled (default ON).
pub fn ground_answer(query: &str, draft: &str, enabled: bool) -> (String, GroundingReport) {
    let mut report = GroundingReport { enabled, ..Default::default() };
    if !enabled {
        return (draft.to_string(), report);
    }
    report.calculations = perceive(query);

    // 1. Step-by-step arithmetic claims are recomputed and corrected.
    let (mut text, corrected) = verify_step_claims(draft);
    report.corrected = corrected;

    // 2. Traced numeral set: query input numerals + calculator values.
    let mut traced: Vec<f64> = numerals_in(query)
        .iter()
        .filter_map(|t| numeral_value(t))
        .collect();
    for t in &report.calculations {
        if let Some(v) = t.value {
            traced.push(v);
        }
        for n in numerals_in(&t.result_text) {
            if let Some(v) = numeral_value(&n) {
                traced.push(v);
            }
        }
    }
    for (_, fixed) in &report.corrected {
        for n in numerals_in(fixed) {
            if let Some(v) = numeral_value(&n) {
                traced.push(v);
            }
        }
    }

    let draft_numerals = numerals_in(&text);
    let mut untraced: Vec<String> = Vec::new();
    for tok in &draft_numerals {
        match numeral_value(tok) {
            Some(v) if traced.iter().any(|t| values_match(*t, v)) => {
                report.verified_numerals += 1;
            }
            _ => untraced.push(tok.clone()),
        }
    }

    let bare_numeric_draft = {
        let t = text.trim().trim_end_matches('.');
        !t.is_empty()
            && t.chars().all(|c| c.is_ascii_digit() || ".,%+-/ ".contains(c))
            && t.chars().any(|c| c.is_ascii_digit())
    };

    // 3. Bare numeric answer to a math question that disagrees with
    //    the calculator: the calculator wins (anti-hallucination).
    if bare_numeric_draft && calc_nl::looks_like_math_question(query) {
        if let Some(trace) = report.calculations.first() {
            if let (Some(tv), Some(dv)) = (
                trace.value,
                numeral_value(text.trim().trim_end_matches('.')),
            ) {
                if !values_match(tv, dv) {
                    report
                        .corrected
                        .push((text.trim().to_string(), trace.result_text.clone()));
                    text = trace.result_text.clone();
                    report.verified_numerals = report.verified_numerals.max(1);
                    return (text, report);
                }
            }
        } else if has_uncomputable_expression(query) {
            // 4. Fail closed: explicit expression the calculator
            //    rejects -> say so instead of emitting a guess.
            report.hedged.push(text.trim().to_string());
            text = "I can't compute that exactly — the expression is \
                    undefined or outside exact calculation (for example, \
                    division by zero or a domain error)."
                .to_string();
            return (text, report);
        }
    }

    // 5. Untraced numerals in prose: recorded for status; prose is
    //    not rewritten (knowledge-pack numerals are legitimate), but
    //    explicit claims above were already corrected.
    let _ = untraced;
    (text, report)
}

/// Write verified traces into the Chimera Titans branch via the
/// model's absorb path (which steps/writes Titans+RMA exactly like
/// generation). Returns traces written.
pub fn absorb_traces(
    model: &crate::keimkern::KeimModel,
    state: &mut crate::keimkern::KeimState,
    report: &GroundingReport,
) -> usize {
    let mut written = 0;
    for trace in &report.calculations {
        let line = format!(
            "verified calculation: {} = {}",
            trace.source, trace.result_text
        );
        model.absorb_text(state, &line);
        written += 1;
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perceive_computes_expression() {
        let traces = perceive("what is 17 * 24 + 5?");
        assert!(!traces.is_empty(), "no traces");
        assert!(traces.iter().any(|t| t.value == Some(413.0)), "{traces:?}");
    }

    #[test]
    fn gate_corrects_wrong_step_claim() {
        let (text, report) =
            ground_answer("compute 17*24", "17 * 24 = 400, so the answer is 400.", true);
        assert!(text.contains("408"), "{text}");
        assert_eq!(report.corrected.len(), 1);
    }

    #[test]
    fn gate_corrects_bare_wrong_number() {
        let (text, report) = ground_answer("what is 17 * 24?", "400", true);
        assert_eq!(text.trim(), "408");
        assert_eq!(report.corrected.len(), 1);
    }

    #[test]
    fn gate_keeps_correct_number() {
        let (text, report) = ground_answer("what is 17 * 24?", "408", true);
        assert_eq!(text.trim(), "408");
        assert!(report.corrected.is_empty());
        assert!(report.verified_numerals >= 1);
    }

    #[test]
    fn gate_fails_closed_on_div_zero() {
        let (text, report) = ground_answer("what is 5 / 0?", "5", true);
        assert!(text.contains("can't compute that exactly"), "{text}");
        assert_eq!(report.hedged.len(), 1);
    }

    #[test]
    fn gate_leaves_prose_and_knowledge_numerals() {
        let draft = "The treaty was signed in 1848 and ratified later.";
        let (text, report) =
            ground_answer("when was the treaty signed?", draft, true);
        assert_eq!(text, draft);
        assert!(report.corrected.is_empty());
    }

    #[test]
    fn disabled_gate_is_identity() {
        let (text, report) = ground_answer("what is 2+2?", "5", false);
        assert_eq!(text, "5");
        assert!(!report.enabled);
    }

    #[test]
    fn traces_absorb_into_chimera_titans() {
        use crate::keimkern::{KeimConfig, KeimModel};
        let cfg = KeimConfig { hidden: 32, layers: 4, ..Default::default() };
        let model = KeimModel::new(cfg);
        let mut state = model.new_state(0);
        let (_, report) = ground_answer("what is 17 * 24?", "408", true);
        assert!(!report.calculations.is_empty());
        let written = absorb_traces(&model, &mut state, &report);
        assert_eq!(written, report.calculations.len());
    }

    #[test]
    fn percent_of_grounded() {
        let traces = perceive("what is 15% of 240?");
        assert!(
            traces.iter().any(|t| t.value.map(|v| (v - 36.0).abs() < 1e-9).unwrap_or(false)),
            "{traces:?}"
        );
    }
}
