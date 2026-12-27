//! Calculator grounding: numeric perception and exact calculation as
//! a stage of the one executive (Stanley, 2026-12-25/26).
//! Pseudo-AI, the STANBEYOND Labs Calculator, and the 100M Chimera
//! reasoning core are not separate systems with a bolt-on checker
//! between them: they are one unified architecture, and this module
//! is its perception/calculation stage. Every answer traverses the
//! CfC+DEQ brain bottleneck (`CentralExecutive::finalize_answer`),
//! which deterministically runs numeric perception over the query,
//! computes exact results with the ported calculator engines
//! (`calc`, `calc_tools`, `calc_symbolic`, `calc_nl`), and feeds
//! those verified traces into the DEQ latent, the protected-span
//! set, and answer selection. Verification is likewise an active
//! stage of the executive, not a label: draft numerals are checked
//! against input/calculator traces and the result drives repair
//! (correction/hedging) and selection before output. There is no tool-call round trip and no
//! model discretion about whether to compute.
//!
//! The Chimera Memory Layers are shared across all tiers — Tier 1
//! Pseudo-AI, Tier 2 No-Auth/BYOK APIs, and Tier 3 local GGUF —
//! through the shared ChimeraState bus; they are not absorbed into
//! Tier 1 alone. Verified calculation traces are therefore captured
//! into that shared memory (brain branch in `finalize_answer`;
//! Chimera branch via `absorb_traces` here) and applied cross-tier,
//! whichever tier produced or later consumes the answer.
//!
//! Fail-closed: when a query contains an explicit arithmetic
//! expression the calculator cannot evaluate exactly (division by
//! zero, domain error, unknown function), the executive replaces a
//! bare numeric draft with an explicit cannot-compute-exactly
//! statement rather than letting a guessed numeral through.

use crate::calc::{eval_expression, format_calc_value, format_calc_value_full, format_f64_result};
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
    /// Draft numerals traced to neither query input nor calculator
    /// results (counted honestly even when prose is left unchanged,
    /// e.g. legitimate knowledge-pack numerals).
    pub untraced: Vec<String>,
}

impl GroundingReport {
    pub fn status_line(&self) -> String {
        if !self.enabled {
            return "calculator-grounding=off".to_string();
        }
        format!(
            "calculator-grounding=on calculations={} verified_numerals={} corrected={} hedged={} untraced={}",
            self.calculations.len(),
            self.verified_numerals,
            self.corrected.len(),
            self.hedged.len(),
            self.untraced.len()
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

/// Extract numeral tokens (with sign/decimal/percent/scientific
/// notation) from text. `.5` is one token (not `5`), `1e3` and
/// `1.5e-3` are single tokens, thousands separators stay attached
/// (`1,000`).
pub fn numerals_in(text: &str) -> Vec<String> {
    numeral_spans(text).into_iter().map(|(_, _, tok)| tok).collect()
}

/// Numeral tokens with byte spans (see [`numerals_in`]).
fn numeral_spans(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let bytes: Vec<char> = text.chars().collect();
    let byte_at: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_digit() || bytes[i - 1] == '.');
        let starts = c.is_ascii_digit()
            || (c == '.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() && prev_ok)
            || ((c == '-' || c == '+')
                && prev_ok
                && i + 1 < bytes.len()
                && (bytes[i + 1].is_ascii_digit()
                    || (bytes[i + 1] == '.'
                        && i + 2 < bytes.len()
                        && bytes[i + 2].is_ascii_digit())));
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
            // Scientific notation: e/E with optional sign and digits.
            if i < bytes.len() && (bytes[i] == 'e' || bytes[i] == 'E') {
                let mut k = i + 1;
                if k < bytes.len() && (bytes[k] == '+' || bytes[k] == '-') {
                    k += 1;
                }
                if k < bytes.len() && bytes[k].is_ascii_digit() {
                    i = k;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            if i < bytes.len() && bytes[i] == '%' {
                i += 1;
            }
            let tok: String = bytes[start..i].iter().collect();
            let tok = tok.trim_end_matches(['.', ',']).to_string();
            if tok.chars().any(|c| c.is_ascii_digit()) {
                let start_byte = byte_at[start];
                out.push((start_byte, start_byte + tok.len(), tok));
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

/// Remove thousands separators (`1,000+1` -> `1000+1`,
/// `1,000,000` -> `1000000`) so the expression engine can evaluate
/// them. A comma only counts as a separator between a digit and
/// exactly three digits followed by a non-digit (or another
/// separator group); other commas are left alone.
fn normalize_thousands(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == ','
            && i > 0
            && chars[i - 1].is_ascii_digit()
            && i + 3 < chars.len()
            && chars[i + 1..i + 4].iter().all(|d| d.is_ascii_digit())
            && (i + 4 == chars.len()
                || !chars[i + 4].is_ascii_digit())
        {
            continue;
        }
        out.push(c);
    }
    out
}

/// True when the candidate contains a calendar date
/// (`2024-01-15`, `01/15/2024`, `15-01-2024`): perception must not
/// invent an arithmetic trace from a date.
fn contains_date(candidate: &str) -> bool {
    let chars: Vec<char> = candidate.chars().filter(|c| !c.is_whitespace()).collect();
    // Digit-run lengths and separators of the whole candidate scan.
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        // Parse three numeric components joined by '-' or '/'.
        let mut parts: Vec<(usize, u32)> = Vec::new(); // (len, value)
        let mut j = i;
        let mut sep: Option<char> = None;
        loop {
            let start = j;
            let mut value: u32 = 0;
            while j < chars.len() && chars[j].is_ascii_digit() {
                value = value.saturating_mul(10).saturating_add(chars[j] as u32 - '0' as u32);
                j += 1;
            }
            if j == start {
                break;
            }
            parts.push((j - start, value));
            if parts.len() == 3 {
                break;
            }
            if j < chars.len() && (chars[j] == '-' || chars[j] == '/') {
                match sep {
                    None => sep = Some(chars[j]),
                    Some(prev) if prev != chars[j] => break,
                    _ => {}
                }
                j += 1;
            } else {
                break;
            }
        }
        if parts.len() == 3 {
            let (a, b, c) = (parts[0], parts[1], parts[2]);
            let year_first = a.0 == 4 && b.0 <= 2 && c.0 <= 2 && b.1 <= 12 && c.1 <= 31;
            let year_last = c.0 == 4
                && a.0 <= 2
                && b.0 <= 2
                && a.1 <= 31
                && b.1 <= 31
                && (a.1 <= 12 || b.1 <= 12);
            // Boundary: not glued to more digits on either side.
            let before_ok = i == 0 || !chars[i - 1].is_ascii_digit();
            let after_ok = j >= chars.len() || !chars[j].is_ascii_digit();
            if (year_first || year_last) && before_ok && after_ok {
                return true;
            }
        }
        i = j.max(i + 1);
    }
    false
}

/// True when a simple `A-B` candidate is a range in context
/// (`children aged 3-5`, `3-5 years old`, `pages 3-5`) rather than
/// a subtraction the user asked to compute (`what is 3-5?`).
fn is_range_in_context(query: &str, start: usize, end: usize, candidate: &str) -> bool {
    let compact: String = candidate.chars().filter(|c| !c.is_whitespace()).collect();
    let mut split = compact.splitn(2, '-');
    let (Some(a), Some(b)) = (split.next(), split.next()) else {
        return false;
    };
    let numeric = |t: &str| {
        !t.is_empty()
            && t.chars().all(|c| c.is_ascii_digit() || c == '.')
            && t.chars().any(|c| c.is_ascii_digit())
    };
    if !numeric(a) || !numeric(b) || b.contains('-') {
        return false;
    }
    let before: String = query[..start]
        .chars()
        .rev()
        .take(32)
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>()
        .to_ascii_lowercase();
    let before_words: Vec<&str> = before
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| !w.is_empty())
        .collect();
    if before_words.iter().any(|w| {
        matches!(
            *w,
            "aged" | "age" | "ages" | "between" | "pages" | "page" | "chapters"
                | "chapter" | "grades" | "grade" | "levels" | "level" | "range"
        )
    }) {
        return true;
    }
    let after: String = query[end..]
        .chars()
        .take(24)
        .collect::<String>()
        .to_ascii_lowercase();
    let after_word = after
        .trim_start()
        .split(|c: char| !c.is_ascii_alphabetic())
        .next()
        .unwrap_or("");
    matches!(
        after_word,
        "years" | "year" | "yrs" | "months" | "month" | "days" | "day" | "old"
            | "olds" | "people" | "children" | "kids" | "students" | "pages"
    )
}

/// True when a candidate is a bare percent (`20%`, `20 %`) with no
/// operation: inside a story it is a percent slot, not an expression
/// to evaluate as `0.2`.
fn is_bare_percent(candidate: &str) -> bool {
    let t = candidate.trim();
    let Some(head) = t.strip_suffix('%') else {
        return false;
    };
    let head = head.trim();
    !head.is_empty()
        && head.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',')
        && head.chars().any(|c| c.is_ascii_digit())
}

/// True when a candidate is phone-shaped: three or more digit groups
/// joined by single hyphens (`555-123-4567`), in a query that does not
/// frame it as an arithmetic ask (`what is 100-200-300?`).
fn is_phone_shaped(text: &str, candidate: &str) -> bool {
    let groups: Vec<&str> = candidate.trim().split('-').collect();
    if groups.len() < 3
        || !groups
            .iter()
            .all(|g| !g.is_empty() && g.len() <= 4 && g.chars().all(|c| c.is_ascii_digit()))
        || groups.iter().map(|g| g.len()).sum::<usize>() < 7
    {
        return false;
    }
    let lower = text.trim().to_ascii_lowercase();
    !["what is", "compute", "calculate", "evaluate"]
        .iter()
        .any(|p| lower.starts_with(p))
}

/// True when the candidate contains a binary operator with an operand
/// on both sides. A lone fraction (`1/2` inside a story), a signed
/// fragment (`-5`), a bare percent, or a postfix factorial is not an
/// arithmetic ask and must not become a trace; a fraction only counts
/// when it participates in a larger expression (`1/2 + 1/3`).
fn has_binary_operator(candidate: &str) -> bool {
    let t = candidate.trim();
    // Exactly a simple fraction a/b (optionally signed/parenthesised).
    let core = t.trim_matches(|c| c == '(' || c == ')').trim();
    if let Some((a, b)) = core.split_once('/') {
        let num = |x: &str| {
            let x = x.trim().trim_start_matches(['-', '+']);
            !x.is_empty()
                && x.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',')
                && x.chars().any(|c| c.is_ascii_digit())
        };
        if num(a) && num(b) {
            // A zero denominator is an uncomputable expression the
            // executive must fail closed on, not a story fragment.
            return b.trim().trim_start_matches(['-', '+']).replace(',', "")
                .parse::<f64>().map(|v| v == 0.0).unwrap_or(false);
        }
    }
    let chars: Vec<char> = t.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if !"+-*/^%".contains(c) {
            continue;
        }
        let prev = chars[..i].iter().rev().find(|c| !c.is_whitespace());
        let next = chars[i + 1..].iter().find(|c| !c.is_whitespace());
        let prev_operand = prev
            .map(|c| c.is_ascii_digit() || matches!(c, ')' | '%' | '!'))
            .unwrap_or(false);
        let next_operand = next
            .map(|c| c.is_ascii_digit() || matches!(c, '(' | '.' | '-' | '+'))
            .unwrap_or(false);
        if prev_operand && next_operand {
            return true;
        }
    }
    false
}

/// Scan text for arithmetic substrings worth evaluating: maximal runs
/// of expression characters containing a digit and a binary operator.
/// Returns (byte_start, byte_end, candidate). Date, range, phone, and
/// bare-percent candidates are filtered out (they are not arithmetic
/// asks).
fn expression_candidates(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_start = 0usize;
    let flush = |cur: &mut String, start: usize, end: usize, out: &mut Vec<(usize, usize, String)>| {
        let raw = cur.clone();
        let t = raw.trim().trim_matches(|c| c == '.' || c == ',').trim().to_string();
        if t.chars().any(|c| c.is_ascii_digit())
            && has_binary_operator(&t)
            && t.len() >= 3
            && !contains_date(&t)
            && !is_bare_percent(&t)
            && !is_phone_shaped(text, &t)
            && !is_range_in_context(text, start, end, &t)
        {
            out.push((start, end, t));
        }
        cur.clear();
    };
    for (idx, c) in text.char_indices() {
        if c.is_ascii_digit() || "+-*/^%().,! ".contains(c) {
            if cur.is_empty() {
                cur_start = idx;
            }
            cur.push(c);
        } else {
            flush(&mut cur, cur_start, idx, &mut out);
        }
    }
    flush(&mut cur, cur_start, text.len(), &mut out);
    out
}

/// Numeric perception: deterministically compute everything numeric
/// in the query. NL ask first (word problems, percent-of, unit
/// conversion, symbolic), then explicit expression substrings.
pub fn perceive(query: &str) -> Vec<CalcTrace> {
    // Harness wrapper (trailing instruction / options block) is not
    // part of the question the executive perceives.
    let stripped = calc_nl::strip_answer_wrapper(query);
    let query = stripped.as_str();
    let mut traces: Vec<CalcTrace> = Vec::new();
    let mut nl_value: Option<f64> = None;
    // A verified word-problem trace already accounts for every numeral
    // in the story (the extractor abstains otherwise), so expression
    // substrings inside the story must not add spurious traces (a
    // percent slot, a price, a range) alongside it.
    let word_problem = calc_nl::word_problem(query).is_some();
    if let Ok(ans) = calc_nl::ask(query) {
        nl_value = ans.value;
        traces.push(CalcTrace {
            source: query.trim().to_string(),
            result_text: ans
                .exact_text
                .clone()
                .unwrap_or_else(|| ans.text.clone()),
            value: ans.value,
        });
    }
    if word_problem {
        return traces;
    }
    // Multilingual NL perception (additions_f): es/fr/de/pt arithmetic
    // mapped to a calculator expression, verified by exact evaluation.
    if traces.is_empty() {
        if let Some(ml) = crate::additions_f::multilingual_to_calc(query, None).filter(|ml| ml.lang != crate::additions_f::Lang::En) {
            if let Ok(v) = eval_expression(&ml.expression) {
                if v.value.is_finite() {
                    traces.push(CalcTrace {
                        source: ml.expression.clone(),
                        result_text: format_calc_value_full(&v),
                        value: Some(v.value),
                    });
                    return traces;
                }
            }
        }
    }
    for (_, _, cand) in expression_candidates(query) {
        // Dedup by equality, not substring-of-query: an explicit
        // candidate is skipped only when it is the same expression
        // as an existing trace, or when it computes exactly the
        // value the NL trace already answered for this query. A
        // distinct second expression in the same query (even though
        // it is a substring of the NL source) still gets its trace.
        let normalized = normalize_thousands(&cand);
        if traces
            .iter()
            .any(|t| normalize_thousands(t.source.trim()) == normalized)
        {
            continue;
        }
        if let Ok(v) = eval_expression(&normalized) {
            if v.value.is_finite() {
                if let Some(nv) = nl_value {
                    if values_match(nv, v.value) && traces.len() == 1 {
                        continue;
                    }
                }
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
        .any(|(_, _, c)| eval_expression(&normalize_thousands(c)).is_err())
}

/// Verify explicit step claims `EXPR = CLAIM` in the draft; correct
/// wrong results in place. Returns (text, corrections).
///
/// The claimed side is parsed as a full arithmetic expression, not
/// just its first numeral: `1/2 = 1/2`, `10^3 = 1e3`, and
/// `2^3 = 2^3` are correct claims and must pass unchanged (parsing
/// only the first numeral used to "correct" them into corruption).
/// A wrong claimed expression is replaced whole. Claims whose
/// claimed side contains a spaced `+`/`-` are left alone when they
/// do not match: that shape is as likely prose continuation
/// (`= 400 - 5 people left`) as arithmetic, and the gate must not
/// corrupt prose it cannot parse unambiguously.
fn verify_step_claims(draft: &str) -> (String, Vec<(String, String)>) {
    let mut text = draft.to_string();
    let mut corrected = Vec::new();
    let mut search_from = 0usize;
    loop {
        let Some(eq_rel) = text[search_from..].find('=') else { break };
        let eq = search_from + eq_rel;
        search_from = eq + 1;
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let eq_pos = chars.iter().position(|(i, _)| *i == eq).unwrap_or(chars.len());
        // Arithmetic run immediately before '='. `e`/`E` joins the
        // run only as scientific notation (digit before, digits
        // after an optional sign), so prose like "the 2+2 = 5"
        // does not swallow the trailing `e` of "the".
        let mut left = eq_pos;
        while left > 0 {
            let c = chars[left - 1].1;
            if c.is_ascii_digit() || "+-*/^%().,! ".contains(c) {
                left -= 1;
            } else if (c == 'e' || c == 'E')
                && left >= 2
                && (chars[left - 2].1.is_ascii_digit() || chars[left - 2].1 == '.')
            {
                left -= 1;
            } else {
                break;
            }
        }
        let expr_start = if left < chars.len() { chars[left].0 } else { eq };
        let expr = text[expr_start..eq].trim().to_string();
        // Claimed expression immediately after '='.
        let mut right = eq_pos + 1;
        while right < chars.len() && chars[right].1 == ' ' {
            right += 1;
        }
        let claim_start_pos = right;
        while right < chars.len() {
            let c = chars[right].1;
            if c.is_ascii_digit() || "+-*/^%().,! ".contains(c) {
                right += 1;
            } else if (c == 'e' || c == 'E')
                && right > claim_start_pos
                && (chars[right - 1].1.is_ascii_digit() || chars[right - 1].1 == '.')
                && {
                    let mut k = right + 1;
                    if k < chars.len() && (chars[k].1 == '+' || chars[k].1 == '-') {
                        k += 1;
                    }
                    k < chars.len() && chars[k].1.is_ascii_digit()
                }
            {
                right += 1;
            } else {
                break;
            }
        }
        if claim_start_pos >= right {
            continue;
        }
        let claim_start = chars[claim_start_pos].0;
        let mut claim_end = if right < chars.len() { chars[right].0 } else { text.len() };
        // Trim trailing spaces/punctuation/operators and unbalanced
        // closing parens from the claimed span.
        loop {
            let claim = &text[claim_start..claim_end];
            let trimmed = claim.trim_end_matches([' ', '.', ',', '+', '-', '*', '/', '^', '%', '!']);
            let mut new_end = claim_start + trimmed.len();
            if trimmed.ends_with(')')
                && trimmed.matches(')').count() > trimmed.matches('(').count()
            {
                new_end -= 1;
            }
            if new_end == claim_end {
                break;
            }
            claim_end = new_end;
            if claim_end <= claim_start {
                break;
            }
        }
        if claim_end <= claim_start {
            continue;
        }
        let claim = text[claim_start..claim_end].trim().to_string();
        if expr.len() < 3
            || !expr.chars().any(|c| "+-*/^%!".contains(c))
            || claim.is_empty()
            || !claim.chars().any(|c| c.is_ascii_digit())
        {
            continue;
        }
        let (Ok(computed), Ok(claimed)) = (
            eval_expression(&normalize_thousands(&expr)),
            eval_expression(&normalize_thousands(&claim)),
        ) else {
            continue;
        };
        if !computed.value.is_finite()
            || !claimed.value.is_finite()
            || values_match(computed.value, claimed.value)
        {
            continue;
        }
        // Ambiguous prose continuation: do not rewrite.
        if claim.contains(" + ") || claim.contains(" - ") {
            continue;
        }
        // Plain decimal/fraction value, not the `a/b = c` full form:
        // the draft already carries the `EXPR =` side.
        let fixed = format_calc_value(&computed);
        text.replace_range(claim_start..claim_end, &fixed);
        corrected.push((format!("{expr} = {claim}"), format!("{expr} = {fixed}")));
        search_from = claim_start + fixed.len();
    }
    (text, corrected)
}

/// Bare numeric rendering of a verified trace: unit and currency
/// stripped (`$60` -> `60`, `15 marbles` -> `15`); an exact fraction
/// trace keeps its exact form (`1/2 = 0.5` -> `1/2`).
fn bare_numeric_text(trace: &CalcTrace) -> String {
    let t = trace.result_text.trim();
    if let Some((frac, _)) = t.split_once('=').or_else(|| t.split_once('≈')) {
        let frac = frac.trim();
        if frac.contains('/')
            && frac.chars().all(|c| c.is_ascii_digit() || "/-+. ".contains(c))
        {
            return frac.replace(' ', "");
        }
    }
    if let Some(v) = trace.value.filter(|v| v.is_finite()) {
        return format_f64_result(v);
    }
    t.trim_start_matches('$')
        .split_whitespace()
        .next()
        .unwrap_or(t)
        .to_string()
}

/// Multiple-choice options in the original (unstripped) query:
/// (letter, numeric value) per option line, accepting the AQuA
/// double-label shape `A. A)32400`. Non-numeric options are skipped.
fn query_options(query: &str) -> Vec<(char, f64)> {
    let mut out = Vec::new();
    for line in query.lines() {
        let t = line.trim_start();
        let mut chars = t.chars();
        let (Some(letter), Some(sep)) = (chars.next(), chars.next()) else {
            continue;
        };
        if !('A'..='J').contains(&letter) || (sep != '.' && sep != ')') {
            continue;
        }
        let mut rest = chars.as_str().trim_start();
        // Optional repeated label: "A)32400" after "A.".
        let rc: Vec<char> = rest.chars().collect();
        if rc.len() >= 2 && rc[0] == letter && (rc[1] == ')' || rc[1] == '.') {
            rest = rest[rc[0].len_utf8() + rc[1].len_utf8()..].trim_start();
        }
        let rest = rest.trim_start_matches('$').trim_start();
        // Fraction option value "1/2" or plain numeral.
        let value = if let Some((a, b)) = rest.split_once('/') {
            let a_ok = a.trim().chars().all(|c| c.is_ascii_digit() || ".,-+".contains(c));
            let b_tok: String = b
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit() || ".,".contains(*c))
                .collect();
            if a_ok && !b_tok.is_empty() {
                eval_expression(&format!("{}/{}", a.trim(), b_tok))
                    .ok()
                    .map(|v| v.value)
            } else {
                None
            }
        } else {
            numerals_in(rest).first().and_then(|tok| numeral_value(tok))
        };
        if let Some(v) = value.filter(|v| v.is_finite()) {
            if !out.iter().any(|(l, _)| *l == letter) {
                out.push((letter, v));
            }
        }
    }
    out
}

/// Parse an option-style draft: `A`, `A. 32400`, `A)32400`,
/// `A. A)32400`. Returns (letter, draft value if present).
fn parse_option_draft(draft: &str) -> Option<(char, Option<f64>)> {
    let t = draft.trim().trim_end_matches('.').trim();
    let mut chars = t.chars();
    let letter = chars.next()?;
    if !('A'..='J').contains(&letter) {
        return None;
    }
    let rest = chars.as_str().trim_start();
    if rest.is_empty() {
        return Some((letter, None));
    }
    let rest = rest.strip_prefix(['.', ')'])?.trim_start();
    // Optional repeated label.
    let rc: Vec<char> = rest.chars().collect();
    let rest = if rc.len() >= 2 && rc[0] == letter && (rc[1] == ')' || rc[1] == '.') {
        rest[rc[0].len_utf8() + rc[1].len_utf8()..].trim_start()
    } else {
        rest
    };
    if rest.is_empty() {
        return Some((letter, None));
    }
    let rest = rest.trim_start_matches('$').trim_start();
    let value = if rest.contains('/') {
        eval_expression(&normalize_thousands(rest))
            .ok()
            .map(|v| v.value)
    } else {
        numeral_value(rest)
    };
    value.filter(|v| v.is_finite()).map(|v| (letter, Some(v)))
}

/// The verification stage of the executive. Runs inside the brain
/// bottleneck on every answer when enabled (default ON), feeding
/// selection the verified traces perception computed.
pub fn ground_answer(query: &str, draft: &str, enabled: bool) -> (String, GroundingReport) {
    let mut report = GroundingReport { enabled, ..Default::default() };
    if !enabled {
        return (draft.to_string(), report);
    }
    // Perception sees the question itself, not the harness wrapper;
    // options are read from the original query for letter mapping.
    let stripped_query = calc_nl::strip_answer_wrapper(query);
    let options = query_options(query);
    report.calculations = perceive(&stripped_query);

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
    let account = |text: &str, traced: &[f64]| -> (usize, Vec<String>) {
        let mut verified = 0;
        let mut untraced = Vec::new();
        for tok in numerals_in(text) {
            match numeral_value(&tok) {
                Some(v) if traced.iter().any(|t| values_match(*t, v)) => {
                    verified += 1;
                }
                _ => untraced.push(tok),
            }
        }
        (verified, untraced)
    };

    let math_question = calc_nl::looks_like_math_question(&stripped_query);
    let primary_value = report
        .calculations
        .iter()
        .filter_map(|t| t.value)
        .find(|v| v.is_finite());

    // 3. Fail closed on an explicit expression the calculator
    //    rejects (division by zero, domain error): a bare numeral
    //    *or* a prose answer ("The answer is 5.") must not emit a
    //    guessed result. A draft that already says the expression
    //    is undefined / cannot be computed is left alone.
    if math_question
        && primary_value.is_none()
        && has_uncomputable_expression(&stripped_query)
    {
        let lower = text.to_ascii_lowercase();
        let already_hedged = lower.contains("undefined")
            || lower.contains("can't compute")
            || lower.contains("cannot compute")
            || lower.contains("can not compute")
            || lower.contains("not defined");
        let asserts_answer = !numerals_in(&text).is_empty()
            || lower.contains("answer is")
            || lower.contains("result is")
            || lower.contains("equals");
        if !already_hedged && asserts_answer {
            let (_, untraced) = account(&text, &traced);
            report.untraced = untraced;
            report.hedged.push(text.trim().to_string());
            text = "I can't compute that exactly — the expression is \
                    undefined or outside exact calculation (for example, \
                    division by zero or a domain error)."
                .to_string();
            return (text, report);
        }
    }

    // 4. Bare numeric answer (including a bare fraction `1/3`,
    //    decimal `.5`, or scientific `1e3`) or option-style answer
    //    (`A. A)32400`) to a math question: the verified trace wins,
    //    emitted as a bare numeric (unit/currency stripped), or —
    //    when the query carries multiple-choice options and the
    //    verified value matches exactly one — mapped to that
    //    option's letter.
    let bare = text.trim().trim_end_matches('.').trim().to_string();
    let bare_numeric_draft = !bare.is_empty()
        && bare
            .chars()
            .all(|c| c.is_ascii_digit() || ".,%+-/eE ".contains(c))
        && bare.chars().any(|c| c.is_ascii_digit());
    let option_draft = if options.len() >= 2 {
        parse_option_draft(&text)
    } else {
        None
    };
    if (bare_numeric_draft || option_draft.is_some()) && math_question {
        if let Some(trace) = report.calculations.first() {
            let draft_value = if let Some((_, v)) = option_draft {
                v
            } else if bare.contains('/') {
                eval_expression(&normalize_thousands(&bare))
                    .ok()
                    .map(|v| v.value)
                    .filter(|v| v.is_finite())
            } else {
                numeral_value(&bare)
            };
            if let Some(tv) = trace.value.filter(|v| v.is_finite()) {
                let matching: Vec<char> = options
                    .iter()
                    .filter(|(_, v)| values_match(*v, tv))
                    .map(|(l, _)| *l)
                    .collect();
                let value_wrong = draft_value
                    .map(|dv| !values_match(tv, dv))
                    .unwrap_or(false);
                let letter_wrong = match (option_draft, matching.as_slice()) {
                    (Some((letter, _)), [only]) => letter != *only,
                    _ => false,
                };
                if matching.len() == 1 && options.len() >= 2 {
                    let canonical =
                        format!("{}. {}", matching[0], bare_numeric_text(trace));
                    if text.trim() != canonical {
                        if value_wrong || letter_wrong {
                            report
                                .corrected
                                .push((text.trim().to_string(), canonical.clone()));
                        }
                        text = canonical;
                        let (verified, untraced) = account(&text, &traced);
                        report.verified_numerals = verified.max(1);
                        report.untraced = untraced;
                        return (text, report);
                    }
                } else if bare_numeric_draft && value_wrong {
                    let replacement = bare_numeric_text(trace);
                    report
                        .corrected
                        .push((bare.clone(), replacement.clone()));
                    text = replacement;
                    let (verified, untraced) = account(&text, &traced);
                    report.verified_numerals = verified.max(1);
                    report.untraced = untraced;
                    return (text, report);
                } else if option_draft.is_some() && value_wrong {
                    // Verified value matches no (or several) options:
                    // emit the bare verified numeric, never a guessed
                    // letter.
                    let replacement = bare_numeric_text(trace);
                    report
                        .corrected
                        .push((text.trim().to_string(), replacement.clone()));
                    text = replacement;
                    let (verified, untraced) = account(&text, &traced);
                    report.verified_numerals = verified.max(1);
                    report.untraced = untraced;
                    return (text, report);
                }
            }
        }
    }

    // 5. Prose wrong answer to an explicit math question
    //    ("what is 17*24?" / "The answer is 400."): when no draft
    //    numeral matches the calculator result and exactly one
    //    numeral is untraced, that numeral is the asserted answer —
    //    correct it in place when it sits in answer position, or
    //    hedge by appending the calculator result. Multiple
    //    untraced numerals (intermediate steps, context numbers)
    //    are counted in the report but prose is not rewritten.
    if math_question && !bare_numeric_draft && option_draft.is_none() {
        if let Some(tv) = primary_value {
            let spans = numeral_spans(&text);
            let answer_present = spans.iter().any(|(_, _, tok)| {
                numeral_value(tok).map(|v| values_match(v, tv)).unwrap_or(false)
            });
            let untraced_spans: Vec<&(usize, usize, String)> = spans
                .iter()
                .filter(|(_, _, tok)| match numeral_value(tok) {
                    Some(v) => !traced.iter().any(|t| values_match(*t, v)),
                    None => true,
                })
                .collect();
            if !answer_present && untraced_spans.len() == 1 {
                let (start, end, tok) = untraced_spans[0].clone();
                let before = text[..start].to_ascii_lowercase();
                let before_tail = before.trim_end();
                let answer_position = [
                    "answer is",
                    "answer:",
                    "result is",
                    "result:",
                    "equals",
                    "equal to",
                    " is",
                    ":",
                    "=",
                    "gives",
                    "makes",
                ]
                .iter()
                .any(|pat| before_tail.ends_with(pat));
                if answer_position {
                    let mut replacement = format_f64_result(tv);
                    if tok.ends_with('%') {
                        replacement.push('%');
                    }
                    text.replace_range(start..end, &replacement);
                    report.corrected.push((tok, replacement));
                } else {
                    report.hedged.push(tok);
                    let suffix = format!(" (Calculator result: {}.)", format_f64_result(tv));
                    text.push_str(&suffix);
                }
            }
        }
    }

    // 6. Final honest accounting on the emitted text: verified and
    //    untraced numerals are both counted (knowledge-pack prose
    //    numerals stay, but they are reported as untraced).
    let (verified, untraced) = account(&text, &traced);
    report.verified_numerals = verified;
    report.untraced = untraced;
    (text, report)
}

/// Capture verified traces into the shared Chimera Memory Layers
/// (Titans branch of the ChimeraState bus) via the model's absorb
/// path, which steps/writes Titans+RMA exactly like generation.
/// The bus is shared across Tier 1 Pseudo-AI, Tier 2 No-Auth/BYOK,
/// and Tier 3 GGUF, so traces captured here apply cross-tier.
/// Returns traces written.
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
    fn perceive_ignores_dates_and_ranges() {
        assert!(
            perceive("The event was on 2024-01-15.").is_empty(),
            "{:?}",
            perceive("The event was on 2024-01-15.")
        );
        assert!(perceive("children aged 3-5 play here").is_empty());
        assert!(perceive("kids 3-5 years old").is_empty());
        assert!(perceive("see pages 3-5 for details").is_empty());
        // A real subtraction ask still computes.
        let traces = perceive("what is 3-5?");
        assert!(traces.iter().any(|t| t.value == Some(-2.0)), "{traces:?}");
        // Date in a query with a real expression: only the real one.
        let traces = perceive("on 2024-01-15, what is 17*24?");
        assert!(traces.iter().any(|t| t.value == Some(408.0)), "{traces:?}");
        assert!(
            !traces.iter().any(|t| t.value == Some(2008.0)),
            "date must not become a trace: {traces:?}"
        );
    }

    #[test]
    fn perceive_thousands_separators() {
        let traces = perceive("what is 1,000+1?");
        assert!(traces.iter().any(|t| t.value == Some(1001.0)), "{traces:?}");
        let traces = perceive("compute 1,000,000+1");
        assert!(
            traces.iter().any(|t| t.value == Some(1000001.0)),
            "{traces:?}"
        );
    }

    #[test]
    fn perceive_dedup_by_equality_not_substring() {
        // Second distinct expression in the same query gets a trace
        // even though it is a substring of the NL trace source.
        // NL answers sqrt(9+16)=5; the explicit subexpression 9+16
        // is a substring of the NL source but a distinct calculation.
        let traces = perceive("what is the square root of 9+16?");
        assert!(
            traces.iter().any(|t| t.value == Some(5.0)),
            "{traces:?}"
        );
        assert!(
            traces.iter().any(|t| t.value == Some(25.0)),
            "distinct expression must not be substring-deduped: {traces:?}"
        );
        // The main expression is not duplicated.
        let traces = perceive("what is 17 * 24?");
        assert_eq!(
            traces.iter().filter(|t| t.value == Some(408.0)).count(),
            1,
            "{traces:?}"
        );
        // Identical explicit candidates dedup by equality.
        let traces = perceive("3+4 and 3+4");
        assert_eq!(
            traces.iter().filter(|t| t.source == "3+4").count(),
            1,
            "{traces:?}"
        );
    }

    #[test]
    fn step_claims_fraction_and_scientific_unchanged() {
        for draft in ["1/2 = 1/2", "10^3 = 1e3", "2^3 = 2^3", "1/2 = 0.5", "1e3+1 = 1001"] {
            let (text, report) = ground_answer("check this", draft, true);
            assert_eq!(text, draft, "correct claim must not be corrupted");
            assert!(report.corrected.is_empty(), "{draft}: {report:?}");
        }
        // Wrong fraction claim is corrected whole.
        let (text, report) = ground_answer("check this", "1/2 = 1/3", true);
        assert_eq!(text, "1/2 = 0.5");
        assert_eq!(report.corrected.len(), 1);
        // Thousands separators in step claims.
        let (text, _) = ground_answer("check this", "1,000+1 = 1002", true);
        assert_eq!(text, "1,000+1 = 1001");
    }

    #[test]
    fn numerals_decimal_and_scientific_tokens() {
        assert_eq!(
            numerals_in("values .5, 1e3, 1.5e-3, -.25, 1,000 and 50%"),
            vec![".5", "1e3", "1.5e-3", "-.25", "1,000", "50%"]
        );
        assert_eq!(numeral_value(".5"), Some(0.5));
        assert_eq!(numeral_value("1e3"), Some(1000.0));
    }

    #[test]
    fn prose_wrong_answer_corrected_and_untraced_counted() {
        let (text, report) =
            ground_answer("what is 17*24?", "The answer is 400.", true);
        assert_eq!(text, "The answer is 408.");
        assert_eq!(report.corrected.len(), 1);
        assert!(report.untraced.is_empty(), "{report:?}");
        assert!(report.status_line().contains("untraced=0"), "{}", report.status_line());
        // Correct prose answer untouched.
        let (text, report) =
            ground_answer("what is 17*24?", "The answer is 408.", true);
        assert_eq!(text, "The answer is 408.");
        assert!(report.corrected.is_empty());
        // Knowledge prose: unchanged text, untraced honestly counted.
        let draft = "The treaty was signed in 1848 and ratified later.";
        let (text, report) = ground_answer("when was the treaty signed?", draft, true);
        assert_eq!(text, draft);
        assert_eq!(report.untraced, vec!["1848".to_string()]);
        assert!(report.status_line().contains("untraced=1"));
    }

    #[test]
    fn div_by_zero_prose_fails_closed() {
        let (text, report) =
            ground_answer("what is 5 / 0?", "The answer is 5.", true);
        assert!(text.contains("can't compute that exactly"), "{text}");
        assert_eq!(report.hedged.len(), 1);
        assert!(report.status_line().contains("hedged=1"));
        // Already-hedged prose is left alone.
        let draft = "Division by zero is undefined.";
        let (text, report) = ground_answer("what is 5 / 0?", draft, true);
        assert_eq!(text, draft);
        assert!(report.hedged.is_empty());
    }

    #[test]
    fn bare_fraction_draft_corrected() {
        let (text, report) = ground_answer("what is 1/2?", "1/3", true);
        assert_eq!(text.trim(), "1/2");
        assert_eq!(report.corrected.len(), 1);
        let (text, report) = ground_answer("what is 1/2?", "1/2", true);
        assert_eq!(text.trim(), "1/2");
        assert!(report.corrected.is_empty());
        let (text, _) = ground_answer("what is 1/2?", ".25", true);
        assert_eq!(text.trim(), "1/2");
    }

    #[test]
    fn percent_of_grounded() {
        let traces = perceive("what is 15% of 240?");
        assert!(
            traces.iter().any(|t| t.value.map(|v| (v - 36.0).abs() < 1e-9).unwrap_or(false)),
            "{traces:?}"
        );
    }

    #[test]
    fn word_problem_perceive_single_verified_trace() {
        // Percent slot inside the story must not become a spurious
        // `20% = 0.2` expression trace next to the verified trace.
        let traces = perceive(
            "A meal costs $50. Sara adds a 20% tip. How much does she pay in total?",
        );
        assert_eq!(traces.len(), 1, "{traces:?}");
        assert_eq!(traces[0].value, Some(60.0));
        assert_eq!(traces[0].result_text, "$60");
        let traces = perceive(
            "Sara buys 3 notebooks at $4 each and 2 pens at $1.50 each. How much does she spend in total?",
        );
        assert_eq!(traces.len(), 1, "{traces:?}");
        assert_eq!(traces[0].value, Some(15.0));
    }

    #[test]
    fn word_problem_gate_corrects_wrong_answers() {
        let q = "Tom has 17 marbles. He loses 5 marbles and then finds 3 marbles. How many marbles does he have now?";
        let (text, report) = ground_answer(q, "The answer is 12.", true);
        assert_eq!(text, "The answer is 15.");
        assert_eq!(report.corrected.len(), 1);
        assert_eq!(report.calculations.len(), 1);
        assert!(report.untraced.is_empty(), "{report:?}");
        let (text, _) = ground_answer(q, "15", true);
        assert_eq!(text.trim(), "15");
        let (text, report) = ground_answer(q, "12", true);
        assert_eq!(text.trim(), "15");
        assert_eq!(report.corrected.len(), 1);
    }

    #[test]
    fn word_problem_abstention_leaves_no_trace() {
        // Approximation / distractor / phone: no verified trace, prose
        // is not rewritten, numerals are honestly untraced.
        for q in [
            "Sara buys about 3 notebooks at $4 each. How much does she spend in total?",
            "Sara has 5 marbles and 3 stickers. How many marbles does she have?",
            "Sara has 5 marbles. Call her at 555-123-4567. How many marbles does she have?",
        ] {
            assert!(perceive(q).is_empty(), "{q}: {:?}", perceive(q));
            let (text, report) = ground_answer(q, "The answer is 12.", true);
            assert_eq!(text, "The answer is 12.", "{q}");
            assert!(report.corrected.is_empty(), "{q}: {report:?}");
        }
    }


    #[test]
    fn bench_wrapper_perceives_and_bare_correction_is_bare_numeric() {
        // Trailing instruction after '?' (bench shape): perception and
        // the gate see the question itself; correction emits a bare
        // numeric with unit/currency stripped.
        let q = "Tom has 17 marbles. He loses 5 marbles and then finds 3 marbles. How many marbles does he have now?\nGive the final numeric answer.";
        let traces = perceive(q);
        assert_eq!(traces.len(), 1, "{traces:?}");
        assert_eq!(traces[0].value, Some(15.0));
        let (text, report) = ground_answer(q, "12", true);
        assert_eq!(text.trim(), "15");
        assert_eq!(report.corrected.len(), 1);
        let q = "A meal costs $50. Sara adds a 20% tip. How much does she pay in total?\nGive the final numeric answer.";
        let (text, _) = ground_answer(q, "55", true);
        assert_eq!(text.trim(), "60");
        // Same-line instruction and bare production prompt unchanged.
        let (text, _) = ground_answer(
            "what is 17 * 24? Give the final numeric answer.",
            "400",
            true,
        );
        assert_eq!(text.trim(), "408");
    }

    #[test]
    fn lone_fraction_and_signed_fragment_are_not_traces() {
        assert!(perceive("Sara eats 1/2 of a pizza. How much is left?").is_empty());
        assert!(perceive("The temperature is -5 degrees today.").is_empty());
        // A fraction inside a larger expression still computes.
        let traces = perceive("what is 1/2 + 1/3?");
        assert!(
            traces.iter().any(|t| t.value.map(|v| (v - 5.0 / 6.0).abs() < 1e-9).unwrap_or(false)),
            "{traces:?}"
        );
    }

    #[test]
    fn aqua_options_stripped_and_letter_mapped() {
        let q = "Question: Sara has 12 marbles. She buys 3 more marbles. How many marbles does she have?\nA. A)9\nB. B)15\nC. C)36\nD. D)4\nE. E)3\nAnswer with the letter of the correct choice.";
        let traces = perceive(q);
        assert_eq!(traces.len(), 1, "{traces:?}");
        assert_eq!(traces[0].value, Some(15.0));
        // AQuA-style draft with wrong letter+value maps to verified option.
        let (text, report) = ground_answer(q, "A. A)9", true);
        assert_eq!(text.trim(), "B. 15");
        assert_eq!(report.corrected.len(), 1);
        // Bare numeric draft maps to the matching letter (format only).
        let (text, report) = ground_answer(q, "15", true);
        assert_eq!(text.trim(), "B. 15");
        assert!(report.corrected.is_empty(), "{report:?}");
        // Letter-only and already-canonical drafts.
        let (text, _) = ground_answer(q, "B", true);
        assert_eq!(text.trim(), "B. 15");
        let (text, report) = ground_answer(q, "B. 15", true);
        assert_eq!(text.trim(), "B. 15");
        assert!(report.corrected.is_empty());
    }
}
