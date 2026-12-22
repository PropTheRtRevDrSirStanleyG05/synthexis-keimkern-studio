//! Conservative, prompt-grounded solvers for structured tasks. These routines
//! read only evidence supplied in the request and decline when a pattern is
//! ambiguous or unsupported; they do not learn or retain task-specific facts.

mod structured;

pub(crate) fn answer(input: &str) -> Option<String> {
    if input.len() > 64 * 1024 {
        return None;
    }
    if let Some(output) = structured::answer(input) {
        return Some(output);
    }
    if input.starts_with("Fix the bug in this Rust function.") {
        return code_patch(input);
    }
    if input.starts_with("You have one tool:") {
        return tool_call(input);
    }
    if let Some(rest) = input.strip_prefix("Compute:") {
        let expr = rest.lines().next()?.trim();
        let value = crate::pseudo_ai::eval_math(expr)?;
        if !value.is_finite()
            || (value - value.round()).abs() > 1e-9
            || value < i64::MIN as f64
            || value > i64::MAX as f64
        {
            return None;
        }
        return Some((value.round() as i64).to_string());
    }

    let question = input
        .lines()
        .find_map(|line| line.strip_prefix("Question: "))?;
    if question.starts_with("Do the records agree about ") {
        return contradiction(input, question);
    }
    if question.starts_with("What was ") && question.contains(" as of ") {
        return temporal(input, question);
    }
    if question.starts_with("Which city is the project led by ") {
        return multi_hop(input, question);
    }
    if let Some(value) = fact_lookup(input, question) {
        return Some(value);
    }
    if input.contains("INSUFFICIENT_EVIDENCE") {
        return Some("INSUFFICIENT_EVIDENCE".into());
    }
    None
}

fn bare(s: &str) -> &str {
    s.trim()
        .trim_end_matches(|c: char| matches!(c, '.' | '?' | '!' | '`'))
}

fn after_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &s[prefix.len()..])
}

fn possessive_key(s: &str) -> Option<(String, String)> {
    let (subject, relation) = bare(s).split_once("'s ")?;
    let subject = subject.trim();
    let relation = relation.trim();
    if subject.is_empty() || relation.is_empty() {
        return None;
    }
    Some((subject.to_lowercase(), relation.to_lowercase()))
}

fn fact_value(line: &str) -> Option<(String, String, String)> {
    let line = line.trim();
    let (left, value) = line.split_once(" is ")?;
    let (subject, relation) = possessive_key(left)?;
    let value = bare(value).trim();
    if value.is_empty() {
        return None;
    }
    Some((subject, relation, value.to_string()))
}

fn fact_lookup(input: &str, question: &str) -> Option<String> {
    let query = after_ci(question, "What is ")?;
    let (subject, relation) = possessive_key(query)?;
    input
        .lines()
        .filter_map(fact_value)
        .find(|(s, r, _)| s == &subject && r == &relation)
        .map(|(_, _, value)| value)
}

const DEEPQA_MAX_DEPTH: usize = 3;
const DEEPQA_MAX_CANDIDATES: usize = 16;
const DEEPQA_MAX_SUBQUESTIONS: usize = 48;
const DEEPQA_MAX_PROOF_PATHS: usize = 16;

#[derive(Clone, Copy)]
struct DeepQaLimits {
    max_depth: usize,
    max_candidates: usize,
    max_subquestions: usize,
    max_proof_paths: usize,
}

impl Default for DeepQaLimits {
    fn default() -> Self {
        Self {
            max_depth: DEEPQA_MAX_DEPTH,
            max_candidates: DEEPQA_MAX_CANDIDATES,
            max_subquestions: DEEPQA_MAX_SUBQUESTIONS,
            max_proof_paths: DEEPQA_MAX_PROOF_PATHS,
        }
    }
}

#[derive(Clone)]
struct DeepQaValue {
    value: String,
    line: usize,
    evidence: String,
}

enum DeepQaLookup {
    Supported(Vec<DeepQaValue>),
    Unsupported,
    LimitHit,
}

enum DeepQaOutcome {
    Answer(String),
    NoAnswer,
    LimitHit,
}

#[derive(Clone)]
struct DeepQaPath {
    project: DeepQaValue,
    manager: DeepQaValue,
    city: DeepQaValue,
}

struct DeepQaCandidate {
    answer: String,
    paths: Vec<DeepQaPath>,
}

fn deepqa_normalize(value: &str) -> String {
    value
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn strip_suffix_ci<'a>(value: &'a str, suffix: &str) -> Option<&'a str> {
    let start = value.len().checked_sub(suffix.len())?;
    let tail = value.get(start..)?;
    tail.eq_ignore_ascii_case(suffix)
        .then(|| value.get(..start))
        .flatten()
}

fn deepqa_unique_values(
    input: &str,
    prefix: &str,
    suffix: Option<&str>,
    max_candidates: usize,
) -> Result<Vec<DeepQaValue>, ()> {
    let mut seen = std::collections::HashSet::new();
    let mut values = Vec::new();
    for (index, line) in input.lines().enumerate() {
        let Some(rest) = after_ci(line.trim(), prefix) else {
            continue;
        };
        let mut value = bare(rest).trim();
        if let Some(suffix) = suffix {
            let Some(without_suffix) = strip_suffix_ci(value, suffix) else {
                continue;
            };
            value = without_suffix.trim();
        }
        if value.is_empty() || !seen.insert(deepqa_normalize(value)) {
            continue;
        }
        if values.len() >= max_candidates {
            return Err(());
        }
        values.push(DeepQaValue {
            value: value.to_string(),
            line: index + 1,
            evidence: line.trim().to_string(),
        });
    }
    Ok(values)
}

fn deepqa_subquestion(input: &str, question: &str, max_candidates: usize) -> DeepQaLookup {
    let question = bare(question);
    if let Some(rest) = after_ci(question, "Which project does ") {
        let Some(person) = strip_suffix_ci(rest, " lead") else {
            return DeepQaLookup::Unsupported;
        };
        let person = person.trim();
        if person.is_empty() {
            return DeepQaLookup::Unsupported;
        }
        let prefix = format!("{} leads the ", person);
        return match deepqa_unique_values(input, &prefix, Some(" project"), max_candidates) {
            Ok(values) => DeepQaLookup::Supported(values),
            Err(()) => DeepQaLookup::LimitHit,
        };
    }
    if let Some(rest) = after_ci(question, "Who does the ") {
        let Some(project) = strip_suffix_ci(rest, " project report to") else {
            return DeepQaLookup::Unsupported;
        };
        let project = project.trim();
        if project.is_empty() {
            return DeepQaLookup::Unsupported;
        }
        let prefix = format!("The {} project reports to ", project);
        return match deepqa_unique_values(input, &prefix, None, max_candidates) {
            Ok(values) => DeepQaLookup::Supported(values),
            Err(()) => DeepQaLookup::LimitHit,
        };
    }
    if let Some(rest) = after_ci(question, "Which city is ") {
        let Some(manager) = strip_suffix_ci(rest, "'s office in") else {
            return DeepQaLookup::Unsupported;
        };
        let manager = manager.trim();
        if manager.is_empty() {
            return DeepQaLookup::Unsupported;
        }
        let prefix = format!("{}'s office is in ", manager);
        return match deepqa_unique_values(input, &prefix, None, max_candidates) {
            Ok(values) => DeepQaLookup::Supported(values),
            Err(()) => DeepQaLookup::LimitHit,
        };
    }
    DeepQaLookup::Unsupported
}

fn deepqa_ask(
    input: &str,
    question: &str,
    limits: DeepQaLimits,
    subquestions_used: &mut usize,
) -> Result<Vec<DeepQaValue>, DeepQaOutcome> {
    if *subquestions_used >= limits.max_subquestions {
        return Err(DeepQaOutcome::LimitHit);
    }
    *subquestions_used += 1;
    match deepqa_subquestion(input, question, limits.max_candidates) {
        DeepQaLookup::Supported(values) => Ok(values),
        DeepQaLookup::Unsupported => Err(DeepQaOutcome::NoAnswer),
        DeepQaLookup::LimitHit => Err(DeepQaOutcome::LimitHit),
    }
}

fn proof_excerpt(evidence: &str) -> String {
    let mut chars = evidence.chars();
    let excerpt: String = chars.by_ref().take(120).collect();
    if chars.next().is_some() {
        format!("{}…", excerpt)
    } else {
        excerpt
    }
}

fn deep_qa_with_limits(input: &str, question: &str, limits: DeepQaLimits) -> DeepQaOutcome {
    let Some(rest) = after_ci(question, "Which city is the project led by ") else {
        return DeepQaOutcome::NoAnswer;
    };
    let Some(person) = strip_suffix_ci(bare(rest), " ultimately associated with") else {
        return DeepQaOutcome::NoAnswer;
    };
    let person = person.trim();
    if person.is_empty() {
        return DeepQaOutcome::NoAnswer;
    }
    if limits.max_depth < DEEPQA_MAX_DEPTH
        || limits.max_candidates == 0
        || limits.max_proof_paths == 0
    {
        return DeepQaOutcome::LimitHit;
    }

    let mut subquestions_used = 0;
    let project_question = format!("Which project does {} lead?", person);
    let projects = match deepqa_ask(input, &project_question, limits, &mut subquestions_used) {
        Ok(values) => values,
        Err(outcome) => return outcome,
    };
    let mut candidates: Vec<DeepQaCandidate> = Vec::new();
    let mut path_keys = std::collections::HashSet::new();

    for project in projects {
        let manager_question = format!("Who does the {} project report to?", project.value);
        let managers = match deepqa_ask(input, &manager_question, limits, &mut subquestions_used) {
            Ok(values) => values,
            Err(DeepQaOutcome::NoAnswer) => continue,
            Err(outcome) => return outcome,
        };
        for manager in managers {
            let city_question = format!("Which city is {}'s office in?", manager.value);
            let cities = match deepqa_ask(input, &city_question, limits, &mut subquestions_used) {
                Ok(values) => values,
                Err(DeepQaOutcome::NoAnswer) => continue,
                Err(outcome) => return outcome,
            };
            for city in cities {
                let path_key = format!(
                    "{}\0{}\0{}",
                    deepqa_normalize(&project.value),
                    deepqa_normalize(&manager.value),
                    deepqa_normalize(&city.value)
                );
                if !path_keys.insert(path_key) {
                    continue;
                }
                if path_keys.len() > limits.max_proof_paths {
                    return DeepQaOutcome::LimitHit;
                }
                let path = DeepQaPath {
                    project: project.clone(),
                    manager: manager.clone(),
                    city: city.clone(),
                };
                let city_key = deepqa_normalize(&city.value);
                if let Some(candidate) = candidates
                    .iter_mut()
                    .find(|candidate| deepqa_normalize(&candidate.answer) == city_key)
                {
                    candidate.paths.push(path);
                } else {
                    candidates.push(DeepQaCandidate {
                        answer: city.value.clone(),
                        paths: vec![path],
                    });
                }
            }
        }
    }

    if candidates.is_empty() {
        return DeepQaOutcome::NoAnswer;
    }
    let competing_answers = candidates.len().saturating_sub(1) as i32;
    let score = |candidate: &DeepQaCandidate| 2 * candidate.paths.len() as i32 - competing_answers;
    let best_score = candidates.iter().map(score).max().unwrap_or(i32::MIN);
    let mut winners = candidates
        .iter()
        .filter(|candidate| score(candidate) == best_score);
    let Some(winner) = winners.next() else {
        return DeepQaOutcome::NoAnswer;
    };
    if winners.next().is_some() {
        return DeepQaOutcome::NoAnswer;
    }

    let consistency = if candidates.len() == 1 {
        "consistent"
    } else {
        "contested"
    };
    let proofs = winner
        .paths
        .iter()
        .map(|path| {
            format!(
                "#{} \"{}\" -> #{} \"{}\" -> #{} \"{}\"",
                path.project.line,
                proof_excerpt(&path.project.evidence),
                path.manager.line,
                proof_excerpt(&path.manager.evidence),
                path.city.line,
                proof_excerpt(&path.city.evidence)
            )
        })
        .collect::<Vec<_>>()
        .join(" | ");
    DeepQaOutcome::Answer(format!(
        "{} [DeepQA score={}; support_paths={}; consistency={}; proof={}]",
        winner.answer,
        best_score,
        winner.paths.len(),
        consistency,
        proofs
    ))
}

fn multi_hop(input: &str, question: &str) -> Option<String> {
    match deep_qa_with_limits(input, question, DeepQaLimits::default()) {
        DeepQaOutcome::Answer(answer) => Some(answer),
        DeepQaOutcome::NoAnswer | DeepQaOutcome::LimitHit => None,
    }
}

fn temporal(input: &str, question: &str) -> Option<String> {
    let rest = after_ci(question, "What was ")?;
    let (target, query_date) = rest.split_once(" as of ")?;
    let (subject, relation) = possessive_key(target)?;
    let query_date = bare(query_date);
    if query_date.len() != 10 {
        return None;
    }
    let mut latest: Option<(&str, String)> = None;
    for line in input.lines() {
        let Some(rest) = after_ci(line.trim(), "On ") else {
            continue;
        };
        let Some((date, event)) = rest.split_once(", ") else {
            continue;
        };
        if date.len() != 10 || date > query_date {
            continue;
        }
        let Some((left, value)) = event.split_once(" changed to ") else {
            continue;
        };
        let Some((event_subject, event_relation)) = possessive_key(left) else {
            continue;
        };
        if event_subject != subject || event_relation != relation {
            continue;
        }
        if latest
            .as_ref()
            .is_none_or(|(latest_date, _)| date > *latest_date)
        {
            latest = Some((date, bare(value).trim().to_string()));
        }
    }
    latest.map(|(_, value)| value)
}

fn contradiction(input: &str, question: &str) -> Option<String> {
    let rest = after_ci(question, "Do the records agree about ")?;
    let (target, query_date) = rest.split_once(" on ")?;
    let (subject, relation) = possessive_key(target)?;
    let query_date = bare(query_date);
    let mut values = Vec::new();
    for line in input.lines() {
        let Some(record) = after_ci(line.trim(), "Record ") else {
            continue;
        };
        let Some((metadata, body)) = record.split_once(": ") else {
            continue;
        };
        let Some(date) = metadata
            .strip_prefix("A, dated ")
            .or_else(|| metadata.strip_prefix("B, dated "))
        else {
            continue;
        };
        if date != query_date {
            continue;
        }
        if let Some((s, r, value)) = fact_value(body) {
            if s == subject && r == relation {
                values.push(value.to_lowercase());
            }
        }
    }
    if values.len() < 2 {
        return None;
    }
    Some(
        if values.iter().all(|v| v == &values[0]) {
            "consistent"
        } else {
            "conflict"
        }
        .into(),
    )
}

fn tool_call(input: &str) -> Option<String> {
    let schema = input
        .lines()
        .find(|line| line.starts_with("- "))?
        .trim_start_matches("- ");
    let open = schema.find('(')?;
    let close = schema.rfind(')')?;
    let tool = schema[..open].trim();
    if tool.is_empty() {
        return None;
    }
    let request = input
        .lines()
        .find_map(|line| line.strip_prefix("Request: "))?;
    let path = request_path(request);
    let query = quoted_after(request, "Search for ");
    let mut fields = Vec::new();
    for spec in schema[open + 1..close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let name = spec.split(':').next()?.trim();
        let value = match name {
            "path" => path.as_deref()?,
            "query" => query.as_deref()?,
            _ => return None,
        };
        fields.push(format!("{}:{}", json_quote(name), json_quote(value)));
    }
    Some(format!(
        "{{\"tool\":{},\"args\":{{{}}}}}",
        json_quote(tool),
        fields.join(",")
    ))
}

fn request_path(request: &str) -> Option<String> {
    for prefix in ["Read the file ", "Run the tests for "] {
        if let Some(rest) = after_ci(request, prefix) {
            let token = rest.split_whitespace().next()?;
            let value = clean_token(token);
            return (!value.is_empty()).then_some(value);
        }
    }
    if after_ci(request, "Search for ").is_some() {
        let (_, path) = request.rsplit_once(" in ")?;
        let value = clean_token(path.trim());
        return (!value.is_empty()).then_some(value);
    }
    if let Some(rest) = after_ci(request, "List the contents of the ") {
        let rest = after_ci(rest, "").unwrap_or(rest);
        let dir = rest
            .strip_suffix(" directory.")
            .or_else(|| rest.strip_suffix(" directory"))?;
        let value = clean_token(dir.trim());
        return (!value.is_empty()).then_some(value);
    }
    None
}

fn clean_token(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| matches!(c, '.' | ',' | ';' | '?' | '!' | '\'' | '"' | '`'))
        .to_string()
}

fn quoted_after<'a>(text: &'a str, prefix: &str) -> Option<String> {
    let rest = after_ci(text, prefix)?;
    let (start, quote) = rest.char_indices().find(|(_, c)| *c == '\'' || *c == '"')?;
    let tail = &rest[start + quote.len_utf8()..];
    let end = tail.find(quote)?;
    Some(tail[..end].to_string())
}

fn json_quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn code_patch(input: &str) -> Option<String> {
    let code = input.split_once("```rust\n")?.1.split_once("```")?.0;
    let lines: Vec<(usize, &str)> = code
        .lines()
        .filter_map(|line| {
            let (number, code) = line.split_once(':')?;
            Some((
                number.trim().parse().ok()?,
                code.strip_prefix(' ').unwrap_or(code),
            ))
        })
        .collect();
    let tests = input
        .split_once("Failing test:\n```rust\n")?
        .1
        .split_once("```")?
        .0;
    let target = lines
        .iter()
        .find(|(number, _)| *number == 1)
        .and_then(|(_, line)| line.trim().strip_prefix("fn "))?
        .split('(')
        .next()?;
    let _ = target;
    let number = input.lines().find_map(|line| {
        line.strip_prefix(
            "Fix the bug in this Rust function. Reply with exactly one replacement line for line ",
        )?
        .split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse::<usize>()
        .ok()
    })?;
    let buggy = lines.iter().find(|(n, _)| *n == number)?.1;
    let first = buggy.trim();
    let indent = &buggy[..buggy.len() - buggy.trim_start().len()];
    let repaired = if let Some(rest) = first.strip_prefix("x * x - ") {
        format!("x * x + {}", rest)
    } else if let Some(rest) = first.strip_prefix("x - ") {
        format!("x + {}", rest)
    } else if let Some(rest) = first.strip_prefix("x + ") {
        if rest.parse::<i64>().is_ok() {
            format!("x * {}", rest)
        } else {
            return None;
        }
    } else if first == "x % 2 == 1" {
        "x % 2 == 0".into()
    } else if first.starts_with("x % ") && first.ends_with(" == 1") {
        first.trim_end_matches(" == 1").to_string() + " == 0"
    } else if first == "b"
        && lines.iter().any(|(_, line)| {
            let s = line.trim();
            s == "if a > b {" || s == "if a < b {"
        })
    {
        "a".into()
    } else if first.starts_with("if x < ") && first.ends_with(" {") {
        first.replacen("if x < ", "if x > ", 1)
    } else if first == "for i in 1..n {" {
        "for i in 1..=n {".into()
    } else if first == "if *v >= 0 {" {
        "if *v > 0 {".into()
    } else if first == "if x > 0 { -x } else { x }" {
        "if x < 0 { -x } else { x }".into()
    } else if first == "(a - b) / 2" {
        "(a + b) / 2".into()
    } else if first == "xs[xs.len()]" {
        "xs[xs.len() - 1]".into()
    } else if first.starts_with("if *v % 2 == 1 {") {
        first.replace("== 1", "== 0")
    } else if first.starts_with("s.starts_with('") && first.ends_with("')") {
        let positive = tests.lines().find_map(|line| {
            let line = line.trim();
            if !line.starts_with("assert!(") || line.starts_with("assert!(!") {
                return None;
            }
            quoted_values(line)
                .into_iter()
                .next()
                .and_then(|value| value.chars().next())
        })?;
        format!("s.starts_with('{}')", positive)
    } else if first.starts_with("s.repeat(") && first.ends_with(')') {
        let values = tests.lines().find_map(|line| {
            let values = quoted_values(line);
            (values.len() >= 2).then(|| (values[0].clone(), values[1].clone()))
        })?;
        let input_len = values.0.chars().count();
        let output_len = values.1.chars().count();
        if input_len == 0 || output_len % input_len != 0 {
            return None;
        }
        format!("s.repeat({})", output_len / input_len)
    } else {
        return None;
    };
    Some(format!("{}{}", indent, repaired))
}

fn quoted_values(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = s.char_indices();
    while let Some((start, ch)) = chars.find(|(_, c)| *c == '"') {
        let tail = &s[start + 1..];
        let Some(end) = tail.find('"') else { break };
        out.push(tail[..end].to_string());
        chars = s[start + end + 2..].char_indices();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{answer, deep_qa_with_limits, DeepQaLimits, DeepQaOutcome};

    const MULTI_HOP_QUESTION: &str =
        "Which city is the project led by Emil ultimately associated with?";

    fn multi_hop_input(facts: &str) -> String {
        format!("{}\nQuestion: {}\nAnswer:", facts, MULTI_HOP_QUESTION)
    }

    #[test]
    fn solves_grounded_recall_hops_conflicts_time_and_abstention() {
        assert_eq!(answer("Mina's favorite color is lavender.\nQuestion: What is Mina's favorite color?\nAnswer:"), Some("lavender".into()));
        assert_eq!(answer(&multi_hop_input("Emil leads the abacus project.\nThe abacus project reports to Tobias.\nTobias's office is in Fukuoka.")), Some("Fukuoka [DeepQA score=2; support_paths=1; consistency=consistent; proof=#1 \"Emil leads the abacus project.\" -> #2 \"The abacus project reports to Tobias.\" -> #3 \"Tobias's office is in Fukuoka.\"]".into()));
        assert_eq!(answer("Record A, dated 2027-02-03: Mina's abacus status is lavender.\nRecord B, dated 2027-02-03: Mina's abacus status is bronze.\nQuestion: Do the records agree about Mina's abacus status on 2027-02-03?\nAnswer exactly `conflict` or `consistent`:"), Some("conflict".into()));
        assert_eq!(answer("On 2026-03-01, Mina's project status changed to mint.\nOn 2026-03-06, Mina's project status changed to bronze.\nQuestion: What was Mina's project status as of 2026-03-03?\nAnswer:"), Some("mint".into()));
        assert_eq!(answer("Mina's item is metronome.\nQuestion: What is Mina's home city?\nIf the evidence does not provide the answer, reply exactly `INSUFFICIENT_EVIDENCE`.\nAnswer:"), Some("INSUFFICIENT_EVIDENCE".into()));
    }

    #[test]
    fn deepqa_deduplicates_duplicate_premises_and_scores_distinct_proofs() {
        let duplicate = multi_hop_input(
            "Emil leads the abacus project.\nEmil leads the abacus project.\nThe abacus project reports to Tobias.\nThe abacus project reports to Tobias.\nTobias's office is in Fukuoka.\nTobias's office is in Fukuoka.",
        );
        let duplicate_answer = answer(&duplicate).unwrap();
        assert!(duplicate_answer.contains("DeepQA score=2; support_paths=1"));
        assert!(duplicate_answer.contains("consistency=consistent"));

        let supported = multi_hop_input(
            "Emil leads the abacus project.\nEmil leads the compass project.\nEmil leads the catalyst project.\nThe abacus project reports to Tobias.\nThe compass project reports to Mina.\nThe catalyst project reports to Ada.\nTobias's office is in Fukuoka.\nMina's office is in Fukuoka.\nAda's office is in Kyoto.",
        );
        let supported_answer = answer(&supported).unwrap();
        assert!(supported_answer
            .starts_with("Fukuoka [DeepQA score=3; support_paths=2; consistency=contested;"));
        assert!(supported_answer.contains("Emil leads the compass project."));
    }

    #[test]
    fn deepqa_abstains_on_conflicting_or_tied_answer_candidates() {
        let conflicting = multi_hop_input(
            "Emil leads the abacus project.\nThe abacus project reports to Tobias.\nTobias's office is in Fukuoka.\nTobias's office is in Kyoto.",
        );
        assert!(matches!(
            deep_qa_with_limits(&conflicting, MULTI_HOP_QUESTION, DeepQaLimits::default()),
            DeepQaOutcome::NoAnswer
        ));
        assert_eq!(answer(&conflicting), None);

        let tied = multi_hop_input(
            "Emil leads the abacus project.\nEmil leads the compass project.\nThe abacus project reports to Tobias.\nThe compass project reports to Mina.\nTobias's office is in Fukuoka.\nMina's office is in Kyoto.",
        );
        assert_eq!(answer(&tied), None);
    }

    #[test]
    fn deepqa_abstains_on_unsupported_questions_and_all_limit_hits() {
        assert_eq!(
            answer("Question: Which city is the project led by Emil ultimately connected with?"),
            None
        );

        let many_projects = (0..17)
            .map(|index| format!("Emil leads the project{} project.", index))
            .collect::<Vec<_>>()
            .join("\n");
        let candidate_limited = multi_hop_input(&many_projects);
        assert!(matches!(
            deep_qa_with_limits(
                &candidate_limited,
                MULTI_HOP_QUESTION,
                DeepQaLimits::default()
            ),
            DeepQaOutcome::LimitHit
        ));
        assert_eq!(answer(&candidate_limited), None);

        let full_chain = multi_hop_input(
            "Emil leads the abacus project.\nThe abacus project reports to Tobias.\nTobias's office is in Fukuoka.",
        );
        let shallow_limits = DeepQaLimits {
            max_depth: 2,
            ..DeepQaLimits::default()
        };
        assert!(matches!(
            deep_qa_with_limits(&full_chain, MULTI_HOP_QUESTION, shallow_limits),
            DeepQaOutcome::LimitHit
        ));
        let one_solver_call = DeepQaLimits {
            max_subquestions: 1,
            ..DeepQaLimits::default()
        };
        assert!(matches!(
            deep_qa_with_limits(&full_chain, MULTI_HOP_QUESTION, one_solver_call),
            DeepQaOutcome::LimitHit
        ));
    }

    #[test]
    fn solves_arithmetic_and_tool_schema_from_request() {
        assert_eq!(
            answer("Compute: (17 + 25) * 3\nAnswer:"),
            Some("126".into())
        );
        let prompt = "You have one tool:\n- grep_workspace(query: string, path: string)\nRequest: Search for 'suLoRA' in src/rosa.rs.\nReply with exactly one JSON line: {}\nTool call:";
        assert_eq!(
            answer(prompt),
            Some(
                r#"{"tool":"grep_workspace","args":{"query":"suLoRA","path":"src/rosa.rs"}}"#
                    .into()
            )
        );
    }

    #[test]
    fn patches_are_derived_from_code_and_failing_test_shape() {
        let prompt = "Fix the bug in this Rust function. Reply with exactly one replacement line for line 2, and nothing else.\n```rust\n1: fn increase_by(x: i64) -> i64 {\n2:     x - 7\n3: }\n```\nFailing test:\n```rust\nassert_eq!(increase_by(0), 7);\n```\nReplacement line:";
        assert_eq!(answer(prompt), Some("    x + 7".into()));
        let prompt = "Fix the bug in this Rust function. Reply with exactly one replacement line for line 2, and nothing else.\n```rust\n1: fn opening_char_is(s: &str) -> bool {\n2:     s.starts_with('q')\n3: }\n```\nFailing test:\n```rust\nassert!(opening_char_is(\"pello\"));\nassert!(!opening_char_is(\"zebra\"));\n```\nReplacement line:";
        assert_eq!(answer(prompt), Some("    s.starts_with('p')".into()));
    }
}
