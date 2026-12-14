//! Parseable-answer voting helpers for opt-in generation self-consistency.
//!
//! This is deliberately separate from prompt-level self-refinement: it does
//! not critique or rewrite drafts. It identifies a small set of answer formats
//! and selects a generated sample only when independent samples yield a strict
//! majority for the same extracted answer. Unsupported prompts and ambiguous
//! outputs decline so callers can retain ordinary single-sample generation.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnswerKind {
    Number,
    Boolean,
    Choice,
}

impl AnswerKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::Choice => "multiple-choice",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoteResult {
    pub kind: AnswerKind,
    pub parseable_samples: usize,
    pub selected_index: usize,
    pub answer: Option<String>,
    pub votes: usize,
    pub strict_majority: bool,
}

/// Recognize only task descriptions that explicitly request, or strongly imply,
/// a compact numeric, Boolean, or multiple-choice answer.
pub fn parseable_answer_kind(prompt: &str) -> Option<AnswerKind> {
    let lower = prompt.to_ascii_lowercase();
    if lower.contains("which option")
        || lower.contains("which choice")
        || lower.contains("multiple choice")
        || lower.contains("choose one")
        || lower.contains("select one")
        || (lower.contains("which of the following") && has_choice_markers(&lower))
    {
        return Some(AnswerKind::Choice);
    }
    if lower.contains("yes or no")
        || lower.contains("true or false")
        || lower.contains("answer yes/no")
        || lower.contains("answer yes or no")
    {
        return Some(AnswerKind::Boolean);
    }
    if [
        "answer with only a number",
        "answer with a number",
        "numeric answer",
        "number only",
        "give only the number",
        "return only a number",
        "as a number",
        "how many",
        "how much",
        "what percentage",
        "calculate",
        "compute",
        "evaluate",
    ]
    .iter()
    .any(|cue| lower.contains(cue))
        || has_arithmetic_expression(&lower)
    {
        return Some(AnswerKind::Number);
    }
    None
}

fn has_choice_markers(prompt: &str) -> bool {
    (b'A'..=b'D')
        .filter(|label| {
            let upper = *label as char;
            prompt.contains(&format!("({upper})"))
                || prompt.contains(&format!("{upper}."))
                || prompt.contains(&format!("{upper})"))
        })
        .count()
        >= 2
}

fn has_arithmetic_expression(prompt: &str) -> bool {
    let mut digits = 0usize;
    let mut operator = false;
    let mut previous_digit = false;
    for character in prompt.chars() {
        if character.is_ascii_digit() {
            if !previous_digit {
                digits += 1;
            }
            previous_digit = true;
        } else {
            if matches!(character, '+' | '*' | '/' | '^' | '%')
                || (character == '-' && previous_digit)
            {
                operator = true;
            }
            previous_digit = false;
        }
    }
    digits >= 2 && operator
}

fn answer_tail(candidate: &str) -> Option<&str> {
    let lines: Vec<&str> = candidate
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    for line in lines.iter().rev() {
        let lower = line.to_ascii_lowercase();
        for marker in ["final answer:", "answer:", "result:", "choice:"] {
            if let Some(index) = lower.rfind(marker) {
                return Some(line[index + marker.len()..].trim());
            }
        }
    }
    if let Some(start) = candidate.rfind("\\boxed{") {
        let inside = &candidate[start + "\\boxed{".len()..];
        if let Some(end) = inside.find('}') {
            return Some(inside[..end].trim());
        }
    }
    lines.last().copied()
}

fn canonical_number(raw: &str) -> Option<String> {
    let mut value = raw
        .trim()
        .trim_matches(['`', '$', '(', ')', '[', ']', '{', '}', ';', ':'])
        .replace(',', "");
    value = value.replace('−', "-");
    let is_percent = value.ends_with('%');
    if is_percent {
        value.pop();
    }
    let value = value.trim();
    let number = value
        .parse::<f64>()
        .or_else(|_| value.strip_suffix('.').unwrap_or(value).parse::<f64>())
        .ok()?;
    if !number.is_finite() {
        return None;
    }
    let mut canonical = format!("{number:.12}");
    canonical = canonical
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string();
    if canonical == "-0" || canonical.is_empty() {
        canonical = "0".to_string();
    }
    if is_percent {
        canonical.push('%');
    }
    Some(canonical)
}

fn canonical_boolean(raw: &str) -> Option<String> {
    let lower = raw
        .trim()
        .trim_matches(['*', '`', '"', '\'', '(', ')', '[', ']', ':', '.', ',', ';'])
        .to_ascii_lowercase();
    let first = lower.split_whitespace().next()?;
    let first = first.trim_matches(['*', '`', '"', '\'', '(', ')', '[', ']', ':', '.', ',', ';']);
    match first {
        "yes" | "true" => Some("true".to_string()),
        "no" | "false" => Some("false".to_string()),
        _ => {
            for phrase in ["answer is yes", "answer: yes", "answer is no", "answer: no"] {
                if lower.contains(phrase) {
                    return Some(
                        if phrase.ends_with("yes") {
                            "true"
                        } else {
                            "false"
                        }
                        .into(),
                    );
                }
            }
            None
        }
    }
}

fn canonical_choice(raw: &str) -> Option<String> {
    let mut value = raw.trim().to_ascii_uppercase();
    for prefix in ["THE ANSWER IS ", "ANSWER IS ", "OPTION ", "CHOICE "] {
        if value.starts_with(prefix) {
            value = value[prefix.len()..].trim().to_string();
            break;
        }
    }
    let label = value
        .trim_matches([
            '*', '`', '"', '\'', '(', ')', '[', ']', '{', '}', ':', '.', ',', ';',
        ])
        .trim();
    (label.len() == 1 && matches!(label.as_bytes()[0], b'A'..=b'D')).then(|| label.to_string())
}

/// Extract the compact answer key from a candidate response for a recognized
/// task type. Long free-form responses are never compared as strings.
pub fn extract_answer(kind: AnswerKind, candidate: &str) -> Option<String> {
    if candidate.len() > 32_768 {
        return None;
    }
    let mut raw = answer_tail(candidate)?;
    if let Some(start) = raw.rfind("\\boxed{") {
        let inside = &raw[start + "\\boxed{".len()..];
        if let Some(end) = inside.find('}') {
            raw = &inside[..end];
        }
    }
    match kind {
        AnswerKind::Number => canonical_number(raw),
        AnswerKind::Boolean => canonical_boolean(raw),
        AnswerKind::Choice => canonical_choice(raw),
    }
}

/// Vote over independent candidate texts. The earliest sample wins ties for
/// deterministic reporting, but is returned as a consensus selection only if
/// the winning normalized answer has a strict majority of all requested draws.
pub fn vote(kind: AnswerKind, candidates: &[String]) -> VoteResult {
    let parsed: Vec<(usize, String)> = candidates
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| {
            extract_answer(kind, candidate).map(|answer| (index, answer))
        })
        .collect();
    let mut groups: Vec<(String, usize, usize)> = Vec::new();
    for (index, answer) in &parsed {
        if let Some(group) = groups.iter_mut().find(|group| group.0 == *answer) {
            group.1 += 1;
        } else {
            groups.push((answer.clone(), 1, *index));
        }
    }
    groups.sort_by(|left, right| right.1.cmp(&left.1).then(left.2.cmp(&right.2)));
    let winner = groups.first();
    let votes = winner.map_or(0, |group| group.1);
    let strict_majority = !candidates.is_empty() && votes * 2 > candidates.len();
    VoteResult {
        kind,
        parseable_samples: parsed.len(),
        selected_index: if strict_majority {
            winner.map_or(0, |group| group.2)
        } else {
            0
        },
        answer: strict_majority
            .then(|| winner.map(|group| group.0.clone()))
            .flatten(),
        votes,
        strict_majority,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_only_bounded_answer_shapes() {
        assert_eq!(
            parseable_answer_kind("Compute 17 + 25 and answer with only a number."),
            Some(AnswerKind::Number)
        );
        assert_eq!(
            parseable_answer_kind("Is the statement true or false?"),
            Some(AnswerKind::Boolean)
        );
        assert_eq!(
            parseable_answer_kind("Which option is correct: (A) x, (B) y?"),
            Some(AnswerKind::Choice)
        );
        assert_eq!(parseable_answer_kind("Explain quantum entanglement."), None);
    }

    #[test]
    fn extracts_labeled_numeric_boolean_and_choice_answers() {
        assert_eq!(
            extract_answer(AnswerKind::Number, "Work shown.\\nFinal answer: 42.0"),
            Some("42".into())
        );
        assert_eq!(
            extract_answer(AnswerKind::Number, "\\boxed{−1.250}"),
            Some("-1.25".into())
        );
        assert_eq!(
            extract_answer(AnswerKind::Number, "Final answer: .5"),
            Some("0.5".into())
        );
        assert_eq!(
            extract_answer(AnswerKind::Number, "Final answer: \\boxed{2.75}"),
            Some("2.75".into())
        );
        assert_eq!(
            extract_answer(AnswerKind::Boolean, "No, the claim is false."),
            Some("false".into())
        );
        assert_eq!(
            extract_answer(AnswerKind::Choice, "The answer is (C)."),
            Some("C".into())
        );
        assert_eq!(
            extract_answer(AnswerKind::Number, "The answer is unclear."),
            None
        );
    }

    #[test]
    fn requires_strict_majority_and_breaks_ties_by_first_sample() {
        let candidates = vec![
            "Answer: 4".into(),
            "Final answer: 4.0".into(),
            "Answer: 5".into(),
        ];
        let result = vote(AnswerKind::Number, &candidates);
        assert!(result.strict_majority);
        assert_eq!(result.answer.as_deref(), Some("4"));
        assert_eq!(result.selected_index, 0);
        assert_eq!(result.votes, 2);

        let tied = vec!["A".into(), "B".into()];
        let result = vote(AnswerKind::Choice, &tied);
        assert!(!result.strict_majority);
        assert_eq!(result.selected_index, 0);
        assert_eq!(result.answer, None);
        assert_eq!(result.parseable_samples, 2);
    }

    #[test]
    fn malformed_or_oversized_candidates_are_not_voted() {
        assert_eq!(canonical_number("NaN"), None);
        assert_eq!(extract_answer(AnswerKind::Boolean, "Maybe"), None);
        assert_eq!(extract_answer(AnswerKind::Choice, "E"), None);
        assert_eq!(
            extract_answer(AnswerKind::Number, &"1".repeat(32_769)),
            None
        );
    }
}
