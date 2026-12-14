//! Bounded congruence closure for training-free ground equality reasoning.
//!
//! The solver reasons only about caller-supplied ground equalities,
//! disequalities, and uninterpreted function applications. It implements the
//! congruence rule (`a=b` implies `f(a)=f(b)`) and does not infer that two
//! terms are unequal merely because their equality was not supplied or
//! derived.
use std::collections::HashMap;

const MAX_QUERY_BYTES: usize = 8192;
const MAX_RELATIONS: usize = 256;
const MAX_TERMS: usize = 512;
const MAX_ARITY: usize = 16;
const MAX_DEPTH: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub struct EqualityAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

pub const MECHANISMS: &[&str] = &["congruence-closure-equality"];

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Term {
    Atom(String),
    App(String, Vec<Term>),
}

struct TermParser {
    chars: Vec<char>,
    position: usize,
}

impl TermParser {
    fn new(text: &str) -> Self {
        Self {
            chars: text.chars().collect(),
            position: 0,
        }
    }

    fn skip_space(&mut self) {
        while self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_whitespace())
        {
            self.position += 1;
        }
    }

    fn eat(&mut self, expected: char) -> bool {
        self.skip_space();
        if self.chars.get(self.position) == Some(&expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn parse(mut self) -> Option<Term> {
        let term = self.parse_term(0)?;
        self.skip_space();
        (self.position == self.chars.len()).then_some(term)
    }

    fn parse_term(&mut self, depth: usize) -> Option<Term> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_space();
        let start = self.position;
        while self
            .chars
            .get(self.position)
            .is_some_and(|character| character.is_ascii_alphanumeric() || *character == '_')
        {
            self.position += 1;
        }
        if start == self.position {
            return None;
        }
        let name = self.chars[start..self.position]
            .iter()
            .collect::<String>()
            .to_ascii_lowercase();
        if !self.eat('(') {
            return Some(Term::Atom(name));
        }
        let mut arguments = Vec::new();
        if self.eat(')') {
            return Some(Term::App(name, arguments));
        }
        loop {
            arguments.push(self.parse_term(depth + 1)?);
            if arguments.len() > MAX_ARITY {
                return None;
            }
            if self.eat(')') {
                break;
            }
            if !self.eat(',') {
                return None;
            }
        }
        Some(Term::App(name, arguments))
    }
}

fn split_top_level(text: &str, separator: char) -> Option<Vec<&str>> {
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut parts = Vec::new();
    for (index, character) in text.char_indices() {
        match character {
            '(' => depth = depth.checked_add(1)?,
            ')' => {
                depth = depth.checked_sub(1)?;
            }
            current if current == separator && depth == 0 => {
                let part = text[start..index].trim();
                if part.is_empty() {
                    return None;
                }
                parts.push(part);
                start = index + character.len_utf8();
            }
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    let last = text[start..].trim();
    if last.is_empty() {
        return None;
    }
    parts.push(last);
    Some(parts)
}

fn parse_relation(text: &str, expected_not_equal: bool) -> Option<(Term, Term)> {
    let mut depth = 0usize;
    let mut operator = None;
    for (index, character) in text.char_indices() {
        match character {
            '(' => depth = depth.checked_add(1)?,
            ')' => depth = depth.checked_sub(1)?,
            '=' if depth == 0 => {
                if operator.is_some() {
                    return None;
                }
                let not_equal = index > 0 && text.as_bytes()[index - 1] == b'!';
                let left_end = if not_equal { index - 1 } else { index };
                operator = Some((left_end, index + 1, not_equal));
            }
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    let (left_end, right_start, not_equal) = operator?;
    if not_equal != expected_not_equal {
        return None;
    }
    let left = TermParser::new(text[..left_end].trim()).parse()?;
    let right = TermParser::new(text[right_start..].trim()).parse()?;
    Some((left, right))
}

#[derive(Default)]
struct TermTable {
    ids: HashMap<Term, usize>,
    terms: Vec<Term>,
}

impl TermTable {
    fn intern(&mut self, term: &Term) -> Option<usize> {
        if let Some(&id) = self.ids.get(term) {
            return Some(id);
        }
        if self.terms.len() >= MAX_TERMS {
            return None;
        }
        if let Term::App(_, arguments) = term {
            for argument in arguments {
                self.intern(argument)?;
            }
        }
        let id = self.terms.len();
        self.terms.push(term.clone());
        self.ids.insert(term.clone(), id);
        Some(id)
    }
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size).collect(),
            rank: vec![0; size],
        }
    }

    fn find(&mut self, value: usize) -> usize {
        if self.parent[value] != value {
            self.parent[value] = self.find(self.parent[value]);
        }
        self.parent[value]
    }

    fn union(&mut self, left: usize, right: usize) -> bool {
        let mut left = self.find(left);
        let mut right = self.find(right);
        if left == right {
            return false;
        }
        if self.rank[left] < self.rank[right] {
            std::mem::swap(&mut left, &mut right);
        }
        self.parent[right] = left;
        if self.rank[left] == self.rank[right] {
            self.rank[left] = self.rank[left].saturating_add(1);
        }
        true
    }
}

fn collect_relations(text: &str, expected_not_equal: bool) -> Option<Vec<(Term, Term)>> {
    if text == "-" {
        return Some(Vec::new());
    }
    let parts = split_top_level(text, '|')?;
    (parts.len() <= MAX_RELATIONS).then(|| {
        parts
            .into_iter()
            .map(|part| parse_relation(part, expected_not_equal))
            .collect()
    })?
}

fn parse_fields(payload: &str) -> Option<HashMap<String, String>> {
    let mut fields = HashMap::new();
    for line in payload.split(';') {
        let (key, value) = line.trim().split_once('=')?;
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        if key.is_empty() || value.is_empty() || fields.insert(key, value.to_string()).is_some() {
            return None;
        }
    }
    if fields
        .keys()
        .any(|key| !matches!(key.as_str(), "equations" | "disequalities" | "query"))
    {
        return None;
    }
    Some(fields)
}

fn get<'a>(fields: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    fields.get(key).map(String::as_str)
}

/// Solve a finite ground equality problem.
///
/// Format: `equal: equations=a=b|b=c; disequalities=f(a)!=f(d); query=f(a)=f(c)`.
/// `equations` is required and may be `-`; `disequalities` is optional. The
/// query result says whether equality follows from the supplied equations and
/// function congruence. A failed entailment is not treated as proof of
/// inequality.
pub fn solve(payload: &str) -> Option<EqualityAnswer> {
    if payload.len() > MAX_QUERY_BYTES {
        return None;
    }
    let fields = parse_fields(payload)?;
    let equations = collect_relations(get(&fields, "equations")?, false)?;
    let disequalities = match fields.get("disequalities") {
        Some(value) => collect_relations(value, true)?,
        None => Vec::new(),
    };
    let query = parse_relation(get(&fields, "query")?, false)?;
    let all_relations = equations
        .iter()
        .chain(&disequalities)
        .chain(std::iter::once(&query));
    let mut table = TermTable::default();
    let mut equation_ids = Vec::new();
    let mut disequality_ids = Vec::new();
    for (index, relation) in equations.iter().enumerate() {
        let left = table.intern(&relation.0)?;
        let right = table.intern(&relation.1)?;
        if index >= MAX_RELATIONS {
            return None;
        }
        equation_ids.push((left, right));
    }
    for relation in &disequalities {
        disequality_ids.push((table.intern(&relation.0)?, table.intern(&relation.1)?));
    }
    let query_ids = (table.intern(&query.0)?, table.intern(&query.1)?);
    if all_relations.count() > MAX_RELATIONS * 2 + 1 {
        return None;
    }

    let mut union_find = UnionFind::new(table.terms.len());
    for (left, right) in equation_ids {
        union_find.union(left, right);
    }
    let mut rounds = 0usize;
    loop {
        rounds += 1;
        if rounds > MAX_TERMS {
            return None;
        }
        let mut signatures: HashMap<(String, Vec<usize>), usize> = HashMap::new();
        let mut changed = false;
        for (id, term) in table.terms.iter().enumerate() {
            if let Term::App(name, arguments) = term {
                let mut representatives = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    let argument_id = *table.ids.get(argument)?;
                    representatives.push(union_find.find(argument_id));
                }
                let signature = (name.clone(), representatives);
                if let Some(&previous) = signatures.get(&signature) {
                    changed |= union_find.union(id, previous);
                } else {
                    signatures.insert(signature, id);
                }
            }
        }
        if !changed {
            break;
        }
    }

    let contradiction = disequality_ids
        .into_iter()
        .any(|(left, right)| union_find.find(left) == union_find.find(right));
    let (left, right) = query_ids;
    let entailed = union_find.find(left) == union_find.find(right);
    let text = if contradiction {
        "inconsistent: an explicit disequality collapses under supplied equalities and congruence closure".to_string()
    } else if entailed {
        "equality entailed by supplied equations and function congruence".to_string()
    } else {
        "equality not entailed by supplied equations and function congruence; inequality is not established".to_string()
    };
    Some(EqualityAnswer {
        text,
        confidence: 1.0,
        mechanism: MECHANISMS[0],
    })
}

/// Explicit-prefix dispatcher for equality problems.
pub fn answer(query: &str) -> Option<EqualityAnswer> {
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    let (prefix, payload) = query.trim().split_once(':')?;
    prefix
        .trim()
        .eq_ignore_ascii_case("equal")
        .then(|| solve(payload.trim()))?
}

pub fn resident_bytes() -> usize {
    4096 + MECHANISMS.iter().map(|name| name.len() + 16).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_transitive_and_function_congruence_equalities() {
        let result = answer("equal: equations=a=b|b=c; query=f(a)=f(c)").unwrap();
        assert_eq!(result.mechanism, "congruence-closure-equality");
        assert_eq!(result.confidence, 1.0);
        assert!(result.text.starts_with("equality entailed"));
    }

    #[test]
    fn detects_disequality_contradictions_after_closure() {
        let result = answer("equal: equations=a=b; disequalities=f(a)!=f(b); query=a=b").unwrap();
        assert!(result.text.starts_with("inconsistent"));
    }

    #[test]
    fn non_entailment_is_not_mistaken_for_inequality() {
        let result = answer("equal: equations=a=b; query=a=c").unwrap();
        assert!(result.text.contains("not entailed"));
        assert!(result.text.contains("inequality is not established"));
    }

    #[test]
    fn handles_nested_functions_and_abstains_on_bad_or_oversized_inputs() {
        let result = answer("equal: equations=a=b; query=g(f(a),c)=g(f(b),c)").unwrap();
        assert!(result.text.starts_with("equality entailed"));
        assert!(answer("equal: equations=a=b; query=f(a)=f(").is_none());
        assert!(answer("equal: equations=a=b; query=a!=b=c").is_none());
        assert!(answer("equal: equations=a!=b; query=a=b").is_none());
        assert!(answer("equal: equations=a=b; disequalities=a=b; query=a=b").is_none());
        assert!(answer(&format!("equal: {}", "x".repeat(MAX_QUERY_BYTES))).is_none());
        assert!(answer("please prove a=b").is_none());
    }
}
