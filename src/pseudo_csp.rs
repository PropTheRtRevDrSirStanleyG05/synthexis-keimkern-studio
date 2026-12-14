//! Finite-domain constraint satisfaction for the Pseudo-AI tier.
//!
//! This is a classical AI search procedure, not a learned model: users supply
//! finite variable domains and binary equality/inequality constraints. AC-3
//! propagation prunes unsupported values, then MRV backtracking searches the
//! remaining space. Every search step is bounded; an exhausted budget declines
//! rather than claiming that a puzzle is unsatisfiable.
//!
//! Payload shape:
//! `csp: WA: red|green|blue; NT: red|green|blue; WA!=NT; all-different(WA,NT)`
//!
//! Variable names are ASCII identifiers. Domain values are simple identifiers
//! (letters/digits plus `_` and `-`). Constraints are `A!=B`, `A=B`, or
//! `all-different(A,B,C,...)`. Exact solutions and exhaustive unsatisfiability
//! proofs have confidence 1.0. No training, external data, or dependencies.

use std::collections::{HashMap, VecDeque};

const MAX_QUERY_BYTES: usize = 4096;
const MAX_VARIABLES: usize = 20;
const MAX_DOMAIN_VALUES: usize = 16;
const MAX_CONSTRAINTS: usize = 120;
const MAX_SEARCH_NODES: usize = 100_000;
const MAX_SUPPORT_CHECKS: usize = 2_000_000;

#[derive(Clone, Debug, PartialEq)]
pub struct MoreAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

pub const MECHANISMS: &[&str] = &["finite-domain-csp"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Relation {
    Equal,
    NotEqual,
}

#[derive(Clone, Copy, Debug)]
struct Constraint {
    left: usize,
    right: usize,
    relation: Relation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SearchResult {
    Exhausted,
    Unsatisfiable,
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 32
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn push_constraint(
    constraints: &mut Vec<Constraint>,
    left: usize,
    right: usize,
    relation: Relation,
) -> Option<()> {
    if left == right && relation == Relation::NotEqual {
        // A!=A is a valid, explicitly unsatisfiable constraint.
        constraints.push(Constraint {
            left,
            right,
            relation,
        });
    } else if left != right {
        constraints.push(Constraint {
            left,
            right,
            relation,
        });
    } else {
        // A=A is tautological; omit it.
    }
    (constraints.len() <= MAX_CONSTRAINTS).then_some(())
}

fn parse_problem(payload: &str) -> Option<(Vec<String>, Vec<Vec<String>>, Vec<Constraint>)> {
    if payload.len() > MAX_QUERY_BYTES {
        return None;
    }
    let mut names = Vec::<String>::new();
    let mut domains = Vec::<Vec<String>>::new();
    let mut raw_constraints = Vec::<(String, String, Relation)>::new();
    let mut all_different = Vec::<Vec<String>>::new();

    for raw in payload.split(';') {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        if let Some(inner) = part
            .strip_prefix("all-different(")
            .or_else(|| part.strip_prefix("all_different("))
        {
            let inner = inner.strip_suffix(')')?.trim();
            let vars: Vec<String> = inner
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .collect();
            if vars.len() < 2
                || vars.len() > MAX_VARIABLES
                || vars.iter().any(|v| !valid_identifier(v))
            {
                return None;
            }
            all_different.push(vars);
            continue;
        }

        if let Some((name, values)) = part.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            if !valid_identifier(&name) || names.iter().any(|n| n == &name) {
                return None;
            }
            let values = values.trim().trim_start_matches('{').trim_end_matches('}');
            let parsed: Vec<String> = values
                .split(['|', ','])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if parsed.is_empty()
                || parsed.len() > MAX_DOMAIN_VALUES
                || parsed.iter().any(|v| !valid_identifier(v))
            {
                return None;
            }
            let mut unique = parsed.clone();
            unique.sort();
            unique.dedup();
            if unique.len() != parsed.len() {
                return None;
            }
            names.push(name);
            domains.push(parsed);
            if names.len() > MAX_VARIABLES {
                return None;
            }
            continue;
        }

        let (left, right, relation) = if let Some((a, b)) = part.split_once("!=") {
            (a, b, Relation::NotEqual)
        } else if let Some((a, b)) = part.split_once("==") {
            (a, b, Relation::Equal)
        } else if let Some((a, b)) = part.split_once('=') {
            (a, b, Relation::Equal)
        } else {
            return None;
        };
        let (left, right) = (
            left.trim().to_ascii_lowercase(),
            right.trim().to_ascii_lowercase(),
        );
        if !valid_identifier(&left) || !valid_identifier(&right) {
            return None;
        }
        raw_constraints.push((left, right, relation));
        if raw_constraints.len() > MAX_CONSTRAINTS {
            return None;
        }
    }

    if names.len() < 2 || names.len() > MAX_VARIABLES {
        return None;
    }
    let index: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), i))
        .collect();
    let mut constraints = Vec::new();
    for (left, right, relation) in raw_constraints {
        push_constraint(
            &mut constraints,
            *index.get(left.as_str())?,
            *index.get(right.as_str())?,
            relation,
        )?;
    }
    for vars in all_different {
        let indices: Vec<usize> = vars
            .iter()
            .map(|name| index.get(name.as_str()).copied())
            .collect::<Option<_>>()?;
        let mut seen = indices.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != indices.len() {
            return None;
        }
        for i in 0..indices.len() {
            for j in (i + 1)..indices.len() {
                push_constraint(&mut constraints, indices[i], indices[j], Relation::NotEqual)?;
            }
        }
    }
    if constraints.is_empty() || constraints.len() > MAX_CONSTRAINTS {
        return None;
    }
    Some((names, domains, constraints))
}

fn compatible(relation: Relation, left: &str, right: &str) -> bool {
    match relation {
        Relation::Equal => left == right,
        Relation::NotEqual => left != right,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Propagation {
    Consistent,
    Inconsistent,
    Exhausted,
}

fn propagate(
    domains: &mut [Vec<String>],
    constraints: &[Constraint],
    support_budget: &mut usize,
) -> Propagation {
    let mut incident = vec![Vec::<usize>::new(); domains.len()];
    let mut queue = VecDeque::new();
    for (ci, constraint) in constraints.iter().enumerate() {
        incident[constraint.left].push(ci);
        incident[constraint.right].push(ci);
        queue.push_back((ci, constraint.left, constraint.right));
        queue.push_back((ci, constraint.right, constraint.left));
    }

    while let Some((ci, from, to)) = queue.pop_front() {
        let constraint = constraints[ci];
        if from == to {
            if domains[from]
                .iter()
                .any(|value| !compatible(constraint.relation, value, value))
            {
                return Propagation::Inconsistent;
            }
            continue;
        }
        let from_values = domains[from].clone();
        let to_values = domains[to].clone();
        let mut kept = Vec::with_capacity(from_values.len());
        for value in from_values {
            let mut has_support = false;
            for other in &to_values {
                if *support_budget == 0 {
                    return Propagation::Exhausted;
                }
                *support_budget -= 1;
                let okay = if from == constraint.left {
                    compatible(constraint.relation, &value, other)
                } else {
                    compatible(constraint.relation, other, &value)
                };
                if okay {
                    has_support = true;
                    break;
                }
            }
            if has_support {
                kept.push(value);
            }
        }
        if kept.is_empty() {
            return Propagation::Inconsistent;
        }
        if kept.len() != domains[from].len() {
            domains[from] = kept;
            for &neighboring_constraint in &incident[from] {
                let edge = constraints[neighboring_constraint];
                let neighbor = if edge.left == from {
                    edge.right
                } else {
                    edge.left
                };
                if neighbor != to {
                    queue.push_back((neighboring_constraint, neighbor, from));
                }
            }
        }
    }
    Propagation::Consistent
}

fn search(
    mut domains: Vec<Vec<String>>,
    constraints: &[Constraint],
    node_budget: &mut usize,
    support_budget: &mut usize,
) -> Result<Vec<String>, SearchResult> {
    if *node_budget == 0 {
        return Err(SearchResult::Exhausted);
    }
    *node_budget -= 1;
    match propagate(&mut domains, constraints, support_budget) {
        Propagation::Consistent => {}
        Propagation::Inconsistent => return Err(SearchResult::Unsatisfiable),
        Propagation::Exhausted => return Err(SearchResult::Exhausted),
    }

    if domains.iter().all(|domain| domain.len() == 1) {
        return Ok(domains.into_iter().map(|mut d| d.remove(0)).collect());
    }

    // Minimum Remaining Values (MRV); ties go to the variable with the most
    // still-unresolved neighbors, then the original variable order.
    let mut degree = vec![0usize; domains.len()];
    for c in constraints {
        if domains[c.left].len() > 1 {
            degree[c.right] += 1;
        }
        if domains[c.right].len() > 1 {
            degree[c.left] += 1;
        }
    }
    let var = (0..domains.len())
        .filter(|&i| domains[i].len() > 1)
        .min_by(|&a, &b| {
            domains[a]
                .len()
                .cmp(&domains[b].len())
                .then_with(|| degree[b].cmp(&degree[a]))
                .then_with(|| a.cmp(&b))
        })
        .ok_or(SearchResult::Unsatisfiable)?;

    let choices = domains[var].clone();
    for value in choices {
        if *node_budget == 0 {
            return Err(SearchResult::Exhausted);
        }
        let mut branch = domains.clone();
        branch[var] = vec![value];
        match search(branch, constraints, node_budget, support_budget) {
            Ok(solution) => return Ok(solution),
            Err(SearchResult::Unsatisfiable) => {}
            Err(SearchResult::Exhausted) => return Err(SearchResult::Exhausted),
        }
    }
    Err(SearchResult::Unsatisfiable)
}

/// Solve an explicit `csp:` payload. Malformed or over-budget requests
/// return `None`; proven unsatisfiable instances return an exact answer.
pub fn answer(query: &str) -> Option<MoreAnswer> {
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    let (prefix, payload) = query.trim().split_once(':')?;
    if !prefix.trim().eq_ignore_ascii_case("csp") {
        return None;
    }
    let (names, domains, constraints) = parse_problem(payload)?;
    let (mut node_budget, mut support_budget) = (MAX_SEARCH_NODES, MAX_SUPPORT_CHECKS);
    let result = search(domains, &constraints, &mut node_budget, &mut support_budget);
    let (text, confidence) = match result {
        Ok(values) => {
            let assignment = names
                .iter()
                .zip(values.iter())
                .map(|(name, value)| format!("{name}={value}"))
                .collect::<Vec<_>>()
                .join(", ");
            (format!("solution: {assignment} (AC-3 + MRV backtracking)"), 1.0)
        }
        Err(SearchResult::Unsatisfiable) => (
            "unsatisfiable under the supplied domains and constraints (AC-3 + exhaustive MRV backtracking)".into(),
            1.0,
        ),
        Err(SearchResult::Exhausted) => return None,
    };
    Some(MoreAnswer {
        text,
        confidence,
        mechanism: MECHANISMS[0],
    })
}

pub fn resident_bytes() -> usize {
    // Code and one tiny mechanism label; per-query domains/search state are transient.
    4096 + MECHANISMS.iter().map(|name| name.len() + 16).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_map_coloring_with_ac3_and_mrv() {
        let result = answer(
            "csp: WA: red|green|blue; NT: red|green|blue; SA: red|green|blue; \
             WA!=NT; WA!=SA; NT!=SA",
        )
        .unwrap();
        assert_eq!(result.mechanism, "finite-domain-csp");
        assert_eq!(result.confidence, 1.0);
        assert!(result.text.contains("AC-3 + MRV backtracking"));
        let assignments: HashMap<&str, &str> = result
            .text
            .strip_prefix("solution: ")
            .unwrap()
            .split(" (AC-3")
            .next()
            .unwrap()
            .split(", ")
            .map(|pair| pair.split_once('=').unwrap())
            .collect();
        assert_ne!(assignments["wa"], assignments["nt"]);
        assert_ne!(assignments["wa"], assignments["sa"]);
        assert_ne!(assignments["nt"], assignments["sa"]);
    }

    #[test]
    fn all_different_expands_to_pairwise_constraints() {
        let result =
            answer("csp: a: red|green; b: red|green; c: red|green; all-different(a,b,c)").unwrap();
        assert!(result.text.starts_with("unsatisfiable"));
        assert_eq!(result.confidence, 1.0);
    }

    #[test]
    fn equality_propagates_and_contradictions_are_proved() {
        let result = answer("csp: left: red|blue; right: red; left=right").unwrap();
        assert!(result.text.contains("left=red") && result.text.contains("right=red"));
        let impossible = answer("csp: left: red; right: blue; left=right").unwrap();
        assert!(impossible.text.starts_with("unsatisfiable"));
        let self_inequality = answer("csp: left: red; right: blue; left!=left").unwrap();
        assert!(self_inequality.text.starts_with("unsatisfiable"));
    }

    #[test]
    fn malformed_oversized_and_unrecognized_inputs_decline() {
        assert!(answer("csp: A: red|red; B: red; A!=B").is_none());
        assert!(answer("csp: A: red; A: blue; A!=A").is_none());
        assert!(answer("csp: A: red; B: blue; A!=C").is_none());
        assert!(answer("csp: A: red|green; B: red|green").is_none());
        assert!(answer("csp: A: red; B: blue; A!=B; malformed").is_none());
        assert!(answer(&format!("csp:{}", "A".repeat(MAX_QUERY_BYTES))).is_none());
        assert!(answer("please explain CSP").is_none());
    }

    #[test]
    fn resident_estimate_is_small_and_mechanism_is_registered() {
        assert_eq!(MECHANISMS, &["finite-domain-csp"]);
        assert!(resident_bytes() > 4096 && resident_bytes() < 8192);
    }
}
