//! Exact inference in small, user-specified Bayesian networks for Pseudo-AI.
//!
//! This is a training-free probabilistic reasoning mechanism: the request
//! supplies categorical variables, priors or conditional probability tables,
//! evidence, and one query variable. Exact enumeration returns the posterior
//! implied by those supplied numbers; it does not claim that the numbers are
//! empirically calibrated. Malformed, cyclic, incomplete, or over-budget
//! networks decline so the normal cascade can escalate.
//!
//! Payload shape (one directive per line):
//! ```text
//! bayes:
//! node Rain: no|yes
//! prior Rain: no=0.8,yes=0.2
//! node Wet: no|yes
//! parents Wet: Rain
//! cpt Wet | Rain=no: no=0.99,yes=0.01
//! cpt Wet | Rain=yes: no=0.1,yes=0.9
//! evidence: Wet=yes
//! query: Rain
//! ```

use std::collections::{HashMap, VecDeque};

const MAX_QUERY_BYTES: usize = 16_384;
const MAX_STATEMENTS: usize = 256;
const MAX_NODES: usize = 8;
const MAX_STATES_PER_NODE: usize = 8;
const MAX_ASSIGNMENTS: usize = 100_000;
const MAX_NETWORK_ASSIGNMENTS: usize = 16_777_216;
const MAX_ENUM_STEPS: usize = 1_000_000;
const MAX_SAMPLES: usize = 100_000;
const PROBABILITY_SUM_TOLERANCE: f64 = 1.0e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct MoreAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

pub const MECHANISMS: &[&str] = &[
    "exact-bayesian-network",
    "likelihood-weighting-bayesian-sampling",
];

#[derive(Clone, Debug)]
struct RawNode {
    name: String,
    states: Vec<String>,
}

#[derive(Clone, Debug)]
struct RawCptRow {
    child: String,
    conditions: Vec<(String, String)>,
    probabilities: Vec<(String, f64)>,
}

#[derive(Clone, Debug)]
struct Node {
    name: String,
    states: Vec<String>,
    parents: Vec<usize>,
    /// Parent-state indices in declared-parent order -> child-state probabilities.
    rows: HashMap<Vec<usize>, Vec<f64>>,
}

fn valid_label(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 32
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn normalized_name(value: &str) -> Option<String> {
    let value = value.trim();
    valid_label(value).then(|| value.to_ascii_lowercase())
}

fn strip_keyword<'a>(line: &'a str, keyword: &str) -> Option<&'a str> {
    let line = line.trim();
    let head = line.get(..keyword.len())?;
    if !head.eq_ignore_ascii_case(keyword) {
        return None;
    }
    let rest = &line[keyword.len()..];
    if !rest.chars().next().map_or(false, char::is_whitespace) {
        return None;
    }
    Some(rest.trim())
}

fn parse_assignments(input: &str) -> Option<Vec<(String, String)>> {
    let mut result = Vec::new();
    for raw in input.split(',') {
        let (name, value) = raw.trim().split_once('=')?;
        let name = normalized_name(name)?;
        let value = value.trim();
        if !valid_label(value) || result.iter().any(|(existing, _)| existing == &name) {
            return None;
        }
        result.push((name, value.to_string()));
    }
    (!result.is_empty()).then_some(result)
}

fn parse_distribution(input: &str) -> Option<Vec<(String, f64)>> {
    let mut result = Vec::new();
    let mut sum = 0.0;
    for raw in input.split(',') {
        let (state, probability) = raw.trim().split_once('=')?;
        let state = state.trim();
        if !valid_label(state) || result.iter().any(|(existing, _)| existing == state) {
            return None;
        }
        let probability: f64 = probability.trim().parse().ok()?;
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return None;
        }
        sum += probability;
        result.push((state.to_string(), probability));
    }
    if result.is_empty() || (sum - 1.0).abs() > PROBABILITY_SUM_TOLERANCE {
        return None;
    }
    Some(result)
}

fn distribution_in_domain(input: &[(String, f64)], states: &[String]) -> Option<Vec<f64>> {
    if input.len() != states.len() {
        return None;
    }
    let values: HashMap<&str, f64> = input
        .iter()
        .map(|(state, probability)| (state.as_str(), *probability))
        .collect();
    states
        .iter()
        .map(|state| values.get(state.as_str()).copied())
        .collect()
}

fn parse_network(payload: &str) -> Option<(Vec<Node>, Vec<usize>, Vec<Option<usize>>, usize)> {
    if payload.len() > MAX_QUERY_BYTES {
        return None;
    }

    let mut raw_nodes = Vec::<RawNode>::new();
    let mut priors = HashMap::<String, Vec<(String, f64)>>::new();
    let mut raw_parents = HashMap::<String, Vec<String>>::new();
    let mut cpt_rows = Vec::<RawCptRow>::new();
    let mut evidence_raw = Vec::<(String, String)>::new();
    let mut query_raw: Option<String> = None;
    let mut statement_count = 0usize;

    for raw_line in payload.lines() {
        for raw_statement in raw_line.split(';') {
            let statement = raw_statement.trim();
            if statement.is_empty() {
                continue;
            }
            statement_count += 1;
            if statement_count > MAX_STATEMENTS {
                return None;
            }

            if let Some(rest) = strip_keyword(statement, "node") {
                let (name, states) = rest.split_once(':')?;
                let name = normalized_name(name)?;
                if raw_nodes.iter().any(|node| node.name == name) {
                    return None;
                }
                let states: Vec<String> = states
                    .split(['|', ','])
                    .map(str::trim)
                    .map(str::to_string)
                    .collect();
                if !(2..=MAX_STATES_PER_NODE).contains(&states.len())
                    || states.iter().any(|state| !valid_label(state))
                {
                    return None;
                }
                let mut unique = states.clone();
                unique.sort();
                unique.dedup();
                if unique.len() != states.len() {
                    return None;
                }
                raw_nodes.push(RawNode { name, states });
                if raw_nodes.len() > MAX_NODES {
                    return None;
                }
                continue;
            }

            if let Some(rest) = strip_keyword(statement, "prior") {
                let (name, distribution) = rest.split_once(':')?;
                let name = normalized_name(name)?;
                if priors
                    .insert(name, parse_distribution(distribution.trim())?)
                    .is_some()
                {
                    return None;
                }
                continue;
            }

            if let Some(rest) = strip_keyword(statement, "parents") {
                let (name, parents) = rest.split_once(':')?;
                let name = normalized_name(name)?;
                let parents: Vec<String> = parents
                    .split(',')
                    .map(normalized_name)
                    .collect::<Option<_>>()?;
                if parents.is_empty() || parents.iter().any(|parent| parent == &name) {
                    return None;
                }
                let mut unique = parents.clone();
                unique.sort();
                unique.dedup();
                if unique.len() != parents.len() || raw_parents.insert(name, parents).is_some() {
                    return None;
                }
                continue;
            }

            if let Some(rest) = strip_keyword(statement, "cpt") {
                let (header, distribution) = rest.split_once(':')?;
                let (child, conditions) = header.split_once('|')?;
                let child = normalized_name(child)?;
                cpt_rows.push(RawCptRow {
                    child,
                    conditions: parse_assignments(conditions.trim())?,
                    probabilities: parse_distribution(distribution.trim())?,
                });
                if cpt_rows.len() > MAX_STATEMENTS {
                    return None;
                }
                continue;
            }

            if let Some(rest) = statement
                .strip_prefix("evidence:")
                .or_else(|| statement.strip_prefix("Evidence:"))
                .or_else(|| statement.strip_prefix("EVIDENCE:"))
            {
                evidence_raw.extend(parse_assignments(rest.trim())?);
                continue;
            }

            if let Some(rest) = statement
                .strip_prefix("query:")
                .or_else(|| statement.strip_prefix("Query:"))
                .or_else(|| statement.strip_prefix("QUERY:"))
            {
                if query_raw.is_some() {
                    return None;
                }
                query_raw = Some(normalized_name(rest)?);
                continue;
            }

            return None;
        }
    }

    if raw_nodes.is_empty() || raw_nodes.len() > MAX_NODES {
        return None;
    }
    let index: HashMap<String, usize> = raw_nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.name.clone(), index))
        .collect();
    let mut assignment_count = 1usize;
    for node in &raw_nodes {
        assignment_count = assignment_count.checked_mul(node.states.len())?;
        if assignment_count > MAX_NETWORK_ASSIGNMENTS {
            return None;
        }
    }

    let query = *index.get(query_raw.as_deref()?)?;
    let mut evidence = vec![None; raw_nodes.len()];
    for (name, state) in evidence_raw {
        let node_index = *index.get(name.as_str())?;
        let state_index = raw_nodes[node_index]
            .states
            .iter()
            .position(|candidate| candidate == &state)?;
        if evidence[node_index].replace(state_index).is_some() {
            return None;
        }
    }

    let mut nodes: Vec<Node> = raw_nodes
        .into_iter()
        .map(|node| Node {
            name: node.name,
            states: node.states,
            parents: Vec::new(),
            rows: HashMap::new(),
        })
        .collect();

    for (child_name, parent_names) in &raw_parents {
        let child = *index.get(child_name.as_str())?;
        let mut parents = Vec::with_capacity(parent_names.len());
        for parent_name in parent_names {
            parents.push(*index.get(parent_name.as_str())?);
        }
        nodes[child].parents = parents;
    }

    for node_index in 0..nodes.len() {
        let node_name = nodes[node_index].name.clone();
        if nodes[node_index].parents.is_empty() {
            if raw_parents.contains_key(&node_name)
                || cpt_rows.iter().any(|row| row.child == node_name)
            {
                return None;
            }
            let prior = priors.get(&node_name)?;
            let probabilities = distribution_in_domain(prior, &nodes[node_index].states)?;
            nodes[node_index].rows.insert(Vec::new(), probabilities);
        } else if priors.contains_key(&node_name) {
            return None;
        }
    }
    if priors.keys().any(|name| !index.contains_key(name.as_str()))
        || raw_parents
            .keys()
            .any(|name| !index.contains_key(name.as_str()))
    {
        return None;
    }

    for row in cpt_rows {
        let child = *index.get(row.child.as_str())?;
        let parents = nodes[child].parents.clone();
        if parents.is_empty() || row.conditions.len() != parents.len() {
            return None;
        }
        let condition_map: HashMap<&str, &str> = row
            .conditions
            .iter()
            .map(|(name, state)| (name.as_str(), state.as_str()))
            .collect();
        if condition_map.len() != row.conditions.len()
            || row
                .conditions
                .iter()
                .any(|(name, _)| !parents.iter().any(|&parent| nodes[parent].name == *name))
        {
            return None;
        }
        let mut key = Vec::with_capacity(parents.len());
        for &parent in &parents {
            let state = *condition_map.get(nodes[parent].name.as_str())?;
            key.push(
                nodes[parent]
                    .states
                    .iter()
                    .position(|candidate| candidate == state)?,
            );
        }
        let probabilities = distribution_in_domain(&row.probabilities, &nodes[child].states)?;
        if nodes[child].rows.insert(key, probabilities).is_some() {
            return None;
        }
    }

    for node in &nodes {
        if node.parents.is_empty() {
            if node.rows.len() != 1 {
                return None;
            }
        } else {
            let expected_rows = node.parents.iter().try_fold(1usize, |total, &parent| {
                total.checked_mul(nodes[parent].states.len())
            })?;
            if node.rows.len() != expected_rows {
                return None;
            }
        }
    }

    // A Bayesian network must be a directed acyclic graph. Topological order
    // also makes the enumeration's conditional probability lookup explicit.
    let mut indegree: Vec<usize> = nodes.iter().map(|node| node.parents.len()).collect();
    let mut children = vec![Vec::<usize>::new(); nodes.len()];
    for (child, node) in nodes.iter().enumerate() {
        for &parent in &node.parents {
            children[parent].push(child);
        }
    }
    let mut ready: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(index, &degree)| (degree == 0).then_some(index))
        .collect();
    let mut order = Vec::with_capacity(nodes.len());
    while let Some(parent) = ready.pop_front() {
        order.push(parent);
        for &child in &children[parent] {
            indegree[child] -= 1;
            if indegree[child] == 0 {
                ready.push_back(child);
            }
        }
    }
    if order.len() != nodes.len() {
        return None;
    }

    Some((nodes, order, evidence, query))
}

fn log_add_exp(left: f64, right: f64) -> f64 {
    if left == f64::NEG_INFINITY {
        return right;
    }
    if right == f64::NEG_INFINITY {
        return left;
    }
    let maximum = left.max(right);
    maximum + ((left - maximum).exp() + (right - maximum).exp()).ln()
}

fn enumerate(
    depth: usize,
    nodes: &[Node],
    order: &[usize],
    evidence: &[Option<usize>],
    query: usize,
    assignment: &mut [usize],
    log_probability: f64,
    marginal_logs: &mut [f64],
    work_left: &mut usize,
) -> bool {
    if *work_left == 0 {
        return false;
    }
    *work_left -= 1;
    if depth == order.len() {
        let state = assignment[query];
        marginal_logs[state] = log_add_exp(marginal_logs[state], log_probability);
        return true;
    }

    let node_index = order[depth];
    let node = &nodes[node_index];
    let parent_key: Vec<usize> = node
        .parents
        .iter()
        .map(|&parent| assignment[parent])
        .collect();
    let Some(probabilities) = node.rows.get(&parent_key) else {
        return false;
    };
    for (state, &probability) in probabilities.iter().enumerate() {
        if evidence[node_index].map_or(false, |expected| expected != state) || probability == 0.0 {
            continue;
        }
        assignment[node_index] = state;
        if !enumerate(
            depth + 1,
            nodes,
            order,
            evidence,
            query,
            assignment,
            log_probability + probability.ln(),
            marginal_logs,
            work_left,
        ) {
            return false;
        }
    }
    true
}

fn compact_probability(value: f64) -> String {
    let formatted = format!("{value:.6}");
    formatted
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

/// Answer an explicit `bayes:` payload using exact enumeration. The posterior
/// is exact for the supplied finite network; probabilities are not validated
/// against external or empirical evidence.
pub fn answer(query: &str) -> Option<MoreAnswer> {
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    let (prefix, payload) = query.trim().split_once(':')?;
    if !prefix.trim().eq_ignore_ascii_case("bayes") {
        return None;
    }
    let (nodes, order, evidence, query_index) = parse_network(payload)?;
    let assignment_count = nodes
        .iter()
        .try_fold(1usize, |count, node| count.checked_mul(node.states.len()))?;
    if assignment_count > MAX_ASSIGNMENTS {
        return None;
    }
    let mut marginal_logs = vec![f64::NEG_INFINITY; nodes[query_index].states.len()];
    let mut assignment = vec![0usize; nodes.len()];
    let mut work_left = MAX_ENUM_STEPS;
    if !enumerate(
        0,
        &nodes,
        &order,
        &evidence,
        query_index,
        &mut assignment,
        0.0,
        &mut marginal_logs,
        &mut work_left,
    ) {
        return None;
    }
    let log_evidence_probability = marginal_logs
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, log_add_exp);
    if log_evidence_probability == f64::NEG_INFINITY {
        return Some(MoreAnswer {
            text:
                "evidence has zero probability under the supplied network; no posterior is defined"
                    .into(),
            confidence: 1.0,
            mechanism: MECHANISMS[0],
        });
    }

    let posterior = marginal_logs
        .iter()
        .map(|&log_mass| {
            if log_mass == f64::NEG_INFINITY {
                0.0
            } else {
                (log_mass - log_evidence_probability).exp()
            }
        })
        .collect::<Vec<_>>();
    let evidence_text = evidence
        .iter()
        .enumerate()
        .filter_map(|(index, state)| {
            state.map(|state| format!("{}={}", nodes[index].name, nodes[index].states[state]))
        })
        .collect::<Vec<_>>();
    let condition = if evidence_text.is_empty() {
        String::new()
    } else {
        format!(" given {}", evidence_text.join(", "))
    };
    let distribution = nodes[query_index]
        .states
        .iter()
        .zip(posterior.iter())
        .map(|(state, probability)| format!("{state}={}", compact_probability(*probability)))
        .collect::<Vec<_>>()
        .join(", ");
    Some(MoreAnswer {
        text: format!(
            "posterior for {}{}: {} (exact enumeration under supplied probabilities)",
            nodes[query_index].name, condition, distribution
        ),
        confidence: 1.0,
        mechanism: MECHANISMS[0],
    })
}

struct SampleRng(u64);
impl SampleRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.0 = value;
        value.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn draw_state(probabilities: &[f64], rng: &mut SampleRng) -> Option<usize> {
    let total: f64 = probabilities.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let draw = rng.unit() * total;
    let mut cumulative = 0.0;
    for (state, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if draw < cumulative {
            return Some(state);
        }
    }
    probabilities.len().checked_sub(1)
}

/// Approximate a posterior with likelihood weighting, distinct from exact
/// enumeration. Header syntax is `bayes-sample: samples=10000; seed=42`,
/// followed by the usual network statements on subsequent lines.
pub fn sampled_answer(query: &str) -> Option<MoreAnswer> {
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    let (prefix, body) = query.trim().split_once(':')?;
    if !prefix.trim().eq_ignore_ascii_case("bayes-sample") {
        return None;
    }
    let (header, payload) = body.trim_start().split_once('\n')?;
    let (mut sample_count, mut explicit_seed) = (10_000usize, None);
    let mut seen_options = HashMap::<String, ()>::new();
    for option in header
        .split(';')
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let (key, value) = option.split_once('=')?;
        let key = key.trim().to_ascii_lowercase();
        if seen_options.insert(key.clone(), ()).is_some() {
            return None;
        }
        match key.as_str() {
            "samples" => sample_count = value.trim().parse().ok()?,
            "seed" => explicit_seed = Some(value.trim().parse::<u64>().ok()?),
            _ => return None,
        }
    }
    if !(100..=MAX_SAMPLES).contains(&sample_count) {
        return None;
    }
    let (nodes, order, evidence, query_index) = parse_network(payload)?;
    let seed = explicit_seed.unwrap_or_else(|| {
        let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
        for byte in query.bytes() {
            fingerprint ^= u64::from(byte);
            fingerprint = fingerprint.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let clock = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos() as u64)
            .unwrap_or(0);
        fingerprint ^ clock.rotate_left(17)
    });
    let mut rng = SampleRng::new(seed);
    let mut assignment = vec![0usize; nodes.len()];
    let mut marginal = vec![0.0f64; nodes[query_index].states.len()];
    let (mut total_weight, mut squared_weight) = (0.0f64, 0.0f64);

    for _ in 0..sample_count {
        let mut weight = 1.0f64;
        for &node_index in &order {
            let node = &nodes[node_index];
            let parent_key: Vec<usize> = node
                .parents
                .iter()
                .map(|&parent| assignment[parent])
                .collect();
            let probabilities = node.rows.get(&parent_key)?;
            if let Some(state) = evidence[node_index] {
                assignment[node_index] = state;
                weight *= probabilities[state];
            } else {
                assignment[node_index] = draw_state(probabilities, &mut rng)?;
            }
        }
        if weight > 0.0 {
            total_weight += weight;
            squared_weight += weight * weight;
            marginal[assignment[query_index]] += weight;
        }
    }
    if total_weight <= 0.0 || squared_weight <= 0.0 {
        return Some(MoreAnswer {
            text: format!(
                "no nonzero-likelihood samples in {sample_count} draws; posterior estimate unavailable (sampling does not prove zero-probability evidence)"
            ),
            confidence: 0.5,
            mechanism: MECHANISMS[1],
        });
    }
    let effective_samples = total_weight * total_weight / squared_weight;
    let evidence_text = evidence
        .iter()
        .enumerate()
        .filter_map(|(index, state)| {
            state.map(|state| format!("{}={}", nodes[index].name, nodes[index].states[state]))
        })
        .collect::<Vec<_>>();
    let condition = if evidence_text.is_empty() {
        String::new()
    } else {
        format!(" given {}", evidence_text.join(", "))
    };
    let distribution = nodes[query_index]
        .states
        .iter()
        .zip(marginal.iter())
        .map(|(state, mass)| format!("{state}={}", compact_probability(*mass / total_weight)))
        .collect::<Vec<_>>()
        .join(", ");
    Some(MoreAnswer {
        text: format!(
            "approximate posterior for {}{}: {} (likelihood weighting; {sample_count} draws, effective sample size {:.1}, seed={seed}; sampling error remains)",
            nodes[query_index].name, condition, distribution, effective_samples
        ),
        confidence: 0.8,
        mechanism: MECHANISMS[1],
    })
}

pub fn resident_bytes() -> usize {
    // Fixed code/label estimate. Network rows and enumeration state are
    // transient per query and are bounded by MAX_QUERY_BYTES/MAX_ASSIGNMENTS.
    8192 + MECHANISMS.iter().map(|name| name.len() + 16).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAIN_NETWORK: &str = "bayes:\n\
        node Rain: no|yes\n\
        prior Rain: no=0.8,yes=0.2\n\
        node Sprinkler: off|on\n\
        prior Sprinkler: off=0.9,on=0.1\n\
        node Wet: no|yes\n\
        parents Wet: Rain,Sprinkler\n\
        cpt Wet | Rain=no,Sprinkler=off: no=0.99,yes=0.01\n\
        cpt Wet | Rain=no,Sprinkler=on: no=0.2,yes=0.8\n\
        cpt Wet | Rain=yes,Sprinkler=off: no=0.1,yes=0.9\n\
        cpt Wet | Rain=yes,Sprinkler=on: no=0.01,yes=0.99\n\
        evidence: Wet=yes\n\
        query: Rain";

    #[test]
    fn computes_exact_posterior_for_a_bounded_network() {
        let answer = answer(RAIN_NETWORK).unwrap();
        assert_eq!(answer.mechanism, "exact-bayesian-network");
        assert_eq!(answer.confidence, 1.0);
        assert!(answer.text.contains("rain given wet=yes"));
        assert!(answer.text.contains("no=0.281423"));
        assert!(answer.text.contains("yes=0.718577"));
        assert!(answer
            .text
            .contains("exact enumeration under supplied probabilities"));
    }

    #[test]
    fn supports_unconditional_prior_queries_and_zero_probability_evidence() {
        let prior =
            answer("bayes: node Coin: tails|heads\nprior Coin: tails=0.75,heads=0.25\nquery: Coin")
                .unwrap();
        assert!(prior.text.contains("tails=0.75, heads=0.25"));

        let impossible =
            answer("bayes: node A: no|yes\nprior A: no=1,yes=0\nevidence: A=yes\nquery: A")
                .unwrap();
        assert!(impossible.text.contains("zero probability"));
    }

    #[test]
    fn likelihood_weighting_approximates_the_exact_posterior() {
        let network = RAIN_NETWORK.trim_start_matches("bayes:");
        let request = format!("bayes-sample: samples=20000; seed=11\n{network}");
        let sampled = sampled_answer(&request).unwrap();
        assert_eq!(sampled.mechanism, "likelihood-weighting-bayesian-sampling");
        assert!(sampled.text.contains("effective sample size"));
        assert!(sampled.text.contains("sampling error remains"));
        let estimate = sampled
            .text
            .split("yes=")
            .last()
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap();
        assert!((estimate - 0.718577).abs() < 0.04, "{}", sampled.text);
        assert_eq!(sampled_answer(&request).unwrap().text, sampled.text);
        assert!(sampled_answer(
            "bayes-sample: samples=10; seed=1\nnode A: no|yes\nprior A: no=0.5,yes=0.5\nquery: A"
        )
        .is_none());
        assert!(sampled_answer("bayes-sample: samples=100; seed=1; seed=2\nnode A: no|yes\nprior A: no=0.5,yes=0.5\nquery: A").is_none());
    }

    #[test]
    fn sampling_handles_networks_too_large_for_exact_enumeration() {
        let states = (0..8).map(|index| format!("s{index}")).collect::<Vec<_>>();
        let domain = states.join("|");
        let prior = states
            .iter()
            .map(|state| format!("{state}=0.125"))
            .collect::<Vec<_>>()
            .join(",");
        let mut network = String::new();
        for index in 0..8 {
            network.push_str(&format!(
                "node N{index}: {domain}\nprior N{index}: {prior}\n"
            ));
        }
        network.push_str("query: N0");
        assert!(answer(&format!("bayes:{network}")).is_none());
        let sampled =
            sampled_answer(&format!("bayes-sample: samples=200; seed=2\n{network}")).unwrap();
        assert!(sampled.text.contains("approximate posterior for n0"));
    }

    #[test]
    fn rejects_malformed_incomplete_cyclic_and_oversized_networks() {
        assert!(answer("bayes: please reason about Rain").is_none());
        assert!(answer("bayes: node A: no|yes\nprior A: no=0.4,yes=0.4\nquery: A").is_none());
        assert!(answer(
            "bayes: node A: no|yes\nnode B: no|yes\nparents B: A\ncpt B | A=no: no=1,yes=0\nprior A: no=1,yes=0\nquery: B"
        )
        .is_none());
        assert!(answer(
            "bayes: node A: no|yes\nparents A: B\ncpt A | B=no: no=1,yes=0\ncpt A | B=yes: no=1,yes=0\nnode B: no|yes\nparents B: A\ncpt B | A=no: no=1,yes=0\ncpt B | A=yes: no=1,yes=0\nquery: A"
        )
        .is_none());
        assert!(answer(&format!("bayes:{}", "x".repeat(MAX_QUERY_BYTES))).is_none());
    }

    #[test]
    fn mechanism_and_memory_estimate_are_small_and_stable() {
        assert_eq!(
            MECHANISMS,
            &[
                "exact-bayesian-network",
                "likelihood-weighting-bayesian-sampling"
            ]
        );
        assert!((8192..16_384).contains(&resident_bytes()));
    }
}
