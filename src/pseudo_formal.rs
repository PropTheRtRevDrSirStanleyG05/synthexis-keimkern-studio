//! Bounded classical planning and explicit-state verification for Pseudo-AI.
//!
//! Both mechanisms are training-free and consume only a finite model supplied
//! by the caller. Inputs are deterministic and bounded; unsupported or
//! over-budget requests decline so the normal cascade can continue.
//!
//! STRIPS-like planning uses grounded positive facts and precondition,
//! add-effect, and delete-effect lists. The model checker supports the CTL
//! fragments AG(label) and EF(label) over an explicitly supplied finite
//! transition system.
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

const MAX_QUERY_BYTES: usize = 8192;
const MAX_FACTS: usize = 64;
const MAX_ACTIONS: usize = 64;
const MAX_PLAN_DEPTH: usize = 64;
const MAX_SEARCH_STATES: usize = 25_000;
const MAX_ACTION_EXPANSIONS: usize = 200_000;
const MAX_STATES: usize = 128;
const MAX_EDGES: usize = 2048;

#[derive(Clone, Debug, PartialEq)]
pub struct FormalAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

pub const MECHANISMS: &[&str] = &[
    "strips-state-space-planning",
    "explicit-state-temporal-checking",
];

fn make_answer(text: String, mechanism: &'static str) -> Option<FormalAnswer> {
    Some(FormalAnswer {
        text,
        confidence: 1.0,
        mechanism,
    })
}

fn parse_fields(payload: &str) -> Option<HashMap<String, String>> {
    let mut fields = HashMap::new();
    for field in payload.split(';') {
        let (key, value) = field.trim().split_once('=')?;
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        if key.is_empty() || value.is_empty() || fields.insert(key, value.to_string()).is_some() {
            return None;
        }
    }
    Some(fields)
}

fn field<'a>(fields: &'a HashMap<String, String>, name: &str) -> Option<&'a str> {
    fields.get(name).map(String::as_str)
}

fn valid_atom(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 48
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

fn atom_list(value: &str, allow_empty: bool) -> Option<Vec<String>> {
    if value.trim().is_empty() || value.trim() == "-" {
        return allow_empty.then(Vec::new);
    }
    let values = value
        .split(',')
        .map(|value| value.trim().to_ascii_lowercase())
        .collect::<Vec<_>>();
    if values.is_empty()
        || values.len() > MAX_FACTS
        || values.iter().any(|value| !valid_atom(value))
    {
        return None;
    }
    let unique = values.iter().collect::<HashSet<_>>();
    (unique.len() == values.len()).then_some(values)
}

fn subset(required: &[String], state: &BTreeSet<String>) -> bool {
    required.iter().all(|fact| state.contains(fact))
}

#[derive(Clone, Debug)]
struct Action {
    name: String,
    preconditions: Vec<String>,
    add_effects: Vec<String>,
    delete_effects: Vec<String>,
}

fn parse_action(value: &str) -> Option<Action> {
    let parts = value.split('/').map(str::trim).collect::<Vec<_>>();
    if parts.len() != 4 || !valid_atom(parts[0]) {
        return None;
    }
    let preconditions = atom_list(parts[1], true)?;
    let add_effects = atom_list(parts[2], true)?;
    let delete_effects = atom_list(parts[3], true)?;
    if add_effects
        .iter()
        .any(|fact| delete_effects.iter().any(|deleted| fact == deleted))
    {
        return None;
    }
    Some(Action {
        name: parts[0].to_ascii_lowercase(),
        preconditions,
        add_effects,
        delete_effects,
    })
}

fn apply_action(state: &BTreeSet<String>, action: &Action) -> Option<BTreeSet<String>> {
    if !subset(&action.preconditions, state) {
        return None;
    }
    let mut next = state.clone();
    for fact in &action.delete_effects {
        next.remove(fact);
    }
    next.extend(action.add_effects.iter().cloned());
    Some(next)
}

/// Finds a shortest plan by breadth-first search.
///
/// Format: `strips: init=at_a,clear_b; goal=at_b; actions=move_ab/at_a,clear_b/at_b/at_a,clear_b|move_ba/at_b,clear_a/at_a/at_b,clear_a`.
/// Each action is `name/preconditions/add-effects/delete-effects`; use `-`
/// for an empty list. Actions are grounded and have positive preconditions.
pub fn strips_plan(payload: &str) -> Option<FormalAnswer> {
    if payload.len() > MAX_QUERY_BYTES {
        return None;
    }
    let fields = parse_fields(payload)?;
    let initial = atom_list(field(&fields, "init")?, true)?
        .into_iter()
        .collect::<BTreeSet<_>>();
    let goal = atom_list(field(&fields, "goal")?, true)?;
    let raw_actions = field(&fields, "actions")?;
    let mut actions = raw_actions
        .split('|')
        .map(parse_action)
        .collect::<Option<Vec<_>>>()?;
    if actions.is_empty() || actions.len() > MAX_ACTIONS {
        return None;
    }
    let mut action_names = HashSet::new();
    if actions
        .iter()
        .any(|action| !action_names.insert(action.name.clone()))
    {
        return None;
    }
    let mut universe = initial.iter().cloned().collect::<HashSet<_>>();
    universe.extend(goal.iter().cloned());
    for action in &actions {
        universe.extend(action.preconditions.iter().cloned());
        universe.extend(action.add_effects.iter().cloned());
        universe.extend(action.delete_effects.iter().cloned());
    }
    if universe.len() > MAX_FACTS {
        return None;
    }
    // Keep request order as the stable tie-break when equally short plans exist.
    actions.shrink_to_fit();

    let mut visited = HashSet::new();
    visited.insert(initial.clone());
    let mut queue = VecDeque::from([(initial.clone(), Vec::<usize>::new())]);
    let mut expansions = 0usize;
    let mut truncated = false;

    while let Some((state, plan)) = queue.pop_front() {
        if subset(&goal, &state) {
            let names = plan
                .iter()
                .map(|index| actions[*index].name.as_str())
                .collect::<Vec<_>>();
            return make_answer(
                if names.is_empty() {
                    "STRIPS plan: already satisfies the goal (0 actions)".to_string()
                } else {
                    format!(
                        "STRIPS plan ({} actions): {}",
                        names.len(),
                        names.join(" -> ")
                    )
                },
                MECHANISMS[0],
            );
        }
        for (index, action) in actions.iter().enumerate() {
            expansions += 1;
            if expansions > MAX_ACTION_EXPANSIONS {
                return None;
            }
            let Some(next) = apply_action(&state, action) else {
                continue;
            };
            if next == state || visited.contains(&next) {
                continue;
            }
            if plan.len() >= MAX_PLAN_DEPTH {
                truncated = true;
                continue;
            }
            if visited.len() >= MAX_SEARCH_STATES {
                return None;
            }
            visited.insert(next.clone());
            let mut next_plan = plan.clone();
            next_plan.push(index);
            queue.push_back((next, next_plan));
        }
    }
    if truncated {
        None
    } else {
        make_answer(
            "no plan exists in the supplied finite grounded STRIPS model (exhaustive BFS)".into(),
            MECHANISMS[0],
        )
    }
}

fn parse_state_list(value: &str, allow_empty: bool) -> Option<Vec<String>> {
    atom_list(value, allow_empty)
}

fn path_to(target: usize, parents: &[Option<usize>], states: &[String]) -> String {
    let mut path = vec![target];
    let mut current = target;
    while let Some(parent) = parents[current] {
        path.push(parent);
        current = parent;
    }
    path.reverse();
    path.into_iter()
        .map(|index| states[index].as_str())
        .collect::<Vec<_>>()
        .join(" -> ")
}

/// Checks a finite transition system for AG(label) or EF(label).
///
/// Format: `modelcheck: states=idle,running,fault; initial=idle; edges=idle>running|running>fault; labels=idle:safe|running:safe|fault:error; query=AG(safe)`.
/// Dead-end states are terminal; for these two state-label properties, adding
/// an implicit self-loop would not change the result.
pub fn model_check(payload: &str) -> Option<FormalAnswer> {
    if payload.len() > MAX_QUERY_BYTES {
        return None;
    }
    let fields = parse_fields(payload)?;
    let states = parse_state_list(field(&fields, "states")?, false)?;
    if states.is_empty() || states.len() > MAX_STATES {
        return None;
    }
    let state_indices = states
        .iter()
        .enumerate()
        .map(|(index, state)| (state.clone(), index))
        .collect::<HashMap<_, _>>();
    if state_indices.len() != states.len() {
        return None;
    }
    let initial_names = parse_state_list(field(&fields, "initial")?, false)?;
    let mut initial = Vec::new();
    for name in initial_names {
        let index = *state_indices.get(&name)?;
        if initial.contains(&index) {
            return None;
        }
        initial.push(index);
    }
    let mut successors = vec![Vec::new(); states.len()];
    let edge_text = field(&fields, "edges")?;
    if edge_text != "-" {
        for edge in edge_text.split('|') {
            let (from, to) = edge.trim().split_once('>')?;
            let from = *state_indices.get(&from.trim().to_ascii_lowercase())?;
            let to = *state_indices.get(&to.trim().to_ascii_lowercase())?;
            if successors[from].contains(&to) {
                return None;
            }
            successors[from].push(to);
            if successors.iter().map(Vec::len).sum::<usize>() > MAX_EDGES {
                return None;
            }
        }
    }
    let mut labels = vec![HashSet::<String>::new(); states.len()];
    let mut label_states = HashSet::new();
    let label_text = field(&fields, "labels")?;
    if label_text != "-" {
        for entry in label_text.split('|') {
            let (state, labels_text) = entry.trim().split_once(':')?;
            let state = *state_indices.get(&state.trim().to_ascii_lowercase())?;
            let values = atom_list(labels_text, true)?;
            if !label_states.insert(state) {
                return None;
            }
            labels[state].extend(values);
        }
    }
    let query = field(&fields, "query")?.trim();
    let lower_query = query.to_ascii_lowercase();
    let (operator, label) = if let Some(label) = lower_query
        .strip_prefix("ag(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        ("AG", label)
    } else if let Some(label) = lower_query
        .strip_prefix("ef(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        ("EF", label)
    } else {
        return None;
    };
    if !valid_atom(label) {
        return None;
    }

    let mut parents = vec![None; states.len()];
    let mut reached = vec![false; states.len()];
    let mut queue = VecDeque::new();
    for index in initial {
        reached[index] = true;
        queue.push_back(index);
    }
    while let Some(current) = queue.pop_front() {
        for &next in &successors[current] {
            if !reached[next] {
                reached[next] = true;
                parents[next] = Some(current);
                queue.push_back(next);
            }
        }
    }

    if operator == "AG" {
        if let Some(index) = states.iter().enumerate().find_map(|(index, _)| {
            (reached[index] && !labels[index].contains(label)).then_some(index)
        }) {
            return make_answer(
                format!(
                    "AG({label}) violated; counterexample path: {} (label missing at {})",
                    path_to(index, &parents, &states),
                    states[index]
                ),
                MECHANISMS[1],
            );
        }
        let count = reached.iter().filter(|value| **value).count();
        make_answer(
            format!("AG({label}) holds at all {count} reachable states"),
            MECHANISMS[1],
        )
    } else {
        let witness = states.iter().enumerate().find_map(|(index, _)| {
            (reached[index] && labels[index].contains(label)).then_some(index)
        });
        if let Some(index) = witness {
            make_answer(
                format!(
                    "EF({label}) holds; witness path: {}",
                    path_to(index, &parents, &states)
                ),
                MECHANISMS[1],
            )
        } else {
            make_answer(
                format!("EF({label}) fails; no reachable state has label {label}"),
                MECHANISMS[1],
            )
        }
    }
}

/// Explicit-prefix dispatcher for the formal solvers.
pub fn answer(query: &str) -> Option<FormalAnswer> {
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    let (prefix, payload) = query.trim().split_once(':')?;
    match prefix.trim().to_ascii_lowercase().as_str() {
        "strips" => strips_plan(payload.trim()),
        "modelcheck" => model_check(payload.trim()),
        _ => None,
    }
}

pub fn resident_bytes() -> usize {
    8192 + MECHANISMS.iter().map(|name| name.len() + 16).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_bfs_returns_shortest_valid_plan() {
        let query = "strips: init=at_a,clear_b; goal=at_b; actions=move_ab/at_a,clear_b/at_b/at_a,clear_b|move_ba/at_b,clear_a/at_a/at_b,clear_a|noop/at_a/-/-";
        let result = answer(query).unwrap();
        assert_eq!(result.mechanism, "strips-state-space-planning");
        assert_eq!(result.confidence, 1.0);
        assert!(result.text.contains("actions): move_ab"), "{}", result.text);
    }

    #[test]
    fn strips_proves_exhaustive_failure_and_accepts_empty_goal() {
        let impossible = answer("strips: init=at_a; goal=at_b; actions=wait/at_a/-/-").unwrap();
        assert!(impossible.text.starts_with("no plan exists"));
        let already_done = answer("strips: init=-; goal=-; actions=wait/-/-/-").unwrap();
        assert!(already_done.text.contains("already satisfies"));
    }

    #[test]
    fn strips_declines_malformed_conflicting_or_bounded_searches() {
        assert!(answer("strips: init=a; goal=b; actions=bad/a/b/b").is_none());
        assert!(answer("strips: init=a; goal=b; actions=bad/a/b,b/-").is_none());
        assert!(answer("strips: init=a; goal=b; actions=go/a/b/-; actions=go/a/b/-").is_none());
        assert!(answer("strips: init=a; goal=b; actions=go/a/b/-/extra").is_none());
    }

    const MODEL: &str = "modelcheck: states=idle,running,fault; initial=idle; edges=idle>running|running>running|running>fault|fault>fault; labels=idle:safe|running:safe|fault:error; query=AG(safe)";

    #[test]
    fn model_checker_returns_safety_counterexample_and_reachability_witness() {
        let violation = answer(MODEL).unwrap();
        assert_eq!(violation.mechanism, "explicit-state-temporal-checking");
        assert!(
            violation.text.contains("idle -> running -> fault"),
            "{}",
            violation.text
        );
        let witness = answer(&MODEL.replace("AG(safe)", "EF(error)")).unwrap();
        assert!(witness.text.contains("EF(error) holds"));
        assert!(witness.text.contains("idle -> running -> fault"));
        let holds = answer(
            &MODEL
                .replace("AG(safe)", "AG(safe)")
                .replace("fault:error", "fault:safe"),
        )
        .unwrap();
        assert!(holds.text.contains("holds at all 3 reachable states"));
    }

    #[test]
    fn model_checker_reports_unreachable_and_rejects_invalid_models() {
        let unreachable = MODEL
            .replace("fault:error", "fault:safe")
            .replace("EF(error)", "EF(error)");
        let query = unreachable.replace("AG(safe)", "EF(error)");
        assert!(answer(&query).unwrap().text.contains("no reachable state"));
        assert!(
            answer("modelcheck: states=a,b; initial=a; edges=a>z; labels=a:ok; query=EF(ok)")
                .is_none()
        );
        assert!(
            answer("modelcheck: states=a; initial=a; edges=-; labels=a:ok; query=AX(ok)").is_none()
        );
        assert!(answer(
            "modelcheck: states=a; initial=a; edges=-; labels=a:ok|a:bad; query=AG(ok)"
        )
        .is_none());
        assert!(
            answer("modelcheck: states=a; initial=a; edges=-; labels=a:-|a:bad; query=AG(ok)")
                .is_none()
        );
    }

    #[test]
    fn model_checker_honors_initial_state_set_and_abstains_on_oversize() {
        let result =
            answer("modelcheck: states=a,b; initial=a,b; edges=-; labels=a:ok|b:ok; query=AG(ok)")
                .unwrap();
        assert!(result.text.contains("2 reachable states"));
        assert!(answer(&format!("modelcheck: {}", "x".repeat(MAX_QUERY_BYTES))).is_none());
    }
}
