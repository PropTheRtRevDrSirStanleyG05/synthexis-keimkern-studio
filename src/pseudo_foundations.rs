//! Bounded training-free formal and algorithmic Pseudo-AI mechanisms.
//!
//! All computations are over explicit caller-supplied inputs. They do not
//! train or infer missing facts; malformed, unsupported, or over-budget
//! requests decline so the combined cascade can escalate.
//!
//! Mechanisms: Chomsky-normal-form CFG recognition/counting (CYK), complete
//! DFA minimization, bounded Petri-net reachability/deadlock analysis,
//! tolerance-aware linear-system RREF, Edmonds-Karp max-flow/min-cut, and
//! Kruskal minimum spanning trees/forests.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq)]
pub struct FoundationAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

pub const MECHANISMS: &[&str] = &[
    "cfg-cyk",
    "dfa-minimization",
    "petri-reachability",
    "petri-deadlocks",
    "linear-algebra-rref",
    "max-flow-min-cut",
    "minimum-spanning-forest",
];

const MAX_QUERY: usize = 8192;
const EPS: f64 = 1e-10;

fn response(text: String, mechanism: &'static str) -> Option<FoundationAnswer> {
    Some(FoundationAnswer {
        text,
        confidence: 0.99,
        mechanism,
    })
}

fn fields(input: &str) -> Option<HashMap<String, String>> {
    let mut out = HashMap::new();
    for part in input.split(';') {
        let (key, value) = part.trim().split_once('=')?;
        let key = key.trim().to_ascii_lowercase();
        if key.is_empty() || out.insert(key, value.trim().to_string()).is_some() {
            return None;
        }
    }
    Some(out)
}

fn get<'a>(map: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    map.get(key).map(String::as_str)
}

fn ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 32
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn name_list(s: &str) -> Option<Vec<String>> {
    let names: Vec<String> = s.split(',').map(|x| x.trim().to_string()).collect();
    if names.is_empty() || names.iter().any(|x| !ident(x)) {
        return None;
    }
    let mut seen = HashSet::new();
    names
        .iter()
        .all(|x| seen.insert(x.clone()))
        .then_some(names)
}

fn finite(s: &str) -> Option<f64> {
    let x = s.trim().parse::<f64>().ok()?;
    x.is_finite().then_some(x)
}

// ---------- Bounded context-free grammar recognition: CYK ----------
/// Recognize a whitespace-tokenized sentence with a CFG in Chomsky normal
/// form. Payload: `start=S; tokens=the cat sleeps; rules=S->NP VP; ...`.
/// Terminals must be quoted; binary rules use two nonterminal names.
/// Returns the parse count capped at one million, which also exposes ambiguity.
pub fn cfg_cyk(payload: &str) -> Option<FoundationAnswer> {
    let f = fields(payload)?;
    let start = get(&f, "start")?;
    if !ident(start) {
        return None;
    }
    let tokens: Vec<&str> = get(&f, "tokens")?.split_whitespace().collect();
    if tokens.is_empty() || tokens.len() > 64 {
        return None;
    }
    let mut raw_rules: Vec<(String, String)> = Vec::new();
    for rule in get(&f, "rules")?.split('|') {
        let (lhs, rhs_list) = rule.trim().split_once("->")?;
        let lhs = lhs.trim();
        if !ident(lhs) {
            return None;
        }
        for rhs in rhs_list.split('/') {
            // `/` separates alternative productions inside one rule clause.
            let rhs = rhs.trim();
            if rhs.is_empty() {
                return None; // epsilon is outside this bounded CNF subset
            }
            raw_rules.push((lhs.to_string(), rhs.to_string()));
            if raw_rules.len() > 256 {
                return None;
            }
        }
    }
    let nonterminals: HashSet<String> = raw_rules.iter().map(|(lhs, _)| lhs.clone()).collect();
    if !nonterminals.contains(start) {
        return None;
    }
    let mut terminal_rules = HashSet::new();
    let mut binary_rules = HashSet::new();
    for (lhs, rhs) in raw_rules {
        let words: Vec<&str> = rhs.split_whitespace().collect();
        match words.as_slice() {
            [token] if token.starts_with('"') && token.ends_with('"') && token.len() >= 2 => {
                let terminal = &token[1..token.len() - 1];
                if terminal.is_empty() || terminal.chars().any(char::is_whitespace) {
                    return None;
                }
                terminal_rules.insert((lhs, terminal.to_string()));
            }
            [left, right]
                if ident(left)
                    && ident(right)
                    && nonterminals.contains(*left)
                    && nonterminals.contains(*right) =>
            {
                binary_rules.insert((lhs, (*left).to_string(), (*right).to_string()));
            }
            _ => return None,
        }
    }
    if terminal_rules.is_empty() {
        return None;
    }
    let binary: Vec<(String, String, String)> = binary_rules.into_iter().collect();
    let n = tokens.len();
    let mut chart: Vec<Vec<HashMap<String, u64>>> = (0..n)
        .map(|_| (0..n).map(|_| HashMap::new()).collect())
        .collect();
    for (lhs, terminal) in &terminal_rules {
        for (i, token) in tokens.iter().enumerate() {
            if *token == terminal {
                chart[i][i].insert(lhs.clone(), 1);
            }
        }
    }
    let mut operations = 0usize;
    const OP_LIMIT: usize = 2_000_000;
    const COUNT_CAP: u64 = 1_000_000;
    for span in 2..=n {
        for lo in 0..=n - span {
            let hi = lo + span - 1;
            for split in lo..hi {
                for (lhs, left, right) in &binary {
                    operations += 1;
                    if operations > OP_LIMIT {
                        return None;
                    }
                    let a = chart[lo][split].get(left).copied().unwrap_or(0);
                    let b = chart[split + 1][hi].get(right).copied().unwrap_or(0);
                    if a > 0 && b > 0 {
                        let ways = a.saturating_mul(b).min(COUNT_CAP);
                        let slot = chart[lo][hi].entry(lhs.clone()).or_insert(0);
                        *slot = slot.saturating_add(ways).min(COUNT_CAP);
                    }
                }
            }
        }
    }
    let count = chart[0][n - 1].get(start).copied().unwrap_or(0);
    if count == 0 {
        return response(
            "sentence is not generated by the supplied CNF grammar".into(),
            "cfg-cyk",
        );
    }
    let count_text = if count == COUNT_CAP {
        format!("at least {COUNT_CAP} (count capped)")
    } else {
        count.to_string()
    };
    response(
        format!("sentence is generated by the supplied CNF grammar; parse count: {count_text}"),
        "cfg-cyk",
    )
}

// ---------- Complete DFA minimization by partition refinement ----------
/// Payload: `states=A,B; alphabet=0,1; start=A; accept=B; transitions=A,0,A|A,1,B|...`.
/// The transition table must be complete and deterministic. Unreachable states
/// are removed before Moore-style partition refinement.
pub fn minimize_dfa(payload: &str) -> Option<FoundationAnswer> {
    let f = fields(payload)?;
    let states = name_list(get(&f, "states")?)?;
    let alphabet = name_list(get(&f, "alphabet")?)?;
    if states.len() > 256 || alphabet.len() > 32 {
        return None;
    }
    let state_ix: HashMap<&str, usize> = states
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let symbol_ix: HashMap<&str, usize> = alphabet
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let start = *state_ix.get(get(&f, "start")?)?;
    let accept: HashSet<usize> = match get(&f, "accept")? {
        "" => HashSet::new(),
        s => s
            .split(',')
            .map(|x| state_ix.get(x.trim()).copied())
            .collect::<Option<_>>()?,
    };
    let mut transition = vec![vec![usize::MAX; alphabet.len()]; states.len()];
    for edge in get(&f, "transitions")?.split('|') {
        let p: Vec<&str> = edge.split(',').map(str::trim).collect();
        if p.len() != 3 {
            return None;
        }
        let (from, symbol, to) = (
            *state_ix.get(p[0])?,
            *symbol_ix.get(p[1])?,
            *state_ix.get(p[2])?,
        );
        if transition[from][symbol] != usize::MAX {
            return None;
        }
        transition[from][symbol] = to;
    }
    if transition
        .iter()
        .any(|row| row.iter().any(|to| *to == usize::MAX))
    {
        return None;
    }
    let mut reachable = HashSet::new();
    let mut queue = VecDeque::from([start]);
    reachable.insert(start);
    while let Some(state) = queue.pop_front() {
        for &next in &transition[state] {
            if reachable.insert(next) {
                queue.push_back(next);
            }
        }
    }
    let mut live: Vec<usize> = reachable.into_iter().collect();
    live.sort_unstable();
    let removed = states.len() - live.len();
    let mut class = vec![usize::MAX; states.len()];
    for &state in &live {
        class[state] = usize::from(accept.contains(&state));
    }
    loop {
        let mut signatures: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        let mut next_class = vec![usize::MAX; states.len()];
        for &state in &live {
            let mut signature = Vec::with_capacity(alphabet.len() + 1);
            signature.push(usize::from(accept.contains(&state)));
            signature.extend(transition[state].iter().map(|&to| class[to]));
            let next_id = signatures.len();
            let id = *signatures.entry(signature).or_insert(next_id);
            next_class[state] = id;
        }
        if live.iter().all(|&state| next_class[state] == class[state]) {
            class = next_class;
            break;
        }
        class = next_class;
    }
    let class_count = live.iter().map(|&s| class[s]).max().map_or(0, |x| x + 1);
    let mut members = vec![Vec::new(); class_count];
    for &state in &live {
        members[class[state]].push(states[state].clone());
    }
    for group in &mut members {
        group.sort();
    }
    let groups = members
        .iter()
        .map(|g| format!("{{{}}}", g.join(",")))
        .collect::<Vec<_>>()
        .join(" ");
    let mut reduced = Vec::new();
    for (id, group) in members.iter().enumerate() {
        let representative = *state_ix.get(group.first()?.as_str())?;
        for (symbol, sym) in alphabet.iter().enumerate() {
            reduced.push(format!(
                "C{id} --{sym}--> C{}",
                class[transition[representative][symbol]]
            ));
        }
    }
    response(
        format!(
            "minimal reachable DFA: {} state(s) (removed {removed} unreachable); start=C{}; accepting classes=[{}]; classes={}; transitions={}",
            class_count,
            class[start],
            members.iter().enumerate().filter(|(_, g)| g.iter().any(|s| accept.contains(&state_ix[s.as_str()]))).map(|(i, _)| format!("C{i}")).collect::<Vec<_>>().join(","),
            groups,
            reduced.join(", ")
        ),
        "dfa-minimization",
    )
}

// ---------- Bounded Petri-net reachability and deadlock enumeration ----------
#[derive(Clone)]
struct PetriTransition {
    name: String,
    consume: Vec<u16>,
    produce: Vec<u16>,
}

fn place_values(s: &str, places: &[String], allow_empty: bool) -> Option<Vec<u16>> {
    let mut out = vec![0u16; places.len()];
    if s.trim().is_empty() {
        return allow_empty.then_some(out);
    }
    let index: HashMap<&str, usize> = places
        .iter()
        .enumerate()
        .map(|(i, p)| (p.as_str(), i))
        .collect();
    let mut seen = HashSet::new();
    for item in s.split(',') {
        let (place, value) = item.trim().split_once(':')?;
        let place = place.trim();
        let value: u16 = value.trim().parse().ok()?;
        let i = *index.get(place)?;
        if !seen.insert(i) {
            return None;
        }
        out[i] = value;
    }
    Some(out)
}

fn petri_model(
    f: &HashMap<String, String>,
) -> Option<(
    Vec<String>,
    Vec<u16>,
    Vec<u16>,
    Vec<PetriTransition>,
    Option<Vec<u16>>,
)> {
    let places = name_list(get(f, "places")?)?;
    if places.len() > 12 {
        return None;
    }
    let initial = place_values(get(f, "initial")?, &places, false)?;
    let capacity = place_values(get(f, "capacity")?, &places, false)?;
    if capacity.iter().any(|&x| x > 64) || initial.iter().zip(&capacity).any(|(m, c)| m > c) {
        return None;
    }
    let mut transitions = Vec::new();
    let mut names = HashSet::new();
    let raw = get(f, "transitions")?;
    if raw.trim().is_empty() {
        return None;
    }
    for item in raw.split('|') {
        let (name, flow) = item.trim().split_once(':')?;
        let (pre, post) = flow.split_once('>')?;
        let name = name.trim();
        if !ident(name) || !names.insert(name.to_string()) {
            return None;
        }
        let consume = place_values(pre, &places, true)?;
        let produce = place_values(post, &places, true)?;
        if consume.iter().zip(&capacity).any(|(x, c)| x > c)
            || produce.iter().zip(&capacity).any(|(x, c)| x > c)
        {
            return None;
        }
        transitions.push(PetriTransition {
            name: name.into(),
            consume,
            produce,
        });
        if transitions.len() > 64 {
            return None;
        }
    }
    let target = match get(f, "target") {
        Some(s) => Some(place_values(s, &places, false)?),
        None => None,
    };
    if target
        .as_ref()
        .map_or(false, |m| m.iter().zip(&capacity).any(|(x, c)| x > c))
    {
        return None;
    }
    Some((places, initial, capacity, transitions, target))
}

const PETRI_STATE_LIMIT: usize = 40_000;

fn petri_search(payload: &str, deadlock_mode: bool) -> Option<FoundationAnswer> {
    let f = fields(payload)?;
    let (places, initial, capacity, transitions, target) = petri_model(&f)?;
    if deadlock_mode == target.is_some() {
        return None;
    }
    if !deadlock_mode && target.is_none() {
        return None;
    }
    let mut markings = vec![initial.clone()];
    let mut parent: Vec<Option<(usize, usize)>> = vec![None];
    let mut seen = HashMap::from([(initial.clone(), 0usize)]);
    let mut queue = VecDeque::from([0usize]);
    let mut deadlocks = 0usize;
    while let Some(index) = queue.pop_front() {
        let marking = markings[index].clone();
        if let Some(want) = target.as_ref() {
            if &marking == want {
                let mut path = Vec::new();
                let mut cursor = index;
                while let Some((prev, transition)) = parent[cursor] {
                    path.push(transitions[transition].name.clone());
                    cursor = prev;
                }
                path.reverse();
                return response(
                    format!(
                        "target marking is reachable in {} firing(s): {}; explored {} marking(s) under declared capacities",
                        path.len(),
                        if path.is_empty() { "(already satisfied)".into() } else { path.join(" -> ") },
                        markings.len()
                    ),
                    "petri-reachability",
                );
            }
        }
        let mut enabled = false;
        for (ti, transition) in transitions.iter().enumerate() {
            if (0..places.len()).any(|p| marking[p] < transition.consume[p]) {
                continue;
            }
            let mut next = marking.clone();
            let mut valid = true;
            for p in 0..places.len() {
                next[p] = next[p] - transition.consume[p] + transition.produce[p];
                if next[p] > capacity[p] {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }
            enabled = true;
            if seen.contains_key(&next) {
                continue;
            }
            if markings.len() >= PETRI_STATE_LIMIT {
                return None;
            }
            let next_index = markings.len();
            seen.insert(next.clone(), next_index);
            markings.push(next);
            parent.push(Some((index, ti)));
            queue.push_back(next_index);
        }
        if !enabled {
            deadlocks += 1;
        }
    }
    if deadlock_mode {
        return response(
            format!(
                "bounded Petri reachability graph is exhausted: {} reachable marking(s), {deadlocks} deadlock marking(s)",
                markings.len()
            ),
            "petri-deadlocks",
        );
    }
    response(
        format!(
            "target marking is unreachable in the complete bounded graph ({} reachable marking(s), {deadlocks} deadlock marking(s))",
            markings.len()
        ),
        "petri-reachability",
    )
}

// ---------- Tolerance-aware linear system solving via RREF ----------
/// Solve A x = b and report rank plus either a unique solution, inconsistency,
/// or a particular solution and null-space basis. This is floating-point
/// elimination with an explicit scale-aware pivot tolerance, not exact algebra.
pub fn solve_linear_system(payload: &str) -> Option<FoundationAnswer> {
    let f = fields(payload)?;
    let rows: Vec<Vec<f64>> = get(&f, "a")?
        .split('|')
        .map(|row| row.split(',').map(finite).collect::<Option<Vec<_>>>())
        .collect::<Option<Vec<_>>>()?;
    let b: Vec<f64> = get(&f, "b")?
        .split(',')
        .map(finite)
        .collect::<Option<_>>()?;
    let m = rows.len();
    let n = rows.first()?.len();
    if m == 0 || m > 32 || n == 0 || n > 32 || b.len() != m || rows.iter().any(|r| r.len() != n) {
        return None;
    }
    let scale = rows
        .iter()
        .flatten()
        .chain(&b)
        .fold(1.0f64, |a, x| a.max(x.abs()));
    let tol = EPS * scale * (m.max(n) as f64);
    let mut aug: Vec<Vec<f64>> = rows
        .into_iter()
        .zip(b)
        .map(|(mut row, rhs)| {
            row.push(rhs);
            row
        })
        .collect();
    let mut pivot_cols = Vec::new();
    let mut pivot_row = 0usize;
    for col in 0..n {
        if pivot_row == m {
            break;
        }
        let best =
            (pivot_row..m).max_by(|&a, &b| aug[a][col].abs().total_cmp(&aug[b][col].abs()))?;
        if aug[best][col].abs() <= tol {
            continue;
        }
        aug.swap(pivot_row, best);
        let divisor = aug[pivot_row][col];
        for j in col..=n {
            aug[pivot_row][j] /= divisor;
        }
        for i in 0..m {
            if i == pivot_row {
                continue;
            }
            let factor = aug[i][col];
            if factor.abs() > tol {
                for j in col..=n {
                    aug[i][j] -= factor * aug[pivot_row][j];
                }
            }
        }
        if aug.iter().flatten().any(|x| !x.is_finite()) {
            return None;
        }
        pivot_cols.push(col);
        pivot_row += 1;
    }
    if aug[pivot_row..]
        .iter()
        .any(|row| row[..n].iter().all(|x| x.abs() <= tol) && row[n].abs() > tol)
    {
        return response(
            format!(
                "inconsistent linear system (rank(A)={}, rank([A|b])={})",
                pivot_cols.len(),
                pivot_cols.len() + 1
            ),
            "linear-algebra-rref",
        );
    }
    let mut particular = vec![0.0; n];
    for (row, &col) in pivot_cols.iter().enumerate() {
        particular[col] = aug[row][n];
    }
    let format_vec = |v: &[f64]| {
        format!(
            "[{}]",
            v.iter()
                .map(|x| format!("{x:.6}"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    if pivot_cols.len() == n {
        return response(
            format!(
                "unique solution (rank={}/{}): x={}",
                pivot_cols.len(),
                n,
                format_vec(&particular)
            ),
            "linear-algebra-rref",
        );
    }
    let pivot_set: HashSet<usize> = pivot_cols.iter().copied().collect();
    let mut basis = Vec::new();
    for free in (0..n).filter(|col| !pivot_set.contains(col)) {
        let mut vector = vec![0.0; n];
        vector[free] = 1.0;
        for (row, &pivot) in pivot_cols.iter().enumerate() {
            vector[pivot] = -aug[row][free];
        }
        basis.push(format_vec(&vector));
    }
    response(
        format!(
            "infinitely many solutions (rank={}/{}): particular={}; null-space basis={}",
            pivot_cols.len(),
            n,
            format_vec(&particular),
            basis.join(" ")
        ),
        "linear-algebra-rref",
    )
}

// ---------- Maximum flow and minimum cut: Edmonds-Karp ----------
/// Directed graph payload: `source=s; sink=t; edges=s,a,3|a,t,2|s,t,1`.
pub fn max_flow_min_cut(payload: &str) -> Option<FoundationAnswer> {
    let f = fields(payload)?;
    let source_name = get(&f, "source")?;
    let sink_name = get(&f, "sink")?;
    if !ident(source_name) || !ident(sink_name) || source_name == sink_name {
        return None;
    }
    let mut names = BTreeSet::from([source_name.to_string(), sink_name.to_string()]);
    let mut edges = Vec::new();
    let raw = get(&f, "edges")?;
    if !raw.trim().is_empty() {
        for item in raw.split('|') {
            let p: Vec<&str> = item.split(',').map(str::trim).collect();
            if p.len() != 3 || !ident(p[0]) || !ident(p[1]) {
                return None;
            }
            let cap = finite(p[2])?;
            if cap < 0.0 {
                return None;
            }
            names.insert(p[0].into());
            names.insert(p[1].into());
            edges.push((p[0].to_string(), p[1].to_string(), cap));
            if edges.len() > 4096 {
                return None;
            }
        }
    }
    if names.len() > 256 {
        return None;
    }
    let nodes: Vec<String> = names.into_iter().collect();
    let index: HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let n = nodes.len();
    let source = *index.get(source_name)?;
    let sink = *index.get(sink_name)?;
    let mut residual = vec![vec![0.0f64; n]; n];
    let mut original = vec![vec![0.0f64; n]; n];
    let mut adjacency = vec![Vec::new(); n];
    let mut has_arc = vec![vec![false; n]; n];
    for (a, b, cap) in edges {
        let (u, v) = (*index.get(a.as_str())?, *index.get(b.as_str())?);
        original[u][v] += cap;
        residual[u][v] += cap;
        if !original[u][v].is_finite() || !residual[u][v].is_finite() {
            return None;
        }
        if !has_arc[u][v] {
            adjacency[u].push(v);
            has_arc[u][v] = true;
        }
        if !has_arc[v][u] {
            adjacency[v].push(u);
            has_arc[v][u] = true;
        }
    }
    for neighbours in &mut adjacency {
        neighbours.sort_unstable();
    }
    let mut flow = 0.0;
    loop {
        let mut parent = vec![usize::MAX; n];
        parent[source] = source;
        let mut queue = VecDeque::from([source]);
        while let Some(u) = queue.pop_front() {
            for &v in &adjacency[u] {
                if parent[v] == usize::MAX && residual[u][v] > EPS {
                    parent[v] = u;
                    if v == sink {
                        break;
                    }
                    queue.push_back(v);
                }
            }
            if parent[sink] != usize::MAX {
                break;
            }
        }
        if parent[sink] == usize::MAX {
            break;
        }
        let mut augment = f64::INFINITY;
        let mut v = sink;
        while v != source {
            let u = parent[v];
            augment = augment.min(residual[u][v]);
            v = u;
        }
        if !augment.is_finite() || augment <= EPS {
            return None;
        }
        v = sink;
        while v != source {
            let u = parent[v];
            residual[u][v] -= augment;
            residual[v][u] += augment;
            v = u;
        }
        flow += augment;
        if !flow.is_finite() {
            return None;
        }
    }
    let mut reachable = HashSet::from([source]);
    let mut queue = VecDeque::from([source]);
    while let Some(u) = queue.pop_front() {
        for &v in &adjacency[u] {
            if residual[u][v] > EPS && reachable.insert(v) {
                queue.push_back(v);
            }
        }
    }
    let mut cut_capacity = 0.0;
    for &u in &reachable {
        for v in 0..n {
            if !reachable.contains(&v) {
                cut_capacity += original[u][v];
            }
        }
    }
    if !cut_capacity.is_finite()
        || (cut_capacity - flow).abs() > EPS * flow.abs().max(1.0) * n as f64
    {
        return None;
    }
    let mut side: Vec<String> = reachable.into_iter().map(|i| nodes[i].clone()).collect();
    side.sort();
    response(format!("maximum flow {source_name}->{sink_name}: {flow:.6}; minimum cut capacity: {cut_capacity:.6}; source side: {{{}}}", side.join(",")), "max-flow-min-cut")
}

// ---------- Minimum spanning tree/forest: Kruskal ----------
struct Dsu {
    parent: Vec<usize>,
    size: Vec<usize>,
    components: usize,
}
impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            components: n,
        }
    }
    fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            self.parent[x] = self.find(self.parent[x]);
        }
        self.parent[x]
    }
    fn union(&mut self, a: usize, b: usize) -> bool {
        let (mut a, mut b) = (self.find(a), self.find(b));
        if a == b {
            return false;
        }
        if self.size[a] < self.size[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        self.size[a] += self.size[b];
        self.components -= 1;
        true
    }
}

/// Undirected weighted graph payload: `nodes=A,B,C; edges=A,B,2|B,C,1|A,C,4`.
pub fn minimum_spanning_forest(payload: &str) -> Option<FoundationAnswer> {
    let f = fields(payload)?;
    let nodes = name_list(get(&f, "nodes")?)?;
    if nodes.len() > 1000 {
        return None;
    }
    let index: HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let raw = get(&f, "edges")?;
    let mut edges = Vec::new();
    if !raw.trim().is_empty() {
        for item in raw.split('|') {
            let p: Vec<&str> = item.split(',').map(str::trim).collect();
            if p.len() != 3 {
                return None;
            }
            let u = *index.get(p[0])?;
            let v = *index.get(p[1])?;
            let weight = finite(p[2])?;
            edges.push((weight, u, v));
            if edges.len() > 10_000 {
                return None;
            }
        }
    }
    edges.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut dsu = Dsu::new(nodes.len());
    let mut chosen = Vec::new();
    let mut total = 0.0;
    for (weight, u, v) in edges {
        if dsu.union(u, v) {
            total += weight;
            if !total.is_finite() {
                return None;
            }
            chosen.push(format!("{}-{}:{weight:.6}", nodes[u], nodes[v]));
        }
    }
    let kind = if dsu.components <= 1 {
        "minimum spanning tree"
    } else {
        "minimum spanning forest"
    };
    response(
        format!(
            "{kind}: total weight {total:.6}; components {}; edges [{}]",
            dsu.components,
            chosen.join(", ")
        ),
        "minimum-spanning-forest",
    )
}

/// Explicit-prefix dispatcher. Every method declines outside its declared
/// structured format; natural-language interpretation remains upstream.
pub fn answer(query: &str) -> Option<FoundationAnswer> {
    if query.len() > MAX_QUERY {
        return None;
    }
    let (prefix, payload) = query.trim().split_once(':')?;
    match prefix.trim().to_ascii_lowercase().as_str() {
        "cfg" => cfg_cyk(payload.trim()),
        "dfa" => minimize_dfa(payload.trim()),
        "petri" => petri_search(payload.trim(), false),
        "petri-deadlocks" => petri_search(payload.trim(), true),
        "linear" => solve_linear_system(payload.trim()),
        "maxflow" => max_flow_min_cut(payload.trim()),
        "mst" => minimum_spanning_forest(payload.trim()),
        _ => None,
    }
}

pub fn resident_bytes() -> usize {
    8_192 + MECHANISMS.iter().map(|name| name.len() + 16).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cyk_recognizes_and_counts_ambiguous_grammar() {
        let q = "cfg: start=S; tokens=a a a; rules=S->S S|S->\"a\"";
        let a = answer(q).unwrap();
        assert_eq!(a.mechanism, "cfg-cyk");
        assert!(a.text.contains("parse count: 2"), "{}", a.text);
        assert!(answer("cfg: start=S; tokens=a b; rules=S->\"a\"|S->\"b\"")
            .unwrap()
            .text
            .contains("not generated"));
        assert!(answer("cfg: start=S; tokens=; rules=S->\"a\"").is_none());
    }

    #[test]
    fn dfa_minimization_removes_unreachable_and_merges_equivalent_states() {
        let q = "dfa: states=A,B,C,D; alphabet=0,1; start=A; accept=C; transitions=A,0,B|A,1,C|B,0,B|B,1,C|C,0,C|C,1,C|D,0,D|D,1,D";
        let a = answer(q).unwrap();
        assert_eq!(a.mechanism, "dfa-minimization");
        assert!(
            a.text.contains("2 state(s) (removed 1 unreachable)"),
            "{}",
            a.text
        );
        assert!(a.text.contains("{A,B}"), "{}", a.text);
        assert!(answer("dfa: states=A; alphabet=0; start=A; accept=; transitions=").is_none());
    }

    fn petri_query(target: Option<&str>) -> String {
        let target = target
            .map(|value| format!("target={value}; "))
            .unwrap_or_default();
        format!("places=p,q; initial=p:1; capacity=p:1,q:1; {target}transitions=move:p:1>q:1|back:q:1>p:1")
    }

    #[test]
    fn petri_reachability_and_deadlocks_are_exact_under_capacity() {
        let q = format!("petri: {}", petri_query(Some("q:1")));
        let a = answer(&q).unwrap();
        assert_eq!(a.mechanism, "petri-reachability");
        assert!(
            a.text.contains("reachable in 1 firing(s): move"),
            "{}",
            a.text
        );
        let q = format!("petri-deadlocks: {}", petri_query(None));
        let a = answer(&q).unwrap();
        assert_eq!(a.mechanism, "petri-deadlocks");
        assert!(
            a.text.contains("2 reachable marking(s), 0 deadlock"),
            "{}",
            a.text
        );
        assert!(answer(
            "petri: places=p; initial=p:2; capacity=p:1; target=p:0; transitions=t:p:1>"
        )
        .is_none());
    }

    #[test]
    fn linear_rref_distinguishes_unique_infinite_and_inconsistent() {
        let unique = answer("linear: a=1,1|1,-1; b=3,1").unwrap();
        assert!(
            unique.text.contains("unique solution") && unique.text.contains("[2.000000, 1.000000]"),
            "{}",
            unique.text
        );
        let infinite = answer("linear: a=1,1; b=2").unwrap();
        assert!(
            infinite.text.contains("infinitely many solutions")
                && infinite.text.contains("null-space basis")
        );
        let inconsistent = answer("linear: a=1,1|2,2; b=2,5").unwrap();
        assert!(inconsistent.text.contains("inconsistent linear system"));
    }

    #[test]
    fn max_flow_reports_equal_min_cut() {
        let a = answer("maxflow: source=s; sink=t; edges=s,a,3|s,b,2|a,b,1|a,t,2|b,t,3").unwrap();
        assert_eq!(a.mechanism, "max-flow-min-cut");
        assert!(a.text.contains("maximum flow s->t: 5.000000"), "{}", a.text);
        assert!(
            a.text.contains("minimum cut capacity: 5.000000"),
            "{}",
            a.text
        );
        assert!(answer("maxflow: source=s; sink=s; edges=").is_none());
    }

    #[test]
    fn kruskal_returns_minimum_tree_or_forest() {
        let tree = answer("mst: nodes=A,B,C,D; edges=A,B,3|A,C,1|B,C,2|C,D,4|B,D,7").unwrap();
        assert!(
            tree.text
                .contains("minimum spanning tree: total weight 7.000000"),
            "{}",
            tree.text
        );
        assert!(tree.text.contains("components 1"));
        let forest = answer("mst: nodes=A,B,C; edges=A,B,2").unwrap();
        assert!(
            forest.text.contains("minimum spanning forest") && forest.text.contains("components 2")
        );
    }

    #[test]
    fn strict_prefixes_and_bounds_decline() {
        assert_eq!(MECHANISMS.len(), 7);
        assert!(answer("open-ended request").is_none());
        assert!(answer(&"x".repeat(MAX_QUERY + 1)).is_none());
        assert!(answer("cfg: start=S; tokens=a; rules=S->N").is_none());
    }
}
