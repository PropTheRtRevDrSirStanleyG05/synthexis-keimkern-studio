//! Additional training-free Pseudo-AI reasoning mechanisms.
//!
//! These solvers operate only on an explicit, user-supplied problem/model;
//! they do not fit a model or invent missing facts. Inputs are deliberately
//! structured, bounded, deterministic, and fail upward on malformed or
//! unsupported cases. Reported confidence describes the computation relative
//! to the supplied inputs, not whether those inputs model the real world.
//!
//! Mechanisms: HMM Viterbi decoding, finite-MDP value iteration, 0/1 knapsack,
//! minimum-cost assignment, Quine–McCluskey Boolean minimization, Dijkstra
//! shortest path, global sequence alignment, 2-D linear programming,
//! convex hull, point-in-polygon, critical-path scheduling, and positive
//! function-free Datalog.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Clone, Debug, PartialEq)]
pub struct ReasoningAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

fn ans(text: String, mechanism: &'static str) -> Option<ReasoningAnswer> {
    Some(ReasoningAnswer {
        text,
        confidence: 0.99,
        mechanism,
    })
}

pub const MECHANISMS: &[&str] = &[
    "hmm-viterbi",
    "mdp-value-iteration",
    "knapsack-dp",
    "assignment-dp",
    "boolean-minimization",
    "weighted-shortest-path",
    "sequence-alignment",
    "linear-programming-2d",
    "convex-hull",
    "point-in-polygon",
    "critical-path",
    "backward-datalog",
];

const MAX_QUERY: usize = 8192;
const EPS: f64 = 1e-9;

/// Approximate built-in code/table footprint; per-request working buffers
/// are bounded by the individual solver limits and are not resident state.
pub fn resident_bytes() -> usize {
    16_384
}

fn fields(input: &str) -> Option<HashMap<String, String>> {
    let mut out = HashMap::new();
    for part in input.split(';') {
        let (key, value) = part.trim().split_once('=')?;
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        if key.is_empty() || out.insert(key, value.to_string()).is_some() {
            return None;
        }
    }
    Some(out)
}

fn get<'a>(map: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    map.get(key).map(String::as_str)
}

fn number(s: &str) -> Option<f64> {
    let x: f64 = s.trim().parse().ok()?;
    x.is_finite().then_some(x)
}

fn ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 48
        && s.chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
}

fn list(s: &str) -> Option<Vec<String>> {
    let xs: Vec<String> = s.split(',').map(|x| x.trim().to_string()).collect();
    if xs.is_empty() || xs.iter().any(|x| !ident(x)) {
        None
    } else {
        Some(xs)
    }
}

fn probability(s: &str) -> Option<f64> {
    let p = number(s)?;
    if (0.0..=1.0).contains(&p) {
        Some(p)
    } else {
        None
    }
}

// ---------- Hidden Markov model: Viterbi decoding ----------
/// Format: `hmm: states=Rainy,Sunny; start=Rainy:0.6,Sunny:0.4;
/// trans=Rainy>Rainy:0.7,Rainy>Sunny:0.3,Sunny>Rainy:0.4,Sunny>Sunny:0.6;
/// emit=Rainy>walk:0.1,Rainy>shop:0.4,Rainy>clean:0.5,
/// Sunny>walk:0.6,Sunny>shop:0.3,Sunny>clean:0.1; obs=walk,shop,clean`.
pub fn hmm_viterbi(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let states = list(get(&f, "states")?)?;
    let obs = list(get(&f, "obs")?)?;
    if states.len() > 32 || obs.is_empty() || obs.len() > 512 {
        return None;
    }
    let state_set: HashSet<&str> = states.iter().map(String::as_str).collect();
    if state_set.len() != states.len() {
        return None;
    }
    let mut start = HashMap::new();
    for item in get(&f, "start")?.split(',') {
        let (s, p) = item.trim().split_once(':')?;
        if !state_set.contains(s.trim())
            || start
                .insert(s.trim().to_string(), probability(p)?)
                .is_some()
        {
            return None;
        }
    }
    if start.len() != states.len() || (start.values().sum::<f64>() - 1.0).abs() > 1e-6 {
        return None;
    }
    let mut trans: HashMap<(String, String), f64> = HashMap::new();
    for item in get(&f, "trans")?.split(',') {
        let (pair, p) = item.trim().split_once(':')?;
        let (a, b) = pair.split_once('>')?;
        let (a, b) = (a.trim(), b.trim());
        if !state_set.contains(a)
            || !state_set.contains(b)
            || trans
                .insert((a.to_string(), b.to_string()), probability(p)?)
                .is_some()
        {
            return None;
        }
    }
    let mut emit: HashMap<(String, String), f64> = HashMap::new();
    for item in get(&f, "emit")?.split(',') {
        let (pair, p) = item.trim().split_once(':')?;
        let (s, symbol) = pair.split_once('>')?;
        let (s, symbol) = (s.trim(), symbol.trim());
        if !state_set.contains(s)
            || !ident(symbol)
            || emit
                .insert((s.to_string(), symbol.to_string()), probability(p)?)
                .is_some()
        {
            return None;
        }
    }
    for s in &states {
        let row: f64 = trans
            .iter()
            .filter(|((a, _), _)| a == s)
            .map(|(_, p)| p)
            .sum();
        if (row - 1.0).abs() > 1e-6
            || !states
                .iter()
                .all(|t| trans.contains_key(&(s.clone(), t.clone())))
        {
            return None;
        }
        let row: f64 = emit
            .iter()
            .filter(|((a, _), _)| a == s)
            .map(|(_, p)| p)
            .sum();
        if (row - 1.0).abs() > 1e-6
            || obs
                .iter()
                .any(|o| !emit.contains_key(&(s.clone(), o.clone())))
        {
            return None;
        }
    }
    let logp = |p: f64| if p == 0.0 { f64::NEG_INFINITY } else { p.ln() };
    let mut scores: Vec<f64> = states
        .iter()
        .map(|s| logp(start[s]) + logp(emit[&(s.clone(), obs[0].clone())]))
        .collect();
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(obs.len().saturating_sub(1));
    for o in obs.iter().skip(1) {
        let mut next = vec![f64::NEG_INFINITY; states.len()];
        let mut parents = vec![0usize; states.len()];
        for (j, to) in states.iter().enumerate() {
            let e = logp(emit[&(to.clone(), o.clone())]);
            for (i, from) in states.iter().enumerate() {
                let score = scores[i] + logp(trans[&(from.clone(), to.clone())]) + e;
                if score > next[j] + EPS {
                    next[j] = score;
                    parents[j] = i;
                }
            }
        }
        scores = next;
        back.push(parents);
    }
    let mut at = (0..states.len()).max_by(|&a, &b| {
        scores[a]
            .total_cmp(&scores[b])
            .then_with(|| states[b].cmp(&states[a]))
    })?;
    if !scores[at].is_finite() {
        return None;
    }
    let final_score = scores[at];
    let mut path = vec![at];
    for parents in back.iter().rev() {
        at = parents[at];
        path.push(at);
    }
    path.reverse();
    let decoded = path
        .iter()
        .map(|&i| states[i].as_str())
        .collect::<Vec<_>>()
        .join(",");
    ans(
        format!(
            "Viterbi path: {decoded} (log probability {:.6}; observations {})",
            final_score,
            obs.join(",")
        ),
        "hmm-viterbi",
    )
}

// ---------- Finite Markov decision process: value iteration ----------
/// Format: `mdp: gamma=0.9; states=A,B; rewards=A:0,B:1;
/// transitions=A>go>B:1|A>wait>A:1|B>stop>B:1`.
/// Transitions are state/action/next-state/probability; each state/action
/// row must sum to one. Rewards are state rewards and all state names must be
/// explicitly listed.
pub fn mdp_value_iteration(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let states = list(get(&f, "states")?)?;
    if states.len() > 64 {
        return None;
    }
    let state_set: HashSet<&str> = states.iter().map(String::as_str).collect();
    if state_set.len() != states.len() {
        return None;
    }
    let gamma = number(get(&f, "gamma")?)?;
    if !(0.0..1.0).contains(&gamma) {
        return None;
    }
    let mut rewards = HashMap::new();
    for pair in get(&f, "rewards")?.split(',') {
        let (s, r) = pair.trim().split_once(':')?;
        let s = s.trim();
        if !state_set.contains(s) || rewards.insert(s.to_string(), number(r)?).is_some() {
            return None;
        }
    }
    if rewards.len() != states.len() {
        return None;
    }
    let mut transitions: BTreeMap<(String, String), Vec<(String, f64)>> = BTreeMap::new();
    for edge in get(&f, "transitions")?.split('|') {
        let p: Vec<&str> = edge.trim().split('>').collect();
        if p.len() != 3 {
            return None;
        }
        let (s, action, tail) = (p[0].trim(), p[1].trim(), p[2].trim());
        let (next, prob) = tail.split_once(':')?;
        let (s, action, next) = (s.to_string(), action.to_string(), next.trim().to_string());
        if !state_set.contains(s.as_str()) || !state_set.contains(next.as_str()) || !ident(&action)
        {
            return None;
        }
        transitions
            .entry((s, action))
            .or_default()
            .push((next, probability(prob)?));
    }
    if transitions.is_empty()
        || transitions
            .values()
            .any(|row| (row.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() > 1e-6)
    {
        return None;
    }
    let mut actions: HashMap<String, Vec<(String, Vec<(String, f64)>)>> = HashMap::new();
    for ((s, a), row) in transitions {
        actions.entry(s).or_default().push((a, row));
    }
    if states.iter().any(|s| !actions.contains_key(s)) {
        return None;
    }
    for acts in actions.values_mut() {
        acts.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let mut value: HashMap<String, f64> = states.iter().map(|s| (s.clone(), 0.0)).collect();
    let mut policy = HashMap::new();
    let mut converged = false;
    for _ in 0..10_000 {
        let mut delta: f64 = 0.0;
        let mut next = HashMap::new();
        for s in &states {
            let mut best: Option<(String, f64)> = None;
            for (a, row) in &actions[s] {
                let q = rewards[s] + gamma * row.iter().map(|(t, p)| p * value[t]).sum::<f64>();
                if best.as_ref().map_or(true, |(ba, bv)| {
                    q > *bv + 1e-12 || ((q - *bv).abs() <= 1e-12 && a < ba)
                }) {
                    best = Some((a.clone(), q));
                }
            }
            let (action, v) = best?;
            delta = delta.max((v - value[s]).abs());
            next.insert(s.clone(), v);
            policy.insert(s.clone(), action);
        }
        value = next;
        if delta < 1e-10 {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }
    let result = states
        .iter()
        .map(|s| format!("{s}:{} (V={:.5})", policy[s], value[s]))
        .collect::<Vec<_>>()
        .join(", ");
    ans(
        format!("optimal policy: {result} (gamma={gamma})"),
        "mdp-value-iteration",
    )
}

// ---------- Exact 0/1 knapsack ----------
/// Format: `knapsack: capacity=7; items=maple:4:9|oak:3:7|pine:2:4`.
/// Items are `name:integer-weight:value`; the empty selection is allowed.
pub fn knapsack(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let capacity: usize = get(&f, "capacity")?.parse().ok()?;
    if capacity > 20_000 {
        return None;
    }
    let mut items = Vec::new();
    let mut names = HashSet::new();
    for item in get(&f, "items")?.split('|') {
        let p: Vec<&str> = item.trim().split(':').collect();
        if p.len() != 3 || !ident(p[0].trim()) {
            return None;
        }
        let name = p[0].trim().to_string();
        let weight: usize = p[1].trim().parse().ok()?;
        let value = number(p[2])?;
        if weight == 0 || weight > capacity || !names.insert(name.clone()) {
            return None;
        }
        items.push((name, weight, value));
    }
    if items.is_empty()
        || items.len() > 200
        || (items.len() + 1).checked_mul(capacity + 1)? > 4_000_000
    {
        return None;
    }
    let width = capacity + 1;
    let mut dp = vec![0.0f64; (items.len() + 1) * width];
    for i in 1..=items.len() {
        let (_, w, v) = &items[i - 1];
        for c in 0..=capacity {
            let skip = dp[(i - 1) * width + c];
            let take = if c >= *w {
                dp[(i - 1) * width + c - *w] + v
            } else {
                f64::NEG_INFINITY
            };
            dp[i * width + c] = if take > skip + EPS { take } else { skip };
        }
    }
    let mut chosen = Vec::new();
    let (mut c, mut weight) = (capacity, 0usize);
    for i in (1..=items.len()).rev() {
        if dp[i * width + c] > dp[(i - 1) * width + c] + EPS {
            let (name, w, _) = &items[i - 1];
            chosen.push(name.clone());
            c -= *w;
            weight += *w;
        }
    }
    chosen.reverse();
    ans(
        format!(
            "knapsack value={:.6}, weight={weight}/{capacity}, items=[{}]",
            dp[items.len() * width + capacity],
            chosen.join(",")
        ),
        "knapsack-dp",
    )
}

// ---------- Minimum-cost one-to-one assignment ----------
/// Format: `assign: 5,2,4; 3,6,1; 4,2,7`. Rows and columns are indexed
/// from zero. Subset dynamic programming gives a globally optimal square
/// assignment for up to 12 rows; ties choose the lowest column first.
pub fn assignment(payload: &str) -> Option<ReasoningAnswer> {
    let rows: Vec<Vec<f64>> = payload
        .split(';')
        .map(|r| r.split(',').map(number).collect::<Option<Vec<_>>>())
        .collect::<Option<Vec<_>>>()?;
    let n = rows.len();
    if n == 0 || n > 12 || rows.iter().any(|r| r.len() != n) {
        return None;
    }
    let size = 1usize.checked_shl(n as u32)?;
    let mut dp = vec![f64::INFINITY; size];
    let mut parent = vec![usize::MAX; size];
    dp[0] = 0.0;
    for mask in 0..size {
        let row = mask.count_ones() as usize;
        if row >= n || !dp[mask].is_finite() {
            continue;
        }
        for col in 0..n {
            if mask & (1 << col) != 0 {
                continue;
            }
            let next = mask | (1 << col);
            let cost = dp[mask] + rows[row][col];
            if cost < dp[next] - EPS {
                dp[next] = cost;
                parent[next] = mask;
            }
        }
    }
    let mut mask = size - 1;
    if !dp[mask].is_finite() {
        return None;
    }
    let mut pairs = Vec::new();
    while mask != 0 {
        let prev = parent[mask];
        if prev == usize::MAX {
            return None;
        }
        let col = (mask ^ prev).trailing_zeros() as usize;
        let row = prev.count_ones() as usize;
        pairs.push(format!("{row}->{col}"));
        mask = prev;
    }
    pairs.reverse();
    ans(
        format!(
            "minimum assignment cost={:.6}: {}",
            dp[size - 1],
            pairs.join(", ")
        ),
        "assignment-dp",
    )
}

// ---------- Quine–McCluskey Boolean minimization ----------
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Implicant {
    bits: u8,
    mask: u8,
}
impl Implicant {
    fn covers(self, minterm: u8) -> bool {
        (self.bits & !self.mask) == (minterm & !self.mask)
    }
    fn literals(self, n: usize) -> usize {
        n - self.mask.count_ones() as usize
    }
    fn combine(self, other: Self) -> Option<Self> {
        if self.mask != other.mask {
            return None;
        }
        let diff = (self.bits ^ other.bits) & !self.mask;
        if diff.count_ones() != 1 {
            return None;
        }
        Some(Self {
            bits: self.bits & !diff,
            mask: self.mask | diff,
        })
    }
}
fn parse_minterms(s: &str, max: u8) -> Option<Vec<u8>> {
    if s.trim().is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for p in s.split(',') {
        let x: u8 = p.trim().parse().ok()?;
        if x > max {
            return None;
        }
        out.push(x);
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}
fn implicant_text(imp: Implicant, vars: &[char]) -> String {
    let n = vars.len();
    let mut parts = Vec::new();
    for (i, v) in vars.iter().enumerate() {
        let bit = 1u8 << (n - 1 - i);
        if imp.mask & bit == 0 {
            parts.push(if imp.bits & bit != 0 {
                v.to_string()
            } else {
                format!("~{v}")
            });
        }
    }
    if parts.is_empty() {
        "1".into()
    } else {
        parts.join("")
    }
}
pub fn boolean_minimize(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let var_s = get(&f, "vars")?;
    let vars: Vec<char> = var_s.chars().collect();
    if vars.is_empty() || vars.len() > 6 || vars.iter().any(|c| !c.is_ascii_alphabetic()) {
        return None;
    }
    let mut uniq = HashSet::new();
    if vars.iter().any(|c| !uniq.insert(c.to_ascii_uppercase())) {
        return None;
    }
    let max = (1u8 << vars.len()) - 1;
    let on = parse_minterms(get(&f, "minterms")?, max)?;
    let dc = match get(&f, "dontcare") {
        Some(s) => parse_minterms(s, max)?,
        None => Vec::new(),
    };
    if on.iter().any(|x| dc.contains(x)) {
        return None;
    }
    if on.is_empty() {
        return ans("minimal SOP: 0".into(), "boolean-minimization");
    }
    if on.len() + dc.len() == max as usize + 1 {
        return ans("minimal SOP: 1".into(), "boolean-minimization");
    }
    let mut current: BTreeSet<Implicant> = on
        .iter()
        .chain(&dc)
        .map(|&bits| Implicant { bits, mask: 0 })
        .collect();
    let mut primes = BTreeSet::new();
    loop {
        let terms: Vec<Implicant> = current.iter().copied().collect();
        let mut used = HashSet::new();
        let mut next = BTreeSet::new();
        for i in 0..terms.len() {
            for j in i + 1..terms.len() {
                if let Some(combined) = terms[i].combine(terms[j]) {
                    used.insert(terms[i]);
                    used.insert(terms[j]);
                    next.insert(combined);
                }
            }
        }
        primes.extend(terms.into_iter().filter(|x| !used.contains(x)));
        if next.is_empty() {
            break;
        }
        current = next;
    }
    let candidates: Vec<Implicant> = primes
        .into_iter()
        .filter(|p| on.iter().any(|&m| p.covers(m)))
        .collect();
    let target: u64 = on.iter().fold(0u64, |b, m| b | (1u64 << m));
    let covers: Vec<u64> = candidates
        .iter()
        .map(|p| {
            on.iter()
                .filter(|&&m| p.covers(m))
                .fold(0u64, |b, &m| b | (1u64 << m))
        })
        .collect();
    let mut best: Option<(usize, usize, Vec<usize>)> = None;
    let mut nodes = 0usize;
    fn search(
        uncovered: u64,
        chosen: &mut Vec<usize>,
        lits: usize,
        on: &[u8],
        vars: usize,
        candidates: &[Implicant],
        covers: &[u64],
        best: &mut Option<(usize, usize, Vec<usize>)>,
        nodes: &mut usize,
    ) {
        *nodes += 1;
        if *nodes > 250_000 {
            return;
        }
        if uncovered == 0 {
            let mut sorted = chosen.clone();
            sorted.sort_unstable();
            let cost = (chosen.len(), lits);
            let better = best.as_ref().map_or(true, |(bt, bl, bi)| {
                cost.0 < *bt || (cost.0 == *bt && (cost.1 < *bl || (cost.1 == *bl && sorted < *bi)))
            });
            if better {
                *best = Some((cost.0, cost.1, sorted));
            }
            return;
        }
        if best
            .as_ref()
            .map_or(false, |(bt, _, _)| chosen.len() >= *bt)
        {
            return;
        }
        let mut selected = None;
        let mut min_options = usize::MAX;
        for &m in on {
            let bit = 1u64 << m;
            if uncovered & bit == 0 {
                continue;
            }
            let count = covers
                .iter()
                .enumerate()
                .filter(|(i, c)| *c & bit != 0 && !chosen.contains(i))
                .count();
            if count < min_options {
                min_options = count;
                selected = Some(m);
            }
        }
        let Some(m) = selected else { return };
        if min_options == 0 {
            return;
        }
        let mut options: Vec<usize> = (0..candidates.len())
            .filter(|&i| covers[i] & (1u64 << m) != 0 && !chosen.contains(&i))
            .collect();
        options.sort_by_key(|&i| (candidates[i].literals(vars), candidates[i]));
        for i in options {
            chosen.push(i);
            search(
                uncovered & !covers[i],
                chosen,
                lits + candidates[i].literals(vars),
                on,
                vars,
                candidates,
                covers,
                best,
                nodes,
            );
            chosen.pop();
            if *nodes > 250_000 {
                return;
            }
        }
    }
    search(
        target,
        &mut Vec::new(),
        0,
        &on,
        vars.len(),
        &candidates,
        &covers,
        &mut best,
        &mut nodes,
    );
    if nodes > 250_000 {
        return None;
    }
    let (_, _, chosen) = best?;
    let mut terms: Vec<String> = chosen
        .iter()
        .map(|&i| implicant_text(candidates[i], &vars))
        .collect();
    terms.sort();
    ans(
        format!("minimal SOP: {}", terms.join(" + ")),
        "boolean-minimization",
    )
}

// ---------- Weighted nonnegative shortest path: Dijkstra ----------
pub fn weighted_shortest_path(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let source = get(&f, "source")?;
    let target = get(&f, "target")?;
    if !ident(source) || !ident(target) {
        return None;
    }
    let mut graph: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
    for edge in get(&f, "edges")?.split('|') {
        let (pair, w) = edge.trim().split_once(':')?;
        let (a, b) = pair.split_once('>')?;
        let (a, b, w) = (a.trim(), b.trim(), number(w)?);
        if !ident(a) || !ident(b) || w < 0.0 {
            return None;
        }
        graph
            .entry(a.to_string())
            .or_default()
            .push((b.to_string(), w));
        graph.entry(b.to_string()).or_default();
        if graph.len() > 500 {
            return None;
        }
    }
    if !graph.contains_key(source) || graph.values().map(Vec::len).sum::<usize>() > 2000 {
        return None;
    }
    if !graph.contains_key(target) {
        return ans(
            format!("no route from {source} to {target}"),
            "weighted-shortest-path",
        );
    }
    for edges in graph.values_mut() {
        edges.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let nodes: Vec<String> = graph.keys().cloned().collect();
    let mut dist: HashMap<String, f64> = nodes.iter().map(|n| (n.clone(), f64::INFINITY)).collect();
    let mut prev: HashMap<String, String> = HashMap::new();
    let mut visited = HashSet::new();
    dist.insert(source.into(), 0.0);
    loop {
        let current = nodes
            .iter()
            .filter(|n| !visited.contains(*n))
            .min_by(|a, b| dist[*a].total_cmp(&dist[*b]).then_with(|| a.cmp(b)))
            .cloned();
        let Some(u) = current else { break };
        if !dist[&u].is_finite() {
            break;
        }
        if u == target {
            break;
        }
        visited.insert(u.clone());
        for (v, w) in &graph[&u] {
            let candidate = dist[&u] + w;
            if candidate < dist[v] - EPS {
                dist.insert(v.clone(), candidate);
                prev.insert(v.clone(), u.clone());
            }
        }
    }
    if !dist[target].is_finite() {
        return ans(
            format!("no route from {source} to {target}"),
            "weighted-shortest-path",
        );
    }
    let mut path = vec![target.to_string()];
    while path.last().map(String::as_str) != Some(source) {
        let p = prev.get(path.last()?)?.clone();
        path.push(p);
        if path.len() > nodes.len() {
            return None;
        }
    }
    path.reverse();
    ans(
        format!(
            "shortest path cost={:.6}: {}",
            dist[target],
            path.join(" -> ")
        ),
        "weighted-shortest-path",
    )
}

// ---------- Needleman–Wunsch global sequence alignment ----------
/// Format: `align: match=2; mismatch=-1; gap=-2; a=GATTACA; b=GCATGCU`.
pub fn sequence_alignment(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let score_match: i32 = get(&f, "match")?.parse().ok()?;
    let score_mismatch: i32 = get(&f, "mismatch")?.parse().ok()?;
    let gap: i32 = get(&f, "gap")?.parse().ok()?;
    let a: Vec<char> = get(&f, "a")?.chars().collect();
    let b: Vec<char> = get(&f, "b")?.chars().collect();
    if a.is_empty()
        || b.is_empty()
        || a.len() > 500
        || b.len() > 500
        || (a.len() + 1).checked_mul(b.len() + 1)? > 250_000
    {
        return None;
    }
    let width = b.len() + 1;
    let mut dp = vec![0i32; (a.len() + 1) * width];
    let mut trace = vec![0u8; dp.len()];
    for i in 1..=a.len() {
        dp[i * width] = (i as i32).checked_mul(gap)?;
        trace[i * width] = 1;
    }
    for j in 1..=b.len() {
        dp[j] = (j as i32).checked_mul(gap)?;
        trace[j] = 2;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let diag = dp[(i - 1) * width + j - 1].checked_add(if a[i - 1] == b[j - 1] {
                score_match
            } else {
                score_mismatch
            })?;
            let up = dp[(i - 1) * width + j].checked_add(gap)?;
            let left = dp[i * width + j - 1].checked_add(gap)?;
            let (v, t) = if diag >= up && diag >= left {
                (diag, 0)
            } else if up >= left {
                (up, 1)
            } else {
                (left, 2)
            };
            dp[i * width + j] = v;
            trace[i * width + j] = t;
        }
    }
    let (mut i, mut j) = (a.len(), b.len());
    let (mut aa, mut bb) = (Vec::new(), Vec::new());
    while i > 0 || j > 0 {
        match trace[i * width + j] {
            0 if i > 0 && j > 0 => {
                aa.push(a[i - 1]);
                bb.push(b[j - 1]);
                i -= 1;
                j -= 1;
            }
            1 if i > 0 => {
                aa.push(a[i - 1]);
                bb.push('-');
                i -= 1;
            }
            2 if j > 0 => {
                aa.push('-');
                bb.push(b[j - 1]);
                j -= 1;
            }
            _ => return None,
        }
    }
    aa.reverse();
    bb.reverse();
    ans(
        format!(
            "global alignment score={}:\n{}\n{}",
            dp[a.len() * width + b.len()],
            aa.iter().collect::<String>(),
            bb.iter().collect::<String>()
        ),
        "sequence-alignment",
    )
}

// ---------- Exact 2-D linear programming by vertex enumeration ----------
/// Max/min c1*x+c2*y subject to A*x+B*y<=C and x,y>=0.
/// Format: `lp: direction=max; objective=3,2; constraints=1,1,4|1,0,2|0,1,3`.
/// To keep the result rigorous, all constraints must have nonnegative A,B
/// and jointly bound x and y; unsupported/unbounded cases decline.
pub fn linear_program_2d(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let direction = get(&f, "direction")?.to_ascii_lowercase();
    if direction != "max" && direction != "min" {
        return None;
    }
    let c: Vec<f64> = get(&f, "objective")?
        .split(',')
        .map(number)
        .collect::<Option<Vec<_>>>()?;
    if c.len() != 2 {
        return None;
    }
    let constraints: Vec<Vec<f64>> = get(&f, "constraints")?
        .split('|')
        .map(|r| r.split(',').map(number).collect::<Option<Vec<_>>>())
        .collect::<Option<Vec<_>>>()?;
    if constraints.is_empty()
        || constraints.len() > 100
        || constraints
            .iter()
            .any(|r| r.len() != 3 || r[0] < 0.0 || r[1] < 0.0)
    {
        return None;
    }
    if !constraints.iter().any(|r| r[0] > EPS) || !constraints.iter().any(|r| r[1] > EPS) {
        return None;
    }
    let mut lines = constraints.clone();
    lines.push(vec![1.0, 0.0, 0.0]);
    lines.push(vec![0.0, 1.0, 0.0]);
    let mut points = Vec::new();
    for i in 0..lines.len() {
        for j in i + 1..lines.len() {
            let d = lines[j][0] * lines[i][1] - lines[i][0] * lines[j][1];
            if d.abs() <= EPS {
                continue;
            }
            let x = (lines[j][2] * lines[i][1] - lines[i][2] * lines[j][1]) / d;
            let y = (lines[i][2] * lines[j][0] - lines[j][2] * lines[i][0]) / d;
            if x < -EPS || y < -EPS || constraints.iter().any(|r| r[0] * x + r[1] * y > r[2] + EPS)
            {
                continue;
            }
            points.push((x.max(0.0), y.max(0.0)));
        }
    }
    if points.is_empty() {
        return None;
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    points.dedup_by(|a, b| (a.0 - b.0).abs() <= EPS && (a.1 - b.1).abs() <= EPS);
    let best = points.into_iter().reduce(|a, b| {
        let va = c[0] * a.0 + c[1] * a.1;
        let vb = c[0] * b.0 + c[1] * b.1;
        let better = if direction == "max" {
            vb > va + EPS
        } else {
            vb < va - EPS
        };
        if better {
            b
        } else {
            a
        }
    })?;
    let value = c[0] * best.0 + c[1] * best.1;
    ans(
        format!(
            "{} LP optimum: x={:.6}, y={:.6}, objective={:.6}",
            direction, best.0, best.1, value
        ),
        "linear-programming-2d",
    )
}

// ---------- Convex hull: monotone chain ----------
fn point(s: &str) -> Option<(f64, f64)> {
    let (x, y) = s.trim().split_once(',')?;
    Some((number(x)?, number(y)?))
}
fn parse_points(s: &str, sep: char, max: usize) -> Option<Vec<(f64, f64)>> {
    let parts: Vec<&str> = if sep == ' ' {
        s.split_whitespace().collect()
    } else {
        s.split(sep).collect()
    };
    let points: Vec<(f64, f64)> = parts.into_iter().map(point).collect::<Option<Vec<_>>>()?;
    if points.is_empty() || points.len() > max {
        None
    } else {
        Some(points)
    }
}
fn cross(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}
pub fn convex_hull(payload: &str) -> Option<ReasoningAnswer> {
    let mut points = parse_points(payload, ' ', 1000)?;
    points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    points.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    if points.len() < 3 {
        return ans(
            format!(
                "convex hull: {}",
                points
                    .iter()
                    .map(|p| format!("{:.6},{:.6}", p.0, p.1))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            "convex-hull",
        );
    }
    let mut lower = Vec::new();
    for &p in &points {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= EPS {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for &p in points.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= EPS {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    let area = (0..lower.len())
        .map(|i| {
            lower[i].0 * lower[(i + 1) % lower.len()].1
                - lower[(i + 1) % lower.len()].0 * lower[i].1
        })
        .sum::<f64>()
        .abs()
        * 0.5;
    ans(
        format!(
            "convex hull (area={area:.6}): {}",
            lower
                .iter()
                .map(|p| format!("{:.6},{:.6}", p.0, p.1))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        "convex-hull",
    )
}

// ---------- Point location in a polygon ----------
pub fn point_in_polygon(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let poly = parse_points(get(&f, "polygon")?, '|', 1000)?;
    if poly.len() < 3 {
        return None;
    }
    let p = point(get(&f, "point")?)?;
    let mut inside = false;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let cr = cross(a, b, p);
        let dot = (p.0 - a.0) * (p.0 - b.0) + (p.1 - a.1) * (p.1 - b.1);
        if cr.abs() <= EPS && dot <= EPS {
            return ans("point is on polygon boundary".into(), "point-in-polygon");
        }
        if (a.1 > p.1) != (b.1 > p.1) {
            let x = a.0 + (p.1 - a.1) * (b.0 - a.0) / (b.1 - a.1);
            if p.0 < x {
                inside = !inside;
            }
        }
    }
    ans(
        if inside {
            "point is inside polygon"
        } else {
            "point is outside polygon"
        }
        .into(),
        "point-in-polygon",
    )
}

// ---------- Critical path in a dependency DAG ----------
/// Format: `critical: durations=A:3,B:2,C:4,D:1; deps=A>B,A>C,B>D,C>D`.
pub fn critical_path(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let mut duration = BTreeMap::new();
    for item in get(&f, "durations")?.split(',') {
        let (name, d) = item.trim().split_once(':')?;
        let d = number(d)?;
        if !ident(name.trim()) || d < 0.0 || duration.insert(name.trim().to_string(), d).is_some() {
            return None;
        }
    }
    if duration.is_empty() || duration.len() > 500 {
        return None;
    }
    let mut succ: BTreeMap<String, BTreeSet<String>> = duration
        .keys()
        .map(|n| (n.clone(), BTreeSet::new()))
        .collect();
    let mut indegree: HashMap<String, usize> = duration.keys().map(|n| (n.clone(), 0)).collect();
    let deps = get(&f, "deps")?;
    if !deps.trim().is_empty() {
        for e in deps.split(',') {
            let (a, b) = e.trim().split_once('>')?;
            let (a, b) = (a.trim(), b.trim());
            if !duration.contains_key(a) || !duration.contains_key(b) || a == b {
                return None;
            }
            if succ.get_mut(a)?.insert(b.to_string()) {
                *indegree.get_mut(b)? += 1;
            }
        }
    }
    let mut ready: BTreeSet<String> = indegree
        .iter()
        .filter(|(_, d)| **d == 0)
        .map(|(n, _)| n.clone())
        .collect();
    let mut order = Vec::new();
    while let Some(n) = ready.iter().next().cloned() {
        ready.remove(&n);
        order.push(n.clone());
        for next in &succ[&n] {
            let d = indegree.get_mut(next)?;
            *d -= 1;
            if *d == 0 {
                ready.insert(next.clone());
            }
        }
    }
    if order.len() != duration.len() {
        return None;
    }
    let mut finish: HashMap<String, f64> = HashMap::new();
    let mut pred: HashMap<String, String> = HashMap::new();
    for n in &order {
        let start = succ
            .iter()
            .filter(|(_, outs)| outs.contains(n))
            .map(|(parent, _)| finish[parent])
            .max_by(f64::total_cmp)
            .unwrap_or(0.0);
        // On equal predecessor finish times, select the lexically smaller path deterministically.
        let parent = succ
            .iter()
            .filter(|(_, outs)| outs.contains(n))
            .map(|(p, _)| p)
            .filter(|p| (finish[*p] - start).abs() <= EPS)
            .min();
        if let Some(p) = parent {
            pred.insert(n.clone(), p.clone());
        }
        finish.insert(n.clone(), start + duration[n]);
    }
    let end = order
        .iter()
        .max_by(|a, b| finish[*a].total_cmp(&finish[*b]).then_with(|| b.cmp(a)))?
        .clone();
    let total = finish[&end];
    let mut path = vec![end.clone()];
    while let Some(p) = pred.get(path.last()?) {
        path.push(p.clone());
        if path.len() > duration.len() {
            return None;
        }
    }
    path.reverse();
    ans(
        format!("critical path duration={total:.6}: {}", path.join(" -> ")),
        "critical-path",
    )
}

// ---------- Query-directed, bounded function-free Datalog ----------
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum Term {
    Var(String),
    Const(String),
}
type Atom = (String, Vec<Term>);
#[derive(Clone)]
struct DatalogRule {
    head: Atom,
    body: Vec<Atom>,
}
type Substitution = HashMap<String, Term>;

fn parse_atom(s: &str) -> Option<Atom> {
    let s = s.trim();
    let open = s.find('(')?;
    if !s.ends_with(')')
        || s[open + 1..s.len() - 1]
            .chars()
            .any(|c| c == '(' || c == ')')
    {
        return None;
    }
    let pred = s[..open].trim();
    if !ident(pred) {
        return None;
    }
    let inside = s[open + 1..s.len() - 1].trim();
    let mut args = Vec::new();
    if !inside.is_empty() {
        for raw in inside.split(',') {
            let name = raw.trim();
            if !ident(name) {
                return None;
            }
            let first = name.chars().next()?;
            args.push(if first.is_ascii_uppercase() {
                Term::Var(name.into())
            } else {
                Term::Const(name.into())
            });
        }
    }
    (args.len() <= 8).then(|| (pred.to_string(), args))
}

fn split_top_level(s: &str, separator: char) -> Option<Vec<&str>> {
    let (mut depth, mut start) = (0i32, 0usize);
    let mut out = Vec::new();
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
            }
            c if c == separator && depth == 0 => {
                let part = s[start..i].trim();
                if part.is_empty() {
                    return None;
                }
                out.push(part);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    let tail = s[start..].trim();
    if tail.is_empty() {
        return None;
    }
    out.push(tail);
    Some(out)
}

fn apply_term(term: &Term, subst: &Substitution) -> Option<Term> {
    let mut cur = term.clone();
    let mut seen = HashSet::new();
    loop {
        match cur {
            Term::Var(ref v) => {
                if !seen.insert(v.clone()) {
                    return None;
                }
                match subst.get(v) {
                    Some(next) => cur = next.clone(),
                    None => return Some(cur),
                }
            }
            Term::Const(_) => return Some(cur),
        }
    }
}

fn unify_term(a: &Term, b: &Term, subst: &mut Substitution) -> bool {
    let (Some(a), Some(b)) = (apply_term(a, subst), apply_term(b, subst)) else {
        return false;
    };
    match (a, b) {
        (Term::Const(a), Term::Const(b)) => a == b,
        (Term::Var(a), Term::Var(b)) if a == b => true,
        (Term::Var(v), term) | (term, Term::Var(v)) => {
            subst.insert(v, term);
            true
        }
    }
}

fn unify_atom(a: &Atom, b: &Atom, subst: &mut Substitution) -> bool {
    a.0 == b.0
        && a.1.len() == b.1.len()
        && a.1.iter().zip(&b.1).all(|(x, y)| unify_term(x, y, subst))
}

fn apply_atom(atom: &Atom, subst: &Substitution) -> Option<Atom> {
    Some((
        atom.0.clone(),
        atom.1
            .iter()
            .map(|t| apply_term(t, subst))
            .collect::<Option<Vec<_>>>()?,
    ))
}

fn fresh_rule(rule: &DatalogRule, serial: u64) -> DatalogRule {
    fn fresh(atom: &Atom, serial: u64, vars: &mut HashMap<String, String>) -> Atom {
        (
            atom.0.clone(),
            atom.1
                .iter()
                .map(|term| match term {
                    Term::Const(c) => Term::Const(c.clone()),
                    Term::Var(v) => Term::Var(
                        vars.entry(v.clone())
                            .or_insert_with(|| format!("__d{serial}_{v}"))
                            .clone(),
                    ),
                })
                .collect(),
        )
    }
    let mut vars = HashMap::new();
    DatalogRule {
        head: fresh(&rule.head, serial, &mut vars),
        body: rule
            .body
            .iter()
            .map(|a| fresh(a, serial, &mut vars))
            .collect(),
    }
}

#[derive(Clone)]
enum DatalogTraceEvent {
    Fact(usize, Atom),
    Rule(usize, Atom),
}

type DatalogProof = (Substitution, BTreeSet<usize>, Vec<DatalogTraceEvent>);

struct DatalogAnswerEvidence {
    support: BTreeSet<usize>,
    trace: Vec<String>,
}

const DATALOG_TRACE_MAX_EVENTS: usize = 128;
const DATALOG_TRACE_MAX_BYTES: usize = 4096;

fn solve_datalog(
    goals: &[Atom],
    facts: &[Atom],
    rules: &[DatalogRule],
    subst: &Substitution,
    dependencies: &BTreeSet<usize>,
    trace: &[DatalogTraceEvent],
    trace_enabled: bool,
    depth: usize,
    serial: &mut u64,
    budget: &mut usize,
    exceeded: &mut bool,
    results: &mut Vec<DatalogProof>,
) {
    if *budget == 0 || depth > 32 {
        *exceeded = true;
        return;
    }
    *budget -= 1;
    if goals.is_empty() {
        if results.len() >= 50 {
            *exceeded = true;
        } else {
            results.push((subst.clone(), dependencies.clone(), trace.to_vec()));
        }
        return;
    }
    let Some(goal) = apply_atom(&goals[0], subst) else {
        *exceeded = true;
        return;
    };
    let rest = &goals[1..];
    for (fact_index, fact) in facts
        .iter()
        .enumerate()
        .filter(|(_, f)| f.0 == goal.0 && f.1.len() == goal.1.len())
    {
        let mut next = subst.clone();
        if unify_atom(&goal, fact, &mut next) {
            let mut next_dependencies = dependencies.clone();
            next_dependencies.insert(fact_index);
            let mut next_trace = trace.to_vec();
            if trace_enabled {
                next_trace.push(DatalogTraceEvent::Fact(fact_index, fact.clone()));
            }
            solve_datalog(
                rest,
                facts,
                rules,
                &next,
                &next_dependencies,
                &next_trace,
                trace_enabled,
                depth + 1,
                serial,
                budget,
                exceeded,
                results,
            );
            if *exceeded {
                return;
            }
        }
    }
    for (rule_index, rule) in rules
        .iter()
        .enumerate()
        .filter(|(_, r)| r.head.0 == goal.0 && r.head.1.len() == goal.1.len())
    {
        *serial = (*serial).wrapping_add(1);
        let rule = fresh_rule(rule, *serial);
        let mut next = subst.clone();
        if !unify_atom(&goal, &rule.head, &mut next) {
            continue;
        }
        let mut next_goals = rule.body;
        next_goals.extend_from_slice(rest);
        let mut next_trace = trace.to_vec();
        if trace_enabled {
            next_trace.push(DatalogTraceEvent::Rule(rule_index, goal.clone()));
        }
        solve_datalog(
            &next_goals,
            facts,
            rules,
            &next,
            dependencies,
            &next_trace,
            trace_enabled,
            depth + 1,
            serial,
            budget,
            exceeded,
            results,
        );
        if *exceeded {
            return;
        }
    }
}

fn datalog_solve_results(
    query: &Atom,
    facts: &[Atom],
    rules: &[DatalogRule],
    trace_enabled: bool,
) -> Option<Vec<DatalogProof>> {
    let mut budget = 20_000usize;
    let mut serial = 0u64;
    let mut exceeded = false;
    let mut results = Vec::new();
    solve_datalog(
        std::slice::from_ref(query),
        facts,
        rules,
        &Substitution::new(),
        &BTreeSet::new(),
        &[],
        trace_enabled,
        0,
        &mut serial,
        &mut budget,
        &mut exceeded,
        &mut results,
    );
    (!exceeded).then_some(results)
}

fn datalog_render_atom(atom: &Atom) -> String {
    fn render_term(term: &Term) -> String {
        match term {
            Term::Const(value) => value.clone(),
            Term::Var(name) => format!("?{name}"),
        }
    }
    format!(
        "{}({})",
        atom.0,
        atom.1.iter().map(render_term).collect::<Vec<_>>().join(",")
    )
}

fn datalog_render_trace_event(event: &DatalogTraceEvent, subst: &Substitution) -> String {
    match event {
        DatalogTraceEvent::Fact(index, atom) => {
            format!("fact#{} matches {}", index + 1, datalog_render_atom(atom))
        }
        DatalogTraceEvent::Rule(index, goal) => {
            let derived = apply_atom(goal, subst).unwrap_or_else(|| goal.clone());
            format!(
                "rule#{} derives {}",
                index + 1,
                datalog_render_atom(&derived)
            )
        }
    }
}

fn datalog_answer_bindings(
    vars: &BTreeSet<String>,
    results: &[DatalogProof],
) -> BTreeMap<String, DatalogAnswerEvidence> {
    let mut answers: BTreeMap<String, DatalogAnswerEvidence> = BTreeMap::new();
    for (result, dependencies, trace) in results {
        let answer = if vars.is_empty() {
            Some("proved".to_string())
        } else {
            let mut fields = Vec::new();
            let mut complete = true;
            for var in vars {
                match apply_term(&Term::Var(var.clone()), result) {
                    Some(Term::Const(value)) => fields.push(format!("{var}={value}")),
                    _ => {
                        complete = false;
                        break;
                    }
                }
            }
            complete.then(|| fields.join(", "))
        };
        let Some(answer) = answer else { continue };
        let replace = match answers.get(&answer) {
            Some(current) => {
                dependencies.len() < current.support.len()
                    || (dependencies.len() == current.support.len()
                        && dependencies < &current.support)
            }
            None => true,
        };
        if replace {
            answers.insert(
                answer,
                DatalogAnswerEvidence {
                    support: dependencies.clone(),
                    trace: trace
                        .iter()
                        .map(|event| datalog_render_trace_event(event, result))
                        .collect(),
                },
            );
        }
    }
    answers
}

/// symbols). Requires ground facts and returns only complete proof results.
/// Optional `explain=true` reports a shortest supplied-fact support and tests
/// each premise deletion for whether that particular answer disappears.
/// Optional `trace=true` includes the selected successful backward-proof path.
/// The trace is output-bounded and reports truncation explicitly.
/// Format: `datalog: facts=parent(alice,bob)|parent(bob,carol);
/// rules=ancestor(X,Y):-parent(X,Y)|ancestor(X,Y):-parent(X,Z),ancestor(Z,Y);
/// query=ancestor(alice,Y)`.
pub fn datalog(payload: &str) -> Option<ReasoningAnswer> {
    let f = fields(payload)?;
    let facts: Vec<Atom> = get(&f, "facts")?
        .split('|')
        .filter(|s| !s.trim().is_empty())
        .map(parse_atom)
        .collect::<Option<Vec<_>>>()?;
    if facts.len() > 512
        || facts
            .iter()
            .any(|a| a.1.iter().any(|t| matches!(t, Term::Var(_))))
    {
        return None;
    }
    let mut rules = Vec::new();
    for raw in get(&f, "rules")?
        .split('|')
        .filter(|s| !s.trim().is_empty())
    {
        let (head, body) = raw.split_once(":-")?;
        let head = parse_atom(head)?;
        let body: Vec<Atom> = split_top_level(body, ',')?
            .into_iter()
            .map(parse_atom)
            .collect::<Option<Vec<_>>>()?;
        if body.is_empty() || body.len() > 32 {
            return None;
        }
        rules.push(DatalogRule { head, body });
    }
    if rules.len() > 128
        || facts.len() + rules.iter().map(|r| r.body.len() + 1).sum::<usize>() > 1024
    {
        return None;
    }
    let query = parse_atom(get(&f, "query")?)?;
    let explain = match get(&f, "explain") {
        None | Some("false") => false,
        Some("true") => true,
        _ => return None,
    };
    let trace_enabled = match get(&f, "trace") {
        None | Some("false") => false,
        Some("true") => true,
        _ => return None,
    };
    if explain && facts.len() > 32 {
        return None;
    }
    let mut vars = BTreeSet::new();
    for term in &query.1 {
        if let Term::Var(v) = term {
            vars.insert(v.clone());
        }
    }
    let results = datalog_solve_results(&query, &facts, &rules, trace_enabled)?;
    let answers = datalog_answer_bindings(&vars, &results);
    if answers.is_empty() {
        return None;
    }
    let mut flips: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    if explain {
        for removed in 0..facts.len() {
            let remaining: Vec<Atom> = facts
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != removed)
                .map(|(_, fact)| fact.clone())
                .collect();
            let counterfactual = datalog_solve_results(&query, &remaining, &rules, false)?;
            let counterfactual_answers = datalog_answer_bindings(&vars, &counterfactual);
            for answer in answers.keys() {
                if !counterfactual_answers.contains_key(answer) {
                    flips.entry(answer.clone()).or_default().insert(removed);
                }
            }
        }
    }
    let mut trace_event_count = 0usize;
    let mut trace_byte_count = 0usize;
    let mut trace_truncated = false;
    let mut rendered = Vec::new();
    for (answer, evidence) in &answers {
        let mut details = Vec::new();
        if explain || trace_enabled {
            let premises = evidence
                .support
                .iter()
                .map(|index| format!("fact#{}", index + 1))
                .collect::<Vec<_>>()
                .join(",");
            if explain {
                let flipped = flips
                    .get(answer)
                    .into_iter()
                    .flatten()
                    .map(|index| format!("fact#{}", index + 1))
                    .collect::<Vec<_>>()
                    .join(",");
                details.push(format!(
                    "premises={premises}; counterfactual-flips={}",
                    if flipped.is_empty() { "none" } else { &flipped }
                ));
            } else {
                details.push(format!("premises={premises}"));
            }
        }
        if trace_enabled {
            let mut events = Vec::new();
            for event in &evidence.trace {
                let separator_bytes = if events.is_empty() { 0 } else { 4 };
                if trace_event_count >= DATALOG_TRACE_MAX_EVENTS
                    || trace_byte_count + separator_bytes + event.len() > DATALOG_TRACE_MAX_BYTES
                {
                    trace_truncated = true;
                    break;
                }
                trace_byte_count += separator_bytes + event.len();
                trace_event_count += 1;
                events.push(event.as_str());
            }
            let trace_text = if events.is_empty() && trace_truncated {
                "truncated".to_string()
            } else if events.is_empty() {
                "none".to_string()
            } else {
                events.join(" -> ")
            };
            details.push(format!("trace={trace_text}"));
        }
        rendered.push(if details.is_empty() {
            answer.clone()
        } else {
            format!("{answer} [{}]", details.join("; "))
        });
    }
    let mut text = format!("Datalog proofs: {}", rendered.join("; "));
    if trace_truncated {
        text.push_str("; trace-truncated=true (caps: 128 events / 4096 bytes)");
    }
    ans(text, "backward-datalog")
}

/// Explicit-prefix dispatcher used by both the cascade and local API.
pub fn answer(query: &str) -> Option<ReasoningAnswer> {
    if query.len() > MAX_QUERY {
        return None;
    }
    let q = query.trim();
    let (prefix, payload) = q.split_once(':')?;
    match prefix.trim().to_ascii_lowercase().as_str() {
        "hmm" => hmm_viterbi(payload.trim()),
        "mdp" => mdp_value_iteration(payload.trim()),
        "knapsack" => knapsack(payload.trim()),
        "assign" => assignment(payload.trim()),
        "bool" => boolean_minimize(payload.trim()),
        "route" => weighted_shortest_path(payload.trim()),
        "align" => sequence_alignment(payload.trim()),
        "lp" => linear_program_2d(payload.trim()),
        "hull" => convex_hull(payload.trim()),
        "inside" => point_in_polygon(payload.trim()),
        "critical" => critical_path(payload.trim()),
        "datalog" => datalog(payload.trim()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hhm_viterbi_finds_state_path_and_rejects_bad_rows() {
        let q = "hmm: states=Rainy,Sunny; start=Rainy:0.6,Sunny:0.4; trans=Rainy>Rainy:0.7,Rainy>Sunny:0.3,Sunny>Rainy:0.4,Sunny>Sunny:0.6; emit=Rainy>walk:0.1,Rainy>shop:0.4,Rainy>clean:0.5,Sunny>walk:0.6,Sunny>shop:0.3,Sunny>clean:0.1; obs=walk,shop,clean";
        let a = answer(q).unwrap();
        assert!(a.text.contains("Sunny,Rainy,Rainy"), "{}", a.text);
        assert!(hmm_viterbi("states=A; start=A:0.2; trans=A>A:1; emit=A>x:1; obs=x").is_none());
    }

    #[test]
    fn mdp_value_iteration_prefers_high_value_action() {
        let a = answer("mdp: gamma=0.9; states=A,B; rewards=A:0,B:1; transitions=A>go>B:1|A>wait>A:1|B>stay>B:1").unwrap();
        assert!(a.text.contains("A:go"), "{}", a.text);
        assert!(a.text.contains("B:stay"));
    }

    #[test]
    fn knapsack_and_assignment_are_optimal() {
        let k = answer("knapsack: capacity=7; items=maple:4:9|oak:3:7|pine:2:4").unwrap();
        assert!(k.text.contains("value=16"), "{}", k.text);
        assert!(k.text.contains("maple,oak"));
        let a = answer("assign: 5,2,4; 3,6,1; 4,2,7").unwrap();
        assert!(a.text.contains("cost=7"), "{}", a.text);
    }

    #[test]
    fn boolean_minimizes_and_handles_constant() {
        let a = answer("bool: vars=AB; minterms=1,3").unwrap();
        assert!(a.text.contains("minimal SOP: B"), "{}", a.text);
        assert_eq!(
            answer("bool: vars=ABC; minterms=0,1,2,3,4,5,6,7")
                .unwrap()
                .text,
            "minimal SOP: 1"
        );
    }

    #[test]
    fn weighted_path_handles_no_route_and_optimal_route() {
        let a = answer("route: source=A; target=D; edges=A>B:4|A>C:1|C>B:1|B>D:2|C>D:8").unwrap();
        assert!(a.text.contains("cost=4.000000"), "{}", a.text);
        assert!(a.text.contains("A -> C -> B -> D"));
        assert!(answer("route: source=A; target=Z; edges=A>B:1")
            .unwrap()
            .text
            .contains("no route"));
    }

    #[test]
    fn global_alignment_and_lp() {
        let a = answer("align: match=2; mismatch=-1; gap=-2; a=GATTACA; b=GCATGCU").unwrap();
        assert!(a.text.contains("alignment score="));
        let p = answer("lp: direction=max; objective=3,2; constraints=1,1,4|1,0,2|0,1,3").unwrap();
        assert!(p.text.contains("x=2.000000, y=2.000000"), "{}", p.text);
        assert!(p.text.contains("objective=10.000000"));
    }

    #[test]
    fn geometry_and_polygon_boundary() {
        let h = answer("hull: 0,0 1,0 1,1 0,1 0.5,0.5").unwrap();
        assert!(h.text.contains("area=1.000000"), "{}", h.text);
        assert!(h.text.contains("0.000000,0.000000"));
        assert!(answer("inside: polygon=0,0|4,0|4,4|0,4; point=2,2")
            .unwrap()
            .text
            .contains("inside"));
        assert!(answer("inside: polygon=0,0|4,0|4,4|0,4; point=4,2")
            .unwrap()
            .text
            .contains("boundary"));
    }

    #[test]
    fn critical_path_computes_dag_and_declines_cycle() {
        let a = answer("critical: durations=A:3,B:2,C:4,D:1; deps=A>B,A>C,B>D,C>D").unwrap();
        assert!(a.text.contains("duration=8.000000"), "{}", a.text);
        assert!(a.text.contains("A -> C -> D"));
        assert!(answer("critical: durations=A:1,B:1; deps=A>B,B>A").is_none());
    }

    #[test]
    fn datalog_proves_recursive_transitive_closure_and_abstains() {
        let q = "datalog: facts=parent(alice,bob)|parent(bob,carol)|parent(carol,dana); rules=ancestor(X,Y):-parent(X,Y)|ancestor(X,Y):-parent(X,Z),ancestor(Z,Y); query=ancestor(alice,Y)";
        let a = answer(q).unwrap();
        assert!(a.text.contains("Y=bob"), "{}", a.text);
        assert!(a.text.contains("Y=carol"), "{}", a.text);
        assert!(a.text.contains("Y=dana"), "{}", a.text);
        assert!(
            answer("datalog: facts=parent(alice,bob); rules=; query=parent(alice,bob)")
                .unwrap()
                .text
                .contains("proved")
        );
        assert!(
            answer("datalog: facts=parent(alice,bob); rules=; query=parent(alice,carol)").is_none()
        );
    }

    #[test]
    fn datalog_tracks_premises_and_counterfactual_answer_flips() {
        let q = "datalog: facts=parent(alice,bob)|parent(bob,carol)|parent(alice,bob)|parent(alice,dana); rules=ancestor(X,Y):-parent(X,Y)|ancestor(X,Y):-parent(X,Z),ancestor(Z,Y); query=ancestor(alice,Y); explain=true";
        let result = answer(q).unwrap();
        assert_eq!(
            result.text,
            "Datalog proofs: Y=bob [premises=fact#1; counterfactual-flips=none]; Y=carol [premises=fact#1,fact#2; counterfactual-flips=fact#2]; Y=dana [premises=fact#4; counterfactual-flips=fact#4]"
        );
        assert!(answer(
            "datalog: facts=parent(alice,bob); rules=; query=parent(alice,bob); explain=maybe"
        )
        .is_none());
    }

    #[test]
    fn datalog_traces_successful_derivations_and_marks_truncation() {
        let base = "datalog: facts=parent(alice,bob)|parent(bob,carol); rules=ancestor(X,Y):-parent(X,Y)|ancestor(X,Y):-parent(X,Z),ancestor(Z,Y); query=ancestor(alice,Y)";
        assert_eq!(answer(base).unwrap().text, "Datalog proofs: Y=bob; Y=carol");
        assert_eq!(
            answer(&format!("{base}; trace=true")).unwrap().text,
            "Datalog proofs: Y=bob [premises=fact#1; trace=rule#1 derives ancestor(alice,bob) -> fact#1 matches parent(alice,bob)]; Y=carol [premises=fact#1,fact#2; trace=rule#2 derives ancestor(alice,carol) -> fact#1 matches parent(alice,bob) -> rule#1 derives ancestor(bob,carol) -> fact#2 matches parent(bob,carol)]"
        );
        assert!(answer(&format!("{base}; trace=maybe")).is_none());

        let facts = (0..50)
            .map(|index| format!("seed(v{index})"))
            .collect::<Vec<_>>()
            .join("|");
        let many = format!(
            "datalog: facts={facts}; rules=mid(X):-seed(X)|out(X):-mid(X); query=out(X); trace=true"
        );
        let traced_many = answer(&many).unwrap().text;
        assert!(traced_many.contains("X=v0"), "{traced_many}");
        assert!(
            traced_many.contains("trace-truncated=true (caps: 128 events / 4096 bytes)"),
            "{traced_many}"
        );
    }

    #[test]
    fn strict_dispatch_limits_and_unknown_prefix() {
        assert!(answer("hmm: not a model").is_none());
        assert!(answer("open ended question").is_none());
        assert!(answer(&"x".repeat(MAX_QUERY + 1)).is_none());
        assert_eq!(MECHANISMS.len(), 12);
    }
}
