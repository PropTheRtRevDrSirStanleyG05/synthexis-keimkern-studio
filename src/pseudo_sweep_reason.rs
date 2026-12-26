//! Reasoning / game-theory / graph / scheduling sweep for Pseudo-AI.
//!
//! Training-free, dependency-free, bounded computations over explicit
//! caller-supplied inputs. Nothing here infers missing facts: malformed,
//! unsupported, or over-budget requests decline (`None`) so the cascade can
//! escalate. Identifiers are ASCII alphanumeric plus `_`. Payloads are
//! `key=value` fields separated by `;`. Exact mechanisms report confidence
//! 0.99; heuristic ones (MaxSAT local search when not all clauses are
//! satisfied, label propagation, budget-capped exact searches) report less
//! and say so in their text.
//!
//! Explicit prefixes and payload shapes:
//! ```text
//! dung:        args=A,B,C; attacks=A>B,B>C              (A attacks B)
//! agm:         beliefs=p@10,(p->q)@5,r@1; revise=!q; query=!p
//! ltl:         trace=p,q|p|-; formula=G (p -> F q)      (finite trace, - = empty state)
//! dl:          axioms=Dog<=Animal,Dog<=exists has.Tail; query=Dog<=Animal   (EL fragment)
//! horn:        clauses=r:-p,q|p:-|q:-p; query=r         (also :-p,q denial)
//! twosat:      clauses=a|!b,!a|c
//! maxsat:      clauses=3:a|b,2:!a,1:!b|c                (weight:literals)
//! ilp:         vars=x=0..5,y=0..5; objective=max 3*x+2*y; constraints=x+y<=6
//! dsep:        dag=A>B,A>C,B>D,C>D; x=B; y=C; given=A    (given may be -)
//! scm:         eq=X=2,Y=3*X+1; observed=X=2,Y=7; do=X=5 (counterfactual; omit observed = intervention, noise 0)
//! nash:        a=3,0/0,2; b=3,2/0,1                     (row player a, column player b)
//! shapley:     players=A,B; values=empty=0,A=1,B=1,A+B=3
//! vote:        ballots=A>B>C,A>C>B; method=all          (borda|irv|condorcet|all)
//! stable:      proposers=A,B; receivers=X,Y; proposer_prefs=A:X>Y|B:Y>X; receiver_prefs=X:B>A|Y:A>B
//! vickrey:     bids=Alice=100,Bob=80; reserve=50
//! fair:        agents=A,B; goods=X,Y; values=A:X=60,Y=40|B:X=40,Y=60  (adjusted winner)
//! dinic:       source=A; sink=C; edges=A>B:10,B>C:5     (max flow + min cut)
//! hungarian:   cost=1,2/2,4                             (or profit=... to maximize)
//! bipartite:   left=A,B; right=X,Y; edges=A-X,B-X        (Hopcroft-Karp + Koenig cover)
//! scc:         edges=A>B,B>A,B>C
//! prim:        edges=A-B:1,B-C:2                        (minimum spanning forest)
//! centrality:  edges=A>B,B>C; undirected=false          (Brandes betweenness + closeness)
//! community:   edges=A-B,B-C                            (label propagation, seeded)
//! linkpred:    edges=A-B,B-C; pairs=A-C                 (pairs optional; limit=10)
//! coloring:    edges=A-B,B-C                            (DSATUR exact chromatic number)
//! clique:      edges=A-B,B-C,A-C                        (maximum clique, branch and bound)
//! vertexcover: edges=A-B,B-C                            (exact minimum + 2-approx comparison)
//! setcover:    universe=a,b,c; sets=S1:a,b|S2:b,c       (S1@2:a,b = weighted; greedy + exact)
//! bellman:     source=A; target=C; edges=A>B:1,B>C:-2   (negative weights ok)
//! floyd:       edges=A>B:1,B>C:2; from=A; to=C          (all pairs; from/to optional)
//! cron:        expr=*/15 9-17 * * 1-5; after=2026-12-18T21:43:00; count=3
//! geo:         from=47.6,-122.3; to=45.5,-122.6         (haversine + bearing; or bearing=90; distance_km=100)
//! rrule:       dtstart=2026-01-05T09:00:00; rule=FREQ=WEEKLY,INTERVAL=2,BYDAY=MO,WE,COUNT=6
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

pub const MECHANISMS: &[&str] = &[
    "dung-grounded-extension",
    "agm-prioritized-base-revision",
    "ltl-finite-trace",
    "dl-el-subsumption",
    "horn-forward-chaining",
    "two-sat-implication-scc",
    "maxsat-local-search",
    "ilp-branch-and-bound",
    "causal-d-separation",
    "linear-scm-counterfactual",
    "nash-2x2-equilibrium",
    "shapley-exact",
    "voting-borda-irv-condorcet",
    "gale-shapley-stable-matching",
    "vickrey-auction",
    "fair-division-adjusted-winner",
    "dinic-max-flow",
    "hungarian-assignment",
    "hopcroft-karp-matching",
    "strongly-connected-components",
    "prim-minimum-spanning-forest",
    "brandes-centrality",
    "label-propagation-communities",
    "link-prediction-scores",
    "dsatur-graph-coloring",
    "maximum-clique-branch-bound",
    "minimum-vertex-cover-exact",
    "set-cover-greedy-exact",
    "bellman-ford-shortest-path",
    "floyd-warshall-all-pairs",
    "cron-next-fire",
    "haversine-bearing",
    "rrule-expansion",
];

const MAX_QUERY: usize = 16_384;
const EPS: f64 = 1e-9;

type Answer = Option<(String, f32, &'static str)>;

fn ok(text: String, mechanism: &'static str) -> Answer {
    Some((text, 0.99, mechanism))
}
fn okc(text: String, confidence: f32, mechanism: &'static str) -> Answer {
    Some((text, confidence, mechanism))
}

/// Compact number formatting: integers without a decimal point, otherwise
/// up to 6 decimal places with trailing zeros trimmed.
fn fmt(x: f64) -> String {
    if !x.is_finite() {
        return format!("{x}");
    }
    if (x - x.round()).abs() < 1e-9 && x.abs() < 1e15 {
        return format!("{}", x.round() as i64);
    }
    let s = format!("{x:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn fields(input: &str) -> Option<HashMap<String, String>> {
    let mut out = HashMap::new();
    for part in input.split(';') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (key, value) = part.split_once('=')?;
        let key = key.trim().to_ascii_lowercase();
        if key.is_empty() || out.insert(key, value.trim().to_string()).is_some() {
            return None;
        }
    }
    (!out.is_empty()).then_some(out)
}

fn get<'a>(map: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    map.get(key).map(String::as_str)
}

fn ident(s: &str) -> bool {
    !s.is_empty() && s.len() <= 32 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn name_list(s: &str) -> Option<Vec<String>> {
    if s.trim().is_empty() || s.trim() == "-" {
        return Some(Vec::new());
    }
    let names: Vec<String> = s.split(',').map(|x| x.trim().to_string()).collect();
    if names.iter().any(|x| !ident(x)) {
        return None;
    }
    let mut seen = HashSet::new();
    names
        .iter()
        .all(|x| seen.insert(x.clone()))
        .then_some(names)
}

fn finite(s: &str) -> Option<f64> {
    let x: f64 = s.trim().parse().ok()?;
    x.is_finite().then_some(x)
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "1" => Some(true),
        "false" | "no" | "0" => Some(false),
        _ => None,
    }
}

/// Parse `name=number,name=number` assignments.
fn assignments(s: &str) -> Option<Vec<(String, f64)>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for part in s.split(',') {
        let (name, value) = part.trim().split_once('=')?;
        let name = name.trim().to_string();
        if !ident(&name) || !seen.insert(name.clone()) {
            return None;
        }
        out.push((name, finite(value)?));
    }
    (!out.is_empty()).then_some(out)
}

/// Deterministic xorshift64* PRNG for seeded heuristics.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
}

// ---------------------------------------------------------------------------
// Graph parsing shared by the graph mechanisms.
// Directed edges `A>B[:w]`, undirected edges `A-B[:w]`, comma separated.
// ---------------------------------------------------------------------------

struct Graph {
    names: Vec<String>,
    index: HashMap<String, usize>,
    edges: Vec<(usize, usize, f64)>,
}

impl Graph {
    fn node(&mut self, name: &str) -> Option<usize> {
        if !ident(name) {
            return None;
        }
        if let Some(&i) = self.index.get(name) {
            return Some(i);
        }
        if self.names.len() >= 512 {
            return None;
        }
        let i = self.names.len();
        self.names.push(name.to_string());
        self.index.insert(name.to_string(), i);
        Some(i)
    }
    fn adjacency(&self, directed: bool) -> Vec<Vec<usize>> {
        let mut adj = vec![Vec::new(); self.names.len()];
        let mut seen = HashSet::new();
        for &(u, v, _) in &self.edges {
            if seen.insert((u, v)) {
                adj[u].push(v);
            }
            if !directed && seen.insert((v, u)) {
                adj[v].push(u);
            }
        }
        for a in &mut adj {
            a.sort_unstable();
        }
        adj
    }
}

fn parse_graph(
    nodes: Option<&str>,
    edges: &str,
    directed: bool,
    weighted: bool,
    allow_self: bool,
) -> Option<Graph> {
    let mut g = Graph {
        names: Vec::new(),
        index: HashMap::new(),
        edges: Vec::new(),
    };
    if let Some(list) = nodes {
        for name in name_list(list)? {
            g.node(&name)?;
        }
    }
    let sep = if directed { '>' } else { '-' };
    if edges.trim().is_empty() || edges.trim() == "-" {
        return (!g.names.is_empty()).then_some(g);
    }
    for token in edges.split(',') {
        let token = token.trim();
        let (pair, weight) = match token.split_once(':') {
            Some((pair, w)) => {
                if !weighted {
                    return None;
                }
                (pair, finite(w)?)
            }
            None => (token, 1.0),
        };
        let (a, b) = pair.split_once(sep)?;
        if a.contains(['>', '-']) || b.contains(['>', '-']) {
            return None;
        }
        let u = g.node(a.trim())?;
        let v = g.node(b.trim())?;
        if u == v && !allow_self {
            return None;
        }
        g.edges.push((u, v, weight));
        if g.edges.len() > 8192 {
            return None;
        }
    }
    (!g.names.is_empty()).then_some(g)
}

/// Kosaraju SCCs. Returns (component id per node, components). Component ids
/// are assigned in reverse topological order of the condensation (sinks
/// first), which is the order the 2-SAT assignment rule below relies on.
fn scc(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut adj = vec![Vec::new(); n];
    let mut radj = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u].push(v);
        radj[v].push(u);
    }
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for start in 0..n {
        if visited[start] {
            continue;
        }
        // Iterative DFS recording finish order.
        let mut stack = vec![(start, 0usize)];
        visited[start] = true;
        while let Some(&(u, i)) = stack.last() {
            if i < adj[u].len() {
                let v = adj[u][i];
                stack.last_mut().unwrap().1 += 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                order.push(u);
                stack.pop();
            }
        }
    }
    let mut comp = vec![usize::MAX; n];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for &start in order.iter().rev() {
        if comp[start] != usize::MAX {
            continue;
        }
        let id = comps.len();
        let mut members = Vec::new();
        let mut stack = vec![start];
        comp[start] = id;
        while let Some(u) = stack.pop() {
            members.push(u);
            for &v in &radj[u] {
                if comp[v] == usize::MAX {
                    comp[v] = id;
                    stack.push(v);
                }
            }
        }
        members.sort_unstable();
        comps.push(members);
    }
    (comp, comps)
}

// ---------------------------------------------------------------------------
// Propositional formulas: atoms, ! ~ & | -> <-> parentheses, true/false.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Prop {
    Atom(String),
    Const(bool),
    Not(Box<Prop>),
    And(Box<Prop>, Box<Prop>),
    Or(Box<Prop>, Box<Prop>),
    Imp(Box<Prop>, Box<Prop>),
    Iff(Box<Prop>, Box<Prop>),
}

struct PropParser {
    chars: Vec<char>,
    pos: usize,
}

impl PropParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn skip_ws(&mut self) {
        while self.peek().map_or(false, char::is_whitespace) {
            self.pos += 1;
        }
    }
    fn eat(&mut self, s: &str) -> bool {
        self.skip_ws();
        let want: Vec<char> = s.chars().collect();
        if self.chars[self.pos..].starts_with(&want) {
            self.pos += want.len();
            true
        } else {
            false
        }
    }
    fn parse(&mut self) -> Option<Prop> {
        let p = self.iff()?;
        self.skip_ws();
        (self.pos == self.chars.len()).then_some(p)
    }
    fn iff(&mut self) -> Option<Prop> {
        let mut left = self.imp()?;
        while self.eat("<->") {
            left = Prop::Iff(Box::new(left), Box::new(self.imp()?));
        }
        Some(left)
    }
    fn imp(&mut self) -> Option<Prop> {
        let left = self.or()?;
        if self.eat("->") {
            Some(Prop::Imp(Box::new(left), Box::new(self.imp()?)))
        } else {
            Some(left)
        }
    }
    fn or(&mut self) -> Option<Prop> {
        let mut left = self.and()?;
        loop {
            if self.eat("||") || self.eat("|") {
                left = Prop::Or(Box::new(left), Box::new(self.and()?));
            } else {
                return Some(left);
            }
        }
    }
    fn and(&mut self) -> Option<Prop> {
        let mut left = self.unary()?;
        loop {
            if self.eat("&&") || self.eat("&") {
                left = Prop::And(Box::new(left), Box::new(self.unary()?));
            } else {
                return Some(left);
            }
        }
    }
    fn unary(&mut self) -> Option<Prop> {
        self.skip_ws();
        match self.peek()? {
            '!' | '~' => {
                self.pos += 1;
                Some(Prop::Not(Box::new(self.unary()?)))
            }
            '(' => {
                self.pos += 1;
                let p = self.iff()?;
                self.eat(")").then_some(p)
            }
            c if c.is_ascii_alphanumeric() || c == '_' => {
                let start = self.pos;
                while self
                    .peek()
                    .map_or(false, |c| c.is_ascii_alphanumeric() || c == '_')
                {
                    self.pos += 1;
                }
                let word: String = self.chars[start..self.pos].iter().collect();
                match word.as_str() {
                    "true" => Some(Prop::Const(true)),
                    "false" => Some(Prop::Const(false)),
                    _ if ident(&word) => Some(Prop::Atom(word)),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

fn parse_prop(s: &str) -> Option<Prop> {
    if s.len() > 1024 {
        return None;
    }
    PropParser {
        chars: s.chars().collect(),
        pos: 0,
    }
    .parse()
}

impl Prop {
    fn atoms(&self, out: &mut BTreeSet<String>) {
        match self {
            Prop::Atom(a) => {
                out.insert(a.clone());
            }
            Prop::Const(_) => {}
            Prop::Not(p) => p.atoms(out),
            Prop::And(a, b) | Prop::Or(a, b) | Prop::Imp(a, b) | Prop::Iff(a, b) => {
                a.atoms(out);
                b.atoms(out);
            }
        }
    }
    fn eval(&self, value: &dyn Fn(&str) -> bool) -> bool {
        match self {
            Prop::Atom(a) => value(a),
            Prop::Const(c) => *c,
            Prop::Not(p) => !p.eval(value),
            Prop::And(a, b) => a.eval(value) && b.eval(value),
            Prop::Or(a, b) => a.eval(value) || b.eval(value),
            Prop::Imp(a, b) => !a.eval(value) || b.eval(value),
            Prop::Iff(a, b) => a.eval(value) == b.eval(value),
        }
    }
}

// ---------------------------------------------------------------------------
// Dung argumentation: grounded extension via the characteristic function.
// ---------------------------------------------------------------------------

fn dung(payload: &str) -> Answer {
    let f = fields(payload)?;
    let args = name_list(get(&f, "args")?)?;
    if args.is_empty() || args.len() > 256 {
        return None;
    }
    let g = parse_graph(
        Some(&args.join(",")),
        get(&f, "attacks").unwrap_or("-"),
        true,
        false,
        true,
    )?;
    if g.names.len() != args.len() {
        return None; // attack mentions an undeclared argument
    }
    let n = args.len();
    let mut attackers = vec![Vec::new(); n];
    for &(u, v, _) in &g.edges {
        attackers[v].push(u);
    }
    // Least fixpoint of F(S) = {a : every attacker of a is attacked by S}.
    let mut accepted = vec![false; n];
    loop {
        let attacked_by_accepted: Vec<bool> = (0..n)
            .map(|a| attackers[a].iter().any(|&u| accepted[u]))
            .collect();
        let next: Vec<bool> = (0..n)
            .map(|a| attackers[a].iter().all(|&u| attacked_by_accepted[u]))
            .collect();
        if next == accepted {
            break;
        }
        accepted = next;
    }
    let rejected: Vec<bool> = (0..n)
        .map(|a| attackers[a].iter().any(|&u| accepted[u]))
        .collect();
    let pick = |mask: &[bool]| -> Vec<&str> {
        args.iter()
            .zip(mask)
            .filter(|(_, &m)| m)
            .map(|(a, _)| a.as_str())
            .collect()
    };
    let undecided: Vec<&str> = args
        .iter()
        .enumerate()
        .filter(|(i, _)| !accepted[*i] && !rejected[*i])
        .map(|(_, a)| a.as_str())
        .collect();
    ok(
        format!(
            "grounded extension: [{}]; rejected (attacked by the extension): [{}]; undecided: [{}]",
            pick(&accepted).join(", "),
            pick(&rejected).join(", "),
            undecided.join(", ")
        ),
        "dung-grounded-extension",
    )
}

// ---------------------------------------------------------------------------
// AGM-style belief revision: prioritized base revision. Keep the
// maximum-priority subset of the belief base consistent with the revising
// formula (Levi identity in spirit: contract by its negation, then expand),
// then add the revising formula. Branch and bound over subsets with
// truth-table bitmasks for consistency/entailment checks.
// ---------------------------------------------------------------------------

fn agm(payload: &str) -> Answer {
    let f = fields(payload)?;
    let mut beliefs: Vec<(String, Prop, i64)> = Vec::new();
    for part in get(&f, "beliefs")?.split(',') {
        let part = part.trim();
        let (formula, priority) = match part.rsplit_once('@') {
            Some((formula, p)) => (formula.trim(), p.trim().parse::<i64>().ok()?),
            None => (part, 1),
        };
        if priority <= 0 {
            return None;
        }
        beliefs.push((formula.to_string(), parse_prop(formula)?, priority));
    }
    if beliefs.is_empty() || beliefs.len() > 18 {
        return None;
    }
    let revise_src = get(&f, "revise")?.trim().to_string();
    let revise = parse_prop(&revise_src)?;
    let query = match get(&f, "query") {
        Some(q) => Some((q.trim().to_string(), parse_prop(q)?)),
        None => None,
    };
    let mut atom_set = BTreeSet::new();
    for (_, p, _) in &beliefs {
        p.atoms(&mut atom_set);
    }
    revise.atoms(&mut atom_set);
    if let Some((_, q)) = &query {
        q.atoms(&mut atom_set);
    }
    if atom_set.len() > 12 {
        return None;
    }
    let atoms: Vec<String> = atom_set.into_iter().collect();
    let rows = 1usize << atoms.len();
    let words = rows.div_ceil(64);
    let mask_of = |p: &Prop| -> Vec<u64> {
        let mut mask = vec![0u64; words];
        for row in 0..rows {
            let value = |a: &str| {
                atoms
                    .iter()
                    .position(|x| x == a)
                    .map_or(false, |i| row >> i & 1 == 1)
            };
            if p.eval(&value) {
                mask[row / 64] |= 1 << (row % 64);
            }
        }
        mask
    };
    let revise_mask = mask_of(&revise);
    if revise_mask.iter().all(|&w| w == 0) {
        return None; // revising by a contradiction declines
    }
    let belief_masks: Vec<Vec<u64>> = beliefs.iter().map(|(_, p, _)| mask_of(p)).collect();

    // Branch and bound: search beliefs in priority order, prune by the
    // remaining priority sum, keep the best (priority, count) subset whose
    // conjunction with the revising formula is satisfiable.
    let mut order: Vec<usize> = (0..beliefs.len()).collect();
    order.sort_by(|&a, &b| beliefs[b].2.cmp(&beliefs[a].2).then(a.cmp(&b)));
    let suffix: Vec<i64> = {
        let mut s = vec![0i64; order.len() + 1];
        for i in (0..order.len()).rev() {
            s[i] = s[i + 1] + beliefs[order[i]].2;
        }
        s
    };
    fn search(
        pos: usize,
        order: &[usize],
        suffix: &[i64],
        beliefs: &[(String, Prop, i64)],
        masks: &[Vec<u64>],
        current: &[u64],
        kept: &mut Vec<bool>,
        score: (i64, usize),
        best: &mut ((i64, usize), Vec<bool>),
    ) {
        if score.0 + suffix[pos] < best.0 .0 {
            return;
        }
        if pos == order.len() {
            if score > best.0 {
                *best = (score, kept.clone());
            }
            return;
        }
        let i = order[pos];
        // Branch 1: keep belief i if still consistent with the revision.
        let next: Vec<u64> = current.iter().zip(&masks[i]).map(|(a, b)| a & b).collect();
        if next.iter().any(|&w| w != 0) {
            kept[i] = true;
            search(
                pos + 1,
                order,
                suffix,
                beliefs,
                masks,
                &next,
                kept,
                (score.0 + beliefs[i].2, score.1 + 1),
                best,
            );
            kept[i] = false;
        }
        // Branch 2: drop it.
        search(
            pos + 1,
            order,
            suffix,
            beliefs,
            masks,
            current,
            kept,
            score,
            best,
        );
    }
    let mut best = ((i64::MIN, 0usize), vec![false; beliefs.len()]);
    search(
        0,
        &order,
        &suffix,
        &beliefs,
        &belief_masks,
        &revise_mask,
        &mut vec![false; beliefs.len()],
        (0, 0),
        &mut best,
    );
    let kept = best.1;
    let kept_src: Vec<&str> = beliefs
        .iter()
        .zip(&kept)
        .filter(|(_, &k)| k)
        .map(|(b, _)| b.0.as_str())
        .collect();
    let dropped_src: Vec<&str> = beliefs
        .iter()
        .zip(&kept)
        .filter(|(_, &k)| !k)
        .map(|(b, _)| b.0.as_str())
        .collect();
    let mut text = format!(
        "revised beliefs: [{}] plus revising formula {}; dropped for consistency: [{}] (kept priority {})",
        kept_src.join(", "),
        revise_src,
        dropped_src.join(", "),
        best.0 .0
    );
    if let Some((q_src, q)) = &query {
        let mut revised_mask = revise_mask.clone();
        for (i, &k) in kept.iter().enumerate() {
            if k {
                for (a, b) in revised_mask.iter_mut().zip(&belief_masks[i]) {
                    *a &= b;
                }
            }
        }
        let q_mask = mask_of(q);
        let entailed = revised_mask.iter().zip(&q_mask).all(|(r, q)| r & !q == 0);
        let contradicted = revised_mask.iter().zip(&q_mask).all(|(r, q)| r & q == 0);
        text += &format!(
            "; query {q_src}: {}",
            if entailed {
                "entailed"
            } else if contradicted {
                "contradicted"
            } else {
                "undecided"
            }
        );
    }
    ok(text, "agm-prioritized-base-revision")
}

// ---------------------------------------------------------------------------
// LTL over a finite trace. Operators: ! & | -> X (strong next) F G U R.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Ltl {
    Atom(String),
    Const(bool),
    Not(Box<Ltl>),
    And(Box<Ltl>, Box<Ltl>),
    Or(Box<Ltl>, Box<Ltl>),
    Imp(Box<Ltl>, Box<Ltl>),
    Next(Box<Ltl>),
    Finally(Box<Ltl>),
    Globally(Box<Ltl>),
    Until(Box<Ltl>, Box<Ltl>),
    Release(Box<Ltl>, Box<Ltl>),
}

struct LtlParser {
    tokens: Vec<String>,
    pos: usize,
}

fn ltl_tokens(s: &str) -> Option<Vec<String>> {
    let chars: Vec<char> = s.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_alphanumeric() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
        } else if c == '-' && chars.get(i + 1) == Some(&'>') {
            tokens.push("->".to_string());
            i += 2;
        } else if "!&|()".contains(c) {
            tokens.push(c.to_string());
            i += 1;
        } else {
            return None;
        }
    }
    Some(tokens)
}

impl LtlParser {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.pos).map(String::as_str)
    }
    fn eat(&mut self, t: &str) -> bool {
        if self.peek() == Some(t) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn parse(&mut self) -> Option<Ltl> {
        let e = self.expr()?;
        (self.pos == self.tokens.len()).then_some(e)
    }
    fn expr(&mut self) -> Option<Ltl> {
        let left = self.or()?;
        if self.eat("U") {
            Some(Ltl::Until(Box::new(left), Box::new(self.expr()?)))
        } else if self.eat("R") {
            Some(Ltl::Release(Box::new(left), Box::new(self.expr()?)))
        } else if self.eat("->") {
            Some(Ltl::Imp(Box::new(left), Box::new(self.expr()?)))
        } else {
            Some(left)
        }
    }
    fn or(&mut self) -> Option<Ltl> {
        let mut left = self.and()?;
        while self.eat("|") {
            left = Ltl::Or(Box::new(left), Box::new(self.and()?));
        }
        Some(left)
    }
    fn and(&mut self) -> Option<Ltl> {
        let mut left = self.unary()?;
        while self.eat("&") {
            left = Ltl::And(Box::new(left), Box::new(self.unary()?));
        }
        Some(left)
    }
    fn unary(&mut self) -> Option<Ltl> {
        match self.peek()? {
            "!" => {
                self.pos += 1;
                Some(Ltl::Not(Box::new(self.unary()?)))
            }
            "X" => {
                self.pos += 1;
                Some(Ltl::Next(Box::new(self.unary()?)))
            }
            "F" => {
                self.pos += 1;
                Some(Ltl::Finally(Box::new(self.unary()?)))
            }
            "G" => {
                self.pos += 1;
                Some(Ltl::Globally(Box::new(self.unary()?)))
            }
            "(" => {
                self.pos += 1;
                let e = self.expr()?;
                self.eat(")").then_some(e)
            }
            "true" => {
                self.pos += 1;
                Some(Ltl::Const(true))
            }
            "false" => {
                self.pos += 1;
                Some(Ltl::Const(false))
            }
            word if ident(word) => {
                let word = word.to_string();
                self.pos += 1;
                Some(Ltl::Atom(word))
            }
            _ => None,
        }
    }
}

fn ltl_eval(f: &Ltl, trace: &[HashSet<String>], pos: usize) -> bool {
    match f {
        Ltl::Atom(a) => trace[pos].contains(a),
        Ltl::Const(c) => *c,
        Ltl::Not(p) => !ltl_eval(p, trace, pos),
        Ltl::And(a, b) => ltl_eval(a, trace, pos) && ltl_eval(b, trace, pos),
        Ltl::Or(a, b) => ltl_eval(a, trace, pos) || ltl_eval(b, trace, pos),
        Ltl::Imp(a, b) => !ltl_eval(a, trace, pos) || ltl_eval(b, trace, pos),
        // Strong next: false at the last position.
        Ltl::Next(p) => pos + 1 < trace.len() && ltl_eval(p, trace, pos + 1),
        Ltl::Finally(p) => (pos..trace.len()).any(|i| ltl_eval(p, trace, i)),
        Ltl::Globally(p) => (pos..trace.len()).all(|i| ltl_eval(p, trace, i)),
        Ltl::Until(a, b) => (pos..trace.len())
            .any(|j| ltl_eval(b, trace, j) && (pos..j).all(|i| ltl_eval(a, trace, i))),
        // Release: b holds up to and including the first a, or forever
        // (to the end of the finite trace).
        Ltl::Release(a, b) => (pos..trace.len())
            .all(|j| ltl_eval(b, trace, j) || (pos..j).any(|i| ltl_eval(a, trace, i))),
    }
}

fn ltl(payload: &str) -> Answer {
    let f = fields(payload)?;
    let mut trace: Vec<HashSet<String>> = Vec::new();
    for state in get(&f, "trace")?.split('|') {
        let state = state.trim();
        if state == "-" || state.is_empty() {
            trace.push(HashSet::new());
        } else {
            let props = name_list(state)?;
            trace.push(props.into_iter().collect());
        }
    }
    if trace.is_empty() || trace.len() > 128 {
        return None;
    }
    let formula_src = get(&f, "formula")?.trim();
    if formula_src.len() > 1024 {
        return None;
    }
    let formula = LtlParser {
        tokens: ltl_tokens(formula_src)?,
        pos: 0,
    }
    .parse()?;
    let per_position: Vec<bool> = (0..trace.len())
        .map(|i| ltl_eval(&formula, &trace, i))
        .collect();
    ok(
        format!(
            "formula {} over {}-state trace: {} at position 0; truth per position: [{}]",
            formula_src,
            trace.len(),
            if per_position[0] { "holds" } else { "violated" },
            per_position
                .iter()
                .map(|&b| if b { "T" } else { "F" })
                .collect::<Vec<_>>()
                .join(", ")
        ),
        "ltl-finite-trace",
    )
}

// ---------------------------------------------------------------------------
// Description-logic subsumption for the EL fragment (conjunction,
// existential restriction, top, bottom) by the standard completion
// algorithm over normalized axioms.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Concept {
    Name(String),
    Top,
    Bottom,
    And(Vec<Concept>),
    Exists(String, Box<Concept>),
}

struct ConceptParser {
    tokens: Vec<String>,
    pos: usize,
}

fn concept_tokens(s: &str) -> Option<Vec<String>> {
    let chars: Vec<char> = s.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_alphanumeric() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
        } else if "&().".contains(c) {
            tokens.push(c.to_string());
            i += 1;
        } else {
            return None;
        }
    }
    Some(tokens)
}

impl ConceptParser {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.pos).map(String::as_str)
    }
    fn eat(&mut self, t: &str) -> bool {
        if self.peek() == Some(t) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn parse(&mut self) -> Option<Concept> {
        let c = self.conj()?;
        (self.pos == self.tokens.len()).then_some(c)
    }
    fn conj(&mut self) -> Option<Concept> {
        let mut parts = vec![self.atom()?];
        while self.eat("&") {
            parts.push(self.atom()?);
        }
        if parts.len() == 1 {
            Some(parts.pop().unwrap())
        } else {
            Some(Concept::And(parts))
        }
    }
    fn atom(&mut self) -> Option<Concept> {
        match self.peek()? {
            "(" => {
                self.pos += 1;
                let c = self.conj()?;
                self.eat(")").then_some(c)
            }
            "exists" | "some" => {
                self.pos += 1;
                let role = self.peek()?.to_string();
                if !ident(&role) {
                    return None;
                }
                self.pos += 1;
                if !self.eat(".") {
                    return None;
                }
                Some(Concept::Exists(role, Box::new(self.atom()?)))
            }
            "top" => {
                self.pos += 1;
                Some(Concept::Top)
            }
            "bottom" => {
                self.pos += 1;
                Some(Concept::Bottom)
            }
            word if ident(word) => {
                let word = word.to_string();
                self.pos += 1;
                Some(Concept::Name(word))
            }
            _ => None,
        }
    }
}

fn parse_concept(s: &str) -> Option<Concept> {
    ConceptParser {
        tokens: concept_tokens(s.trim())?,
        pos: 0,
    }
    .parse()
}

#[derive(Clone, Debug)]
enum NormAxiom {
    Sub(usize, usize),
    ExistsRhs(usize, String, usize),
    ExistsLhs(String, usize, usize),
    Conj(Vec<usize>, usize),
}

struct DlNormalizer {
    names: Vec<String>,
    index: HashMap<String, usize>,
    axioms: Vec<NormAxiom>,
    fresh: usize,
}

impl DlNormalizer {
    fn concept_id(&mut self, name: &str) -> Option<usize> {
        if let Some(&i) = self.index.get(name) {
            return Some(i);
        }
        if self.names.len() >= 256 {
            return None;
        }
        let i = self.names.len();
        self.names.push(name.to_string());
        self.index.insert(name.to_string(), i);
        Some(i)
    }
    /// Representative named concept for an arbitrary EL concept, adding
    /// equivalence axioms for complex subconcepts.
    fn rep(&mut self, concept: &Concept) -> Option<usize> {
        match concept {
            Concept::Name(name) => self.concept_id(name),
            Concept::Top => self.concept_id("top"),
            Concept::Bottom => self.concept_id("bottom"),
            Concept::And(parts) => {
                let part_ids: Vec<usize> =
                    parts.iter().map(|p| self.rep(p)).collect::<Option<_>>()?;
                self.fresh += 1;
                let id = self.concept_id(&format!("\u{1}and{}", self.fresh))?;
                for &p in &part_ids {
                    self.axioms.push(NormAxiom::Sub(id, p));
                }
                self.axioms.push(NormAxiom::Conj(part_ids, id));
                Some(id)
            }
            Concept::Exists(role, filler) => {
                let filler_id = self.rep(filler)?;
                self.fresh += 1;
                let id = self.concept_id(&format!("\u{1}ex{}", self.fresh))?;
                self.axioms
                    .push(NormAxiom::ExistsRhs(id, role.clone(), filler_id));
                self.axioms
                    .push(NormAxiom::ExistsLhs(role.clone(), filler_id, id));
                Some(id)
            }
        }
    }
}

fn dl(payload: &str) -> Answer {
    let f = fields(payload)?;
    let mut norm = DlNormalizer {
        names: Vec::new(),
        index: HashMap::new(),
        axioms: Vec::new(),
        fresh: 0,
    };
    let top = norm.concept_id("top")?;
    let bottom = norm.concept_id("bottom")?;
    let axioms_src = get(&f, "axioms").unwrap_or("-");
    if axioms_src.trim() != "-" && !axioms_src.trim().is_empty() {
        for axiom in axioms_src.split(',') {
            let (lhs, rhs) = axiom.split_once("<=")?;
            let l = norm.rep(&parse_concept(lhs)?)?;
            let r = norm.rep(&parse_concept(rhs)?)?;
            norm.axioms.push(NormAxiom::Sub(l, r));
        }
    }
    let query_src = get(&f, "query")?.trim();
    let (lhs, rhs) = query_src.split_once("<=")?;
    let lhs_id = norm.rep(&parse_concept(lhs)?)?;
    let rhs_id = norm.rep(&parse_concept(rhs)?)?;

    // EL completion: S(x) = named concepts x is known to be subsumed by;
    // edges x -role-> y between canonical concept nodes.
    let n = norm.names.len();
    let mut s: Vec<HashSet<usize>> = (0..n)
        .map(|i| {
            let mut set = HashSet::from([i, top]);
            if i == bottom {
                set.insert(bottom);
            }
            set
        })
        .collect();
    let mut edges: Vec<HashSet<(String, usize)>> = vec![HashSet::new(); n];
    loop {
        let mut changed = false;
        for axiom in &norm.axioms {
            match axiom {
                NormAxiom::Sub(a, b) => {
                    for x in 0..n {
                        if s[x].contains(a) && s[x].insert(*b) {
                            changed = true;
                        }
                    }
                }
                NormAxiom::Conj(parts, b) => {
                    for x in 0..n {
                        if parts.iter().all(|p| s[x].contains(p)) && s[x].insert(*b) {
                            changed = true;
                        }
                    }
                }
                NormAxiom::ExistsRhs(a, role, b) => {
                    for x in 0..n {
                        if s[x].contains(a) && edges[x].insert((role.clone(), *b)) {
                            changed = true;
                        }
                    }
                }
                NormAxiom::ExistsLhs(role, a, b) => {
                    for x in 0..n {
                        let fires = edges[x].iter().any(|(r, y)| r == role && s[*y].contains(a));
                        if fires && s[x].insert(*b) {
                            changed = true;
                        }
                    }
                }
            }
        }
        // Unsatisfiability propagates: through subsumption and through
        // existential successors.
        for x in 0..n {
            if s[x].contains(&bottom) {
                continue;
            }
            let via_sub = s[x].iter().any(|&c| c != x && s[c].contains(&bottom));
            let via_edge = edges[x].iter().any(|(_, y)| s[*y].contains(&bottom));
            if via_sub || via_edge {
                s[x].insert(bottom);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let unsatisfiable = s[lhs_id].contains(&bottom);
    let subsumed = unsatisfiable || rhs_id == top || s[lhs_id].contains(&rhs_id);
    let mut supers: Vec<&str> = s[lhs_id]
        .iter()
        .map(|&i| norm.names[i].as_str())
        .filter(|name| !name.starts_with('\u{1}') && *name != "top" && *name != "bottom")
        .collect();
    supers.sort_unstable();
    ok(
        format!(
            "subsumption {}: {}{}; derived named superconcepts of the left side: [{}] (EL completion)",
            query_src,
            if subsumed { "holds" } else { "does not hold" },
            if unsatisfiable {
                " (left side is unsatisfiable)"
            } else {
                ""
            },
            supers.join(", ")
        ),
        "dl-el-subsumption",
    )
}

// ---------------------------------------------------------------------------
// Horn clauses: forward chaining to the least model.
// ---------------------------------------------------------------------------

fn horn(payload: &str) -> Answer {
    let f = fields(payload)?;
    // (head, body); head None = denial clause `:-body`.
    let mut rules: Vec<(Option<String>, Vec<String>)> = Vec::new();
    let mut atoms = BTreeSet::new();
    for clause in get(&f, "clauses")?.split('|') {
        let clause = clause.trim();
        let (head, body) = match clause.split_once(":-") {
            Some((h, b)) => {
                let h = h.trim();
                let head = if h.is_empty() {
                    None
                } else if ident(h) {
                    Some(h.to_string())
                } else {
                    return None;
                };
                let body = if b.trim().is_empty() {
                    Vec::new()
                } else {
                    name_list(b)?
                };
                (head, body)
            }
            None => {
                if !ident(clause) {
                    return None;
                }
                (Some(clause.to_string()), Vec::new())
            }
        };
        if let Some(h) = &head {
            atoms.insert(h.clone());
        }
        for b in &body {
            atoms.insert(b.clone());
        }
        rules.push((head, body));
    }
    if rules.is_empty() || rules.len() > 512 || atoms.len() > 256 {
        return None;
    }
    let query = get(&f, "query").map(str::trim);
    if let Some(q) = query {
        if !ident(q) {
            return None;
        }
    }
    let mut model: HashSet<String> = HashSet::new();
    loop {
        let mut changed = false;
        for (head, body) in &rules {
            if let Some(h) = head {
                if body.iter().all(|b| model.contains(b)) && model.insert(h.clone()) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let inconsistent = rules
        .iter()
        .any(|(head, body)| head.is_none() && body.iter().all(|b| model.contains(b)));
    let mut model_sorted: Vec<&str> = model.iter().map(String::as_str).collect();
    model_sorted.sort_unstable();
    let mut text = format!(
        "least model: [{}]; clause set is {}",
        model_sorted.join(", "),
        if inconsistent {
            "inconsistent (a denial clause body is derived)"
        } else {
            "consistent"
        }
    );
    if let Some(q) = query {
        text += &format!(
            "; query {q}: {}",
            if model.contains(q) {
                "derived (true in every model)"
            } else {
                "not derived (false in the least model)"
            }
        );
    }
    ok(text, "horn-forward-chaining")
}

// ---------------------------------------------------------------------------
// 2-SAT via implication-graph SCCs. Literal encoding: variable i positive
// literal node 2i, negated literal node 2i+1.
// ---------------------------------------------------------------------------

fn parse_literal(s: &str) -> Option<(String, bool)> {
    let s = s.trim();
    let (name, positive) = if let Some(rest) = s.strip_prefix('!').or_else(|| s.strip_prefix('~')) {
        (rest.trim(), false)
    } else {
        (s, true)
    };
    ident(name).then(|| (name.to_string(), positive))
}

fn twosat(payload: &str) -> Answer {
    let f = fields(payload)?;
    let mut vars: Vec<String> = Vec::new();
    let mut var_index: HashMap<String, usize> = HashMap::new();
    let mut clauses: Vec<[(usize, bool); 2]> = Vec::new();
    for clause in get(&f, "clauses")?.split(',') {
        let lits: Vec<&str> = clause.split('|').collect();
        if lits.len() > 2 {
            return None;
        }
        let mut parsed = Vec::new();
        for lit in &lits {
            let (name, positive) = parse_literal(lit)?;
            let idx = *var_index.entry(name.clone()).or_insert_with(|| {
                vars.push(name);
                vars.len() - 1
            });
            parsed.push((idx, positive));
        }
        if parsed.len() == 1 {
            parsed.push(parsed[0]);
        }
        clauses.push([parsed[0], parsed[1]]);
    }
    if clauses.is_empty() || vars.len() > 256 {
        return None;
    }
    let node = |(var, positive): (usize, bool)| 2 * var + usize::from(!positive);
    let neg = |n: usize| n ^ 1;
    let mut edges = Vec::new();
    for [a, b] in &clauses {
        edges.push((neg(node(*a)), node(*b)));
        edges.push((neg(node(*b)), node(*a)));
    }
    let (comp, _) = scc(2 * vars.len(), &edges);
    for (i, name) in vars.iter().enumerate() {
        if comp[2 * i] == comp[2 * i + 1] {
            return ok(
                format!("unsatisfiable: {name} and !{name} lie in the same SCC of the implication graph"),
                "two-sat-implication-scc",
            );
        }
    }
    // Kosaraju ids run sink-first (reverse topological), so a variable is
    // true iff its positive literal's component comes later than its
    // negation's.
    let assignment: Vec<String> = vars
        .iter()
        .enumerate()
        .map(|(i, name)| format!("{name}={}", comp[2 * i] > comp[2 * i + 1]))
        .collect();
    ok(
        format!("satisfiable: {}", assignment.join(", ")),
        "two-sat-implication-scc",
    )
}

// ---------------------------------------------------------------------------
// MaxSAT by seeded WalkSAT/GSAT local search with restarts. Reports the
// best assignment found; only claims optimality when every clause is
// satisfied (which is trivially optimal).
// ---------------------------------------------------------------------------

fn maxsat(payload: &str) -> Answer {
    let f = fields(payload)?;
    let mut vars: Vec<String> = Vec::new();
    let mut var_index: HashMap<String, usize> = HashMap::new();
    let mut clauses: Vec<(f64, Vec<(usize, bool)>)> = Vec::new();
    for clause in get(&f, "clauses")?.split(',') {
        let clause = clause.trim();
        let (weight, lits) = match clause.split_once(':') {
            Some((w, lits)) => (finite(w)?, lits),
            None => (1.0, clause),
        };
        if weight <= 0.0 {
            return None;
        }
        let mut parsed = Vec::new();
        for lit in lits.split('|') {
            let (name, positive) = parse_literal(lit)?;
            let idx = *var_index.entry(name.clone()).or_insert_with(|| {
                vars.push(name);
                vars.len() - 1
            });
            parsed.push((idx, positive));
        }
        if parsed.is_empty() {
            return None;
        }
        clauses.push((weight, parsed));
    }
    if clauses.is_empty() || clauses.len() > 512 || vars.len() > 64 {
        return None;
    }
    let total: f64 = clauses.iter().map(|c| c.0).sum();
    let satisfied_weight = |assign: &[bool]| -> f64 {
        clauses
            .iter()
            .filter(|(_, lits)| lits.iter().any(|&(v, pos)| assign[v] == pos))
            .map(|c| c.0)
            .sum()
    };
    let mut rng = Rng::new(0x5EED_1234_ABCD_0001 ^ clauses.len() as u64);
    let flip_budget = (20_000_000usize / clauses.len().max(1)).min(200_000);
    let mut best: Vec<bool> = vec![false; vars.len()];
    let mut best_weight = satisfied_weight(&best);
    let mut flips_used = 0usize;
    'restarts: while flips_used < flip_budget && best_weight < total - EPS {
        let mut assign: Vec<bool> = (0..vars.len()).map(|_| rng.chance(0.5)).collect();
        for _ in 0..2000 {
            if flips_used >= flip_budget {
                break 'restarts;
            }
            let unsat: Vec<usize> = clauses
                .iter()
                .enumerate()
                .filter(|(_, (_, lits))| !lits.iter().any(|&(v, pos)| assign[v] == pos))
                .map(|(i, _)| i)
                .collect();
            let weight = total - unsat.iter().map(|&i| clauses[i].0).sum::<f64>();
            if weight > best_weight {
                best_weight = weight;
                best = assign.clone();
                if best_weight >= total - EPS {
                    break 'restarts;
                }
            }
            if unsat.is_empty() {
                break;
            }
            let clause = &clauses[unsat[rng.below(unsat.len())]].1;
            let flip_var = if rng.chance(0.4) {
                clause[rng.below(clause.len())].0
            } else {
                // GSAT step within the chosen clause: best weighted gain.
                let mut choice = clause[0].0;
                let mut choice_weight = f64::MIN;
                let mut seen = HashSet::new();
                for &(v, _) in clause {
                    if !seen.insert(v) {
                        continue;
                    }
                    assign[v] = !assign[v];
                    let w = satisfied_weight(&assign);
                    assign[v] = !assign[v];
                    if w > choice_weight {
                        choice_weight = w;
                        choice = v;
                    }
                }
                choice
            };
            assign[flip_var] = !assign[flip_var];
            flips_used += 1;
        }
    }
    let unsat_idx: Vec<String> = clauses
        .iter()
        .enumerate()
        .filter(|(_, (_, lits))| !lits.iter().any(|&(v, pos)| best[v] == pos))
        .map(|(i, _)| (i + 1).to_string())
        .collect();
    let assignment: Vec<String> = vars
        .iter()
        .zip(&best)
        .map(|(name, &v)| format!("{name}={v}"))
        .collect();
    let all_sat = unsat_idx.is_empty();
    okc(
        format!(
            "{}: satisfied weight {} of {}; assignment {}; unsatisfied clauses: [{}] (seeded local search, {} flips)",
            if all_sat {
                "all clauses satisfied (optimal)"
            } else {
                "best assignment found (not proven optimal)"
            },
            fmt(best_weight),
            fmt(total),
            assignment.join(", "),
            unsat_idx.join(", "),
            flips_used
        ),
        if all_sat { 0.99 } else { 0.75 },
        "maxsat-local-search",
    )
}

// ---------------------------------------------------------------------------
// Small integer linear programming by branch and bound. Integer
// coefficients, bounded integer variables, optimistic objective bound and
// partial-constraint range pruning.
// ---------------------------------------------------------------------------

/// Parse a linear expression over known variables into (coeffs, constant).
/// Terms: `[+-] (coeff*var | var*coeff | var | coeff)`.
fn parse_linear(
    expr: &str,
    var_index: &HashMap<String, usize>,
    nvars: usize,
) -> Option<(Vec<i64>, i64)> {
    let expr = expr.replace(' ', "");
    if expr.is_empty() {
        return None;
    }
    // Split into signed terms.
    let mut terms: Vec<String> = Vec::new();
    let mut current = String::new();
    for (i, c) in expr.char_indices() {
        if (c == '+' || c == '-') && i > 0 {
            terms.push(std::mem::take(&mut current));
        }
        current.push(c);
    }
    terms.push(current);
    let mut coeffs = vec![0i64; nvars];
    let mut constant = 0i64;
    for term in terms {
        let (sign, body) = if let Some(rest) = term.strip_prefix('-') {
            (-1i64, rest)
        } else if let Some(rest) = term.strip_prefix('+') {
            (1i64, rest)
        } else {
            (1i64, term.as_str())
        };
        if body.is_empty() {
            return None;
        }
        if let Ok(value) = body.parse::<i64>() {
            constant += sign * value;
        } else if let Some((a, b)) = body.split_once('*') {
            let (coeff, var) = if let Ok(c) = a.parse::<i64>() {
                (c, b)
            } else if let Ok(c) = b.parse::<i64>() {
                (c, a)
            } else {
                return None;
            };
            coeffs[*var_index.get(var)?] += sign * coeff;
        } else if let Some(&idx) = var_index.get(body) {
            coeffs[idx] += sign;
        } else {
            return None;
        }
    }
    Some((coeffs, constant))
}

#[derive(Clone, Copy, PartialEq)]
enum Cmp {
    Le,
    Ge,
    Eq,
    Lt,
    Gt,
}

impl Cmp {
    fn holds(&self, lhs: i64, rhs: i64) -> bool {
        match self {
            Cmp::Le => lhs <= rhs,
            Cmp::Ge => lhs >= rhs,
            Cmp::Eq => lhs == rhs,
            Cmp::Lt => lhs < rhs,
            Cmp::Gt => lhs > rhs,
        }
    }
    /// Could some value in [lo, hi] satisfy `value cmp rhs`?
    fn possible(&self, lo: i64, hi: i64, rhs: i64) -> bool {
        match self {
            Cmp::Le => lo <= rhs,
            Cmp::Ge => hi >= rhs,
            Cmp::Eq => lo <= rhs && rhs <= hi,
            Cmp::Lt => lo < rhs,
            Cmp::Gt => hi > rhs,
        }
    }
}

fn ilp(payload: &str) -> Answer {
    let f = fields(payload)?;
    let mut vars: Vec<String> = Vec::new();
    let mut bounds: Vec<(i64, i64)> = Vec::new();
    let mut var_index: HashMap<String, usize> = HashMap::new();
    for part in get(&f, "vars")?.split(',') {
        let (name, range) = part.trim().split_once('=')?;
        let name = name.trim().to_string();
        let (lo, hi) = range.trim().split_once("..")?;
        let lo: i64 = lo.trim().parse().ok()?;
        let hi: i64 = hi.trim().parse().ok()?;
        if !ident(&name) || lo > hi || hi - lo > 10_000 || var_index.contains_key(&name) {
            return None;
        }
        var_index.insert(name.clone(), vars.len());
        vars.push(name);
        bounds.push((lo, hi));
    }
    if vars.is_empty() || vars.len() > 12 {
        return None;
    }
    let objective_src = get(&f, "objective")?.trim();
    let (maximize, objective_expr) = if let Some(rest) = objective_src
        .strip_prefix("max")
        .map(str::trim_start)
        .filter(|r| !r.is_empty())
    {
        (true, rest)
    } else if let Some(rest) = objective_src
        .strip_prefix("min")
        .map(str::trim_start)
        .filter(|r| !r.is_empty())
    {
        (false, rest)
    } else {
        return None;
    };
    let (mut obj_coeffs, obj_const) = parse_linear(objective_expr, &var_index, vars.len())?;
    let sign = if maximize { 1 } else { -1 };
    for c in &mut obj_coeffs {
        *c *= sign;
    }
    let obj_const = obj_const * sign;

    let mut constraints: Vec<(Vec<i64>, Cmp, i64)> = Vec::new();
    if let Some(src) = get(&f, "constraints") {
        if src.trim() != "-" && !src.trim().is_empty() {
            for part in src.split(',') {
                let part = part.trim();
                let (lhs, cmp, rhs) = if let Some((l, r)) = part.split_once("<=") {
                    (l, Cmp::Le, r)
                } else if let Some((l, r)) = part.split_once(">=") {
                    (l, Cmp::Ge, r)
                } else if part.contains("!=") {
                    return None; // disequality is not a linear constraint here
                } else if let Some((l, r)) = part.split_once('=') {
                    (l, Cmp::Eq, r)
                } else if let Some((l, r)) = part.split_once('<') {
                    (l, Cmp::Lt, r)
                } else if let Some((l, r)) = part.split_once('>') {
                    (l, Cmp::Gt, r)
                } else {
                    return None;
                };
                let (coeffs, constant) = parse_linear(lhs, &var_index, vars.len())?;
                let rhs: i64 = rhs.trim().parse().ok()?;
                constraints.push((coeffs, cmp, rhs - constant));
            }
        }
    }
    if constraints.len() > 64 {
        return None;
    }

    // Optimistic remaining objective contribution per position.
    let n = vars.len();
    let mut suffix_bound = vec![0i64; n + 1];
    for i in (0..n).rev() {
        let c = obj_coeffs[i];
        let best = if c >= 0 {
            c * bounds[i].1
        } else {
            c * bounds[i].0
        };
        suffix_bound[i] = suffix_bound[i + 1] + best;
    }

    struct Search<'a> {
        bounds: &'a [(i64, i64)],
        obj_coeffs: &'a [i64],
        obj_const: i64,
        constraints: &'a [(Vec<i64>, Cmp, i64)],
        suffix_bound: &'a [i64],
        nodes: usize,
        best: Option<(i64, Vec<i64>)>,
        over_budget: bool,
    }
    impl Search<'_> {
        fn run(&mut self, pos: usize, assign: &mut Vec<i64>, obj_so_far: i64) {
            if self.over_budget {
                return;
            }
            self.nodes += 1;
            if self.nodes > 2_000_000 {
                self.over_budget = true;
                return;
            }
            if let Some((best_obj, _)) = &self.best {
                if obj_so_far + self.suffix_bound[pos] <= *best_obj {
                    return;
                }
            }
            // Partial-constraint feasibility by range.
            for (coeffs, cmp, rhs) in self.constraints {
                let (mut lo, mut hi) = (0i64, 0i64);
                for i in 0..coeffs.len() {
                    let c = coeffs[i];
                    if i < pos {
                        lo += c * assign[i];
                        hi += c * assign[i];
                    } else if c >= 0 {
                        lo += c * self.bounds[i].0;
                        hi += c * self.bounds[i].1;
                    } else {
                        lo += c * self.bounds[i].1;
                        hi += c * self.bounds[i].0;
                    }
                }
                if !cmp.possible(lo, hi, *rhs) {
                    return;
                }
            }
            if pos == self.bounds.len() {
                let feasible = self.constraints.iter().all(|(coeffs, cmp, rhs)| {
                    let lhs: i64 = coeffs.iter().zip(assign.iter()).map(|(c, x)| c * x).sum();
                    cmp.holds(lhs, *rhs)
                });
                if feasible {
                    let total = obj_so_far + self.obj_const;
                    if self.best.as_ref().map_or(true, |(b, _)| total > *b) {
                        self.best = Some((total, assign.clone()));
                    }
                }
                return;
            }
            let (lo, hi) = self.bounds[pos];
            // Try the objectively better end of the domain first.
            let values: Vec<i64> = if self.obj_coeffs[pos] >= 0 {
                (lo..=hi).rev().collect()
            } else {
                (lo..=hi).collect()
            };
            for value in values {
                assign[pos] = value;
                self.run(pos + 1, assign, obj_so_far + self.obj_coeffs[pos] * value);
                if self.over_budget {
                    return;
                }
            }
        }
    }
    let mut search = Search {
        bounds: &bounds,
        obj_coeffs: &obj_coeffs,
        obj_const,
        constraints: &constraints,
        suffix_bound: &suffix_bound,
        nodes: 0,
        best: None,
        over_budget: false,
    };
    search.run(0, &mut vec![0; n], 0);
    if search.over_budget {
        return None;
    }
    match search.best {
        None => ok(
            "infeasible: no integer assignment within the bounds satisfies every constraint"
                .to_string(),
            "ilp-branch-and-bound",
        ),
        Some((signed_obj, assign)) => {
            let assignment: Vec<String> = vars
                .iter()
                .zip(&assign)
                .map(|(name, v)| format!("{name}={v}"))
                .collect();
            ok(
                format!(
                    "optimal objective {} ({}); assignment {}; branch-and-bound nodes explored: {}",
                    signed_obj * sign,
                    if maximize { "maximized" } else { "minimized" },
                    assignment.join(", "),
                    search.nodes
                ),
                "ilp-branch-and-bound",
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Causal DAG d-separation via the ancestral moral graph criterion.
// ---------------------------------------------------------------------------

fn dsep(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "dag")?, true, false, false)?;
    let n = g.names.len();
    if n > 256 {
        return None;
    }
    // Must be acyclic.
    let (_, comps) = scc(
        n,
        &g.edges.iter().map(|&(u, v, _)| (u, v)).collect::<Vec<_>>(),
    );
    if comps.iter().any(|c| c.len() > 1) {
        return None;
    }
    let lookup = |name: &str| g.index.get(name.trim()).copied();
    let xs = name_list(get(&f, "x")?)?;
    let ys = name_list(get(&f, "y")?)?;
    let zs = name_list(get(&f, "given").unwrap_or("-"))?;
    if xs.is_empty() || ys.is_empty() {
        return None;
    }
    let x_ids: Vec<usize> = xs.iter().map(|x| lookup(x)).collect::<Option<_>>()?;
    let y_ids: Vec<usize> = ys.iter().map(|y| lookup(y)).collect::<Option<_>>()?;
    let z_ids: HashSet<usize> = zs
        .iter()
        .map(|z| lookup(z))
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .collect();
    if x_ids.iter().any(|x| y_ids.contains(x) || z_ids.contains(x))
        || y_ids.iter().any(|y| z_ids.contains(y))
    {
        return None;
    }
    let mut parents = vec![Vec::new(); n];
    for &(u, v, _) in &g.edges {
        parents[v].push(u);
    }
    // Ancestors of X union Y union Z (inclusive).
    let mut ancestral = vec![false; n];
    let mut stack: Vec<usize> = x_ids
        .iter()
        .chain(&y_ids)
        .chain(z_ids.iter())
        .copied()
        .collect();
    while let Some(u) = stack.pop() {
        if !ancestral[u] {
            ancestral[u] = true;
            stack.extend(parents[u].iter().copied());
        }
    }
    // Moralize the ancestral subgraph: undirected edges plus married parents.
    let mut adj = vec![Vec::new(); n];
    let link = |adj: &mut Vec<Vec<usize>>, u: usize, v: usize| {
        if u != v && ancestral[u] && ancestral[v] {
            adj[u].push(v);
            adj[v].push(u);
        }
    };
    for &(u, v, _) in &g.edges {
        link(&mut adj, u, v);
    }
    for v in 0..n {
        if ancestral[v] {
            for i in 0..parents[v].len() {
                for j in i + 1..parents[v].len() {
                    link(&mut adj, parents[v][i], parents[v][j]);
                }
            }
        }
    }
    // BFS from X avoiding Z.
    let mut prev = vec![usize::MAX; n];
    let mut queue = VecDeque::new();
    for &x in &x_ids {
        prev[x] = x;
        queue.push_back(x);
    }
    let mut reached: Option<usize> = None;
    while let Some(u) = queue.pop_front() {
        if y_ids.contains(&u) {
            reached = Some(u);
            break;
        }
        for &v in &adj[u] {
            if prev[v] == usize::MAX && !z_ids.contains(&v) {
                prev[v] = u;
                queue.push_back(v);
            }
        }
    }
    let given_src = if zs.is_empty() {
        "nothing".to_string()
    } else {
        zs.join(", ")
    };
    match reached {
        None => ok(
            format!(
                "{} is d-separated from {} given {} (ancestral moral graph criterion)",
                xs.join(", "),
                ys.join(", "),
                given_src
            ),
            "causal-d-separation",
        ),
        Some(end) => {
            let mut path = vec![end];
            let mut cur = end;
            while prev[cur] != cur {
                cur = prev[cur];
                path.push(cur);
            }
            path.reverse();
            ok(
                format!(
                    "{} is d-connected to {} given {}; open path in the ancestral moral graph: {}",
                    xs.join(", "),
                    ys.join(", "),
                    given_src,
                    path.iter()
                        .map(|&i| g.names[i].as_str())
                        .collect::<Vec<_>>()
                        .join(" - ")
                ),
                "causal-d-separation",
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Linear structural causal model: intervention and counterfactuals.
// Each equation is var = linear(parents) + noise. With an observation for
// every variable, noise is abduced from the factual world, the intervention
// replaces its equation, and the counterfactual is predicted with the same
// noise. Without an observation, noise is taken as 0 (plain intervention).
// ---------------------------------------------------------------------------

fn parse_linear_f64(
    expr: &str,
    var_index: &HashMap<String, usize>,
    nvars: usize,
) -> Option<(Vec<f64>, f64)> {
    let expr = expr.replace(' ', "");
    if expr.is_empty() {
        return None;
    }
    let mut terms: Vec<String> = Vec::new();
    let mut current = String::new();
    for (i, c) in expr.char_indices() {
        if (c == '+' || c == '-') && i > 0 {
            terms.push(std::mem::take(&mut current));
        }
        current.push(c);
    }
    terms.push(current);
    let mut coeffs = vec![0.0f64; nvars];
    let mut constant = 0.0;
    for term in terms {
        let (sign, body) = if let Some(rest) = term.strip_prefix('-') {
            (-1.0, rest)
        } else if let Some(rest) = term.strip_prefix('+') {
            (1.0, rest)
        } else {
            (1.0, term.as_str())
        };
        if body.is_empty() {
            return None;
        }
        if let Ok(value) = body.parse::<f64>() {
            if !value.is_finite() {
                return None;
            }
            constant += sign * value;
        } else if let Some((a, b)) = body.split_once('*') {
            let (coeff, var) = if let Ok(c) = a.parse::<f64>() {
                (c, b)
            } else if let Ok(c) = b.parse::<f64>() {
                (c, a)
            } else {
                return None;
            };
            if !coeff.is_finite() {
                return None;
            }
            coeffs[*var_index.get(var)?] += sign * coeff;
        } else if let Some(&idx) = var_index.get(body) {
            coeffs[idx] += sign;
        } else {
            return None;
        }
    }
    Some((coeffs, constant))
}

fn scm(payload: &str) -> Answer {
    let f = fields(payload)?;
    // First pass: variable names in declaration order.
    let mut vars: Vec<String> = Vec::new();
    let mut var_index: HashMap<String, usize> = HashMap::new();
    let mut raw_eqs: Vec<String> = Vec::new();
    for part in get(&f, "eq")?.split(',') {
        let (name, _) = part.trim().split_once('=')?;
        let name = name.trim().to_string();
        if !ident(&name) || var_index.contains_key(&name) {
            return None;
        }
        var_index.insert(name.clone(), vars.len());
        vars.push(name);
        raw_eqs.push(part.trim().to_string());
    }
    if vars.is_empty() || vars.len() > 64 {
        return None;
    }
    let n = vars.len();
    let mut coeffs: Vec<Vec<f64>> = Vec::new();
    let mut constants: Vec<f64> = Vec::new();
    for raw in &raw_eqs {
        let (_, expr) = raw.split_once('=')?;
        let (c, k) = parse_linear_f64(expr, &var_index, n)?;
        coeffs.push(c);
        constants.push(k);
    }
    // Topological order; a variable may not depend on itself or cycle.
    let mut order: Vec<usize> = Vec::new();
    let mut state = vec![0u8; n]; // 0 unvisited, 1 in stack, 2 done
    fn visit(u: usize, coeffs: &[Vec<f64>], state: &mut [u8], order: &mut Vec<usize>) -> bool {
        state[u] = 1;
        for (v, &c) in coeffs[u].iter().enumerate() {
            if c != 0.0 {
                if state[v] == 1 {
                    return false;
                }
                if state[v] == 0 && !visit(v, coeffs, state, order) {
                    return false;
                }
            }
        }
        state[u] = 2;
        order.push(u);
        true
    }
    for u in 0..n {
        if state[u] == 0 && !visit(u, &coeffs, &mut state, &mut order) {
            return None;
        }
    }
    let intervention: HashMap<usize, f64> = match get(&f, "do") {
        Some(src) => assignments(src)?
            .into_iter()
            .map(|(name, v)| var_index.get(&name).map(|&i| (i, v)))
            .collect::<Option<_>>()?,
        None => HashMap::new(),
    };
    let observed: Option<Vec<f64>> = match get(&f, "observed") {
        Some(src) => {
            let parsed = assignments(src)?;
            if parsed.len() != n {
                return None;
            }
            let mut values = vec![f64::NAN; n];
            for (name, v) in parsed {
                values[*var_index.get(&name)?] = v;
            }
            if values.iter().any(|v| v.is_nan()) {
                return None;
            }
            Some(values)
        }
        None => None,
    };
    // Abduction: noise = observed - (linear(parents observed) + constant).
    let noise: Vec<f64> = match &observed {
        Some(obs) => (0..n)
            .map(|u| {
                obs[u]
                    - constants[u]
                    - coeffs[u]
                        .iter()
                        .zip(obs.iter())
                        .map(|(c, x)| c * x)
                        .sum::<f64>()
            })
            .collect(),
        None => vec![0.0; n],
    };
    // Action + prediction.
    let mut result = vec![0.0f64; n];
    for &u in &order {
        result[u] = if let Some(&v) = intervention.get(&u) {
            v
        } else {
            constants[u]
                + noise[u]
                + coeffs[u]
                    .iter()
                    .zip(result.iter())
                    .map(|(c, x)| c * x)
                    .sum::<f64>()
        };
    }
    let do_src: Vec<String> = intervention
        .iter()
        .map(|(&i, v)| format!("{}={}", vars[i], fmt(*v)))
        .collect();
    let mut lines: Vec<String> = Vec::new();
    for i in 0..n {
        match &observed {
            Some(obs) => lines.push(format!(
                "{}: factual {} -> counterfactual {} (change {})",
                vars[i],
                fmt(obs[i]),
                fmt(result[i]),
                fmt(result[i] - obs[i])
            )),
            None => lines.push(format!("{}={}", vars[i], fmt(result[i]))),
        }
    }
    ok(
        format!(
            "{} under do({}): {}",
            if observed.is_some() {
                "counterfactual"
            } else {
                "interventional values (noise assumed 0)"
            },
            if do_src.is_empty() {
                "nothing".to_string()
            } else {
                do_src.join(", ")
            },
            lines.join("; ")
        ),
        "linear-scm-counterfactual",
    )
}

// ---------------------------------------------------------------------------
// Nash equilibria of a 2x2 game: pure cells and the interior mixed
// equilibrium from the indifference conditions.
// ---------------------------------------------------------------------------

fn parse_matrix2(s: &str) -> Option<[[f64; 2]; 2]> {
    let rows: Vec<&str> = s.split('/').collect();
    if rows.len() != 2 {
        return None;
    }
    let mut m = [[0.0; 2]; 2];
    for (i, row) in rows.iter().enumerate() {
        let cells: Vec<&str> = row.split(',').collect();
        if cells.len() != 2 {
            return None;
        }
        for (j, cell) in cells.iter().enumerate() {
            m[i][j] = finite(cell)?;
        }
    }
    Some(m)
}

fn nash(payload: &str) -> Answer {
    let f = fields(payload)?;
    let a = parse_matrix2(get(&f, "a")?)?; // row player payoffs
    let b = parse_matrix2(get(&f, "b")?)?; // column player payoffs
    let rows = match get(&f, "rows") {
        Some(s) => {
            let r = name_list(s)?;
            (r.len() == 2).then_some(r)?
        }
        None => vec!["R1".to_string(), "R2".to_string()],
    };
    let cols = match get(&f, "cols") {
        Some(s) => {
            let c = name_list(s)?;
            (c.len() == 2).then_some(c)?
        }
        None => vec!["C1".to_string(), "C2".to_string()],
    };
    let mut pure: Vec<String> = Vec::new();
    for i in 0..2 {
        for j in 0..2 {
            let row_best = a[i][j] >= a[1 - i][j] - EPS;
            let col_best = b[i][j] >= b[i][1 - j] - EPS;
            if row_best && col_best {
                pure.push(format!(
                    "({}, {}) payoffs ({}, {})",
                    rows[i],
                    cols[j],
                    fmt(a[i][j]),
                    fmt(b[i][j])
                ));
            }
        }
    }
    // Mixed: q = P(col 1) makes the row player indifferent;
    // p = P(row 1) makes the column player indifferent.
    let denom_q = a[0][0] - a[0][1] - a[1][0] + a[1][1];
    let denom_p = b[0][0] - b[1][0] - b[0][1] + b[1][1];
    let mixed = if denom_q.abs() > EPS && denom_p.abs() > EPS {
        let q = (a[1][1] - a[0][1]) / denom_q;
        let p = (b[1][1] - b[1][0]) / denom_p;
        if (0.0..=1.0).contains(&q) && (0.0..=1.0).contains(&p) {
            let row_payoff = p * (q * a[0][0] + (1.0 - q) * a[0][1])
                + (1.0 - p) * (q * a[1][0] + (1.0 - q) * a[1][1]);
            let col_payoff = p * (q * b[0][0] + (1.0 - q) * b[0][1])
                + (1.0 - p) * (q * b[1][0] + (1.0 - q) * b[1][1]);
            Some(format!(
                "row mixes {} with prob {}, column mixes {} with prob {}; expected payoffs ({}, {})",
                rows[0],
                fmt(p),
                cols[0],
                fmt(q),
                fmt(row_payoff),
                fmt(col_payoff)
            ))
        } else {
            None
        }
    } else {
        None
    };
    ok(
        format!(
            "pure-strategy Nash equilibria: [{}]; mixed equilibrium: {}",
            if pure.is_empty() {
                "none".to_string()
            } else {
                pure.join("; ")
            },
            mixed.unwrap_or_else(|| "no interior mixed equilibrium".to_string())
        ),
        "nash-2x2-equilibrium",
    )
}

// ---------------------------------------------------------------------------
// Exact Shapley values from the full coalition-value table.
// ---------------------------------------------------------------------------

fn shapley(payload: &str) -> Answer {
    let f = fields(payload)?;
    let players = name_list(get(&f, "players")?)?;
    let n = players.len();
    if n == 0 || n > 10 {
        return None;
    }
    let index: HashMap<&str, usize> = players
        .iter()
        .enumerate()
        .map(|(i, p)| (p.as_str(), i))
        .collect();
    let mut values: HashMap<usize, f64> = HashMap::new();
    for part in get(&f, "values")?.split(',') {
        let (coalition, value) = part.trim().split_once('=')?;
        let coalition = coalition.trim();
        let mask = if coalition == "empty" || coalition == "0" {
            0
        } else {
            let mut mask = 0usize;
            for member in coalition.split('+') {
                let i = *index.get(member.trim())?;
                if mask >> i & 1 == 1 {
                    return None;
                }
                mask |= 1 << i;
            }
            mask
        };
        if values.insert(mask, finite(value)?).is_some() {
            return None;
        }
    }
    if values.len() != 1usize << n {
        return None; // exact Shapley needs every coalition
    }
    let factorial = |k: usize| -> f64 { (1..=k).map(|i| i as f64).product() };
    let mut result = vec![0.0f64; n];
    for i in 0..n {
        for mask in 0..(1usize << n) {
            if mask >> i & 1 == 1 {
                continue;
            }
            let size = mask.count_ones() as usize;
            let weight = factorial(size) * factorial(n - size - 1) / factorial(n);
            result[i] += weight * (values[&(mask | (1 << i))] - values[&mask]);
        }
    }
    let parts: Vec<String> = players
        .iter()
        .zip(&result)
        .map(|(p, v)| format!("{p}={}", fmt(*v)))
        .collect();
    ok(
        format!(
            "Shapley values: {}; sum {} (= v(all) - v(empty) = {})",
            parts.join(", "),
            fmt(result.iter().sum()),
            fmt(values[&((1usize << n) - 1)] - values[&0])
        ),
        "shapley-exact",
    )
}

// ---------------------------------------------------------------------------
// Voting: Borda count, instant runoff, Condorcet pairwise comparison.
// Ballots are complete rankings `A>B>C` separated by commas.
// ---------------------------------------------------------------------------

fn vote(payload: &str) -> Answer {
    let f = fields(payload)?;
    let method = get(&f, "method")
        .unwrap_or("all")
        .trim()
        .to_ascii_lowercase();
    if !["all", "borda", "irv", "condorcet"].contains(&method.as_str()) {
        return None;
    }
    let mut candidates: Vec<String> = match get(&f, "candidates") {
        Some(s) => name_list(s)?,
        None => Vec::new(),
    };
    let mut ballots: Vec<Vec<String>> = Vec::new();
    for ballot in get(&f, "ballots")?.split(',') {
        let ranking: Vec<String> = ballot.split('>').map(|x| x.trim().to_string()).collect();
        if ranking.iter().any(|c| !ident(c)) {
            return None;
        }
        let mut seen = HashSet::new();
        if !ranking.iter().all(|c| seen.insert(c.clone())) {
            return None;
        }
        if candidates.is_empty() {
            candidates = ranking.clone();
        }
        if ranking.len() != candidates.len() || ranking.iter().any(|c| !candidates.contains(c)) {
            return None; // complete rankings of the same candidate set
        }
        ballots.push(ranking);
    }
    if ballots.is_empty() || ballots.len() > 10_000 || candidates.len() < 2 || candidates.len() > 32
    {
        return None;
    }
    let n = candidates.len();
    let idx = |c: &str| candidates.iter().position(|x| x == c).unwrap();
    let mut sections: Vec<String> = Vec::new();

    if method == "all" || method == "borda" {
        let mut points = vec![0i64; n];
        for ballot in &ballots {
            for (rank, c) in ballot.iter().enumerate() {
                points[idx(c)] += (n - 1 - rank) as i64;
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            points[b]
                .cmp(&points[a])
                .then(candidates[a].cmp(&candidates[b]))
        });
        sections.push(format!(
            "Borda: winner {}; points {}",
            candidates[order[0]],
            order
                .iter()
                .map(|&i| format!("{}={}", candidates[i], points[i]))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if method == "all" || method == "irv" {
        let mut alive: HashSet<usize> = (0..n).collect();
        let mut rounds: Vec<String> = Vec::new();
        let winner = loop {
            let mut first = vec![0usize; n];
            for ballot in &ballots {
                let top = ballot.iter().map(|c| idx(c)).find(|i| alive.contains(i));
                if let Some(top) = top {
                    first[top] += 1;
                }
            }
            let mut alive_sorted: Vec<usize> = alive.iter().copied().collect();
            alive_sorted.sort_by(|&a, &b| candidates[a].cmp(&candidates[b]));
            rounds.push(
                alive_sorted
                    .iter()
                    .map(|&i| format!("{}={}", candidates[i], first[i]))
                    .collect::<Vec<_>>()
                    .join(", "),
            );
            if let Some(&w) = alive_sorted.iter().find(|&&i| first[i] * 2 > ballots.len()) {
                break w;
            }
            if alive.len() == 1 {
                break *alive.iter().next().unwrap();
            }
            // Eliminate the fewest first-place votes; ties eliminate the
            // lexicographically last candidate (deterministic).
            let min_votes = alive_sorted.iter().map(|&i| first[i]).min().unwrap();
            let loser = alive_sorted
                .iter()
                .filter(|&&i| first[i] == min_votes)
                .max_by(|&&a, &&b| candidates[a].cmp(&candidates[b]))
                .copied()
                .unwrap();
            alive.remove(&loser);
        };
        sections.push(format!(
            "IRV: winner {}; rounds [{}]",
            candidates[winner],
            rounds.join(" | ")
        ));
    }
    if method == "all" || method == "condorcet" {
        // wins[i][j] = ballots ranking i above j.
        let mut wins = vec![vec![0usize; n]; n];
        for ballot in &ballots {
            for (rank, c) in ballot.iter().enumerate() {
                for below in &ballot[rank + 1..] {
                    wins[idx(c)][idx(below)] += 1;
                }
            }
        }
        let condorcet = (0..n).find(|&i| (0..n).all(|j| i == j || wins[i][j] > wins[j][i]));
        let mut pair_lines: Vec<String> = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                pair_lines.push(format!(
                    "{} vs {}: {}-{}",
                    candidates[i], candidates[j], wins[i][j], wins[j][i]
                ));
            }
        }
        sections.push(format!(
            "Condorcet: {}; pairwise {}",
            match condorcet {
                Some(i) => format!("winner {}", candidates[i]),
                None => "no Condorcet winner (cycle or tie)".to_string(),
            },
            pair_lines.join(", ")
        ));
    }
    ok(sections.join("; "), "voting-borda-irv-condorcet")
}

// ---------------------------------------------------------------------------
// Gale-Shapley stable matching (proposer-optimal), with a blocking-pair
// verification of the result.
// ---------------------------------------------------------------------------

fn parse_prefs(
    s: &str,
    owners: &[String],
    others: &[String],
) -> Option<HashMap<String, Vec<String>>> {
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for part in s.split('|') {
        let (owner, ranking) = part.trim().split_once(':')?;
        let owner = owner.trim().to_string();
        if !owners.contains(&owner) || out.contains_key(&owner) {
            return None;
        }
        let ranking: Vec<String> = ranking.split('>').map(|x| x.trim().to_string()).collect();
        if ranking.len() != others.len() || ranking.iter().any(|c| !others.contains(c)) || {
            let mut seen = HashSet::new();
            !ranking.iter().all(|c| seen.insert(c.clone()))
        } {
            return None;
        }
        out.insert(owner, ranking);
    }
    (out.len() == owners.len()).then_some(out)
}

fn stable(payload: &str) -> Answer {
    let f = fields(payload)?;
    let proposers = name_list(get(&f, "proposers")?)?;
    let receivers = name_list(get(&f, "receivers")?)?;
    if proposers.is_empty()
        || receivers.is_empty()
        || proposers.len() > 256
        || receivers.len() > 256
        || proposers.iter().any(|p| receivers.contains(p))
    {
        return None;
    }
    let proposer_prefs = parse_prefs(get(&f, "proposer_prefs")?, &proposers, &receivers)?;
    let receiver_prefs = parse_prefs(get(&f, "receiver_prefs")?, &receivers, &proposers)?;
    // rank[receiver][proposer]
    let rank: HashMap<&str, HashMap<&str, usize>> = receiver_prefs
        .iter()
        .map(|(r, ranking)| {
            (
                r.as_str(),
                ranking
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (p.as_str(), i))
                    .collect(),
            )
        })
        .collect();
    let mut next_proposal: HashMap<&str, usize> =
        proposers.iter().map(|p| (p.as_str(), 0)).collect();
    let mut held_by: HashMap<&str, &str> = HashMap::new(); // receiver -> proposer
    let mut free: VecDeque<&str> = proposers.iter().map(String::as_str).collect();
    while let Some(p) = free.pop_front() {
        let i = next_proposal[p];
        if i >= receivers.len() {
            continue; // exhausted list: stays unmatched
        }
        next_proposal.insert(p, i + 1);
        let r = proposer_prefs[p][i].as_str();
        match held_by.get(r) {
            None => {
                held_by.insert(r, p);
            }
            Some(&current) => {
                if rank[r][p] < rank[r][current] {
                    held_by.insert(r, p);
                    free.push_back(current);
                } else {
                    free.push_back(p);
                }
            }
        }
    }
    let mut match_of: HashMap<&str, &str> = HashMap::new();
    for (r, p) in &held_by {
        match_of.insert(p, r);
    }
    // Verify stability: no blocking pair.
    let proposer_rank: HashMap<&str, HashMap<&str, usize>> = proposer_prefs
        .iter()
        .map(|(p, ranking)| {
            (
                p.as_str(),
                ranking
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (r.as_str(), i))
                    .collect(),
            )
        })
        .collect();
    let mut blocking = 0usize;
    for p in &proposers {
        for r in &receivers {
            let p_wants = match match_of.get(p.as_str()) {
                None => true,
                Some(&current) => {
                    proposer_rank[p.as_str()][r.as_str()] < proposer_rank[p.as_str()][current]
                }
            };
            let r_wants = match held_by.get(r.as_str()) {
                None => true,
                Some(&current) => rank[r.as_str()][p.as_str()] < rank[r.as_str()][current],
            };
            if p_wants && r_wants {
                blocking += 1;
            }
        }
    }
    let pairs: Vec<String> = proposers
        .iter()
        .map(|p| match match_of.get(p.as_str()) {
            Some(r) => format!("{p}-{r}"),
            None => format!("{p}-unmatched"),
        })
        .collect();
    ok(
        format!(
            "stable matching (proposer-optimal): {}; blocking pairs: {}",
            pairs.join(", "),
            blocking
        ),
        "gale-shapley-stable-matching",
    )
}

// ---------------------------------------------------------------------------
// Vickrey (sealed-bid second-price) auction with optional reserve.
// ---------------------------------------------------------------------------

fn vickrey(payload: &str) -> Answer {
    let f = fields(payload)?;
    let bids = assignments(get(&f, "bids")?)?;
    if bids.iter().any(|(_, v)| *v < 0.0) {
        return None;
    }
    let reserve = match get(&f, "reserve") {
        Some(s) => finite(s)?,
        None => 0.0,
    };
    if reserve < 0.0 {
        return None;
    }
    // Highest bid wins; ties go to the earliest listed bidder.
    let mut winner = 0usize;
    for i in 1..bids.len() {
        if bids[i].1 > bids[winner].1 {
            winner = i;
        }
    }
    if bids[winner].1 < reserve {
        return ok(
            format!(
                "no sale: highest bid {} by {} is below the reserve {}",
                fmt(bids[winner].1),
                bids[winner].0,
                fmt(reserve)
            ),
            "vickrey-auction",
        );
    }
    let second = bids
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != winner)
        .map(|(_, (_, v))| *v)
        .fold(0.0f64, f64::max);
    let price = second.max(reserve);
    ok(
        format!(
            "winner {} pays {} (second-highest bid {}, reserve {}); winning bid was {}",
            bids[winner].0,
            fmt(price),
            fmt(second),
            fmt(reserve),
            fmt(bids[winner].1)
        ),
        "vickrey-auction",
    )
}

// ---------------------------------------------------------------------------
// Fair division by the adjusted-winner procedure (two agents, divisible
// goods): allocate to the higher valuer, then split one contested good so
// both agents value their bundles equally. Envy-free and equitable.
// ---------------------------------------------------------------------------

fn fair(payload: &str) -> Answer {
    let f = fields(payload)?;
    let agents = name_list(get(&f, "agents")?)?;
    let goods = name_list(get(&f, "goods")?)?;
    if agents.len() != 2 || goods.is_empty() || goods.len() > 64 {
        return None;
    }
    // values[agent][good], normalized so each agent's total is 100.
    let mut values = vec![vec![0.0f64; goods.len()]; 2];
    let mut seen_agents = HashSet::new();
    for part in get(&f, "values")?.split('|') {
        let (agent, rest) = part.trim().split_once(':')?;
        let agent_idx = agents.iter().position(|a| a == agent.trim())?;
        if !seen_agents.insert(agent_idx) {
            return None;
        }
        let parsed = assignments(rest)?;
        if parsed.len() != goods.len() {
            return None;
        }
        for (good, v) in parsed {
            if v < 0.0 {
                return None;
            }
            values[agent_idx][goods.iter().position(|g| g == &good)?] = v;
        }
    }
    if seen_agents.len() != 2 {
        return None;
    }
    for agent in 0..2 {
        let total: f64 = values[agent].iter().sum();
        if total <= 0.0 {
            return None;
        }
        for v in &mut values[agent] {
            *v = *v / total * 100.0;
        }
    }
    // Initial allocation to the higher valuer (ties to agent 0).
    let mut share = vec![[0.0f64; 2]; goods.len()]; // share[good][agent]
    for g in 0..goods.len() {
        if values[0][g] >= values[1][g] {
            share[g][0] = 1.0;
        } else {
            share[g][1] = 1.0;
        }
    }
    let bundle_value = |share: &[[f64; 2]], agent: usize| -> f64 {
        (0..goods.len())
            .map(|g| share[g][agent] * values[agent][g])
            .sum()
    };
    let mut v0 = bundle_value(&share, 0);
    let mut v1 = bundle_value(&share, 1);
    if (v0 - v1).abs() > EPS {
        // The agent ahead returns goods in order of the ratio of the
        // other's value to their own (cheapest to give up first), splitting
        // the last one to equalize.
        let (ahead, behind) = if v0 > v1 { (0, 1) } else { (1, 0) };
        let mut order: Vec<usize> = (0..goods.len())
            .filter(|&g| share[g][ahead] > 0.0 && values[ahead][g] > 0.0)
            .collect();
        order.sort_by(|&a, &b| {
            let ra = values[behind][a] / values[ahead][a];
            let rb = values[behind][b] / values[ahead][b];
            ra.partial_cmp(&rb).unwrap()
        });
        for g in order {
            let diff = (bundle_value(&share, ahead) - bundle_value(&share, behind)).abs();
            if diff <= EPS {
                break;
            }
            // Transferring fraction t of good g moves the difference by
            // t * (values[ahead][g] + values[behind][g]).
            let per_unit = values[ahead][g] + values[behind][g];
            let t = (diff / per_unit).min(share[g][ahead]);
            share[g][ahead] -= t;
            share[g][behind] += t;
        }
        v0 = bundle_value(&share, 0);
        v1 = bundle_value(&share, 1);
    }
    let describe = |agent: usize| -> String {
        let parts: Vec<String> = (0..goods.len())
            .filter(|&g| share[g][agent] > EPS)
            .map(|g| {
                if (share[g][agent] - 1.0).abs() <= EPS {
                    goods[g].clone()
                } else {
                    format!("{} of {}", fmt(share[g][agent]), goods[g])
                }
            })
            .collect();
        if parts.is_empty() {
            "nothing".to_string()
        } else {
            parts.join(", ")
        }
    };
    // Envy check: each agent values the other's bundle at most their own.
    let envy_free = (0..2).all(|agent| {
        let own = bundle_value(&share, agent);
        let other: f64 = (0..goods.len())
            .map(|g| share[g][1 - agent] * values[agent][g])
            .sum();
        other <= own + 1e-6
    });
    ok(
        format!(
            "adjusted-winner allocation: {} gets [{}] (values it at {} of 100); {} gets [{}] (values it at {} of 100); envy-free: {}",
            agents[0],
            describe(0),
            fmt(v0),
            agents[1],
            describe(1),
            fmt(v1),
            envy_free
        ),
        "fair-division-adjusted-winner",
    )
}

// ---------------------------------------------------------------------------
// Dinic max flow with min-cut extraction.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: f64,
}

fn dinic(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, true, true, false)?;
    let source = *g.index.get(get(&f, "source")?.trim())?;
    let sink = *g.index.get(get(&f, "sink")?.trim())?;
    if source == sink || g.edges.iter().any(|&(_, _, w)| w < 0.0) {
        return None;
    }
    let n = g.names.len();
    let mut adj: Vec<Vec<FlowEdge>> = vec![Vec::new(); n];
    let mut original: Vec<(usize, usize, f64, usize)> = Vec::new(); // u, v, cap, edge index in adj[u]
    for &(u, v, cap) in &g.edges {
        let fwd = adj[u].len();
        let rev = adj[v].len();
        adj[u].push(FlowEdge { to: v, rev, cap });
        adj[v].push(FlowEdge {
            to: u,
            rev: fwd,
            cap: 0.0,
        });
        original.push((u, v, cap, fwd));
    }
    fn bfs(adj: &[Vec<FlowEdge>], source: usize, sink: usize) -> Option<Vec<i32>> {
        let mut level = vec![-1i32; adj.len()];
        level[source] = 0;
        let mut queue = VecDeque::from([source]);
        while let Some(u) = queue.pop_front() {
            for e in &adj[u] {
                if e.cap > EPS && level[e.to] < 0 {
                    level[e.to] = level[u] + 1;
                    queue.push_back(e.to);
                }
            }
        }
        (level[sink] >= 0).then_some(level)
    }
    fn dfs(
        adj: &mut [Vec<FlowEdge>],
        level: &[i32],
        it: &mut [usize],
        u: usize,
        sink: usize,
        flow: f64,
    ) -> f64 {
        if u == sink {
            return flow;
        }
        while it[u] < adj[u].len() {
            let i = it[u];
            let (to, rev, cap) = {
                let e = &adj[u][i];
                (e.to, e.rev, e.cap)
            };
            if cap > EPS && level[to] == level[u] + 1 {
                let pushed = dfs(adj, level, it, to, sink, flow.min(cap));
                if pushed > EPS {
                    adj[u][i].cap -= pushed;
                    adj[to][rev].cap += pushed;
                    return pushed;
                }
            }
            it[u] += 1;
        }
        0.0
    }
    let mut max_flow = 0.0;
    while let Some(level) = bfs(&adj, source, sink) {
        let mut it = vec![0usize; n];
        loop {
            let pushed = dfs(&mut adj, &level, &mut it, source, sink, f64::INFINITY);
            if pushed <= EPS {
                break;
            }
            max_flow += pushed;
        }
    }
    // Min cut: vertices reachable from the source in the residual graph.
    let mut reachable = vec![false; n];
    let mut stack = vec![source];
    reachable[source] = true;
    while let Some(u) = stack.pop() {
        for e in &adj[u] {
            if e.cap > EPS && !reachable[e.to] {
                reachable[e.to] = true;
                stack.push(e.to);
            }
        }
    }
    let cut_side: Vec<&str> = g
        .names
        .iter()
        .zip(&reachable)
        .filter(|(_, &r)| r)
        .map(|(name, _)| name.as_str())
        .collect();
    let flows: Vec<String> = original
        .iter()
        .filter_map(|&(u, v, cap, i)| {
            let flow = cap - adj[u][i].cap;
            (flow > EPS).then(|| format!("{}>{}:{}", g.names[u], g.names[v], fmt(flow)))
        })
        .collect();
    ok(
        format!(
            "max flow {} from {} to {}; min-cut source side: [{}]; edge flows: [{}]",
            fmt(max_flow),
            g.names[source],
            g.names[sink],
            cut_side.join(", "),
            flows.join(", ")
        ),
        "dinic-max-flow",
    )
}

// ---------------------------------------------------------------------------
// Hungarian assignment (O(n^3) potentials method), rectangular via padding.
// ---------------------------------------------------------------------------

fn hungarian(payload: &str) -> Answer {
    let f = fields(payload)?;
    let (matrix_src, maximize) = match (get(&f, "cost"), get(&f, "profit")) {
        (Some(c), None) => (c, false),
        (None, Some(p)) => (p, true),
        _ => return None,
    };
    let mut matrix: Vec<Vec<f64>> = Vec::new();
    for row in matrix_src.split('/') {
        let cells: Vec<f64> = row.split(',').map(|c| finite(c)).collect::<Option<_>>()?;
        matrix.push(cells);
    }
    let rows = matrix.len();
    let cols = matrix.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 || rows > 128 || cols > 128 || matrix.iter().any(|r| r.len() != cols)
    {
        return None;
    }
    let row_labels = match get(&f, "rows") {
        Some(s) => {
            let r = name_list(s)?;
            (r.len() == rows).then_some(r)?
        }
        None => (1..=rows).map(|i| format!("R{i}")).collect(),
    };
    let col_labels = match get(&f, "cols") {
        Some(s) => {
            let c = name_list(s)?;
            (c.len() == cols).then_some(c)?
        }
        None => (1..=cols).map(|i| format!("C{i}")).collect(),
    };
    // Transform to a nonnegative square cost matrix.
    let n = rows.max(cols);
    let max_entry = matrix.iter().flatten().copied().fold(f64::MIN, f64::max);
    let min_entry = matrix.iter().flatten().copied().fold(f64::MAX, f64::min);
    let mut cost = vec![vec![0.0f64; n + 1]; n + 1]; // 1-indexed
    for i in 0..rows {
        for j in 0..cols {
            cost[i + 1][j + 1] = if maximize {
                max_entry - matrix[i][j]
            } else {
                matrix[i][j] - min_entry.min(0.0)
            };
        }
    }
    // Potentials method: u, v duals; p[j] = row matched to column j.
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0][j] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut pairs: Vec<String> = Vec::new();
    let mut total = 0.0;
    for j in 1..=n {
        let i = p[j];
        if i >= 1 && i <= rows && j <= cols {
            pairs.push(format!(
                "{}->{} ({})",
                row_labels[i - 1],
                col_labels[j - 1],
                fmt(matrix[i - 1][j - 1])
            ));
            total += matrix[i - 1][j - 1];
        }
    }
    pairs.sort();
    ok(
        format!(
            "{} assignment: {}; total {}",
            if maximize {
                "maximum-profit"
            } else {
                "minimum-cost"
            },
            pairs.join(", "),
            fmt(total)
        ),
        "hungarian-assignment",
    )
}

// ---------------------------------------------------------------------------
// Bipartite matching by Hopcroft-Karp, plus a minimum vertex cover from
// Koenig's theorem (alternating reachability from free left vertices).
// ---------------------------------------------------------------------------

fn bipartite(payload: &str) -> Answer {
    let f = fields(payload)?;
    let left = name_list(get(&f, "left")?)?;
    let right = name_list(get(&f, "right")?)?;
    if left.is_empty() || right.is_empty() || left.len() > 256 || right.len() > 256 {
        return None;
    }
    let left_index: HashMap<&str, usize> = left
        .iter()
        .enumerate()
        .map(|(i, x)| (x.as_str(), i))
        .collect();
    let right_index: HashMap<&str, usize> = right
        .iter()
        .enumerate()
        .map(|(i, x)| (x.as_str(), i))
        .collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); left.len()];
    let edges_src = get(&f, "edges")?;
    if edges_src.trim() != "-" && !edges_src.trim().is_empty() {
        for token in edges_src.split(',') {
            let (a, b) = token.trim().split_once('-')?;
            let u = *left_index.get(a.trim())?;
            let v = *right_index.get(b.trim())?;
            if !adj[u].contains(&v) {
                adj[u].push(v);
            }
        }
    }
    let mut pair_u: Vec<Option<usize>> = vec![None; left.len()];
    let mut pair_v: Vec<Option<usize>> = vec![None; right.len()];
    let mut dist = vec![0i32; left.len()];
    fn bfs(
        adj: &[Vec<usize>],
        pair_u: &[Option<usize>],
        pair_v: &[Option<usize>],
        dist: &mut [i32],
    ) -> bool {
        let mut queue = VecDeque::new();
        for u in 0..adj.len() {
            if pair_u[u].is_none() {
                dist[u] = 0;
                queue.push_back(u);
            } else {
                dist[u] = -1;
            }
        }
        let mut found = false;
        while let Some(u) = queue.pop_front() {
            for &v in &adj[u] {
                if let Some(u2) = pair_v[v] {
                    if dist[u2] < 0 {
                        dist[u2] = dist[u] + 1;
                        queue.push_back(u2);
                    }
                } else {
                    found = true;
                }
            }
        }
        found
    }
    fn dfs(
        u: usize,
        adj: &[Vec<usize>],
        pair_u: &mut [Option<usize>],
        pair_v: &mut [Option<usize>],
        dist: &mut [i32],
    ) -> bool {
        for &v in &adj[u] {
            let ok = match pair_v[v] {
                None => true,
                Some(u2) => dist[u2] == dist[u] + 1 && dfs(u2, adj, pair_u, pair_v, dist),
            };
            if ok {
                pair_u[u] = Some(v);
                pair_v[v] = Some(u);
                return true;
            }
        }
        dist[u] = -1;
        false
    }
    let mut matching = 0usize;
    while bfs(&adj, &pair_u, &pair_v, &mut dist) {
        for u in 0..left.len() {
            if pair_u[u].is_none() && dfs(u, &adj, &mut pair_u, &mut pair_v, &mut dist) {
                matching += 1;
            }
        }
    }
    // Koenig cover: Z = vertices reachable by alternating paths from free
    // left vertices; cover = (left \ Z) union (right cap Z).
    let mut z_left = vec![false; left.len()];
    let mut z_right = vec![false; right.len()];
    let mut queue = VecDeque::new();
    for u in 0..left.len() {
        if pair_u[u].is_none() {
            z_left[u] = true;
            queue.push_back(u);
        }
    }
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if pair_u[u] != Some(v) && !z_right[v] {
                z_right[v] = true;
                if let Some(u2) = pair_v[v] {
                    if !z_left[u2] {
                        z_left[u2] = true;
                        queue.push_back(u2);
                    }
                }
            }
        }
    }
    let cover: Vec<String> = left
        .iter()
        .zip(&z_left)
        .filter(|(_, &z)| !z)
        .map(|(name, _)| name.clone())
        .chain(
            right
                .iter()
                .zip(&z_right)
                .filter(|(_, &z)| z)
                .map(|(name, _)| name.clone()),
        )
        .collect();
    let pairs: Vec<String> = left
        .iter()
        .zip(&pair_u)
        .filter_map(|(name, m)| m.map(|v| format!("{name}-{}", right[v])))
        .collect();
    let unmatched: Vec<&str> = left
        .iter()
        .zip(&pair_u)
        .filter(|(_, m)| m.is_none())
        .map(|(name, _)| name.as_str())
        .collect();
    ok(
        format!(
            "maximum matching of size {}: [{}]; unmatched left: [{}]; minimum vertex cover (Koenig): [{}]",
            matching,
            pairs.join(", "),
            unmatched.join(", "),
            cover.join(", ")
        ),
        "hopcroft-karp-matching",
    )
}

// ---------------------------------------------------------------------------
// Strongly connected components with the condensation DAG in topological
// order.
// ---------------------------------------------------------------------------

fn scc_answer(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, true, false, true)?;
    let n = g.names.len();
    let edges: Vec<(usize, usize)> = g.edges.iter().map(|&(u, v, _)| (u, v)).collect();
    let (comp, comps) = scc(n, &edges);
    // Topological order of the condensation (Kahn, deterministic).
    let k = comps.len();
    let mut cadj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); k];
    let mut indegree = vec![0usize; k];
    for &(u, v) in &edges {
        if comp[u] != comp[v] && cadj[comp[u]].insert(comp[v]) {
            indegree[comp[v]] += 1;
        }
    }
    let comp_label = |c: usize| -> String {
        let mut names: Vec<&str> = comps[c].iter().map(|&i| g.names[i].as_str()).collect();
        names.sort_unstable();
        format!("{{{}}}", names.join(", "))
    };
    let mut ready: BTreeSet<(String, usize)> = (0..k)
        .filter(|&c| indegree[c] == 0)
        .map(|c| (comp_label(c), c))
        .collect();
    let mut topo: Vec<usize> = Vec::new();
    while let Some(entry) = ready.iter().next().cloned() {
        ready.remove(&entry);
        let c = entry.1;
        topo.push(c);
        for &next in &cadj[c] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                ready.insert((comp_label(next), next));
            }
        }
    }
    let nontrivial = comps.iter().filter(|c| c.len() > 1).count();
    ok(
        format!(
            "{} strongly connected component(s) ({} nontrivial); condensation in topological order: {}",
            k,
            nontrivial,
            topo.iter()
                .map(|&c| comp_label(c))
                .collect::<Vec<_>>()
                .join(" -> ")
        ),
        "strongly-connected-components",
    )
}

// ---------------------------------------------------------------------------
// Prim minimum spanning forest.
// ---------------------------------------------------------------------------

fn prim(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, false, true, false)?;
    let n = g.names.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &g.edges {
        adj[u].push((v, w));
        adj[v].push((u, w));
    }
    use std::cmp::Ordering;
    #[derive(PartialEq)]
    struct Candidate(f64, usize, usize); // weight, from, to
    impl Eq for Candidate {}
    impl PartialOrd for Candidate {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Candidate {
        fn cmp(&self, other: &Self) -> Ordering {
            // Min-heap by weight via reversed comparison.
            other
                .0
                .total_cmp(&self.0)
                .then(other.1.cmp(&self.1))
                .then(other.2.cmp(&self.2))
        }
    }
    let mut in_tree = vec![false; n];
    let mut chosen: Vec<String> = Vec::new();
    let mut total = 0.0;
    let mut components = 0usize;
    for start in 0..n {
        if in_tree[start] {
            continue;
        }
        components += 1;
        in_tree[start] = true;
        let mut heap = std::collections::BinaryHeap::new();
        for &(v, w) in &adj[start] {
            heap.push(Candidate(w, start, v));
        }
        while let Some(Candidate(w, u, v)) = heap.pop() {
            if in_tree[v] {
                continue;
            }
            in_tree[v] = true;
            total += w;
            chosen.push(format!("{}-{}:{}", g.names[u], g.names[v], fmt(w)));
            for &(to, w2) in &adj[v] {
                if !in_tree[to] {
                    heap.push(Candidate(w2, v, to));
                }
            }
        }
    }
    ok(
        format!(
            "minimum spanning {}: total weight {}; components {}; edges [{}]",
            if components == 1 { "tree" } else { "forest" },
            fmt(total),
            components,
            chosen.join(", ")
        ),
        "prim-minimum-spanning-forest",
    )
}

// ---------------------------------------------------------------------------
// Brandes betweenness centrality (unweighted) + Wasserman-Faust closeness.
// ---------------------------------------------------------------------------

fn centrality(payload: &str) -> Answer {
    let f = fields(payload)?;
    let undirected = match get(&f, "undirected") {
        Some(s) => parse_bool(s)?,
        None => false,
    };
    let g = parse_graph(
        get(&f, "nodes"),
        get(&f, "edges")?,
        !undirected,
        false,
        false,
    )?;
    let n = g.names.len();
    if n > 256 {
        return None;
    }
    let adj = g.adjacency(!undirected);
    let mut betweenness = vec![0.0f64; n];
    let mut closeness = vec![0.0f64; n];
    for source in 0..n {
        // Brandes: BFS counting shortest paths, then dependency back-prop.
        let mut stack: Vec<usize> = Vec::new();
        let mut pred: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut sigma = vec![0.0f64; n];
        let mut dist = vec![-1i32; n];
        sigma[source] = 1.0;
        dist[source] = 0;
        let mut queue = VecDeque::from([source]);
        while let Some(u) = queue.pop_front() {
            stack.push(u);
            for &v in &adj[u] {
                if dist[v] < 0 {
                    dist[v] = dist[u] + 1;
                    queue.push_back(v);
                }
                if dist[v] == dist[u] + 1 {
                    sigma[v] += sigma[u];
                    pred[v].push(u);
                }
            }
        }
        let reachable = dist.iter().filter(|&&d| d > 0).count();
        let dist_sum: i32 = dist.iter().filter(|&&d| d > 0).sum();
        if reachable > 0 && n > 1 {
            closeness[source] =
                (reachable as f64 / (n - 1) as f64) * (reachable as f64 / dist_sum as f64);
        }
        let mut delta = vec![0.0f64; n];
        while let Some(w) = stack.pop() {
            for &u in &pred[w] {
                delta[u] += (sigma[u] / sigma[w]) * (1.0 + delta[w]);
            }
            if w != source {
                betweenness[w] += delta[w];
            }
        }
    }
    if undirected {
        for b in &mut betweenness {
            *b /= 2.0;
        }
    }
    let norm = if n > 2 {
        ((n - 1) * (n - 2)) as f64 / if undirected { 2.0 } else { 1.0 }
    } else {
        1.0
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        betweenness[b]
            .total_cmp(&betweenness[a])
            .then(g.names[a].cmp(&g.names[b]))
    });
    let lines: Vec<String> = order
        .iter()
        .map(|&i| {
            format!(
                "{}: betweenness {} (normalized {}), closeness {}",
                g.names[i],
                fmt(betweenness[i]),
                fmt(betweenness[i] / norm),
                fmt(closeness[i])
            )
        })
        .collect();
    ok(
        format!(
            "centrality ({} graph, {} nodes): {}",
            if undirected { "undirected" } else { "directed" },
            n,
            lines.join("; ")
        ),
        "brandes-centrality",
    )
}

// ---------------------------------------------------------------------------
// Community detection by seeded asynchronous label propagation.
// ---------------------------------------------------------------------------

fn community(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, false, true, false)?;
    let n = g.names.len();
    if n > 512 {
        return None;
    }
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &g.edges {
        if w < 0.0 {
            return None;
        }
        adj[u].push((v, w));
        adj[v].push((u, w));
    }
    let mut labels: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(0xC0FF_EE12_3456_789A);
    let mut converged = false;
    let mut iterations = 0usize;
    for iteration in 0..100 {
        iterations = iteration + 1;
        // Seeded shuffle of update order.
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut changed = false;
        for u in order {
            if adj[u].is_empty() {
                continue;
            }
            let mut tally: HashMap<usize, f64> = HashMap::new();
            for &(v, w) in &adj[u] {
                *tally.entry(labels[v]).or_insert(0.0) += w;
            }
            let best = tally.values().copied().fold(f64::MIN, f64::max);
            let winners: Vec<usize> = tally
                .iter()
                .filter(|(_, &w)| (w - best).abs() <= EPS)
                .map(|(&label, _)| label)
                .collect();
            let choice = winners[rng.below(winners.len())];
            if choice != labels[u] {
                labels[u] = choice;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    let mut groups: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    for (i, &label) in labels.iter().enumerate() {
        groups.entry(label).or_default().push(g.names[i].as_str());
    }
    let mut communities: Vec<String> = groups
        .values()
        .map(|members| {
            let mut members = members.clone();
            members.sort_unstable();
            format!("{{{}}}", members.join(", "))
        })
        .collect();
    communities.sort();
    okc(
        format!(
            "{} communit{} by label propagation ({} iterations{}): {}",
            communities.len(),
            if communities.len() == 1 { "y" } else { "ies" },
            iterations,
            if converged {
                ", converged"
            } else {
                ", not converged"
            },
            communities.join(", ")
        ),
        if converged { 0.85 } else { 0.6 },
        "label-propagation-communities",
    )
}

// ---------------------------------------------------------------------------
// Link prediction: common neighbors, Jaccard, Adamic-Adar, preferential
// attachment over non-adjacent pairs (or the requested pairs).
// ---------------------------------------------------------------------------

fn linkpred(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, false, false, false)?;
    let n = g.names.len();
    if n > 256 {
        return None;
    }
    let adj = g.adjacency(false);
    let neighbors: Vec<HashSet<usize>> = adj.iter().map(|a| a.iter().copied().collect()).collect();
    let limit: usize = match get(&f, "limit") {
        Some(s) => s.trim().parse().ok()?,
        None => 10,
    };
    if limit == 0 || limit > 100 {
        return None;
    }
    let pairs: Vec<(usize, usize)> = match get(&f, "pairs") {
        Some(src) => {
            let mut out = Vec::new();
            for token in src.split(',') {
                let (a, b) = token.trim().split_once('-')?;
                let u = *g.index.get(a.trim())?;
                let v = *g.index.get(b.trim())?;
                if u == v {
                    return None;
                }
                out.push((u.min(v), u.max(v)));
            }
            out
        }
        None => (0..n)
            .flat_map(|u| (u + 1..n).map(move |v| (u, v)))
            .filter(|&(u, v)| !neighbors[u].contains(&v))
            .collect(),
    };
    struct Scored {
        u: usize,
        v: usize,
        common: usize,
        jaccard: f64,
        adamic: f64,
        preferential: usize,
    }
    let mut scored: Vec<Scored> = pairs
        .iter()
        .map(|&(u, v)| {
            let common_set: Vec<usize> =
                neighbors[u].intersection(&neighbors[v]).copied().collect();
            let union = neighbors[u].union(&neighbors[v]).count();
            let adamic: f64 = common_set
                .iter()
                .map(|&w| {
                    let degree = neighbors[w].len();
                    if degree > 1 {
                        1.0 / (degree as f64).ln()
                    } else {
                        0.0
                    }
                })
                .sum();
            Scored {
                u,
                v,
                common: common_set.len(),
                jaccard: if union == 0 {
                    0.0
                } else {
                    common_set.len() as f64 / union as f64
                },
                adamic,
                preferential: neighbors[u].len() * neighbors[v].len(),
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        b.adamic
            .total_cmp(&a.adamic)
            .then(b.jaccard.total_cmp(&a.jaccard))
            .then(g.names[a.u].cmp(&g.names[b.u]))
            .then(g.names[a.v].cmp(&g.names[b.v]))
    });
    let lines: Vec<String> = scored
        .iter()
        .take(limit)
        .map(|s| {
            format!(
                "{}-{}: common neighbors {}, Jaccard {}, Adamic-Adar {}, preferential attachment {}",
                g.names[s.u],
                g.names[s.v],
                s.common,
                fmt(s.jaccard),
                fmt(s.adamic),
                s.preferential
            )
        })
        .collect();
    ok(
        format!(
            "link prediction ranked by Adamic-Adar: {}",
            if lines.is_empty() {
                "no candidate pairs".to_string()
            } else {
                lines.join("; ")
            }
        ),
        "link-prediction-scores",
    )
}

// ---------------------------------------------------------------------------
// Graph coloring: DSATUR greedy upper bound + exact chromatic number by
// DSATUR branch and bound (decision search from a clique lower bound up).
// ---------------------------------------------------------------------------

fn undirected_adjacency(g: &Graph) -> Vec<HashSet<usize>> {
    let mut adj = vec![HashSet::new(); g.names.len()];
    for &(u, v, _) in &g.edges {
        adj[u].insert(v);
        adj[v].insert(u);
    }
    adj
}

fn greedy_clique_size(adj: &[HashSet<usize>]) -> usize {
    // Best greedy clique over all starts (lower bound for coloring/clique).
    let n = adj.len();
    let mut best = 0usize;
    for start in 0..n {
        let mut clique = vec![start];
        let mut candidates: Vec<usize> = adj[start].iter().copied().collect();
        candidates.sort_by_key(|&v| std::cmp::Reverse(adj[v].len()));
        for v in candidates {
            if clique.iter().all(|&u| adj[v].contains(&u)) {
                clique.push(v);
            }
        }
        best = best.max(clique.len());
    }
    best
}

fn coloring(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, false, false, false)?;
    let n = g.names.len();
    if n > 64 {
        return None;
    }
    let adj = undirected_adjacency(&g);
    // DSATUR greedy coloring.
    let dsatur_greedy = |adj: &[HashSet<usize>]| -> Vec<usize> {
        let n = adj.len();
        let mut color = vec![usize::MAX; n];
        for _ in 0..n {
            let mut choice = usize::MAX;
            let mut choice_key = (0usize, 0usize);
            for u in 0..n {
                if color[u] != usize::MAX {
                    continue;
                }
                let saturation: HashSet<usize> = adj[u]
                    .iter()
                    .filter(|&&v| color[v] != usize::MAX)
                    .map(|&v| color[v])
                    .collect();
                let key = (saturation.len(), adj[u].len());
                if choice == usize::MAX || key > choice_key {
                    choice = u;
                    choice_key = key;
                }
            }
            let used: HashSet<usize> = adj[choice]
                .iter()
                .filter(|&&v| color[v] != usize::MAX)
                .map(|&v| color[v])
                .collect();
            color[choice] = (0..).find(|c| !used.contains(c)).unwrap();
        }
        color
    };
    let greedy = dsatur_greedy(&adj);
    let upper = greedy.iter().max().map_or(0, |m| m + 1);
    let lower = greedy_clique_size(&adj).max(1);

    // Exact decision: is the graph k-colorable? DSATUR branching.
    fn k_colorable(
        adj: &[HashSet<usize>],
        k: usize,
        color: &mut [usize],
        colored: usize,
        nodes: &mut usize,
    ) -> Option<bool> {
        if colored == adj.len() {
            return Some(true);
        }
        *nodes += 1;
        if *nodes > 2_000_000 {
            return None; // over budget
        }
        // Pick the uncolored vertex with highest saturation, then degree.
        let mut choice = usize::MAX;
        let mut choice_key = (0usize, 0usize);
        for u in 0..adj.len() {
            if color[u] != usize::MAX {
                continue;
            }
            let saturation: HashSet<usize> = adj[u]
                .iter()
                .filter(|&&v| color[v] != usize::MAX)
                .map(|&v| color[v])
                .collect();
            let key = (saturation.len(), adj[u].len());
            if choice == usize::MAX || key > choice_key {
                choice = u;
                choice_key = key;
            }
        }
        let used: HashSet<usize> = adj[choice]
            .iter()
            .filter(|&&v| color[v] != usize::MAX)
            .map(|&v| color[v])
            .collect();
        for c in 0..k {
            if used.contains(&c) {
                continue;
            }
            color[choice] = c;
            match k_colorable(adj, k, color, colored + 1, nodes) {
                Some(true) => return Some(true),
                Some(false) => {}
                None => {
                    color[choice] = usize::MAX;
                    return None;
                }
            }
            color[choice] = usize::MAX;
        }
        Some(false)
    }

    let mut exact: Option<(usize, Vec<usize>)> = None;
    let mut over_budget = false;
    if lower == upper {
        exact = Some((upper, greedy.clone()));
    } else {
        for k in lower..upper {
            let mut color = vec![usize::MAX; n];
            let mut nodes = 0usize;
            match k_colorable(&adj, k, &mut color, 0, &mut nodes) {
                Some(true) => {
                    exact = Some((k, color));
                    break;
                }
                Some(false) => continue,
                None => {
                    over_budget = true;
                    break;
                }
            }
        }
        if exact.is_none() && !over_budget {
            exact = Some((upper, greedy.clone()));
        }
    }
    let (colors_used, assignment, proven) = match exact {
        Some((k, color)) => (k, color, true),
        None => (upper, greedy, false),
    };
    let mut groups: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    for (i, &c) in assignment.iter().enumerate() {
        groups.entry(c).or_default().push(g.names[i].as_str());
    }
    let group_text: Vec<String> = groups
        .iter()
        .map(|(c, members)| format!("color {}: [{}]", c + 1, members.join(", ")))
        .collect();
    okc(
        format!(
            "{}: {} color(s) for {} vertices; {}",
            if proven {
                "chromatic number"
            } else {
                "DSATUR coloring (exact search over budget, not proven optimal)"
            },
            colors_used,
            n,
            group_text.join("; ")
        ),
        if proven { 0.99 } else { 0.8 },
        "dsatur-graph-coloring",
    )
}

// ---------------------------------------------------------------------------
// Maximum clique by Tomita-style branch and bound with greedy coloring
// bounds.
// ---------------------------------------------------------------------------

fn clique(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, false, false, false)?;
    let n = g.names.len();
    if n > 128 {
        return None;
    }
    let adj = undirected_adjacency(&g);
    // Greedy coloring of a candidate list: returns vertices ordered so the
    // color bound is nondecreasing.
    fn color_sort(adj: &[HashSet<usize>], candidates: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let mut ordered: Vec<usize> = Vec::new();
        let mut bounds: Vec<usize> = Vec::new();
        let mut remaining: Vec<usize> = candidates.to_vec();
        let mut color = 0usize;
        while !remaining.is_empty() {
            color += 1;
            let mut this_color: Vec<usize> = Vec::new();
            let mut next_remaining: Vec<usize> = Vec::new();
            for &v in &remaining {
                if this_color.iter().all(|&u| !adj[v].contains(&u)) {
                    this_color.push(v);
                    ordered.push(v);
                    bounds.push(color);
                } else {
                    next_remaining.push(v);
                }
            }
            remaining = next_remaining;
        }
        (ordered, bounds)
    }
    fn expand(
        adj: &[HashSet<usize>],
        current: &mut Vec<usize>,
        candidates: Vec<usize>,
        bounds: Vec<usize>,
        best: &mut Vec<usize>,
        nodes: &mut usize,
    ) {
        let mut candidates = candidates;
        let mut bounds = bounds;
        while let Some(v) = candidates.pop() {
            let bound = bounds.pop().unwrap();
            if current.len() + bound <= best.len() {
                return;
            }
            *nodes += 1;
            if *nodes > 5_000_000 {
                return;
            }
            current.push(v);
            let next: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&u| adj[v].contains(&u))
                .collect();
            if next.is_empty() {
                if current.len() > best.len() {
                    *best = current.clone();
                }
            } else {
                let (ordered, ordered_bounds) = color_sort(adj, &next);
                expand(adj, current, ordered, ordered_bounds, best, nodes);
            }
            current.pop();
        }
    }
    let all: Vec<usize> = (0..n).collect();
    let (ordered, bounds) = color_sort(&adj, &all);
    let mut best: Vec<usize> = Vec::new();
    let mut nodes = 0usize;
    expand(
        &adj,
        &mut Vec::new(),
        ordered,
        bounds,
        &mut best,
        &mut nodes,
    );
    let proven = nodes <= 5_000_000;
    let mut names: Vec<&str> = best.iter().map(|&i| g.names[i].as_str()).collect();
    names.sort_unstable();
    okc(
        format!(
            "{} clique of size {}: [{}]",
            if proven {
                "maximum"
            } else {
                "largest found (search over budget, not proven maximum)"
            },
            best.len(),
            names.join(", ")
        ),
        if proven { 0.99 } else { 0.8 },
        "maximum-clique-branch-bound",
    )
}

// ---------------------------------------------------------------------------
// Minimum vertex cover: exact branch and bound (branch on an edge, maximal
// matching lower bound), reported next to the maximal-matching 2-approx.
// ---------------------------------------------------------------------------

fn vertexcover(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, false, false, false)?;
    let n = g.names.len();
    if n > 128 {
        return None;
    }
    let mut edge_set = BTreeSet::new();
    for &(u, v, _) in &g.edges {
        edge_set.insert((u.min(v), u.max(v)));
    }
    let edges: Vec<(usize, usize)> = edge_set.into_iter().collect();
    // 2-approx: endpoints of a maximal matching.
    let mut matched = vec![false; n];
    let mut approx: Vec<usize> = Vec::new();
    for &(u, v) in &edges {
        if !matched[u] && !matched[v] {
            matched[u] = true;
            matched[v] = true;
            approx.push(u);
            approx.push(v);
        }
    }
    fn matching_lower_bound(edges: &[(usize, usize)], removed: &[bool]) -> usize {
        let mut used = removed.to_vec();
        let mut count = 0;
        for &(u, v) in edges {
            if !used[u] && !used[v] {
                used[u] = true;
                used[v] = true;
                count += 1;
            }
        }
        count
    }
    fn search(
        edges: &[(usize, usize)],
        removed: &mut [bool],
        current: &mut Vec<usize>,
        best: &mut Vec<usize>,
        nodes: &mut usize,
    ) {
        if current.len() + matching_lower_bound(edges, removed) >= best.len() {
            return;
        }
        *nodes += 1;
        if *nodes > 2_000_000 {
            return;
        }
        let uncovered = edges
            .iter()
            .find(|&&(u, v)| !removed[u] && !removed[v])
            .copied();
        match uncovered {
            None => {
                if current.len() < best.len() {
                    *best = current.clone();
                }
            }
            Some((u, v)) => {
                for w in [u, v] {
                    removed[w] = true;
                    current.push(w);
                    search(edges, removed, current, best, nodes);
                    current.pop();
                    removed[w] = false;
                }
            }
        }
    }
    let mut best = approx.clone();
    let mut nodes = 0usize;
    search(
        &edges,
        &mut vec![false; n],
        &mut Vec::new(),
        &mut best,
        &mut nodes,
    );
    let proven = nodes <= 2_000_000;
    let mut names: Vec<&str> = best.iter().map(|&i| g.names[i].as_str()).collect();
    names.sort_unstable();
    okc(
        format!(
            "{} vertex cover of size {}: [{}]; maximal-matching 2-approximation has size {}",
            if proven {
                "minimum"
            } else {
                "best found (search over budget, not proven minimum)"
            },
            best.len(),
            names.join(", "),
            approx.len()
        ),
        if proven { 0.99 } else { 0.8 },
        "minimum-vertex-cover-exact",
    )
}

// ---------------------------------------------------------------------------
// Set cover: cost-effectiveness greedy next to exact branch and bound for
// small instances.
// ---------------------------------------------------------------------------

fn setcover(payload: &str) -> Answer {
    let f = fields(payload)?;
    let universe = name_list(get(&f, "universe")?)?;
    if universe.is_empty() || universe.len() > 128 {
        return None;
    }
    let element_index: HashMap<&str, usize> = universe
        .iter()
        .enumerate()
        .map(|(i, e)| (e.as_str(), i))
        .collect();
    let mut set_names: Vec<String> = Vec::new();
    let mut set_costs: Vec<f64> = Vec::new();
    let mut set_members: Vec<HashSet<usize>> = Vec::new();
    for part in get(&f, "sets")?.split('|') {
        let (name_part, members) = part.trim().split_once(':')?;
        let (name, cost) = match name_part.trim().split_once('@') {
            Some((name, c)) => (name.trim().to_string(), finite(c)?),
            None => (name_part.trim().to_string(), 1.0),
        };
        if !ident(&name) || cost <= 0.0 || set_names.contains(&name) {
            return None;
        }
        let mut member_set = HashSet::new();
        if members.trim() != "-" && !members.trim().is_empty() {
            for member in members.split(',') {
                member_set.insert(*element_index.get(member.trim())?);
            }
        }
        set_names.push(name);
        set_costs.push(cost);
        set_members.push(member_set);
    }
    if set_names.is_empty() || set_names.len() > 64 {
        return None;
    }
    let covered_by_all: HashSet<usize> = set_members.iter().flatten().copied().collect();
    if covered_by_all.len() != universe.len() {
        let missing: Vec<&str> = universe
            .iter()
            .enumerate()
            .filter(|(i, _)| !covered_by_all.contains(i))
            .map(|(_, e)| e.as_str())
            .collect();
        return ok(
            format!(
                "no set cover exists: element(s) [{}] belong to no set",
                missing.join(", ")
            ),
            "set-cover-greedy-exact",
        );
    }
    // Greedy by cost per newly covered element.
    let mut uncovered: HashSet<usize> = (0..universe.len()).collect();
    let mut greedy: Vec<usize> = Vec::new();
    while !uncovered.is_empty() {
        let mut choice: Option<usize> = None;
        let mut choice_ratio = f64::INFINITY;
        for i in 0..set_names.len() {
            let fresh = set_members[i].intersection(&uncovered).count();
            if fresh == 0 {
                continue;
            }
            let ratio = set_costs[i] / fresh as f64;
            if ratio < choice_ratio - EPS {
                choice_ratio = ratio;
                choice = Some(i);
            }
        }
        let choice = choice.unwrap();
        greedy.push(choice);
        uncovered.retain(|e| !set_members[choice].contains(e));
    }
    let greedy_cost: f64 = greedy.iter().map(|&i| set_costs[i]).sum();

    // Exact branch and bound: branch on the sets covering one uncovered
    // element; bound by current cost + cheapest possible completion rate.
    let min_rate = (0..set_names.len())
        .filter(|&i| !set_members[i].is_empty())
        .map(|i| set_costs[i] / set_members[i].len() as f64)
        .fold(f64::INFINITY, f64::min);
    fn search(
        set_members: &[HashSet<usize>],
        set_costs: &[f64],
        uncovered: &HashSet<usize>,
        current: &mut Vec<usize>,
        current_cost: f64,
        best: &mut (f64, Vec<usize>),
        min_rate: f64,
        nodes: &mut usize,
    ) {
        if uncovered.is_empty() {
            if current_cost < best.0 {
                *best = (current_cost, current.clone());
            }
            return;
        }
        if current_cost + min_rate * uncovered.len() as f64 >= best.0 - EPS {
            return;
        }
        *nodes += 1;
        if *nodes > 2_000_000 {
            return;
        }
        let element = *uncovered.iter().next().unwrap();
        for i in 0..set_members.len() {
            if !set_members[i].contains(&element) {
                continue;
            }
            let next: HashSet<usize> = uncovered
                .iter()
                .copied()
                .filter(|e| !set_members[i].contains(e))
                .collect();
            current.push(i);
            search(
                set_members,
                set_costs,
                &next,
                current,
                current_cost + set_costs[i],
                best,
                min_rate,
                nodes,
            );
            current.pop();
        }
    }
    let mut best = (greedy_cost, greedy.clone());
    let mut nodes = 0usize;
    if set_names.len() <= 34 {
        search(
            &set_members,
            &set_costs,
            &(0..universe.len()).collect(),
            &mut Vec::new(),
            0.0,
            &mut best,
            min_rate,
            &mut nodes,
        );
    }
    let proven = set_names.len() <= 34 && nodes <= 2_000_000;
    let describe = |chosen: &[usize]| -> String {
        chosen
            .iter()
            .map(|&i| set_names[i].as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    okc(
        format!(
            "greedy cover [{}] cost {}; {} [{}] cost {}",
            describe(&greedy),
            fmt(greedy_cost),
            if proven {
                "exact optimum"
            } else {
                "best cover found (exact search skipped/over budget)"
            },
            describe(&best.1),
            fmt(best.0)
        ),
        if proven { 0.99 } else { 0.85 },
        "set-cover-greedy-exact",
    )
}

// ---------------------------------------------------------------------------
// Bellman-Ford (negative weights, reachable negative-cycle detection) and
// Floyd-Warshall all-pairs with path reconstruction.
// ---------------------------------------------------------------------------

fn bellman(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, true, true, true)?;
    let n = g.names.len();
    let source = *g.index.get(get(&f, "source")?.trim())?;
    let target = match get(&f, "target") {
        Some(t) => Some(*g.index.get(t.trim())?),
        None => None,
    };
    let mut dist = vec![f64::INFINITY; n];
    let mut pred = vec![usize::MAX; n];
    dist[source] = 0.0;
    for _ in 0..n.saturating_sub(1) {
        let mut changed = false;
        for &(u, v, w) in &g.edges {
            if dist[u].is_finite() && dist[u] + w < dist[v] - EPS {
                dist[v] = dist[u] + w;
                pred[v] = u;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Any further relaxation means a reachable negative cycle; mark every
    // vertex whose distance is -infinity (on or downstream of the cycle).
    let mut neg_inf = vec![false; n];
    for &(u, v, w) in &g.edges {
        if dist[u].is_finite() && dist[u] + w < dist[v] - EPS {
            neg_inf[v] = true;
        }
    }
    if neg_inf.iter().any(|&x| x) {
        let mut adj = vec![Vec::new(); n];
        for &(u, v, _) in &g.edges {
            adj[u].push(v);
        }
        let mut stack: Vec<usize> = (0..n).filter(|&i| neg_inf[i]).collect();
        while let Some(u) = stack.pop() {
            for &v in &adj[u] {
                if !neg_inf[v] {
                    neg_inf[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    let describe = |i: usize| -> String {
        if neg_inf[i] {
            format!("{}=-inf (negative cycle)", g.names[i])
        } else if dist[i].is_infinite() {
            format!("{}=unreachable", g.names[i])
        } else {
            format!("{}={}", g.names[i], fmt(dist[i]))
        }
    };
    let mut text = format!(
        "shortest distances from {}: {}",
        g.names[source],
        (0..n).map(describe).collect::<Vec<_>>().join(", ")
    );
    if let Some(t) = target {
        if neg_inf[t] {
            text += &format!(
                "; no shortest path to {}: a reachable negative cycle makes it unbounded",
                g.names[t]
            );
        } else if dist[t].is_infinite() {
            text += &format!("; {} is unreachable from {}", g.names[t], g.names[source]);
        } else {
            let mut path = vec![t];
            let mut cur = t;
            while cur != source {
                cur = pred[cur];
                if cur == usize::MAX {
                    break;
                }
                path.push(cur);
            }
            path.reverse();
            text += &format!(
                "; shortest path to {} (distance {}): {}",
                g.names[t],
                fmt(dist[t]),
                path.iter()
                    .map(|&i| g.names[i].as_str())
                    .collect::<Vec<_>>()
                    .join(" -> ")
            );
        }
    }
    ok(text, "bellman-ford-shortest-path")
}

fn floyd(payload: &str) -> Answer {
    let f = fields(payload)?;
    let g = parse_graph(get(&f, "nodes"), get(&f, "edges")?, true, true, true)?;
    let n = g.names.len();
    if n > 128 {
        return None;
    }
    let mut dist = vec![vec![f64::INFINITY; n]; n];
    let mut next = vec![vec![usize::MAX; n]; n];
    for i in 0..n {
        dist[i][i] = 0.0;
        next[i][i] = i;
    }
    for &(u, v, w) in &g.edges {
        if w < dist[u][v] {
            dist[u][v] = w;
            next[u][v] = v;
        }
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                if dist[i][k].is_finite()
                    && dist[k][j].is_finite()
                    && dist[i][k] + dist[k][j] < dist[i][j] - EPS
                {
                    dist[i][j] = dist[i][k] + dist[k][j];
                    next[i][j] = next[i][k];
                }
            }
        }
    }
    let negative_cycle = (0..n).any(|i| dist[i][i] < -EPS);
    let header = format!("      {}", g.names.join("  "));
    let rows: Vec<String> = (0..n)
        .map(|i| {
            format!(
                "{}: {}",
                g.names[i],
                (0..n)
                    .map(|j| {
                        if dist[i][j].is_infinite() {
                            "inf".to_string()
                        } else {
                            fmt(dist[i][j])
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("  ")
            )
        })
        .collect();
    let mut text = format!(
        "all-pairs shortest distances{}:\n{}\n{}",
        if negative_cycle {
            " (warning: a negative cycle exists, some distances are unbounded)"
        } else {
            ""
        },
        header,
        rows.join("\n")
    );
    if let (Some(from), Some(to)) = (get(&f, "from"), get(&f, "to")) {
        let from = *g.index.get(from.trim())?;
        let to = *g.index.get(to.trim())?;
        if dist[from][to].is_infinite() {
            text += &format!("\n{} is unreachable from {}", g.names[to], g.names[from]);
        } else if !negative_cycle {
            let mut path = vec![from];
            let mut cur = from;
            while cur != to {
                cur = next[cur][to];
                if cur == usize::MAX || path.len() > n + 1 {
                    break;
                }
                path.push(cur);
            }
            text += &format!(
                "\nshortest path {} -> {} (distance {}): {}",
                g.names[from],
                g.names[to],
                fmt(dist[from][to]),
                path.iter()
                    .map(|&i| g.names[i].as_str())
                    .collect::<Vec<_>>()
                    .join(" -> ")
            );
        }
    }
    ok(text, "floyd-warshall-all-pairs")
}

// ---------------------------------------------------------------------------
// Civil date helpers (proleptic Gregorian, Howard Hinnant's algorithms).
// ---------------------------------------------------------------------------

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// 0 = Sunday .. 6 = Saturday. 1970-01-01 (day 0) was a Thursday.
fn weekday_from_days(days: i64) -> u32 {
    (days + 4).rem_euclid(7) as u32
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Minutes since the Unix epoch for `YYYY-MM-DD[THH:MM[:SS]]` (naive/UTC).
/// Seconds are returned separately by the caller when they matter; here the
/// value is truncated toward the minute and the second component reported.
fn parse_datetime(s: &str) -> Option<(i64, u32)> {
    let s = s.trim();
    let (date, time) = match s.split_once(['T', ' ']) {
        Some((d, t)) => (d, Some(t)),
        None => (s, None),
    };
    let mut date_parts = date.split('-');
    let year: i64 = date_parts.next()?.parse().ok()?;
    let month: u32 = date_parts.next()?.parse().ok()?;
    let day: u32 = date_parts.next()?.parse().ok()?;
    if date_parts.next().is_some()
        || !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)
    {
        return None;
    }
    let (hour, minute, second) = match time {
        Some(t) => {
            let mut parts = t.split(':');
            let hour: u32 = parts.next()?.parse().ok()?;
            let minute: u32 = parts.next()?.parse().ok()?;
            let second: u32 = match parts.next() {
                Some(s) => s.trim_end_matches('Z').parse().ok()?,
                None => 0,
            };
            if parts.next().is_some() || hour > 23 || minute > 59 || second > 59 {
                return None;
            }
            (hour, minute, second)
        }
        None => (0, 0, 0),
    };
    let days = days_from_civil(year, month, day);
    Some((days * 1440 + hour as i64 * 60 + minute as i64, second))
}

fn format_datetime(minutes: i64, second: u32) -> String {
    let days = minutes.div_euclid(1440);
    let within = minutes.rem_euclid(1440);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{second:02}",
        within / 60,
        within % 60
    )
}

// ---------------------------------------------------------------------------
// Cron next-fire times: 5 fields (minute hour day-of-month month
// day-of-week) with *, lists, ranges, steps, JAN/MON names, and the usual
// Vixie DOM/DOW OR rule when both are restricted. Naive UTC, minute
// resolution, strictly after the given time.
// ---------------------------------------------------------------------------

fn cron_field(src: &str, min: u32, max: u32, names: &[&str]) -> Option<(BTreeSet<u32>, bool)> {
    // Returns (allowed values, was_restricted).
    let src = src.trim();
    if src == "*" || src == "?" {
        return Some(((min..=max).collect(), false));
    }
    let parse_value = |s: &str| -> Option<u32> {
        let s = s.trim();
        if let Ok(v) = s.parse::<u32>() {
            return Some(v);
        }
        let upper = s.to_ascii_uppercase();
        names
            .iter()
            .position(|&name| name == upper)
            .map(|i| min + i as u32)
    };
    let mut values = BTreeSet::new();
    for part in src.split(',') {
        let (range, step) = match part.split_once('/') {
            Some((range, step)) => (range, step.trim().parse::<u32>().ok()?),
            None => (part, 1),
        };
        if step == 0 {
            return None;
        }
        let (lo, hi) = if range.trim() == "*" {
            (min, max)
        } else if let Some((a, b)) = range.split_once('-') {
            (parse_value(a)?, parse_value(b)?)
        } else {
            let v = parse_value(range)?;
            if part.contains('/') {
                (v, max)
            } else {
                (v, v)
            }
        };
        if lo < min || hi > max || lo > hi {
            return None;
        }
        let mut v = lo;
        while v <= hi {
            values.insert(v);
            v += step;
        }
    }
    (!values.is_empty()).then_some((values, true))
}

fn cron(payload: &str) -> Answer {
    let f = fields(payload)?;
    let expr = get(&f, "expr")?.trim();
    let expr_owned;
    let expr = match expr {
        "@hourly" => "0 * * * *",
        "@daily" | "@midnight" => "0 0 * * *",
        "@weekly" => "0 0 * * 0",
        "@monthly" => "0 0 1 * *",
        "@yearly" | "@annually" => "0 0 1 1 *",
        other => {
            expr_owned = other.to_string();
            &expr_owned
        }
    };
    let parts: Vec<&str> = expr.split_whitespace().collect();
    if parts.len() != 5 {
        return None;
    }
    const MONTHS: &[&str] = &[
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ];
    const DAYS: &[&str] = &["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"];
    let (minutes, _) = cron_field(parts[0], 0, 59, &[])?;
    let (hours, _) = cron_field(parts[1], 0, 23, &[])?;
    let (doms, dom_restricted) = cron_field(parts[2], 1, 31, &[])?;
    let (months, _) = cron_field(parts[3], 1, 12, MONTHS)?;
    let (mut dows, dow_restricted) = cron_field(parts[4], 0, 7, DAYS)?;
    if dows.remove(&7) {
        dows.insert(0); // both 0 and 7 are Sunday
    }
    let (after_minutes, _after_seconds) = parse_datetime(get(&f, "after")?)?;
    let count: usize = match get(&f, "count") {
        Some(s) => s.trim().parse().ok()?,
        None => 1,
    };
    if count == 0 || count > 20 {
        return None;
    }
    let matches = |t: i64| -> bool {
        let days = t.div_euclid(1440);
        let within = t.rem_euclid(1440);
        let (_, month, dom) = civil_from_days(days);
        let dow = weekday_from_days(days);
        if !minutes.contains(&((within % 60) as u32))
            || !hours.contains(&((within / 60) as u32))
            || !months.contains(&month)
        {
            return false;
        }
        let dom_ok = doms.contains(&dom);
        let dow_ok = dows.contains(&dow);
        if dom_restricted && dow_restricted {
            dom_ok || dow_ok
        } else {
            dom_ok && dow_ok
        }
    };
    let mut fires: Vec<String> = Vec::new();
    // Strictly after `after`, at minute resolution; search up to ~6 years
    // per requested fire (covers Feb 29 schedules).
    let mut t = after_minutes + 1;
    let deadline = after_minutes + 6 * 366 * 1440 * count as i64;
    while fires.len() < count && t <= deadline {
        if matches(t) {
            fires.push(format_datetime(t, 0));
        }
        t += 1;
    }
    if fires.len() < count {
        return ok(
            format!(
                "cron '{expr}' has no fire time within 6 years after {}",
                get(&f, "after")?.trim()
            ),
            "cron-next-fire",
        );
    }
    ok(
        format!(
            "cron '{expr}' next fire time(s) after {}: {}",
            get(&f, "after")?.trim(),
            fires.join(", ")
        ),
        "cron-next-fire",
    )
}

// ---------------------------------------------------------------------------
// Haversine distance, initial bearing, midpoint; or destination point from
// a start, bearing, and distance.
// ---------------------------------------------------------------------------

fn parse_lat_lon(s: &str) -> Option<(f64, f64)> {
    let (lat, lon) = s.split_once(',')?;
    let lat = finite(lat)?;
    let lon = finite(lon)?;
    ((-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon)).then_some((lat, lon))
}

fn geo(payload: &str) -> Answer {
    let f = fields(payload)?;
    const EARTH_R_KM: f64 = 6371.0088;
    let (lat1, lon1) = parse_lat_lon(get(&f, "from")?)?;
    if let Some(to) = get(&f, "to") {
        let (lat2, lon2) = parse_lat_lon(to)?;
        let phi1 = lat1.to_radians();
        let phi2 = lat2.to_radians();
        let dphi = (lat2 - lat1).to_radians();
        let dlambda = (lon2 - lon1).to_radians();
        let a =
            (dphi / 2.0).sin().powi(2) + phi1.cos() * phi2.cos() * (dlambda / 2.0).sin().powi(2);
        let distance = 2.0 * EARTH_R_KM * a.sqrt().asin();
        let y = dlambda.sin() * phi2.cos();
        let x = phi1.cos() * phi2.sin() - phi1.sin() * phi2.cos() * dlambda.cos();
        let bearing = (y.atan2(x).to_degrees() + 360.0) % 360.0;
        const COMPASS: &[&str] = &[
            "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
            "NW", "NNW",
        ];
        let compass = COMPASS[((bearing / 22.5).round() as usize) % 16];
        // Midpoint.
        let bx = phi2.cos() * dlambda.cos();
        let by = phi2.cos() * dlambda.sin();
        let mid_lat = (phi1.sin() + phi2.sin())
            .atan2(((phi1.cos() + bx).powi(2) + by.powi(2)).sqrt())
            .to_degrees();
        let mid_lon = lon1 + by.atan2(phi1.cos() + bx).to_degrees();
        let mid_lon = ((mid_lon + 540.0) % 360.0) - 180.0;
        return ok(
            format!(
                "distance {} km ({} mi); initial bearing {} degrees ({}); midpoint {},{}",
                fmt(distance),
                fmt(distance * 0.621371),
                fmt(bearing),
                compass,
                fmt(mid_lat),
                fmt(mid_lon)
            ),
            "haversine-bearing",
        );
    }
    // Destination point mode.
    let bearing = finite(get(&f, "bearing")?)?.to_radians();
    let distance = finite(get(&f, "distance_km")?)?;
    if distance < 0.0 {
        return None;
    }
    let delta = distance / EARTH_R_KM;
    let phi1 = lat1.to_radians();
    let lambda1 = lon1.to_radians();
    let phi2 = (phi1.sin() * delta.cos() + phi1.cos() * delta.sin() * bearing.cos()).asin();
    let lambda2 = lambda1
        + (bearing.sin() * delta.sin() * phi1.cos()).atan2(delta.cos() - phi1.sin() * phi2.sin());
    let lat2 = phi2.to_degrees();
    let lon2 = ((lambda2.to_degrees() + 540.0) % 360.0) - 180.0;
    ok(
        format!(
            "destination {} km at bearing {} degrees from {},{}: {},{}",
            fmt(distance),
            fmt(bearing.to_degrees()),
            fmt(lat1),
            fmt(lon1),
            fmt(lat2),
            fmt(lon2)
        ),
        "haversine-bearing",
    )
}

// ---------------------------------------------------------------------------
// RRULE subset expansion: FREQ=DAILY|WEEKLY|MONTHLY|YEARLY, INTERVAL,
// COUNT, UNTIL, BYDAY (incl. ordinal 1MO / -1FR for monthly/yearly),
// BYMONTHDAY (incl. negative), BYMONTH. Rule parts are comma separated in
// the `rule=` field. Occurrences keep the DTSTART time of day.
// ---------------------------------------------------------------------------

fn rrule(payload: &str) -> Answer {
    let f = fields(payload)?;
    let (dtstart_minutes, dtstart_seconds) = parse_datetime(get(&f, "dtstart")?)?;
    let start_days = dtstart_minutes.div_euclid(1440);
    let time_of_day = dtstart_minutes.rem_euclid(1440);
    let (start_year, start_month, start_dom) = civil_from_days(start_days);

    let mut freq: Option<String> = None;
    let mut interval: i64 = 1;
    let mut count: Option<usize> = None;
    let mut until_minutes: Option<i64> = None;
    let mut byday: Vec<(Option<i32>, u32)> = Vec::new(); // (ordinal, weekday 0=Sun)
    let mut bymonthday: Vec<i32> = Vec::new();
    let mut bymonth: Vec<u32> = Vec::new();
    const DAY_NAMES: &[&str] = &["SU", "MO", "TU", "WE", "TH", "FR", "SA"];
    // Rule parts are comma separated, but BYDAY/BYMONTHDAY/BYMONTH values
    // are themselves comma lists (BYDAY=MO,WE): a token without '=' is a
    // continuation of the previous part's list.
    let mut rule_parts: Vec<(String, String)> = Vec::new();
    for part in get(&f, "rule")?.split(',') {
        let part = part.trim();
        match part.split_once('=') {
            Some((key, value)) => {
                rule_parts.push((key.trim().to_ascii_uppercase(), value.trim().to_string()))
            }
            None => {
                let last = rule_parts.last_mut()?;
                if !["BYDAY", "BYMONTHDAY", "BYMONTH"].contains(&last.0.as_str()) {
                    return None;
                }
                last.1.push(',');
                last.1.push_str(part);
            }
        }
    }
    for (key, value) in &rule_parts {
        let value = value.as_str();
        match key.as_str() {
            "FREQ" => freq = Some(value.to_ascii_uppercase()),
            "INTERVAL" => {
                interval = value.parse().ok()?;
                if interval <= 0 {
                    return None;
                }
            }
            "COUNT" => {
                let c: usize = value.parse().ok()?;
                if c == 0 || c > 100 {
                    return None;
                }
                count = Some(c);
            }
            "UNTIL" => {
                let (minutes, _) = parse_datetime(value)?;
                until_minutes = Some(minutes);
            }
            "BYDAY" => {
                for token in value.split([',', '+']) {
                    let token = token.trim().to_ascii_uppercase();
                    if token.len() < 2 {
                        return None;
                    }
                    let (ordinal_part, day_part) = token.split_at(token.len() - 2);
                    let weekday = DAY_NAMES.iter().position(|&d| d == day_part)? as u32;
                    let ordinal = if ordinal_part.is_empty() {
                        None
                    } else {
                        let o: i32 = ordinal_part.parse().ok()?;
                        if o == 0 || o.abs() > 53 {
                            return None;
                        }
                        Some(o)
                    };
                    byday.push((ordinal, weekday));
                }
            }
            "BYMONTHDAY" => {
                for token in value.split([',', '+']) {
                    let d: i32 = token.trim().parse().ok()?;
                    if d == 0 || d.abs() > 31 {
                        return None;
                    }
                    bymonthday.push(d);
                }
            }
            "BYMONTH" => {
                for token in value.split([',', '+']) {
                    let m: u32 = token.trim().parse().ok()?;
                    if !(1..=12).contains(&m) {
                        return None;
                    }
                    bymonth.push(m);
                }
            }
            _ => return None,
        }
    }
    let freq = freq?;
    if !["DAILY", "WEEKLY", "MONTHLY", "YEARLY"].contains(&freq.as_str()) {
        return None;
    }
    let want = count.unwrap_or(10);
    let start_week_monday = start_days - ((weekday_from_days(start_days) + 6) % 7) as i64;

    let day_matches = |days: i64| -> bool {
        let (year, month, dom) = civil_from_days(days);
        let weekday = weekday_from_days(days);
        // Frequency period alignment.
        let period_ok = match freq.as_str() {
            "DAILY" => (days - start_days) % interval == 0,
            "WEEKLY" => {
                let monday = days - ((weekday + 6) % 7) as i64;
                ((monday - start_week_monday) / 7) % interval == 0
            }
            "MONTHLY" => {
                ((year - start_year) * 12 + month as i64 - start_month as i64) % interval == 0
            }
            "YEARLY" => (year - start_year) % interval == 0,
            _ => false,
        };
        if !period_ok {
            return false;
        }
        if !bymonth.is_empty() && !bymonth.contains(&month) {
            return false;
        }
        if freq == "YEARLY" && bymonth.is_empty() && month != start_month {
            return false;
        }
        // Day selection.
        let dim = days_in_month(year, month) as i32;
        let monthday_ok = |list: &[i32]| {
            list.iter().any(|&d| {
                let resolved = if d > 0 { d } else { dim + d + 1 };
                resolved == dom as i32
            })
        };
        let byday_ok = |list: &[(Option<i32>, u32)]| {
            list.iter().any(|&(ordinal, wd)| {
                if wd != weekday {
                    return false;
                }
                match ordinal {
                    None => true,
                    Some(o) if o > 0 => (dom as i32 - 1) / 7 + 1 == o,
                    Some(o) => (dim - dom as i32) / 7 + 1 == -o,
                }
            })
        };
        match freq.as_str() {
            "DAILY" => {
                (bymonthday.is_empty() || monthday_ok(&bymonthday))
                    && (byday.is_empty() || byday_ok(&byday))
            }
            "WEEKLY" => {
                if byday.is_empty() {
                    weekday == weekday_from_days(start_days)
                } else {
                    byday_ok(&byday)
                }
            }
            "MONTHLY" | "YEARLY" => {
                if byday.is_empty() && bymonthday.is_empty() {
                    dom == start_dom
                } else {
                    (bymonthday.is_empty() || monthday_ok(&bymonthday))
                        && (byday.is_empty() || byday_ok(&byday))
                }
            }
            _ => false,
        }
    };

    let mut occurrences: Vec<String> = Vec::new();
    let mut days = start_days;
    let deadline = start_days + 366 * 30; // 30 years of scanning
    while occurrences.len() < want && days <= deadline {
        if day_matches(days) {
            let minutes = days * 1440 + time_of_day;
            if let Some(until) = until_minutes {
                if minutes > until {
                    break;
                }
            }
            occurrences.push(format_datetime(minutes, dtstart_seconds));
        }
        days += 1;
    }
    if occurrences.is_empty() {
        return ok(
            "no occurrences within 30 years of DTSTART under this rule".to_string(),
            "rrule-expansion",
        );
    }
    ok(
        format!(
            "{} occurrence(s): {}",
            occurrences.len(),
            occurrences.join(", ")
        ),
        "rrule-expansion",
    )
}

// ---------------------------------------------------------------------------
// Dispatcher.
// ---------------------------------------------------------------------------

/// Explicit-prefix dispatcher. Every mechanism declines outside its
/// declared structured format; natural-language interpretation stays
/// upstream. Returns (text, confidence, mechanism).
pub fn answer(query: &str) -> Option<(String, f32, &'static str)> {
    if query.len() > MAX_QUERY {
        return None;
    }
    let (prefix, payload) = query.trim().split_once(':')?;
    let payload = payload.trim();
    match prefix.trim().to_ascii_lowercase().as_str() {
        "dung" => dung(payload),
        "agm" => agm(payload),
        "ltl" => ltl(payload),
        "dl" => dl(payload),
        "horn" => horn(payload),
        "twosat" | "2sat" => twosat(payload),
        "maxsat" => maxsat(payload),
        "ilp" => ilp(payload),
        "dsep" => dsep(payload),
        "scm" => scm(payload),
        "nash" => nash(payload),
        "shapley" => shapley(payload),
        "vote" => vote(payload),
        "stable" => stable(payload),
        "vickrey" => vickrey(payload),
        "fair" => fair(payload),
        "dinic" => dinic(payload),
        "hungarian" => hungarian(payload),
        "bipartite" => bipartite(payload),
        "scc" => scc_answer(payload),
        "prim" => prim(payload),
        "centrality" => centrality(payload),
        "community" => community(payload),
        "linkpred" => linkpred(payload),
        "coloring" => coloring(payload),
        "clique" => clique(payload),
        "vertexcover" => vertexcover(payload),
        "setcover" => setcover(payload),
        "bellman" => bellman(payload),
        "floyd" => floyd(payload),
        "cron" => cron(payload),
        "geo" => geo(payload),
        "rrule" => rrule(payload),
        _ => None,
    }
}

pub fn resident_bytes() -> usize {
    8_192 + MECHANISMS.iter().map(|name| name.len() + 16).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(query: &str) -> String {
        answer(query)
            .unwrap_or_else(|| panic!("declined: {query}"))
            .0
    }

    #[test]
    fn dung_grounded_extension() {
        // A unattacked, B attacked by A, C attacked by B (reinstated),
        // D<->E mutual attack stays undecided.
        let t = text("dung: args=A,B,C,D,E; attacks=A>B,B>C,D>E,E>D");
        assert!(t.contains("grounded extension: [A, C]"), "{t}");
        assert!(
            t.contains("rejected (attacked by the extension): [B]"),
            "{t}"
        );
        assert!(t.contains("undecided: [D, E]"), "{t}");
        // Self-attacking argument is undecided, not accepted.
        let t = text("dung: args=A; attacks=A>A");
        assert!(t.contains("grounded extension: []"), "{t}");
        assert!(answer("dung: args=A; attacks=A>Z").is_none());
    }

    #[test]
    fn agm_revision_drops_least_entrenched() {
        // p (10), p->q (5), r (1); revise by !q forces dropping p->q or p;
        // keeping p+r (11) beats keeping p->q+r (6).
        let t = text("agm: beliefs=p@10,(p->q)@5,r@1; revise=!q; query=p");
        assert!(t.contains("revised beliefs: [p, r]"), "{t}");
        assert!(t.contains("dropped for consistency: [(p->q)]"), "{t}");
        assert!(t.contains("query p: entailed"), "{t}");
        // Consistent revision keeps everything.
        let t = text("agm: beliefs=p@1; revise=q; query=p&q");
        assert!(t.contains("dropped for consistency: []"), "{t}");
        assert!(t.contains("query p&q: entailed"), "{t}");
        assert!(answer("agm: beliefs=p@1; revise=p&!p").is_none());
    }

    #[test]
    fn ltl_finite_trace() {
        let t = text("ltl: trace=p|p,q|q; formula=G (p -> F q)");
        assert!(t.contains("holds at position 0"), "{t}");
        let t = text("ltl: trace=p|-|q; formula=p U q");
        assert!(t.contains("violated at position 0"), "{t}");
        let t = text("ltl: trace=p|p|p; formula=X X p");
        assert!(t.contains("holds at position 0"), "{t}");
        assert!(t.contains("truth per position: [T, F, F]"), "{t}");
        // Release: q holds until p releases it.
        let t = text("ltl: trace=q|p,q|-; formula=p R q");
        assert!(t.contains("holds at position 0"), "{t}");
        assert!(answer("ltl: trace=p; formula=G (").is_none());
    }

    #[test]
    fn dl_el_subsumption() {
        let t = text(
            "dl: axioms=Dog<=Animal,Dog<=exists has.Tail,Tail<=BodyPart,exists has.BodyPart<=HasPart; query=Dog<=HasPart",
        );
        assert!(t.contains("holds"), "{t}");
        assert!(t.contains("Animal"), "{t}");
        let t = text("dl: axioms=Dog<=Animal; query=Animal<=Dog");
        assert!(t.contains("does not hold"), "{t}");
        // Conjunction on the left and right.
        let t = text("dl: axioms=A<=B,A<=C; query=A<=B&C");
        assert!(t.contains("holds"), "{t}");
        let t = text("dl: axioms=A&B<=C; query=A<=C");
        assert!(t.contains("does not hold"), "{t}");
        let t = text("dl: axioms=A&B<=C; query=A&B<=C");
        assert!(t.contains("holds"), "{t}");
        // Unsatisfiable left side subsumes everything.
        let t = text("dl: axioms=A<=bottom; query=A<=Anything");
        assert!(t.contains("holds"), "{t}");
        assert!(t.contains("unsatisfiable"), "{t}");
    }

    #[test]
    fn horn_forward_chaining() {
        let t = text("horn: clauses=r:-p,q|p:-|q:-p|s:-r; query=s");
        assert!(t.contains("least model: [p, q, r, s]"), "{t}");
        assert!(t.contains("query s: derived"), "{t}");
        let t = text("horn: clauses=p:-|:-p; query=p");
        assert!(t.contains("inconsistent"), "{t}");
        let t = text("horn: clauses=a:-b|b:-c; query=a");
        assert!(t.contains("not derived"), "{t}");
    }

    #[test]
    fn twosat_satisfiable_and_not() {
        let t = text("twosat: clauses=a|b,!a|b,!b|!a");
        assert!(t.contains("satisfiable:"), "{t}");
        // Verify the returned assignment actually satisfies every clause.
        let get = |name: &str| t.contains(&format!("{name}=true"));
        let (a, b) = (get("a"), get("b"));
        assert!(a || b);
        assert!(!a || b);
        assert!(!b || !a);
        let t = text("twosat: clauses=a,!a");
        assert!(t.contains("unsatisfiable"), "{t}");
        assert!(answer("twosat: clauses=a|b|c").is_none());
    }

    #[test]
    fn maxsat_local_search_finds_optimum() {
        // All satisfiable: a=true, b=false.
        let t = text("maxsat: clauses=3:a|b,2:!b,1:!a|!b");
        assert!(t.contains("all clauses satisfied (optimal)"), "{t}");
        assert!(t.contains("satisfied weight 6 of 6"), "{t}");
        // Unsatisfiable core: best is weight 5 of 6 (drop the weight-1 clause).
        let t = text("maxsat: clauses=5:a,1:!a");
        assert!(t.contains("satisfied weight 5 of 6"), "{t}");
        assert!(t.contains("a=true"), "{t}");
    }

    #[test]
    fn ilp_branch_and_bound() {
        let t = text("ilp: vars=x=0..5,y=0..5; objective=max 3*x+2*y; constraints=x+y<=6,2*x-y>=1");
        assert!(t.contains("optimal objective 17"), "{t}"); // x=5,y=1: 15+2
        assert!(t.contains("x=5"), "{t}");
        let t = text("ilp: vars=x=0..10; objective=min 2*x; constraints=x>=3");
        assert!(t.contains("optimal objective 6"), "{t}");
        let t = text("ilp: vars=x=0..2; objective=max x; constraints=x>=5");
        assert!(t.contains("infeasible"), "{t}");
        assert!(answer("ilp: vars=x=0..2; objective=max z").is_none());
    }

    #[test]
    fn dsep_collider_and_chain() {
        // Chain A->B->C: A and C separated given B, connected given nothing.
        let t = text("dsep: dag=A>B,B>C; x=A; y=C; given=B");
        assert!(t.contains("d-separated"), "{t}");
        let t = text("dsep: dag=A>B,B>C; x=A; y=C; given=-");
        assert!(t.contains("d-connected"), "{t}");
        // Collider A->C<-B: separated given nothing, connected given C.
        let t = text("dsep: dag=A>C,B>C; x=A; y=B; given=-");
        assert!(t.contains("d-separated"), "{t}");
        let t = text("dsep: dag=A>C,B>C; x=A; y=B; given=C");
        assert!(t.contains("d-connected"), "{t}");
        // Fork: separated given the common cause.
        let t = text("dsep: dag=B>A,B>C; x=A; y=C; given=B");
        assert!(t.contains("d-separated"), "{t}");
        assert!(answer("dsep: dag=A>B,B>A; x=A; y=B").is_none());
    }

    #[test]
    fn scm_counterfactual_and_intervention() {
        // Y = 3X + 1 + noise; observed X=2, Y=10 => noise 3.
        // do(X=5) => Y = 16 + 3 = 19.
        let t = text("scm: eq=X=2,Y=3*X+1; observed=X=2,Y=10; do=X=5");
        assert!(t.contains("Y: factual 10 -> counterfactual 19"), "{t}");
        // Plain intervention, noise 0: Z = Y - X = 16 - 5 = 11.
        let t = text("scm: eq=X=2,Y=3*X+1,Z=Y-X; do=X=5");
        assert!(t.contains("Y=16"), "{t}");
        assert!(t.contains("Z=11"), "{t}");
        assert!(answer("scm: eq=X=Y,Y=X; do=X=1").is_none());
    }

    #[test]
    fn nash_pure_and_mixed() {
        // Prisoner's dilemma: unique pure equilibrium (defect, defect).
        let t = text("nash: a=3,0/5,1; b=3,5/0,1; rows=Coop,Defect; cols=Coop,Defect");
        assert!(t.contains("(Defect, Defect) payoffs (1, 1)"), "{t}");
        // Matching pennies: no pure, mixed 1/2 each.
        let t = text("nash: a=1,-1/-1,1; b=-1,1/1,-1");
        assert!(t.contains("pure-strategy Nash equilibria: [none]"), "{t}");
        assert!(t.contains("row mixes R1 with prob 0.5"), "{t}");
        assert!(t.contains("column mixes C1 with prob 0.5"), "{t}");
        // Coordination game: two pure equilibria.
        let t = text("nash: a=2,0/0,1; b=2,0/0,1");
        assert!(t.contains("(R1, C1)"), "{t}");
        assert!(t.contains("(R2, C2)"), "{t}");
    }

    #[test]
    fn shapley_exact_values() {
        // A is a dictator-ish: v(A)=1, v(B)=1, v(AB)=3 => each 1.5.
        let t = text("shapley: players=A,B; values=empty=0,A=1,B=1,A+B=3");
        assert!(t.contains("A=1.5"), "{t}");
        assert!(t.contains("B=1.5"), "{t}");
        // Dummy player C gets 0.
        let t =
            text("shapley: players=A,B,C; values=empty=0,A=1,B=1,C=0,A+B=3,A+C=1,B+C=1,A+B+C=3");
        assert!(t.contains("C=0"), "{t}");
        assert!(t.contains("sum 3"), "{t}");
        assert!(answer("shapley: players=A,B; values=empty=0,A=1").is_none());
    }

    #[test]
    fn voting_methods() {
        // 3x A>B>C, 2x B>C>A, 2x C>B>A: Borda B=9? A:6, B:3+4+2=9, C:0+2+4=6.
        let ballots = "A>B>C,A>B>C,A>B>C,B>C>A,B>C>A,C>B>A,C>B>A";
        let t = text(&format!("vote: ballots={ballots}; method=borda"));
        assert!(t.contains("Borda: winner B"), "{t}");
        // IRV: A=3,B=2,C=2 -> C eliminated (tie, lexicographically last),
        // C's ballots go to B -> B=4 wins.
        let t = text(&format!("vote: ballots={ballots}; method=irv"));
        assert!(t.contains("IRV: winner B"), "{t}");
        // Condorcet: B beats A 4-3, B beats C 5-2.
        let t = text(&format!("vote: ballots={ballots}; method=condorcet"));
        assert!(t.contains("Condorcet: winner B"), "{t}");
        // Cycle: no Condorcet winner.
        let t = text("vote: ballots=A>B>C,B>C>A,C>A>B; method=condorcet");
        assert!(t.contains("no Condorcet winner"), "{t}");
    }

    #[test]
    fn stable_matching_is_stable() {
        let t = text(
            "stable: proposers=A,B,C; receivers=X,Y,Z; proposer_prefs=A:X>Y>Z|B:Y>X>Z|C:X>Y>Z; receiver_prefs=X:B>A>C|Y:A>B>C|Z:C>A>B",
        );
        assert!(t.contains("blocking pairs: 0"), "{t}");
        assert!(t.contains("A-X") || t.contains("A-Y"), "{t}");
        // Classic 2x2: both proposers want X; X prefers B.
        let t = text(
            "stable: proposers=A,B; receivers=X,Y; proposer_prefs=A:X>Y|B:X>Y; receiver_prefs=X:B>A|Y:A>B",
        );
        assert!(t.contains("A-Y"), "{t}");
        assert!(t.contains("B-X"), "{t}");
    }

    #[test]
    fn vickrey_second_price() {
        let t = text("vickrey: bids=Alice=100,Bob=80,Carol=90");
        assert!(t.contains("winner Alice pays 90"), "{t}");
        let t = text("vickrey: bids=Alice=100; reserve=50");
        assert!(t.contains("winner Alice pays 50"), "{t}");
        let t = text("vickrey: bids=Alice=40,Bob=30; reserve=50");
        assert!(t.contains("no sale"), "{t}");
    }

    #[test]
    fn fair_division_adjusted_winner() {
        // A values X=60,Y=40; B values X=40,Y=60: clean split, 60 each.
        let t = text("fair: agents=A,B; goods=X,Y; values=A:X=60,Y=40|B:X=40,Y=60");
        assert!(t.contains("A gets [X]"), "{t}");
        assert!(t.contains("values it at 60"), "{t}");
        assert!(t.contains("envy-free: true"), "{t}");
        // Contested good must be split to equalize.
        let t = text("fair: agents=A,B; goods=X,Y,Z; values=A:X=50,Y=30,Z=20|B:X=40,Y=40,Z=20");
        assert!(t.contains("envy-free: true"), "{t}");
        // Both bundles valued equally (equitable): extract the two values.
        let values: Vec<f64> = t
            .split("values it at ")
            .skip(1)
            .map(|s| s.split(' ').next().unwrap().parse().unwrap())
            .collect();
        assert_eq!(values.len(), 2);
        assert!((values[0] - values[1]).abs() < 1e-6, "{t}");
    }

    #[test]
    fn dinic_max_flow_min_cut() {
        // Classic CLRS-ish network: max flow 5.
        let t = text("dinic: source=s; sink=t; edges=s>a:3,s>b:2,a>b:1,a>t:2,b>t:3");
        assert!(t.contains("max flow 5"), "{t}");
        assert!(t.contains("min-cut source side: [s]"), "{t}");
        let t = text("dinic: source=A; sink=C; edges=A>B:10,B>C:4,A>C:3");
        assert!(t.contains("max flow 7"), "{t}");
        assert!(answer("dinic: source=A; sink=A; edges=A>B:1").is_none());
    }

    #[test]
    fn hungarian_assignment() {
        let t = text("hungarian: cost=1,2,3/2,4,6/3,6,9");
        assert!(t.contains("total 10"), "{t}"); // R1->C3, R2->C2, R3->C1 = 3+4+3
    }

    #[test]
    fn hungarian_profit_and_rectangular() {
        let t = text("hungarian: profit=10,1/1,10");
        assert!(t.contains("total 20"), "{t}");
        let t = text("hungarian: cost=5,1,4/2,3,6; rows=A,B; cols=X,Y,Z");
        assert!(t.contains("total 3"), "{t}"); // A->Y (1), B->X (2)
        assert!(t.contains("A->Y"), "{t}");
    }

    #[test]
    fn bipartite_matching_and_cover() {
        let t = text("bipartite: left=A,B,C; right=X,Y,Z; edges=A-X,A-Y,B-X,C-Y,C-Z");
        assert!(t.contains("maximum matching of size 3"), "{t}");
        // Path A-X, B-X, B-Y: matching 2, cover 2.
        let t = text("bipartite: left=A,B; right=X,Y; edges=A-X,B-X,B-Y");
        assert!(t.contains("maximum matching of size 2"), "{t}");
        let cover = t.split("minimum vertex cover (Koenig): [").nth(1).unwrap();
        assert_eq!(cover.trim_end_matches(']').split(", ").count(), 2, "{t}");
    }

    #[test]
    fn scc_components() {
        let t = text("scc: edges=A>B,B>A,B>C,C>D,D>C,D>E");
        assert!(
            t.contains("3 strongly connected component(s) (2 nontrivial)"),
            "{t}"
        );
        assert!(t.contains("{A, B} -> {C, D} -> {E}"), "{t}");
    }

    #[test]
    fn prim_mst() {
        let t = text("prim: edges=A-B:1,B-C:2,A-C:4,C-D:1,B-D:5");
        assert!(t.contains("minimum spanning tree: total weight 4"), "{t}");
        let t = text("prim: nodes=A,B,C; edges=A-B:2");
        assert!(t.contains("forest"), "{t}");
        assert!(t.contains("components 2"), "{t}");
    }

    #[test]
    fn centrality_path_graph() {
        // Undirected path A-B-C-D-E: C betweenness 4 (pairs A-D,A-E,B-D,B-E),
        // closeness of C = 4/(1+1+2+2)=2/3.
        let t = text("centrality: edges=A-B,B-C,C-D,D-E; undirected=true");
        assert!(t.contains("C: betweenness 4"), "{t}");
        assert!(t.contains("closeness 0.666667"), "{t}");
        // Directed star: center betweenness counts ordered pairs through it.
        let t = text("centrality: edges=A>B,B>C,B>D");
        assert!(t.contains("B: betweenness 2"), "{t}");
    }

    #[test]
    fn community_two_triangles() {
        let t = text("community: edges=A-B:2,B-C:2,A-C:2,D-E:2,E-F:2,D-F:2,C-D:1");
        assert!(t.contains("{A, B, C}"), "{t}");
        assert!(t.contains("{D, E, F}"), "{t}");
    }

    #[test]
    fn link_prediction_scores() {
        // Square A-B, B-C, C-D, D-A plus diagonal B-D: A-C share B,D.
        let t = text("linkpred: edges=A-B,B-C,C-D,D-A,B-D; pairs=A-C");
        assert!(t.contains("A-C: common neighbors 2"), "{t}");
        assert!(t.contains("Jaccard 1"), "{t}");
        let t = text("linkpred: edges=A-B,B-C");
        assert!(t.contains("A-C: common neighbors 1"), "{t}");
    }

    #[test]
    fn coloring_chromatic_number() {
        // Odd cycle needs 3.
        let t = text("coloring: edges=A-B,B-C,C-D,D-E,E-A");
        assert!(t.contains("chromatic number: 3"), "{t}");
        // Petersen graph needs 3.
        let t = text("coloring: edges=A-B,B-C,C-D,D-E,E-A,A-F,B-G,C-H,D-I,E-J,F-H,H-J,J-G,G-I,I-F");
        assert!(t.contains("chromatic number: 3"), "{t}");
        // K4 needs 4; bipartite needs 2.
        let t = text("coloring: edges=A-B,A-C,A-D,B-C,B-D,C-D");
        assert!(t.contains("chromatic number: 4"), "{t}");
        let t = text("coloring: edges=A-B,B-C,C-D");
        assert!(t.contains("chromatic number: 2"), "{t}");
    }

    #[test]
    fn clique_and_vertex_cover() {
        let t = text("clique: edges=A-B,B-C,A-C,C-D,D-E,C-E,B-D");
        assert!(t.contains("maximum clique of size 3"), "{t}");
        // Path A-B-C-D: min vertex cover {B,C} size 2.
        let t = text("vertexcover: edges=A-B,B-C,C-D");
        assert!(t.contains("minimum vertex cover of size 2"), "{t}");
        // Star: center alone covers.
        let t = text("vertexcover: edges=A-B,A-C,A-D");
        assert!(t.contains("minimum vertex cover of size 1: [A]"), "{t}");
    }

    #[test]
    fn set_cover_greedy_vs_exact() {
        let t = text("setcover: universe=a,b,c,d; sets=S1:a,b|S2:c,d|S3:a,c");
        assert!(t.contains("exact optimum [S1, S2] cost 2"), "{t}");
        let t = text("setcover: universe=a,b; sets=S1:a");
        assert!(t.contains("no set cover exists"), "{t}");
        // Weighted: one expensive set vs two cheap.
        let t = text("setcover: universe=a,b; sets=Big@5:a,b|S1@2:a|S2@2:b");
        assert!(t.contains("cost 4"), "{t}");
    }

    #[test]
    fn bellman_ford_negative_edges_and_cycle() {
        let t = text("bellman: source=A; target=D; edges=A>B:1,B>C:-2,C>D:1,A>D:5");
        assert!(t.contains("D=0"), "{t}");
        assert!(
            t.contains("shortest path to D (distance 0): A -> B -> C -> D"),
            "{t}"
        );
        let t = text("bellman: source=A; target=C; edges=A>B:1,B>C:-2,C>B:1");
        assert!(t.contains("negative cycle"), "{t}");
        let t = text("bellman: source=A; edges=A>B:1; nodes=A,B,Z");
        assert!(t.contains("Z=unreachable"), "{t}");
    }

    #[test]
    fn floyd_all_pairs() {
        let t = text("floyd: edges=A>B:3,B>C:1,A>C:10; from=A; to=C");
        assert!(
            t.contains("shortest path A -> C (distance 4): A -> B -> C"),
            "{t}"
        );
        let t = text("floyd: edges=A>B:1,B>A:-3");
        assert!(t.contains("negative cycle"), "{t}");
    }

    #[test]
    fn cron_next_fire() {
        // 2026-12-18 is a Friday; every 15 min 9-17 Mon-Fri.
        let t = text("cron: expr=*/15 9-17 * * 1-5; after=2026-12-18T21:43:00; count=2");
        assert!(t.contains("2026-12-21T09:00:00"), "{t}"); // Monday
        assert!(t.contains("2026-12-21T09:15:00"), "{t}");
        // Leap day.
        let t = text("cron: expr=0 0 29 2 *; after=2027-01-01T00:00:00");
        assert!(t.contains("2028-02-29T00:00:00"), "{t}");
        // DOM/DOW OR rule: 1st of month OR Monday.
        let t = text("cron: expr=0 12 1 * 1; after=2026-12-18T00:00:00");
        assert!(t.contains("2026-12-21T12:00:00"), "{t}");
        // Names and alias.
        let t = text("cron: expr=30 8 * JAN MON; after=2026-12-18T00:00:00");
        assert!(t.contains("2027-01-04T08:30:00"), "{t}");
        let t = text("cron: expr=@daily; after=2026-12-18T21:43:00");
        assert!(t.contains("2026-12-19T00:00:00"), "{t}");
        assert!(answer("cron: expr=99 * * * *; after=2026-12-18T00:00:00").is_none());
    }

    #[test]
    fn geo_haversine_bearing_destination() {
        // Portland (45.5152,-122.6784) to Seattle (47.6062,-122.3321):
        // about 234 km, bearing roughly north.
        let t = text("geo: from=45.5152,-122.6784; to=47.6062,-122.3321");
        let distance: f64 = t
            .split("distance ")
            .nth(1)
            .unwrap()
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!((distance - 234.0).abs() < 3.0, "{t}");
        assert!(t.contains("(N)"), "{t}");
        // One degree of longitude on the equator is ~111.195 km east.
        let t = text("geo: from=0,0; to=0,1");
        assert!(t.contains("distance 111.195"), "{t}");
        assert!(t.contains("initial bearing 90 degrees (E)"), "{t}");
        // Destination: 111.195 km east of origin lands near (0, 1).
        let t = text("geo: from=0,0; bearing=90; distance_km=111.195");
        assert!(t.contains(": 0,1") || t.contains(": 0,0.999"), "{t}");
        assert!(answer("geo: from=91,0; to=0,0").is_none());
    }

    #[test]
    fn rrule_expansion() {
        // 2026-01-05 is a Monday. Every other week Mon+Wed, 6 occurrences.
        let t = text(
            "rrule: dtstart=2026-01-05T09:00:00; rule=FREQ=WEEKLY,INTERVAL=2,BYDAY=MO,WE,COUNT=6",
        );
        assert!(t.contains("2026-01-05T09:00:00"), "{t}");
        assert!(t.contains("2026-01-07T09:00:00"), "{t}");
        assert!(t.contains("2026-01-19T09:00:00"), "{t}");
        assert!(t.contains("2026-02-04T09:00:00"), "{t}");
        // Monthly on the last Friday.
        let t = text("rrule: dtstart=2026-01-30T12:00:00; rule=FREQ=MONTHLY,BYDAY=-1FR,COUNT=3");
        assert!(t.contains("2026-01-30T12:00:00"), "{t}");
        assert!(t.contains("2026-02-27T12:00:00"), "{t}");
        assert!(t.contains("2026-03-27T12:00:00"), "{t}");
        // Daily with UNTIL.
        let t =
            text("rrule: dtstart=2026-12-18T08:00:00; rule=FREQ=DAILY,INTERVAL=3,UNTIL=2026-12-25");
        assert!(t.contains("3 occurrence(s)"), "{t}");
        // Yearly Feb 29 only fires in leap years.
        let t = text("rrule: dtstart=2028-02-29T00:00:00; rule=FREQ=YEARLY,COUNT=2");
        assert!(t.contains("2032-02-29T00:00:00"), "{t}");
        assert!(answer("rrule: dtstart=2026-01-01; rule=FREQ=HOURLY").is_none());
    }

    #[test]
    fn dispatcher_declines_unknown_and_malformed() {
        assert!(answer("what is the weather").is_none());
        assert!(answer("dung: nonsense").is_none());
        assert!(answer("").is_none());
        let (_, confidence, mechanism) = answer("vickrey: bids=A=1").unwrap();
        assert_eq!(mechanism, "vickrey-auction");
        assert!(confidence > 0.9);
        assert!(resident_bytes() > 0 && resident_bytes() < 64 * 1024);
        assert_eq!(MECHANISMS.len(), 33);
    }

    #[test]
    fn extra_edge_cases() {
        // 2-SAT assignment is forced: a=false, b=true.
        let t = text("twosat: clauses=a|b,!a|b,!b|!a");
        assert!(t.contains("a=false"), "{t}");
        assert!(t.contains("b=true"), "{t}");
        // Conditioning on a collider's descendant also opens the path.
        let t = text("dsep: dag=A>C,B>C,C>D; x=A; y=B; given=D");
        assert!(t.contains("d-connected"), "{t}");
        // DL: complex existential filler and query.
        let t = text("dl: axioms=A<=exists r.B,B<=C; query=A<=exists r.C");
        assert!(t.contains("holds"), "{t}");
        // AGM query can be undecided.
        let t = text("agm: beliefs=p@1; revise=q; query=r");
        assert!(t.contains("query r: undecided"), "{t}");
        // ILP equality constraint.
        let t = text("ilp: vars=x=0..9,y=0..9; objective=max x; constraints=x+y=7,y>=2");
        assert!(t.contains("optimal objective 5"), "{t}");
        // Shapley majority game: symmetry gives 1/3 each.
        let t =
            text("shapley: players=A,B,C; values=empty=0,A=0,B=0,C=0,A+B=1,A+C=1,B+C=1,A+B+C=1");
        assert!(t.contains("A=0.333333"), "{t}");
        // Vickrey tie pays the tied bid.
        let t = text("vickrey: bids=A=100,B=100");
        assert!(t.contains("winner A pays 100"), "{t}");
        // Stable matching with unequal sides leaves a proposer unmatched.
        let t = text(
            "stable: proposers=A,B; receivers=X; proposer_prefs=A:X|B:X; receiver_prefs=X:A>B",
        );
        assert!(t.contains("A-X"), "{t}");
        assert!(t.contains("B-unmatched"), "{t}");
        assert!(t.contains("blocking pairs: 0"), "{t}");
        // Dinic with parallel edges.
        let t = text("dinic: source=A; sink=B; edges=A>B:3,A>B:4");
        assert!(t.contains("max flow 7"), "{t}");
        // Set cover where greedy is suboptimal: greedy 3, exact 2.
        let t = text("setcover: universe=a,b,c,d,e,f; sets=S1:a,b,c,d|S2:a,b,e|S3:c,d,f");
        assert!(t.contains("greedy cover [S1"), "{t}");
        assert!(t.contains("cost 3"), "{t}");
        assert!(
            t.contains("exact optimum [S2, S3] cost 2")
                || t.contains("exact optimum [S3, S2] cost 2"),
            "{t}"
        );
        // Vertex-cover approximation can be twice the optimum (star).
        let t = text("vertexcover: edges=A-B,A-C,A-D");
        assert!(t.contains("2-approximation has size 2"), "{t}");
        // Cron: 7 is Sunday; step ranges.
        let t = text("cron: expr=0 9 * * 7; after=2026-12-18T00:00:00");
        assert!(t.contains("2026-12-20T09:00:00"), "{t}");
        let t = text("cron: expr=0 9-17/4 * * *; after=2026-12-18T10:00:00");
        assert!(t.contains("2026-12-18T13:00:00"), "{t}");
        // RRULE monthly last day, yearly by month.
        let t = text("rrule: dtstart=2026-01-31T00:00:00; rule=FREQ=MONTHLY,BYMONTHDAY=-1,COUNT=3");
        assert!(t.contains("2026-02-28"), "{t}");
        assert!(t.contains("2026-03-31"), "{t}");
        let t = text("rrule: dtstart=2026-06-15T00:00:00; rule=FREQ=YEARLY,BYMONTH=1,6,COUNT=3");
        assert!(t.contains("2027-01-15"), "{t}");
        assert!(t.contains("2027-06-15"), "{t}");
        // Antipodal distance is half the circumference.
        let t = text("geo: from=0,0; to=0,180");
        assert!(t.contains("distance 20015"), "{t}");
        // Adjusted winner stays envy-free and equitable on random values.
        let mut rng = Rng::new(42);
        for _ in 0..25 {
            let vals: Vec<Vec<u64>> = (0..2)
                .map(|_| (0..5).map(|_| rng.below(50) as u64 + 1).collect())
                .collect();
            let goods = ["G1", "G2", "G3", "G4", "G5"];
            let side = |agent: usize| {
                goods
                    .iter()
                    .zip(&vals[agent])
                    .map(|(g, v)| format!("{g}={v}"))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let t = text(&format!(
                "fair: agents=A,B; goods={}; values=A:{}|B:{}",
                goods.join(","),
                side(0),
                side(1)
            ));
            assert!(t.contains("envy-free: true"), "{t}");
            let values: Vec<f64> = t
                .split("values it at ")
                .skip(1)
                .map(|s| s.split(' ').next().unwrap().parse().unwrap())
                .collect();
            assert!((values[0] - values[1]).abs() < 1e-4, "{t}");
        }
    }
}
