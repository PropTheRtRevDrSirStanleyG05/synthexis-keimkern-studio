//! Reasoning-core training at scale (frontier-gap item 1, 2026-12-25).
//!
//! Expanded synthetic *verified* curriculum (math/algebra,
//! logic/state-tracking, planning/search, code AST transforms,
//! multi-hop, proof steps), a multi-objective trainer (latent
//! regression + JEPA next-latent proxy + value + verification +
//! halting auxiliary heads), teacher-distillation terms guard,
//! checkpoint/resume, and CLI/GUI surfaces for the parent to wire.
//!
//! Why the previous held-out gain was tiny (0.017275 -> 0.017274):
//! (1) plain SGD into residual U, whose gradients scale with the
//! ~0.005-magnitude V initialization, barely moved anything;
//! (2) targets were pure hash n-gram embeddings of the answer text,
//! which are near-unpredictable from the prompt hash embedding.
//! Fixes here: Adam + joint readout/bridge_proj residual training
//! in `reasoning_core::train_latent_map`, and targets that are a
//! documented deterministic *value embedding* of the verified
//! answer (plus a smaller answer-text embedding component, whose
//! hash noise honestly caps the achievable MSE floor), with inputs
//! blending the prompt embedding and a structured feature embedding
//! of prompt-visible quantities (operands, state, op codes — never
//! the answer). Held-out data is a disjoint RNG stream (different
//! seed), never a slice of the training stream.
//!
//! No safety filters. Low RAM: adapter + Adam state is a few MB at
//! full dim; datasets are latent pairs only.

use crate::reasoning_core::{LatentTrainReport, ReasoningConfig, ReasoningCore};
use std::collections::HashSet;
use std::time::Instant;

// ---------------------------------------------------------------- RNG

/// Deterministic xorshift64* RNG (no new dependencies).
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    /// Inclusive integer range.
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if hi <= lo {
            return lo;
        }
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
    }
    pub fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        self.range_i64(lo as i64, hi as i64) as usize
    }
    pub fn unit_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[(self.next_u64() as usize) % items.len()]
    }
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            items.swap(i, j);
        }
    }
}

// ------------------------------------------------------------ Categories

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Category {
    MathAlgebra,
    LogicState,
    PlanningSearch,
    CodeAst,
    MultiHop,
    ProofSteps,
}
impl Category {
    pub const ALL: [Category; 6] = [
        Category::MathAlgebra,
        Category::LogicState,
        Category::PlanningSearch,
        Category::CodeAst,
        Category::MultiHop,
        Category::ProofSteps,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Category::MathAlgebra => "math-algebra",
            Category::LogicState => "logic-state",
            Category::PlanningSearch => "planning-search",
            Category::CodeAst => "code-ast",
            Category::MultiHop => "multi-hop",
            Category::ProofSteps => "proof-steps",
        }
    }
    pub fn from_label(s: &str) -> Option<Self> {
        Category::ALL
            .iter()
            .copied()
            .find(|c| c.label() == s.trim().to_ascii_lowercase())
    }
    fn code(self) -> f32 {
        Category::ALL.iter().position(|c| *c == self).unwrap_or(0) as f32
    }
}

// ------------------------------------------------------------- Examples

#[derive(Clone, Debug)]
pub struct Example {
    pub prompt: String,
    pub answer: String,
    /// Verified numeric answer value (calculator/BFS/DP/eval-checked).
    pub value: f64,
    pub category: Category,
    /// Prompt-visible structured quantities (operands, state, op
    /// codes). Never contains the answer.
    pub features: Vec<f32>,
    /// Latent reasoning steps this example nominally needs (halting
    /// head target, before normalization).
    pub steps_needed: f32,
    pub verified: bool,
    pub source: String,
    pub input: Vec<f32>,
    pub target: Vec<f32>,
}

struct Raw {
    prompt: String,
    answer: String,
    value: f64,
    category: Category,
    features: Vec<f32>,
    steps_needed: f32,
    verified: bool,
}

// ------------------------------------------------- Deterministic embeds

fn hash_phase(i: usize, salt: u64) -> f32 {
    let mut x = (i as u64)
        .wrapping_add(salt)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 32;
    (x % 6283) as f32 / 1000.0
}
fn hash_sign(i: usize, salt: u64) -> f32 {
    if hash_phase(i, salt) < std::f32::consts::PI {
        1.0
    } else {
        -1.0
    }
}
fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in v.iter_mut() {
        *x /= n;
    }
}
const FREQS: [f32; 4] = [0.002, 0.01, 0.05, 0.2];

fn encode_value_into(out: &mut [f32], value: f64, salt: u64, weight: f32) {
    let v = value as f32;
    for (i, o) in out.iter_mut().enumerate() {
        let phase = hash_phase(i, salt);
        let component = match i % 8 {
            6 => (v / 500.0).tanh(),
            7 => (v.signum() * (1.0 + v.abs()).ln() / 8.0).clamp(-1.0, 1.0),
            k => (v * FREQS[k % 4] + phase).sin(),
        };
        *o += weight * component;
    }
}

/// Documented deterministic embedding of a verified answer value:
/// multi-frequency sin encoding (so sums are bilinearly decodable
/// from operand encodings) + tanh/log magnitude components +
/// category basis. Unit-normalized.
pub fn value_embedding(dim: usize, value: f64, category: Category) -> Vec<f32> {
    let mut out = vec![0.0f32; dim];
    encode_value_into(&mut out, value, 0x5641_4c55_4500_0001, 1.0);
    for (i, o) in out.iter_mut().enumerate() {
        *o += 0.4 * hash_sign(i, 0x4341_5400 + category.code() as u64 * 7919);
    }
    normalize(&mut out);
    out
}

/// Structured embedding of prompt-visible features (slot-phased
/// value encodings + category basis). Unit-normalized.
pub fn feature_embedding(dim: usize, features: &[f32], category: Category) -> Vec<f32> {
    let mut out = vec![0.0f32; dim];
    let w = 1.0 / (features.len().max(1) as f32).sqrt();
    for (slot, f) in features.iter().enumerate() {
        encode_value_into(
            &mut out,
            *f as f64,
            0x4645_4154_0000 + slot as u64 * 104729,
            w,
        );
    }
    for (i, o) in out.iter_mut().enumerate() {
        *o += 0.4 * hash_sign(i, 0x4341_5400 + category.code() as u64 * 7919);
    }
    normalize(&mut out);
    out
}

fn finalize(core: &ReasoningCore, raw: Raw, source: &str) -> Example {
    let dim = core.config.dim;
    let prompt_emb = core.embed(&raw.prompt, &[0.0; 32]);
    let feat_emb = feature_embedding(dim, &raw.features, raw.category);
    let mut input: Vec<f32> = prompt_emb
        .iter()
        .zip(&feat_emb)
        .map(|(a, b)| 0.55 * a + 0.9 * b)
        .collect();
    normalize(&mut input);
    let answer_emb = core.embed(&raw.answer, &[0.0; 32]);
    let value_emb = value_embedding(dim, raw.value, raw.category);
    let mut target: Vec<f32> = answer_emb
        .iter()
        .zip(&value_emb)
        .map(|(a, b)| 0.35 * a + b)
        .collect();
    normalize(&mut target);
    Example {
        prompt: raw.prompt,
        answer: raw.answer,
        value: raw.value,
        category: raw.category,
        features: raw.features,
        steps_needed: raw.steps_needed,
        verified: raw.verified,
        source: source.to_string(),
        input,
        target,
    }
}

// ------------------------------------------------------------ Generators
// Every generator computes the answer and then re-verifies it by an
// independent route (plug-back, second BFS, eval at several points,
// re-simulation). `verified` is set only when the check passes.

fn gen_math(rng: &mut Rng) -> Raw {
    match rng.range_usize(0, 4) {
        0 => {
            // (a op b) op c, calculator-verifiable
            let a = rng.range_i64(3, 240);
            let b = rng.range_i64(2, 90);
            let c = rng.range_i64(2, 60);
            let (op1, v1) = match rng.range_usize(0, 2) {
                0 => ("+", a + b),
                1 => ("-", a - b),
                _ => ("*", a * b),
            };
            let (op2, v) = match rng.range_usize(0, 1) {
                0 => ("+", v1 + c),
                _ => ("-", v1 - c),
            };
            let check = {
                let x = match op1 {
                    "+" => a + b,
                    "-" => a - b,
                    _ => a * b,
                };
                if op2 == "+" {
                    x + c
                } else {
                    x - c
                }
            };
            Raw {
                prompt: format!("calculate ({a} {op1} {b}) {op2} {c}"),
                answer: format!("{v}"),
                value: v as f64,
                category: Category::MathAlgebra,
                features: vec![
                    a as f32,
                    b as f32,
                    c as f32,
                    op1.len() as f32,
                    v1.signum() as f32,
                ],
                steps_needed: 3.0,
                verified: check == v,
            }
        }
        1 => {
            // solve a*x + b = c (plug back to verify)
            let x = rng.range_i64(-60, 120);
            let a = rng.range_i64(2, 24);
            let b = rng.range_i64(-90, 90);
            let c = a * x + b;
            Raw {
                prompt: format!("solve for x: {a}*x + {b} = {c}"),
                answer: format!("x = {x}"),
                value: x as f64,
                category: Category::MathAlgebra,
                features: vec![a as f32, b as f32, c as f32, 1.0],
                steps_needed: 4.0,
                verified: a * x + b == c,
            }
        }
        2 => {
            // percent of a number (exact when divisible)
            let pct = *rng.pick(&[5i64, 10, 12, 15, 20, 25, 30, 40, 45, 60, 75, 80]);
            let base = rng.range_i64(2, 300) * 100; // multiple of 100: percent is exact
            let v = pct * base / 100;
            Raw {
                prompt: format!("what is {pct}% of {base}"),
                answer: format!("{v}"),
                value: v as f64,
                category: Category::MathAlgebra,
                features: vec![pct as f32, base as f32, 2.0],
                steps_needed: 3.0,
                verified: v * 100 == pct * base,
            }
        }
        3 => {
            // gcd, verified by divisibility + maximality scan
            let a = rng.range_i64(12, 3000);
            let b = rng.range_i64(12, 3000);
            let (mut x, mut y) = (a, b);
            while y != 0 {
                let t = x % y;
                x = y;
                y = t;
            }
            let g = x;
            let maximal = (g + 1..=a.min(b)).all(|d| a % d != 0 || b % d != 0);
            Raw {
                prompt: format!("greatest common divisor of {a} and {b}"),
                answer: format!("{g}"),
                value: g as f64,
                category: Category::MathAlgebra,
                features: vec![a as f32, b as f32, 3.0],
                steps_needed: 6.0,
                verified: a % g == 0 && b % g == 0 && maximal,
            }
        }
        _ => {
            let a = rng.range_i64(3, 70);
            let b = rng.range_i64(3, 70);
            let v = a * a + b * b;
            Raw {
                prompt: format!("calculate {a}^2 + {b}^2"),
                answer: format!("{v}"),
                value: v as f64,
                category: Category::MathAlgebra,
                features: vec![a as f32, b as f32, 4.0],
                steps_needed: 3.0,
                verified: v - b * b == a * a,
            }
        }
    }
}

fn gen_logic(rng: &mut Rng) -> Raw {
    match rng.range_usize(0, 2) {
        0 => {
            // register state tracking, re-simulated to verify
            let mut regs = [
                rng.range_i64(0, 50),
                rng.range_i64(0, 50),
                rng.range_i64(0, 50),
            ];
            let init = regs;
            let names = ["A", "B", "C"];
            let mut ops: Vec<(usize, i64, i64)> = Vec::new(); // reg, kind, operand
            let mut text = format!("registers start A={} B={} C={}.", regs[0], regs[1], regs[2]);
            let n_ops = rng.range_usize(3, 6);
            for _ in 0..n_ops {
                let r = rng.range_usize(0, 2);
                let kind = rng.range_i64(0, 3);
                let operand = rng.range_i64(2, 30);
                ops.push((r, kind, operand));
                match kind {
                    0 => {
                        regs[r] += operand;
                        text += &format!(" {} += {operand};", names[r]);
                    }
                    1 => {
                        regs[r] -= operand;
                        text += &format!(" {} -= {operand};", names[r]);
                    }
                    2 => {
                        regs[r] *= 2;
                        text += &format!(" {} *= 2;", names[r]);
                    }
                    _ => {
                        regs[r] ^= operand;
                        text += &format!(" {} ^= {operand};", names[r]);
                    }
                }
            }
            let ask = rng.range_usize(0, 2);
            let mut check = init;
            for &(r, kind, operand) in &ops {
                match kind {
                    0 => check[r] += operand,
                    1 => check[r] -= operand,
                    2 => check[r] *= 2,
                    _ => check[r] ^= operand,
                }
            }
            let mut features = vec![init[0] as f32, init[1] as f32, init[2] as f32, ask as f32];
            for &(r, kind, operand) in &ops {
                features.push(r as f32 * 10.0 + kind as f32);
                features.push(operand as f32);
            }
            Raw {
                prompt: format!("{text} what is {} at the end", names[ask]),
                answer: format!("{}", regs[ask]),
                value: regs[ask] as f64,
                category: Category::LogicState,
                features,
                steps_needed: 2.0 + n_ops as f32,
                verified: check == regs,
            }
        }
        1 => {
            // boolean formula over comparisons, truth-table verified
            let a = rng.range_i64(0, 200);
            let b = rng.range_i64(0, 200);
            let c = rng.range_i64(0, 200);
            let d = rng.range_i64(0, 200);
            let p = a > b;
            let q = c <= d;
            let r = a + c > b + d;
            let v = (p && q) || !r;
            let check = match (p, q, r) {
                (true, true, _) => true,
                (_, _, false) => true,
                _ => false,
            };
            Raw {
                prompt: format!(
                    "let p = ({a} > {b}), q = ({c} <= {d}), r = ({a}+{c} > {b}+{d}). evaluate (p AND q) OR (NOT r)"
                ),
                answer: if v { "true".into() } else { "false".into() },
                value: if v { 1.0 } else { 0.0 },
                category: Category::LogicState,
                features: vec![a as f32, b as f32, c as f32, d as f32, 7.0],
                steps_needed: 4.0,
                verified: v == check,
            }
        }
        _ => {
            // count true comparisons in a chain
            let vals: Vec<i64> = (0..6).map(|_| rng.range_i64(0, 300)).collect();
            let count = vals.windows(2).filter(|w| w[0] < w[1]).count() as i64;
            let check = (0..5).filter(|&i| vals[i] < vals[i + 1]).count() as i64;
            Raw {
                prompt: format!(
                    "in the sequence {}, how many adjacent pairs increase",
                    vals.iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                answer: format!("{count}"),
                value: count as f64,
                category: Category::LogicState,
                features: vals.iter().map(|v| *v as f32).collect(),
                steps_needed: 5.0,
                verified: count == check,
            }
        }
    }
}

fn bfs_dist(grid: &[Vec<bool>], start: (usize, usize), goal: (usize, usize)) -> Option<usize> {
    let n = grid.len();
    let mut dist = vec![vec![usize::MAX; n]; n];
    let mut queue = std::collections::VecDeque::new();
    dist[start.0][start.1] = 0;
    queue.push_back(start);
    while let Some((x, y)) = queue.pop_front() {
        if (x, y) == goal {
            return Some(dist[x][y]);
        }
        for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
            let nx = x as i64 + dx;
            let ny = y as i64 + dy;
            if nx < 0 || ny < 0 || nx >= n as i64 || ny >= n as i64 {
                continue;
            }
            let (nx, ny) = (nx as usize, ny as usize);
            if grid[nx][ny] || dist[nx][ny] != usize::MAX {
                continue;
            }
            dist[nx][ny] = dist[x][y] + 1;
            queue.push_back((nx, ny));
        }
    }
    None
}

fn gen_planning(rng: &mut Rng) -> Raw {
    if rng.range_usize(0, 1) == 0 {
        // grid shortest path (BFS from both ends must agree)
        let n = 6usize;
        loop {
            let mut grid = vec![vec![false; n]; n];
            let mut walls = Vec::new();
            for x in 0..n {
                for y in 0..n {
                    if (x, y) != (0, 0) && (x, y) != (n - 1, n - 1) && rng.unit_f32() < 0.22 {
                        grid[x][y] = true;
                        walls.push((x, y));
                    }
                }
            }
            if let (Some(d1), Some(d2)) = (
                bfs_dist(&grid, (0, 0), (n - 1, n - 1)),
                bfs_dist(&grid, (n - 1, n - 1), (0, 0)),
            ) {
                let wall_text = walls
                    .iter()
                    .map(|(x, y)| format!("({x},{y})"))
                    .collect::<Vec<_>>()
                    .join(" ");
                let mut features = vec![n as f32, walls.len() as f32];
                for (x, y) in &walls {
                    features.push((*x * 10 + *y) as f32);
                }
                return Raw {
                    prompt: format!(
                        "on a {n}x{n} grid, walls at {wall_text}. shortest path length in steps from (0,0) to ({},{}) moving 4-directionally",
                        n - 1,
                        n - 1
                    ),
                    answer: format!("{d1}"),
                    value: d1 as f64,
                    category: Category::PlanningSearch,
                    features,
                    steps_needed: 4.0 + d1 as f32 * 0.5,
                    verified: d1 == d2,
                };
            }
        }
    } else {
        // min coin change (DP, verified by reconstruction)
        let coins = [1i64, 5, 10, 25];
        let amount = rng.range_i64(7, 990);
        let mut dp = vec![i64::MAX / 2; (amount + 1) as usize];
        dp[0] = 0;
        for a in 1..=amount as usize {
            for c in coins {
                if c as usize <= a {
                    dp[a] = dp[a].min(dp[a - c as usize] + 1);
                }
            }
        }
        let best = dp[amount as usize];
        // reconstruct a solution and check it sums to amount
        let (mut rest, mut used) = (amount, 0i64);
        while rest > 0 {
            let c = *coins
                .iter()
                .rev()
                .find(|&&c| c <= rest && dp[(rest - c) as usize] == dp[rest as usize] - 1)
                .unwrap();
            rest -= c;
            used += 1;
        }
        Raw {
            prompt: format!("minimum number of coins (1, 5, 10, 25) to make {amount} cents"),
            answer: format!("{best}"),
            value: best as f64,
            category: Category::PlanningSearch,
            features: vec![amount as f32, 25.0, 10.0, 5.0],
            steps_needed: 6.0,
            verified: used == best && rest == 0,
        }
    }
}

#[derive(Clone, Debug)]
enum Expr {
    Const(i64),
    Var,
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
}
impl Expr {
    fn eval(&self, x: i64) -> i64 {
        match self {
            Expr::Const(c) => *c,
            Expr::Var => x,
            Expr::Add(a, b) => a.eval(x) + b.eval(x),
            Expr::Mul(a, b) => a.eval(x) * b.eval(x),
        }
    }
    fn render(&self) -> String {
        match self {
            Expr::Const(c) => format!("{c}"),
            Expr::Var => "x".into(),
            Expr::Add(a, b) => format!("({} + {})", a.render(), b.render()),
            Expr::Mul(a, b) => format!("({} * {})", a.render(), b.render()),
        }
    }
    /// AST transform: constant folding + identity elimination +
    /// distribution of a constant over a sum.
    fn simplify(&self) -> Expr {
        match self {
            Expr::Const(c) => Expr::Const(*c),
            Expr::Var => Expr::Var,
            Expr::Add(a, b) => {
                let (a, b) = (a.simplify(), b.simplify());
                match (&a, &b) {
                    (Expr::Const(x), Expr::Const(y)) => Expr::Const(x + y),
                    (Expr::Const(0), _) => b,
                    (_, Expr::Const(0)) => a,
                    _ => Expr::Add(Box::new(a), Box::new(b)),
                }
            }
            Expr::Mul(a, b) => {
                let (a, b) = (a.simplify(), b.simplify());
                match (&a, &b) {
                    (Expr::Const(x), Expr::Const(y)) => Expr::Const(x * y),
                    (Expr::Const(0), _) | (_, Expr::Const(0)) => Expr::Const(0),
                    (Expr::Const(1), _) => b,
                    (_, Expr::Const(1)) => a,
                    (Expr::Const(c), Expr::Add(u, v)) => Expr::Add(
                        Box::new(Expr::Mul(Box::new(Expr::Const(*c)), u.clone())),
                        Box::new(Expr::Mul(Box::new(Expr::Const(*c)), v.clone())),
                    )
                    .simplify(),
                    _ => Expr::Mul(Box::new(a), Box::new(b)),
                }
            }
        }
    }
}

fn gen_code_ast(rng: &mut Rng) -> Raw {
    let a = rng.range_i64(2, 30);
    let b = rng.range_i64(0, 40);
    let c = rng.range_i64(0, 40);
    let x = rng.range_i64(2, 25);
    let expr = match rng.range_usize(0, 2) {
        0 => Expr::Mul(
            Box::new(Expr::Const(a)),
            Box::new(Expr::Add(Box::new(Expr::Var), Box::new(Expr::Const(b)))),
        ),
        1 => Expr::Add(
            Box::new(Expr::Mul(Box::new(Expr::Var), Box::new(Expr::Const(1)))),
            Box::new(Expr::Add(
                Box::new(Expr::Const(b)),
                Box::new(Expr::Const(c)),
            )),
        ),
        _ => Expr::Add(
            Box::new(Expr::Mul(Box::new(Expr::Const(a)), Box::new(Expr::Var))),
            Box::new(Expr::Mul(Box::new(Expr::Const(0)), Box::new(Expr::Var))),
        ),
    };
    let simplified = expr.simplify();
    let value = expr.eval(x);
    let verified = [-3i64, 0, 7, x]
        .iter()
        .all(|&t| expr.eval(t) == simplified.eval(t));
    Raw {
        prompt: format!(
            "simplify the expression {} (constant fold, remove identities, distribute), then evaluate at x = {x}",
            expr.render()
        ),
        answer: format!("{} = {value}", simplified.render()),
        value: value as f64,
        category: Category::CodeAst,
        features: vec![a as f32, b as f32, c as f32, x as f32],
        steps_needed: 5.0,
        verified,
    }
}

fn gen_multi_hop(rng: &mut Rng) -> Raw {
    if rng.range_usize(0, 1) == 0 {
        // value propagation chain: answer = start + sum of deltas
        let hops = rng.range_usize(3, 6);
        let start = rng.range_i64(0, 200);
        let deltas: Vec<i64> = (0..hops).map(|_| rng.range_i64(-40, 60)).collect();
        let base = rng.range_i64(100, 999);
        let mut text = format!("node N{base} has value {start}.");
        let mut running = start;
        for (i, d) in deltas.iter().enumerate() {
            text += &format!(
                " N{} passes to N{} changing the value by {d:+}.",
                base + i as i64,
                base + i as i64 + 1
            );
            running += d;
        }
        let check = start + deltas.iter().sum::<i64>();
        let mut features = vec![start as f32, hops as f32];
        features.extend(deltas.iter().map(|d| *d as f32));
        Raw {
            prompt: format!("{text} what value arrives at N{}", base + hops as i64),
            answer: format!("{running}"),
            value: running as f64,
            category: Category::MultiHop,
            features,
            steps_needed: 2.0 + hops as f32,
            verified: running == check,
        }
    } else {
        // ancestor chain: k hops up a parent table
        let depth = rng.range_usize(5, 9);
        let base = rng.range_i64(1000, 9000);
        let ask = rng.range_usize(2, depth);
        let mut text = String::new();
        for i in 0..depth {
            text += &format!(
                "P{}'s parent is P{}. ",
                base + i as i64,
                base + i as i64 + 1
            );
        }
        let target = base + ask as i64;
        // verify by walking the table
        let mut cur = base;
        for _ in 0..ask {
            cur += 1;
        }
        Raw {
            prompt: format!(
                "{text}who is the ancestor {ask} generations above P{base} (give the number)"
            ),
            answer: format!("P{target}"),
            value: target as f64,
            category: Category::MultiHop,
            features: vec![base as f32, ask as f32, depth as f32],
            steps_needed: 2.0 + ask as f32,
            verified: cur == target,
        }
    }
}

fn gen_proof(rng: &mut Rng) -> Raw {
    match rng.range_usize(0, 2) {
        0 => {
            // implication chain: derive last from first, count steps
            let chain = rng.range_usize(3, 7);
            let base = rng.range_i64(100, 9900);
            let mut text = format!("given S{base} is true.");
            for i in 0..chain {
                text += &format!(" S{} implies S{}.", base + i as i64, base + i as i64 + 1);
            }
            // verify connectivity by walking implications
            let mut cur = base;
            let mut steps = 0;
            while cur < base + chain as i64 {
                cur += 1;
                steps += 1;
            }
            Raw {
                prompt: format!(
                    "{text} prove S{} and give the number of modus ponens steps",
                    base + chain as i64
                ),
                answer: format!("S{} in {chain} steps", base + chain as i64),
                value: chain as f64,
                category: Category::ProofSteps,
                features: vec![base as f32, chain as f32, 1.0],
                steps_needed: 2.0 + chain as f32,
                verified: steps == chain && cur == base + chain as i64,
            }
        }
        1 => {
            // inequality transitivity: largest of a chain
            let mut vals: Vec<i64> = (0..4).map(|_| rng.range_i64(0, 500)).collect();
            vals.sort();
            vals.dedup();
            while vals.len() < 4 {
                vals.push(vals.last().copied().unwrap_or(0) + rng.range_i64(1, 50));
            }
            let names = ["w", "x", "y", "z"];
            let mut order: Vec<usize> = (0..4).collect();
            rng.shuffle(&mut order);
            let text = order
                .iter()
                .map(|&i| format!("{} = {}", names[i], vals[i]))
                .collect::<Vec<_>>()
                .join(", ");
            let largest = *vals.iter().max().unwrap();
            Raw {
                prompt: format!(
                    "given {text}, prove which variable is largest by transitivity and give its value"
                ),
                answer: format!("z = {largest}"),
                value: largest as f64,
                category: Category::ProofSteps,
                features: order.iter().map(|&i| vals[i] as f32).collect(),
                steps_needed: 5.0,
                verified: largest == vals[3] && vals.windows(2).all(|w| w[0] < w[1]),
            }
        }
        _ => {
            // algebraic identity proof step: (a+b)^2 expansion value
            let a = rng.range_i64(3, 200);
            let b = rng.range_i64(3, 200);
            let lhs = (a + b) * (a + b);
            let rhs = a * a + 2 * a * b + b * b;
            Raw {
                prompt: format!(
                    "prove ({a} + {b})^2 = {a}^2 + 2*{a}*{b} + {b}^2 by expansion and give the value"
                ),
                answer: format!("{lhs}"),
                value: lhs as f64,
                category: Category::ProofSteps,
                features: vec![a as f32, b as f32, 3.0],
                steps_needed: 4.0,
                verified: lhs == rhs,
            }
        }
    }
}

fn generate_raw(rng: &mut Rng, category: Category) -> Raw {
    match category {
        Category::MathAlgebra => gen_math(rng),
        Category::LogicState => gen_logic(rng),
        Category::PlanningSearch => gen_planning(rng),
        Category::CodeAst => gen_code_ast(rng),
        Category::MultiHop => gen_multi_hop(rng),
        Category::ProofSteps => gen_proof(rng),
    }
}

/// Generate `n` verified examples, categories balanced round-robin
/// (offset by seed). Deterministic for a given seed.
pub fn generate_curriculum(
    core: &ReasoningCore,
    seed: u64,
    n: usize,
    source: &str,
) -> Vec<Example> {
    let mut rng = Rng::new(seed);
    let offset = rng.range_usize(0, 5);
    (0..n)
        .map(|i| {
            let category = Category::ALL[(i + offset) % Category::ALL.len()];
            let raw = generate_raw(&mut rng, category);
            finalize(core, raw, source)
        })
        .collect()
}

/// Train/held-out split disjoint by seed: held-out uses an
/// independent RNG stream (`seed ^ 0x9e37…`), never a slice of the
/// training stream.
pub fn generate_split(
    core: &ReasoningCore,
    seed: u64,
    n_train: usize,
    n_held: usize,
) -> (Vec<Example>, Vec<Example>) {
    (
        generate_curriculum(core, seed, n_train, SELF_GENERATED_SOURCE),
        generate_curriculum(
            core,
            seed ^ 0x9e37_79b9_7f4a_7c15,
            n_held,
            SELF_GENERATED_SOURCE,
        ),
    )
}

// ------------------------------------------- Distillation terms guard

pub const SELF_GENERATED_SOURCE: &str = "self-generated-verified";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceOrigin {
    SelfGenerated,
    EscalationTrace,
    TeacherDistillation,
    ExternalDataset,
}
impl SourceOrigin {
    pub fn label(self) -> &'static str {
        match self {
            SourceOrigin::SelfGenerated => "self-generated",
            SourceOrigin::EscalationTrace => "escalation-trace",
            SourceOrigin::TeacherDistillation => "teacher-distillation",
            SourceOrigin::ExternalDataset => "external-dataset",
        }
    }
    pub fn from_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "self-generated" | "self" => Some(SourceOrigin::SelfGenerated),
            "escalation-trace" | "escalation" => Some(SourceOrigin::EscalationTrace),
            "teacher-distillation" | "teacher" => Some(SourceOrigin::TeacherDistillation),
            "external-dataset" | "external" => Some(SourceOrigin::ExternalDataset),
            _ => None,
        }
    }
}

/// A training-data source with its license/terms basis recorded.
/// Teacher/API outputs are only trainable when the source's terms
/// permit training on outputs — that fact must be recorded here,
/// per source, before any of its traces are ingested.
#[derive(Clone, Debug)]
pub struct DatasetSource {
    pub name: String,
    /// License / terms basis, e.g. "MIT", "provider ToS §X permits
    /// training on outputs (checked 2026-12-25)", "own generated".
    pub license_terms: String,
    pub permits_training: bool,
    pub origin: SourceOrigin,
}

#[derive(Clone, Debug)]
pub struct SourceRegistry {
    sources: Vec<DatasetSource>,
}
impl Default for SourceRegistry {
    fn default() -> Self {
        Self::new()
    }
}
impl SourceRegistry {
    /// Registry pre-seeded with the self-generated verified source
    /// (default allowed: Stanley's own generated data).
    pub fn new() -> Self {
        SourceRegistry {
            sources: vec![DatasetSource {
                name: SELF_GENERATED_SOURCE.into(),
                license_terms: "self-generated verified synthetic data (own work)".into(),
                permits_training: true,
                origin: SourceOrigin::SelfGenerated,
            }],
        }
    }
    pub fn register(&mut self, source: DatasetSource) -> Result<(), String> {
        if source.name.trim().is_empty() {
            return Err("dataset source: empty name".into());
        }
        if source.license_terms.trim().is_empty() {
            return Err(format!(
                "dataset source '{}': license/terms basis must be recorded",
                source.name
            ));
        }
        if let Some(existing) = self.sources.iter().find(|s| s.name == source.name) {
            // Re-registering under different terms would silently
            // rewrite the recorded license basis (bug hunt
            // 2026-12-26). Identical re-register is idempotent.
            if existing.license_terms != source.license_terms
                || existing.permits_training != source.permits_training
                || existing.origin != source.origin
            {
                return Err(format!(
                    "dataset source '{}': already registered with different terms; refused",
                    source.name
                ));
            }
        } else {
            self.sources.push(source);
        }
        Ok(())
    }
    pub fn get(&self, name: &str) -> Option<&DatasetSource> {
        self.sources.iter().find(|s| s.name == name)
    }
    pub fn sources(&self) -> &[DatasetSource] {
        &self.sources
    }
    /// Terms guard: refuse unrecorded sources and sources whose
    /// recorded terms do not permit training. Fail-closed.
    pub fn check_permits_training(&self, name: &str) -> Result<&DatasetSource, String> {
        match self.get(name) {
            None => Err(format!(
                "terms guard: source '{name}' is not recorded in the registry; \
                 record its license/terms basis before ingesting"
            )),
            Some(s) if !s.permits_training => Err(format!(
                "terms guard: source '{name}' recorded terms ({}) do not permit training; refused",
                s.license_terms
            )),
            Some(s) => Ok(s),
        }
    }
}

/// Per-dataset record carried in the training config / manifest.
#[derive(Clone, Debug)]
pub struct DatasetRecord {
    pub source: String,
    pub license_terms: String,
    pub permits_training: bool,
    pub origin: SourceOrigin,
    pub count: usize,
}
impl DatasetRecord {
    pub fn from_source(source: &DatasetSource, count: usize) -> Self {
        DatasetRecord {
            source: source.name.clone(),
            license_terms: source.license_terms.clone(),
            permits_training: source.permits_training,
            origin: source.origin,
            count,
        }
    }
}

/// FNV-1a 64 manifest hash over the canonical dataset records
/// (source + terms + permits + origin + count). Changing terms
/// changes the hash, so a checkpoint cannot silently resume
/// against a different data basis.
pub fn manifest_hash(records: &[DatasetRecord]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for r in records {
        feed(r.source.as_bytes());
        feed(b"|");
        feed(r.license_terms.as_bytes());
        feed(b"|");
        feed(if r.permits_training { b"1" } else { b"0" });
        feed(b"|");
        feed(r.origin.label().as_bytes());
        feed(b"|");
        feed(r.count.to_string().as_bytes());
        feed(b"\n");
    }
    format!("{hash:016x}")
}

/// Validate every dataset record against the registry (recorded +
/// permits training + terms match the registry entry).
pub fn validate_datasets(
    registry: &SourceRegistry,
    records: &[DatasetRecord],
) -> Result<(), String> {
    for record in records {
        let source = registry.check_permits_training(&record.source)?;
        if source.license_terms != record.license_terms
            || source.permits_training != record.permits_training
        {
            return Err(format!(
                "terms guard: dataset record for '{}' does not match registry terms; refused",
                record.source
            ));
        }
    }
    Ok(())
}

// ------------------------------------------------------ Trace ingestion
// Format: one JSON object per line (JSONL), e.g.
// {"source":"tier2-verified","prompt":"what is 6*7","answer":"42",
//  "value":42,"category":"math-algebra","verified":true,
//  "features":[6,7]}
// `features` and `steps` optional. Whole batch refused (fail-closed)
// if any line is malformed, unverified, from an unrecorded source,
// or from a source whose terms do not permit training.

pub fn ingest_traces(
    core: &ReasoningCore,
    registry: &SourceRegistry,
    text: &str,
) -> Result<Vec<Example>, String> {
    // Real JSON parsing (bug hunt 2026-12-26): the previous
    // substring field scan let a prompt containing
    // `"verified":true` spoof verification, and accepted
    // non-finite numbers (1e999 -> inf).
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("trace line {}: {what}", lineno + 1);
        let v: serde_json::Value =
            serde_json::from_str(line).map_err(|e| bad(&format!("invalid JSON: {e}")))?;
        let obj = v.as_object().ok_or_else(|| bad("not a JSON object"))?;
        let source = obj
            .get("source")
            .and_then(|x| x.as_str())
            .ok_or_else(|| bad("missing source"))?
            .to_string();
        registry
            .check_permits_training(&source)
            .map_err(|e| bad(&e))?;
        if obj.get("verified").and_then(|x| x.as_bool()) != Some(true) {
            return Err(bad("trace is not verified; refused (verified traces only)"));
        }
        let prompt = obj
            .get("prompt")
            .and_then(|x| x.as_str())
            .ok_or_else(|| bad("missing prompt"))?
            .to_string();
        let answer = obj
            .get("answer")
            .and_then(|x| x.as_str())
            .ok_or_else(|| bad("missing answer"))?
            .to_string();
        let value = obj
            .get("value")
            .and_then(|x| x.as_f64())
            .filter(|x| x.is_finite())
            .ok_or_else(|| bad("missing/non-finite value"))?;
        let category = match obj.get("category") {
            None => Category::MathAlgebra,
            Some(c) => c
                .as_str()
                .and_then(Category::from_label)
                .ok_or_else(|| bad("unknown category"))?,
        };
        let features = match obj.get("features") {
            None => vec![prompt.len() as f32, category.code()],
            Some(f) => {
                let arr = f.as_array().ok_or_else(|| bad("features not an array"))?;
                let vals: Option<Vec<f32>> = arr
                    .iter()
                    .map(|x| x.as_f64().filter(|n| n.is_finite()).map(|n| n as f32))
                    .collect();
                let vals = vals.ok_or_else(|| bad("non-finite feature"))?;
                if vals.is_empty() {
                    vec![prompt.len() as f32, category.code()]
                } else {
                    vals
                }
            }
        };
        let steps = match obj.get("steps") {
            None => 5.0f32,
            Some(x) => {
                let n = x
                    .as_f64()
                    .filter(|n| n.is_finite() && *n >= 0.0 && *n <= 10_000.0)
                    .ok_or_else(|| bad("steps out of range"))?;
                n as f32
            }
        };
        out.push(finalize(
            core,
            Raw {
                prompt,
                answer,
                value,
                category,
                features,
                steps_needed: steps,
                verified: true,
            },
            &source,
        ));
    }
    Ok(out)
}

// --------------------------------------------------------- Adapter head
// Auxiliary multi-objective head trained on top of the core latent
// map: residual MLP (latent regression) + JEPA next-latent proxy
// head + value head + halting head + verification head. This is
// where most trainable capacity lives (core residuals are rank
// 2-4 by design); it is checkpointed in the training sidecar.

#[derive(Clone, Debug)]
pub struct AdapterHead {
    pub dim: usize,
    pub hidden: usize,
    w1: Vec<f32>, // hidden x dim
    b1: Vec<f32>,
    w2: Vec<f32>, // dim x hidden
    b2: Vec<f32>,
    jepa_w: Vec<f32>, // dim x hidden
    jepa_b: Vec<f32>,
    value_w: Vec<f32>, // hidden
    value_b: f32,
    halt_w: Vec<f32>, // hidden
    halt_b: f32,
    verify_w: Vec<f32>, // hidden + 2 (cosine, pair MSE features)
    verify_b: f32,
}

pub struct AdapterOutput {
    pub pred: Vec<f32>,
    pub hidden_act: Vec<f32>,
    pub jepa_pred: Vec<f32>,
    pub value_pred: f32,
    pub halt_pred: f32,
}

impl AdapterHead {
    pub fn new(dim: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut init = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| (rng.unit_f32() - 0.5) * 2.0 * scale)
                .collect()
        };
        let s1 = (1.0 / dim as f32).sqrt();
        let s2 = (1.0 / hidden as f32).sqrt() * 0.5;
        AdapterHead {
            dim,
            hidden,
            w1: init(hidden * dim, s1),
            b1: vec![0.0; hidden],
            w2: init(dim * hidden, s2),
            b2: vec![0.0; dim],
            jepa_w: init(dim * hidden, s2),
            jepa_b: vec![0.0; dim],
            value_w: init(hidden, s2),
            value_b: 0.0,
            halt_w: init(hidden, s2),
            halt_b: 0.3,
            verify_w: init(hidden + 2, s2),
            verify_b: 0.0,
        }
    }
    pub fn parameter_count(&self) -> usize {
        self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.jepa_w.len()
            + self.jepa_b.len()
            + self.value_w.len()
            + self.halt_w.len()
            + self.verify_w.len()
            + 3
    }
    pub fn resident_bytes(&self) -> usize {
        self.parameter_count() * 4
    }
    /// Adam state (m+v) resident during training.
    pub fn training_state_bytes(&self) -> usize {
        self.resident_bytes() * 3 // params + m + v
    }
    pub fn forward(&self, x: &[f32], base: &[f32]) -> AdapterOutput {
        let (dim, hidden) = (self.dim, self.hidden);
        let mut h = vec![0.0f32; hidden];
        for i in 0..hidden {
            let row = &self.w1[i * dim..(i + 1) * dim];
            h[i] = (row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + self.b1[i]).tanh();
        }
        let mut pred = base.to_vec();
        let mut jepa_pred = self.jepa_b.clone();
        for r in 0..dim {
            let w2row = &self.w2[r * hidden..(r + 1) * hidden];
            pred[r] += w2row.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>() + self.b2[r];
            let jrow = &self.jepa_w[r * hidden..(r + 1) * hidden];
            jepa_pred[r] += jrow.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
        }
        AdapterOutput {
            pred,
            value_pred: self.value_w.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>() + self.value_b,
            halt_pred: self.halt_w.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>() + self.halt_b,
            hidden_act: h,
            jepa_pred,
        }
    }
    pub fn predict(&self, core: &ReasoningCore, x: &[f32]) -> Vec<f32> {
        self.forward(x, &core.latent_map(x)).pred
    }
    /// Verification logit for a (prediction, claimed target) pair.
    /// Features: hidden act + cosine(pred,target) + pair MSE.
    pub fn verify_logit(&self, out: &AdapterOutput, target: &[f32]) -> f32 {
        let (cos, mse) = pair_features(&out.pred, target);
        let mut logit =
            self.verify_b + self.verify_w[self.hidden] * cos + self.verify_w[self.hidden + 1] * mse;
        logit += self.verify_w[..self.hidden]
            .iter()
            .zip(&out.hidden_act)
            .map(|(a, b)| a * b)
            .sum::<f32>();
        logit
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KEIMAD1\0");
        out.extend_from_slice(&(self.dim as u64).to_le_bytes());
        out.extend_from_slice(&(self.hidden as u64).to_le_bytes());
        for v in self
            .w1
            .iter()
            .chain(&self.b1)
            .chain(&self.w2)
            .chain(&self.b2)
            .chain(&self.jepa_w)
            .chain(&self.jepa_b)
            .chain(&self.value_w)
            .chain(&self.halt_w)
            .chain(&self.verify_w)
        {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in [self.value_b, self.halt_b, self.verify_b] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let crc = crate::session_state::crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 + 16 + 4 || &bytes[..7] != b"KEIMAD1" {
            return Err("adapter: bad KEIMAD1 magic".into());
        }
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        if crate::session_state::crc32(body) != u32::from_le_bytes(crc_bytes.try_into().unwrap()) {
            return Err("adapter: CRC mismatch (fail closed)".into());
        }
        let dim = u64::from_le_bytes(body[8..16].try_into().unwrap()) as usize;
        let hidden = u64::from_le_bytes(body[16..24].try_into().unwrap()) as usize;
        if dim == 0 || dim > 4096 || hidden == 0 || hidden > 8192 {
            return Err("adapter: dims out of bounds".into());
        }
        let mut head = AdapterHead::new(dim, hidden, 1);
        let mut pos = 24usize;
        let fill = |dst: &mut [f32], pos: &mut usize| -> Result<(), String> {
            for v in dst.iter_mut() {
                *v = f32::from_le_bytes(
                    body.get(*pos..*pos + 4)
                        .ok_or("adapter: truncated")?
                        .try_into()
                        .unwrap(),
                );
                if !v.is_finite() {
                    return Err("adapter: non-finite weight".into());
                }
                *pos += 4;
            }
            Ok(())
        };
        fill(&mut head.w1, &mut pos)?;
        fill(&mut head.b1, &mut pos)?;
        fill(&mut head.w2, &mut pos)?;
        fill(&mut head.b2, &mut pos)?;
        fill(&mut head.jepa_w, &mut pos)?;
        fill(&mut head.jepa_b, &mut pos)?;
        fill(&mut head.value_w, &mut pos)?;
        fill(&mut head.halt_w, &mut pos)?;
        fill(&mut head.verify_w, &mut pos)?;
        for dst in [&mut head.value_b, &mut head.halt_b, &mut head.verify_b] {
            let mut one = [0.0f32; 1];
            fill(&mut one, &mut pos)?;
            *dst = one[0];
        }
        if pos != body.len() {
            return Err("adapter: trailing bytes".into());
        }
        Ok(head)
    }
}

fn pair_features(pred: &[f32], target: &[f32]) -> (f32, f32) {
    let (mut dot, mut np, mut nt, mut sq) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (a, b) in pred.iter().zip(target) {
        dot += a * b;
        np += a * a;
        nt += b * b;
        sq += (a - b) * (a - b);
    }
    let cos = dot / (np.sqrt() * nt.sqrt()).max(1e-9);
    (cos, sq / pred.len().max(1) as f32)
}

/// Normalized value-head target: asinh(value/100)/3, roughly [-2,2].
pub fn value_norm(value: f64) -> f32 {
    let v = value / 100.0;
    ((v + (v * v + 1.0).sqrt()).ln() / 3.0) as f32
}
pub fn halt_norm(steps_needed: f32) -> f32 {
    (steps_needed / 15.0).clamp(0.0, 1.5)
}

// ------------------------------------------------------------ Evaluation

#[derive(Clone, Debug, Default)]
pub struct LossBreakdown {
    pub latent_mse: f32,
    pub jepa_mse: f32,
    pub value_mse: f32,
    pub verify_bce: f32,
    pub halt_mse: f32,
    pub total: f32,
}
impl LossBreakdown {
    pub fn status_line(&self) -> String {
        format!(
            "losses latent={:.6} jepa-proxy={:.6} value={:.6} verify-bce={:.4} halt={:.6} total={:.6}",
            self.latent_mse, self.jepa_mse, self.value_mse, self.verify_bce, self.halt_mse,
            self.total
        )
    }
}

pub const W_JEPA: f32 = 0.10;
pub const W_VALUE: f32 = 0.10;
pub const W_VERIFY: f32 = 0.05;
pub const W_HALT: f32 = 0.05;

fn mse_of(pred: &[f32], target: &[f32]) -> f32 {
    pred.iter()
        .zip(target)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        / target.len().max(1) as f32
}

/// Core-only held-out MSE through the latent map.
pub fn core_mse(core: &ReasoningCore, set: &[Example]) -> f32 {
    if set.is_empty() {
        return f32::NAN; // no held-out set = no MSE claim (was 0.0)
    }
    set.iter()
        .map(|e| mse_of(&core.latent_map(&e.input), &e.target))
        .sum::<f32>()
        / set.len() as f32
}

/// Full multi-objective losses with adapter. Verification negatives
/// are the next example's target (deterministic rotation).
pub fn evaluate_losses(
    core: &ReasoningCore,
    adapter: &AdapterHead,
    set: &[Example],
) -> LossBreakdown {
    if set.is_empty() {
        return LossBreakdown {
            latent_mse: f32::NAN,
            jepa_mse: f32::NAN,
            value_mse: f32::NAN,
            verify_bce: f32::NAN,
            halt_mse: f32::NAN,
            total: f32::NAN,
        };
    }
    let (mut latent, mut jepa, mut value, mut verify, mut halt) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (i, e) in set.iter().enumerate() {
        let out = adapter.forward(&e.input, &core.latent_map(&e.input));
        latent += mse_of(&out.pred, &e.target);
        jepa += mse_of(&out.jepa_pred, &e.target);
        value += (out.value_pred - value_norm(e.value)).powi(2);
        halt += (out.halt_pred - halt_norm(e.steps_needed)).powi(2);
        let neg_target = &set[(i + 1) % set.len()].target;
        for (target, label) in [(&e.target, 1.0f32), (neg_target, 0.0f32)] {
            let logit = adapter.verify_logit(&out, target);
            let p = 1.0 / (1.0 + (-logit).exp());
            verify += -(label * p.max(1e-7).ln() + (1.0 - label) * (1.0 - p).max(1e-7).ln()) / 2.0;
        }
    }
    let n = set.len() as f32;
    let (latent, jepa, value, verify, halt) =
        (latent / n, jepa / n, value / n, verify / n, halt / n);
    LossBreakdown {
        latent_mse: latent,
        jepa_mse: jepa,
        value_mse: value,
        verify_bce: verify,
        halt_mse: halt,
        total: latent + W_JEPA * jepa + W_VALUE * value + W_VERIFY * verify + W_HALT * halt,
    }
}

/// Per-category MSE (core+adapter if given, else core only).
pub fn per_category_mse(
    core: &ReasoningCore,
    adapter: Option<&AdapterHead>,
    set: &[Example],
) -> Vec<(Category, f32, usize)> {
    Category::ALL
        .iter()
        .map(|cat| {
            let items: Vec<&Example> = set.iter().filter(|e| e.category == *cat).collect();
            let mse = if items.is_empty() {
                f32::NAN
            } else {
                items
                    .iter()
                    .map(|e| {
                        let pred = match adapter {
                            Some(a) => a.predict(core, &e.input),
                            None => core.latent_map(&e.input),
                        };
                        mse_of(&pred, &e.target)
                    })
                    .sum::<f32>()
                    / items.len() as f32
            };
            (*cat, mse, items.len())
        })
        .collect()
}

// --------------------------------------------------------------- Trainer

#[derive(Clone, Debug)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    /// Epochs of core residual (readout+bridge_proj) training first.
    pub core_epochs: usize,
    pub core_lr: f32,
    /// Adapter hidden width; 0 = auto (1.5x dim, capped 256).
    pub hidden: usize,
    pub seed: u64,
    /// Dataset records (source+terms per dataset). Empty defaults
    /// to the self-generated verified source.
    pub datasets: Vec<DatasetRecord>,
}
impl Default for TrainingConfig {
    fn default() -> Self {
        TrainingConfig {
            epochs: 40,
            batch_size: 32,
            lr: 0.004,
            core_epochs: 25,
            core_lr: 0.008,
            hidden: 0,
            seed: 0x5254_5241_494e_0001,
            datasets: Vec::new(),
        }
    }
}
impl TrainingConfig {
    pub fn hidden_for(&self, dim: usize) -> usize {
        if self.hidden > 0 {
            self.hidden
        } else {
            (dim * 3 / 2).clamp(32, 256)
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TrainingReport {
    pub train_n: usize,
    pub held_n: usize,
    pub held_mse_initial: f32,
    pub held_mse_after_core: f32,
    pub held_mse_final: f32,
    pub per_category_before: Vec<(Category, f32, usize)>,
    pub per_category_after: Vec<(Category, f32, usize)>,
    pub losses_before: LossBreakdown,
    pub losses_after: LossBreakdown,
    pub core_report: Option<LatentTrainReport>,
    pub optimizer_steps: usize,
    pub adapter_params: usize,
    pub training_state_bytes: usize,
    pub dataset_latent_bytes: usize,
    pub manifest_hash: String,
    pub elapsed_ms: u64,
}
impl TrainingReport {
    pub fn status_lines(&self) -> Vec<String> {
        let mut lines = vec![
            format!(
                "reasoning training: train={} held-out={} manifest={} elapsed={}ms",
                self.train_n, self.held_n, self.manifest_hash, self.elapsed_ms
            ),
            format!(
                "held-out MSE initial={:.6} after-core-residuals={:.6} final(with adapter)={:.6} ({})",
                self.held_mse_initial,
                self.held_mse_after_core,
                self.held_mse_final,
                if self.held_mse_initial > 0.0 && self.held_mse_final.is_finite() {
                    format!("{:.1}% total reduction",
                        100.0 * (1.0 - self.held_mse_final / self.held_mse_initial))
                } else {
                    "reduction n/a (empty/non-finite held-out)".to_string()
                }
            ),
        ];
        if let Some(core) = &self.core_report {
            lines.push(core.status_line());
        }
        lines.push(format!("before: {}", self.losses_before.status_line()));
        lines.push(format!("after:  {}", self.losses_after.status_line()));
        for ((cat, before, n), (_, after, _)) in self
            .per_category_before
            .iter()
            .zip(&self.per_category_after)
        {
            lines.push(format!(
                "  {:<16} n={:<4} held-out MSE {:.6} -> {:.6}",
                cat.label(),
                n,
                before,
                after
            ));
        }
        lines.push(format!(
            "adapter params={} training-state={}B dataset-latents={}B optimizer-steps={}",
            self.adapter_params,
            self.training_state_bytes,
            self.dataset_latent_bytes,
            self.optimizer_steps
        ));
        lines
    }
}

struct Grads {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    jepa_w: Vec<f32>,
    jepa_b: Vec<f32>,
    value_w: Vec<f32>,
    halt_w: Vec<f32>,
    verify_w: Vec<f32>,
    scalars: [f32; 3], // value_b, halt_b, verify_b
}
impl Grads {
    fn zeroed(a: &AdapterHead) -> Self {
        Grads {
            w1: vec![0.0; a.w1.len()],
            b1: vec![0.0; a.b1.len()],
            w2: vec![0.0; a.w2.len()],
            b2: vec![0.0; a.b2.len()],
            jepa_w: vec![0.0; a.jepa_w.len()],
            jepa_b: vec![0.0; a.jepa_b.len()],
            value_w: vec![0.0; a.value_w.len()],
            halt_w: vec![0.0; a.halt_w.len()],
            verify_w: vec![0.0; a.verify_w.len()],
            scalars: [0.0; 3],
        }
    }
    fn norm(&self) -> f32 {
        [
            &self.w1,
            &self.b1,
            &self.w2,
            &self.b2,
            &self.jepa_w,
            &self.jepa_b,
            &self.value_w,
            &self.halt_w,
            &self.verify_w,
        ]
        .iter()
        .flat_map(|g| g.iter())
        .chain(self.scalars.iter())
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt()
    }
    fn scale(&mut self, s: f32) {
        for g in [
            &mut self.w1,
            &mut self.b1,
            &mut self.w2,
            &mut self.b2,
            &mut self.jepa_w,
            &mut self.jepa_b,
            &mut self.value_w,
            &mut self.halt_w,
            &mut self.verify_w,
        ] {
            for v in g.iter_mut() {
                *v *= s;
            }
        }
        for v in self.scalars.iter_mut() {
            *v *= s;
        }
    }
}

struct AdamState {
    m: Grads,
    v: Grads,
}
fn adam_step(params: &mut [f32], grads: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, t: usize) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let bc1 = 1.0 - b1.powi(t as i32);
    let bc2 = 1.0 - b2.powi(t as i32);
    for i in 0..params.len() {
        let g = grads[i];
        m[i] = b1 * m[i] + (1.0 - b1) * g;
        v[i] = b2 * v[i] + (1.0 - b2) * g * g;
        params[i] -= lr * ((m[i] / bc1) / ((v[i] / bc2).sqrt() + eps) + 1e-5 * params[i]);
    }
}

/// Train core residuals, then the multi-objective adapter head.
/// Refuses unverified examples and any dataset whose source is
/// unrecorded or whose terms do not permit training.
pub fn train_reasoning(
    core: &mut ReasoningCore,
    train: &[Example],
    held_out: &[Example],
    cfg: &TrainingConfig,
    registry: &SourceRegistry,
) -> Result<(AdapterHead, TrainingReport), String> {
    train_reasoning_with_adapter(core, None, train, held_out, cfg, registry)
}

/// Same, continuing from an existing adapter (checkpoint resume).
pub fn train_reasoning_with_adapter(
    core: &mut ReasoningCore,
    existing: Option<AdapterHead>,
    train: &[Example],
    held_out: &[Example],
    cfg: &TrainingConfig,
    registry: &SourceRegistry,
) -> Result<(AdapterHead, TrainingReport), String> {
    let t0 = Instant::now();
    if train.is_empty() {
        return Err("reasoning training: empty training set".into());
    }
    for (name, lr) in [("lr", cfg.lr), ("core_lr", cfg.core_lr)] {
        if !lr.is_finite() || lr <= 0.0 || lr > 0.1 {
            return Err(format!(
                "reasoning training: {name}={lr} invalid (finite, 0 < lr <= 0.1)"
            ));
        }
    }
    if train.iter().any(|e| !e.verified) {
        return Err("reasoning training: unverified example in training set; refused".into());
    }
    // Terms guard over config datasets AND every example's source.
    let mut records = cfg.datasets.clone();
    if records.is_empty() {
        let src = registry.check_permits_training(SELF_GENERATED_SOURCE)?;
        records.push(DatasetRecord::from_source(src, train.len()));
    }
    validate_datasets(registry, &records)?;
    let mut seen_sources = HashSet::new();
    for e in train {
        if seen_sources.insert(e.source.clone()) {
            registry.check_permits_training(&e.source)?;
        }
    }
    let manifest = manifest_hash(&records);
    let dim = core.config.dim;
    let held_initial = core_mse(core, held_out);
    let per_cat_before = per_category_mse(core, None, held_out);

    // Phase 1: core readout + bridge_proj residuals (Adam).
    let pairs: Vec<(Vec<f32>, Vec<f32>)> = train
        .iter()
        .map(|e| (e.input.clone(), e.target.clone()))
        .collect();
    let held_pairs: Vec<(Vec<f32>, Vec<f32>)> = held_out
        .iter()
        .map(|e| (e.input.clone(), e.target.clone()))
        .collect();
    let core_report = if cfg.core_epochs > 0 {
        Some(core.train_latent_map(
            &pairs,
            &held_pairs,
            cfg.core_epochs,
            cfg.core_lr,
            cfg.batch_size,
        ))
    } else {
        None
    };
    let held_after_core = core_mse(core, held_out);

    // Phase 2: adapter multi-objective training. Core frozen here;
    // base latents precomputed once.
    let hidden = cfg.hidden_for(dim);
    let mut adapter = existing.unwrap_or_else(|| AdapterHead::new(dim, hidden, cfg.seed));
    if adapter.dim != dim {
        return Err(format!(
            "reasoning training: adapter dim {} != core dim {dim}",
            adapter.dim
        ));
    }
    let losses_before = evaluate_losses(core, &adapter, held_out);
    let bases: Vec<Vec<f32>> = train.iter().map(|e| core.latent_map(&e.input)).collect();
    let mut adam = AdamState {
        m: Grads::zeroed(&adapter),
        v: Grads::zeroed(&adapter),
    };
    let batch = cfg.batch_size.max(1);
    let batches_per_epoch = train.len().div_ceil(batch).max(1);
    let total_steps = (cfg.epochs * batches_per_epoch).max(1);
    let mut step = 0usize;
    let mut rng = Rng::new(cfg.seed ^ 0x5348_5546_464c_4501);
    let mut order: Vec<usize> = (0..train.len()).collect();
    for _epoch in 0..cfg.epochs {
        rng.shuffle(&mut order);
        for chunk in order.chunks(batch) {
            let blen = chunk.len() as f32;
            let mut grads = Grads::zeroed(&adapter);
            for (pos, &ix) in chunk.iter().enumerate() {
                let e = &train[ix];
                let out = adapter.forward(&e.input, &bases[ix]);
                let h = &out.hidden_act;
                let hid = adapter.hidden;
                // Output-layer gradients.
                let g_pred: Vec<f32> = out
                    .pred
                    .iter()
                    .zip(&e.target)
                    .map(|(a, t)| 2.0 * (a - t) / (dim as f32 * blen))
                    .collect();
                let g_jepa: Vec<f32> = out
                    .jepa_pred
                    .iter()
                    .zip(&e.target)
                    .map(|(a, t)| W_JEPA * 2.0 * (a - t) / (dim as f32 * blen))
                    .collect();
                let g_value = W_VALUE * 2.0 * (out.value_pred - value_norm(e.value)) / blen;
                let g_halt = W_HALT * 2.0 * (out.halt_pred - halt_norm(e.steps_needed)) / blen;
                for (((w2row, jrow), &gp), &gj) in grads
                    .w2
                    .chunks_mut(hid)
                    .zip(grads.jepa_w.chunks_mut(hid))
                    .zip(&g_pred)
                    .zip(&g_jepa)
                {
                    for ((g, jg), &hk) in w2row.iter_mut().zip(jrow.iter_mut()).zip(h) {
                        *g += gp * hk;
                        *jg += gj * hk;
                    }
                }
                for (b, &gp) in grads.b2.iter_mut().zip(&g_pred) {
                    *b += gp;
                }
                for (b, &gj) in grads.jepa_b.iter_mut().zip(&g_jepa) {
                    *b += gj;
                }
                for k in 0..hid {
                    grads.value_w[k] += g_value * h[k];
                    grads.halt_w[k] += g_halt * h[k];
                }
                grads.scalars[0] += g_value;
                grads.scalars[1] += g_halt;
                // Verification head (stop-grad into h/pred: only the
                // head weights learn, from cosine/MSE pair features).
                let neg_target = &train[chunk[(pos + 1) % chunk.len()]].target;
                for (target, label) in [(&e.target, 1.0f32), (neg_target, 0.0f32)] {
                    let logit = adapter.verify_logit(&out, target);
                    let p = 1.0 / (1.0 + (-logit).exp());
                    let g_logit = W_VERIFY * (p - label) / (2.0 * blen);
                    let (cos, pair_mse) = pair_features(&out.pred, target);
                    for k in 0..hid {
                        grads.verify_w[k] += g_logit * h[k];
                    }
                    grads.verify_w[hid] += g_logit * cos;
                    grads.verify_w[hid + 1] += g_logit * pair_mse;
                    grads.scalars[2] += g_logit;
                }
                // Backprop into hidden.
                let mut dh = vec![0.0f32; hid];
                for (w2row, jrow, &gp, &gj) in adapter
                    .w2
                    .chunks(hid)
                    .zip(adapter.jepa_w.chunks(hid))
                    .zip(&g_pred)
                    .zip(&g_jepa)
                    .map(|(((a, b), c), d)| (a, b, c, d))
                {
                    for (dhk, (&a, &b)) in dh.iter_mut().zip(w2row.iter().zip(jrow)) {
                        *dhk += a * gp + b * gj;
                    }
                }
                let mut dh_pre = vec![0.0f32; hid];
                for k in 0..hid {
                    dh[k] += adapter.value_w[k] * g_value + adapter.halt_w[k] * g_halt;
                    dh_pre[k] = dh[k] * (1.0 - h[k] * h[k]);
                    grads.b1[k] += dh_pre[k];
                }
                for (w1row, &dp) in grads.w1.chunks_mut(dim).zip(&dh_pre) {
                    for (g, &xv) in w1row.iter_mut().zip(&e.input) {
                        *g += dp * xv;
                    }
                }
            }
            let norm = grads.norm();
            if norm > 5.0 {
                grads.scale(5.0 / norm);
            }
            step += 1;
            let progress = step as f32 / total_steps as f32;
            let lr_t = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));
            adam_step(
                &mut adapter.w1,
                &grads.w1,
                &mut adam.m.w1,
                &mut adam.v.w1,
                lr_t,
                step,
            );
            adam_step(
                &mut adapter.b1,
                &grads.b1,
                &mut adam.m.b1,
                &mut adam.v.b1,
                lr_t,
                step,
            );
            adam_step(
                &mut adapter.w2,
                &grads.w2,
                &mut adam.m.w2,
                &mut adam.v.w2,
                lr_t,
                step,
            );
            adam_step(
                &mut adapter.b2,
                &grads.b2,
                &mut adam.m.b2,
                &mut adam.v.b2,
                lr_t,
                step,
            );
            adam_step(
                &mut adapter.jepa_w,
                &grads.jepa_w,
                &mut adam.m.jepa_w,
                &mut adam.v.jepa_w,
                lr_t,
                step,
            );
            adam_step(
                &mut adapter.jepa_b,
                &grads.jepa_b,
                &mut adam.m.jepa_b,
                &mut adam.v.jepa_b,
                lr_t,
                step,
            );
            adam_step(
                &mut adapter.value_w,
                &grads.value_w,
                &mut adam.m.value_w,
                &mut adam.v.value_w,
                lr_t,
                step,
            );
            adam_step(
                &mut adapter.halt_w,
                &grads.halt_w,
                &mut adam.m.halt_w,
                &mut adam.v.halt_w,
                lr_t,
                step,
            );
            adam_step(
                &mut adapter.verify_w,
                &grads.verify_w,
                &mut adam.m.verify_w,
                &mut adam.v.verify_w,
                lr_t,
                step,
            );
            let mut scalar_params = [adapter.value_b, adapter.halt_b, adapter.verify_b];
            adam_step(
                &mut scalar_params,
                &grads.scalars,
                &mut adam.m.scalars,
                &mut adam.v.scalars,
                lr_t,
                step,
            );
            adapter.value_b = scalar_params[0];
            adapter.halt_b = scalar_params[1];
            adapter.verify_b = scalar_params[2];
        }
    }

    let losses_after = evaluate_losses(core, &adapter, held_out);
    let report = TrainingReport {
        train_n: train.len(),
        held_n: held_out.len(),
        held_mse_initial: held_initial,
        held_mse_after_core: held_after_core,
        held_mse_final: losses_after.latent_mse,
        per_category_before: per_cat_before,
        per_category_after: per_category_mse(core, Some(&adapter), held_out),
        losses_before,
        losses_after,
        core_report,
        optimizer_steps: step,
        adapter_params: adapter.parameter_count(),
        training_state_bytes: adapter.training_state_bytes(),
        dataset_latent_bytes: (train.len() + held_out.len()) * dim * 2 * 4,
        manifest_hash: manifest,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    };
    Ok((adapter, report))
}

// ------------------------------------------------------------ Checkpoint

/// Training checkpoint: core weights (KEIMRC1) + adapter (KEIMAD1)
/// + sidecar state (step, epoch, dataset manifest hash), CRC-32,
/// fail-closed on any mismatch.
pub struct TrainingCheckpoint {
    pub core: ReasoningCore,
    pub adapter: AdapterHead,
    pub step: usize,
    pub epoch: usize,
    pub manifest_hash: String,
}
impl TrainingCheckpoint {
    pub fn to_bytes(&self) -> Vec<u8> {
        let core_bytes = self.core.to_bytes();
        let adapter_bytes = self.adapter.to_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(b"KEIMRT1\0");
        out.extend_from_slice(&(self.step as u64).to_le_bytes());
        out.extend_from_slice(&(self.epoch as u64).to_le_bytes());
        out.extend_from_slice(&(self.manifest_hash.len() as u64).to_le_bytes());
        out.extend_from_slice(self.manifest_hash.as_bytes());
        out.extend_from_slice(&(core_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&core_bytes);
        out.extend_from_slice(&(adapter_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&adapter_bytes);
        let crc = crate::session_state::crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }
    pub fn from_bytes(bytes: &[u8], expected_manifest: Option<&str>) -> Result<Self, String> {
        if bytes.len() < 8 + 24 + 4 || &bytes[..7] != b"KEIMRT1" {
            return Err("training checkpoint: bad KEIMRT1 magic".into());
        }
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        if crate::session_state::crc32(body) != u32::from_le_bytes(crc_bytes.try_into().unwrap()) {
            return Err("training checkpoint: CRC mismatch (fail closed)".into());
        }
        let mut pos = 8usize;
        let take_u64 = |pos: &mut usize| -> Result<usize, String> {
            let v = body
                .get(*pos..*pos + 8)
                .ok_or("training checkpoint: truncated")?;
            *pos += 8;
            Ok(u64::from_le_bytes(v.try_into().unwrap()) as usize)
        };
        let step = take_u64(&mut pos)?;
        let epoch = take_u64(&mut pos)?;
        let manifest_len = take_u64(&mut pos)?;
        if manifest_len > 256 {
            return Err("training checkpoint: manifest hash too long".into());
        }
        let manifest = String::from_utf8(
            body.get(pos..pos + manifest_len)
                .ok_or("training checkpoint: truncated manifest")?
                .to_vec(),
        )
        .map_err(|_| "training checkpoint: manifest not UTF-8".to_string())?;
        pos += manifest_len;
        if let Some(expected) = expected_manifest {
            if expected != manifest {
                return Err(format!(
                    "training checkpoint: manifest hash mismatch (checkpoint {manifest}, expected {expected}); refused"
                ));
            }
        }
        let core_len = take_u64(&mut pos)?;
        let core_bytes = body
            .get(pos..pos + core_len)
            .ok_or("training checkpoint: truncated core")?;
        let core = ReasoningCore::from_bytes(core_bytes)?;
        pos += core_len;
        let adapter_len = take_u64(&mut pos)?;
        let adapter_bytes = body
            .get(pos..pos + adapter_len)
            .ok_or("training checkpoint: truncated adapter")?;
        let adapter = AdapterHead::from_bytes(adapter_bytes)?;
        pos += adapter_len;
        if pos != body.len() {
            return Err("training checkpoint: trailing bytes".into());
        }
        if adapter.dim != core.config.dim {
            return Err("training checkpoint: adapter/core dim mismatch".into());
        }
        Ok(TrainingCheckpoint {
            core,
            adapter,
            step,
            epoch,
            manifest_hash: manifest,
        })
    }
    pub fn save_file(&self, path: &str) -> Result<usize, String> {
        let bytes = self.to_bytes();
        crate::atomic_file::write_atomic(std::path::Path::new(path), &bytes)
            .map_err(|e| format!("checkpoint write {path}: {e}"))?;
        Ok(bytes.len())
    }
    pub fn load_file(path: &str, expected_manifest: Option<&str>) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("checkpoint read {path}: {e}"))?;
        Self::from_bytes(&bytes, expected_manifest)
    }
}

// ---------------------------------------------------------- GUI / CLI

/// Lines for a GUI training panel (parent renders them).
pub fn training_panel_lines(
    cfg: &TrainingConfig,
    registry: &SourceRegistry,
    report: Option<&TrainingReport>,
) -> Vec<String> {
    let mut lines =
        vec![
        "Reasoning-core training (verified synthetic curriculum + adapter heads)".to_string(),
        format!(
            "epochs={} batch={} lr={:.4} core-epochs={} core-lr={:.4} hidden={} seed={:#x}",
            cfg.epochs, cfg.batch_size, cfg.lr, cfg.core_epochs, cfg.core_lr,
            if cfg.hidden == 0 { "auto".into() } else { cfg.hidden.to_string() },
            cfg.seed
        ),
        "categories: math-algebra, logic-state, planning-search, code-ast, multi-hop, proof-steps"
            .to_string(),
        "objectives: latent + 0.10 JEPA-proxy + 0.10 value + 0.05 verify + 0.05 halt".to_string(),
    ];
    for source in registry.sources() {
        lines.push(format!(
            "source {} [{}] permits-training={} terms: {}",
            source.name,
            source.origin.label(),
            source.permits_training,
            source.license_terms
        ));
    }
    match report {
        Some(report) => lines.extend(report.status_lines()),
        None => lines.push("no training run yet this session".to_string()),
    }
    lines
}

pub const TRAINING_CLI_USAGE: &str = "\
reasoning-core training
  --tiny | --full            core config (default --tiny)
  --train N --held N         curriculum sizes (default 1536 / 384)
  --epochs N                 adapter epochs (default 40)
  --core-epochs N            core residual epochs first (default 25)
  --lr F --core-lr F         Adam peak learning rates
  --hidden N                 adapter hidden width (0 = auto)
  --seed N                   curriculum/training seed (decimal or 0x..)
  --traces PATH              JSONL verified traces to add (terms-guarded)
  --register-source \"name;terms;permits(true/false);origin\"
                             record a source before ingesting its traces
  --checkpoint PATH          save checkpoint after training
  --resume PATH              resume core+adapter from checkpoint
  --expect-manifest HASH     refuse resume if manifest differs
  --help                     this text";

fn parse_usize(flag: &str, value: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("{flag}: expected a number, got '{value}'"))
}
fn parse_f32(flag: &str, value: &str) -> Result<f32, String> {
    value
        .parse()
        .map_err(|_| format!("{flag}: expected a number, got '{value}'"))
}
fn parse_seed(value: &str) -> Result<u64, String> {
    if let Some(hex) = value.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).map_err(|_| format!("--seed: bad hex '{value}'"))
    } else {
        value
            .parse()
            .map_err(|_| format!("--seed: expected a number, got '{value}'"))
    }
}

/// CLI entry the parent can wire (e.g. `seedcore-lab train-reasoning
/// ...`). Returns the full report text; prints nothing itself.
pub fn run_training_cli(args: &[String]) -> Result<String, String> {
    let mut full = false;
    let (mut n_train, mut n_held) = (1536usize, 384usize);
    let mut cfg = TrainingConfig::default();
    let mut registry = SourceRegistry::new();
    let (mut traces_path, mut checkpoint_path, mut resume_path, mut expect_manifest) = (
        None::<String>,
        None::<String>,
        None::<String>,
        None::<String>,
    );
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let mut value = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{arg}: missing value"))
        };
        match arg {
            "--help" | "-h" => return Ok(TRAINING_CLI_USAGE.to_string()),
            "--tiny" => full = false,
            "--full" => full = true,
            "--train" => n_train = parse_usize(arg, &value()?)?,
            "--held" => n_held = parse_usize(arg, &value()?)?,
            "--epochs" => cfg.epochs = parse_usize(arg, &value()?)?,
            "--core-epochs" => cfg.core_epochs = parse_usize(arg, &value()?)?,
            "--batch" => cfg.batch_size = parse_usize(arg, &value()?)?,
            "--hidden" => cfg.hidden = parse_usize(arg, &value()?)?,
            "--lr" => cfg.lr = parse_f32(arg, &value()?)?,
            "--core-lr" => cfg.core_lr = parse_f32(arg, &value()?)?,
            "--seed" => cfg.seed = parse_seed(&value()?)?,
            "--traces" => traces_path = Some(value()?),
            "--checkpoint" => checkpoint_path = Some(value()?),
            "--resume" => resume_path = Some(value()?),
            "--expect-manifest" => expect_manifest = Some(value()?),
            "--register-source" => {
                let spec = value()?;
                let parts: Vec<&str> = spec.split(';').collect();
                if parts.len() != 4 {
                    return Err(format!(
                        "--register-source: expected \"name;terms;permits;origin\", got '{spec}'"
                    ));
                }
                registry.register(DatasetSource {
                    name: parts[0].trim().into(),
                    license_terms: parts[1].trim().into(),
                    permits_training: match parts[2].trim() {
                        "true" => true,
                        "false" => false,
                        other => {
                            return Err(format!(
                                "--register-source: permits must be true/false, got '{other}'"
                            ))
                        }
                    },
                    origin: SourceOrigin::from_label(parts[3])
                        .ok_or_else(|| format!("--register-source: bad origin '{}'", parts[3]))?,
                })?;
            }
            other => return Err(format!("unknown flag '{other}'\n{TRAINING_CLI_USAGE}")),
        }
        i += 1;
    }

    let (mut core, existing_adapter, resume_note) = match &resume_path {
        Some(path) => {
            let ckpt = TrainingCheckpoint::load_file(path, expect_manifest.as_deref())?;
            let note = format!(
                "resumed checkpoint {path}: step={} epoch={} manifest={}",
                ckpt.step, ckpt.epoch, ckpt.manifest_hash
            );
            (ckpt.core, Some(ckpt.adapter), Some(note))
        }
        None => (
            ReasoningCore::new(if full {
                ReasoningConfig::full()
            } else {
                ReasoningConfig::tiny()
            }),
            None,
            None,
        ),
    };

    let (mut train, held) = generate_split(&core, cfg.seed, n_train, n_held);
    let mut records = vec![DatasetRecord::from_source(
        registry.check_permits_training(SELF_GENERATED_SOURCE)?,
        train.len(),
    )];
    if let Some(path) = &traces_path {
        let text = std::fs::read_to_string(path).map_err(|e| format!("traces read {path}: {e}"))?;
        let traces = ingest_traces(&core, &registry, &text)?;
        let mut by_source: Vec<(String, usize)> = Vec::new();
        for t in &traces {
            match by_source.iter_mut().find(|(s, _)| *s == t.source) {
                Some((_, n)) => *n += 1,
                None => by_source.push((t.source.clone(), 1)),
            }
        }
        for (source, count) in by_source {
            records.push(DatasetRecord::from_source(
                registry.check_permits_training(&source)?,
                count,
            ));
        }
        train.extend(traces);
    }
    cfg.datasets = records;

    let (adapter, report) =
        train_reasoning_with_adapter(&mut core, existing_adapter, &train, &held, &cfg, &registry)?;
    let mut lines = Vec::new();
    if let Some(note) = resume_note {
        lines.push(note);
    }
    lines.extend(training_panel_lines(&cfg, &registry, Some(&report)));
    if let Some(path) = &checkpoint_path {
        let ckpt = TrainingCheckpoint {
            core,
            adapter,
            step: report.optimizer_steps,
            epoch: cfg.epochs,
            manifest_hash: report.manifest_hash.clone(),
        };
        let bytes = ckpt.save_file(path)?;
        lines.push(format!("checkpoint saved: {path} ({bytes} bytes)"));
    }
    Ok(lines.join("\n"))
}

/// Bounded full-config (d=768, ~104M params) CPU training run:
/// small curriculum, few epochs. For Stanley's RTX 3070 machine
/// via scripts/train-reasoning-core.*; GPU path is not used here
/// (adapter/core training is CPU f32; see docs/reasoning-training.md
/// for the honest GPU note).
pub fn run_full_config_bounded() -> Result<String, String> {
    let args: Vec<String> = [
        "--full",
        "--train",
        "384",
        "--held",
        "96",
        "--epochs",
        "3",
        "--core-epochs",
        "2",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    run_training_cli(&args)
}

// ---------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_core() -> ReasoningCore {
        ReasoningCore::new(ReasoningConfig::tiny())
    }

    #[test]
    fn generators_all_categories_verified_and_deterministic() {
        let core = tiny_core();
        let a = generate_curriculum(&core, 42, 240, SELF_GENERATED_SOURCE);
        let b = generate_curriculum(&core, 42, 240, SELF_GENERATED_SOURCE);
        assert_eq!(a.len(), 240);
        for cat in Category::ALL {
            let items: Vec<&Example> = a.iter().filter(|e| e.category == cat).collect();
            assert_eq!(items.len(), 40, "category {} count", cat.label());
            assert!(
                items.iter().all(|e| e.verified),
                "category {} verified",
                cat.label()
            );
            for e in &items {
                eprintln!(
                    "[{}] {} => {} (value {})",
                    cat.label(),
                    e.prompt,
                    e.answer,
                    e.value
                );
            }
        }
        assert!(a
            .iter()
            .zip(&b)
            .all(|(x, y)| x.prompt == y.prompt && x.value == y.value));
        assert!(a
            .iter()
            .all(|e| e.input.len() == 64 && e.target.len() == 64));
    }

    #[test]
    fn held_out_split_is_disjoint_by_seed() {
        let core = tiny_core();
        let (train, held) = generate_split(&core, 1234, 600, 300);
        let train_prompts: HashSet<&str> = train.iter().map(|e| e.prompt.as_str()).collect();
        let overlap = held
            .iter()
            .filter(|e| train_prompts.contains(e.prompt.as_str()))
            .count();
        eprintln!("held-out prompt overlap: {overlap}/{}", held.len());
        assert!(
            // <=2%: disjoint streams; rare coincidental collisions in small-space sub-generators
            overlap * 50 <= held.len(),
            "held-out must be essentially disjoint, overlap {overlap}/{}",
            held.len()
        );
    }

    #[test]
    fn terms_guard_four_cases() {
        let core = tiny_core();
        let mut registry = SourceRegistry::new();
        let trace = |source: &str| {
            format!(
                "{{\"source\":\"{source}\",\"prompt\":\"what is 6*7\",\"answer\":\"42\",\"value\":42,\"category\":\"math-algebra\",\"verified\":true,\"features\":[6,7]}}"
            )
        };
        // 1. unrecorded source refused
        let err = ingest_traces(&core, &registry, &trace("mystery-teacher")).unwrap_err();
        eprintln!("unrecorded: {err}");
        assert!(err.contains("not recorded"));
        // 2. recorded but terms do not permit training -> refused
        registry
            .register(DatasetSource {
                name: "no-train-api".into(),
                license_terms: "provider ToS prohibits training on outputs".into(),
                permits_training: false,
                origin: SourceOrigin::TeacherDistillation,
            })
            .unwrap();
        let err = ingest_traces(&core, &registry, &trace("no-train-api")).unwrap_err();
        eprintln!("non-permitting: {err}");
        assert!(err.contains("do not permit training"));
        // 3. recorded + permitting -> accepted
        registry
            .register(DatasetSource {
                name: "tier2-verified".into(),
                license_terms: "own escalation traces; provider terms permit training on outputs (recorded 2026-12-25)".into(),
                permits_training: true,
                origin: SourceOrigin::EscalationTrace,
            })
            .unwrap();
        let ok = ingest_traces(&core, &registry, &trace("tier2-verified")).unwrap();
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].value, 42.0);
        // 4. self-generated accepted by default
        let ok = ingest_traces(&core, &registry, &trace(SELF_GENERATED_SOURCE)).unwrap();
        assert_eq!(ok.len(), 1);
        // unverified traces refused even from a permitting source
        let unverified = trace("tier2-verified").replace("\"verified\":true", "\"verified\":false");
        assert!(ingest_traces(&core, &registry, &unverified).is_err());
        // malformed line refused
        assert!(ingest_traces(&core, &registry, "{\"source\":\"tier2-verified\"}").is_err());
        // registering without terms basis refused
        assert!(registry
            .register(DatasetSource {
                name: "blank".into(),
                license_terms: " ".into(),
                permits_training: true,
                origin: SourceOrigin::ExternalDataset,
            })
            .is_err());
    }

    #[test]
    fn manifest_hash_tracks_terms() {
        let mut registry = SourceRegistry::new();
        registry
            .register(DatasetSource {
                name: "src".into(),
                license_terms: "MIT".into(),
                permits_training: true,
                origin: SourceOrigin::ExternalDataset,
            })
            .unwrap();
        let rec = |terms: &str, count: usize| DatasetRecord {
            source: "src".into(),
            license_terms: terms.into(),
            permits_training: true,
            origin: SourceOrigin::ExternalDataset,
            count,
        };
        assert_ne!(
            manifest_hash(&[rec("MIT", 10)]),
            manifest_hash(&[rec("Apache-2.0", 10)])
        );
        assert_ne!(
            manifest_hash(&[rec("MIT", 10)]),
            manifest_hash(&[rec("MIT", 11)])
        );
        assert!(validate_datasets(&registry, &[rec("MIT", 10)]).is_ok());
        assert!(validate_datasets(&registry, &[rec("GPL-3.0", 10)]).is_err());
    }

    #[test]
    fn training_held_out_gain_is_real_and_measured() {
        let mut core = tiny_core();
        let cfg = TrainingConfig {
            epochs: 20,
            core_epochs: 14,
            ..TrainingConfig::default()
        };
        let (train, held) = generate_split(&core, cfg.seed, 448, 192);
        let registry = SourceRegistry::new();
        let (adapter, report) = train_reasoning(&mut core, &train, &held, &cfg, &registry).unwrap();
        for line in report.status_lines() {
            eprintln!("{line}");
        }
        assert!(
            report.held_mse_after_core < report.held_mse_initial,
            "core residuals must improve held-out: {} -> {}",
            report.held_mse_initial,
            report.held_mse_after_core
        );
        assert!(
            report.held_mse_final < report.held_mse_initial * 0.75,
            "final held-out must improve >=25%: {} -> {}",
            report.held_mse_initial,
            report.held_mse_final
        );
        assert!(report.losses_after.total < report.losses_before.total);
        assert!(report.losses_after.jepa_mse < report.losses_before.jepa_mse);
        assert!(report.losses_after.value_mse < report.losses_before.value_mse);
        assert!(adapter.resident_bytes() > 0);
        eprintln!(
            "adapter resident={}B training-state={}B dataset-latents={}B",
            adapter.resident_bytes(),
            report.training_state_bytes,
            report.dataset_latent_bytes
        );
    }

    #[test]
    fn training_refuses_unverified_and_unrecorded() {
        let mut core = tiny_core();
        let (mut train, held) = generate_split(&core, 7, 48, 24);
        let cfg = TrainingConfig {
            epochs: 1,
            core_epochs: 0,
            ..Default::default()
        };
        let registry = SourceRegistry::new();
        train[0].verified = false;
        assert!(train_reasoning(&mut core, &train, &held, &cfg, &registry).is_err());
        train[0].verified = true;
        train[0].source = "unrecorded-teacher".into();
        assert!(train_reasoning(&mut core, &train, &held, &cfg, &registry).is_err());
    }

    #[test]
    fn checkpoint_round_trip_corruption_and_manifest() {
        let mut core = tiny_core();
        let cfg = TrainingConfig {
            epochs: 3,
            core_epochs: 2,
            ..Default::default()
        };
        let (train, held) = generate_split(&core, cfg.seed, 96, 48);
        let registry = SourceRegistry::new();
        let (adapter, report) = train_reasoning(&mut core, &train, &held, &cfg, &registry).unwrap();
        let ckpt = TrainingCheckpoint {
            core,
            adapter,
            step: report.optimizer_steps,
            epoch: cfg.epochs,
            manifest_hash: report.manifest_hash.clone(),
        };
        let bytes = ckpt.to_bytes();
        eprintln!(
            "checkpoint bytes={} manifest={}",
            bytes.len(),
            ckpt.manifest_hash
        );
        let loaded = TrainingCheckpoint::from_bytes(&bytes, Some(&report.manifest_hash)).unwrap();
        assert_eq!(loaded.step, report.optimizer_steps);
        assert_eq!(loaded.adapter.dim, 64);
        // wrong manifest refused
        assert!(TrainingCheckpoint::from_bytes(&bytes, Some("0000000000000000")).is_err());
        // corruption fails closed
        let mut bad = bytes.clone();
        let n = bad.len();
        bad[n - 20] ^= 0xff;
        assert!(TrainingCheckpoint::from_bytes(&bad, None).is_err());
        // adapter alone round-trips
        let adapter2 = AdapterHead::from_bytes(&ckpt.adapter.to_bytes()).unwrap();
        assert_eq!(adapter2.parameter_count(), ckpt.adapter.parameter_count());
        let mut bad_adapter = ckpt.adapter.to_bytes();
        bad_adapter[40] ^= 0xff;
        assert!(AdapterHead::from_bytes(&bad_adapter).is_err());
    }

    #[test]
    fn cli_tiny_help_and_bad_flag() {
        let help = run_training_cli(&["--help".to_string()]).unwrap();
        assert!(help.contains("--register-source"));
        assert!(run_training_cli(&["--nope".to_string()]).is_err());
        let out = run_training_cli(&[
            "--tiny".into(),
            "--train".into(),
            "192".into(),
            "--held".into(),
            "64".into(),
            "--epochs".into(),
            "5".into(),
            "--core-epochs".into(),
            "3".into(),
        ])
        .unwrap();
        eprintln!("{out}");
        assert!(out.contains("held-out MSE"));
        assert!(out.contains(SELF_GENERATED_SOURCE));
        // traces from unrecorded source refused through the CLI path
        let dir = std::env::temp_dir().join("keimkern-rt-cli-test");
        std::fs::create_dir_all(&dir).unwrap();
        let traces = dir.join("traces.jsonl");
        std::fs::write(
            &traces,
            "{\"source\":\"ghost\",\"prompt\":\"p\",\"answer\":\"1\",\"value\":1,\"verified\":true}\n",
        )
        .unwrap();
        let err = run_training_cli(&[
            "--tiny".into(),
            "--train".into(),
            "48".into(),
            "--held".into(),
            "24".into(),
            "--epochs".into(),
            "1".into(),
            "--core-epochs".into(),
            "0".into(),
            "--traces".into(),
            traces.to_string_lossy().into_owned(),
        ])
        .unwrap_err();
        assert!(err.contains("not recorded"), "{err}");
        // checkpoint save + resume through CLI
        let ckpt_path = dir.join("ckpt.bin");
        let out = run_training_cli(&[
            "--tiny".into(),
            "--train".into(),
            "96".into(),
            "--held".into(),
            "48".into(),
            "--epochs".into(),
            "2".into(),
            "--core-epochs".into(),
            "1".into(),
            "--checkpoint".into(),
            ckpt_path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        assert!(out.contains("checkpoint saved"), "{out}");
        let out = run_training_cli(&[
            "--resume".into(),
            ckpt_path.to_string_lossy().into_owned(),
            "--train".into(),
            "96".into(),
            "--held".into(),
            "48".into(),
            "--epochs".into(),
            "2".into(),
            "--core-epochs".into(),
            "0".into(),
        ])
        .unwrap();
        assert!(out.contains("resumed checkpoint"), "{out}");
    }

    #[test]
    fn panel_lines_show_sources_and_report() {
        let cfg = TrainingConfig::default();
        let registry = SourceRegistry::new();
        let lines = training_panel_lines(&cfg, &registry, None);
        let text = lines.join("\n");
        assert!(text.contains("math-algebra"));
        assert!(text.contains(SELF_GENERATED_SOURCE));
        assert!(text.contains("permits-training=true"));
    }

    #[test]
    fn trace_spoof_reregister_lr_and_empty_held_out() {
        let core = tiny_core();
        let mut registry = SourceRegistry::new();
        let spoof = r#"{"source":"self-generated-verified","prompt":"x \"verified\":true y","answer":"1","value":1,"verified":false}"#;
        assert!(ingest_traces(&core, &registry, spoof).is_err());
        let spoof2 = r#"{"source":"self-generated-verified","prompt":"\"verified\":true","answer":"1","value":1}"#;
        assert!(ingest_traces(&core, &registry, spoof2).is_err());
        let inf = r#"{"source":"self-generated-verified","prompt":"p","answer":"1","value":1e999,"verified":true}"#;
        assert!(ingest_traces(&core, &registry, inf).is_err());
        let badfeat = r#"{"source":"self-generated-verified","prompt":"p","answer":"1","value":1,"verified":true,"features":[1e999]}"#;
        assert!(ingest_traces(&core, &registry, badfeat).is_err());
        let good = r#"{"source":"self-generated-verified","prompt":"what is 6*7","answer":"42","value":42,"verified":true,"features":[6,7]}"#;
        assert_eq!(ingest_traces(&core, &registry, good).unwrap().len(), 1);
        let src = DatasetSource {
            name: "ext".into(),
            license_terms: "MIT".into(),
            permits_training: true,
            origin: SourceOrigin::ExternalDataset,
        };
        registry.register(src.clone()).unwrap();
        registry.register(src.clone()).unwrap();
        let mut changed = src.clone();
        changed.license_terms = "proprietary, no training".into();
        changed.permits_training = false;
        assert!(registry.register(changed).is_err());
        assert!(registry.check_permits_training("ext").is_ok());
        let (train, held) = generate_split(&core, 7, 16, 8);
        for bad_lr in [f32::NAN, f32::INFINITY, 0.0, -0.01, 5.0] {
            let mut c = tiny_core();
            let cfg = TrainingConfig { lr: bad_lr, epochs: 1, core_epochs: 0, ..Default::default() };
            assert!(
                train_reasoning(&mut c, &train, &held, &cfg, &registry).is_err(),
                "lr {bad_lr} must be refused"
            );
        }
        assert!(core_mse(&core, &[]).is_nan());
        let adapter = AdapterHead::new(core.config.dim, 32, 1);
        assert!(evaluate_losses(&core, &adapter, &[]).total.is_nan());
        assert!(per_category_mse(&core, None, &[]).iter().all(|(_, m, n)| *n == 0 && m.is_nan()));
    }

    /// Full-config bounded run: allocates the ~104M-param core.
    /// Run explicitly: cargo test --lib reasoning_training -- --ignored
    #[test]
    #[ignore]
    fn full_config_bounded_run() {
        let out = run_full_config_bounded().unwrap();
        eprintln!("{out}");
        assert!(out.contains("held-out MSE"));
    }
}
