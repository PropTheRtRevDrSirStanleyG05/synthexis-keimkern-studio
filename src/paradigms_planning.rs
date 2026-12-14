//! Inference/planning paradigms for KeimKern: diffusion LM head, latent
//! MCTS, verifier-guided test-time compute, self-distillation /
//! self-consistency, and Bayesian uncertainty routing.
//!
//! Standalone on purpose: no crate dependencies, own RNG, so it can be
//! included with `#[path]` from an example and run with plain `rustc -O`,
//! and unit-tested with `rustc --test`, without touching `lib.rs` while
//! other work is in flight. Wiring into the conductor / coding harness is
//! a follow-up; see `docs/paradigms-planning.md` for fit, cost, and the
//! honest win/lose evidence from `examples/paradigms_planning.rs`.
//!
//! Matched-bytes discipline used throughout the ablations: every method
//! in a comparison shares the same learned-parameter tables; extra
//! state a method needs (MCTS tree, Beta posteriors, verifier) is
//! counted and reported rather than hidden.

#![allow(dead_code)]

// ---------------------------------------------------------------- RNG

/// Deterministic xorshift64* RNG with Box-Muller Gaussians. Same seed =>
/// same stream on every platform (integer ops + f32 math only).
pub struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng {
            state: seed.max(1),
            spare: None,
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
    pub fn gauss(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.uniform().max(1e-9);
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let t = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * t.sin());
        r * t.cos()
    }
    /// Gamma(shape, 1) via Marsaglia-Tsang; used for Beta sampling.
    pub fn gamma(&mut self, shape: f32) -> f32 {
        if shape < 1.0 {
            let u = self.uniform().max(1e-9);
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.gauss();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.uniform().max(1e-9);
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }
    pub fn beta(&mut self, a: f32, b: f32) -> f32 {
        let x = self.gamma(a);
        let y = self.gamma(b);
        if x + y <= 0.0 {
            0.5
        } else {
            x / (x + y)
        }
    }
}

pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut e: Vec<f32> = logits.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    for x in e.iter_mut() {
        *x /= s;
    }
    e
}

// ------------------------------------------------- 1. Diffusion LM head
//
// Discrete diffusion / MaskGIT-style iterative denoising over a token
// sequence, against autoregressive single-pass decoding, sharing the
// exact same scorer tables (matched bytes):
//   score(seq) = sum_i unary[i][tok_i] + sum_i pair[tok_i][tok_{i+1}]
// `unary` is the prompt-conditioned head output (what a Chimera state +
// LM head would emit per position); `pair` is the learned local
// compatibility. AR greedy commits left-to-right and can never revise;
// beam search keeps B left-to-right hypotheses; diffusion starts from a
// uniform (fully masked) distribution at every position and iteratively
// denoises all positions in parallel, annealing the coupling strength
// and temperature, so right context and global constraints can move
// early tokens. A final ICM (iterated conditional modes) polish sweep
// hardens the result. Compute is counted in position-evaluations
// (one = scoring all vocab logits at one position) and serial depth
// (positions in a diffusion step are parallel; AR positions are not).

pub struct ChainScorer {
    pub vocab: usize,
    /// pair[a][b]: compatibility of b following a.
    pub pair: Vec<Vec<f32>>,
}

impl ChainScorer {
    /// Chain where token b may follow a iff (b - a) mod vocab in {0, 1}:
    /// a stand-in for strongly locally-constrained text (code syntax,
    /// structured patches) where one wrong token poisons its neighbours.
    pub fn delta_chain(vocab: usize, good: f32, bad: f32) -> Self {
        let mut pair = vec![vec![bad; vocab]; vocab];
        for a in 0..vocab {
            pair[a][a] = good;
            pair[a][(a + 1) % vocab] = good;
        }
        ChainScorer { vocab, pair }
    }
    pub fn learned_bytes(&self) -> usize {
        self.vocab * self.vocab * 4
    }
    pub fn violations(&self, seq: &[usize]) -> usize {
        seq.windows(2)
            .filter(|w| self.pair[w[0]][w[1]] < 0.0)
            .count()
    }
    pub fn score(&self, unary: &[Vec<f32>], seq: &[usize]) -> f32 {
        let mut s: f32 = seq.iter().enumerate().map(|(i, &t)| unary[i][t]).sum();
        for w in seq.windows(2) {
            s += self.pair[w[0]][w[1]];
        }
        s
    }
}

#[derive(Clone, Debug)]
pub struct DecodeResult {
    pub seq: Vec<usize>,
    /// Position-evaluations (vocab-logit scorings at one position).
    pub evals: usize,
    /// Sequential steps if positions within a step run in parallel.
    pub serial_depth: usize,
}

fn anchored(anchors: &[(usize, usize)], i: usize) -> Option<usize> {
    anchors.iter().find(|&&(p, _)| p == i).map(|&(_, t)| t)
}

/// Autoregressive single-pass greedy: the baseline KeimKern ships today.
pub fn ar_greedy(
    scorer: &ChainScorer,
    unary: &[Vec<f32>],
    anchors: &[(usize, usize)],
) -> DecodeResult {
    let l = unary.len();
    let mut seq = vec![0usize; l];
    for i in 0..l {
        if let Some(t) = anchored(anchors, i) {
            seq[i] = t;
            continue;
        }
        let mut logits = unary[i].clone();
        if i > 0 {
            for v in 0..scorer.vocab {
                logits[v] += scorer.pair[seq[i - 1]][v];
            }
        }
        seq[i] = argmax(&logits);
    }
    DecodeResult {
        seq,
        evals: l,
        serial_depth: l,
    }
}

/// AR beam search: the matched-compute AR control. Same tables, B
/// hypotheses, still strictly left-to-right (right anchors only bite
/// when the beam reaches them).
pub fn ar_beam(
    scorer: &ChainScorer,
    unary: &[Vec<f32>],
    anchors: &[(usize, usize)],
    width: usize,
) -> DecodeResult {
    let l = unary.len();
    let mut beams: Vec<(f32, Vec<usize>)> = vec![(0.0, Vec::new())];
    for i in 0..l {
        let mut cand: Vec<(f32, Vec<usize>)> = Vec::new();
        for (sc, seq) in &beams {
            let prev = seq.last().copied();
            let add = |v: usize| unary[i][v] + prev.map_or(0.0, |p| scorer.pair[p][v]);
            if let Some(t) = anchored(anchors, i) {
                let mut s2 = seq.clone();
                s2.push(t);
                cand.push((sc + add(t), s2));
            } else {
                for v in 0..scorer.vocab {
                    let mut s2 = seq.clone();
                    s2.push(v);
                    cand.push((sc + add(v), s2));
                }
            }
        }
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        cand.truncate(width.max(1));
        beams = cand;
    }
    DecodeResult {
        seq: beams[0].1.clone(),
        evals: l * width.max(1),
        serial_depth: l,
    }
}

/// Optional global constraint diffusion can be guided by and AR cannot
/// see until the sequence is finished: sum(seq) mod modulus == target
/// (stand-in for checksums, exact-count / budget constraints in patches).
#[derive(Clone, Copy)]
pub struct GlobalConstraint {
    pub modulus: usize,
    pub target: usize,
    pub weight: f32,
}

/// Iterative denoising: `steps` parallel mean-field updates with annealed
/// coupling/temperature, optional global-constraint guidance, then
/// `polish` ICM sweeps. Anchors are clamped throughout (infill mode).
pub fn diffusion_denoise(
    scorer: &ChainScorer,
    unary: &[Vec<f32>],
    anchors: &[(usize, usize)],
    steps: usize,
    polish: usize,
    global: Option<GlobalConstraint>,
) -> DecodeResult {
    let l = unary.len();
    let v = scorer.vocab;
    let mut p = vec![vec![1.0 / v as f32; v]; l];
    for &(i, t) in anchors {
        p[i] = vec![0.0; v];
        p[i][t] = 1.0;
    }
    for step in 0..steps {
        let frac = (step + 1) as f32 / steps.max(1) as f32;
        let lambda = 2.2 * frac; // neighbour coupling ramps in as noise falls
        let temp = 1.2 - 0.9 * frac;
        // Expected token sum, for global-constraint guidance gradient.
        let exp_sum: f32 = p
            .iter()
            .map(|pi| {
                pi.iter()
                    .enumerate()
                    .map(|(t, &q)| t as f32 * q)
                    .sum::<f32>()
            })
            .sum();
        let mut next = p.clone();
        for i in 0..l {
            if anchored(anchors, i).is_some() {
                continue;
            }
            let mut logits = unary[i].clone();
            if i > 0 {
                for b in 0..v {
                    let vote: f32 = (0..v).map(|a| p[i - 1][a] * scorer.pair[a][b]).sum();
                    logits[b] += lambda * vote;
                }
            }
            if i + 1 < l {
                for a in 0..v {
                    let vote: f32 = (0..v).map(|b| scorer.pair[a][b] * p[i + 1][b]).sum();
                    logits[a] += lambda * vote;
                }
            }
            if let Some(g) = global {
                // Guidance: reward moving expected sum toward a value
                // congruent to target (mod modulus). Fourier potential
                // -cos(2pi (S-target)/m); gradient wrt choosing token t
                // at this position, relative to its current expectation.
                let cur: f32 = p[i].iter().enumerate().map(|(t, &q)| t as f32 * q).sum();
                let phase =
                    2.0 * std::f32::consts::PI * (exp_sum - g.target as f32) / g.modulus as f32;
                let grad = phase.sin() * 2.0 * std::f32::consts::PI / g.modulus as f32;
                for t in 0..v {
                    // 0.1 factor: one global equation should nudge the
                    // sequence, not override every unary/pairwise term.
                    logits[t] -= 0.1 * g.weight * frac * grad * (t as f32 - cur);
                }
            }
            for x in logits.iter_mut() {
                *x /= temp;
            }
            next[i] = softmax(&logits);
        }
        p = next;
    }
    let mut seq: Vec<usize> = p.iter().map(|pi| argmax(pi)).collect();
    for &(i, t) in anchors {
        seq[i] = t;
    }
    // ICM polish: hard conditional-mode sweeps, both neighbours visible.
    for _ in 0..polish {
        for i in 0..l {
            if anchored(anchors, i).is_some() {
                continue;
            }
            let mut logits = unary[i].clone();
            if i > 0 {
                for b in 0..v {
                    logits[b] += scorer.pair[seq[i - 1]][b];
                }
            }
            if i + 1 < l {
                for a in 0..v {
                    logits[a] += scorer.pair[a][seq[i + 1]];
                }
            }
            if let Some(g) = global {
                let others: usize = seq
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, &t)| t)
                    .sum();
                for t in 0..v {
                    if (others + t) % g.modulus == g.target {
                        logits[t] += g.weight;
                    }
                }
            }
            seq[i] = argmax(&logits);
        }
    }
    DecodeResult {
        seq,
        evals: (steps + polish) * l,
        serial_depth: steps + polish,
    }
}

// ------------------------------------------------------ 2. Latent MCTS
//
// Tree search over latent actions with a JEPA-style energy value:
// E(s) = distance from predicted latent state to goal latent. The
// planner never sees the true environment; it rolls the learned
// predictor f(s, a) -> s' (here a grid transition model, optionally
// with model error) and scores leaves by energy. Greedy = 1-step
// energy descent, replanned every step (MPC style). MCTS = UCT over
// the same predictor, executed either open-loop (plan once) or
// replanned each step. Matched bytes: identical predictor; the tree
// is transient search state, counted in nodes.

#[derive(Clone)]
pub struct GridWorld {
    pub w: i32,
    pub h: i32,
    pub walls: Vec<(i32, i32)>,
    pub goal: (i32, i32),
}

pub const ACTIONS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

impl GridWorld {
    /// Wall with a single gap: greedy energy descent walks into the
    /// wall and stalls; the gap is a deliberate energy increase.
    pub fn trap() -> Self {
        let mut walls = Vec::new();
        for y in 0..11 {
            if y != 9 {
                walls.push((6, y));
            }
        }
        GridWorld {
            w: 13,
            h: 11,
            walls,
            goal: (11, 5),
        }
    }
    pub fn open() -> Self {
        GridWorld {
            w: 13,
            h: 11,
            walls: Vec::new(),
            goal: (11, 5),
        }
    }
    fn blocked(&self, x: i32, y: i32) -> bool {
        x < 0 || y < 0 || x >= self.w || y >= self.h || self.walls.contains(&(x, y))
    }
    /// True dynamics (also the predictor's dynamics when model_noise=0).
    pub fn step(&self, s: (i32, i32), a: usize) -> (i32, i32) {
        let (dx, dy) = ACTIONS[a];
        let n = (s.0 + dx, s.1 + dy);
        if self.blocked(n.0, n.1) {
            s
        } else {
            n
        }
    }
    /// JEPA energy: latent distance to goal. Lower is better.
    pub fn energy(&self, s: (i32, i32)) -> f32 {
        let dx = (s.0 - self.goal.0) as f32;
        let dy = (s.1 - self.goal.1) as f32;
        (dx * dx + dy * dy).sqrt()
    }
}

/// Predictor with model error: with prob `noise` the predicted
/// transition slips to a perpendicular action (the planner's world
/// model is wrong; the real env still executes the chosen action).
fn predict(world: &GridWorld, s: (i32, i32), a: usize, noise: f32, rng: &mut Rng) -> (i32, i32) {
    if noise > 0.0 && rng.uniform() < noise {
        let slip = if a < 2 {
            2 + rng.range(2)
        } else {
            rng.range(2)
        };
        world.step(s, slip)
    } else {
        world.step(s, a)
    }
}

/// One greedy action: minimise predicted energy after one step.
pub fn greedy_action(world: &GridWorld, s: (i32, i32), model_noise: f32, rng: &mut Rng) -> usize {
    let mut best = 0;
    let mut best_e = f32::INFINITY;
    for a in 0..4 {
        let e = world.energy(predict(world, s, a, model_noise, rng));
        if e < best_e {
            best_e = e;
            best = a;
        }
    }
    best
}

struct Node {
    state: (i32, i32),
    visits: u32,
    value: f32,
    children: [Option<usize>; 4],
    parent: Option<usize>,
}

/// UCT MCTS in latent space. Returns (best first action, nodes created).
/// Leaf value = -energy(leaf) - 0.05*depth + goal bonus, from a greedy
/// energy-descent rollout under the (possibly wrong) predictor.
pub fn mcts_action(
    world: &GridWorld,
    root: (i32, i32),
    sims: usize,
    horizon: usize,
    c_uct: f32,
    model_noise: f32,
    rng: &mut Rng,
) -> (usize, usize) {
    let mut nodes: Vec<Node> = vec![Node {
        state: root,
        visits: 0,
        value: 0.0,
        children: [None; 4],
        parent: None,
    }];
    for _ in 0..sims {
        // Selection: descend by UCT until an unexpanded action or leaf.
        let mut idx = 0usize;
        let mut depth = 0usize;
        loop {
            if nodes[idx].state == world.goal || depth >= horizon {
                break;
            }
            let unexpanded: Vec<usize> = (0..4)
                .filter(|&a| nodes[idx].children[a].is_none())
                .collect();
            if !unexpanded.is_empty() {
                let a = unexpanded[rng.range(unexpanded.len())];
                let ns = predict(world, nodes[idx].state, a, model_noise, rng);
                nodes.push(Node {
                    state: ns,
                    visits: 0,
                    value: 0.0,
                    children: [None; 4],
                    parent: Some(idx),
                });
                let child = nodes.len() - 1;
                nodes[idx].children[a] = Some(child);
                idx = child;
                depth += 1;
                break;
            }
            let parent_visits = nodes[idx].visits.max(1) as f32;
            let mut best_a = 0;
            let mut best_u = f32::NEG_INFINITY;
            for a in 0..4 {
                let ch = &nodes[nodes[idx].children[a].unwrap()];
                let q = ch.value / ch.visits.max(1) as f32;
                let u = q + c_uct * (parent_visits.ln() / ch.visits.max(1) as f32).sqrt();
                if u > best_u {
                    best_u = u;
                    best_a = a;
                }
            }
            idx = nodes[idx].children[best_a].unwrap();
            depth += 1;
        }
        // Rollout: epsilon-greedy energy descent under the predictor.
        // Pure greedy rollouts are deceptive in trap worlds (every
        // rollout stalls at the wall, so no leaf ever signals the gap);
        // epsilon exploration is what lets the tree discover detours.
        let mut s = nodes[idx].state;
        let mut d = depth;
        while s != world.goal && d < horizon {
            let a = if rng.uniform() < 0.25 {
                rng.range(4)
            } else {
                greedy_action(world, s, model_noise, rng)
            };
            s = predict(world, s, a, model_noise, rng);
            d += 1;
        }
        let reward = -world.energy(s) - 0.05 * d as f32 + if s == world.goal { 10.0 } else { 0.0 };
        // Backpropagate.
        let mut cur = Some(idx);
        while let Some(i) = cur {
            nodes[i].visits += 1;
            nodes[i].value += reward;
            cur = nodes[i].parent;
        }
    }
    // Most-visited root child wins (robust to value noise).
    let mut best_a = 0;
    let mut best_v = 0u32;
    for a in 0..4 {
        if let Some(ch) = nodes[0].children[a] {
            if nodes[ch].visits > best_v {
                best_v = nodes[ch].visits;
                best_a = a;
            }
        }
    }
    (best_a, nodes.len())
}

#[derive(Clone, Debug)]
pub struct EpisodeResult {
    pub reached: bool,
    pub steps: usize,
    pub planner_evals: usize, // predictor calls, roughly
}

/// Execute in the true env. `policy`: 0 = greedy replan, 1 = MCTS
/// replan every step, 2 = MCTS open-loop (plan a full action sequence
/// once by repeatedly taking the tree's best action in simulation,
/// then execute blind).
pub fn run_episode(
    world: &GridWorld,
    start: (i32, i32),
    policy: u8,
    sims: usize,
    model_noise: f32,
    max_steps: usize,
    rng: &mut Rng,
) -> EpisodeResult {
    let mut s = start;
    let mut evals = 0usize;
    if policy == 2 {
        // Open-loop plan in the predictor, then execute without feedback.
        let mut plan = Vec::new();
        let mut sim_s = start;
        for _ in 0..max_steps {
            if sim_s == world.goal {
                break;
            }
            let (a, nodes) = mcts_action(world, sim_s, sims, 40, 2.0, model_noise, rng);
            evals += nodes;
            plan.push(a);
            sim_s = predict(world, sim_s, a, model_noise, rng);
        }
        for (i, &a) in plan.iter().enumerate() {
            s = world.step(s, a);
            if s == world.goal {
                return EpisodeResult {
                    reached: true,
                    steps: i + 1,
                    planner_evals: evals,
                };
            }
        }
        return EpisodeResult {
            reached: s == world.goal,
            steps: plan.len(),
            planner_evals: evals,
        };
    }
    for step in 0..max_steps {
        if s == world.goal {
            return EpisodeResult {
                reached: true,
                steps: step,
                planner_evals: evals,
            };
        }
        let a = if policy == 0 {
            evals += 4;
            greedy_action(world, s, model_noise, rng)
        } else {
            let (a, nodes) = mcts_action(world, s, sims, 40, 2.0, model_noise, rng);
            evals += nodes;
            a
        };
        s = world.step(s, a);
    }
    EpisodeResult {
        reached: s == world.goal,
        steps: max_steps,
        planner_evals: evals,
    }
}

// ------------------------------------------- 3. Verifier-guided TTC
//
// Best-of-k sampling scored by a verifier (in KeimKern: the patch
// harness executing tests — zero learned bytes, cost is compute),
// against single-sample and majority vote at the same k. Candidates:
// correct with prob p; wrong answers either fall into one systematic
// wrong mode (share `systematic`) or are unique. The verifier scores
// correct ~ N(mu_c, sigma), wrong ~ N(mu_w, sigma); on "blind spot"
// problems the systematic wrong answer scores like a correct one
// (plausible patch, weak tests) — the regime where optimising the
// verifier actively hurts (Goodhart / optimiser's curse).

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    /// 0 = correct, 1 = systematic wrong mode, >=2 = unique wrong.
    pub answer: usize,
    pub verifier_score: f32,
}

#[derive(Clone, Copy)]
pub struct VerifierParams {
    pub mu_correct: f32,
    pub mu_wrong: f32,
    pub sigma: f32,
    /// Extra score the systematic wrong mode gets on blind-spot problems.
    pub blind_spot_boost: f32,
}

pub fn sample_candidates(
    rng: &mut Rng,
    k: usize,
    p_correct: f32,
    systematic_share: f32,
    blind_spot: bool,
    vp: &VerifierParams,
) -> Vec<Candidate> {
    let mut out = Vec::with_capacity(k);
    let mut next_unique = 2usize;
    for _ in 0..k {
        let answer = if rng.uniform() < p_correct {
            0
        } else if rng.uniform() < systematic_share {
            1
        } else {
            let a = next_unique;
            next_unique += 1;
            a
        };
        let mu = if answer == 0 {
            vp.mu_correct
        } else if answer == 1 && blind_spot {
            vp.mu_wrong + vp.blind_spot_boost
        } else {
            vp.mu_wrong
        };
        out.push(Candidate {
            answer,
            verifier_score: mu + vp.sigma * rng.gauss(),
        });
    }
    out
}

pub fn select_single(cands: &[Candidate]) -> usize {
    cands[0].answer
}

/// Plurality vote; ties broken by first occurrence (deterministic).
pub fn select_majority(cands: &[Candidate]) -> usize {
    let mut counts: Vec<(usize, usize, usize)> = Vec::new(); // answer, count, first idx
    for (i, c) in cands.iter().enumerate() {
        if let Some(e) = counts.iter_mut().find(|e| e.0 == c.answer) {
            e.1 += 1;
        } else {
            counts.push((c.answer, 1, i));
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));
    counts[0].0
}

/// Best-of-k: highest verifier score wins.
pub fn select_best_of_k(cands: &[Candidate]) -> usize {
    cands
        .iter()
        .max_by(|a, b| a.verifier_score.partial_cmp(&b.verifier_score).unwrap())
        .unwrap()
        .answer
}

/// Hybrid: sum verifier scores per distinct answer, pick the best total
/// (majority vote weighted by verifier confidence).
pub fn select_verifier_majority(cands: &[Candidate]) -> usize {
    let mut totals: Vec<(usize, f32)> = Vec::new();
    for c in cands {
        if let Some(e) = totals.iter_mut().find(|e| e.0 == c.answer) {
            e.1 += c.verifier_score;
        } else {
            totals.push((c.answer, c.verifier_score));
        }
    }
    totals
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap()
        .0
}

// --------------------------------- 4. Self-distillation / consistency
//
// Softmax linear classifier (stand-in for a seeded expert head) trained
// on a small labelled set, then self-trained on an unlabelled pool:
//   Plain       — hard pseudo-labels for every pool example.
//   Consistency — keep only examples where two augmented views agree
//                 AND confidence clears a threshold (self-consistency
//                 filter), hard pseudo-labels.
//   Soft        — temperature-softened own predictions as targets for
//                 every pool example (classic self-distillation).
// Same parameter count in all arms (matched bytes); consistency costs
// two extra forward passes over the pool.

pub struct SoftmaxClassifier {
    pub dim: usize,
    pub classes: usize,
    pub w: Vec<Vec<f32>>, // [dim][classes]
    pub b: Vec<f32>,
}

impl SoftmaxClassifier {
    pub fn new(dim: usize, classes: usize) -> Self {
        SoftmaxClassifier {
            dim,
            classes,
            w: vec![vec![0.0; classes]; dim],
            b: vec![0.0; classes],
        }
    }
    pub fn learned_bytes(&self) -> usize {
        (self.dim * self.classes + self.classes) * 4
    }
    pub fn probs(&self, x: &[f32]) -> Vec<f32> {
        let mut logits = self.b.clone();
        for d in 0..self.dim {
            for c in 0..self.classes {
                logits[c] += x[d] * self.w[d][c];
            }
        }
        softmax(&logits)
    }
    pub fn predict(&self, x: &[f32]) -> usize {
        argmax(&self.probs(x))
    }
    pub fn accuracy(&self, xs: &[Vec<f32>], ys: &[usize]) -> f32 {
        let ok = xs
            .iter()
            .zip(ys)
            .filter(|(x, &y)| self.predict(x) == y)
            .count();
        ok as f32 / xs.len().max(1) as f32
    }
    /// Full-batch gradient descent on soft targets `targets` (rows sum
    /// to 1). Deterministic given the data.
    pub fn train(
        &mut self,
        xs: &[Vec<f32>],
        targets: &[Vec<f32>],
        epochs: usize,
        lr: f32,
        l2: f32,
    ) {
        let n = xs.len() as f32;
        for _ in 0..epochs {
            let mut gw = vec![vec![0.0f32; self.classes]; self.dim];
            let mut gb = vec![0.0f32; self.classes];
            for (x, t) in xs.iter().zip(targets) {
                let p = self.probs(x);
                for c in 0..self.classes {
                    let g = (p[c] - t[c]) / n;
                    gb[c] += g;
                    for d in 0..self.dim {
                        gw[d][c] += x[d] * g;
                    }
                }
            }
            for d in 0..self.dim {
                for c in 0..self.classes {
                    self.w[d][c] -= lr * (gw[d][c] + l2 * self.w[d][c]);
                }
            }
            for c in 0..self.classes {
                self.b[c] -= lr * gb[c];
            }
        }
    }
}

pub fn one_hot(class: usize, classes: usize) -> Vec<f32> {
    let mut v = vec![0.0; classes];
    v[class] = 1.0;
    v
}

#[derive(Clone, Copy, PartialEq)]
pub enum SelfTrainMode {
    Plain,
    Consistency { tau: f32, aug_sigma: f32 },
    Soft { temperature: f32 },
}

/// One round of self-training. Returns (new classifier, pool examples
/// actually used). Labelled data is always included at weight 1.
pub fn self_train(
    base: &SoftmaxClassifier,
    labelled_x: &[Vec<f32>],
    labelled_y: &[usize],
    pool_x: &[Vec<f32>],
    mode: SelfTrainMode,
    epochs: usize,
    rng: &mut Rng,
) -> (SoftmaxClassifier, usize) {
    let classes = base.classes;
    let mut xs: Vec<Vec<f32>> = labelled_x.to_vec();
    let mut targets: Vec<Vec<f32>> = labelled_y.iter().map(|&y| one_hot(y, classes)).collect();
    let mut used = 0usize;
    for x in pool_x {
        let p = base.probs(x);
        let pred = argmax(&p);
        match mode {
            SelfTrainMode::Plain => {
                xs.push(x.clone());
                targets.push(one_hot(pred, classes));
                used += 1;
            }
            SelfTrainMode::Consistency { tau, aug_sigma } => {
                let view = |rng: &mut Rng| -> Vec<f32> {
                    x.iter().map(|&v| v + aug_sigma * rng.gauss()).collect()
                };
                let pa = base.probs(&view(rng));
                let pb = base.probs(&view(rng));
                if argmax(&pa) == argmax(&pb) && p[pred] >= tau {
                    xs.push(x.clone());
                    targets.push(one_hot(pred, classes));
                    used += 1;
                }
            }
            SelfTrainMode::Soft { temperature } => {
                let logits: Vec<f32> = p.iter().map(|&q| q.max(1e-9).ln() / temperature).collect();
                xs.push(x.clone());
                targets.push(softmax(&logits));
                used += 1;
            }
        }
    }
    let mut model = SoftmaxClassifier::new(base.dim, classes);
    model.train(&xs, &targets, epochs, 0.5, 1e-3);
    (model, used)
}

/// Consistency keep-mask, exposed for unit tests / reuse.
pub fn consistency_keep(pa: &[f32], pb: &[f32], conf: f32, tau: f32) -> bool {
    argmax(pa) == argmax(pb) && conf >= tau
}

// ------------------------------------- 5. Bayesian uncertainty routing
//
// Conductor routing over seeded experts where each expert's success
// probability (per context cluster) is a Beta posterior instead of a
// point estimate. Strategies:
//   Point          — argmax observed success rate (winner's curse when
//                    calibration counts are small/unequal).
//   PosteriorMean  — argmax posterior mean (shrinkage toward prior).
//   Lcb(k)         — argmax mean - k*std (risk-averse; for asymmetric
//                    failure cost).
//   Thompson       — sample each posterior, argmax (exploration; only
//                    pays off over repeated routing decisions).
//   Fallback       — if the best posterior is too uncertain (std above
//                    threshold), route to a reliable generalist instead.
// Matched bytes: point routing is charged the same storage (mean +
// count = 8 B/expert-cluster) as the posterior (alpha + beta = 8 B);
// the difference is purely how the decision uses uncertainty.

#[derive(Clone, Copy, Debug)]
pub struct BetaPosterior {
    pub alpha: f32,
    pub beta: f32,
}

impl BetaPosterior {
    pub fn new(prior_alpha: f32, prior_beta: f32) -> Self {
        BetaPosterior {
            alpha: prior_alpha,
            beta: prior_beta,
        }
    }
    pub fn observe(&mut self, success: bool) {
        if success {
            self.alpha += 1.0;
        } else {
            self.beta += 1.0;
        }
    }
    pub fn mean(&self) -> f32 {
        self.alpha / (self.alpha + self.beta)
    }
    pub fn var(&self) -> f32 {
        let (a, b) = (self.alpha, self.beta);
        a * b / ((a + b) * (a + b) * (a + b + 1.0))
    }
    pub fn std(&self) -> f32 {
        self.var().sqrt()
    }
    pub fn lcb(&self, k: f32) -> f32 {
        self.mean() - k * self.std()
    }
    pub fn sample(&self, rng: &mut Rng) -> f32 {
        rng.beta(self.alpha, self.beta)
    }
    pub fn stored_bytes(&self) -> usize {
        8
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum RouteStrategy {
    Point,
    PosteriorMean,
    Lcb(f32),
    Thompson,
    /// Route to `fallback` (a known-reliable generalist) when the best
    /// specialist's risk-adjusted value mean - k*std falls below the
    /// generalist's posterior mean. Uncertainty alone never overrides
    /// a high expected value; this only pays under asymmetric failure
    /// cost (specialist failure catastrophic, generalist failure cheap).
    Fallback {
        k: f32,
        fallback: usize,
    },
}

/// `stats[e] = (wins, trials)` calibration record per expert;
/// `prior` is the Beta prior shared by the Bayesian strategies.
pub fn route(
    stats: &[(u32, u32)],
    prior: (f32, f32),
    strategy: RouteStrategy,
    rng: &mut Rng,
) -> usize {
    let posteriors: Vec<BetaPosterior> = stats
        .iter()
        .map(|&(wins, trials)| BetaPosterior {
            alpha: prior.0 + wins as f32,
            beta: prior.1 + (trials - wins) as f32,
        })
        .collect();
    match strategy {
        RouteStrategy::Point => {
            let rates: Vec<f32> = stats
                .iter()
                .map(|&(w, t)| if t == 0 { 0.5 } else { w as f32 / t as f32 })
                .collect();
            argmax(&rates)
        }
        RouteStrategy::PosteriorMean => {
            let means: Vec<f32> = posteriors.iter().map(|p| p.mean()).collect();
            argmax(&means)
        }
        RouteStrategy::Lcb(k) => {
            let scores: Vec<f32> = posteriors.iter().map(|p| p.lcb(k)).collect();
            argmax(&scores)
        }
        RouteStrategy::Thompson => {
            let draws: Vec<f32> = posteriors.iter().map(|p| p.sample(rng)).collect();
            argmax(&draws)
        }
        RouteStrategy::Fallback { k, fallback } => {
            let means: Vec<f32> = posteriors.iter().map(|p| p.mean()).collect();
            let best = argmax(&means);
            if best != fallback && posteriors[best].lcb(k) < posteriors[fallback].mean() {
                fallback
            } else {
                best
            }
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut c = Rng::new(7);
        let mean: f32 = (0..4000).map(|_| c.gauss()).sum::<f32>() / 4000.0;
        assert!(mean.abs() < 0.08, "gauss mean {}", mean);
    }

    #[test]
    fn diffusion_respects_anchors_and_cuts_violations() {
        let scorer = ChainScorer::delta_chain(16, 2.0, -1.0);
        let mut rng = Rng::new(3);
        // True chain, noisy unaries.
        let mut truth = vec![3usize];
        for _ in 1..24 {
            let prev = *truth.last().unwrap();
            truth.push((prev + rng.range(2)) % 16);
        }
        let unary: Vec<Vec<f32>> = (0..24)
            .map(|i| {
                let mut u: Vec<f32> = (0..16).map(|_| 0.9 * rng.gauss()).collect();
                u[truth[i]] += 1.6;
                u
            })
            .collect();
        let anchors = vec![(0, truth[0]), (23, truth[23])];
        let diff = diffusion_denoise(&scorer, &unary, &anchors, 8, 2, None);
        assert_eq!(diff.seq[0], truth[0]);
        assert_eq!(diff.seq[23], truth[23]);
        assert_eq!(diff.evals, 10 * 24);
        assert_eq!(diff.serial_depth, 10);
        let ar = ar_greedy(&scorer, &unary, &anchors);
        assert_eq!(ar.evals, 24);
        assert_eq!(ar.serial_depth, 24);
        // Diffusion score under the shared tables should not be worse
        // than a random sequence's, and violations stay low.
        assert!(scorer.violations(&diff.seq) <= 4);
    }

    #[test]
    fn diffusion_global_constraint_guidance() {
        let scorer = ChainScorer::delta_chain(16, 2.0, -1.0);
        let mut rng = Rng::new(11);
        let unary: Vec<Vec<f32>> = (0..24)
            .map(|_| (0..16).map(|_| 0.5 * rng.gauss()).collect())
            .collect();
        let g = GlobalConstraint {
            modulus: 16,
            target: 5,
            weight: 3.0,
        };
        let diff = diffusion_denoise(&scorer, &unary, &[], 8, 3, Some(g));
        assert_eq!(diff.seq.iter().sum::<usize>() % 16, 5);
    }

    #[test]
    fn mcts_escapes_trap_greedy_stalls() {
        let world = GridWorld::trap();
        let mut rng = Rng::new(5);
        let greedy = run_episode(&world, (1, 5), 0, 0, 0.0, 60, &mut rng);
        assert!(!greedy.reached, "greedy should stall at the wall");
        let mcts = run_episode(&world, (1, 5), 1, 400, 0.0, 60, &mut rng);
        assert!(mcts.reached, "MCTS should route through the gap");
        assert!(mcts.steps <= 30);
    }

    #[test]
    fn verifier_selectors() {
        let cands = vec![
            Candidate {
                answer: 1,
                verifier_score: 0.1,
            },
            Candidate {
                answer: 0,
                verifier_score: 0.9,
            },
            Candidate {
                answer: 1,
                verifier_score: 0.2,
            },
            Candidate {
                answer: 2,
                verifier_score: 0.3,
            },
        ];
        assert_eq!(select_single(&cands), 1);
        assert_eq!(select_majority(&cands), 1);
        assert_eq!(select_best_of_k(&cands), 0);
        assert_eq!(select_verifier_majority(&cands), 0);
    }

    #[test]
    fn consistency_filter_and_self_train() {
        assert!(consistency_keep(&[0.9, 0.1], &[0.8, 0.2], 0.9, 0.7));
        assert!(!consistency_keep(&[0.9, 0.1], &[0.2, 0.8], 0.9, 0.7));
        assert!(!consistency_keep(&[0.9, 0.1], &[0.8, 0.2], 0.5, 0.7));
        // Tiny separable problem: self-training must not destroy it.
        let mut rng = Rng::new(9);
        let mk = |rng: &mut Rng, n: usize| -> (Vec<Vec<f32>>, Vec<usize>) {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for i in 0..n {
                let y = i % 2;
                xs.push(vec![
                    if y == 0 { -2.0 } else { 2.0 } + 0.3 * rng.gauss(),
                    0.3 * rng.gauss(),
                ]);
                ys.push(y);
            }
            (xs, ys)
        };
        let (lx, ly) = mk(&mut rng, 40);
        let (px, _py) = mk(&mut rng, 200);
        let (tx, ty) = mk(&mut rng, 200);
        let mut base = SoftmaxClassifier::new(2, 2);
        let targets: Vec<Vec<f32>> = ly.iter().map(|&y| one_hot(y, 2)).collect();
        base.train(&lx, &targets, 300, 0.5, 1e-3);
        assert!(base.accuracy(&tx, &ty) > 0.95);
        let (cons, used) = self_train(
            &base,
            &lx,
            &ly,
            &px,
            SelfTrainMode::Consistency {
                tau: 0.7,
                aug_sigma: 0.3,
            },
            300,
            &mut rng,
        );
        assert!(used > 0 && used <= 200);
        assert!(cons.accuracy(&tx, &ty) > 0.95);
        assert_eq!(cons.learned_bytes(), base.learned_bytes());
    }

    #[test]
    fn bayesian_routing_shrinks_lucky_novice() {
        // Expert 0: 2/2 (lucky novice). Expert 1: 80/100 (proven).
        // Point estimate picks the novice; posterior mean and LCB pick
        // the proven expert.
        let stats = vec![(2, 2), (80, 100), (30, 100)];
        let mut rng = Rng::new(1);
        assert_eq!(route(&stats, (2.0, 2.0), RouteStrategy::Point, &mut rng), 0);
        assert_eq!(
            route(&stats, (2.0, 2.0), RouteStrategy::PosteriorMean, &mut rng),
            1
        );
        assert_eq!(
            route(&stats, (2.0, 2.0), RouteStrategy::Lcb(1.0), &mut rng),
            1
        );
        // Posterior bookkeeping.
        let mut p = BetaPosterior::new(2.0, 2.0);
        p.observe(true);
        p.observe(false);
        assert!((p.mean() - 0.5).abs() < 1e-6);
        assert!(p.std() > 0.0 && p.std() < 0.5);
        // Fallback fires when the best specialist's risk-adjusted
        // value is below the known generalist's mean.
        let unknown = vec![(1, 1), (0, 1), (80, 100)];
        let pick = route(
            &unknown,
            (2.0, 2.0),
            RouteStrategy::Fallback {
                k: 1.0,
                fallback: 2,
            },
            &mut rng,
        );
        assert_eq!(pick, 2);
    }
}
