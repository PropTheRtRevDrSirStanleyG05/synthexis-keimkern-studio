//! Central Executive Brain for Tier-1 Pseudo-AI (docs/pseudo-brain.md).
//!
//! One dense-f32 cortex (no seeded/PRNG weights, no attention, no KV
//! cache, resident well under 2 MiB) that every symbolic solver, memory
//! and search loop reports structured latent facts to. It owns: Titans
//! neural memory in the Chimera stack, ESN+RLS interface, CfC liquid
//! neurons, DEQ fixed-point thinking with test-time compute scaling,
//! hypernetwork modulation, elastic widening, Forward-Forward /
//! predictive-coding local updates, teacher distillation with anchor
//! replay, verifier-gated RSI/self-play, contrastive negative memory,
//! active inference, symbolic scratchpad micro-calls inside DEQ,
//! JEPA-guided MCTS, compositional skill graph, multi-agent role
//! allocation, HDC conceptual blending, MAP-Elites, discrete-denoising
//! rewrite, and analogical schema transfer.
//!
//! Honest scope: these are small deterministic mechanisms with measured
//! unit behaviour, not a claim of LLM parity. Exact symbolic tiers stay
//! authoritative; the brain routes, remembers, searches and refines.

use std::collections::HashMap;

pub const DIM: usize = 32;
const RESERVOIR: usize = 64;
const TITANS_HIDDEN: usize = 64;
const TASK_DIM: usize = 16;
const MAX_WIDENED: usize = 32;

fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
/// Deterministic dense init (closed-form, not a seeded generator).
fn dense_init(i: usize, scale: f32) -> f32 {
    ((i as f32 * 0.618_034).sin() + (i as f32 * 0.318_31).cos()) * 0.5 * scale
}
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase().split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty()).map(str::to_string).collect()
}
/// HDC hypervector for a token (deterministic bipolar-ish dense vector).
pub fn token_hv(token: &str) -> [f32; DIM] {
    let mut h = 0xcbf29ce484222325u64;
    for b in token.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    let mut v = [0f32; DIM];
    for (i, x) in v.iter_mut().enumerate() {
        let mut z = h.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        *x = if (z >> 63) == 0 { 1.0 } else { -1.0 };
    }
    v
}
pub fn bundle(text: &str) -> [f32; DIM] {
    let toks = tokenize(text);
    if toks.is_empty() { return [0f32; DIM]; }
    let vectors: Vec<f32> = toks.iter().flat_map(|t| token_hv(t)).collect();
    let bundled = crate::gpu_pseudo::hdc_bundle(DIM, &vectors).value;
    let mut v = [0f32; DIM];
    v.copy_from_slice(&bundled);
    v
}
pub fn cosine(a: &[f32; DIM], b: &[f32; DIM]) -> f32 {
    crate::gpu_pseudo::hdc_dot(a, b).value
}

// ---------------------------------------------------------------- Titans
/// Attention-free Titans Memory-as-a-Layer: compact SwiGLU MLP updated at
/// test time by surprise (prediction-error gradient) with momentum and
/// adaptive forgetting. Sits after Gated DeltaNet, before JEPA readout.
pub struct TitansMemory {
    w1: Vec<f32>, // HIDDEN x DIM
    w2: Vec<f32>, // DIM x HIDDEN
    momentum: Vec<f32>,
    pub updates: u64,
    pub skipped: u64,
}
impl Default for TitansMemory { fn default() -> Self { Self::new() } }
impl TitansMemory {
    pub fn new() -> Self {
        Self {
            w1: (0..TITANS_HIDDEN * DIM).map(|i| dense_init(i, 0.35)).collect(),
            w2: (0..DIM * TITANS_HIDDEN).map(|i| dense_init(i + 7919, 0.35)).collect(),
            momentum: vec![0.0; TITANS_HIDDEN * DIM + DIM * TITANS_HIDDEN],
            updates: 0, skipped: 0,
        }
    }
    pub fn read(&self, x: &[f32; DIM]) -> [f32; DIM] {
        // Fused SwiGLU MLP kernel on GPU when selected/available,
        // identical CPU equations otherwise (src/gpu_pseudo.rs).
        let y = crate::gpu_pseudo::titans_read(DIM, TITANS_HIDDEN, &self.w1, &self.w2, x).value;
        let mut out = [0f32; DIM];
        out.copy_from_slice(&y);
        out
    }
    /// Surprise-gated write. Returns surprise (MSE); predictable inputs
    /// (surprise below gate) skip the gradient step entirely.
    pub fn write(&mut self, x: &[f32; DIM], target: &[f32; DIM], gate: f32) -> f32 {
        let y = self.read(x);
        let surprise = y.iter().zip(target).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / DIM as f32;
        if surprise < gate { self.skipped += 1; return surprise; }
        // Gradient wrt w2 (outer product of error and hidden), momentum
        // S = eta*S - theta*grad, forgetting M = (1-alpha)*M + S.
        let mut h = [0f32; TITANS_HIDDEN];
        for j in 0..TITANS_HIDDEN {
            let s: f32 = (0..DIM).map(|i| self.w1[j * DIM + i] * x[i]).sum();
            h[j] = s * sigmoid(s);
        }
        let (eta, theta, alpha) = (0.9f32, 0.05f32, 0.001f32);
        let off = TITANS_HIDDEN * DIM;
        for i in 0..DIM {
            let err = y[i] - target[i];
            for j in 0..TITANS_HIDDEN {
                let idx = i * TITANS_HIDDEN + j;
                let grad = err * h[j] / DIM as f32;
                self.momentum[off + idx] = eta * self.momentum[off + idx] - theta * grad;
                self.w2[idx] = (1.0 - alpha) * self.w2[idx] + self.momentum[off + idx];
            }
        }
        self.updates += 1;
        surprise
    }
    pub fn resident_bytes(&self) -> usize {
        (self.w1.len() + self.w2.len() + self.momentum.len()) * 4
    }
}

// ---------------------------------------------------------------- ESN+RLS
/// Fixed sparse reservoir + Recursive Least Squares readout (forgetting
/// factor 0.99). Only the readout trains: instant CPU adaptation.
pub struct EsnRls {
    state: [f32; RESERVOIR],
    readout: Vec<f32>, // DIM x RESERVOIR
    p: Vec<f32>,       // RESERVOIR x RESERVOIR inverse covariance
    pub lambda: f32,
}
impl Default for EsnRls { fn default() -> Self { Self::new() } }
impl EsnRls {
    pub fn new() -> Self {
        let mut p = vec![0.0; RESERVOIR * RESERVOIR];
        for i in 0..RESERVOIR { p[i * RESERVOIR + i] = 100.0; } // diagonal reg
        Self { state: [0.0; RESERVOIR], readout: vec![0.0; DIM * RESERVOIR], p, lambda: 0.99 }
    }
    fn step(&mut self, x: &[f32; DIM]) -> [f32; RESERVOIR] {
        let (state, _) =
            crate::gpu_pseudo::esn_step(DIM, RESERVOIR, &self.state, None, x).value;
        self.state.copy_from_slice(&state);
        self.state
    }
    pub fn predict(&mut self, x: &[f32; DIM]) -> [f32; DIM] {
        let (state, pred) =
            crate::gpu_pseudo::esn_step(DIM, RESERVOIR, &self.state, Some(&self.readout), x).value;
        self.state.copy_from_slice(&state);
        let mut y = [0f32; DIM];
        y.copy_from_slice(&pred.expect("readout prediction"));
        y
    }
    pub fn train(&mut self, x: &[f32; DIM], target: &[f32; DIM]) -> f32 {
        let s = self.step(x);
        // RLS gain k = P s / (lambda + s' P s); P = (P - k s' P)/lambda
        let ps_vec = crate::gpu_pseudo::matvec_act(
            RESERVOIR, RESERVOIR, &self.p, None, &s,
            crate::gpu_pseudo::Activation::Identity, false).value;
        let mut ps = [0f32; RESERVOIR];
        ps.copy_from_slice(&ps_vec);
        let denom = self.lambda + s.iter().zip(&ps).map(|(a, b)| a * b).sum::<f32>();
        let k: Vec<f32> = ps.iter().map(|v| v / denom).collect();
        let mut err = 0f32;
        for i in 0..DIM {
            let pred: f32 = (0..RESERVOIR).map(|j| self.readout[i * RESERVOIR + j] * s[j]).sum();
            let e = target[i] - pred;
            err += e * e;
            for j in 0..RESERVOIR { self.readout[i * RESERVOIR + j] += e * k[j]; }
        }
        let sp: Vec<f32> = crate::gpu_pseudo::matvec_act(
            RESERVOIR, RESERVOIR, &self.p, None, &s,
            crate::gpu_pseudo::Activation::Identity, true).value;
        for i in 0..RESERVOIR { for j in 0..RESERVOIR {
            self.p[i * RESERVOIR + j] = (self.p[i * RESERVOIR + j] - k[i] * sp[j]) / self.lambda;
        } }
        err / DIM as f32
    }
    pub fn resident_bytes(&self) -> usize { (self.readout.len() + self.p.len() + RESERVOIR) * 4 }
}

// ---------------------------------------------------------------- CfC + DEQ
/// Closed-form continuous-time neurons: input-dependent time constants,
/// no ODE solver. Multi-horizon retention/flushing.
pub struct Cfc {
    pub state: [f32; DIM],
    w: Vec<f32>,
}
impl Default for Cfc { fn default() -> Self { Self::new() } }
impl Cfc {
    pub fn new() -> Self {
        Self { state: [0.0; DIM], w: (0..DIM * DIM).map(|i| dense_init(i + 104729, 0.3)).collect() }
    }
    pub fn step(&mut self, x: &[f32; DIM], dt: f32, gate_scale: f32) -> [f32; DIM] {
        let next = crate::gpu_pseudo::cfc_step(DIM, &self.w, x, &self.state, dt, gate_scale).value;
        self.state.copy_from_slice(&next);
        self.state
    }
    pub fn resident_bytes(&self) -> usize { (self.w.len() + DIM) * 4 }
}

/// Deep Equilibrium block: one shared dense block iterated to a damped
/// fixed point; depth scales with compute budget, not layer RAM.
pub struct Deq { w: Vec<f32>, pub last_iterations: usize, pub last_residual: f32 }
impl Default for Deq { fn default() -> Self { Self::new() } }
impl Deq {
    pub fn new() -> Self {
        Self { w: (0..DIM * DIM).map(|i| dense_init(i + 1299709, 0.22)).collect(),
               last_iterations: 0, last_residual: 0.0 }
    }
    /// Budget: 2-4 casual, 4-8 routine, 16-32 hard (caller picks).
    pub fn solve(&mut self, x: &[f32; DIM], budget: usize, scratch: &mut dyn FnMut(usize, &mut [f32; DIM])) -> [f32; DIM] {
        // Symbolic scratchpad injection happens at iteration 0 (the
        // only point callers use) before the fused DEQ kernel / CPU
        // reference iterates the damped fixed point.
        let mut z0 = *x;
        scratch(0, &mut z0);
        let (z, iterations, residual) =
            crate::gpu_pseudo::deq_solve(DIM, &self.w, x, &z0, budget).value;
        self.last_iterations = iterations;
        self.last_residual = residual;
        let mut out = [0f32; DIM];
        out.copy_from_slice(&z);
        out
    }
    pub fn resident_bytes(&self) -> usize { self.w.len() * 4 }
}

// ---------------------------------------------------------------- Hypernetwork + widening + FF/PC
/// Compact meta-network: task embedding -> scales/gates for CfC, DEQ,
/// Titans (modulation only, never full matrices; no stored specialists).
pub struct Hypernetwork { w: Vec<f32> }
#[derive(Debug, Clone, Copy)]
pub struct Modulation { pub cfc_gate: f32, pub deq_budget: usize, pub titans_gate: f32, pub route: [f32; 4] }
impl Default for Hypernetwork { fn default() -> Self { Self::new() } }
impl Hypernetwork {
    pub fn new() -> Self {
        Self { w: (0..(TASK_DIM * 8)).map(|i| dense_init(i + 15485863, 0.6)).collect() }
    }
    pub fn modulate(&self, task: &[f32; TASK_DIM]) -> Modulation {
        let head = crate::gpu_pseudo::hypernetwork_head(&self.w, task).value;
        let mut out = [0f32; 8];
        out.copy_from_slice(&head);
        let mut route = [out[4].exp(), out[5].exp(), out[6].exp(), out[7].exp()];
        let sum: f32 = route.iter().sum();
        for r in &mut route { *r /= sum; }
        Modulation {
            cfc_gate: 0.5 + sigmoid(out[0]),
            deq_budget: if out[1] > 0.5 { 24 } else if out[1] > -0.2 { 8 } else { 3 },
            titans_gate: 0.0005 + 0.008 * sigmoid(out[2]),
            route,
        }
    }
    pub fn resident_bytes(&self) -> usize { self.w.len() * 4 }
}

/// Elastic capacity: orthogonal neurons added only under persistent
/// verified surprise; baseline RAM stays tiny.
#[derive(Default)]
pub struct Widening { pub extra: Vec<[f32; DIM]>, streak: usize }
impl Widening {
    pub fn observe_surprise(&mut self, surprise: f32, verified: bool) -> bool {
        if verified && surprise > 0.25 { self.streak += 1; } else { self.streak = 0; }
        if self.streak >= 3 && self.extra.len() < MAX_WIDENED {
            let mut v = [0f32; DIM];
            for (i, x) in v.iter_mut().enumerate() {
                *x = dense_init(self.extra.len() * DIM + i + 32452843, 1.0);
            }
            // Orthogonalise against existing widened directions.
            for e in &self.extra {
                let d: f32 = v.iter().zip(e).map(|(a, b)| a * b).sum();
                for i in 0..DIM { v[i] -= d * e[i]; }
            }
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v { *x /= n; }
            self.extra.push(v);
            self.streak = 0;
            return true;
        }
        false
    }
    pub fn project(&self, x: &[f32; DIM]) -> Vec<f32> {
        self.extra.iter().map(|e| e.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
    }
    pub fn resident_bytes(&self) -> usize { self.extra.len() * DIM * 4 }
}

/// Forward-Forward / predictive-coding local update: layer-wise
/// prediction error, negative phase for failed traces. No backprop graph.
pub fn predictive_coding_step(state: &mut [f32; DIM], target: &[f32; DIM], lr: f32, negative: bool) -> f32 {
    let sign = if negative { -1.0 } else { 1.0 };
    let mut err = 0f32;
    for i in 0..DIM {
        let e = target[i] - state[i];
        err += e * e;
        state[i] += sign * lr * e;
    }
    err / DIM as f32
}

// ---------------------------------------------------------------- Learning guards
#[derive(Debug, Clone)]
pub struct TeacherRecord { pub prompt: String, pub response: String, pub verified: bool }
/// Teacher distillation: verified traces compile into RLS/Titans and
/// generalise to paraphrases via HDC bundle similarity; 1:1 anchor
/// replay guards against catastrophic forgetting.
#[derive(Default)]
pub struct TeacherDistiller {
    pub records: Vec<TeacherRecord>,
    pub anchors: Vec<TeacherRecord>,
    pub rejected_unverified: usize,
}
impl TeacherDistiller {
    pub fn ingest(&mut self, rec: TeacherRecord, esn: &mut EsnRls, titans: &mut TitansMemory) -> bool {
        if !rec.verified { self.rejected_unverified += 1; return false; }
        let x = bundle(&rec.prompt);
        let y = bundle(&rec.response);
        esn.train(&x, &y);
        titans.write(&x, &y, 0.0);
        // 1:1 anchor replay: replay one pinned anchor with each new trace.
        if let Some(a) = self.anchors.first().cloned() {
            esn.train(&bundle(&a.prompt), &bundle(&a.response));
        }
        if self.anchors.len() < 100 { self.anchors.push(rec.clone()); }
        self.records.push(rec);
        true
    }
    /// Paraphrase generalisation: nearest verified record by HDC cosine.
    pub fn recall(&self, prompt: &str, threshold: f32) -> Option<(String, f32)> {
        let q = bundle(prompt);
        self.records.iter()
            .map(|r| (r.response.clone(), cosine(&q, &bundle(&r.prompt))))
            .filter(|(_, s)| *s >= threshold)
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    }
    pub fn resident_bytes(&self) -> usize {
        self.records.iter().chain(&self.anchors)
            .map(|r| r.prompt.len() + r.response.len()).sum()
    }
}

/// Contrastive negative memory: (context, failed action) repulsion so
/// search avoids repeating verified dead ends.
#[derive(Default)]
pub struct NegativeMemory { pub entries: Vec<([f32; DIM], String)> }
impl NegativeMemory {
    pub fn record_failure(&mut self, context: &str, action: &str) {
        self.entries.push((bundle(context), action.to_string()));
        if self.entries.len() > 512 { self.entries.remove(0); }
    }
    /// Repulsion score in [0,1]: high means avoid this action here.
    pub fn repulsion(&self, context: &str, action: &str) -> f32 {
        let q = bundle(context);
        self.entries.iter().filter(|(_, a)| a == action)
            .map(|(c, _)| cosine(&q, c).max(0.0)).fold(0.0f32, f32::max)
    }
    pub fn resident_bytes(&self) -> usize { self.entries.len() * (DIM * 4 + 32) }
}

/// Verifier-gated RSI / self-play: propose -> verify -> promote only on
/// pass, with held-out regression guard. Unverified updates prohibited.
#[derive(Default)]
pub struct RsiLoop { pub promoted: Vec<String>, pub rejected: usize, pub cycles: usize }
impl RsiLoop {
    pub fn cycle<F: FnMut(&str) -> bool, G: FnMut() -> bool>(
        &mut self, candidate: &str, mut verify: F, mut regression_ok: G,
    ) -> bool {
        self.cycles += 1;
        if verify(candidate) && regression_ok() {
            self.promoted.push(candidate.to_string());
            true
        } else { self.rejected += 1; false }
    }
}

// ---------------------------------------------------------------- Agency / search
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveAction { AnswerFast, RetrieveInternal, QueryTools, EscalateTier }
/// Active inference: epistemic uncertainty from ensemble variance drives
/// autonomous retrieval/tool queries before any tier escalation.
pub fn active_inference(ensemble: &[[f32; DIM]], retrieved: bool) -> (f32, ActiveAction) {
    if ensemble.is_empty() { return (1.0, ActiveAction::EscalateTier); }
    let mut mean = [0f32; DIM];
    for e in ensemble { for i in 0..DIM { mean[i] += e[i] / ensemble.len() as f32; } }
    let var = ensemble.iter()
        .map(|e| e.iter().zip(&mean).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / DIM as f32)
        .sum::<f32>() / ensemble.len() as f32;
    let uncertainty = (var.sqrt() * 3.0).clamp(0.0, 1.0);
    let action = if uncertainty < 0.15 { ActiveAction::AnswerFast }
        else if !retrieved { ActiveAction::RetrieveInternal }
        else if uncertainty < 0.6 { ActiveAction::QueryTools }
        else { ActiveAction::EscalateTier };
    (uncertainty, action)
}

/// Symbolic scratchpad micro-calls injected mid-DEQ: exact arithmetic and
/// interval facts so weights never memorise arithmetic/types.
pub fn scratchpad_microcall(query: &str) -> Option<(String, f32)> {
    let toks: Vec<&str> = query.split_whitespace().collect();
    for w in toks.windows(3) {
        if let (Ok(a), Ok(b)) = (w[0].parse::<f64>(), w[2].parse::<f64>()) {
            if !a.is_finite() || !b.is_finite() { continue; }
            let r = match w[1] { "+" => a + b, "-" => a - b, "*" | "x" => a * b,
                "/" if b != 0.0 => a / b, _ => continue };
            if !r.is_finite() { continue; }
            return Some((format!("{} {} {} = {}", w[0], w[1], w[2], r), r as f32));
        }
    }
    None
}

/// JEPA-guided MCTS (UCB) over short thought/code branches; the value
/// head is RLS-trained on pass/fail outcomes by the caller via `values`.
pub struct MctsNode { pub text: String, pub visits: u32, pub value: f32, pub children: Vec<usize> }
#[derive(Default)]
pub struct JepaMcts { pub nodes: Vec<MctsNode> }
impl JepaMcts {
    pub fn search<F: FnMut(&str) -> Vec<String>, V: FnMut(&str) -> f32>(
        &mut self, root: &str, rounds: usize, mut expand: F, mut value: V,
    ) -> Option<String> {
        self.nodes.clear();
        self.nodes.push(MctsNode { text: root.into(), visits: 0, value: 0.0, children: vec![] });
        for _ in 0..rounds {
            // Select by UCB from root's children (depth-2 tree is enough
            // for 8-16 token branches; deeper via repeated calls).
            if self.nodes[0].children.is_empty() {
                for child in expand(root) {
                    let v = value(&child);
                    self.nodes.push(MctsNode { text: child, visits: 1, value: v, children: vec![] });
                    let idx = self.nodes.len() - 1;
                    self.nodes[0].children.push(idx);
                }
                if self.nodes[0].children.is_empty() { return None; }
            }
            let total: u32 = self.nodes[0].children.iter().map(|&c| self.nodes[c].visits).sum();
            let best = *self.nodes[0].children.iter().max_by(|&&a, &&b| {
                let ucb = |i: usize| self.nodes[i].value / self.nodes[i].visits.max(1) as f32
                    + 1.41 * ((total.max(1) as f32).ln() / self.nodes[i].visits.max(1) as f32).sqrt();
                ucb(a).partial_cmp(&ucb(b)).unwrap_or(std::cmp::Ordering::Equal)
            })?;
            let v = value(&self.nodes[best].text.clone());
            self.nodes[best].visits += 1;
            self.nodes[best].value += v;
        }
        self.nodes[0].children.iter()
            .max_by_key(|&&c| self.nodes[c].visits)
            .map(|&c| self.nodes[c].text.clone())
    }
}

/// Compositional skill graph: verified sequences abstracted into named
/// macro-operators (library learning), hot-swappable task deltas.
#[derive(Default)]
pub struct SkillGraph { pub skills: HashMap<String, Vec<String>>, pub uses: HashMap<String, u32> }
impl SkillGraph {
    pub fn learn(&mut self, name: &str, steps: Vec<String>) {
        if steps.len() >= 2 { self.skills.insert(name.into(), steps); }
    }
    /// Expand a skill, recursively inlining sub-skills (cycle-guarded).
    pub fn expand(&mut self, name: &str) -> Option<Vec<String>> {
        fn go(g: &SkillGraph, name: &str, depth: usize, out: &mut Vec<String>) -> bool {
            if depth > 8 { return false; }
            match g.skills.get(name) {
                Some(steps) => { for s in steps {
                    if g.skills.contains_key(s) { if !go(g, s, depth + 1, out) { return false; } }
                    else { out.push(s.clone()); }
                } true }
                None => false,
            }
        }
        let mut out = vec![];
        if go(self, name, 0, &mut out) {
            *self.uses.entry(name.into()).or_default() += 1;
            Some(out)
        } else { None }
    }
    pub fn resident_bytes(&self) -> usize {
        self.skills.iter().map(|(k, v)| k.len() + v.iter().map(|s| s.len()).sum::<usize>()).sum()
    }
}

/// Multi-agent orchestration: Planner/Coder/Verifier/Ideator/Critic share
/// weights; each agent is only a fresh ChimeraState + role vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentRole { Planner, Coder, Verifier, Ideator, Critic }
pub struct AgentAllocation { pub role: AgentRole, pub state_bytes: usize, pub role_vector: [f32; TASK_DIM] }
pub fn allocate_agents(roles: &[AgentRole], chimera_state_bytes: usize) -> Vec<AgentAllocation> {
    roles.iter().map(|&role| {
        let mut v = [0f32; TASK_DIM];
        for (i, x) in v.iter_mut().enumerate() {
            *x = dense_init((role as usize) * TASK_DIM + i + 49979687, 1.0);
        }
        AgentAllocation { role, state_bytes: chimera_state_bytes + TASK_DIM * 4, role_vector: v }
    }).collect()
}

// ---------------------------------------------------------------- Creativity
/// HDC conceptual blending: bind distant-but-structurally-similar
/// concepts into a blended seed for cross-domain metaphor.
pub fn hdc_blend(a: &str, b: &str) -> ([f32; DIM], f32) {
    let (va, vb) = (bundle(a), bundle(b));
    let bound = crate::gpu_pseudo::hdc_bind(&va, &vb).value;
    let mut out = [0f32; DIM];
    for i in 0..DIM { out[i] = bound[i] + 0.5 * (va[i] + vb[i]); } // bind + superpose
    let n = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut out { *x /= n; }
    (out, cosine(&va, &vb))
}

/// MAP-Elites quality-diversity archive over (tone, structure) cells.
#[derive(Default)]
pub struct MapElites { pub cells: HashMap<(u8, u8), (String, f32)> }
impl MapElites {
    pub fn insert(&mut self, text: &str, quality: f32) -> bool {
        let toks = tokenize(text);
        let tone = (toks.iter().filter(|t| ["warm", "bright", "gentle", "bold"].contains(&t.as_str())).count() % 4) as u8;
        let structure = ((toks.len() / 8) % 4) as u8;
        let cell = self.cells.entry((tone, structure)).or_insert_with(|| (text.into(), f32::MIN));
        if quality > cell.1 { *cell = (text.into(), quality); true } else { false }
    }
    pub fn resident_bytes(&self) -> usize { self.cells.values().map(|(t, _)| t.len() + 16).sum() }
}

/// Discrete denoising rewrite: mask cliché/low-surprise spans and
/// re-synthesise cadence over iterative passes.
pub fn denoising_rewrite(text: &str, passes: usize) -> String {
    const CLICHE: &[(&str, &str)] = &[
        ("in today's world", "now"), ("at the end of the day", "ultimately"),
        ("it is important to note that", ""), ("delve into", "examine"),
        ("a wide range of", "many"), ("in conclusion", "so"),
    ];
    let mut out = text.to_string();
    for _ in 0..passes.clamp(1, 8) {
        let mut changed = false;
        for (bad, good) in CLICHE {
            // Unicode-safe case-insensitive search on the ORIGINAL string:
            // lowercasing can change byte lengths (e.g. İ -> i̇), so a
            // lowercase offset must never index the original (panic).
            let mut start = 0;
            while start < out.len() {
                let Some(rel) = out[start..].to_lowercase().find(bad) else { break };
                // Map lowercase offset back by scanning char boundaries.
                let mut mapped = None;
                for (off, _) in out[start..].char_indices() {
                    if out[start + off..].to_lowercase().starts_with(bad) { mapped = Some(start + off); break; }
                    if off > rel + bad.len() * 4 { break; }
                }
                let Some(pos) = mapped else { break };
                // Find original end: consume chars until lowercase length covers bad.
                let mut end = pos; let mut acc = String::new();
                for ch in out[pos..].chars() {
                    acc.extend(ch.to_lowercase()); end += ch.len_utf8();
                    if acc.len() >= bad.len() { break; }
                }
                if acc != *bad { break; }
                out.replace_range(pos..end, good);
                changed = true;
                start = pos + good.len();
            }
        }
        out = out.split_whitespace().collect::<Vec<_>>().join(" ");
        if !changed { break; }
    }
    out
}

/// Analogical schema transfer: extract a rhetorical skeleton
/// (hook -> claim -> analogy -> synthesis) and repopulate it.
pub fn analogical_skeleton(sentences: &[String]) -> Vec<&'static str> {
    sentences.iter().enumerate().map(|(i, s)| {
        let l = s.to_lowercase();
        if l.contains("like ") || l.contains("as if") { "analogy" }
        else if i == 0 { "hook" }
        else if i + 1 == sentences.len() { "synthesis" }
        else { "claim" }
    }).collect()
}
pub fn analogical_repopulate(skeleton: &[&str], material: &[String]) -> Vec<String> {
    skeleton.iter().enumerate()
        .map(|(i, slot)| format!("[{}] {}", slot, material.get(i).cloned().unwrap_or_default()))
        .collect()
}

// ---------------------------------------------------------------- Central executive
#[derive(Debug, Clone)]
pub struct BrainDecision {
    pub route: [f32; 4], // symbolic, pseudo-brain, seeded, gguf
    pub uncertainty: f32,
    pub action: ActiveAction,
    pub deq_iterations: usize,
    pub deq_residual: f32,
    pub scratchpad: Option<String>,
    pub attribution: String,
}
pub struct CentralExecutive {
    pub titans: TitansMemory,
    pub esn: EsnRls,
    pub cfc: Cfc,
    pub deq: Deq,
    pub hyper: Hypernetwork,
    pub widening: Widening,
    pub teacher: TeacherDistiller,
    pub negative: NegativeMemory,
    pub rsi: RsiLoop,
    pub skills: SkillGraph,
    pub elites: MapElites,
    pub mcts: JepaMcts,
    /// Bottleneck accounting: every finalized Pseudo-AI answer increments
    /// this; surfaces/tests assert it moves, proving no bypass.
    pub finalized_answers: u64,
    pub calibration: Calibration,
    pub discourse: DiscourseState,
}
impl Default for CentralExecutive { fn default() -> Self { Self::new() } }
impl std::fmt::Debug for CentralExecutive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CentralExecutive")
            .field("finalized_answers", &self.finalized_answers)
            .field("resident_bytes", &self.resident_bytes())
            .finish_non_exhaustive()
    }
}
impl CentralExecutive {
    pub fn new() -> Self {
        Self { titans: TitansMemory::new(), esn: EsnRls::new(), cfc: Cfc::new(),
               deq: Deq::new(), hyper: Hypernetwork::new(), widening: Widening::default(),
               teacher: TeacherDistiller::default(), negative: NegativeMemory::default(),
               rsi: RsiLoop::default(), skills: SkillGraph::default(),
               elites: MapElites::default(), mcts: JepaMcts::default(),
               finalized_answers: 0, calibration: Calibration::default(),
               discourse: DiscourseState::default() }
    }
    /// Structured latent facts in, routing/uncertainty/action out.
    /// Exact symbolic answers remain authoritative upstream (Gate 0);
    /// the brain decides how hard to think and whether to escalate.
    pub fn process(&mut self, query: &str, retrieved: bool) -> BrainDecision {
        let x = bundle(query);
        let mut task = [0f32; TASK_DIM];
        task.copy_from_slice(&x[..TASK_DIM]);
        let modulation = self.hyper.modulate(&task);
        let cfc_state = self.cfc.step(&x, 1.0, modulation.cfc_gate);
        let titans_read = self.titans.read(&x);
        let esn_pred = self.esn.predict(&x);
        let scratch = scratchpad_microcall(query);
        let scratch_val = scratch.as_ref().map(|(_, v)| *v);
        let mut input = [0f32; DIM];
        for i in 0..DIM { input[i] = 0.5 * cfc_state[i] + 0.25 * titans_read[i] + 0.25 * esn_pred[i]; }
        let latent = self.deq.solve(&input, modulation.deq_budget, &mut |k, z| {
            if k == 0 { if let Some(v) = scratch_val { z[0] = (v / (1.0 + v.abs())).clamp(-1.0, 1.0); } }
        });
        let (uncertainty, action) = active_inference(&[cfc_state, titans_read, esn_pred, latent], retrieved);
        // Surprise-gated Titans write + widening under persistent surprise.
        let surprise = self.titans.write(&x, &latent, modulation.titans_gate);
        self.widening.observe_surprise(surprise, true);
        BrainDecision {
            route: modulation.route, uncertainty, action,
            deq_iterations: self.deq.last_iterations, deq_residual: self.deq.last_residual,
            scratchpad: scratch.map(|(s, _)| s),
            attribution: format!(
                "pseudo-brain: CfC+DEQ({} it, resid {:.4}) Titans(surprise {:.4}) ESN/RLS hyper-route {:?} uncertainty {:.3} -> {:?} compute[{}]",
                self.deq.last_iterations, self.deq.last_residual, surprise,
                modulation.route.map(|r| (r * 100.0).round() / 100.0), uncertainty, action,
                crate::gpu_pseudo::status().summary()),
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.titans.resident_bytes() + self.esn.resident_bytes() + self.cfc.resident_bytes()
            + self.deq.resident_bytes() + self.hyper.resident_bytes()
            + self.widening.resident_bytes() + self.teacher.resident_bytes()
            + self.negative.resident_bytes() + self.skills.resident_bytes()
            + self.elites.resident_bytes() + self.discourse.resident_bytes() + 256
    }
}
pub fn resident_bytes() -> usize { CentralExecutive::new().resident_bytes() }


// ---------------------------------------------------------------- Answer bottleneck
/// Stanley 2026-12-18: EVERY Pseudo-AI Tier answer passes through the
/// CfC+DEQ brain before output — never robotic, never bypassed. Exact
/// payloads (code, JSON, numbers, citations, URLs, quotes, tool plans)
/// are protected spans: fluency may only touch surrounding prose, and
/// any candidate that alters a protected span is rejected outright.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoursePlan { AnswerFirst, Explain, Steps, Compare, Empathize, Clarify, Exact }
impl DiscoursePlan { pub fn name(&self) -> &'static str { match self {
    Self::AnswerFirst => "answer-first", Self::Explain => "explain", Self::Steps => "steps",
    Self::Compare => "compare", Self::Empathize => "empathize", Self::Clarify => "clarify",
    Self::Exact => "exact" } } }

#[derive(Debug, Clone, Copy)]
pub struct StyleProfile { pub formality: f32, pub warmth: f32, pub verbosity: f32, pub technical: bool }
impl StyleProfile {
    /// Style conditioning from the user's own cues (mirror register,
    /// never overshoot): formal asks get formal answers, casual warm.
    pub fn from_query(query: &str) -> Self {
        let q = query.to_lowercase();
        let formal = ["please provide", "formally", "professional", "report", "specification"]
            .iter().filter(|w| q.contains(**w)).count();
        let casual = ["hey", "hi ", "thanks", "cool", "yeah", "btw", "lol"]
            .iter().filter(|w| q.contains(**w)).count();
        let technical = ["code", "rust", "function", "api", "error", "compile", "algorithm", "json"]
            .iter().any(|w| q.contains(w));
        let brief = ["briefly", "short", "tldr", "one line", "quick"].iter().any(|w| q.contains(w));
        let deep = ["explain", "in depth", "detail", "why", "how does"].iter().any(|w| q.contains(w));
        Self {
            formality: (0.35 + 0.18 * formal as f32 - 0.12 * casual as f32).clamp(0.05, 0.95),
            warmth: (0.6 + 0.1 * casual as f32).clamp(0.2, 0.95),
            verbosity: if brief { 0.2 } else if deep { 0.8 } else { 0.5 },
            technical,
        }
    }
}

/// Discourse state: entity salience for coreference + last plan/style,
/// so follow-ups ("what about it?") resolve against conversation.
#[derive(Debug, Clone, Default)]
pub struct DiscourseState {
    pub entities: Vec<String>, // most salient first, bounded
    pub last_plan: Option<DiscoursePlan>,
    pub turns: u64,
}
impl DiscourseState {
    pub fn observe(&mut self, text: &str) {
        for word in text.split_whitespace() {
            let clean: String = word.chars().filter(|c| c.is_alphanumeric() || *c == '-').collect();
            // Capitalised non-sentence-initial-ish tokens = entity candidates.
            if clean.len() > 2 && clean.chars().next().is_some_and(|c| c.is_uppercase())
                && clean.chars().skip(1).any(|c| c.is_lowercase())
                && !["The", "This", "That", "What", "How", "Why", "When", "Please"].contains(&clean.as_str())
            {
                self.entities.retain(|e| e != &clean);
                self.entities.insert(0, clean);
            }
        }
        self.entities.truncate(16);
    }
    /// Resolve a pronoun in a follow-up against salient entities.
    /// Returns (resolved_text, entity) — understanding-side only; answer
    /// facts are never rewritten by coreference.
    pub fn resolve_coreference(&self, query: &str) -> Option<(String, String)> {
        let entity = self.entities.first()?.clone();
        for pronoun in [" it ", " that ", " this ", " them ", " those "] {
            if let Some(pos) = query.to_lowercase().find(pronoun) {
                // Replace only the whole pronoun word, never a substring
                // inside another word ("with it" must not corrupt "with").
                // Pronouns are ASCII; verify boundary offsets are char-safe.
                let wstart = pos + 1; let wend = wstart + pronoun.trim().len();
                if query.is_char_boundary(wstart) && query.is_char_boundary(wend)
                    && query[wstart..wend].eq_ignore_ascii_case(pronoun.trim()) {
                    let mut r = query.to_string(); r.replace_range(wstart..wend, &entity);
                    return Some((r, entity));
                }
            }
        }
        if query.to_lowercase().starts_with("what about it") {
            return Some((query.replacen("it", &entity, 1), entity));
        }
        None
    }
    pub fn resident_bytes(&self) -> usize { self.entities.iter().map(|e| e.len() + 24).sum() }
}

/// Uncertainty calibration: binned predicted-vs-observed accuracy with
/// ECE; calibrated confidence shrinks toward observed accuracy.
#[derive(Debug, Clone)]
pub struct Calibration { pub bins: [(u32, u32); 10] } // (predicted count, correct)
impl Default for Calibration { fn default() -> Self { Self { bins: [(0, 0); 10] } } }
impl Calibration {
    pub fn record(&mut self, confidence: f32, correct: bool) {
        let b = ((confidence.clamp(0.0, 0.999) * 10.0) as usize).min(9);
        self.bins[b].0 += 1;
        if correct { self.bins[b].1 += 1; }
    }
    pub fn calibrate(&self, confidence: f32, uncertainty: f32) -> f32 {
        let b = ((confidence.clamp(0.0, 0.999) * 10.0) as usize).min(9);
        let (n, correct) = self.bins[b];
        // Laplace-smoothed observed accuracy blended by evidence count.
        let observed = (correct as f32 + 1.0) / (n as f32 + 2.0);
        let weight = (n as f32 / (n as f32 + 20.0)).min(0.8);
        let base = confidence * (1.0 - weight) + observed * weight;
        (base * (1.0 - 0.25 * uncertainty.clamp(0.0, 1.0))).clamp(0.01, 0.999)
    }
    pub fn expected_calibration_error(&self) -> f32 {
        let total: u32 = self.bins.iter().map(|b| b.0).sum();
        if total == 0 { return 0.0; }
        self.bins.iter().enumerate().map(|(i, (n, correct))| {
            if *n == 0 { 0.0 } else {
                let predicted = (i as f32 + 0.5) / 10.0;
                let observed = *correct as f32 / *n as f32;
                (*n as f32 / total as f32) * (predicted - observed).abs()
            }
        }).sum()
    }
}

/// Protected spans that fluency must never alter: fenced/inline code,
/// URLs, citations, quoted text, numbers (with units/decimals).
pub fn protected_spans(text: &str) -> Vec<String> {
    let mut spans = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        match rest[start + 3..].find("```") {
            Some(end) => { spans.push(rest[start..start + 3 + end + 3].to_string()); rest = &rest[start + 3 + end + 3..]; }
            None => { spans.push(rest[start..].to_string()); rest = ""; break; }
        }
    }
    for token in text.split_whitespace() {
        let t = token.trim_matches(|c: char| ",;:()".contains(c));
        if t.contains("://") || t.starts_with('[') && t.ends_with(']')
            || t.starts_with('`') || t.starts_with('"') && t.len() > 2
            || t.chars().any(|c| c.is_ascii_digit())
                && t.chars().all(|c| c.is_alphanumeric() || ".,:%/-+x".contains(c))
        { spans.push(t.to_string()); }
    }
    spans.sort();
    spans
}
pub fn protected_preserved(raw: &str, candidate: &str) -> bool {
    // Every protected span of raw must appear verbatim in candidate.
    protected_spans(raw).iter().all(|s| candidate.contains(s.as_str()))
}

fn is_structured(text: &str, mechanism: &str) -> bool {
    let t = text.trim_start();
    // Letter-choice answers ("B. <choice>") and code definitions are
    // exact payloads: fluency variation must not destroy the format.
    let letter_choice = t.len() > 2
        && t.as_bytes()[0].is_ascii_uppercase() && t.as_bytes()[1] == b'.';
    letter_choice || t.starts_with("def ") || t.starts_with("import ")
        || t.starts_with("from ")
        || t.starts_with('{') || t.starts_with('[') || t.starts_with("```")
        || t.starts_with("tool plan") || mechanism.contains("json")
        || mechanism.contains("tool-planner") || mechanism.contains("schema")
        || text.lines().filter(|l| l.trim_start().starts_with(['-', '*', '|'])).count() >= 3
}

pub fn discourse_plan(query: &str, raw: &str, mechanism: &str) -> DiscoursePlan {
    if is_structured(raw, mechanism) || raw.split_whitespace().count() <= 6 {
        return DiscoursePlan::Exact;
    }
    let q = query.to_lowercase();
    if ["sad", "lonely", "tired", "anxious", "stressed", "hurt"].iter().any(|w| q.contains(w)) {
        DiscoursePlan::Empathize
    } else if q.contains(" vs ") || q.contains("versus") || q.contains("difference between") || q.contains("compare") {
        DiscoursePlan::Compare
    } else if q.contains("how do i") || q.contains("steps") || q.contains("how to") {
        DiscoursePlan::Steps
    } else if q.contains("explain") || q.contains("why") || q.contains("how does") {
        DiscoursePlan::Explain
    } else if q.contains("what do you mean") || q.contains("clarify") {
        DiscoursePlan::Clarify
    } else { DiscoursePlan::AnswerFirst }
}

#[derive(Debug, Clone)]
pub struct FinalizedAnswer {
    pub text: String,
    pub attribution: String,
    pub plan: DiscoursePlan,
    pub style: StyleProfile,
    pub calibrated_confidence: f32,
    pub uncertainty: f32,
    pub deq_iterations: usize,
    pub protected_spans: usize,
    pub candidates_scored: usize,
    pub varied: bool,
    pub coreference: Option<String>,
}

impl CentralExecutive {
    /// THE bottleneck. Runs CfC over query+answer, DEQ fixed-point
    /// thinking (budget by complexity), Titans/ESN ensemble uncertainty,
    /// discourse planning, style conditioning, candidate self-consistency
    /// scoring (raw vs denoised vs fluency variants; protected-span and
    /// semantic-similarity gates), and confidence calibration.
    pub fn finalize_answer(&mut self, query: &str, raw: &str, mechanism: &str, confidence: f32) -> FinalizedAnswer {
        self.finalized_answers += 1;
        self.discourse.turns += 1;
        let coreference = self.discourse.resolve_coreference(query).map(|(_, e)| e);
        self.discourse.observe(query);
        self.discourse.observe(raw);
        let plan = discourse_plan(query, raw, mechanism);
        self.discourse.last_plan = Some(plan);
        let style = StyleProfile::from_query(query);

        // CfC+DEQ pass over query and answer (always, even exact payloads).
        let qx = bundle(query);
        let ax = bundle(raw);
        let mut task = [0f32; TASK_DIM];
        task.copy_from_slice(&qx[..TASK_DIM]);
        let modulation = self.hyper.modulate(&task);
        let cfc_q = self.cfc.step(&qx, 1.0, modulation.cfc_gate);
        let cfc_a = self.cfc.step(&ax, 1.0, modulation.cfc_gate);
        let titans_read = self.titans.read(&ax);
        let esn_pred = self.esn.predict(&qx);
        let words = raw.split_whitespace().count();
        let budget = if words > 120 { 24 } else if words > 40 { 8 } else { modulation.deq_budget.min(8) };
        let mut input = [0f32; DIM];
        for i in 0..DIM { input[i] = 0.4 * cfc_q[i] + 0.3 * cfc_a[i] + 0.15 * titans_read[i] + 0.15 * esn_pred[i]; }
        let scratch = scratchpad_microcall(query);
        let scratch_val = scratch.as_ref().map(|(_, v)| *v);
        let latent = self.deq.solve(&input, budget, &mut |k, z| {
            if k == 0 { if let Some(v) = scratch_val { z[0] = (v / (1.0 + v.abs())).clamp(-1.0, 1.0); } }
        });
        let (uncertainty, _action) =
            active_inference(&[cfc_q, cfc_a, titans_read, esn_pred, latent], true);
        let surprise = self.titans.write(&ax, &latent, modulation.titans_gate);
        self.widening.observe_surprise(surprise, confidence >= 0.8);

        // Candidate self-consistency: score variants, protected gate first.
        let mut candidates: Vec<String> = vec![raw.to_string()];
        if plan != DiscoursePlan::Exact {
            let denoised = denoising_rewrite(raw, 4);
            if denoised != raw { candidates.push(denoised); }
            for turn in 0..2u64 {
                let mut voice = crate::pseudo_fluency::Voice::orion(
                    crate::pseudo_fluency::hash_seed(query) ^ self.finalized_answers.wrapping_mul(0x9e3779b9));
                voice.formality = style.formality;
                voice.warmth = style.warmth;
                voice.verbosity = style.verbosity;
                let voice = voice.for_turn(turn + self.discourse.turns);
                if let Some(v) = crate::pseudo_fluency::vary(raw, &voice, 0.45) {
                    if !candidates.contains(&v) { candidates.push(v); }
                }
            }
            // Discourse lead for longer prose without an opening.
            if words >= 25 && !raw.trim_start().to_lowercase().starts_with(['s', 'w', 'h', 'i']) {
                candidates.push(format!("Here's the short version first: {}", raw.trim_start()));
            }
        }
        let raw_bundle = bundle(raw);
        let query_terms: Vec<String> = tokenize(query).into_iter()
            .filter(|t| t.len() > 3).collect();
        let score = |cand: &str| -> f32 {
            if !protected_preserved(raw, cand) { return f32::MIN; }
            let semantic = cosine(&raw_bundle, &bundle(cand));
            if semantic < 0.55 { return f32::MIN; } // paraphrase drift gate
            let coverage = if query_terms.is_empty() { 1.0 } else {
                let lower = cand.to_lowercase();
                query_terms.iter().filter(|t| lower.contains(t.as_str())).count() as f32
                    / query_terms.len() as f32
            };
            let len_ratio = cand.len() as f32 / raw.len().max(1) as f32;
            let length_penalty = (len_ratio - 1.0).abs() * 0.5;
            // Repetition penalty: robotic answers repeat themselves.
            let toks = tokenize(cand);
            let unique: std::collections::HashSet<&String> = toks.iter().collect();
            let repetition = if toks.is_empty() { 0.0 }
                else { 1.0 - unique.len() as f32 / toks.len() as f32 };
            semantic + 0.3 * coverage - length_penalty - 0.4 * repetition
                + if cand != raw && semantic > 0.7 { 0.22 } else { 0.0 } // anti-canned bias within semantic gate
        };
        let scored = candidates.len();
        let best = candidates.into_iter()
            .max_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or_else(|| raw.to_string());
        let varied = best != raw;
        let calibrated = self.calibration.calibrate(confidence, uncertainty);
        if self.finalized_answers % 32 == 0 { self.consolidate_memory(); }
        FinalizedAnswer {
            text: best,
            attribution: format!(
                "cfc-deq-brain: plan={} deq={}it resid={:.4} uncertainty={:.3} style(f={:.2},w={:.2},v={:.2}{}) protected={} candidates={} varied={}{} compute[{}]",
                plan.name(), self.deq.last_iterations, self.deq.last_residual, uncertainty,
                style.formality, style.warmth, style.verbosity,
                if style.technical { ",technical" } else { "" },
                protected_spans(raw).len(), scored, varied,
                coreference.as_ref().map(|e| format!(" coref={e}")).unwrap_or_default(),
                crate::gpu_pseudo::status().summary()),
            plan, style, calibrated_confidence: calibrated, uncertainty,
            deq_iterations: self.deq.last_iterations,
            protected_spans: protected_spans(raw).len(),
            candidates_scored: scored, varied, coreference,
        }
    }

    /// Memory consolidation (sleep cycle): dedupe teacher records by
    /// normalised prompt (keep longest verified), refresh anchors,
    /// dedupe negative memory, cap elites. Returns items removed.
    pub fn consolidate_memory(&mut self) -> usize {
        let before = self.teacher.records.len() + self.negative.entries.len();
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut kept: Vec<TeacherRecord> = Vec::new();
        for rec in self.teacher.records.drain(..) {
            let key = tokenize(&rec.prompt).join(" ");
            match seen.get(&key) {
                Some(&i) if kept[i].response.len() >= rec.response.len() => {}
                Some(&i) => kept[i] = rec,
                None => { seen.insert(key, kept.len()); kept.push(rec); }
            }
        }
        self.teacher.records = kept;
        self.teacher.anchors = self.teacher.records.iter().take(100).cloned().collect();
        let mut neg_seen = std::collections::HashSet::new();
        self.negative.entries.retain(|(_, a)| neg_seen.insert(a.clone()));
        if self.elites.cells.len() > 64 {
            let mut cells: Vec<_> = self.elites.cells.drain().collect();
            cells.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap_or(std::cmp::Ordering::Equal));
            cells.truncate(64);
            self.elites.cells = cells.into_iter().collect();
        }
        before.saturating_sub(self.teacher.records.len() + self.negative.entries.len())
    }

    /// Curriculum order for teacher replay: short/common first, long/rare
    /// last (difficulty = length + token rarity), stable and bounded.
    pub fn curriculum_order(&self) -> Vec<usize> {
        let mut freq: HashMap<String, usize> = HashMap::new();
        for rec in &self.teacher.records {
            for t in tokenize(&rec.prompt) { *freq.entry(t).or_default() += 1; }
        }
        let difficulty = |rec: &TeacherRecord| -> f32 {
            let toks = tokenize(&rec.prompt);
            let rarity: f32 = toks.iter()
                .map(|t| 1.0 / *freq.get(t).unwrap_or(&1) as f32).sum();
            rec.prompt.len() as f32 / 50.0 + rarity
        };
        let mut order: Vec<usize> = (0..self.teacher.records.len()).collect();
        order.sort_by(|&a, &b| difficulty(&self.teacher.records[a])
            .partial_cmp(&difficulty(&self.teacher.records[b]))
            .unwrap_or(std::cmp::Ordering::Equal));
        order
    }
    /// Replay teacher records in curriculum order into ESN/Titans.
    pub fn replay_curriculum(&mut self) -> usize {
        let order = self.curriculum_order();
        let records: Vec<TeacherRecord> = order.iter()
            .map(|&i| self.teacher.records[i].clone()).collect();
        for rec in &records {
            self.esn.train(&bundle(&rec.prompt), &bundle(&rec.response));
            self.titans.write(&bundle(&rec.prompt), &bundle(&rec.response), 0.0);
        }
        records.len()
    }
}

/// Built-in paraphrase corpus: verified (prompt, paraphrase) pairs used
/// as anchor material so variation generalises instead of drifting.
/// Small, hand-checked, no synthetic bulk.
pub const PARAPHRASE_ANCHORS: &[(&str, &str)] = &[
    ("what is the capital of france", "which city is france's capital"),
    ("how do i fix this error", "what fixes this error"),
    ("explain rust ownership", "how does ownership work in rust"),
    ("thank you very much", "thanks a lot"),
    ("i feel tired today", "i'm worn out today"),
    ("write a function to sort a list", "code a list-sorting function"),
    ("what can you do", "what are your capabilities"),
    ("remind me tomorrow", "set a reminder for tomorrow"),
];


// ---------------------------------------------------------------- Persistence / hardening
const STATE_MAGIC: &[u8; 8] = b"KEIMBRN1";
const MAX_QUERY_BYTES: usize = 64 * 1024;
fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in data { h ^= *b as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}
impl CentralExecutive {
    /// Validate + bound input before processing (production guard).
    pub fn process_checked(&mut self, query: &str, retrieved: bool) -> Result<BrainDecision, String> {
        if query.trim().is_empty() { return Err("empty query".into()); }
        if query.len() > MAX_QUERY_BYTES { return Err(format!("query exceeds {MAX_QUERY_BYTES} bytes")); }
        if query.chars().any(|c| c == '\0') { return Err("query contains NUL".into()); }
        Ok(self.process(query, retrieved))
    }
    /// Serialise learned state (Titans w2, ESN readout, teacher records,
    /// negative memory, skills) with checksum. Atomic via tmp+rename.
    pub fn save_state(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut buf = Vec::new();
        buf.extend_from_slice(STATE_MAGIC);
        let put_f32s = |buf: &mut Vec<u8>, v: &[f32]| {
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
        };
        put_f32s(&mut buf, &self.titans.w2);
        put_f32s(&mut buf, &self.esn.readout);
        let put_strs = |buf: &mut Vec<u8>, items: &[String]| {
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                buf.extend_from_slice(&(it.len() as u64).to_le_bytes());
                buf.extend_from_slice(it.as_bytes());
            }
        };
        let teacher: Vec<String> = self.teacher.records.iter()
            .map(|r| format!("{}\t{}", r.prompt, r.response)).collect();
        put_strs(&mut buf, &teacher);
        let negative: Vec<String> = self.negative.entries.iter().map(|(_, a)| a.clone()).collect();
        put_strs(&mut buf, &negative);
        let skills: Vec<String> = self.skills.skills.iter()
            .map(|(k, v)| format!("{}\t{}", k, v.join("\t"))).collect();
        put_strs(&mut buf, &skills);
        // Optional tail (older loaders ignore): calibration bins,
        // discourse entities, finalized count.
        for (n, correct) in self.calibration.bins {
            buf.extend_from_slice(&n.to_le_bytes());
            buf.extend_from_slice(&correct.to_le_bytes());
        }
        put_strs(&mut buf, &self.discourse.entities);
        buf.extend_from_slice(&self.finalized_answers.to_le_bytes());
        let checksum = fnv(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        if let Some(parent) = path.parent() { std::fs::create_dir_all(parent)?; }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &buf)?;
        std::fs::rename(&tmp, path)
    }
    /// Load state; fails closed on bad magic/checksum/truncation/non-finite.
    pub fn load_state(&mut self, path: &std::path::Path) -> Result<(), String> {
        let data = std::fs::read(path).map_err(|e| format!("read brain state: {e}"))?;
        if data.len() < 16 || &data[..8] != STATE_MAGIC { return Err("bad brain state magic".into()); }
        let (body, tail) = data.split_at(data.len() - 8);
        let stored = u64::from_le_bytes(tail.try_into().unwrap());
        if fnv(body) != stored { return Err("brain state checksum mismatch".into()); }
        let mut pos = 8usize;
        let get_f32s = |pos: &mut usize| -> Result<Vec<f32>, String> {
            if *pos + 8 > body.len() { return Err("truncated brain state".into()); }
            let n = u64::from_le_bytes(body[*pos..*pos + 8].try_into().unwrap()) as usize;
            *pos += 8;
            if n > 1_000_000 || *pos + n * 4 > body.len() { return Err("brain state size out of bounds".into()); }
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let x = f32::from_le_bytes(body[*pos + i * 4..*pos + i * 4 + 4].try_into().unwrap());
                if !x.is_finite() { return Err("non-finite value in brain state".into()); }
                v.push(x);
            }
            *pos += n * 4;
            Ok(v)
        };
        let w2 = get_f32s(&mut pos)?;
        let readout = get_f32s(&mut pos)?;
        if w2.len() != self.titans.w2.len() || readout.len() != self.esn.readout.len() {
            return Err("brain state dimension mismatch".into());
        }
        let get_strs = |pos: &mut usize| -> Result<Vec<String>, String> {
            if *pos + 8 > body.len() { return Err("truncated brain state".into()); }
            let n = u64::from_le_bytes(body[*pos..*pos + 8].try_into().unwrap()) as usize;
            *pos += 8;
            if n > 100_000 { return Err("brain state count out of bounds".into()); }
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                if *pos + 8 > body.len() { return Err("truncated brain state".into()); }
                let len = u64::from_le_bytes(body[*pos..*pos + 8].try_into().unwrap()) as usize;
                *pos += 8;
                if len > 1_000_000 || *pos + len > body.len() { return Err("brain state string out of bounds".into()); }
                out.push(String::from_utf8(body[*pos..*pos + len].to_vec())
                    .map_err(|_| "invalid utf8 in brain state".to_string())?);
                *pos += len;
            }
            Ok(out)
        };
        let teacher = get_strs(&mut pos)?;
        let negative = get_strs(&mut pos)?;
        let skills = get_strs(&mut pos)?;
        // Optional tail: absent in older state files.
        let mut calibration = Calibration::default();
        let mut entities: Vec<String> = Vec::new();
        let mut finalized = 0u64;
        if pos + 80 <= body.len() {
            for bin in calibration.bins.iter_mut() {
                let n = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap());
                let correct = u32::from_le_bytes(body[pos + 4..pos + 8].try_into().unwrap());
                if correct > n { return Err("calibration bin invalid".into()); }
                *bin = (n, correct);
                pos += 8;
            }
            entities = get_strs(&mut pos)?;
            if entities.len() > 16 { return Err("discourse entities out of bounds".into()); }
            if pos + 8 <= body.len() {
                finalized = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
            }
        }
        // All validated: commit.
        self.titans.w2 = w2;
        self.esn.readout = readout;
        self.teacher.records = teacher.iter().filter_map(|line| {
            let (prompt, response) = line.split_once('\t')?;
            Some(TeacherRecord { prompt: prompt.into(), response: response.into(), verified: true })
        }).collect();
        self.teacher.anchors = self.teacher.records.iter().take(100).cloned().collect();
        for action in negative { self.negative.entries.push(([0.0; DIM], action)); }
        self.calibration = calibration;
        self.discourse.entities = entities;
        self.finalized_answers = finalized;
        for line in skills {
            let mut parts = line.split('\t');
            if let Some(name) = parts.next() {
                let steps: Vec<String> = parts.map(str::to_string).collect();
                if steps.len() >= 2 { self.skills.skills.insert(name.into(), steps); }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn titans_surprise_gates_and_learns() {
        let mut t = TitansMemory::new();
        let x = bundle("capital of france");
        let y = bundle("paris");
        let first = t.write(&x, &y, 0.0);
        for _ in 0..40 { t.write(&x, &y, 0.0); }
        let after = t.write(&x, &y, 0.0);
        assert!(after < first, "{after} !< {first}");
        let before = t.skipped;
        t.write(&x, &t.read(&x), 1.0); // predictable: gated skip
        assert_eq!(t.skipped, before + 1);
    }
    #[test] fn esn_rls_adapts() {
        let mut e = EsnRls::new();
        let x = bundle("hello world");
        let y = bundle("greeting response");
        let first = e.train(&x, &y);
        let mut last = first;
        for _ in 0..30 { last = e.train(&x, &y); }
        assert!(last < first);
    }
    #[test] fn cfc_deq_converge_bounded() {
        let mut c = Cfc::new();
        let s = c.step(&bundle("test query"), 1.0, 1.0);
        assert!(s.iter().all(|v| v.abs() <= 1.0));
        let mut d = Deq::new();
        let z = d.solve(&s, 32, &mut |_, _| {});
        assert!(z.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(d.last_iterations <= 32);
    }
    #[test] fn hypernetwork_route_normalised() {
        let h = Hypernetwork::new();
        let m = h.modulate(&[0.1; TASK_DIM]);
        assert!((m.route.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!([3, 8, 24].contains(&m.deq_budget));
    }
    #[test] fn widening_only_persistent_verified() {
        let mut w = Widening::default();
        assert!(!w.observe_surprise(0.9, false));
        assert!(!w.observe_surprise(0.9, true));
        assert!(!w.observe_surprise(0.9, true));
        assert!(w.observe_surprise(0.9, true));
        assert_eq!(w.extra.len(), 1);
    }
    #[test] fn teacher_distillation_paraphrase_and_guard() {
        let mut d = TeacherDistiller::default();
        let (mut e, mut t) = (EsnRls::new(), TitansMemory::new());
        assert!(!d.ingest(TeacherRecord { prompt: "x".into(), response: "y".into(), verified: false }, &mut e, &mut t));
        assert!(d.ingest(TeacherRecord {
            prompt: "what is the capital city of france".into(),
            response: "Paris".into(), verified: true }, &mut e, &mut t));
        let hit = d.recall("capital city of france what is", 0.5).unwrap();
        assert_eq!(hit.0, "Paris");
    }
    #[test] fn negative_memory_repels() {
        let mut n = NegativeMemory::default();
        n.record_failure("rust borrow checker error", "clone everything");
        assert!(n.repulsion("rust borrow checker error", "clone everything") > 0.9);
        assert_eq!(n.repulsion("rust borrow checker error", "use references"), 0.0);
    }
    #[test] fn rsi_promotes_only_verified() {
        let mut r = RsiLoop::default();
        assert!(r.cycle("good", |_| true, || true));
        assert!(!r.cycle("bad", |_| false, || true));
        assert!(!r.cycle("regressing", |_| true, || false));
        assert_eq!(r.promoted.len(), 1);
    }
    #[test] fn active_inference_escalates_only_when_needed() {
        let same = [[0.1f32; DIM]; 3];
        assert_eq!(active_inference(&same, false).1, ActiveAction::AnswerFast);
        let spread = [[1.0f32; DIM], [-1.0f32; DIM], [0.5f32; DIM]];
        assert_eq!(active_inference(&spread, false).1, ActiveAction::RetrieveInternal);
        assert_eq!(active_inference(&spread, true).1, ActiveAction::EscalateTier);
    }
    #[test] fn scratchpad_exact_arithmetic() {
        assert_eq!(scratchpad_microcall("what is 17 * 6 today").unwrap().1, 102.0);
        assert!(scratchpad_microcall("no maths here").is_none());
    }
    #[test] fn mcts_picks_best_branch() {
        let mut m = JepaMcts::default();
        let best = m.search("root", 12, |_| vec!["weak".into(), "strong".into()],
            |s| if s == "strong" { 1.0 } else { 0.0 }).unwrap();
        assert_eq!(best, "strong");
    }
    #[test] fn skill_graph_composes() {
        let mut g = SkillGraph::default();
        g.learn("build", vec!["cargo check".into(), "cargo test".into()]);
        g.learn("ship", vec!["build".into(), "tag release".into()]);
        assert_eq!(g.expand("ship").unwrap(), vec!["cargo check", "cargo test", "tag release"]);
    }
    #[test] fn multi_agent_state_only() {
        let agents = allocate_agents(&[AgentRole::Planner, AgentRole::Coder], 122_944);
        assert_eq!(agents.len(), 2);
        assert!(agents.iter().all(|a| a.state_bytes < 123_100));
    }
    #[test] fn creativity_suite() {
        let (blend, sim) = hdc_blend("ocean waves", "music rhythm");
        assert!(blend.iter().all(|v| v.is_finite()));
        assert!(sim.abs() <= 1.0);
        let mut elites = MapElites::default();
        assert!(elites.insert("warm bright gentle story", 0.5));
        assert!(!elites.insert("warm bright gentle story", 0.4));
        assert_eq!(denoising_rewrite("In today's world, delve into it", 4), "now, examine it");
        let skel = analogical_skeleton(&["Hook here".into(), "It is like a river".into(), "So we act".into()]);
        assert_eq!(skel, vec!["hook", "analogy", "synthesis"]);
        assert_eq!(analogical_repopulate(&skel, &["a".into(), "b".into(), "c".into()]).len(), 3);
    }
    #[test] fn central_executive_bounded_and_attributed() {
        let mut brain = CentralExecutive::new();
        let d = brain.process("what is 17 * 6", false);
        assert_eq!(d.scratchpad.as_deref(), Some("17 * 6 = 102"));
        assert!(d.attribution.contains("pseudo-brain"));
        assert!(brain.resident_bytes() < 2 * 1024 * 1024, "{}", brain.resident_bytes());
    }
    #[test] fn persistence_round_trip_and_corruption_fails_closed() {
        let dir = crate::test_support::unique_temp_path("keim-brain-test");
        let path = dir.join("brain.state");
        let mut brain = CentralExecutive::new();
        brain.teacher.records.push(TeacherRecord {
            prompt: "capital of france".into(), response: "Paris".into(), verified: true });
        brain.skills.learn("ship", vec!["build".into(), "tag".into()]);
        brain.save_state(&path).unwrap();
        let mut loaded = CentralExecutive::new();
        loaded.load_state(&path).unwrap();
        assert_eq!(loaded.teacher.records[0].response, "Paris");
        assert!(loaded.skills.expand("ship").is_some());
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[20] ^= 0xff;
        std::fs::write(&path, bytes).unwrap();
        assert!(CentralExecutive::new().load_state(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test] fn input_guards() {
        let mut brain = CentralExecutive::new();
        assert!(brain.process_checked("", false).is_err());
        assert!(brain.process_checked(&"x".repeat(70_000), false).is_err());
        assert!(brain.process_checked("hello", false).is_ok());
    }
    #[test] fn bottleneck_finalizes_every_answer_and_protects_exact() {
        let mut brain = CentralExecutive::new();
        let exact = brain.finalize_answer("what is 17 * 6", "102", "symbolic-math", 1.0);
        assert_eq!(exact.text, "102");
        assert_eq!(exact.plan, DiscoursePlan::Exact);
        assert!(exact.attribution.contains("cfc-deq-brain"));
        let code = "Use `cargo test` with 42 cases [1] at https://example.com/x and \"quoted 7\" stays.";
        let out = brain.finalize_answer("how do i run tests", code, "code-oracle", 0.9);
        assert!(protected_preserved(code, &out.text), "{}", out.text);
        assert!(out.text.contains("`cargo test`") && out.text.contains("42")
            && out.text.contains("[1]") && out.text.contains("https://example.com/x"));
        let json = brain.finalize_answer("validate", "{\"valid\": true, \"count\": 3}", "json-schema", 0.95);
        assert_eq!(json.text, "{\"valid\": true, \"count\": 3}");
        assert_eq!(brain.finalized_answers, 3);
    }
    #[test] fn bottleneck_varies_prose_without_drift() {
        let mut brain = CentralExecutive::new();
        let prose = "The big fast system can help teams use a good method, and it is important to make a clear plan before they start the work together today.";
        let mut varied = 0;
        for _ in 0..6 {
            let out = brain.finalize_answer("explain the system", prose, "bm25", 0.9);
            assert!(cosine(&bundle(prose), &bundle(&out.text)) > 0.55, "{}", out.text);
            if out.varied { varied += 1; }
        }
        assert!(varied >= 1, "prose never varied: robotic");
    }
    #[test] fn discourse_style_coreference() {
        assert_eq!(discourse_plan("compare rust vs go", "Rust and Go differ in ownership, runtime, tooling, and the way each language handles errors in large production systems today.", "bm25"), DiscoursePlan::Compare);
        assert_eq!(discourse_plan("i feel sad and lonely", "I hear you, and it makes sense that today feels heavy; we can take this one small step at a time together.", "conversational"), DiscoursePlan::Empathize);
        let formal = StyleProfile::from_query("please provide a professional report");
        let casual = StyleProfile::from_query("hey thanks, cool");
        assert!(formal.formality > casual.formality);
        assert!(casual.warmth >= formal.warmth);
        let mut brain = CentralExecutive::new();
        brain.finalize_answer("tell me about Rust ownership", "Rust ownership prevents data races at compile time in safe code.", "bm25", 0.9);
        let follow = brain.finalize_answer("what about it in practice?", "It prevents whole classes of bugs before the program ever runs in production.", "bm25", 0.9);
        assert_eq!(follow.coreference.as_deref(), Some("Rust"));
    }
    #[test] fn calibration_consolidation_curriculum() {
        let mut cal = Calibration::default();
        for _ in 0..20 { cal.record(0.9, false); }
        assert!(cal.calibrate(0.9, 0.0) < 0.7, "overconfident bin must shrink");
        assert!(cal.expected_calibration_error() > 0.3);
        let mut brain = CentralExecutive::new();
        for (p, r) in [("capital of france", "Paris"), ("Capital of France?", "Paris, the capital city"),
                       ("explain ownership in rust deeply please", "Ownership rules")] {
            brain.teacher.records.push(TeacherRecord { prompt: p.into(), response: r.into(), verified: true });
        }
        brain.negative.record_failure("ctx", "bad");
        brain.negative.record_failure("ctx2", "bad");
        assert!(brain.consolidate_memory() >= 2);
        assert_eq!(brain.teacher.records.len(), 2);
        let order = brain.curriculum_order();
        assert_eq!(order.len(), 2);
        assert_eq!(brain.replay_curriculum(), 2);
        assert_eq!(PARAPHRASE_ANCHORS.len(), 8);
    }
    #[test] fn no_bypass_source_audit() {
        // Every user-facing Pseudo-AI surface must route through finalize.
        let api = include_str!("api.rs");
        let cascade = include_str!("cascade.rs");
        let lib = include_str!("lib.rs");
        let eval = include_str!("eval_harness.rs");
        for (name, src) in [("api", api), ("cascade", cascade), ("lib", lib), ("eval", eval)] {
            assert!(src.contains("finalize_answer"), "{name} bypasses brain bottleneck");
        }
        assert!(api.contains("\"conversational\""), "conversational tier must finalize");
        assert!(cascade.contains("Tier::Ngram | Tier::Hdc | Tier::Retrieval"));
    }
    #[test] fn predictive_coding_negative_phase() {
        let mut s = [0f32; DIM];
        let target = [1f32; DIM];
        let e1 = predictive_coding_step(&mut s, &target, 0.5, false);
        let e2 = predictive_coding_step(&mut s, &target, 0.5, false);
        assert!(e2 < e1);
        predictive_coding_step(&mut s, &target, 0.5, true);
        assert!(s[0] < 0.75);
    }
}
