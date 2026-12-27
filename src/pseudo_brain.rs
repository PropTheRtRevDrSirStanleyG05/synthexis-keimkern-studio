//! Central Executive Brain for Tier-1 Pseudo-AI (docs/pseudo-brain.md).
//!
//! One dense-f32 cortex (no seeded/PRNG weights, no attention, no KV
//! cache, resident well under 2 MiB) that every symbolic solver, memory
//! and search loop reports structured latent facts to. It owns: Titans
//! neural memory (Tier-1 Pseudo-AI executive-brain memory, companion
//! to — not inside — the Chimera recurrence; this brain contains no
//! Gated DeltaNet), ESN+RLS interface, CfC liquid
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
/// Attention-free Titans neural memory for the Tier-1 Pseudo-AI
/// executive brain: compact SwiGLU MLP (no biases: h = silu(w1 x),
/// y = w2 h) updated at test time by surprise (prediction-error
/// gradient) with momentum and adaptive forgetting. Both w1 and w2
/// train online on every ungated write. This is executive-brain
/// memory, a companion to the Chimera recurrence — it is not a layer
/// inside that stack and this brain contains no Gated DeltaNet.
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
    /// (surprise below gate) skip the gradient step entirely. Ungated
    /// writes train the full MLP: gradient flows through the SwiGLU
    /// hidden layer into both w2 and w1.
    pub fn write(&mut self, x: &[f32; DIM], target: &[f32; DIM], gate: f32) -> f32 {
        let y = self.read(x);
        let surprise = y.iter().zip(target).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / DIM as f32;
        if surprise < gate { self.skipped += 1; return surprise; }
        // Forward pre-activations/hidden, matching the read path
        // (gpu_pseudo::titans_read): s = w1 x, h = silu(s), y = w2 h.
        let mut s = [0f32; TITANS_HIDDEN];
        let mut h = [0f32; TITANS_HIDDEN];
        for j in 0..TITANS_HIDDEN {
            s[j] = (0..DIM).map(|i| self.w1[j * DIM + i] * x[i]).sum();
            h[j] = s[j] * sigmoid(s[j]);
        }
        // Hidden delta dL/ds_j, computed with w2 BEFORE its update so
        // both gradients are taken at the same (pre-write) parameters.
        // Same loss convention as the w2 gradient below (MSE gradient
        // with the factor 2 absorbed into theta):
        //   dL/dh_j = sum_i (y_i - target_i) * w2[i,j] / DIM
        //   d silu(s)/ds = sigmoid(s) * (1 + s * (1 - sigmoid(s)))
        let mut delta = [0f32; TITANS_HIDDEN];
        for j in 0..TITANS_HIDDEN {
            let dh: f32 = (0..DIM)
                .map(|i| (y[i] - target[i]) * self.w2[i * TITANS_HIDDEN + j])
                .sum::<f32>() / DIM as f32;
            let sig = sigmoid(s[j]);
            delta[j] = dh * sig * (1.0 + s[j] * (1.0 - sig));
        }
        // Momentum surprise S = eta*S - theta*grad, forgetting
        // M = (1-alpha)*M + S, applied identically to w2 and w1. The
        // momentum buffer is [w1 half | w2 half].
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
        for j in 0..TITANS_HIDDEN {
            for k in 0..DIM {
                let idx = j * DIM + k;
                let grad = delta[j] * x[k];
                self.momentum[idx] = eta * self.momentum[idx] - theta * grad;
                self.w1[idx] = (1.0 - alpha) * self.w1[idx] + self.momentum[idx];
            }
        }
        self.updates += 1;
        surprise
    }
    pub fn resident_bytes(&self) -> usize {
        (self.w1.len() + self.w2.len() + self.momentum.len()) * 4
    }
    /// Tiny dense Tier 1 weights (w1, w2) — TierWeights, not bus state.
    pub fn weights(&self) -> (Vec<f32>, Vec<f32>) { (self.w1.clone(), self.w2.clone()) }
    pub fn set_weights(&mut self, w1: &[f32], w2: &[f32]) -> Result<(), String> {
        if w1.len() != self.w1.len() || w2.len() != self.w2.len() {
            return Err("brain titans weights shape mismatch".into());
        }
        if w1.iter().chain(w2.iter()).any(|x| !x.is_finite()) {
            return Err("brain titans weights must be finite".into());
        }
        self.w1.copy_from_slice(w1); self.w2.copy_from_slice(w2); Ok(())
    }
    pub fn momentum(&self) -> Vec<f32> { self.momentum.clone() }
    pub fn set_online_state(&mut self, momentum: &[f32], updates: u64, skipped: u64) -> Result<(), String> {
        if momentum.len() != self.momentum.len() || momentum.iter().any(|x| !x.is_finite()) {
            return Err("brain titans online state invalid".into());
        }
        self.momentum.copy_from_slice(momentum);
        self.updates = updates; self.skipped = skipped; Ok(())
    }
    pub fn dims(&self) -> (usize, usize) { (DIM, TITANS_HIDDEN) }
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
    /// Calibrated uncertainty-router decision for this query
    /// (architecture additions, production-wired 2026-12-26).
    pub route_choice: crate::architecture_additions::RouteChoice,
    pub task_type: &'static str,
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
    /// Calculator grounding (Stanley 2026-12-25): active internal
    /// exact computation inside this bottleneck, default ON. Not a
    /// callable tool; see crate::calc_grounding.
    pub calculator_grounding: bool,
    /// Code verification (Stanley Phase 2, 2026-12-26): active
    /// internal verification of fenced code blocks in drafts inside
    /// this bottleneck, default ON (env KEIMKERN_CODE_VERIFICATION=off
    /// disables). Not a callable tool; see crate::code_verify.
    pub code_verification: bool,
    /// Cumulative code blocks verified by the gate.
    pub code_verifications: u64,
    /// Reasoning core preset (Stanley 2026-12-25): default 1B
    /// effective reasoning compute. Core weights lazy-load on first
    /// use when installed via `install_reasoning_core`.
    pub reasoning_preset: crate::reasoning_core::ReasoningPreset,
    pub reasoning_core: Option<std::sync::Arc<crate::reasoning_core::ReasoningCore>>,
    pub reasoning_runs: u64,
    /// Architecture additions (2026-12-25): calibrated router,
    /// sleep consolidator, skill library — all KB-scale resident.
    pub router: crate::architecture_additions::UncertaintyRouter,
    pub consolidator: crate::architecture_additions::SleepConsolidator,
    pub skills_library: crate::architecture_additions::SkillLibrary,
    /// Frontier-gap (2026-12-25): knowledge coverage index +
    /// long-document hierarchical memory, consulted in the bottleneck
    /// for cited evidence accounting (never overrides calculator gate).
    /// Tier availability for router decisions, set by the host
    /// (api.rs: Tier 2 = escalation enabled + private profile,
    /// Tier 3 = GGUF backend configured). Default both false:
    /// router then chooses Tier 1 presets or abstains, never
    /// silently assumes an outbound tier exists.
    pub tier2_available: bool,
    pub tier3_available: bool,
    /// Last router decision + task type (attribution/status).
    pub last_route: Option<crate::architecture_additions::RouteChoice>,
    pub last_task_type: &'static str,
    /// Wall time of the previous finalize_answer, feeding the
    /// latency governor on the next answer's reasoning preset.
    pub last_finalize_ms: u64,
    pub knowledge: crate::knowledge_coverage::KnowledgeIndex,
    pub longdoc: crate::longdoc_memory::LongDocMemory,
    pub frontier_evidence_hits: u64,
    /// Cumulative verified calculations performed by the gate.
    pub grounding_calculations: u64,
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
               discourse: DiscourseState::default(),
               calculator_grounding: true, grounding_calculations: 0,
               code_verification: !matches!(
                   std::env::var("KEIMKERN_CODE_VERIFICATION").as_deref(),
                   Ok("off") | Ok("0") | Ok("false")),
               code_verifications: 0,
               reasoning_preset: crate::reasoning_core::ReasoningPreset::default(),
               reasoning_core: None, reasoning_runs: 0,
               router: crate::architecture_additions::UncertaintyRouter::default(),
               consolidator: crate::architecture_additions::SleepConsolidator::new(Vec::new()),
               skills_library: crate::architecture_additions::SkillLibrary::default(),
               knowledge: crate::knowledge_coverage::KnowledgeIndex::new(
                   crate::knowledge_coverage::KnowledgeConfig::default()),
               longdoc: crate::longdoc_memory::LongDocMemory::new(
                   crate::longdoc_memory::LongDocConfig::default()),
               tier2_available: false, tier3_available: false,
               last_route: None, last_task_type: "general",
               last_finalize_ms: 0,
               frontier_evidence_hits: 0 }
    }
    /// Structured latent facts in, routing/uncertainty/action out.
    /// Exact symbolic answers remain authoritative upstream (Gate 0);
    /// the brain decides how hard to think and whether to escalate.
    pub fn process(&mut self, query: &str, retrieved: bool) -> BrainDecision {
        // Perception FIRST (parity with StanPress Brain.process):
        // deterministic calculator numeric perception runs before
        // CfC/Titans/router so every downstream stage sees the exact
        // primary trace, not just the raw query. The verified value
        // enters the DEQ latent; scratchpad is the fallback.
        let perception: Vec<crate::calc_grounding::CalcTrace> =
            if self.calculator_grounding {
                crate::calc_grounding::perceive(query)
            } else {
                Vec::new()
            };
        let perception_latent = perception
            .iter()
            .filter_map(|t| t.value)
            .find(|v| v.is_finite())
            .map(|v| (v / (1.0 + v.abs())).clamp(-1.0, 1.0) as f32);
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
            if k == 0 {
                if let Some(v) = perception_latent {
                    z[0] = v;
                } else if let Some(v) = scratch_val {
                    z[0] = (v / (1.0 + v.abs())).clamp(-1.0, 1.0);
                }
            }
        });
        let (uncertainty, action) = active_inference(&[cfc_state, titans_read, esn_pred, latent], retrieved);
        // Surprise-gated Titans write + widening under persistent surprise.
        let surprise = self.titans.write(&x, &latent, modulation.titans_gate);
        self.widening.observe_surprise(surprise, true);
        // Calibrated uncertainty router (production call site):
        // pre-answer tier/preset decision from verified outcomes.
        let task_type = if perception_latent.is_some() {
            "arithmetic"
        } else {
            crate::architecture_additions::task_type_for(query, "")
        };
        let route_choice = self.router.choose(
            task_type, self.tier2_available, self.tier3_available);
        self.last_route = Some(route_choice);
        self.last_task_type = task_type;
        BrainDecision {
            route: modulation.route, route_choice, task_type,
            uncertainty, action,
            deq_iterations: self.deq.last_iterations, deq_residual: self.deq.last_residual,
            scratchpad: scratch.map(|(s, _)| s),
            attribution: format!(
                "pseudo-brain: CfC+DEQ({} it, resid {:.4}) Titans(surprise {:.4}) ESN/RLS hyper-route {:?} uncertainty {:.3} -> {:?} compute[{}]",
                self.deq.last_iterations, self.deq.last_residual, surprise,
                modulation.route.map(|r| (r * 100.0).round() / 100.0), uncertainty, action,
                crate::gpu_pseudo::status().summary())
                + &format!(" router[{} task={} predicted={:.3}] calc-perception[traces={}]",
                    route_choice.label(), task_type, self.router.predict(task_type),
                    perception.len()),
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.titans.resident_bytes() + self.esn.resident_bytes() + self.cfc.resident_bytes()
            + self.deq.resident_bytes() + self.hyper.resident_bytes()
            + self.widening.resident_bytes() + self.teacher.resident_bytes()
            + self.negative.resident_bytes() + self.skills.resident_bytes()
            + self.elites.resident_bytes() + self.discourse.resident_bytes()
            + self.router.resident_bytes() + self.consolidator.resident_bytes()
            + self.skills_library.resident_bytes()
            + self.knowledge.resident_bytes() + self.longdoc.resident_bytes() + 256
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
    /// Calculator grounding report for this answer (calculations
    /// performed, verified numerals, corrections, hedges).
    pub grounding: crate::calc_grounding::GroundingReport,
    /// Reasoning-core report for this answer (preset, passes, halt).
    pub reasoning: Option<crate::reasoning_core::ReasoningReport>,
    /// Proof-carrying trace for this answer.
    pub trace: crate::architecture_additions::AnswerTrace,
    /// Code-verification reports for code blocks in the draft
    /// (fenced or unfenced code-like; bounded budget; empty when
    /// disabled or no code blocks).
    pub code_reports: Vec<crate::code_verify::CodeVerificationReport>,
    /// Citation-hybrid stage summary when the query supplied a
    /// passage/context and the draft was prose-checked against it.
    pub citation: Option<String>,
    /// Code-repair selection summary when a failing block was
    /// repair-attempted (applied repair name, or none-passed).
    pub code_repair: Option<String>,
}

/// Real proof-trace tier label for a mechanism string (bug hunt
/// 2026-12-26: trace tier was hardcoded "tier1-pseudo" even for
/// Tier 2 API / Tier 3 GGUF answers finalized through here).
pub fn trace_tier_for_mechanism(mechanism: &str) -> &'static str {
    let m = mechanism.to_ascii_lowercase();
    if m.contains("tier2") || m.contains("tier-2") || m.contains("external-api")
        || m.contains("byok") || m.contains("noauth") || m.contains("no-auth")
    {
        "tier2-noauth-byok-api"
    } else if m.contains("tier3") || m.contains("tier-3") || m.contains("gguf") {
        "tier3-local-gguf-final"
    } else if m.contains("keimkern-core") {
        "keimkern-core"
    } else if m.contains("orion-synthexis") || m.contains("expert") {
        "orion-synthexis-expert"
    } else {
        "tier1-pseudo"
    }
}

/// Passage/context supplied in the query (extractive/QA shapes):
/// text after `Passage:`/`Context:`/`Premise:` up to the next
/// labelled field or instruction line.
fn passage_from_query(query: &str) -> Option<String> {
    for label in ["Passage:", "Context:", "Premise:"] {
        if let Some(pos) = query.find(label) {
            let rest = &query[pos + label.len()..];
            let mut end = rest.len();
            for marker in ["\nQuestion:", "\nHypothesis:", "\nAnswer ", "\nGive ",
                "\nDoes ", "\nIs the", "\nBased on"] {
                if let Some(p) = rest.find(marker) {
                    end = end.min(p);
                }
            }
            let passage = rest[..end].trim();
            if passage.split_whitespace().count() >= 8 {
                return Some(passage.to_string());
            }
        }
    }
    None
}

/// Sentence split that does not break decimals (`3.5`) or initials.
fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut start = 0usize;
    for i in 0..chars.len() {
        if matches!(chars[i], '.' | '!' | '?') {
            let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_digit = chars.get(i + 1).is_some_and(|c| c.is_ascii_digit());
            if prev_digit && next_digit {
                continue;
            }
            let at_end = i + 1 >= chars.len();
            let next_space_cap = chars.get(i + 1).is_some_and(|c| c.is_whitespace())
                && chars[i + 1..].iter().find(|c| !c.is_whitespace())
                    .is_some_and(|c| c.is_uppercase() || c.is_ascii_digit());
            if at_end || next_space_cap {
                let sent: String = chars[start..=i].iter().collect();
                let sent = sent.trim().to_string();
                if !sent.is_empty() {
                    out.push(sent);
                }
                start = i + 1;
            }
        }
    }
    let tail: String = chars[start.min(chars.len())..].iter().collect();
    let tail = tail.trim().to_string();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Citation-hybrid stage of the executive for passage-grounded
/// prose drafts: each draft sentence is verified (lexical+semantic hybrid with hard
/// gates, `additions_f::verify_citation`) against its best-matching
/// passage sentence. Unsupported/contradicted sentences are dropped
/// when at least one supported sentence remains; when none is
/// supported the draft is kept but hedged (prose only). Exact payloads (short
/// spans, letter choices, bare numbers, code) are never rewritten —
/// their hedge is metadata-only (hedged=true in the summary) —
/// the stage is for prose that claims passage support.
/// Returns (text, summary) with summary None when not applicable.
fn citation_stage(query: &str, draft: &str) -> (String, Option<String>) {
    let Some(passage) = passage_from_query(query) else {
        return (draft.to_string(), None);
    };
    let t = draft.trim();
    let letter_choice = t.len() > 2
        && t.as_bytes()[0].is_ascii_uppercase() && t.as_bytes()[1] == b'.';
    if t.starts_with("```") || crate::code_verify::is_code_like(t) {
        return (draft.to_string(), None);
    }
    // Exact payloads are citation-checked too (previously skipped,
    // so grounded answers recorded checked=0): a letter choice is
    // supported when its choice text is passage-supported, a span
    // when it occurs in the passage, a numeral when it occurs in
    // the passage. The payload itself is never rewritten except
    // hedging an unsupported span.
    if letter_choice
        || t.split_whitespace().count() <= 6
        || t.parse::<f64>().is_ok()
        || matches!(t.to_ascii_lowercase().as_str(), "yes" | "no" | "true" | "false")
    {
        let passage_lower = passage.to_ascii_lowercase();
        let supported = if letter_choice {
            let choice_text = t[2..].trim().to_ascii_lowercase();
            let words: Vec<&str> = choice_text
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.len() > 3)
                .collect();
            !words.is_empty()
                && words.iter().filter(|w| passage_lower.contains(*w)).count() * 2
                    >= words.len()
        } else if t.parse::<f64>().is_ok() {
            passage_lower.contains(&t.to_ascii_lowercase())
        } else {
            passage_lower.contains(&t.to_ascii_lowercase())
        };
        if supported {
            return (draft.to_string(), Some(
                "citation-hybrid[checked=1 supported=1 dropped=0 hedged=false exact=true]"
                    .to_string()));
        }
        // Structured/short-form surface is NEVER rewritten: an
        // entailment label ("neutral"), MC letter, numeral, yes/no
        // or short span must stay byte-identical or downstream
        // one-word/structured scorers mark it unanswered (run4:
        // "Based on the passage, neutral" -> ANLI/CB answered=0).
        // The hedge lives in attribution/metadata only; the prose
        // branch below is the only place a textual hedge may appear.
        return (draft.to_string(), Some(
            "citation-hybrid[checked=1 supported=0 dropped=0 hedged=true exact=true]"
                .to_string()));
    }
    let sentences = split_sentences(t);
    if sentences.len() < 2 {
        return (draft.to_string(), None);
    }
    let passage_sents = split_sentences(&passage);
    if passage_sents.is_empty() {
        return (draft.to_string(), None);
    }
    let content = |s: &str| -> std::collections::HashSet<String> {
        tokenize(s).into_iter().filter(|w| w.len() > 3).collect()
    };
    let passage_sets: Vec<std::collections::HashSet<String>> =
        passage_sents.iter().map(|s| content(s)).collect();
    // A structured label/answer sentence ("Neutral.",
    // "Answer: (B) ...", "B. asleep") is the answer surface, not
    // a passage claim: dropping it as unsupported turns an
    // answered structured response into unanswered prose (same
    // collapse class as the exact-branch hedge; StanPress parity).
    let is_structured = |sent: &str| -> bool {
        let low = sent.trim().to_ascii_lowercase();
        let bare = low.trim_end_matches(['.', '!']);
        matches!(bare, "entailment" | "neutral" | "contradiction"
            | "yes" | "no" | "true" | "false")
            || (low.starts_with("answer:")
                && low[7..].trim_start().trim_start_matches('(')
                    .chars().next().is_some_and(|c| ('a'..='f').contains(&c)))
            || (sent.len() > 2 && sent.as_bytes()[0].is_ascii_uppercase()
                && sent.as_bytes()[1] == b'.'
                && sent.split_whitespace().count() <= 6)
    };
    let mut kept: Vec<String> = Vec::new();
    let mut supported = 0usize;
    let mut dropped = 0usize;
    for sent in &sentences {
        let sent_set = content(sent);
        // Best-matching passage sentence is the citation span:
        // verifying against the whole passage would let unrelated
        // negation/entities elsewhere in it fire hard gates.
        let best = passage_sets.iter().enumerate()
            .max_by_key(|(_, ps)| sent_set.intersection(ps).count())
            .map(|(i, _)| i)
            .unwrap_or(0);
        let result = crate::additions_f::verify_citation(sent, &passage_sents[best]);
        if matches!(result.verdict, crate::additions_f::CitationVerdict::Supported) {
            supported += 1;
            kept.push(sent.clone());
        } else if is_structured(sent) {
            kept.push(sent.clone());
        } else {
            dropped += 1;
        }
    }
    if dropped == 0 {
        return (draft.to_string(), Some(format!(
            "citation-hybrid[checked={} supported={} dropped=0 hedged=false]",
            sentences.len(), supported)));
    }
    if !kept.is_empty() {
        return (kept.join(" "), Some(format!(
            "citation-hybrid[checked={} supported={} dropped={} hedged=false]",
            sentences.len(), supported, dropped)));
    }
    // Nothing supported: keep the draft (it may still be the best
    // available answer) but hedge rather than assert passage support.
    (format!("Based on the passage, {}", t.trim_start_matches("Based on the passage, ")),
     Some(format!(
        "citation-hybrid[checked={} supported=0 dropped=0 hedged=true]",
        sentences.len())))
}

/// Bounded, training-free composition of escalation evidence. The provider
/// or GGUF output is evidence only: Pseudo-AI selects query-relevant sentences
/// and writes a new framing sentence before the shared executive grounds it.
/// Code blocks are kept intact so selection cannot corrupt their syntax.
pub fn compose_escalated_answer(query: &str, evidence: &str) -> Option<String> {
    const MAX_EVIDENCE_BYTES: usize = 64 * 1024;
    const MAX_SELECTED_SENTENCES: usize = 4;

    let evidence = evidence.trim();
    if evidence.is_empty() {
        return None;
    }
    let mut end = evidence.len().min(MAX_EVIDENCE_BYTES);
    while !evidence.is_char_boundary(end) {
        end -= 1;
    }
    let evidence = evidence[..end].trim();
    if evidence.is_empty() {
        return None;
    }

    let query_terms: Vec<String> = tokenize(query)
        .into_iter()
        .filter(|term| {
            term.len() > 2
                && !matches!(
                    term.as_str(),
                    "and" | "are" | "for" | "from" | "how" | "into" | "the" | "that" | "what" | "when" | "where" | "which" | "who" | "why" | "with"
                )
        })
        .collect();

    if evidence.contains("```") {
        return Some(format!(
            "Pseudo-AI composed this response from the escalation evidence:\n\n{evidence}"
        ));
    }

    let mut sentences = Vec::new();
    let mut start = 0;
    for (index, character) in evidence.char_indices() {
        if matches!(character, '.' | '?' | '!' | '\n') {
            let end = index + character.len_utf8();
            let sentence = evidence[start..end].trim();
            if !sentence.is_empty() {
                sentences.push(sentence.to_string());
            }
            start = end;
        }
    }
    if start < evidence.len() {
        let sentence = evidence[start..].trim();
        if !sentence.is_empty() {
            sentences.push(sentence.to_string());
        }
    }
    if sentences.is_empty() {
        return None;
    }

    let mut ranked: Vec<(usize, usize, String)> = sentences
        .into_iter()
        .enumerate()
        .map(|(index, sentence)| {
            let terms = tokenize(&sentence);
            let matches = terms
                .iter()
                .filter(|term| query_terms.contains(term))
                .count();
            (index, matches, sentence)
        })
        .collect();
    let has_query_match = ranked.iter().any(|(_, matches, _)| *matches > 0);
    if has_query_match {
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }

    let mut selected: Vec<(usize, String)> = Vec::new();
    let mut seen = Vec::new();
    for (index, matches, sentence) in ranked {
        if has_query_match && matches == 0 {
            continue;
        }
        let normalized = sentence.to_lowercase();
        if seen.iter().any(|prior| prior == &normalized) {
            continue;
        }
        seen.push(normalized);
        selected.push((index, sentence));
        if selected.len() == MAX_SELECTED_SENTENCES {
            break;
        }
    }
    selected.sort_by_key(|(index, _)| *index);
    let body = selected
        .into_iter()
        .map(|(_, sentence)| sentence)
        .collect::<Vec<_>>()
        .join(" ");
    if body.trim().is_empty() {
        return None;
    }

    let lower = query.trim().to_ascii_lowercase();
    let lead = if lower.starts_with("why ") {
        "The key reason is: "
    } else if lower.starts_with("how ") {
        "The described approach is: "
    } else if lower.starts_with("compare ") {
        "Key points of comparison: "
    } else {
        "In short: "
    };
    Some(format!("{lead}{body}"))
}

impl CentralExecutive {
    /// THE executive bottleneck (Tier 1 stage of the unified
    /// architecture; Chimera Memory Layers remain shared across
    /// Tier 1 / No-Auth-BYOK / GGUF via the ChimeraState bus —
    /// verified traces written here are captured onto that bus by
    /// the host, never absorbed solely into Tier 1). Runs CfC over
    /// query+answer, DEQ fixed-point
    /// thinking (budget by complexity), Titans/ESN ensemble uncertainty,
    /// discourse planning, style conditioning, candidate self-consistency
    /// scoring (raw vs denoised vs fluency variants; protected-span and
    /// semantic-similarity gates), and confidence calibration.
    pub fn finalize_answer(&mut self, query: &str, raw: &str, mechanism: &str, confidence: f32) -> FinalizedAnswer {
        let finalize_started = std::time::Instant::now();
        // Architecture additions, production-wired (2026-12-26):
        // calibrated router decision for this task type, skill
        // library retrieval, latency governor over the configured
        // reasoning preset. The router may only *reduce* local
        // reasoning compute for task types with verified success
        // history; Tier2/Tier3/Abstain decisions never rewrite or
        // block the draft already produced (escalation ordering
        // stays with the host cascade in api.rs).
        let task_type = crate::architecture_additions::task_type_for(query, mechanism);
        // Provisional route only governs reasoning compute below.
        // The recorded route decision is made AFTER calculator /
        // citation / code evidence exists (see route_choice_final):
        // deciding abstain/escalate before verification meant the
        // router never saw the evidence it was routing on.
        let route_choice = self.router.choose(
            task_type, self.tier2_available, self.tier3_available);
        self.last_task_type = task_type;
        let skill_hit = self.skills_library.retrieve(query)
            .map(|skill| skill.name.clone());
        let governed = crate::architecture_additions::governed_preset(
            self.reasoning_preset, self.last_finalize_ms, 1_000, false);
        let preset_rank = |preset: crate::reasoning_core::ReasoningPreset| match preset {
            crate::reasoning_core::ReasoningPreset::Off => 0,
            crate::reasoning_core::ReasoningPreset::OneB => 1,
            crate::reasoning_core::ReasoningPreset::FourB => 2,
            crate::reasoning_core::ReasoningPreset::NineB => 3,
        };
        let effective_preset = match route_choice {
            crate::architecture_additions::RouteChoice::Tier1(preset)
                if preset_rank(preset) < preset_rank(governed)
                    && self.router.has_verified_history(task_type) => preset,
            _ => governed,
        };
        // Calculator perception stage of the one executive (Stanley
        // 2026-12-25): numeric perception + exact computation +
        // draft verification run deterministically inside this
        // bottleneck on every answer; its traces are selection
        // inputs (protected values, reasoning checkpoints).
        // Corrected/hedged text replaces the draft before fluency;
        // calculator results join the protected-span set verbatim.
        let (grounded, grounding) = crate::calc_grounding::ground_answer(
            query, raw, self.calculator_grounding);
        self.grounding_calculations += grounding.calculations.len() as u64;
        // Reasoning core inside the bottleneck (preset-gated): latent
        // plan/verification only; calculator-protected text is never
        // overridden by the core.
        // Off = 100M pure parameters, exactly one pass (Stanley preset
        // ruling 2026-12-25); it still runs the core when installed.
        // Negative-memory latents for branch rejection: embed each
        // recorded failed action into core space (previously &[]
        // was passed despite the store existing on this struct).
        let negative_latents: Vec<Vec<f32>> = match &self.reasoning_core {
            Some(core) => self
                .negative
                .entries
                .iter()
                .take(64)
                .map(|(ctx, action)| core.embed(action, ctx))
                .collect(),
            None => Vec::new(),
        };
        let reasoning_report = self.reasoning_core.as_ref().map(|core| {
            let traces_text = grounding.calculations.iter()
                .map(|t| format!("{} = {}", t.source, t.result_text))
                .collect::<Vec<_>>().join("; ");
            let anchor = core.embed(
                &format!("{query} {raw} {traces_text}"), &bundle(query));
            let expected = grounding.calculations.first().and_then(|t| t.value).map(|v| v as f32);
            let out = core.reason(&anchor, effective_preset, expected, &negative_latents);
            self.reasoning_runs += 1;
            out.report
        });
        // Reasoning disagreement is not annotation-only: failed
        // calculator checkpoints in the reasoning core penalise the
        // calibrated confidence (applied below), so downstream
        // router/memoization decisions see it.
        let reasoning_penalty = reasoning_report.as_ref()
            .map(|r| (r.calc_checkpoints_failed as f32 * 0.08).min(0.32))
            .unwrap_or(0.0);
        let mut raw_owned = grounded;
        // Citation-hybrid stage: passage-grounded prose sentences
        // that the supplied passage does not support are dropped
        // (or the draft hedged) before fluency candidate scoring.
        let (cited, citation) = citation_stage(query, &raw_owned);
        raw_owned = cited;
        // Code verification stage of the executive (Phase 2, 2026-12-26):
        // code blocks in the draft — fenced OR unfenced code-like
        // (code-only answers) — are verified inside this bottleneck
        // with a bounded budget, against assert examples stated in
        // the query when present. On failure, bounded repair
        // candidates (plus the structured codegen alternative) are
        // re-verified and a passing candidate replaces the block;
        // if none passes the draft is kept and labelled UNVERIFIED
        // in attribution/trace. Like calculator grounding this is
        // active internal verification, not a callable tool.
        let mut code_reports: Vec<crate::code_verify::CodeVerificationReport> = Vec::new();
        let mut code_repair: Option<String> = None;
        if self.code_verification {
            let spec = crate::code_verify::spec_from_query(query);
            let blocks: Vec<_> = crate::code_verify::draft_code_blocks(&raw_owned)
                .into_iter()
                .filter(|b| !b.code.trim().is_empty())
                .take(3)
                .collect();
            // Replace from the last block backwards so earlier spans
            // stay valid.
            for block in blocks.iter().rev() {
                let cfg = crate::code_verify::VerifyConfig::bounded();
                let report = crate::code_verify::verify_code(
                    &block.code, block.hint.as_deref(), spec.as_deref(), None, &cfg);
                self.code_verifications += 1;
                if report.passed() {
                    code_reports.push(report);
                    continue;
                }
                let lang = report.language;
                let mut candidates = crate::code_verify::repair_candidates(&block.code, lang);
                if lang == crate::code_verify::Language::Python {
                    if let Some((alt, _)) = crate::pseudo_structured::solve_code(query) {
                    if alt.trim() != block.code.trim()
                        && !candidates.iter().any(|(_, c)| c.trim() == alt.trim())
                    {
                        candidates.push(("structured-alternative".to_string(), alt));
                    }
                    }
                }
                // Verifier-feedback round: candidates generated
                // from the failing report itself join the static
                // repair shapes before selection.
                for (name, cand) in crate::code_verify::feedback_repair_candidates(
                    &block.code, lang, &report)
                {
                    if !candidates.iter().any(|(_, c)| c.trim() == cand.trim()) {
                        candidates.push((name, cand));
                    }
                }
                let attempted = candidates.len();
                let mut selected: Option<(String, String, crate::code_verify::CodeVerificationReport)> = None;
                for (name, cand) in candidates {
                    let cand_report = crate::code_verify::verify_code(
                        &cand, block.hint.as_deref(), spec.as_deref(), None, &cfg);
                    self.code_verifications += 1;
                    if cand_report.passed() {
                        selected = Some((name, cand, cand_report));
                        break;
                    }
                }
                match selected {
                    Some((name, cand, cand_report)) => {
                        let replacement = if block.fenced && !cand.ends_with('\n') {
                            format!("{cand}\n")
                        } else {
                            cand
                        };
                        raw_owned.replace_range(block.start..block.end, &replacement);
                        code_repair = Some(format!(
                            "code-repair[applied={name} attempted={attempted} verified={} fenced={}]",
                            cand_report.label, block.fenced));
                        code_reports.push(cand_report);
                    }
                    None => {
                        code_repair = Some(format!(
                            "code-repair[applied=none attempted={attempted} kept-draft-UNVERIFIED fenced={}]",
                            block.fenced));
                        code_reports.push(report);
                    }
                }
            }
            code_reports.reverse();
        }
        let raw: &str = &raw_owned;
        // Router decision AFTER evidence: verified calculator /
        // citation / code outcomes keep the answer at Tier 1;
        // unverified code or a corrected/hedged draft lets the
        // calibrated router abstain/escalate. This is the route
        // the cascade acts on.
        let evidence_verified = confidence >= 0.85
            && grounding.corrected.is_empty()
            && grounding.hedged.is_empty()
            && code_reports.iter().all(|r| r.passed());
        let route_choice = if evidence_verified {
            crate::architecture_additions::RouteChoice::Tier1(effective_preset)
        } else {
            self.router.choose(task_type, self.tier2_available, self.tier3_available)
        };
        self.last_route = Some(route_choice);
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
        // Calculator result enters the DEQ latent (grounding
        // injection); scratchpad microcall is the fallback.
        let scratch_val = grounding.latent_value()
            .or_else(|| scratch.as_ref().map(|(_, v)| (v / (1.0 + v.abs())).clamp(-1.0, 1.0)));
        let latent = self.deq.solve(&input, budget, &mut |k, z| {
            if k == 0 { if let Some(v) = scratch_val { z[0] = v; } }
        });
        let (uncertainty, _action) =
            active_inference(&[cfc_q, cfc_a, titans_read, esn_pred, latent], true);
        let surprise = self.titans.write(&ax, &latent, modulation.titans_gate);
        // Verified calculations written to brain Titans as traces.
        for trace in &grounding.calculations {
            let key = bundle(&format!("calc {}", trace.source));
            let val = bundle(&format!("= {}", trace.result_text));
            self.titans.write(&key, &val, modulation.titans_gate);
        }
        // Verified code traces written to brain Titans the same way
        // (UNVERIFIED code is never written as a verified trace).
        for report in &code_reports {
            if report.passed() {
                let key = bundle(&format!("code {}", report.language.name()));
                let val = bundle(&report.summary());
                self.titans.write(&key, &val, modulation.titans_gate);
            }
        }
        self.widening.observe_surprise(surprise, confidence >= 0.8);

        // Frontier-gap evidence accounting: knowledge coverage +
        // long-document memory hits for this query (cited evidence is
        // surfaced via attribution; answer text stays calculator-gated).
        let knowledge_hits = self.knowledge.search(query, 3).len();
        let longdoc_hits = self.longdoc.query(query, 3).len();
        self.frontier_evidence_hits += (knowledge_hits + longdoc_hits) as u64;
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
        // Diverse candidate: the calculator-verified rendering
        // joins the fluency variants in voting when the draft does
        // not already carry the verified value. Fluency variants of
        // one draft are not an ensemble; a verified candidate from
        // another stage is.
        let mut evidence_bonus: std::collections::HashMap<String, f32> =
            std::collections::HashMap::new();
        if let Some(trace) = grounding.calculations.first() {
            if let Some(v) = trace.value.filter(|v| v.is_finite()) {
                let rendered = format!("The answer is {}.", trace.result_text.trim());
                let draft_has_value = crate::calc_grounding::numerals_in(raw)
                    .iter()
                    .any(|n| n.trim_end_matches('%').replace(',', "")
                        .parse::<f64>()
                        .map(|x| (x - v).abs() <= 1e-9 * v.abs().max(1.0))
                        .unwrap_or(false));
                if !draft_has_value
                    && crate::calc_nl::looks_like_math_question(query)
                    && !candidates.contains(&rendered)
                {
                    evidence_bonus.insert(rendered.clone(), 0.85);
                    candidates.push(rendered);
                }
            }
        }
        let raw_bundle = bundle(raw);
        let query_terms: Vec<String> = tokenize(query).into_iter()
            .filter(|t| t.len() > 3).collect();
        let score = |cand: &str| -> f32 {
            if !protected_preserved(raw, cand) { return f32::MIN; }
            let semantic = cosine(&raw_bundle, &bundle(cand));
            // Evidence-backed candidates (calculator-verified) are
            // not paraphrases of the draft and bypass the drift
            // gate; their verification evidence is the score input.
            let bonus = evidence_bonus.get(cand).copied().unwrap_or(0.0);
            if semantic < 0.55 && bonus == 0.0 { return f32::MIN; } // paraphrase drift gate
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
            semantic + bonus + 0.3 * coverage - length_penalty - 0.4 * repetition
                + if cand != raw && semantic > 0.7 { 0.22 } else { 0.0 } // anti-canned bias within semantic gate
                // Reasoning-core score is a selection input of the
                // one executive: failed calculator checkpoints in
                // the reasoning stage penalise varied candidates, so
                // disagreement keeps the exact selected candidate.
                - if cand != raw { reasoning_penalty } else { 0.0 }
        };
        let scored = candidates.len();
        let best = candidates.into_iter()
            .max_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or_else(|| raw.to_string());
        let varied = best != raw;
        let calibrated = (self.calibration.calibrate(confidence, uncertainty)
            - reasoning_penalty).clamp(0.01, 0.999);
        // Architecture-additions outcome wiring: router learns from
        // verified success (high confidence, no calculator
        // correction/hedge, no UNVERIFIED code), the skill library
        // records its hit outcome and learns verified traces, and
        // the sleep consolidator receives a bounded memory trace.
        // Skill templates are never substituted for the draft (a
        // literal past answer would be stale for new inputs); the
        // hit is attribution + outcome evidence only.
        let verified_success = confidence >= 0.85
            && grounding.corrected.is_empty()
            && grounding.hedged.is_empty()
            && code_reports.iter().all(|r| r.passed());
        self.router.record(task_type, verified_success);
        if let Some(name) = &skill_hit {
            self.skills_library.record_outcome(name, verified_success);
        }
        if verified_success {
            self.skills_library.learn_from_trace(task_type, query, &best);
        }
        self.consolidator.push_trace(crate::architecture_additions::MemoryTrace {
            query: query.to_string(),
            answer: best.clone(),
            score: calibrated,
            age_cycles: 0,
        });
        self.last_finalize_ms = finalize_started.elapsed().as_millis() as u64;
        if self.finalized_answers % 32 == 0 { self.consolidate_memory(); }
        FinalizedAnswer {
            text: best.clone(),
            attribution: format!(
                "cfc-deq-brain: plan={} deq={}it resid={:.4} uncertainty={:.3} style(f={:.2},w={:.2},v={:.2}{}) protected={} candidates={} varied={}{} {} compute[{}]",
                plan.name(), self.deq.last_iterations, self.deq.last_residual, uncertainty,
                style.formality, style.warmth, style.verbosity,
                if style.technical { ",technical" } else { "" },
                protected_spans(raw).len(), scored, varied,
                coreference.as_ref().map(|e| format!(" coref={e}")).unwrap_or_default(),
                grounding.status_line(),
                crate::gpu_pseudo::status().summary())
                + &reasoning_report.as_ref().map(|r| format!(" {}", r.status_line())).unwrap_or_default()
                + &format!(" frontier-evidence[knowledge={} longdoc={}]", knowledge_hits, longdoc_hits)
                + &format!(" router[{} task={} preset={}]{}",
                    route_choice.label(), task_type, effective_preset.label(),
                    skill_hit.as_ref().map(|n| format!(" skill-hit={n}")).unwrap_or_default())
                + &code_reports.iter().map(|r| format!(" {}", r.status_line()))
                    .collect::<String>()
                + &citation.as_ref().map(|c| format!(" {c}")).unwrap_or_default()
                + &code_repair.as_ref().map(|c| format!(" {c}")).unwrap_or_default(),
            plan, style, calibrated_confidence: calibrated, uncertainty,
            deq_iterations: self.deq.last_iterations,
            protected_spans: protected_spans(raw).len(),
            candidates_scored: scored, varied, coreference,
            trace: {
                let mut t = crate::architecture_additions::AnswerTrace::new(
                    query, &best, trace_tier_for_mechanism(mechanism), mechanism, confidence, "brain");
                t.calculator_checks = grounding.calculations.iter()
                    .map(|c| format!("{}={}", c.source, c.result_text)).collect();
                t.code_checks = code_reports.iter()
                    .map(|r| r.summary()).collect();
                t.sources.push(format!(
                    "router:{} task={}", route_choice.label(), task_type));
                if let Some(name) = &skill_hit {
                    t.sources.push(format!("skill-hit:{name}"));
                }
                if let Some(c) = &citation {
                    t.sources.push(c.clone());
                }
                if let Some(c) = &code_repair {
                    t.sources.push(c.clone());
                }
                if let Some(r) = &reasoning_report {
                    t.reasoning_preset = r.preset.to_string();
                    t.reasoning_passes = r.passes_executed;
                    t.halt_reason = r.halt_reason.clone();
                }
                t
            },
            grounding, reasoning: reasoning_report,
            code_reports, citation, code_repair,
        }
    }

    /// Memory consolidation (sleep cycle): dedupe teacher records by
    /// normalised prompt (keep longest verified), refresh anchors,
    /// dedupe negative memory, cap elites, run one bounded
    /// SleepConsolidator cycle over finalized-answer traces with a
    /// canary (the highest-score trace must survive; a poisoned or
    /// emptying candidate rolls back), and prune failing skills.
    /// Returns items removed.
    pub fn consolidate_memory(&mut self) -> usize {
        let before = self.teacher.records.len() + self.negative.entries.len();
        if !self.consolidator.traces.is_empty() {
            let anchor = self.consolidator.traces.iter()
                .max_by(|a, b| a.score.partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal))
                .map(|t| (t.query.clone(), t.answer.clone(), t.score, t.age_cycles));
            self.consolidator.cycle(|candidate| {
                // Anchor must survive unless the forgetting curve
                // itself retires it (decayed below the 0.2 floor),
                // in which case an empty candidate is legitimate.
                match &anchor {
                    Some((q, a, score, age)) => {
                        let decayed = score * 0.95f32.powi((age + 1).min(10_000) as i32);
                        decayed < 0.2
                            || candidate.iter().any(|t| &t.query == q && &t.answer == a)
                    }
                    None => true,
                }
            });
        }
        self.skills_library.prune();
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
/// Current brain-state format. KEIMBRN2 stores Titans w1, w2 and the
/// full momentum buffer (w1 trains online, so all three are learned
/// state). Legacy KEIMBRN1 stored only w2; it still loads, with w1
/// reset to its deterministic init and momentum zeroed — exactly the
/// w1/momentum those files were written under.
const STATE_MAGIC: &[u8; 8] = b"KEIMBRN2";
const STATE_MAGIC_V1: &[u8; 8] = b"KEIMBRN1";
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
    /// Serialise learned state (KEIMBRN2: Titans w1 + w2 + momentum,
    /// ESN readout, teacher records, negative memory, skills,
    /// calibration/discourse tail) with checksum. Atomic via tmp+rename.
    pub fn save_state(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut buf = Vec::new();
        buf.extend_from_slice(STATE_MAGIC);
        let put_f32s = |buf: &mut Vec<u8>, v: &[f32]| {
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
        };
        put_f32s(&mut buf, &self.titans.w1);
        put_f32s(&mut buf, &self.titans.w2);
        put_f32s(&mut buf, &self.titans.momentum);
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
        // Tail (mandatory in KEIMBRN2; optional in legacy KEIMBRN1):
        // calibration bins, discourse entities, finalized count.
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
    /// Load state (KEIMBRN2, or legacy KEIMBRN1 with w1 reset to its
    /// deterministic init and momentum zeroed); fails closed on bad
    /// magic/checksum/truncation/trailing bytes/non-finite values.
    /// Nothing is committed unless the whole file validates.
    pub fn load_state(&mut self, path: &std::path::Path) -> Result<(), String> {
        let data = std::fs::read(path).map_err(|e| format!("read brain state: {e}"))?;
        if data.len() < 16 { return Err("bad brain state magic".into()); }
        let legacy = if &data[..8] == STATE_MAGIC { false }
            else if &data[..8] == STATE_MAGIC_V1 { true }
            else { return Err("bad brain state magic".into()); };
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
        // KEIMBRN2: w1, w2, momentum, readout. Legacy KEIMBRN1: w2,
        // readout only — w1 falls back to deterministic init and
        // momentum to zero, matching the state those files held.
        let (w1, w2, momentum, readout) = if legacy {
            let w2 = get_f32s(&mut pos)?;
            let readout = get_f32s(&mut pos)?;
            let fresh = TitansMemory::new();
            (fresh.w1, w2, vec![0.0; fresh.momentum.len()], readout)
        } else {
            let w1 = get_f32s(&mut pos)?;
            let w2 = get_f32s(&mut pos)?;
            let momentum = get_f32s(&mut pos)?;
            let readout = get_f32s(&mut pos)?;
            (w1, w2, momentum, readout)
        };
        if w1.len() != self.titans.w1.len() || w2.len() != self.titans.w2.len()
            || momentum.len() != self.titans.momentum.len()
            || readout.len() != self.esn.readout.len() {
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
        // Tail: calibration bins, discourse entities, finalized count.
        // Mandatory and exact in KEIMBRN2. Legacy KEIMBRN1 files may
        // omit the tail entirely, or end after the entities (finalized
        // count absent); anything else is truncation/trailing bytes
        // and fails closed.
        let mut calibration = Calibration::default();
        let mut entities: Vec<String> = Vec::new();
        let mut finalized = 0u64;
        if pos == body.len() {
            if !legacy { return Err("truncated brain state tail".into()); }
        } else {
            if pos + 80 > body.len() { return Err("truncated brain state tail".into()); }
            for bin in calibration.bins.iter_mut() {
                let n = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap());
                let correct = u32::from_le_bytes(body[pos + 4..pos + 8].try_into().unwrap());
                if correct > n { return Err("calibration bin invalid".into()); }
                *bin = (n, correct);
                pos += 8;
            }
            entities = get_strs(&mut pos)?;
            if entities.len() > 16 { return Err("discourse entities out of bounds".into()); }
            if pos == body.len() {
                if !legacy { return Err("truncated brain state tail".into()); }
            } else if pos + 8 == body.len() {
                finalized = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
                pos += 8;
            } else {
                return Err("trailing bytes in brain state".into());
            }
        }
        if pos != body.len() { return Err("trailing bytes in brain state".into()); }
        // All validated: commit.
        self.titans.w1 = w1;
        self.titans.w2 = w2;
        self.titans.momentum = momentum;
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
        let (w1_before, w2_before) = (t.w1.clone(), t.w2.clone());
        t.write(&x, &t.read(&x), 1.0); // predictable: gated skip
        assert_eq!(t.skipped, before + 1);
        assert_eq!(t.w1, w1_before, "gated write must not touch w1");
        assert_eq!(t.w2, w2_before, "gated write must not touch w2");
    }
    #[test] fn titans_full_mlp_write_trains_w1_and_w2() {
        // Regression: w1 was frozen forever (only w2 updated) and the
        // w1 half of the momentum buffer was never used.
        let mut t = TitansMemory::new();
        let (w1_init, w2_init) = (t.w1.clone(), t.w2.clone());
        let x = bundle("capital of france");
        let y = bundle("paris");
        let first = t.write(&x, &y, 0.0);
        for _ in 0..40 { t.write(&x, &y, 0.0); }
        let after = t.write(&x, &y, 0.0);
        assert!(after < first, "loss must drop: {after} !< {first}");
        assert_ne!(t.w1, w1_init, "w1 must train online, not stay frozen");
        assert_ne!(t.w2, w2_init, "w2 must train online");
        let off = TITANS_HIDDEN * DIM;
        assert!(t.momentum[..off].iter().any(|v| *v != 0.0),
            "w1 half of momentum buffer must be used");
        assert!(t.momentum[off..].iter().any(|v| *v != 0.0),
            "w2 half of momentum buffer must be used");
        assert!(t.w1.iter().chain(&t.w2).all(|v| v.is_finite()));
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
    #[test] fn persistence_v2_round_trips_titans_w1_w2_momentum() {
        let dir = crate::test_support::unique_temp_path("keim-brain-v2");
        let path = dir.join("brain.state");
        let mut brain = CentralExecutive::new();
        // Train so w1/w2/momentum all differ from init/zero.
        for _ in 0..10 {
            brain.titans.write(&bundle("capital of france"), &bundle("paris"), 0.0);
        }
        assert_ne!(brain.titans.w1, TitansMemory::new().w1);
        brain.save_state(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], b"KEIMBRN2");
        let mut loaded = CentralExecutive::new();
        loaded.load_state(&path).unwrap();
        assert_eq!(loaded.titans.w1, brain.titans.w1, "w1 must round-trip");
        assert_eq!(loaded.titans.w2, brain.titans.w2, "w2 must round-trip");
        assert_eq!(loaded.titans.momentum, brain.titans.momentum,
            "momentum must round-trip");
        assert_eq!(loaded.esn.readout, brain.esn.readout);
        // Trailing byte with a repaired checksum still fails closed.
        let mut trailed = bytes[..bytes.len() - 8].to_vec();
        trailed.push(0xAB);
        let checksum = fnv(&trailed);
        trailed.extend_from_slice(&checksum.to_le_bytes());
        std::fs::write(&path, &trailed).unwrap();
        assert!(CentralExecutive::new().load_state(&path).is_err(),
            "trailing bytes must be rejected");
        // Truncation fails closed.
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(CentralExecutive::new().load_state(&path).is_err(),
            "truncated state must be rejected");
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test] fn persistence_v1_legacy_loads_with_deterministic_w1() {
        // Hand-build KEIMBRN1 bytes exactly as the old writer did:
        // magic, w2, ESN readout, teacher/negative/skills strings,
        // optional tail, FNV checksum. No w1/momentum on disk.
        let dir = crate::test_support::unique_temp_path("keim-brain-v1");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("brain.state");
        let w2: Vec<f32> = (0..DIM * TITANS_HIDDEN).map(|i| i as f32 * 0.001 - 1.0).collect();
        let readout: Vec<f32> = (0..DIM * RESERVOIR).map(|i| i as f32 * -0.0005).collect();
        let build = |with_tail: bool| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"KEIMBRN1");
            let put_f32s = |buf: &mut Vec<u8>, v: &[f32]| {
                buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
            };
            let put_strs = |buf: &mut Vec<u8>, items: &[String]| {
                buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for it in items {
                    buf.extend_from_slice(&(it.len() as u64).to_le_bytes());
                    buf.extend_from_slice(it.as_bytes());
                }
            };
            put_f32s(&mut buf, &w2);
            put_f32s(&mut buf, &readout);
            put_strs(&mut buf, &["capital of france\tParis".to_string()]);
            put_strs(&mut buf, &["clone everything".to_string()]);
            put_strs(&mut buf, &["ship\tbuild\ttag".to_string()]);
            if with_tail {
                for _ in 0..10 {
                    buf.extend_from_slice(&0u32.to_le_bytes());
                    buf.extend_from_slice(&0u32.to_le_bytes());
                }
                put_strs(&mut buf, &["Rust".to_string()]);
                buf.extend_from_slice(&7u64.to_le_bytes());
            }
            let checksum = fnv(&buf);
            buf.extend_from_slice(&checksum.to_le_bytes());
            buf
        };
        for with_tail in [true, false] {
            std::fs::write(&path, build(with_tail)).unwrap();
            // Load into a brain whose w1/momentum were already trained:
            // legacy load must reset both, not keep the trained values.
            let mut loaded = CentralExecutive::new();
            for _ in 0..5 {
                loaded.titans.write(&bundle("hello world"), &bundle("greeting"), 0.0);
            }
            assert_ne!(loaded.titans.w1, TitansMemory::new().w1);
            loaded.load_state(&path).unwrap();
            assert_eq!(loaded.titans.w2, w2, "legacy w2 must be restored");
            assert_eq!(loaded.esn.readout, readout);
            assert_eq!(loaded.titans.w1, TitansMemory::new().w1,
                "legacy w1 must fall back to deterministic init");
            assert!(loaded.titans.momentum.iter().all(|v| *v == 0.0),
                "legacy momentum must be zeroed");
            assert_eq!(loaded.teacher.records[0].response, "Paris");
            if with_tail {
                assert_eq!(loaded.discourse.entities, vec!["Rust".to_string()]);
                assert_eq!(loaded.finalized_answers, 7);
            }
        }
        // Corrupt legacy bytes fail closed too.
        let mut bytes = build(true);
        bytes[30] ^= 0xff;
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
    #[test]
    fn escalation_composer_selects_relevant_evidence_and_authors_a_lead() {
        let evidence = "Rust ownership prevents data races in safe code. The Moon is made of cheese.";
        let answer = compose_escalated_answer("Why does Rust ownership prevent data races?", evidence)
            .expect("non-empty evidence should compose");
        assert!(answer.starts_with("The key reason is:"));
        assert!(answer.contains("Rust ownership prevents data races"));
        assert!(!answer.contains("Moon"));
        assert_ne!(answer, evidence);
    }

    #[test]
    fn escalation_composer_preserves_code_blocks_and_declines_empty_evidence() {
        let code = "```rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n```";
        let answer = compose_escalated_answer("Write an add function", code).unwrap();
        assert!(answer.starts_with("Pseudo-AI composed this response"));
        assert!(answer.contains("fn add(a: i32, b: i32) -> i32"));
        assert!(compose_escalated_answer("question", " \n ").is_none());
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
        for (name, src) in [("api", api), ("cascade", cascade), ("lib", lib)] {
            assert!(src.contains("finalize_answer"), "{name} bypasses brain bottleneck");
        }
        assert!(api.contains("\"conversational\""), "conversational tier must finalize");
        assert!(cascade.contains("Tier::Ngram | Tier::Hdc | Tier::Retrieval"));
    }
    #[test] fn trace_tier_label_and_negative_memory_wiring() {
        assert_eq!(trace_tier_for_mechanism("external-api:provider"), "tier2-noauth-byok-api");
        assert_eq!(trace_tier_for_mechanism("tier3-gguf"), "tier3-local-gguf-final");
        assert_eq!(trace_tier_for_mechanism("local-gguf-final"), "tier3-local-gguf-final");
        assert_eq!(trace_tier_for_mechanism("keimkern-core"), "keimkern-core");
        assert_eq!(trace_tier_for_mechanism("bm25"), "tier1-pseudo");
        let mut brain = CentralExecutive::new();
        let out = brain.finalize_answer("hard q", "api draft answer", "external-api:mock", 0.9);
        assert_eq!(out.trace.tier, "tier2-noauth-byok-api");
        assert!(out.trace.is_complete());
        // Negative memory entries reach reason(): install tiny core,
        // record failures, finalize must still run the core.
        brain.reasoning_core = Some(std::sync::Arc::new(
            crate::reasoning_core::ReasoningCore::new(crate::reasoning_core::ReasoningConfig::tiny()),
        ));
        brain.negative.record_failure("ctx", "bad answer shape");
        let out = brain.finalize_answer("what is 2 + 2", "4", "symbolic-math", 0.95);
        assert!(out.reasoning.is_some());
        assert_eq!(out.trace.tier, "tier1-pseudo");
    }
    #[test]
    fn code_verification_gate_in_finalize() {
        let mut brain = CentralExecutive::new();
        assert!(brain.code_verification, "default ON");
        // Clean fenced Python: verified inside the bottleneck,
        // attribution + trace carry the summary, code text untouched.
        let draft = "Here is the function:\n```python\ndef add(a, b):\n    return a + b\n```\nDone.";
        let out = brain.finalize_answer("write add", draft, "code-oracle", 0.9);
        assert_eq!(out.code_reports.len(), 1);
        assert_eq!(out.code_reports[0].label, "static-checked",
            "{}", out.code_reports[0].summary());
        assert!(out.attribution.contains("code-verify[python:static-checked"),
            "{}", out.attribution);
        assert_eq!(out.trace.code_checks.len(), 1);
        assert!(out.text.contains("def add(a, b):"));
        assert_eq!(brain.code_verifications, 1);
        // Buggy fenced code: bounded repair is re-verified and the
        // passing repair replaces the block (never silently passed).
        let buggy = "Try:\n```python\ndef collect(x, acc=[]):\n    acc.append(x)\n    return acc\n```";
        let out = brain.finalize_answer("write collect", buggy, "code-oracle", 0.9);
        assert!(out.code_reports[0].passed(), "{}", out.code_reports[0].summary());
        assert!(out.text.contains("acc=None"), "{}", out.text);
        assert!(out.attribution.contains("code-repair[applied=mutable-default-to-none"),
            "{}", out.attribution);
        // Unrepairable code is kept but labelled UNVERIFIED.
        let unrepairable = "```python\ndef f(x):\n    return eval(x)\n```";
        let out = brain.finalize_answer("write f", unrepairable, "code-oracle", 0.9);
        if !out.code_reports[0].passed() {
            assert!(out.attribution.contains("UNVERIFIED"), "{}", out.attribution);
            assert!(out.text.contains("eval(x)"), "{}", out.text);
        }
        // Unfenced code-only draft is verified too (previously 0/257
        // codegen drafts reached the gate), incl. query assert spec.
        let unfenced = "def add(a, b):\n    return a + b";
        let out = brain.finalize_answer(
            "Write a Python function add.\nIt must pass: assert add(2, 3)==5",
            unfenced, "structured-codegen", 0.72);
        assert_eq!(out.code_reports.len(), 1);
        assert_eq!(out.code_reports[0].label, "verified-by-execution",
            "{}", out.code_reports[0].summary());
        // Unfenced failing draft with a repair: selected only if it
        // passes the query's assert spec.
        let out = brain.finalize_answer(
            "Write a Python function collect.\nIt must pass: assert collect(1)==[1]",
            "def collect(x, acc=[]):\n    acc.append(x)\n    return acc",
            "structured-codegen", 0.72);
        assert!(out.code_reports[0].passed(), "{}", out.code_reports[0].summary());
        assert!(out.text.contains("acc=None"), "{}", out.text);
        // Static-only language: no execution claimed in the bottleneck.
        let rust = "```rust\nfn add(a: i32, b: i32) -> i32 {\n    return a + b;\n}\n```";
        let out = brain.finalize_answer("write add in rust", rust, "code-oracle", 0.9);
        assert_eq!(out.code_reports[0].label, "static-checked");
        assert!(!out.code_reports[0].execution_verified);
        // Disabled gate: no reports, no attribution segment.
        brain.code_verification = false;
        let out = brain.finalize_answer("write add", draft, "code-oracle", 0.9);
        assert!(out.code_reports.is_empty());
        assert!(!out.attribution.contains("code-verify"));
        // Prose without fences: gate is a no-op.
        brain.code_verification = true;
        let out = brain.finalize_answer("explain", "Plain prose answer here.", "bm25", 0.9);
        assert!(out.code_reports.is_empty());
    }
    #[test]
    fn citation_hybrid_drops_unsupported_sentence_in_finalize() {
        let mut brain = CentralExecutive::new();
        let query = "Passage: The museum opened in 1962 in the city center. \
            Tickets cost ten dollars for adults and five dollars for children.\n\
            Question: When did the museum open and what do tickets cost?\nAnswer briefly.";
        // One supported sentence + one invented sentence: the
        // invented one is dropped, not merely annotated.
        let draft = "The museum opened in 1962 in the city center. \
            The museum was designed by a famous architect from Paris.";
        let out = brain.finalize_answer(query, draft, "extractive", 0.75);
        assert!(out.text.contains("1962"), "{}", out.text);
        assert!(!out.text.contains("architect"), "{}", out.text);
        assert!(out.attribution.contains("citation-hybrid[checked=2 supported=1 dropped=1"),
            "{}", out.attribution);
        assert!(out.citation.is_some());
        // Exact short span answers are citation-checked (recorded)
        // but never rewritten by the gate.
        let out = brain.finalize_answer(query, "1962", "extractive-span", 0.75);
        assert_eq!(out.text, "1962");
        assert!(out.citation.as_deref().is_some_and(|c|
            c.contains("checked=1 supported=1") && c.contains("exact=true")),
            "{:?}", out.citation);
        // No passage in query: gate inapplicable.
        let out = brain.finalize_answer("when did it open?",
            "It opened in 1962 in the city center. Tickets cost ten dollars.",
            "bm25", 0.8);
        assert!(out.citation.is_none());
        // Regression (run4 pass1): unsupported structured/short-form
        // answers must keep their exact surface — prefixing
        // "Based on the passage, " made entailment scorers mark
        // ANLI/CB/MNLI/XNLI answers unanswered. Hedge is metadata.
        let nli = "Premise: A man in a blue shirt is standing on a ladder \\
            cleaning a window on a tall building downtown.\nHypothesis: \\
            The man is asleep in bed at home right now.\nBased on the premise, \\
            is the hypothesis entailment, neutral, or contradiction? Answer \\
            with one word.";
        for label in ["neutral", "entailment", "contradiction", "yes", "no",
                      "B. asleep", "42", "lifetime repairs"] {
            let out = brain.finalize_answer(nli, label, "nli", 0.75);
            assert_eq!(out.text, label, "surface altered for {label:?}");
            assert!(out.citation.as_deref().is_some_and(|c|
                c.contains("hedged=true exact=true")), "{label:?} {:?}", out.citation);
        }
        // Structured label sentence protected from prose-branch drop.
        let out = brain.finalize_answer(query,
            "Neutral. The museum opened in 1962 in the city center. \
             The museum was designed by a famous architect from Paris.",
            "nli", 0.75);
        assert!(out.text.starts_with("Neutral."), "{}", out.text);
        assert!(!out.text.contains("architect"), "{}", out.text);
    }
    #[test] fn architecture_additions_production_wiring() {
        // Router / consolidator / skill library must move on real
        // finalize_answer + process call sites, not sit as fields.
        let mut brain = CentralExecutive::new();
        let decision = brain.process("what is 17 + 25", false);
        assert_eq!(decision.task_type, "arithmetic");
        assert!(decision.attribution.contains("router["), "{}", decision.attribution);
        assert_eq!(brain.router.decisions, 1);
        // Verified exact answers: outcome recorded, skill learned,
        // consolidator trace pushed, attribution + trace carry it.
        let out = brain.finalize_answer("what is 17 + 25", "42", "symbolic-math", 1.0);
        assert!(out.attribution.contains("router["), "{}", out.attribution);
        assert!(out.trace.sources.iter().any(|s| s.starts_with("router:")));
        assert_eq!(brain.router.outcomes.get("arithmetic"), Some(&(1, 1)));
        assert_eq!(brain.skills_library.skills.len(), 1);
        assert_eq!(brain.consolidator.traces.len(), 1);
        // Held-out numeric variant hits the learned skill pattern;
        // template is NOT substituted for the new draft.
        let out = brain.finalize_answer("what is 99 + 1", "100", "symbolic-math", 1.0);
        assert!(out.attribution.contains("skill-hit=arithmetic"), "{}", out.attribution);
        assert_eq!(out.text, "100");
        assert_eq!(brain.skills_library.hits, 1);
        assert_eq!(brain.router.outcomes.get("arithmetic"), Some(&(2, 2)));
        // Low-confidence draft records a router failure and does
        // not learn a skill.
        let skills_before = brain.skills_library.skills.len();
        brain.finalize_answer("obscure question here", "maybe", "bm25", 0.3);
        assert_eq!(brain.skills_library.skills.len(), skills_before);
        assert!(brain.router.outcomes.values().any(|(ok, n)| n > ok));
        // Sleep consolidation runs through consolidate_memory with
        // canary; traces survive, cycle counted.
        let traces_before = brain.consolidator.traces.len();
        brain.consolidate_memory();
        assert_eq!(brain.consolidator.cycles, 1);
        assert!(!brain.consolidator.traces.is_empty());
        assert!(brain.consolidator.traces.len() <= traces_before);
        // Resident accounting includes the three stores.
        let stores = brain.router.resident_bytes()
            + brain.consolidator.resident_bytes()
            + brain.skills_library.resident_bytes();
        assert!(stores > 0 && brain.resident_bytes() >= stores);
        eprintln!(
            "wiring: router decisions={} outcomes={:?} skills={} hits={} traces={} cycles={} stores={} B brain={} B",
            brain.router.decisions, brain.router.outcomes,
            brain.skills_library.skills.len(), brain.skills_library.hits,
            brain.consolidator.traces.len(), brain.consolidator.cycles,
            stores, brain.resident_bytes());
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
