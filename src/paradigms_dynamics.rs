//! Dynamics paradigms for KeimKern (standalone spike, no crate deps).
//!
//! Stanley (2026-12-12): add ALL JEPA/TTT-class paradigms everywhere
//! possible, keep each only where it wins at matched bytes/compute, and
//! publish the honest lose list. This module implements five dynamics
//! paradigms next to the JEPA surfaces in `src/jepa.rs`:
//!
//! 1. **Predictive coding** — iterative error-minimizing inference of a
//!    sparse latent under a generative dictionary (Rao & Ballard 1999;
//!    Friston's predictive-coding formulation), vs an amortized
//!    feedforward encoder of identical stored bytes.
//! 2. **Active inference / free energy** — expected-free-energy (EFE)
//!    action selection (epistemic information gain + pragmatic
//!    preference) vs greedy posterior-mean reward, with UCB as a
//!    reference arm (Friston et al., active inference).
//! 3. **Koopman operator latent dynamics** — linear predictor in a
//!    lifted observable space (Koopman 1931; EDMD, Williams et al.
//!    2015; deep Koopman, Lusch et al. 2018), JEPA-style latent
//!    prediction, vs a byte-matched MLP predictor.
//! 4. **Neural ODE / SSM** — continuous-time state update with exact
//!    zero-order-hold discretization (Gu et al. S4 2022; selective SSM /
//!    Mamba 2023) and RK4 neural-ODE integration (Chen et al. 2018),
//!    vs dt-blind discrete recurrence at irregular timesteps.
//! 5. **Energy-based models** — scalar energy E(context, candidate)
//!    for scoring/reranking/abstention (LeCun et al. EBM tutorial
//!    2006) vs a byte-matched softmax classifier head.
//!
//! Every paradigm ships a deterministic synthetic ablation
//! (`ablate_*`) against a matched-byte (and, where meaningful,
//! matched-compute) baseline, reporting stored bytes and per-call
//! multiply-accumulates (MACs). Synthetic fixtures are directional
//! evidence for the mechanism, not product claims. Verdicts, fit to
//! KeimKern surfaces, and the lose list live in
//! `docs/paradigms-dynamics.md`.
//!
//! Standalone module (own RNG, no crate deps) so it can be wired into
//! lib.rs when parallel rounds settle; the example includes it via
//! `#[path]`. Run: `rustc -O examples/paradigms_dynamics.rs` and
//! `rustc --test -O src/paradigms_dynamics.rs`.

// ---------------------------------------------------------------- RNG

/// Deterministic RNG (splitmix64), same family as core / jepa.rs.
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn gauss(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
        let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    pub fn shuffle(&mut self, idx: &mut [usize]) {
        for i in (1..idx.len()).rev() {
            let j = self.below(i + 1);
            idx.swap(i, j);
        }
    }
}

/// Stored bytes for `n` f32 parameters (the accounting unit everywhere).
pub fn f32_bytes(n: usize) -> usize {
    n * 4
}

fn mse(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum::<f64>()
        / a.len().max(1) as f64
}

/// AUROC of `scores` separating positives (label true) from negatives;
/// higher score should mean "more positive". Rank-based, ties = 0.5.
pub fn auroc(scores: &[f64], labels: &[bool]) -> f64 {
    let pos: Vec<f64> = scores
        .iter()
        .zip(labels)
        .filter(|(_, l)| **l)
        .map(|(s, _)| *s)
        .collect();
    let neg: Vec<f64> = scores
        .iter()
        .zip(labels)
        .filter(|(_, l)| !**l)
        .map(|(s, _)| *s)
        .collect();
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0;
    for p in &pos {
        for n in &neg {
            wins += if p > n {
                1.0
            } else if p == n {
                0.5
            } else {
                0.0
            };
        }
    }
    wins / (pos.len() * neg.len()) as f64
}

// ------------------------------------------------------- linear algebra

/// Solve A X = B (A: n x n row-major, B: n x m) by Gaussian elimination
/// with partial pivoting. Returns X (n x m).
pub fn solve_linear(a_in: &[f64], b_in: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if a[r * n + col].abs() > a[piv * n + col].abs() {
                piv = r;
            }
        }
        if piv != col {
            for c in 0..n {
                a.swap(col * n + c, piv * n + c);
            }
            for c in 0..m {
                b.swap(col * m + c, piv * m + c);
            }
        }
        let d = a[col * n + col];
        if d.abs() < 1e-12 {
            continue;
        }
        for r in col + 1..n {
            let f = a[r * n + col] / d;
            if f == 0.0 {
                continue;
            }
            for c in col..n {
                a[r * n + c] -= f * a[col * n + c];
            }
            for c in 0..m {
                b[r * m + c] -= f * b[col * m + c];
            }
        }
    }
    let mut x = vec![0.0f64; n * m];
    for col in (0..n).rev() {
        let d = a[col * n + col];
        if d.abs() < 1e-12 {
            continue;
        }
        for c in 0..m {
            let mut s = b[col * m + c];
            for k in col + 1..n {
                s -= a[col * n + k] * x[k * m + c];
            }
            x[col * m + c] = s / d;
        }
    }
    x
}

/// Ridge regression Y ~ X W (with intercept column appended internally).
/// `xs`: rows of dim dx, `ys`: rows of dim dy. Returns (W dx x dy, bias dy).
pub fn ridge_fit(xs: &[Vec<f32>], ys: &[Vec<f32>], lambda: f64) -> (Vec<f32>, Vec<f32>) {
    let dx = xs[0].len();
    let dy = ys[0].len();
    let n = dx + 1;
    let mut ata = vec![0.0f64; n * n];
    let mut aty = vec![0.0f64; n * dy];
    for (x, y) in xs.iter().zip(ys) {
        for i in 0..n {
            let xi = if i < dx { x[i] as f64 } else { 1.0 };
            for j in 0..n {
                let xj = if j < dx { x[j] as f64 } else { 1.0 };
                ata[i * n + j] += xi * xj;
            }
            for c in 0..dy {
                aty[i * dy + c] += xi * y[c] as f64;
            }
        }
    }
    for i in 0..dx {
        ata[i * n + i] += lambda;
    }
    let sol = solve_linear(&ata, &aty, n, dy);
    let mut w = vec![0.0f32; dx * dy];
    for i in 0..dx {
        for c in 0..dy {
            w[i * dy + c] = sol[i * dy + c] as f32;
        }
    }
    let bias: Vec<f32> = (0..dy).map(|c| sol[dx * dy + c] as f32).collect();
    (w, bias)
}

pub fn lin_apply(w: &[f32], bias: &[f32], x: &[f32], dy: usize) -> Vec<f32> {
    let mut out = bias.to_vec();
    for (i, xi) in x.iter().enumerate() {
        for c in 0..dy {
            out[c] += w[i * dy + c] * xi;
        }
    }
    out
}

// ------------------------------------------------------------------ MLP

/// Small tanh MLP with flat parameters and Adam. Shared by the Koopman
/// baseline, the neural-ODE derivative model, and both EBM arms, so no
/// arm gets a better optimizer than another.
pub struct Mlp {
    pub n_in: usize,
    pub hid: usize,
    pub n_out: usize,
    pub p: Vec<f32>, // [w1 hid*n_in | b1 hid | w2 n_out*hid | b2 n_out]
    m: Vec<f32>,
    v: Vec<f32>,
    t: usize,
}

pub struct MlpCache {
    x: Vec<f32>,
    h: Vec<f32>,
    pub out: Vec<f32>,
}

impl Mlp {
    pub fn new(n_in: usize, hid: usize, n_out: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s1 = (2.0 / (n_in + hid) as f32).sqrt();
        let s2 = (2.0 / (hid + n_out) as f32).sqrt();
        let mut p = Vec::new();
        for _ in 0..hid * n_in {
            p.push(rng.gauss() * s1);
        }
        p.extend(vec![0.0; hid]);
        for _ in 0..n_out * hid {
            p.push(rng.gauss() * s2);
        }
        p.extend(vec![0.0; n_out]);
        let n = p.len();
        Mlp {
            n_in,
            hid,
            n_out,
            p,
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }
    pub fn params(&self) -> usize {
        self.p.len()
    }
    pub fn bytes(&self) -> usize {
        f32_bytes(self.params())
    }
    /// Multiply-accumulates per forward call.
    pub fn macs(&self) -> usize {
        self.hid * self.n_in + self.n_out * self.hid
    }
    fn off_b1(&self) -> usize {
        self.hid * self.n_in
    }
    fn off_w2(&self) -> usize {
        self.off_b1() + self.hid
    }
    fn off_b2(&self) -> usize {
        self.off_w2() + self.n_out * self.hid
    }
    pub fn forward(&self, x: &[f32]) -> MlpCache {
        let mut h = vec![0.0f32; self.hid];
        for i in 0..self.hid {
            let mut a = self.p[self.off_b1() + i];
            for j in 0..self.n_in {
                a += self.p[i * self.n_in + j] * x[j];
            }
            h[i] = a.tanh();
        }
        let mut out = vec![0.0f32; self.n_out];
        for i in 0..self.n_out {
            let mut a = self.p[self.off_b2() + i];
            for j in 0..self.hid {
                a += self.p[self.off_w2() + i * self.hid + j] * h[j];
            }
            out[i] = a;
        }
        MlpCache {
            x: x.to_vec(),
            h,
            out,
        }
    }
    pub fn predict(&self, x: &[f32]) -> Vec<f32> {
        self.forward(x).out
    }
    /// Accumulate dL/dp into `grad` given dL/dout for a cached forward.
    pub fn backward_accum(&self, cache: &MlpCache, dout: &[f32], grad: &mut [f32]) {
        let mut dh = vec![0.0f32; self.hid];
        for i in 0..self.n_out {
            grad[self.off_b2() + i] += dout[i];
            for j in 0..self.hid {
                grad[self.off_w2() + i * self.hid + j] += dout[i] * cache.h[j];
                dh[j] += dout[i] * self.p[self.off_w2() + i * self.hid + j];
            }
        }
        for i in 0..self.hid {
            let da = dh[i] * (1.0 - cache.h[i] * cache.h[i]);
            grad[self.off_b1() + i] += da;
            for j in 0..self.n_in {
                grad[i * self.n_in + j] += da * cache.x[j];
            }
        }
    }
    pub fn adam_step(&mut self, grad: &[f32], lr: f32) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..self.p.len() {
            let g = grad[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            self.p[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }
    /// Minibatch Adam on MSE regression. Returns final train MSE.
    pub fn train_mse(
        &mut self,
        xs: &[Vec<f32>],
        ys: &[Vec<f32>],
        epochs: usize,
        batch: usize,
        lr: f32,
        seed: u64,
    ) -> f64 {
        let mut rng = Rng::new(seed);
        let mut idx: Vec<usize> = (0..xs.len()).collect();
        for _ in 0..epochs {
            rng.shuffle(&mut idx);
            for chunk in idx.chunks(batch) {
                let mut grad = vec![0.0f32; self.p.len()];
                for &i in chunk {
                    let cache = self.forward(&xs[i]);
                    let dout: Vec<f32> = cache
                        .out
                        .iter()
                        .zip(&ys[i])
                        .map(|(o, y)| 2.0 * (o - y) / (self.n_out as f32 * chunk.len() as f32))
                        .collect();
                    self.backward_accum(&cache, &dout, &mut grad);
                }
                self.adam_step(&grad, lr);
            }
        }
        xs.iter()
            .zip(ys)
            .map(|(x, y)| mse(&self.predict(x), y))
            .sum::<f64>()
            / xs.len() as f64
    }
    /// Minibatch Adam on softmax cross-entropy over `n_out` classes.
    pub fn train_ce(
        &mut self,
        xs: &[Vec<f32>],
        labels: &[usize],
        epochs: usize,
        batch: usize,
        lr: f32,
        seed: u64,
    ) {
        let mut rng = Rng::new(seed);
        let mut idx: Vec<usize> = (0..xs.len()).collect();
        for _ in 0..epochs {
            rng.shuffle(&mut idx);
            for chunk in idx.chunks(batch) {
                let mut grad = vec![0.0f32; self.p.len()];
                for &i in chunk {
                    let cache = self.forward(&xs[i]);
                    let probs = softmax(&cache.out);
                    let dout: Vec<f32> = probs
                        .iter()
                        .enumerate()
                        .map(|(c, p)| {
                            (p - if c == labels[i] { 1.0 } else { 0.0 }) / chunk.len() as f32
                        })
                        .collect();
                    self.backward_accum(&cache, &dout, &mut grad);
                }
                self.adam_step(&grad, lr);
            }
        }
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
    let exps: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
    let s: f32 = exps.iter().sum();
    exps.iter().map(|e| e / s).collect()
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

// ============================================================ 1. PREDICTIVE CODING
//
// Generative model x = W z + noise, sparse Laplace prior on z.
// Predictive coding inference iteratively minimizes the free-energy-like
// objective  F(z) = 0.5*||x - W z||^2 + lambda*||z||_1  with error units
// e = x - W z driving latent updates (ISTA/FISTA form of the PC update
// dz/dt = W^T e - lambda*sign(z)). The baseline is an amortized linear
// encoder E (ridge-trained noisy x -> z): one matvec, same stored
// matrix size as W. PC pays iterations; the encoder pays training data
// and cannot re-optimize under distribution shift.

pub struct PredictiveCoder {
    pub obs: usize,
    pub latent: usize,
    pub w: Vec<f32>, // obs x latent, row-major
    pub lambda: f32,
    pub step: f32, // 1 / Lipschitz(W^T W)
}

impl PredictiveCoder {
    pub fn new(obs: usize, latent: usize, lambda: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut w: Vec<f32> = (0..obs * latent)
            .map(|_| rng.gauss() / (latent as f32).sqrt())
            .collect();
        // Normalize dictionary columns (atoms) to unit norm.
        for j in 0..latent {
            let norm: f32 = (0..obs)
                .map(|i| w[i * latent + j].powi(2))
                .sum::<f32>()
                .sqrt();
            for i in 0..obs {
                w[i * latent + j] /= norm.max(1e-9);
            }
        }
        // Lipschitz constant via power iteration on W^T W.
        let mut v: Vec<f32> = (0..latent).map(|_| rng.gauss()).collect();
        let mut lip = 1.0f32;
        for _ in 0..200 {
            let wv = Self::apply_w(&w, obs, latent, &v);
            let mut nv = vec![0.0f32; latent];
            for i in 0..obs {
                for j in 0..latent {
                    nv[j] += w[i * latent + j] * wv[i];
                }
            }
            lip = nv.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in nv.iter_mut() {
                *x /= lip.max(1e-9);
            }
            v = nv;
        }
        PredictiveCoder {
            obs,
            latent,
            w,
            lambda,
            step: 1.0 / lip.max(1e-6),
        }
    }
    fn apply_w(w: &[f32], obs: usize, latent: usize, z: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; obs];
        for i in 0..obs {
            for j in 0..latent {
                out[i] += w[i * latent + j] * z[j];
            }
        }
        out
    }
    pub fn generate(&self, z: &[f32]) -> Vec<f32> {
        Self::apply_w(&self.w, self.obs, self.latent, z)
    }
    pub fn params(&self) -> usize {
        self.w.len()
    }
    pub fn bytes(&self) -> usize {
        f32_bytes(self.params())
    }
    /// MACs for `iters` inference iterations (W z + W^T e per iter).
    pub fn macs(&self, iters: usize) -> usize {
        iters * 2 * self.obs * self.latent
    }
    /// Free-energy objective F(z) for observation x.
    pub fn free_energy(&self, x: &[f32], z: &[f32]) -> f64 {
        let pred = self.generate(z);
        let err: f64 = x
            .iter()
            .zip(&pred)
            .map(|(a, b)| 0.5 * (*a as f64 - *b as f64).powi(2))
            .sum();
        let prior: f64 = z
            .iter()
            .map(|v| self.lambda as f64 * (*v as f64).abs())
            .sum();
        err + prior
    }
    /// Iterative PC inference (FISTA-accelerated proximal error
    /// minimization). Returns (z_hat, final free energy).
    pub fn infer(&self, x: &[f32], iters: usize) -> (Vec<f32>, f64) {
        let mut z = vec![0.0f32; self.latent];
        let mut y = z.clone();
        let mut t = 1.0f32;
        for _ in 0..iters {
            // Error units: e = x - W y; gradient step on prediction error.
            let pred = self.generate(&y);
            let mut grad = vec![0.0f32; self.latent];
            for i in 0..self.obs {
                let e = pred[i] - x[i];
                for j in 0..self.latent {
                    grad[j] += self.w[i * self.latent + j] * e;
                }
            }
            // Proximal step for the sparsity prior (soft threshold).
            let thr = self.lambda * self.step;
            let mut z_new = vec![0.0f32; self.latent];
            for j in 0..self.latent {
                let u = y[j] - self.step * grad[j];
                z_new[j] = u.signum() * (u.abs() - thr).max(0.0);
            }
            let t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
            let mom = (t - 1.0) / t_new;
            for j in 0..self.latent {
                y[j] = z_new[j] + mom * (z_new[j] - z[j]);
            }
            z = z_new;
            t = t_new;
        }
        let fe = self.free_energy(x, &z);
        (z, fe)
    }
}

pub struct PcReport {
    pub pc_bytes: usize,
    pub encoder_bytes: usize,
    pub pc_macs_80: usize,
    pub encoder_macs: usize,
    // (regime, pc z-MSE, pc denoise MSE, encoder z-MSE, encoder denoise MSE)
    pub regimes: Vec<(&'static str, f64, f64, f64, f64)>,
    // (iters, in-dist z-MSE) compute curve
    pub iter_curve: Vec<(usize, f64)>,
}

fn pc_sample(
    pc: &PredictiveCoder,
    rng: &mut Rng,
    sparsity: f32,
    amp: f32,
    noise: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let z: Vec<f32> = (0..pc.latent)
        .map(|_| {
            if rng.unit() < sparsity {
                rng.gauss() * amp
            } else {
                0.0
            }
        })
        .collect();
    let clean = pc.generate(&z);
    let noisy: Vec<f32> = clean.iter().map(|c| c + rng.gauss() * noise).collect();
    (z, clean, noisy)
}

/// PC iterative inference vs amortized ridge encoder, matched stored
/// matrix bytes. Regimes: in-distribution, denser+louder OOD latent,
/// heavier observation noise.
pub fn ablate_predictive_coding() -> PcReport {
    let (obs, latent) = (32usize, 16usize);
    let noise = 0.30f32;
    // lambda = sigma^2 / b for Laplace prior scale b ~ 0.5.
    let pc = PredictiveCoder::new(obs, latent, noise * noise / 0.5, 0x9c01);
    // Amortized encoder: ridge noisy x -> z on in-distribution samples.
    let mut rng = Rng::new(0x9c02);
    let (mut xs, mut zs) = (Vec::new(), Vec::new());
    for _ in 0..4000 {
        let (z, _c, noisy) = pc_sample(&pc, &mut rng, 0.15, 1.5, noise);
        xs.push(noisy);
        zs.push(z);
    }
    let (enc_w, enc_b) = ridge_fit(&xs, &zs, 1.0);
    let encoder_bytes = f32_bytes(enc_w.len() + enc_b.len());

    // (name, sparsity, amp, noise, lambda scale vs in-dist tuning)
    let regimes_spec: [(&str, f32, f32, f32, f32); 4] = [
        ("in-dist (p=.15, amp=1.5, noise=.30)", 0.15, 1.5, noise, 1.0),
        ("OOD denser/louder (p=.40, amp=3.0)", 0.40, 3.0, noise, 1.0),
        (
            "OOD heavy noise (noise=.80, lambda stale)",
            0.15,
            1.5,
            0.80,
            1.0,
        ),
        (
            "OOD heavy noise, lambda rescaled by sigma^2",
            0.15,
            1.5,
            0.80,
            (0.80 / noise) * (0.80 / noise),
        ),
    ];
    let mut regimes = Vec::new();
    let mut iter_curve = Vec::new();
    for (ri, (name, p, amp, nz, lam_scale)) in regimes_spec.iter().enumerate() {
        // Same seed => identical dictionary W, only lambda differs.
        let pc = PredictiveCoder::new(obs, latent, noise * noise / 0.5 * lam_scale, 0x9c01);
        let mut rng = Rng::new(0x9c10 + ri as u64);
        let n = 300;
        let (mut pc_z, mut pc_d, mut enc_z, mut enc_d) = (0.0, 0.0, 0.0, 0.0);
        let mut curve = [0.0f64; 4];
        for _ in 0..n {
            let (z, clean, noisy) = pc_sample(&pc, &mut rng, *p, *amp, *nz);
            let (z_hat, _fe) = pc.infer(&noisy, 80);
            pc_z += mse(&z_hat, &z);
            pc_d += mse(&pc.generate(&z_hat), &clean);
            let z_enc = lin_apply(&enc_w, &enc_b, &noisy, latent);
            enc_z += mse(&z_enc, &z);
            enc_d += mse(&pc.generate(&z_enc), &clean);
            if ri == 0 {
                for (ci, iters) in [1usize, 5, 20, 80].iter().enumerate() {
                    let (zh, _) = pc.infer(&noisy, *iters);
                    curve[ci] += mse(&zh, &z);
                }
            }
        }
        let nf = n as f64;
        regimes.push((*name, pc_z / nf, pc_d / nf, enc_z / nf, enc_d / nf));
        if ri == 0 {
            for (ci, iters) in [1usize, 5, 20, 80].iter().enumerate() {
                iter_curve.push((*iters, curve[ci] / nf));
            }
        }
    }
    PcReport {
        pc_bytes: pc.bytes(),
        encoder_bytes,
        pc_macs_80: pc.macs(80),
        encoder_macs: obs * latent,
        regimes,
        iter_curve,
    }
}

// ============================================================ 2. ACTIVE INFERENCE
//
// Normal-normal bandit as the smallest honest active-inference testbed.
// Each arm has a Gaussian posterior over its mean. Expected free energy
// of an action decomposes (Friston) into pragmatic value (expected
// preference satisfaction ~ posterior mean reward) and epistemic value
// (expected information gain about the arm). We select
//   a = argmin_a G(a),  G(a) = -mu_a - beta * IG_a,
//   IG_a = 0.5 * ln(1 + var_a / sigma_obs^2)   (nats, exact for Gaussians).
// beta = 0 is exactly greedy. UCB is included as a reference because in
// a stationary bandit EFE is expected to reduce to something UCB-like;
// claiming a win over greedy alone would be dishonest.

pub struct ActiveInference {
    pub mu: Vec<f32>,
    pub var: Vec<f32>,
    pub sigma_obs: f32,
    pub beta: f32, // epistemic weight
    pub pulls: Vec<usize>,
}

impl ActiveInference {
    pub fn new(prior_mu: &[f32], prior_var: &[f32], sigma_obs: f32, beta: f32) -> Self {
        ActiveInference {
            mu: prior_mu.to_vec(),
            var: prior_var.to_vec(),
            sigma_obs,
            beta,
            pulls: vec![0; prior_mu.len()],
        }
    }
    pub fn info_gain(&self, a: usize) -> f32 {
        0.5 * (1.0 + self.var[a] / (self.sigma_obs * self.sigma_obs)).ln()
    }
    /// Expected free energy of pulling arm a (lower is better).
    pub fn efe(&self, a: usize) -> f32 {
        -self.mu[a] - self.beta * self.info_gain(a)
    }
    pub fn select_efe(&self) -> usize {
        let mut best = 0;
        for a in 1..self.mu.len() {
            if self.efe(a) < self.efe(best) {
                best = a;
            }
        }
        best
    }
    pub fn select_greedy(&self) -> usize {
        let mut best = 0;
        for a in 1..self.mu.len() {
            if self.mu[a] > self.mu[best] {
                best = a;
            }
        }
        best
    }
    pub fn select_ucb(&self, c: f32) -> usize {
        let t: usize = self.pulls.iter().sum();
        let mut best = 0;
        let mut best_v = f32::MIN;
        for a in 0..self.mu.len() {
            let bonus = if self.pulls[a] == 0 {
                f32::INFINITY
            } else {
                c * ((t as f32 + 1.0).ln() / self.pulls[a] as f32).sqrt()
            };
            let v = self.mu[a] + bonus;
            if v > best_v {
                best_v = v;
                best = a;
            }
        }
        best
    }
    pub fn observe(&mut self, a: usize, reward: f32) {
        let so2 = self.sigma_obs * self.sigma_obs;
        let k = self.var[a] / (self.var[a] + so2);
        self.mu[a] += k * (reward - self.mu[a]);
        self.var[a] *= 1.0 - k;
        self.pulls[a] += 1;
    }
    pub fn bytes(&self) -> usize {
        f32_bytes(self.mu.len() + self.var.len())
    }
}

pub struct AiArmResult {
    pub name: String,
    pub cum_reward: f64,
    pub regret: f64,
    pub best_identified: f64, // fraction episodes ending on true best arm belief
}

pub struct AiReport {
    pub bytes: usize,
    pub explore_regime: Vec<AiArmResult>, // unknown arms, long horizon
    pub exploit_regime: Vec<AiArmResult>, // known good arm, short horizon
}

fn run_bandit(
    episodes: usize,
    horizon: usize,
    prior_mu: &[f32],
    prior_var: &[f32],
    true_mu_gen: &dyn Fn(&mut Rng) -> Vec<f32>,
    policy: &str,
    beta: f32,
    seed: u64,
) -> AiArmResult {
    let mut rng = Rng::new(seed);
    let (mut cum, mut regret, mut identified) = (0.0f64, 0.0f64, 0.0f64);
    for _ in 0..episodes {
        let true_mu = true_mu_gen(&mut rng);
        let best_mu = true_mu.iter().cloned().fold(f32::MIN, f32::max);
        let best_arm = argmax(&true_mu);
        let mut agent = ActiveInference::new(prior_mu, prior_var, 1.0, beta);
        for _ in 0..horizon {
            let a = match policy {
                "greedy" => agent.select_greedy(),
                "ucb" => agent.select_ucb(1.0),
                _ => agent.select_efe(),
            };
            let reward = true_mu[a] + rng.gauss();
            cum += reward as f64;
            regret += (best_mu - true_mu[a]) as f64;
            agent.observe(a, reward);
        }
        if agent.select_greedy() == best_arm {
            identified += 1.0;
        }
    }
    AiArmResult {
        name: match policy {
            "efe" => format!("EFE beta={beta}"),
            other => other.to_string(),
        },
        cum_reward: cum / episodes as f64,
        regret: regret / episodes as f64,
        best_identified: identified / episodes as f64,
    }
}

/// EFE vs greedy (matched posterior bytes; identical state) + UCB
/// reference, in an exploration-pays regime and an exploration-costs
/// regime (known good arm, short horizon).
pub fn ablate_active_inference() -> AiReport {
    let k = 8usize;
    let episodes = 400;
    // Regime A: all arms unknown, horizon 60 — exploration pays.
    let prior_mu = vec![0.0f32; k];
    let prior_var = vec![1.0f32; k];
    let gen_a = |rng: &mut Rng| -> Vec<f32> { (0..k).map(|_| rng.gauss()).collect() };
    let mut explore = vec![
        run_bandit(
            episodes, 60, &prior_mu, &prior_var, &gen_a, "greedy", 0.0, 0xa101,
        ),
        run_bandit(
            episodes, 60, &prior_mu, &prior_var, &gen_a, "ucb", 0.0, 0xa101,
        ),
    ];
    for beta in [0.5f32, 1.0, 2.0, 4.0, 8.0] {
        explore.push(run_bandit(
            episodes, 60, &prior_mu, &prior_var, &gen_a, "efe", beta, 0xa101,
        ));
    }
    // Regime B: arm 0 known good (mu 0.8, tight prior), rest unknown
    // mean 0, horizon 15 — exploration mostly costs.
    let mut prior_mu_b = vec![0.0f32; k];
    prior_mu_b[0] = 0.8;
    let mut prior_var_b = vec![1.0f32; k];
    prior_var_b[0] = 0.01;
    let gen_b = |rng: &mut Rng| -> Vec<f32> {
        let mut v: Vec<f32> = (0..k).map(|_| rng.gauss() * 0.7).collect();
        v[0] = 0.8;
        v
    };
    let mut exploit = vec![
        run_bandit(
            episodes,
            15,
            &prior_mu_b,
            &prior_var_b,
            &gen_b,
            "greedy",
            0.0,
            0xa102,
        ),
        run_bandit(
            episodes,
            15,
            &prior_mu_b,
            &prior_var_b,
            &gen_b,
            "ucb",
            0.0,
            0xa102,
        ),
    ];
    for beta in [1.0f32, 2.0, 4.0] {
        exploit.push(run_bandit(
            episodes,
            15,
            &prior_mu_b,
            &prior_var_b,
            &gen_b,
            "efe",
            beta,
            0xa102,
        ));
    }
    AiReport {
        bytes: ActiveInference::new(&prior_mu, &prior_var, 1.0, 0.0).bytes(),
        explore_regime: explore,
        exploit_regime: exploit,
    }
}

// ============================================================ 3. KOOPMAN OPERATOR
//
// Koopman: nonlinear dynamics x' = F(x) become linear in a lifted
// observable space z = phi(x): z' ~= K z. EDMD fits K by ridge
// regression on lifted transitions. JEPA-style reading: phi is the
// encoder, K is a *linear* latent predictor (vs JEPA's MLP predictor),
// rollout is repeated matvec in latent space (no re-encoding), decode
// reads state coordinates out of the lift. Baseline: byte-matched MLP
// one-step predictor rolled out autoregressively.

/// Polynomial lift of a 2-D state, degree <= 3 (10 observables).
/// Order: [1, x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3].
pub fn koopman_lift(x: &[f32]) -> Vec<f32> {
    let (a, b) = (x[0], x[1]);
    vec![
        1.0,
        a,
        b,
        a * a,
        a * b,
        b * b,
        a * a * a,
        a * a * b,
        a * b * b,
        b * b * b,
    ]
}

pub struct Koopman {
    pub lift_dim: usize,
    pub k: Vec<f32>, // lift_dim x lift_dim, row-major: z' = K z
}

impl Koopman {
    /// EDMD fit from transition pairs (x, x_next).
    pub fn fit(pairs: &[(Vec<f32>, Vec<f32>)], lambda: f64) -> Self {
        let lift_dim = koopman_lift(&pairs[0].0).len();
        let xs: Vec<Vec<f32>> = pairs.iter().map(|(x, _)| koopman_lift(x)).collect();
        let ys: Vec<Vec<f32>> = pairs.iter().map(|(_, y)| koopman_lift(y)).collect();
        // Ridge without intercept (constant observable is in the lift):
        // solve (X^T X + lambda I) K^T = X^T Y, then transpose.
        let n = lift_dim;
        let mut ata = vec![0.0f64; n * n];
        let mut aty = vec![0.0f64; n * n];
        for (x, y) in xs.iter().zip(&ys) {
            for i in 0..n {
                for j in 0..n {
                    ata[i * n + j] += x[i] as f64 * x[j] as f64;
                    aty[i * n + j] += x[i] as f64 * y[j] as f64;
                }
            }
        }
        for i in 0..n {
            ata[i * n + i] += lambda;
        }
        let kt = solve_linear(&ata, &aty, n, n);
        let mut k = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = kt[j * n + i] as f32;
            }
        }
        Koopman { lift_dim, k }
    }
    pub fn params(&self) -> usize {
        self.k.len()
    }
    pub fn bytes(&self) -> usize {
        f32_bytes(self.params())
    }
    pub fn macs_per_step(&self) -> usize {
        self.lift_dim * self.lift_dim
    }
    pub fn step_latent(&self, z: &[f32]) -> Vec<f32> {
        let n = self.lift_dim;
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            for j in 0..n {
                out[i] += self.k[i * n + j] * z[j];
            }
        }
        out
    }
    /// Multi-step rollout staying in latent space; decode = lift[1..3].
    pub fn rollout(&self, x0: &[f32], steps: usize) -> Vec<Vec<f32>> {
        let mut z = koopman_lift(x0);
        let mut traj = Vec::new();
        for _ in 0..steps {
            z = self.step_latent(&z);
            traj.push(vec![z[1], z[2]]);
        }
        traj
    }
    /// Rollout with re-lifting each step (EDMD + reprojection variant).
    pub fn rollout_relift(&self, x0: &[f32], steps: usize) -> Vec<Vec<f32>> {
        let mut x = x0.to_vec();
        let mut traj = Vec::new();
        for _ in 0..steps {
            let z = self.step_latent(&koopman_lift(&x));
            x = vec![z[1], z[2]];
            traj.push(x.clone());
        }
        traj
    }
}

pub struct KoopmanReport {
    pub koopman_bytes: usize,
    pub mlp_bytes: usize,
    pub koopman_macs: usize,
    pub mlp_macs: usize,
    // (system, koopman 1-step, koopman rollout MSE@50, koopman relift
    //  rollout, mlp 1-step, mlp rollout MSE@50)
    pub systems: Vec<(&'static str, f64, f64, f64, f64, f64)>,
}

fn duffing_step(x: &[f32], dt: f32) -> Vec<f32> {
    // Damped Duffing oscillator: x' = y, y' = -x - 0.3 x^3 - 0.05 y.
    let f = |s: &[f32]| vec![s[1], -s[0] - 0.3 * s[0].powi(3) - 0.05 * s[1]];
    rk4(&f, x, dt)
}

fn switching_step(x: &[f32]) -> Vec<f32> {
    // Saturated rotation map: strong saturation + sign-dependent gain.
    // Polynomial lifts struggle; an MLP fits the kink directly.
    let (a, b) = (x[0], x[1]);
    let gain = if a * b > 0.0 { 1.35 } else { 0.75 };
    vec![
        (gain * (0.85 * a - 0.55 * b)).tanh() * 1.4,
        (gain * (0.55 * a + 0.85 * b)).tanh() * 1.4,
    ]
}

fn gen_transitions(
    step: &dyn Fn(&[f32]) -> Vec<f32>,
    n_traj: usize,
    traj_len: usize,
    radius: f32,
    seed: u64,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let mut rng = Rng::new(seed);
    let mut pairs = Vec::new();
    for _ in 0..n_traj {
        let ang = rng.unit() * 2.0 * std::f32::consts::PI;
        let r = radius * (0.4 + 0.6 * rng.unit());
        let mut x = vec![r * ang.cos(), r * ang.sin()];
        for _ in 0..traj_len {
            let y = step(&x);
            pairs.push((x.clone(), y.clone()));
            x = y;
        }
    }
    pairs
}

fn rollout_mse(
    step: &dyn Fn(&[f32]) -> Vec<f32>,
    predict_traj: &dyn Fn(&[f32], usize) -> Vec<Vec<f32>>,
    radius: f32,
    steps: usize,
    seed: u64,
) -> f64 {
    let mut rng = Rng::new(seed);
    let n = 60;
    let mut total = 0.0;
    for _ in 0..n {
        let ang = rng.unit() * 2.0 * std::f32::consts::PI;
        let r = radius * (0.5 + 0.5 * rng.unit());
        let x0 = vec![r * ang.cos(), r * ang.sin()];
        let pred = predict_traj(&x0, steps);
        let mut x = x0;
        let mut err = 0.0;
        for s in 0..steps {
            x = step(&x);
            err += mse(&pred[s], &x);
        }
        total += err / steps as f64;
    }
    total / n as f64
}

/// Koopman (linear latent predictor) vs MLP predictor at matched bytes,
/// on a smooth oscillator (lift-friendly) and a saturated switching map
/// (lift-hostile). Metric: 1-step MSE and 50-step rollout MSE.
pub fn ablate_koopman() -> KoopmanReport {
    let systems: [(&str, Box<dyn Fn(&[f32]) -> Vec<f32>>, f32); 2] = [
        (
            "Duffing oscillator (smooth)",
            Box::new(|x: &[f32]| duffing_step(x, 0.1)),
            1.6,
        ),
        (
            "saturated switching map (kinked)",
            Box::new(|x: &[f32]| switching_step(x)),
            1.4,
        ),
    ];
    let mut out = Vec::new();
    let (mut kb, mut mb, mut km, mut mm) = (0, 0, 0, 0);
    for (si, (name, step, radius)) in systems.iter().enumerate() {
        let pairs = gen_transitions(step, 200, 40, *radius, 0xb001 + si as u64);
        let koop = Koopman::fit(&pairs, 1e-3);
        // MLP 2 -> 20 -> 2 = 102 params vs Koopman 10x10 = 100.
        let xs: Vec<Vec<f32>> = pairs.iter().map(|(x, _)| x.clone()).collect();
        let ys: Vec<Vec<f32>> = pairs.iter().map(|(_, y)| y.clone()).collect();
        let mut mlp = Mlp::new(2, 20, 2, 0xb100 + si as u64);
        mlp.train_mse(&xs, &ys, 60, 64, 0.01, 0xb200 + si as u64);
        kb = koop.bytes();
        mb = mlp.bytes();
        km = koop.macs_per_step();
        mm = mlp.macs();

        let test_pairs = gen_transitions(step, 40, 25, *radius, 0xb300 + si as u64);
        let k1: f64 = test_pairs
            .iter()
            .map(|(x, y)| mse(&koop.rollout(x, 1)[0], y))
            .sum::<f64>()
            / test_pairs.len() as f64;
        let m1: f64 = test_pairs
            .iter()
            .map(|(x, y)| mse(&mlp.predict(x), y))
            .sum::<f64>()
            / test_pairs.len() as f64;
        let k_roll = rollout_mse(step, &|x0, s| koop.rollout(x0, s), *radius, 50, 0xb400);
        let k_relift = rollout_mse(
            step,
            &|x0, s| koop.rollout_relift(x0, s),
            *radius,
            50,
            0xb400,
        );
        let m_roll = rollout_mse(
            step,
            &|x0, s| {
                let mut x = x0.to_vec();
                let mut traj = Vec::new();
                for _ in 0..s {
                    x = mlp.predict(&x);
                    traj.push(x.clone());
                }
                traj
            },
            *radius,
            50,
            0xb400,
        );
        out.push((*name, k1, k_roll, k_relift, m1, m_roll));
    }
    KoopmanReport {
        koopman_bytes: kb,
        mlp_bytes: mb,
        koopman_macs: km,
        mlp_macs: mm,
        systems: out,
    }
}

// ============================================================ 4. NEURAL ODE / SSM
//
// Two continuous-time state updates vs dt-blind discrete recurrence:
// (a) Diagonal SSM dh/dt = -a h + B u with exact zero-order-hold
//     discretization h(t+dt) = exp(-a dt) h + (1-exp(-a dt))/a * B u.
//     The discrete baseline stores the identical (a, B, C) bytes but
//     applies the dt=1 update every step regardless of actual dt.
// (b) Neural ODE dh/dt = MLP(h): RK4 dt-aware integration (4 evals),
//     Euler dt-aware (1 eval, compute-matched), and a discrete residual
//     recurrence h += dt0 * MLP(h) calibrated at nominal dt0 (1 eval,
//     dt-blind). Same MLP bytes for all three.

pub fn rk4(f: &dyn Fn(&[f32]) -> Vec<f32>, x: &[f32], dt: f32) -> Vec<f32> {
    let k1 = f(x);
    let x2: Vec<f32> = x.iter().zip(&k1).map(|(a, k)| a + 0.5 * dt * k).collect();
    let k2 = f(&x2);
    let x3: Vec<f32> = x.iter().zip(&k2).map(|(a, k)| a + 0.5 * dt * k).collect();
    let k3 = f(&x3);
    let x4: Vec<f32> = x.iter().zip(&k3).map(|(a, k)| a + dt * k).collect();
    let k4 = f(&x4);
    x.iter()
        .enumerate()
        .map(|(i, a)| a + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        .collect()
}

pub struct DiagonalSsm {
    pub a: Vec<f32>, // decay rates > 0, dim h
    pub b: Vec<f32>, // h x u
    pub c: Vec<f32>, // y x h
    pub h_dim: usize,
    pub u_dim: usize,
    pub y_dim: usize,
}

impl DiagonalSsm {
    pub fn new(h_dim: usize, u_dim: usize, y_dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        // Log-spaced timescales 0.2 .. 3.0 (multi-timescale memory).
        let a: Vec<f32> = (0..h_dim)
            .map(|i| {
                let t = i as f32 / (h_dim - 1).max(1) as f32;
                (0.2f32.ln() + t * (3.0f32.ln() - 0.2f32.ln())).exp()
            })
            .collect();
        DiagonalSsm {
            a,
            b: (0..h_dim * u_dim).map(|_| rng.gauss() * 0.7).collect(),
            c: (0..y_dim * h_dim).map(|_| rng.gauss() * 0.5).collect(),
            h_dim,
            u_dim,
            y_dim,
        }
    }
    pub fn params(&self) -> usize {
        self.a.len() + self.b.len() + self.c.len()
    }
    pub fn bytes(&self) -> usize {
        f32_bytes(self.params())
    }
    /// Exact ZOH step for piecewise-constant input u over dt.
    pub fn step_exact(&self, h: &[f32], u: &[f32], dt: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; self.h_dim];
        for i in 0..self.h_dim {
            let decay = (-self.a[i] * dt).exp();
            let gain = (1.0 - decay) / self.a[i];
            let mut bu = 0.0;
            for j in 0..self.u_dim {
                bu += self.b[i * self.u_dim + j] * u[j];
            }
            out[i] = decay * h[i] + gain * bu;
        }
        out
    }
    /// dt-blind discrete recurrence: always the dt=1 update.
    pub fn step_discrete(&self, h: &[f32], u: &[f32]) -> Vec<f32> {
        self.step_exact(h, u, 1.0)
    }
    /// dt-blind but recalibrated: always the dt_fixed update (what a
    /// learned discrete recurrence can at best compromise to).
    pub fn step_discrete_dt(&self, h: &[f32], u: &[f32], dt_fixed: f32) -> Vec<f32> {
        self.step_exact(h, u, dt_fixed)
    }
    pub fn readout(&self, h: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.y_dim];
        for i in 0..self.y_dim {
            for j in 0..self.h_dim {
                out[i] += self.c[i * self.h_dim + j] * h[j];
            }
        }
        out
    }
}

pub struct OdeReport {
    pub ssm_bytes: usize,
    // (dt regime, ssm exact MSE, discrete dt=1 MSE, discrete recalibrated MSE)
    pub ssm_regimes: Vec<(&'static str, f64, f64, f64)>,
    pub node_bytes: usize,
    pub node_macs_per_eval: usize,
    // (dt regime, RK4 MSE, Euler-dt MSE, discrete-residual MSE)
    pub node_regimes: Vec<(&'static str, f64, f64, f64)>,
}

fn pendulum_deriv(s: &[f32]) -> Vec<f32> {
    // theta' = omega; omega' = -sin(theta) - 0.1 omega
    vec![s[1], -s[0].sin() - 0.1 * s[1]]
}

/// SSM exact discretization + neural-ODE integration vs dt-blind
/// discrete recurrence, at fixed / irregular / shifted timesteps.
pub fn ablate_ode_ssm() -> OdeReport {
    // ---- (a) SSM: ground truth is the exact ZOH system; both arms
    // store identical (a, B, C). This isolates discretization/dt
    // handling given true parameters (learned-parameter caveat in doc).
    let ssm = DiagonalSsm::new(8, 3, 2, 0xc001);
    // (name, dt generator, recalibrated fixed dt = geometric mean)
    let ssm_spec: [(&str, Box<dyn Fn(&mut Rng) -> f32>, f32); 3] = [
        ("fixed dt=1.0", Box::new(|_| 1.0), 1.0),
        (
            "irregular dt~logU[0.05,3]",
            Box::new(|rng: &mut Rng| {
                (0.05f32.ln() + rng.unit() * (3.0f32.ln() - 0.05f32.ln())).exp()
            }),
            (0.05f32 * 3.0).sqrt(),
        ),
        (
            "shifted dt~logU[0.02,0.3] (fast sampling)",
            Box::new(|rng: &mut Rng| {
                (0.02f32.ln() + rng.unit() * (0.3f32.ln() - 0.02f32.ln())).exp()
            }),
            (0.02f32 * 0.3).sqrt(),
        ),
    ];
    let mut ssm_regimes = Vec::new();
    for (ri, (name, dt_gen, dt_recal)) in ssm_spec.iter().enumerate() {
        let mut rng = Rng::new(0xc100 + ri as u64);
        let (mut exact_err, mut disc_err, mut recal_err, mut count) = (0.0, 0.0, 0.0, 0usize);
        for _ in 0..40 {
            let mut h_true = vec![0.0f32; ssm.h_dim];
            let mut h_disc = vec![0.0f32; ssm.h_dim];
            let mut h_recal = vec![0.0f32; ssm.h_dim];
            for _ in 0..60 {
                let dt = dt_gen(&mut rng);
                let u: Vec<f32> = (0..ssm.u_dim).map(|_| rng.gauss()).collect();
                h_true = ssm.step_exact(&h_true, &u, dt);
                h_disc = ssm.step_discrete(&h_disc, &u);
                h_recal = ssm.step_discrete_dt(&h_recal, &u, *dt_recal);
                let y_true = ssm.readout(&h_true);
                exact_err += mse(&ssm.readout(&h_true), &y_true); // exact by construction
                disc_err += mse(&ssm.readout(&h_disc), &y_true);
                recal_err += mse(&ssm.readout(&h_recal), &y_true);
                count += 1;
            }
        }
        ssm_regimes.push((
            *name,
            exact_err / count as f64,
            disc_err / count as f64,
            recal_err / count as f64,
        ));
    }

    // ---- (b) Neural ODE: MLP derivative model trained on derivative
    // samples of a damped pendulum; rollout under three integrators.
    let mut rng = Rng::new(0xc201);
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    // Derivative samples on visited trajectory states + broad coverage.
    for _ in 0..300 {
        let mut s = vec![rng.gauss() * 1.4, rng.gauss() * 1.4];
        for _ in 0..40 {
            ys.push(pendulum_deriv(&s));
            xs.push(s.clone());
            s = rk4(&pendulum_deriv, &s, 0.05);
        }
    }
    for _ in 0..4000 {
        let s = vec![rng.gauss() * 1.8, rng.gauss() * 1.8];
        ys.push(pendulum_deriv(&s));
        xs.push(s);
    }
    let mut mlp = Mlp::new(2, 48, 2, 0xc202);
    mlp.train_mse(&xs, &ys, 120, 64, 0.01, 0xc203);
    let dt0 = 0.15f32; // nominal step the discrete recurrence is calibrated at
                       // Steps per regime chosen so total rollout time T ~= 3.75 in all
                       // regimes (otherwise coarser dt also means longer horizon).
    let node_spec: [(&str, Box<dyn Fn(&mut Rng) -> f32>, usize); 3] = [
        ("fixed dt=0.15 (nominal)", Box::new(move |_| dt0), 25),
        (
            "irregular dt~U[0.05,0.25] (mean=nominal)",
            Box::new(|rng: &mut Rng| 0.05 + rng.unit() * 0.20),
            25,
        ),
        (
            "shifted dt~U[0.25,0.5] (coarser, same T)",
            Box::new(|rng: &mut Rng| 0.25 + rng.unit() * 0.25),
            10,
        ),
    ];
    let mut node_regimes = Vec::new();
    for (ri, (name, dt_gen, steps)) in node_spec.iter().enumerate() {
        let mut rng = Rng::new(0xc300 + ri as u64);
        let (mut e_rk4, mut e_euler, mut e_disc) = (0.0, 0.0, 0.0);
        let n_traj = 60;
        for _ in 0..n_traj {
            let s0 = vec![rng.gauss() * 1.2, rng.gauss() * 1.2];
            let dts: Vec<f32> = (0..*steps).map(|_| dt_gen(&mut rng)).collect();
            // Truth: fine RK4 substeps of the true derivative.
            let mut s_true = s0.clone();
            let mut s_rk4 = s0.clone();
            let mut s_euler = s0.clone();
            let mut s_disc = s0.clone();
            let (mut a1, mut a2, mut a3) = (0.0, 0.0, 0.0);
            for dt in &dts {
                let sub = 20;
                for _ in 0..sub {
                    s_true = rk4(&pendulum_deriv, &s_true, dt / sub as f32);
                }
                s_rk4 = rk4(&|s: &[f32]| mlp.predict(s), &s_rk4, *dt);
                let d = mlp.predict(&s_euler);
                s_euler = s_euler.iter().zip(&d).map(|(s, d)| s + dt * d).collect();
                let d = mlp.predict(&s_disc);
                s_disc = s_disc.iter().zip(&d).map(|(s, d)| s + dt0 * d).collect();
                a1 += mse(&s_rk4, &s_true);
                a2 += mse(&s_euler, &s_true);
                a3 += mse(&s_disc, &s_true);
            }
            e_rk4 += a1 / dts.len() as f64;
            e_euler += a2 / dts.len() as f64;
            e_disc += a3 / dts.len() as f64;
        }
        node_regimes.push((
            *name,
            e_rk4 / n_traj as f64,
            e_euler / n_traj as f64,
            e_disc / n_traj as f64,
        ));
    }
    OdeReport {
        ssm_bytes: ssm.bytes(),
        ssm_regimes,
        node_bytes: mlp.bytes(),
        node_macs_per_eval: mlp.macs(),
        node_regimes,
    }
}

// ============================================================ 5. ENERGY-BASED MODELS
//
// EBM scorer: E(context, candidate) = -MLP([context, candidate]),
// trained contrastively (cross-entropy over -E within a candidate set
// with hard negatives from the same pool). Baseline: softmax classifier
// head MLP(context) -> logits over a fixed candidate pool, byte-matched.
// Honest framing: contrastive EBM training over a candidate set *is*
// softmax over that set with energy logits; the paradigm difference is
// what can be scored at inference — arbitrary/novel candidates and an
// absolute energy for abstention — not the loss. Regimes: in-pool
// accuracy, novel candidate pool (classifier gets a generous
// nearest-prototype fallback), and no-good-match abstention AUROC
// (min energy vs max softmax probability).

pub struct Ebm {
    pub scorer: Mlp, // [context; candidate] -> scalar compatibility (-E)
    pub ctx_dim: usize,
    pub cand_dim: usize,
}

impl Ebm {
    pub fn new(ctx_dim: usize, cand_dim: usize, hid: usize, seed: u64) -> Self {
        Ebm {
            scorer: Mlp::new(ctx_dim + cand_dim, hid, 1, seed),
            ctx_dim,
            cand_dim,
        }
    }
    /// Energy: lower = more compatible.
    pub fn energy(&self, ctx: &[f32], cand: &[f32]) -> f32 {
        -self.compat(ctx, cand)
    }
    pub fn compat(&self, ctx: &[f32], cand: &[f32]) -> f32 {
        assert_eq!(ctx.len(), self.ctx_dim);
        assert_eq!(cand.len(), self.cand_dim);
        let mut inp = ctx.to_vec();
        inp.extend_from_slice(cand);
        self.scorer.predict(&inp)[0]
    }
    /// Rerank candidates by ascending energy; returns best index.
    pub fn rerank_best(&self, ctx: &[f32], cands: &[Vec<f32>]) -> usize {
        let scores: Vec<f32> = cands.iter().map(|c| self.compat(ctx, c)).collect();
        argmax(&scores)
    }
    pub fn bytes(&self) -> usize {
        self.scorer.bytes()
    }
    /// Contrastive training: each example is (context, candidate set,
    /// index of the true best candidate). Loss = CE over compat scores.
    pub fn train_contrastive(
        &mut self,
        data: &[(Vec<f32>, Vec<Vec<f32>>, usize)],
        epochs: usize,
        batch: usize,
        lr: f32,
        seed: u64,
    ) {
        let mut rng = Rng::new(seed);
        let mut idx: Vec<usize> = (0..data.len()).collect();
        for _ in 0..epochs {
            rng.shuffle(&mut idx);
            for chunk in idx.chunks(batch) {
                let mut grad = vec![0.0f32; self.scorer.p.len()];
                for &i in chunk {
                    let (ctx, cands, label) = &data[i];
                    let caches: Vec<MlpCache> = cands
                        .iter()
                        .map(|c| {
                            let mut inp = ctx.clone();
                            inp.extend_from_slice(c);
                            self.scorer.forward(&inp)
                        })
                        .collect();
                    let scores: Vec<f32> = caches.iter().map(|c| c.out[0]).collect();
                    let probs = softmax(&scores);
                    for (ci, cache) in caches.iter().enumerate() {
                        let d =
                            (probs[ci] - if ci == *label { 1.0 } else { 0.0 }) / chunk.len() as f32;
                        self.scorer.backward_accum(cache, &[d], &mut grad);
                    }
                }
                self.scorer.adam_step(&grad, lr);
            }
        }
    }
}

pub struct EbmReport {
    pub ebm_bytes: usize,
    pub clf_bytes: usize,
    pub ebm_macs_per_candidate: usize,
    pub clf_macs: usize,
    pub pool_size: usize,
    pub in_pool_ebm_acc: f64,
    pub in_pool_clf_acc: f64,
    pub novel_ebm_acc: f64,
    pub novel_clf_fallback_acc: f64,
    pub abstain_auroc_ebm: f64, // min-energy separates no-match pools
    pub abstain_auroc_clf: f64, // -max-softmax-prob separates no-match
    pub ood_ctx_auroc_ebm: f64, // min-energy separates OOD contexts
    pub ood_ctx_auroc_clf: f64, // -max-softmax-prob separates OOD contexts
}

/// True compatibility the fixture is built from: alignment minus a
/// distance penalty (interaction term a context-only head cannot
/// express for unseen candidates).
fn true_compat(ctx: &[f32], cand: &[f32]) -> f32 {
    let dot: f32 = ctx.iter().zip(cand).map(|(a, b)| a * b).sum();
    let dist2: f32 = ctx.iter().zip(cand).map(|(a, b)| (a - b) * (a - b)).sum();
    dot - 0.3 * dist2
}

fn best_candidate(ctx: &[f32], pool: &[Vec<f32>]) -> usize {
    let scores: Vec<f32> = pool.iter().map(|c| true_compat(ctx, c)).collect();
    argmax(&scores)
}

/// EBM reranking vs softmax classifier head at matched bytes.
pub fn ablate_ebm() -> EbmReport {
    let (ctx_dim, cand_dim, pool_size) = (8usize, 8usize, 64usize);
    let mut rng = Rng::new(0xd001);
    let pool: Vec<Vec<f32>> = (0..pool_size)
        .map(|_| (0..cand_dim).map(|_| rng.gauss()).collect())
        .collect();

    // Classifier arm: context -> pool label (true best in pool).
    // MLP 8 -> 7 -> 64 = 575 params.
    let mut clf_xs = Vec::new();
    let mut clf_labels = Vec::new();
    let mut rng = Rng::new(0xd002);
    for _ in 0..6000 {
        let ctx: Vec<f32> = (0..ctx_dim).map(|_| rng.gauss()).collect();
        clf_labels.push(best_candidate(&ctx, &pool));
        clf_xs.push(ctx);
    }
    let mut clf = Mlp::new(ctx_dim, 7, pool_size, 0xd003);
    clf.train_ce(&clf_xs, &clf_labels, 40, 64, 0.01, 0xd004);

    // EBM arm: MLP 16 -> 32 -> 1 = 577 params. Contrastive sets:
    // true best + 15 hard negatives sampled from the same pool.
    let mut ebm_data: Vec<(Vec<f32>, Vec<Vec<f32>>, usize)> = Vec::new();
    let mut rng = Rng::new(0xd005);
    for _ in 0..6000 {
        let ctx: Vec<f32> = (0..ctx_dim).map(|_| rng.gauss()).collect();
        let best = best_candidate(&ctx, &pool);
        let mut cands = vec![pool[best].clone()];
        while cands.len() < 16 {
            let j = rng.below(pool_size);
            if j != best {
                cands.push(pool[j].clone());
            }
        }
        // Shuffle so position carries no signal; track label.
        let mut order: Vec<usize> = (0..cands.len()).collect();
        rng.shuffle(&mut order);
        let shuffled: Vec<Vec<f32>> = order.iter().map(|&i| cands[i].clone()).collect();
        let label = order.iter().position(|&i| i == 0).unwrap();
        ebm_data.push((ctx, shuffled, label));
    }
    let mut ebm = Ebm::new(ctx_dim, cand_dim, 32, 0xd006);
    ebm.train_contrastive(&ebm_data, 30, 32, 0.01, 0xd007);

    // Regime 1: in-pool accuracy (held-out contexts).
    let mut rng = Rng::new(0xd100);
    let (mut ebm_ok, mut clf_ok, n) = (0usize, 0usize, 500usize);
    for _ in 0..n {
        let ctx: Vec<f32> = (0..ctx_dim).map(|_| rng.gauss()).collect();
        let truth = best_candidate(&ctx, &pool);
        if ebm.rerank_best(&ctx, &pool) == truth {
            ebm_ok += 1;
        }
        if argmax(&clf.predict(&ctx)) == truth {
            clf_ok += 1;
        }
    }

    // Regime 2: novel candidate pool (never seen in training). The
    // classifier cannot emit novel labels; generous fallback: take its
    // chosen old prototype, answer with the nearest novel candidate.
    let mut rng = Rng::new(0xd200);
    let novel_pool: Vec<Vec<f32>> = (0..pool_size)
        .map(|_| (0..cand_dim).map(|_| rng.gauss()).collect())
        .collect();
    let (mut ebm_ok2, mut clf_ok2) = (0usize, 0usize);
    for _ in 0..n {
        let ctx: Vec<f32> = (0..ctx_dim).map(|_| rng.gauss()).collect();
        let truth = best_candidate(&ctx, &novel_pool);
        if ebm.rerank_best(&ctx, &novel_pool) == truth {
            ebm_ok2 += 1;
        }
        let proto = &pool[argmax(&clf.predict(&ctx))];
        let dists: Vec<f32> = novel_pool
            .iter()
            .map(|c| {
                -c.iter()
                    .zip(proto)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
            })
            .collect();
        if argmax(&dists) == truth {
            clf_ok2 += 1;
        }
    }

    // Regime 3: abstention. Half the trials present a shifted pool in
    // which no candidate is compatible (all attrs +2.5); the system
    // should detect "no good match". EBM score: min energy over pool.
    // Classifier score: -max softmax probability.
    let shifted_pool: Vec<Vec<f32>> = pool
        .iter()
        .map(|c| c.iter().map(|v| v + 2.5).collect())
        .collect();
    let mut rng = Rng::new(0xd300);
    let (mut ebm_scores, mut clf_scores, mut labels) = (Vec::new(), Vec::new(), Vec::new());
    for trial in 0..500 {
        let ctx: Vec<f32> = (0..ctx_dim).map(|_| rng.gauss()).collect();
        let no_match = trial % 2 == 1;
        let presented = if no_match { &shifted_pool } else { &pool };
        let min_energy = presented
            .iter()
            .map(|c| ebm.energy(&ctx, c))
            .fold(f32::INFINITY, f32::min);
        ebm_scores.push(min_energy as f64);
        let probs = softmax(&clf.predict(&ctx));
        clf_scores.push(-(probs.iter().cloned().fold(f32::MIN, f32::max) as f64));
        labels.push(no_match);
    }

    // Regime 3b: OOD contexts (ctx scaled x3), normal pool. Both
    // scores can in principle respond here.
    let mut rng = Rng::new(0xd400);
    let (mut e_scores, mut c_scores, mut ood_labels) = (Vec::new(), Vec::new(), Vec::new());
    for trial in 0..500 {
        let ood = trial % 2 == 1;
        let scale = if ood { 3.0 } else { 1.0 };
        let ctx: Vec<f32> = (0..ctx_dim).map(|_| rng.gauss() * scale).collect();
        let min_energy = pool
            .iter()
            .map(|c| ebm.energy(&ctx, c))
            .fold(f32::INFINITY, f32::min);
        e_scores.push(min_energy as f64);
        let probs = softmax(&clf.predict(&ctx));
        c_scores.push(-(probs.iter().cloned().fold(f32::MIN, f32::max) as f64));
        ood_labels.push(ood);
    }

    EbmReport {
        ebm_bytes: ebm.bytes(),
        clf_bytes: clf.bytes(),
        ebm_macs_per_candidate: ebm.scorer.macs(),
        clf_macs: clf.macs(),
        pool_size,
        in_pool_ebm_acc: ebm_ok as f64 / n as f64,
        in_pool_clf_acc: clf_ok as f64 / n as f64,
        novel_ebm_acc: ebm_ok2 as f64 / n as f64,
        novel_clf_fallback_acc: clf_ok2 as f64 / n as f64,
        abstain_auroc_ebm: auroc(&ebm_scores, &labels),
        abstain_auroc_clf: auroc(&clf_scores, &labels),
        ood_ctx_auroc_ebm: auroc(&e_scores, &ood_labels),
        ood_ctx_auroc_clf: auroc(&c_scores, &ood_labels),
    }
}

// ==================================================================== tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn pc_inference_reduces_free_energy_and_recovers_sparse_latent() {
        let pc = PredictiveCoder::new(32, 16, 0.18, 7);
        let mut rng = Rng::new(8);
        let (z, _clean, noisy) = pc_sample(&pc, &mut rng, 0.15, 1.5, 0.3);
        let fe0 = pc.free_energy(&noisy, &vec![0.0; 16]);
        let (z_hat, fe1) = pc.infer(&noisy, 80);
        assert!(fe1 < fe0, "free energy must fall: {fe0} -> {fe1}");
        assert!(mse(&z_hat, &z) < mse(&vec![0.0; 16], &z));
        // More iterations must not hurt (FISTA convergence sanity).
        let (z5, _) = pc.infer(&noisy, 5);
        assert!(pc.free_energy(&noisy, &z_hat) <= pc.free_energy(&noisy, &z5) + 1e-6);
    }

    #[test]
    fn efe_beta_zero_is_greedy_and_epistemic_term_explores() {
        let mut agent = ActiveInference::new(&[0.0, 0.5], &[1.0, 0.01], 1.0, 0.0);
        assert_eq!(agent.select_efe(), agent.select_greedy());
        agent.beta = 4.0;
        // Unknown arm 0 must win on information gain despite lower mean.
        assert_eq!(agent.select_efe(), 0);
        assert!(agent.info_gain(0) > agent.info_gain(1));
        // Observing shrinks posterior variance.
        let v0 = agent.var[0];
        agent.observe(0, 0.3);
        assert!(agent.var[0] < v0);
    }

    #[test]
    fn koopman_recovers_linear_system_exactly() {
        // Pure rotation: lift contains linear observables, EDMD should
        // recover near-exact rollout.
        let step = |x: &[f32]| vec![0.9 * x[0] - 0.4 * x[1], 0.4 * x[0] + 0.9 * x[1]];
        let pairs = gen_transitions(&step, 60, 30, 1.2, 11);
        let koop = Koopman::fit(&pairs, 1e-6);
        let traj = koop.rollout(&[1.0, 0.0], 20);
        let mut x = vec![1.0, 0.0];
        for s in 0..20 {
            x = step(&x);
            assert!(
                mse(&traj[s], &x) < 1e-4,
                "step {s}: {:?} vs {:?}",
                traj[s],
                x
            );
        }
    }

    #[test]
    fn ssm_exact_discretization_matches_fine_integration() {
        let ssm = DiagonalSsm::new(8, 3, 2, 13);
        let h0 = vec![0.5f32; 8];
        let u = vec![1.0, -0.5, 0.25];
        let dt = 0.7f32;
        let exact = ssm.step_exact(&h0, &u, dt);
        // Fine Euler integration of dh/dt = -a h + B u as reference.
        let mut h = h0.clone();
        let sub = 20_000;
        for _ in 0..sub {
            let mut nh = h.clone();
            for i in 0..8 {
                let bu: f32 = (0..3).map(|j| ssm.b[i * 3 + j] * u[j]).sum();
                nh[i] += (dt / sub as f32) * (-ssm.a[i] * h[i] + bu);
            }
            h = nh;
        }
        assert!(mse(&exact, &h) < 1e-6, "exact {exact:?} vs fine {h:?}");
        // dt-blind step differs from exact when dt != 1, equals at dt = 1.
        assert!(mse(&ssm.step_discrete(&h0, &u), &ssm.step_exact(&h0, &u, 1.0)) < 1e-12);
        assert!(mse(&ssm.step_discrete(&h0, &u), &exact) > 1e-4);
    }

    #[test]
    fn rk4_beats_euler_on_pendulum() {
        let s0 = vec![1.0f32, 0.0];
        let dt = 0.4f32;
        let mut truth = s0.clone();
        for _ in 0..200 {
            truth = rk4(&pendulum_deriv, &truth, dt / 200.0);
        }
        let rk = rk4(&pendulum_deriv, &s0, dt);
        let d = pendulum_deriv(&s0);
        let eu: Vec<f32> = s0.iter().zip(&d).map(|(s, d)| s + dt * d).collect();
        assert!(mse(&rk, &truth) < mse(&eu, &truth));
    }

    #[test]
    fn ebm_energy_ranks_compatible_candidate_lowest() {
        // Hand-set scorer via training on a tiny deterministic fixture:
        // compat(ctx, cand) should peak when cand ~= ctx.
        let mut rng = Rng::new(17);
        let pool: Vec<Vec<f32>> = (0..16)
            .map(|_| (0..4).map(|_| rng.gauss()).collect())
            .collect();
        let mut data = Vec::new();
        for _ in 0..800 {
            let ctx: Vec<f32> = (0..4).map(|_| rng.gauss()).collect();
            let best = best_candidate(&ctx, &pool);
            let mut cands = vec![pool[best].clone()];
            while cands.len() < 8 {
                let j = rng.below(16);
                if j != best {
                    cands.push(pool[j].clone());
                }
            }
            data.push((ctx, cands, 0usize));
        }
        let mut ebm = Ebm::new(4, 4, 16, 18);
        ebm.train_contrastive(&data, 25, 32, 0.01, 19);
        let mut ok = 0;
        for _ in 0..100 {
            let ctx: Vec<f32> = (0..4).map(|_| rng.gauss()).collect();
            if ebm.rerank_best(&ctx, &pool) == best_candidate(&ctx, &pool) {
                ok += 1;
            }
        }
        assert!(ok > 50, "EBM rerank accuracy {ok}/100, chance ~6");
    }

    #[test]
    fn auroc_and_ridge_sanity() {
        assert!((auroc(&[0.1, 0.2, 0.8, 0.9], &[false, false, true, true]) - 1.0).abs() < 1e-9);
        assert!((auroc(&[0.9, 0.8, 0.2, 0.1], &[false, false, true, true]) - 0.0).abs() < 1e-9);
        // Ridge recovers y = 2 x0 - x1 + 0.5.
        let mut rng = Rng::new(23);
        let xs: Vec<Vec<f32>> = (0..200).map(|_| vec![rng.gauss(), rng.gauss()]).collect();
        let ys: Vec<Vec<f32>> = xs.iter().map(|x| vec![2.0 * x[0] - x[1] + 0.5]).collect();
        let (w, b) = ridge_fit(&xs, &ys, 1e-4);
        assert!(
            (w[0] - 2.0).abs() < 0.05 && (w[1] + 1.0).abs() < 0.05 && (b[0] - 0.5).abs() < 0.05
        );
    }

    #[test]
    fn matched_byte_accounting() {
        // The byte-matching claims the doc makes, pinned as tests.
        assert_eq!(
            PredictiveCoder::new(32, 16, 0.18, 1).bytes(),
            f32_bytes(32 * 16)
        );
        assert_eq!(Mlp::new(2, 20, 2, 1).params(), 102); // vs Koopman 100
        assert_eq!(Mlp::new(16, 32, 1, 1).params(), 577); // EBM scorer
        assert_eq!(Mlp::new(8, 7, 64, 1).params(), 575); // softmax head
        assert_eq!(DiagonalSsm::new(8, 3, 2, 1).params(), 8 + 24 + 16);
    }
}
