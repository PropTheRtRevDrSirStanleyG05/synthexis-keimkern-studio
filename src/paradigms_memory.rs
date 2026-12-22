//! Memory paradigms for KeimKern (spike, standalone; no crate deps).
//!
//! Stanley directive (2026-12-12): add ALL JEPA/TTT-class paradigms
//! everywhere possible, keep where they win at matched bytes, publish the
//! honest lose list. This module spikes the *memory* family:
//!
//! 1. **Titans / neural long-term memory** (Behrouz et al. 2025,
//!    arXiv:2501.00663): an MLP memory written at test time by gradient
//!    descent on an associative loss, with *surprise* (gradient magnitude /
//!    loss) gating writes, momentum carrying past surprise, and a
//!    data-dependent forgetting gate decaying weights.
//! 2. **Modern Hopfield networks** (Ramsauer et al. 2021,
//!    arXiv:2008.02217): retrieval = softmax(beta * X q) X, one step of
//!    attention over stored patterns; exponential storage capacity in d.
//! 3. **Hyperdimensional computing / VSA** (Kanerva 2009; Gayler 2003):
//!    bipolar hypervectors, bind = XOR, bundle = majority, permute =
//!    rotate. Symbolic role-filler structures in ~1 bit/dimension.
//! 4. **Reservoir computing / echo-state networks** (Jaeger 2001;
//!    Maass et al. 2002): fixed random recurrent reservoir, only a ridge
//!    readout is trained. NOTE: `src/reservoir.rs` already exists in this
//!    repo (Rule-110 cellular reservoir); this is the distinct echo-state
//!    variant for sequence/state, not a replacement.
//! 5. **Hebbian / STDP local learning** (Hebb 1949; Oja 1982; Bi & Poo
//!    1998): unsupervised local updates — Oja's rule for feature learning,
//!    spike-timing-dependent plasticity for directional sequence learning.
//!
//! KeimKern mapping: the procedural seed core (BPE, full Chimera recurrence
//! kept — State Matrix / LIV / TTT-E2E / SuLoRA / ROSA / Gated DeltaNet),
//! conductor, and seeded MLP library are untouched by these spikes. The
//! min-3-bpw / native-bpw seedification rules are likewise unchanged; they
//! do not apply to these runtime-state paradigms, but byte accounting here
//! follows the same spirit: stored payload bytes are counted explicitly,
//! and where a structure is regenerable from a seed (echo-state reservoir,
//! random projections) both accountings — seed+readout vs materialized —
//! are reported, never silently the flattering one.
//!
//! Standalone (own RNG, no crate deps) so parallel rounds can wire it into
//! lib.rs later; the example includes it via #[path]. Ablations live in
//! `examples/paradigms_memory.rs`; verdicts in `docs/paradigms-memory.md`.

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
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}
pub fn mse(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len() as f32
}

/// Ridge regression via normal equations + Gaussian elimination.
/// `x`: rows of features (bias NOT included; appended here), `y`: targets.
/// Returns weights of length features+1 (last = bias).
pub fn ridge_fit(x: &[Vec<f32>], y: &[f32], lambda: f32) -> Vec<f32> {
    let d = x[0].len() + 1;
    let mut a = vec![vec![0f64; d]; d];
    let mut b = vec![0f64; d];
    for (row, &t) in x.iter().zip(y) {
        for i in 0..d {
            let xi = if i < d - 1 { row[i] as f64 } else { 1.0 };
            b[i] += xi * t as f64;
            for j in 0..d {
                let xj = if j < d - 1 { row[j] as f64 } else { 1.0 };
                a[i][j] += xi * xj;
            }
        }
    }
    for i in 0..d - 1 {
        a[i][i] += lambda as f64;
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..d {
        let piv = (col..d)
            .max_by(|&r1, &r2| a[r1][col].abs().partial_cmp(&a[r2][col].abs()).unwrap())
            .unwrap();
        a.swap(col, piv);
        b.swap(col, piv);
        let diag = a[col][col];
        for r in 0..d {
            if r != col && diag.abs() > 1e-12 {
                let f = a[r][col] / diag;
                for c in col..d {
                    a[r][c] -= f * a[col][c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    (0..d)
        .map(|i| {
            if a[i][i].abs() > 1e-12 {
                (b[i] / a[i][i]) as f32
            } else {
                0.0
            }
        })
        .collect()
}
pub fn ridge_predict(w: &[f32], x: &[f32]) -> f32 {
    dot(&w[..x.len()], x) + w[x.len()]
}

// ---------------------------------------------------------------------------
// 1. Titans-style neural long-term memory (surprise-gated MLP memory)
// ---------------------------------------------------------------------------

/// MLP associative memory M: R^d -> R^d (tanh hidden), written online.
/// Titans update per write: S_t = eta * S_{t-1} - theta * grad L(M; k, v)
/// (momentum surprise), M_t = (1 - alpha) * M_{t-1} + S_t (forgetting).
/// Surprise gating: a pair whose current loss is far below the running
/// surprise EMA is not written at all (redundant / already memorized).
pub struct TitansMemory {
    pub d: usize,
    pub h: usize,
    pub w1: Vec<f32>, // h x d
    pub b1: Vec<f32>, // h
    pub w2: Vec<f32>, // d x h
    pub b2: Vec<f32>, // d
    pub(crate) s_w1: Vec<f32>,
    pub(crate) s_b1: Vec<f32>,
    pub(crate) s_w2: Vec<f32>,
    pub(crate) s_b2: Vec<f32>, // momentum state
    pub eta: f32,   // momentum decay
    pub theta: f32, // write learning rate
    pub alpha: f32, // forgetting gate (weight decay per write)
    pub surprise_ema: f32,
    pub gate_frac: f32,  // write only if loss > gate_frac * surprise_ema
    pub gate_floor: f32, // ...and loss > this absolute floor (memorized)
    pub writes: usize,
    pub seen: usize,
}

impl TitansMemory {
    /// Deterministic dense initialization for Tier 1 use. Values are fixed
    /// coordinate functions, not PRNG-derived basis tiles or seeded weights.
    pub fn new_dense_deterministic(d: usize, h: usize) -> Self {
        assert!(d > 0 && h > 0, "Titans dimensions must be non-zero");
        let s1 = (1.0 / d as f32).sqrt();
        let s2 = (1.0 / h as f32).sqrt();
        let w1 = (0..h * d)
            .map(|i| ((((i * 37 + 11) % 29) as f32 - 14.0) / 14.0) * s1)
            .collect();
        let w2 = (0..d * h)
            .map(|i| ((((i * 19 + 7) % 31) as f32 - 15.0) / 15.0) * s2)
            .collect();
        TitansMemory {
            d,
            h,
            w1,
            b1: vec![0.0; h],
            w2,
            b2: vec![0.0; d],
            s_w1: vec![0.0; h * d],
            s_b1: vec![0.0; h],
            s_w2: vec![0.0; d * h],
            s_b2: vec![0.0; d],
            eta: 0.9,
            theta: 0.05,
            alpha: 0.0005,
            surprise_ema: 1.0,
            gate_frac: 0.3,
            gate_floor: 0.005,
            writes: 0,
            seen: 0,
        }
    }

    pub fn new(d: usize, h: usize, rng: &mut Rng) -> Self {
        let s1 = (1.0 / d as f32).sqrt();
        let s2 = (1.0 / h as f32).sqrt();
        TitansMemory {
            d,
            h,
            w1: (0..h * d).map(|_| rng.gauss() * s1).collect(),
            b1: vec![0.0; h],
            w2: (0..d * h).map(|_| rng.gauss() * s2).collect(),
            b2: vec![0.0; d],
            s_w1: vec![0.0; h * d],
            s_b1: vec![0.0; h],
            s_w2: vec![0.0; d * h],
            s_b2: vec![0.0; d],
            eta: 0.9,
            theta: 0.05,
            alpha: 0.0005,
            surprise_ema: 1.0,
            gate_frac: 0.3,
            gate_floor: 0.005,
            writes: 0,
            seen: 0,
        }
    }
    /// Stored payload bytes (weights only; momentum is runtime state,
    /// reported separately by `state_bytes`).
    pub fn payload_bytes(&self) -> usize {
        (self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()) * 4
    }
    /// Runtime optimizer-state bytes (the four momentum buffers), separate
    /// from the serialized parameter payload returned by `payload_bytes`.
    pub fn state_bytes(&self) -> usize {
        (self.s_w1.len() + self.s_b1.len() + self.s_w2.len() + self.s_b2.len()) * 4
    }

    fn hidden(&self, k: &[f32]) -> Vec<f32> {
        (0..self.h)
            .map(|i| (dot(&self.w1[i * self.d..(i + 1) * self.d], k) + self.b1[i]).tanh())
            .collect()
    }
    pub fn read(&self, k: &[f32]) -> Vec<f32> {
        let hid = self.hidden(k);
        (0..self.d)
            .map(|i| dot(&self.w2[i * self.h..(i + 1) * self.h], &hid) + self.b2[i])
            .collect()
    }
    pub fn loss(&self, k: &[f32], v: &[f32]) -> f32 {
        mse(&self.read(k), v)
    }

    /// Present one (key, value) pair. If `gated`, low-surprise pairs are
    /// skipped. Returns true iff a write happened.
    pub fn present(&mut self, k: &[f32], v: &[f32], gated: bool) -> bool {
        self.seen += 1;
        let hid = self.hidden(k);
        let out: Vec<f32> = (0..self.d)
            .map(|i| dot(&self.w2[i * self.h..(i + 1) * self.h], &hid) + self.b2[i])
            .collect();
        let loss = mse(&out, v);
        // NB: a pure relative gate fails once everything is memorized —
        // the EMA sinks to the memorized loss and nothing looks redundant.
        // The absolute floor is what actually recognizes "already known".
        let surprising = loss > self.gate_frac * self.surprise_ema && loss > self.gate_floor;
        self.surprise_ema = 0.99 * self.surprise_ema + 0.01 * loss;
        if gated && !surprising {
            return false;
        }
        // Gradient of mean-squared error.
        let d_out: Vec<f32> = out
            .iter()
            .zip(v)
            .map(|(o, t)| 2.0 * (o - t) / self.d as f32)
            .collect();
        let mut d_hid = vec![0f32; self.h];
        for i in 0..self.d {
            for j in 0..self.h {
                d_hid[j] += d_out[i] * self.w2[i * self.h + j];
            }
        }
        for j in 0..self.h {
            d_hid[j] *= 1.0 - hid[j] * hid[j];
        }
        // Momentum surprise + forgetting, per parameter block.
        let upd = |w: &mut [f32], s: &mut [f32], grad: &[f32], eta: f32, theta: f32, alpha: f32| {
            for i in 0..w.len() {
                s[i] = eta * s[i] - theta * grad[i];
                w[i] = (1.0 - alpha) * w[i] + s[i];
            }
        };
        let mut g_w2 = vec![0f32; self.d * self.h];
        for i in 0..self.d {
            for j in 0..self.h {
                g_w2[i * self.h + j] = d_out[i] * hid[j];
            }
        }
        let mut g_w1 = vec![0f32; self.h * self.d];
        for j in 0..self.h {
            for i in 0..self.d {
                g_w1[j * self.d + i] = d_hid[j] * k[i];
            }
        }
        upd(
            &mut self.w2,
            &mut self.s_w2,
            &g_w2,
            self.eta,
            self.theta,
            self.alpha,
        );
        upd(
            &mut self.b2,
            &mut self.s_b2,
            &d_out,
            self.eta,
            self.theta,
            self.alpha,
        );
        upd(
            &mut self.w1,
            &mut self.s_w1,
            &g_w1,
            self.eta,
            self.theta,
            self.alpha,
        );
        upd(
            &mut self.b1,
            &mut self.s_b1,
            &d_hid,
            self.eta,
            self.theta,
            self.alpha,
        );
        self.writes += 1;
        true
    }
}

/// Matched-byte baseline for Titans: FIFO key-value buffer, nearest-key
/// retrieval. Exact recall inside capacity, no generalization outside it.
pub struct KvBuffer {
    pub cap_pairs: usize,
    pub pairs: Vec<(Vec<f32>, Vec<f32>)>,
}
impl KvBuffer {
    pub fn new(cap_pairs: usize) -> Self {
        KvBuffer {
            cap_pairs,
            pairs: Vec::new(),
        }
    }
    pub fn payload_bytes(&self, d: usize) -> usize {
        self.cap_pairs * 2 * d * 4
    }
    pub fn present(&mut self, k: &[f32], v: &[f32]) {
        if self.pairs.len() >= self.cap_pairs {
            self.pairs.remove(0);
        }
        self.pairs.push((k.to_vec(), v.to_vec()));
    }
    pub fn read(&self, k: &[f32]) -> Vec<f32> {
        self.pairs
            .iter()
            .min_by(|a, b| mse(&a.0, k).partial_cmp(&mse(&b.0, k)).unwrap())
            .map(|p| p.1.clone())
            .unwrap_or_else(|| vec![0.0; k.len()])
    }
}

// ---------------------------------------------------------------------------
// 2. Modern Hopfield associative memory (+ classical Hopfield, NN baselines)
// ---------------------------------------------------------------------------

/// Stored bipolar patterns; retrieval is one softmax-attention step
/// (Ramsauer et al.): xi = X softmax(beta * X^T q / d), then sign.
pub struct ModernHopfield {
    pub d: usize,
    pub patterns: Vec<Vec<f32>>, // each +-1
    pub beta: f32,
}
impl ModernHopfield {
    pub fn new(patterns: Vec<Vec<f32>>, beta: f32) -> Self {
        let d = patterns[0].len();
        ModernHopfield { d, patterns, beta }
    }
    pub fn payload_bytes(&self) -> usize {
        self.patterns.len() * self.d * 4
    }
    /// Soft retrieval (continuous), then caller may sign() it.
    pub fn retrieve_soft(&self, q: &[f32]) -> Vec<f32> {
        let scores: Vec<f32> = self
            .patterns
            .iter()
            .map(|p| self.beta * dot(p, q) / self.d as f32)
            .collect();
        let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let z: f32 = exps.iter().sum();
        let mut out = vec![0f32; self.d];
        for (p, e) in self.patterns.iter().zip(&exps) {
            let w = e / z;
            for i in 0..self.d {
                out[i] += w * p[i];
            }
        }
        out
    }
    pub fn retrieve(&self, q: &[f32]) -> Vec<f32> {
        self.retrieve_soft(q)
            .iter()
            .map(|x| if *x >= 0.0 { 1.0 } else { -1.0 })
            .collect()
    }
    /// Hard nearest-neighbor baseline over the SAME stored patterns
    /// (identical bytes; isolates softmax retrieval vs argmax).
    pub fn retrieve_nn(&self, q: &[f32]) -> Vec<f32> {
        self.patterns
            .iter()
            .max_by(|a, b| dot(a, q).partial_cmp(&dot(b, q)).unwrap())
            .unwrap()
            .clone()
    }
}

/// Classical Hopfield (1982): Hebbian weight matrix, iterated sign update.
/// Payload d*d floats — matched to modern Hopfield when N = d patterns.
pub struct ClassicalHopfield {
    pub d: usize,
    pub w: Vec<f32>, // d x d, zero diagonal
}
impl ClassicalHopfield {
    pub fn new(patterns: &[Vec<f32>]) -> Self {
        let d = patterns[0].len();
        let mut w = vec![0f32; d * d];
        for p in patterns {
            for i in 0..d {
                for j in 0..d {
                    if i != j {
                        w[i * d + j] += p[i] * p[j] / d as f32;
                    }
                }
            }
        }
        ClassicalHopfield { d, w }
    }
    pub fn payload_bytes(&self) -> usize {
        self.d * self.d * 4
    }
    pub fn retrieve(&self, q: &[f32], iters: usize) -> Vec<f32> {
        let mut s: Vec<f32> = q
            .iter()
            .map(|x| if *x >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        for _ in 0..iters {
            let next: Vec<f32> = (0..self.d)
                .map(|i| {
                    if dot(&self.w[i * self.d..(i + 1) * self.d], &s) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            if next == s {
                break;
            }
            s = next;
        }
        s
    }
}

// ---------------------------------------------------------------------------
// 3. Hyperdimensional computing / VSA (bipolar, bit-packed)
// ---------------------------------------------------------------------------

/// Bipolar hypervector packed into u64 words (1 = +1, 0 = -1).
/// Bind = XOR, bundle = per-dimension majority, permute = bit rotation.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HyperVec {
    pub dim: usize,
    pub words: Vec<u64>,
}
impl HyperVec {
    pub fn random(dim: usize, rng: &mut Rng) -> Self {
        let mut words: Vec<u64> = (0..dim.div_ceil(64)).map(|_| rng.next_u64()).collect();
        let excess = words.len() * 64 - dim;
        if excess > 0 {
            let last = words.len() - 1;
            words[last] &= u64::MAX >> excess;
        }
        HyperVec { dim, words }
    }
    pub fn payload_bytes(&self) -> usize {
        self.dim.div_ceil(8)
    }
    pub fn bind(&self, other: &HyperVec) -> HyperVec {
        HyperVec {
            dim: self.dim,
            words: self
                .words
                .iter()
                .zip(&other.words)
                .map(|(a, b)| a ^ b)
                .collect(),
        }
    }
    /// Unbind a role from a bound vector. XOR binding is self-inverse.
    pub fn unbind(&self, role: &HyperVec) -> HyperVec {
        self.bind(role)
    }
    /// Bundle (superpose) a set: majority vote per dimension, ties broken
    /// by the first vector's bit (deterministic).
    pub fn bundle(vs: &[HyperVec]) -> HyperVec {
        let dim = vs[0].dim;
        let mut counts = vec![0i32; dim];
        for v in vs {
            for i in 0..dim {
                counts[i] += if (v.words[i / 64] >> (i % 64)) & 1 == 1 {
                    1
                } else {
                    -1
                };
            }
        }
        let mut words = vec![0u64; dim.div_ceil(64)];
        for i in 0..dim {
            let bit =
                counts[i] > 0 || (counts[i] == 0 && (vs[0].words[i / 64] >> (i % 64)) & 1 == 1);
            if bit {
                words[i / 64] |= 1 << (i % 64);
            }
        }
        HyperVec { dim, words }
    }
    /// Cyclic rotation by `shift` positions (sequence encoding).
    pub fn permute(&self, shift: usize) -> HyperVec {
        let mut words = vec![0u64; self.words.len()];
        for i in 0..self.dim {
            if (self.words[i / 64] >> (i % 64)) & 1 == 1 {
                let j = (i + shift) % self.dim;
                words[j / 64] |= 1 << (j % 64);
            }
        }
        HyperVec {
            dim: self.dim,
            words,
        }
    }
    /// Normalized similarity in [-1, 1]: 1 - 2*hamming/dim.
    pub fn similarity(&self, other: &HyperVec) -> f32 {
        let ham: u32 = self
            .words
            .iter()
            .zip(&other.words)
            .map(|(a, b)| (a ^ b).count_ones())
            .sum();
        1.0 - 2.0 * ham as f32 / self.dim as f32
    }
}

/// Matched-byte float baseline for HDC: dense f32 vectors, bind =
/// elementwise product, bundle = sum, decode = max cosine. At equal bytes
/// it gets dim/32 dimensions (4 bytes per dimension vs 1 bit).
pub struct FloatVsa {
    pub dim: usize,
}
impl FloatVsa {
    pub fn random_vec(&self, rng: &mut Rng) -> Vec<f32> {
        (0..self.dim)
            .map(|_| if rng.unit() < 0.5 { -1.0 } else { 1.0 })
            .collect()
    }
    pub fn payload_bytes(&self) -> usize {
        self.dim * 4
    }
    pub fn bind(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(x, y)| x * y).collect()
    }
    pub fn bundle(vs: &[Vec<f32>]) -> Vec<f32> {
        let mut out = vec![0f32; vs[0].len()];
        for v in vs {
            for i in 0..out.len() {
                out[i] += v[i];
            }
        }
        out
    }
    pub fn similarity(a: &[f32], b: &[f32]) -> f32 {
        let (na, nb) = (norm(a), norm(b));
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot(a, b) / (na * nb)
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Echo-state reservoir (fixed random recurrence, ridge readout only)
// ---------------------------------------------------------------------------

/// Echo-state network: x_t = (1-leak) x_{t-1} + leak * tanh(W x_{t-1} +
/// w_in * u_t). W is sparse random, scaled to a target spectral radius
/// (power-iteration estimate) < 1 for the echo-state property. Only the
/// linear readout is trained. Distinct from `src/reservoir.rs` (Rule-110
/// cellular reservoir): this is the classic Jaeger ESN for sequence/state.
///
/// Byte accounting (both, always): the reservoir is regenerable from an
/// 8-byte seed, so procedural payload = seed + readout — the accounting
/// KeimKern's seed core already relies on. Materialized payload counts the
/// sparse W explicitly and is far larger; the doc reports both.
pub struct EchoState {
    pub n: usize,
    pub w: Vec<Vec<(usize, f32)>>, // sparse rows
    pub w_in: Vec<f32>,
    pub leak: f32,
    pub state: Vec<f32>,
}
impl EchoState {
    pub fn new(
        n: usize,
        density: f32,
        spectral_radius: f32,
        input_scale: f32,
        leak: f32,
        rng: &mut Rng,
    ) -> Self {
        let mut w: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
        for _ in 0..n {
            let mut row = Vec::new();
            for j in 0..n {
                if rng.unit() < density {
                    row.push((j, rng.unit() * 2.0 - 1.0));
                }
            }
            w.push(row);
        }
        // Power iteration for spectral radius estimate, then rescale.
        let mut v: Vec<f32> = (0..n).map(|_| rng.gauss()).collect();
        let mut rho = 0f32;
        for _ in 0..100 {
            let mut nv = vec![0f32; n];
            for i in 0..n {
                for &(j, wij) in &w[i] {
                    nv[i] += wij * v[j];
                }
            }
            rho = norm(&nv);
            if rho == 0.0 {
                break;
            }
            for x in nv.iter_mut() {
                *x /= rho;
            }
            v = nv;
        }
        if rho > 0.0 {
            let s = spectral_radius / rho;
            for row in w.iter_mut() {
                for e in row.iter_mut() {
                    e.1 *= s;
                }
            }
        }
        EchoState {
            n,
            w,
            w_in: (0..n)
                .map(|_| (rng.unit() * 2.0 - 1.0) * input_scale)
                .collect(),
            leak,
            state: vec![0.0; n],
        }
    }
    pub fn step(&mut self, u: f32) -> &[f32] {
        let mut next = vec![0f32; self.n];
        for i in 0..self.n {
            let mut acc = self.w_in[i] * u;
            for &(j, wij) in &self.w[i] {
                acc += wij * self.state[j];
            }
            next[i] = (1.0 - self.leak) * self.state[i] + self.leak * acc.tanh();
        }
        self.state = next;
        &self.state
    }
    pub fn reset(&mut self) {
        self.state = vec![0.0; self.n];
    }
    /// Seed (8 B) + readout (n+1 f32). The procedural accounting.
    pub fn procedural_bytes(&self) -> usize {
        8 + (self.n + 1) * 4
    }
    /// Explicit sparse W (index u16 + f32 per entry) + w_in + readout.
    pub fn materialized_bytes(&self) -> usize {
        let nnz: usize = self.w.iter().map(|r| r.len()).sum();
        nnz * 6 + self.n * 4 + (self.n + 1) * 4
    }
}

/// Feedforward random-feature baseline (no recurrence): tanh(W [u_t..u_{t-L+1}])
/// with the same feature count and ridge readout — isolates what the
/// recurrence itself buys at identical readout bytes.
pub struct RandomFeatures {
    pub n: usize,
    pub window: usize,
    pub w: Vec<Vec<f32>>, // n x window, seed-regenerable like the ESN
}
impl RandomFeatures {
    pub fn new(n: usize, window: usize, rng: &mut Rng) -> Self {
        let s = (1.0 / window as f32).sqrt();
        RandomFeatures {
            n,
            window,
            w: (0..n)
                .map(|_| (0..window).map(|_| rng.gauss() * s * 2.0).collect())
                .collect(),
        }
    }
    pub fn features(&self, hist: &[f32]) -> Vec<f32> {
        // hist: most recent last; uses last `window` values (zero-padded).
        let mut inp = vec![0f32; self.window];
        let take = hist.len().min(self.window);
        inp[self.window - take..].copy_from_slice(&hist[hist.len() - take..]);
        self.w.iter().map(|row| dot(row, &inp).tanh()).collect()
    }
    pub fn procedural_bytes(&self) -> usize {
        8 + (self.n + 1) * 4
    }
}

// ---------------------------------------------------------------------------
// 5. Hebbian / STDP local learning
// ---------------------------------------------------------------------------

/// Oja's rule (normalized Hebbian): dw = lr * y * (x - y * w), y = w.x.
/// Converges to the first principal component; with lateral decorrelation
/// (deflation against earlier units) m units span the top-m PC subspace —
/// learned online, locally, with no labels and no backprop.
pub struct OjaUnits {
    pub d: usize,
    pub w: Vec<Vec<f32>>, // m x d
}
impl OjaUnits {
    pub fn new(d: usize, m: usize, rng: &mut Rng) -> Self {
        OjaUnits {
            d,
            w: (0..m)
                .map(|_| {
                    let mut v: Vec<f32> = (0..d).map(|_| rng.gauss()).collect();
                    let n = norm(&v);
                    for x in v.iter_mut() {
                        *x /= n;
                    }
                    v
                })
                .collect(),
        }
    }
    pub fn payload_bytes(&self) -> usize {
        self.w.len() * self.d * 4
    }
    pub fn features(&self, x: &[f32]) -> Vec<f32> {
        self.w.iter().map(|row| dot(row, x)).collect()
    }
    pub fn present(&mut self, x: &[f32], lr: f32) {
        // Sequential deflation: unit i sees x with earlier units' span removed.
        let mut residual = x.to_vec();
        for i in 0..self.w.len() {
            let y = dot(&self.w[i], &residual);
            for j in 0..self.d {
                self.w[i][j] += lr * y * (residual[j] - y * self.w[i][j]);
            }
            let n = norm(&self.w[i]);
            if n > 0.0 {
                for v in self.w[i].iter_mut() {
                    *v /= n;
                }
            }
            let y2 = dot(&self.w[i], &residual);
            for j in 0..self.d {
                residual[j] -= y2 * self.w[i][j];
            }
        }
    }
}

/// Top-m principal components by power iteration + deflation (batch).
/// Same payload bytes as OjaUnits; the strong classical baseline Oja must
/// match to justify itself (its edge is online/local, not accuracy).
pub fn pca_units(data: &[Vec<f32>], m: usize, rng: &mut Rng) -> Vec<Vec<f32>> {
    let d = data[0].len();
    let mean: Vec<f32> = (0..d)
        .map(|j| data.iter().map(|r| r[j]).sum::<f32>() / data.len() as f32)
        .collect();
    let mut resid: Vec<Vec<f32>> = data
        .iter()
        .map(|r| r.iter().zip(&mean).map(|(x, mu)| x - mu).collect())
        .collect();
    let mut units = Vec::new();
    for _ in 0..m {
        let mut v: Vec<f32> = (0..d).map(|_| rng.gauss()).collect();
        for _ in 0..200 {
            let mut nv = vec![0f32; d];
            for r in &resid {
                let s = dot(r, &v);
                for j in 0..d {
                    nv[j] += s * r[j];
                }
            }
            let n = norm(&nv);
            if n == 0.0 {
                break;
            }
            for x in nv.iter_mut() {
                *x /= n;
            }
            v = nv;
        }
        for r in resid.iter_mut() {
            let s = dot(r, &v);
            for j in 0..d {
                r[j] -= s * v[j];
            }
        }
        units.push(v);
    }
    units
}

/// STDP transition learner over discrete states: pre-before-post
/// potentiates w[pre][post], post-before-pre depresses it. Learns
/// *directional* sequence structure from timing alone, no labels.
/// Symmetric Hebbian co-occurrence (same matrix bytes) cannot represent
/// direction; a supervised count matrix (same bytes) is the ceiling.
pub struct StdpTransitions {
    pub n: usize,
    pub w: Vec<Vec<f32>>, // n x n
    pub a_plus: f32,
    pub a_minus: f32,
    pub decay: f32,
}
impl StdpTransitions {
    pub fn new(n: usize) -> Self {
        StdpTransitions {
            n,
            w: vec![vec![0.0; n]; n],
            a_plus: 0.05,
            a_minus: 0.04,
            decay: 0.999,
        }
    }
    pub fn payload_bytes(&self) -> usize {
        self.n * self.n * 4
    }
    /// Observe consecutive states (pre at t, post at t+1).
    pub fn observe_pair(&mut self, pre: usize, post: usize) {
        for row in self.w.iter_mut() {
            for x in row.iter_mut() {
                *x *= self.decay;
            }
        }
        self.w[pre][post] += self.a_plus; // pre -> post: potentiate
        self.w[post][pre] -= self.a_minus; // reverse timing: depress
    }
    pub fn predict_next(&self, state: usize) -> usize {
        self.w[state]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titans_memorizes_and_gate_skips_redundant() {
        let mut rng = Rng::new(7);
        let (d, h) = (8, 16);
        let pairs: Vec<(Vec<f32>, Vec<f32>)> = (0..6)
            .map(|_| {
                (
                    (0..d).map(|_| rng.gauss() * 0.5).collect::<Vec<_>>(),
                    (0..d).map(|_| rng.gauss() * 0.5).collect::<Vec<_>>(),
                )
            })
            .collect();
        let mut mem = TitansMemory::new(d, h, &mut rng);
        let before: f32 = pairs.iter().map(|(k, v)| mem.loss(k, v)).sum();
        for _ in 0..300 {
            for (k, v) in &pairs {
                mem.present(k, v, false);
            }
        }
        let after: f32 = pairs.iter().map(|(k, v)| mem.loss(k, v)).sum();
        assert!(after < before * 0.2, "loss {before} -> {after}");
        // Now memorized: gated presentation should mostly skip.
        let w0 = mem.writes;
        for _ in 0..50 {
            for (k, v) in &pairs {
                mem.present(k, v, true);
            }
        }
        assert!(
            mem.writes - w0 < 50,
            "gate wrote {} of 300 redundant",
            mem.writes - w0
        );
    }

    #[test]
    fn hopfield_recovers_corrupted_pattern() {
        let mut rng = Rng::new(11);
        let (d, n) = (64, 32);
        let patterns: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                (0..d)
                    .map(|_| if rng.unit() < 0.5 { -1.0 } else { 1.0 })
                    .collect()
            })
            .collect();
        let modern = ModernHopfield::new(patterns.clone(), 12.0);
        let mut cue = patterns[3].clone();
        for i in 0..d {
            if rng.unit() < 0.25 {
                cue[i] = -cue[i];
            }
        }
        assert_eq!(modern.retrieve(&cue), patterns[3]);
        assert_eq!(modern.retrieve_nn(&cue), patterns[3]);
        // Classical capacity is ~0.14*d patterns; test it inside capacity
        // (at N=32, d=64 it collapses — measured in the example ablation).
        let classical = ClassicalHopfield::new(&patterns[..8]);
        let rec = classical.retrieve(&cue, 20);
        let overlap = dot(&rec, &patterns[3]) / d as f32;
        assert!(overlap > 0.8, "classical overlap {overlap}");
    }

    #[test]
    fn hdc_bind_bundle_permute() {
        let mut rng = Rng::new(13);
        let dim = 4096;
        let role = HyperVec::random(dim, &mut rng);
        let filler = HyperVec::random(dim, &mut rng);
        let other = HyperVec::random(dim, &mut rng);
        // Bind is its own inverse; unbinding recovers the filler exactly.
        let bound = role.bind(&filler);
        assert_eq!(bound.unbind(&role), filler);
        // Random vectors are near-orthogonal; bundle stays close to members.
        assert!(role.similarity(&other).abs() < 0.1);
        let bundle = HyperVec::bundle(&[bound.clone(), other.clone()]);
        assert!(bundle.similarity(&bound) > 0.3);
        // Permute is invertible and decorrelates.
        assert_eq!(filler.permute(5).permute(dim - 5), filler);
        assert!(filler.similarity(&filler.permute(5)).abs() < 0.1);
        assert_eq!(filler.payload_bytes(), 512);
    }

    #[test]
    fn hdc_seeded_bind_unbind_round_trips_across_word_boundaries() {
        for dim in [1usize, 63, 64, 65, 127, 128, 4096] {
            for seed in 0..8u64 {
                let mut rng = Rng::new(0x5eed_0000 + dim as u64 * 17 + seed);
                let role = HyperVec::random(dim, &mut rng);
                let filler = HyperVec::random(dim, &mut rng);
                assert_eq!(role.bind(&filler).unbind(&role), filler, "dim={dim}, seed={seed}");
            }
        }
    }

    #[test]
    fn hdc_role_swaps_and_orthogonal_bundle_updates_retrieve_with_distractors() {
        let mut rng = Rng::new(0x0dd0_1234);
        let dim = 4096;
        let roles: Vec<HyperVec> = (0..8).map(|_| HyperVec::random(dim, &mut rng)).collect();
        let codebook: Vec<HyperVec> = (0..64).map(|_| HyperVec::random(dim, &mut rng)).collect();
        let chosen: Vec<usize> = (0..8).collect();
        let bound: Vec<HyperVec> = roles
            .iter()
            .zip(&chosen)
            .map(|(role, &filler)| role.bind(&codebook[filler]))
            .collect();
        let top1 = |probe: &HyperVec| {
            codebook
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    probe.similarity(a).partial_cmp(&probe.similarity(b)).unwrap()
                })
                .map(|(index, _)| index)
                .unwrap()
        };

        // A one-pair product is commutative; role identity emerges from
        // retrieval against a multi-binding record, not primitive bind order.
        assert_eq!(roles[0].bind(&codebook[0]), codebook[0].bind(&roles[0]));
        for count in [4usize, 8] {
            let record = HyperVec::bundle(&bound[..count]);
            for role_index in 0..count {
                assert_eq!(
                    top1(&record.unbind(&roles[role_index])),
                    chosen[role_index],
                    "prefix={count}, role={role_index}"
                );
            }
        }

        let record = HyperVec::bundle(&bound);
        assert_eq!(top1(&record.unbind(&roles[0])), 0);
        assert_eq!(top1(&record.unbind(&roles[1])), 1);
        let mut swapped = chosen.clone();
        swapped.swap(0, 1);
        let swapped_bindings: Vec<HyperVec> = roles
            .iter()
            .zip(&swapped)
            .map(|(role, &filler)| role.bind(&codebook[filler]))
            .collect();
        let swapped_record = HyperVec::bundle(&swapped_bindings);
        assert_eq!(top1(&swapped_record.unbind(&roles[0])), 1);
        assert_eq!(top1(&swapped_record.unbind(&roles[1])), 0);
    }

    #[test]
    fn hdc_seeded_correct_and_incorrect_retrieval_matches_measured_baseline() {
        const DIM_BITS: usize = 4096;
        const CODEBOOK: usize = 256;
        const PAIRS: usize = 32;
        const TRIALS: usize = 200;
        // Test-fixture-only similarity cutoff calibrated from the measured
        // HDC positive minimum (0.07715) and absent-role maximum (0.06787).
        // This is not AgentMemory's production recall policy.
        const FIXTURE_SIMILARITY_FLOOR: f32 = 0.07;

        let (mut hdc_hits, mut float_hits) = (0usize, 0usize);
        let (mut hdc_true, mut hdc_wrong, mut hdc_margins, mut hdc_unknown) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut float_true, mut float_wrong, mut float_unknown) =
            (Vec::new(), Vec::new(), Vec::new());

        for trial in 0..TRIALS {
            let mut rng = Rng::new(7000 + 17 * trial as u64 + PAIRS as u64);
            let roles: Vec<HyperVec> = (0..PAIRS)
                .map(|_| HyperVec::random(DIM_BITS, &mut rng))
                .collect();
            let fillers: Vec<HyperVec> = (0..CODEBOOK)
                .map(|_| HyperVec::random(DIM_BITS, &mut rng))
                .collect();
            let chosen: Vec<usize> = (0..PAIRS).map(|_| rng.below(CODEBOOK)).collect();
            let bound: Vec<HyperVec> = roles
                .iter()
                .zip(&chosen)
                .map(|(role, &index)| role.bind(&fillers[index]))
                .collect();
            let record = HyperVec::bundle(&bound);

            let mut negative_rng = Rng::new(0x51a7_0000 + trial as u64);
            let absent_role = HyperVec::random(DIM_BITS, &mut negative_rng);
            let absent_probe = record.unbind(&absent_role);
            hdc_unknown.push(
                fillers
                    .iter()
                    .map(|candidate| absent_probe.similarity(candidate))
                    .fold(f32::NEG_INFINITY, f32::max),
            );

            for role_index in 0..PAIRS {
                let probe = record.unbind(&roles[role_index]);
                let scores: Vec<f32> = fillers
                    .iter()
                    .map(|candidate| probe.similarity(candidate))
                    .collect();
                let best = scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap();
                hdc_hits += usize::from(best.0 == chosen[role_index]);
                let correct = scores[chosen[role_index]];
                let incorrect = scores
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| *index != chosen[role_index])
                    .map(|(_, score)| *score)
                    .fold(f32::NEG_INFINITY, f32::max);
                hdc_true.push(correct);
                hdc_wrong.push(incorrect);
                hdc_margins.push(correct - incorrect);
            }

            // Matched-byte FloatVsa baseline; shared chosen filler indices.
            let float = FloatVsa { dim: DIM_BITS / 32 };
            let float_roles: Vec<Vec<f32>> = (0..PAIRS)
                .map(|_| float.random_vec(&mut rng))
                .collect();
            let float_fillers: Vec<Vec<f32>> = (0..CODEBOOK)
                .map(|_| float.random_vec(&mut rng))
                .collect();
            let float_bound: Vec<Vec<f32>> = float_roles
                .iter()
                .zip(&chosen)
                .map(|(role, &index)| FloatVsa::bind(role, &float_fillers[index]))
                .collect();
            let float_record = FloatVsa::bundle(&float_bound);
            let mut float_negative_rng = Rng::new(0x19a7_0000 + trial as u64);
            let absent_float_role = float.random_vec(&mut float_negative_rng);
            let absent_float_probe = FloatVsa::bind(&float_record, &absent_float_role);
            float_unknown.push(
                float_fillers
                    .iter()
                    .map(|candidate| FloatVsa::similarity(&absent_float_probe, candidate))
                    .fold(f32::NEG_INFINITY, f32::max),
            );

            for role_index in 0..PAIRS {
                let probe = FloatVsa::bind(&float_record, &float_roles[role_index]);
                let scores: Vec<f32> = float_fillers
                    .iter()
                    .map(|candidate| FloatVsa::similarity(&probe, candidate))
                    .collect();
                let best = scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap();
                float_hits += usize::from(best.0 == chosen[role_index]);
                float_true.push(scores[chosen[role_index]]);
                float_wrong.push(
                    scores
                        .iter()
                        .enumerate()
                        .filter(|(index, _)| *index != chosen[role_index])
                        .map(|(_, score)| *score)
                        .fold(f32::NEG_INFINITY, f32::max),
                );
            }
        }

        let mean = |values: &[f32]| values.iter().sum::<f32>() / values.len() as f32;
        let min = |values: &[f32]| values.iter().copied().fold(f32::INFINITY, f32::min);
        let max = |values: &[f32]| values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let query_count = (TRIALS * PAIRS) as f32;
        eprintln!(
            "Stage 3 32-pair retrieval: HDC top1={}/{} ({:.2}%), true_mean={:.5}, max_incorrect_mean={:.5}, min_margin={:.5}, absent_role_mean/max={:.5}/{:.5}; FloatVsa top1={}/{} ({:.2}%), true_mean={:.5}, max_incorrect_mean={:.5}, absent_role_mean/max={:.5}/{:.5}",
            hdc_hits, query_count as usize, 100.0 * hdc_hits as f32 / query_count,
            mean(&hdc_true), mean(&hdc_wrong), min(&hdc_margins), mean(&hdc_unknown), max(&hdc_unknown),
            float_hits, query_count as usize, 100.0 * float_hits as f32 / query_count,
            mean(&float_true), mean(&float_wrong), mean(&float_unknown), max(&float_unknown),
        );

        assert!(hdc_hits as f32 / query_count >= 0.99);
        assert!(min(&hdc_true) >= FIXTURE_SIMILARITY_FLOOR);
        assert!(max(&hdc_unknown) < FIXTURE_SIMILARITY_FLOOR);
        assert!(mean(&hdc_wrong) < 0.06);
        assert!(min(&hdc_margins) > 0.02);
        assert!(float_hits as f32 / query_count <= 0.30);
        assert!(mean(&float_wrong) > mean(&float_true));
    }

    #[test]
    fn echo_state_bounded_and_fades() {
        let mut rng = Rng::new(17);
        let mut esn = EchoState::new(64, 0.1, 0.9, 1.0, 0.7, &mut rng);
        for _ in 0..200 {
            esn.step(rng.unit());
        }
        assert!(esn.state.iter().all(|x| x.abs() <= 1.0));
        // Echo-state property: same input stream erases initial difference.
        let mut a = EchoState::new(64, 0.1, 0.9, 1.0, 0.7, &mut Rng::new(99));
        let mut b = EchoState::new(64, 0.1, 0.9, 1.0, 0.7, &mut Rng::new(99));
        b.state = vec![0.9; 64];
        let mut r2 = Rng::new(5);
        for _ in 0..300 {
            let u = r2.unit();
            a.step(u);
            b.step(u);
        }
        let diff: f32 = a
            .state
            .iter()
            .zip(&b.state)
            .map(|(x, y)| (x - y).abs())
            .sum();
        assert!(diff < 1e-3, "initial-condition diff {diff}");
    }

    #[test]
    fn oja_finds_dominant_direction() {
        let mut rng = Rng::new(19);
        let dir: Vec<f32> = {
            let v: Vec<f32> = (0..16).map(|_| rng.gauss()).collect();
            let n = norm(&v);
            v.iter().map(|x| x / n).collect()
        };
        let data: Vec<Vec<f32>> = (0..2000)
            .map(|_| {
                let s = rng.gauss() * 3.0;
                (0..16).map(|j| s * dir[j] + rng.gauss() * 0.3).collect()
            })
            .collect();
        let mut oja = OjaUnits::new(16, 1, &mut rng);
        for x in &data {
            oja.present(x, 0.01);
        }
        assert!(
            dot(&oja.w[0], &dir).abs() > 0.95,
            "cos {}",
            dot(&oja.w[0], &dir)
        );
    }

    #[test]
    fn stdp_learns_direction() {
        let mut stdp = StdpTransitions::new(4);
        // Cycle 0->1->2->3->0 ... direction must be learned, not reverse.
        for rep in 0..200 {
            let s = rep % 4;
            stdp.observe_pair(s, (s + 1) % 4);
        }
        for s in 0..4 {
            assert_eq!(stdp.predict_next(s), (s + 1) % 4);
        }
        assert!(stdp.w[0][1] > stdp.w[1][0]);
    }

    #[test]
    fn ridge_recovers_linear_map() {
        let mut rng = Rng::new(23);
        let x: Vec<Vec<f32>> = (0..200)
            .map(|_| (0..4).map(|_| rng.gauss()).collect())
            .collect();
        let y: Vec<f32> = x.iter().map(|r| 2.0 * r[0] - r[1] + 0.5).collect();
        let w = ridge_fit(&x, &y, 1e-6);
        assert!(
            (w[0] - 2.0).abs() < 0.01 && (w[1] + 1.0).abs() < 0.01 && (w[4] - 0.5).abs() < 0.01
        );
    }
}
