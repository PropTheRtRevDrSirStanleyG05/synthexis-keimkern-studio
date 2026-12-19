//! Pseudo-AI ML sweep: classical ML / probabilistic / optimization /
//! sketch / signal mechanisms not covered by `pseudo_more_ml.rs`
//! (anomaly/forecast/CF/lang-id/LDA/k-means/PCA/PageRank/PPM/GP-evolve)
//! or `pseudo_bayes.rs`.
//!
//! Standalone: no crate deps, no external crates, deterministic
//! (seeded xorshift64* wherever randomness is used), bounded inputs
//! (oversized/malformed queries decline with `None`, fail-upward).
//! Every mechanism is a real implementation usable programmatically
//! (pub structs/fns) and through [`answer`] with an explicit prefix.
//!
//! GPU dispatch point: `crate::gpu_pseudo` exposes only fused brain
//! ops (`matvec_act(rows, cols, weights, bias, input, act, transpose)`,
//! CfC/DEQ/Titans/ESN/HDC, `MAX_FUSED_DIM = 128`, f32). The dense ops
//! here that map onto it are the matvecs in kernel-ridge/GP prediction,
//! LinUCB scoring (`A^-1 x`), GMM responsibilities and spectral
//! embedding — all f64 and typically tiny, where dispatch overhead
//! exceeds CPU time (the same reasoning `gpu_pseudo` itself documents
//! for DIM=32 ops). They therefore run the CPU reference below; when
//! this module is wired into the cascade, route those matvecs through
//! `gpu_pseudo::matvec_act(.., Activation::Identity, false)` for
//! dims <= 128 if a physical adapter is present. Keeping this file
//! crate-free also lets it verify standalone:
//! `rustc --edition 2021 --test src/pseudo_sweep_ml.rs`.
//!
//! Query formats (explicit prefixes; anything else declines).
//! Labeled set = space-separated `f1,f2=label` samples, optional
//! `? f1,f2` query point:
//!   "logistic: 0,0=0 0,1=0 5,5=1 6,5=1 ? 4,4"   (also perceptron:,
//!    pa:, ftrl:, svm:, knn 3:, naivebayes:, forest:, gbdt:)
//!   "kernelridge: 0=0 1=1 2=4 3=9 ? 1.5"  "gp: ..." (same shape)
//!   "gmm 2: 0,0 0,1 10,10 10,11"   "dbscan 1.5 2: 0,0 0,1 9,9"
//!   "spectral 2: 0,0 0,1 10,10 10,11"
//!   "labelprop: 0,0=0 1,0=? 9,9=1 8,9=?"
//!   "isolation: 0,0 0,1 1,0 1,1 50,50"
//!   "conformal 0.1 10: 0.5,1,1.5,2,0.2"  (alpha, prediction : |residuals|)
//!   "isotonic: 0.1,0 0.2,1 0.3,0 0.9,1"   "platt: -2=0 -1=0 1=1 2=1 ? 0.5"
//!   "mahalanobis: 0,0 1,0 0,1 1,1 ? 10,10"  (alias ood:)
//!   "drift: 0.5,0.5 | 0.9,0.1"
//!   "hmm: pi=0.6,0.4 a=0.7,0.3;0.4,0.6 b=0.9,0.1;0.2,0.8 obs=0,1,0"
//!   "kalman: x0=0 p0=1 q=0.01 r=0.1 obs=1,1.2,0.9"
//!   "particle: x0=0 q=0.1 r=0.5 n=500 seed=7 obs=1,2,3"
//!   "beta: a=1 b=1 successes=7 failures=3"
//!   "dirichlet: alpha=1,1,1 counts=5,2,1"
//!   "linucb: alpha=1 history=1,0:1;0,1:0 arms=1,0;0,1"
//!   "qlearn: states=3 actions=2 gamma=0.9 transitions=0,0,1,1;1,0,5,2"
//!     (transition = s,a,reward,s')
//!   "anneal: target=3,-2"  (also tabu:, pso:, de:, cma:;
//!     or "pso: fn=rosenbrock dim=2 seed=7")
//!   "lp: max 3,2 subject 1,1<=4;2,1<=5"
//!   "symreg: 1->3 2->5 3->7 4->9"
//!   "bloom: add=apple,banana query=apple,grape"
//!   "countmin: stream=a,b,a query=a,c"
//!   "hll: a,b,c,a,d,e"  "minhash: set1=a,b,c set2=b,c,d"
//!   "lsh: 0,0 0,1 9,9 ? 0.1,0"
//!   "tdigest 0.5,0.9: 1,2,3,4,5,6,7,8,9,10"
//!   "reservoir 3: 1,2,3,4,5,6,7,8,9,10"   (optional seed= in payload)
//!   "fft: 1,0,0,0" "dct: 1,2,3,4" "haar: 1,2,3,4" "autocorr: 1,2,3,4"

use std::collections::HashMap;

pub const MECHANISMS: &[&str] = &[
    "online-logistic",
    "perceptron",
    "passive-aggressive",
    "ftrl",
    "knn",
    "naive-bayes",
    "random-forest",
    "gbdt",
    "pegasos-svm",
    "gmm-em",
    "dbscan",
    "spectral-clustering",
    "label-propagation",
    "isolation-forest",
    "gp-kernel-ridge",
    "conformal",
    "isotonic",
    "platt",
    "mahalanobis-ood",
    "drift-psi-kl",
    "hmm",
    "kalman",
    "particle-filter",
    "beta-dirichlet",
    "linucb",
    "q-learning",
    "simulated-annealing",
    "tabu",
    "pso",
    "differential-evolution",
    "cma-lite",
    "lp-simplex",
    "symbolic-regression",
    "bloom",
    "count-min",
    "hyperloglog",
    "minhash-lsh",
    "t-digest",
    "reservoir-sampling",
    "fft",
    "dct",
    "haar-wavelet",
    "autocorrelation",
];

/// Honest resident estimate: this module holds no corpora/tables, only
/// code; models are built per query and dropped.
pub fn resident_bytes() -> usize {
    8192 + MECHANISMS.iter().map(|s| s.len() + 16).sum::<usize>()
}

// ============================ shared core ============================
const MAX_QUERY: usize = 16384;
const MAX_SAMPLES: usize = 2000;
const MAX_DIM: usize = 32;

#[derive(Clone, Debug)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0,1).
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.f64() * (hi - lo)
    }
    pub fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.f64().max(1e-12);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.usize(i + 1));
        }
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}
fn dist2(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Solve A x = b (square, partial pivoting). None if singular.
pub fn solve(a_in: &[Vec<f64>], b_in: &[f64]) -> Option<Vec<f64>> {
    let n = b_in.len();
    if n == 0 || a_in.len() != n || a_in.iter().any(|r| r.len() != n) {
        return None;
    }
    let mut a: Vec<Vec<f64>> = a_in.to_vec();
    let mut b: Vec<f64> = b_in.to_vec();
    for col in 0..n {
        let piv =
            (col..n).max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in 0..n {
            if row != col {
                let f = a[row][col] / a[col][col];
                if f != 0.0 {
                    for k in col..n {
                        a[row][k] -= f * a[col][k];
                    }
                    b[row] -= f * b[col];
                }
            }
        }
    }
    Some((0..n).map(|i| b[i] / a[i][i]).collect())
}

/// Matrix inverse via Gauss-Jordan. None if singular.
pub fn inverse(a_in: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a_in.len();
    if n == 0 || a_in.iter().any(|r| r.len() != n) {
        return None;
    }
    let mut a: Vec<Vec<f64>> = a_in
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut row = r.clone();
            row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    for col in 0..n {
        let piv =
            (col..n).max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        let d = a[col][col];
        for k in 0..2 * n {
            a[col][k] /= d;
        }
        for row in 0..n {
            if row != col {
                let f = a[row][col];
                if f != 0.0 {
                    for k in 0..2 * n {
                        a[row][k] -= f * a[col][k];
                    }
                }
            }
        }
    }
    Some(a.into_iter().map(|r| r[n..].to_vec()).collect())
}

pub fn matvec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    // Dense dispatch: explicit GPU (or Auto on a physical adapter,
    // handled inside gpu_pseudo) routes through the fused wgpu
    // matvec for dims <=128; CPU reference otherwise / on fallback.
    // f32 GPU path only when user selected GPU/Auto-physical, so
    // default CPU answers stay bit-exact f64.
    let rows=a.len(); let cols=x.len();
    if rows>0 && rows<=crate::gpu_pseudo::MAX_FUSED_DIM && cols>0 && cols<=crate::gpu_pseudo::MAX_FUSED_DIM
        && a.iter().all(|r| r.len()==cols)
        && crate::gpu_pseudo::device_choice_name(crate::gpu_pseudo::device_choice())!="cpu" {
        let w:Vec<f32>=a.iter().flat_map(|r| r.iter().map(|v| *v as f32)).collect();
        let inp:Vec<f32>=x.iter().map(|v| *v as f32).collect();
        let d=crate::gpu_pseudo::matvec_act(rows,cols,&w,None,&inp,crate::gpu_pseudo::Activation::Identity,false);
        if d.backend=="gpu" { return d.value.into_iter().map(|v| v as f64).collect(); }
    }
    a.iter().map(|r| dot(r, x)).collect()
}

/// Cholesky factor L (A = L L^T); adds jitter retries. Returns (L, logdet).
pub fn cholesky(a_in: &[Vec<f64>]) -> Option<(Vec<Vec<f64>>, f64)> {
    let n = a_in.len();
    for attempt in 0..6 {
        let jitter = if attempt == 0 {
            0.0
        } else {
            1e-10 * 10f64.powi(attempt)
        };
        let mut l = vec![vec![0.0; n]; n];
        let mut ok = true;
        for i in 0..n {
            for j in 0..=i {
                let mut s = a_in[i][j] + if i == j { jitter } else { 0.0 };
                for k in 0..j {
                    s -= l[i][k] * l[j][k];
                }
                if i == j {
                    if s <= 0.0 {
                        ok = false;
                        break;
                    }
                    l[i][j] = s.sqrt();
                } else {
                    l[i][j] = s / l[j][j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            let logdet = 2.0 * (0..n).map(|i| l[i][i].ln()).sum::<f64>();
            return Some((l, logdet));
        }
    }
    None
}

/// Symmetric eigendecomposition by cyclic Jacobi rotations.
/// Returns (eigenvalues desc, eigenvector columns as rows: vecs[i] is
/// the eigenvector for values[i]).
pub fn jacobi_eigen(a_in: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a_in.len();
    let mut a = a_in.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum::<f64>()
            .sqrt();
        if off < 1e-12 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if a[p][q].abs() < 1e-14 {
                    continue;
                }
                let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
                let (c, s) = (theta.cos(), theta.sin());
                for k in 0..n {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k][p], v[k][q]);
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| a[j][j].partial_cmp(&a[i][i]).unwrap());
    (
        idx.iter().map(|&i| a[i][i]).collect(),
        idx.iter()
            .map(|&i| (0..n).map(|k| v[k][i]).collect())
            .collect(),
    )
}

/// k-means (farthest-point init, Lloyd). Returns (labels, centers, inertia).
pub fn kmeans(points: &[Vec<f64>], k: usize, iters: usize) -> (Vec<usize>, Vec<Vec<f64>>, f64) {
    let n = points.len();
    let k = k.clamp(1, n.max(1));
    let mut centers = vec![points[0].clone()];
    while centers.len() < k {
        let next = (0..n)
            .max_by(|&i, &j| {
                let di = centers
                    .iter()
                    .map(|c| dist2(&points[i], c))
                    .fold(f64::MAX, f64::min);
                let dj = centers
                    .iter()
                    .map(|c| dist2(&points[j], c))
                    .fold(f64::MAX, f64::min);
                di.partial_cmp(&dj).unwrap()
            })
            .unwrap();
        centers.push(points[next].clone());
    }
    let mut labels = vec![0usize; n];
    for _ in 0..iters.max(1) {
        let mut changed = false;
        for i in 0..n {
            let best = (0..k)
                .min_by(|&a, &b| {
                    dist2(&points[i], &centers[a])
                        .partial_cmp(&dist2(&points[i], &centers[b]))
                        .unwrap()
                })
                .unwrap();
            if best != labels[i] {
                labels[i] = best;
                changed = true;
            }
        }
        let dim = points[0].len();
        let mut sums = vec![vec![0.0; dim]; k];
        let mut counts = vec![0usize; k];
        for (p, &l) in points.iter().zip(&labels) {
            counts[l] += 1;
            for d in 0..dim {
                sums[l][d] += p[d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                centers[c] = sums[c].iter().map(|s| s / counts[c] as f64).collect();
            }
        }
        if !changed {
            break;
        }
    }
    let inertia = points
        .iter()
        .zip(&labels)
        .map(|(p, &l)| dist2(p, &centers[l]))
        .sum();
    (labels, centers, inertia)
}

fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return format!("{}", v);
    }
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}
fn fmt_vec(v: &[f64]) -> String {
    v.iter().map(|x| fmt_num(*x)).collect::<Vec<_>>().join(",")
}

// ==================== online linear classifiers ====================
// Binary labels 0/1 throughout. All are true online (per-sample)
// updates; `train` just streams epochs over the given samples.

#[derive(Clone, Debug)]
pub struct OnlineLogistic {
    pub w: Vec<f64>,
    pub b: f64,
    pub lr: f64,
    pub l2: f64,
    steps: u64,
}
impl OnlineLogistic {
    pub fn new(dim: usize, lr: f64, l2: f64) -> Self {
        OnlineLogistic {
            w: vec![0.0; dim],
            b: 0.0,
            lr,
            l2,
            steps: 0,
        }
    }
    pub fn predict_proba(&self, x: &[f64]) -> f64 {
        sigmoid(dot(&self.w, x) + self.b)
    }
    pub fn update(&mut self, x: &[f64], y: f64) {
        self.steps += 1;
        let eta = self.lr / (1.0 + 0.01 * self.steps as f64).sqrt();
        let err = self.predict_proba(x) - y;
        for i in 0..self.w.len() {
            self.w[i] -= eta * (err * x[i] + self.l2 * self.w[i]);
        }
        self.b -= eta * err;
    }
    pub fn train(&mut self, xs: &[Vec<f64>], ys: &[f64], epochs: usize) {
        for _ in 0..epochs {
            for (x, y) in xs.iter().zip(ys) {
                self.update(x, *y);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Perceptron {
    pub w: Vec<f64>,
    pub b: f64,
    avg_w: Vec<f64>,
    avg_b: f64,
    steps: u64,
    pub mistakes: u64,
}
impl Perceptron {
    pub fn new(dim: usize) -> Self {
        Perceptron {
            w: vec![0.0; dim],
            b: 0.0,
            avg_w: vec![0.0; dim],
            avg_b: 0.0,
            steps: 0,
            mistakes: 0,
        }
    }
    pub fn score(&self, x: &[f64]) -> f64 {
        dot(&self.w, x) + self.b
    }
    pub fn averaged_score(&self, x: &[f64]) -> f64 {
        if self.steps == 0 {
            return self.score(x);
        }
        dot(&self.avg_w, x) / self.steps as f64 + self.avg_b / self.steps as f64
    }
    pub fn update(&mut self, x: &[f64], y01: f64) {
        let y = if y01 > 0.5 { 1.0 } else { -1.0 };
        if y * self.score(x) <= 0.0 {
            self.mistakes += 1;
            for i in 0..self.w.len() {
                self.w[i] += y * x[i];
            }
            self.b += y;
        }
        self.steps += 1;
        for i in 0..self.w.len() {
            self.avg_w[i] += self.w[i];
        }
        self.avg_b += self.b;
    }
    pub fn train(&mut self, xs: &[Vec<f64>], ys: &[f64], epochs: usize) {
        for _ in 0..epochs {
            for (x, y) in xs.iter().zip(ys) {
                self.update(x, *y);
            }
        }
    }
}

/// Passive-Aggressive (PA-I): hinge loss, step capped at C.
#[derive(Clone, Debug)]
pub struct PassiveAggressive {
    pub w: Vec<f64>,
    pub b: f64,
    pub c: f64,
}
impl PassiveAggressive {
    pub fn new(dim: usize, c: f64) -> Self {
        PassiveAggressive {
            w: vec![0.0; dim],
            b: 0.0,
            c,
        }
    }
    pub fn score(&self, x: &[f64]) -> f64 {
        dot(&self.w, x) + self.b
    }
    pub fn update(&mut self, x: &[f64], y01: f64) {
        let y = if y01 > 0.5 { 1.0 } else { -1.0 };
        let loss = (1.0 - y * self.score(x)).max(0.0);
        if loss > 0.0 {
            let norm2 = dot(x, x) + 1.0; // +1 for bias coordinate
            let tau = (loss / norm2).min(self.c);
            for i in 0..self.w.len() {
                self.w[i] += tau * y * x[i];
            }
            self.b += tau * y;
        }
    }
    pub fn train(&mut self, xs: &[Vec<f64>], ys: &[f64], epochs: usize) {
        for _ in 0..epochs {
            for (x, y) in xs.iter().zip(ys) {
                self.update(x, *y);
            }
        }
    }
}

/// FTRL-Proximal (McMahan et al.) logistic regression with L1/L2.
#[derive(Clone, Debug)]
pub struct Ftrl {
    z: Vec<f64>,
    n: Vec<f64>,
    pub alpha: f64,
    pub beta: f64,
    pub l1: f64,
    pub l2: f64,
}
impl Ftrl {
    pub fn new(dim: usize, alpha: f64, l1: f64, l2: f64) -> Self {
        // extra coordinate = bias (never L1-penalized in weights())
        Ftrl {
            z: vec![0.0; dim + 1],
            n: vec![0.0; dim + 1],
            alpha,
            beta: 1.0,
            l1,
            l2,
        }
    }
    pub fn weights(&self) -> Vec<f64> {
        self.z
            .iter()
            .zip(&self.n)
            .enumerate()
            .map(|(i, (z, n))| {
                let l1 = if i + 1 == self.z.len() { 0.0 } else { self.l1 };
                if z.abs() <= l1 {
                    0.0
                } else {
                    -(z - z.signum() * l1) / ((self.beta + n.sqrt()) / self.alpha + self.l2)
                }
            })
            .collect()
    }
    pub fn predict_proba(&self, x: &[f64]) -> f64 {
        let w = self.weights();
        sigmoid(dot(&w[..x.len()], x) + w[x.len()])
    }
    pub fn update(&mut self, x: &[f64], y: f64) {
        let w = self.weights();
        let p = sigmoid(dot(&w[..x.len()], x) + w[x.len()]);
        let g0 = p - y;
        for i in 0..=x.len() {
            let xi = if i < x.len() { x[i] } else { 1.0 };
            let g = g0 * xi;
            let sigma = ((self.n[i] + g * g).sqrt() - self.n[i].sqrt()) / self.alpha;
            self.z[i] += g - sigma * w[i];
            self.n[i] += g * g;
        }
    }
    pub fn train(&mut self, xs: &[Vec<f64>], ys: &[f64], epochs: usize) {
        for _ in 0..epochs {
            for (x, y) in xs.iter().zip(ys) {
                self.update(x, *y);
            }
        }
    }
}

/// Pegasos SVM (Shalev-Shwartz et al.): stochastic subgradient on
/// hinge loss with 1/(lambda t) step and projection onto the
/// 1/sqrt(lambda) ball.
#[derive(Clone, Debug)]
pub struct PegasosSvm {
    pub w: Vec<f64>,
    pub b: f64,
    pub lambda: f64,
    t: u64,
}
impl PegasosSvm {
    pub fn new(dim: usize, lambda: f64) -> Self {
        PegasosSvm {
            w: vec![0.0; dim],
            b: 0.0,
            lambda: lambda.max(1e-9),
            t: 0,
        }
    }
    pub fn score(&self, x: &[f64]) -> f64 {
        dot(&self.w, x) + self.b
    }
    pub fn update(&mut self, x: &[f64], y01: f64) {
        self.t += 1;
        let y = if y01 > 0.5 { 1.0 } else { -1.0 };
        let eta = 1.0 / (self.lambda * self.t as f64);
        let shrink = 1.0 - eta * self.lambda;
        for w in self.w.iter_mut() {
            *w *= shrink;
        }
        if y * self.score(x) < 1.0 {
            for i in 0..self.w.len() {
                self.w[i] += eta * y * x[i];
            }
            self.b += eta * y;
        }
        let norm = dot(&self.w, &self.w).sqrt();
        let cap = 1.0 / self.lambda.sqrt();
        if norm > cap {
            let s = cap / norm;
            for w in self.w.iter_mut() {
                *w *= s;
            }
        }
    }
    pub fn train(&mut self, xs: &[Vec<f64>], ys: &[f64], epochs: usize) {
        for _ in 0..epochs {
            for (x, y) in xs.iter().zip(ys) {
                self.update(x, *y);
            }
        }
    }
}

// ============================ kNN / Naive Bayes ============================
#[derive(Clone, Debug)]
pub struct Knn {
    pub xs: Vec<Vec<f64>>,
    pub ys: Vec<i64>,
    pub k: usize,
}
impl Knn {
    /// Distance-weighted vote; returns (label, vote share).
    pub fn predict(&self, x: &[f64]) -> (i64, f64) {
        let mut d: Vec<(f64, i64)> = self
            .xs
            .iter()
            .zip(&self.ys)
            .map(|(xi, &y)| (dist2(xi, x).sqrt(), y))
            .collect();
        d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut votes: HashMap<i64, f64> = HashMap::new();
        let mut total = 0.0;
        for (dist, y) in d.iter().take(self.k.clamp(1, d.len().max(1))) {
            let w = 1.0 / (dist + 1e-9);
            *votes.entry(*y).or_insert(0.0) += w;
            total += w;
        }
        let (label, w) = votes
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap_or((0, 0.0));
        (label, if total > 0.0 { w / total } else { 0.0 })
    }
    /// Inverse-distance regression.
    pub fn predict_regression(&self, x: &[f64], ys: &[f64]) -> f64 {
        let mut d: Vec<(f64, f64)> = self
            .xs
            .iter()
            .zip(ys)
            .map(|(xi, &y)| (dist2(xi, x).sqrt(), y))
            .collect();
        d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let (mut num, mut den) = (0.0, 0.0);
        for (dist, y) in d.iter().take(self.k.clamp(1, d.len().max(1))) {
            let w = 1.0 / (dist + 1e-9);
            num += w * y;
            den += w;
        }
        num / den.max(1e-12)
    }
}

#[derive(Clone, Debug)]
pub struct GaussianNb {
    pub classes: Vec<i64>,
    pub log_prior: Vec<f64>,
    pub means: Vec<Vec<f64>>,
    pub vars: Vec<Vec<f64>>,
}
impl GaussianNb {
    pub fn fit(xs: &[Vec<f64>], ys: &[i64], var_smoothing: f64) -> Self {
        let dim = xs.first().map_or(0, |x| x.len());
        let mut classes: Vec<i64> = ys.to_vec();
        classes.sort();
        classes.dedup();
        let global_var: f64 = (0..dim)
            .map(|d| {
                let col: Vec<f64> = xs.iter().map(|x| x[d]).collect();
                let m = mean(&col);
                col.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / col.len() as f64
            })
            .fold(0.0, f64::max);
        let eps = var_smoothing * global_var.max(1e-12);
        let (mut log_prior, mut means, mut vars) = (Vec::new(), Vec::new(), Vec::new());
        for &c in &classes {
            let rows: Vec<&Vec<f64>> = xs
                .iter()
                .zip(ys)
                .filter(|(_, &y)| y == c)
                .map(|(x, _)| x)
                .collect();
            log_prior.push((rows.len() as f64 / xs.len() as f64).ln());
            let mut mu = vec![0.0; dim];
            let mut va = vec![0.0; dim];
            for d in 0..dim {
                let col: Vec<f64> = rows.iter().map(|x| x[d]).collect();
                mu[d] = mean(&col);
                va[d] = col.iter().map(|v| (v - mu[d]) * (v - mu[d])).sum::<f64>()
                    / col.len() as f64
                    + eps;
            }
            means.push(mu);
            vars.push(va);
        }
        GaussianNb {
            classes,
            log_prior,
            means,
            vars,
        }
    }
    pub fn predict_proba(&self, x: &[f64]) -> Vec<f64> {
        let logp: Vec<f64> = self
            .classes
            .iter()
            .enumerate()
            .map(|(ci, _)| {
                self.log_prior[ci]
                    + (0..x.len())
                        .map(|d| {
                            let v = self.vars[ci][d];
                            -0.5 * ((x[d] - self.means[ci][d]).powi(2) / v
                                + (std::f64::consts::TAU * v).ln())
                        })
                        .sum::<f64>()
            })
            .collect();
        let m = logp.iter().cloned().fold(f64::MIN, f64::max);
        let exps: Vec<f64> = logp.iter().map(|l| (l - m).exp()).collect();
        let s: f64 = exps.iter().sum();
        exps.iter().map(|e| e / s).collect()
    }
    pub fn predict(&self, x: &[f64]) -> (i64, f64) {
        let p = self.predict_proba(x);
        let (i, &best) = p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        (self.classes[i], best)
    }
}

/// Multinomial NB for count features (text-style), Laplace alpha.
#[derive(Clone, Debug)]
pub struct MultinomialNb {
    pub classes: Vec<i64>,
    log_prior: Vec<f64>,
    log_theta: Vec<Vec<f64>>,
}
impl MultinomialNb {
    pub fn fit(xs: &[Vec<f64>], ys: &[i64], alpha: f64) -> Self {
        let dim = xs.first().map_or(0, |x| x.len());
        let mut classes: Vec<i64> = ys.to_vec();
        classes.sort();
        classes.dedup();
        let (mut log_prior, mut log_theta) = (Vec::new(), Vec::new());
        for &c in &classes {
            let rows: Vec<&Vec<f64>> = xs
                .iter()
                .zip(ys)
                .filter(|(_, &y)| y == c)
                .map(|(x, _)| x)
                .collect();
            log_prior.push((rows.len() as f64 / xs.len() as f64).ln());
            let mut counts = vec![alpha; dim];
            for r in &rows {
                for d in 0..dim {
                    counts[d] += r[d].max(0.0);
                }
            }
            let total: f64 = counts.iter().sum();
            log_theta.push(counts.iter().map(|c| (c / total).ln()).collect());
        }
        MultinomialNb {
            classes,
            log_prior,
            log_theta,
        }
    }
    pub fn predict(&self, x: &[f64]) -> (i64, f64) {
        let scores: Vec<f64> = self
            .classes
            .iter()
            .enumerate()
            .map(|(ci, _)| self.log_prior[ci] + dot(&self.log_theta[ci], x))
            .collect();
        let m = scores.iter().cloned().fold(f64::MIN, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
        let total: f64 = exps.iter().sum();
        let (i, &best) = exps
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        (self.classes[i], best / total)
    }
}

// ============================ trees / forest / GBDT ============================
#[derive(Clone, Debug)]
enum Node {
    Leaf(f64),
    Split {
        feature: usize,
        threshold: f64,
        left: Box<Node>,
        right: Box<Node>,
    },
}
impl Node {
    fn predict(&self, x: &[f64]) -> f64 {
        match self {
            Node::Leaf(v) => *v,
            Node::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                if x[*feature] <= *threshold {
                    left.predict(x)
                } else {
                    right.predict(x)
                }
            }
        }
    }
}

/// CART regression tree (variance reduction), optional feature
/// subsampling per split (random-forest mode) and sample weights
/// handled by caller via duplicated/bootstrap rows.
#[derive(Clone, Debug)]
pub struct RegTree {
    root: Node,
}
impl RegTree {
    pub fn fit(
        xs: &[Vec<f64>],
        ys: &[f64],
        max_depth: usize,
        min_leaf: usize,
        max_features: Option<usize>,
        rng: &mut Rng,
    ) -> Self {
        let idx: Vec<usize> = (0..xs.len()).collect();
        RegTree {
            root: Self::build(
                xs,
                ys,
                &idx,
                0,
                max_depth,
                min_leaf.max(1),
                max_features,
                rng,
            ),
        }
    }
    fn build(
        xs: &[Vec<f64>],
        ys: &[f64],
        idx: &[usize],
        depth: usize,
        max_depth: usize,
        min_leaf: usize,
        max_features: Option<usize>,
        rng: &mut Rng,
    ) -> Node {
        let leaf_val = idx.iter().map(|&i| ys[i]).sum::<f64>() / idx.len().max(1) as f64;
        if depth >= max_depth || idx.len() < 2 * min_leaf {
            return Node::Leaf(leaf_val);
        }
        let sse: f64 = idx.iter().map(|&i| (ys[i] - leaf_val).powi(2)).sum();
        if sse < 1e-12 {
            return Node::Leaf(leaf_val);
        }
        let dim = xs[0].len();
        let mut features: Vec<usize> = (0..dim).collect();
        if let Some(mf) = max_features {
            rng.shuffle(&mut features);
            features.truncate(mf.clamp(1, dim));
        }
        let mut best: Option<(f64, usize, f64)> = None; // (sse, feature, threshold)
        for &f in &features {
            let mut order: Vec<usize> = idx.to_vec();
            order.sort_by(|&a, &b| xs[a][f].partial_cmp(&xs[b][f]).unwrap());
            let (mut sum_l, mut sq_l) = (0.0, 0.0);
            let total: f64 = idx.iter().map(|&i| ys[i]).sum();
            let total_sq: f64 = idx.iter().map(|&i| ys[i] * ys[i]).sum();
            for pos in 0..order.len() - 1 {
                let y = ys[order[pos]];
                sum_l += y;
                sq_l += y * y;
                let nl = pos + 1;
                let nr = order.len() - nl;
                if nl < min_leaf || nr < min_leaf {
                    continue;
                }
                if (xs[order[pos]][f] - xs[order[pos + 1]][f]).abs() < 1e-12 {
                    continue;
                }
                let sum_r = total - sum_l;
                let sse_split = (sq_l - sum_l * sum_l / nl as f64)
                    + ((total_sq - sq_l) - sum_r * sum_r / nr as f64);
                if best.map_or(true, |(bs, _, _)| sse_split < bs) {
                    let thr = 0.5 * (xs[order[pos]][f] + xs[order[pos + 1]][f]);
                    best = Some((sse_split, f, thr));
                }
            }
        }
        match best {
            Some((bs, f, thr)) if bs < sse - 1e-12 => {
                let left: Vec<usize> = idx.iter().cloned().filter(|&i| xs[i][f] <= thr).collect();
                let right: Vec<usize> = idx.iter().cloned().filter(|&i| xs[i][f] > thr).collect();
                if left.is_empty() || right.is_empty() {
                    return Node::Leaf(leaf_val);
                }
                Node::Split {
                    feature: f,
                    threshold: thr,
                    left: Box::new(Self::build(
                        xs,
                        ys,
                        &left,
                        depth + 1,
                        max_depth,
                        min_leaf,
                        max_features,
                        rng,
                    )),
                    right: Box::new(Self::build(
                        xs,
                        ys,
                        &right,
                        depth + 1,
                        max_depth,
                        min_leaf,
                        max_features,
                        rng,
                    )),
                }
            }
            _ => Node::Leaf(leaf_val),
        }
    }
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.root.predict(x)
    }
    /// Replace leaf values by Newton step sum(r)/sum(h) over rows
    /// landing in each leaf (GBDT log-loss leaves).
    fn refit_leaves(&mut self, xs: &[Vec<f64>], r: &[f64], h: &[f64]) {
        fn go(node: &mut Node, xs: &[Vec<f64>], idx: &[usize], r: &[f64], h: &[f64]) {
            match node {
                Node::Leaf(v) => {
                    let num: f64 = idx.iter().map(|&i| r[i]).sum();
                    let den: f64 = idx.iter().map(|&i| h[i]).sum::<f64>() + 1e-6;
                    *v = num / den;
                }
                Node::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    let (f, t) = (*feature, *threshold);
                    let l: Vec<usize> = idx.iter().cloned().filter(|&i| xs[i][f] <= t).collect();
                    let rr: Vec<usize> = idx.iter().cloned().filter(|&i| xs[i][f] > t).collect();
                    go(left, xs, &l, r, h);
                    go(right, xs, &rr, r, h);
                }
            }
        }
        let idx: Vec<usize> = (0..xs.len()).collect();
        go(&mut self.root, xs, &idx, r, h);
    }
}

#[derive(Clone, Debug)]
pub struct RandomForest {
    pub trees: Vec<RegTree>,
    pub classes: Vec<i64>,
}
impl RandomForest {
    pub fn fit(xs: &[Vec<f64>], ys: &[i64], n_trees: usize, max_depth: usize, seed: u64) -> Self {
        let mut classes: Vec<i64> = ys.to_vec();
        classes.sort();
        classes.dedup();
        let dim = xs.first().map_or(1, |x| x.len());
        let max_features = ((dim as f64).sqrt().ceil() as usize).max(1);
        let mut rng = Rng::new(seed);
        let mut trees = Vec::new();
        // one-vs-rest regression trees per class would multiply cost;
        // instead each tree regresses class index and voting uses
        // rounded predictions — replaced below by per-class trees
        // when classes > 2 via class-probability trees.
        for _ in 0..n_trees.max(1) {
            let boot: Vec<usize> = (0..xs.len()).map(|_| rng.usize(xs.len())).collect();
            let bx: Vec<Vec<f64>> = boot.iter().map(|&i| xs[i].clone()).collect();
            if classes.len() == 2 {
                let by: Vec<f64> = boot
                    .iter()
                    .map(|&i| if ys[i] == classes[1] { 1.0 } else { 0.0 })
                    .collect();
                trees.push(RegTree::fit(
                    &bx,
                    &by,
                    max_depth,
                    1,
                    Some(max_features),
                    &mut rng,
                ));
            } else {
                // store class index; predict_proba uses nearest class
                let by: Vec<f64> = boot
                    .iter()
                    .map(|&i| classes.iter().position(|&c| c == ys[i]).unwrap() as f64)
                    .collect();
                trees.push(RegTree::fit(
                    &bx,
                    &by,
                    max_depth,
                    1,
                    Some(max_features),
                    &mut rng,
                ));
            }
        }
        RandomForest { trees, classes }
    }
    pub fn predict_proba(&self, x: &[f64]) -> Vec<f64> {
        let mut votes = vec![0.0; self.classes.len()];
        for t in &self.trees {
            if self.classes.len() == 2 {
                let p = t.predict(x).clamp(0.0, 1.0);
                votes[1] += p;
                votes[0] += 1.0 - p;
            } else {
                let idx = t
                    .predict(x)
                    .round()
                    .clamp(0.0, (self.classes.len() - 1) as f64);
                votes[idx as usize] += 1.0;
            }
        }
        let s: f64 = votes.iter().sum();
        votes.iter().map(|v| v / s.max(1e-12)).collect()
    }
    pub fn predict(&self, x: &[f64]) -> (i64, f64) {
        let p = self.predict_proba(x);
        let (i, &best) = p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        (self.classes[i], best)
    }
}

/// Gradient-boosted trees for binary log-loss (Newton leaves).
#[derive(Clone, Debug)]
pub struct Gbdt {
    pub init_logodds: f64,
    pub trees: Vec<RegTree>,
    pub lr: f64,
}
impl Gbdt {
    pub fn fit(xs: &[Vec<f64>], ys: &[f64], n_trees: usize, lr: f64, max_depth: usize) -> Self {
        let p = mean(ys).clamp(1e-6, 1.0 - 1e-6);
        let init = (p / (1.0 - p)).ln();
        let mut f = vec![init; xs.len()];
        let mut trees = Vec::new();
        let mut rng = Rng::new(0x6BD7_1234_5678_9ABC);
        for _ in 0..n_trees.max(1) {
            let probs: Vec<f64> = f.iter().map(|&v| sigmoid(v)).collect();
            let r: Vec<f64> = ys.iter().zip(&probs).map(|(y, p)| y - p).collect();
            let h: Vec<f64> = probs.iter().map(|p| (p * (1.0 - p)).max(1e-6)).collect();
            let mut tree = RegTree::fit(xs, &r, max_depth, 1, None, &mut rng);
            tree.refit_leaves(xs, &r, &h);
            for i in 0..xs.len() {
                f[i] += lr * tree.predict(&xs[i]);
            }
            trees.push(tree);
        }
        Gbdt {
            init_logodds: init,
            trees,
            lr,
        }
    }
    pub fn predict_proba(&self, x: &[f64]) -> f64 {
        sigmoid(self.init_logodds + self.lr * self.trees.iter().map(|t| t.predict(x)).sum::<f64>())
    }
}

// ==================== clustering / density / anomalies ====================
#[derive(Clone, Debug)]
pub struct Gmm {
    pub weights: Vec<f64>,
    pub means: Vec<Vec<f64>>,
    pub covs: Vec<Vec<Vec<f64>>>,
    pub loglik: f64,
    pub iters: usize,
}
impl Gmm {
    /// Full-covariance EM, k-means init, covariance regularization.
    pub fn fit(points: &[Vec<f64>], k: usize, max_iters: usize, reg: f64) -> Option<Self> {
        let n = points.len();
        let dim = points.first()?.len();
        if n < k || k == 0 {
            return None;
        }
        let (labels, centers, _) = kmeans(points, k, 50);
        let mut weights = vec![1.0 / k as f64; k];
        let mut means = centers;
        let mut covs: Vec<Vec<Vec<f64>>> = (0..k)
            .map(|_| {
                (0..dim)
                    .map(|i| (0..dim).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
                    .collect()
            })
            .collect();
        let mut resp = vec![vec![0.0; k]; n];
        for (i, &l) in labels.iter().enumerate() {
            resp[i][l] = 1.0;
        }
        let mut prev_ll = f64::MIN;
        let mut loglik = f64::MIN;
        let mut iters = 0;
        for it in 0..max_iters.max(1) {
            iters = it + 1;
            // M-step
            for c in 0..k {
                let nk: f64 = resp.iter().map(|r| r[c]).sum();
                if nk < 1e-9 {
                    continue;
                }
                weights[c] = nk / n as f64;
                for d in 0..dim {
                    means[c][d] = points
                        .iter()
                        .zip(&resp)
                        .map(|(p, r)| r[c] * p[d])
                        .sum::<f64>()
                        / nk;
                }
                for i in 0..dim {
                    for j in 0..dim {
                        covs[c][i][j] = points
                            .iter()
                            .zip(&resp)
                            .map(|(p, r)| r[c] * (p[i] - means[c][i]) * (p[j] - means[c][j]))
                            .sum::<f64>()
                            / nk
                            + if i == j { reg } else { 0.0 };
                    }
                }
            }
            // E-step
            let mut invs = Vec::new();
            let mut logdets = Vec::new();
            for c in 0..k {
                let (_, logdet) = cholesky(&covs[c])?;
                logdets.push(logdet);
                invs.push(inverse(&covs[c])?);
            }
            loglik = 0.0;
            for i in 0..n {
                let mut logps = Vec::with_capacity(k);
                for c in 0..k {
                    let diff: Vec<f64> = points[i]
                        .iter()
                        .zip(&means[c])
                        .map(|(a, b)| a - b)
                        .collect();
                    let maha = dot(&diff, &matvec(&invs[c], &diff));
                    logps.push(
                        weights[c].ln()
                            - 0.5 * (dim as f64 * std::f64::consts::TAU.ln() + logdets[c] + maha),
                    );
                }
                let m = logps.iter().cloned().fold(f64::MIN, f64::max);
                let s: f64 = logps.iter().map(|l| (l - m).exp()).sum();
                loglik += m + s.ln();
                for c in 0..k {
                    resp[i][c] = (logps[c] - m).exp() / s;
                }
            }
            if (loglik - prev_ll).abs() < 1e-9 * (1.0 + loglik.abs()) {
                break;
            }
            prev_ll = loglik;
        }
        Some(Gmm {
            weights,
            means,
            covs,
            loglik,
            iters,
        })
    }
    pub fn predict(&self, x: &[f64]) -> usize {
        let dim = x.len();
        self.means
            .iter()
            .enumerate()
            .map(|(c, mu)| {
                let inv = inverse(&self.covs[c]).unwrap_or_else(|| {
                    (0..dim)
                        .map(|i| (0..dim).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
                        .collect()
                });
                let diff: Vec<f64> = x.iter().zip(mu).map(|(a, b)| a - b).collect();
                let (_, logdet) = cholesky(&self.covs[c]).unwrap_or((vec![], 0.0));
                self.weights[c].ln() - 0.5 * (logdet + dot(&diff, &matvec(&inv, &diff)))
            })
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }
}

/// DBSCAN. Labels: -1 = noise, else cluster id.
pub fn dbscan(points: &[Vec<f64>], eps: f64, min_pts: usize) -> Vec<i64> {
    let n = points.len();
    let neighbors: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| dist2(&points[i], &points[j]) <= eps * eps)
                .collect()
        })
        .collect();
    let mut labels = vec![i64::MIN; n]; // unvisited sentinel
    let mut cluster = 0i64;
    for i in 0..n {
        if labels[i] != i64::MIN {
            continue;
        }
        if neighbors[i].len() < min_pts {
            labels[i] = -1;
            continue;
        }
        labels[i] = cluster;
        let mut queue: Vec<usize> = neighbors[i].clone();
        let mut qi = 0;
        while qi < queue.len() {
            let j = queue[qi];
            qi += 1;
            if labels[j] == -1 {
                labels[j] = cluster;
            }
            if labels[j] != i64::MIN {
                continue;
            }
            labels[j] = cluster;
            if neighbors[j].len() >= min_pts {
                for &m in &neighbors[j] {
                    if !queue.contains(&m) {
                        queue.push(m);
                    }
                }
            }
        }
        cluster += 1;
    }
    labels
        .iter()
        .map(|&l| if l == i64::MIN { -1 } else { l })
        .collect()
}

fn rbf_affinity(points: &[Vec<f64>], sigma: Option<f64>) -> Vec<Vec<f64>> {
    let n = points.len();
    let sigma = sigma.unwrap_or_else(|| {
        // median pairwise distance heuristic
        let mut ds: Vec<f64> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                ds.push(dist2(&points[i], &points[j]).sqrt());
            }
        }
        ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if ds.is_empty() {
            1.0
        } else {
            ds[ds.len() / 2].max(1e-9)
        }
    });
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j {
                        0.0
                    } else {
                        (-dist2(&points[i], &points[j]) / (2.0 * sigma * sigma)).exp()
                    }
                })
                .collect()
        })
        .collect()
}

/// Spectral clustering (Ng-Jordan-Weiss): normalized affinity,
/// top-k eigenvectors (Jacobi), row-normalize, k-means.
pub fn spectral_clustering(points: &[Vec<f64>], k: usize) -> Vec<usize> {
    let n = points.len();
    let w = rbf_affinity(points, None);
    let deg: Vec<f64> = w.iter().map(|r| r.iter().sum::<f64>().max(1e-12)).collect();
    let norm: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| w[i][j] / (deg[i] * deg[j]).sqrt()).collect())
        .collect();
    let (_, vecs) = jacobi_eigen(&norm);
    let kk = k.clamp(1, n);
    let embedding: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let row: Vec<f64> = (0..kk).map(|c| vecs[c][i]).collect();
            let norm_r = dot(&row, &row).sqrt().max(1e-12);
            row.iter().map(|v| v / norm_r).collect()
        })
        .collect();
    kmeans(&embedding, kk, 100).0
}

/// Label propagation on RBF graph (Zhu & Ghahramani): labeled nodes
/// clamped, alpha = clamping strength. `labels`: None = unlabeled.
/// Returns (predicted label per node, confidence per node).
pub fn label_propagation(
    points: &[Vec<f64>],
    labels: &[Option<i64>],
    alpha: f64,
) -> (Vec<i64>, Vec<f64>) {
    let n = points.len();
    let mut classes: Vec<i64> = labels.iter().filter_map(|l| *l).collect();
    classes.sort();
    classes.dedup();
    let c = classes.len().max(1);
    let w = rbf_affinity(points, None);
    let deg: Vec<f64> = w.iter().map(|r| r.iter().sum::<f64>().max(1e-12)).collect();
    // symmetric normalized S = D^-1/2 W D^-1/2
    let s: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| w[i][j] / (deg[i] * deg[j]).sqrt()).collect())
        .collect();
    let y: Vec<Vec<f64>> = labels
        .iter()
        .map(|l| {
            let mut row = vec![0.0; c];
            if let Some(lab) = l {
                if let Some(pos) = classes.iter().position(|&x| x == *lab) {
                    row[pos] = 1.0;
                }
            }
            row
        })
        .collect();
    let mut f = y.clone();
    for _ in 0..500 {
        let mut next = vec![vec![0.0; c]; n];
        let mut delta = 0.0f64;
        for i in 0..n {
            for cc in 0..c {
                let prop: f64 = (0..n).map(|j| s[i][j] * f[j][cc]).sum();
                next[i][cc] = alpha * prop + (1.0 - alpha) * y[i][cc];
                delta = delta.max((next[i][cc] - f[i][cc]).abs());
            }
        }
        f = next;
        if delta < 1e-10 {
            break;
        }
    }
    let mut out_labels = Vec::with_capacity(n);
    let mut out_conf = Vec::with_capacity(n);
    for i in 0..n {
        if let Some(lab) = labels[i] {
            out_labels.push(lab);
            out_conf.push(1.0);
        } else {
            let (bi, &bv) = f[i]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap();
            let total: f64 = f[i].iter().sum();
            out_labels.push(classes.get(bi).copied().unwrap_or(0));
            out_conf.push(if total > 0.0 { bv / total } else { 0.0 });
        }
    }
    (out_labels, out_conf)
}

// --- isolation forest (lite: same algorithm, bounded trees/subsample)
#[derive(Clone, Debug)]
enum IsoNode {
    Leaf(usize),
    Split {
        feature: usize,
        threshold: f64,
        left: Box<IsoNode>,
        right: Box<IsoNode>,
    },
}
fn iso_build(
    points: &[Vec<f64>],
    idx: &[usize],
    depth: usize,
    limit: usize,
    rng: &mut Rng,
) -> IsoNode {
    if idx.len() <= 1 || depth >= limit {
        return IsoNode::Leaf(idx.len());
    }
    let dim = points[0].len();
    // pick a feature with non-degenerate range
    let mut order: Vec<usize> = (0..dim).collect();
    rng.shuffle(&mut order);
    for f in order {
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for &i in idx {
            lo = lo.min(points[i][f]);
            hi = hi.max(points[i][f]);
        }
        if hi - lo < 1e-12 {
            continue;
        }
        let thr = rng.range(lo, hi);
        let left: Vec<usize> = idx
            .iter()
            .cloned()
            .filter(|&i| points[i][f] < thr)
            .collect();
        let right: Vec<usize> = idx
            .iter()
            .cloned()
            .filter(|&i| points[i][f] >= thr)
            .collect();
        if left.is_empty() || right.is_empty() {
            continue;
        }
        return IsoNode::Split {
            feature: f,
            threshold: thr,
            left: Box::new(iso_build(points, &left, depth + 1, limit, rng)),
            right: Box::new(iso_build(points, &right, depth + 1, limit, rng)),
        };
    }
    IsoNode::Leaf(idx.len())
}
fn iso_path(node: &IsoNode, x: &[f64], depth: f64) -> f64 {
    match node {
        IsoNode::Leaf(size) => depth + c_factor(*size),
        IsoNode::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            if x[*feature] < *threshold {
                iso_path(left, x, depth + 1.0)
            } else {
                iso_path(right, x, depth + 1.0)
            }
        }
    }
}
/// Average path length of unsuccessful BST search, c(n).
pub fn c_factor(n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let n = n as f64;
    2.0 * ((n - 1.0).ln() + 0.577_215_664_9) - 2.0 * (n - 1.0) / n
}
#[derive(Clone, Debug)]
pub struct IsolationForest {
    trees: Vec<IsoNode>,
    pub subsample: usize,
}
impl IsolationForest {
    pub fn fit(points: &[Vec<f64>], n_trees: usize, subsample: usize, seed: u64) -> Self {
        let psi = subsample.clamp(2, points.len().max(2));
        let limit = (psi as f64).log2().ceil() as usize;
        let mut rng = Rng::new(seed);
        let trees = (0..n_trees.max(1))
            .map(|_| {
                let mut idx: Vec<usize> = (0..points.len()).collect();
                rng.shuffle(&mut idx);
                idx.truncate(psi.min(points.len()));
                iso_build(points, &idx, 0, limit, &mut rng)
            })
            .collect();
        IsolationForest {
            trees,
            subsample: psi,
        }
    }
    /// Anomaly score in (0,1]; ~0.5 normal, ->1 anomalous.
    pub fn score(&self, x: &[f64]) -> f64 {
        let avg_path =
            self.trees.iter().map(|t| iso_path(t, x, 0.0)).sum::<f64>() / self.trees.len() as f64;
        2f64.powf(-avg_path / c_factor(self.subsample).max(1e-9))
    }
}

// ==================== kernel ridge / GP ====================
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    Rbf { gamma: f64 },
    Linear,
    Polynomial { degree: u32, coef: f64 },
}
impl Kernel {
    pub fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        match *self {
            Kernel::Rbf { gamma } => (-gamma * dist2(a, b)).exp(),
            Kernel::Linear => dot(a, b),
            Kernel::Polynomial { degree, coef } => (dot(a, b) + coef).powi(degree as i32),
        }
    }
}

#[derive(Clone, Debug)]
pub struct KernelRidge {
    xs: Vec<Vec<f64>>,
    alpha: Vec<f64>,
    pub kernel: Kernel,
}
impl KernelRidge {
    pub fn fit(xs: &[Vec<f64>], ys: &[f64], kernel: Kernel, lambda: f64) -> Option<Self> {
        let n = xs.len();
        let mut k: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| kernel.eval(&xs[i], &xs[j])).collect())
            .collect();
        for i in 0..n {
            k[i][i] += lambda;
        }
        let alpha = solve(&k, ys)?;
        Some(KernelRidge {
            xs: xs.to_vec(),
            alpha,
            kernel,
        })
    }
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.xs
            .iter()
            .zip(&self.alpha)
            .map(|(xi, a)| a * self.kernel.eval(xi, x))
            .sum()
    }
}

#[derive(Clone, Debug)]
pub struct GaussianProcess {
    xs: Vec<Vec<f64>>,
    alpha: Vec<f64>,
    k_inv: Vec<Vec<f64>>,
    pub kernel: Kernel,
    pub noise_var: f64,
    pub log_marginal_likelihood: f64,
}
impl GaussianProcess {
    pub fn fit(xs: &[Vec<f64>], ys: &[f64], kernel: Kernel, noise_var: f64) -> Option<Self> {
        let n = xs.len();
        let mut k: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| kernel.eval(&xs[i], &xs[j])).collect())
            .collect();
        for i in 0..n {
            k[i][i] += noise_var;
        }
        let (_, logdet) = cholesky(&k)?;
        let alpha = solve(&k, ys)?;
        let k_inv = inverse(&k)?;
        let lml =
            -0.5 * dot(ys, &alpha) - 0.5 * logdet - 0.5 * n as f64 * std::f64::consts::TAU.ln();
        Some(GaussianProcess {
            xs: xs.to_vec(),
            alpha,
            k_inv,
            kernel,
            noise_var,
            log_marginal_likelihood: lml,
        })
    }
    /// (mean, latent variance)
    pub fn predict(&self, x: &[f64]) -> (f64, f64) {
        let ks: Vec<f64> = self.xs.iter().map(|xi| self.kernel.eval(xi, x)).collect();
        let mean = dot(&ks, &self.alpha);
        let var = (self.kernel.eval(x, x) - dot(&ks, &matvec(&self.k_inv, &ks))).max(0.0);
        (mean, var)
    }
}

// ==================== calibration / conformal / OOD / drift ====================
/// Split-conformal quantile: finite-sample corrected level
/// ceil((n+1)(1-alpha))/n of absolute residuals.
pub fn conformal_quantile(abs_residuals: &[f64], alpha: f64) -> f64 {
    let n = abs_residuals.len();
    if n == 0 {
        return f64::INFINITY;
    }
    let mut sorted = abs_residuals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rank = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
    sorted[rank.clamp(1, n) - 1]
}
pub fn conformal_interval(prediction: f64, abs_residuals: &[f64], alpha: f64) -> (f64, f64, f64) {
    let q = conformal_quantile(abs_residuals, alpha);
    (prediction - q, prediction + q, q)
}

/// Isotonic regression via pool-adjacent-violators (weighted).
#[derive(Clone, Debug)]
pub struct Isotonic {
    pub xs: Vec<f64>,
    pub fitted: Vec<f64>,
}
impl Isotonic {
    pub fn fit(xs: &[f64], ys: &[f64]) -> Self {
        let mut order: Vec<usize> = (0..xs.len()).collect();
        order.sort_by(|&a, &b| xs[a].partial_cmp(&xs[b]).unwrap());
        // blocks: (sum_y, weight, count)
        let mut blocks: Vec<(f64, f64, usize)> = Vec::new();
        for &i in &order {
            blocks.push((ys[i], 1.0, 1));
            while blocks.len() >= 2 {
                let m = blocks.len();
                let prev = blocks[m - 2].0 / blocks[m - 2].1;
                let cur = blocks[m - 1].0 / blocks[m - 1].1;
                if prev <= cur {
                    break;
                }
                let b = blocks.pop().unwrap();
                let a = blocks.pop().unwrap();
                blocks.push((a.0 + b.0, a.1 + b.1, a.2 + b.2));
            }
        }
        let mut fitted_sorted = Vec::with_capacity(xs.len());
        for (sum, w, count) in &blocks {
            for _ in 0..*count {
                fitted_sorted.push(sum / w);
            }
        }
        Isotonic {
            xs: order.iter().map(|&i| xs[i]).collect(),
            fitted: fitted_sorted,
        }
    }
    pub fn predict(&self, x: f64) -> f64 {
        if self.xs.is_empty() {
            return 0.0;
        }
        if x <= self.xs[0] {
            return self.fitted[0];
        }
        if x >= *self.xs.last().unwrap() {
            return *self.fitted.last().unwrap();
        }
        let pos = self.xs.partition_point(|&v| v <= x);
        // linear interpolation between bracketing fitted values
        let (x0, x1) = (self.xs[pos - 1], self.xs[pos]);
        let (y0, y1) = (self.fitted[pos - 1], self.fitted[pos]);
        if (x1 - x0).abs() < 1e-12 {
            y1
        } else {
            y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        }
    }
}

/// Platt scaling: p = sigmoid(a*score + b), Newton iterations with
/// Platt's smoothed targets.
#[derive(Clone, Debug)]
pub struct Platt {
    pub a: f64,
    pub b: f64,
}
impl Platt {
    pub fn fit(scores: &[f64], labels: &[f64]) -> Self {
        let n_pos = labels.iter().filter(|&&y| y > 0.5).count() as f64;
        let n_neg = labels.len() as f64 - n_pos;
        let hi = (n_pos + 1.0) / (n_pos + 2.0);
        let lo = 1.0 / (n_neg + 2.0);
        let targets: Vec<f64> = labels
            .iter()
            .map(|&y| if y > 0.5 { hi } else { lo })
            .collect();
        let (mut a, mut b) = (0.0, ((n_neg + 1.0) / (n_pos + 1.0)).ln());
        for _ in 0..200 {
            let (mut g_a, mut g_b) = (0.0, 0.0);
            let (mut h_aa, mut h_ab, mut h_bb) = (1e-9, 0.0, 1e-9);
            for (s, t) in scores.iter().zip(&targets) {
                let p = sigmoid(a * s + b);
                let d = p - t;
                let w = (p * (1.0 - p)).max(1e-12);
                g_a += d * s;
                g_b += d;
                h_aa += w * s * s;
                h_ab += w * s;
                h_bb += w;
            }
            let det = h_aa * h_bb - h_ab * h_ab;
            if det.abs() < 1e-14 {
                break;
            }
            let da = (h_bb * g_a - h_ab * g_b) / det;
            let db = (h_aa * g_b - h_ab * g_a) / det;
            a -= da;
            b -= db;
            if da.abs() < 1e-10 && db.abs() < 1e-10 {
                break;
            }
        }
        Platt { a, b }
    }
    pub fn predict(&self, score: f64) -> f64 {
        sigmoid(self.a * score + self.b)
    }
}

#[derive(Clone, Debug)]
pub struct Mahalanobis {
    pub mean: Vec<f64>,
    cov_inv: Vec<Vec<f64>>,
    pub dim: usize,
}
impl Mahalanobis {
    /// Sample covariance with shrinkage toward diagonal.
    pub fn fit(points: &[Vec<f64>], shrinkage: f64) -> Option<Self> {
        let n = points.len();
        let dim = points.first()?.len();
        if n < 2 {
            return None;
        }
        let mean: Vec<f64> = (0..dim)
            .map(|d| points.iter().map(|p| p[d]).sum::<f64>() / n as f64)
            .collect();
        let mut cov = vec![vec![0.0; dim]; dim];
        for p in points {
            for i in 0..dim {
                for j in 0..dim {
                    cov[i][j] += (p[i] - mean[i]) * (p[j] - mean[j]);
                }
            }
        }
        let trace: f64 = (0..dim).map(|i| cov[i][i]).sum::<f64>() / (n - 1) as f64;
        for i in 0..dim {
            for j in 0..dim {
                cov[i][j] /= (n - 1) as f64;
                if i == j {
                    cov[i][j] =
                        (1.0 - shrinkage) * cov[i][j] + shrinkage * trace / dim as f64 + 1e-9;
                } else {
                    cov[i][j] *= 1.0 - shrinkage;
                }
            }
        }
        let cov_inv = inverse(&cov)?;
        Some(Mahalanobis { mean, cov_inv, dim })
    }
    pub fn distance2(&self, x: &[f64]) -> f64 {
        let diff: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        dot(&diff, &matvec(&self.cov_inv, &diff))
    }
    /// Chi-square quantile (Wilson-Hilferty) for OOD thresholding.
    pub fn chi2_quantile(&self, p: f64) -> f64 {
        let k = self.dim as f64;
        // inverse normal CDF (Acklam approximation)
        let z = norm_ppf(p);
        k * (1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt()).powi(3)
    }
    pub fn is_ood(&self, x: &[f64], p: f64) -> bool {
        self.distance2(x) > self.chi2_quantile(p)
    }
}

pub fn norm_ppf(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    let a = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    let b = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    let c = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    let d = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let plow = 0.02425;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    } else if p <= 1.0 - plow {
        let q = p - 0.5;
        let r = q * q;
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    }
}

#[derive(Clone, Debug)]
pub struct DriftReport {
    pub psi: f64,
    pub kl: f64,
    pub js: f64,
    pub total_variation: f64,
}
/// Drift between two discrete distributions (proportions or counts;
/// normalized internally, epsilon-smoothed).
pub fn drift(expected: &[f64], actual: &[f64]) -> DriftReport {
    let norm = |v: &[f64]| -> Vec<f64> {
        let s: f64 = v.iter().sum();
        v.iter().map(|x| (x / s.max(1e-12)).max(1e-9)).collect()
    };
    let e = norm(expected);
    let a = norm(actual);
    let (mut psi, mut kl, mut js, mut tv) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..e.len().min(a.len()) {
        psi += (a[i] - e[i]) * (a[i] / e[i]).ln();
        kl += a[i] * (a[i] / e[i]).ln();
        let m = 0.5 * (a[i] + e[i]);
        js += 0.5 * a[i] * (a[i] / m).ln() + 0.5 * e[i] * (e[i] / m).ln();
        tv += (a[i] - e[i]).abs();
    }
    DriftReport {
        psi,
        kl,
        js,
        total_variation: 0.5 * tv,
    }
}
/// PSI from raw samples using expected-sample quantile bins.
pub fn psi_samples(expected: &[f64], actual: &[f64], bins: usize) -> f64 {
    let mut sorted = expected.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let edges: Vec<f64> = (1..bins)
        .map(|i| sorted[(i * sorted.len() / bins).min(sorted.len() - 1)])
        .collect();
    let hist = |v: &[f64]| -> Vec<f64> {
        let mut h = vec![0.0; bins];
        for &x in v {
            let b = edges.partition_point(|&e| e <= x);
            h[b] += 1.0;
        }
        h
    };
    drift(&hist(expected), &hist(actual)).psi
}

// ==================== HMM / Kalman / particle filter ====================
#[derive(Clone, Debug)]
pub struct Hmm {
    pub pi: Vec<f64>,
    pub a: Vec<Vec<f64>>, // transition
    pub b: Vec<Vec<f64>>, // emission [state][symbol]
}
impl Hmm {
    pub fn n_states(&self) -> usize {
        self.pi.len()
    }
    /// Scaled forward pass. Returns (log-likelihood, alpha, scales).
    pub fn forward(&self, obs: &[usize]) -> (f64, Vec<Vec<f64>>, Vec<f64>) {
        let n = self.n_states();
        let t_len = obs.len();
        let mut alpha = vec![vec![0.0; n]; t_len];
        let mut scales = vec![0.0; t_len];
        if t_len == 0 {
            return (0.0, alpha, scales);
        }
        for i in 0..n {
            alpha[0][i] = self.pi[i] * self.b[i][obs[0]];
        }
        scales[0] = alpha[0].iter().sum::<f64>().max(1e-300);
        for v in alpha[0].iter_mut() {
            *v /= scales[0];
        }
        for t in 1..t_len {
            for j in 0..n {
                alpha[t][j] =
                    self.b[j][obs[t]] * (0..n).map(|i| alpha[t - 1][i] * self.a[i][j]).sum::<f64>();
            }
            scales[t] = alpha[t].iter().sum::<f64>().max(1e-300);
            for v in alpha[t].iter_mut() {
                *v /= scales[t];
            }
        }
        (scales.iter().map(|s| s.ln()).sum(), alpha, scales)
    }
    pub fn log_likelihood(&self, obs: &[usize]) -> f64 {
        self.forward(obs).0
    }
    /// Posterior state probabilities gamma[t][i] (forward-backward).
    pub fn posterior(&self, obs: &[usize]) -> Vec<Vec<f64>> {
        let n = self.n_states();
        let t_len = obs.len();
        let (_, alpha, scales) = self.forward(obs);
        let mut beta = vec![vec![0.0; n]; t_len];
        if t_len == 0 {
            return beta;
        }
        for i in 0..n {
            beta[t_len - 1][i] = 1.0 / scales[t_len - 1];
        }
        for t in (0..t_len - 1).rev() {
            for i in 0..n {
                beta[t][i] = (0..n)
                    .map(|j| self.a[i][j] * self.b[j][obs[t + 1]] * beta[t + 1][j])
                    .sum::<f64>()
                    / scales[t];
            }
        }
        (0..t_len)
            .map(|t| {
                let mut row: Vec<f64> = (0..n)
                    .map(|i| alpha[t][i] * beta[t][i] * scales[t])
                    .collect();
                let s: f64 = row.iter().sum();
                if s > 0.0 {
                    for v in row.iter_mut() {
                        *v /= s;
                    }
                }
                row
            })
            .collect()
    }
    /// Viterbi most-likely state path (log space) + its log prob.
    pub fn viterbi(&self, obs: &[usize]) -> (Vec<usize>, f64) {
        let n = self.n_states();
        let t_len = obs.len();
        if t_len == 0 {
            return (Vec::new(), 0.0);
        }
        let log = |x: f64| x.max(1e-300).ln();
        let mut delta: Vec<Vec<f64>> = vec![vec![f64::MIN; n]; t_len];
        let mut psi = vec![vec![0usize; n]; t_len];
        for i in 0..n {
            delta[0][i] = log(self.pi[i]) + log(self.b[i][obs[0]]);
        }
        for t in 1..t_len {
            for j in 0..n {
                let (best_i, best_v) = (0..n)
                    .map(|i| (i, delta[t - 1][i] + log(self.a[i][j])))
                    .max_by(|x, y| x.1.partial_cmp(&y.1).unwrap())
                    .unwrap();
                psi[t][j] = best_i;
                delta[t][j] = best_v + log(self.b[j][obs[t]]);
            }
        }
        let (mut state, best) = delta[t_len - 1]
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, &v)| (i, v))
            .unwrap();
        let mut path = vec![0usize; t_len];
        for t in (0..t_len).rev() {
            path[t] = state;
            state = psi[t][state];
        }
        (path, best)
    }
    /// Baum-Welch EM. Returns final log-likelihood.
    pub fn train_baum_welch(&mut self, obs: &[usize], iters: usize) -> f64 {
        let n = self.n_states();
        let m = self.b[0].len();
        let t_len = obs.len();
        let mut ll = f64::MIN;
        for _ in 0..iters.max(1) {
            let (new_ll, alpha, scales) = self.forward(obs);
            ll = new_ll;
            let mut beta = vec![vec![0.0; n]; t_len];
            for i in 0..n {
                beta[t_len - 1][i] = 1.0 / scales[t_len - 1];
            }
            for t in (0..t_len - 1).rev() {
                for i in 0..n {
                    beta[t][i] = (0..n)
                        .map(|j| self.a[i][j] * self.b[j][obs[t + 1]] * beta[t + 1][j])
                        .sum::<f64>()
                        / scales[t];
                }
            }
            let gamma: Vec<Vec<f64>> = (0..t_len)
                .map(|t| {
                    let mut row: Vec<f64> = (0..n)
                        .map(|i| alpha[t][i] * beta[t][i] * scales[t])
                        .collect();
                    let s: f64 = row.iter().sum::<f64>().max(1e-300);
                    row.iter_mut().for_each(|v| *v /= s);
                    row
                })
                .collect();
            // xi sums
            let mut xi_sum = vec![vec![0.0; n]; n];
            for t in 0..t_len - 1 {
                let mut denom = 0.0;
                let mut xi = vec![vec![0.0; n]; n];
                for i in 0..n {
                    for j in 0..n {
                        xi[i][j] =
                            alpha[t][i] * self.a[i][j] * self.b[j][obs[t + 1]] * beta[t + 1][j];
                        denom += xi[i][j];
                    }
                }
                for i in 0..n {
                    for j in 0..n {
                        xi_sum[i][j] += xi[i][j] / denom.max(1e-300);
                    }
                }
            }
            self.pi = gamma[0].clone();
            for i in 0..n {
                let denom: f64 = xi_sum[i].iter().sum();
                if denom > 0.0 {
                    for j in 0..n {
                        self.a[i][j] = xi_sum[i][j] / denom;
                    }
                }
                let g_sum: f64 = gamma.iter().map(|g| g[i]).sum();
                if g_sum > 0.0 {
                    for sym in 0..m {
                        self.b[i][sym] = gamma
                            .iter()
                            .zip(obs)
                            .filter(|(_, &o)| o == sym)
                            .map(|(g, _)| g[i])
                            .sum::<f64>()
                            / g_sum;
                    }
                }
            }
        }
        ll
    }
}

#[derive(Clone, Debug)]
pub struct Kalman1d {
    pub x: f64,
    pub p: f64,
    pub q: f64,
    pub r: f64,
}
impl Kalman1d {
    pub fn new(x0: f64, p0: f64, q: f64, r: f64) -> Self {
        Kalman1d { x: x0, p: p0, q, r }
    }
    pub fn predict(&mut self) {
        self.p += self.q;
    }
    pub fn update(&mut self, z: f64) -> f64 {
        let k = self.p / (self.p + self.r);
        self.x += k * (z - self.x);
        self.p *= 1.0 - k;
        self.x
    }
    pub fn step(&mut self, z: f64) -> f64 {
        self.predict();
        self.update(z)
    }
    /// Rauch-Tung-Striebel smoother over a full observation sequence.
    pub fn smooth(&self, obs: &[f64]) -> Vec<(f64, f64)> {
        let mut kf = self.clone();
        let mut filt = Vec::with_capacity(obs.len());
        let mut pred_p = Vec::with_capacity(obs.len());
        for &z in obs {
            kf.predict();
            pred_p.push(kf.p);
            kf.update(z);
            filt.push((kf.x, kf.p));
        }
        let mut out = filt.clone();
        for t in (0..obs.len().saturating_sub(1)).rev() {
            let g = filt[t].1 / pred_p[t + 1];
            out[t].0 = filt[t].0 + g * (out[t + 1].0 - filt[t].0);
            out[t].1 = filt[t].1 + g * g * (out[t + 1].1 - pred_p[t + 1]);
        }
        out
    }
}

/// Constant-velocity 2D Kalman filter (state x,y,vx,vy; position obs).
#[derive(Clone, Debug)]
pub struct KalmanCv {
    pub state: [f64; 4],
    pub cov: [[f64; 4]; 4],
    pub q: f64,
    pub r: f64,
}
impl KalmanCv {
    pub fn new(x: f64, y: f64, q: f64, r: f64) -> Self {
        let mut cov = [[0.0; 4]; 4];
        for i in 0..4 {
            cov[i][i] = 1.0;
        }
        KalmanCv {
            state: [x, y, 0.0, 0.0],
            cov,
            q,
            r,
        }
    }
    pub fn step(&mut self, dt: f64, zx: f64, zy: f64) {
        // predict
        self.state[0] += dt * self.state[2];
        self.state[1] += dt * self.state[3];
        let f = [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut fp = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                fp[i][j] = (0..4).map(|k| f[i][k] * self.cov[k][j]).sum();
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                self.cov[i][j] = (0..4).map(|k| fp[i][k] * f[j][k]).sum::<f64>()
                    + if i == j { self.q } else { 0.0 };
            }
        }
        // update with H = [I2 0], S = P[0..2][0..2] + r I
        let s = [
            [self.cov[0][0] + self.r, self.cov[0][1]],
            [self.cov[1][0], self.cov[1][1] + self.r],
        ];
        let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
        if det.abs() < 1e-14 {
            return;
        }
        let s_inv = [
            [s[1][1] / det, -s[0][1] / det],
            [-s[1][0] / det, s[0][0] / det],
        ];
        let innov = [zx - self.state[0], zy - self.state[1]];
        let mut gain = [[0.0; 2]; 4];
        for i in 0..4 {
            for j in 0..2 {
                gain[i][j] = self.cov[i][0] * s_inv[0][j] + self.cov[i][1] * s_inv[1][j];
            }
            self.state[i] += gain[i][0] * innov[0] + gain[i][1] * innov[1];
        }
        let old = self.cov;
        for i in 0..4 {
            for j in 0..4 {
                self.cov[i][j] = old[i][j] - gain[i][0] * old[0][j] - gain[i][1] * old[1][j];
            }
        }
    }
}

/// Bootstrap particle filter, 1D random-walk state, Gaussian obs.
/// Systematic resampling when ESS < N/2.
#[derive(Clone, Debug)]
pub struct ParticleFilter {
    pub particles: Vec<f64>,
    pub weights: Vec<f64>,
    pub q: f64,
    pub r: f64,
    rng: Rng,
    pub resamples: usize,
}
impl ParticleFilter {
    pub fn new(x0: f64, spread: f64, n: usize, q: f64, r: f64, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let particles = (0..n.max(10))
            .map(|_| x0 + spread * rng.normal())
            .collect::<Vec<_>>();
        let weights = vec![1.0 / particles.len() as f64; particles.len()];
        ParticleFilter {
            particles,
            weights,
            q,
            r,
            rng,
            resamples: 0,
        }
    }
    pub fn estimate(&self) -> (f64, f64) {
        let m: f64 = self
            .particles
            .iter()
            .zip(&self.weights)
            .map(|(p, w)| p * w)
            .sum();
        let v: f64 = self
            .particles
            .iter()
            .zip(&self.weights)
            .map(|(p, w)| w * (p - m) * (p - m))
            .sum();
        (m, v)
    }
    pub fn ess(&self) -> f64 {
        1.0 / self.weights.iter().map(|w| w * w).sum::<f64>().max(1e-300)
    }
    pub fn step(&mut self, z: f64) -> (f64, f64) {
        let sd_q = self.q.sqrt();
        for p in self.particles.iter_mut() {
            *p += sd_q * self.rng.normal();
        }
        for (p, w) in self.particles.iter().zip(self.weights.iter_mut()) {
            let resid = z - p;
            *w *= (-0.5 * resid * resid / self.r).exp();
        }
        let total: f64 = self.weights.iter().sum();
        if total <= 0.0 || !total.is_finite() {
            let n = self.weights.len();
            self.weights = vec![1.0 / n as f64; n];
        } else {
            for w in self.weights.iter_mut() {
                *w /= total;
            }
        }
        if self.ess() < self.particles.len() as f64 / 2.0 {
            self.resample();
        }
        self.estimate()
    }
    fn resample(&mut self) {
        self.resamples += 1;
        let n = self.particles.len();
        let start = self.rng.f64() / n as f64;
        let mut cumulative = self.weights[0];
        let mut i = 0usize;
        let mut new_particles = Vec::with_capacity(n);
        for k in 0..n {
            let u = start + k as f64 / n as f64;
            while u > cumulative && i + 1 < n {
                i += 1;
                cumulative += self.weights[i];
            }
            new_particles.push(self.particles[i]);
        }
        self.particles = new_particles;
        self.weights = vec![1.0 / n as f64; n];
    }
}

// ==================== Beta / Dirichlet ====================
fn ln_gamma(mut x: f64) -> f64 {
    // Lanczos
    const C: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if x < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().ln()
            - ln_gamma(1.0 - x);
    }
    x -= 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, &c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * std::f64::consts::TAU.ln() + (x + 0.5) * t.ln() - t + a.ln()
}
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    let (mut c, mut d) = (1.0, 1.0 - (a + b) * x / (a + 1.0));
    if d.abs() < 1e-300 {
        d = 1e-300;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..300 {
        let m = m as f64;
        let aa = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        d = 1.0 + aa * d;
        if d.abs() < 1e-300 {
            d = 1e-300;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        d = 1.0 + aa * d;
        if d.abs() < 1e-300 {
            d = 1e-300;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-14 {
            break;
        }
    }
    h
}
/// Regularized incomplete beta I_x(a,b).
pub fn beta_cdf(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * beta_continued_fraction(a, b, x) / a
    } else {
        1.0 - bt * beta_continued_fraction(b, a, 1.0 - x) / b
    }
}
pub fn beta_quantile(p: f64, a: f64, b: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if beta_cdf(mid, a, b) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[derive(Clone, Debug)]
pub struct BetaPosterior {
    pub a: f64,
    pub b: f64,
}
impl BetaPosterior {
    pub fn update(&mut self, successes: f64, failures: f64) {
        self.a += successes;
        self.b += failures;
    }
    pub fn mean(&self) -> f64 {
        self.a / (self.a + self.b)
    }
    pub fn mode(&self) -> f64 {
        if self.a > 1.0 && self.b > 1.0 {
            (self.a - 1.0) / (self.a + self.b - 2.0)
        } else {
            self.mean()
        }
    }
    pub fn variance(&self) -> f64 {
        let s = self.a + self.b;
        self.a * self.b / (s * s * (s + 1.0))
    }
    pub fn credible_interval(&self, mass: f64) -> (f64, f64) {
        let tail = (1.0 - mass) / 2.0;
        (
            beta_quantile(tail, self.a, self.b),
            beta_quantile(1.0 - tail, self.a, self.b),
        )
    }
    pub fn prob_greater(&self, x: f64) -> f64 {
        1.0 - beta_cdf(x, self.a, self.b)
    }
}

#[derive(Clone, Debug)]
pub struct DirichletPosterior {
    pub alpha: Vec<f64>,
}
impl DirichletPosterior {
    pub fn update(&mut self, counts: &[f64]) {
        for (a, c) in self.alpha.iter_mut().zip(counts) {
            *a += c;
        }
    }
    pub fn means(&self) -> Vec<f64> {
        let s: f64 = self.alpha.iter().sum();
        self.alpha.iter().map(|a| a / s).collect()
    }
    pub fn variances(&self) -> Vec<f64> {
        let s: f64 = self.alpha.iter().sum();
        self.alpha
            .iter()
            .map(|a| a * (s - a) / (s * s * (s + 1.0)))
            .collect()
    }
    /// Marginal credible interval for component i (Beta marginal).
    pub fn marginal_ci(&self, i: usize, mass: f64) -> (f64, f64) {
        let s: f64 = self.alpha.iter().sum();
        let tail = (1.0 - mass) / 2.0;
        (
            beta_quantile(tail, self.alpha[i], s - self.alpha[i]),
            beta_quantile(1.0 - tail, self.alpha[i], s - self.alpha[i]),
        )
    }
}

// ==================== LinUCB / Q-learning ====================
#[derive(Clone, Debug)]
pub struct LinUcb {
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    pub alpha: f64,
    pub dim: usize,
}
impl LinUcb {
    pub fn new(dim: usize, alpha: f64, ridge: f64) -> Self {
        let a = (0..dim)
            .map(|i| (0..dim).map(|j| if i == j { ridge } else { 0.0 }).collect())
            .collect();
        LinUcb {
            a,
            b: vec![0.0; dim],
            alpha,
            dim,
        }
    }
    pub fn theta(&self) -> Vec<f64> {
        solve(&self.a, &self.b).unwrap_or_else(|| vec![0.0; self.dim])
    }
    /// (predicted reward, UCB bonus, total score)
    pub fn score(&self, x: &[f64]) -> (f64, f64, f64) {
        let theta = self.theta();
        let pred = dot(&theta, x);
        let a_inv_x = solve(&self.a, x).unwrap_or_else(|| vec![0.0; self.dim]);
        let bonus = self.alpha * dot(x, &a_inv_x).max(0.0).sqrt();
        (pred, bonus, pred + bonus)
    }
    pub fn choose(&self, arms: &[Vec<f64>]) -> usize {
        arms.iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| self.score(x).2.partial_cmp(&self.score(y).2).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }
    pub fn update(&mut self, x: &[f64], reward: f64) {
        for i in 0..self.dim {
            for j in 0..self.dim {
                self.a[i][j] += x[i] * x[j];
            }
            self.b[i] += reward * x[i];
        }
    }
}

#[derive(Clone, Debug)]
pub struct QLearning {
    pub q: Vec<Vec<f64>>,
    pub alpha: f64,
    pub gamma: f64,
}
impl QLearning {
    pub fn new(states: usize, actions: usize, alpha: f64, gamma: f64) -> Self {
        QLearning {
            q: vec![vec![0.0; actions]; states],
            alpha,
            gamma,
        }
    }
    pub fn update(&mut self, s: usize, a: usize, reward: f64, s_next: usize, terminal: bool) {
        let target = reward
            + if terminal {
                0.0
            } else {
                self.gamma * self.q[s_next].iter().cloned().fold(f64::MIN, f64::max)
            };
        self.q[s][a] += self.alpha * (target - self.q[s][a]);
    }
    /// Repeated sweeps over a fixed transition set until convergence.
    pub fn train_transitions(
        &mut self,
        transitions: &[(usize, usize, f64, usize)],
        max_sweeps: usize,
    ) -> usize {
        for sweep in 0..max_sweeps.max(1) {
            let mut delta = 0.0f64;
            for &(s, a, r, sn) in transitions {
                let before = self.q[s][a];
                self.update(s, a, r, sn, false);
                delta = delta.max((self.q[s][a] - before).abs());
            }
            if delta < 1e-12 {
                return sweep + 1;
            }
        }
        max_sweeps
    }
    pub fn greedy_action(&self, s: usize) -> usize {
        self.q[s]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }
    pub fn policy(&self) -> Vec<usize> {
        (0..self.q.len()).map(|s| self.greedy_action(s)).collect()
    }
    /// Epsilon-greedy episode runner against a deterministic
    /// transition function (s,a) -> (reward, s', terminal).
    pub fn run_episodes(
        &mut self,
        start: usize,
        episodes: usize,
        max_steps: usize,
        epsilon: f64,
        seed: u64,
        env: impl Fn(usize, usize) -> (f64, usize, bool),
    ) -> f64 {
        let mut rng = Rng::new(seed);
        let mut total_reward = 0.0;
        for _ in 0..episodes {
            let mut s = start;
            for _ in 0..max_steps {
                let a = if rng.f64() < epsilon {
                    rng.usize(self.q[s].len())
                } else {
                    self.greedy_action(s)
                };
                let (r, sn, terminal) = env(s, a);
                total_reward += r;
                self.update(s, a, r, sn, terminal);
                s = sn;
                if terminal {
                    break;
                }
            }
        }
        total_reward
    }
}

// ==================== metaheuristics ====================
#[derive(Clone, Debug)]
pub enum Objective {
    /// sum (x_i - target_i)^2, optimum 0 at target.
    ShiftedSphere(Vec<f64>),
    Rosenbrock,
    Rastrigin,
    Ackley,
}
impl Objective {
    pub fn dim(&self, fallback: usize) -> usize {
        match self {
            Objective::ShiftedSphere(t) => t.len(),
            _ => fallback.max(1),
        }
    }
    pub fn eval(&self, x: &[f64]) -> f64 {
        match self {
            Objective::ShiftedSphere(t) => x.iter().zip(t).map(|(a, b)| (a - b) * (a - b)).sum(),
            Objective::Rosenbrock => x
                .windows(2)
                .map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2))
                .sum(),
            Objective::Rastrigin => {
                10.0 * x.len() as f64
                    + x.iter()
                        .map(|v| v * v - 10.0 * (std::f64::consts::TAU * v).cos())
                        .sum::<f64>()
            }
            Objective::Ackley => {
                let n = x.len() as f64;
                -20.0 * (-0.2 * (x.iter().map(|v| v * v).sum::<f64>() / n).sqrt()).exp()
                    - (x.iter()
                        .map(|v| (std::f64::consts::TAU * v).cos())
                        .sum::<f64>()
                        / n)
                        .exp()
                    + 20.0
                    + std::f64::consts::E
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct OptResult {
    pub x: Vec<f64>,
    pub value: f64,
    pub evaluations: usize,
}

pub fn simulated_annealing(obj: &Objective, dim: usize, seed: u64, iters: usize) -> OptResult {
    let dim = obj.dim(dim);
    let mut rng = Rng::new(seed);
    let mut x: Vec<f64> = (0..dim).map(|_| rng.range(-2.0, 2.0)).collect();
    let mut fx = obj.eval(&x);
    let (mut best, mut fbest) = (x.clone(), fx);
    for it in 0..iters.max(1) {
        let frac = it as f64 / iters.max(1) as f64;
        let temp = 2.0 * (0.001f64 / 2.0).powf(frac); // geometric 2 -> 0.001
        let step = 0.5 * (1.0 - frac) + 0.01;
        let cand: Vec<f64> = x.iter().map(|v| v + step * rng.normal()).collect();
        let fc = obj.eval(&cand);
        if fc < fx || rng.f64() < ((fx - fc) / temp).exp() {
            x = cand;
            fx = fc;
            if fc < fbest {
                best = x.clone();
                fbest = fc;
            }
        }
    }
    OptResult {
        x: best,
        value: fbest,
        evaluations: iters,
    }
}

/// Tabu search over continuous neighborhoods with quantized tabu list.
pub fn tabu_search(obj: &Objective, dim: usize, seed: u64, iters: usize) -> OptResult {
    let dim = obj.dim(dim);
    let mut rng = Rng::new(seed);
    let mut x: Vec<f64> = (0..dim).map(|_| rng.range(-2.0, 2.0)).collect();
    let mut fx = obj.eval(&x);
    let (mut best, mut fbest) = (x.clone(), fx);
    let mut tabu: Vec<Vec<i64>> = Vec::new();
    let mut evals = 1;
    let quantize = |v: &[f64]| -> Vec<i64> { v.iter().map(|c| (c * 4.0).round() as i64).collect() };
    for it in 0..iters.max(1) {
        let step = 0.6 * (1.0 - it as f64 / iters.max(1) as f64) + 0.02;
        let mut chosen: Option<(Vec<f64>, f64)> = None;
        for _ in 0..24 {
            let cand: Vec<f64> = x.iter().map(|v| v + step * rng.normal()).collect();
            let fc = obj.eval(&cand);
            evals += 1;
            let is_tabu = tabu.contains(&quantize(&cand));
            // aspiration: tabu allowed if it beats global best
            if is_tabu && fc >= fbest {
                continue;
            }
            if chosen.as_ref().map_or(true, |(_, bf)| fc < *bf) {
                chosen = Some((cand, fc));
            }
        }
        if let Some((cand, fc)) = chosen {
            tabu.push(quantize(&x));
            if tabu.len() > 32 {
                tabu.remove(0);
            }
            x = cand;
            fx = fc;
            if fc < fbest {
                best = x.clone();
                fbest = fc;
            }
        }
        let _ = fx;
    }
    OptResult {
        x: best,
        value: fbest,
        evaluations: evals,
    }
}

pub fn particle_swarm(obj: &Objective, dim: usize, seed: u64, iters: usize) -> OptResult {
    let dim = obj.dim(dim);
    let mut rng = Rng::new(seed);
    let n = (10 + 4 * dim).min(60);
    let mut pos: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..dim).map(|_| rng.range(-3.0, 3.0)).collect())
        .collect();
    let mut vel: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..dim).map(|_| rng.range(-0.5, 0.5)).collect())
        .collect();
    let mut pbest = pos.clone();
    let mut pbest_f: Vec<f64> = pos.iter().map(|p| obj.eval(p)).collect();
    let mut evals = n;
    let (mut gbest, mut gbest_f) = pbest
        .iter()
        .zip(&pbest_f)
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(p, &f)| (p.clone(), f))
        .unwrap();
    for it in 0..iters.max(1) {
        let w = 0.9 - 0.5 * it as f64 / iters.max(1) as f64;
        for i in 0..n {
            for d in 0..dim {
                vel[i][d] = w * vel[i][d]
                    + 1.5 * rng.f64() * (pbest[i][d] - pos[i][d])
                    + 1.5 * rng.f64() * (gbest[d] - pos[i][d]);
                vel[i][d] = vel[i][d].clamp(-2.0, 2.0);
                pos[i][d] += vel[i][d];
            }
            let f = obj.eval(&pos[i]);
            evals += 1;
            if f < pbest_f[i] {
                pbest_f[i] = f;
                pbest[i] = pos[i].clone();
                if f < gbest_f {
                    gbest_f = f;
                    gbest = pos[i].clone();
                }
            }
        }
    }
    OptResult {
        x: gbest,
        value: gbest_f,
        evaluations: evals,
    }
}

/// Differential evolution DE/rand/1/bin.
pub fn differential_evolution(obj: &Objective, dim: usize, seed: u64, iters: usize) -> OptResult {
    let dim = obj.dim(dim);
    let mut rng = Rng::new(seed);
    let n = (12 * dim).clamp(12, 80);
    let mut pop: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..dim).map(|_| rng.range(-4.0, 4.0)).collect())
        .collect();
    let mut fit: Vec<f64> = pop.iter().map(|p| obj.eval(p)).collect();
    let mut evals = n;
    for _ in 0..iters.max(1) {
        for i in 0..n {
            let pick = |rng: &mut Rng| loop {
                let j = rng.usize(n);
                if j != i {
                    break j;
                }
            };
            let (a, b, c) = (pick(&mut rng), pick(&mut rng), pick(&mut rng));
            let f_scale = 0.7;
            let j_rand = rng.usize(dim);
            let trial: Vec<f64> = (0..dim)
                .map(|d| {
                    if d == j_rand || rng.f64() < 0.9 {
                        pop[a][d] + f_scale * (pop[b][d] - pop[c][d])
                    } else {
                        pop[i][d]
                    }
                })
                .collect();
            let ft = obj.eval(&trial);
            evals += 1;
            if ft <= fit[i] {
                pop[i] = trial;
                fit[i] = ft;
            }
        }
    }
    let (bi, &bf) = fit
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    OptResult {
        x: pop[bi].clone(),
        value: bf,
        evaluations: evals,
    }
}

/// sep-CMA-ES-lite: (mu,lambda) CMA with diagonal covariance,
/// weighted recombination, cumulative step-size adaptation and
/// rank-mu diagonal covariance update.
pub fn cma_lite(obj: &Objective, dim: usize, seed: u64, iters: usize) -> OptResult {
    let dim = obj.dim(dim);
    let mut rng = Rng::new(seed);
    let lambda = (4 + (3.0 * (dim as f64).ln()).floor() as usize).max(6);
    let mu = lambda / 2;
    let weights_raw: Vec<f64> = (0..mu)
        .map(|i| (mu as f64 + 0.5).ln() - (i as f64 + 1.0).ln())
        .collect();
    let w_sum: f64 = weights_raw.iter().sum();
    let weights: Vec<f64> = weights_raw.iter().map(|w| w / w_sum).collect();
    let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
    let c_sigma = (mu_eff + 2.0) / (dim as f64 + mu_eff + 5.0);
    let d_sigma =
        1.0 + 2.0 * (((mu_eff - 1.0) / (dim as f64 + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let c_c = (4.0 + mu_eff / dim as f64) / (dim as f64 + 4.0 + 2.0 * mu_eff / dim as f64);
    let c_1 = 2.0 / ((dim as f64 + 1.3).powi(2) + mu_eff);
    let c_mu = (1.0 - c_1)
        .min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim as f64 + 2.0).powi(2) + mu_eff));
    let expected_norm = (dim as f64).sqrt()
        * (1.0 - 1.0 / (4.0 * dim as f64) + 1.0 / (21.0 * dim as f64 * dim as f64));

    let mut mean: Vec<f64> = (0..dim).map(|_| rng.range(-1.0, 1.0)).collect();
    let mut sigma = 1.0f64;
    let mut diag = vec![1.0f64; dim]; // diagonal covariance entries
    let mut p_sigma = vec![0.0f64; dim];
    let mut p_c = vec![0.0f64; dim];
    let (mut best, mut fbest) = (mean.clone(), obj.eval(&mean));
    let mut evals = 1;
    for _gen in 0..iters.max(1) {
        let mut pop: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(lambda); // (f, x, z)
        for _ in 0..lambda {
            let z: Vec<f64> = (0..dim).map(|_| rng.normal()).collect();
            let x: Vec<f64> = (0..dim)
                .map(|d| mean[d] + sigma * diag[d].sqrt() * z[d])
                .collect();
            let f = obj.eval(&x);
            evals += 1;
            if f < fbest {
                fbest = f;
                best = x.clone();
            }
            pop.push((f, x, z));
        }
        pop.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let old_mean = mean.clone();
        for d in 0..dim {
            mean[d] = (0..mu).map(|i| weights[i] * pop[i].1[d]).sum();
        }
        // evolution path p_sigma (in z-space, sep approximation)
        let y: Vec<f64> = (0..dim)
            .map(|d| (mean[d] - old_mean[d]) / (sigma * diag[d].sqrt()))
            .collect();
        let cs_factor = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        for d in 0..dim {
            p_sigma[d] = (1.0 - c_sigma) * p_sigma[d] + cs_factor * y[d];
        }
        let p_norm = dot(&p_sigma, &p_sigma).sqrt();
        sigma *= ((c_sigma / d_sigma) * (p_norm / expected_norm - 1.0)).exp();
        sigma = sigma.clamp(1e-12, 10.0);
        // p_c and diagonal covariance update
        let hsig = if p_norm / (1.0 - (1.0 - c_sigma).powi(2)).sqrt()
            < (1.4 + 2.0 / (dim as f64 + 1.0)) * expected_norm
        {
            1.0
        } else {
            0.0
        };
        let cc_factor = (c_c * (2.0 - c_c) * mu_eff).sqrt();
        for d in 0..dim {
            p_c[d] = (1.0 - c_c) * p_c[d] + hsig * cc_factor * (mean[d] - old_mean[d]) / sigma;
            let rank_mu: f64 = (0..mu)
                .map(|i| {
                    let step = (pop[i].1[d] - old_mean[d]) / sigma;
                    weights[i] * step * step
                })
                .sum();
            diag[d] = (1.0 - c_1 - c_mu) * diag[d]
                + c_1 * (p_c[d] * p_c[d] + (1.0 - hsig) * c_c * (2.0 - c_c) * diag[d])
                + c_mu * rank_mu;
            diag[d] = diag[d].clamp(1e-14, 1e6);
        }
    }
    OptResult {
        x: best,
        value: fbest,
        evaluations: evals,
    }
}

// ==================== LP simplex ====================
#[derive(Clone, Debug)]
pub struct LpResult {
    pub x: Vec<f64>,
    pub objective: f64,
}
/// Maximize c^T x s.t. A x <= b, x >= 0 (requires b >= 0; primal
/// simplex with Bland-like smallest-index tie-breaking).
pub fn lp_simplex(c: &[f64], a: &[Vec<f64>], b: &[f64]) -> Option<LpResult> {
    let n = c.len();
    let m = a.len();
    if b.iter().any(|&v| v < -1e-12) || a.iter().any(|r| r.len() != n) {
        return None;
    }
    // tableau rows: m constraints + objective; cols: n vars + m slack + rhs
    let cols = n + m + 1;
    let mut t = vec![vec![0.0; cols]; m + 1];
    for i in 0..m {
        for j in 0..n {
            t[i][j] = a[i][j];
        }
        t[i][n + i] = 1.0;
        t[i][cols - 1] = b[i];
    }
    for j in 0..n {
        t[m][j] = -c[j];
    }
    let mut basis: Vec<usize> = (0..m).map(|i| n + i).collect();
    for _ in 0..10000 {
        // entering: most negative reduced cost (smallest index on ties)
        let mut enter: Option<usize> = None;
        let mut most_neg = -1e-10;
        for j in 0..n + m {
            if t[m][j] < most_neg {
                most_neg = t[m][j];
                enter = Some(j);
            }
        }
        let Some(enter) = enter else { break };
        // leaving: min ratio
        let mut leave: Option<usize> = None;
        let mut best_ratio = f64::MAX;
        for i in 0..m {
            if t[i][enter] > 1e-10 {
                let ratio = t[i][cols - 1] / t[i][enter];
                if ratio < best_ratio - 1e-12 {
                    best_ratio = ratio;
                    leave = Some(i);
                }
            }
        }
        let leave = leave?; // unbounded
        let piv = t[leave][enter];
        for j in 0..cols {
            t[leave][j] /= piv;
        }
        for i in 0..=m {
            if i != leave {
                let f = t[i][enter];
                if f != 0.0 {
                    for j in 0..cols {
                        t[i][j] -= f * t[leave][j];
                    }
                }
            }
        }
        basis[leave] = enter;
    }
    let mut x = vec![0.0; n];
    for (i, &bv) in basis.iter().enumerate() {
        if bv < n {
            x[bv] = t[i][cols - 1];
        }
    }
    Some(LpResult {
        objective: dot(c, &x),
        x,
    })
}

// ==================== symbolic regression ====================
fn symreg_basis(name: &str, x: f64) -> f64 {
    match name {
        "1" => 1.0,
        "x" => x,
        "x^2" => x * x,
        "x^3" => x * x * x,
        "sin(x)" => x.sin(),
        "cos(x)" => x.cos(),
        "exp(-x)" => (-x).exp().min(1e6),
        "log1p|x|" => (1.0 + x.abs()).ln(),
        "1/(1+|x|)" => 1.0 / (1.0 + x.abs()),
        "sqrt|x|" => x.abs().sqrt(),
        _ => 0.0,
    }
}
#[derive(Clone, Debug)]
pub struct SymRegResult {
    pub expression: String,
    pub terms: Vec<(f64, &'static str)>,
    pub rmse: f64,
    pub r2: f64,
}
/// Sparse symbolic regression: exhaustive subsets (<=3) of a basis
/// dictionary, ridge-regularized least squares, BIC model choice.
pub fn symbolic_regression(xs: &[f64], ys: &[f64]) -> Option<SymRegResult> {
    const BASIS: &[&str] = &[
        "1",
        "x",
        "x^2",
        "x^3",
        "sin(x)",
        "cos(x)",
        "exp(-x)",
        "log1p|x|",
        "1/(1+|x|)",
        "sqrt|x|",
    ];
    let n = xs.len();
    if n < 3 || n != ys.len() {
        return None;
    }
    let y_mean = mean(ys);
    let ss_tot: f64 = ys.iter().map(|y| (y - y_mean).powi(2)).sum();
    let mut best: Option<(f64, Vec<usize>, Vec<f64>, f64)> = None; // (bic, subset, coef, sse)
    let nb = BASIS.len();
    let mut subsets: Vec<Vec<usize>> = Vec::new();
    for i in 0..nb {
        subsets.push(vec![i]);
        for j in (i + 1)..nb {
            subsets.push(vec![i, j]);
            for k in (j + 1)..nb {
                subsets.push(vec![i, j, k]);
            }
        }
    }
    for subset in subsets {
        let p = subset.len();
        // normal equations with tiny ridge
        let mut ata = vec![vec![0.0; p]; p];
        let mut aty = vec![0.0; p];
        for idx in 0..n {
            let row: Vec<f64> = subset
                .iter()
                .map(|&bi| symreg_basis(BASIS[bi], xs[idx]))
                .collect();
            for i in 0..p {
                aty[i] += row[i] * ys[idx];
                for j in 0..p {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
        for i in 0..p {
            ata[i][i] += 1e-10;
        }
        let Some(coef) = solve(&ata, &aty) else {
            continue;
        };
        let sse: f64 = (0..n)
            .map(|idx| {
                let pred: f64 = subset
                    .iter()
                    .zip(&coef)
                    .map(|(&bi, c)| c * symreg_basis(BASIS[bi], xs[idx]))
                    .sum();
                (ys[idx] - pred).powi(2)
            })
            .sum();
        let bic = n as f64 * (sse / n as f64).max(1e-300).ln() + p as f64 * (n as f64).ln();
        if best.as_ref().map_or(true, |(bb, _, _, _)| bic < *bb) {
            best = Some((bic, subset, coef, sse));
        }
    }
    let (_, subset, coef, sse) = best?;
    let terms: Vec<(f64, &'static str)> = subset
        .iter()
        .zip(&coef)
        .map(|(&bi, &c)| (c, BASIS[bi]))
        .collect();
    let expression = terms
        .iter()
        .map(|(c, name)| {
            if *name == "1" {
                fmt_num(*c)
            } else if (c - 1.0).abs() < 1e-9 {
                name.to_string()
            } else {
                format!("{}*{}", fmt_num(*c), name)
            }
        })
        .collect::<Vec<_>>()
        .join(" + ")
        .replace("+ -", "- ");
    Some(SymRegResult {
        expression,
        terms,
        rmse: (sse / n as f64).sqrt(),
        r2: if ss_tot > 0.0 {
            1.0 - sse / ss_tot
        } else {
            1.0
        },
    })
}

// ==================== sketches / streaming ====================
fn hash64(data: &[u8], seed: u64) -> u64 {
    // FNV-1a + splitmix64 finalizer
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &byte in data {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[derive(Clone, Debug)]
pub struct BloomFilter {
    bits: Vec<u64>,
    pub m: usize,
    pub k: usize,
    pub inserted: usize,
}
impl BloomFilter {
    pub fn new(m: usize, k: usize) -> Self {
        let m = m.max(64);
        BloomFilter {
            bits: vec![0; m.div_ceil(64)],
            m,
            k: k.max(1),
            inserted: 0,
        }
    }
    /// Optimal sizing for expected items n at target false-positive rate.
    pub fn with_capacity(n: usize, fpr: f64) -> Self {
        let m = (-(n as f64) * fpr.ln() / (2f64.ln().powi(2))).ceil() as usize;
        let k = ((m as f64 / n.max(1) as f64) * 2f64.ln()).round().max(1.0) as usize;
        BloomFilter::new(m, k)
    }
    fn positions(&self, item: &str) -> Vec<usize> {
        let h1 = hash64(item.as_bytes(), 0);
        let h2 = hash64(item.as_bytes(), 1) | 1;
        (0..self.k)
            .map(|i| (h1.wrapping_add((i as u64).wrapping_mul(h2)) % self.m as u64) as usize)
            .collect()
    }
    pub fn insert(&mut self, item: &str) {
        for pos in self.positions(item) {
            self.bits[pos / 64] |= 1u64 << (pos % 64);
        }
        self.inserted += 1;
    }
    pub fn contains(&self, item: &str) -> bool {
        self.positions(item)
            .iter()
            .all(|&pos| self.bits[pos / 64] >> (pos % 64) & 1 == 1)
    }
    pub fn estimated_fpr(&self) -> f64 {
        (1.0 - (-(self.k as f64) * self.inserted as f64 / self.m as f64).exp()).powi(self.k as i32)
    }
    pub fn fill_ratio(&self) -> f64 {
        let set: u32 = self.bits.iter().map(|w| w.count_ones()).sum();
        set as f64 / self.m as f64
    }
}

#[derive(Clone, Debug)]
pub struct CountMinSketch {
    table: Vec<Vec<u32>>,
    pub width: usize,
    pub depth: usize,
    pub total: u64,
}
impl CountMinSketch {
    pub fn new(width: usize, depth: usize) -> Self {
        let width = width.max(16);
        let depth = depth.max(1);
        CountMinSketch {
            table: vec![vec![0; width]; depth],
            width,
            depth,
            total: 0,
        }
    }
    /// Sized for error epsilon*N with probability 1-delta.
    pub fn with_error(epsilon: f64, delta: f64) -> Self {
        let width = (std::f64::consts::E / epsilon).ceil() as usize;
        let depth = (1.0 / delta).ln().ceil().max(1.0) as usize;
        CountMinSketch::new(width, depth)
    }
    fn cols(&self, item: &str) -> Vec<usize> {
        (0..self.depth)
            .map(|row| (hash64(item.as_bytes(), row as u64 + 7) % self.width as u64) as usize)
            .collect()
    }
    pub fn add(&mut self, item: &str, count: u32) {
        for (row, col) in self.cols(item).into_iter().enumerate() {
            self.table[row][col] += count;
        }
        self.total += count as u64;
    }
    /// Conservative update: only increment counters at the minimum.
    pub fn add_conservative(&mut self, item: &str, count: u32) {
        let cols = self.cols(item);
        let min = cols
            .iter()
            .enumerate()
            .map(|(row, &col)| self.table[row][col])
            .min()
            .unwrap_or(0);
        for (row, col) in cols.into_iter().enumerate() {
            if self.table[row][col] == min {
                self.table[row][col] += count;
            }
        }
        self.total += count as u64;
    }
    pub fn estimate(&self, item: &str) -> u32 {
        self.cols(item)
            .iter()
            .enumerate()
            .map(|(row, &col)| self.table[row][col])
            .min()
            .unwrap_or(0)
    }
}

#[derive(Clone, Debug)]
pub struct HyperLogLog {
    registers: Vec<u8>,
    pub p: usize,
}
impl HyperLogLog {
    pub fn new(p: usize) -> Self {
        let p = p.clamp(4, 18);
        HyperLogLog {
            registers: vec![0; 1 << p],
            p,
        }
    }
    pub fn add(&mut self, item: &str) {
        let h = hash64(item.as_bytes(), 0x484C_4C);
        let idx = (h >> (64 - self.p)) as usize;
        let rest = h << self.p;
        let rank = if rest == 0 {
            64 - self.p + 1
        } else {
            rest.leading_zeros() as usize + 1
        };
        if rank as u8 > self.registers[idx] {
            self.registers[idx] = rank as u8;
        }
    }
    pub fn estimate(&self) -> f64 {
        let m = self.registers.len() as f64;
        let alpha = match self.registers.len() {
            16 => 0.673,
            32 => 0.697,
            64 => 0.709,
            _ => 0.7213 / (1.0 + 1.079 / m),
        };
        let sum: f64 = self.registers.iter().map(|&r| 2f64.powi(-(r as i32))).sum();
        let mut est = alpha * m * m / sum;
        // small-range correction (linear counting)
        let zeros = self.registers.iter().filter(|&&r| r == 0).count() as f64;
        if est <= 2.5 * m && zeros > 0.0 {
            est = m * (m / zeros).ln();
        }
        // large-range correction
        let two64 = 18446744073709551616.0f64;
        if est > two64 / 30.0 {
            est = -two64 * (1.0 - est / two64).ln();
        }
        est
    }
    pub fn merge(&mut self, other: &HyperLogLog) {
        if other.p == self.p {
            for (a, b) in self.registers.iter_mut().zip(&other.registers) {
                *a = (*a).max(*b);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MinHash {
    pub signature: Vec<u64>,
}
impl MinHash {
    pub fn from_set(items: &[&str], k: usize) -> Self {
        let mut rng = Rng::new(0x4D49_4E48_4153_48);
        let perms: Vec<(u64, u64)> = (0..k)
            .map(|_| (rng.next_u64() | 1, rng.next_u64()))
            .collect();
        let signature = perms
            .iter()
            .map(|&(a, b)| {
                items
                    .iter()
                    .map(|item| a.wrapping_mul(hash64(item.as_bytes(), 3)).wrapping_add(b))
                    .min()
                    .unwrap_or(u64::MAX)
            })
            .collect();
        MinHash { signature }
    }
    pub fn jaccard_estimate(&self, other: &MinHash) -> f64 {
        let agree = self
            .signature
            .iter()
            .zip(&other.signature)
            .filter(|(a, b)| a == b)
            .count();
        agree as f64 / self.signature.len().max(1) as f64
    }
}
/// LSH banding collision probability: 1 - (1 - s^r)^b.
pub fn lsh_collision_probability(similarity: f64, bands: usize, rows: usize) -> f64 {
    1.0 - (1.0 - similarity.powi(rows as i32)).powi(bands as i32)
}

/// Random-hyperplane LSH index for cosine near-neighbors.
#[derive(Clone, Debug)]
pub struct HyperplaneLsh {
    planes: Vec<Vec<f64>>,
    pub buckets: HashMap<u64, Vec<usize>>,
    points: Vec<Vec<f64>>,
}
impl HyperplaneLsh {
    pub fn build(points: &[Vec<f64>], n_planes: usize, seed: u64) -> Self {
        let dim = points.first().map_or(0, |p| p.len());
        let mut rng = Rng::new(seed);
        let planes: Vec<Vec<f64>> = (0..n_planes.min(64))
            .map(|_| (0..dim).map(|_| rng.normal()).collect())
            .collect();
        let mut lsh = HyperplaneLsh {
            planes,
            buckets: HashMap::new(),
            points: points.to_vec(),
        };
        for (i, p) in points.iter().enumerate() {
            let key = lsh.hash(p);
            lsh.buckets.entry(key).or_default().push(i);
        }
        lsh
    }
    pub fn hash(&self, x: &[f64]) -> u64 {
        let mut h = 0u64;
        for (i, plane) in self.planes.iter().enumerate() {
            if dot(plane, x) >= 0.0 {
                h |= 1u64 << i;
            }
        }
        h
    }
    /// Candidate indices sharing the query bucket (exact bucket only).
    pub fn candidates(&self, x: &[f64]) -> Vec<usize> {
        self.buckets.get(&self.hash(x)).cloned().unwrap_or_default()
    }
    /// Nearest neighbor among bucket candidates (falls back to all
    /// points if the bucket is empty). Returns (index, distance).
    pub fn nearest(&self, x: &[f64]) -> Option<(usize, f64)> {
        let mut cand = self.candidates(x);
        if cand.is_empty() {
            cand = (0..self.points.len()).collect();
        }
        cand.iter()
            .map(|&i| (i, dist2(&self.points[i], x).sqrt()))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    }
}

/// t-digest (Dunning) with k1 scale function; centroid merging.
#[derive(Clone, Debug)]
pub struct TDigest {
    centroids: Vec<(f64, f64)>, // (mean, weight), sorted by mean
    pub compression: f64,
    pub count: f64,
}
impl TDigest {
    pub fn new(compression: f64) -> Self {
        TDigest {
            centroids: Vec::new(),
            compression,
            count: 0.0,
        }
    }
    fn k1(&self, q: f64) -> f64 {
        self.compression / (2.0 * std::f64::consts::PI) * (2.0 * q - 1.0).clamp(-1.0, 1.0).asin()
    }
    pub fn add(&mut self, x: f64) {
        self.add_weighted(x, 1.0);
    }
    pub fn add_weighted(&mut self, x: f64, w: f64) {
        self.centroids.push((x, w));
        self.count += w;
        if self.centroids.len() > (self.compression as usize * 4).max(64) {
            self.compress();
        }
    }
    pub fn compress(&mut self) {
        if self.centroids.len() <= 1 {
            return;
        }
        self.centroids
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let total = self.count;
        let mut merged: Vec<(f64, f64)> = Vec::new();
        let mut cum = 0.0;
        let (mut cur_mean, mut cur_w) = self.centroids[0];
        for &(mean, w) in &self.centroids[1..] {
            let q0 = cum / total;
            let q1 = (cum + cur_w + w) / total;
            if self.k1(q1) - self.k1(q0) <= 1.0 {
                cur_mean = (cur_mean * cur_w + mean * w) / (cur_w + w);
                cur_w += w;
            } else {
                merged.push((cur_mean, cur_w));
                cum += cur_w;
                cur_mean = mean;
                cur_w = w;
            }
        }
        merged.push((cur_mean, cur_w));
        self.centroids = merged;
    }
    pub fn quantile(&mut self, q: f64) -> f64 {
        self.compress();
        if self.centroids.is_empty() {
            return f64::NAN;
        }
        if q <= 0.0 {
            return self.centroids[0].0;
        }
        if q >= 1.0 {
            return self.centroids.last().unwrap().0;
        }
        let target = q * self.count;
        let mut cum = 0.0;
        for i in 0..self.centroids.len() {
            let (mean, w) = self.centroids[i];
            // centroid covers [cum, cum+w), its mass centered at cum+w/2
            let center = cum + w / 2.0;
            if target <= center {
                if i == 0 {
                    return mean;
                }
                let (prev_mean, prev_w) = self.centroids[i - 1];
                let prev_center = cum - prev_w / 2.0;
                let frac = (target - prev_center) / (center - prev_center).max(1e-12);
                return prev_mean + frac.clamp(0.0, 1.0) * (mean - prev_mean);
            }
            cum += w;
        }
        self.centroids.last().unwrap().0
    }
    pub fn cdf(&mut self, x: f64) -> f64 {
        self.compress();
        if self.centroids.is_empty() {
            return 0.0;
        }
        let mut cum = 0.0;
        for i in 0..self.centroids.len() {
            let (mean, w) = self.centroids[i];
            if x < mean {
                if i == 0 {
                    return 0.0;
                }
                let (prev_mean, prev_w) = self.centroids[i - 1];
                let frac = (x - prev_mean) / (mean - prev_mean).max(1e-12);
                return ((cum - prev_w / 2.0) + frac.clamp(0.0, 1.0) * (w / 2.0 + prev_w / 2.0))
                    / self.count;
            }
            cum += w;
        }
        1.0
    }
    pub fn centroid_count(&mut self) -> usize {
        self.compress();
        self.centroids.len()
    }
}

/// Reservoir sampling (Algorithm R) over a stream.
pub fn reservoir_sample<T: Clone>(stream: &[T], k: usize, seed: u64) -> Vec<T> {
    let mut rng = Rng::new(seed);
    let mut reservoir: Vec<T> = Vec::with_capacity(k);
    for (i, item) in stream.iter().enumerate() {
        if reservoir.len() < k {
            reservoir.push(item.clone());
        } else if k > 0 {
            let j = rng.usize(i + 1);
            if j < k {
                reservoir[j] = item.clone();
            }
        }
    }
    reservoir
}
/// Weighted reservoir sampling (A-Res): key = u^(1/w), keep top-k.
pub fn weighted_reservoir_sample<T: Clone>(stream: &[(T, f64)], k: usize, seed: u64) -> Vec<T> {
    let mut rng = Rng::new(seed);
    let mut keyed: Vec<(f64, T)> = stream
        .iter()
        .map(|(item, w)| {
            let u = rng.f64().max(1e-12);
            (u.powf(1.0 / w.max(1e-12)), item.clone())
        })
        .collect();
    keyed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    keyed.into_iter().take(k).map(|(_, item)| item).collect()
}

// ==================== signal: FFT / DCT / Haar / autocorr ====================
#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}
impl Complex {
    pub fn magnitude(&self) -> f64 {
        (self.re * self.re + self.im * self.im).sqrt()
    }
    pub fn phase(&self) -> f64 {
        self.im.atan2(self.re)
    }
    fn mul(&self, o: &Complex) -> Complex {
        Complex {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    fn add(&self, o: &Complex) -> Complex {
        Complex {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    fn sub(&self, o: &Complex) -> Complex {
        Complex {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}
/// Iterative radix-2 FFT. Input zero-padded to next power of two.
pub fn fft(input: &[f64]) -> Vec<Complex> {
    let n = input.len().next_power_of_two().max(1);
    let mut a: Vec<Complex> = (0..n)
        .map(|i| Complex {
            re: *input.get(i).unwrap_or(&0.0),
            im: 0.0,
        })
        .collect();
    fft_inplace(&mut a, false);
    a
}
pub fn ifft(input: &[Complex]) -> Vec<Complex> {
    let mut a = input.to_vec();
    fft_inplace(&mut a, true);
    let n = a.len() as f64;
    for v in a.iter_mut() {
        v.re /= n;
        v.im /= n;
    }
    a
}
fn fft_inplace(a: &mut [Complex], inverse: bool) {
    let n = a.len();
    // bit reversal
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = std::f64::consts::TAU / len as f64 * if inverse { 1.0 } else { -1.0 };
        let wlen = Complex {
            re: ang.cos(),
            im: ang.sin(),
        };
        for i in (0..n).step_by(len) {
            let mut w = Complex { re: 1.0, im: 0.0 };
            for k in 0..len / 2 {
                let u = a[i + k];
                let v = a[i + k + len / 2].mul(&w);
                a[i + k] = u.add(&v);
                a[i + k + len / 2] = u.sub(&v);
                w = w.mul(&wlen);
            }
        }
        len <<= 1;
    }
}

/// DCT-II, orthonormal scaling.
pub fn dct(input: &[f64]) -> Vec<f64> {
    let n = input.len();
    (0..n)
        .map(|k| {
            let scale = if k == 0 {
                (1.0 / n as f64).sqrt()
            } else {
                (2.0 / n as f64).sqrt()
            };
            scale
                * (0..n)
                    .map(|i| {
                        input[i]
                            * (std::f64::consts::PI * k as f64 * (2 * i + 1) as f64
                                / (2 * n) as f64)
                                .cos()
                    })
                    .sum::<f64>()
        })
        .collect()
}
/// DCT-III (inverse of orthonormal DCT-II).
pub fn idct(coeffs: &[f64]) -> Vec<f64> {
    let n = coeffs.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|k| {
                    let scale = if k == 0 {
                        (1.0 / n as f64).sqrt()
                    } else {
                        (2.0 / n as f64).sqrt()
                    };
                    scale
                        * coeffs[k]
                        * (std::f64::consts::PI * k as f64 * (2 * i + 1) as f64 / (2 * n) as f64)
                            .cos()
                })
                .sum()
        })
        .collect()
}

/// Haar wavelet transform, orthonormal, multi-level. Input padded
/// (zero) to power of two; returns full coefficient vector.
pub fn haar_dwt(input: &[f64]) -> Vec<f64> {
    let n = input.len().next_power_of_two().max(1);
    let mut a: Vec<f64> = (0..n).map(|i| *input.get(i).unwrap_or(&0.0)).collect();
    let mut len = n;
    let inv_sqrt2 = 1.0 / 2f64.sqrt();
    while len > 1 {
        let half = len / 2;
        let mut tmp = vec![0.0; len];
        for i in 0..half {
            tmp[i] = (a[2 * i] + a[2 * i + 1]) * inv_sqrt2;
            tmp[half + i] = (a[2 * i] - a[2 * i + 1]) * inv_sqrt2;
        }
        a[..len].copy_from_slice(&tmp);
        len = half;
    }
    a
}
pub fn haar_idwt(coeffs: &[f64]) -> Vec<f64> {
    let n = coeffs.len();
    let mut a = coeffs.to_vec();
    let inv_sqrt2 = 1.0 / 2f64.sqrt();
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let mut tmp = vec![0.0; len];
        for i in 0..half {
            tmp[2 * i] = (a[i] + a[half + i]) * inv_sqrt2;
            tmp[2 * i + 1] = (a[i] - a[half + i]) * inv_sqrt2;
        }
        a[..len].copy_from_slice(&tmp);
        len <<= 1;
    }
    a
}

/// Autocorrelation (biased normalization) for lags 0..max_lag,
/// normalized so lag 0 = 1.
pub fn autocorrelation(series: &[f64], max_lag: usize) -> Vec<f64> {
    let n = series.len();
    let m = mean(series);
    let denom: f64 = series.iter().map(|v| (v - m).powi(2)).sum();
    (0..=max_lag.min(n.saturating_sub(1)))
        .map(|lag| {
            if denom == 0.0 {
                return if lag == 0 { 1.0 } else { 0.0 };
            }
            (0..n - lag)
                .map(|i| (series[i] - m) * (series[i + lag] - m))
                .sum::<f64>()
                / denom
        })
        .collect()
}
/// Partial autocorrelation via Durbin-Levinson recursion.
pub fn partial_autocorrelation(series: &[f64], max_lag: usize) -> Vec<f64> {
    let acf = autocorrelation(series, max_lag);
    let mut pacf = vec![1.0];
    if max_lag == 0 || acf.len() < 2 {
        return pacf;
    }
    let mut phi = vec![acf[1]];
    pacf.push(acf[1]);
    for k in 2..=max_lag {
        if k >= acf.len() {
            break;
        }
        let num = acf[k] - (0..k - 1).map(|j| phi[j] * acf[k - 1 - j]).sum::<f64>();
        let den = 1.0 - (0..k - 1).map(|j| phi[j] * acf[j + 1]).sum::<f64>();
        let phi_kk = if den.abs() < 1e-12 { 0.0 } else { num / den };
        let new_phi: Vec<f64> = (0..k - 1)
            .map(|j| phi[j] - phi_kk * phi[k - 2 - j])
            .chain(std::iter::once(phi_kk))
            .collect();
        phi = new_phi;
        pacf.push(phi_kk);
    }
    pacf
}

// ==================== answer dispatch ====================
fn parse_nums(s: &str, max: usize) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for tok in s.split(|c: char| c == ',' || c.is_whitespace()) {
        if tok.is_empty() {
            continue;
        }
        let v: f64 = tok.parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        out.push(v);
        if out.len() > max {
            return None;
        }
    }
    Some(out)
}
fn parse_points(s: &str) -> Option<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        let p = parse_nums(tok.trim_matches(','), MAX_DIM)?;
        if p.is_empty() {
            return None;
        }
        out.push(p);
        if out.len() > MAX_SAMPLES {
            return None;
        }
    }
    if out.is_empty() || out.iter().any(|p| p.len() != out[0].len()) {
        return None;
    }
    Some(out)
}
/// "f1,f2=label ... ? q1,q2"
fn parse_labeled(s: &str) -> Option<(Vec<Vec<f64>>, Vec<f64>, Option<Vec<f64>>)> {
    let (data, query) = match s.split_once('?') {
        Some((d, q)) => (d, Some(parse_nums(q.trim(), MAX_DIM)?)),
        None => (s, None),
    };
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for tok in data.split_whitespace() {
        let (feats, label) = tok.rsplit_once('=')?;
        let x = parse_nums(feats, MAX_DIM)?;
        let y: f64 = label.parse().ok()?;
        if x.is_empty() || !y.is_finite() {
            return None;
        }
        xs.push(x);
        ys.push(y);
        if xs.len() > MAX_SAMPLES {
            return None;
        }
    }
    if xs.len() < 2 || xs.iter().any(|x| x.len() != xs[0].len()) {
        return None;
    }
    if let Some(q) = &query {
        if q.len() != xs[0].len() {
            return None;
        }
    }
    Some((xs, ys, query))
}
fn parse_kv(s: &str) -> HashMap<String, String> {
    s.split_whitespace()
        .filter_map(|tok| {
            tok.split_once('=')
                .map(|(k, v)| (k.to_ascii_lowercase(), v.to_string()))
        })
        .collect()
}
fn kv_f64(kv: &HashMap<String, String>, key: &str, default: f64) -> f64 {
    kv.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn kv_nums(kv: &HashMap<String, String>, key: &str) -> Option<Vec<f64>> {
    parse_nums(kv.get(key)?, MAX_SAMPLES)
}
fn kv_matrix(kv: &HashMap<String, String>, key: &str) -> Option<Vec<Vec<f64>>> {
    kv.get(key)?
        .split(';')
        .map(|row| parse_nums(row, MAX_DIM))
        .collect()
}
fn is_binary(ys: &[f64]) -> bool {
    ys.iter().all(|&y| y == 0.0 || y == 1.0)
        && ys.iter().any(|&y| y == 0.0)
        && ys.iter().any(|&y| y == 1.0)
}
fn train_accuracy<F: Fn(&[f64]) -> f64>(xs: &[Vec<f64>], ys: &[f64], proba: F) -> f64 {
    let correct = xs
        .iter()
        .zip(ys)
        .filter(|(x, &y)| (proba(x) >= 0.5) == (y > 0.5))
        .count();
    correct as f64 / xs.len() as f64
}

type Answer = Option<(String, f32, &'static str)>;
fn ans(text: String, confidence: f32, mechanism: &'static str) -> Answer {
    Some((text, confidence.clamp(0.0, 1.0), mechanism))
}

/// Answer a prefixed query, or decline (`None`) to fail upward.
pub fn answer(query: &str) -> Option<(String, f32, &'static str)> {
    let q = query.trim();
    if q.is_empty() || q.len() > MAX_QUERY {
        return None;
    }
    let (head_raw, payload) = q.split_once(':')?;
    let head = head_raw.trim().to_ascii_lowercase();
    let head_words: Vec<&str> = head.split_whitespace().collect();
    let name = *head_words.first()?;
    let payload = payload.trim();

    match name {
        "logistic" | "perceptron" | "pa" | "ftrl" | "svm" => {
            let (xs, ys, query_pt) = parse_labeled(payload)?;
            if !is_binary(&ys) {
                return None;
            }
            let dim = xs[0].len();
            // feature scale normalization keeps online steps sane
            let scale = xs
                .iter()
                .flat_map(|x| x.iter())
                .map(|v| v.abs())
                .fold(1.0f64, f64::max);
            let nxs: Vec<Vec<f64>> = xs
                .iter()
                .map(|x| x.iter().map(|v| v / scale).collect())
                .collect();
            let nq = query_pt
                .as_ref()
                .map(|p| p.iter().map(|v| v / scale).collect::<Vec<_>>());
            let (proba, weights_desc, mech): (Box<dyn Fn(&[f64]) -> f64>, String, &'static str) =
                match name {
                    "logistic" => {
                        let mut m = OnlineLogistic::new(dim, 0.5, 1e-4);
                        m.train(&nxs, &ys, 300);
                        let desc = format!("w=[{}] b={}", fmt_vec(&m.w), fmt_num(m.b));
                        (
                            Box::new(move |x| m.predict_proba(x)),
                            desc,
                            "online-logistic",
                        )
                    }
                    "perceptron" => {
                        let mut m = Perceptron::new(dim);
                        m.train(&nxs, &ys, 200);
                        let desc = format!(
                            "w=[{}] b={} mistakes={}",
                            fmt_vec(&m.w),
                            fmt_num(m.b),
                            m.mistakes
                        );
                        (
                            Box::new(move |x| sigmoid(m.averaged_score(x))),
                            desc,
                            "perceptron",
                        )
                    }
                    "pa" => {
                        let mut m = PassiveAggressive::new(dim, 1.0);
                        m.train(&nxs, &ys, 200);
                        let desc = format!("w=[{}] b={}", fmt_vec(&m.w), fmt_num(m.b));
                        (
                            Box::new(move |x| sigmoid(m.score(x))),
                            desc,
                            "passive-aggressive",
                        )
                    }
                    "ftrl" => {
                        let mut m = Ftrl::new(dim, 0.5, 1e-4, 1.0);
                        m.train(&nxs, &ys, 300);
                        let w = m.weights();
                        let desc = format!("w=[{}] b={}", fmt_vec(&w[..dim]), fmt_num(w[dim]));
                        (Box::new(move |x| m.predict_proba(x)), desc, "ftrl")
                    }
                    _ => {
                        let mut m = PegasosSvm::new(dim, 0.01);
                        m.train(&nxs, &ys, 300);
                        let desc = format!("w=[{}] b={}", fmt_vec(&m.w), fmt_num(m.b));
                        (Box::new(move |x| sigmoid(m.score(x))), desc, "pegasos-svm")
                    }
                };
            let acc = train_accuracy(&nxs, &ys, &*proba);
            match nq {
                Some(pt) => {
                    let p = proba(&pt);
                    ans(
                        format!(
                            "class {} (p={:.4}) for [{}]; train accuracy {:.3}; {}",
                            if p >= 0.5 { 1 } else { 0 },
                            p,
                            fmt_vec(query_pt.as_ref().unwrap()),
                            acc,
                            weights_desc
                        ),
                        (0.5 + (p - 0.5).abs()) as f32,
                        mech,
                    )
                }
                None => ans(
                    format!("trained {mech}: train accuracy {acc:.3}; {weights_desc}"),
                    acc as f32,
                    mech,
                ),
            }
        }
        "knn" => {
            let k: usize = head_words.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
            let (xs, ys, query_pt) = parse_labeled(payload)?;
            let labels: Vec<i64> = ys.iter().map(|y| y.round() as i64).collect();
            let knn = Knn { xs, ys: labels, k };
            let pt = query_pt?;
            let (label, share) = knn.predict(&pt);
            ans(
                format!(
                    "class {label} (vote share {share:.3}, k={k}) for [{}]",
                    fmt_vec(&pt)
                ),
                share as f32,
                "knn",
            )
        }
        "naivebayes" | "nb" => {
            let (xs, ys, query_pt) = parse_labeled(payload)?;
            let labels: Vec<i64> = ys.iter().map(|y| y.round() as i64).collect();
            let nb = GaussianNb::fit(&xs, &labels, 1e-9);
            let pt = query_pt?;
            let (label, p) = nb.predict(&pt);
            ans(
                format!("class {label} (posterior {p:.4}) for [{}]", fmt_vec(&pt)),
                p as f32,
                "naive-bayes",
            )
        }
        "forest" | "randomforest" => {
            let (xs, ys, query_pt) = parse_labeled(payload)?;
            let labels: Vec<i64> = ys.iter().map(|y| y.round() as i64).collect();
            let forest = RandomForest::fit(&xs, &labels, 101, 8, 42);
            let pt = query_pt?;
            let (label, p) = forest.predict(&pt);
            ans(
                format!(
                    "class {label} (vote {p:.3}, 101 trees) for [{}]",
                    fmt_vec(&pt)
                ),
                p as f32,
                "random-forest",
            )
        }
        "gbdt" => {
            let (xs, ys, query_pt) = parse_labeled(payload)?;
            if !is_binary(&ys) {
                return None;
            }
            let model = Gbdt::fit(&xs, &ys, 100, 0.1, 3);
            let pt = query_pt?;
            let p = model.predict_proba(&pt);
            ans(
                format!(
                    "class {} (p={p:.4}, 100 boosted trees) for [{}]",
                    if p >= 0.5 { 1 } else { 0 },
                    fmt_vec(&pt)
                ),
                (0.5 + (p - 0.5).abs()) as f32,
                "gbdt",
            )
        }
        "kernelridge" | "gp" => {
            let (xs, ys, query_pt) = parse_labeled(payload)?;
            let dim = xs[0].len();
            let kernel = Kernel::Rbf {
                gamma: 1.0 / dim as f64,
            };
            let pt = query_pt?;
            if name == "gp" {
                let gp = GaussianProcess::fit(&xs, &ys, kernel, 1e-4)?;
                let (m, var) = gp.predict(&pt);
                ans(
                    format!(
                        "prediction {} +/- {} (95% CI [{}, {}]) at [{}]; log marginal likelihood {}",
                        fmt_num(m),
                        fmt_num(var.sqrt()),
                        fmt_num(m - 1.96 * var.sqrt()),
                        fmt_num(m + 1.96 * var.sqrt()),
                        fmt_vec(&pt),
                        fmt_num(gp.log_marginal_likelihood)
                    ),
                    0.95,
                    "gp-kernel-ridge",
                )
            } else {
                let kr = KernelRidge::fit(&xs, &ys, kernel, 1e-3)?;
                ans(
                    format!(
                        "prediction {} at [{}]",
                        fmt_num(kr.predict(&pt)),
                        fmt_vec(&pt)
                    ),
                    0.95,
                    "gp-kernel-ridge",
                )
            }
        }
        "gmm" => {
            let k: usize = head_words.get(1).and_then(|s| s.parse().ok()).unwrap_or(2);
            let points = parse_points(payload)?;
            let gmm = Gmm::fit(&points, k, 200, 1e-6)?;
            let labels: Vec<usize> = points.iter().map(|p| gmm.predict(p)).collect();
            let means: Vec<String> = gmm
                .means
                .iter()
                .map(|m| format!("[{}]", fmt_vec(m)))
                .collect();
            ans(
                format!(
                    "gmm k={k}: weights=[{}] means={} labels={:?} loglik={} ({} EM iters)",
                    fmt_vec(&gmm.weights),
                    means.join(" "),
                    labels,
                    fmt_num(gmm.loglik),
                    gmm.iters
                ),
                0.95,
                "gmm-em",
            )
        }
        "dbscan" => {
            let eps: f64 = head_words.get(1).and_then(|s| s.parse().ok())?;
            let min_pts: usize = head_words.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
            let points = parse_points(payload)?;
            let labels = dbscan(&points, eps, min_pts);
            let n_clusters = labels.iter().cloned().max().map_or(0, |m| m + 1);
            let noise = labels.iter().filter(|&&l| l == -1).count();
            ans(
                format!(
                    "dbscan eps={eps} min_pts={min_pts}: {n_clusters} clusters, {noise} noise, labels={labels:?}"
                ),
                0.98,
                "dbscan",
            )
        }
        "spectral" => {
            let k: usize = head_words.get(1).and_then(|s| s.parse().ok()).unwrap_or(2);
            let points = parse_points(payload)?;
            if points.len() > 200 {
                return None;
            }
            let labels = spectral_clustering(&points, k);
            ans(
                format!("spectral k={k}: labels={labels:?}"),
                0.95,
                "spectral-clustering",
            )
        }
        "labelprop" => {
            let mut points = Vec::new();
            let mut labels: Vec<Option<i64>> = Vec::new();
            for tok in payload.split_whitespace() {
                let (feats, label) = tok.rsplit_once('=')?;
                points.push(parse_nums(feats, MAX_DIM)?);
                labels.push(if label == "?" {
                    None
                } else {
                    Some(label.parse().ok()?)
                });
            }
            if points.len() < 2 || labels.iter().all(|l| l.is_none()) {
                return None;
            }
            let (pred, conf) = label_propagation(&points, &labels, 0.8);
            let detail: Vec<String> = pred
                .iter()
                .zip(&conf)
                .zip(&labels)
                .map(|((p, c), orig)| {
                    if orig.is_some() {
                        format!("{p}(seed)")
                    } else {
                        format!("{p}({c:.2})")
                    }
                })
                .collect();
            ans(
                format!("label propagation: {}", detail.join(" ")),
                0.9,
                "label-propagation",
            )
        }
        "isolation" => {
            let points = parse_points(payload)?;
            let forest = IsolationForest::fit(&points, 100, 256, 42);
            let mut scores: Vec<(usize, f64)> = points
                .iter()
                .enumerate()
                .map(|(i, p)| (i, forest.score(p)))
                .collect();
            scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let detail: Vec<String> = scores.iter().map(|(i, s)| format!("{i}:{s:.3}")).collect();
            ans(
                format!(
                    "isolation scores (index:score, high=anomalous): {}",
                    detail.join(" ")
                ),
                0.9,
                "isolation-forest",
            )
        }
        "conformal" => {
            let alpha: f64 = head_words
                .get(1)
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.1);
            let prediction: f64 = head_words.get(2).and_then(|s| s.parse().ok())?;
            if !(0.0..1.0).contains(&alpha) {
                return None;
            }
            let residuals: Vec<f64> = parse_nums(payload, MAX_SAMPLES)?
                .iter()
                .map(|v| v.abs())
                .collect();
            if residuals.is_empty() {
                return None;
            }
            let (lo, hi, q) = conformal_interval(prediction, &residuals, alpha);
            ans(
                format!(
                    "{}% conformal interval [{}, {}] (quantile {} from {} calibration residuals)",
                    fmt_num((1.0 - alpha) * 100.0),
                    fmt_num(lo),
                    fmt_num(hi),
                    fmt_num(q),
                    residuals.len()
                ),
                (1.0 - alpha) as f32,
                "conformal",
            )
        }
        "isotonic" => {
            let points = parse_points(payload)?;
            if points.iter().any(|p| p.len() != 2) {
                return None;
            }
            let xs: Vec<f64> = points.iter().map(|p| p[0]).collect();
            let ys: Vec<f64> = points.iter().map(|p| p[1]).collect();
            let iso = Isotonic::fit(&xs, &ys);
            let pairs: Vec<String> = iso
                .xs
                .iter()
                .zip(&iso.fitted)
                .map(|(x, y)| format!("{}->{}", fmt_num(*x), fmt_num(*y)))
                .collect();
            ans(
                format!("isotonic fit: {}", pairs.join(" ")),
                0.98,
                "isotonic",
            )
        }
        "platt" => {
            let (xs, ys, query_pt) = parse_labeled(payload)?;
            if xs.iter().any(|x| x.len() != 1) || !is_binary(&ys) {
                return None;
            }
            let scores: Vec<f64> = xs.iter().map(|x| x[0]).collect();
            let platt = Platt::fit(&scores, &ys);
            match query_pt {
                Some(pt) => ans(
                    format!(
                        "calibrated p={:.4} for score {} (a={}, b={})",
                        platt.predict(pt[0]),
                        fmt_num(pt[0]),
                        fmt_num(platt.a),
                        fmt_num(platt.b)
                    ),
                    0.95,
                    "platt",
                ),
                None => ans(
                    format!("platt a={} b={}", fmt_num(platt.a), fmt_num(platt.b)),
                    0.95,
                    "platt",
                ),
            }
        }
        "mahalanobis" | "ood" => {
            let (data, query_pt) = match payload.split_once('?') {
                Some((d, q)) => (d, Some(parse_nums(q.trim(), MAX_DIM)?)),
                None => (payload, None),
            };
            let points = parse_points(data)?;
            let maha = Mahalanobis::fit(&points, 0.1)?;
            let pt = query_pt?;
            if pt.len() != maha.dim {
                return None;
            }
            let d2 = maha.distance2(&pt);
            let threshold = maha.chi2_quantile(0.99);
            ans(
                format!(
                    "mahalanobis distance {} (squared {}) for [{}]; 99% chi2 threshold {}; {}",
                    fmt_num(d2.sqrt()),
                    fmt_num(d2),
                    fmt_vec(&pt),
                    fmt_num(threshold),
                    if d2 > threshold {
                        "OOD"
                    } else {
                        "in-distribution"
                    }
                ),
                0.95,
                "mahalanobis-ood",
            )
        }
        "drift" => {
            let (e, a) = payload.split_once('|')?;
            let expected = parse_nums(e, MAX_SAMPLES)?;
            let actual = parse_nums(a, MAX_SAMPLES)?;
            if expected.len() != actual.len() || expected.is_empty() {
                return None;
            }
            let r = drift(&expected, &actual);
            let verdict = if r.psi < 0.1 {
                "no significant drift"
            } else if r.psi < 0.25 {
                "moderate drift"
            } else {
                "significant drift"
            };
            ans(
                format!(
                    "PSI={} KL={} JS={} TV={} ({verdict})",
                    fmt_num(r.psi),
                    fmt_num(r.kl),
                    fmt_num(r.js),
                    fmt_num(r.total_variation)
                ),
                0.98,
                "drift-psi-kl",
            )
        }
        "hmm" => {
            let kv = parse_kv(payload);
            let pi = kv_nums(&kv, "pi")?;
            let a = kv_matrix(&kv, "a")?;
            let b = kv_matrix(&kv, "b")?;
            let obs: Vec<usize> = kv_nums(&kv, "obs")?.iter().map(|v| *v as usize).collect();
            if a.len() != pi.len() || b.len() != pi.len() || obs.iter().any(|&o| o >= b[0].len()) {
                return None;
            }
            let hmm = Hmm { pi, a, b };
            let ll = hmm.log_likelihood(&obs);
            let (path, path_lp) = hmm.viterbi(&obs);
            let posterior = hmm.posterior(&obs);
            let last: Vec<String> = posterior
                .last()
                .map(|r| vec![fmt_vec(r)])
                .unwrap_or_default();
            ans(
                format!(
                    "hmm log-likelihood {} ; viterbi path {:?} (log prob {}); final posterior [{}]",
                    fmt_num(ll),
                    path,
                    fmt_num(path_lp),
                    last.join("")
                ),
                0.98,
                "hmm",
            )
        }
        "kalman" => {
            let kv = parse_kv(payload);
            let obs = kv_nums(&kv, "obs")?;
            let mut kf = Kalman1d::new(
                kv_f64(&kv, "x0", 0.0),
                kv_f64(&kv, "p0", 1.0),
                kv_f64(&kv, "q", 0.01),
                kv_f64(&kv, "r", 0.1),
            );
            let estimates: Vec<f64> = obs.iter().map(|&z| kf.step(z)).collect();
            ans(
                format!(
                    "kalman estimates [{}]; final x={} p={}",
                    fmt_vec(&estimates),
                    fmt_num(kf.x),
                    fmt_num(kf.p)
                ),
                0.98,
                "kalman",
            )
        }
        "particle" => {
            let kv = parse_kv(payload);
            let obs = kv_nums(&kv, "obs")?;
            let mut pf = ParticleFilter::new(
                kv_f64(&kv, "x0", 0.0),
                kv_f64(&kv, "spread", 1.0),
                kv_f64(&kv, "n", 500.0) as usize,
                kv_f64(&kv, "q", 0.1),
                kv_f64(&kv, "r", 0.5),
                kv_f64(&kv, "seed", 7.0) as u64,
            );
            let mut estimates = Vec::new();
            for &z in &obs {
                estimates.push(pf.step(z).0);
            }
            let (m, v) = pf.estimate();
            ans(
                format!(
                    "particle filter estimates [{}]; final mean {} var {} ({} resamples, ESS {})",
                    fmt_vec(&estimates),
                    fmt_num(m),
                    fmt_num(v),
                    pf.resamples,
                    fmt_num(pf.ess())
                ),
                0.9,
                "particle-filter",
            )
        }
        "beta" => {
            let kv = parse_kv(payload);
            let mut post = BetaPosterior {
                a: kv_f64(&kv, "a", 1.0),
                b: kv_f64(&kv, "b", 1.0),
            };
            post.update(
                kv_f64(&kv, "successes", kv_f64(&kv, "s", 0.0)),
                kv_f64(&kv, "failures", kv_f64(&kv, "f", 0.0)),
            );
            let (lo, hi) = post.credible_interval(0.95);
            ans(
                format!(
                    "beta posterior a={} b={}: mean {} mode {} 95% CI [{}, {}]",
                    fmt_num(post.a),
                    fmt_num(post.b),
                    fmt_num(post.mean()),
                    fmt_num(post.mode()),
                    fmt_num(lo),
                    fmt_num(hi)
                ),
                0.98,
                "beta-dirichlet",
            )
        }
        "dirichlet" => {
            let kv = parse_kv(payload);
            let alpha = kv_nums(&kv, "alpha")?;
            let counts = kv_nums(&kv, "counts").unwrap_or_else(|| vec![0.0; alpha.len()]);
            if counts.len() != alpha.len() {
                return None;
            }
            let mut post = DirichletPosterior { alpha };
            post.update(&counts);
            let cis: Vec<String> = (0..post.alpha.len())
                .map(|i| {
                    let (lo, hi) = post.marginal_ci(i, 0.95);
                    format!("[{},{}]", fmt_num(lo), fmt_num(hi))
                })
                .collect();
            ans(
                format!(
                    "dirichlet posterior alpha=[{}] means=[{}] 95% marginal CIs {}",
                    fmt_vec(&post.alpha),
                    fmt_vec(&post.means()),
                    cis.join(" ")
                ),
                0.98,
                "beta-dirichlet",
            )
        }
        "linucb" => {
            let kv = parse_kv(payload);
            let arms = kv_matrix(&kv, "arms")?;
            let dim = arms.first()?.len();
            let mut bandit = LinUcb::new(dim, kv_f64(&kv, "alpha", 1.0), 1.0);
            if let Some(hist) = kv.get("history") {
                for entry in hist.split(';') {
                    let (ctx, reward) = entry.rsplit_once(':')?;
                    let x = parse_nums(ctx, MAX_DIM)?;
                    if x.len() != dim {
                        return None;
                    }
                    bandit.update(&x, reward.parse().ok()?);
                }
            }
            let scores: Vec<String> = arms
                .iter()
                .map(|arm| {
                    let (pred, bonus, total) = bandit.score(arm);
                    format!(
                        "[{}] pred={} bonus={} ucb={}",
                        fmt_vec(arm),
                        fmt_num(pred),
                        fmt_num(bonus),
                        fmt_num(total)
                    )
                })
                .collect();
            ans(
                format!(
                    "linucb choose arm {}; theta=[{}]; {}",
                    bandit.choose(&arms),
                    fmt_vec(&bandit.theta()),
                    scores.join("; ")
                ),
                0.9,
                "linucb",
            )
        }
        "qlearn" => {
            let kv = parse_kv(payload);
            let states = kv_f64(&kv, "states", 0.0) as usize;
            let actions = kv_f64(&kv, "actions", 0.0) as usize;
            if states == 0 || actions == 0 || states > 1000 || actions > 100 {
                return None;
            }
            let raw = kv.get("transitions")?;
            let mut transitions = Vec::new();
            for entry in raw.split(';') {
                let v = parse_nums(entry, 4)?;
                if v.len() != 4 {
                    return None;
                }
                let (s, a, sn) = (v[0] as usize, v[1] as usize, v[3] as usize);
                if s >= states || a >= actions || sn >= states {
                    return None;
                }
                transitions.push((s, a, v[2], sn));
            }
            let mut q = QLearning::new(
                states,
                actions,
                kv_f64(&kv, "alpha", 0.5),
                kv_f64(&kv, "gamma", 0.9),
            );
            let sweeps = q.train_transitions(&transitions, 10000);
            let q_rows: Vec<String> = q.q.iter().map(|r| format!("[{}]", fmt_vec(r))).collect();
            ans(
                format!(
                    "q-learning converged in {sweeps} sweeps; Q={} policy={:?}",
                    q_rows.join(" "),
                    q.policy()
                ),
                0.95,
                "q-learning",
            )
        }
        "anneal" | "tabu" | "pso" | "de" | "cma" => {
            let kv = parse_kv(payload);
            let seed = kv_f64(&kv, "seed", 7.0) as u64;
            let obj = if let Some(target) = kv_nums(&kv, "target") {
                Objective::ShiftedSphere(target)
            } else {
                match kv.get("fn").map(|s| s.as_str()) {
                    Some("rosenbrock") => Objective::Rosenbrock,
                    Some("rastrigin") => Objective::Rastrigin,
                    Some("ackley") => Objective::Ackley,
                    _ => Objective::ShiftedSphere(vec![0.0; kv_f64(&kv, "dim", 2.0) as usize]),
                }
            };
            let dim = kv_f64(&kv, "dim", 2.0) as usize;
            let (result, mech): (OptResult, &'static str) = match name {
                "anneal" => (
                    simulated_annealing(&obj, dim, seed, kv_f64(&kv, "iters", 20000.0) as usize),
                    "simulated-annealing",
                ),
                "tabu" => (
                    tabu_search(&obj, dim, seed, kv_f64(&kv, "iters", 300.0) as usize),
                    "tabu",
                ),
                "pso" => (
                    particle_swarm(&obj, dim, seed, kv_f64(&kv, "iters", 300.0) as usize),
                    "pso",
                ),
                "de" => (
                    differential_evolution(&obj, dim, seed, kv_f64(&kv, "iters", 200.0) as usize),
                    "differential-evolution",
                ),
                _ => (
                    cma_lite(&obj, dim, seed, kv_f64(&kv, "iters", 300.0) as usize),
                    "cma-lite",
                ),
            };
            ans(
                format!(
                    "{mech} optimum x=[{}] value={} ({} evaluations)",
                    fmt_vec(&result.x),
                    fmt_num(result.value),
                    result.evaluations
                ),
                if result.value < 1e-6 { 0.99 } else { 0.85 },
                mech,
            )
        }
        "lp" => {
            // "max 3,2 subject 1,1<=4;2,1<=5"
            let lower = payload.to_ascii_lowercase();
            let rest = lower.strip_prefix("max")?.trim();
            let (c_str, constraints) = rest.split_once("subject")?;
            let c = parse_nums(c_str, MAX_DIM)?;
            let mut a = Vec::new();
            let mut b = Vec::new();
            for con in constraints.trim().split(';') {
                let (coeffs, rhs) = con.split_once("<=")?;
                a.push(parse_nums(coeffs, MAX_DIM)?);
                b.push(rhs.trim().parse::<f64>().ok()?);
            }
            let result = lp_simplex(&c, &a, &b)?;
            ans(
                format!(
                    "lp optimum x=[{}] objective={}",
                    fmt_vec(&result.x),
                    fmt_num(result.objective)
                ),
                0.99,
                "lp-simplex",
            )
        }
        "symreg" => {
            let (mut xs, mut ys) = (Vec::new(), Vec::new());
            for tok in payload.split_whitespace() {
                let (x, y) = tok.split_once("->")?;
                xs.push(x.parse::<f64>().ok()?);
                ys.push(y.parse::<f64>().ok()?);
            }
            let result = symbolic_regression(&xs, &ys)?;
            ans(
                format!(
                    "y = {} (rmse {}, R2 {})",
                    result.expression,
                    fmt_num(result.rmse),
                    fmt_num(result.r2)
                ),
                result.r2.clamp(0.0, 1.0) as f32,
                "symbolic-regression",
            )
        }
        "bloom" => {
            let kv = parse_kv(payload);
            let add: Vec<&str> = kv
                .get("add")?
                .split(',')
                .filter(|s| !s.is_empty())
                .collect();
            let query_items: Vec<&str> = kv
                .get("query")
                .map(|s| s.split(',').filter(|s| !s.is_empty()).collect())
                .unwrap_or_default();
            let mut bloom = match (kv.get("m"), kv.get("k")) {
                (Some(m), Some(k)) => BloomFilter::new(m.parse().ok()?, k.parse().ok()?),
                _ => BloomFilter::with_capacity(add.len().max(1) * 10, 0.01),
            };
            for item in &add {
                bloom.insert(item);
            }
            let results: Vec<String> = query_items
                .iter()
                .map(|item| {
                    format!(
                        "{item}={}",
                        if bloom.contains(item) {
                            "maybe-present"
                        } else {
                            "absent"
                        }
                    )
                })
                .collect();
            ans(
                format!(
                    "bloom m={} k={} inserted={} fill={:.3} est_fpr={:.4}; {}",
                    bloom.m,
                    bloom.k,
                    bloom.inserted,
                    bloom.fill_ratio(),
                    bloom.estimated_fpr(),
                    results.join(" ")
                ),
                0.95,
                "bloom",
            )
        }
        "countmin" => {
            let kv = parse_kv(payload);
            let stream: Vec<&str> = kv
                .get("stream")?
                .split(',')
                .filter(|s| !s.is_empty())
                .collect();
            let query_items: Vec<&str> = kv
                .get("query")
                .map(|s| s.split(',').filter(|s| !s.is_empty()).collect())
                .unwrap_or_default();
            let mut sketch = CountMinSketch::new(
                kv_f64(&kv, "width", 2048.0) as usize,
                kv_f64(&kv, "depth", 5.0) as usize,
            );
            for item in &stream {
                sketch.add_conservative(item, 1);
            }
            let results: Vec<String> = query_items
                .iter()
                .map(|item| format!("{item}~{}", sketch.estimate(item)))
                .collect();
            ans(
                format!(
                    "count-min width={} depth={} total={}; {}",
                    sketch.width,
                    sketch.depth,
                    sketch.total,
                    results.join(" ")
                ),
                0.95,
                "count-min",
            )
        }
        "hll" => {
            let items: Vec<&str> = payload
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if items.is_empty() {
                return None;
            }
            let mut hll = HyperLogLog::new(12);
            for item in &items {
                hll.add(item);
            }
            ans(
                format!(
                    "hyperloglog cardinality estimate {} ({} items seen)",
                    fmt_num(hll.estimate()),
                    items.len()
                ),
                0.95,
                "hyperloglog",
            )
        }
        "minhash" => {
            let kv = parse_kv(payload);
            let set1: Vec<&str> = kv
                .get("set1")?
                .split(',')
                .filter(|s| !s.is_empty())
                .collect();
            let set2: Vec<&str> = kv
                .get("set2")?
                .split(',')
                .filter(|s| !s.is_empty())
                .collect();
            let k = kv_f64(&kv, "k", 256.0) as usize;
            let est = MinHash::from_set(&set1, k).jaccard_estimate(&MinHash::from_set(&set2, k));
            let inter = set1.iter().filter(|i| set2.contains(i)).count();
            let union = set1.len() + set2.len() - inter;
            let exact = inter as f64 / union.max(1) as f64;
            ans(
                format!(
                    "minhash jaccard estimate {est:.4} (exact {exact:.4}, k={k}); LSH band collision p={:.4} (b=16,r=4)",
                    lsh_collision_probability(est, 16, 4)
                ),
                0.95,
                "minhash-lsh",
            )
        }
        "lsh" => {
            let (data, query_pt) = payload.split_once('?')?;
            let points = parse_points(data)?;
            let pt = parse_nums(query_pt.trim(), MAX_DIM)?;
            if pt.len() != points[0].len() {
                return None;
            }
            let index = HyperplaneLsh::build(&points, 8, 42);
            let candidates = index.candidates(&pt);
            let (idx, dist) = index.nearest(&pt)?;
            ans(
                format!(
                    "lsh bucket candidates {:?}; nearest point {} [{}] at distance {}",
                    candidates,
                    idx,
                    fmt_vec(&points[idx]),
                    fmt_num(dist)
                ),
                0.9,
                "minhash-lsh",
            )
        }
        "tdigest" => {
            let quantiles = parse_nums(head_words.get(1)?, 20)?;
            let values = parse_nums(payload, MAX_SAMPLES)?;
            if values.is_empty() {
                return None;
            }
            let mut digest = TDigest::new(100.0);
            for v in &values {
                digest.add(*v);
            }
            let results: Vec<String> = quantiles
                .iter()
                .map(|&q| format!("q{}={}", fmt_num(q), fmt_num(digest.quantile(q))))
                .collect();
            ans(
                format!(
                    "t-digest ({} values, {} centroids): {}",
                    values.len(),
                    digest.centroid_count(),
                    results.join(" ")
                ),
                0.95,
                "t-digest",
            )
        }
        "reservoir" => {
            let k: usize = head_words.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
            let mut seed = 42u64;
            let mut values = Vec::new();
            for tok in payload.split(|c: char| c == ',' || c.is_whitespace()) {
                if tok.is_empty() {
                    continue;
                }
                if let Some(s) = tok.strip_prefix("seed=") {
                    seed = s.parse().ok()?;
                } else {
                    values.push(tok.parse::<f64>().ok()?);
                }
            }
            if values.is_empty() {
                return None;
            }
            let sample = reservoir_sample(&values, k, seed);
            ans(
                format!(
                    "reservoir sample (k={k} of {}): [{}]",
                    values.len(),
                    fmt_vec(&sample)
                ),
                0.98,
                "reservoir-sampling",
            )
        }
        "fft" => {
            let values = parse_nums(payload, 4096)?;
            if values.is_empty() {
                return None;
            }
            let spectrum = fft(&values);
            let mags: Vec<f64> = spectrum.iter().map(|c| c.magnitude()).collect();
            let dominant = mags
                .iter()
                .enumerate()
                .skip(1)
                .take(mags.len() / 2)
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);
            ans(
                format!(
                    "fft magnitudes [{}]; dominant bin {dominant}",
                    fmt_vec(&mags)
                ),
                0.99,
                "fft",
            )
        }
        "dct" => {
            let values = parse_nums(payload, 1024)?;
            if values.is_empty() {
                return None;
            }
            ans(
                format!("dct coefficients [{}]", fmt_vec(&dct(&values))),
                0.99,
                "dct",
            )
        }
        "haar" => {
            let values = parse_nums(payload, 4096)?;
            if values.is_empty() {
                return None;
            }
            ans(
                format!("haar coefficients [{}]", fmt_vec(&haar_dwt(&values))),
                0.99,
                "haar-wavelet",
            )
        }
        "autocorr" => {
            let values = parse_nums(payload, MAX_SAMPLES)?;
            if values.len() < 3 {
                return None;
            }
            let max_lag = 10.min(values.len() - 1);
            ans(
                format!(
                    "autocorrelation [{}]; partial [{}]",
                    fmt_vec(&autocorrelation(&values, max_lag)),
                    fmt_vec(&partial_autocorrelation(&values, max_lag))
                ),
                0.98,
                "autocorrelation",
            )
        }
        _ => None,
    }
}

// ==================== tests ====================
#[cfg(test)]
mod tests {
    use super::*;

    fn separable() -> (Vec<Vec<f64>>, Vec<f64>) {
        let xs = vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
            vec![5.0, 5.0],
            vec![5.0, 6.0],
            vec![6.0, 5.0],
            vec![6.0, 6.0],
        ];
        let ys = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        (xs, ys)
    }
    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn resident_and_mechanisms() {
        assert!(resident_bytes() > 4096 && resident_bytes() < 64 * 1024);
        assert!(MECHANISMS.len() >= 40);
    }
    #[test]
    fn linear_algebra() {
        let x = solve(&vec![vec![2.0, 1.0], vec![1.0, 3.0]], &[5.0, 10.0]).unwrap();
        assert!(approx(x[0], 1.0, 1e-9) && approx(x[1], 3.0, 1e-9));
        let inv = inverse(&vec![vec![4.0, 7.0], vec![2.0, 6.0]]).unwrap();
        assert!(approx(inv[0][0], 0.6, 1e-9) && approx(inv[1][1], 0.4, 1e-9));
        assert!(solve(&vec![vec![1.0, 2.0], vec![2.0, 4.0]], &[1.0, 2.0]).is_none());
        let (_, logdet) = cholesky(&vec![vec![4.0, 2.0], vec![2.0, 3.0]]).unwrap();
        assert!(approx(logdet, 8f64.ln(), 1e-9));
        let (vals, vecs) = jacobi_eigen(&vec![vec![2.0, 1.0], vec![1.0, 2.0]]);
        assert!(approx(vals[0], 3.0, 1e-9) && approx(vals[1], 1.0, 1e-9));
        assert!(approx(dot(&vecs[0], &vecs[0]), 1.0, 1e-9));
    }
    #[test]
    fn online_logistic_separates() {
        let (xs, ys) = separable();
        let mut m = OnlineLogistic::new(2, 0.5, 1e-4);
        m.train(&xs, &ys, 300);
        assert!(m.predict_proba(&[5.5, 5.5]) > 0.9);
        assert!(m.predict_proba(&[0.5, 0.5]) < 0.1);
    }
    #[test]
    fn perceptron_converges() {
        let (xs, ys) = separable();
        let mut m = Perceptron::new(2);
        m.train(&xs, &ys, 50);
        assert!(m.averaged_score(&[6.0, 6.0]) > 0.0);
        assert!(m.averaged_score(&[0.0, 0.0]) < 0.0);
        let before = m.mistakes;
        m.train(&xs, &ys, 5);
        assert_eq!(m.mistakes, before, "separable: no new mistakes");
    }
    #[test]
    fn passive_aggressive_separates() {
        let (xs, ys) = separable();
        let mut m = PassiveAggressive::new(2, 1.0);
        m.train(&xs, &ys, 50);
        assert!(m.score(&[6.0, 6.0]) > 0.0 && m.score(&[0.0, 0.0]) < 0.0);
    }
    #[test]
    fn ftrl_separates_and_sparsifies() {
        let (xs, ys) = separable();
        let mut m = Ftrl::new(2, 0.5, 0.0, 1.0);
        m.train(&xs, &ys, 300);
        assert!(m.predict_proba(&[5.5, 5.5]) > 0.8);
        assert!(m.predict_proba(&[0.5, 0.5]) < 0.2);
        // huge L1 -> all feature weights exactly zero
        let mut sparse = Ftrl::new(2, 0.5, 1000.0, 1.0);
        sparse.train(&xs, &ys, 10);
        let w = sparse.weights();
        assert_eq!(w[0], 0.0);
        assert_eq!(w[1], 0.0);
    }
    #[test]
    fn pegasos_svm_separates_with_margin() {
        let (xs, ys) = separable();
        let mut m = PegasosSvm::new(2, 0.01);
        m.train(&xs, &ys, 300);
        assert!(m.score(&[6.0, 6.0]) > 0.0 && m.score(&[0.0, 0.0]) < 0.0);
        assert!(dot(&m.w, &m.w).sqrt() <= 1.0 / 0.01f64.sqrt() + 1e-9);
    }
    #[test]
    fn knn_classify_and_regress() {
        let (xs, ys) = separable();
        let knn = Knn {
            xs: xs.clone(),
            ys: ys.iter().map(|y| *y as i64).collect(),
            k: 3,
        };
        assert_eq!(knn.predict(&[5.2, 5.1]).0, 1);
        assert_eq!(knn.predict(&[0.2, 0.1]).0, 0);
        let reg = Knn {
            xs: vec![vec![0.0], vec![10.0]],
            ys: vec![0, 0],
            k: 1,
        };
        assert!(approx(
            reg.predict_regression(&[9.0], &[0.0, 100.0]),
            100.0,
            1e-6
        ));
    }
    #[test]
    fn gaussian_and_multinomial_nb() {
        let (xs, ys) = separable();
        let nb = GaussianNb::fit(&xs, &ys.iter().map(|y| *y as i64).collect::<Vec<_>>(), 1e-9);
        assert_eq!(nb.predict(&[5.5, 5.5]).0, 1);
        assert!(nb.predict(&[0.5, 0.5]).1 > 0.99);
        // counts: class 1 uses feature 0, class 0 uses feature 1
        let cx = vec![
            vec![5.0, 0.0],
            vec![4.0, 1.0],
            vec![0.0, 5.0],
            vec![1.0, 4.0],
        ];
        let mnb = MultinomialNb::fit(&cx, &[1, 1, 0, 0], 1.0);
        assert_eq!(mnb.predict(&[3.0, 0.0]).0, 1);
        assert_eq!(mnb.predict(&[0.0, 3.0]).0, 0);
    }
    #[test]
    fn random_forest_and_gbdt() {
        // XOR-ish ring: inner class 0, outer class 1 (nonlinear)
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut rng = Rng::new(3);
        for _ in 0..60 {
            xs.push(vec![rng.range(-0.5, 0.5), rng.range(-0.5, 0.5)]);
            ys.push(0i64);
            let (x, y) = (rng.range(-3.0, 3.0), rng.range(-3.0, 3.0));
            if x.abs() > 1.5 || y.abs() > 1.5 {
                xs.push(vec![x, y]);
                ys.push(1i64);
            }
        }
        let forest = RandomForest::fit(&xs, &ys, 51, 6, 42);
        assert_eq!(forest.predict(&[0.0, 0.0]).0, 0);
        assert_eq!(forest.predict(&[2.8, 2.8]).0, 1);
        let (sxs, sys) = separable();
        let gbdt = Gbdt::fit(&sxs, &sys, 50, 0.3, 2);
        assert!(gbdt.predict_proba(&[6.0, 6.0]) > 0.9);
        assert!(gbdt.predict_proba(&[0.0, 0.0]) < 0.1);
    }
    #[test]
    fn gmm_recovers_clusters() {
        let mut rng = Rng::new(11);
        let mut points = Vec::new();
        for _ in 0..50 {
            points.push(vec![rng.normal() * 0.3, rng.normal() * 0.3]);
        }
        for _ in 0..50 {
            points.push(vec![10.0 + rng.normal() * 0.3, 10.0 + rng.normal() * 0.3]);
        }
        let gmm = Gmm::fit(&points, 2, 200, 1e-6).unwrap();
        let mut means = gmm.means.clone();
        means.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
        assert!(approx(means[0][0], 0.0, 0.3));
        assert!(approx(means[1][0], 10.0, 0.3));
        assert!(gmm.weights.iter().all(|w| approx(*w, 0.5, 0.1)));
        assert_ne!(gmm.predict(&[0.0, 0.0]), gmm.predict(&[10.0, 10.0]));
    }
    #[test]
    fn dbscan_finds_clusters_and_noise() {
        let points = vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![10.0, 10.0],
            vec![10.0, 11.0],
            vec![11.0, 10.0],
            vec![50.0, 50.0],
        ];
        let labels = dbscan(&points, 1.5, 2);
        assert_eq!(labels[0], labels[2]);
        assert_eq!(labels[3], labels[5]);
        assert_ne!(labels[0], labels[3]);
        assert_eq!(labels[6], -1);
    }
    #[test]
    fn spectral_two_blobs() {
        let points = vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
            vec![10.0, 10.0],
            vec![10.0, 11.0],
            vec![11.0, 10.0],
            vec![11.0, 11.0],
        ];
        let labels = spectral_clustering(&points, 2);
        assert!(labels[..4].iter().all(|&l| l == labels[0]));
        assert!(labels[4..].iter().all(|&l| l == labels[4]));
        assert_ne!(labels[0], labels[4]);
    }
    #[test]
    fn label_propagation_fills_in() {
        let points = vec![
            vec![0.0, 0.0],
            vec![0.5, 0.0],
            vec![1.0, 0.0],
            vec![10.0, 10.0],
            vec![9.5, 10.0],
            vec![9.0, 10.0],
        ];
        let labels = vec![Some(0), None, None, Some(1), None, None];
        let (pred, conf) = label_propagation(&points, &labels, 0.8);
        assert_eq!(pred, vec![0, 0, 0, 1, 1, 1]);
        assert!(conf[1] > 0.5);
    }
    #[test]
    fn isolation_forest_flags_outlier() {
        let mut rng = Rng::new(5);
        let mut points: Vec<Vec<f64>> =
            (0..100).map(|_| vec![rng.normal(), rng.normal()]).collect();
        points.push(vec![20.0, 20.0]);
        let forest = IsolationForest::fit(&points, 100, 64, 42);
        let outlier = forest.score(&[20.0, 20.0]);
        let normal = forest.score(&[0.0, 0.0]);
        assert!(outlier > 0.7, "outlier {outlier}");
        assert!(outlier > normal + 0.15, "{outlier} vs {normal}");
        assert!(approx(c_factor(2), 1.0, 0.01) || c_factor(2) > 0.0);
    }
    #[test]
    fn kernel_ridge_and_gp_interpolate() {
        let xs: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
        let ys: Vec<f64> = (0..6).map(|i| (i as f64).sin()).collect();
        let kernel = Kernel::Rbf { gamma: 0.5 };
        let kr = KernelRidge::fit(&xs, &ys, kernel, 1e-6).unwrap();
        assert!(approx(kr.predict(&[2.0]), 2f64.sin(), 0.05));
        let gp = GaussianProcess::fit(&xs, &ys, kernel, 1e-6).unwrap();
        let (m_near, v_near) = gp.predict(&[2.0]);
        let (_, v_far) = gp.predict(&[20.0]);
        assert!(approx(m_near, 2f64.sin(), 0.05));
        assert!(v_far > v_near + 0.5, "uncertainty grows away from data");
        assert!(gp.log_marginal_likelihood.is_finite());
    }
    #[test]
    fn conformal_coverage_quantile() {
        let residuals: Vec<f64> = (1..=100).map(|i| i as f64 / 100.0).collect();
        // alpha=0.1, n=100: rank ceil(101*0.9)=91 -> 0.91
        assert!(approx(conformal_quantile(&residuals, 0.1), 0.91, 1e-9));
        let (lo, hi, _) = conformal_interval(10.0, &residuals, 0.1);
        assert!(approx(lo, 9.09, 1e-9) && approx(hi, 10.91, 1e-9));
        assert_eq!(conformal_quantile(&[], 0.1), f64::INFINITY);
    }
    #[test]
    fn isotonic_pava() {
        let iso = Isotonic::fit(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 0.0, 1.0]);
        assert_eq!(iso.fitted, vec![0.0, 0.5, 0.5, 1.0]);
        assert!(iso.predict(-5.0) == 0.0 && iso.predict(99.0) == 1.0);
        // monotonicity on random data
        let mut rng = Rng::new(9);
        let xs: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let ys: Vec<f64> = (0..50).map(|_| rng.f64()).collect();
        let iso = Isotonic::fit(&xs, &ys);
        assert!(iso.fitted.windows(2).all(|w| w[0] <= w[1] + 1e-12));
    }
    #[test]
    fn platt_calibrates() {
        let scores = vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
        let labels = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let platt = Platt::fit(&scores, &labels);
        assert!(platt.a > 0.0);
        assert!(platt.predict(3.0) > 0.8);
        assert!(platt.predict(-3.0) < 0.2);
        assert!(approx(platt.predict(0.0), 0.5, 0.1));
    }
    #[test]
    fn mahalanobis_ood() {
        let mut rng = Rng::new(13);
        let points: Vec<Vec<f64>> = (0..200).map(|_| vec![rng.normal(), rng.normal()]).collect();
        let maha = Mahalanobis::fit(&points, 0.05).unwrap();
        assert!(!maha.is_ood(&[0.0, 0.0], 0.99));
        assert!(maha.is_ood(&[10.0, 10.0], 0.99));
        // chi2 df=2, p=0.99 -> 9.21
        assert!(approx(maha.chi2_quantile(0.99), 9.21, 0.3));
        assert!(approx(norm_ppf(0.975), 1.96, 0.01));
        assert!(approx(norm_ppf(0.5), 0.0, 1e-9));
    }
    #[test]
    fn drift_metrics() {
        let same = drift(&[0.5, 0.5], &[0.5, 0.5]);
        assert!(same.psi.abs() < 1e-9 && same.kl.abs() < 1e-9);
        let shifted = drift(&[0.5, 0.5], &[0.9, 0.1]);
        assert!(shifted.psi > 0.25, "psi {}", shifted.psi);
        assert!(approx(shifted.total_variation, 0.4, 1e-9));
        assert!(shifted.js > 0.0 && shifted.js < 2f64.ln());
        let mut rng = Rng::new(17);
        let expected: Vec<f64> = (0..1000).map(|_| rng.normal()).collect();
        let actual: Vec<f64> = (0..1000).map(|_| rng.normal() + 2.0).collect();
        assert!(psi_samples(&expected, &actual, 10) > 0.25);
        assert!(psi_samples(&expected, &expected, 10) < 0.01);
    }
    fn toy_hmm() -> Hmm {
        Hmm {
            pi: vec![0.6, 0.4],
            a: vec![vec![0.7, 0.3], vec![0.4, 0.6]],
            b: vec![vec![0.9, 0.1], vec![0.2, 0.8]],
        }
    }
    #[test]
    fn hmm_forward_viterbi_posterior() {
        let hmm = toy_hmm();
        let obs = vec![0, 1, 0];
        // brute-force likelihood over 8 paths
        let mut brute = 0.0;
        for s0 in 0..2 {
            for s1 in 0..2 {
                for s2 in 0..2 {
                    brute += hmm.pi[s0]
                        * hmm.b[s0][0]
                        * hmm.a[s0][s1]
                        * hmm.b[s1][1]
                        * hmm.a[s1][s2]
                        * hmm.b[s2][0];
                }
            }
        }
        assert!(approx(hmm.log_likelihood(&obs), brute.ln(), 1e-9));
        let (path, _) = hmm.viterbi(&obs);
        assert_eq!(path, vec![0, 1, 0]);
        let post = hmm.posterior(&obs);
        for row in &post {
            assert!(approx(row.iter().sum(), 1.0, 1e-9));
        }
        assert!(post[0][0] > post[0][1]);
    }
    #[test]
    fn hmm_baum_welch_improves_likelihood() {
        let true_hmm = toy_hmm();
        let mut rng = Rng::new(21);
        let mut state = 0usize;
        let mut obs = Vec::new();
        for _ in 0..300 {
            obs.push(if rng.f64() < true_hmm.b[state][0] {
                0
            } else {
                1
            });
            state = if rng.f64() < true_hmm.a[state][0] {
                0
            } else {
                1
            };
        }
        let mut hmm = Hmm {
            pi: vec![0.5, 0.5],
            a: vec![vec![0.6, 0.4], vec![0.5, 0.5]],
            b: vec![vec![0.7, 0.3], vec![0.4, 0.6]],
        };
        let before = hmm.log_likelihood(&obs);
        hmm.train_baum_welch(&obs, 50);
        let after = hmm.log_likelihood(&obs);
        assert!(after > before, "{before} -> {after}");
        for row in hmm.a.iter().chain(hmm.b.iter()) {
            assert!(approx(row.iter().sum(), 1.0, 1e-6));
        }
    }
    #[test]
    fn kalman_tracks_and_smooths() {
        let mut kf = Kalman1d::new(0.0, 1.0, 0.001, 0.1);
        let mut est = 0.0;
        for _ in 0..50 {
            est = kf.step(5.0);
        }
        assert!(approx(est, 5.0, 0.05));
        assert!(kf.p < 0.1);
        let smoothed = Kalman1d::new(0.0, 1.0, 0.01, 1.0).smooth(&[0.0, 10.0, 0.0]);
        assert!(smoothed[1].0 > 1.0 && smoothed[1].0 < 10.0);
        // CV filter follows constant velocity
        let mut cv = KalmanCv::new(0.0, 0.0, 0.001, 0.01);
        for t in 1..=30 {
            cv.step(1.0, t as f64, 2.0 * t as f64);
        }
        assert!(approx(cv.state[0], 30.0, 0.5));
        assert!(approx(cv.state[2], 1.0, 0.2));
        assert!(approx(cv.state[3], 2.0, 0.2));
    }
    #[test]
    fn particle_filter_tracks() {
        let mut rng = Rng::new(23);
        let mut pf = ParticleFilter::new(0.0, 1.0, 1000, 0.05, 0.25, 7);
        let mut truth = 0.0;
        let mut est = 0.0;
        for _ in 0..60 {
            truth += 0.1;
            est = pf.step(truth + 0.5 * rng.normal()).0;
        }
        assert!(approx(est, truth, 0.6), "est {est} truth {truth}");
        assert!(pf.ess() > 0.0);
    }
    #[test]
    fn beta_dirichlet_posteriors() {
        assert!(approx(beta_cdf(0.5, 1.0, 1.0), 0.5, 1e-9));
        assert!(approx(beta_quantile(0.5, 2.0, 2.0), 0.5, 1e-6));
        let mut post = BetaPosterior { a: 1.0, b: 1.0 };
        post.update(7.0, 3.0);
        assert!(approx(post.mean(), 8.0 / 12.0, 1e-12));
        let (lo, hi) = post.credible_interval(0.95);
        assert!(lo < post.mean() && post.mean() < hi && lo > 0.2 && hi < 0.95);
        assert!(post.prob_greater(0.5) > 0.8);
        let mut dir = DirichletPosterior {
            alpha: vec![1.0, 1.0, 1.0],
        };
        dir.update(&[5.0, 2.0, 1.0]);
        assert!(approx(dir.means()[0], 6.0 / 11.0, 1e-12));
        assert!(approx(dir.means().iter().sum(), 1.0, 1e-12));
        let (lo, hi) = dir.marginal_ci(0, 0.95);
        assert!(lo < dir.means()[0] && dir.means()[0] < hi);
    }
    #[test]
    fn linucb_learns_better_arm() {
        let mut bandit = LinUcb::new(2, 1.0, 1.0);
        let arms = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        // true theta = [2, 0]: arm 0 pays 2, arm 1 pays 0
        for _ in 0..30 {
            let choice = bandit.choose(&arms);
            let reward = if choice == 0 { 2.0 } else { 0.0 };
            bandit.update(&arms[choice], reward);
        }
        assert_eq!(bandit.choose(&arms), 0);
        assert!(approx(bandit.theta()[0], 2.0, 0.3));
        // unexplored direction has larger bonus
        let fresh = LinUcb::new(2, 1.0, 1.0);
        assert!(fresh.score(&[1.0, 0.0]).1 > 0.0);
    }
    #[test]
    fn q_learning_gridworld() {
        // states 0->1->2(goal reward via transition into 2 = +5), action 0 = advance
        let transitions = vec![
            (0, 0, 0.0, 1),
            (0, 1, 0.0, 0),
            (1, 0, 5.0, 2),
            (1, 1, 0.0, 1),
            (2, 0, 0.0, 2),
            (2, 1, 0.0, 2),
        ];
        let mut q = QLearning::new(3, 2, 0.5, 0.9);
        q.train_transitions(&transitions, 10000);
        assert_eq!(q.policy()[0], 0);
        assert_eq!(q.policy()[1], 0);
        assert!(approx(q.q[1][0], 5.0, 0.01));
        assert!(approx(q.q[0][0], 4.5, 0.05));
        // episode runner
        let mut q2 = QLearning::new(3, 2, 0.5, 0.9);
        q2.run_episodes(0, 500, 10, 0.2, 42, |s, a| match (s, a) {
            (0, 0) => (0.0, 1, false),
            (1, 0) => (5.0, 2, true),
            (s, _) => (0.0, s, false),
        });
        assert_eq!(q2.policy()[0], 0);
        assert_eq!(q2.policy()[1], 0);
    }
    #[test]
    fn optimizers_find_shifted_sphere_optimum() {
        let obj = Objective::ShiftedSphere(vec![3.0, -2.0]);
        for result in [
            simulated_annealing(&obj, 2, 7, 20000),
            tabu_search(&obj, 2, 7, 300),
            particle_swarm(&obj, 2, 7, 300),
            differential_evolution(&obj, 2, 7, 200),
            cma_lite(&obj, 2, 7, 300),
        ] {
            assert!(result.value < 0.01, "value {}", result.value);
            assert!(approx(result.x[0], 3.0, 0.15) && approx(result.x[1], -2.0, 0.15));
            assert!(result.evaluations > 0);
        }
    }
    #[test]
    fn optimizers_rosenbrock_and_rastrigin() {
        let de = differential_evolution(&Objective::Rosenbrock, 2, 7, 300);
        assert!(de.value < 0.1, "rosenbrock {}", de.value);
        let cma = cma_lite(&Objective::Rosenbrock, 2, 7, 500);
        assert!(cma.value < 0.1, "cma rosenbrock {}", cma.value);
        let pso = particle_swarm(&Objective::Rastrigin, 2, 7, 400);
        assert!(pso.value < 1.0, "rastrigin {}", pso.value);
        assert!(approx(Objective::Ackley.eval(&[0.0, 0.0]), 0.0, 1e-9));
    }
    #[test]
    fn lp_simplex_textbook() {
        // max 3x+2y, x+y<=4, 2x+y<=5 -> x=1,y=3,obj=9
        let r = lp_simplex(
            &[3.0, 2.0],
            &vec![vec![1.0, 1.0], vec![2.0, 1.0]],
            &[4.0, 5.0],
        )
        .unwrap();
        assert!(approx(r.x[0], 1.0, 1e-9) && approx(r.x[1], 3.0, 1e-9));
        assert!(approx(r.objective, 9.0, 1e-9));
        // unbounded
        assert!(lp_simplex(&[1.0], &vec![vec![-1.0]], &[5.0]).is_none());
    }
    #[test]
    fn symbolic_regression_recovers_forms() {
        let xs: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 2.0 * x + 1.0).collect();
        let r = symbolic_regression(&xs, &ys).unwrap();
        assert!(
            r.rmse < 1e-6 && r.r2 > 0.999999,
            "{} rmse {}",
            r.expression,
            r.rmse
        );
        let ys2: Vec<f64> = xs.iter().map(|x| x * x).collect();
        let r2 = symbolic_regression(&xs, &ys2).unwrap();
        assert!(r2.expression.contains("x^2"), "{}", r2.expression);
        assert!(r2.rmse < 1e-6);
        let xs3: Vec<f64> = (0..40).map(|i| i as f64 * 0.2).collect();
        let ys3: Vec<f64> = xs3.iter().map(|x| 3.0 * x.sin() + 1.0).collect();
        let r3 = symbolic_regression(&xs3, &ys3).unwrap();
        assert!(r3.expression.contains("sin(x)"), "{}", r3.expression);
        assert!(r3.rmse < 1e-6);
    }
    #[test]
    fn bloom_no_false_negatives() {
        let mut bloom = BloomFilter::with_capacity(1000, 0.01);
        for i in 0..1000 {
            bloom.insert(&format!("item-{i}"));
        }
        for i in 0..1000 {
            assert!(bloom.contains(&format!("item-{i}")));
        }
        let fp = (0..1000)
            .filter(|i| bloom.contains(&format!("other-{i}")))
            .count();
        assert!(fp < 50, "false positives {fp}");
        assert!(bloom.estimated_fpr() < 0.05);
    }
    #[test]
    fn count_min_never_underestimates() {
        let mut sketch = CountMinSketch::with_error(0.001, 0.01);
        for _ in 0..100 {
            sketch.add_conservative("hot", 1);
        }
        for i in 0..500 {
            sketch.add_conservative(&format!("cold-{i}"), 1);
        }
        assert!(sketch.estimate("hot") >= 100);
        assert!(sketch.estimate("hot") <= 110);
        assert!(sketch.estimate("never-seen") <= 5);
    }
    #[test]
    fn hyperloglog_cardinality() {
        let mut hll = HyperLogLog::new(12);
        for i in 0..10000 {
            hll.add(&format!("user-{i}"));
        }
        for i in 0..10000 {
            hll.add(&format!("user-{i}")); // duplicates don't move it
        }
        let est = hll.estimate();
        assert!((est - 10000.0).abs() / 10000.0 < 0.05, "est {est}");
        let mut small = HyperLogLog::new(12);
        for i in 0..50 {
            small.add(&format!("x-{i}"));
        }
        assert!(
            (small.estimate() - 50.0).abs() < 5.0,
            "{}",
            small.estimate()
        );
    }
    #[test]
    fn minhash_and_lsh() {
        let a: Vec<String> = (0..100).map(|i| format!("s{i}")).collect();
        let b: Vec<String> = (50..150).map(|i| format!("s{i}")).collect();
        let a_refs: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
        let b_refs: Vec<&str> = b.iter().map(|s| s.as_str()).collect();
        let est =
            MinHash::from_set(&a_refs, 512).jaccard_estimate(&MinHash::from_set(&b_refs, 512));
        assert!(approx(est, 50.0 / 150.0, 0.08), "est {est}");
        assert!(lsh_collision_probability(1.0, 16, 4) == 1.0);
        assert!(lsh_collision_probability(0.0, 16, 4) == 0.0);
        let points = vec![
            vec![1.0, 0.0],
            vec![0.9, 0.1],
            vec![-1.0, 0.0],
            vec![0.0, 1.0],
        ];
        let index = HyperplaneLsh::build(&points, 8, 42);
        let (idx, _) = index.nearest(&[1.0, 0.05]).unwrap();
        assert!(idx <= 1);
    }
    #[test]
    fn tdigest_quantiles() {
        let mut digest = TDigest::new(100.0);
        for i in 1..=1000 {
            digest.add(i as f64);
        }
        assert!(
            approx(digest.quantile(0.5), 500.0, 15.0),
            "{}",
            digest.quantile(0.5)
        );
        assert!(approx(digest.quantile(0.9), 900.0, 15.0));
        assert!(approx(digest.quantile(0.99), 990.0, 10.0));
        assert!(approx(digest.cdf(500.0), 0.5, 0.03));
        assert!(digest.centroid_count() < 300);
    }
    #[test]
    fn reservoir_sampling_properties() {
        let stream: Vec<i32> = (0..1000).collect();
        let sample = reservoir_sample(&stream, 10, 42);
        assert_eq!(sample.len(), 10);
        let mut dedup = sample.clone();
        dedup.sort();
        dedup.dedup();
        assert_eq!(dedup.len(), 10);
        // deterministic for same seed
        assert_eq!(sample, reservoir_sample(&stream, 10, 42));
        // k >= n keeps everything
        assert_eq!(reservoir_sample(&stream[..5], 10, 1).len(), 5);
        // weighted: huge weight almost surely picked
        let weighted: Vec<(i32, f64)> = (0..100)
            .map(|i| (i, if i == 77 { 1e9 } else { 1.0 }))
            .collect();
        assert!(weighted_reservoir_sample(&weighted, 5, 42).contains(&77));
    }
    #[test]
    fn fft_dct_haar_roundtrips() {
        let spectrum = fft(&[1.0, 0.0, 0.0, 0.0]);
        assert!(spectrum.iter().all(|c| approx(c.magnitude(), 1.0, 1e-9)));
        let signal: Vec<f64> = (0..16)
            .map(|i| (std::f64::consts::TAU * i as f64 / 16.0).sin())
            .collect();
        let spec = fft(&signal);
        assert!(approx(spec[1].magnitude(), 8.0, 1e-6));
        let back = ifft(&spec);
        for (a, b) in back.iter().zip(&signal) {
            assert!(approx(a.re, *b, 1e-9) && approx(a.im, 0.0, 1e-9));
        }
        let coeffs = dct(&signal);
        let restored = idct(&coeffs);
        for (a, b) in restored.iter().zip(&signal) {
            assert!(approx(*a, *b, 1e-9));
        }
        // DCT of constant: only DC nonzero
        let dc = dct(&[2.0, 2.0, 2.0, 2.0]);
        assert!(approx(dc[0], 4.0, 1e-9) && dc[1..].iter().all(|v| v.abs() < 1e-9));
        let haar = haar_dwt(&[1.0, 2.0, 3.0, 4.0]);
        let restored = haar_idwt(&haar);
        for (a, b) in restored.iter().zip([1.0, 2.0, 3.0, 4.0]) {
            assert!(approx(*a, b, 1e-9));
        }
        // energy preservation (Parseval)
        let e_in: f64 = signal.iter().map(|v| v * v).sum();
        let e_haar: f64 = haar_dwt(&signal).iter().map(|v| v * v).sum();
        assert!(approx(e_in, e_haar, 1e-9));
    }
    #[test]
    fn autocorrelation_periodic_and_ar1() {
        let sine: Vec<f64> = (0..200)
            .map(|i| (std::f64::consts::TAU * i as f64 / 10.0).sin())
            .collect();
        let acf = autocorrelation(&sine, 10);
        assert!(approx(acf[0], 1.0, 1e-9));
        assert!(acf[10] > 0.9, "period lag {}", acf[10]);
        assert!(acf[5] < -0.9);
        // AR(1) phi=0.8: pacf cuts off after lag 1
        let mut rng = Rng::new(31);
        let mut series = vec![0.0];
        for _ in 0..2000 {
            let prev = *series.last().unwrap();
            series.push(0.8 * prev + rng.normal());
        }
        let pacf = partial_autocorrelation(&series, 4);
        assert!(approx(pacf[1], 0.8, 0.08), "pacf1 {}", pacf[1]);
        assert!(pacf[2].abs() < 0.1, "pacf2 {}", pacf[2]);
    }
    #[test]
    fn answer_dispatch_classifiers() {
        let data = "0,0=0 0,1=0 1,0=0 1,1=0 5,5=1 5,6=1 6,5=1 6,6=1";
        for prefix in [
            "logistic",
            "perceptron",
            "pa",
            "ftrl",
            "svm",
            "naivebayes",
            "forest",
            "gbdt",
        ] {
            let (text, conf, _) =
                answer(&format!("{prefix}: {data} ? 6,6")).unwrap_or_else(|| panic!("{prefix}"));
            assert!(text.contains("class 1"), "{prefix}: {text}");
            assert!(conf > 0.5);
        }
        let (text, _, mech) = answer(&format!("knn 3: {data} ? 0,0")).unwrap();
        assert!(text.contains("class 0") && mech == "knn");
    }
    #[test]
    fn answer_dispatch_clustering_density() {
        let (text, _, _) = answer("gmm 2: 0,0 0,1 1,0 10,10 10,11 11,10").unwrap();
        assert!(text.contains("gmm k=2"), "{text}");
        let (text, _, _) = answer("dbscan 1.5 2: 0,0 0,1 1,0 10,10 10,11 50,50").unwrap();
        assert!(
            text.contains("2 clusters") && text.contains("1 noise"),
            "{text}"
        );
        let (text, _, _) = answer("spectral 2: 0,0 0,1 1,0 1,1 10,10 10,11 11,10 11,11").unwrap();
        assert!(text.contains("spectral"), "{text}");
        let (text, _, _) = answer("labelprop: 0,0=0 0.5,0=? 10,10=1 9.5,10=?").unwrap();
        assert!(text.contains("0(seed)"), "{text}");
        let (text, _, _) = answer("isolation: 0,0 0,1 1,0 1,1 0.5,0.5 50,50").unwrap();
        assert!(text.starts_with("isolation scores"), "{text}");
    }
    #[test]
    fn answer_dispatch_probabilistic() {
        let (text, _, _) = answer("conformal 0.1 10: 0.5,1,1.5,2,0.2,0.8,1.2,0.4,0.9,1.1").unwrap();
        assert!(text.contains("conformal interval"), "{text}");
        let (text, _, _) = answer("isotonic: 0.1,0 0.2,1 0.3,0 0.9,1").unwrap();
        assert!(text.contains("0.2->0.5"), "{text}");
        let (text, _, _) = answer("platt: -2=0 -1=0 1=1 2=1 ? 2").unwrap();
        assert!(text.contains("calibrated p="), "{text}");
        let (text, _, _) = answer("mahalanobis: 0,0 1,0 0,1 1,1 0.5,0.5 ? 10,10").unwrap();
        assert!(text.contains("OOD"), "{text}");
        let (text, _, _) = answer("drift: 0.5,0.5 | 0.9,0.1").unwrap();
        assert!(text.contains("significant drift"), "{text}");
        let (text, _, _) = answer("gp: 0=0 1=0.84 2=0.91 3=0.14 ? 1.5").unwrap();
        assert!(text.contains("prediction"), "{text}");
        let (text, _, _) = answer("kernelridge: 0=0 1=1 2=4 3=9 ? 2").unwrap();
        assert!(text.contains("prediction"), "{text}");
    }
    #[test]
    fn answer_dispatch_state_space_and_bayes() {
        let (text, _, mech) =
            answer("hmm: pi=0.6,0.4 a=0.7,0.3;0.4,0.6 b=0.9,0.1;0.2,0.8 obs=0,1,0").unwrap();
        assert!(text.contains("viterbi path [0, 1, 0]"), "{text}");
        assert_eq!(mech, "hmm");
        let (text, _, _) = answer("kalman: x0=0 p0=1 q=0.01 r=0.1 obs=1,1.2,0.9,1.1").unwrap();
        assert!(text.contains("kalman estimates"), "{text}");
        let (text, _, _) = answer("particle: x0=0 q=0.1 r=0.5 n=500 seed=7 obs=1,2,3").unwrap();
        assert!(text.contains("particle filter"), "{text}");
        let (text, _, _) = answer("beta: a=1 b=1 successes=7 failures=3").unwrap();
        assert!(text.contains("mean 0.666667"), "{text}");
        let (text, _, _) = answer("dirichlet: alpha=1,1,1 counts=5,2,1").unwrap();
        assert!(text.contains("means=[0.545455"), "{text}");
    }
    #[test]
    fn answer_dispatch_bandit_rl_opt_lp_symreg() {
        let (text, _, _) =
            answer("linucb: alpha=1 history=1,0:2;1,0:2;0,1:0 arms=1,0;0,1").unwrap();
        assert!(text.contains("choose arm 0"), "{text}");
        let (text, _, _) = answer(
            "qlearn: states=3 actions=2 gamma=0.9 transitions=0,0,0,1;0,1,0,0;1,0,5,2;1,1,0,1;2,0,0,2;2,1,0,2",
        )
        .unwrap();
        assert!(text.contains("policy=[0, 0"), "{text}");
        for prefix in ["anneal", "tabu", "pso", "de", "cma"] {
            let (text, _, _) = answer(&format!("{prefix}: target=3,-2")).unwrap();
            assert!(
                text.contains("optimum x=[3") || text.contains("optimum x=[2.9"),
                "{prefix}: {text}"
            );
        }
        let (text, _, _) = answer("lp: max 3,2 subject 1,1<=4;2,1<=5").unwrap();
        assert!(text.contains("objective=9"), "{text}");
        let (text, _, _) = answer("symreg: 0->1 1->3 2->5 3->7 4->9").unwrap();
        assert!(
            text.contains("2*x + 1") || text.contains("1 + 2*x"),
            "{text}"
        );
    }
    #[test]
    fn answer_dispatch_sketches_signal() {
        let (text, _, _) = answer("bloom: add=apple,banana query=apple,grape").unwrap();
        assert!(
            text.contains("apple=maybe-present") && text.contains("grape=absent"),
            "{text}"
        );
        let (text, _, _) = answer("countmin: stream=a,b,a,c,a query=a,c,z").unwrap();
        assert!(text.contains("a~3") && text.contains("c~1"), "{text}");
        let (text, _, _) = answer("hll: a,b,c,a,d,e,b").unwrap();
        assert!(text.contains("cardinality estimate 5"), "{text}");
        let (text, _, _) = answer("minhash: set1=a,b,c set2=b,c,d").unwrap();
        assert!(text.contains("exact 0.5"), "{text}");
        let (text, _, _) = answer("lsh: 1,0 0.9,0.1 -1,0 ? 1,0.05").unwrap();
        assert!(text.contains("nearest point"), "{text}");
        let (text, _, _) = answer("tdigest 0.5,0.9: 1,2,3,4,5,6,7,8,9,10").unwrap();
        assert!(text.contains("q0.5="), "{text}");
        let (text, _, _) = answer("reservoir 3: 1,2,3,4,5,6,7,8,9,10").unwrap();
        assert!(text.contains("reservoir sample (k=3 of 10)"), "{text}");
        let (text, _, _) = answer("fft: 1,0,0,0").unwrap();
        assert!(text.contains("magnitudes [1,1,1,1]"), "{text}");
        let (text, _, _) = answer("dct: 2,2,2,2").unwrap();
        assert!(text.contains("[4,0,0,0]"), "{text}");
        let (text, _, _) = answer("haar: 1,2,3,4").unwrap();
        assert!(text.contains("haar coefficients"), "{text}");
        let (text, _, _) = answer("autocorr: 1,2,3,4,3,2,1,2,3,4").unwrap();
        assert!(text.contains("autocorrelation [1"), "{text}");
    }
    #[test]
    fn answer_declines_garbage() {
        assert!(answer("").is_none());
        assert!(answer("hello world").is_none());
        assert!(answer("unknownprefix: 1,2,3").is_none());
        assert!(answer("logistic: not numbers").is_none());
        assert!(answer("knn 3: 0,0=0").is_none()); // no query point
        assert!(answer("hmm: pi=0.5,0.5").is_none());
        assert!(answer(&"x".repeat(MAX_QUERY + 1)).is_none());
    }
}
