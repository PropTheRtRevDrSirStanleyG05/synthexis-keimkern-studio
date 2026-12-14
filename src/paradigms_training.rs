//! Training / architecture paradigms for KeimKern: evolution strategies,
//! curriculum + synthetic data, mixture-of-depths, sparse activation.
//!
//! Standalone spike (no crate dependencies, own RNG) in the style of
//! `src/jepa.rs`: not wired into `lib.rs`. Each paradigm gets a real
//! implementation plus a deterministic synthetic ablation at matched
//! bytes / compute / evaluation budget, including a control condition
//! where the paradigm is expected to lose. See
//! `docs/paradigms-training.md` for fit, cost, and the honest win/lose
//! list. Run: `rustc -O examples/paradigms_training.rs` (from repo root,
//! the example includes this file via `#[path]`), tests:
//! `rustc --test -O src/paradigms_training.rs`.

// ---------------------------------------------------------------- RNG

/// SplitMix64 + Box-Muller. Deterministic across platforms for integer
/// ops; `f32` transcendentals may differ in the last ulp across libm
/// versions, which does not change any reported conclusion.
pub struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let mut u1 = self.uniform();
        if u1 < 1e-12 {
            u1 = 1e-12;
        }
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let t = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * t.sin());
        r * t.cos()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

pub fn mean_sd(xs: &[f32]) -> (f32, f32) {
    let n = xs.len() as f32;
    let m = xs.iter().sum::<f32>() / n;
    let var = xs.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / n;
    (m, var.sqrt())
}

// ---------------------------------------------------------------- MLP
// Shared learner for the curriculum / synthetic / sparse surfaces.
// One hidden layer, ReLU, optional top-k activation mask, MSE loss,
// plain SGD. Manual backprop (gradient-checked in tests).

pub struct Mlp {
    pub din: usize,
    pub hid: usize,
    pub topk: Option<usize>,
    pub w1: Vec<f32>, // hid x din, row-major
    pub b1: Vec<f32>,
    pub w2: Vec<f32>, // hid
    pub b2: f32,
}

impl Mlp {
    pub fn new(din: usize, hid: usize, topk: Option<usize>, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let s1 = (2.0 / din as f32).sqrt();
        let s2 = (2.0 / hid as f32).sqrt();
        Mlp {
            din,
            hid,
            topk,
            w1: (0..hid * din).map(|_| r.normal() * s1).collect(),
            b1: vec![0.0; hid],
            w2: (0..hid).map(|_| r.normal() * s2).collect(),
            b2: 0.0,
        }
    }
    pub fn params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }
    /// Learned bytes at f32; seeded/int8 storage scales all arms equally.
    pub fn bytes_f32(&self) -> usize {
        self.params() * 4
    }
    /// Multiply-accumulates that touch *active* hidden units per token.
    /// Excludes top-k selection (see doc: a full gate matvec would erase
    /// the saving; selection must be sublinear for this to be real).
    pub fn active_macs(&self) -> usize {
        let a = self.topk.unwrap_or(self.hid).min(self.hid);
        a * self.din + a
    }
    fn hidden(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut z = vec![0.0f32; self.hid];
        for h in 0..self.hid {
            let mut s = self.b1[h];
            for i in 0..self.din {
                s += self.w1[h * self.din + i] * x[i];
            }
            z[h] = s;
        }
        let mut act: Vec<f32> = z.iter().map(|v| v.max(0.0)).collect();
        if let Some(k) = self.topk {
            if k < self.hid {
                let mut idx: Vec<usize> = (0..self.hid).collect();
                idx.sort_by(|&a, &b| act[b].partial_cmp(&act[a]).unwrap());
                let keep: std::collections::HashSet<usize> = idx[..k].iter().copied().collect();
                for h in 0..self.hid {
                    if !keep.contains(&h) {
                        act[h] = 0.0;
                    }
                }
            }
        }
        (z, act)
    }
    pub fn predict(&self, x: &[f32]) -> f32 {
        let (_, act) = self.hidden(x);
        act.iter().zip(&self.w2).map(|(a, w)| a * w).sum::<f32>() + self.b2
    }
    pub fn loss_one(&self, x: &[f32], y: f32) -> f32 {
        let e = self.predict(x) - y;
        0.5 * e * e
    }
    pub fn mse(&self, xs: &[Vec<f32>], ys: &[f32]) -> f32 {
        xs.iter()
            .zip(ys)
            .map(|(x, y)| {
                let e = self.predict(x) - y;
                e * e
            })
            .sum::<f32>()
            / ys.len() as f32
    }
    /// One SGD step; returns pre-update error. Gradient flows only
    /// through active (top-k kept, ReLU-positive) units.
    pub fn train_one(&mut self, x: &[f32], y: f32, lr: f32) -> f32 {
        let (z, act) = self.hidden(x);
        let out: f32 = act.iter().zip(&self.w2).map(|(a, w)| a * w).sum::<f32>() + self.b2;
        let err = (out - y).clamp(-2.0, 2.0); // grad-clip, all arms
        let mut dh = vec![0.0f32; self.hid];
        for h in 0..self.hid {
            if act[h] > 0.0 {
                dh[h] = err * self.w2[h];
            }
            self.w2[h] -= lr * err * act[h];
        }
        self.b2 -= lr * err;
        for h in 0..self.hid {
            if dh[h] != 0.0 && z[h] > 0.0 {
                for i in 0..self.din {
                    self.w1[h * self.din + i] -= lr * dh[h] * x[i];
                }
                self.b1[h] -= lr * dh[h];
            }
        }
        err
    }
    /// Fraction of hidden units active (>0 after mask) on a batch:
    /// dead-unit diagnostic for top-k arms.
    pub fn live_unit_fraction(&self, xs: &[Vec<f32>]) -> f32 {
        let mut live = vec![false; self.hid];
        for x in xs {
            let (_, act) = self.hidden(x);
            for h in 0..self.hid {
                if act[h] > 0.0 {
                    live[h] = true;
                }
            }
        }
        live.iter().filter(|&&v| v).count() as f32 / self.hid as f32
    }
}

// ------------------------------------------------- 1. Evolution strategies
// OpenAI-ES style: antithetic perturbations, centered-rank fitness
// shaping, Adam on the estimated gradient. Target surface in KeimKern:
// small non-differentiable parameter blocks — routing/halting
// thresholds, expert-capacity trade-offs, alpha-hypernetwork
// coefficients after low-bit quantisation — where the deployed loss is
// piecewise constant in theta and no usable gradient exists.

pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: usize,
}
impl Adam {
    pub fn new(dim: usize) -> Self {
        Adam {
            m: vec![0.0; dim],
            v: vec![0.0; dim],
            t: 0,
        }
    }
    pub fn step(&mut self, theta: &mut [f32], grad: &[f32], lr: f32) {
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..theta.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * grad[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * grad[i] * grad[i];
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            theta[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
    }
}

pub struct EsConfig {
    pub pop: usize, // even; antithetic pairs = pop/2
    pub sigma: f32,
    pub lr: f32,
}

/// Minimise `loss` from `init` spending at most `budget_evals` loss
/// evaluations. Returns (theta, evals_used).
pub fn es_optimize<F: Fn(&[f32]) -> f32>(
    init: &[f32],
    cfg: &EsConfig,
    budget_evals: usize,
    seed: u64,
    loss: F,
) -> (Vec<f32>, usize) {
    let dim = init.len();
    let mut theta = init.to_vec();
    let mut adam = Adam::new(dim);
    let mut rng = Rng::new(seed);
    let pairs = cfg.pop / 2;
    let mut evals = 0usize;
    while evals + cfg.pop <= budget_evals {
        let eps: Vec<Vec<f32>> = (0..pairs)
            .map(|_| (0..dim).map(|_| rng.normal()).collect())
            .collect();
        let mut fit = Vec::with_capacity(cfg.pop);
        for e in &eps {
            let plus: Vec<f32> = theta
                .iter()
                .zip(e)
                .map(|(t, d)| t + cfg.sigma * d)
                .collect();
            let minus: Vec<f32> = theta
                .iter()
                .zip(e)
                .map(|(t, d)| t - cfg.sigma * d)
                .collect();
            fit.push(loss(&plus));
            fit.push(loss(&minus));
        }
        evals += cfg.pop;
        // Centered ranks in [-0.5, 0.5]; lower loss -> lower utility.
        let mut order: Vec<usize> = (0..cfg.pop).collect();
        order.sort_by(|&a, &b| fit[a].partial_cmp(&fit[b]).unwrap());
        let mut util = vec![0.0f32; cfg.pop];
        for (rank, &i) in order.iter().enumerate() {
            util[i] = rank as f32 / (cfg.pop - 1) as f32 - 0.5;
        }
        let mut grad = vec![0.0f32; dim];
        for (i, e) in eps.iter().enumerate() {
            let c = (util[2 * i] - util[2 * i + 1]) / pairs as f32;
            for j in 0..dim {
                grad[j] += c * e[j];
            }
        }
        adam.step(&mut theta, &grad, cfg.lr);
    }
    (theta, evals)
}

/// Central finite-difference gradient descent (same Adam), the honest
/// gradient baseline when only the black-box deployed loss is available.
/// Costs 2*dim evaluations per step.
pub fn fd_gd<F: Fn(&[f32]) -> f32>(
    init: &[f32],
    eps_fd: f32,
    lr: f32,
    budget_evals: usize,
    loss: F,
) -> (Vec<f32>, usize) {
    let dim = init.len();
    let mut theta = init.to_vec();
    let mut adam = Adam::new(dim);
    let mut evals = 0usize;
    while evals + 2 * dim <= budget_evals {
        let mut grad = vec![0.0f32; dim];
        for i in 0..dim {
            let orig = theta[i];
            theta[i] = orig + eps_fd;
            let lp = loss(&theta);
            theta[i] = orig - eps_fd;
            let lm = loss(&theta);
            theta[i] = orig;
            grad[i] = (lp - lm) / (2.0 * eps_fd);
        }
        evals += 2 * dim;
        adam.step(&mut theta, &grad, lr);
    }
    (theta, evals)
}

/// Capacity-constrained expert routing: theta = K expert prototypes in
/// R^dim. Deployed loss is non-differentiable three ways: argmax
/// assignment, per-expert capacity (overflow tokens count as errors,
/// lowest-margin first — the standard MoE capacity rule), and theta
/// quantised to a 0.25 grid before use (low-bit seeded storage).
pub struct RoutingProblem {
    pub k: usize,
    pub dim: usize,
    pub xs: Vec<Vec<f32>>,
    pub ys: Vec<usize>,
    pub cap_frac: f32,
    pub quant_step: f32,
}

impl RoutingProblem {
    pub fn gen(n: usize, k: usize, dim: usize, seed: u64, teacher: &[Vec<f32>]) -> Self {
        let mut r = Rng::new(seed);
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            let mut x: Vec<f32> = (0..dim).map(|_| r.normal()).collect();
            let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            for v in &mut x {
                *v /= norm;
            }
            let y = (0..k)
                .max_by(|&a, &b| {
                    let sa: f32 = x.iter().zip(&teacher[a]).map(|(p, q)| p * q).sum();
                    let sb: f32 = x.iter().zip(&teacher[b]).map(|(p, q)| p * q).sum();
                    sa.partial_cmp(&sb).unwrap()
                })
                .unwrap();
            xs.push(x);
            ys.push(y);
        }
        RoutingProblem {
            k,
            dim,
            xs,
            ys,
            cap_frac: 1.0,
            quant_step: 0.25,
        }
    }
    pub fn teacher(k: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut r = Rng::new(seed);
        (0..k)
            .map(|_| {
                let mut v: Vec<f32> = (0..dim).map(|_| r.normal()).collect();
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                for x in &mut v {
                    *x /= norm;
                }
                v
            })
            .collect()
    }
    fn quantize(&self, theta: &[f32]) -> Vec<f32> {
        theta
            .iter()
            .map(|v| (v / self.quant_step).round() * self.quant_step)
            .collect()
    }
    /// Deployed error rate: misrouted + capacity-overflow tokens.
    pub fn deployed_error(&self, theta: &[f32]) -> f32 {
        let q = self.quantize(theta);
        let n = self.xs.len();
        let cap = ((n as f32 / self.k as f32) * self.cap_frac).ceil() as usize;
        let mut assign: Vec<(usize, f32, bool)> = Vec::with_capacity(n); // expert, margin, correct
        for (x, &y) in self.xs.iter().zip(&self.ys) {
            let mut scores = vec![0.0f32; self.k];
            for e in 0..self.k {
                scores[e] = x
                    .iter()
                    .zip(&q[e * self.dim..(e + 1) * self.dim])
                    .map(|(p, w)| p * w)
                    .sum();
            }
            let best = (0..self.k)
                .max_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap())
                .unwrap();
            let second = (0..self.k)
                .filter(|&e| e != best)
                .map(|e| scores[e])
                .fold(f32::MIN, f32::max);
            assign.push((best, scores[best] - second, best == y));
        }
        let mut errors = 0usize;
        for e in 0..self.k {
            let mut mine: Vec<&(usize, f32, bool)> = assign.iter().filter(|a| a.0 == e).collect();
            // Lowest-margin tokens overflow first.
            mine.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            for (rank, a) in mine.iter().enumerate() {
                if rank < mine.len().saturating_sub(cap) || !a.2 {
                    errors += 1;
                }
            }
        }
        errors as f32 / n as f32
    }
    pub fn deployed_loss(&self, theta: &[f32]) -> f32 {
        let reg = theta.iter().map(|v| v * v).sum::<f32>() / theta.len() as f32;
        self.deployed_error(theta) + 0.001 * reg
    }
    /// Smooth surrogate: softmax cross-entropy on unquantised theta,
    /// no capacity term. This is what gradient descent can see.
    pub fn ce_loss_grad(&self, theta: &[f32]) -> (f32, Vec<f32>) {
        let n = self.xs.len() as f32;
        let mut grad = vec![0.0f32; theta.len()];
        let mut loss = 0.0f32;
        for (x, &y) in self.xs.iter().zip(&self.ys) {
            let mut scores = vec![0.0f32; self.k];
            for e in 0..self.k {
                scores[e] = x
                    .iter()
                    .zip(&theta[e * self.dim..(e + 1) * self.dim])
                    .map(|(p, w)| p * w)
                    .sum();
            }
            let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let z: f32 = exps.iter().sum();
            loss -= (exps[y] / z).ln();
            for e in 0..self.k {
                let p = exps[e] / z - if e == y { 1.0 } else { 0.0 };
                for i in 0..self.dim {
                    grad[e * self.dim + i] += p * x[i] / n;
                }
            }
        }
        (loss / n, grad)
    }
}

pub struct EsAblation {
    pub budget_evals: usize,
    pub init_test_err: f32,
    pub es_test_err: f32,
    pub es_evals: usize,
    pub fd_test_err: f32,
    pub fd_evals: usize,
    /// CE-surrogate GD, steps = budget/3 (a gradient eval counted as
    /// 3 forward evals), deployed (quantised + capacity) error.
    pub ce_test_err: f32,
    pub ce_steps: usize,
    /// Hybrid: half the eval budget on CE-surrogate GD, half on ES
    /// polishing the true deployed (non-differentiable) loss.
    pub ce_es_test_err: f32,
    /// CE full budget + ES polish on top (1.5x total budget, NOT
    /// matched): does ES polish help at all when it is free?
    pub ce_plus_es_extra_err: f32,
    /// Smooth quadratic control: ES vs analytic GD at matched evals.
    pub quad_es: f32,
    pub quad_gd: f32,
}

pub fn run_es_ablation(seed: u64) -> EsAblation {
    let (k, dim, n) = (4usize, 16usize, 1024usize);
    let teacher = RoutingProblem::teacher(k, dim, 4242);
    let train = RoutingProblem::gen(n, k, dim, seed, &teacher);
    let test = RoutingProblem::gen(2000, k, dim, seed + 100_000, &teacher);
    let budget = 4096usize;
    let mut r = Rng::new(seed + 7);
    let init: Vec<f32> = (0..k * dim).map(|_| r.normal() * 0.5).collect();

    let (es_theta, es_evals) = es_optimize(
        &init,
        &EsConfig {
            pop: 32,
            sigma: 0.2,
            lr: 0.03,
        },
        budget,
        seed + 11,
        |t| train.deployed_loss(t),
    );
    let (fd_theta, fd_evals) = fd_gd(&init, 0.2, 0.03, budget, |t| train.deployed_loss(t));

    let ce_steps = budget / 3;
    let mut ce_theta = init.clone();
    let mut adam = Adam::new(k * dim);
    for _ in 0..ce_steps {
        let (_, g) = train.ce_loss_grad(&ce_theta);
        adam.step(&mut ce_theta, &g, 0.03);
    }

    let mut hyb_theta = init.clone();
    let mut hyb_adam = Adam::new(k * dim);
    for _ in 0..budget / 6 {
        let (_, g) = train.ce_loss_grad(&hyb_theta);
        hyb_adam.step(&mut hyb_theta, &g, 0.03);
    }
    let (hyb_theta, _) = es_optimize(
        &hyb_theta,
        &EsConfig {
            pop: 32,
            sigma: 0.05,
            lr: 0.01,
        },
        budget / 2,
        seed + 13,
        |t| train.deployed_loss(t),
    );

    let (extra_theta, _) = es_optimize(
        &ce_theta,
        &EsConfig {
            pop: 32,
            sigma: 0.05,
            lr: 0.01,
        },
        budget / 2,
        seed + 17,
        |t| train.deployed_loss(t),
    );

    // Smooth control: ill-conditioned quadratic, dim 32.
    let qdim = 32usize;
    let mut qr = Rng::new(seed + 21);
    let m: Vec<f32> = (0..qdim * qdim).map(|_| qr.normal()).collect();
    let xstar: Vec<f32> = (0..qdim).map(|_| qr.normal()).collect();
    let a_mat = |i: usize, j: usize| -> f32 {
        let s: f32 = (0..qdim).map(|t| m[i * qdim + t] * m[j * qdim + t]).sum();
        s / qdim as f32 + if i == j { 0.1 } else { 0.0 }
    };
    let quad_loss = |th: &[f32]| -> f32 {
        let d: Vec<f32> = th.iter().zip(&xstar).map(|(t, s)| t - s).collect();
        let mut acc = 0.0f32;
        for i in 0..qdim {
            for j in 0..qdim {
                acc += d[i] * a_mat(i, j) * d[j];
            }
        }
        0.5 * acc
    };
    let qinit = vec![0.0f32; qdim];
    let (q_es, _) = es_optimize(
        &qinit,
        &EsConfig {
            pop: 32,
            sigma: 0.1,
            lr: 0.03,
        },
        budget,
        seed + 31,
        &quad_loss,
    );
    let mut q_gd = qinit.clone();
    for _ in 0..budget {
        // One analytic gradient per eval-budget unit (generous to GD:
        // a real gradient costs ~2-3 forwards; it wins anyway).
        let d: Vec<f32> = q_gd.iter().zip(&xstar).map(|(t, s)| t - s).collect();
        let mut g = vec![0.0f32; qdim];
        for i in 0..qdim {
            for j in 0..qdim {
                g[i] += a_mat(i, j) * d[j];
            }
        }
        for i in 0..qdim {
            q_gd[i] -= 0.3 * g[i];
        }
    }

    EsAblation {
        budget_evals: budget,
        init_test_err: test.deployed_error(&init),
        es_test_err: test.deployed_error(&es_theta),
        es_evals,
        fd_test_err: test.deployed_error(&fd_theta),
        fd_evals,
        ce_test_err: test.deployed_error(&ce_theta),
        ce_steps,
        ce_es_test_err: test.deployed_error(&hyb_theta),
        ce_plus_es_extra_err: test.deployed_error(&extra_theta),
        quad_es: quad_loss(&q_es),
        quad_gd: quad_loss(&q_gd),
    }
}

// -------------------------------------- 2. Curriculum + synthetic data
// Nested-difficulty procedural task (KeimKern's procedural eval tasks
// are the real analogue): difficulty level d activates 4+3d of 16
// input dims and adds input noise; the teacher rule is fixed. Test is
// always hardest level. Curriculum = easy->hard first epoch, then the
// same shuffled epochs as every other arm; identical example multiset,
// identical SGD step count, identical model bytes.

pub struct TeacherTask {
    pub din: usize,
    w: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
}
impl TeacherTask {
    pub fn new(din: usize) -> Self {
        let mk = |s: u64| {
            let mut r = Rng::new(s);
            (0..din).map(|_| r.normal()).collect::<Vec<f32>>()
        };
        TeacherTask {
            din,
            w: mk(99),
            u: mk(98),
            v: mk(97),
        }
    }
    pub fn label(&self, x: &[f32]) -> f32 {
        let dot = |a: &[f32]| x.iter().zip(a).map(|(p, q)| p * q).sum::<f32>();
        (dot(&self.w) / 4.0 + 0.7 * (dot(&self.u) * dot(&self.v) / 8.0).tanh()).tanh()
    }
    /// `levels[i]` in 0..=4. Returns (xs, ys) with clean teacher labels.
    pub fn gen(&self, levels: &[usize], seed: u64) -> (Vec<Vec<f32>>, Vec<f32>) {
        let mut r = Rng::new(seed);
        let mut xs = Vec::with_capacity(levels.len());
        let mut ys = Vec::with_capacity(levels.len());
        for &d in levels {
            let act = (4 + 3 * d).min(self.din);
            let mut x: Vec<f32> = (0..self.din)
                .map(|i| if i < act { r.normal() } else { 0.0 })
                .collect();
            for v in &mut x {
                *v += r.normal() * 0.15 * d as f32;
            }
            ys.push(self.label(&x));
            xs.push(x);
        }
        (xs, ys)
    }
}

pub struct CurriculumAblation {
    pub steps: usize,
    pub model_bytes: usize,
    /// Test MSE at step checkpoints [500, 1500, 3000, 6000, 9000].
    pub curriculum: Vec<f32>,
    pub shuffled: Vec<f32>,
    pub anti: Vec<f32>,
    /// Aggressive-lr (0.05) final test MSE: curriculum as an
    /// optimisation stabiliser rather than a sample-efficiency trick.
    pub high_lr_curriculum_final: f32,
    pub high_lr_shuffled_final: f32,
}

pub fn run_curriculum_ablation(seed: u64) -> CurriculumAblation {
    let task = TeacherTask::new(16);
    let n = 3000usize;
    let levels: Vec<usize> = (0..n).map(|i| i / (n / 5)).collect();
    let (xs, ys) = task.gen(&levels, seed);
    let (xte, yte) = task.gen(&vec![4usize; 2000], seed + 50_000);
    let checkpoints = [500usize, 1500, 3000, 6000, 9000];

    let run_lr = |first_order: Vec<usize>, lr: f32| -> Vec<f32> {
        let mut model = Mlp::new(16, 32, None, 5);
        let mut curve = Vec::new();
        let mut steps = 0usize;
        for epoch in 0..3 {
            let order = if epoch == 0 {
                first_order.clone()
            } else {
                let mut o: Vec<usize> = (0..n).collect();
                Rng::new(1000 + epoch as u64).shuffle(&mut o);
                o
            };
            for &i in &order {
                model.train_one(&xs[i], ys[i], lr);
                steps += 1;
                if checkpoints.contains(&steps) {
                    curve.push(model.mse(&xte, &yte));
                }
            }
        }
        curve
    };

    let mut curr: Vec<usize> = (0..n).collect();
    curr.sort_by_key(|&i| levels[i]);
    let mut shuf: Vec<usize> = (0..n).collect();
    Rng::new(seed + 3).shuffle(&mut shuf);
    let mut anti: Vec<usize> = (0..n).collect();
    anti.sort_by_key(|&i| std::cmp::Reverse(levels[i]));

    let high_curr = run_lr(curr.clone(), 0.05);
    let high_shuf = run_lr(shuf.clone(), 0.05);
    CurriculumAblation {
        steps: 9000,
        model_bytes: Mlp::new(16, 32, None, 5).bytes_f32(),
        curriculum: run_lr(curr, 0.02),
        shuffled: run_lr(shuf, 0.02),
        anti: run_lr(anti, 0.02),
        high_lr_curriculum_final: *high_curr.last().unwrap(),
        high_lr_shuffled_final: *high_shuf.last().unwrap(),
    }
}

pub struct SyntheticAblation {
    pub steps: usize,
    pub real_n: usize,
    pub synth_n: usize,
    /// Test MSE at checkpoints [500, 1500, 3000, 6000], matched SGD
    /// steps and model bytes; arms differ only in the data pool.
    pub real_only: Vec<f32>,
    pub real_plus_synth: Vec<f32>,
    pub real_plus_shifted: Vec<f32>,
    pub synth_only: Vec<f32>,
}

pub fn run_synthetic_ablation(seed: u64) -> SyntheticAblation {
    let task = TeacherTask::new(16);
    let real_n = 240usize;
    let synth_n = 4000usize;
    let (xr, mut yr) = task.gen(&vec![4usize; real_n], seed + 200);
    let mut nr = Rng::new(seed + 201);
    for y in &mut yr {
        *y += nr.normal() * 0.15; // real labels are noisy
    }
    // Synthetic: procedural generator with the true rule, fresh inputs,
    // clean labels. Shifted: same inputs, systematically wrong teacher
    // (the failure mode when the generator's rule drifts from reality).
    let (xs, ys) = task.gen(&vec![4usize; synth_n], seed + 300);
    let y_shift: Vec<f32> = ys.iter().map(|y| (0.5 * y + 0.3).tanh()).collect();
    let (xte, yte) = task.gen(&vec![4usize; 2000], seed + 50_000);
    let checkpoints = [500usize, 1500, 3000, 6000];

    let run = |pool_x: &[Vec<f32>], pool_y: &[f32]| -> Vec<f32> {
        let mut model = Mlp::new(16, 32, None, 5);
        let mut r = Rng::new(42);
        let mut curve = Vec::new();
        for step in 1..=6000usize {
            let i = r.below(pool_y.len());
            model.train_one(&pool_x[i], pool_y[i], 0.02);
            if checkpoints.contains(&step) {
                curve.push(model.mse(&xte, &yte));
            }
        }
        curve
    };

    let mut x_rs = xr.clone();
    x_rs.extend(xs.iter().cloned());
    let mut y_rs = yr.clone();
    y_rs.extend(ys.iter().copied());
    let mut y_rsh = yr.clone();
    y_rsh.extend(y_shift.iter().copied());

    SyntheticAblation {
        steps: 6000,
        real_n,
        synth_n,
        real_only: run(&xr, &yr),
        real_plus_synth: run(&x_rs, &y_rs),
        real_plus_shifted: run(&x_rs, &y_rsh),
        synth_only: run(&xs, &ys),
    }
}

// ------------------------------------------------ 3. Mixture-of-depths
// Per-token loop allocation for a recurrent refinement block (Chimera
// loops are the real surface): token state contracts toward its target
// at a token-specific rate alpha; easy tokens converge in 1 loop, hard
// tokens need many, and every loop adds a little drift noise, so
// over-looping is not free. Router observes a noisy difficulty proxy
// (in KeimKern: token norm / JEPA energy / halting head) and allocates
// depths {1,3,8} to the easiest/middle/hardest 50/30/20% — mean depth
// exactly 3, identical total token-loop steps to fixed depth 3.

pub struct ModAblation {
    pub tokens: usize,
    pub total_steps: usize, // identical for every arm
    pub fixed: f32,
    pub mod_router: f32,
    pub oracle: f32,
    pub random_alloc: f32,
    pub fixed_deep_mse: f32, // depth 8 for all: 2.67x compute, context
    pub fixed_deep_steps: usize,
}

pub fn run_mod_ablation(seed: u64, heterogeneous: bool, router_noise: f32) -> ModAblation {
    let (n, dim) = (3000usize, 16usize);
    let mut r = Rng::new(seed);
    let alphas_easy_med_hard = [0.9f32, 0.45, 0.18];
    let mut group = vec![1usize; n];
    let mut alpha = vec![0.45f32; n];
    if heterogeneous {
        for i in 0..n {
            let u = r.uniform();
            group[i] = if u < 0.5 {
                0
            } else if u < 0.8 {
                1
            } else {
                2
            };
            alpha[i] = alphas_easy_med_hard[group[i]];
        }
    }
    let target: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..dim).map(|_| r.normal()).collect())
        .collect();
    // Pre-generated per-token, per-step drift noise: identical noise
    // realisation for every arm (paired comparison).
    let max_depth = 8usize;
    let noise: Vec<Vec<Vec<f32>>> = (0..n)
        .map(|_| {
            (0..max_depth)
                .map(|_| (0..dim).map(|_| r.normal() * 0.02).collect())
                .collect()
        })
        .collect();
    let score: Vec<f32> = (0..n)
        .map(|i| -alpha[i].ln() + r.normal() * router_noise)
        .collect();

    let run = |depths: &[usize]| -> f32 {
        let mut sse = 0.0f32;
        for i in 0..n {
            let mut h = vec![0.0f32; dim];
            for t in 0..depths[i] {
                for j in 0..dim {
                    h[j] += alpha[i] * (target[i][j] - h[j]) + noise[i][t][j];
                }
            }
            for j in 0..dim {
                let e = h[j] - target[i][j];
                sse += e * e;
            }
        }
        sse / (n * dim) as f32
    };

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap());
    let mut mod_depths = vec![0usize; n];
    for (rank, &i) in order.iter().enumerate() {
        mod_depths[i] = if rank < n / 2 {
            1
        } else if rank < n / 2 + 3 * n / 10 {
            3
        } else {
            8
        };
    }
    let oracle_depths: Vec<usize> = group.iter().map(|&g| [1usize, 3, 8][g]).collect();
    let mut random_depths = mod_depths.clone();
    Rng::new(seed + 9).shuffle(&mut random_depths);
    let fixed_depths = vec![3usize; n];
    let deep_depths = vec![8usize; n];

    ModAblation {
        tokens: n,
        total_steps: fixed_depths.iter().sum(),
        fixed: run(&fixed_depths),
        mod_router: run(&mod_depths),
        oracle: run(&oracle_depths),
        random_alloc: run(&random_depths),
        fixed_deep_mse: run(&deep_depths),
        fixed_deep_steps: deep_depths.iter().sum(),
    }
}

// ------------------------------------------------- 4. Sparse activation
// Top-k hidden activation on a clustered task (8 subpopulations with
// sparse cluster patterns and cluster-specific teacher rules — the
// specialisation regime where width should help if sparsity works).
// Arms separate the two budgets that are usually conflated:
//   dense64       bytes B,   active MACs C
//   sparse256/k64 bytes 4B,  active MACs C   (matched compute)
//   sparse64/k16  bytes B,   active MACs C/4 (matched bytes)
//   dense256      bytes 4B,  active MACs 4C  (ceiling, unmatched)
//   sparse256/k32 bytes 4B,  active MACs C/2

pub struct SparseArm {
    pub name: &'static str,
    pub hid: usize,
    pub topk: Option<usize>,
    pub bytes_f32: usize,
    pub active_macs: usize,
    pub test_mse: f32,
    pub chosen_lr: f32,
    pub live_fraction: f32,
}

fn clustered_task(n: usize, din: usize, seed: u64) -> (Vec<Vec<f32>>, Vec<f32>) {
    let clusters = 8usize;
    // Fixed cluster structure across seeds (centers + teacher rules).
    let mut centers = vec![vec![0.0f32; din]; clusters];
    for (k, c) in centers.iter_mut().enumerate() {
        let mut r = Rng::new(500 + k as u64);
        let mut idx: Vec<usize> = (0..din).collect();
        r.shuffle(&mut idx);
        for &i in &idx[..6] {
            c[i] = r.normal() * 1.5;
        }
    }
    let teacher: Vec<(Vec<f32>, Vec<f32>)> = (0..clusters)
        .map(|k| {
            let mut rw = Rng::new(700 + k as u64);
            let mut ru = Rng::new(800 + k as u64);
            (
                (0..din).map(|_| rw.normal()).collect(),
                (0..din).map(|_| ru.normal()).collect(),
            )
        })
        .collect();
    let mut r = Rng::new(seed);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let c = r.below(clusters);
        let x: Vec<f32> = (0..din).map(|i| r.normal() * 0.5 + centers[c][i]).collect();
        let (w, u) = &teacher[c];
        let dw: f32 = x.iter().zip(w).map(|(p, q)| p * q).sum();
        let du: f32 = x.iter().zip(u).map(|(p, q)| p * q).sum();
        ys.push((dw / 4.0 + 0.6 * (du / 3.0).tanh()).tanh());
        xs.push(x);
    }
    (xs, ys)
}

pub fn run_sparse_ablation(seed: u64) -> Vec<SparseArm> {
    let din = 32usize;
    let (xs, ys) = clustered_task(6000, din, seed);
    let (xte, yte) = clustered_task(2000, din, seed + 90_000);
    let (xval, yval) = clustered_task(1000, din, seed + 80_000);
    let arms: [(&str, usize, Option<usize>); 5] = [
        ("dense64", 64, None),
        ("sparse256/k64", 256, Some(64)),
        ("sparse64/k16", 64, Some(16)),
        ("dense256", 256, None),
        ("sparse256/k32", 256, Some(32)),
    ];
    arms.iter()
        .map(|&(name, hid, topk)| {
            // Equal tuning budget per arm: lr chosen on validation,
            // never on test. Final model: 8000 steps at chosen lr.
            let mut best: Option<(f32, f32, Mlp)> = None;
            for lr in [0.005f32, 0.01, 0.02, 0.04, 0.08, 0.16] {
                let mut model = Mlp::new(din, hid, topk, 5);
                let mut r = Rng::new(42);
                for _ in 0..8000 {
                    let i = r.below(ys.len());
                    model.train_one(&xs[i], ys[i], lr);
                }
                let val = model.mse(&xval, &yval);
                if best.as_ref().map_or(true, |(bv, _, _)| val < *bv) {
                    best = Some((val, lr, model));
                }
            }
            let (_, chosen_lr, model) = best.unwrap();
            SparseArm {
                chosen_lr,
                name,
                hid,
                topk,
                bytes_f32: model.bytes_f32(),
                active_macs: model.active_macs(),
                test_mse: model.mse(&xte, &yte),
                live_fraction: model.live_unit_fraction(&xte[..256]),
            }
        })
        .collect()
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_deterministic_and_normal_moments() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut r = Rng::new(1);
        let xs: Vec<f32> = (0..20000).map(|_| r.normal()).collect();
        let (m, sd) = mean_sd(&xs);
        assert!(m.abs() < 0.05 && (sd - 1.0).abs() < 0.05, "m={m} sd={sd}");
    }

    #[test]
    fn mlp_gradient_matches_finite_difference() {
        // Dense arm only: top-k mask is piecewise constant, so FD and
        // backprop agree almost everywhere but not at mask boundaries.
        let mut model = Mlp::new(6, 8, None, 3);
        let x: Vec<f32> = vec![0.4, -0.7, 1.1, 0.2, -0.3, 0.9];
        let y = 0.25f32;
        let lr = 0.01f32;
        let before_w1 = model.w1.clone();
        let before_w2 = model.w2.clone();
        model.train_one(&x, y, lr);
        let eps = 1e-3f32;
        for idx in [0usize, 5, 17, 40] {
            let mut probe = Mlp::new(6, 8, None, 3);
            probe.w1[idx] += eps;
            let lp = probe.loss_one(&x, y);
            probe.w1[idx] -= 2.0 * eps;
            let lm = probe.loss_one(&x, y);
            let fd = (lp - lm) / (2.0 * eps);
            let bp = (before_w1[idx] - model.w1[idx]) / lr;
            assert!((fd - bp).abs() < 0.02, "w1[{idx}] fd={fd} bp={bp}");
        }
        for idx in [0usize, 3, 7] {
            let mut probe = Mlp::new(6, 8, None, 3);
            probe.w2[idx] += eps;
            let lp = probe.loss_one(&x, y);
            probe.w2[idx] -= 2.0 * eps;
            let lm = probe.loss_one(&x, y);
            let fd = (lp - lm) / (2.0 * eps);
            let bp = (before_w2[idx] - model.w2[idx]) / lr;
            assert!((fd - bp).abs() < 0.02, "w2[{idx}] fd={fd} bp={bp}");
        }
    }

    #[test]
    fn topk_activates_at_most_k_units() {
        let model = Mlp::new(16, 64, Some(8), 5);
        let mut r = Rng::new(9);
        for _ in 0..50 {
            let x: Vec<f32> = (0..16).map(|_| r.normal()).collect();
            let (_, act) = model.hidden(&x);
            assert!(act.iter().filter(|&&v| v > 0.0).count() <= 8);
        }
        assert_eq!(model.active_macs(), 8 * 16 + 8);
        assert_eq!(Mlp::new(16, 64, None, 5).active_macs(), 64 * 16 + 64);
    }

    #[test]
    fn es_improves_discrete_objective_and_respects_budget() {
        // Piecewise-constant loss: sum of rounded coordinates squared.
        let loss = |t: &[f32]| t.iter().map(|v| v.round() * v.round()).sum::<f32>();
        let init = vec![2.4f32; 8];
        let (theta, evals) = es_optimize(
            &init,
            &EsConfig {
                pop: 32,
                sigma: 0.5,
                lr: 0.05,
            },
            4096,
            1,
            loss,
        );
        assert!(evals <= 4096);
        assert!(
            loss(&theta) < loss(&init),
            "{} !< {}",
            loss(&theta),
            loss(&init)
        );
    }

    #[test]
    fn fd_gradient_is_zero_on_plateau() {
        // The reason FD-GD fails on deployed discrete losses: small
        // perturbations change nothing at all.
        let loss = |t: &[f32]| t.iter().map(|v| v.round()).sum::<f32>();
        let init = vec![0.1f32; 4];
        let (theta, evals) = fd_gd(&init, 0.05, 0.1, 800, loss);
        assert_eq!(theta, init);
        assert!(evals <= 800);
    }

    #[test]
    fn routing_capacity_and_quantisation_bite() {
        let teacher = RoutingProblem::teacher(4, 16, 4242);
        let prob = RoutingProblem::gen(256, 4, 16, 1, &teacher);
        let flat: Vec<f32> = teacher.iter().flatten().copied().collect();
        // Even the exact teacher pays quantisation + capacity error.
        assert!(prob.deployed_error(&flat) > 0.0);
        let mut no_cap = RoutingProblem::gen(256, 4, 16, 1, &teacher);
        no_cap.cap_frac = 10.0;
        no_cap.quant_step = 1e-6;
        assert_eq!(no_cap.deployed_error(&flat), 0.0);
    }

    #[test]
    fn mod_budget_exactly_matched() {
        let a = run_mod_ablation(1, true, 0.35);
        assert_eq!(a.total_steps, 3 * a.tokens);
        assert_eq!(a.fixed_deep_steps, 8 * a.tokens);
        // Heterogeneous tokens + decent router: MoD must beat fixed.
        assert!(a.mod_router < a.fixed, "{} !< {}", a.mod_router, a.fixed);
        assert!(a.oracle <= a.mod_router + 1e-6);
    }

    #[test]
    fn mod_loses_when_homogeneous() {
        let a = run_mod_ablation(1, false, 0.35);
        assert!(a.mod_router > a.fixed, "{} !> {}", a.mod_router, a.fixed);
    }

    #[test]
    fn curriculum_orders_are_permutations() {
        // Arms see the identical multiset: orderings are permutations.
        let n = 3000usize;
        let levels: Vec<usize> = (0..n).map(|i| i / (n / 5)).collect();
        let mut curr: Vec<usize> = (0..n).collect();
        curr.sort_by_key(|&i| levels[i]);
        let mut sorted = curr.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
        assert!(curr.windows(2).all(|w| levels[w[0]] <= levels[w[1]]));
    }

    #[test]
    fn synthetic_labels_follow_teacher_rule() {
        let task = TeacherTask::new(16);
        let (xs, ys) = task.gen(&vec![4usize; 100], 3);
        for (x, y) in xs.iter().zip(&ys) {
            assert!((task.label(x) - y).abs() < 1e-6);
        }
    }

    #[test]
    fn ablations_deterministic() {
        let a = run_mod_ablation(2, true, 0.35);
        let b = run_mod_ablation(2, true, 0.35);
        assert_eq!(a.mod_router, b.mod_router);
        let c1 = run_curriculum_ablation(2);
        let c2 = run_curriculum_ablation(2);
        assert_eq!(c1.curriculum, c2.curriculum);
    }
}
