//! JEPA-style latent prediction components for KeimKern.
//!
//! Inspiration: I-JEPA (Assran et al. 2023) predicts target-block
//! representations from a context block in latent space with an EMA target
//! encoder; V-JEPA/V-JEPA2 extend this to temporal/action-conditioned
//! prediction and latent planning; LeJEPA (Balestriero & LeCun 2025)
//! replaces EMA/stop-gradient heuristics with SIGReg, driving embeddings
//! toward an isotropic Gaussian via random 1-D projections.
//!
//! The active Chimera stack reuses `StatePredictor` as a causal recurrent
//! mixer. Its training objective is the ordinary next-token loss; it does
//! not invoke the standalone EMA-target/SIGReg pretraining routines here.
//! Those auxiliary APIs remain available for separate experiments.

/// Deterministic RNG (splitmix64), same family as core.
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
    pub fn gauss(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
        let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

/// Embedding-code offset in KeimModel.params, replicating the layout in
/// keimkern.rs (non-dense). Returns None if total length does not match
/// the replicated layout — fail closed rather than write wrong params.
#[allow(clippy::too_many_arguments)]
pub fn embedding_offset(
    params_len: usize,
    vocab: usize,
    hidden: usize,
    layers: usize,
    basis_k: usize,
    rank: usize,
    emb_dim: usize,
    conv_width: usize,
    roles: usize,
    role_dim: usize,
    alpha_hyper_params: usize,
) -> Option<usize> {
    let spec = |rows: usize, cols: usize| rows * basis_k + rows * rank + cols * rank + rows;
    let h = hidden;
    let mut off = 3 * (3 * spec(h, h) + spec(2, h)); // 3 comps q/k/v/gate
    off += spec(8, h); // SuLoRA router (SULORA_EXPERTS=8)
    off += spec(vocab, h); // head
    off += h * conv_width + h; // conv + norm
    off += 16 * 16 * 8 + 8 * 32; // ROSA codes + SuLoRA scales
    off += 4 + 1; // comp scales + eta
    let emb_off = off;
    off += vocab * emb_dim + h; // codes + emb scales
    off += roles * role_dim;
    off += role_dim * 2 * layers + 2 * layers; // hypernetwork
    off += 8 * 2 * layers; // MAX_LOOPS iter conditioning
    off += alpha_hyper_params;
    let predictor_hid = hidden.saturating_mul(2);
    let predictor_params = predictor_hid
        .saturating_mul(hidden.saturating_mul(2))
        .saturating_add(predictor_hid)
        .saturating_add(hidden.saturating_mul(predictor_hid))
        .saturating_add(hidden);
    if off == params_len || off.saturating_add(predictor_params) == params_len {
        Some(emb_off)
    } else {
        None
    }
}

/// Latent predictor: code_dim -> hidden (tanh) -> code_dim.
/// Training-only; discarded after JEPA pretraining.
pub struct Predictor {
    pub dim: usize,
    pub hid: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}
impl Predictor {
    pub fn new(dim: usize, hid: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s1 = 1.0 / (dim as f32).sqrt();
        let s2 = 1.0 / (hid as f32).sqrt();
        Predictor {
            dim,
            hid,
            w1: (0..hid * dim).map(|_| rng.gauss() * s1).collect(),
            b1: vec![0.0; hid],
            w2: (0..dim * hid).map(|_| rng.gauss() * s2 * 0.1).collect(),
            b2: vec![0.0; dim],
        }
    }
    pub fn params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }
    pub fn predict(&self, ctx: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0; self.hid];
        for i in 0..self.hid {
            let mut a = self.b1[i];
            for j in 0..self.dim {
                a += self.w1[i * self.dim + j] * ctx[j];
            }
            h[i] = a.tanh();
        }
        let mut out = vec![0.0; self.dim];
        for i in 0..self.dim {
            let mut a = self.b2[i];
            for j in 0..self.hid {
                a += self.w2[i * self.hid + j] * h[j];
            }
            out[i] = a;
        }
        out
    }
    /// Energy of a (context, target) pair: latent prediction MSE.
    /// Low = predictable continuation; high = uncertainty / novelty.
    pub fn energy(&self, ctx: &[f32], target: &[f32]) -> f32 {
        let p = self.predict(ctx);
        p.iter()
            .zip(target)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / self.dim as f32
    }
}

pub struct JepaReport {
    pub updates: usize,
    pub initial_energy: f64,
    pub final_energy: f64,
    pub sigreg: f64,
    pub code_std: f64,
}

/// SIGReg-style anti-collapse penalty: random 1-D projections of a batch
/// of codes should match N(0,1) moments (mean 0, variance 1).
/// Returns (penalty, mean code std across dims).
pub fn sigreg_penalty(
    codes: &[f32],
    vocab: usize,
    dim: usize,
    projections: usize,
    seed: u64,
) -> (f64, f64) {
    let mut rng = Rng::new(seed);
    let mut pen = 0.0f64;
    for _ in 0..projections {
        let u: Vec<f32> = (0..dim).map(|_| rng.gauss()).collect();
        let norm = u.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        let mut mean = 0.0f64;
        let mut vals = Vec::with_capacity(vocab);
        for t in 0..vocab {
            let v: f32 = (0..dim).map(|j| codes[t * dim + j] * u[j] / norm).sum();
            vals.push(v as f64);
            mean += v as f64;
        }
        mean /= vocab as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vocab as f64;
        pen += mean * mean + (var.sqrt() - 1.0) * (var.sqrt() - 1.0);
    }
    pen /= projections.max(1) as f64;
    let mut std_sum = 0.0;
    for j in 0..dim {
        let mean: f64 = (0..vocab).map(|t| codes[t * dim + j] as f64).sum::<f64>() / vocab as f64;
        let var: f64 = (0..vocab)
            .map(|t| {
                let d = codes[t * dim + j] as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / vocab as f64;
        std_sum += var.sqrt();
    }
    (pen, std_sum / dim as f64)
}

/// JEPA pretraining of embedding codes in place.
/// sequences: token id sequences (prompt+answer). Context = mean code of
/// up to `ctx_len` tokens before a split point; target = mean code of the
/// next `horizon` tokens from EMA target codes (stop-gradient).
/// Online codes and predictor get analytic gradients; EMA codes follow.
#[allow(clippy::too_many_arguments)]
pub fn jepa_pretrain_codes(
    codes: &mut [f32],
    vocab: usize,
    dim: usize,
    sequences: &[Vec<u32>],
    updates: usize,
    batch: usize,
    lr: f32,
    ema: f32,
    sigreg_weight: f32,
    seed: u64,
) -> JepaReport {
    assert_eq!(codes.len(), vocab * dim);
    let mut target_codes = codes.to_vec();
    let mut pred = Predictor::new(dim, dim * 2, seed ^ 0x4a45_5041);
    let mut rng = Rng::new(seed);
    let usable: Vec<&Vec<u32>> = sequences.iter().filter(|s| s.len() >= 6).collect();
    let (sig0, std0) = sigreg_penalty(codes, vocab, dim, 16, seed);
    let _ = (sig0, std0);
    let mut first_energy = f64::NAN;
    let mut last_energy = 0.0f64;
    for step in 0..updates {
        // accumulate gradients
        let mut g_codes = vec![0.0f32; codes.len()];
        let mut g_w1 = vec![0.0f32; pred.w1.len()];
        let mut g_b1 = vec![0.0f32; pred.b1.len()];
        let mut g_w2 = vec![0.0f32; pred.w2.len()];
        let mut g_b2 = vec![0.0f32; pred.b2.len()];
        let mut energy = 0.0f64;
        for _ in 0..batch {
            if usable.is_empty() {
                break;
            }
            let seq = usable[rng.below(usable.len())];
            let split = 3 + rng.below(seq.len() - 5);
            let ctx_tokens = &seq[split.saturating_sub(8)..split];
            let tgt_tokens = &seq[split..(split + 4).min(seq.len())];
            let mut ctx = vec![0.0f32; dim];
            for &t in ctx_tokens {
                for j in 0..dim {
                    ctx[j] += codes[t as usize * dim + j];
                }
            }
            for v in ctx.iter_mut() {
                *v /= ctx_tokens.len() as f32;
            }
            let mut tgt = vec![0.0f32; dim];
            for &t in tgt_tokens {
                for j in 0..dim {
                    tgt[j] += target_codes[t as usize * dim + j];
                }
            }
            for v in tgt.iter_mut() {
                *v /= tgt_tokens.len() as f32;
            }
            // forward
            let mut h = vec![0.0f32; pred.hid];
            for i in 0..pred.hid {
                let mut a = pred.b1[i];
                for j in 0..dim {
                    a += pred.w1[i * dim + j] * ctx[j];
                }
                h[i] = a.tanh();
            }
            let mut out = vec![0.0f32; dim];
            for i in 0..dim {
                let mut a = pred.b2[i];
                for j in 0..pred.hid {
                    a += pred.w2[i * pred.hid + j] * h[j];
                }
                out[i] = a;
            }
            let scale = 2.0 / (dim as f32 * batch as f32);
            let mut dout = vec![0.0f32; dim];
            for i in 0..dim {
                let d = out[i] - tgt[i];
                energy += (d * d) as f64 / dim as f64 / batch as f64;
                dout[i] = scale * d;
                g_b2[i] += dout[i];
                for j in 0..pred.hid {
                    g_w2[i * pred.hid + j] += dout[i] * h[j];
                }
            }
            let mut dh = vec![0.0f32; pred.hid];
            for j in 0..pred.hid {
                let mut a = 0.0;
                for i in 0..dim {
                    a += pred.w2[i * pred.hid + j] * dout[i];
                }
                dh[j] = a * (1.0 - h[j] * h[j]);
                g_b1[j] += dh[j];
                for k in 0..dim {
                    g_w1[j * dim + k] += dh[j] * ctx[k];
                }
            }
            let mut dctx = vec![0.0f32; dim];
            for k in 0..dim {
                for j in 0..pred.hid {
                    dctx[k] += pred.w1[j * dim + k] * dh[j];
                }
            }
            for &t in ctx_tokens {
                for j in 0..dim {
                    g_codes[t as usize * dim + j] += dctx[j] / ctx_tokens.len() as f32;
                }
            }
        }
        if step == 0 {
            first_energy = energy;
        }
        last_energy = energy;
        // SIGReg gradient approximation: pull per-dim mean to 0 and std to 1
        // via moment matching on codes (sketched version measured in report).
        if sigreg_weight > 0.0 {
            for j in 0..dim {
                let mean: f32 = (0..vocab).map(|t| codes[t * dim + j]).sum::<f32>() / vocab as f32;
                let var: f32 = (0..vocab)
                    .map(|t| {
                        let d = codes[t * dim + j] - mean;
                        d * d
                    })
                    .sum::<f32>()
                    / vocab as f32;
                let std = var.sqrt().max(1e-6);
                for t in 0..vocab {
                    let c = codes[t * dim + j] - mean;
                    // d/dc [mean^2 + (std-1)^2] approx per element
                    g_codes[t * dim + j] += sigreg_weight
                        * (2.0 * mean / vocab as f32
                            + 2.0 * (std - 1.0) * c / (vocab as f32 * std));
                }
            }
        }
        for i in 0..codes.len() {
            codes[i] -= lr * g_codes[i];
        }
        for i in 0..pred.w1.len() {
            pred.w1[i] -= lr * g_w1[i];
        }
        for i in 0..pred.b1.len() {
            pred.b1[i] -= lr * g_b1[i];
        }
        for i in 0..pred.w2.len() {
            pred.w2[i] -= lr * g_w2[i];
        }
        for i in 0..pred.b2.len() {
            pred.b2[i] -= lr * g_b2[i];
        }
        for i in 0..codes.len() {
            target_codes[i] = ema * target_codes[i] + (1.0 - ema) * codes[i];
        }
    }
    let (sig, std) = sigreg_penalty(codes, vocab, dim, 16, seed);
    JepaReport {
        updates,
        initial_energy: first_energy,
        final_energy: last_energy,
        sigreg: sig,
        code_std: std,
    }
}

/// Train a latent predictor on (context, target) embedding pairs.
/// Shared by: distillation (student ctx -> teacher embedding), multimodal
/// masked-patch prediction, tool-use world model (state+action -> next
/// state), conductor expert-output prediction.
pub fn train_predictor_pairs(
    ctxs: &[Vec<f32>],
    tgts: &[Vec<f32>],
    updates: usize,
    batch: usize,
    lr: f32,
    seed: u64,
) -> (Predictor, f64, f64) {
    let dim = ctxs[0].len();
    let mut pred = Predictor::new(dim, dim * 2, seed ^ 0x5041_4952);
    let mut rng = Rng::new(seed);
    let mut first = f64::NAN;
    let mut last = 0.0f64;
    for step in 0..updates {
        let mut g_w1 = vec![0.0f32; pred.w1.len()];
        let mut g_b1 = vec![0.0f32; pred.b1.len()];
        let mut g_w2 = vec![0.0f32; pred.w2.len()];
        let mut g_b2 = vec![0.0f32; pred.b2.len()];
        let mut energy = 0.0f64;
        for _ in 0..batch {
            let i = rng.below(ctxs.len());
            let (ctx, tgt) = (&ctxs[i], &tgts[i]);
            let mut h = vec![0.0f32; pred.hid];
            for a in 0..pred.hid {
                let mut s = pred.b1[a];
                for j in 0..dim {
                    s += pred.w1[a * dim + j] * ctx[j];
                }
                h[a] = s.tanh();
            }
            let scale = 2.0 / (dim as f32 * batch as f32);
            let mut dout = vec![0.0f32; dim];
            for a in 0..dim {
                let mut s = pred.b2[a];
                for j in 0..pred.hid {
                    s += pred.w2[a * pred.hid + j] * h[j];
                }
                let d = s - tgt[a];
                energy += (d * d) as f64 / dim as f64 / batch as f64;
                dout[a] = scale * d;
                g_b2[a] += dout[a];
                for j in 0..pred.hid {
                    g_w2[a * pred.hid + j] += dout[a] * h[j];
                }
            }
            for j in 0..pred.hid {
                let mut a = 0.0;
                for k in 0..dim {
                    a += pred.w2[k * pred.hid + j] * dout[k];
                }
                let dh = a * (1.0 - h[j] * h[j]);
                g_b1[j] += dh;
                for k in 0..dim {
                    g_w1[j * dim + k] += dh * ctx[k];
                }
            }
        }
        if step == 0 {
            first = energy;
        }
        last = energy;
        for i in 0..pred.w1.len() {
            pred.w1[i] -= lr * g_w1[i];
        }
        for i in 0..pred.b1.len() {
            pred.b1[i] -= lr * g_b1[i];
        }
        for i in 0..pred.w2.len() {
            pred.w2[i] -= lr * g_w2[i];
        }
        for i in 0..pred.b2.len() {
            pred.b2[i] -= lr * g_b2[i];
        }
    }
    (pred, first, last)
}

/// Residual latent predictor: pred = prev + MLP(ctx). Correct
/// parameterization for slow-moving recurrent state, where identity
/// (persistence) is a strong baseline a direct predictor underfits.
pub fn train_residual_predictor(
    ctxs: &[Vec<f32>],
    prevs: &[Vec<f32>],
    tgts: &[Vec<f32>],
    updates: usize,
    batch: usize,
    lr: f32,
    seed: u64,
) -> (Predictor, f64, f64) {
    let deltas: Vec<Vec<f32>> = prevs
        .iter()
        .zip(tgts)
        .map(|(p, t)| p.iter().zip(t).map(|(a, b)| b - a).collect())
        .collect();
    train_predictor_pairs(ctxs, &deltas, updates, batch, lr, seed)
}

pub fn residual_energy(pred: &Predictor, ctx: &[f32], prev: &[f32], target: &[f32]) -> f32 {
    let d = pred.predict(ctx);
    prev.iter()
        .zip(&d)
        .zip(target)
        .map(|((p, dd), t)| {
            let e = p + dd - t;
            e * e
        })
        .sum::<f32>()
        / target.len() as f32
}

/// Energy-based expert/library selection: choose the expert whose
/// predicted output embedding has lowest energy to the goal/context
/// target embedding. Returns (expert index, energies).
pub fn select_expert_by_energy(
    predictors: &[Predictor],
    ctx: &[f32],
    goal: &[f32],
) -> (usize, Vec<f32>) {
    let energies: Vec<f32> = predictors.iter().map(|p| p.energy(ctx, goal)).collect();
    let best = energies
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    (best, energies)
}

/// Ridge adapter aligning source embeddings to target embeddings
/// (conductor adapter training in latent space): solves
/// min_W ||X W - Y||^2 + lambda||W||^2. Returns W [dim x dim] row-major
/// mapping x -> W^T x convention: out[j] = sum_i x[i] * W[i*dim+j].
pub fn fit_ridge_adapter(xs: &[Vec<f32>], ys: &[Vec<f32>], lambda: f32) -> Vec<f32> {
    let dim = xs[0].len();
    let mut ata = vec![vec![0.0f64; dim]; dim];
    let mut aty = vec![vec![0.0f64; dim]; dim];
    for (x, y) in xs.iter().zip(ys) {
        for i in 0..dim {
            for j in 0..dim {
                ata[i][j] += x[i] as f64 * x[j] as f64;
                aty[i][j] += x[i] as f64 * y[j] as f64;
            }
        }
    }
    for i in 0..dim {
        ata[i][i] += lambda as f64;
    }
    // Gaussian elimination with multiple RHS.
    let mut m: Vec<Vec<f64>> = (0..dim)
        .map(|i| {
            let mut r = ata[i].clone();
            r.extend_from_slice(&aty[i]);
            r
        })
        .collect();
    for col in 0..dim {
        let piv = (col..dim)
            .max_by(|&a, &b| {
                m[a][col]
                    .abs()
                    .partial_cmp(&m[b][col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        m.swap(col, piv);
        let d = m[col][col];
        if d.abs() < 1e-12 {
            continue;
        }
        for j in col..2 * dim {
            m[col][j] /= d;
        }
        for r in 0..dim {
            if r != col {
                let f = m[r][col];
                for j in col..2 * dim {
                    m[r][j] -= f * m[col][j];
                }
            }
        }
    }
    let mut w = vec![0.0f32; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            w[i * dim + j] = m[i][dim + j] as f32;
        }
    }
    w
}

pub fn apply_adapter(w: &[f32], x: &[f32]) -> Vec<f32> {
    let dim = x.len();
    (0..dim)
        .map(|j| (0..dim).map(|i| x[i] * w[i * dim + j]).sum())
        .collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    dot / (na * nb)
}

/// Energy-based loop halting: continue looping while predicted latent
/// change energy exceeds threshold; returns loops to run.
pub fn halting_loops(energies: &[f32], threshold: f32) -> usize {
    for (i, e) in energies.iter().enumerate() {
        if *e < threshold {
            return i + 1;
        }
    }
    energies.len().max(1)
}

/// Future-state JEPA: the fix for the neutral embedding-code core aux
/// (held-out 3.3332 baseline vs 3.3375 JEPA+SIGReg; codes too shallow).
/// Target moves from embedding codes to the Chimera state itself:
/// per-component residual heads predict the EMA-encoder state embedding
/// at t+horizon from state_t + input, pred = state_t + MLP(state_t, inp)
/// (residual parameterization; per-component heads won 5/6 components vs
/// identity persistence in the Chimera spike). Target is stop-gradient
/// (caller computes it with an EMA copy of the encoder, see ema_update);
/// grad_states returned by train_step is the dx_top-style injection
/// point for the online encoder. SIGReg is optional (weight 0 = EMA-only
/// anti-collapse, I-JEPA style; >0 adds LeJEPA-style moment matching on
/// the state batch). Energy readout = latent MSE per component, for
/// routing/halting/planning. Predictor is training-only unless energy
/// is read at inference, in which case its params count.
///
/// Input conditioning caveat: `input` should be the current token/action
/// embedding, not the intervening future inputs — conditioning on future
/// inputs lets the predictor explain the transition without shaping
/// state_t (shortcut), which is fine for planning energy but weakens
/// the auxiliary representation objective.
#[derive(Clone, Copy, Debug)]
pub struct FutureStateConfig {
    /// Per-component state embedding dim.
    pub state_dim: usize,
    pub input_dim: usize,
    pub hidden: usize,
    /// Prediction horizon k: target is state_{t+k}.
    pub horizon: usize,
    pub ema_decay: f32,
    /// 0.0 disables SIGReg (EMA target only).
    pub sigreg_weight: f32,
    /// true: pred = state + MLP(..); false: direct (ablation arm).
    pub residual: bool,
    /// Predictor SGD learning rate (encoder lr is the caller's).
    pub lr: f32,
}
impl Default for FutureStateConfig {
    fn default() -> Self {
        FutureStateConfig {
            state_dim: 16,
            input_dim: 16,
            hidden: 32,
            horizon: 4,
            ema_decay: 0.99,
            sigreg_weight: 0.0,
            residual: true,
            lr: 0.03,
        }
    }
}

/// Initialization salt shared by the active stack and the legacy combined-API
/// adapter. The seed source remains model/config specific.
pub const STATE_PREDICTOR_SEED_SALT: u64 = 0x4a45_5041_4d49_5845;

/// Shared forward equation for a causal JEPA state predictor. Keeping this
/// parameter-slice form lets the legacy procedural checkpoint store predictor
/// tensors in its existing flat trainable-parameter vector without copying or
/// maintaining a second implementation of the recurrence.
#[allow(clippy::too_many_arguments)]
pub fn state_predictor_forward_into(
    state_dim: usize,
    input_dim: usize,
    hid: usize,
    residual: bool,
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    state: &[f32],
    input: &[f32],
    hidden: &mut [f32],
    output: &mut [f32],
) {
    assert_eq!(state.len(), state_dim);
    assert_eq!(input.len(), input_dim);
    assert_eq!(hidden.len(), hid);
    assert_eq!(output.len(), state_dim);
    let in_dim = state_dim + input_dim;
    assert_eq!(w1.len(), hid * in_dim);
    assert_eq!(b1.len(), hid);
    assert_eq!(w2.len(), state_dim * hid);
    assert_eq!(b2.len(), state_dim);
    for i in 0..hid {
        let mut a = b1[i];
        for j in 0..state_dim {
            a += w1[i * in_dim + j] * state[j];
        }
        for j in 0..input_dim {
            a += w1[i * in_dim + state_dim + j] * input[j];
        }
        hidden[i] = a.tanh();
    }
    for i in 0..state_dim {
        let mut a = b2[i] + if residual { state[i] } else { 0.0 };
        for j in 0..hid {
            a += w2[i * hid + j] * hidden[j];
        }
        output[i] = a;
    }
}

/// One component's residual latent predictor:
/// concat(state, input) -> hidden (tanh) -> state_dim delta.
#[derive(Debug, Clone, PartialEq)]
pub struct StatePredictor {
    pub state_dim: usize,
    pub input_dim: usize,
    pub hid: usize,
    pub residual: bool,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}
impl StatePredictor {
    pub fn new(state_dim: usize, input_dim: usize, hid: usize, residual: bool, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let in_dim = state_dim + input_dim;
        let s1 = 1.0 / (in_dim as f32).sqrt();
        // Small output init: residual head starts near persistence,
        // the strong baseline for slow-moving recurrent state.
        let s2 = 0.1 / (hid as f32).sqrt();
        StatePredictor {
            state_dim,
            input_dim,
            hid,
            residual,
            w1: (0..hid * in_dim).map(|_| rng.gauss() * s1).collect(),
            b1: vec![0.0; hid],
            w2: (0..state_dim * hid).map(|_| rng.gauss() * s2).collect(),
            b2: vec![0.0; state_dim],
        }
    }
    pub fn params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }
    fn forward(&self, state: &[f32], input: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (mut h, mut out) = (vec![0.0f32; self.hid], vec![0.0f32; self.state_dim]);
        self.forward_into(state, input, &mut h, &mut out);
        (out, h)
    }
    fn forward_into(&self, state: &[f32], input: &[f32], h: &mut [f32], out: &mut [f32]) {
        state_predictor_forward_into(
            self.state_dim,
            self.input_dim,
            self.hid,
            self.residual,
            &self.w1,
            &self.b1,
            &self.w2,
            &self.b2,
            state,
            input,
            h,
            out,
        );
    }
    pub fn predict(&self, state: &[f32], input: &[f32]) -> Vec<f32> {
        self.forward(state, input).0
    }
    /// Latent prediction MSE for one (state, input, target) triple.
    pub fn energy(&self, state: &[f32], input: &[f32], target: &[f32]) -> f32 {
        assert_eq!(target.len(), self.state_dim);
        let p = self.predict(state, input);
        p.iter()
            .zip(target)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / self.state_dim as f32
    }
}

/// EMA target-encoder update: ema = decay*ema + (1-decay)*online.
/// Apply to a copy of the encoder params; targets computed from the EMA
/// copy are stop-gradient by construction (no grad path is returned).
pub fn ema_update(ema: &mut [f32], online: &[f32], decay: f32) {
    assert_eq!(ema.len(), online.len());
    assert!(
        (0.0..1.0).contains(&decay),
        "ema decay {decay} not in [0,1)"
    );
    for (e, o) in ema.iter_mut().zip(online) {
        *e = decay * *e + (1.0 - decay) * o;
    }
}

/// Mean of inputs[t+1 ..= t+horizon] (intervening-input summary, for
/// planning-energy conditioning). None if the window runs past the end.
/// For the training auxiliary prefer the current input instead (see
/// FutureStateConfig docs on the future-input shortcut).
pub fn mean_future_input(inputs: &[Vec<f32>], t: usize, horizon: usize) -> Option<Vec<f32>> {
    if horizon == 0 || t + horizon >= inputs.len() {
        return None;
    }
    let dim = inputs[t].len();
    let mut out = vec![0.0f32; dim];
    for inp in &inputs[t + 1..=t + horizon] {
        assert_eq!(inp.len(), dim);
        for j in 0..dim {
            out[j] += inp[j];
        }
    }
    for v in out.iter_mut() {
        *v /= horizon as f32;
    }
    Some(out)
}

pub struct FutureStateStep {
    /// Mean latent MSE, summed over components (each head has its own
    /// loss; total aux loss = energy + sigreg_weight * sigreg).
    pub energy: f64,
    pub per_component_energy: Vec<f64>,
    pub sigreg: f64,
    /// d loss / d state_t, [batch][component][dim]: inject into the
    /// online encoder (dx_top) scaled by the caller's aux weight.
    pub grad_states: Vec<Vec<Vec<f32>>>,
    /// d loss / d input, [batch][input_dim].
    pub grad_inputs: Vec<Vec<f32>>,
}

/// Per-component future-state JEPA heads (one per Chimera component:
/// State Matrix / LIV / TTT-E2E / SuLoRA / ROSA / Gated DeltaNet).
/// Batch shapes: states/targets [batch][component][state_dim],
/// inputs [batch][input_dim] shared across components.
pub struct FutureStateJepa {
    pub config: FutureStateConfig,
    pub heads: Vec<StatePredictor>,
}
impl FutureStateJepa {
    pub fn new(n_components: usize, config: FutureStateConfig, seed: u64) -> Self {
        assert!(n_components > 0 && config.state_dim > 0 && config.horizon > 0);
        assert!((0.0..1.0).contains(&config.ema_decay));
        let heads = (0..n_components)
            .map(|c| {
                StatePredictor::new(
                    config.state_dim,
                    config.input_dim,
                    config.hidden,
                    config.residual,
                    seed ^ 0x4653_4a50u64.wrapping_add(c as u64 * 0x9e37_79b9),
                )
            })
            .collect();
        FutureStateJepa { config, heads }
    }
    pub fn params(&self) -> usize {
        self.heads.iter().map(|h| h.params()).sum()
    }

    fn check(&self, states: &[Vec<Vec<f32>>], inputs: &[Vec<f32>], targets: &[Vec<Vec<f32>>]) {
        assert!(!states.is_empty(), "empty batch");
        assert_eq!(states.len(), inputs.len());
        assert_eq!(states.len(), targets.len());
        for b in 0..states.len() {
            assert_eq!(states[b].len(), self.heads.len());
            assert_eq!(targets[b].len(), self.heads.len());
            assert_eq!(inputs[b].len(), self.config.input_dim);
            for c in 0..self.heads.len() {
                assert_eq!(states[b][c].len(), self.config.state_dim);
                assert_eq!(targets[b][c].len(), self.config.state_dim);
            }
        }
    }

    /// SIGReg-style moment penalty on the state batch: per component/dim
    /// mean^2 + (std-1)^2 across batch, averaged over components/dims.
    pub fn sigreg_penalty_states(&self, states: &[Vec<Vec<f32>>]) -> f64 {
        let (batch, dim) = (states.len(), self.config.state_dim);
        if batch < 2 {
            return 0.0;
        }
        let mut pen = 0.0f64;
        for c in 0..self.heads.len() {
            for j in 0..dim {
                let mean: f64 = states.iter().map(|s| s[c][j] as f64).sum::<f64>() / batch as f64;
                let var: f64 = states
                    .iter()
                    .map(|s| {
                        let d = s[c][j] as f64 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / batch as f64;
                pen += mean * mean + (var.sqrt() - 1.0) * (var.sqrt() - 1.0);
            }
        }
        pen / (self.heads.len() * dim) as f64
    }

    /// Energy readout without updating: (total, per-component).
    pub fn energy_readout(
        &self,
        states: &[Vec<Vec<f32>>],
        inputs: &[Vec<f32>],
        targets: &[Vec<Vec<f32>>],
    ) -> (f64, Vec<f64>) {
        self.check(states, inputs, targets);
        let mut per = vec![0.0f64; self.heads.len()];
        for b in 0..states.len() {
            for (c, head) in self.heads.iter().enumerate() {
                per[c] += head.energy(&states[b][c], &inputs[b], &targets[b][c]) as f64
                    / states.len() as f64;
            }
        }
        (per.iter().sum(), per)
    }

    /// One auxiliary training step: updates predictor heads (SGD,
    /// config.lr), returns energy + gradients wrt state_t/input for the
    /// online encoder. Targets must be stop-gradient EMA state_{t+k}.
    pub fn train_step(
        &mut self,
        states: &[Vec<Vec<f32>>],
        inputs: &[Vec<f32>],
        targets: &[Vec<Vec<f32>>],
    ) -> FutureStateStep {
        self.check(states, inputs, targets);
        let (batch, dim, ncomp) = (states.len(), self.config.state_dim, self.heads.len());
        let mut grad_states = vec![vec![vec![0.0f32; dim]; ncomp]; batch];
        let mut grad_inputs = vec![vec![0.0f32; self.config.input_dim]; batch];
        let mut per_energy = vec![0.0f64; ncomp];
        // Loss per component = mean over batch/dims of squared error;
        // total = sum over components (+ sigreg_weight * SIGReg).
        let scale = 2.0 / (dim as f32 * batch as f32);
        for c in 0..ncomp {
            let head = &mut self.heads[c];
            let in_dim = dim + head.input_dim;
            let mut g_w1 = vec![0.0f32; head.w1.len()];
            let mut g_b1 = vec![0.0f32; head.b1.len()];
            let mut g_w2 = vec![0.0f32; head.w2.len()];
            let mut g_b2 = vec![0.0f32; head.b2.len()];
            let (mut h, mut pred, mut dout) =
                (vec![0.0f32; head.hid], vec![0.0f32; dim], vec![0.0f32; dim]);
            for b in 0..batch {
                head.forward_into(&states[b][c], &inputs[b], &mut h, &mut pred);
                for i in 0..dim {
                    let d = pred[i] - targets[b][c][i];
                    per_energy[c] += (d * d) as f64 / dim as f64 / batch as f64;
                    dout[i] = scale * d;
                    g_b2[i] += dout[i];
                    for j in 0..head.hid {
                        g_w2[i * head.hid + j] += dout[i] * h[j];
                    }
                    if head.residual {
                        grad_states[b][c][i] += dout[i];
                    }
                }
                for j in 0..head.hid {
                    let mut a = 0.0f32;
                    for i in 0..dim {
                        a += head.w2[i * head.hid + j] * dout[i];
                    }
                    let dh = a * (1.0 - h[j] * h[j]);
                    g_b1[j] += dh;
                    for k in 0..dim {
                        g_w1[j * in_dim + k] += dh * states[b][c][k];
                        grad_states[b][c][k] += head.w1[j * in_dim + k] * dh;
                    }
                    for k in 0..head.input_dim {
                        g_w1[j * in_dim + dim + k] += dh * inputs[b][k];
                        grad_inputs[b][k] += head.w1[j * in_dim + dim + k] * dh;
                    }
                }
            }
            let lr = self.config.lr;
            for i in 0..head.w1.len() {
                head.w1[i] -= lr * g_w1[i];
            }
            for i in 0..head.b1.len() {
                head.b1[i] -= lr * g_b1[i];
            }
            for i in 0..head.w2.len() {
                head.w2[i] -= lr * g_w2[i];
            }
            for i in 0..head.b2.len() {
                head.b2[i] -= lr * g_b2[i];
            }
        }
        let sigreg = self.sigreg_penalty_states(states);
        if self.config.sigreg_weight > 0.0 && batch >= 2 {
            let w = self.config.sigreg_weight / (ncomp * dim) as f32;
            for c in 0..ncomp {
                for j in 0..dim {
                    let mean: f32 = states.iter().map(|s| s[c][j]).sum::<f32>() / batch as f32;
                    let var: f32 = states
                        .iter()
                        .map(|s| {
                            let d = s[c][j] - mean;
                            d * d
                        })
                        .sum::<f32>()
                        / batch as f32;
                    let std = var.sqrt().max(1e-6);
                    for b in 0..batch {
                        grad_states[b][c][j] += w
                            * (2.0 * mean / batch as f32
                                + 2.0 * (std - 1.0) * (states[b][c][j] - mean)
                                    / (batch as f32 * std));
                    }
                }
            }
        }
        FutureStateStep {
            energy: per_energy.iter().sum(),
            per_component_energy: per_energy,
            sigreg,
            grad_states,
            grad_inputs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn energy_drops_and_no_collapse() {
        let (vocab, dim) = (64, 8);
        let mut rng = Rng::new(7);
        let mut codes: Vec<f32> = (0..vocab * dim).map(|_| rng.gauss() * 0.5).collect();
        // structured sequences: token groups repeat
        let seqs: Vec<Vec<u32>> = (0..200)
            .map(|i| {
                let base = (i % 8) * 8;
                (0..12).map(|k| (base + (k % 8)) as u32).collect()
            })
            .collect();
        let rep = jepa_pretrain_codes(&mut codes, vocab, dim, &seqs, 200, 32, 0.05, 0.99, 0.1, 42);
        assert!(
            rep.final_energy < rep.initial_energy,
            "{} !< {}",
            rep.final_energy,
            rep.initial_energy
        );
        assert!(rep.code_std > 0.2, "collapsed std {}", rep.code_std);
    }
    #[test]
    fn offset_layout_guard() {
        // vocab192 hidden32 layers2 k3 rank2 emb4 conv4 roles4 role_dim8
        let spec = |r: usize, c: usize| r * 3 + r * 2 + c * 2 + r;
        let total = 3 * (3 * spec(32, 32) + spec(2, 32))
            + spec(8, 32)
            + spec(192, 32)
            + 32 * 4
            + 32
            + 16 * 16 * 8
            + 8 * 32
            + 5
            + 192 * 4
            + 32
            + 4 * 8
            + 8 * 4
            + 4
            + 8 * 2 * 2;
        assert!(embedding_offset(total, 192, 32, 2, 3, 2, 4, 4, 4, 8, 0).is_some());
        assert!(embedding_offset(total + 1, 192, 32, 2, 3, 2, 4, 4, 4, 8, 0).is_none());
        let jepa_params = 6 * 32 * 32 + 3 * 32;
        assert!(embedding_offset(total + jepa_params, 192, 32, 2, 3, 2, 4, 4, 4, 8, 0).is_some());
        assert!(
            embedding_offset(total + jepa_params + 1, 192, 32, 2, 3, 2, 4, 4, 4, 8, 0).is_none()
        );
    }

    #[test]
    fn future_state_grad_check_and_helpers() {
        let cfg = FutureStateConfig {
            state_dim: 3,
            input_dim: 2,
            hidden: 5,
            horizon: 2,
            ema_decay: 0.99,
            sigreg_weight: 0.7,
            residual: true,
            lr: 0.0,
        };
        let mut jepa = FutureStateJepa::new(2, cfg, 11);
        let mut rng = Rng::new(5);
        let states: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|_| {
                (0..2)
                    .map(|_| (0..3).map(|_| rng.gauss() * 0.5).collect())
                    .collect()
            })
            .collect();
        let inputs: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..2).map(|_| rng.gauss()).collect())
            .collect();
        let targets: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|_| {
                (0..2)
                    .map(|_| (0..3).map(|_| rng.gauss() * 0.5).collect())
                    .collect()
            })
            .collect();
        let loss = |j: &FutureStateJepa, s: &[Vec<Vec<f32>>], i: &[Vec<f32>]| {
            j.energy_readout(s, i, &targets).0 + 0.7 * j.sigreg_penalty_states(s)
        };
        let step = jepa.train_step(&states, &inputs, &targets);
        assert_eq!(step.per_component_energy.len(), 2);
        let eps = 1e-3f32;
        let mut s2 = states.clone();
        s2[1][0][2] += eps;
        let fd = (loss(&jepa, &s2, &inputs) - loss(&jepa, &states, &inputs)) / eps as f64;
        assert!(
            (fd - step.grad_states[1][0][2] as f64).abs() < 2e-3,
            "state grad fd {fd} vs {}",
            step.grad_states[1][0][2]
        );
        let mut i2 = inputs.clone();
        i2[2][1] += eps;
        let fd = (loss(&jepa, &states, &i2) - loss(&jepa, &states, &inputs)) / eps as f64;
        assert!(
            (fd - step.grad_inputs[2][1] as f64).abs() < 2e-3,
            "input grad fd {fd} vs {}",
            step.grad_inputs[2][1]
        );
        // Residual head starts near persistence; direct head has same params.
        let direct = FutureStateJepa::new(
            2,
            FutureStateConfig {
                residual: false,
                ..cfg
            },
            11,
        );
        assert_eq!(jepa.params(), direct.params());
        let head = &jepa.heads[0];
        let (st, inp) = (vec![0.3, -0.2, 0.1], vec![0.5, -0.5]);
        let pred = head.predict(&st, &inp);
        let delta: f32 = pred.iter().zip(&st).map(|(a, b)| (a - b) * (a - b)).sum();
        assert!(
            delta < 0.01,
            "residual init delta {delta} not near persistence"
        );
        // EMA + future-input window helpers.
        let mut ema = vec![1.0f32, 3.0];
        ema_update(&mut ema, &[3.0, 1.0], 0.5);
        assert_eq!(ema, vec![2.0, 2.0]);
        let ins = vec![vec![0.0], vec![2.0], vec![4.0], vec![9.0]];
        assert_eq!(mean_future_input(&ins, 0, 2), Some(vec![3.0]));
        assert_eq!(mean_future_input(&ins, 2, 2), None);
    }

    // Synthetic Chimera-like dynamics ablation. Latent z (dim 6, AR 0.92)
    // drives observations; a fixed 6-component recurrent summary h (dim
    // 36, per-component decay/gate; upper half overwritten by fast
    // nuisance noise) is projected by a trainable linear encoder W to a
    // 12-dim state embedding (6 components x 2). Arms shape W with, at
    // matched predictor params/updates/batch/lr: (a) future-state JEPA
    // (residual per-component heads -> EMA state_{t+4}, SIGReg 0.1),
    // (b) same without SIGReg, (c) embedding-code aux (direct heads ->
    // mean future token code, the neutral shallow target), (d) identity
    // (untrained W; persistence energy). Metric: held-out ridge probe
    // state_t -> z_{t+4} MSE (comparable across arms; energies are not,
    // representation scale differs).
    #[test]
    fn future_state_vs_code_aux_ablation() {
        const ZD: usize = 6;
        const XD: usize = 12;
        const HD: usize = 36;
        const CD: usize = 2;
        const NC: usize = 6;
        const SD: usize = 12;
        const K: usize = 4;
        const VOCAB: usize = 64;
        let mut r0 = Rng::new(0);
        let mat = |rng: &mut Rng, rows: usize, cols: usize, s: f32| -> Vec<f32> {
            (0..rows * cols).map(|_| rng.gauss() * s).collect()
        };
        let a_mat = mat(&mut r0, XD, ZD, 1.0 / (ZD as f32).sqrt());
        let b_mat = mat(&mut r0, HD, XD, 1.0 / (XD as f32).sqrt());
        let codes = mat(&mut r0, VOCAB, SD, 0.5);
        let tok_proj = mat(&mut r0, VOCAB, XD, 1.0 / (XD as f32).sqrt());
        let w0 = mat(&mut Rng::new(42), SD, HD, 1.0 / (HD as f32).sqrt());
        let decays = [0.85f32, 0.6, 0.95, 0.9, 0.7, 0.8];
        let gates = [0.3f32, 0.4, 0.2, 0.3, 0.5, 0.3];
        // Pair: (h_t, h_{t+K}, x_t, z_{t+K}, mean future token code)
        type Pair = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
        let gen = |nseq: usize, seed: u64| -> Vec<Pair> {
            let mut rng = Rng::new(seed);
            let mut pairs = Vec::new();
            for _ in 0..nseq {
                let (mut z, mut h) = (vec![0.0f32; ZD], vec![0.0f32; HD]);
                for v in z.iter_mut() {
                    *v = rng.gauss() * 0.5;
                }
                let (mut hs, mut zs, mut xs, mut toks) = (vec![], vec![], vec![], vec![]);
                for _ in 0..40 {
                    let u: Vec<f32> = (0..XD).map(|_| rng.gauss() * 0.3).collect();
                    for i in 0..ZD {
                        z[i] = 0.92 * z[i] + 0.25 * rng.gauss() + 0.1 * u[i];
                    }
                    let x: Vec<f32> = (0..XD)
                        .map(|i| {
                            (0..ZD).map(|j| a_mat[i * ZD + j] * z[j]).sum::<f32>()
                                + rng.gauss() * 0.7
                                + u[i]
                        })
                        .collect();
                    for i in 0..HD {
                        let inp: f32 = (0..XD).map(|j| b_mat[i * XD + j] * x[j]).sum();
                        h[i] = decays[i / (HD / NC)] * h[i] + gates[i / (HD / NC)] * inp.tanh();
                    }
                    for i in HD / 2..HD {
                        h[i] = 0.2 * h[i] + rng.gauss() * 0.8;
                    }
                    let tok = (0..VOCAB)
                        .max_by(|&p, &q| {
                            let score = |t: usize| {
                                (0..XD).map(|j| tok_proj[t * XD + j] * x[j]).sum::<f32>()
                            };
                            score(p).partial_cmp(&score(q)).unwrap()
                        })
                        .unwrap();
                    hs.push(h.clone());
                    zs.push(z.clone());
                    xs.push(x);
                    toks.push(tok);
                }
                for t in 0..40 - K {
                    let mut code = vec![0.0f32; SD];
                    for &tok in &toks[t + 1..=t + K] {
                        for j in 0..SD {
                            code[j] += codes[tok * SD + j] / K as f32;
                        }
                    }
                    pairs.push((
                        hs[t].clone(),
                        hs[t + K].clone(),
                        xs[t].clone(),
                        zs[t + K].clone(),
                        code,
                    ));
                }
            }
            pairs
        };
        let train = gen(200, 1);
        let test = gen(60, 2);
        let encode = |w: &[f32], b: &[f32], h: &[f32]| -> Vec<f32> {
            (0..SD)
                .map(|i| b[i] + (0..HD).map(|j| w[i * HD + j] * h[j]).sum::<f32>())
                .collect()
        };
        let probe = |s: &[Vec<f32>], y: &[Vec<f32>], st: &[Vec<f32>], yt: &[Vec<f32>]| -> f64 {
            let (n, lam) = (s.len(), 1.0f64);
            let xm: Vec<f64> = (0..SD)
                .map(|j| s.iter().map(|r| r[j] as f64).sum::<f64>() / n as f64)
                .collect();
            let ym: Vec<f64> = (0..ZD)
                .map(|j| y.iter().map(|r| r[j] as f64).sum::<f64>() / n as f64)
                .collect();
            let mut m = vec![vec![0.0f64; SD + ZD]; SD];
            for r in 0..n {
                for i in 0..SD {
                    for j in 0..SD {
                        m[i][j] += (s[r][i] as f64 - xm[i]) * (s[r][j] as f64 - xm[j]);
                    }
                    for j in 0..ZD {
                        m[i][SD + j] += (s[r][i] as f64 - xm[i]) * (y[r][j] as f64 - ym[j]);
                    }
                }
            }
            for i in 0..SD {
                m[i][i] += lam;
            }
            for col in 0..SD {
                let piv = (col..SD)
                    .max_by(|&p, &q| m[p][col].abs().partial_cmp(&m[q][col].abs()).unwrap())
                    .unwrap();
                m.swap(col, piv);
                let d = m[col][col];
                for j in col..SD + ZD {
                    m[col][j] /= d;
                }
                for r in 0..SD {
                    if r != col {
                        let f = m[r][col];
                        for j in col..SD + ZD {
                            m[r][j] -= f * m[col][j];
                        }
                    }
                }
            }
            let mut mse = 0.0f64;
            for r in 0..st.len() {
                for j in 0..ZD {
                    let p = ym[j]
                        + (0..SD)
                            .map(|i| (st[r][i] as f64 - xm[i]) * m[i][SD + j])
                            .sum::<f64>();
                    mse += (p - yt[r][j] as f64) * (p - yt[r][j] as f64);
                }
            }
            mse / (st.len() * ZD) as f64
        };
        let y_train: Vec<Vec<f32>> = train.iter().map(|p| p.3.clone()).collect();
        let y_test: Vec<Vec<f32>> = test.iter().map(|p| p.3.clone()).collect();
        let eval = |w: &[f32], b: &[f32]| -> (f64, f64, f64) {
            let s: Vec<Vec<f32>> = train.iter().map(|p| encode(w, b, &p.0)).collect();
            let st: Vec<Vec<f32>> = test.iter().map(|p| encode(w, b, &p.0)).collect();
            let std = (0..SD)
                .map(|j| {
                    let mean = st.iter().map(|r| r[j] as f64).sum::<f64>() / st.len() as f64;
                    (st.iter()
                        .map(|r| {
                            let d = r[j] as f64 - mean;
                            d * d
                        })
                        .sum::<f64>()
                        / st.len() as f64)
                        .sqrt()
                })
                .sum::<f64>()
                / SD as f64;
            (
                probe(&s, &y_train, &st, &y_test),
                probe(&s[..500], &y_train[..500], &st, &y_test),
                std,
            )
        };
        let (base_probe, base_probe500, base_std) = eval(&w0, &[0.0; SD]);
        let base_id: f64 = test
            .iter()
            .map(|p| {
                let (s, sf) = (encode(&w0, &[0.0; SD], &p.0), encode(&w0, &[0.0; SD], &p.1));
                s.iter()
                    .zip(&sf)
                    .map(|(a, b)| ((a - b) * (a - b)) as f64)
                    .sum::<f64>()
                    / SD as f64
            })
            .sum::<f64>()
            / test.len() as f64;
        eprintln!(
            "identity/untrained: probe {base_probe:.4} probe500 {base_probe500:.4} \
                   persistence_energy {base_id:.4} state_std {base_std:.3}"
        );

        // kind: 0 future+SIGReg, 1 future no SIGReg, 2 embedding-code aux
        let run = |kind: usize, seed: u64| -> (f64, f64, f64, f64, usize, f64) {
            let cfg = FutureStateConfig {
                state_dim: CD,
                input_dim: XD,
                hidden: 16,
                horizon: K,
                ema_decay: 0.99,
                sigreg_weight: if kind == 1 { 0.0 } else { 0.1 },
                residual: kind != 2,
                lr: 0.05,
            };
            let mut jepa = FutureStateJepa::new(NC, cfg, seed);
            let (mut w, mut b) = (w0.clone(), vec![0.0f32; SD]);
            let (mut we, mut be) = (w0.clone(), vec![0.0f32; SD]);
            let mut rng = Rng::new(seed ^ 0xba7c4);
            let split = |v: &[f32]| -> Vec<Vec<f32>> {
                (0..NC).map(|c| v[c * CD..(c + 1) * CD].to_vec()).collect()
            };
            for _ in 0..300 {
                let idx: Vec<usize> = (0..64).map(|_| rng.below(train.len())).collect();
                let states: Vec<Vec<Vec<f32>>> = idx
                    .iter()
                    .map(|&i| split(&encode(&w, &b, &train[i].0)))
                    .collect();
                let inputs: Vec<Vec<f32>> = idx.iter().map(|&i| train[i].2.clone()).collect();
                let targets: Vec<Vec<Vec<f32>>> = idx
                    .iter()
                    .map(|&i| {
                        if kind == 2 {
                            split(&train[i].4)
                        } else {
                            split(&encode(&we, &be, &train[i].1))
                        }
                    })
                    .collect();
                let step = jepa.train_step(&states, &inputs, &targets);
                for (bi, &i) in idx.iter().enumerate() {
                    for c in 0..NC {
                        for j in 0..CD {
                            let g = 0.02 * step.grad_states[bi][c][j];
                            b[c * CD + j] -= g;
                            for k in 0..HD {
                                w[(c * CD + j) * HD + k] -= g * train[i].0[k];
                            }
                        }
                    }
                }
                ema_update(&mut we, &w, cfg.ema_decay);
                ema_update(&mut be, &b, cfg.ema_decay);
            }
            let (p, p500, std) = eval(&w, &b);
            let states: Vec<Vec<Vec<f32>>> =
                test.iter().map(|q| split(&encode(&w, &b, &q.0))).collect();
            let inputs: Vec<Vec<f32>> = test.iter().map(|q| q.2.clone()).collect();
            let targets: Vec<Vec<Vec<f32>>> = test
                .iter()
                .map(|q| {
                    if kind == 2 {
                        split(&q.4)
                    } else {
                        split(&encode(&we, &be, &q.1))
                    }
                })
                .collect();
            let head_e = jepa.energy_readout(&states, &inputs, &targets).0 / NC as f64;
            let id_e: f64 = test
                .iter()
                .map(|q| {
                    let (s, sf) = (encode(&w, &b, &q.0), encode(&we, &be, &q.1));
                    s.iter()
                        .zip(&sf)
                        .map(|(a, bb)| ((a - bb) * (a - bb)) as f64)
                        .sum::<f64>()
                        / SD as f64
                })
                .sum::<f64>()
                / test.len() as f64;
            (p, p500, id_e, head_e, jepa.params(), std)
        };
        let mut results = Vec::new();
        for (kind, name) in [
            (0, "future+SIGReg"),
            (1, "future noSIGReg"),
            (2, "embedding-code"),
        ] {
            let rs: Vec<_> = [3u64, 4].iter().map(|&s| run(kind, s)).collect();
            let mean = |f: &dyn Fn(&(f64, f64, f64, f64, usize, f64)) -> f64| {
                rs.iter().map(f).sum::<f64>() / rs.len() as f64
            };
            let r = (
                mean(&|r| r.0),
                mean(&|r| r.1),
                mean(&|r| r.2),
                mean(&|r| r.3),
                rs[0].4,
                mean(&|r| r.5),
            );
            eprintln!(
                "{name}: probe {:.4} probe500 {:.4} persistence_energy {:.4} \
                       head_energy {:.4} predictor_params {} state_std {:.3}",
                r.0, r.1, r.2, r.3, r.4, r.5
            );
            results.push(r);
        }
        assert_eq!(results[0].4, results[2].4, "predictor params must match");
        assert!(
            results[0].0 < 0.93 * results[2].0,
            "future probe {} !< code probe {}",
            results[0].0,
            results[2].0
        );
        assert!(
            results[0].0 < 0.93 * base_probe,
            "future probe {} !< untrained {base_probe}",
            results[0].0
        );
        assert!(
            results[0].3 < results[0].2,
            "head energy {} !< persistence {}",
            results[0].3,
            results[0].2
        );
        assert!(
            results[0].5 > 0.2,
            "future+SIGReg collapsed std {}",
            results[0].5
        );
    }
}
