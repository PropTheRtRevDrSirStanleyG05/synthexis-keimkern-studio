//! JEPA inside the universal-tokenizer + TTT-bridge stack (spike).
//!
//! Stanley (2026-12-12): universal tokenizer gives every expert a common
//! currency (cross-tokenizer adapters + byte fallback, docs/
//! universal-tokenizer.md); the TTT bridge learns residual-dialect
//! translation online in fast-weight state (docs/ttt-bridge.md). Does
//! JEPA fit into that composition? Four candidate surfaces, each
//! ablated in examples/jepa_bridge_ablate.rs vs tokenizer+TTT alone:
//!
//! 1. Masked-span JEPA over universal token embeddings: context span
//!    embedding predicts masked span embedding (EMA target, stop-grad).
//!    Hypothesis: structured universal embeddings (predictable semantic
//!    directions kept, noise discarded) are easier for a low-rank
//!    cross-tokenizer adapter / TTT bridge to align than random codes.
//! 2. Energy-gated TTT writes: JEPA prediction energy of a chunk gates
//!    whether the bridge writes at all. Redundant/predictable chunks
//!    skip the write (saves compute + overwrite); novel chunks write
//!    under the bridge's existing safeguards. Note the tension with
//!    Titans-style surprise (write MORE on surprise) and with the
//!    bridge's measured inverted surprise gate (damp LR on loss spike
//!    because overwrite was the failure): energy here decides
//!    write/skip, the bridge still decides step size.
//! 3. JEPA alignment loss for cross-tokenizer adapters: in addition to
//!    delta imitation (||db' - da||^2), the adapted expert state must
//!    predict the future universal latent. Delta imitation caps the
//!    expert at copying the host; a latent-prediction term rewards
//!    keeping predictable structure the host delta may not carry.
//! 4. Latent future-state prediction across expert switches: a
//!    residual predictor forecasts the next universal latent; energy
//!    spike = probable expert/domain switch, used to snapshot the
//!    anchor / reopen the gate before the bridge overwrites itself.
//!
//! Standalone module (no crate deps; lib.rs wiring at integration,
//! parallel rounds own that file). Tests: rustc --edition 2021 --test
//! src/jepa_bridge.rs. Measurements: docs/jepa-tokenizer-ttt.md.

/// Deterministic RNG (splitmix64), same family as jepa.rs / core.
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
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
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-9)
}

/// Mean row-wise cosine between two row-major batches.
pub fn batch_cosine(a: &[f32], b: &[f32], dim: usize) -> f32 {
    let n = a.len() / dim;
    if n == 0 {
        return 0.0;
    }
    (0..n)
        .map(|t| cosine(&a[t * dim..(t + 1) * dim], &b[t * dim..(t + 1) * dim]))
        .sum::<f32>()
        / n as f32
}

/// Relative MSE: mean squared error / mean target energy (the bridge's
/// loss normalisation, so numbers compare across surfaces).
pub fn relative_mse(pred: &[f32], target: &[f32]) -> f32 {
    if pred.is_empty() {
        return 0.0;
    }
    let scale = (target.iter().map(|x| x * x).sum::<f32>() / target.len() as f32).max(1e-9);
    pred.iter()
        .zip(target)
        .map(|(p, t)| (p - t) * (p - t))
        .sum::<f32>()
        / pred.len() as f32
        / scale
}

/// Residual linear latent predictor: pred = ctx + W ctx + b, W small-init
/// so it starts near persistence (the residual parameterisation that won
/// 5/6 Chimera components in docs/jepa-keimkern.md). Used for masked-span
/// prediction, future-state prediction, and switch energy.
#[derive(Clone, Debug)]
pub struct LatentPredictor {
    pub dim: usize,
    /// [dim][dim] row-major correction.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl LatentPredictor {
    pub fn new(dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s = 0.1 / (dim as f32).sqrt();
        Self {
            dim,
            w: (0..dim * dim).map(|_| rng.gauss() * s).collect(),
            b: vec![0.0; dim],
        }
    }

    pub fn predict(&self, ctx: &[f32], out: &mut [f32]) {
        let d = self.dim;
        for i in 0..d {
            let mut acc = ctx[i] + self.b[i];
            for j in 0..d {
                acc += self.w[i * d + j] * ctx[j];
            }
            out[i] = acc;
        }
    }

    /// JEPA energy: latent prediction MSE (per-dim).
    pub fn energy(&self, ctx: &[f32], target: &[f32]) -> f32 {
        let mut pred = vec![0.0; self.dim];
        self.predict(ctx, &mut pred);
        pred.iter()
            .zip(target)
            .map(|(p, t)| (p - t) * (p - t))
            .sum::<f32>()
            / self.dim as f32
    }

    /// One SGD step on a batch of (ctx, target) rows; target is
    /// stop-gradient (EMA encoder output in real use). Returns mean
    /// pre-update energy. Optionally returns gradient wrt ctx rows
    /// (for shaping embeddings / adapter outputs upstream).
    pub fn train_batch(
        &mut self,
        ctx: &[f32],
        target: &[f32],
        lr: f32,
        grad_ctx: Option<&mut [f32]>,
    ) -> f32 {
        let d = self.dim;
        let n = ctx.len() / d;
        if n == 0 {
            return 0.0;
        }
        let mut gw = vec![0.0f32; d * d];
        let mut gb = vec![0.0f32; d];
        let mut energy = 0.0f32;
        let mut pred = vec![0.0f32; d];
        let mut gctx = vec![0.0f32; ctx.len()];
        for t in 0..n {
            let c = &ctx[t * d..(t + 1) * d];
            let y = &target[t * d..(t + 1) * d];
            self.predict(c, &mut pred);
            for i in 0..d {
                let e = (pred[i] - y[i]) / (n * d) as f32;
                energy += (pred[i] - y[i]) * (pred[i] - y[i]) / (n * d) as f32;
                gb[i] += 2.0 * e;
                // d pred_i / d ctx_j = delta_ij + W_ij.
                gctx[t * d + i] += 2.0 * e;
                for j in 0..d {
                    gw[i * d + j] += 2.0 * e * c[j];
                    gctx[t * d + j] += 2.0 * e * self.w[i * d + j];
                }
            }
        }
        // Update-norm clip: single-transition online training
        // (switch detector) diverges without it when state norm
        // grows; cap ||lr * grad||, not just ||grad||.
        let gnorm = gw.iter().map(|x| x * x).sum::<f32>().sqrt();
        let clip = if lr * gnorm > 0.5 {
            0.5 / (lr * gnorm)
        } else {
            1.0
        };
        for i in 0..d * d {
            self.w[i] -= lr * clip * gw[i];
        }
        for i in 0..d {
            self.b[i] -= lr * clip * gb[i];
        }
        if let Some(g) = grad_ctx {
            g.copy_from_slice(&gctx);
        }
        energy
    }

    /// Stored bytes at fp16 (predictor is training-only unless its
    /// energy gates writes / detects switches at inference, then count).
    pub fn bytes_fp16(&self) -> usize {
        (self.w.len() + self.b.len()) * 2
    }
}

/// Masked-span JEPA over universal token embeddings.
///
/// Online embeddings are shaped so a context span's mean embedding
/// predicts a masked span's mean EMA embedding. The predictor is
/// discarded after pretraining; the embeddings are the product (they
/// initialise the universal side of cross-tokenizer adapters instead
/// of random / mean-pool-only codes).
#[derive(Clone, Debug)]
pub struct MaskedSpanJepa {
    pub vocab: usize,
    pub dim: usize,
    /// Online embeddings [vocab][dim].
    pub emb: Vec<f32>,
    /// EMA target embeddings (stop-gradient).
    pub ema: Vec<f32>,
    pub predictor: LatentPredictor,
    pub ema_decay: f32,
    /// Target = last token's EMA embedding instead of masked-span
    /// mean. Span-mean targets over a bare embedding table collapse
    /// toward the zero mean (ctx mean and target mean are both near
    /// zero for random codes, so persistence already minimises
    /// energy and embeddings stay random — measured neutral, cf.
    /// embedding-code JEPA in docs/jepa-keimkern.md). A single-token
    /// target has unit norm and forces topic structure.
    pub target_last_token: bool,
    /// Project embedding rows to unit norm after each step
    /// (anti-collapse: without it, same-topic pulls shrink rows
    /// toward the topic mean near zero instead of clustering).
    pub normalize_rows: bool,
}

impl MaskedSpanJepa {
    pub fn new(vocab: usize, dim: usize, seed: u64, ema_decay: f32) -> Self {
        let mut rng = Rng::new(seed);
        let s = 1.0 / (dim as f32).sqrt();
        let emb: Vec<f32> = (0..vocab * dim).map(|_| rng.gauss() * s).collect();
        Self {
            vocab,
            dim,
            ema: emb.clone(),
            emb,
            predictor: LatentPredictor::new(dim, seed ^ 0x51ab),
            ema_decay,
            target_last_token: false,
            normalize_rows: false,
        }
    }

    fn span_mean(&self, table: &[f32], ids: &[u32], out: &mut [f32]) {
        out.iter_mut().for_each(|x| *x = 0.0);
        if ids.is_empty() {
            return;
        }
        for &id in ids {
            let row = &table[id as usize * self.dim..(id as usize + 1) * self.dim];
            for d in 0..self.dim {
                out[d] += row[d] / ids.len() as f32;
            }
        }
    }

    /// Context embedding (online table) for a span of universal ids.
    pub fn context_embedding(&self, ids: &[u32]) -> Vec<f32> {
        let mut out = vec![0.0; self.dim];
        self.span_mean(&self.emb, ids, &mut out);
        out
    }

    /// Energy of predicting `target_ids` span from `ctx_ids` span.
    pub fn span_energy(&self, ctx_ids: &[u32], target_ids: &[u32]) -> f32 {
        let ctx = self.context_embedding(ctx_ids);
        let mut tgt = vec![0.0; self.dim];
        self.span_mean(&self.ema, target_ids, &mut tgt);
        self.predictor.energy(&ctx, &tgt)
    }

    /// One masked-span training step over a batch of sequences: each
    /// sequence is split ctx | masked-target at a random point.
    /// Gradients flow to predictor + online context embeddings only.
    /// Returns mean pre-update energy.
    pub fn train_step(&mut self, seqs: &[Vec<u32>], lr: f32, rng: &mut Rng) -> f32 {
        let d = self.dim;
        let mut ctxs = Vec::new();
        let mut tgts = Vec::new();
        let mut spans: Vec<Vec<u32>> = Vec::new();
        for seq in seqs {
            if seq.len() < 4 {
                continue;
            }
            let split = 2 + rng.below(seq.len() - 3);
            let ctx = self.context_embedding(&seq[..split]);
            let mut tgt = vec![0.0; d];
            if self.target_last_token {
                let id = seq[split] as usize;
                tgt.copy_from_slice(&self.ema[id * d..(id + 1) * d]);
            } else {
                self.span_mean(&self.ema, &seq[split..], &mut tgt);
            }
            ctxs.extend_from_slice(&ctx);
            tgts.extend_from_slice(&tgt);
            spans.push(seq[..split].to_vec());
        }
        if spans.is_empty() {
            return 0.0;
        }
        // train_batch gradients are batch-mean normalised; undo the
        // batch factor so `lr` is per-example scale, and clip each
        // token's embedding update (unclipped scatter diverges).
        let eff_lr = lr * spans.len() as f32;
        let mut gctx = vec![0.0f32; ctxs.len()];
        let energy = self
            .predictor
            .train_batch(&ctxs, &tgts, eff_lr, Some(&mut gctx));
        // Scatter context gradient into online embeddings (mean-pool
        // Jacobian: each token gets grad / span_len).
        for (t, span) in spans.iter().enumerate() {
            let gnorm = gctx[t * d..(t + 1) * d]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
            // Cap per-token update norm at 0.05.
            let upd = eff_lr * gnorm / span.len() as f32;
            let clip = if upd > 0.05 { 0.05 / upd } else { 1.0 };
            for &id in span {
                for dim in 0..d {
                    self.emb[id as usize * d + dim] -=
                        eff_lr * clip * gctx[t * d + dim] / span.len() as f32;
                }
            }
        }
        if self.normalize_rows {
            for t in 0..self.vocab {
                let row = &mut self.emb[t * d..(t + 1) * d];
                let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                row.iter_mut().for_each(|x| *x /= n);
            }
        }
        // EMA target follow.
        let a = 1.0 - self.ema_decay;
        for i in 0..self.emb.len() {
            self.ema[i] += a * (self.emb[i] - self.ema[i]);
        }
        energy
    }

    /// Mean embedding norm / per-dim std (collapse diagnostics).
    pub fn embedding_stats(&self) -> (f32, f32) {
        let (v, d) = (self.vocab, self.dim);
        let mut norm = 0.0f32;
        for t in 0..v {
            norm += self.emb[t * d..(t + 1) * d]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
        }
        norm /= v as f32;
        let mut std = 0.0f32;
        for dim in 0..d {
            let mean = (0..v).map(|t| self.emb[t * d + dim]).sum::<f32>() / v as f32;
            let var = (0..v)
                .map(|t| (self.emb[t * d + dim] - mean).powi(2))
                .sum::<f32>()
                / v as f32;
            std += var.sqrt();
        }
        (norm, std / d as f32)
    }

    /// Bytes: embeddings fp16 (product) + predictor fp16 (training-only
    /// unless energy is used at inference). EMA copy is training RAM.
    pub fn bytes_fp16(&self) -> (usize, usize) {
        (self.emb.len() * 2, self.predictor.bytes_fp16())
    }
}

/// Energy gate for TTT writes. Tracks an EMA of chunk JEPA energy;
/// a chunk writes only when its energy exceeds `factor * ema`
/// (novel relative to recent stream) or an absolute floor, after a
/// warmup of always-write chunks. Skipped chunks still update the
/// EMA (they are evidence the stream is predictable).
#[derive(Clone, Debug)]
pub struct EnergyGate {
    pub factor: f32,
    pub floor: f32,
    pub ema_decay: f32,
    pub warmup: u64,
    pub ema: f32,
    pub seen: u64,
    pub writes: u64,
    pub skips: u64,
}

impl EnergyGate {
    pub fn new(factor: f32, floor: f32, warmup: u64) -> Self {
        Self {
            factor,
            floor,
            ema_decay: 0.9,
            ema: 0.0,
            seen: 0,
            writes: 0,
            skips: 0,
            warmup,
        }
    }

    /// Decide write/skip for a chunk with this JEPA energy, then
    /// fold the energy into the EMA.
    pub fn decide(&mut self, energy: f32) -> bool {
        let write = self.seen < self.warmup
            || self.ema <= 0.0
            || energy > (self.factor * self.ema).max(self.floor);
        if write {
            self.writes += 1;
        } else {
            self.skips += 1;
        }
        self.ema = if self.seen == 0 {
            energy
        } else {
            self.ema_decay * self.ema + (1.0 - self.ema_decay) * energy
        };
        self.seen += 1;
        write
    }

    pub fn write_fraction(&self) -> f32 {
        if self.seen == 0 {
            0.0
        } else {
            self.writes as f32 / self.seen as f32
        }
    }

    /// Gate state is a handful of scalars.
    pub fn bytes(&self) -> usize {
        32
    }
}

/// JEPA alignment term for adapter training: adapted expert states
/// (rows) should predict the future universal latent (rows) through
/// the latent predictor. Returns (relative energy, gradient wrt the
/// adapted rows) so it can be added to the bridge's delta loss with
/// weight lambda. Predictor itself is not updated here (it is the
/// universal-side world model; updating it on expert states would
/// let it chase the adapter instead of anchoring it).
pub fn alignment_loss_grad(
    predictor: &LatentPredictor,
    adapted: &[f32],
    future_universal: &[f32],
) -> (f32, Vec<f32>) {
    let d = predictor.dim;
    let n = adapted.len() / d;
    let mut grad = vec![0.0f32; adapted.len()];
    if n == 0 {
        return (0.0, grad);
    }
    let scale = (future_universal.iter().map(|x| x * x).sum::<f32>()
        / future_universal.len() as f32)
        .max(1e-9);
    let mut pred = vec![0.0f32; d];
    let mut loss = 0.0f32;
    for t in 0..n {
        let c = &adapted[t * d..(t + 1) * d];
        let y = &future_universal[t * d..(t + 1) * d];
        predictor.predict(c, &mut pred);
        for i in 0..d {
            let e = (pred[i] - y[i]) / (n * d) as f32 / scale;
            loss += (pred[i] - y[i]) * (pred[i] - y[i]) / (n * d) as f32 / scale;
            grad[t * d + i] += 2.0 * e;
            for j in 0..d {
                grad[t * d + j] += 2.0 * e * predictor.w[i * d + j];
            }
        }
    }
    (loss, grad)
}

/// Expert-switch detector: residual future-state predictor + energy
/// threshold relative to a running EMA (same shape as EnergyGate but
/// reporting detection, and resetting its EMA on a detected switch
/// so one switch does not mask the next).
#[derive(Clone, Debug)]
pub struct SwitchDetector {
    pub predictor: LatentPredictor,
    pub factor: f32,
    pub ema: f32,
    pub seen: u64,
    pub detections: u64,
}

impl SwitchDetector {
    pub fn new(dim: usize, factor: f32, seed: u64) -> Self {
        Self {
            predictor: LatentPredictor::new(dim, seed),
            factor,
            ema: 0.0,
            seen: 0,
            detections: 0,
        }
    }

    /// Observe a latent transition ctx -> next. Returns (energy,
    /// switch_detected). Predictor trains online on every transition
    /// (small lr) so it tracks the current expert's dynamics.
    pub fn observe(&mut self, ctx: &[f32], next: &[f32], lr: f32) -> (f32, bool) {
        // Relative energy (per target energy): scale-invariant, so a
        // decaying/growing latent norm does not mask a switch.
        let scale = (next.iter().map(|x| x * x).sum::<f32>() / next.len() as f32).max(1e-9);
        let energy = self.predictor.energy(ctx, next) / scale;
        let detected = self.seen >= 8 && self.ema > 0.0 && energy > self.factor * self.ema;
        if detected {
            self.detections += 1;
            self.ema = energy; // re-baseline to the new expert
        } else {
            self.ema = if self.seen == 0 {
                energy
            } else {
                0.9 * self.ema + 0.1 * energy
            };
        }
        self.seen += 1;
        self.predictor.train_batch(ctx, next, lr, None);
        (energy, detected)
    }

    pub fn bytes_fp16(&self) -> usize {
        self.predictor.bytes_fp16() + 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictor_learns_and_energy_drops() {
        let d = 16;
        let mut p = LatentPredictor::new(d, 3);
        let mut rng = Rng::new(7);
        // target = ctx + 0.5 * roll(ctx, 1)
        let make = |rng: &mut Rng, n: usize| {
            let ctx: Vec<f32> = (0..n * d).map(|_| rng.gauss()).collect();
            let mut tgt = ctx.clone();
            for t in 0..n {
                for i in 0..d {
                    tgt[t * d + i] += 0.5 * ctx[t * d + (i + 1) % d];
                }
            }
            (ctx, tgt)
        };
        let (ctx, tgt) = make(&mut rng, 64);
        let first = p.train_batch(&ctx, &tgt, 0.5, None);
        let mut last = first;
        for _ in 0..80 {
            last = p.train_batch(&ctx, &tgt, 0.5, None);
        }
        assert!(last < first * 0.3, "energy {first} -> {last}");
        assert_eq!(p.bytes_fp16(), (d * d + d) * 2);
    }

    #[test]
    fn predictor_grad_ctx_finite_difference() {
        let d = 4;
        let p = LatentPredictor::new(d, 5);
        let ctx: Vec<f32> = (0..2 * d).map(|i| i as f32 * 0.3 - 1.0).collect();
        let tgt: Vec<f32> = (0..2 * d).map(|i| (i as f32).sin()).collect();
        let mut g = vec![0.0; ctx.len()];
        let mut p2 = p.clone();
        p2.train_batch(&ctx, &tgt, 0.0, Some(&mut g));
        let eps = 1e-3f32;
        for idx in [0usize, 3, 5] {
            let mut plus = ctx.clone();
            plus[idx] += eps;
            let mut minus = ctx.clone();
            minus[idx] -= eps;
            let e = |c: &[f32]| {
                (0..2)
                    .map(|t| p.energy(&c[t * d..(t + 1) * d], &tgt[t * d..(t + 1) * d]))
                    .sum::<f32>()
                    / 2.0
            };
            let fd = (e(&plus) - e(&minus)) / (2.0 * eps);
            assert!(
                (fd - g[idx]).abs() < 0.02,
                "idx {idx}: fd {fd} vs grad {}",
                g[idx]
            );
        }
    }

    #[test]
    fn masked_span_jepa_trains_without_collapse() {
        // Topic-clustered token stream: vocab 128, 8 topics; sequences
        // stay in-topic, so context span predicts masked span topic.
        let (vocab, dim) = (128usize, 16usize);
        let mut jepa = MaskedSpanJepa::new(vocab, dim, 11, 0.99);
        let mut rng = Rng::new(99);
        let seqs: Vec<Vec<u32>> = (0..64)
            .map(|_| {
                let topic = rng.below(8);
                (0..16)
                    .map(|_| (topic * 16 + rng.below(16)) as u32)
                    .collect()
            })
            .collect();
        let first = jepa.train_step(&seqs, 0.05, &mut rng);
        let mut last = first;
        for _ in 0..120 {
            last = jepa.train_step(&seqs, 0.05, &mut rng);
        }
        let (norm, std) = jepa.embedding_stats();
        eprintln!("masked-span energy {first:.4} -> {last:.4}, emb norm {norm:.3} std {std:.3}");
        assert!(last < first, "energy did not drop");
        assert!(std > 0.05, "embeddings collapsed, std {std}");
        // Same-topic spans closer than cross-topic spans.
        let a = jepa.context_embedding(&[0, 1, 2, 3]);
        let b = jepa.context_embedding(&[4, 5, 6, 7]);
        let c = jepa.context_embedding(&[64, 65, 66, 67]);
        assert!(
            cosine(&a, &b) > cosine(&a, &c),
            "topic structure not learned: {} vs {}",
            cosine(&a, &b),
            cosine(&a, &c)
        );
    }

    #[test]
    fn energy_gate_skips_predictable_writes_novel() {
        let mut gate = EnergyGate::new(1.5, 0.0, 4);
        for _ in 0..20 {
            gate.decide(0.10);
        }
        let writes_before = gate.writes;
        assert!(!gate.decide(0.10), "predictable chunk wrote");
        assert!(gate.decide(1.00), "novel chunk skipped");
        assert_eq!(gate.writes, writes_before + 1);
        assert!(gate.write_fraction() < 0.5);
    }

    #[test]
    fn alignment_loss_grad_finite_difference() {
        let d = 4;
        let p = LatentPredictor::new(d, 9);
        let adapted: Vec<f32> = (0..3 * d).map(|i| i as f32 * 0.2 - 0.7).collect();
        let future: Vec<f32> = (0..3 * d).map(|i| (i as f32 * 0.5).cos()).collect();
        let (loss, g) = alignment_loss_grad(&p, &adapted, &future);
        assert!(loss > 0.0);
        let eps = 1e-3f32;
        for idx in [1usize, 6] {
            let mut plus = adapted.clone();
            plus[idx] += eps;
            let mut minus = adapted.clone();
            minus[idx] -= eps;
            let fd = (alignment_loss_grad(&p, &plus, &future).0
                - alignment_loss_grad(&p, &minus, &future).0)
                / (2.0 * eps);
            assert!(
                (fd - g[idx]).abs() < 0.02,
                "idx {idx}: fd {fd} vs {}",
                g[idx]
            );
        }
    }

    #[test]
    fn switch_detector_flags_dynamics_change() {
        let d = 16;
        let mut det = SwitchDetector::new(d, 3.0, 21);
        let mut rng = Rng::new(31);
        // Expert A dynamics: next = 0.7 ctx + 0.2 roll1 (stable norm);
        // B: next = 0.85 roll5 (different dialect rotation).
        let mut ctx: Vec<f32> = (0..d).map(|_| rng.gauss()).collect();
        let mut false_alarms = 0;
        for _ in 0..60 {
            let mut next = vec![0.0; d];
            for i in 0..d {
                next[i] = 0.7 * ctx[i] + 0.2 * ctx[(i + 1) % d] + 0.05 * rng.gauss();
            }
            let (_, detected) = det.observe(&ctx, &next, 0.2);
            if detected {
                false_alarms += 1;
            }
            ctx = next;
        }
        let mut detected_at = None;
        for step in 0..10 {
            let next: Vec<f32> = (0..d)
                .map(|i| 0.85 * ctx[(i + 5) % d] + 0.05 * rng.gauss())
                .collect();
            let (energy, detected) = det.observe(&ctx, &next, 0.2);
            if detected && detected_at.is_none() {
                detected_at = Some(step);
            }
            ctx = next;
        }
        eprintln!("switch false_alarms={false_alarms} detected_at={detected_at:?}");
        assert!(detected_at.is_some(), "switch never detected");
    }
}
