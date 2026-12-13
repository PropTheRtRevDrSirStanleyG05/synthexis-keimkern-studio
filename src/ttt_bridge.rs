//! TTT bridge: fast-weight low-rank adapter between seeded experts.
//!
//! Stanley (2026-12-12): TTT in some form to combine seeded models
//! into a singular intelligence, and TTT everywhere possible.
//!
//! Design: each expert's MLP delta is norm-matched into the host
//! residual stream, then corrected by a fast-weight low-rank map
//! `db' = db + gate * (db @ V) @ U^T` whose (U, V, gate) are updated
//! at test time by gradient steps on a self-supervised
//! delta-prediction loss `||db' - da||^2 / ||da||^2` (host delta as
//! teacher signal), or on next-token LM loss in the TTT-E2E variant.
//! The fast weights are the common currency between experts: small
//! (rank 32, fp16 state ~2.2 MB for 30 layers at hidden 576 before
//! safeguards), per-agent, resettable, and continually adaptable.
//!
//! Continual-learning safeguards (2026-12-12 forgetting fix; spike
//! showed prose->code adaptation hurt both domains and lr 0.2
//! diverged, docs/ttt-bridge.md):
//! - Replay buffer: bounded ring of past chunks (strided row
//!   subsample per chunk). Each update optimises the joint objective
//!   `L_current + replay_weight * L_replay` in ONE gradient step, so
//!   a new domain cannot silently overwrite the old one while its
//!   chunks are still in the ring.
//! - Anchor snapshot + decay-to-anchor: pull is toward a snapshot
//!   of (U, V) (`snapshot_anchor()`, e.g. at a domain/session
//!   boundary), not just toward U=0, with total coefficient
//!   `decay + anchor_strength` (default anchor_strength 0.06; the
//!   spike's decay 0.02 alone was too weak to matter). The anchor
//!   also follows the weights by a slow EMA (`anchor_ema`, default
//!   0.01/update, half-life ~69 updates) so protection decays
//!   gracefully instead of freezing adaptation forever.
//! - Surprise/energy-gated LR: effective LR is scaled by
//!   `clamp(sqrt(loss_ema / loss), 0.2, 1.25)` — a loss spike
//!   (domain switch / divergence onset) damps the step instead of
//!   amplifying the write (Titans writes MORE on surprise; for a
//!   translation bridge the measured failure was overwrite, so the
//!   gate is inverted on purpose), times `loss / (loss + 0.02)` so
//!   an already-fit chunk stops writing noise.
//! - Learned gate scalar: `gate = sigmoid(gate_logit)` scales the
//!   correction and is gradient-trained on the same joint loss
//!   (`dL/dgate` analytic, logit clamped to [-4, 4]). If the
//!   correction starts hurting, the gate closes before the weights
//!   have to unlearn. Zero-init U keeps identity at init regardless.
//! - LR warmup (`warmup_steps`, sqrt ramp) + tighter gradient clip
//!   (1.0, was 10.0 — never bound at spike scale) + trust region:
//!   per-step ||dU||, ||dV|| capped at `trust_radius` scaled by
//!   sqrt(dim*rank/256), so no single chunk (or absurd LR) can move
//!   the bridge arbitrarily far. Measured: lr 5.0 stays bounded and
//!   still learns (tests below); baseline config diverges.
//!
//! State accounting: `state_bytes()` = persistent fp16 (U+V+anchor
//! U+V, 2x the pre-safeguard bridge); `replay_bytes()` = ring at
//! fp16 (rows are held f32 in RAM, 2x that); `total_state_bytes()`
//! = sum. Replay is the expensive part per layer — integration
//! should share one chunk store across layers (store token ids or
//! deltas once), not replicate this ring 30x. See docs.
//!
//! This module is the standalone primitive; wiring into lib.rs /
//! combined.rs awaits the integration pass (parallel edits).
//! Spike measurements: docs/ttt-bridge.md, examples/ttt_bridge_spike.py.

use std::collections::VecDeque;

/// Fast-weight low-rank bridge for one layer.
#[derive(Clone, Debug)]
pub struct TttBridge {
    pub dim: usize,
    pub rank: usize,
    /// Input factor V: dim x rank, row-major.
    pub v: Vec<f32>,
    /// Output factor U: dim x rank, row-major. Zero-init = identity.
    pub u: Vec<f32>,
    /// Anchor snapshot of U (decay target; zero until snapshot/EMA).
    pub anchor_u: Vec<f32>,
    /// Anchor snapshot of V (init V until snapshot/EMA).
    pub anchor_v: Vec<f32>,
    /// Learning rate for online updates.
    pub lr: f32,
    /// Base decay toward anchor per update; forgetting safeguard.
    pub decay: f32,
    /// Extra anchor pull beyond `decay` (total = decay + this).
    /// Set 0.0 + replay_capacity_chunks 0 + warmup 0 + trust inf +
    /// surprise_gate false + gate_logit 20 to reproduce the
    /// pre-safeguard baseline (used by the forgetting benchmark).
    pub anchor_strength: f32,
    /// Anchor EMA follow rate per update (0 = frozen snapshot).
    pub anchor_ema: f32,
    /// Gradient norm clip (per factor).
    pub clip: f32,
    /// Per-step ||dU||/||dV|| cap at dim*rank = 256, scaled by
    /// sqrt(dim*rank/256). f32::INFINITY disables.
    pub trust_radius: f32,
    /// Sqrt LR warmup length in updates (0 disables).
    pub warmup_steps: u64,
    /// Surprise/energy LR gating on/off.
    pub surprise_gate: bool,
    /// Learned correction gate logit; gate = sigmoid(this).
    pub gate_logit: f32,
    /// Gate-logit learning rate (0 freezes the gate).
    pub gate_lr: f32,
    /// Replay ring capacity in chunks (0 disables replay).
    pub replay_capacity_chunks: usize,
    /// Rows kept per chunk (strided subsample).
    pub replay_rows_per_chunk: usize,
    /// Replay rows sampled (rotating window) per update.
    pub replay_batch_rows: usize,
    /// Weight of replay loss in the joint objective.
    pub replay_weight: f32,
    pub updates: u64,
    replay: VecDeque<(Vec<f32>, Vec<f32>)>,
    replay_cursor: usize,
    loss_ema: f32,
}

/// Gate logit at init/reset: sigmoid(3) = 0.953, near-open.
pub const GATE_INIT_LOGIT: f32 = 3.0;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl TttBridge {
    pub fn new(dim: usize, rank: usize, lr: f32, decay: f32, seed: u64) -> Self {
        // Deterministic small-random V (xorshift), zero U => identity.
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let scale = 1.0 / (dim as f32).sqrt();
        let v: Vec<f32> = (0..dim * rank)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
            })
            .collect();
        Self {
            dim,
            rank,
            anchor_v: v.clone(),
            v,
            u: vec![0.0; dim * rank],
            anchor_u: vec![0.0; dim * rank],
            lr,
            decay,
            anchor_strength: 0.06,
            anchor_ema: 0.01,
            clip: 1.0,
            trust_radius: 0.35,
            warmup_steps: 4,
            surprise_gate: true,
            gate_logit: GATE_INIT_LOGIT,
            gate_lr: 0.1,
            replay_capacity_chunks: 16,
            replay_rows_per_chunk: 4,
            replay_batch_rows: 32,
            replay_weight: 1.5,
            updates: 0,
            replay: VecDeque::new(),
            replay_cursor: 0,
            loss_ema: 0.0,
        }
    }

    /// Current learned gate value in (0, 1).
    pub fn gate(&self) -> f32 {
        sigmoid(self.gate_logit)
    }

    /// Persistent state bytes at fp16 storage (U + V + anchor U + V).
    pub fn state_bytes(&self) -> usize {
        4 * self.dim * self.rank * 2
    }

    /// Rows currently held in the replay ring.
    pub fn replay_rows(&self) -> usize {
        self.replay.iter().map(|(db, _)| db.len() / self.dim).sum()
    }

    /// Replay ring bytes at fp16 storage (db + da per row).
    /// Held as f32 in RAM: actual RAM is 2x this.
    pub fn replay_bytes(&self) -> usize {
        self.replay_rows() * self.dim * 2 * 2
    }

    /// Worst-case replay bytes at configured capacity, fp16.
    pub fn replay_capacity_bytes(&self) -> usize {
        self.replay_capacity_chunks * self.replay_rows_per_chunk * self.dim * 2 * 2
    }

    /// Persistent + current replay, fp16 accounting.
    pub fn total_state_bytes(&self) -> usize {
        self.state_bytes() + self.replay_bytes()
    }

    /// Snapshot current (U, V) as the anchor decay target. Call at
    /// domain/session boundaries worth protecting.
    pub fn snapshot_anchor(&mut self) {
        self.anchor_u.clone_from(&self.u);
        self.anchor_v.clone_from(&self.v);
    }

    /// ||U - anchor_u|| + ||V - anchor_v|| diagnostic.
    pub fn anchor_distance(&self) -> f32 {
        let du: f32 = self
            .u
            .iter()
            .zip(&self.anchor_u)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let dv: f32 = self
            .v
            .iter()
            .zip(&self.anchor_v)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        du.sqrt() + dv.sqrt()
    }

    /// db' = db + gate * (db @ V) @ U^T for a batch of rows (n x dim).
    pub fn apply(&self, db: &[f32], out: &mut [f32]) {
        let (d, r) = (self.dim, self.rank);
        let gate = self.gate();
        let n = db.len() / d;
        for t in 0..n {
            let row = &db[t * d..(t + 1) * d];
            let mut h = vec![0.0f32; r];
            for j in 0..r {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += row[i] * self.v[i * r + j];
                }
                h[j] = acc;
            }
            for i in 0..d {
                let mut acc = row[i];
                for j in 0..r {
                    acc += gate * h[j] * self.u[i * r + j];
                }
                out[t * d + i] = acc;
            }
        }
    }

    /// Loss + gradients of ||db' - da||^2 / mean||da||^2 wrt
    /// (U, V, gate_logit) on one chunk. Gradient scaling matches
    /// the original bridge (per-row mean; constant absorbed in lr),
    /// gate gradient is per-element mean (gate_lr is its own scale).
    fn grad(&self, db: &[f32], da: &[f32]) -> (f32, Vec<f32>, Vec<f32>, f32) {
        let (d, r) = (self.dim, self.rank);
        let n = db.len() / d;
        let gate = self.gate();
        let scale = (da.iter().map(|x| x * x).sum::<f32>() / da.len() as f32).max(1e-9);
        let mut pred = vec![0.0f32; db.len()];
        self.apply(db, &mut pred);
        let err: Vec<f32> = pred.iter().zip(da).map(|(p, a)| p - a).collect();
        let loss = err.iter().map(|x| x * x).sum::<f32>() / err.len() as f32 / scale;
        // H = db @ V (n x r); correction = gate * H @ U^T
        let mut h = vec![0.0f32; n * r];
        for t in 0..n {
            for j in 0..r {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += db[t * d + i] * self.v[i * r + j];
                }
                h[t * r + j] = acc;
            }
        }
        let denom = n as f32 * scale;
        let mut gu = vec![0.0f32; d * r];
        let mut gv = vec![0.0f32; d * r];
        let mut ggate = 0.0f32;
        let mut corr_energy = 0.0f32;
        for t in 0..n {
            // eu = err_t @ U (r)
            let mut eu = vec![0.0f32; r];
            for j in 0..r {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += err[t * d + i] * self.u[i * r + j];
                }
                eu[j] = acc;
            }
            for i in 0..d {
                let mut corr_i = 0.0;
                for j in 0..r {
                    corr_i += h[t * r + j] * self.u[i * r + j];
                    gu[i * r + j] += gate * err[t * d + i] * h[t * r + j] / denom;
                    gv[i * r + j] += gate * db[t * d + i] * eu[j] / denom;
                }
                // dL/dgate (per-element mean), chain through sigmoid.
                ggate += err[t * d + i] * corr_i / (err.len() as f32 * scale);
                corr_energy += corr_i * corr_i / (err.len() as f32 * scale);
            }
        }
        // Gate gradient is curvature-normalised (Newton step for
        // this scalar): (dL/dgate) / (d2L/dgate2). Plain gradient
        // measured as a gate that never moves — sigmoid derivative
        // 0.045 at the near-open init, and even identity-Jacobian
        // dL/dgate ~0.01/step because correction energy is small
        // vs delta energy (gate 0.970 -> 0.969 over 30
        // harmful-target steps). The Newton ratio is scale-free
        // (~gate itself when the correction is pure harm, negative
        // when it underfits), clamped to [-2, 2]; logit clamp
        // [-4, 4] bounds the result. gate_lr ~0.1.
        let ggate = (ggate / (corr_energy + 1e-6)).clamp(-2.0, 2.0);
        (loss, gu, gv, ggate)
    }

    /// One online TTT step on a chunk: joint current+replay
    /// gradient, surprise-gated warmed-up LR, anchor pull, trust
    /// region, learned-gate step. Returns current-chunk relative
    /// loss (pre-update, comparable to the original bridge).
    pub fn update(&mut self, db: &[f32], da: &[f32]) -> f32 {
        let (d, r) = (self.dim, self.rank);
        let n = db.len() / d;
        if n == 0 {
            return 0.0;
        }
        let (loss, mut gu, mut gv, mut ggate) = self.grad(db, da);

        // Mixed replay: rotating window over the ring (sampled
        // BEFORE pushing the current chunk, so replay is strictly
        // past data), gradient added to the same step.
        if self.replay_capacity_chunks > 0 && !self.replay.is_empty() {
            let total_rows = self.replay_rows();
            let take = self.replay_batch_rows.min(total_rows).max(1);
            let mut rdb = vec![0.0f32; take * d];
            let mut rda = vec![0.0f32; take * d];
            // Flattened row index -> (chunk, row) via cumulative scan;
            // ring is small (<= capacity * rows_per_chunk rows).
            let mut starts = Vec::with_capacity(self.replay.len());
            let mut acc = 0usize;
            for (cdb, _) in &self.replay {
                starts.push(acc);
                acc += cdb.len() / d;
            }
            for k in 0..take {
                let idx = (self.replay_cursor + k) % total_rows;
                let ci = starts.iter().rposition(|&s| s <= idx).unwrap_or(0);
                let row = idx - starts[ci];
                let (cdb, cda) = &self.replay[ci];
                rdb[k * d..(k + 1) * d].copy_from_slice(&cdb[row * d..(row + 1) * d]);
                rda[k * d..(k + 1) * d].copy_from_slice(&cda[row * d..(row + 1) * d]);
            }
            self.replay_cursor = (self.replay_cursor + take) % total_rows.max(1);
            let (_, rgu, rgv, rggate) = self.grad(&rdb, &rda);
            let w = self.replay_weight;
            for i in 0..d * r {
                gu[i] += w * rgu[i];
                gv[i] += w * rgv[i];
            }
            ggate += w * rggate;
        }

        for g in [&mut gu, &mut gv] {
            let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > self.clip {
                let f = self.clip / norm;
                g.iter_mut().for_each(|x| *x *= f);
            }
        }

        // Effective LR: warmup x surprise/energy gate.
        let mut lr_eff = self.lr;
        if self.warmup_steps > 0 {
            lr_eff *= (((self.updates + 1) as f32) / self.warmup_steps as f32)
                .sqrt()
                .min(1.0);
        }
        if self.surprise_gate {
            if self.loss_ema > 0.0 {
                lr_eff *= (self.loss_ema / loss.max(1e-9)).sqrt().clamp(0.2, 1.25);
            }
            lr_eff *= loss / (loss + 0.02);
        }

        // Step: gradient + anchor pull (U full, V half — V is the
        // basis, U the write), then trust-region cap per factor.
        let pull = self.decay + self.anchor_strength;
        let cap = self.trust_radius * ((d * r) as f32 / 256.0).sqrt();
        let mut du = vec![0.0f32; d * r];
        let mut dv = vec![0.0f32; d * r];
        for i in 0..d * r {
            du[i] = -lr_eff * gu[i] - pull * (self.u[i] - self.anchor_u[i]);
            dv[i] = -lr_eff * gv[i] - 0.5 * pull * (self.v[i] - self.anchor_v[i]);
        }
        for delta in [&mut du, &mut dv] {
            let norm = delta.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > cap {
                let f = cap / norm;
                delta.iter_mut().for_each(|x| *x *= f);
            }
        }
        for i in 0..d * r {
            self.u[i] += du[i];
            self.v[i] += dv[i];
        }

        // Learned gate step (gradient-trained, clamped logit).
        if self.gate_lr > 0.0 {
            self.gate_logit = (self.gate_logit - self.gate_lr * ggate).clamp(-4.0, 4.0);
        }

        // Anchor slow-follow, loss EMA, replay push (strided rows).
        if self.anchor_ema > 0.0 {
            let a = self.anchor_ema;
            for i in 0..d * r {
                self.anchor_u[i] += a * (self.u[i] - self.anchor_u[i]);
                self.anchor_v[i] += a * (self.v[i] - self.anchor_v[i]);
            }
        }
        self.loss_ema = if self.loss_ema > 0.0 {
            0.9 * self.loss_ema + 0.1 * loss
        } else {
            loss
        };
        if self.replay_capacity_chunks > 0 && self.replay_rows_per_chunk > 0 {
            let stride = (n / self.replay_rows_per_chunk).max(1);
            let mut cdb = Vec::new();
            let mut cda = Vec::new();
            let mut t = 0;
            while t < n && cdb.len() / d < self.replay_rows_per_chunk {
                cdb.extend_from_slice(&db[t * d..(t + 1) * d]);
                cda.extend_from_slice(&da[t * d..(t + 1) * d]);
                t += stride;
            }
            self.replay.push_back((cdb, cda));
            while self.replay.len() > self.replay_capacity_chunks {
                self.replay.pop_front();
            }
        }
        self.updates += 1;
        loss
    }

    /// Relative loss on a chunk without updating (eval helper).
    pub fn eval_loss(&self, db: &[f32], da: &[f32]) -> f32 {
        if db.is_empty() {
            return 0.0;
        }
        let scale = (da.iter().map(|x| x * x).sum::<f32>() / da.len() as f32).max(1e-9);
        let mut pred = vec![0.0f32; db.len()];
        self.apply(db, &mut pred);
        pred.iter()
            .zip(da)
            .map(|(p, a)| (p - a) * (p - a))
            .sum::<f32>()
            / da.len() as f32
            / scale
    }

    /// Reset to identity (per-agent / per-session isolation):
    /// U and anchor-U zeroed, gate reopened, replay and loss EMA
    /// cleared. V (learned basis) is retained — identity is exact
    /// via U=0; construct a fresh bridge for a pristine V.
    pub fn reset(&mut self) {
        self.u.iter_mut().for_each(|x| *x = 0.0);
        self.anchor_u.iter_mut().for_each(|x| *x = 0.0);
        self.anchor_v.clone_from(&self.v);
        self.gate_logit = GATE_INIT_LOGIT;
        self.replay.clear();
        self.replay_cursor = 0;
        self.loss_ema = 0.0;
        self.updates = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic pseudo-Gaussian-ish data (sum of uniforms).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            let mut s = self.0;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            self.0 = s;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        }
        fn gauss(&mut self) -> f32 {
            (self.next() + self.next() + self.next()) * 1.2
        }
    }

    /// Task chunk: da = db + coef * roll(db, -shift). Two shifts =
    /// two "domains" (prose/code stand-ins) sharing input stats.
    fn task_chunk(
        rng: &mut Rng,
        n: usize,
        d: usize,
        shift: usize,
        coef: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let db: Vec<f32> = (0..n * d).map(|_| rng.gauss()).collect();
        let mut da = db.clone();
        for t in 0..n {
            for i in 0..d {
                da[t * d + i] += coef * db[t * d + (i + shift) % d];
            }
        }
        (db, da)
    }

    /// Pre-safeguard baseline config (original bridge behaviour:
    /// decay-to-zero only, clip 10, no replay/anchor/gate/warmup/
    /// trust/surprise).
    fn baseline(dim: usize, rank: usize, lr: f32, decay: f32, seed: u64) -> TttBridge {
        let mut b = TttBridge::new(dim, rank, lr, decay, seed);
        b.anchor_strength = 0.0;
        b.anchor_ema = 0.0;
        b.clip = 10.0;
        b.trust_radius = f32::INFINITY;
        b.warmup_steps = 0;
        b.surprise_gate = false;
        b.gate_logit = 20.0; // sigmoid = 1.0
        b.gate_lr = 0.0;
        b.replay_capacity_chunks = 0;
        b
    }

    #[test]
    fn identity_at_init() {
        let b = TttBridge::new(16, 4, 0.05, 0.0, 1);
        let db: Vec<f32> = (0..32).map(|i| i as f32 * 0.1 - 1.0).collect();
        let mut out = vec![0.0; 32];
        b.apply(&db, &mut out);
        assert_eq!(db, out);
    }

    #[test]
    fn state_bytes_accounting() {
        let mut b = TttBridge::new(576, 32, 0.05, 0.02, 1);
        // Persistent: U+V+anchorU+anchorV fp16.
        assert_eq!(b.state_bytes(), 4 * 576 * 32 * 2);
        assert_eq!(b.replay_bytes(), 0);
        assert_eq!(b.total_state_bytes(), b.state_bytes());
        // Replay capacity: 16 chunks x 4 rows, db+da, fp16.
        assert_eq!(b.replay_capacity_bytes(), 16 * 4 * 576 * 2 * 2);
        let mut rng = Rng(9);
        for _ in 0..20 {
            let (db, da) = task_chunk(&mut rng, 16, 576, 1, 0.6);
            b.update(&db, &da);
        }
        // Ring bounded at capacity despite 40 pushes.
        assert_eq!(b.replay_rows(), 16 * 4);
        assert_eq!(b.replay_bytes(), b.replay_capacity_bytes());
        assert_eq!(b.total_state_bytes(), b.state_bytes() + b.replay_bytes());
        eprintln!(
            "state: persistent {} B/layer ({:.2} MB/30 layers), replay cap {} B/layer ({:.2} MB/30), total {:.2} MB/30",
            b.state_bytes(),
            b.state_bytes() as f64 * 30.0 / 1e6,
            b.replay_capacity_bytes(),
            b.replay_capacity_bytes() as f64 * 30.0 / 1e6,
            b.total_state_bytes() as f64 * 30.0 / 1e6
        );
        b.reset();
        assert_eq!(b.replay_bytes(), 0);
    }

    #[test]
    fn online_update_reduces_loss() {
        // da = db rotated by a fixed low-rank map; TTT should fit it.
        let (d, r) = (32, 8);
        let mut b = TttBridge::new(d, r, 0.2, 0.0, 7);
        let db: Vec<f32> = (0..64 * d)
            .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let mut da = db.clone();
        for t in 0..64 {
            for i in 0..d {
                da[t * d + i] += 0.5 * db[t * d + (i + 1) % d];
            }
        }
        let first = b.update(&db, &da);
        let mut last = first;
        for _ in 0..60 {
            last = b.update(&db, &da);
        }
        assert!(last < first * 0.5, "loss {first} -> {last}");
        b.reset();
        let mut out = vec![0.0; db.len()];
        b.apply(&db, &mut out);
        assert_eq!(db, out);
        assert_eq!(b.updates, 0);
        assert_eq!(b.replay_rows(), 0);
    }

    #[test]
    fn decay_bounds_drift() {
        let mut b = TttBridge::new(16, 4, 0.5, 0.1, 3);
        let db = vec![1.0f32; 16 * 8];
        let da = vec![3.0f32; 16 * 8];
        for _ in 0..200 {
            b.update(&db, &da);
        }
        let norm = b.u.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(norm.is_finite() && norm < 100.0, "u norm {norm}");
    }

    /// Sequential two-task forgetting benchmark: 30 chunks task A
    /// (shift 1), snapshot, 30 chunks task B (shift 7), held-out
    /// eval both. Safeguarded bridge must forget less of A than
    /// the pre-safeguard baseline at equal lr/decay/seed/data,
    /// while still learning B.
    #[test]
    fn two_task_forgetting_vs_baseline() {
        let (d, r, steps) = (32, 8, 30);
        let (eval_a_db, eval_a_da) = task_chunk(&mut Rng(101), 256, d, 1, 0.6);
        let (eval_b_db, eval_b_da) = task_chunk(&mut Rng(102), 256, d, 7, 0.6);
        for lr in [0.05f32, 0.1, 0.2] {
            let mut results = Vec::new();
            for safeguarded in [false, true] {
                let mut b = if safeguarded {
                    TttBridge::new(d, r, lr, 0.02, 7)
                } else {
                    baseline(d, r, lr, 0.02, 7)
                };
                let mut rng = Rng(12345); // identical data both arms
                for _ in 0..steps {
                    let (db, da) = task_chunk(&mut rng, 32, d, 1, 0.6);
                    b.update(&db, &da);
                }
                let a_after_a = b.eval_loss(&eval_a_db, &eval_a_da);
                if safeguarded {
                    b.snapshot_anchor();
                }
                for _ in 0..steps {
                    let (db, da) = task_chunk(&mut rng, 32, d, 7, 0.6);
                    b.update(&db, &da);
                }
                let a_after_b = b.eval_loss(&eval_a_db, &eval_a_da);
                let b_after_b = b.eval_loss(&eval_b_db, &eval_b_da);
                results.push((a_after_a, a_after_b, b_after_b, b.gate()));
            }
            let (base, new) = (results[0], results[1]);
            eprintln!(
                "lr={lr}: baseline A {:.4}->{:.4} (forget {:+.4}) B {:.4} | safeguarded A {:.4}->{:.4} (forget {:+.4}) B {:.4} gate {:.3}",
                base.0, base.1, base.1 - base.0, base.2,
                new.0, new.1, new.1 - new.0, new.2, new.3
            );
            assert!(
                new.1 - new.0 < (base.1 - base.0) * 0.85,
                "lr={lr}: forgetting not reduced enough: base {:+.4} new {:+.4}",
                base.1 - base.0,
                new.1 - new.0
            );
            assert!(new.1 < base.1, "lr={lr}: final A worse");
            // Still learns B: within 15% of baseline B loss and
            // well below identity (~0.26).
            assert!(
                new.2 < base.2 * 1.10 && new.2 < 0.25,
                "lr={lr}: B not learned {}",
                new.2
            );
        }
    }

    /// Divergence guard: lr far past the spike's divergent 0.2.
    /// Baseline blows up; safeguarded stays finite, bounded, and
    /// still reduces loss.
    #[test]
    fn divergence_guard_high_lr() {
        let (d, r) = (32, 8);
        let (eval_db, eval_da) = task_chunk(&mut Rng(55), 256, d, 1, 0.6);
        for lr in [0.5f32, 2.0, 5.0] {
            let mut base = baseline(d, r, lr, 0.02, 7);
            let mut new = TttBridge::new(d, r, lr, 0.02, 7);
            let mut rng = Rng(777);
            let chunks: Vec<_> = (0..50)
                .map(|_| task_chunk(&mut rng, 32, d, 1, 0.6))
                .collect();
            for (db, da) in &chunks {
                base.update(db, da);
                new.update(db, da);
            }
            let base_loss = base.eval_loss(&eval_db, &eval_da);
            let new_loss = new.eval_loss(&eval_db, &eval_da);
            let new_norm = new.u.iter().map(|x| x * x).sum::<f32>().sqrt();
            eprintln!("lr={lr}: baseline eval {base_loss:.4} | safeguarded eval {new_loss:.4} |U| {new_norm:.2} gate {:.3}", new.gate());
            assert!(
                new_loss.is_finite() && new_loss < 0.26,
                "lr={lr} new loss {new_loss}"
            );
            assert!(
                new_norm.is_finite() && new_norm < 20.0,
                "lr={lr} |U| {new_norm}"
            );
            if lr >= 2.0 {
                assert!(
                    !base_loss.is_finite() || base_loss > new_loss * 2.0,
                    "lr={lr}: baseline unexpectedly fine {base_loss}"
                );
            }
        }
    }

    /// Learned gate closes when the correction hurts (target
    /// becomes identity after training), and anchor snapshot
    /// measurably resists drift vs no snapshot.
    #[test]
    fn gate_and_anchor_behaviour() {
        let (d, r) = (32, 8);
        let mut b = TttBridge::new(d, r, 0.1, 0.02, 7);
        let mut rng = Rng(4242);
        for _ in 0..30 {
            let (db, da) = task_chunk(&mut rng, 32, d, 1, 0.6);
            b.update(&db, &da);
        }
        let gate_trained = b.gate();
        // Target flips to identity: correction now pure harm.
        // Replay disabled for this phase: with replay on, the
        // joint objective correctly keeps the gate open (replay
        // chunks still benefit from the correction) — measured
        // gate flat at 0.970. This isolates gate learning itself.
        b.replay_capacity_chunks = 0;
        for _ in 0..30 {
            let (db, _) = task_chunk(&mut rng, 32, d, 1, 0.6);
            let da = db.clone();
            b.update(&db, &da);
        }
        eprintln!(
            "gate trained {gate_trained:.3} -> identity-target {:.3}",
            b.gate()
        );
        assert!(b.gate() < gate_trained - 0.02, "gate did not close");

        // Anchor: same B-phase, with vs without snapshot+strength.
        let mut dists = Vec::new();
        for anchored in [false, true] {
            let mut b = TttBridge::new(d, r, 0.1, 0.02, 7);
            if !anchored {
                b.anchor_strength = 0.0;
                b.anchor_ema = 0.0;
                b.replay_capacity_chunks = 0;
            }
            let mut rng = Rng(999);
            for _ in 0..30 {
                let (db, da) = task_chunk(&mut rng, 32, d, 1, 0.6);
                b.update(&db, &da);
            }
            b.snapshot_anchor();
            for _ in 0..30 {
                let (db, da) = task_chunk(&mut rng, 32, d, 7, 0.6);
                b.update(&db, &da);
            }
            dists.push(b.anchor_distance());
        }
        eprintln!(
            "anchor distance unanchored {:.3} vs anchored+replay {:.3}",
            dists[0], dists[1]
        );
        assert!(dists[1] < dists[0], "anchor did not resist drift");
    }
}
