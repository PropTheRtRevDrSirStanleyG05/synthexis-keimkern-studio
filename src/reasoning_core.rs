//! 100M-parameter Recurrent Reasoning Core (Stanley, 2026-12-25).
//!
//! Internal latent reasoning brain inside Pseudo-AI: Chimera formula
//! (State Matrix -> LIV -> TTT-E2E -> SuLoRA -> ROSA -> Gated DeltaNet
//! -> Titans -> RMA -> JEPA) over concept vectors (d=768 full size),
//! never raw tokens. No token/vocab head (Pseudo-AI CfC+DEQ/longform
//! does fluent writing) and no persistent-memory role (main Chimera
//! Layers / ChimeraState do memory; core Titans/RMA are ephemeral
//! scratch, discarded after the answer, verified traces only are
//! recorded back to the bus).
//!
//! Weights are stored packed ternary (i8 codes + per-matrix scale)
//! plus trainable low-rank residuals. Deterministic initialization at
//! creation, then stored/persisted like normal weights — no seed
//! regeneration (Seed AI removed 2026-12-25).
//!
//! Presets are effective reasoning COMPUTE (parameter-passes), not
//! stored knowledge: Off = single pass, 1B = 10 passes (default),
//! 4B = 40, 9B = 90, composed loops x JEPA-guided latent branches
//! with FiLM loop conditioning, anchor re-injection, calculator
//! checkpoints, hypernetwork phase shifting, negative-memory branch
//! rejection, and adaptive halting within the preset cap.
//!
//! Every Chimera branch in a block carries explicit editable
//! weights: its matrices, the ROSA codebook (4096 f32 per block —
//! in this core ROSA is a stored codebook *bias* on channel 0, not
//! the main stack's suffix-automaton history), and per-block scalar
//! params ([`ChimeraBlockScalars`]: LIV decay, TTT-E2E inner-loop
//! eta, Titans surprise/forgetting/eta/alpha/theta gate scalars,
//! gains/decays for the other branches). Scalar defaults are
//! exactly behaviour-preserving versus the pre-scalar core
//! (golden-tested). Serialization is `KEIMRC2` (matrices + ROSA
//! codebooks + scalars; a programmed codebook reads out as a bias
//! vector, the default codebook is behaviour-exact); legacy
//! `KEIMRC1` still loads with default
//! ROSA/scalars. These are the reasoning core's own Chimera
//! branches — the main Chimera Layers (`keimkern.rs` / `titans.rs`
//! / `chimera_state.rs`) are separate weights; `weight_editor`
//! documents exactly which of those it can also reach.

use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningPreset {
    Off,
    OneB,
    FourB,
    NineB,
}
impl Default for ReasoningPreset {
    fn default() -> Self {
        ReasoningPreset::OneB
    }
}
impl ReasoningPreset {
    pub fn label(self) -> &'static str {
        match self {
            ReasoningPreset::Off => "off",
            ReasoningPreset::OneB => "1b",
            ReasoningPreset::FourB => "4b",
            ReasoningPreset::NineB => "9b",
        }
    }
    pub fn from_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" => Some(ReasoningPreset::Off),
            "1b" | "1" => Some(ReasoningPreset::OneB),
            "4b" | "4" => Some(ReasoningPreset::FourB),
            "9b" | "9" => Some(ReasoningPreset::NineB),
            _ => None,
        }
    }
    /// (branches, loops) composing the effective pass cap.
    pub fn branches_loops(self) -> (usize, usize) {
        match self {
            ReasoningPreset::Off => (1, 1),
            ReasoningPreset::OneB => (2, 5),
            ReasoningPreset::FourB => (4, 10),
            ReasoningPreset::NineB => (6, 15),
        }
    }
    pub fn pass_cap(self) -> usize {
        let (b, l) = self.branches_loops();
        b * l
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ReasoningConfig {
    pub dim: usize,
    pub blocks: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_hidden: usize,
    pub jepa_hidden: usize,
    pub titans_hidden: usize,
    pub rma_width: usize,
    pub bridge_vocab: usize,
    pub residual_rank: usize,
}
impl ReasoningConfig {
    pub fn full() -> Self {
        ReasoningConfig {
            dim: 768,
            blocks: 12,
            experts: 32,
            top_k: 4,
            expert_hidden: 44,
            jepa_hidden: 1152,
            titans_hidden: 192,
            rma_width: 256,
            bridge_vocab: 8192,
            residual_rank: 4,
        }
    }
    pub fn tiny() -> Self {
        ReasoningConfig {
            dim: 64,
            blocks: 2,
            experts: 8,
            top_k: 2,
            expert_hidden: 16,
            jepa_hidden: 96,
            titans_hidden: 32,
            rma_width: 32,
            bridge_vocab: 512,
            residual_rank: 2,
        }
    }
    /// Bounds for every field, checked before any allocation sized
    /// by the config (bug hunt 2026-12-26: from_bytes previously
    /// bounded only dim/blocks/experts, so a crafted header could
    /// force multi-GB allocation via bridge_vocab/hidden widths).
    pub fn validate(&self) -> Result<(), String> {
        let fields = [
            ("dim", self.dim, 1usize, 4096usize),
            ("blocks", self.blocks, 1, 64),
            ("experts", self.experts, 1, 256),
            ("top_k", self.top_k, 1, 256),
            ("expert_hidden", self.expert_hidden, 1, 4096),
            ("jepa_hidden", self.jepa_hidden, 1, 8192),
            ("titans_hidden", self.titans_hidden, 1, 8192),
            ("rma_width", self.rma_width, 1, 8192),
            ("bridge_vocab", self.bridge_vocab, 1, 1_000_000),
            ("residual_rank", self.residual_rank, 0, 64),
        ];
        for (name, v, lo, hi) in fields {
            if v < lo || v > hi {
                return Err(format!(
                    "reasoning core: config {name}={v} out of bounds {lo}..={hi}"
                ));
            }
        }
        // Total stored params cap (full config is ~104M): checked
        // arithmetic so overflow itself is a rejection, not a wrap.
        let total = self.checked_parameter_count().ok_or(
            "reasoning core: config parameter count overflows",
        )?;
        if total > 400_000_000 {
            return Err(format!(
                "reasoning core: config total params {total} over 400M cap"
            ));
        }
        Ok(())
    }
    fn checked_parameter_count(&self) -> Option<usize> {
        let d = self.dim;
        let b = self.blocks;
        let bridge = self.bridge_vocab.checked_mul(d)?.checked_add(d.checked_mul(d)?)?;
        let mixers_per_block = 4usize
            .checked_mul(d)?.checked_mul(d)?
            .checked_add(2usize.checked_mul(self.titans_hidden)?.checked_mul(d)?)?
            .checked_add(d.checked_mul(self.titans_hidden)?)?
            .checked_add(d.checked_mul(self.rma_width)?)?
            .checked_add(ROSA_CODEBOOK_LEN)?
            .checked_add(ChimeraBlockScalars::COUNT)?;
        let mixers = b.checked_mul(mixers_per_block)?;
        let jepa = b.checked_mul(2)?.checked_mul(self.jepa_hidden)?.checked_mul(d)?;
        let sulora = b
            .checked_mul(self.experts)?.checked_mul(3)?.checked_mul(d)?
            .checked_mul(self.expert_hidden)?
            .checked_add(b.checked_mul(self.experts)?.checked_mul(d)?)?;
        let readout = d.checked_mul(d)?.checked_add(d.checked_mul(4)?)?;
        bridge.checked_add(mixers)?.checked_add(jepa)?.checked_add(sulora)?.checked_add(readout)
    }
    /// Exact parameter count by component (arithmetic, no allocation).
    /// Saturating so an unvalidated config cannot overflow-panic here;
    /// `validate()` is the gate that rejects such configs.
    pub fn parameter_breakdown(&self) -> Vec<(&'static str, usize)> {
        let d = self.dim;
        let b = self.blocks;
        let bridge = self.bridge_vocab.saturating_mul(d).saturating_add(d.saturating_mul(d));
        let mixers_per_block = 4usize.saturating_mul(d).saturating_mul(d) // State Matrix, LIV, TTT-E2E, Gated DeltaNet
            .saturating_add(2usize.saturating_mul(self.titans_hidden).saturating_mul(d))
            .saturating_add(d.saturating_mul(self.titans_hidden)) // Titans W1/W2
            .saturating_add(d.saturating_mul(self.rma_width)) // RMA
            .saturating_add(ROSA_CODEBOOK_LEN) // ROSA codebook (stored, KEIMRC2)
            .saturating_add(ChimeraBlockScalars::COUNT); // per-block branch scalars
        let mixers = b.saturating_mul(mixers_per_block);
        let jepa = b.saturating_mul(2).saturating_mul(self.jepa_hidden).saturating_mul(d);
        let sulora = b.saturating_mul(self.experts).saturating_mul(3).saturating_mul(d)
            .saturating_mul(self.expert_hidden)
            .saturating_add(b.saturating_mul(self.experts).saturating_mul(d));
        let readout = d.saturating_mul(d).saturating_add(d.saturating_mul(4));
        vec![
            ("concept/Chimera bridge", bridge),
            ("Gated DeltaNet/TTT-E2E/Chimera mixers", mixers),
            ("JEPA predictors", jepa),
            ("SuLoRA MoE router/micro-experts", sulora),
            ("readout/value/plan heads", readout),
        ]
    }
    pub fn parameter_count(&self) -> usize {
        self.parameter_breakdown().iter().fold(0usize, |a, (_, n)| a.saturating_add(*n))
    }
    /// Stored size: ternary packed 5 trits/byte + int8 residuals est.
    pub fn packed_bytes(&self) -> usize {
        self.parameter_count() / 5 + self.parameter_count() / 25
    }
    pub fn q8_bytes(&self) -> usize {
        self.parameter_count()
    }
}

/// ROSA codebook entries per block (16x16x16 flattened).
pub const ROSA_CODEBOOK_LEN: usize = 16 * 16 * 16;
/// ROSA codebook value a fresh / KEIMRC1-loaded block starts with.
pub const ROSA_DEFAULT_VALUE: f32 = 0.01;

/// Explicit per-block scalar params for every Chimera branch
/// (Stanley follow-up 2026-12-25: weight-space programming on the
/// Chimera memory layers). Defaults preserve the pre-scalar core's
/// arithmetic exactly: every gain/decay/eta default is 1.0 and
/// every gate offset default is 0.0, so each edited stage reduces
/// to the original expression bit-for-bit at defaults.
///
/// Semantics (this core's branches are ephemeral scratch, so the
/// Titans scalars gate the MAL *read* contribution — there is no
/// online write here; the main stack's `titans.rs` online-write
/// eta/alpha/theta are separate params):
/// * `state_gain` — State Matrix contribution multiplier.
/// * `liv_decay` — LIV state carry: `tanh(decay*x + proj)`.
/// * `ttt_eta` — TTT-E2E inner-loop step size multiplier on the
///   fast-state update contribution.
/// * `sulora_gain`, `router_tilt` — SuLoRA MoE output gain; router
///   logit tilt across expert index (a temperature would be a
///   no-op here: positive logit scaling cannot change top-k order
///   under uniform expert weights, so tilt is the live scalar).
/// * `rosa_gain` — ROSA codebook bias multiplier.
/// * `gated_delta_decay` — Gated DeltaNet state carry decay.
/// * Titans gate: `eta * sigmoid(surprise - theta)/sigmoid(0)
///   * (1 - alpha) * exp(-forgetting)` multiplies the MAL read.
///   Surprise above the theta threshold opens the gate, alpha /
///   forgetting close it, eta scales it.
/// * `rma_gain` — RMA slot-mean contribution multiplier.
/// * `jepa_gain` — JEPA predictor contribution multiplier;
///   `jepa_energy_gain` scales the reported prediction energy
///   (and therefore adaptive halting / uncertainty).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChimeraBlockScalars {
    pub state_gain: f32,
    pub liv_decay: f32,
    pub ttt_eta: f32,
    pub sulora_gain: f32,
    pub router_tilt: f32,
    pub rosa_gain: f32,
    pub gated_delta_decay: f32,
    pub titans_surprise: f32,
    pub titans_forgetting: f32,
    pub titans_eta: f32,
    pub titans_alpha: f32,
    pub titans_theta: f32,
    pub rma_gain: f32,
    pub jepa_gain: f32,
    pub jepa_energy_gain: f32,
}
impl Default for ChimeraBlockScalars {
    fn default() -> Self {
        ChimeraBlockScalars {
            state_gain: 1.0,
            liv_decay: 1.0,
            ttt_eta: 1.0,
            sulora_gain: 1.0,
            router_tilt: 0.0,
            rosa_gain: 1.0,
            gated_delta_decay: 1.0,
            titans_surprise: 0.0,
            titans_forgetting: 0.0,
            titans_eta: 1.0,
            titans_alpha: 0.0,
            titans_theta: 0.0,
            rma_gain: 1.0,
            jepa_gain: 1.0,
            jepa_energy_gain: 1.0,
        }
    }
}
impl ChimeraBlockScalars {
    pub const COUNT: usize = 15;
    /// Field names in serialization order.
    pub const NAMES: [&'static str; Self::COUNT] = [
        "state_gain",
        "liv_decay",
        "ttt_eta",
        "sulora_gain",
        "router_tilt",
        "rosa_gain",
        "gated_delta_decay",
        "titans_surprise",
        "titans_forgetting",
        "titans_eta",
        "titans_alpha",
        "titans_theta",
        "rma_gain",
        "jepa_gain",
        "jepa_energy_gain",
    ];
    pub fn to_array(self) -> [f32; Self::COUNT] {
        [
            self.state_gain,
            self.liv_decay,
            self.ttt_eta,
            self.sulora_gain,
            self.router_tilt,
            self.rosa_gain,
            self.gated_delta_decay,
            self.titans_surprise,
            self.titans_forgetting,
            self.titans_eta,
            self.titans_alpha,
            self.titans_theta,
            self.rma_gain,
            self.jepa_gain,
            self.jepa_energy_gain,
        ]
    }
    pub fn from_array(a: [f32; Self::COUNT]) -> Self {
        ChimeraBlockScalars {
            state_gain: a[0],
            liv_decay: a[1],
            ttt_eta: a[2],
            sulora_gain: a[3],
            router_tilt: a[4],
            rosa_gain: a[5],
            gated_delta_decay: a[6],
            titans_surprise: a[7],
            titans_forgetting: a[8],
            titans_eta: a[9],
            titans_alpha: a[10],
            titans_theta: a[11],
            rma_gain: a[12],
            jepa_gain: a[13],
            jepa_energy_gain: a[14],
        }
    }
    pub fn get(&self, name: &str) -> Option<f32> {
        Self::NAMES
            .iter()
            .position(|n| *n == name)
            .map(|i| self.to_array()[i])
    }
    pub fn set(&mut self, name: &str, value: f32) -> Result<(), String> {
        let idx = Self::NAMES
            .iter()
            .position(|n| *n == name)
            .ok_or_else(|| format!("reasoning core: unknown scalar {name}"))?;
        let mut a = self.to_array();
        a[idx] = value;
        let next = Self::from_array(a);
        next.validate()?;
        *self = next;
        Ok(())
    }
    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in Self::NAMES.iter().zip(self.to_array()) {
            if !v.is_finite() || v.abs() > 1e4 {
                return Err(format!(
                    "reasoning core: scalar {name}={v} out of bounds"
                ));
            }
        }
        Ok(())
    }
    /// Titans MAL read gate multiplier (exactly 1.0 at defaults).
    pub fn titans_gate(&self) -> f32 {
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        self.titans_eta * (sig(self.titans_surprise - self.titans_theta) / 0.5)
            * (1.0 - self.titans_alpha)
            * (-self.titans_forgetting).exp()
    }
    /// L2 norm of the deviation from defaults (edit-size measure).
    pub fn deviation_norm(&self) -> f32 {
        self.to_array()
            .iter()
            .zip(ChimeraBlockScalars::default().to_array())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt()
    }
}

/// Stored packed ternary matrix + trainable low-rank residual.
struct Matrix {
    rows: usize,
    cols: usize,
    codes: Vec<i8>, // -1/0/+1 stored weights
    scale: f32,
    res_u: Vec<f32>, // rows x rank
    res_v: Vec<f32>, // rank x cols
    rank: usize,
    /// Per-row code sums for AVX512-VNNI int8 matvec correction
    /// (benchmark latency, 2026-12-26). Activations are quantized
    /// to int8 per matvec, so latents differ at int8 rounding
    /// level; ternary codes are exact. Falls back to an f32 loop
    /// without AVX512-VNNI.
    dense: std::sync::OnceLock<Vec<i32>>,
}
impl Matrix {
    fn new(rows: usize, cols: usize, rank: usize, salt: u64) -> Self {
        let mut state = salt ^ 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let codes: Vec<i8> = (0..rows * cols)
            .map(|_| match next() % 4 {
                0 => -1,
                1 => 1,
                _ => 0,
            })
            .collect();
        Matrix {
            rows,
            cols,
            codes,
            scale: (2.0 / (rows + cols) as f32).sqrt(),
            res_u: vec![0.0; rows * rank],
            res_v: (0..rank * cols)
                .map(|i| ((next() % 1000) as f32 / 1000.0 - 0.5) * 0.01 + (i % 7) as f32 * 0.0)
                .collect(),
            rank,
            dense: std::sync::OnceLock::new(),
        }
    }
    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        // Length guard (both VNNI and f32 paths): short x is
        // zero-padded, long x truncated to cols, consistently.
        // Previously the VNNI path indexed x_u8[c] for c < cols
        // and panicked / read OOB on a short input.
        let padded;
        let x: &[f32] = if x.len() == self.cols {
            x
        } else {
            padded = {
                let mut v = vec![0.0f32; self.cols];
                let n = x.len().min(self.cols);
                v[..n].copy_from_slice(&x[..n]);
                v
            };
            &padded
        };
        let mut y = vec![0.0f32; self.rows];
        let row_sums = self.dense.get_or_init(|| {
            (0..self.rows)
                .map(|r| {
                    self.codes[r * self.cols..(r + 1) * self.cols]
                        .iter()
                        .map(|c| *c as i32)
                        .sum()
                })
                .collect::<Vec<i32>>()
        });
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512vnni"))]
        {
            // SAFETY: compile-time feature gate; benchmark runner is
            // built target-cpu=native, generic builds fall back.
            unsafe { self.matvec_vnni(row_sums, x, &mut y) }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512vnni")))]
        {
            let _ = row_sums;
            for r in 0..self.rows {
                let row = &self.codes[r * self.cols..(r + 1) * self.cols];
                let mut acc = [0.0f32; 8];
                for (i, (code, xv)) in row.iter().zip(x).enumerate() {
                    acc[i & 7] += *code as f32 * xv;
                }
                let total = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                    + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
                y[r] = total * self.scale;
            }
        }
        if self.res_u.iter().all(|v| *v == 0.0) {
            return y;
        }
        // low-rank residual U(Vx)
        let mut mid = vec![0.0f32; self.rank];
        for k in 0..self.rank {
            mid[k] = self.res_v[k * self.cols..(k + 1) * self.cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum();
        }
        for r in 0..self.rows {
            y[r] += (0..self.rank).map(|k| self.res_u[r * self.rank + k] * mid[k]).sum::<f32>();
        }
        y
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512vnni"))]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn matvec_vnni(&self, row_sums: &[i32], x: &[f32], y: &mut [f32]) {
        use std::arch::x86_64::*;
        let max_abs = x.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-9);
        let qscale = 127.0 / max_abs;
        let x_u8: Vec<u8> = x
            .iter()
            .map(|v| ((v * qscale).round().clamp(-127.0, 127.0) as i32 + 128) as u8)
            .collect();
        for r in 0..self.rows {
            let row = &self.codes[r * self.cols..(r + 1) * self.cols];
            let mut acc = _mm512_setzero_si512();
            let mut c = 0usize;
            while c + 64 <= self.cols {
                let a = _mm512_loadu_si512(x_u8.as_ptr().add(c) as *const _);
                let b = _mm512_loadu_si512(row.as_ptr().add(c) as *const _);
                acc = _mm512_dpbusd_epi32(acc, a, b);
                c += 64;
            }
            let mut total_i = _mm512_reduce_add_epi32(acc);
            while c < self.cols {
                total_i += x_u8[c] as i32 * row[c] as i32;
                c += 1;
            }
            total_i -= 128 * row_sums[r];
            y[r] = total_i as f32 / qscale * self.scale;
        }
    }
    /// (W + U V)^T g — gradient path through the frozen ternary
    /// weights plus the trainable low-rank residual.
    fn transpose_matvec(&self, g: &[f32]) -> Vec<f32> {
        let padded;
        let g: &[f32] = if g.len() == self.rows {
            g
        } else {
            padded = {
                let mut v = vec![0.0f32; self.rows];
                let n = g.len().min(self.rows);
                v[..n].copy_from_slice(&g[..n]);
                v
            };
            &padded
        };
        let mut y = vec![0.0f32; self.cols];
        for r in 0..self.rows {
            if g[r] == 0.0 { continue; }
            let row = &self.codes[r * self.cols..(r + 1) * self.cols];
            for (yv, code) in y.iter_mut().zip(row) {
                if *code != 0 {
                    *yv += *code as f32 * g[r];
                }
            }
        }
        for v in y.iter_mut() { *v *= self.scale; }
        // residual transpose: V^T (U^T g)
        let mut coeff = vec![0.0f32; self.rank];
        for k in 0..self.rank {
            coeff[k] = (0..self.rows).map(|r| self.res_u[r * self.rank + k] * g[r]).sum();
        }
        for k in 0..self.rank {
            for c in 0..self.cols {
                y[c] += coeff[k] * self.res_v[k * self.cols + c];
            }
        }
        y
    }
    fn params(&self) -> usize {
        self.rows * self.cols
    }
}

struct Block {
    state_matrix: Matrix,
    liv: Matrix,
    ttt: Matrix,
    sulora_router: Matrix, // experts x dim
    experts: Vec<(Matrix, Matrix, Matrix)>, // gate, up, down per expert
    rosa: Vec<f32>,        // codebook 16x16x16 flattened, stored (KEIMRC2)
    gated_delta: Matrix,
    titans_w1: Matrix,
    titans_w2: Matrix,
    rma: Matrix,
    jepa_w1: Matrix,
    jepa_w2: Matrix,
    scalars: ChimeraBlockScalars,
}

pub struct ReasoningCore {
    pub config: ReasoningConfig,
    bridge: Matrix, // bridge_vocab x dim concept table (stored)
    bridge_proj: Matrix,
    blocks: Vec<Block>,
    readout: Matrix,
    pub trained_steps: usize,
}

#[derive(Clone, Debug, Default)]
pub struct ReasoningReport {
    pub preset: &'static str,
    pub branches: usize,
    pub loops_run: usize,
    pub passes_executed: usize,
    pub pass_cap: usize,
    pub halt_reason: String,
    pub calc_checkpoints_passed: usize,
    pub calc_checkpoints_failed: usize,
    pub branches_rejected_negative: usize,
    pub jepa_energy: f32,
    pub latency_us: u64,
    pub phase: &'static str,
    pub strategy: &'static str,
}
impl ReasoningReport {
    pub fn status_line(&self) -> String {
        format!(
            "reasoning-core preset={} passes={}/{} branches={} loops={} halt={} calc-checkpoints={}/{} negative-rejected={} jepa-energy={:.4} phase={} strategy={} latency={}us (effective reasoning compute, not stored knowledge)",
            self.preset, self.passes_executed, self.pass_cap, self.branches, self.loops_run,
            self.halt_reason, self.calc_checkpoints_passed, self.calc_checkpoints_failed,
            self.branches_rejected_negative, self.jepa_energy, self.phase, self.strategy,
            self.latency_us
        )
    }
}

pub struct ReasoningOutput {
    pub latent: Vec<f32>,
    pub score: f32,
    pub uncertainty: f32,
    pub numeric: f32,
    pub report: ReasoningReport,
}

fn norm(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in v.iter_mut() {
        *x /= n;
    }
}
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-9)
}
fn phase_of(loop_frac: f32) -> &'static str {
    if loop_frac < 0.25 {
        "decompose/retrieve"
    } else if loop_frac < 0.55 {
        "hypothesize/analogize"
    } else if loop_frac < 0.85 {
        "verify/prune"
    } else {
        "synthesize"
    }
}

impl ReasoningCore {
    pub fn new(config: ReasoningConfig) -> Self {
        let d = config.dim;
        let r = config.residual_rank;
        let mut salt = 0x5245_4153_4f4e_0001u64; // "REASON"
        let mut mk = |rows: usize, cols: usize| {
            salt = salt.wrapping_add(0x1000_0001);
            Matrix::new(rows, cols, r, salt)
        };
        let bridge = mk(config.bridge_vocab, d);
        let bridge_proj = mk(d, d);
        let mut blocks = Vec::with_capacity(config.blocks);
        for _ in 0..config.blocks {
            let state_matrix = mk(d, d);
            let liv = mk(d, d);
            let ttt = mk(d, d);
            let sulora_router = mk(config.experts, d);
            let mut experts = Vec::with_capacity(config.experts);
            for _ in 0..config.experts {
                experts.push((
                    mk(config.expert_hidden, d),
                    mk(config.expert_hidden, d),
                    mk(d, config.expert_hidden),
                ));
            }
            let gated_delta = mk(d, d);
            let titans_w1 = mk(2 * config.titans_hidden, d);
            let titans_w2 = mk(d, config.titans_hidden);
            let rma = mk(config.rma_width, d);
            let jepa_w1 = mk(config.jepa_hidden, d);
            let jepa_w2 = mk(d, config.jepa_hidden);
            blocks.push(Block {
                state_matrix,
                liv,
                ttt,
                sulora_router,
                experts,
                rosa: vec![ROSA_DEFAULT_VALUE; ROSA_CODEBOOK_LEN],
                gated_delta,
                titans_w1,
                titans_w2,
                rma,
                jepa_w1,
                jepa_w2,
                scalars: ChimeraBlockScalars::default(),
            });
        }
        let readout = mk(d, d);
        ReasoningCore {
            config,
            bridge,
            bridge_proj,
            blocks,
            readout,
            trained_steps: 0,
        }
    }
    pub fn parameter_count(&self) -> usize {
        self.config.parameter_count()
    }
    pub fn resident_bytes(&self) -> usize {
        // Stored i8 codes + ROSA codebooks (f32) + branch scalars
        // (f32). Low-rank residuals are resident too but were never
        // counted here; that exclusion is kept and documented so
        // before/after comparisons stay honest.
        let mut n = self.bridge.codes.len() + self.bridge_proj.codes.len() + self.readout.codes.len();
        for b in &self.blocks {
            n += b.state_matrix.codes.len() + b.liv.codes.len() + b.ttt.codes.len()
                + b.gated_delta.codes.len() + b.titans_w1.codes.len() + b.titans_w2.codes.len()
                + b.rma.codes.len() + b.jepa_w1.codes.len() + b.jepa_w2.codes.len()
                + b.sulora_router.codes.len()
                + b.rosa.len() * 4
                + ChimeraBlockScalars::COUNT * 4;
            for (g, u, dn) in &b.experts {
                n += g.codes.len() + u.codes.len() + dn.codes.len();
            }
        }
        n
    }
    /// Per-block Chimera branch scalars (read-only view; edits go
    /// through serialization / the weight editor, or
    /// [`Self::set_block_scalars`]).
    pub fn block_scalars(&self, block: usize) -> Option<ChimeraBlockScalars> {
        self.blocks.get(block).map(|b| b.scalars)
    }
    pub fn set_block_scalars(
        &mut self,
        block: usize,
        scalars: ChimeraBlockScalars,
    ) -> Result<(), String> {
        scalars.validate()?;
        let b = self
            .blocks
            .get_mut(block)
            .ok_or_else(|| format!("reasoning core: block {block} out of range"))?;
        b.scalars = scalars;
        Ok(())
    }
    /// ROSA codebook of one block (4096 stored f32 bias entries).
    pub fn rosa_codebook(&self, block: usize) -> Option<&[f32]> {
        self.blocks.get(block).map(|b| b.rosa.as_slice())
    }
    pub fn set_rosa_codebook(&mut self, block: usize, values: &[f32]) -> Result<(), String> {
        if values.len() != ROSA_CODEBOOK_LEN || values.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "reasoning core: ROSA codebook must be {ROSA_CODEBOOK_LEN} finite f32"
            ));
        }
        let b = self
            .blocks
            .get_mut(block)
            .ok_or_else(|| format!("reasoning core: block {block} out of range"))?;
        b.rosa.copy_from_slice(values);
        Ok(())
    }
    /// Concept bridge: hashed n-gram bundle of text + brain latent
    /// up-projection + task embedding. Never raw tokens into blocks.
    pub fn embed(&self, text: &str, brain_latent: &[f32]) -> Vec<f32> {
        let d = self.config.dim;
        let mut z = vec![0.0f32; d];
        let bytes = text.as_bytes();
        for w in bytes.windows(3) {
            let h = (w[0] as usize * 65599 + w[1] as usize * 257 + w[2] as usize)
                % self.config.bridge_vocab.max(1);
            for i in 0..d {
                z[i] += self.bridge.codes[h * d + i] as f32 * self.bridge.scale;
            }
        }
        for (i, v) in brain_latent.iter().enumerate() {
            if d > 0 { z[i % d] += v * 0.5; }
        }
        let mut out = self.bridge_proj.matvec(&z);
        for (o, a) in out.iter_mut().zip(&z) {
            *o = (*o + a).tanh();
        }
        norm(&mut out);
        out
    }
    fn block_forward(&self, block: &Block, z: &[f32], film_scale: f32, film_shift: f32) -> (Vec<f32>, f32) {
        let d = self.config.dim;
        let sc = block.scalars;
        let mut x = z.to_vec();
        // Each stage reduces to the pre-scalar expression exactly at
        // scalar defaults (gain/decay/eta = 1, gate offsets = 0).
        let stage = |x: &mut Vec<f32>, m: &Matrix, carry: f32, gain: f32| {
            let y = m.matvec(x);
            for i in 0..d {
                x[i] = (carry * x[i] + gain * y[i] * film_scale + film_shift).tanh();
            }
        };
        stage(&mut x, &block.state_matrix, 1.0, sc.state_gain); // State Matrix
        stage(&mut x, &block.liv, sc.liv_decay, 1.0); // LIV (decay = state carry)
        stage(&mut x, &block.ttt, 1.0, sc.ttt_eta); // TTT-E2E inner-loop eta
        // SuLoRA MoE: router top-k of experts (tilt shifts logits
        // across expert index; exactly 0 at defaults)
        let routes: Vec<f32> = block
            .sulora_router
            .matvec(&x)
            .iter()
            .enumerate()
            .map(|(e, r)| {
                let profile = (e as f32 - (self.config.experts as f32 - 1.0) / 2.0)
                    / self.config.experts.max(1) as f32;
                r + sc.router_tilt * profile
            })
            .collect();
        let mut idx: Vec<usize> = (0..routes.len()).collect();
        idx.sort_by(|a, b| routes[*b].partial_cmp(&routes[*a]).unwrap_or(std::cmp::Ordering::Equal));
        let mut moe = vec![0.0f32; d];
        let taken = self.config.top_k.min(block.experts.len());
        for &e in idx.iter().take(taken) {
            let (gate, up, down) = &block.experts[e];
            let g = gate.matvec(&x);
            let u = up.matvec(&x);
            let hid: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(a, b)| a / (1.0 + (-a).exp()) * b) // SwiGLU
                .collect();
            let y = down.matvec(&hid);
            for i in 0..d {
                moe[i] += y[i] / taken.max(1) as f32;
            }
        }
        for i in 0..d {
            x[i] = (x[i] + sc.sulora_gain * moe[i]).tanh();
        }
        // ROSA: stored codebook bias (this core's ROSA is a codebook
        // bias, not the main stack's suffix history). Channel 0
        // takes the indexed entry directly (original behaviour);
        // other channels take the deviation of strided entries
        // from the default codebook value, so a programmed
        // codebook acts as a bias vector while the default
        // codebook (all entries = ROSA_DEFAULT_VALUE) is exact.
        let rosa_idx = (x[0].abs() * 100.0) as usize % block.rosa.len();
        x[0] = (x[0] + sc.rosa_gain * block.rosa[rosa_idx]).tanh();
        for i in 1..d {
            let entry = block.rosa[(rosa_idx + i * 97) % block.rosa.len()];
            let deviation = entry - ROSA_DEFAULT_VALUE;
            if deviation != 0.0 {
                x[i] = (x[i] + deviation * sc.rosa_gain).tanh();
            }
        }
        stage(&mut x, &block.gated_delta, sc.gated_delta_decay, 1.0); // Gated DeltaNet
        // Titans MAL read-only scratch (no persistent write)
        let th = block.titans_w1.matvec(&x);
        let half = self.config.titans_hidden;
        let hid: Vec<f32> = (0..half)
            .map(|i| {
                let a = th[i];
                a / (1.0 + (-a).exp()) * th[i + half]
            })
            .collect();
        let ty = block.titans_w2.matvec(&hid);
        // Titans gate scalars (surprise/forgetting/eta/alpha/theta)
        // multiply the MAL read; exactly 1.0 at defaults.
        let titans_gate = sc.titans_gate();
        for i in 0..d {
            x[i] = (x[i] + titans_gate * ty[i]).tanh();
        }
        // RMA read-only slots projection
        let slots = block.rma.matvec(&x);
        let slot_mean = slots.iter().sum::<f32>() / slots.len().max(1) as f32;
        for v in x.iter_mut() {
            *v = (*v + slot_mean * 0.1 * sc.rma_gain).tanh();
        }
        // JEPA predictor: next-latent energy
        let jh = block.jepa_w1.matvec(&x);
        let jh: Vec<f32> = jh.iter().map(|v| v.tanh()).collect();
        let pred = block.jepa_w2.matvec(&jh);
        let energy = pred
            .iter()
            .zip(&x)
            .map(|(p, v)| (p - v) * (p - v))
            .sum::<f32>()
            / d as f32
            * sc.jepa_energy_gain;
        for i in 0..d {
            x[i] = (x[i] + pred[i] * 0.25 * sc.jepa_gain).tanh();
        }
        (x, energy)
    }
    /// Run the core. `expected_numeric` = calculator checkpoint value
    /// when grounding produced one; `negative` = negative-memory
    /// latents for branch rejection.
    pub fn reason(
        &self,
        anchor: &[f32],
        preset: ReasoningPreset,
        expected_numeric: Option<f32>,
        negative: &[Vec<f32>],
    ) -> ReasoningOutput {
        let t0 = Instant::now();
        // Anchor length mismatch must not panic (merge indexed
        // s[i] for i < dim): zero-pad / truncate to dim once.
        let anchor_owned: Vec<f32> = {
            let mut v = vec![0.0f32; self.config.dim];
            let n = anchor.len().min(self.config.dim);
            v[..n].copy_from_slice(&anchor[..n]);
            v
        };
        let anchor: &[f32] = &anchor_owned;
        let (branches, loops_cap) = preset.branches_loops();
        let mut states: Vec<Vec<f32>> = (0..branches)
            .map(|b| {
                let mut s = anchor.to_vec();
                if b > 0 {
                    for (i, v) in s.iter_mut().enumerate() {
                        *v += ((i + b * 13) % 7) as f32 * 0.01 - 0.03;
                    }
                    norm(&mut s);
                }
                s
            })
            .collect();
        let mut report = ReasoningReport {
            preset: preset.label(),
            branches,
            pass_cap: preset.pass_cap(),
            halt_reason: "preset-cap".into(),
            strategy: "derive",
            ..Default::default()
        };
        let mut energy = 1.0f32;
        for loop_i in 0..loops_cap {
            let frac = loop_i as f32 / loops_cap.max(1) as f32;
            report.phase = phase_of(frac);
            // Hypernetwork FiLM phase shifting (deterministic schedule)
            let film_scale = 1.0 + 0.15 * (frac * std::f32::consts::PI).sin();
            let film_shift = 0.02 * (frac - 0.5);
            let prev = states.clone();
            for state in states.iter_mut() {
                for block in &self.blocks {
                    let (next, e) = self.block_forward(block, state, film_scale, film_shift);
                    *state = next;
                    energy = e;
                }
                // Anchor re-injection each loop
                for (v, a) in state.iter_mut().zip(anchor) {
                    *v = (*v + a * 0.2 * (1.0 - frac * 0.5)).tanh();
                }
                norm(state);
            }
            report.loops_run = loop_i + 1;
            // Actual passes: branches alive this loop (rejection in
            // earlier loops shrinks later loops; loops*branches
            // overcounted after negative-memory rejection).
            report.passes_executed += states.len();
            // Negative-memory branch rejection
            if states.len() > 1 && !negative.is_empty() {
                let before = states.len();
                states.retain(|s| negative.iter().all(|n| cosine(s, n) < 0.95));
                if states.is_empty() {
                    states = vec![prev[0].clone()];
                }
                report.branches_rejected_negative += before - states.len().min(before);
            }
            // Calculator checkpoint every 2 loops and at the end
            if let Some(expected) = expected_numeric {
                if loop_i % 2 == 1 || loop_i + 1 == loops_cap {
                    let numeric = self.numeric_head(&states[0]);
                    if (numeric - expected).abs() <= (expected.abs() * 0.05).max(0.5) {
                        report.calc_checkpoints_passed += 1;
                    } else {
                        report.calc_checkpoints_failed += 1;
                    }
                }
            }
            // Adaptive halting
            let delta = states
                .iter()
                .zip(&prev)
                .map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>())
                .fold(0.0f32, f32::max)
                / self.config.dim as f32;
            if preset != ReasoningPreset::Off && loop_i >= 1 && delta < 0.001 && energy < 0.05 {
                report.halt_reason = "adaptive-halt (latent converged, JEPA energy low)".into();
                break;
            }
        }
        // Merge branches (mean), readout
        let d = self.config.dim;
        let mut merged = vec![0.0f32; d];
        for s in &states {
            for i in 0..d {
                merged[i] += s[i] / states.len() as f32;
            }
        }
        norm(&mut merged);
        let latent = self.readout.matvec(&merged);
        let score = cosine(&latent, anchor);
        report.jepa_energy = energy;
        report.latency_us = t0.elapsed().as_micros() as u64;
        report.strategy = if report.calc_checkpoints_failed > 0 {
            "hypothesize+prune"
        } else if energy > 0.2 {
            "calibrated-uncertainty"
        } else if report.loops_run > 2 {
            "decompose"
        } else {
            "derive"
        };
        ReasoningOutput {
            numeric: self.numeric_head(&merged),
            latent,
            score,
            uncertainty: (energy.sqrt()).clamp(0.0, 1.0),
            report,
        }
    }
    fn numeric_head(&self, z: &[f32]) -> f32 {
        z.iter().take(8).sum::<f32>() * 10.0
    }
    /// Readout applied directly (public for training/eval surfaces).
    pub fn readout_apply(&self, x: &[f32]) -> Vec<f32> {
        self.readout.matvec(x)
    }
    /// Bridge projection applied directly (public for training).
    pub fn bridge_proj_apply(&self, x: &[f32]) -> Vec<f32> {
        self.bridge_proj.matvec(x)
    }
    /// Trainable latent map: readout(tanh(x + bridge_proj(x))).
    /// This is the pathway `train_latent_map` optimizes; the
    /// bridge_proj residual is shared with `embed`, so training it
    /// also adapts future prompt embeddings, and the readout
    /// residual is shared with `reason`'s final readout.
    pub fn latent_map(&self, x: &[f32]) -> Vec<f32> {
        let d = self.config.dim;
        let mut inp = vec![0.0f32; d];
        for (dst, src) in inp.iter_mut().zip(x) {
            *dst = *src;
        }
        let proj = self.bridge_proj.matvec(&inp);
        let z: Vec<f32> = inp.iter().zip(&proj).map(|(a, b)| (a + b).tanh()).collect();
        self.readout.matvec(&z)
    }
    /// L2 norm of the trainable residuals (readout + bridge_proj).
    pub fn trainable_residual_norm(&self) -> f32 {
        let mut acc = 0.0f32;
        for m in [&self.readout, &self.bridge_proj] {
            acc += m.res_u.iter().chain(&m.res_v).map(|v| v * v).sum::<f32>();
        }
        acc.sqrt()
    }
    fn latent_mse(&self, set: &[(Vec<f32>, Vec<f32>)]) -> f32 {
        if set.is_empty() {
            return f32::NAN; // empty set has no MSE; 0.0 was a false claim
        }
        set.iter()
            .map(|(input, target)| {
                let out = self.latent_map(input);
                out.iter()
                    .zip(target)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    / target.len().max(1) as f32
            })
            .sum::<f32>()
            / set.len() as f32
    }
    /// Train readout + bridge_proj low-rank residuals jointly with
    /// Adam, cosine LR decay, global-norm gradient clipping, and
    /// minibatches. Returns a measured report (held-out MSE before /
    /// after through `latent_map`).
    ///
    /// Why Adam: residual V is initialized at ~0.005 magnitude, so
    /// plain SGD gradients into U are ~1e-3 scale and the old loop
    /// moved held-out MSE only 0.017275 -> 0.017274. Adam's
    /// per-parameter normalization makes the effective step size
    /// independent of that tiny gradient scale. `lr` is the Adam
    /// peak LR (sensible range 0.002..=0.02; larger values are
    /// capped at 0.02 for stability). `epochs` = full passes over
    /// `examples`, minibatch size `batch_size` (0 = 32).
    pub fn train_latent_map(
        &mut self,
        examples: &[(Vec<f32>, Vec<f32>)],
        held_out: &[(Vec<f32>, Vec<f32>)],
        epochs: usize,
        lr: f32,
        batch_size: usize,
    ) -> LatentTrainReport {
        let before = self.latent_mse(held_out);
        let train_before = self.latent_mse(examples);
        let d = self.config.dim;
        let batch = if batch_size == 0 { 32 } else { batch_size }.max(1);
        let peak_lr = lr.clamp(0.0, 0.02);
        // Adam state for the four residual tensors.
        struct Adam {
            m: Vec<f32>,
            v: Vec<f32>,
        }
        impl Adam {
            fn new(n: usize) -> Self {
                Adam { m: vec![0.0; n], v: vec![0.0; n] }
            }
            fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32, t: usize) {
                let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
                let bc1 = 1.0 - b1.powi(t as i32);
                let bc2 = 1.0 - b2.powi(t as i32);
                for i in 0..params.len() {
                    let g = grads[i];
                    self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
                    self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
                    let mhat = self.m[i] / bc1;
                    let vhat = self.v[i] / bc2;
                    // decoupled weight decay keeps residuals bounded
                    params[i] -= lr * (mhat / (vhat.sqrt() + eps) + 1e-4 * params[i]);
                }
            }
        }
        let mut adam_ru = Adam::new(self.readout.res_u.len());
        let mut adam_rv = Adam::new(self.readout.res_v.len());
        let mut adam_bu = Adam::new(self.bridge_proj.res_u.len());
        let mut adam_bv = Adam::new(self.bridge_proj.res_v.len());
        let batches_per_epoch = examples.len().div_ceil(batch).max(1);
        let total_steps = (epochs * batches_per_epoch).max(1);
        let mut step = 0usize;
        let mut last_grad_norm = 0.0f32;
        for _epoch in 0..epochs {
            // deterministic rotation each epoch (no RNG state needed)
            let rot = if examples.is_empty() { 0 } else { (_epoch * 7) % examples.len() };
            for b in 0..batches_per_epoch {
                if examples.is_empty() {
                    break;
                }
                let start = b * batch;
                let idxs: Vec<usize> = (0..batch)
                    .map(|j| (rot + start + j) % examples.len())
                    .collect();
                let blen = idxs.len() as f32;
                let mut g_ru = vec![0.0f32; self.readout.res_u.len()];
                let mut g_rv = vec![0.0f32; self.readout.res_v.len()];
                let mut g_bu = vec![0.0f32; self.bridge_proj.res_u.len()];
                let mut g_bv = vec![0.0f32; self.bridge_proj.res_v.len()];
                let (rr, rc, rrank) = (self.readout.rows, self.readout.cols, self.readout.rank);
                let (br, bc, brank) = (
                    self.bridge_proj.rows,
                    self.bridge_proj.cols,
                    self.bridge_proj.rank,
                );
                for &ix in &idxs {
                    let (input, target) = &examples[ix];
                    let mut x = vec![0.0f32; d];
                    for (dst, src) in x.iter_mut().zip(input) {
                        *dst = *src;
                    }
                    let proj = self.bridge_proj.matvec(&x);
                    let z: Vec<f32> =
                        x.iter().zip(&proj).map(|(a, bb)| (a + bb).tanh()).collect();
                    let y = self.readout.matvec(&z);
                    let gy: Vec<f32> = y
                        .iter()
                        .zip(target.iter().chain(std::iter::repeat(&0.0)))
                        .map(|(a, t)| 2.0 * (a - t) / (d as f32 * blen))
                        .collect();
                    // readout residual grads
                    let mut mid_r = vec![0.0f32; rrank];
                    for k in 0..rrank {
                        mid_r[k] = self.readout.res_v[k * rc..(k + 1) * rc]
                            .iter()
                            .zip(&z)
                            .map(|(a, bb)| a * bb)
                            .sum();
                    }
                    for (grow, &gyr) in g_ru.chunks_mut(rrank).zip(&gy) {
                        for (g, &m) in grow.iter_mut().zip(&mid_r) {
                            *g += gyr * m;
                        }
                    }
                    for k in 0..rrank {
                        let coeff: f32 = (0..rr)
                            .map(|r| self.readout.res_u[r * rrank + k] * gy[r])
                            .sum();
                        for c in 0..rc {
                            g_rv[k * rc + c] += coeff * z[c];
                        }
                    }
                    // backprop to z, through tanh, into bridge_proj
                    let gz = self.readout.transpose_matvec(&gy);
                    let gs: Vec<f32> = gz
                        .iter()
                        .zip(&z)
                        .map(|(g, zv)| g * (1.0 - zv * zv))
                        .collect();
                    let mut mid_b = vec![0.0f32; brank];
                    for k in 0..brank {
                        mid_b[k] = self.bridge_proj.res_v[k * bc..(k + 1) * bc]
                            .iter()
                            .zip(&x)
                            .map(|(a, bb)| a * bb)
                            .sum();
                    }
                    for (grow, &gsr) in g_bu.chunks_mut(brank).zip(&gs) {
                        for (g, &m) in grow.iter_mut().zip(&mid_b) {
                            *g += gsr * m;
                        }
                    }
                    for k in 0..brank {
                        let coeff: f32 = (0..br)
                            .map(|r| self.bridge_proj.res_u[r * brank + k] * gs[r])
                            .sum();
                        for c in 0..bc {
                            g_bv[k * bc + c] += coeff * x[c];
                        }
                    }
                }
                // global-norm clip
                let norm = [&g_ru, &g_rv, &g_bu, &g_bv]
                    .iter()
                    .flat_map(|g| g.iter())
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt();
                last_grad_norm = norm;
                if norm > 1.0 {
                    let s = 1.0 / norm;
                    for g in [&mut g_ru, &mut g_rv, &mut g_bu, &mut g_bv] {
                        for v in g.iter_mut() {
                            *v *= s;
                        }
                    }
                }
                step += 1;
                let progress = step as f32 / total_steps as f32;
                let lr_t = peak_lr
                    * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));
                adam_ru.step(&mut self.readout.res_u, &g_ru, lr_t, step);
                adam_rv.step(&mut self.readout.res_v, &g_rv, lr_t, step);
                adam_bu.step(&mut self.bridge_proj.res_u, &g_bu, lr_t, step);
                adam_bv.step(&mut self.bridge_proj.res_v, &g_bv, lr_t, step);
                self.trained_steps += 1;
            }
        }
        LatentTrainReport {
            held_out_mse_before: before,
            held_out_mse_after: self.latent_mse(held_out),
            train_mse_before: train_before,
            train_mse_after: self.latent_mse(examples),
            optimizer_steps: step,
            peak_lr,
            last_grad_norm,
            residual_norm: self.trainable_residual_norm(),
        }
    }
    /// Synthetic verified curriculum training (compatibility wrapper
    /// over `train_latent_map`: Adam, readout + bridge_proj
    /// residuals, cosine schedule). `steps` = epochs. Returns
    /// (held-out MSE before, after).
    pub fn train_curriculum(
        &mut self,
        examples: &[(Vec<f32>, Vec<f32>)],
        held_out: &[(Vec<f32>, Vec<f32>)],
        steps: usize,
        lr: f32,
    ) -> (f32, f32) {
        let report = self.train_latent_map(examples, held_out, steps, lr, 32);
        (report.held_out_mse_before, report.held_out_mse_after)
    }
    /// Persist stored weights (packed codes + residuals + ROSA
    /// codebooks + branch scalars), CRC-32, fail-closed load.
    /// Format KEIMRC2: KEIMRC1 layout plus, after all matrices, per
    /// block the 4096-f32 ROSA codebook then the 15 branch scalars
    /// in [`ChimeraBlockScalars::NAMES`] order.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_bytes_version(2)
    }
    /// Legacy KEIMRC1 export (lossy: ROSA codebooks and branch
    /// scalars are dropped and reload at defaults). Kept for
    /// migration testing / old readers.
    pub fn to_bytes_v1(&self) -> Vec<u8> {
        self.to_bytes_version(1)
    }
    fn to_bytes_version(&self, version: u8) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(if version >= 2 { b"KEIMRC2\0" } else { b"KEIMRC1\0" });
        let cfg = self.config;
        for v in [
            cfg.dim, cfg.blocks, cfg.experts, cfg.top_k, cfg.expert_hidden, cfg.jepa_hidden,
            cfg.titans_hidden, cfg.rma_width, cfg.bridge_vocab, cfg.residual_rank,
            self.trained_steps,
        ] {
            out.extend_from_slice(&(v as u64).to_le_bytes());
        }
        let mut write_matrix = |out: &mut Vec<u8>, m: &Matrix| {
            out.extend_from_slice(&(m.rows as u64).to_le_bytes());
            out.extend_from_slice(&(m.cols as u64).to_le_bytes());
            out.extend_from_slice(&m.scale.to_le_bytes());
            out.extend(m.codes.iter().map(|c| *c as u8));
            for v in m.res_u.iter().chain(&m.res_v) {
                out.extend_from_slice(&v.to_le_bytes());
            }
        };
        write_matrix(&mut out, &self.bridge);
        write_matrix(&mut out, &self.bridge_proj);
        write_matrix(&mut out, &self.readout);
        for b in &self.blocks {
            for m in [
                &b.state_matrix, &b.liv, &b.ttt, &b.sulora_router, &b.gated_delta,
                &b.titans_w1, &b.titans_w2, &b.rma, &b.jepa_w1, &b.jepa_w2,
            ] {
                write_matrix(&mut out, m);
            }
            for (g, u, dn) in &b.experts {
                write_matrix(&mut out, g);
                write_matrix(&mut out, u);
                write_matrix(&mut out, dn);
            }
        }
        if version >= 2 {
            for b in &self.blocks {
                for v in &b.rosa {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for v in b.scalars.to_array() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let crc = crate::session_state::crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }
    /// Load KEIMRC2 (current) or KEIMRC1 (legacy: ROSA codebooks
    /// and branch scalars take defaults). Fail closed on magic /
    /// CRC / shape / finiteness errors.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 + 11 * 8 + 4
            || (&bytes[..8] != b"KEIMRC1\0" && &bytes[..8] != b"KEIMRC2\0")
        {
            return Err("reasoning core: bad KEIMRC magic".into());
        }
        let version = if &bytes[..8] == b"KEIMRC2\0" { 2 } else { 1 };
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        let stored = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crate::session_state::crc32(body) != stored {
            return Err("reasoning core: CRC mismatch (fail closed)".into());
        }
        let mut pos = 8usize;
        let mut u64_at = |pos: &mut usize| -> Result<usize, String> {
            let v = body
                .get(*pos..*pos + 8)
                .ok_or("reasoning core: truncated")?;
            *pos += 8;
            let raw = u64::from_le_bytes(v.try_into().unwrap());
            if raw > 10_000_000_000 {
                return Err("reasoning core: header value out of bounds".into());
            }
            Ok(raw as usize)
        };
        let config = ReasoningConfig {
            dim: u64_at(&mut pos)?,
            blocks: u64_at(&mut pos)?,
            experts: u64_at(&mut pos)?,
            top_k: u64_at(&mut pos)?,
            expert_hidden: u64_at(&mut pos)?,
            jepa_hidden: u64_at(&mut pos)?,
            titans_hidden: u64_at(&mut pos)?,
            rma_width: u64_at(&mut pos)?,
            bridge_vocab: u64_at(&mut pos)?,
            residual_rank: u64_at(&mut pos)?,
        };
        config.validate()?;
        let trained_steps = u64_at(&mut pos)?;
        let mut core = ReasoningCore::new(config);
        core.trained_steps = trained_steps;
        fn read_matrix(
            body: &[u8],
            pos: &mut usize,
            m: &mut Matrix,
        ) -> Result<(), String> {
            let rows_raw = u64::from_le_bytes(
                body.get(*pos..*pos + 8).ok_or("truncated")?.try_into().unwrap(),
            );
            *pos += 8;
            let cols_raw = u64::from_le_bytes(
                body.get(*pos..*pos + 8).ok_or("truncated")?.try_into().unwrap(),
            );
            *pos += 8;
            if rows_raw > 10_000_000 || cols_raw > 10_000_000 {
                return Err("reasoning core: matrix shape out of bounds".into());
            }
            let (rows, cols) = (rows_raw as usize, cols_raw as usize);
            if rows != m.rows || cols != m.cols {
                return Err("reasoning core: matrix shape mismatch".into());
            }
            m.scale = f32::from_le_bytes(
                body.get(*pos..*pos + 4).ok_or("truncated")?.try_into().unwrap(),
            );
            *pos += 4;
            if !m.scale.is_finite() || m.scale.abs() > 1e4 {
                return Err("reasoning core: non-finite/out-of-bounds matrix scale".into());
            }
            let n = rows * cols;
            let codes = body.get(*pos..*pos + n).ok_or("truncated")?;
            for (dst, src) in m.codes.iter_mut().zip(codes) {
                *dst = *src as i8;
                if !(-1..=1).contains(dst) {
                    return Err("reasoning core: non-ternary code".into());
                }
            }
            *pos += n;
            for v in m.res_u.iter_mut().chain(m.res_v.iter_mut()) {
                *v = f32::from_le_bytes(
                    body.get(*pos..*pos + 4).ok_or("truncated")?.try_into().unwrap(),
                );
                if !v.is_finite() {
                    return Err("reasoning core: non-finite residual".into());
                }
                *pos += 4;
            }
            Ok(())
        }
        read_matrix(body, &mut pos, &mut core.bridge)?;
        read_matrix(body, &mut pos, &mut core.bridge_proj)?;
        read_matrix(body, &mut pos, &mut core.readout)?;
        for b in core.blocks.iter_mut() {
            for m in [
                &mut b.state_matrix, &mut b.liv, &mut b.ttt, &mut b.sulora_router,
                &mut b.gated_delta, &mut b.titans_w1, &mut b.titans_w2, &mut b.rma,
                &mut b.jepa_w1, &mut b.jepa_w2,
            ] {
                read_matrix(body, &mut pos, m)?;
            }
            for (g, u, dn) in b.experts.iter_mut() {
                read_matrix(body, &mut pos, g)?;
                read_matrix(body, &mut pos, u)?;
                read_matrix(body, &mut pos, dn)?;
            }
        }
        if version >= 2 {
            for b in core.blocks.iter_mut() {
                for v in b.rosa.iter_mut() {
                    *v = f32::from_le_bytes(
                        body.get(pos..pos + 4)
                            .ok_or("reasoning core: truncated ROSA codebook")?
                            .try_into()
                            .unwrap(),
                    );
                    pos += 4;
                    if !v.is_finite() {
                        return Err("reasoning core: non-finite ROSA codebook entry".into());
                    }
                }
                let mut arr = [0.0f32; ChimeraBlockScalars::COUNT];
                for v in arr.iter_mut() {
                    *v = f32::from_le_bytes(
                        body.get(pos..pos + 4)
                            .ok_or("reasoning core: truncated branch scalars")?
                            .try_into()
                            .unwrap(),
                    );
                    pos += 4;
                }
                b.scalars = ChimeraBlockScalars::from_array(arr);
                b.scalars.validate()?;
            }
        }
        if pos != body.len() {
            return Err("reasoning core: trailing bytes".into());
        }
        Ok(core)
    }
}

/// Measured result of `ReasoningCore::train_latent_map`.
#[derive(Clone, Debug, Default)]
pub struct LatentTrainReport {
    pub held_out_mse_before: f32,
    pub held_out_mse_after: f32,
    pub train_mse_before: f32,
    pub train_mse_after: f32,
    pub optimizer_steps: usize,
    pub peak_lr: f32,
    pub last_grad_norm: f32,
    pub residual_norm: f32,
}
impl LatentTrainReport {
    pub fn status_line(&self) -> String {
        format!(
            "latent-map train: held-out MSE {:.6} -> {:.6}, train MSE {:.6} -> {:.6}, steps={} peak-lr={:.4} grad-norm={:.4} residual-norm={:.4}",
            self.held_out_mse_before, self.held_out_mse_after,
            self.train_mse_before, self.train_mse_after,
            self.optimizer_steps, self.peak_lr, self.last_grad_norm, self.residual_norm
        )
    }
}

/// Synthetic verified curriculum: arithmetic/logic/state-tracking
/// latent bundles with exact targets (generated, held-out split by
/// seed offset). Returns (train, held_out).
pub fn synthetic_curriculum(
    core: &ReasoningCore,
    n_train: usize,
    n_held: usize,
) -> (Vec<(Vec<f32>, Vec<f32>)>, Vec<(Vec<f32>, Vec<f32>)>) {
    let mk = |i: usize, offset: usize| {
        let a = (i * 37 + offset * 101) % 90 + 2;
        let b = (i * 53 + offset * 77) % 80 + 2;
        let (query, answer) = match i % 4 {
            0 => (format!("what is {a} + {b}"), format!("{}", a + b)),
            1 => (format!("what is {a} times {b}"), format!("{}", a * b)),
            2 => (
                format!("state tracking: start {a}, add {b}, subtract 3"),
                format!("{}", a + b - 3),
            ),
            _ => (
                format!("logic: if x={a} and y={b}, is x greater than y"),
                if a > b { "yes".into() } else { "no".into() },
            ),
        };
        (
            core.embed(&query, &[0.0; 32]),
            core.embed(&answer, &[0.0; 32]),
        )
    };
    (
        (0..n_train).map(|i| mk(i, 1)).collect(),
        (0..n_held).map(|i| mk(i, 9)).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_config_param_budget_near_100m() {
        let cfg = ReasoningConfig::full();
        let total = cfg.parameter_count();
        for (name, n) in cfg.parameter_breakdown() {
            eprintln!("{name}: {n}");
        }
        eprintln!("total {total} packed {} q8 {}", cfg.packed_bytes(), cfg.q8_bytes());
        assert!((90_000_000..=110_000_000).contains(&total), "total {total}");
        assert_eq!(cfg.dim, 768);
        assert_eq!(cfg.blocks, 12);
        assert_eq!(cfg.experts, 32);
        assert_eq!(cfg.top_k, 4);
    }

    #[test]
    fn preset_pass_caps_and_execution() {
        assert_eq!(ReasoningPreset::default(), ReasoningPreset::OneB);
        assert_eq!(ReasoningPreset::Off.pass_cap(), 1);
        assert_eq!(ReasoningPreset::OneB.pass_cap(), 10);
        assert_eq!(ReasoningPreset::FourB.pass_cap(), 40);
        assert_eq!(ReasoningPreset::NineB.pass_cap(), 90);
        let core = ReasoningCore::new(ReasoningConfig::tiny());
        let anchor = core.embed("what is 17 + 25", &[0.1; 32]);
        for preset in [
            ReasoningPreset::Off,
            ReasoningPreset::OneB,
            ReasoningPreset::FourB,
            ReasoningPreset::NineB,
        ] {
            let out = core.reason(&anchor, preset, Some(42.0), &[]);
            assert!(out.report.passes_executed <= preset.pass_cap());
            assert!(out.report.passes_executed >= 1);
            assert_eq!(out.latent.len(), 64);
            assert!(out.report.status_line().contains("effective reasoning compute"));
            eprintln!("{}: {}", preset.label(), out.report.status_line());
        }
    }

    #[test]
    fn curriculum_training_improves_held_out() {
        let mut core = ReasoningCore::new(ReasoningConfig::tiny());
        let (train, held) = synthetic_curriculum(&core, 64, 32);
        let (before, after) = core.train_curriculum(&train, &held, 30, 0.05);
        eprintln!("held-out MSE {before:.6} -> {after:.6}");
        assert!(after < before, "held-out must improve: {before} -> {after}");
    }

    #[test]
    fn weights_round_trip_and_corruption_fails_closed() {
        let core = ReasoningCore::new(ReasoningConfig::tiny());
        let bytes = core.to_bytes();
        let loaded = ReasoningCore::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.parameter_count(), core.parameter_count());
        let anchor = core.embed("logic test", &[0.0; 32]);
        let a = core.reason(&anchor, ReasoningPreset::OneB, None, &[]);
        let b = loaded.reason(&anchor, ReasoningPreset::OneB, None, &[]);
        assert!((a.score - b.score).abs() < 1e-6);
        let mut bad = bytes.clone();
        let n = bad.len();
        bad[n - 10] ^= 0xff;
        assert!(ReasoningCore::from_bytes(&bad).is_err());
    }

    #[test]
    fn default_scalars_preserve_pre_scalar_golden() {
        // Golden values captured from the pre-scalar / KEIMRC1 code
        // (2026-12-25, before ChimeraBlockScalars existed) with the
        // same deterministic init: score / latent sum / latent sq /
        // JEPA energy must match within fp tolerance (in fact the
        // default arithmetic is bit-identical by construction).
        let core = ReasoningCore::new(ReasoningConfig::tiny());
        let cases: [(&str, ReasoningPreset, f32, f32, f32, f32); 4] = [
            ("what is 17 + 25", ReasoningPreset::Off, -0.117420264, -0.260241598, 0.577948570, 0.127807617),
            ("what is 17 + 25", ReasoningPreset::OneB, -0.039199129, -0.063051321, 0.464944124, 0.107627273),
            ("memory recall probe alpha", ReasoningPreset::Off, 0.019393466, 0.685789824, 0.486210763, 0.130395070),
            ("logic: if x=3 and y=9", ReasoningPreset::OneB, 0.021096746, 0.194308028, 0.447422266, 0.139763981),
        ];
        for (text, preset, score, sum, sq, jepa) in cases {
            let anchor = core.embed(text, &[0.1; 32]);
            let out = core.reason(&anchor, preset, None, &[]);
            let got_sum: f32 = out.latent.iter().sum();
            let got_sq: f32 = out.latent.iter().map(|v| v * v).sum();
            eprintln!(
                "{text} {} score {:.9} (golden {score:.9}) sum {got_sum:.9} sq {got_sq:.9} jepa {:.9}",
                preset.label(),
                out.score,
                out.report.jepa_energy
            );
            assert!((out.score - score).abs() < 1e-6, "score drift");
            assert!((got_sum - sum).abs() < 1e-6, "latent sum drift");
            assert!((got_sq - sq).abs() < 1e-6, "latent sq drift");
            assert!((out.report.jepa_energy - jepa).abs() < 1e-6, "jepa drift");
        }
        assert_eq!(ChimeraBlockScalars::default().titans_gate(), 1.0);
        assert_eq!(ChimeraBlockScalars::default().deviation_norm(), 0.0);
    }

    #[test]
    fn keimrc2_roundtrip_rosa_scalars_and_v1_loads_defaults() {
        let mut core = ReasoningCore::new(ReasoningConfig::tiny());
        let mut scalars = ChimeraBlockScalars::default();
        scalars.liv_decay = 0.83;
        scalars.ttt_eta = 1.21;
        scalars.titans_surprise = 0.7;
        scalars.titans_theta = 0.2;
        scalars.titans_alpha = 0.05;
        scalars.titans_forgetting = 0.11;
        scalars.titans_eta = 0.9;
        core.set_block_scalars(1, scalars).unwrap();
        let rosa: Vec<f32> = (0..ROSA_CODEBOOK_LEN)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.001)
            .collect();
        core.set_rosa_codebook(0, &rosa).unwrap();
        let bytes = core.to_bytes();
        assert_eq!(&bytes[..8], b"KEIMRC2\0");
        let loaded = ReasoningCore::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.to_bytes(), bytes, "KEIMRC2 round-trip byte-exact");
        assert_eq!(loaded.block_scalars(1).unwrap(), scalars);
        assert_eq!(loaded.rosa_codebook(0).unwrap(), rosa.as_slice());
        // Accounting: ROSA + scalars now counted/stored.
        let cfg = ReasoningConfig::tiny();
        eprintln!(
            "tiny params={} resident={} serialized-v2={} serialized-v1={}",
            core.parameter_count(),
            core.resident_bytes(),
            bytes.len(),
            core.to_bytes_v1().len()
        );
        assert_eq!(
            bytes.len() - core.to_bytes_v1().len(),
            cfg.blocks * (ROSA_CODEBOOK_LEN + ChimeraBlockScalars::COUNT) * 4
        );
        // Legacy v1 loads with defaults and reproduces default output.
        let v1 = core.to_bytes_v1();
        assert_eq!(&v1[..8], b"KEIMRC1\0");
        let legacy = ReasoningCore::from_bytes(&v1).unwrap();
        assert_eq!(legacy.block_scalars(1).unwrap(), ChimeraBlockScalars::default());
        assert!(legacy
            .rosa_codebook(0)
            .unwrap()
            .iter()
            .all(|v| *v == ROSA_DEFAULT_VALUE));
        // Edited scalars actually move the output (each branch scalar
        // is live, not decorative).
        let anchor = core.embed("scalar probe", &[0.0; 32]);
        let base = ReasoningCore::new(ReasoningConfig::tiny())
            .reason(&anchor, ReasoningPreset::Off, None, &[])
            .latent;
        for name in ChimeraBlockScalars::NAMES {
            let mut c = ReasoningCore::new(ReasoningConfig::tiny());
            let mut s = ChimeraBlockScalars::default();
            let v = if s.get(name).unwrap() == 0.0 {
                0.6
            } else {
                0.55
            };
            s.set(name, v).unwrap();
            for b in 0..cfg.blocks {
                c.set_block_scalars(b, s).unwrap();
            }
            let out = c.reason(&anchor, ReasoningPreset::Off, None, &[]);
            let delta: f32 = out
                .latent
                .iter()
                .zip(&base)
                .map(|(a, b)| (a - b).abs())
                .sum();
            eprintln!("scalar {name}={v} latent |delta| sum={delta:.6} jepa={:.6}", out.report.jepa_energy);
            if name == "jepa_energy_gain" {
                // Energy-only scalar: latent unchanged, energy scaled.
                assert!(delta < 1e-9);
                assert!(out.report.jepa_energy > 0.0);
            } else {
                assert!(delta > 1e-6, "scalar {name} must affect the latent");
            }
        }
        assert!(core.set_block_scalars(99, scalars).is_err());
        let mut bad = ChimeraBlockScalars::default();
        bad.liv_decay = f32::NAN;
        assert!(core.set_block_scalars(0, bad).is_err());
    }

    #[test]
    fn length_guards_config_bounds_and_pass_accounting() {
        let core = ReasoningCore::new(ReasoningConfig::tiny());
        // Short/long inputs to public matvec surfaces: no panic,
        // pad/truncate consistent with explicit padded input.
        let short = core.readout_apply(&[0.5, -0.25]);
        let mut padded = vec![0.0f32; 64];
        padded[0] = 0.5;
        padded[1] = -0.25;
        assert_eq!(short, core.readout_apply(&padded));
        let mut long = padded.clone();
        long.extend([9.0; 40]);
        assert_eq!(core.readout_apply(&long), core.readout_apply(&padded));
        assert_eq!(core.bridge_proj_apply(&[]).len(), 64);
        // Anchor mismatch in reason(): no panic either direction.
        for anchor in [vec![0.1f32; 3], vec![0.1f32; 500], Vec::new()] {
            let out = core.reason(&anchor, ReasoningPreset::OneB, None, &[]);
            assert_eq!(out.latent.len(), 64);
        }
        // Config validation: every field bounded, blocks/bridge >= 1.
        let mut cfg = ReasoningConfig::tiny();
        cfg.blocks = 0;
        assert!(cfg.validate().is_err());
        cfg = ReasoningConfig::tiny();
        cfg.bridge_vocab = 0;
        assert!(cfg.validate().is_err());
        cfg = ReasoningConfig::tiny();
        cfg.bridge_vocab = 100_000_000;
        assert!(cfg.validate().is_err(), "total-params cap");
        cfg = ReasoningConfig::tiny();
        cfg.jepa_hidden = usize::MAX / 2;
        assert!(cfg.validate().is_err());
        assert!(ReasoningConfig::full().validate().is_ok());
        // Crafted header: huge bridge_vocab rejected before alloc.
        let mut bytes = core.to_bytes();
        // bridge_vocab is field 9 (0-based 8) after 8-byte magic.
        let off = 8 + 8 * 8;
        bytes[off..off + 8].copy_from_slice(&50_000_000u64.to_le_bytes());
        let n = bytes.len();
        let crc = crate::session_state::crc32(&bytes[..n - 4]);
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert!(ReasoningCore::from_bytes(&bytes).is_err());
        // Non-finite scale rejected (first matrix scale offset:
        // magic + 11 u64 header + rows/cols u64s).
        let mut bytes = core.to_bytes();
        let soff = 8 + 11 * 8 + 16;
        bytes[soff..soff + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let n = bytes.len();
        let crc = crate::session_state::crc32(&bytes[..n - 4]);
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert!(ReasoningCore::from_bytes(&bytes).is_err());
        // top_k > experts: divide by taken, finite output.
        let mut cfg = ReasoningConfig::tiny();
        cfg.top_k = 64;
        let core2 = ReasoningCore::new(cfg);
        let anchor = core2.embed("topk probe", &[0.0; 32]);
        let out = core2.reason(&anchor, ReasoningPreset::Off, None, &[]);
        assert!(out.latent.iter().all(|v| v.is_finite()));
        // Pass accounting after rejection counts actual branches:
        // FourB cap 40; with anchor as negative, branches reject,
        // so executed must be < cap and >= loops_run.
        let anchor = core.embed("state tracking puzzle", &[0.0; 32]);
        let out = core.reason(&anchor, ReasoningPreset::FourB, None, &[anchor.clone()]);
        assert!(out.report.passes_executed <= out.report.pass_cap);
        assert!(out.report.passes_executed >= out.report.loops_run);
        eprintln!("rejection passes {}/{} loops {} rejected {}",
            out.report.passes_executed, out.report.pass_cap,
            out.report.loops_run, out.report.branches_rejected_negative);
    }

    #[test]
    fn negative_memory_rejects_branches_and_calc_checkpoint_counts() {
        let core = ReasoningCore::new(ReasoningConfig::tiny());
        let anchor = core.embed("state tracking puzzle", &[0.0; 32]);
        let out = core.reason(&anchor, ReasoningPreset::FourB, Some(0.0), &[anchor.clone()]);
        assert!(out.report.calc_checkpoints_passed + out.report.calc_checkpoints_failed >= 1);
        eprintln!("{}", out.report.status_line());
    }
}
