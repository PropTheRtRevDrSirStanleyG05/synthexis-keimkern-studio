//! Titans neural long-term memory as a Chimera layer (self-contained).
//!
//! Stanley directive (2026-12-25): full Chimera+TITANs implementation.
//! This module is the shared Chimera-layer version of the Titans mechanism
//! (Behrouz et al. 2025, arXiv:2501.00663), generalizing the two existing
//! in-repo variants: `src/paradigms_memory.rs` (full tanh MLP, momentum
//! surprise `S = eta*S - theta*grad`, forgetting `(1-alpha)`, surprise gate
//! vs EMA + absolute floor) and `src/pseudo_brain.rs` (SwiGLU variant,
//! w2-only writes). Here the write gradient flows through BOTH MLP layers.
//!
//! No paper-parity claim: this is the real mechanism (associative MLP
//! memory written online by gradient descent on a key->value MSE loss,
//! momentum surprise, data-dependent forgetting, surprise gating,
//! persistent memory tokens, MAL/MAG/MAC integration) at tiny-model
//! scale, with the adaptations below documented where they differ.
//!
//! # Mechanism
//!
//! Memory MLP `M: R^d -> R^d`, SwiGLU hidden (matches brain/core lineage):
//! `pre = W1 k + b1` (2h wide), `hid = silu(pre[..h]) * pre[h..]`,
//! `mlp = W2 hid + b2`. Each of W1/W2 is a seeded ternary base
//! (Tier-2 style: trits in {-1,0,+1} regenerated from `seed` by a
//! hash, never stored as trainable params) PLUS a trainable low-rank
//! residual `A*B` (cognitive-stack A3). `A` starts at zero, so the
//! initial memory is exactly the seeded base; online writes adapt the
//! residual factors and biases only. Forgetting therefore decays the
//! *adapted* part back toward the seeded base prior, which is never
//! decayed or written.
//!
//! Persistent memory tokens: `p` learned input-independent vectors.
//! Every read adds a content-addressed mix
//! `sum_j softmax_j(t_j . k / sqrt(d)) * t_j` to the MLP output, so
//! they affect the output before any write. This is addressing over a
//! fixed learned token set, not sequence KV-cache attention. Persistent
//! tokens are outer (checkpoint) params, not online-written.
//!
//! Online write (`present`, and inside `step_stateful` /
//! `forward_sequence` when `write_enabled`): with associative loss
//! `L = MSE(read(k), v)`, gradient `g = dL/dm` over memory params `m`
//! (residual factors + biases, full backprop through both layers):
//! `S_t = eta_t * S_{t-1} - theta_t * g` (momentum surprise),
//! `m_t = (1 - alpha_t) * m_{t-1} + S_t` (forgetting). Memory params
//! and momentum are clamped to [-4, 4] / [-1, 1] after each write as a
//! numerical bound (exact subgradient through the clamp in `backward`;
//! inactive for bounded inputs at sane scales).
//!
//! Surprise gate: a candidate write is skipped iff
//! `L <= max(gate_frac * surprise_ema, surprise_threshold)`, i.e. it
//! must exceed BOTH the relative EMA term and the absolute floor
//! (same semantics as `paradigms_memory.rs`: the floor is what
//! recognizes "already memorized" once the EMA sinks). The EMA
//! (`0.99*ema + 0.01*L`, init 0.0 so the relative term only
//! engages once the EMA has warmed up; the absolute floor guards
//! the cold start) updates on every candidate
//! presentation, written or skipped. On a skip, memory and momentum
//! are untouched (momentum does not decay on skips). A non-finite
//! loss (MSE overflow from huge magnitudes) is skipped entirely —
//! no write, no EMA update — so it cannot poison the state; a write
//! whose update would go non-finite is likewise rolled back.
//!
//! Learned data-dependent gates: a linear gate network on the step
//! input `x` (on the key for `present`) produces
//! `eta = 0.99*sigmoid(z0)` in (0, 0.99),
//! `alpha = 0.1*sigmoid(z1)` in (0, 0.1),
//! `theta = 0.5*sigmoid(z2)` in (0, 0.5).
//! Initial biases give eta~0.85, alpha~0.001, theta~0.02. (The
//! paradigms/brain full-MLP point eta=0.9/theta=0.05 is unstable
//! here: the low-rank residual's effective step is amplified by
//! B^T B / A A^T factors, measured as divergence in recall tests.)
//!
//! Layer step: `q = Wq x + bq`, `k = Wk x + bk`, `v = Wv x + bv`
//! (trainable projections, identity-initialized). Order is
//! **write-then-read**: the (k, v) write is applied first, then
//! `y = read(q)` reads the updated memory, so the current token's
//! association is visible to its own output and the meta-gradient
//! through the write reaches the same step's output. Modes:
//! - MAL (Memory as a Layer): `out = x + y` (unit residual scale).
//! - MAG (Memory as a Gate): per-dim learned gate
//!   `g_i = sigmoid(a_i x_i + b_i y_i + c_i)`,
//!   `out = g*y + (1-g)*x`. The paper's MAG combines memory with a
//!   sliding-window-attention branch; this repo is attention-free, so
//!   the local branch here is the identity/local path `x` itself.
//!   That substitution is an honest adaptation, not paper MAG.
//! - MAC (Memory as a Context): `out = Wo [x; y] + bo` with trainable
//!   `Wo` (initialized `[I, I]`). The paper prepends memory context
//!   to an attention block; here the concatenation feeds a learned
//!   projection instead (attention-free adaptation).
//!
//! # Exact backward
//!
//! `forward_sequence` is stateless w.r.t. `self`: it starts from the
//! current memory params + online state, evolves writes inside the
//! sequence, and leaves `self` unchanged. `backward` replays the
//! sequence on a scalar reverse-mode tape (the same generic step code
//! runs over `f32` for forward and over tape variables for backward,
//! so the two cannot drift apart) and returns exact `d_inputs` and
//! `d_params_flat`, flowing through the read path AND through the
//! online write update (meta-gradient to gates, projections,
//! persistent tokens, residual factors, inner-LR parameters). The
//! surprise-gate write/skip decision and the EMA are treated as
//! locally constant (they are discrete / running-statistic quantities;
//! this is the standard locally-constant treatment, and the only
//! non-differentiated part). No straight-through identity anywhere.
//!
//! Cost bound: the tape holds O(T * (d + h + |m|)) nodes for a
//! length-T sequence (one per output element of each fused block;
//! the O(d^2 + h*d) work per step is tight loops inside the blocks,
//! not per-element nodes). Intended for tiny-model scale (dim <=
//! ~128 for training sequences). Inference (`step_stateful`,
//! `present`, `read`) is plain f32 with no tape, also factored.
//! Factored/fused evaluation changes only floating-point summation
//! order versus materializing effective matrices (f32 rounding
//! scale); gradients are the exact derivatives of the factored
//! computation, gated by the finite-difference tests.
//!
//! # Numerical safety
//!
//! Inputs must be finite and correctly sized (asserted, repo style).
//! For bounded inputs (|x| <= ~1e3) and the clamped memory state,
//! outputs are finite. `set_params_flat` / `from_bytes` reject
//! non-finite values fail-closed.
//!
//! Self-contained: std only, no `crate::` imports, so it compiles and
//! tests standalone until the coordinator wires it into `lib.rs`.

use std::ops::Range;

// ------------------------------------------------------------------ RNG

/// Deterministic RNG (splitmix64), same family as paradigms_memory.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn gauss(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
        let u2 = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

/// Seeded ternary base entry: hash(seed, block, index) -> {-1, 0, +1}.
/// Regenerable from the seed alone (Tier-2 style); never stored as
/// trainable params and never online-written.
fn trit(seed: u64, block: u64, index: usize) -> f32 {
    let mut z = seed
        ^ block.wrapping_mul(0xd6e8_feb8_6659_fd93)
        ^ (index as u64).wrapping_mul(0xa5a3_56bd_2f1c_9e37);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    match z % 3 {
        0 => -1.0,
        1 => 0.0,
        _ => 1.0,
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// ------------------------------------------------------------------ config

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitansMode {
    Mal,
    Mag,
    Mac,
}
impl TitansMode {
    pub fn label(self) -> &'static str {
        match self {
            TitansMode::Mal => "MAL",
            TitansMode::Mag => "MAG",
            TitansMode::Mac => "MAC",
        }
    }
    /// Accepts the label case-insensitively, ignoring surrounding space.
    pub fn from_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "MAL" => Some(TitansMode::Mal),
            "MAG" => Some(TitansMode::Mag),
            "MAC" => Some(TitansMode::Mac),
            _ => None,
        }
    }
    fn code(self) -> u8 {
        match self {
            TitansMode::Mal => 0,
            TitansMode::Mag => 1,
            TitansMode::Mac => 2,
        }
    }
    fn from_code(c: u8) -> Option<Self> {
        match c {
            0 => Some(TitansMode::Mal),
            1 => Some(TitansMode::Mag),
            2 => Some(TitansMode::Mac),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TitansConfig {
    pub dim: usize,
    pub mem_hidden: usize,
    pub rank: usize,
    pub persistent_tokens: usize,
    pub mode: TitansMode,
    /// Absolute surprise floor: writes with loss at or below this are
    /// skipped as already-memorized.
    pub surprise_threshold: f32,
    /// Relative surprise term: writes with loss at or below
    /// `gate_frac * surprise_ema` are skipped as predictable.
    pub gate_frac: f32,
    pub write_enabled: bool,
}
impl TitansConfig {
    pub fn new(dim: usize) -> Self {
        TitansConfig {
            dim,
            mem_hidden: (2 * dim).clamp(8, 256),
            rank: 4,
            persistent_tokens: 4,
            mode: TitansMode::Mal,
            surprise_threshold: 0.005,
            gate_frac: 0.3,
            write_enabled: true,
        }
    }
    pub fn validate(self) -> Result<(), String> {
        if !(1..=512).contains(&self.dim) {
            return Err(format!("titans dim {} out of 1..=512", self.dim));
        }
        if !(1..=512).contains(&self.mem_hidden) {
            return Err(format!(
                "titans mem_hidden {} out of 1..=512",
                self.mem_hidden
            ));
        }
        if !(1..=64).contains(&self.rank) {
            return Err(format!("titans rank {} out of 1..=64", self.rank));
        }
        if self.persistent_tokens > 64 {
            return Err(format!(
                "titans persistent_tokens {} > 64",
                self.persistent_tokens
            ));
        }
        // Upper bounds reject absurd gate values (e.g. a corrupt
        // checkpoint carrying 1e30): they would silently disable
        // every write forever, and `gate_frac * ema` could overflow
        // to an infinite threshold. 1e6 is already far beyond any
        // MSE-scale surprise these latents produce.
        if !self.surprise_threshold.is_finite()
            || !(0.0..=1.0e6).contains(&self.surprise_threshold)
        {
            return Err("titans surprise_threshold must be finite and in [0, 1e6]".into());
        }
        if !self.gate_frac.is_finite() || !(0.0..=1.0e6).contains(&self.gate_frac) {
            return Err("titans gate_frac must be finite and in [0, 1e6]".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TitansWriteReport {
    /// Associative MSE loss before the write (the surprise).
    pub surprise: f32,
    pub wrote: bool,
    pub eta: f32,
    pub alpha: f32,
    pub theta: f32,
}

// ------------------------------------------------------------- param layout

/// Flat parameter layout (checkpoint order, also `params_flat` order):
/// memory block first (`m`: a1, b1r, bias1, a2, b2r, bias2 — the
/// online-written params), then q/k/v projections + biases, gate
/// network, persistent tokens, MAG gate, MAC out projection. All
/// mode-specific params exist regardless of mode (unused-mode params
/// receive zero gradient), so checkpoints are mode-portable.
struct Layout {
    a1: Range<usize>,    // 2h x r
    b1r: Range<usize>,   // r x d
    bias1: Range<usize>, // 2h
    a2: Range<usize>,    // d x r
    b2r: Range<usize>,   // r x h
    bias2: Range<usize>, // d
    m: Range<usize>,     // whole memory block
    wq: Range<usize>,
    bq: Range<usize>,
    wk: Range<usize>,
    bk: Range<usize>,
    wv: Range<usize>,
    bv: Range<usize>,
    gate_w: Range<usize>,     // 3 x d
    gate_b: Range<usize>,     // 3
    persistent: Range<usize>, // p x d
    mag: Range<usize>,        // 3d: [a; b; c]
    mac_w: Range<usize>,      // d x 2d
    mac_b: Range<usize>,      // d
    total: usize,
}
fn layout(cfg: &TitansConfig) -> Layout {
    let (d, h, r, p) = (cfg.dim, cfg.mem_hidden, cfg.rank, cfg.persistent_tokens);
    let mut o = 0usize;
    let mut take = |n: usize| {
        let range = o..o + n;
        o += n;
        range
    };
    let a1 = take(2 * h * r);
    let b1r = take(r * d);
    let bias1 = take(2 * h);
    let a2 = take(d * r);
    let b2r = take(r * h);
    let bias2 = take(d);
    let m = 0..bias2.end;
    let wq = take(d * d);
    let bq = take(d);
    let wk = take(d * d);
    let bk = take(d);
    let wv = take(d * d);
    let bv = take(d);
    let gate_w = take(3 * d);
    let gate_b = take(3);
    let persistent = take(p * d);
    let mag = take(3 * d);
    let mac_w = take(d * 2 * d);
    let mac_b = take(d);
    Layout {
        a1,
        b1r,
        bias1,
        a2,
        b2r,
        bias2,
        m,
        wq,
        bq,
        wk,
        bk,
        wv,
        bv,
        gate_w,
        gate_b,
        persistent,
        mag,
        mac_w,
        total: mac_b.end,
        mac_b,
    }
}

fn base_matrices(seed: u64, cfg: &TitansConfig) -> (Vec<f32>, Vec<f32>) {
    let (d, h) = (cfg.dim, cfg.mem_hidden);
    let s1 = 1.0 / (d as f32).sqrt();
    let s2 = 1.0 / (h as f32).sqrt();
    let base1 = (0..2 * h * d).map(|i| trit(seed, 1, i) * s1).collect();
    let base2 = (0..d * h).map(|i| trit(seed, 2, i) * s2).collect();
    (base1, base2)
}

// ------------------------------------------------- scalar ops (f32 / tape)

/// The step computation is written once, generic over this trait:
/// plain `f32` for inference, tape variables for exact backward.
///
/// The vector primitives are the performance-critical part. On the
/// tape each one is a single fused block (one output node per output
/// element, with the block's backward applying the exact Jacobian of
/// the whole linear/elementwise map in tight loops) instead of one
/// scalar Mul/Add node per matrix element. The low-rank memory
/// weights are always applied in factored form,
/// `(base + A*B) x = base*x + A*(B*x)`, never materialized. This
/// changes only floating-point summation order versus materializing
/// the effective matrix (differences at f32 rounding scale); the
/// finite-difference gradient tests are the gate.
trait Ops {
    type V: Copy;
    /// Handle for a constant matrix registered once (seeded base).
    type Const: Copy;
    fn register_const(&mut self, w: &[f32]) -> Self::Const;
    fn sigmoid(&mut self, a: Self::V) -> Self::V;
    fn scale(&mut self, a: Self::V, s: f32) -> Self::V;
    fn one_minus(&mut self, a: Self::V) -> Self::V;
    fn value(&self, a: Self::V) -> f32;
    /// `W x + bias`, W is rows x cols.
    fn matvec(
        &mut self,
        w: &[Self::V],
        rows: usize,
        cols: usize,
        x: &[Self::V],
        bias: Option<&[Self::V]>,
    ) -> Vec<Self::V>;
    /// `W^T x`, W is rows x cols, x has rows entries, result cols.
    fn matvec_t(&mut self, w: &[Self::V], rows: usize, cols: usize, x: &[Self::V]) -> Vec<Self::V>;
    /// Constant-matrix `W x + bias` (seeded ternary base).
    fn matvec_const(
        &mut self,
        handle: Self::Const,
        w: &[f32],
        rows: usize,
        cols: usize,
        x: &[Self::V],
        bias: Option<&[Self::V]>,
    ) -> Vec<Self::V>;
    /// Constant-matrix `W^T x`.
    fn matvec_const_t(
        &mut self,
        handle: Self::Const,
        w: &[f32],
        rows: usize,
        cols: usize,
        x: &[Self::V],
    ) -> Vec<Self::V>;
    /// Outer product `a_i * b_j`, row-major len(a) x len(b).
    fn outer(&mut self, a: &[Self::V], b: &[Self::V]) -> Vec<Self::V>;
    /// `a + b (+ c)` elementwise.
    fn add_vec(&mut self, a: &[Self::V], b: &[Self::V], c: Option<&[Self::V]>) -> Vec<Self::V>;
    /// `s * a` elementwise, constant s.
    fn scale_vec(&mut self, a: &[Self::V], s: f32) -> Vec<Self::V>;
    /// `s * (a - b)` elementwise, constant s.
    fn sub_scale_vec(&mut self, a: &[Self::V], b: &[Self::V], s: f32) -> Vec<Self::V>;
    /// SwiGLU hidden: `silu(g) * u` elementwise.
    fn silu_mul_vec(&mut self, g: &[Self::V], u: &[Self::V]) -> Vec<Self::V>;
    /// Derivative expression of the SwiGLU hidden w.r.t. its inputs,
    /// as a function of upstream `dhid`: returns
    /// `[dhid*u*silu'(g); dhid*silu(g)]` (length 2*len). The tape
    /// differentiates through this expression exactly (meta-gradient).
    fn silu_grad_vec(&mut self, dhid: &[Self::V], g: &[Self::V], u: &[Self::V]) -> Vec<Self::V>;
    fn softmax(&mut self, scores: &[Self::V]) -> Vec<Self::V>;
    /// MAG combine: `g = sigmoid(a*x + b*y + c)`, `g*y + (1-g)*x`.
    fn mag_vec(
        &mut self,
        a: &[Self::V],
        b: &[Self::V],
        c: &[Self::V],
        x: &[Self::V],
        y: &[Self::V],
    ) -> Vec<Self::V>;
    /// Online write update over the whole memory block:
    /// `s' = clamp(eta*s - theta*g, -1, 1)`,
    /// `m' = clamp(keep*m + s', -4, 4)`. Returns `(s', m')`.
    fn mem_update(
        &mut self,
        eta: Self::V,
        theta: Self::V,
        keep: Self::V,
        s: &[Self::V],
        m: &[Self::V],
        g: &[Self::V],
    ) -> (Vec<Self::V>, Vec<Self::V>);
}

fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    // Chunk-unrolled inner loop (debug builds do not unroll or
    // inline iterators); accumulation order is unchanged.
    let mut out = vec![0.0f32; rows];
    let mut i = 0;
    while i < rows {
        let row = &w[i * cols..(i + 1) * cols];
        let mut acc = 0.0f32;
        let mut j = 0;
        while j + 8 <= cols {
            let wa: &[f32; 8] = row[j..j + 8].try_into().unwrap();
            let xa: &[f32; 8] = x[j..j + 8].try_into().unwrap();
            acc += wa[0] * xa[0];
            acc += wa[1] * xa[1];
            acc += wa[2] * xa[2];
            acc += wa[3] * xa[3];
            acc += wa[4] * xa[4];
            acc += wa[5] * xa[5];
            acc += wa[6] * xa[6];
            acc += wa[7] * xa[7];
            j += 8;
        }
        while j < cols {
            acc += row[j] * x[j];
            j += 1;
        }
        if let Some(b) = bias {
            acc += b[i];
        }
        out[i] = acc;
        i += 1;
    }
    out
}

fn matvec_t_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; cols];
    let mut i = 0;
    while i < rows {
        let row = &w[i * cols..(i + 1) * cols];
        let xi = x[i];
        let mut j = 0;
        while j + 8 <= cols {
            let wa: &[f32; 8] = row[j..j + 8].try_into().unwrap();
            out[j] += wa[0] * xi;
            out[j + 1] += wa[1] * xi;
            out[j + 2] += wa[2] * xi;
            out[j + 3] += wa[3] * xi;
            out[j + 4] += wa[4] * xi;
            out[j + 5] += wa[5] * xi;
            out[j + 6] += wa[6] * xi;
            out[j + 7] += wa[7] * xi;
            j += 8;
        }
        while j < cols {
            out[j] += row[j] * xi;
            j += 1;
        }
        i += 1;
    }
    out
}

struct Plain;
impl Ops for Plain {
    type V = f32;
    type Const = u32; // dummy handle; Plain reads the slice directly
    fn register_const(&mut self, _w: &[f32]) -> u32 {
        0
    }
    fn sigmoid(&mut self, a: f32) -> f32 {
        sigmoid(a)
    }
    fn scale(&mut self, a: f32, s: f32) -> f32 {
        a * s
    }
    fn one_minus(&mut self, a: f32) -> f32 {
        1.0 - a
    }
    fn value(&self, a: f32) -> f32 {
        a
    }
    fn matvec(
        &mut self,
        w: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        matvec_f32(w, rows, cols, x, bias)
    }
    fn matvec_t(&mut self, w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        matvec_t_f32(w, rows, cols, x)
    }
    fn matvec_const(
        &mut self,
        _h: u32,
        w: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        matvec_f32(w, rows, cols, x, bias)
    }
    fn matvec_const_t(
        &mut self,
        _h: u32,
        w: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Vec<f32> {
        matvec_t_f32(w, rows, cols, x)
    }
    fn outer(&mut self, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len() * b.len()];
        let mut i = 0;
        while i < a.len() {
            let mut j = 0;
            while j < b.len() {
                out[i * b.len() + j] = a[i] * b[j];
                j += 1;
            }
            i += 1;
        }
        out
    }
    fn add_vec(&mut self, a: &[f32], b: &[f32], c: Option<&[f32]>) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            let mut v = a[i] + b[i];
            if let Some(c) = c {
                v += c[i];
            }
            out[i] = v;
            i += 1;
        }
        out
    }
    fn scale_vec(&mut self, a: &[f32], s: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out[i] = a[i] * s;
            i += 1;
        }
        out
    }
    fn sub_scale_vec(&mut self, a: &[f32], b: &[f32], s: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out[i] = (a[i] - b[i]) * s;
            i += 1;
        }
        out
    }
    fn silu_mul_vec(&mut self, g: &[f32], u: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; g.len()];
        let mut i = 0;
        while i < g.len() {
            out[i] = g[i] * sigmoid(g[i]) * u[i];
            i += 1;
        }
        out
    }
    fn silu_grad_vec(&mut self, dhid: &[f32], g: &[f32], u: &[f32]) -> Vec<f32> {
        let n = g.len();
        let mut out = vec![0.0f32; 2 * n];
        let mut i = 0;
        while i < n {
            let s = sigmoid(g[i]);
            // silu'(g) = s * (1 + g * (1 - s))
            out[i] = dhid[i] * u[i] * (s * (1.0 + g[i] * (1.0 - s)));
            out[n + i] = dhid[i] * (g[i] * s);
            i += 1;
        }
        out
    }
    fn softmax(&mut self, scores: &[f32]) -> Vec<f32> {
        let mut mx = f32::MIN;
        let mut i = 0;
        while i < scores.len() {
            if scores[i] > mx {
                mx = scores[i];
            }
            i += 1;
        }
        let mut out = vec![0.0f32; scores.len()];
        let mut z = 0.0f32;
        i = 0;
        while i < scores.len() {
            out[i] = (scores[i] - mx).exp();
            z += out[i];
            i += 1;
        }
        let inv_z = 1.0 / z;
        i = 0;
        while i < scores.len() {
            out[i] *= inv_z;
            i += 1;
        }
        out
    }
    fn mag_vec(&mut self, a: &[f32], b: &[f32], c: &[f32], x: &[f32], y: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        let mut i = 0;
        while i < x.len() {
            let g = sigmoid(a[i] * x[i] + b[i] * y[i] + c[i]);
            out[i] = g * y[i] + (1.0 - g) * x[i];
            i += 1;
        }
        out
    }
    fn mem_update(
        &mut self,
        eta: f32,
        theta: f32,
        keep: f32,
        s: &[f32],
        m: &[f32],
        g: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut new_s = vec![0.0f32; s.len()];
        let mut new_m = vec![0.0f32; m.len()];
        let mut i = 0;
        while i < s.len() {
            let s_new = (eta * s[i] - theta * g[i]).clamp(-1.0, 1.0);
            new_s[i] = s_new;
            new_m[i] = (keep * m[i] + s_new).clamp(-4.0, 4.0);
            i += 1;
        }
        (new_s, new_m)
    }
}

// ------------------------------------------------------------- fused tape
//
// One node per scalar value; values live in a parallel `vals` vec so
// a consecutive range of variables is a contiguous f32 slice. A fused
// block's outputs are consecutive nodes; the reverse sweep applies
// the block Jacobian when it reaches the block's last output node
// (every consumer was created after the whole block, so all output
// gradients are final by then). Block inputs are stored as the start
// index of a consecutive variable range: every vector the mechanism
// builds (params slice, block outputs, inputs) already is one, and
// `ensure_consecutive` materializes identity Copy nodes for the few
// assembled vectors that are not (the inner-gradient vector).
// Constant data (registered base matrices, stored sigmoid values,
// scalar coefficients) lives in `const_pool`.

const NO_INPUT: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    MatVec,       // inp: W, x, bias?
    MatVecT,      // inp: W, x
    MatVecConst,  // const_pool: W; inp: -, x, bias?
    MatVecConstT, // const_pool: W; inp: -, x
    Outer,        // inp: a, b
    AddVec,       // inp: a, b, c?
    ScaleVec,     // inp: a; const_pool: [s]
    SubScaleVec,  // inp: a, b; const_pool: [s]
    SiluMulVec,   // inp: g, u; const_pool: sigmoid(g)
    SiluGradVec,  // inp: dhid, g, u; const_pool: sigmoid(g)
    Softmax,      // inp: scores
    MagVec,       // inp: a, b, c, x, y; const_pool: gate g
    MemUpdate,    // inp: s, m, g, eta, theta, keep (scalars last three)
}

#[derive(Clone, Copy)]
struct Block {
    kind: BlockKind,
    rows: u32,
    cols: u32,
    out_start: u32,
    out_len: u32,
    inp: [u32; 6],
    const_off: u32,
}

#[derive(Clone, Copy)]
enum Op {
    Input,
    Const,
    Copy,
    Sigmoid,
    Scale(f32),
    OneMinus,
    Fused(u32),
}

#[derive(Clone, Copy)]
struct Node {
    op: Op,
    a: u32,
}

struct Tape {
    nodes: Vec<Node>,
    vals: Vec<f32>,
    blocks: Vec<Block>,
    const_pool: Vec<f32>,
}

impl Tape {
    fn with_capacity(nodes: usize, blocks: usize, consts: usize) -> Self {
        Tape {
            nodes: Vec::with_capacity(nodes),
            vals: Vec::with_capacity(nodes),
            blocks: Vec::with_capacity(blocks),
            const_pool: Vec::with_capacity(consts),
        }
    }
    fn input(&mut self, val: f32) -> usize {
        self.nodes.push(Node {
            op: Op::Input,
            a: 0,
        });
        self.vals.push(val);
        self.nodes.len() - 1
    }
    fn constant(&mut self, val: f32) -> usize {
        self.nodes.push(Node {
            op: Op::Const,
            a: 0,
        });
        self.vals.push(val);
        self.nodes.len() - 1
    }
    fn push_scalar(&mut self, op: Op, a: usize, val: f32) -> usize {
        self.nodes.push(Node { op, a: a as u32 });
        self.vals.push(val);
        self.nodes.len() - 1
    }
    /// Start index of `vars` as a consecutive range, inserting
    /// identity Copy nodes (gradient flows through them) if the
    /// assembled vector is not already consecutive.
    fn ensure_consecutive(&mut self, vars: &[usize]) -> u32 {
        if vars.is_empty() {
            return NO_INPUT;
        }
        let base = vars[0];
        let mut i = 1;
        let mut consecutive = true;
        while i < vars.len() {
            if vars[i] != base + i {
                consecutive = false;
                break;
            }
            i += 1;
        }
        if consecutive {
            return base as u32;
        }
        let start = self.nodes.len();
        let mut j = 0;
        while j < vars.len() {
            let v = vars[j];
            let val = self.vals[v];
            self.nodes.push(Node {
                op: Op::Copy,
                a: v as u32,
            });
            self.vals.push(val);
            j += 1;
        }
        start as u32
    }
    fn emit_block(
        &mut self,
        kind: BlockKind,
        rows: usize,
        cols: usize,
        inp: [u32; 6],
        const_off: u32,
        out_vals: Vec<f32>,
    ) -> Vec<usize> {
        assert!(!out_vals.is_empty(), "titans fused block with no outputs");
        let block_id = self.blocks.len() as u32;
        let out_start = self.nodes.len();
        self.blocks.push(Block {
            kind,
            rows: rows as u32,
            cols: cols as u32,
            out_start: out_start as u32,
            out_len: out_vals.len() as u32,
            inp,
            const_off,
        });
        self.nodes.resize(
            out_start + out_vals.len(),
            Node {
                op: Op::Fused(block_id),
                a: 0,
            },
        );
        self.vals.extend_from_slice(&out_vals);
        let mut out = vec![0usize; out_vals.len()];
        let mut i = 0;
        while i < out_vals.len() {
            out[i] = out_start + i;
            i += 1;
        }
        out
    }
    fn pool_consts(&mut self, vals: &[f32]) -> u32 {
        let off = self.const_pool.len() as u32;
        self.const_pool.extend_from_slice(vals);
        off
    }

    /// Reverse-mode sweep seeded with `d_outputs` at `outputs`
    /// (gradient of `sum_t d_outputs[t] . out[t]`), no loss node.
    fn backward_seeded(&self, outputs: &[Vec<usize>], d_outputs: &[Vec<f32>]) -> Vec<f32> {
        let mut grads = vec![0f32; self.nodes.len()];
        let mut t = 0;
        while t < outputs.len() {
            let mut i = 0;
            while i < outputs[t].len() {
                grads[outputs[t][i]] += d_outputs[t][i];
                i += 1;
            }
            t += 1;
        }
        let mut scratch: Vec<f32> = Vec::new();
        let mut scratch2: Vec<f32> = Vec::new();
        let mut i = self.nodes.len();
        while i > 0 {
            i -= 1;
            let node = self.nodes[i];
            match node.op {
                Op::Fused(id) => {
                    let block = self.blocks[id as usize];
                    if i == (block.out_start + block.out_len - 1) as usize {
                        self.backward_block(&block, &mut grads, &mut scratch, &mut scratch2);
                    }
                }
                Op::Input | Op::Const => {}
                Op::Copy => {
                    let g = grads[i];
                    if g != 0.0 {
                        grads[node.a as usize] += g;
                    }
                }
                Op::Sigmoid => {
                    let g = grads[i];
                    if g != 0.0 {
                        let v = self.vals[i];
                        grads[node.a as usize] += g * v * (1.0 - v);
                    }
                }
                Op::Scale(s) => {
                    let g = grads[i];
                    if g != 0.0 {
                        grads[node.a as usize] += g * s;
                    }
                }
                Op::OneMinus => {
                    let g = grads[i];
                    if g != 0.0 {
                        grads[node.a as usize] -= g;
                    }
                }
            }
        }
        grads
    }

    /// Apply one fused block's exact Jacobian. `scratch` holds a copy
    /// of the block's output gradients; `scratch2` is a reusable
    /// accumulator. Input ranges are all below the output range, so
    /// accumulated input gradients are still swept later.
    fn backward_block(
        &self,
        block: &Block,
        grads: &mut [f32],
        scratch: &mut Vec<f32>,
        scratch2: &mut Vec<f32>,
    ) {
        let out_start = block.out_start as usize;
        let out_len = block.out_len as usize;
        scratch.clear();
        scratch.extend_from_slice(&grads[out_start..out_start + out_len]);
        let g_out: &[f32] = scratch;
        let rows = block.rows as usize;
        let cols = block.cols as usize;
        let a = block.inp[0] as usize;
        let b = block.inp[1] as usize;
        match block.kind {
            BlockKind::MatVec | BlockKind::MatVecConst => {
                let w_vals: &[f32] = if block.kind == BlockKind::MatVec {
                    &self.vals[a..a + rows * cols]
                } else {
                    let off = block.const_off as usize;
                    &self.const_pool[off..off + rows * cols]
                };
                let x_vals = &self.vals[b..b + cols];
                scratch2.clear();
                scratch2.resize(cols, 0.0);
                let mut i = 0;
                while i < rows {
                    let g = g_out[i];
                    if g != 0.0 {
                        let w_row = &w_vals[i * cols..(i + 1) * cols];
                        let mut j = 0;
                        if block.kind == BlockKind::MatVec {
                            let g_row = &mut grads[a + i * cols..a + (i + 1) * cols];
                            while j + 8 <= cols {
                                let wa: &[f32; 8] = w_row[j..j + 8].try_into().unwrap();
                                let xa: &[f32; 8] = x_vals[j..j + 8].try_into().unwrap();
                                g_row[j] += g * xa[0];
                                g_row[j + 1] += g * xa[1];
                                g_row[j + 2] += g * xa[2];
                                g_row[j + 3] += g * xa[3];
                                g_row[j + 4] += g * xa[4];
                                g_row[j + 5] += g * xa[5];
                                g_row[j + 6] += g * xa[6];
                                g_row[j + 7] += g * xa[7];
                                scratch2[j] += g * wa[0];
                                scratch2[j + 1] += g * wa[1];
                                scratch2[j + 2] += g * wa[2];
                                scratch2[j + 3] += g * wa[3];
                                scratch2[j + 4] += g * wa[4];
                                scratch2[j + 5] += g * wa[5];
                                scratch2[j + 6] += g * wa[6];
                                scratch2[j + 7] += g * wa[7];
                                j += 8;
                            }
                            while j < cols {
                                g_row[j] += g * x_vals[j];
                                scratch2[j] += g * w_row[j];
                                j += 1;
                            }
                        } else {
                            while j + 8 <= cols {
                                let wa: &[f32; 8] = w_row[j..j + 8].try_into().unwrap();
                                scratch2[j] += g * wa[0];
                                scratch2[j + 1] += g * wa[1];
                                scratch2[j + 2] += g * wa[2];
                                scratch2[j + 3] += g * wa[3];
                                scratch2[j + 4] += g * wa[4];
                                scratch2[j + 5] += g * wa[5];
                                scratch2[j + 6] += g * wa[6];
                                scratch2[j + 7] += g * wa[7];
                                j += 8;
                            }
                            while j < cols {
                                scratch2[j] += g * w_row[j];
                                j += 1;
                            }
                        }
                        if block.inp[2] != NO_INPUT {
                            grads[block.inp[2] as usize + i] += g;
                        }
                    }
                    i += 1;
                }
                let mut j = 0;
                while j < cols {
                    grads[b + j] += scratch2[j];
                    j += 1;
                }
            }
            BlockKind::MatVecT | BlockKind::MatVecConstT => {
                let w_vals: &[f32] = if block.kind == BlockKind::MatVecT {
                    &self.vals[a..a + rows * cols]
                } else {
                    let off = block.const_off as usize;
                    &self.const_pool[off..off + rows * cols]
                };
                let x_vals = &self.vals[b..b + rows];
                let mut i = 0;
                while i < rows {
                    let w_row = &w_vals[i * cols..(i + 1) * cols];
                    let xi = x_vals[i];
                    let mut gx = 0.0f32;
                    let mut j = 0;
                    if block.kind == BlockKind::MatVecT {
                        let g_row = &mut grads[a + i * cols..a + (i + 1) * cols];
                        while j + 8 <= cols {
                            let wa: &[f32; 8] = w_row[j..j + 8].try_into().unwrap();
                            let ga: &[f32; 8] = g_out[j..j + 8].try_into().unwrap();
                            g_row[j] += ga[0] * xi;
                            g_row[j + 1] += ga[1] * xi;
                            g_row[j + 2] += ga[2] * xi;
                            g_row[j + 3] += ga[3] * xi;
                            g_row[j + 4] += ga[4] * xi;
                            g_row[j + 5] += ga[5] * xi;
                            g_row[j + 6] += ga[6] * xi;
                            g_row[j + 7] += ga[7] * xi;
                            gx += wa[0] * ga[0];
                            gx += wa[1] * ga[1];
                            gx += wa[2] * ga[2];
                            gx += wa[3] * ga[3];
                            gx += wa[4] * ga[4];
                            gx += wa[5] * ga[5];
                            gx += wa[6] * ga[6];
                            gx += wa[7] * ga[7];
                            j += 8;
                        }
                        while j < cols {
                            g_row[j] += g_out[j] * xi;
                            gx += w_row[j] * g_out[j];
                            j += 1;
                        }
                    } else {
                        while j + 8 <= cols {
                            let wa: &[f32; 8] = w_row[j..j + 8].try_into().unwrap();
                            let ga: &[f32; 8] = g_out[j..j + 8].try_into().unwrap();
                            gx += wa[0] * ga[0];
                            gx += wa[1] * ga[1];
                            gx += wa[2] * ga[2];
                            gx += wa[3] * ga[3];
                            gx += wa[4] * ga[4];
                            gx += wa[5] * ga[5];
                            gx += wa[6] * ga[6];
                            gx += wa[7] * ga[7];
                            j += 8;
                        }
                        while j < cols {
                            gx += w_row[j] * g_out[j];
                            j += 1;
                        }
                    }
                    grads[b + i] += gx;
                    i += 1;
                }
            }
            BlockKind::Outer => {
                let a_vals = &self.vals[a..a + rows];
                let b_vals = &self.vals[b..b + cols];
                scratch2.clear();
                scratch2.resize(cols, 0.0);
                let mut i = 0;
                while i < rows {
                    let mut ga = 0.0f32;
                    let mut j = 0;
                    while j < cols {
                        let g = g_out[i * cols + j];
                        ga += g * b_vals[j];
                        scratch2[j] += g * a_vals[i];
                        j += 1;
                    }
                    grads[a + i] += ga;
                    i += 1;
                }
                let mut j = 0;
                while j < cols {
                    grads[b + j] += scratch2[j];
                    j += 1;
                }
            }
            BlockKind::AddVec => {
                let mut i = 0;
                while i < rows {
                    let g = g_out[i];
                    grads[a + i] += g;
                    grads[b + i] += g;
                    if block.inp[2] != NO_INPUT {
                        grads[block.inp[2] as usize + i] += g;
                    }
                    i += 1;
                }
            }
            BlockKind::ScaleVec => {
                let s = self.const_pool[block.const_off as usize];
                let mut i = 0;
                while i < rows {
                    grads[a + i] += g_out[i] * s;
                    i += 1;
                }
            }
            BlockKind::SubScaleVec => {
                let s = self.const_pool[block.const_off as usize];
                let mut i = 0;
                while i < rows {
                    let g = g_out[i] * s;
                    grads[a + i] += g;
                    grads[b + i] -= g;
                    i += 1;
                }
            }
            BlockKind::SiluMulVec => {
                let g_vals = &self.vals[a..a + rows];
                let u_vals = &self.vals[b..b + rows];
                let off = block.const_off as usize;
                let s_vals = &self.const_pool[off..off + rows];
                let mut i = 0;
                while i < rows {
                    let g = g_out[i];
                    let s = s_vals[i];
                    // d/dg silu(g)*u = u * s * (1 + g*(1-s)); d/du = silu(g)
                    grads[a + i] += g * u_vals[i] * (s * (1.0 + g_vals[i] * (1.0 - s)));
                    grads[b + i] += g * (g_vals[i] * s);
                    i += 1;
                }
            }
            BlockKind::SiluGradVec => {
                // Outputs A = dhid*u*silu'(g), B = dhid*silu(g).
                let c = block.inp[2] as usize;
                let dhid_vals = &self.vals[a..a + rows];
                let g_vals = &self.vals[b..b + rows];
                let u_vals = &self.vals[c..c + rows];
                let off = block.const_off as usize;
                let s_vals = &self.const_pool[off..off + rows];
                let mut i = 0;
                while i < rows {
                    let ga = g_out[i];
                    let gb = g_out[rows + i];
                    let s = s_vals[i];
                    let gv = g_vals[i];
                    let dsilu = s * (1.0 + gv * (1.0 - s));
                    // silu''(g) = s*(1-s)*(2 + g*(1-2s))
                    let d2silu = s * (1.0 - s) * (2.0 + gv * (1.0 - 2.0 * s));
                    grads[a + i] += ga * u_vals[i] * dsilu + gb * (gv * s);
                    grads[b + i] +=
                        ga * dhid_vals[i] * u_vals[i] * d2silu + gb * dhid_vals[i] * dsilu;
                    grads[c + i] += ga * dhid_vals[i] * dsilu;
                    i += 1;
                }
            }
            BlockKind::Softmax => {
                let w_vals = &self.vals[out_start..out_start + rows];
                let mut dot = 0.0f32;
                let mut i = 0;
                while i < rows {
                    dot += g_out[i] * w_vals[i];
                    i += 1;
                }
                i = 0;
                while i < rows {
                    grads[a + i] += w_vals[i] * (g_out[i] - dot);
                    i += 1;
                }
            }
            BlockKind::MagVec => {
                let c = block.inp[2] as usize;
                let x = block.inp[3] as usize;
                let y = block.inp[4] as usize;
                let a_vals = &self.vals[a..a + rows];
                let b_vals = &self.vals[b..b + rows];
                let x_vals = &self.vals[x..x + rows];
                let y_vals = &self.vals[y..y + rows];
                let off = block.const_off as usize;
                let gate = &self.const_pool[off..off + rows];
                let mut i = 0;
                while i < rows {
                    let g = g_out[i];
                    let gv = gate[i];
                    // out = gv*y + (1-gv)*x, gv = sigmoid(a*x + b*y + c)
                    let dz = g * (y_vals[i] - x_vals[i]) * gv * (1.0 - gv);
                    grads[a + i] += dz * x_vals[i];
                    grads[b + i] += dz * y_vals[i];
                    grads[c + i] += dz;
                    grads[x + i] += g * (1.0 - gv) + dz * a_vals[i];
                    grads[y + i] += g * gv + dz * b_vals[i];
                    i += 1;
                }
            }
            BlockKind::MemUpdate => {
                let c = block.inp[2] as usize;
                let eta = self.vals[block.inp[3] as usize];
                let theta = self.vals[block.inp[4] as usize];
                let keep = self.vals[block.inp[5] as usize];
                let s_vals = &self.vals[a..a + rows];
                let m_vals = &self.vals[b..b + rows];
                let g_vals = &self.vals[c..c + rows];
                let s_new_vals = &self.vals[out_start..out_start + rows];
                let mut d_eta = 0.0f32;
                let mut d_theta = 0.0f32;
                let mut d_keep = 0.0f32;
                let mut i = 0;
                while i < rows {
                    // m' = clamp(keep*m + s', -4, 4); clamp subgradient
                    // is 1 strictly inside, 0 at/outside (as before).
                    let m_raw = keep * m_vals[i] + s_new_vals[i];
                    let dm = if m_raw > -4.0 && m_raw < 4.0 {
                        g_out[rows + i]
                    } else {
                        0.0
                    };
                    d_keep += dm * m_vals[i];
                    grads[b + i] += dm * keep;
                    // s' = clamp(eta*s - theta*g, -1, 1)
                    let s_raw = eta * s_vals[i] - theta * g_vals[i];
                    let ds = if s_raw > -1.0 && s_raw < 1.0 {
                        g_out[i] + dm
                    } else {
                        0.0
                    };
                    d_eta += ds * s_vals[i];
                    grads[a + i] += ds * eta;
                    d_theta -= ds * g_vals[i];
                    grads[c + i] -= ds * theta;
                    i += 1;
                }
                grads[block.inp[3] as usize] += d_eta;
                grads[block.inp[4] as usize] += d_theta;
                grads[block.inp[5] as usize] += d_keep;
            }
        }
    }
}

impl Ops for Tape {
    type V = usize;
    type Const = u32;
    fn register_const(&mut self, w: &[f32]) -> u32 {
        self.pool_consts(w)
    }
    fn sigmoid(&mut self, a: usize) -> usize {
        let v = sigmoid(self.vals[a]);
        self.push_scalar(Op::Sigmoid, a, v)
    }
    fn scale(&mut self, a: usize, s: f32) -> usize {
        let v = self.vals[a] * s;
        self.push_scalar(Op::Scale(s), a, v)
    }
    fn one_minus(&mut self, a: usize) -> usize {
        let v = 1.0 - self.vals[a];
        self.push_scalar(Op::OneMinus, a, v)
    }
    fn value(&self, a: usize) -> f32 {
        self.vals[a]
    }
    fn matvec(
        &mut self,
        w: &[usize],
        rows: usize,
        cols: usize,
        x: &[usize],
        bias: Option<&[usize]>,
    ) -> Vec<usize> {
        let w_start = self.ensure_consecutive(w);
        let x_start = self.ensure_consecutive(x);
        let bias_start = match bias {
            Some(bias) => self.ensure_consecutive(bias),
            None => NO_INPUT,
        };
        let w_vals = &self.vals[w_start as usize..w_start as usize + rows * cols];
        let x_vals = &self.vals[x_start as usize..x_start as usize + cols];
        let bias_vals: Option<&[f32]> = if bias_start == NO_INPUT {
            None
        } else {
            Some(&self.vals[bias_start as usize..bias_start as usize + rows])
        };
        let out_vals = matvec_f32(w_vals, rows, cols, x_vals, bias_vals);
        self.emit_block(
            BlockKind::MatVec,
            rows,
            cols,
            [w_start, x_start, bias_start, NO_INPUT, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn matvec_t(&mut self, w: &[usize], rows: usize, cols: usize, x: &[usize]) -> Vec<usize> {
        let w_start = self.ensure_consecutive(w);
        let x_start = self.ensure_consecutive(x);
        let w_vals = &self.vals[w_start as usize..w_start as usize + rows * cols];
        let x_vals = &self.vals[x_start as usize..x_start as usize + rows];
        let out_vals = matvec_t_f32(w_vals, rows, cols, x_vals);
        self.emit_block(
            BlockKind::MatVecT,
            rows,
            cols,
            [w_start, x_start, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn matvec_const(
        &mut self,
        handle: u32,
        _w: &[f32],
        rows: usize,
        cols: usize,
        x: &[usize],
        bias: Option<&[usize]>,
    ) -> Vec<usize> {
        let x_start = self.ensure_consecutive(x);
        let bias_start = match bias {
            Some(bias) => self.ensure_consecutive(bias),
            None => NO_INPUT,
        };
        let w_vals = &self.const_pool[handle as usize..handle as usize + rows * cols];
        let x_vals = &self.vals[x_start as usize..x_start as usize + cols];
        let bias_vals: Option<&[f32]> = if bias_start == NO_INPUT {
            None
        } else {
            Some(&self.vals[bias_start as usize..bias_start as usize + rows])
        };
        let out_vals = matvec_f32(w_vals, rows, cols, x_vals, bias_vals);
        self.emit_block(
            BlockKind::MatVecConst,
            rows,
            cols,
            [NO_INPUT, x_start, bias_start, NO_INPUT, NO_INPUT, NO_INPUT],
            handle,
            out_vals,
        )
    }
    fn matvec_const_t(
        &mut self,
        handle: u32,
        _w: &[f32],
        rows: usize,
        cols: usize,
        x: &[usize],
    ) -> Vec<usize> {
        let x_start = self.ensure_consecutive(x);
        let w_vals = &self.const_pool[handle as usize..handle as usize + rows * cols];
        let x_vals = &self.vals[x_start as usize..x_start as usize + rows];
        let out_vals = matvec_t_f32(w_vals, rows, cols, x_vals);
        self.emit_block(
            BlockKind::MatVecConstT,
            rows,
            cols,
            [NO_INPUT, x_start, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT],
            handle,
            out_vals,
        )
    }
    fn outer(&mut self, a: &[usize], b: &[usize]) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let b_start = self.ensure_consecutive(b);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let b_vals = &self.vals[b_start as usize..b_start as usize + b.len()];
        let mut out_vals = vec![0.0f32; a.len() * b.len()];
        let mut i = 0;
        while i < a.len() {
            let mut j = 0;
            while j < b.len() {
                out_vals[i * b.len() + j] = a_vals[i] * b_vals[j];
                j += 1;
            }
            i += 1;
        }
        self.emit_block(
            BlockKind::Outer,
            a.len(),
            b.len(),
            [a_start, b_start, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn add_vec(&mut self, a: &[usize], b: &[usize], c: Option<&[usize]>) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let b_start = self.ensure_consecutive(b);
        let c_start = match c {
            Some(c) => self.ensure_consecutive(c),
            None => NO_INPUT,
        };
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let b_vals = &self.vals[b_start as usize..b_start as usize + b.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            let mut v = a_vals[i] + b_vals[i];
            if c_start != NO_INPUT {
                v += self.vals[c_start as usize + i];
            }
            out_vals[i] = v;
            i += 1;
        }
        self.emit_block(
            BlockKind::AddVec,
            a.len(),
            1,
            [a_start, b_start, c_start, NO_INPUT, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn scale_vec(&mut self, a: &[usize], s: f32) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = a_vals[i] * s;
            i += 1;
        }
        let const_off = self.pool_consts(&[s]);
        self.emit_block(
            BlockKind::ScaleVec,
            a.len(),
            1,
            [a_start, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT],
            const_off,
            out_vals,
        )
    }
    fn sub_scale_vec(&mut self, a: &[usize], b: &[usize], s: f32) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let b_start = self.ensure_consecutive(b);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let b_vals = &self.vals[b_start as usize..b_start as usize + b.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = (a_vals[i] - b_vals[i]) * s;
            i += 1;
        }
        let const_off = self.pool_consts(&[s]);
        self.emit_block(
            BlockKind::SubScaleVec,
            a.len(),
            1,
            [a_start, b_start, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT],
            const_off,
            out_vals,
        )
    }
    fn silu_mul_vec(&mut self, g: &[usize], u: &[usize]) -> Vec<usize> {
        let g_start = self.ensure_consecutive(g);
        let u_start = self.ensure_consecutive(u);
        let g_vals = &self.vals[g_start as usize..g_start as usize + g.len()];
        let u_vals = &self.vals[u_start as usize..u_start as usize + u.len()];
        let mut out_vals = vec![0.0f32; g.len()];
        let mut s_vals = vec![0.0f32; g.len()];
        let mut i = 0;
        while i < g.len() {
            let s = sigmoid(g_vals[i]);
            s_vals[i] = s;
            out_vals[i] = g_vals[i] * s * u_vals[i];
            i += 1;
        }
        let const_off = self.pool_consts(&s_vals);
        self.emit_block(
            BlockKind::SiluMulVec,
            g.len(),
            1,
            [g_start, u_start, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT],
            const_off,
            out_vals,
        )
    }
    fn silu_grad_vec(&mut self, dhid: &[usize], g: &[usize], u: &[usize]) -> Vec<usize> {
        let dhid_start = self.ensure_consecutive(dhid);
        let g_start = self.ensure_consecutive(g);
        let u_start = self.ensure_consecutive(u);
        let n = g.len();
        let dhid_vals = &self.vals[dhid_start as usize..dhid_start as usize + n];
        let g_vals = &self.vals[g_start as usize..g_start as usize + n];
        let u_vals = &self.vals[u_start as usize..u_start as usize + n];
        let mut out_vals = vec![0.0f32; 2 * n];
        let mut s_vals = vec![0.0f32; n];
        let mut i = 0;
        while i < n {
            let s = sigmoid(g_vals[i]);
            s_vals[i] = s;
            out_vals[i] = dhid_vals[i] * u_vals[i] * (s * (1.0 + g_vals[i] * (1.0 - s)));
            out_vals[n + i] = dhid_vals[i] * (g_vals[i] * s);
            i += 1;
        }
        let const_off = self.pool_consts(&s_vals);
        self.emit_block(
            BlockKind::SiluGradVec,
            n,
            1,
            [dhid_start, g_start, u_start, NO_INPUT, NO_INPUT, NO_INPUT],
            const_off,
            out_vals,
        )
    }
    fn softmax(&mut self, scores: &[usize]) -> Vec<usize> {
        let a_start = self.ensure_consecutive(scores);
        let a_vals = &self.vals[a_start as usize..a_start as usize + scores.len()];
        let mut mx = f32::MIN;
        let mut i = 0;
        while i < scores.len() {
            if a_vals[i] > mx {
                mx = a_vals[i];
            }
            i += 1;
        }
        let mut out_vals = vec![0.0f32; scores.len()];
        let mut z = 0.0f32;
        i = 0;
        while i < scores.len() {
            out_vals[i] = (a_vals[i] - mx).exp();
            z += out_vals[i];
            i += 1;
        }
        let inv_z = 1.0 / z;
        i = 0;
        while i < scores.len() {
            out_vals[i] *= inv_z;
            i += 1;
        }
        self.emit_block(
            BlockKind::Softmax,
            scores.len(),
            1,
            [a_start, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn mag_vec(
        &mut self,
        a: &[usize],
        b: &[usize],
        c: &[usize],
        x: &[usize],
        y: &[usize],
    ) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let b_start = self.ensure_consecutive(b);
        let c_start = self.ensure_consecutive(c);
        let x_start = self.ensure_consecutive(x);
        let y_start = self.ensure_consecutive(y);
        let n = x.len();
        let mut out_vals = vec![0.0f32; n];
        let mut gate_vals = vec![0.0f32; n];
        let mut i = 0;
        while i < n {
            let xv = self.vals[x_start as usize + i];
            let yv = self.vals[y_start as usize + i];
            let gv = sigmoid(
                self.vals[a_start as usize + i] * xv
                    + self.vals[b_start as usize + i] * yv
                    + self.vals[c_start as usize + i],
            );
            gate_vals[i] = gv;
            out_vals[i] = gv * yv + (1.0 - gv) * xv;
            i += 1;
        }
        let const_off = self.pool_consts(&gate_vals);
        self.emit_block(
            BlockKind::MagVec,
            n,
            1,
            [a_start, b_start, c_start, x_start, y_start, NO_INPUT],
            const_off,
            out_vals,
        )
    }
    fn mem_update(
        &mut self,
        eta: usize,
        theta: usize,
        keep: usize,
        s: &[usize],
        m: &[usize],
        g: &[usize],
    ) -> (Vec<usize>, Vec<usize>) {
        let s_start = self.ensure_consecutive(s);
        let m_start = self.ensure_consecutive(m);
        let g_start = self.ensure_consecutive(g);
        let (eta_v, theta_v, keep_v) = (self.vals[eta], self.vals[theta], self.vals[keep]);
        let n = s.len();
        let mut out_vals = vec![0.0f32; 2 * n];
        let mut i = 0;
        while i < n {
            let s_new = (eta_v * self.vals[s_start as usize + i]
                - theta_v * self.vals[g_start as usize + i])
                .clamp(-1.0, 1.0);
            out_vals[i] = s_new;
            out_vals[n + i] = (keep_v * self.vals[m_start as usize + i] + s_new).clamp(-4.0, 4.0);
            i += 1;
        }
        let out = self.emit_block(
            BlockKind::MemUpdate,
            n,
            1,
            [
                s_start,
                m_start,
                g_start,
                eta as u32,
                theta as u32,
                keep as u32,
            ],
            NO_INPUT,
            out_vals,
        );
        (out[..n].to_vec(), out[n..].to_vec())
    }
}

// ------------------------------------------------------- generic mechanism

struct ReadInter<V> {
    y: Vec<V>,
    pre: Vec<V>,  // 2h SwiGLU pre-activations [g; u]
    hid: Vec<V>,  // h
    bk: Vec<V>,   // B1 k, rank entries (reused by inner gradient)
    bhid: Vec<V>, // B2 hid, rank entries (reused by inner gradient)
}

/// Memory read: SwiGLU MLP over ternary base + low-rank residual in
/// factored form, plus the persistent-token content-addressed mix.
fn read_generic<O: Ops>(
    ops: &mut O,
    cfg: &TitansConfig,
    lay: &Layout,
    base1: &[f32],
    base1_h: O::Const,
    base2: &[f32],
    base2_h: O::Const,
    m: &[O::V],
    persistent: &[O::V],
    k: &[O::V],
) -> ReadInter<O::V> {
    let (d, h, r, p) = (cfg.dim, cfg.mem_hidden, cfg.rank, cfg.persistent_tokens);
    // pre = base1*k + A1*(B1*k) + bias1
    let bk = ops.matvec(&m[lay.b1r.clone()], r, d, k, None);
    let base_pre = ops.matvec_const(base1_h, base1, 2 * h, d, k, None);
    let low_pre = ops.matvec(&m[lay.a1.clone()], 2 * h, r, &bk, None);
    let pre = ops.add_vec(&base_pre, &low_pre, Some(&m[lay.bias1.clone()]));
    let hid = ops.silu_mul_vec(&pre[..h], &pre[h..]);
    // y = base2*hid + A2*(B2*hid) + bias2
    let bhid = ops.matvec(&m[lay.b2r.clone()], r, h, &hid, None);
    let base_y = ops.matvec_const(base2_h, base2, d, h, &hid, None);
    let low_y = ops.matvec(&m[lay.a2.clone()], d, r, &bhid, None);
    let mut y = ops.add_vec(&base_y, &low_y, Some(&m[lay.bias2.clone()]));
    if p > 0 {
        // Content-addressed mix over the fixed learned token set:
        // y += P^T softmax(P k / sqrt(d)).
        let scores_raw = ops.matvec(persistent, p, d, k, None);
        let scores = ops.scale_vec(&scores_raw, 1.0 / (d as f32).sqrt());
        let w = ops.softmax(&scores);
        let mix = ops.matvec_t(persistent, p, d, &w);
        y = ops.add_vec(&y, &mix, None);
    }
    ReadInter {
        y,
        pre,
        hid,
        bk,
        bhid,
    }
}

/// Gradient of associative MSE loss `L = MSE(read(k), v)` w.r.t.
/// memory params `m`, expressed with the same ops so the tape
/// differentiates through it (meta-gradient). Full backprop through
/// both MLP layers, in factored form: with `e = 2(y-v)/d`,
/// `dA2 = e (B2 hid)^T`, `dB2 = (A2^T e) hid^T`,
/// `dhid = base2^T e + B2^T (A2^T e)`, `dA1 = dpre (B1 k)^T`,
/// `dB1 = (A1^T dpre) k^T` — algebraically the materialized
/// effective-matrix gradient, without materializing it. Persistent
/// tokens enter through the error term `e`. Reuses the read
/// intermediates, so a write costs one read, not two.
fn inner_grad<O: Ops>(
    ops: &mut O,
    cfg: &TitansConfig,
    lay: &Layout,
    base2: &[f32],
    base2_h: O::Const,
    m: &[O::V],
    inter: &ReadInter<O::V>,
    k: &[O::V],
    v: &[O::V],
) -> Vec<O::V> {
    let (d, h, r) = (cfg.dim, cfg.mem_hidden, cfg.rank);
    let e = ops.sub_scale_vec(&inter.y, v, 2.0 / d as f32);
    let at_e = ops.matvec_t(&m[lay.a2.clone()], d, r, &e);
    let da2 = ops.outer(&e, &inter.bhid);
    let db2r = ops.outer(&at_e, &inter.hid);
    let dhid_base = ops.matvec_const_t(base2_h, base2, d, h, &e);
    let dhid_low = ops.matvec_t(&m[lay.b2r.clone()], r, h, &at_e);
    let dhid = ops.add_vec(&dhid_base, &dhid_low, None);
    let dpre = ops.silu_grad_vec(&dhid, &inter.pre[..h], &inter.pre[h..]);
    let da1 = ops.outer(&dpre, &inter.bk);
    let at_dpre = ops.matvec_t(&m[lay.a1.clone()], 2 * h, r, &dpre);
    let db1r = ops.outer(&at_dpre, k);
    // Assemble in memory-block layout; the six segments partition
    // the block exactly, so the placeholder is fully overwritten.
    let mut grad = vec![e[0]; lay.m.end];
    grad[lay.a1.clone()].copy_from_slice(&da1);
    grad[lay.b1r.clone()].copy_from_slice(&db1r);
    grad[lay.bias1.clone()].copy_from_slice(&dpre);
    grad[lay.a2.clone()].copy_from_slice(&da2);
    grad[lay.b2r.clone()].copy_from_slice(&db2r);
    grad[lay.bias2.clone()].copy_from_slice(&e);
    grad
}

/// Learned data-dependent gates from the gate network.
fn gate_values<O: Ops>(
    ops: &mut O,
    cfg: &TitansConfig,
    lay: &Layout,
    params: &[O::V],
    input: &[O::V],
) -> (O::V, O::V, O::V) {
    let z = ops.matvec(
        &params[lay.gate_w.clone()],
        3,
        cfg.dim,
        input,
        Some(&params[lay.gate_b.clone()]),
    );
    let s0 = ops.sigmoid(z[0]);
    let eta = ops.scale(s0, 0.99);
    let s1 = ops.sigmoid(z[1]);
    let alpha = ops.scale(s1, 0.1);
    let s2 = ops.sigmoid(z[2]);
    let theta = ops.scale(s2, 0.5);
    (eta, alpha, theta)
}

struct SeqState<V> {
    m: Vec<V>,
    s: Vec<V>, // momentum surprise state, aligned with m
    ema: f32,
    writes: u64,
    seen: u64,
}

/// One candidate write: surprise gate, then (if surprising) the
/// momentum-surprise / forgetting update. Decision uses the EMA from
/// before this presentation; the EMA then updates either way.
fn maybe_write<O: Ops>(
    ops: &mut O,
    cfg: &TitansConfig,
    lay: &Layout,
    base1: &[f32],
    base1_h: O::Const,
    base2: &[f32],
    base2_h: O::Const,
    params: &[O::V],
    state: &mut SeqState<O::V>,
    gate_input: &[O::V],
    k: &[O::V],
    v: &[O::V],
) -> TitansWriteReport {
    let (eta, alpha, theta) = gate_values(ops, cfg, lay, params, gate_input);
    let persistent = &params[lay.persistent.clone()];
    let inter = read_generic(
        ops, cfg, lay, base1, base1_h, base2, base2_h, &state.m, persistent, k,
    );
    let d = cfg.dim;
    let mut loss = 0.0f32;
    let mut i = 0;
    while i < d {
        let diff = ops.value(inter.y[i]) - ops.value(v[i]);
        loss += diff * diff;
        i += 1;
    }
    loss /= d as f32;
    let threshold = (cfg.gate_frac * state.ema).max(cfg.surprise_threshold);
    state.seen = state.seen.saturating_add(1);
    // Non-finite loss (huge key/value magnitudes overflow the MSE)
    // must not poison the EMA or the memory: skip the write and
    // leave the EMA untouched, so the state stays finite and
    // round-trips through serialization.
    if !loss.is_finite() {
        return TitansWriteReport {
            surprise: loss,
            wrote: false,
            eta: ops.value(eta),
            alpha: ops.value(alpha),
            theta: ops.value(theta),
        };
    }
    let mut wrote = loss > threshold;
    let mut rolled_back = false;
    if wrote {
        let g = inner_grad(ops, cfg, lay, base2, base2_h, &state.m, &inter, k, v);
        let keep = ops.one_minus(alpha);
        let (new_s, new_m) = ops.mem_update(eta, theta, keep, &state.s, &state.m, &g);
        // A finite-but-enormous loss can still drive the update
        // non-finite; roll back rather than commit poisoned state.
        if new_s
            .iter()
            .chain(new_m.iter())
            .any(|x| !ops.value(*x).is_finite())
        {
            wrote = false;
            rolled_back = true;
        } else {
            state.s = new_s;
            state.m = new_m;
            state.writes = state.writes.saturating_add(1);
        }
    }
    // EMA updates only from a finite loss and only if the result
    // stays finite (a huge finite loss must not overflow it).
    let new_ema = 0.99 * state.ema + 0.01 * loss;
    if !rolled_back && new_ema.is_finite() {
        state.ema = new_ema;
    }
    TitansWriteReport {
        surprise: loss,
        wrote,
        eta: ops.value(eta),
        alpha: ops.value(alpha),
        theta: ops.value(theta),
    }
}

/// Full sequence: per step project q/k/v, write-then-read, combine
/// per mode. Generic over f32 (forward) and tape vars (backward).
fn run_sequence<O: Ops>(
    ops: &mut O,
    cfg: &TitansConfig,
    lay: &Layout,
    base1: &[f32],
    base2: &[f32],
    params: &[O::V],
    mut state: SeqState<O::V>,
    inputs: &[Vec<O::V>],
) -> (Vec<Vec<O::V>>, SeqState<O::V>) {
    let d = cfg.dim;
    let base1_h = ops.register_const(base1);
    let base2_h = ops.register_const(base2);
    let mut outputs = Vec::with_capacity(inputs.len());
    for x in inputs {
        let q = ops.matvec(
            &params[lay.wq.clone()],
            d,
            d,
            x,
            Some(&params[lay.bq.clone()]),
        );
        let k = ops.matvec(
            &params[lay.wk.clone()],
            d,
            d,
            x,
            Some(&params[lay.bk.clone()]),
        );
        let v = ops.matvec(
            &params[lay.wv.clone()],
            d,
            d,
            x,
            Some(&params[lay.bv.clone()]),
        );
        if cfg.write_enabled {
            maybe_write(
                ops, cfg, lay, base1, base1_h, base2, base2_h, params, &mut state, x, &k, &v,
            );
        }
        let y = read_generic(
            ops,
            cfg,
            lay,
            base1,
            base1_h,
            base2,
            base2_h,
            &state.m,
            &params[lay.persistent.clone()],
            &q,
        )
        .y;
        let out = match cfg.mode {
            TitansMode::Mal => ops.add_vec(x, &y, None),
            TitansMode::Mag => {
                let mag = &params[lay.mag.clone()];
                ops.mag_vec(&mag[..d], &mag[d..2 * d], &mag[2 * d..3 * d], x, &y)
            }
            TitansMode::Mac => {
                let mut concat = x.clone();
                concat.extend_from_slice(&y);
                ops.matvec(
                    &params[lay.mac_w.clone()],
                    d,
                    2 * d,
                    &concat,
                    Some(&params[lay.mac_b.clone()]),
                )
            }
        };
        outputs.push(out);
    }
    (outputs, state)
}

// ------------------------------------------------------------------- struct

#[derive(Clone, Debug, PartialEq)]
pub struct TitansMemory {
    cfg: TitansConfig,
    seed: u64,
    params: Vec<f32>,
    base1: Vec<f32>,
    base2: Vec<f32>,
    momentum: Vec<f32>,
    ema: f32,
    writes: u64,
    seen: u64,
}

/// Opaque forward cache: snapshot needed to replay exactly in
/// `backward` (config, seed, inputs, initial params + online state).
#[derive(Clone, Debug)]
pub struct TitansForwardCache {
    cfg: TitansConfig,
    seed: u64,
    inputs: Vec<Vec<f32>>,
    params: Vec<f32>,
    momentum: Vec<f32>,
    ema: f32,
}

fn assert_vec(name: &str, v: &[f32], dim: usize) {
    assert_eq!(
        v.len(),
        dim,
        "titans {name} length {} != dim {dim}",
        v.len()
    );
    assert!(
        v.iter().all(|x| x.is_finite()),
        "titans {name} must be finite"
    );
}

impl TitansMemory {
    pub fn new(seed: u64, config: TitansConfig) -> Result<Self, String> {
        config.validate()?;
        let lay = layout(&config);
        let (d, h, r) = (config.dim, config.mem_hidden, config.rank);
        let mut rng = Rng(seed ^ 0x7469_7461_6e73_5f31); // "titans_1"
        let mut params = vec![0f32; lay.total];
        // Residual factors: A = 0 (memory starts as seeded base), B random.
        let b_scale = 0.5 / (r as f32).sqrt();
        for v in &mut params[lay.b1r.clone()] {
            *v = rng.gauss() * b_scale;
        }
        for v in &mut params[lay.b2r.clone()] {
            *v = rng.gauss() * b_scale;
        }
        // q/k/v projections: identity + small noise.
        for range in [lay.wq.clone(), lay.wk.clone(), lay.wv.clone()] {
            for i in 0..d {
                for j in 0..d {
                    params[range.start + i * d + j] =
                        if i == j { 1.0 } else { 0.0 } + rng.gauss() * 0.05;
                }
            }
        }
        // Gate network: small weights, biases at eta~0.85/alpha~0.001/theta~0.02.
        let gw_scale = 0.1 / (d as f32).sqrt();
        for v in &mut params[lay.gate_w.clone()] {
            *v = rng.gauss() * gw_scale;
        }
        params[lay.gate_b.start] = 1.80; // eta ~ 0.85
        params[lay.gate_b.start + 1] = -4.5951;
        params[lay.gate_b.start + 2] = -3.178; // theta ~ 0.02
                                               // Persistent tokens.
        for v in &mut params[lay.persistent.clone()] {
            *v = rng.gauss() * 0.2;
        }
        // MAG gate: a, b small; c = 0 (even mix at init).
        for i in 0..2 * d {
            params[lay.mag.start + i] = rng.gauss() * 0.05;
        }
        // MAC out projection: [I, I] + small noise.
        for i in 0..d {
            for j in 0..2 * d {
                params[lay.mac_w.start + i * 2 * d + j] =
                    if j == i || j == d + i { 1.0 } else { 0.0 } + rng.gauss() * 0.02;
            }
        }
        let _ = h;
        let (base1, base2) = base_matrices(seed, &config);
        Ok(TitansMemory {
            cfg: config,
            seed,
            momentum: vec![0.0; lay.m.end],
            params,
            base1,
            base2,
            ema: 0.0,
            writes: 0,
            seen: 0,
        })
    }

    pub fn config(&self) -> TitansConfig {
        self.cfg
    }
    /// Set the surprise threshold in place (params/momentum/EMA/
    /// counters preserved). Fail-closed on an invalid value; this
    /// replaces the old mutate-serialized-bytes pattern, which the
    /// STTN0002 CRC trailer would (correctly) reject.
    pub fn set_surprise_threshold(&mut self, threshold: f32) -> Result<(), String> {
        let mut cfg = self.cfg;
        cfg.surprise_threshold = threshold;
        cfg.validate()?;
        self.cfg = cfg;
        Ok(())
    }
    /// Set mode/write-enabled in place (all state preserved).
    pub fn set_mode_write_enabled(
        &mut self,
        mode: TitansMode,
        write_enabled: bool,
    ) -> Result<(), String> {
        let mut cfg = self.cfg;
        cfg.mode = mode;
        cfg.write_enabled = write_enabled;
        cfg.validate()?;
        self.cfg = cfg;
        Ok(())
    }
    /// Outer trainable parameter count (all of `params_flat`).
    pub fn parameter_count(&self) -> usize {
        self.params.len()
    }
    /// Online state bytes: momentum + EMA + counters. (Memory params
    /// themselves are checkpoint params, counted in parameter_count.)
    pub fn state_bytes(&self) -> usize {
        self.momentum.len() * 4 + 4 + 8 + 8
    }
    pub fn writes(&self) -> u64 {
        self.writes
    }
    pub fn seen(&self) -> u64 {
        self.seen
    }
    pub fn surprise_ema(&self) -> f32 {
        self.ema
    }

    pub fn params_flat(&self) -> Vec<f32> {
        self.params.clone()
    }
    /// Seeded-base seed (Tier 2 only; the base matrices regenerate from it).
    pub fn seed(&self) -> u64 { self.seed }
    /// Length of the online-written memory block at the head of params_flat.
    pub fn memory_block_len(&self) -> usize { layout(&self.cfg).m.end }
    /// Online-written memory block (low-rank residual factors + biases):
    /// session state when evolved online, checkpoint residual when saved.
    pub fn online_memory_params(&self) -> Vec<f32> {
        self.params[layout(&self.cfg).m.clone()].to_vec()
    }
    /// Outer (non-memory) trainable params: q/k/v, gates, persistent
    /// tokens, MAG/MAC projections. These are TierWeights, not state.
    pub fn outer_params(&self) -> Vec<f32> {
        self.params[layout(&self.cfg).m.end..].to_vec()
    }
    pub fn set_outer_params(&mut self, outer: &[f32]) -> Result<(), String> {
        let start = layout(&self.cfg).m.end;
        if outer.len() != self.params.len() - start {
            return Err(format!("titans outer params length {} != {}", outer.len(), self.params.len() - start));
        }
        if outer.iter().any(|x| !x.is_finite()) { return Err("titans outer params must be finite".into()); }
        self.params[start..].copy_from_slice(outer);
        Ok(())
    }
    pub fn momentum(&self) -> Vec<f32> { self.momentum.clone() }
    /// Replace online state (memory block + momentum + EMA + counters)
    /// without touching outer params. Fail-closed on shape/finiteness.
    pub fn set_online_state(&mut self, memory_block: &[f32], momentum: &[f32], ema: f32, writes: u64, seen: u64) -> Result<(), String> {
        let lay = layout(&self.cfg);
        if memory_block.len() != lay.m.end || momentum.len() != lay.m.end {
            return Err(format!("titans online state shape {} / {} != {}", memory_block.len(), momentum.len(), lay.m.end));
        }
        if memory_block.iter().chain(momentum.iter()).any(|x| !x.is_finite()) || !ema.is_finite() || ema < 0.0 {
            return Err("titans online state must be finite, ema >= 0".into());
        }
        self.params[lay.m.clone()].copy_from_slice(memory_block);
        self.momentum.copy_from_slice(momentum);
        self.ema = ema; self.writes = writes; self.seen = seen;
        Ok(())
    }
    /// Replace outer params (including the memory block). Momentum /
    /// EMA / counters are untouched.
    pub fn set_params_flat(&mut self, params: &[f32]) -> Result<(), String> {
        if params.len() != self.params.len() {
            return Err(format!(
                "titans params length {} != {}",
                params.len(),
                self.params.len()
            ));
        }
        if params.iter().any(|x| !x.is_finite()) {
            return Err("titans params must be finite".into());
        }
        self.params.copy_from_slice(params);
        Ok(())
    }

    fn state_clone(&self) -> SeqState<f32> {
        let lay = layout(&self.cfg);
        SeqState {
            m: self.params[lay.m.clone()].to_vec(),
            s: self.momentum.clone(),
            ema: self.ema,
            writes: self.writes,
            seen: self.seen,
        }
    }
    fn absorb(&mut self, state: SeqState<f32>) {
        let lay = layout(&self.cfg);
        self.params[lay.m.clone()].copy_from_slice(&state.m);
        self.momentum = state.s;
        self.ema = state.ema;
        self.writes = state.writes;
        self.seen = state.seen;
    }

    /// Memory read including persistent-token contribution.
    pub fn read(&self, key: &[f32]) -> Vec<f32> {
        assert_vec("key", key, self.cfg.dim);
        let lay = layout(&self.cfg);
        let mut ops = Plain;
        let base1_h = ops.register_const(&self.base1);
        let base2_h = ops.register_const(&self.base2);
        read_generic(
            &mut ops,
            &self.cfg,
            &lay,
            &self.base1,
            base1_h,
            &self.base2,
            base2_h,
            &self.params[lay.m.clone()],
            &self.params[lay.persistent.clone()],
            key,
        )
        .y
    }

    /// Associative MSE loss of the current memory on (key, value).
    pub fn loss(&self, key: &[f32], value: &[f32]) -> f32 {
        assert_vec("value", value, self.cfg.dim);
        let y = self.read(key);
        y.iter()
            .zip(value)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / self.cfg.dim as f32
    }

    /// Present one (key, value) pair: surprise-gated online write.
    /// Gate network input is the key. Always a write candidate,
    /// regardless of `config.write_enabled` (that flag gates the
    /// layer step's automatic write).
    pub fn present(&mut self, key: &[f32], value: &[f32]) -> TitansWriteReport {
        assert_vec("key", key, self.cfg.dim);
        assert_vec("value", value, self.cfg.dim);
        let lay = layout(&self.cfg);
        let params = self.params.clone();
        let mut state = self.state_clone();
        let mut ops = Plain;
        let base1_h = ops.register_const(&self.base1);
        let base2_h = ops.register_const(&self.base2);
        let report = maybe_write(
            &mut ops,
            &self.cfg,
            &lay,
            &self.base1,
            base1_h,
            &self.base2,
            base2_h,
            &params,
            &mut state,
            key,
            key,
            value,
        );
        self.absorb(state);
        report
    }

    /// One inference step in the configured mode. Writes online first
    /// (write-then-read) when `write_enabled`.
    pub fn step_stateful(&mut self, x: &[f32]) -> Vec<f32> {
        assert_vec("x", x, self.cfg.dim);
        let lay = layout(&self.cfg);
        let params = self.params.clone();
        let state = self.state_clone();
        let mut ops = Plain;
        let (mut outputs, state) = run_sequence(
            &mut ops,
            &self.cfg,
            &lay,
            &self.base1,
            &self.base2,
            &params,
            state,
            &[x.to_vec()],
        );
        self.absorb(state);
        outputs.pop().expect("one output")
    }

    /// Stateless sequence forward: starts from current memory params +
    /// online state, writes evolve within the sequence, `self` is
    /// unchanged. Returns outputs and the cache for `backward`.
    pub fn forward_sequence(&self, inputs: &[Vec<f32>]) -> (Vec<Vec<f32>>, TitansForwardCache) {
        for x in inputs {
            assert_vec("input", x, self.cfg.dim);
        }
        let lay = layout(&self.cfg);
        let params = self.params.clone();
        let state = self.state_clone();
        let mut ops = Plain;
        let (outputs, _state) = run_sequence(
            &mut ops,
            &self.cfg,
            &lay,
            &self.base1,
            &self.base2,
            &params,
            state,
            inputs,
        );
        let cache = TitansForwardCache {
            cfg: self.cfg,
            seed: self.seed,
            inputs: inputs.to_vec(),
            params: self.params.clone(),
            momentum: self.momentum.clone(),
            ema: self.ema,
        };
        (outputs, cache)
    }

    /// Exact gradients of `sum_t d_outputs[t] . out[t]` w.r.t. inputs
    /// and `params_flat`, through reads and online writes alike.
    /// Uses the cache snapshot, not current `self` state.
    pub fn backward(
        &self,
        cache: &TitansForwardCache,
        d_outputs: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<f32>) {
        assert_eq!(
            d_outputs.len(),
            cache.inputs.len(),
            "titans d_outputs length != sequence length"
        );
        for dy in d_outputs {
            assert_vec("d_output", dy, cache.cfg.dim);
        }
        let cfg = cache.cfg;
        let lay = layout(&cfg);
        let (base1, base2) = base_matrices(cache.seed, &cfg);
        // Reserve tape capacity up front: fused blocks emit roughly
        // (memory-block updates + projections + reads) nodes per
        // token; over-reserving slightly avoids realloc copies.
        let t = cache.inputs.len();
        let per_token = 4 * lay.m.end + 32 * cfg.dim + 32 * cfg.mem_hidden + 64;
        let node_cap = lay
            .total
            .saturating_add(t.saturating_mul(cfg.dim))
            .saturating_add(t.saturating_mul(per_token));
        let const_cap = base1
            .len()
            .saturating_add(base2.len())
            .saturating_add(t.saturating_mul(3 * cfg.mem_hidden + cfg.dim));
        let mut tape = Tape::with_capacity(node_cap, t.saturating_mul(48) + 16, const_cap);
        let mut param_vars: Vec<usize> = Vec::with_capacity(cache.params.len());
        for &p in &cache.params {
            param_vars.push(tape.input(p));
        }
        let mut input_vars: Vec<Vec<usize>> = Vec::with_capacity(t);
        for x in &cache.inputs {
            let mut row: Vec<usize> = Vec::with_capacity(x.len());
            for &v in x {
                row.push(tape.input(v));
            }
            input_vars.push(row);
        }
        let mut momentum_vars: Vec<usize> = Vec::with_capacity(cache.momentum.len());
        for &v in &cache.momentum {
            momentum_vars.push(tape.constant(v));
        }
        let state = SeqState {
            m: param_vars[lay.m.clone()].to_vec(),
            s: momentum_vars,
            ema: cache.ema,
            writes: 0,
            seen: 0,
        };
        let (outputs, _state) = run_sequence(
            &mut tape,
            &cfg,
            &lay,
            &base1,
            &base2,
            &param_vars,
            state,
            &input_vars,
        );
        let grads = tape.backward_seeded(&outputs, d_outputs);
        let d_inputs: Vec<Vec<f32>> = input_vars
            .iter()
            .map(|x| x.iter().map(|&v| grads[v]).collect())
            .collect();
        let d_params: Vec<f32> = param_vars.iter().map(|&v| grads[v]).collect();
        (d_inputs, d_params)
    }

    /// Clear momentum / EMA / counters; memory params stay.
    pub fn reset_online(&mut self) {
        self.momentum.iter_mut().for_each(|v| *v = 0.0);
        self.ema = 0.0;
        self.writes = 0;
        self.seen = 0;
    }

    // ------------------------------------------------------ serialization

    /// Format STTN0002: STTN0001 payload (inner version 2) plus a
    /// CRC-32 trailer over all preceding bytes. STTN0001 (inner
    /// version 1, no CRC) remains readable; see `from_bytes`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"STTN0002");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        for n in [
            self.cfg.dim,
            self.cfg.mem_hidden,
            self.cfg.rank,
            self.cfg.persistent_tokens,
        ] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        out.push(self.cfg.mode.code());
        out.push(self.cfg.write_enabled as u8);
        out.extend_from_slice(&self.cfg.surprise_threshold.to_le_bytes());
        out.extend_from_slice(&self.cfg.gate_frac.to_le_bytes());
        out.extend_from_slice(&(self.params.len() as u64).to_le_bytes());
        for p in &self.params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out.extend_from_slice(&(self.momentum.len() as u64).to_le_bytes());
        for p in &self.momentum {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out.extend_from_slice(&self.ema.to_le_bytes());
        out.extend_from_slice(&self.writes.to_le_bytes());
        out.extend_from_slice(&self.seen.to_le_bytes());
        let crc = crate::session_state::crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Fail-closed: magic, version, config bounds, exact lengths,
    /// finite values, and no trailing bytes are all enforced.
    /// STTN0002 additionally requires its CRC-32 trailer to match
    /// (checked before parsing, so corruption/truncation of a new
    /// file cannot load); legacy STTN0001 has no CRC and loads as
    /// before. The inner version must match the magic, so relabeling
    /// a CRC'd file as legacy (or vice versa) is rejected: version
    /// mismatch, or the CRC surfacing as trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("titans truncated".into());
        }
        let (body, want_version): (&[u8], u32) = match &bytes[..8] {
            b"STTN0001" => (bytes, 1),
            b"STTN0002" => {
                if bytes.len() < 12 {
                    return Err("titans truncated".into());
                }
                let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
                let want = u32::from_le_bytes(crc_bytes.try_into().unwrap());
                if crate::session_state::crc32(body) != want {
                    return Err("titans crc mismatch".into());
                }
                (body, 2)
            }
            _ => return Err("titans bad magic".into()),
        };
        let mut r = Reader { bytes: body, pos: 0 };
        r.take(8)?;
        if r.u32()? != want_version {
            return Err("titans unsupported version".into());
        }
        let seed = r.u64()?;
        let dim = r.u32()? as usize;
        let mem_hidden = r.u32()? as usize;
        let rank = r.u32()? as usize;
        let persistent_tokens = r.u32()? as usize;
        let mode = TitansMode::from_code(r.u8()?).ok_or("titans bad mode code")?;
        let write_enabled = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err("titans bad write_enabled byte".into()),
        };
        let surprise_threshold = r.f32()?;
        let gate_frac = r.f32()?;
        let cfg = TitansConfig {
            dim,
            mem_hidden,
            rank,
            persistent_tokens,
            mode,
            surprise_threshold,
            gate_frac,
            write_enabled,
        };
        cfg.validate()?;
        let lay = layout(&cfg);
        let params_len = r.u64()? as usize;
        if params_len != lay.total {
            return Err(format!(
                "titans params length {params_len} != expected {}",
                lay.total
            ));
        }
        let mut params = Vec::with_capacity(params_len);
        for _ in 0..params_len {
            params.push(r.f32()?);
        }
        let momentum_len = r.u64()? as usize;
        if momentum_len != lay.m.end {
            return Err(format!(
                "titans momentum length {momentum_len} != expected {}",
                lay.m.end
            ));
        }
        let mut momentum = Vec::with_capacity(momentum_len);
        for _ in 0..momentum_len {
            momentum.push(r.f32()?);
        }
        let ema = r.f32()?;
        let writes = r.u64()?;
        let seen = r.u64()?;
        if r.pos != body.len() {
            return Err("titans trailing bytes".into());
        }
        if params.iter().chain(momentum.iter()).any(|x| !x.is_finite())
            || !ema.is_finite()
            || ema < 0.0
        {
            return Err("titans non-finite state or negative ema".into());
        }
        let (base1, base2) = base_matrices(seed, &cfg);
        Ok(TitansMemory {
            cfg,
            seed,
            params,
            base1,
            base2,
            momentum,
            ema,
            writes,
            seen,
        })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.bytes.len() {
            return Err("titans truncated".into());
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Recompute the STTN0002 CRC trailer after a deliberate payload
    /// mutation, so semantic validation (not the CRC) is what fires.
    fn fix_crc(bytes: &mut [u8]) {
        let n = bytes.len();
        let crc = crate::session_state::crc32(&bytes[..n - 4]);
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
    }

    fn rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| rng.gauss() * scale).collect()
    }
    fn mse(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len() as f32
    }
    fn diff_norm(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt()
    }

    #[test]
    fn associative_recall_after_delay_and_interference() {
        let cfg = TitansConfig::new(8);
        let mut mem = TitansMemory::new(42, cfg).unwrap();
        let mut rng = Rng(1234);
        let pairs: Vec<(Vec<f32>, Vec<f32>)> = (0..6)
            .map(|_| (rand_vec(&mut rng, 8, 0.7), rand_vec(&mut rng, 8, 0.7)))
            .collect();
        let mean_loss = |m: &TitansMemory| {
            pairs.iter().map(|(k, v)| m.loss(k, v)).sum::<f32>() / pairs.len() as f32
        };
        let initial = mean_loss(&mem);
        for _round in 0..120 {
            for (k, v) in &pairs {
                mem.present(k, v);
            }
            // Interference: two fresh distractor associations per round.
            for _ in 0..2 {
                let dk = rand_vec(&mut rng, 8, 0.7);
                let dv = rand_vec(&mut rng, 8, 0.7);
                mem.present(&dk, &dv);
            }
        }
        let recalled = mean_loss(&mem);
        // Delay with more interference, then recall again.
        for _ in 0..40 {
            let dk = rand_vec(&mut rng, 8, 0.7);
            let dv = rand_vec(&mut rng, 8, 0.7);
            mem.present(&dk, &dv);
        }
        let after_delay = mean_loss(&mem);
        println!(
            "titans recall: initial={initial:.4} recalled={recalled:.4} after_delay+interference={after_delay:.4} writes={} seen={}",
            mem.writes(),
            mem.seen()
        );
        assert!(
            recalled < initial * 0.35,
            "recall {recalled} vs initial {initial}"
        );
        assert!(
            after_delay < initial * 0.6,
            "after delay {after_delay} vs initial {initial}"
        );
    }

    #[test]
    fn surprise_gate_skips_predictable_writes_surprising() {
        let mut mem = TitansMemory::new(7, TitansConfig::new(8)).unwrap();
        let mut rng = Rng(99);
        let k = rand_vec(&mut rng, 8, 0.7);
        let v = rand_vec(&mut rng, 8, 0.7);
        let first = mem.present(&k, &v);
        assert!(first.wrote, "first presentation must write: {first:?}");
        assert!(first.eta > 0.0 && first.eta < 1.0);
        assert!((0.0..=0.1).contains(&first.alpha));
        assert!(first.theta > 0.0 && first.theta <= 0.5);
        let mut skipped_at = None;
        for i in 0..400 {
            let report = mem.present(&k, &v);
            if !report.wrote {
                skipped_at = Some(i);
                break;
            }
        }
        println!(
            "titans surprise gate: repeat skipped after {skipped_at:?} extra presents, loss={:.5}",
            mem.loss(&k, &v)
        );
        assert!(skipped_at.is_some(), "predictable repeat never skipped");
        // A fresh surprising pair still writes.
        let k2 = rand_vec(&mut rng, 8, 0.7);
        let v2 = rand_vec(&mut rng, 8, 1.2);
        let report = mem.present(&k2, &v2);
        assert!(report.wrote, "surprising pair must write: {report:?}");
    }

    #[test]
    fn forgetting_decays_unused_association() {
        let mut mem = TitansMemory::new(11, TitansConfig::new(8)).unwrap();
        let mut rng = Rng(555);
        let k = rand_vec(&mut rng, 8, 0.7);
        let v = rand_vec(&mut rng, 8, 0.7);
        let initial = mem.loss(&k, &v);
        for _ in 0..250 {
            mem.present(&k, &v);
        }
        let learned = mem.loss(&k, &v);
        assert!(learned < initial * 0.2, "learned {learned} vs {initial}");
        // Isolate forgetting: clear momentum, force alpha to its max
        // (~0.1) and theta to ~0 via gate biases, then present
        // surprising pairs. Writes still fire (gate is loss-based)
        // but contribute ~no gradient step, so the residual memory
        // decays by ~(1-alpha) per write back toward the seeded base.
        mem.reset_online();
        let lay = layout(&mem.cfg);
        let mut params = mem.params_flat();
        params[lay.gate_b.start + 1] = 8.0; // alpha -> 0.1
        params[lay.gate_b.start + 2] = -20.0; // theta -> ~0
        mem.set_params_flat(&params).unwrap();
        for _ in 0..80 {
            let dk = rand_vec(&mut rng, 8, 0.7);
            let dv = rand_vec(&mut rng, 8, 0.7);
            mem.present(&dk, &dv);
        }
        let forgotten = mem.loss(&k, &v);
        println!(
            "titans forgetting: initial={initial:.4} learned={learned:.4} forgotten={forgotten:.4}"
        );
        assert!(
            forgotten > learned * 4.0 && forgotten > initial * 0.4,
            "forgotten {forgotten} vs learned {learned} initial {initial}"
        );
    }

    fn fd_check(mode: TitansMode, seed: u64) -> f32 {
        let mut cfg = TitansConfig::new(4);
        cfg.mem_hidden = 8;
        cfg.rank = 2;
        cfg.persistent_tokens = 2;
        cfg.mode = mode;
        cfg.gate_frac = 0.01; // keep every write firing under FD perturbation
        cfg.surprise_threshold = 0.0001;
        let mem = TitansMemory::new(seed, cfg).unwrap();
        let mut rng = Rng(seed ^ 0xabcd);
        let inputs: Vec<Vec<f32>> = (0..3).map(|_| rand_vec(&mut rng, 4, 0.6)).collect();
        let d_outputs: Vec<Vec<f32>> = (0..3).map(|_| rand_vec(&mut rng, 4, 0.7)).collect();
        // Confirm all steps write (gate decision locally constant region).
        let mut probe = mem.clone();
        for x in &inputs {
            probe.step_stateful(x);
        }
        assert_eq!(probe.writes(), 3, "FD setup must write every step");
        let eval = |params: &[f32], ins: &[Vec<f32>]| -> f32 {
            let mut m = mem.clone();
            m.set_params_flat(params).unwrap();
            let (outs, _cache) = m.forward_sequence(ins);
            outs.iter()
                .zip(&d_outputs)
                .flat_map(|(o, dy)| o.iter().zip(dy).map(|(a, b)| a * b))
                .sum()
        };
        let (_outs, cache) = mem.forward_sequence(&inputs);
        let (d_inputs, d_params) = mem.backward(&cache, &d_outputs);
        let eps = 1e-3f32;
        let params = mem.params_flat();
        let mut max_err = 0f32;
        // d_inputs, all entries.
        for t in 0..inputs.len() {
            for i in 0..4 {
                let mut plus = inputs.clone();
                plus[t][i] += eps;
                let mut minus = inputs.clone();
                minus[t][i] -= eps;
                let fd = (eval(&params, &plus) - eval(&params, &minus)) / (2.0 * eps);
                let err = (fd - d_inputs[t][i]).abs();
                max_err = max_err.max(err);
                assert!(
                    err <= 3e-3 + 3e-3 * d_inputs[t][i].abs(),
                    "{mode:?} d_input[{t}][{i}] fd={fd} grad={}",
                    d_inputs[t][i]
                );
            }
        }
        // d_params, sampled across every block.
        let lay = layout(&cfg);
        let mut sample: Vec<usize> = Vec::new();
        for range in [
            &lay.a1,
            &lay.b1r,
            &lay.bias1,
            &lay.a2,
            &lay.b2r,
            &lay.bias2,
            &lay.wq,
            &lay.bq,
            &lay.wk,
            &lay.bk,
            &lay.wv,
            &lay.bv,
            &lay.gate_w,
            &lay.gate_b,
            &lay.persistent,
            &lay.mag,
            &lay.mac_w,
            &lay.mac_b,
        ] {
            sample.push(range.start);
            sample.push((range.start + range.end - 1) / 2);
            sample.push(range.end - 1);
        }
        sample.sort_unstable();
        sample.dedup();
        for idx in sample {
            let mut plus = params.clone();
            plus[idx] += eps;
            let mut minus = params.clone();
            minus[idx] -= eps;
            let fd = (eval(&plus, &inputs) - eval(&minus, &inputs)) / (2.0 * eps);
            let err = (fd - d_params[idx]).abs();
            max_err = max_err.max(err);
            assert!(
                err <= 3e-3 + 3e-3 * d_params[idx].abs(),
                "{mode:?} d_param[{idx}] fd={fd} grad={}",
                d_params[idx]
            );
        }
        println!("titans FD check {mode:?}: max_err={max_err:.6}");
        max_err
    }

    #[test]
    fn gradient_check_mac_and_mag() {
        fd_check(TitansMode::Mac, 7);
        fd_check(TitansMode::Mag, 13);
        fd_check(TitansMode::Mal, 21);
    }

    #[test]
    fn modes_differ_and_persistent_tokens_affect_output() {
        let mut rng = Rng(31);
        let x = rand_vec(&mut rng, 8, 0.7);
        let mut outs = Vec::new();
        for mode in [TitansMode::Mal, TitansMode::Mag, TitansMode::Mac] {
            let mut cfg = TitansConfig::new(8);
            cfg.mode = mode;
            let mut mem = TitansMemory::new(3, cfg).unwrap();
            outs.push(mem.step_stateful(&x));
        }
        for i in 0..3 {
            for j in i + 1..3 {
                let d = diff_norm(&outs[i], &outs[j]);
                println!("titans mode diff {i} vs {j}: {d:.4}");
                assert!(d > 1e-3, "modes {i}/{j} outputs too close: {d}");
            }
        }
        // Persistent tokens affect read before any write.
        let mem = TitansMemory::new(3, TitansConfig::new(8)).unwrap();
        let before = mem.read(&x);
        assert!(diff_norm(&before, &vec![0.0; 8]) > 1e-3);
        let lay = layout(&mem.cfg);
        let mut params = mem.params_flat();
        for v in &mut params[lay.persistent.clone()] {
            *v = 0.0;
        }
        let mut zeroed = mem.clone();
        zeroed.set_params_flat(&params).unwrap();
        let after = zeroed.read(&x);
        let d = diff_norm(&before, &after);
        println!("titans persistent-token read effect: {d:.4}");
        assert!(d > 1e-3, "persistent tokens do not affect read: {d}");
    }

    #[test]
    fn ablation_write_enabled_improves_sequence_loss() {
        // Synthetic associative sequence: 4 patterns repeat; target is
        // x + v(x) (the value the write stores), so a working memory
        // drives MAL output x + read(q) toward the target on repeats.
        let cfg = TitansConfig::new(8);
        let mut rng = Rng(2024);
        let patterns: Vec<Vec<f32>> = (0..4).map(|_| rand_vec(&mut rng, 8, 0.8)).collect();
        let inputs: Vec<Vec<f32>> = (0..48).map(|t| patterns[t % 4].clone()).collect();
        let probe = TitansMemory::new(5, cfg).unwrap();
        let lay = layout(&cfg);
        let params = probe.params_flat();
        let targets: Vec<Vec<f32>> = inputs
            .iter()
            .map(|x| {
                (0..8)
                    .map(|i| {
                        let v: f32 = (0..8)
                            .map(|j| params[lay.wv.start + i * 8 + j] * x[j])
                            .sum::<f32>()
                            + params[lay.bv.start + i];
                        x[i] + v
                    })
                    .collect()
            })
            .collect();
        let tail_mse = |write_enabled: bool| {
            let mut c = cfg;
            c.write_enabled = write_enabled;
            let mem = TitansMemory::new(5, c).unwrap();
            let (outs, _cache) = mem.forward_sequence(&inputs);
            outs[32..]
                .iter()
                .zip(&targets[32..])
                .map(|(o, t)| mse(o, t))
                .sum::<f32>()
                / 16.0
        };
        let with_writes = tail_mse(true);
        let without_writes = tail_mse(false);
        println!(
            "titans ablation tail MSE: write_enabled={with_writes:.4} disabled={without_writes:.4}"
        );
        assert!(
            with_writes < without_writes * 0.6,
            "writes {with_writes} vs no writes {without_writes}"
        );
    }

    #[test]
    fn forward_sequence_is_stateless_and_reset_online() {
        let mut mem = TitansMemory::new(9, TitansConfig::new(8)).unwrap();
        let mut rng = Rng(77);
        let x = rand_vec(&mut rng, 8, 0.7);
        mem.step_stateful(&x);
        let params_before = mem.params_flat();
        let (writes_before, seen_before) = (mem.writes(), mem.seen());
        let inputs: Vec<Vec<f32>> = (0..5).map(|_| rand_vec(&mut rng, 8, 0.7)).collect();
        let (outs, _cache) = mem.forward_sequence(&inputs);
        assert_eq!(outs.len(), 5);
        assert_eq!(mem.params_flat(), params_before);
        assert_eq!((mem.writes(), mem.seen()), (writes_before, seen_before));
        mem.reset_online();
        assert_eq!((mem.writes(), mem.seen()), (0, 0));
        assert_eq!(mem.surprise_ema(), 0.0);
        assert_eq!(
            mem.params_flat(),
            params_before,
            "reset keeps memory params"
        );
    }

    #[test]
    fn checkpoint_roundtrip_and_corruption_rejected() {
        let mut cfg = TitansConfig::new(8);
        cfg.mode = TitansMode::Mac;
        let mut mem = TitansMemory::new(17, cfg).unwrap();
        let mut rng = Rng(8);
        for _ in 0..10 {
            let k = rand_vec(&mut rng, 8, 0.7);
            let v = rand_vec(&mut rng, 8, 0.7);
            mem.present(&k, &v);
        }
        let bytes = mem.to_bytes();
        let restored = TitansMemory::from_bytes(&bytes).unwrap();
        assert_eq!(restored, mem);
        assert_eq!(restored.params_flat(), mem.params_flat());
        let k = rand_vec(&mut rng, 8, 0.7);
        assert_eq!(restored.read(&k), mem.read(&k));
        // Corruption cases, all fail-closed.
        assert!(TitansMemory::from_bytes(&[]).is_err());
        assert!(TitansMemory::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(TitansMemory::from_bytes(&trailing).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(TitansMemory::from_bytes(&bad_magic).is_err());
        let mut nan_param = bytes.clone();
        // Header is 54 bytes; first param f32 follows.
        nan_param[54..58].copy_from_slice(&f32::NAN.to_le_bytes());
        fix_crc(&mut nan_param);
        assert!(TitansMemory::from_bytes(&nan_param).is_err());
    }

    #[test]
    fn params_flat_roundtrip_and_validation() {
        let mut mem = TitansMemory::new(1, TitansConfig::new(8)).unwrap();
        let params = mem.params_flat();
        assert_eq!(params.len(), mem.parameter_count());
        mem.set_params_flat(&params).unwrap();
        assert_eq!(mem.params_flat(), params);
        assert!(mem.set_params_flat(&params[..params.len() - 1]).is_err());
        let mut nan = params.clone();
        nan[0] = f32::INFINITY;
        assert!(mem.set_params_flat(&nan).is_err());
        // Config validation.
        assert!(TitansConfig::new(0).validate().is_err());
        let mut bad = TitansConfig::new(8);
        bad.rank = 0;
        assert!(bad.validate().is_err());
        bad = TitansConfig::new(8);
        bad.persistent_tokens = 65;
        assert!(bad.validate().is_err());
        bad = TitansConfig::new(8);
        bad.gate_frac = f32::NAN;
        assert!(bad.validate().is_err());
        assert!(TitansMemory::new(0, bad).is_err());
        // Mode labels.
        for mode in [TitansMode::Mal, TitansMode::Mag, TitansMode::Mac] {
            assert_eq!(TitansMode::from_label(mode.label()), Some(mode));
        }
        assert_eq!(TitansMode::from_label("nope"), None);
        // Defaults.
        let cfg = TitansConfig::new(8);
        assert_eq!(cfg.mem_hidden, 16);
        assert_eq!(cfg.rank, 4);
        assert_eq!(cfg.persistent_tokens, 4);
        assert_eq!(cfg.mode, TitansMode::Mal);
        assert!(cfg.write_enabled);
        assert!(mem.state_bytes() > 0);
    }

    #[test]
    fn nonfinite_loss_does_not_poison_ema_or_memory() {
        let mut mem = TitansMemory::new(3, TitansConfig::new(8)).unwrap();
        let k = vec![0.1; 8];
        let v = vec![0.2; 8];
        mem.present(&k, &v);
        let ema_before = mem.surprise_ema();
        let params_before = mem.params_flat();
        // MSE overflows f32: loss is infinite.
        let huge = vec![1.0e30; 8];
        let report = mem.present(&huge, &huge);
        assert!(!report.wrote, "non-finite loss must skip the write");
        assert!(mem.surprise_ema().is_finite());
        assert_eq!(mem.surprise_ema(), ema_before, "EMA must not be poisoned");
        assert_eq!(mem.params_flat(), params_before, "memory untouched");
        // State still round-trips and keeps working afterwards.
        let restored = TitansMemory::from_bytes(&mem.to_bytes()).unwrap();
        assert_eq!(restored, mem);
        let mut mem = restored;
        let report = mem.present(&k, &vec![-0.3; 8]);
        assert!(report.surprise.is_finite());
        assert!(mem.surprise_ema().is_finite());
        assert!(TitansMemory::from_bytes(&mem.to_bytes()).is_ok());
    }

    #[test]
    fn from_bytes_rejects_negative_ema_and_absurd_gate() {
        let mem = TitansMemory::new(4, TitansConfig::new(8)).unwrap();
        let bytes = mem.to_bytes();
        // EMA is the f32 before writes/seen/CRC (last 24 bytes).
        // fix_crc after each mutation: semantic validation must fire.
        let mut neg_ema = bytes.clone();
        let n = neg_ema.len();
        neg_ema[n - 24..n - 20].copy_from_slice(&(-1.0f32).to_le_bytes());
        fix_crc(&mut neg_ema);
        assert!(TitansMemory::from_bytes(&neg_ema).is_err());
        // surprise_threshold at 38, gate_frac at 42.
        let mut absurd_threshold = bytes.clone();
        absurd_threshold[38..42].copy_from_slice(&1.0e30f32.to_le_bytes());
        fix_crc(&mut absurd_threshold);
        assert!(TitansMemory::from_bytes(&absurd_threshold).is_err());
        let mut absurd_gate = bytes.clone();
        absurd_gate[42..46].copy_from_slice(&1.0e30f32.to_le_bytes());
        fix_crc(&mut absurd_gate);
        assert!(TitansMemory::from_bytes(&absurd_gate).is_err());
        let mut bad_cfg = TitansConfig::new(8);
        bad_cfg.surprise_threshold = 1.0e30;
        assert!(bad_cfg.validate().is_err());
        bad_cfg = TitansConfig::new(8);
        bad_cfg.gate_frac = -0.5;
        assert!(bad_cfg.validate().is_err());
    }

    #[test]
    fn sttn0002_crc_and_sttn0001_legacy_load() {
        let mut mem = TitansMemory::new(9, TitansConfig::new(8)).unwrap();
        let mut rng = Rng(31);
        for _ in 0..5 {
            let k = rand_vec(&mut rng, 8, 0.7);
            let v = rand_vec(&mut rng, 8, 0.7);
            mem.present(&k, &v);
        }
        let bytes = mem.to_bytes();
        assert_eq!(&bytes[..8], b"STTN0002");
        assert_eq!(TitansMemory::from_bytes(&bytes).unwrap(), mem);
        // Legacy STTN0001: same payload, magic/version downgraded,
        // no CRC trailer. Must load identically (migration path).
        let mut legacy = bytes[..bytes.len() - 4].to_vec();
        legacy[..8].copy_from_slice(b"STTN0001");
        legacy[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(TitansMemory::from_bytes(&legacy).unwrap(), mem);
        // Corruption of payload or CRC, and truncation (incl. losing
        // only the CRC), all fail closed on the new format.
        let mut corrupt = bytes.clone();
        corrupt[60] ^= 0x01;
        assert!(TitansMemory::from_bytes(&corrupt).is_err());
        let mut corrupt_crc = bytes.clone();
        let n = corrupt_crc.len();
        corrupt_crc[n - 1] ^= 0x01;
        assert!(TitansMemory::from_bytes(&corrupt_crc).is_err());
        assert!(TitansMemory::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(TitansMemory::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        // Downgrade relabels cannot bypass the CRC: magic-only flip
        // hits the inner-version check; magic+version flip leaves
        // the CRC as trailing bytes.
        let mut relabel = bytes.clone();
        relabel[..8].copy_from_slice(b"STTN0001");
        assert!(TitansMemory::from_bytes(&relabel).is_err());
        relabel[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert!(TitansMemory::from_bytes(&relabel).is_err());
        // In-place setters preserve state and validate.
        let mut mem2 = mem.clone();
        mem2.set_surprise_threshold(0.25).unwrap();
        assert_eq!(mem2.config().surprise_threshold, 0.25);
        assert_eq!(mem2.params_flat(), mem.params_flat());
        assert_eq!((mem2.writes(), mem2.seen()), (mem.writes(), mem.seen()));
        assert!(mem2.set_surprise_threshold(f32::NAN).is_err());
        assert_eq!(mem2.config().surprise_threshold, 0.25);
        mem2.set_mode_write_enabled(TitansMode::Mag, false).unwrap();
        assert_eq!(mem2.config().mode, TitansMode::Mag);
        assert!(!mem2.config().write_enabled);
        assert_eq!(
            TitansMemory::from_bytes(&mem2.to_bytes()).unwrap(),
            mem2
        );
    }

    #[test]
    fn counters_saturate_instead_of_overflowing() {
        let mut mem = TitansMemory::new(5, TitansConfig::new(8)).unwrap();
        let block = mem.online_memory_params();
        let momentum = mem.momentum();
        mem.set_online_state(&block, &momentum, 0.0, u64::MAX, u64::MAX)
            .unwrap();
        let report = mem.present(&vec![0.1; 8], &vec![0.9; 8]);
        assert_eq!(mem.seen(), u64::MAX);
        if report.wrote {
            assert_eq!(mem.writes(), u64::MAX);
        }
    }
}
