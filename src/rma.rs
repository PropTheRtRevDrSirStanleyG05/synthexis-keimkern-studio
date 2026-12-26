//! Recurrent Memory Array (RMA) component for the Chimera stack
//! (self-contained).
//!
//! Stanley directive (2026-12-25): full Chimera+TITANs implementation.
//! "RMA" is undefined elsewhere in this repo (only NARMA hits), so this
//! module defines it, in the spirit of recurrent memory-array /
//! memory-augmented recurrent architectures (slot-array memories with
//! content-addressed read/write and a recurrent controller, cf. the
//! RMA line of work and Neural Turing Machine / DNC-style addressing):
//!
//! **Definition used here.** An array of `S` memory slots, each
//! `dim`-wide, with learned slot keys `K[s]`, a recurrent controller
//! state `c`, and per-step:
//! 1. Controller: `c' = tanh(Wc x + Uc c + bc)`.
//! 2. Read (before write, so a cue retrieves *past* content):
//!    `q = Wq c' + bq`, addressing
//!    `a_read = softmax(temp * (K q) / sqrt(dim))`,
//!    `context = sum_s a_read[s] * slot[s]`.
//! 3. Write (when `write_enabled`): `k = Wk c' + bk`,
//!    `a_write = softmax(temp * (K k) / sqrt(dim) - beta * usage)`,
//!    where `usage[s]` is a normalized EMA of past write addressing
//!    and `beta = 2*sigmoid(beta_raw)` is a learned least-used bias
//!    strength steering writes toward fresher slots.
//!    `v = Wv x + bv`, scalar write gate `g = sigmoid(wg . c' + bg)`,
//!    per-slot update rate `u_s = g * a_write[s]`, and
//!    `slot[s] <- (1 - decay_s) * (1 - u_s) * slot[s] + u_s * v`,
//!    with learned per-slot forgetting `decay_s = 0.1*sigmoid(raw_s)`.
//!    `usage <- 0.95*usage + 0.05*a_write`.
//! 4. Output: `out = x + Wo context + bo` (unit residual scale).
//!
//! When `write_enabled` is false, content writes and usage updates
//! stop but passive per-slot decay still applies (forgetting is not a
//! write); the controller and read path keep running.
//!
//! Honest relationship to attention: the softmax addressing is
//! attention-*shaped*, but it addresses a fixed-size slot array
//! (`S` slots, constant state regardless of sequence length), not a
//! growing sequence KV cache. That is the Chimera constraint this
//! respects: no KV cache, state size independent of T. It is memory
//! addressing over learned keys, in the same family as the Titans
//! persistent-token mix.
//!
//! Learned (outer/checkpoint) params: slot keys, initial slot
//! contents, controller input/recurrent projections, q/k/v/out
//! projections, write-gate vector, per-slot decay raws, usage-bias
//! raw, log-temperature (`temp = exp(clamp(log_temp, -6, 6))`, init ~3 so addressing
//! is usefully sharp before outer training). Online state: slot
//! contents, usage, controller state, step counter. `reset_online`
//! restores slots to the learned initial contents and zeroes
//! usage/controller.
//!
//! `forward_sequence` is stateless w.r.t. `self` (writes evolve
//! inside the sequence from the current state; `self` unchanged).
//! `backward` replays the sequence on a reverse-mode tape with fused
//! vector blocks — the same generic step code runs over `f32` for
//! forward and tape variables for backward, each linear/elementwise
//! map is one fused tape block whose backward applies its exact
//! Jacobian — giving exact `d_inputs` / `d_params_flat` through
//! addressing, slot updates, usage, decay, and the controller
//! recurrence within the sequence. No straight-through identity.
//! Tape cost is O(T * (dim + S*dim)) nodes (the O(dim^2 + S*dim)
//! work per step is tight loops inside the blocks, not per-element
//! nodes); tiny-model scale. Fused evaluation changes only
//! floating-point summation order at f32 rounding scale, gated by
//! the finite-difference test.
//!
//! Inputs must be finite and correctly sized (asserted). Slot
//! contents are convex combinations of written values decayed toward
//! zero, so for bounded inputs outputs stay bounded. No paper-parity
//! claim: real mechanism, tiny scale, adaptations as documented.
//!
//! Self-contained: std only, no `crate::` imports.

use std::ops::Range;

// ------------------------------------------------------------------ RNG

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

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// ------------------------------------------------------------------ config

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmaConfig {
    pub dim: usize,
    pub slots: usize,
    pub write_enabled: bool,
}
impl RmaConfig {
    pub fn new(dim: usize) -> Self {
        RmaConfig {
            dim,
            slots: 16,
            write_enabled: true,
        }
    }
    pub fn validate(self) -> Result<(), String> {
        if !(1..=512).contains(&self.dim) {
            return Err(format!("rma dim {} out of 1..=512", self.dim));
        }
        if !(1..=256).contains(&self.slots) {
            return Err(format!("rma slots {} out of 1..=256", self.slots));
        }
        Ok(())
    }
}

// ------------------------------------------------------------- param layout

/// Flat layout (checkpoint / `params_flat` order): slot keys, initial
/// slot contents, controller Wc/bc/Uc, q/k/v/out projections + biases,
/// write-gate w/b, per-slot decay raws, usage-bias raw, log-temp.
struct Layout {
    slot_keys: Range<usize>, // S x d
    slot_init: Range<usize>, // S x d
    wc: Range<usize>,        // d x d
    bc: Range<usize>,        // d
    uc: Range<usize>,        // d x d
    wq: Range<usize>,
    bq: Range<usize>,
    wk: Range<usize>,
    bk: Range<usize>,
    wv: Range<usize>,
    bv: Range<usize>,
    wo: Range<usize>,
    bo: Range<usize>,
    gate_w: Range<usize>,         // d
    gate_b: Range<usize>,         // 1
    decay_raw: Range<usize>,      // S
    usage_beta_raw: Range<usize>, // 1
    log_temp: Range<usize>,       // 1
    total: usize,
}
fn layout(cfg: &RmaConfig) -> Layout {
    let (d, s) = (cfg.dim, cfg.slots);
    let mut o = 0usize;
    let mut take = |n: usize| {
        let range = o..o + n;
        o += n;
        range
    };
    let slot_keys = take(s * d);
    let slot_init = take(s * d);
    let wc = take(d * d);
    let bc = take(d);
    let uc = take(d * d);
    let wq = take(d * d);
    let bq = take(d);
    let wk = take(d * d);
    let bk = take(d);
    let wv = take(d * d);
    let bv = take(d);
    let wo = take(d * d);
    let bo = take(d);
    let gate_w = take(d);
    let gate_b = take(1);
    let decay_raw = take(s);
    let usage_beta_raw = take(1);
    let log_temp = take(1);
    Layout {
        total: log_temp.end,
        slot_keys,
        slot_init,
        wc,
        bc,
        uc,
        wq,
        bq,
        wk,
        bk,
        wv,
        bv,
        wo,
        bo,
        gate_w,
        gate_b,
        decay_raw,
        usage_beta_raw,
        log_temp,
    }
}

// ------------------------------------------------- scalar ops (f32 / tape)

/// The step computation is written once, generic over this trait:
/// plain `f32` for inference, tape variables for exact backward.
///
/// The vector primitives are the performance-critical part. On the
/// tape each one is a single fused block (one output node per output
/// element, with the block's backward applying the exact Jacobian of
/// the whole linear/elementwise map in tight loops) instead of one
/// scalar Mul/Add node per matrix element. This changes only
/// floating-point summation order in a few places (e.g. the
/// temperature scale is folded into one scalar); the
/// finite-difference gradient test is the gate.
trait Ops {
    type V: Copy;
    fn sigmoid(&mut self, a: Self::V) -> Self::V;
    fn exp(&mut self, a: Self::V) -> Self::V;
    /// Clamp a scalar to `[lo, hi]` (exact subgradient on the tape).
    fn clamp(&mut self, a: Self::V, lo: f32, hi: f32) -> Self::V;
    fn scale(&mut self, a: Self::V, s: f32) -> Self::V;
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
    /// Used for the slot-array read `context = slots^T a_read`.
    fn matvec_t(&mut self, w: &[Self::V], rows: usize, cols: usize, x: &[Self::V]) -> Vec<Self::V>;
    /// `a + b` elementwise.
    fn add_vec(&mut self, a: &[Self::V], b: &[Self::V]) -> Vec<Self::V>;
    fn softmax(&mut self, scores: &[Self::V]) -> Vec<Self::V>;
    /// `scalar * a` elementwise, scalar is a variable.
    fn scale_vec_var(&mut self, scalar: Self::V, a: &[Self::V]) -> Vec<Self::V>;
    /// `s1 * a + s2 * b` elementwise, scalars are variables.
    fn lincomb_var_vec(
        &mut self,
        s1: Self::V,
        a: &[Self::V],
        s2: Self::V,
        b: &[Self::V],
    ) -> Vec<Self::V>;
    /// `c1 * a + c2 * b` elementwise, constant coefficients.
    fn lincomb_const_vec(&mut self, a: &[Self::V], b: &[Self::V], c1: f32, c2: f32)
        -> Vec<Self::V>;
    fn tanh_vec(&mut self, a: &[Self::V]) -> Vec<Self::V>;
    /// `s * sigmoid(a)` elementwise, constant s.
    fn sigmoid_scale_vec(&mut self, a: &[Self::V], s: f32) -> Vec<Self::V>;
    /// Gated slot write over the whole array (rows = slots,
    /// cols = dim): `slot' = (1-decay)(1-u) * slot + u * v`, with
    /// per-slot `decay`/`u` and shared value vector `v`.
    fn slot_update(
        &mut self,
        decay: &[Self::V],
        u: &[Self::V],
        slots: &[Self::V],
        v: &[Self::V],
        dim: usize,
    ) -> Vec<Self::V>;
    /// Passive per-slot decay: `slot' = (1-decay) * slot`.
    fn row_decay(&mut self, decay: &[Self::V], slots: &[Self::V], dim: usize) -> Vec<Self::V>;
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
    fn sigmoid(&mut self, a: f32) -> f32 {
        sigmoid(a)
    }
    fn exp(&mut self, a: f32) -> f32 {
        a.exp()
    }
    fn clamp(&mut self, a: f32, lo: f32, hi: f32) -> f32 {
        a.clamp(lo, hi)
    }
    fn scale(&mut self, a: f32, s: f32) -> f32 {
        a * s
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
    fn add_vec(&mut self, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out[i] = a[i] + b[i];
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
    fn scale_vec_var(&mut self, scalar: f32, a: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out[i] = scalar * a[i];
            i += 1;
        }
        out
    }
    fn lincomb_var_vec(&mut self, s1: f32, a: &[f32], s2: f32, b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out[i] = s1 * a[i] + s2 * b[i];
            i += 1;
        }
        out
    }
    fn lincomb_const_vec(&mut self, a: &[f32], b: &[f32], c1: f32, c2: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out[i] = c1 * a[i] + c2 * b[i];
            i += 1;
        }
        out
    }
    fn tanh_vec(&mut self, a: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out[i] = a[i].tanh();
            i += 1;
        }
        out
    }
    fn sigmoid_scale_vec(&mut self, a: &[f32], s: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out[i] = s * sigmoid(a[i]);
            i += 1;
        }
        out
    }
    fn slot_update(
        &mut self,
        decay: &[f32],
        u: &[f32],
        slots: &[f32],
        v: &[f32],
        dim: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; slots.len()];
        let mut slot = 0;
        while slot < decay.len() {
            let keep = (1.0 - decay[slot]) * (1.0 - u[slot]);
            let mut i = 0;
            while i < dim {
                out[slot * dim + i] = keep * slots[slot * dim + i] + u[slot] * v[i];
                i += 1;
            }
            slot += 1;
        }
        out
    }
    fn row_decay(&mut self, decay: &[f32], slots: &[f32], dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; slots.len()];
        let mut slot = 0;
        while slot < decay.len() {
            let keep = 1.0 - decay[slot];
            let mut i = 0;
            while i < dim {
                out[slot * dim + i] = keep * slots[slot * dim + i];
                i += 1;
            }
            slot += 1;
        }
        out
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
// builds (params slice, block outputs, inputs, initial state) is
// already one, and `ensure_consecutive` materializes identity Copy
// nodes for any assembled vector that is not. Constant coefficients
// live in `const_pool`.

const NO_INPUT: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    MatVec,          // inp: W, x, bias?
    MatVecT,         // inp: W, x
    AddVec,          // inp: a, b
    Softmax,         // inp: scores
    ScaleVecVar,     // inp: a, scalar
    LinCombVarVec,   // inp: a, b, s1, s2
    LinCombConstVec, // inp: a, b; const_pool: [c1, c2]
    TanhVec,         // inp: a
    SigmoidScaleVec, // inp: a; const_pool: [s]
    SlotUpdate,      // inp: decay, u, slots, v; rows = slots, cols = dim
    RowDecay,        // inp: decay, slots; rows = slots, cols = dim
    AddConstVec,     // inp: a; const_pool: deltas
}

#[derive(Clone, Copy)]
struct Block {
    kind: BlockKind,
    rows: u32,
    cols: u32,
    out_start: u32,
    out_len: u32,
    inp: [u32; 4],
    const_off: u32,
}

#[derive(Clone, Copy)]
enum Op {
    Input,
    Const,
    Copy,
    Sigmoid,
    Exp,
    Clamp(f32, f32),
    Scale(f32),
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
        inp: [u32; 4],
        const_off: u32,
        out_vals: Vec<f32>,
    ) -> Vec<usize> {
        assert!(!out_vals.is_empty(), "rma fused block with no outputs");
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
    /// `a + deltas` elementwise (initial slots = slot_init params +
    /// constant online delta, matching `set_params_flat` semantics).
    fn add_const_vec(&mut self, a: &[usize], deltas: &[f32]) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = a_vals[i] + deltas[i];
            i += 1;
        }
        let const_off = self.pool_consts(deltas);
        self.emit_block(
            BlockKind::AddConstVec,
            a.len(),
            1,
            [a_start, NO_INPUT, NO_INPUT, NO_INPUT],
            const_off,
            out_vals,
        )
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
                Op::Exp => {
                    let g = grads[i];
                    if g != 0.0 {
                        grads[node.a as usize] += g * self.vals[i];
                    }
                }
                Op::Clamp(lo, hi) => {
                    let g = grads[i];
                    let input = self.vals[node.a as usize];
                    if g != 0.0 && input > lo && input < hi {
                        grads[node.a as usize] += g;
                    }
                }
                Op::Scale(s) => {
                    let g = grads[i];
                    if g != 0.0 {
                        grads[node.a as usize] += g * s;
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
            BlockKind::MatVec => {
                let w_vals = &self.vals[a..a + rows * cols];
                let x_vals = &self.vals[b..b + cols];
                scratch2.clear();
                scratch2.resize(cols, 0.0);
                let mut i = 0;
                while i < rows {
                    let g = g_out[i];
                    if g != 0.0 {
                        let w_row = &w_vals[i * cols..(i + 1) * cols];
                        let g_row = &mut grads[a + i * cols..a + (i + 1) * cols];
                        let mut j = 0;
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
            BlockKind::MatVecT => {
                let w_vals = &self.vals[a..a + rows * cols];
                let x_vals = &self.vals[b..b + rows];
                let mut i = 0;
                while i < rows {
                    let w_row = &w_vals[i * cols..(i + 1) * cols];
                    let xi = x_vals[i];
                    let g_row = &mut grads[a + i * cols..a + (i + 1) * cols];
                    let mut gx = 0.0f32;
                    let mut j = 0;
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
                    grads[b + i] += gx;
                    i += 1;
                }
            }
            BlockKind::AddVec | BlockKind::AddConstVec => {
                let mut i = 0;
                while i < rows {
                    grads[a + i] += g_out[i];
                    if block.kind == BlockKind::AddVec {
                        grads[b + i] += g_out[i];
                    }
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
            BlockKind::ScaleVecVar => {
                let scalar = self.vals[b];
                let a_vals = &self.vals[a..a + rows];
                let mut d_scalar = 0.0f32;
                let mut i = 0;
                while i < rows {
                    grads[a + i] += g_out[i] * scalar;
                    d_scalar += g_out[i] * a_vals[i];
                    i += 1;
                }
                grads[b] += d_scalar;
            }
            BlockKind::LinCombVarVec => {
                let s1 = self.vals[block.inp[2] as usize];
                let s2 = self.vals[block.inp[3] as usize];
                let a_vals = &self.vals[a..a + rows];
                let b_vals = &self.vals[b..b + rows];
                let mut d_s1 = 0.0f32;
                let mut d_s2 = 0.0f32;
                let mut i = 0;
                while i < rows {
                    grads[a + i] += g_out[i] * s1;
                    grads[b + i] += g_out[i] * s2;
                    d_s1 += g_out[i] * a_vals[i];
                    d_s2 += g_out[i] * b_vals[i];
                    i += 1;
                }
                grads[block.inp[2] as usize] += d_s1;
                grads[block.inp[3] as usize] += d_s2;
            }
            BlockKind::LinCombConstVec => {
                let off = block.const_off as usize;
                let (c1, c2) = (self.const_pool[off], self.const_pool[off + 1]);
                let mut i = 0;
                while i < rows {
                    grads[a + i] += g_out[i] * c1;
                    grads[b + i] += g_out[i] * c2;
                    i += 1;
                }
            }
            BlockKind::TanhVec => {
                let out_vals = &self.vals[out_start..out_start + rows];
                let mut i = 0;
                while i < rows {
                    let v = out_vals[i];
                    grads[a + i] += g_out[i] * (1.0 - v * v);
                    i += 1;
                }
            }
            BlockKind::SigmoidScaleVec => {
                let s = self.const_pool[block.const_off as usize];
                let out_vals = &self.vals[out_start..out_start + rows];
                let mut i = 0;
                while i < rows {
                    // out = s * sigmoid(a), so sigmoid(a) = out / s.
                    let sig = out_vals[i] / s;
                    grads[a + i] += g_out[i] * s * sig * (1.0 - sig);
                    i += 1;
                }
            }
            BlockKind::SlotUpdate => {
                let c = block.inp[2] as usize;
                let d_in = block.inp[3] as usize;
                let decay_vals = &self.vals[a..a + rows];
                let u_vals = &self.vals[b..b + rows];
                let slot_vals = &self.vals[c..c + rows * cols];
                let v_vals = &self.vals[d_in..d_in + cols];
                scratch2.clear();
                scratch2.resize(cols, 0.0);
                let mut slot = 0;
                while slot < rows {
                    let keep = (1.0 - decay_vals[slot]) * (1.0 - u_vals[slot]);
                    let mut d_keep = 0.0f32;
                    let mut d_u_write = 0.0f32;
                    let slot_row = &slot_vals[slot * cols..(slot + 1) * cols];
                    let g_row = &mut grads[c + slot * cols..c + (slot + 1) * cols];
                    let u_v = u_vals[slot];
                    let mut i = 0;
                    while i + 8 <= cols {
                        let ga: &[f32; 8] = g_out[slot * cols + i..slot * cols + i + 8]
                            .try_into()
                            .unwrap();
                        let sa: &[f32; 8] = slot_row[i..i + 8].try_into().unwrap();
                        let va: &[f32; 8] = v_vals[i..i + 8].try_into().unwrap();
                        d_keep += ga[0] * sa[0];
                        d_keep += ga[1] * sa[1];
                        d_keep += ga[2] * sa[2];
                        d_keep += ga[3] * sa[3];
                        d_keep += ga[4] * sa[4];
                        d_keep += ga[5] * sa[5];
                        d_keep += ga[6] * sa[6];
                        d_keep += ga[7] * sa[7];
                        d_u_write += ga[0] * va[0];
                        d_u_write += ga[1] * va[1];
                        d_u_write += ga[2] * va[2];
                        d_u_write += ga[3] * va[3];
                        d_u_write += ga[4] * va[4];
                        d_u_write += ga[5] * va[5];
                        d_u_write += ga[6] * va[6];
                        d_u_write += ga[7] * va[7];
                        g_row[i] += ga[0] * keep;
                        g_row[i + 1] += ga[1] * keep;
                        g_row[i + 2] += ga[2] * keep;
                        g_row[i + 3] += ga[3] * keep;
                        g_row[i + 4] += ga[4] * keep;
                        g_row[i + 5] += ga[5] * keep;
                        g_row[i + 6] += ga[6] * keep;
                        g_row[i + 7] += ga[7] * keep;
                        scratch2[i] += ga[0] * u_v;
                        scratch2[i + 1] += ga[1] * u_v;
                        scratch2[i + 2] += ga[2] * u_v;
                        scratch2[i + 3] += ga[3] * u_v;
                        scratch2[i + 4] += ga[4] * u_v;
                        scratch2[i + 5] += ga[5] * u_v;
                        scratch2[i + 6] += ga[6] * u_v;
                        scratch2[i + 7] += ga[7] * u_v;
                        i += 8;
                    }
                    while i < cols {
                        let g = g_out[slot * cols + i];
                        d_keep += g * slot_row[i];
                        d_u_write += g * v_vals[i];
                        g_row[i] += g * keep;
                        scratch2[i] += g * u_v;
                        i += 1;
                    }
                    // keep = (1-decay)(1-u)
                    grads[a + slot] -= d_keep * (1.0 - u_vals[slot]);
                    grads[b + slot] += d_u_write - d_keep * (1.0 - decay_vals[slot]);
                    slot += 1;
                }
                let mut i = 0;
                while i < cols {
                    grads[d_in + i] += scratch2[i];
                    i += 1;
                }
            }
            BlockKind::RowDecay => {
                let decay_vals = &self.vals[a..a + rows];
                let slot_vals = &self.vals[b..b + rows * cols];
                let mut slot = 0;
                while slot < rows {
                    let keep = 1.0 - decay_vals[slot];
                    let mut d_keep = 0.0f32;
                    let mut i = 0;
                    while i < cols {
                        let g = g_out[slot * cols + i];
                        d_keep += g * slot_vals[slot * cols + i];
                        grads[b + slot * cols + i] += g * keep;
                        i += 1;
                    }
                    grads[a + slot] -= d_keep;
                    slot += 1;
                }
            }
        }
    }
}

impl Ops for Tape {
    type V = usize;
    fn sigmoid(&mut self, a: usize) -> usize {
        let v = sigmoid(self.vals[a]);
        self.push_scalar(Op::Sigmoid, a, v)
    }
    fn exp(&mut self, a: usize) -> usize {
        let v = self.vals[a].exp();
        self.push_scalar(Op::Exp, a, v)
    }
    fn clamp(&mut self, a: usize, lo: f32, hi: f32) -> usize {
        let v = self.vals[a].clamp(lo, hi);
        self.push_scalar(Op::Clamp(lo, hi), a, v)
    }
    fn scale(&mut self, a: usize, s: f32) -> usize {
        let v = self.vals[a] * s;
        self.push_scalar(Op::Scale(s), a, v)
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
            [w_start, x_start, bias_start, NO_INPUT],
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
            [w_start, x_start, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn add_vec(&mut self, a: &[usize], b: &[usize]) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let b_start = self.ensure_consecutive(b);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let b_vals = &self.vals[b_start as usize..b_start as usize + b.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = a_vals[i] + b_vals[i];
            i += 1;
        }
        self.emit_block(
            BlockKind::AddVec,
            a.len(),
            1,
            [a_start, b_start, NO_INPUT, NO_INPUT],
            NO_INPUT,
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
            [a_start, NO_INPUT, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn scale_vec_var(&mut self, scalar: usize, a: &[usize]) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let scalar_v = self.vals[scalar];
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = scalar_v * a_vals[i];
            i += 1;
        }
        self.emit_block(
            BlockKind::ScaleVecVar,
            a.len(),
            1,
            [a_start, scalar as u32, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn lincomb_var_vec(&mut self, s1: usize, a: &[usize], s2: usize, b: &[usize]) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let b_start = self.ensure_consecutive(b);
        let (s1_v, s2_v) = (self.vals[s1], self.vals[s2]);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let b_vals = &self.vals[b_start as usize..b_start as usize + b.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = s1_v * a_vals[i] + s2_v * b_vals[i];
            i += 1;
        }
        self.emit_block(
            BlockKind::LinCombVarVec,
            a.len(),
            1,
            [a_start, b_start, s1 as u32, s2 as u32],
            NO_INPUT,
            out_vals,
        )
    }
    fn lincomb_const_vec(&mut self, a: &[usize], b: &[usize], c1: f32, c2: f32) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let b_start = self.ensure_consecutive(b);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let b_vals = &self.vals[b_start as usize..b_start as usize + b.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = c1 * a_vals[i] + c2 * b_vals[i];
            i += 1;
        }
        let const_off = self.pool_consts(&[c1, c2]);
        self.emit_block(
            BlockKind::LinCombConstVec,
            a.len(),
            1,
            [a_start, b_start, NO_INPUT, NO_INPUT],
            const_off,
            out_vals,
        )
    }
    fn tanh_vec(&mut self, a: &[usize]) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = a_vals[i].tanh();
            i += 1;
        }
        self.emit_block(
            BlockKind::TanhVec,
            a.len(),
            1,
            [a_start, NO_INPUT, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
    fn sigmoid_scale_vec(&mut self, a: &[usize], s: f32) -> Vec<usize> {
        let a_start = self.ensure_consecutive(a);
        let a_vals = &self.vals[a_start as usize..a_start as usize + a.len()];
        let mut out_vals = vec![0.0f32; a.len()];
        let mut i = 0;
        while i < a.len() {
            out_vals[i] = s * sigmoid(a_vals[i]);
            i += 1;
        }
        let const_off = self.pool_consts(&[s]);
        self.emit_block(
            BlockKind::SigmoidScaleVec,
            a.len(),
            1,
            [a_start, NO_INPUT, NO_INPUT, NO_INPUT],
            const_off,
            out_vals,
        )
    }
    fn slot_update(
        &mut self,
        decay: &[usize],
        u: &[usize],
        slots: &[usize],
        v: &[usize],
        dim: usize,
    ) -> Vec<usize> {
        let decay_start = self.ensure_consecutive(decay);
        let u_start = self.ensure_consecutive(u);
        let slots_start = self.ensure_consecutive(slots);
        let v_start = self.ensure_consecutive(v);
        let n_slots = decay.len();
        let mut out_vals = vec![0.0f32; slots.len()];
        let mut slot = 0;
        while slot < n_slots {
            let decay_v = self.vals[decay_start as usize + slot];
            let u_v = self.vals[u_start as usize + slot];
            let keep = (1.0 - decay_v) * (1.0 - u_v);
            let mut i = 0;
            while i < dim {
                out_vals[slot * dim + i] = keep * self.vals[slots_start as usize + slot * dim + i]
                    + u_v * self.vals[v_start as usize + i];
                i += 1;
            }
            slot += 1;
        }
        self.emit_block(
            BlockKind::SlotUpdate,
            n_slots,
            dim,
            [decay_start, u_start, slots_start, v_start],
            NO_INPUT,
            out_vals,
        )
    }
    fn row_decay(&mut self, decay: &[usize], slots: &[usize], dim: usize) -> Vec<usize> {
        let decay_start = self.ensure_consecutive(decay);
        let slots_start = self.ensure_consecutive(slots);
        let n_slots = decay.len();
        let mut out_vals = vec![0.0f32; slots.len()];
        let mut slot = 0;
        while slot < n_slots {
            let keep = 1.0 - self.vals[decay_start as usize + slot];
            let mut i = 0;
            while i < dim {
                out_vals[slot * dim + i] = keep * self.vals[slots_start as usize + slot * dim + i];
                i += 1;
            }
            slot += 1;
        }
        self.emit_block(
            BlockKind::RowDecay,
            n_slots,
            dim,
            [decay_start, slots_start, NO_INPUT, NO_INPUT],
            NO_INPUT,
            out_vals,
        )
    }
}

// ------------------------------------------------------- generic mechanism

struct SeqState<V> {
    slots: Vec<V>,      // S x d
    usage: Vec<V>,      // S
    controller: Vec<V>, // d
    steps: u64,
}

/// Full sequence step code, generic over f32 (forward) and tape
/// variables (backward). Read-before-write per step.
fn run_sequence<O: Ops>(
    ops: &mut O,
    cfg: &RmaConfig,
    lay: &Layout,
    params: &[O::V],
    mut state: SeqState<O::V>,
    inputs: &[Vec<O::V>],
) -> (Vec<Vec<O::V>>, SeqState<O::V>) {
    let (d, s) = (cfg.dim, cfg.slots);
    let keys = &params[lay.slot_keys.clone()];
    // Addressing scale temp/sqrt(d) folded into one scalar (was
    // temp * (raw / sqrt(d)) per score; rounding-scale difference).
    // log_temp is clamped before exp: a finite-but-huge stored
    // log_temp (corrupt/trained checkpoint) must not overflow exp
    // to inf and NaN the addressing softmax / slot state. The raw
    // parameter round-trips unchanged; only its effect is bounded
    // (temp in [e^-6, e^6], already essentially argmax at the top).
    let log_temp = ops.clamp(params[lay.log_temp.start], -6.0, 6.0);
    let temp = ops.exp(log_temp);
    let temp_scaled = ops.scale(temp, 1.0 / (d as f32).sqrt());
    let beta_sig = ops.sigmoid(params[lay.usage_beta_raw.start]);
    let beta = ops.scale(beta_sig, 2.0);
    let neg_beta = ops.scale(beta, -1.0);
    let decay = ops.sigmoid_scale_vec(&params[lay.decay_raw.clone()], 0.1);
    let mut outputs = Vec::with_capacity(inputs.len());
    for x in inputs {
        // 1. Recurrent controller.
        let wx = ops.matvec(
            &params[lay.wc.clone()],
            d,
            d,
            x,
            Some(&params[lay.bc.clone()]),
        );
        let uc = ops.matvec(&params[lay.uc.clone()], d, d, &state.controller, None);
        let c_sum = ops.add_vec(&wx, &uc);
        let c_new = ops.tanh_vec(&c_sum);
        state.controller = c_new.clone();
        // 2. Content-addressed read over the fixed slot array.
        let q = ops.matvec(
            &params[lay.wq.clone()],
            d,
            d,
            &c_new,
            Some(&params[lay.bq.clone()]),
        );
        let read_raw = ops.matvec(keys, s, d, &q, None);
        let read_scores = ops.scale_vec_var(temp_scaled, &read_raw);
        let a_read = ops.softmax(&read_scores);
        let context = ops.matvec_t(&state.slots, s, d, &a_read);
        // 3. Gated write into addressed slots (least-used bias), with
        // per-slot decay. Decay applies even when writes are disabled.
        if cfg.write_enabled {
            let k = ops.matvec(
                &params[lay.wk.clone()],
                d,
                d,
                &c_new,
                Some(&params[lay.bk.clone()]),
            );
            let write_raw = ops.matvec(keys, s, d, &k, None);
            let write_scores = ops.lincomb_var_vec(temp_scaled, &write_raw, neg_beta, &state.usage);
            let a_write = ops.softmax(&write_scores);
            let v = ops.matvec(
                &params[lay.wv.clone()],
                d,
                d,
                x,
                Some(&params[lay.bv.clone()]),
            );
            let gate_z = ops.matvec(
                &params[lay.gate_w.clone()],
                1,
                d,
                &c_new,
                Some(&params[lay.gate_b.clone()]),
            );
            let gate = ops.sigmoid(gate_z[0]);
            let u = ops.scale_vec_var(gate, &a_write);
            state.slots = ops.slot_update(&decay, &u, &state.slots, &v, d);
            state.usage = ops.lincomb_const_vec(&state.usage, &a_write, 0.95, 0.05);
        } else {
            state.slots = ops.row_decay(&decay, &state.slots, d);
        }
        state.steps = state.steps.saturating_add(1);
        // 4. Residual output.
        let projected = ops.matvec(
            &params[lay.wo.clone()],
            d,
            d,
            &context,
            Some(&params[lay.bo.clone()]),
        );
        let out = ops.add_vec(x, &projected);
        outputs.push(out);
    }
    (outputs, state)
}

// ------------------------------------------------------------------- struct

#[derive(Clone, Debug, PartialEq)]
pub struct RmaMixer {
    cfg: RmaConfig,
    seed: u64,
    params: Vec<f32>,
    slots: Vec<f32>,
    usage: Vec<f32>,
    controller: Vec<f32>,
    steps: u64,
}

/// Opaque forward cache: snapshot for exact replay in `backward`.
#[derive(Clone, Debug)]
pub struct RmaForwardCache {
    cfg: RmaConfig,
    inputs: Vec<Vec<f32>>,
    params: Vec<f32>,
    slots: Vec<f32>,
    usage: Vec<f32>,
    controller: Vec<f32>,
}

fn assert_vec(name: &str, v: &[f32], dim: usize) {
    assert_eq!(v.len(), dim, "rma {name} length {} != dim {dim}", v.len());
    assert!(v.iter().all(|x| x.is_finite()), "rma {name} must be finite");
}

impl RmaMixer {
    pub fn new(seed: u64, config: RmaConfig) -> Result<Self, String> {
        config.validate()?;
        let lay = layout(&config);
        let (d, s) = (config.dim, config.slots);
        let mut rng = Rng(seed ^ 0x726d_615f_3100_0001); // "rma_1"
        let mut params = vec![0f32; lay.total];
        // Slot keys: wide enough that addressing is sharp at init.
        for v in &mut params[lay.slot_keys.clone()] {
            *v = rng.gauss() * 0.8;
        }
        // Initial slot contents stay zero (learned from there).
        // Controller input + q/k/v/out projections: identity + noise.
        for range in [
            lay.wc.clone(),
            lay.wq.clone(),
            lay.wk.clone(),
            lay.wv.clone(),
            lay.wo.clone(),
        ] {
            for i in 0..d {
                for j in 0..d {
                    params[range.start + i * d + j] =
                        if i == j { 1.0 } else { 0.0 } + rng.gauss() * 0.05;
                }
            }
        }
        // Recurrent controller projection: small, cue identity dominates.
        let uc_scale = 0.3 / (d as f32).sqrt();
        for v in &mut params[lay.uc.clone()] {
            *v = rng.gauss() * uc_scale;
        }
        // Write gate: small weights, bias for gate ~0.73 at init.
        let gw_scale = 0.1 / (d as f32).sqrt();
        for v in &mut params[lay.gate_w.clone()] {
            *v = rng.gauss() * gw_scale;
        }
        params[lay.gate_b.start] = 1.0;
        // Per-slot decay: raw -2 => decay ~0.012/step at init.
        for v in &mut params[lay.decay_raw.clone()] {
            *v = -2.0 + rng.gauss() * 0.1;
        }
        params[lay.usage_beta_raw.start] = 0.0; // beta = 1
        params[lay.log_temp.start] = 3.0f32.ln(); // temp = 3
        let _ = s;
        Ok(RmaMixer {
            cfg: config,
            seed,
            slots: params[lay.slot_init.clone()].to_vec(),
            usage: vec![0.0; config.slots],
            controller: vec![0.0; config.dim],
            params,
            steps: 0,
        })
    }

    pub fn config(&self) -> RmaConfig {
        self.cfg
    }
    /// Set write-enabled in place (all state preserved). Replaces
    /// the old mutate-serialized-bytes pattern, which the SRMA0002
    /// CRC trailer would (correctly) reject.
    pub fn set_write_enabled(&mut self, write_enabled: bool) {
        self.cfg.write_enabled = write_enabled;
    }
    pub fn parameter_count(&self) -> usize {
        self.params.len()
    }
    /// Online state bytes: slots + usage + controller + counter.
    pub fn state_bytes(&self) -> usize {
        (self.slots.len() + self.usage.len() + self.controller.len()) * 4 + 8
    }
    pub fn steps(&self) -> u64 {
        self.steps
    }
    /// Per-slot usage EMA in [0, 1] (least-used write bias input).
    pub fn slot_usage(&self) -> Vec<f32> {
        self.usage.clone()
    }

    pub fn params_flat(&self) -> Vec<f32> {
        self.params.clone()
    }
    pub fn seed(&self) -> u64 { self.seed }
    /// Online slot contents (session state; slot_init in params is weights).
    pub fn slots(&self) -> Vec<f32> { self.slots.clone() }
    pub fn controller(&self) -> Vec<f32> { self.controller.clone() }
    /// Replace online state (slots + usage + controller + steps)
    /// without touching outer params. Fail-closed.
    pub fn set_online_state(&mut self, slots: &[f32], usage: &[f32], controller: &[f32], steps: u64) -> Result<(), String> {
        if slots.len() != self.slots.len() || usage.len() != self.usage.len() || controller.len() != self.controller.len() {
            return Err("rma online state shape mismatch".into());
        }
        if slots.iter().chain(controller.iter()).any(|x| !x.is_finite())
            || usage.iter().any(|u| !u.is_finite() || !(0.0..=1.0).contains(u)) {
            return Err("rma online state must be finite, usage in [0,1]".into());
        }
        self.slots.copy_from_slice(slots);
        self.usage.copy_from_slice(usage);
        self.controller.copy_from_slice(controller);
        self.steps = steps;
        Ok(())
    }
    /// Replace outer params. Slot contents shift by the slot_init
    /// delta (online-written delta over the learned initial contents
    /// is preserved, so `backward` gradient to slot_init is exact);
    /// usage / controller are untouched.
    pub fn set_params_flat(&mut self, params: &[f32]) -> Result<(), String> {
        if params.len() != self.params.len() {
            return Err(format!(
                "rma params length {} != {}",
                params.len(),
                self.params.len()
            ));
        }
        if params.iter().any(|x| !x.is_finite()) {
            return Err("rma params must be finite".into());
        }
        let lay = layout(&self.cfg);
        for i in 0..self.slots.len() {
            self.slots[i] += params[lay.slot_init.start + i] - self.params[lay.slot_init.start + i];
        }
        self.params.copy_from_slice(params);
        Ok(())
    }

    fn state_clone(&self) -> SeqState<f32> {
        SeqState {
            slots: self.slots.clone(),
            usage: self.usage.clone(),
            controller: self.controller.clone(),
            steps: self.steps,
        }
    }
    fn absorb(&mut self, state: SeqState<f32>) {
        self.slots = state.slots;
        self.usage = state.usage;
        self.controller = state.controller;
        self.steps = state.steps;
    }

    /// One inference step: controller update, read, gated write,
    /// residual output.
    pub fn step_stateful(&mut self, x: &[f32]) -> Vec<f32> {
        assert_vec("x", x, self.cfg.dim);
        let lay = layout(&self.cfg);
        let params = self.params.clone();
        let state = self.state_clone();
        let mut ops = Plain;
        let (mut outputs, state) =
            run_sequence(&mut ops, &self.cfg, &lay, &params, state, &[x.to_vec()]);
        self.absorb(state);
        outputs.pop().expect("one output")
    }

    /// Stateless sequence forward: writes evolve inside the sequence
    /// from the current state; `self` is unchanged.
    pub fn forward_sequence(&self, inputs: &[Vec<f32>]) -> (Vec<Vec<f32>>, RmaForwardCache) {
        for x in inputs {
            assert_vec("input", x, self.cfg.dim);
        }
        let lay = layout(&self.cfg);
        let params = self.params.clone();
        let state = self.state_clone();
        let mut ops = Plain;
        let (outputs, _state) = run_sequence(&mut ops, &self.cfg, &lay, &params, state, inputs);
        let cache = RmaForwardCache {
            cfg: self.cfg,
            inputs: inputs.to_vec(),
            params: self.params.clone(),
            slots: self.slots.clone(),
            usage: self.usage.clone(),
            controller: self.controller.clone(),
        };
        (outputs, cache)
    }

    /// Exact gradients of `sum_t d_outputs[t] . out[t]` w.r.t. inputs
    /// and `params_flat`, through addressing and slot updates within
    /// the sequence. Uses the cache snapshot, not current `self`.
    pub fn backward(
        &self,
        cache: &RmaForwardCache,
        d_outputs: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<f32>) {
        assert_eq!(
            d_outputs.len(),
            cache.inputs.len(),
            "rma d_outputs length != sequence length"
        );
        for dy in d_outputs {
            assert_vec("d_output", dy, cache.cfg.dim);
        }
        let cfg = cache.cfg;
        let lay = layout(&cfg);
        // Reserve tape capacity up front: fused blocks emit roughly
        // (slot array + projections + addressing) nodes per token.
        let t = cache.inputs.len();
        let per_token = cfg.slots * cfg.dim + 16 * cfg.dim + 8 * cfg.slots + 64;
        let node_cap = lay
            .total
            .saturating_add(t.saturating_mul(cfg.dim))
            .saturating_add(t.saturating_mul(per_token))
            .saturating_add(cfg.slots * cfg.dim + cfg.slots + cfg.dim);
        let mut tape = Tape::with_capacity(
            node_cap,
            t.saturating_mul(24) + 16,
            cfg.slots * cfg.dim + 16,
        );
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
        // Initial slots = slot_init params + constant online delta,
        // matching set_params_flat semantics exactly.
        let mut deltas: Vec<f32> = Vec::with_capacity(cache.slots.len());
        for (i, &cur) in cache.slots.iter().enumerate() {
            deltas.push(cur - cache.params[lay.slot_init.start + i]);
        }
        let slot_vars = tape.add_const_vec(&param_vars[lay.slot_init.clone()], &deltas);
        let mut usage_vars: Vec<usize> = Vec::with_capacity(cache.usage.len());
        for &v in &cache.usage {
            usage_vars.push(tape.constant(v));
        }
        let mut controller_vars: Vec<usize> = Vec::with_capacity(cache.controller.len());
        for &v in &cache.controller {
            controller_vars.push(tape.constant(v));
        }
        let state = SeqState {
            slots: slot_vars,
            usage: usage_vars,
            controller: controller_vars,
            steps: 0,
        };
        let (outputs, _state) =
            run_sequence(&mut tape, &cfg, &lay, &param_vars, state, &input_vars);
        let grads = tape.backward_seeded(&outputs, d_outputs);
        let d_inputs: Vec<Vec<f32>> = input_vars
            .iter()
            .map(|x| x.iter().map(|&v| grads[v]).collect())
            .collect();
        let d_params: Vec<f32> = param_vars.iter().map(|&v| grads[v]).collect();
        (d_inputs, d_params)
    }

    /// Slots back to learned initial contents; usage/controller zeroed.
    pub fn reset_online(&mut self) {
        let lay = layout(&self.cfg);
        self.slots = self.params[lay.slot_init.clone()].to_vec();
        self.usage.iter_mut().for_each(|v| *v = 0.0);
        self.controller.iter_mut().for_each(|v| *v = 0.0);
        self.steps = 0;
    }

    // ------------------------------------------------------ serialization

    /// Format SRMA0002: SRMA0001 payload (inner version 2) plus a
    /// CRC-32 trailer over all preceding bytes. SRMA0001 (inner
    /// version 1, no CRC) remains readable; see `from_bytes`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"SRMA0002");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&(self.cfg.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.cfg.slots as u32).to_le_bytes());
        out.push(self.cfg.write_enabled as u8);
        out.extend_from_slice(&(self.params.len() as u64).to_le_bytes());
        for p in &self.params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out.extend_from_slice(&(self.slots.len() as u64).to_le_bytes());
        for p in &self.slots {
            out.extend_from_slice(&p.to_le_bytes());
        }
        for p in &self.usage {
            out.extend_from_slice(&p.to_le_bytes());
        }
        for p in &self.controller {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out.extend_from_slice(&self.steps.to_le_bytes());
        let crc = crate::session_state::crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Fail-closed: magic, version, config bounds, exact lengths,
    /// finite values, usage in [0, 1], no trailing bytes.
    /// SRMA0002 additionally requires its CRC-32 trailer to match
    /// (checked before parsing, so corruption/truncation of a new
    /// file cannot load); legacy SRMA0001 has no CRC and loads as
    /// before. The inner version must match the magic, so relabeling
    /// a CRC'd file as legacy (or vice versa) is rejected.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("rma truncated".into());
        }
        let (body, want_version): (&[u8], u32) = match &bytes[..8] {
            b"SRMA0001" => (bytes, 1),
            b"SRMA0002" => {
                if bytes.len() < 12 {
                    return Err("rma truncated".into());
                }
                let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
                let want = u32::from_le_bytes(crc_bytes.try_into().unwrap());
                if crate::session_state::crc32(body) != want {
                    return Err("rma crc mismatch".into());
                }
                (body, 2)
            }
            _ => return Err("rma bad magic".into()),
        };
        let mut r = Reader { bytes: body, pos: 0 };
        r.take(8)?;
        if r.u32()? != want_version {
            return Err("rma unsupported version".into());
        }
        let seed = r.u64()?;
        let dim = r.u32()? as usize;
        let slots_n = r.u32()? as usize;
        let write_enabled = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err("rma bad write_enabled byte".into()),
        };
        let cfg = RmaConfig {
            dim,
            slots: slots_n,
            write_enabled,
        };
        cfg.validate()?;
        let lay = layout(&cfg);
        let params_len = r.u64()? as usize;
        if params_len != lay.total {
            return Err(format!(
                "rma params length {params_len} != expected {}",
                lay.total
            ));
        }
        let mut params = Vec::with_capacity(params_len);
        for _ in 0..params_len {
            params.push(r.f32()?);
        }
        let slots_len = r.u64()? as usize;
        if slots_len != cfg.slots * cfg.dim {
            return Err(format!(
                "rma slots length {slots_len} != expected {}",
                cfg.slots * cfg.dim
            ));
        }
        let mut slots = Vec::with_capacity(slots_len);
        for _ in 0..slots_len {
            slots.push(r.f32()?);
        }
        let mut usage = Vec::with_capacity(cfg.slots);
        for _ in 0..cfg.slots {
            usage.push(r.f32()?);
        }
        let mut controller = Vec::with_capacity(cfg.dim);
        for _ in 0..cfg.dim {
            controller.push(r.f32()?);
        }
        let steps = r.u64()?;
        if r.pos != body.len() {
            return Err("rma trailing bytes".into());
        }
        if params
            .iter()
            .chain(slots.iter())
            .chain(controller.iter())
            .any(|x| !x.is_finite())
        {
            return Err("rma non-finite state".into());
        }
        if usage
            .iter()
            .any(|u| !u.is_finite() || !(0.0..=1.0).contains(u))
        {
            return Err("rma usage out of [0,1]".into());
        }
        Ok(RmaMixer {
            cfg,
            seed,
            params,
            slots,
            usage,
            controller,
            steps,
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
            return Err("rma truncated".into());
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

    /// Recompute the SRMA0002 CRC trailer after a deliberate payload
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
    fn context_of(out: &[f32], x: &[f32]) -> Vec<f32> {
        out.iter().zip(x).map(|(o, xi)| o - xi).collect()
    }
    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb).max(1e-12)
    }

    #[test]
    fn write_then_query_recall() {
        let mut mem = RmaMixer::new(42, RmaConfig::new(8)).unwrap();
        let mut rng = Rng(1234);
        let a = rand_vec(&mut rng, 8, 1.0);
        let distractors: Vec<Vec<f32>> = (0..3).map(|_| rand_vec(&mut rng, 8, 1.0)).collect();
        // Baseline: first presentation reads empty slots.
        let out0 = mem.step_stateful(&a);
        let ctx0 = context_of(&out0, &a);
        let baseline_mse = mse(&ctx0, &a);
        // Interleave re-writes of A with distractors, then query A.
        for round in 0..3 {
            mem.step_stateful(&distractors[round]);
            mem.step_stateful(&a);
        }
        for dvec in &distractors {
            mem.step_stateful(dvec);
        }
        let out_q = mem.step_stateful(&a);
        let ctx_q = context_of(&out_q, &a);
        let recall_mse = mse(&ctx_q, &a);
        let zero_mse = mse(&vec![0.0; 8], &a);
        let cos = cosine(&ctx_q, &a);
        let usage = mem.slot_usage();
        println!(
            "rma recall: baseline_mse={baseline_mse:.4} recall_mse={recall_mse:.4} zero_mse={zero_mse:.4} cosine={cos:.3} usage_max={:.3} usage_min={:.3}",
            usage.iter().cloned().fold(f32::MIN, f32::max),
            usage.iter().cloned().fold(f32::MAX, f32::min),
        );
        assert!(
            recall_mse < zero_mse * 0.65,
            "recall {recall_mse} vs zero {zero_mse}"
        );
        assert!(
            recall_mse < baseline_mse,
            "recall {recall_mse} vs baseline {baseline_mse}"
        );
        assert!(cos > 0.5, "cosine {cos}");
        assert_eq!(usage.len(), 16);
        assert!(usage.iter().all(|u| (0.0..=1.0).contains(u)));
    }

    #[test]
    fn gradient_check_fd() {
        let mut cfg = RmaConfig::new(4);
        cfg.slots = 5;
        let mem = RmaMixer::new(7, cfg).unwrap();
        let mut rng = Rng(99);
        let inputs: Vec<Vec<f32>> = (0..3).map(|_| rand_vec(&mut rng, 4, 0.7)).collect();
        let d_outputs: Vec<Vec<f32>> = (0..3).map(|_| rand_vec(&mut rng, 4, 0.7)).collect();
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
                    "d_input[{t}][{i}] fd={fd} grad={}",
                    d_inputs[t][i]
                );
            }
        }
        let lay = layout(&cfg);
        let mut sample: Vec<usize> = Vec::new();
        for range in [
            &lay.slot_keys,
            &lay.slot_init,
            &lay.wc,
            &lay.bc,
            &lay.uc,
            &lay.wq,
            &lay.bq,
            &lay.wk,
            &lay.bk,
            &lay.wv,
            &lay.bv,
            &lay.wo,
            &lay.bo,
            &lay.gate_w,
            &lay.gate_b,
            &lay.decay_raw,
            &lay.usage_beta_raw,
            &lay.log_temp,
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
                "d_param[{idx}] fd={fd} grad={}",
                d_params[idx]
            );
        }
        println!("rma FD check: max_err={max_err:.6}");
    }

    #[test]
    fn decay_forgetting() {
        let mut mem = RmaMixer::new(11, RmaConfig::new(8)).unwrap();
        let mut rng = Rng(555);
        let a = rand_vec(&mut rng, 8, 1.0);
        for _ in 0..6 {
            mem.step_stateful(&a);
        }
        let out = mem.step_stateful(&a);
        let ctx_before = context_of(&out, &a);
        let mse_before = mse(&ctx_before, &a);
        // Force maximal per-slot decay and stop writes; passive decay
        // alone must erode the stored content toward zero.
        let lay = layout(&mem.cfg);
        let mut params = mem.params_flat();
        for v in &mut params[lay.decay_raw.clone()] {
            *v = 8.0; // decay -> 0.1/step
        }
        mem.set_params_flat(&params).unwrap();
        mem.cfg.write_enabled = false;
        let zero = vec![0.0; 8];
        for _ in 0..80 {
            mem.step_stateful(&zero);
        }
        let out_after = mem.step_stateful(&a);
        let ctx_after = context_of(&out_after, &a);
        let mse_after = mse(&ctx_after, &a);
        let norm_before: f32 = ctx_before.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_after: f32 = ctx_after.iter().map(|x| x * x).sum::<f32>().sqrt();
        println!(
            "rma decay: mse {mse_before:.4} -> {mse_after:.4}, context norm {norm_before:.4} -> {norm_after:.4}"
        );
        assert!(
            norm_after < norm_before * 0.25,
            "norm {norm_after} vs {norm_before}"
        );
        assert!(mse_after > mse_before, "mse {mse_after} vs {mse_before}");
    }

    #[test]
    fn ablation_write_enabled_differs_and_helps() {
        // Repeated patterns; target x + x (context retrieving the
        // stored pattern on repeats drives output toward 2x).
        let cfg = RmaConfig::new(8);
        let mut rng = Rng(2024);
        let patterns: Vec<Vec<f32>> = (0..4).map(|_| rand_vec(&mut rng, 8, 0.9)).collect();
        let inputs: Vec<Vec<f32>> = (0..48).map(|t| patterns[t % 4].clone()).collect();
        let targets: Vec<Vec<f32>> = inputs
            .iter()
            .map(|x| x.iter().map(|v| 2.0 * v).collect())
            .collect();
        let tail_mse = |write_enabled: bool| {
            let mut c = cfg;
            c.write_enabled = write_enabled;
            let mem = RmaMixer::new(5, c).unwrap();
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
            "rma ablation tail MSE: write_enabled={with_writes:.4} disabled={without_writes:.4}"
        );
        assert!(
            with_writes < without_writes * 0.75,
            "writes {with_writes} vs no writes {without_writes}"
        );
    }

    #[test]
    fn checkpoint_roundtrip_and_corruption_rejected() {
        let mut mem = RmaMixer::new(17, RmaConfig::new(8)).unwrap();
        let mut rng = Rng(8);
        for _ in 0..10 {
            let x = rand_vec(&mut rng, 8, 0.9);
            mem.step_stateful(&x);
        }
        let bytes = mem.to_bytes();
        let restored = RmaMixer::from_bytes(&bytes).unwrap();
        assert_eq!(restored, mem);
        assert_eq!(restored.slot_usage(), mem.slot_usage());
        assert!(RmaMixer::from_bytes(&[]).is_err());
        assert!(RmaMixer::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(RmaMixer::from_bytes(&trailing).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(RmaMixer::from_bytes(&bad_magic).is_err());
        let mut nan_param = bytes.clone();
        // Header is 37 bytes; first param f32 follows.
        nan_param[37..41].copy_from_slice(&f32::NAN.to_le_bytes());
        fix_crc(&mut nan_param);
        assert!(RmaMixer::from_bytes(&nan_param).is_err());
    }

    #[test]
    fn params_roundtrip_validation_stateless_reset() {
        let mut mem = RmaMixer::new(1, RmaConfig::new(8)).unwrap();
        let params = mem.params_flat();
        assert_eq!(params.len(), mem.parameter_count());
        mem.set_params_flat(&params).unwrap();
        assert_eq!(mem.params_flat(), params);
        assert!(mem.set_params_flat(&params[..params.len() - 1]).is_err());
        let mut nan = params.clone();
        nan[0] = f32::NAN;
        assert!(mem.set_params_flat(&nan).is_err());
        assert!(RmaConfig::new(0).validate().is_err());
        let mut bad = RmaConfig::new(8);
        bad.slots = 0;
        assert!(bad.validate().is_err());
        assert!(RmaMixer::new(0, bad).is_err());
        let cfg = RmaConfig::new(8);
        assert_eq!(cfg.slots, 16);
        assert!(cfg.write_enabled);
        assert!(mem.state_bytes() > 0);
        // forward_sequence leaves self unchanged.
        let mut rng = Rng(77);
        let x = rand_vec(&mut rng, 8, 0.9);
        mem.step_stateful(&x);
        let (params_before, usage_before, steps_before) =
            (mem.params_flat(), mem.slot_usage(), mem.steps());
        let inputs: Vec<Vec<f32>> = (0..5).map(|_| rand_vec(&mut rng, 8, 0.9)).collect();
        let (outs, _cache) = mem.forward_sequence(&inputs);
        assert_eq!(outs.len(), 5);
        assert_eq!(mem.params_flat(), params_before);
        assert_eq!(mem.slot_usage(), usage_before);
        assert_eq!(mem.steps(), steps_before);
        // reset_online restores initial state.
        mem.reset_online();
        assert_eq!(mem.steps(), 0);
        assert!(mem.slot_usage().iter().all(|u| *u == 0.0));
        let fresh = RmaMixer::new(1, RmaConfig::new(8)).unwrap();
        assert_eq!(mem.step_stateful(&x), fresh.clone().step_stateful(&x));
    }

    #[test]
    fn extreme_log_temp_effect_is_clamped_finite_and_round_trips() {
        // log_temp is the last parameter in the flat layout.
        for extreme in [1000.0f32, -1000.0, 1.0e30, -1.0e30] {
            let mut mem = RmaMixer::new(2, RmaConfig::new(8)).unwrap();
            let mut params = mem.params_flat();
            *params.last_mut().unwrap() = extreme;
            mem.set_params_flat(&params).unwrap();
            let out = mem.step_stateful(&vec![0.3; 8]);
            assert!(
                out.iter().all(|x| x.is_finite()),
                "log_temp={extreme} output must stay finite: {out:?}"
            );
            assert!(mem.slots().iter().all(|x| x.is_finite()));
            assert!(mem.slot_usage().iter().all(|x| x.is_finite()));
            // Raw parameter preserved; state round-trips.
            let restored = RmaMixer::from_bytes(&mem.to_bytes()).unwrap();
            assert_eq!(restored.params_flat(), mem.params_flat());
            let mut restored = restored;
            let out = restored.step_stateful(&vec![-0.2; 8]);
            assert!(out.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn srma0002_crc_and_srma0001_legacy_load() {
        let mut mem = RmaMixer::new(9, RmaConfig::new(8)).unwrap();
        let mut rng = Rng(31);
        for _ in 0..5 {
            mem.step_stateful(&rand_vec(&mut rng, 8, 0.9));
        }
        let bytes = mem.to_bytes();
        assert_eq!(&bytes[..8], b"SRMA0002");
        assert_eq!(RmaMixer::from_bytes(&bytes).unwrap(), mem);
        // Legacy SRMA0001: same payload, magic/version downgraded,
        // no CRC trailer. Must load identically (migration path).
        let mut legacy = bytes[..bytes.len() - 4].to_vec();
        legacy[..8].copy_from_slice(b"SRMA0001");
        legacy[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(RmaMixer::from_bytes(&legacy).unwrap(), mem);
        // Corruption/truncation of the new format fails closed.
        let mut corrupt = bytes.clone();
        corrupt[50] ^= 0x01;
        assert!(RmaMixer::from_bytes(&corrupt).is_err());
        let mut corrupt_crc = bytes.clone();
        let n = corrupt_crc.len();
        corrupt_crc[n - 1] ^= 0x01;
        assert!(RmaMixer::from_bytes(&corrupt_crc).is_err());
        assert!(RmaMixer::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(RmaMixer::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        // Downgrade relabels cannot bypass the CRC.
        let mut relabel = bytes.clone();
        relabel[..8].copy_from_slice(b"SRMA0001");
        assert!(RmaMixer::from_bytes(&relabel).is_err());
        relabel[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert!(RmaMixer::from_bytes(&relabel).is_err());
        // In-place setter preserves state.
        let mut mem2 = mem.clone();
        mem2.set_write_enabled(false);
        assert!(!mem2.config().write_enabled);
        assert_eq!(mem2.params_flat(), mem.params_flat());
        assert_eq!(mem2.steps(), mem.steps());
        assert_eq!(RmaMixer::from_bytes(&mem2.to_bytes()).unwrap(), mem2);
    }

    #[test]
    fn step_counter_saturates_instead_of_overflowing() {
        let mut mem = RmaMixer::new(6, RmaConfig::new(8)).unwrap();
        let (slots, usage, controller) = (mem.slots(), mem.slot_usage(), mem.controller());
        mem.set_online_state(&slots, &usage, &controller, u64::MAX)
            .unwrap();
        let out = mem.step_stateful(&vec![0.1; 8]);
        assert!(out.iter().all(|x| x.is_finite()));
        assert_eq!(mem.steps(), u64::MAX);
    }
}
