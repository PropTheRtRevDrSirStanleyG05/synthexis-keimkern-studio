//! Chimera conductor host: a small resident host backbone (SmolLM2-135M
//! 6bpw seed) whose residual stream is mixed, per layer, with MLP deltas
//! streamed from a seeded expert (Mellum MoE / Spark dense / SmolLM),
//! through dims-mismatch adapters, a safeguarded TTT bridge correction
//! (crate::ttt_bridge) and per-layer JEPA-energy gating.
//!
//! Stanley (2026-12-12), docs/conductor-host.md. Design constraints:
//! - Expert weights are NEVER reconstructed whole: SeedStreamer decodes
//!   only the row-chunk being multiplied (bounded chunk buffer), so a
//!   4.16 GB Mellum seed runs in a few hundred MB resident. For MoE only
//!   the router-selected experts' slices are decoded.
//! - Host attention/embedding/head stay resident (135M f32 ~ 514 MB);
//!   the conductor is the host backbone, experts contribute MLP deltas.
//! - Mixing: delta = (1-a_eff)*da + a_eff*bridge(norm_match(db, da)),
//!   a_eff = alpha * JEPA gate factor (aligned layers mix, others ~0).
//! - Adaptation: delta-loss via TttBridge::update (replay/anchor/
//!   surprise safeguards), or LM-loss via analytic gradients wrt
//!   (U, V, gate logit, adapter factors) given upstream dL/ddb'
//!   (bridge_lm_grad / DimAdapter::grad, finite-difference tested;
//!   end-to-end LM arm in examples/conductor_host_ppl.py).
//!
//! Not wired into lib.rs (contended by parallel work at landing time);
//! standalone harness: examples/conductor_host.rs declares the sibling
//! modules at crate root so the crate:: paths below resolve both ways.
//! To wire in: `pub mod conductor_host;` (needs ttt_bridge/jepa_bridge).

use crate::jepa_bridge::batch_cosine;
use crate::keimkern::{basis_block, mix64, trit_from_bits};
use crate::seedify::{open_seed_file, SeedFile2};
use crate::ttt_bridge::TttBridge;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

// ------------------------------------------------------------------ utils
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
pub fn rms_norm_rows(x: &[f32], w: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for t in 0..x.len() / dim {
        let row = &x[t * dim..(t + 1) * dim];
        let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..dim {
            out[t * dim + i] = row[i] * inv * w[i];
        }
    }
    out
}
/// out[T,rows] = x[T,cols] @ w[rows,cols]^T, w resident row-major.
pub fn matmul_t(x: &[f32], w: &[f32], t: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t * rows];
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        for tt in 0..t {
            let xr = &x[tt * cols..(tt + 1) * cols];
            let mut acc = [0.0f32; 8];
            let mut i = 0;
            while i + 8 <= cols {
                for l in 0..8 {
                    acc[l] += wr[i + l] * xr[i + l];
                }
                i += 8;
            }
            let mut s: f32 = acc.iter().sum();
            while i < cols {
                s += wr[i] * xr[i];
                i += 1;
            }
            out[tt * rows + r] = s;
        }
    }
    out
}
/// Per-token RMS norm-match db to da (scale treated as constant for
/// gradients, as in the Risk1 spike).
pub fn norm_match(db: &[f32], da: &[f32], dim: usize) -> Vec<f32> {
    let mut out = db.to_vec();
    for t in 0..db.len() / dim {
        let (b, a) = (&db[t * dim..(t + 1) * dim], &da[t * dim..(t + 1) * dim]);
        let rb = (b.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-6).sqrt();
        let ra = (a.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-6).sqrt();
        let s = ra / rb;
        for i in 0..dim {
            out[t * dim + i] *= s;
        }
    }
    out
}
pub fn peak_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // subnormal: normalize
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

// ------------------------------------------------------- streaming decode
/// Streaming .keimseed v2 decoder: decodes arbitrary element ranges /
/// row slices without materializing a tensor. Basis table is
/// cand*k*block f32 (128 KB at 256x8x16). Chunk buffer bounded by
/// chunk_elems. Decode math mirrors seedify::BasisSet::unpack_block
/// (verified against reconstruct_seed_tensor in the harness).
pub struct SeedStreamer {
    pub seed: SeedFile2,
    basis_c: Vec<f32>, // [(c*k+kk)*block + i]
    pub chunk_elems: usize,
    pub decoded_elems: u64,
    pub peak_chunk_bytes: usize,
}
impl SeedStreamer {
    pub fn open(path: &str) -> Result<Self, String> {
        let seed = open_seed_file(path)?;
        let cfg = &seed.cfg;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        let mut basis_c = vec![0.0f32; cand * k * block];
        for c in 0..cand {
            let s = mix64(cfg.master_seed ^ (c as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            for kk in 0..k {
                for i in 0..block {
                    basis_c[(c * k + kk) * block + i] =
                        trit_from_bits(basis_block(s, kk, 0, i / 32) >> ((i % 32) * 2));
                }
            }
        }
        Ok(Self {
            seed,
            basis_c,
            chunk_elems: 1 << 20, // 4 MB f32 chunk bound
            decoded_elems: 0,
            peak_chunk_bytes: 0,
        })
    }
    pub fn tensor_idx(&self, name: &str) -> Option<usize> {
        self.seed.tensors.iter().position(|t| t.name == name)
    }
    pub fn resident_bytes(&self) -> usize {
        self.basis_c.len() * 4 + self.chunk_elems * 4
    }
    fn unpack_block(&self, packed: &[u8], rec: &mut [f32]) {
        let cfg = &self.seed.cfg;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        let cand_bits = (usize::BITS - (cand - 1).leading_zeros()) as usize;
        let mut bitpos = 0usize;
        let mut get = |bits: usize, bitpos: &mut usize| -> u64 {
            let mut v = 0u64;
            for b in 0..bits {
                if packed[*bitpos / 8] >> (*bitpos % 8) & 1 == 1 {
                    v |= 1 << b;
                }
                *bitpos += 1;
            }
            v
        };
        let c = (get(cand_bits, &mut bitpos) as usize).min(cand - 1);
        let code = get(8, &mut bitpos) as u8;
        let scale = if code == 0 {
            0.0
        } else {
            ((code as f32 - 128.0) / 8.0).exp2()
        };
        let offset = 1i32 << (cfg.coeff_bits - 1);
        let mut q = [0i32; 16];
        for kk in 0..k {
            q[kk] = get(cfg.coeff_bits, &mut bitpos) as i32 - offset;
        }
        for i in 0..block {
            let mut pred = 0.0f32;
            for kk in 0..k {
                pred += q[kk] as f32 * scale * self.basis_c[(c * k + kk) * block + i];
            }
            rec[i] = pred;
        }
    }
    /// Decode elements [start, start+len) of a tensor (any alignment).
    pub fn decode_range(
        &mut self,
        tensor_idx: usize,
        start: usize,
        len: usize,
    ) -> Result<Vec<f32>, String> {
        let t = self
            .seed
            .tensors
            .get(tensor_idx)
            .ok_or_else(|| format!("tensor idx {tensor_idx} out of range"))?
            .clone();
        if start + len > t.numel() {
            return Err(format!(
                "decode_range {} [{start},+{len}) > numel {}",
                t.name,
                t.numel()
            ));
        }
        self.decoded_elems += len as u64;
        let mut f = std::fs::File::open(&self.seed.path).map_err(|e| e.to_string())?;
        if t.raw {
            f.seek(SeekFrom::Start(t.offset + start as u64 * 2))
                .map_err(|e| e.to_string())?;
            let mut raw = vec![0u8; len * 2];
            f.read_exact(&mut raw).map_err(|e| e.to_string())?;
            return Ok(raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect());
        }
        let cfg = self.seed.cfg.clone();
        let bpb = cfg.bytes_per_block();
        let first_block = start / cfg.block;
        let last_block = (start + len).div_ceil(cfg.block);
        let n_blocks = last_block - first_block;
        f.seek(SeekFrom::Start(t.offset + first_block as u64 * bpb as u64))
            .map_err(|e| e.to_string())?;
        let mut packed = vec![0u8; n_blocks * bpb];
        f.read_exact(&mut packed).map_err(|e| e.to_string())?;
        self.peak_chunk_bytes = self
            .peak_chunk_bytes
            .max(packed.len() + n_blocks * cfg.block * 4);
        let mut vals = vec![0.0f32; n_blocks * cfg.block];
        let mut rec = vec![0.0f32; cfg.block];
        for b in 0..n_blocks {
            let (lo, hi) = (b * cfg.block, (b + 1) * cfg.block);
            self.unpack_block(&packed[b * bpb..(b + 1) * bpb], &mut rec);
            vals[lo..hi].copy_from_slice(&rec);
        }
        let skip = start - first_block * cfg.block;
        Ok(vals[skip..skip + len].to_vec())
    }
    /// out[T,rows] = x[T,cols] @ W[row_start..row_start+rows, cols]^T,
    /// decoding W in bounded row chunks and discarding each chunk.
    pub fn matvec_rows(
        &mut self,
        tensor_idx: usize,
        row_start: usize,
        rows: usize,
        cols: usize,
        x: &[f32],
        t: usize,
    ) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; t * rows];
        let chunk_rows = (self.chunk_elems / cols.max(1)).max(1);
        let mut r0 = 0;
        while r0 < rows {
            let nr = chunk_rows.min(rows - r0);
            let w = self.decode_range(tensor_idx, (row_start + r0) * cols, nr * cols)?;
            let part = matmul_t(x, &w, t, nr, cols);
            for tt in 0..t {
                out[tt * rows + r0..tt * rows + r0 + nr]
                    .copy_from_slice(&part[tt * nr..(tt + 1) * nr]);
            }
            r0 += nr;
        }
        Ok(out)
    }
}

/// Max |streamed - reconstruct_seed_tensor| over a slice; harness check
/// that the streaming decoder is bit-faithful to seedify's own decode.
pub fn verify_streamer(
    path: &str,
    tensor_name: &str,
    start: usize,
    len: usize,
) -> Result<f32, String> {
    let mut st = SeedStreamer::open(path)?;
    let idx = st
        .tensor_idx(tensor_name)
        .ok_or_else(|| format!("no tensor {tensor_name}"))?;
    let mine = st.decode_range(idx, start, len)?;
    let full = crate::seedify::reconstruct_seed_tensor(&st.seed, idx)?;
    let mut max_diff = 0.0f32;
    for i in 0..len {
        max_diff = max_diff.max((mine[i] - full.data[start + i]).abs());
    }
    Ok(max_diff)
}

// ---------------------------------------------------------- dim adapters
/// Dims-mismatch adapter host_hidden <-> expert_hidden:
/// y = identity_pad(x) + (x @ A) @ B^T, A[in,rank], B[out,rank].
/// B zero-init => exact identity-pad at start (truncate or zero-pad),
/// so an untrained conductor degrades to the Risk1 identity bridge.
/// rank=0 => pure identity-pad, no trainable params.
#[derive(Clone, Debug)]
pub struct DimAdapter {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}
impl DimAdapter {
    pub fn new(in_dim: usize, out_dim: usize, rank: usize, seed: u64) -> Self {
        let mut s = seed ^ 0x2545_f491_4f6c_dd1d;
        let scale = 1.0 / (in_dim as f32).sqrt();
        let a: Vec<f32> = (0..in_dim * rank)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
            })
            .collect();
        Self {
            in_dim,
            out_dim,
            rank,
            a,
            b: vec![0.0; out_dim * rank],
        }
    }
    pub fn apply(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t * self.out_dim];
        let m = self.in_dim.min(self.out_dim);
        for tt in 0..t {
            out[tt * self.out_dim..tt * self.out_dim + m]
                .copy_from_slice(&x[tt * self.in_dim..tt * self.in_dim + m]);
        }
        if self.rank > 0 {
            // h[T,rank] = x @ A ; out += h @ B^T
            let mut h = vec![0.0f32; t * self.rank];
            for tt in 0..t {
                for j in 0..self.rank {
                    let mut acc = 0.0;
                    for i in 0..self.in_dim {
                        acc += x[tt * self.in_dim + i] * self.a[i * self.rank + j];
                    }
                    h[tt * self.rank + j] = acc;
                }
            }
            let corr = matmul_t(&h, &self.b, t, self.out_dim, self.rank);
            for i in 0..out.len() {
                out[i] += corr[i];
            }
        }
        out
    }
    /// Analytic grads wrt (A, B) given upstream dL/dy [T,out_dim].
    pub fn grad(&self, x: &[f32], t: usize, upstream: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (mut ga, mut gb) = (
            vec![0.0f32; self.in_dim * self.rank],
            vec![0.0f32; self.out_dim * self.rank],
        );
        if self.rank == 0 {
            return (ga, gb);
        }
        let mut h = vec![0.0f32; t * self.rank];
        for tt in 0..t {
            for j in 0..self.rank {
                let mut acc = 0.0;
                for i in 0..self.in_dim {
                    acc += x[tt * self.in_dim + i] * self.a[i * self.rank + j];
                }
                h[tt * self.rank + j] = acc;
            }
        }
        // gb[o,j] = sum_t upstream[t,o]*h[t,j]
        // dh[t,j] = sum_o upstream[t,o]*b[o,j]; ga[i,j] = sum_t x[t,i]*dh[t,j]
        for tt in 0..t {
            let mut dh = vec![0.0f32; self.rank];
            for o in 0..self.out_dim {
                let u = upstream[tt * self.out_dim + o];
                for j in 0..self.rank {
                    gb[o * self.rank + j] += u * h[tt * self.rank + j];
                    dh[j] += u * self.b[o * self.rank + j];
                }
            }
            for i in 0..self.in_dim {
                let xv = x[tt * self.in_dim + i];
                for j in 0..self.rank {
                    ga[i * self.rank + j] += xv * dh[j];
                }
            }
        }
        (ga, gb)
    }
    pub fn state_bytes_fp16(&self) -> usize {
        (self.a.len() + self.b.len()) * 2
    }
}

// ------------------------------------------------------------ JEPA gate
/// Per-layer JEPA-energy gate: energy = 1 - cos(db_corrected, da)
/// (latent-prediction-style alignment energy between expert delta and
/// host delta), EMA-tracked during adaptation. factor = exp(-E/tau):
/// aligned layers mix near alpha, orthogonal layers are gated to ~0.
/// Unseen layers (no adaptation yet) factor 1 (identity-bridge arm).
#[derive(Clone, Debug)]
pub struct JepaLayerGate {
    pub energy_ema: f32,
    pub seen: u64,
    pub tau: f32,
}
impl JepaLayerGate {
    pub fn new(tau: f32) -> Self {
        Self {
            energy_ema: 0.0,
            seen: 0,
            tau,
        }
    }
    pub fn observe(&mut self, db_corr: &[f32], da: &[f32], dim: usize) -> f32 {
        let energy = 1.0 - batch_cosine(db_corr, da, dim);
        if self.seen == 0 {
            self.energy_ema = energy;
        } else {
            self.energy_ema = 0.9 * self.energy_ema + 0.1 * energy;
        }
        self.seen += 1;
        energy
    }
    pub fn factor(&self) -> f32 {
        if self.seen == 0 {
            1.0
        } else {
            (-self.energy_ema / self.tau).exp().clamp(0.0, 1.0)
        }
    }
}

// ------------------------------------------------- LM-loss analytic grads
/// Analytic gradients of an LM loss L wrt one layer's bridge params,
/// given db [T,dim] (norm-matched expert delta, pre-bridge) and
/// upstream = dL/ddb' [T,dim] from backprop through the frozen host
/// above the injection point. db' = db + gate*(db@V)@U^T.
/// Returns (grad_U, grad_V, grad_gate_logit). Finite-difference tested.
/// This is the LM-loss counterpart of TttBridge::update's delta loss:
/// same params, next-token objective instead of delta imitation.
pub fn bridge_lm_grad(
    bridge: &TttBridge,
    db: &[f32],
    upstream: &[f32],
) -> (Vec<f32>, Vec<f32>, f32) {
    let (d, r) = (bridge.dim, bridge.rank);
    let t = db.len() / d;
    let gate = bridge.gate();
    // h = db @ V [T,r]; corr = h @ U^T [T,d]
    let mut h = vec![0.0f32; t * r];
    for tt in 0..t {
        for j in 0..r {
            let mut acc = 0.0;
            for i in 0..d {
                acc += db[tt * d + i] * bridge.v[i * r + j];
            }
            h[tt * r + j] = acc;
        }
    }
    let corr = matmul_t(&h, &bridge.u, t, d, r);
    let dgate: f32 = upstream.iter().zip(&corr).map(|(u, c)| u * c).sum();
    let ggate_logit = dgate * gate * (1.0 - gate);
    // gU[i,j] = gate * sum_t upstream[t,i]*h[t,j]
    // dh[t,j] = gate * sum_i upstream[t,i]*U[i,j]
    // gV[i,j] = sum_t db[t,i]*dh[t,j]
    let mut gu = vec![0.0f32; d * r];
    let mut gv = vec![0.0f32; d * r];
    for tt in 0..t {
        let mut dh = vec![0.0f32; r];
        for i in 0..d {
            let u = upstream[tt * d + i];
            for j in 0..r {
                gu[i * r + j] += gate * u * h[tt * r + j];
                dh[j] += gate * u * bridge.u[i * r + j];
            }
        }
        for i in 0..d {
            let xv = db[tt * d + i];
            for j in 0..r {
                gv[i * r + j] += xv * dh[j];
            }
        }
    }
    (gu, gv, ggate_logit)
}

/// One Adam step in place. m/v are moment buffers shaped like param.
pub fn adam_step(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    step: u64,
    lr: f32,
) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let bc1 = 1.0 - b1.powi(step as i32);
    let bc2 = 1.0 - b2.powi(step as i32);
    for i in 0..param.len() {
        let g = grad[i].clamp(-10.0, 10.0);
        m[i] = b1 * m[i] + (1.0 - b1) * g;
        v[i] = b2 * v[i] + (1.0 - b2) * g * g;
        param[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
    }
}

// ------------------------------------------------------------ expert MLP
#[derive(Clone, Debug)]
pub struct ExpertLayer {
    pub gate_idx: usize,
    pub up_idx: usize,
    pub down_idx: usize,
    pub router_idx: Option<usize>,
    pub experts: usize, // 1 = dense
}
/// Seeded MLP expert, streamed layer-by-layer. Supports GGUF dense
/// (blk.{l}.ffn_gate/up/down, Spark), GGUF MoE (blk.{l}.ffn_*_exps +
/// ffn_gate_inp router, Mellum) and HF dense
/// (model.layers.{l}.mlp.*_proj, SmolLM). Only norms are resident.
pub struct ExpertMlp {
    pub streamer: SeedStreamer,
    pub layers: Vec<ExpertLayer>,
    pub norms: Vec<Vec<f32>>,
    pub hidden: usize,
    pub inter: usize,
    pub topk: usize,
    pub name: String,
}
impl ExpertMlp {
    pub fn open(path: &str, topk: usize) -> Result<Self, String> {
        let mut streamer = SeedStreamer::open(path)?;
        let names: Vec<String> = streamer
            .seed
            .tensors
            .iter()
            .map(|t| t.name.clone())
            .collect();
        let shape = |st: &SeedStreamer, idx: usize| st.seed.tensors[idx].shape.clone();
        let mut layers = Vec::new();
        let mut norms = Vec::new();
        let (mut hidden, mut inter) = (0usize, 0usize);
        for l in 0..512 {
            let moe = streamer.tensor_idx(&format!("blk.{l}.ffn_gate_exps.weight"));
            let dense = streamer.tensor_idx(&format!("blk.{l}.ffn_gate.weight"));
            let hf = streamer.tensor_idx(&format!("model.layers.{l}.mlp.gate_proj.weight"));
            let (gate_idx, experts) = match (moe, dense, hf) {
                (Some(i), _, _) => (i, shape(&streamer, i)[0]),
                (_, Some(i), _) => (i, 1),
                (_, _, Some(i)) => (i, 1),
                _ => break,
            };
            let (up_name, down_name, norm_name) = if experts > 1 {
                (
                    format!("blk.{l}.ffn_up_exps.weight"),
                    format!("blk.{l}.ffn_down_exps.weight"),
                    format!("blk.{l}.ffn_norm.weight"),
                )
            } else if dense.is_some() {
                (
                    format!("blk.{l}.ffn_up.weight"),
                    format!("blk.{l}.ffn_down.weight"),
                    format!("blk.{l}.ffn_norm.weight"),
                )
            } else {
                (
                    format!("model.layers.{l}.mlp.up_proj.weight"),
                    format!("model.layers.{l}.mlp.down_proj.weight"),
                    format!("model.layers.{l}.post_attention_layernorm.weight"),
                )
            };
            let up_idx = streamer
                .tensor_idx(&up_name)
                .ok_or_else(|| format!("expert: missing {up_name}"))?;
            let down_idx = streamer
                .tensor_idx(&down_name)
                .ok_or_else(|| format!("expert: missing {down_name}"))?;
            let router_idx = if experts > 1 {
                Some(
                    streamer
                        .tensor_idx(&format!("blk.{l}.ffn_gate_inp.weight"))
                        .ok_or_else(|| format!("expert: missing router layer {l}"))?,
                )
            } else {
                None
            };
            let gs = shape(&streamer, gate_idx);
            let (il, hl) = if experts > 1 {
                (gs[1], gs[2])
            } else {
                (gs[0], gs[1])
            };
            if l == 0 {
                hidden = hl;
                inter = il;
            }
            let norm = match streamer.tensor_idx(&norm_name) {
                Some(ni) => {
                    let n = streamer.seed.tensors[ni].numel();
                    streamer.decode_range(ni, 0, n)?
                }
                None => vec![1.0; hidden],
            };
            norms.push(norm);
            layers.push(ExpertLayer {
                gate_idx,
                up_idx,
                down_idx,
                router_idx,
                experts,
            });
        }
        if layers.is_empty() {
            return Err(format!(
                "expert: no MLP layers found in {path} ({} tensors, first {:?})",
                names.len(),
                names.first()
            ));
        }
        Ok(Self {
            streamer,
            layers,
            norms,
            hidden,
            inter,
            topk: topk.max(1),
            name: path.to_string(),
        })
    }
    pub fn resident_bytes(&self) -> usize {
        self.streamer.resident_bytes() + self.norms.iter().map(|n| n.len() * 4).sum::<usize>()
    }
    /// Expert MLP delta for xin [T,hidden] (already expert-normed).
    /// Dense: 3 streamed matvecs. MoE: router decoded (small), then
    /// only top-k experts' slices per token, softmax-renormalized.
    pub fn forward_layer(
        &mut self,
        layer: usize,
        xin: &[f32],
        t: usize,
    ) -> Result<Vec<f32>, String> {
        let el = self.layers[layer].clone();
        let (hidden, inter) = (self.hidden, self.inter);
        if el.experts == 1 {
            let gate = self
                .streamer
                .matvec_rows(el.gate_idx, 0, inter, hidden, xin, t)?;
            let up = self
                .streamer
                .matvec_rows(el.up_idx, 0, inter, hidden, xin, t)?;
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            return self
                .streamer
                .matvec_rows(el.down_idx, 0, hidden, inter, &act, t);
        }
        // MoE
        let router_idx = el.router_idx.unwrap();
        let router = self
            .streamer
            .decode_range(router_idx, 0, el.experts * hidden)?;
        let logits = matmul_t(xin, &router, t, el.experts, hidden);
        let mut out = vec![0.0f32; t * hidden];
        for tt in 0..t {
            let row = &logits[tt * el.experts..(tt + 1) * el.experts];
            let mut idx: Vec<usize> = (0..el.experts).collect();
            idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
            let chosen = &idx[..self.topk.min(el.experts)];
            let max = row[chosen[0]];
            let weights: Vec<f32> = chosen.iter().map(|&e| (row[e] - max).exp()).collect();
            let wsum: f32 = weights.iter().sum();
            let x1 = &xin[tt * hidden..(tt + 1) * hidden];
            for (ci, &e) in chosen.iter().enumerate() {
                let wgt = weights[ci] / wsum;
                let gate =
                    self.streamer
                        .matvec_rows(el.gate_idx, e * inter, inter, hidden, x1, 1)?;
                let up = self
                    .streamer
                    .matvec_rows(el.up_idx, e * inter, inter, hidden, x1, 1)?;
                let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
                // down_exps shape [E, hidden, inter]
                let down =
                    self.streamer
                        .matvec_rows(el.down_idx, e * hidden, hidden, inter, &act, 1)?;
                for i in 0..hidden {
                    out[tt * hidden + i] += wgt * down[i];
                }
            }
        }
        Ok(out)
    }
}

// -------------------------------------------------------------- host Llama
#[derive(Clone, Debug)]
pub struct HostConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}
impl HostConfig {
    /// SmolLM2-135M (teachers/SmolLM2-135M/config.json).
    pub fn smollm2_135m() -> Self {
        Self {
            hidden: 576,
            layers: 30,
            heads: 9,
            kv_heads: 3,
            head_dim: 64,
            inter: 1536,
            vocab: 49152,
            rope_theta: 100000.0,
            rms_eps: 1e-5,
        }
    }
}
struct HostLayer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}
/// Resident host backbone, loaded from its .keimseed via the streamer
/// (tied embedding/head, HF tensor names).
pub struct HostBackbone {
    pub cfg: HostConfig,
    emb: Vec<f32>,
    layers: Vec<HostLayer>,
    final_norm: Vec<f32>,
    pub load_seconds: f64,
}
impl HostBackbone {
    pub fn load(seed_path: &str, cfg: HostConfig) -> Result<Self, String> {
        let start = Instant::now();
        let mut st = SeedStreamer::open(seed_path)?;
        let mut take = |st: &mut SeedStreamer, name: &str| -> Result<Vec<f32>, String> {
            let idx = st
                .tensor_idx(name)
                .ok_or_else(|| format!("host: missing {name}"))?;
            let n = st.seed.tensors[idx].numel();
            st.decode_range(idx, 0, n)
        };
        let emb = take(&mut st, "model.embed_tokens.weight")?;
        if emb.len() != cfg.vocab * cfg.hidden {
            return Err(format!(
                "host: emb {} != vocab {} x hidden {}",
                emb.len(),
                cfg.vocab,
                cfg.hidden
            ));
        }
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let p = format!("model.layers.{l}");
            layers.push(HostLayer {
                attn_norm: take(&mut st, &format!("{p}.input_layernorm.weight"))?,
                wq: take(&mut st, &format!("{p}.self_attn.q_proj.weight"))?,
                wk: take(&mut st, &format!("{p}.self_attn.k_proj.weight"))?,
                wv: take(&mut st, &format!("{p}.self_attn.v_proj.weight"))?,
                wo: take(&mut st, &format!("{p}.self_attn.o_proj.weight"))?,
                ffn_norm: take(&mut st, &format!("{p}.post_attention_layernorm.weight"))?,
                w_gate: take(&mut st, &format!("{p}.mlp.gate_proj.weight"))?,
                w_up: take(&mut st, &format!("{p}.mlp.up_proj.weight"))?,
                w_down: take(&mut st, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        let final_norm = take(&mut st, "model.norm.weight")?;
        Ok(Self {
            cfg,
            emb,
            layers,
            final_norm,
            load_seconds: start.elapsed().as_secs_f64(),
        })
    }
    pub fn resident_bytes(&self) -> usize {
        let mut n = self.emb.len() + self.final_norm.len();
        for l in &self.layers {
            n += l.attn_norm.len()
                + l.wq.len()
                + l.wk.len()
                + l.wv.len()
                + l.wo.len()
                + l.ffn_norm.len()
                + l.w_gate.len()
                + l.w_up.len()
                + l.w_down.len();
        }
        n * 4
    }
    fn rope(&self, v: &mut [f32], t: usize, n_heads: usize, pos0: usize) {
        let hd = self.cfg.head_dim;
        for tt in 0..t {
            let pos = pos0 + tt;
            for h in 0..n_heads {
                let base = (tt * n_heads + h) * hd;
                for i in 0..hd / 2 {
                    let freq = 1.0 / self.cfg.rope_theta.powf(2.0 * i as f32 / hd as f32);
                    let (s, c) = (pos as f32 * freq).sin_cos();
                    let (ia, ib) = (base + i, base + i + hd / 2);
                    let (a, b) = (v[ia], v[ib]);
                    v[ia] = a * c - b * s;
                    v[ib] = b * c + a * s;
                }
            }
        }
    }
    fn mlp_delta(&self, l: usize, xn2: &[f32], t: usize) -> Vec<f32> {
        let layer = &self.layers[l];
        let gate = matmul_t(xn2, &layer.w_gate, t, self.cfg.inter, self.cfg.hidden);
        let up = matmul_t(xn2, &layer.w_up, t, self.cfg.inter, self.cfg.hidden);
        let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        matmul_t(&act, &layer.w_down, t, self.cfg.hidden, self.cfg.inter)
    }
}

// ------------------------------------------------------------- conductor
#[derive(Clone, Debug)]
pub struct ConductorConfig {
    pub alpha: f32,
    pub rank: usize,
    pub adapter_rank: usize,
    pub mix_every: usize,
    pub max_mix_layers: Option<usize>,
    pub jepa_tau: f32,
    pub use_jepa_gate: bool,
    pub bridge_lr: f32,
}
impl Default for ConductorConfig {
    fn default() -> Self {
        Self {
            alpha: 0.1,
            rank: 32,
            adapter_rank: 16,
            mix_every: 1,
            max_mix_layers: None,
            jepa_tau: 0.5,
            use_jepa_gate: true,
            bridge_lr: 0.05,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct ResidentReport {
    pub host_bytes: usize,
    pub expert_streamer_bytes: usize,
    pub expert_peak_chunk_bytes: usize,
    pub adapter_bridge_bytes_fp16: usize,
    pub peak_rss_kib: u64,
    pub expert_decoded_elems: u64,
}
/// Chimera conductor: host backbone + streamed expert MLP mixing.
pub struct ConductorHost {
    pub host: HostBackbone,
    pub expert: Option<ExpertMlp>,
    pub cfg: ConductorConfig,
    pub mixed: Vec<bool>,
    pub expert_layer_of: Vec<usize>,
    adapters_in: Vec<Option<DimAdapter>>,
    adapters_out: Vec<Option<DimAdapter>>,
    pub bridges: Vec<Option<TttBridge>>,
    pub gates: Vec<JepaLayerGate>,
}
impl ConductorHost {
    pub fn new(host: HostBackbone, expert: Option<ExpertMlp>, cfg: ConductorConfig) -> Self {
        let hl = host.cfg.layers;
        let mixed: Vec<bool> = match cfg.max_mix_layers {
            Some(m) if m > 0 && m < hl => {
                (0..hl).map(|l| (0..m).any(|i| i * hl / m == l)).collect()
            }
            _ => (0..hl).map(|l| l % cfg.mix_every.max(1) == 0).collect(),
        };
        let el = expert.as_ref().map(|e| e.layers.len()).unwrap_or(0);
        let expert_layer_of: Vec<usize> = (0..hl)
            .map(|l| if el == 0 { 0 } else { l * el / hl })
            .collect();
        let (mut adapters_in, mut adapters_out, mut bridges) = (Vec::new(), Vec::new(), Vec::new());
        for l in 0..hl {
            if mixed[l] && expert.is_some() {
                let eh = expert.as_ref().unwrap().hidden;
                adapters_in.push(Some(DimAdapter::new(
                    host.cfg.hidden,
                    eh,
                    cfg.adapter_rank,
                    1000 + l as u64,
                )));
                adapters_out.push(Some(DimAdapter::new(
                    eh,
                    host.cfg.hidden,
                    cfg.adapter_rank,
                    2000 + l as u64,
                )));
                bridges.push(Some(TttBridge::new(
                    host.cfg.hidden,
                    cfg.rank,
                    cfg.bridge_lr,
                    0.02,
                    3000 + l as u64,
                )));
            } else {
                adapters_in.push(None);
                adapters_out.push(None);
                bridges.push(None);
            }
        }
        let gates = (0..hl).map(|_| JepaLayerGate::new(cfg.jepa_tau)).collect();
        Self {
            host,
            expert,
            cfg,
            mixed,
            expert_layer_of,
            adapters_in,
            adapters_out,
            bridges,
            gates,
        }
    }
    pub fn mixed_layers(&self) -> usize {
        self.mixed.iter().filter(|&&m| m).count()
    }
    fn expert_delta(
        &mut self,
        l: usize,
        xn2: &[f32],
        da: &[f32],
        t: usize,
    ) -> Result<Vec<f32>, String> {
        let el = self.expert_layer_of[l];
        let xin = self.adapters_in[l].as_ref().unwrap().apply(xn2, t);
        let (norm, eps, eh) = {
            let e = self.expert.as_ref().unwrap();
            (e.norms[el].clone(), self.host.cfg.rms_eps, e.hidden)
        };
        let xin = rms_norm_rows(&xin, &norm, eh, eps);
        let de = self.expert.as_mut().unwrap().forward_layer(el, &xin, t)?;
        let db_raw = self.adapters_out[l].as_ref().unwrap().apply(&de, t);
        Ok(norm_match(&db_raw, da, self.host.cfg.hidden))
    }
    /// Full forward over ids [T]. If collect, also returns per-layer
    /// (da, db_pre_bridge) pairs. Collected pairs come from the mixed
    /// trajectory; set alpha=0 for the Risk1 pure-host-stream protocol
    /// (db still computed when collect).
    pub fn forward(
        &mut self,
        ids: &[usize],
        collect: bool,
    ) -> Result<(Vec<f32>, Vec<Option<(Vec<f32>, Vec<f32>)>>), String> {
        let cfg = self.host.cfg.clone();
        let (t, d) = (ids.len(), cfg.hidden);
        let mut x: Vec<f32> = Vec::with_capacity(t * d);
        for &id in ids {
            x.extend_from_slice(&self.host.emb[id * d..(id + 1) * d]);
        }
        let mut pairs: Vec<Option<(Vec<f32>, Vec<f32>)>> = (0..cfg.layers).map(|_| None).collect();
        for l in 0..cfg.layers {
            let layer = &self.host.layers[l];
            let xn = rms_norm_rows(&x, &layer.attn_norm, d, cfg.rms_eps);
            let mut q = matmul_t(&xn, &layer.wq, t, cfg.heads * cfg.head_dim, d);
            let mut k = matmul_t(&xn, &layer.wk, t, cfg.kv_heads * cfg.head_dim, d);
            let v = matmul_t(&xn, &layer.wv, t, cfg.kv_heads * cfg.head_dim, d);
            self.host.rope(&mut q, t, cfg.heads, 0);
            self.host.rope(&mut k, t, cfg.kv_heads, 0);
            let group = cfg.heads / cfg.kv_heads;
            let mut attn = vec![0.0f32; t * cfg.heads * cfg.head_dim];
            for tt in 0..t {
                for head in 0..cfg.heads {
                    let kv = head / group;
                    let mut scores = vec![0.0f32; tt + 1];
                    for s in 0..=tt {
                        let mut acc = 0.0;
                        for i in 0..cfg.head_dim {
                            acc += q[(tt * cfg.heads + head) * cfg.head_dim + i]
                                * k[(s * cfg.kv_heads + kv) * cfg.head_dim + i];
                        }
                        scores[s] = acc / (cfg.head_dim as f32).sqrt();
                    }
                    let max = scores.iter().cloned().fold(f32::MIN, f32::max);
                    let mut sum = 0.0;
                    for s in scores.iter_mut() {
                        *s = (*s - max).exp();
                        sum += *s;
                    }
                    for s in 0..=tt {
                        let wgt = scores[s] / sum;
                        for i in 0..cfg.head_dim {
                            attn[(tt * cfg.heads + head) * cfg.head_dim + i] +=
                                wgt * v[(s * cfg.kv_heads + kv) * cfg.head_dim + i];
                        }
                    }
                }
            }
            let o = matmul_t(&attn, &layer.wo, t, d, cfg.heads * cfg.head_dim);
            for i in 0..x.len() {
                x[i] += o[i];
            }
            let xn2 = rms_norm_rows(&x, &self.host.layers[l].ffn_norm, d, cfg.rms_eps);
            let da = self.host.mlp_delta(l, &xn2, t);
            let mut delta = da.clone();
            if self.mixed[l] && self.expert.is_some() && (self.cfg.alpha > 0.0 || collect) {
                let db = self.expert_delta(l, &xn2, &da, t)?;
                if collect {
                    pairs[l] = Some((da.clone(), db.clone()));
                }
                if self.cfg.alpha > 0.0 {
                    let mut db_corr = vec![0.0f32; db.len()];
                    self.bridges[l].as_ref().unwrap().apply(&db, &mut db_corr);
                    let gf = if self.cfg.use_jepa_gate {
                        self.gates[l].factor()
                    } else {
                        1.0
                    };
                    let a = self.cfg.alpha * gf;
                    for i in 0..delta.len() {
                        delta[i] = (1.0 - a) * da[i] + a * db_corr[i];
                    }
                }
            }
            for i in 0..x.len() {
                x[i] += delta[i];
            }
        }
        let h = rms_norm_rows(&x, &self.host.final_norm, d, cfg.rms_eps);
        let logits = matmul_t(&h, &self.host.emb, t, cfg.vocab, d);
        Ok((logits, pairs))
    }
    pub fn ppl(&mut self, chunks: &[Vec<usize>]) -> Result<f64, String> {
        let (mut tot, mut cnt) = (0.0f64, 0usize);
        for ids in chunks {
            let (logits, _) = self.forward(ids, false)?;
            let vocab = self.host.cfg.vocab;
            for tt in 0..ids.len() - 1 {
                let row = &logits[tt * vocab..(tt + 1) * vocab];
                let max = row.iter().cloned().fold(f32::MIN, f32::max);
                let lse = max as f64
                    + row
                        .iter()
                        .map(|v| (*v - max).exp() as f64)
                        .sum::<f64>()
                        .ln();
                tot += lse - row[ids[tt + 1]] as f64;
                cnt += 1;
            }
        }
        Ok((tot / cnt.max(1) as f64).exp())
    }
    /// One delta-loss adaptation chunk: safeguarded TTT update per
    /// mixed layer + JEPA gate observe. Mean pre-update rel. loss.
    pub fn adapt_delta(&mut self, ids: &[usize]) -> Result<f32, String> {
        let (_, pairs) = self.forward(ids, true)?;
        let d = self.host.cfg.hidden;
        let (mut tot, mut n) = (0.0f32, 0usize);
        for l in 0..pairs.len() {
            if let Some((da, db)) = &pairs[l] {
                let loss = self.bridges[l].as_mut().unwrap().update(db, da);
                let mut db_corr = vec![0.0f32; db.len()];
                self.bridges[l].as_ref().unwrap().apply(db, &mut db_corr);
                self.gates[l].observe(&db_corr, da, d);
                tot += loss;
                n += 1;
            }
        }
        Ok(if n == 0 { 0.0 } else { tot / n as f32 })
    }
    /// Greedy generation; prefix recomputed each step (no KV cache —
    /// streamed expert decode dominates tok/s; stated in doc).
    pub fn generate(
        &mut self,
        prompt_ids: &[usize],
        max_new: usize,
        eos_id: usize,
    ) -> Result<(Vec<usize>, f64), String> {
        let start = Instant::now();
        let mut ids = prompt_ids.to_vec();
        let mut out = Vec::new();
        for _ in 0..max_new {
            let (logits, _) = self.forward(&ids, false)?;
            let vocab = self.host.cfg.vocab;
            let row = &logits[(ids.len() - 1) * vocab..ids.len() * vocab];
            let next = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            if next == eos_id {
                break;
            }
            out.push(next);
            ids.push(next);
        }
        Ok((out, start.elapsed().as_secs_f64()))
    }
    pub fn resident_report(&self) -> ResidentReport {
        let mut ab = 0usize;
        for l in 0..self.mixed.len() {
            if let Some(a) = &self.adapters_in[l] {
                ab += a.state_bytes_fp16();
            }
            if let Some(a) = &self.adapters_out[l] {
                ab += a.state_bytes_fp16();
            }
            if let Some(b) = &self.bridges[l] {
                ab += b.total_state_bytes();
            }
        }
        ResidentReport {
            host_bytes: self.host.resident_bytes(),
            expert_streamer_bytes: self
                .expert
                .as_ref()
                .map(|e| e.resident_bytes())
                .unwrap_or(0),
            expert_peak_chunk_bytes: self
                .expert
                .as_ref()
                .map(|e| e.streamer.peak_chunk_bytes)
                .unwrap_or(0),
            adapter_bridge_bytes_fp16: ab,
            peak_rss_kib: peak_rss_kib(),
            expert_decoded_elems: self
                .expert
                .as_ref()
                .map(|e| e.streamer.decoded_elems)
                .unwrap_or(0),
        }
    }
}

// ------------------------------------------------- tokenizer (no serde)
// Minimal JSON parser, just enough for tokenizer.json.
#[derive(Clone, Debug)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}
impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(m) = self {
            m.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
    fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    fn as_arr(&self) -> Option<&Vec<Json>> {
        if let Json::Arr(a) = self {
            Some(a)
        } else {
            None
        }
    }
    fn as_obj(&self) -> Option<&Vec<(String, Json)>> {
        if let Json::Obj(m) = self {
            Some(m)
        } else {
            None
        }
    }
    fn as_usize(&self) -> Option<usize> {
        if let Json::Num(n) = self {
            Some(*n as usize)
        } else {
            None
        }
    }
}
struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}
impl<'a> JsonParser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn parse(&mut self) -> Result<Json, String> {
        self.ws();
        match *self.b.get(self.i).ok_or("json: eof")? {
            b'{' => {
                self.i += 1;
                let mut m = Vec::new();
                loop {
                    self.ws();
                    if self.b.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        break;
                    }
                    let k = match self.parse()? {
                        Json::Str(s) => s,
                        _ => return Err("json: key".into()),
                    };
                    self.ws();
                    if self.b.get(self.i) != Some(&b':') {
                        return Err("json: colon".into());
                    }
                    self.i += 1;
                    let v = self.parse()?;
                    m.push((k, v));
                    self.ws();
                    if self.b.get(self.i) == Some(&b',') {
                        self.i += 1;
                    }
                }
                Ok(Json::Obj(m))
            }
            b'[' => {
                self.i += 1;
                let mut a = Vec::new();
                loop {
                    self.ws();
                    if self.b.get(self.i) == Some(&b']') {
                        self.i += 1;
                        break;
                    }
                    a.push(self.parse()?);
                    self.ws();
                    if self.b.get(self.i) == Some(&b',') {
                        self.i += 1;
                    }
                }
                Ok(Json::Arr(a))
            }
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => {
                self.i += 4;
                Ok(Json::Bool(true))
            }
            b'f' => {
                self.i += 5;
                Ok(Json::Bool(false))
            }
            b'n' => {
                self.i += 4;
                Ok(Json::Null)
            }
            _ => {
                let start = self.i;
                while self.i < self.b.len()
                    && matches!(
                        self.b[self.i],
                        b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'
                    )
                {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
                Ok(Json::Num(s.parse().map_err(|_| "json: num".to_string())?))
            }
        }
    }
    fn string(&mut self) -> Result<String, String> {
        // assumes current char is opening quote
        self.i += 1;
        let mut out = String::new();
        loop {
            let c = *self.b.get(self.i).ok_or("json: unterminated string")?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or("json: escape eof")?;
                    self.i += 1;
                    match e {
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'/' => out.push('/'),
                        b'\\' => out.push('\\'),
                        b'"' => out.push('"'),
                        b'u' => {
                            let hex = |p: &mut Self| -> Result<u32, String> {
                                let s =
                                    std::str::from_utf8(p.b.get(p.i..p.i + 4).ok_or("json: \\u")?)
                                        .map_err(|e| e.to_string())?;
                                p.i += 4;
                                u32::from_str_radix(s, 16).map_err(|_| "json: \\u hex".to_string())
                            };
                            let mut cp = hex(self)?;
                            if (0xd800..0xdc00).contains(&cp) {
                                if self.b.get(self.i) == Some(&b'\\')
                                    && self.b.get(self.i + 1) == Some(&b'u')
                                {
                                    self.i += 2;
                                    let lo = hex(self)?;
                                    cp =
                                        0x10000 + ((cp - 0xd800) << 10) + (lo.wrapping_sub(0xdc00));
                                }
                            }
                            out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                        }
                        _ => return Err("json: bad escape".into()),
                    }
                }
                _ => {
                    // copy full UTF-8 char
                    let start = self.i - 1;
                    let mut end = self.i;
                    while end < self.b.len() && (self.b[end] & 0xc0) == 0x80 {
                        end += 1;
                    }
                    out.push_str(
                        std::str::from_utf8(&self.b[start..end]).map_err(|e| e.to_string())?,
                    );
                    self.i = end;
                }
            }
        }
        Ok(out)
    }
}
fn byte_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(0xa1..=0xac);
    bs.extend(0xae..=0xff);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut fwd = ['\0'; 256];
    let mut rev = HashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(*c).unwrap();
        fwd[*b as usize] = ch;
        rev.insert(ch, *b);
    }
    (fwd, rev)
}
/// Byte-level BPE tokenizer (SmolLM2 tokenizer.json), no serde.
pub struct ConductorTokenizer {
    vocab: HashMap<String, usize>,
    id_piece: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    added: Vec<(String, usize)>,
    byte_fwd: [char; 256],
    byte_rev: HashMap<char, u8>,
}
impl ConductorTokenizer {
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let mut p = JsonParser {
            b: text.as_bytes(),
            i: 0,
        };
        let v = p.parse()?;
        let model = v.get("model").ok_or("tokenizer: no model")?;
        if model.get("type").and_then(|t| t.as_str()) != Some("BPE") {
            return Err("tokenizer: not BPE".into());
        }
        let mut vocab = HashMap::new();
        let mut id_piece: Vec<String> = Vec::new();
        for (piece, id) in model
            .get("vocab")
            .and_then(|x| x.as_obj())
            .ok_or("tokenizer: no vocab")?
        {
            let id = id.as_usize().ok_or("tokenizer: bad id")?;
            vocab.insert(piece.clone(), id);
            if id >= id_piece.len() {
                id_piece.resize(id + 1, String::new());
            }
            id_piece[id] = piece.clone();
        }
        let mut ranks = HashMap::new();
        for (i, m) in model
            .get("merges")
            .and_then(|x| x.as_arr())
            .ok_or("tokenizer: no merges")?
            .iter()
            .enumerate()
        {
            let (a, b) = if let Some(s) = m.as_str() {
                let mut it = s.splitn(2, ' ');
                (
                    it.next().unwrap_or("").to_string(),
                    it.next().unwrap_or("").to_string(),
                )
            } else if let Some(arr) = m.as_arr() {
                (
                    arr[0].as_str().unwrap_or("").to_string(),
                    arr[1].as_str().unwrap_or("").to_string(),
                )
            } else {
                continue;
            };
            ranks.insert((a, b), i);
        }
        let mut added = Vec::new();
        if let Some(arr) = v.get("added_tokens").and_then(|x| x.as_arr()) {
            for a in arr {
                if let (Some(c), Some(id)) = (
                    a.get("content").and_then(|x| x.as_str()),
                    a.get("id").and_then(|x| x.as_usize()),
                ) {
                    added.push((c.to_string(), id));
                    if id >= id_piece.len() {
                        id_piece.resize(id + 1, String::new());
                    }
                    if id_piece[id].is_empty() {
                        id_piece[id] = c.to_string();
                    }
                }
            }
        }
        added.sort_by_key(|(c, _)| std::cmp::Reverse(c.len()));
        let (byte_fwd, byte_rev) = byte_unicode();
        Ok(Self {
            vocab,
            id_piece,
            ranks,
            added,
            byte_fwd,
            byte_rev,
        })
    }
    fn pretokenize(&self, text: &str) -> Vec<String> {
        // GPT-2 byte-level approximation + individual digits (SmolLM2).
        let chars: Vec<char> = text.chars().collect();
        let mut pieces = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c.is_ascii_digit() {
                pieces.push(c.to_string());
                i += 1;
            } else if c == ' ' && i + 1 < chars.len() && chars[i + 1].is_alphabetic() {
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_alphabetic() {
                    j += 1;
                }
                pieces.push(chars[i..j].iter().collect());
                i = j;
            } else if c.is_alphabetic() {
                let mut j = i;
                while j < chars.len() && chars[j].is_alphabetic() {
                    j += 1;
                }
                pieces.push(chars[i..j].iter().collect());
                i = j;
            } else if c == ' ' && i + 1 < chars.len() && !chars[i + 1].is_whitespace() {
                pieces.push(chars[i..i + 2].iter().collect());
                i += 2;
            } else if c.is_whitespace() {
                let mut j = i;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                let end = if j < chars.len() && j - i > 1 {
                    j - 1
                } else {
                    j
                };
                pieces.push(chars[i..end].iter().collect());
                i = end;
            } else {
                let mut j = i;
                while j < chars.len() && !chars[j].is_alphanumeric() && !chars[j].is_whitespace() {
                    j += 1;
                }
                pieces.push(chars[i..j].iter().collect());
                i = j;
            }
        }
        pieces.into_iter().filter(|p| !p.is_empty()).collect()
    }
    fn bpe(&self, piece: &str, out: &mut Vec<usize>) {
        let mut word: Vec<String> = piece
            .bytes()
            .map(|b| self.byte_fwd[b as usize].to_string())
            .collect();
        if word.is_empty() {
            return;
        }
        loop {
            if word.len() < 2 {
                break;
            }
            let mut best: Option<(usize, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.ranks.get(&(word[i].clone(), word[i + 1].clone())) {
                    if best.map(|(br, _)| r < br).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", word[i], word[i + 1]);
            word.splice(i..i + 2, [merged]);
        }
        for w in word {
            if let Some(&id) = self.vocab.get(&w) {
                out.push(id);
            } else {
                for ch in w.chars() {
                    if let Some(&id) = self.vocab.get(&ch.to_string()) {
                        out.push(id);
                    }
                }
            }
        }
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut hit: Option<(usize, usize, usize)> = None;
            for (content, id) in &self.added {
                if let Some(pos) = rest.find(content.as_str()) {
                    if hit
                        .map(|(p, l, _)| pos < p || (pos == p && content.len() > l))
                        .unwrap_or(true)
                    {
                        hit = Some((pos, content.len(), *id));
                    }
                }
            }
            match hit {
                Some((0, len, id)) => {
                    out.push(id);
                    rest = &rest[len..];
                }
                Some((pos, _, _)) => {
                    for piece in self.pretokenize(&rest[..pos]) {
                        self.bpe(&piece, &mut out);
                    }
                    rest = &rest[pos..];
                }
                None => {
                    for piece in self.pretokenize(rest) {
                        self.bpe(&piece, &mut out);
                    }
                    break;
                }
            }
        }
        out
    }
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut s = String::new();
        for &id in ids {
            let Some(piece) = self.id_piece.get(id) else {
                continue;
            };
            if self.added.iter().any(|(_, aid)| *aid == id) {
                s.push_str(piece);
            } else {
                let bytes: Vec<u8> = piece
                    .chars()
                    .filter_map(|c| self.byte_rev.get(&c).copied())
                    .collect();
                s.push_str(&String::from_utf8_lossy(&bytes));
            }
        }
        s
    }
}

// ------------------------------------------------------------- self tests
/// Finite-difference + unit checks; returns assertion count.
pub fn run_self_tests() -> Result<usize, String> {
    let mut n = 0usize;
    let mut check = |cond: bool, msg: &str| -> Result<(), String> {
        n += 1;
        if cond {
            Ok(())
        } else {
            Err(format!("self-test failed: {msg}"))
        }
    };
    // adapter identity-pad exact at init (both directions)
    let ad = DimAdapter::new(4, 6, 3, 7);
    let x = vec![1.0, 2.0, 3.0, 4.0];
    check(
        ad.apply(&x, 1) == vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0],
        "adapter pad",
    )?;
    let ad2 = DimAdapter::new(6, 4, 3, 7);
    check(
        ad2.apply(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1) == vec![1.0, 2.0, 3.0, 4.0],
        "adapter truncate",
    )?;
    // adapter grad finite difference (nonzero B)
    let mut ad3 = DimAdapter::new(5, 4, 2, 11);
    for (i, v) in ad3.b.iter_mut().enumerate() {
        *v = 0.05 * (i as f32 - 3.0);
    }
    let x3: Vec<f32> = (0..10).map(|i| 0.1 * i as f32 - 0.4).collect();
    let up3: Vec<f32> = (0..8).map(|i| 0.07 * i as f32 - 0.2).collect();
    let loss3 =
        |a: &DimAdapter| -> f32 { a.apply(&x3, 2).iter().zip(&up3).map(|(y, u)| y * u).sum() };
    let (ga, gb) = ad3.grad(&x3, 2, &up3);
    let eps = 1e-3f32;
    for idx in [0usize, 3, 9] {
        let orig = ad3.a[idx];
        ad3.a[idx] = orig + eps;
        let lp = loss3(&ad3);
        ad3.a[idx] = orig - eps;
        let lm = loss3(&ad3);
        ad3.a[idx] = orig;
        check(
            ((lp - lm) / (2.0 * eps) - ga[idx]).abs() < 2e-2,
            "adapter grad A FD",
        )?;
    }
    for idx in [0usize, 5, 7] {
        let orig = ad3.b[idx];
        ad3.b[idx] = orig + eps;
        let lp = loss3(&ad3);
        ad3.b[idx] = orig - eps;
        let lm = loss3(&ad3);
        ad3.b[idx] = orig;
        check(
            ((lp - lm) / (2.0 * eps) - gb[idx]).abs() < 2e-2,
            "adapter grad B FD",
        )?;
    }
    // bridge LM grad finite difference
    let mut br = TttBridge::new(8, 3, 0.05, 0.02, 42);
    for (i, v) in br.u.iter_mut().enumerate() {
        *v = 0.03 * ((i % 5) as f32 - 2.0);
    }
    br.gate_logit = 0.7;
    let db: Vec<f32> = (0..32)
        .map(|i| 0.05 * ((i * 7 % 11) as f32 - 5.0))
        .collect();
    let up: Vec<f32> = (0..32).map(|i| 0.04 * ((i * 3 % 7) as f32 - 3.0)).collect();
    let lossb = |b: &TttBridge| -> f32 {
        let mut out = vec![0.0f32; db.len()];
        b.apply(&db, &mut out);
        out.iter().zip(&up).map(|(y, u)| y * u).sum()
    };
    let (gu, gv, ggate) = bridge_lm_grad(&br, &db, &up);
    for idx in [0usize, 7, 23] {
        let orig = br.u[idx];
        br.u[idx] = orig + eps;
        let lp = lossb(&br);
        br.u[idx] = orig - eps;
        let lm = lossb(&br);
        br.u[idx] = orig;
        check(
            ((lp - lm) / (2.0 * eps) - gu[idx]).abs() < 2e-2,
            "bridge LM grad U FD",
        )?;
    }
    for idx in [1usize, 10, 22] {
        let orig = br.v[idx];
        br.v[idx] = orig + eps;
        let lp = lossb(&br);
        br.v[idx] = orig - eps;
        let lm = lossb(&br);
        br.v[idx] = orig;
        check(
            ((lp - lm) / (2.0 * eps) - gv[idx]).abs() < 2e-2,
            "bridge LM grad V FD",
        )?;
    }
    {
        let orig = br.gate_logit;
        br.gate_logit = orig + eps;
        let lp = lossb(&br);
        br.gate_logit = orig - eps;
        let lm = lossb(&br);
        br.gate_logit = orig;
        check(
            ((lp - lm) / (2.0 * eps) - ggate).abs() < 2e-2,
            "bridge LM grad gate FD",
        )?;
    }
    // JEPA gate: aligned -> factor near 1, orthogonal -> near 0, monotone
    let mut g1 = JepaLayerGate::new(0.5);
    check(g1.factor() == 1.0, "jepa unseen factor 1")?;
    let da = vec![1.0, 0.0, 0.0, 0.0];
    g1.observe(&da, &da, 4);
    check(g1.factor() > 0.99, "jepa aligned factor")?;
    let mut g2 = JepaLayerGate::new(0.5);
    g2.observe(&[0.0, 1.0, 0.0, 0.0], &da, 4);
    check(g2.factor() < 0.2, "jepa orthogonal factor")?;
    check(g2.factor() < g1.factor(), "jepa monotone")?;
    // norm-match RMS equality
    let nm = norm_match(&[3.0, 4.0], &[1.0, 0.0], 2);
    let rms = (nm.iter().map(|v| v * v).sum::<f32>() / 2.0).sqrt();
    check((rms - (0.5f32).sqrt()).abs() < 1e-5, "norm-match rms")?;
    // mini-json
    let mut p = JsonParser {
        b: br#"{"a":[1,"xA",true],"b":{"c":2.5}}"#,
        i: 0,
    };
    let v = p.parse()?;
    check(
        v.get("b")
            .and_then(|b| b.get("c"))
            .and_then(|c| c.as_usize())
            == Some(2),
        "mini json",
    )?;
    check(
        v.get("a").and_then(|a| a.as_arr()).map(|a| a.len()) == Some(3),
        "mini json arr",
    )?;
    // f16 decode
    check((f16_to_f32(0x3c00) - 1.0).abs() < 1e-6, "f16 1.0")?;
    check((f16_to_f32(0xc000) + 2.0).abs() < 1e-6, "f16 -2.0")?;
    // adam decreases a quadratic
    let mut param = vec![1.0f32];
    let (mut m, mut v2) = (vec![0.0f32], vec![0.0f32]);
    for step in 1..=50u64 {
        let g = vec![2.0 * param[0]];
        adam_step(&mut param, &g, &mut m, &mut v2, step, 0.05);
    }
    check(param[0].abs() < 0.5, "adam quadratic")?;
    Ok(n)
}
#[cfg(test)]
mod tests {
    #[test]
    fn conductor_self_tests() {
        let n = super::run_self_tests().expect("self tests");
        assert!(n >= 20, "only {n} assertions");
    }
}
