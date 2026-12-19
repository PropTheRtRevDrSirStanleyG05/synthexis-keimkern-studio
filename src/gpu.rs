//! GPU/VRAM support for KeimKern training + inference (wgpu).
//!
//! Design (Stanley, 2026-12-11): the 8 GB cap is a VRAM budget — the whole
//! AI should stay inside an average GPU like an RTX 3070 (8 GB). wgpu is
//! chosen over CUDA-only because Stanley runs Windows + RTX 3070 and wgpu
//! covers Vulkan/DX12/Metal from one WGSL kernel set; CUDA would lock out
//! portability for no benefit at KeimKern scale (kernels are memory-light,
//! basis tiles are generated in-kernel, nothing large is materialized).
//!
//! Split of work:
//! - Active inference dispatch: dense and procedural projections, State
//!   Matrix, TTT recurrence, KeimKern Gated DeltaNet, LIV token-step, and
//!   ROSA+SuLoRA, all with CPU fallback. Recurrent state remains in the
//!   serialized CPU vectors at token boundaries.
//! - Standalone helpers: projection backward kernels and the separate
//!   FutureStateJepa GPU train-step are callable/testable but not wired into
//!   the active trainer.
//! - Active training: gradient production/backprop (including the integrated
//!   JEPA predictor) remain CPU. Packed batch averaging/global-norm clipping
//!   and Adam updates for core, common-input, and TTT parameter groups can run
//!   on a non-software GPU, with CPU fallbacks. GPU kernels do not calculate
//!   the active trainer's gradients.
//!
//! Feature-flagged (`gpu`, default on for non-Android): CPU-only builds
//! (`--no-default-features`) compile without wgpu. Runtime adapter
//! detection with clean CPU fallback — no adapter is a status, never a
//! crash.
//!
//! Honesty: the current host exposes llvmpipe software rendering with
//! `PHYSICAL_DEVICE_TYPE_CPU`; parity tests exercise that software adapter,
//! not a physical GPU. WGSL/reference tests also run independently. RTX 3070
//! validation remains unperformed. See docs/gpu-vram.md.

use crate::keimkern::{basis_block, trit_from_bits, KeimConfig, KeimModel};

#[cfg(all(feature = "gpu", not(target_os = "android")))]
#[path = "gpu_gated_delta.rs"]
mod gpu_gated_delta;
#[path = "gpu_gradient_norm.rs"]
mod gpu_gradient_norm;
#[path = "gpu_head_gradient.rs"]
mod gpu_head_gradient;
#[cfg(all(feature = "gpu", not(target_os = "android")))]
#[path = "gpu_rosa_sulora.rs"]
mod gpu_rosa_sulora;
#[cfg(all(feature = "gpu", not(target_os = "android")))]
#[path = "gpu_token_step.rs"]
mod gpu_token_step;
#[path = "gpu_training.rs"]
mod gpu_training;
#[cfg(all(feature = "gpu", not(target_os = "android")))]
#[path = "gpu_ttt.rs"]
mod gpu_ttt;

pub use gpu_gradient_norm::{
    cpu_normalize_clip_gradient, normalize_clip_gradient_with_fallback,
    try_normalize_clip_gradient_cached,
};
pub use gpu_head_gradient::{cpu_head_dlogits, head_dlogits_with_fallback, HeadDlogits};
pub use gpu_training::{cpu_adam_update, AdamState, AdamUpdate};

/// Attempt a prepared-gradient Adam step on the cached GPU device.
/// This API does not calculate gradients; callers must provide them.
pub fn try_adam_update_cached(
    state: &mut AdamState,
    gradient: &[f32],
    update: AdamUpdate,
) -> Result<(), String> {
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    {
        return match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gpu_training::execute_adam_update_cached(state, gradient, update)
        })) {
            Ok(result) => result,
            Err(_) => Err("GPU Adam runtime panicked; use CPU fallback".into()),
        };
    }
    #[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
    {
        let _ = (state, gradient, update);
        Err("GPU Adam is unavailable in this build".into())
    }
}

/// Apply prepared-gradient Adam on GPU when available, otherwise on CPU.
/// Returns `true` only when the GPU performed the update.
pub fn adam_update_with_fallback(
    state: &mut AdamState,
    gradient: &[f32],
    update: AdamUpdate,
) -> Result<bool, String> {
    if try_adam_update_cached(state, gradient, update).is_ok() {
        return Ok(true);
    }
    cpu_adam_update(state, gradient, update)?;
    Ok(false)
}

// ------------------------------------------------------------ projection API
/// Borrowed view of one procedural projection:
/// `y = bias + sum_k alpha_eff[row,k] * B_k(seed)[row,:] x + U (V^T x)`
/// where `alpha_eff = gamma[k]*alpha + beta[k]*alpha_scale` when gates
/// (alpha-hypernetwork FiLM) are present, else `alpha_eff = alpha`.
#[derive(Clone, Copy, Debug)]
pub struct Proj<'a> {
    pub rows: usize,
    pub cols: usize,
    pub basis_k: usize,
    pub rank: usize,
    pub seed: u64,
    pub alpha: &'a [f32],                // rows*basis_k
    pub u: &'a [f32],                    // rows*rank
    pub v: &'a [f32],                    // cols*rank
    pub bias: &'a [f32],                 // rows
    pub gates: Option<&'a [(f32, f32)]>, // basis_k (gamma,beta)
    pub alpha_scale: f32,
}
impl<'a> Proj<'a> {
    fn alpha_eff(&self, r: usize, k: usize) -> f32 {
        let a = self.alpha[r * self.basis_k + k];
        match self.gates {
            Some(g) => g[k].0 * a + g[k].1 * self.alpha_scale,
            None => a,
        }
    }
    fn basis_dot(&self, k: usize, r: usize, x: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut c = 0;
        while c < self.cols {
            let packed = basis_block(self.seed, k, r, c / 32);
            let end = (c + 32).min(self.cols);
            while c < end {
                dot += trit_from_bits(packed >> ((c % 32) * 2)) * x[c];
                c += 1;
            }
        }
        dot
    }
    /// Learned-payload bytes this projection occupies in VRAM.
    pub fn payload_bytes(&self) -> usize {
        (self.alpha.len() + self.u.len() + self.v.len() + self.bias.len()) * 4
    }
}

fn checked_product(a: usize, b: usize, label: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("GPU projection {label} size overflow"))
}

fn validate_proj(p: &Proj, x: &[f32], dy: Option<&[f32]>, batch: usize) -> Result<(), String> {
    if p.rows == 0 || p.cols == 0 || p.basis_k == 0 || p.rank == 0 || batch == 0 {
        return Err("GPU projection dimensions and batch must be greater than zero".into());
    }
    for (label, value) in [
        ("rows", p.rows),
        ("cols", p.cols),
        ("basis_k", p.basis_k),
        ("rank", p.rank),
        ("batch", batch),
    ] {
        if value > u32::MAX as usize {
            return Err(format!(
                "GPU projection {label} exceeds the shader index width"
            ));
        }
    }
    let expected = [
        (
            "alpha",
            checked_product(p.rows, p.basis_k, "alpha")?,
            p.alpha.len(),
        ),
        ("u", checked_product(p.rows, p.rank, "u")?, p.u.len()),
        ("v", checked_product(p.cols, p.rank, "v")?, p.v.len()),
        ("bias", p.rows, p.bias.len()),
        ("x", checked_product(batch, p.cols, "input")?, x.len()),
    ];
    for (label, wanted, actual) in expected {
        if wanted != actual {
            return Err(format!(
                "GPU projection {label} length mismatch: expected {wanted}, got {actual}"
            ));
        }
    }
    if let Some(gates) = p.gates {
        if gates.len() != p.basis_k {
            return Err(format!(
                "GPU projection gate length mismatch: expected {}, got {}",
                p.basis_k,
                gates.len()
            ));
        }
    }
    if let Some(dy) = dy {
        let wanted = checked_product(batch, p.rows, "output gradient")?;
        if dy.len() != wanted {
            return Err(format!(
                "GPU projection dy length mismatch: expected {wanted}, got {}",
                dy.len()
            ));
        }
    }
    let learned_len = p
        .alpha
        .len()
        .checked_add(p.u.len())
        .and_then(|n| n.checked_add(p.v.len()))
        .and_then(|n| n.checked_add(p.bias.len()))
        .and_then(|n| n.checked_add(p.basis_k.checked_mul(2)?))
        .ok_or_else(|| "GPU projection learned-buffer size overflow".to_string())?;
    let output_len = checked_product(batch, p.rank, "vtx")?
        .checked_add(checked_product(batch, p.rows, "output")?)
        .and_then(|n| n.checked_add(checked_product(batch, p.cols, "dx").ok()?))
        .ok_or_else(|| "GPU projection output-buffer size overflow".to_string())?;
    let grad_len = checked_product(p.rows, p.basis_k, "dalpha")?
        .checked_add(checked_product(p.rows, p.rank, "du")?)
        .and_then(|n| n.checked_add(checked_product(p.cols, p.rank, "dv").ok()?))
        .and_then(|n| n.checked_add(p.rows))
        .ok_or_else(|| "GPU projection gradient-buffer size overflow".to_string())?;
    if [
        learned_len,
        x.len().saturating_add(dy.map_or(0, <[f32]>::len)),
        output_len,
        grad_len,
    ]
    .into_iter()
    .any(|n| n > u32::MAX as usize)
    {
        return Err("GPU projection packed offsets exceed the shader index width".into());
    }
    Ok(())
}

#[derive(Clone, Debug, Default)]
pub struct ProjGrads {
    pub dalpha: Vec<f32>,
    pub du: Vec<f32>,
    pub dv: Vec<f32>,
    pub dbias: Vec<f32>,
    pub dx: Vec<f32>, // batch*cols
}

/// CPU reference forward, batched: x is [batch*cols], returns [batch*rows].
/// Exact replica of `keimkern`'s inference matvec semantics.
pub fn cpu_forward(p: &Proj, x: &[f32], batch: usize) -> Vec<f32> {
    assert_eq!(x.len(), batch * p.cols);
    let mut out = vec![0.0f32; batch * p.rows];
    for b in 0..batch {
        let xb = &x[b * p.cols..(b + 1) * p.cols];
        let mut vtx = vec![0.0f32; p.rank];
        for j in 0..p.rank {
            vtx[j] = (0..p.cols).map(|c| p.v[c * p.rank + j] * xb[c]).sum();
        }
        for r in 0..p.rows {
            let mut acc = p.bias[r];
            for j in 0..p.rank {
                acc += p.u[r * p.rank + j] * vtx[j];
            }
            for k in 0..p.basis_k {
                let a = p.alpha_eff(r, k);
                if a != 0.0 {
                    acc += a * p.basis_dot(k, r, xb);
                }
            }
            out[b * p.rows + r] = acc;
        }
    }
    out
}

/// CPU reference backward: dy is [batch*rows]. Gradients for the learned
/// payload (alpha/U/V/bias) and dx. Gate gamma scales dalpha; beta term
/// is constant w.r.t. alpha (its gradient belongs to the hypernetwork,
/// computed on CPU from dalpha-shaped intermediates — see docs).
pub fn cpu_backward(p: &Proj, x: &[f32], dy: &[f32], batch: usize) -> ProjGrads {
    assert_eq!(x.len(), batch * p.cols);
    assert_eq!(dy.len(), batch * p.rows);
    let mut g = ProjGrads {
        dalpha: vec![0.0; p.rows * p.basis_k],
        du: vec![0.0; p.rows * p.rank],
        dv: vec![0.0; p.cols * p.rank],
        dbias: vec![0.0; p.rows],
        dx: vec![0.0; batch * p.cols],
    };
    for b in 0..batch {
        let xb = &x[b * p.cols..(b + 1) * p.cols];
        let dyb = &dy[b * p.rows..(b + 1) * p.rows];
        let mut vtx = vec![0.0f32; p.rank];
        for j in 0..p.rank {
            vtx[j] = (0..p.cols).map(|c| p.v[c * p.rank + j] * xb[c]).sum();
        }
        // d(vtx) for dV
        let mut dvtx = vec![0.0f32; p.rank];
        for r in 0..p.rows {
            g.dbias[r] += dyb[r];
            for j in 0..p.rank {
                g.du[r * p.rank + j] += dyb[r] * vtx[j];
                dvtx[j] += dyb[r] * p.u[r * p.rank + j];
            }
            for k in 0..p.basis_k {
                let gamma = p.gates.map(|gt| gt[k].0).unwrap_or(1.0);
                g.dalpha[r * p.basis_k + k] += gamma * dyb[r] * p.basis_dot(k, r, xb);
            }
        }
        for c in 0..p.cols {
            for j in 0..p.rank {
                g.dv[c * p.rank + j] += dvtx[j] * xb[c];
            }
        }
        // dx = W^T dy, W regenerated tile-wise, never materialized.
        for c in 0..p.cols {
            let mut acc = 0.0f32;
            for j in 0..p.rank {
                acc += p.v[c * p.rank + j] * dvtx[j];
            }
            for r in 0..p.rows {
                if dyb[r] == 0.0 {
                    continue;
                }
                for k in 0..p.basis_k {
                    let a = p.alpha_eff(r, k);
                    if a != 0.0 {
                        acc += dyb[r] * a * crate::keimkern::basis_trit(p.seed, k, r, c);
                    }
                }
            }
            g.dx[b * p.cols + c] = acc;
        }
    }
    g
}

fn validate_state_matrix_inputs(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s_prev: &[f32],
) -> Result<(usize, usize), String> {
    if heads == 0 || head_dim == 0 {
        return Err("State Matrix heads and head dimension must be greater than zero".into());
    }
    let hidden = heads
        .checked_mul(head_dim)
        .ok_or_else(|| "State Matrix vector size overflow".to_string())?;
    let state_len = hidden
        .checked_mul(head_dim)
        .ok_or_else(|| "State Matrix state size overflow".to_string())?;
    for (label, actual, expected) in [
        ("q", q.len(), hidden),
        ("k", k.len(), hidden),
        ("v", v.len(), hidden),
        ("previous state", s_prev.len(), state_len),
    ] {
        if actual != expected {
            return Err(format!(
                "State Matrix {label} length mismatch: expected {expected}, got {actual}"
            ));
        }
    }
    Ok((hidden, state_len))
}

/// Exact CPU reference for one State Matrix recurrence step. Vectors are
/// head-major; each state head is a row-major [head_dim, head_dim] matrix.
pub fn cpu_state_matrix_step(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s_prev: &[f32],
    decay: f32,
    write: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let (hidden, _) = validate_state_matrix_inputs(heads, head_dim, q, k, v, s_prev)?;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut s_new = s_prev.to_vec();
    let mut out = vec![0.0; hidden];
    for head in 0..heads {
        let vector_off = head * head_dim;
        let state_off = vector_off * head_dim;
        for i in 0..head_dim {
            for j in 0..head_dim {
                let index = state_off + i * head_dim + j;
                s_new[index] =
                    decay * s_prev[index] + write * scale * v[vector_off + i] * k[vector_off + j];
            }
            let mut acc = 0.0;
            for j in 0..head_dim {
                acc += s_new[state_off + i * head_dim + j] * q[vector_off + j];
            }
            out[vector_off + i] = scale * acc;
        }
    }
    Ok((out, s_new))
}

// ------------------------------------------------- WGSL arithmetic mirror
/// Mirrors the WGSL 32-bit operations for a 32x32 -> 64-bit product.
/// Every intermediate sum is bounded; additions in `mul64_wgsl` intentionally
/// wrap because only the low 64 bits of the product are required.
fn mul32_wgsl(a: u32, b: u32) -> (u32, u32) {
    let a0 = a & 0xffff;
    let a1 = a >> 16;
    let b0 = b & 0xffff;
    let b1 = b >> 16;
    let p0 = a0 * b0;
    let p1 = a0 * b1;
    let p2 = a1 * b0;
    let p3 = a1 * b1;
    let mid = (p0 >> 16) + (p1 & 0xffff) + (p2 & 0xffff);
    let lo = (p0 & 0xffff) | (mid << 16);
    let hi = p3 + (p1 >> 16) + (p2 >> 16) + (mid >> 16);
    (lo, hi)
}

fn mul64_wgsl(a: u64, b: u64) -> u64 {
    let (lo, hi) = mul32_wgsl(a as u32, b as u32);
    let (cross0, _) = mul32_wgsl(a as u32, (b >> 32) as u32);
    let (cross1, _) = mul32_wgsl((a >> 32) as u32, b as u32);
    (lo as u64) | (hi.wrapping_add(cross0).wrapping_add(cross1) as u64) << 32
}

/// Rust mirror of the WGSL u64 emulation, using the exact same bounded
/// 32-bit arithmetic as the shader. Returns `basis_block` computed WGSL-way.
pub fn basis_block_wgsl_mirror(seed: u64, k: usize, row: usize, block: usize) -> u64 {
    let mut x = seed
        ^ mul64_wgsl(k as u64, 0xd6e8_feb8_6659_fd93)
        ^ mul64_wgsl(row as u64, 0xa076_1d64_78bd_642f)
        ^ mul64_wgsl(block as u64, 0xe703_7ed1_a0b4_28db);
    x = mul64_wgsl(x, 0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    x = mul64_wgsl(x, 0xbf58_476d_1ce4_e5b9);
    x ^= x >> 32;
    x
}

// ------------------------------------------------------------ VRAM budget
#[derive(Clone, Copy, Debug, Default)]
pub struct VramBudget {
    pub params_bytes: usize,     // learned payload resident
    pub state_bytes: usize,      // per-agent Chimera state x agents
    pub activation_bytes: usize, // per-token/batch working set estimate
    pub staging_bytes: usize,    // upload/readback staging estimate
    pub total_bytes: usize,
    pub budget_bytes: usize, // 8 GiB
}
impl VramBudget {
    pub fn estimate(model: &KeimModel, agents: usize, batch: usize) -> Self {
        let cfg = &model.cfg;
        let params = model.learned_bytes();
        let state = model.state_bytes_per_agent() * agents.max(1);
        // Activations: hidden vectors per effective layer + head logits,
        // f32, for the batch. Deliberately generous (all layers live).
        let act =
            batch.max(1) * (cfg.hidden * (model.effective_layers() * 8 + 16) + cfg.vocab * 2) * 4;
        // Staging: one projection payload + one activation round-trip.
        let staging = params + act;
        let total = params + state + act + staging;
        VramBudget {
            params_bytes: params,
            state_bytes: state,
            activation_bytes: act,
            staging_bytes: staging,
            total_bytes: total,
            budget_bytes: 8 * 1024 * 1024 * 1024,
        }
    }
    pub fn fraction_of_8gb(&self) -> f64 {
        self.total_bytes as f64 / self.budget_bytes as f64
    }
    pub fn summary(&self) -> String {
        format!(
            "VRAM est {:.2} MiB of 8192 MiB ({:.3}%): params {:.2} MiB, state {:.2} MiB, activations {:.2} MiB, staging {:.2} MiB",
            self.total_bytes as f64 / 1048576.0,
            self.fraction_of_8gb() * 100.0,
            self.params_bytes as f64 / 1048576.0,
            self.state_bytes as f64 / 1048576.0,
            self.activation_bytes as f64 / 1048576.0,
            self.staging_bytes as f64 / 1048576.0,
        )
    }
}

/// Rough RTX 3070 training-throughput estimate (ESTIMATE, not measured):
/// projection FLOPs per token vs 3070 FP32 (~20 TFLOPS) and bandwidth
/// (448 GB/s), assuming basis generation in-kernel (no weight reads).
/// Returns (flops_per_token, est_tokens_per_sec_compute_bound).
pub fn rtx3070_estimate(cfg: &KeimConfig) -> (f64, f64) {
    let h = cfg.hidden as f64;
    // Per effective layer: q/k/v/gate ~3.01 h^2 logical weights, each
    // basis_k trit MACs + rank residual; head vocab*h once per token.
    let per_layer = 3.01 * h * h * (cfg.basis_k as f64 + 2.0 * cfg.rank as f64 / h.max(1.0));
    let head = cfg.vocab as f64 * h * cfg.basis_k as f64;
    let fwd = per_layer * (cfg.layers * cfg.loops.max(1)) as f64 + head;
    let train = fwd * 3.0; // fwd + bwd ~2x fwd
    (train, 20.0e12 / train.max(1.0))
}

// ------------------------------------------------------------------- WGSL
/// Compute shaders. Packed buffers keep us at 4 storage bindings:
/// buf0 learned (alpha|u|v|bias|gates), buf1 activations (x|dy|vtx),
/// buf2 outputs (y|dx), buf3 grads (dalpha|du|dv|dbias).
/// Offsets (in f32 elements) ride in the uniform. Basis tiles are
/// generated in-kernel per thread and discarded — no whole-matrix
/// materialization in VRAM, ever.
pub const WGSL: &str = r#"
struct Params {
  rows: u32, cols: u32, basis_k: u32, rank: u32, batch: u32,
  seed_lo: u32, seed_hi: u32, alpha_scale: f32, gate_mode: u32,
  o_alpha: u32, o_u: u32, o_v: u32, o_bias: u32, o_gates: u32,
  o_x: u32, o_dy: u32, o_vtx: u32, o_y: u32, o_dx: u32,
  o_dalpha: u32, o_du: u32, o_dv: u32, o_dbias: u32,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> buf0: array<f32>;
@group(0) @binding(2) var<storage, read> buf1: array<f32>;
@group(0) @binding(3) var<storage, read_write> buf2: array<f32>;
@group(0) @binding(4) var<storage, read_write> buf3: array<f32>;

// u64 as vec2<u32> (lo,hi). Each 16-bit partial product fits u32;
// `mid` is at most 3*65535 and the high-word sum is the exact high half.
fn mul32(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu; let a1 = a >> 16u;
  let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p0 = a0 * b0;
  let p1 = a0 * b1;
  let p2 = a1 * b0;
  let p3 = a1 * b1;
  let mid = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
  let lo = (p0 & 0xffffu) | (mid << 16u);
  let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
  return vec2<u32>(lo, hi);
}
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = mul32(a.x, b.x);
  let cross0 = mul32(a.x, b.y).x;
  let cross1 = mul32(a.y, b.x).x;
  return vec2<u32>(lo.x, lo.y + cross0 + cross1);
}
fn basis_block(k: u32, row: u32, block: u32) -> vec2<u32> {
  var x = vec2<u32>(P.seed_lo, P.seed_hi)
    ^ mul64(vec2<u32>(k, 0u), vec2<u32>(0x6659fd93u, 0xd6e8feb8u))
    ^ mul64(vec2<u32>(row, 0u), vec2<u32>(0x78bd642fu, 0xa0761d64u))
    ^ mul64(vec2<u32>(block, 0u), vec2<u32>(0xa0b428dbu, 0xe7037ed1u));
  x = mul64(x, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
  x = x ^ vec2<u32>((x.x >> 29u) | (x.y << 3u), x.y >> 29u);
  x = mul64(x, vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
  x = x ^ vec2<u32>(x.y, 0u);
  return x;
}
fn trit(packed: vec2<u32>, j: u32) -> f32 {
  var bits: u32;
  if (j < 16u) { bits = (packed.x >> (j * 2u)) & 3u; }
  else { bits = (packed.y >> ((j - 16u) * 2u)) & 3u; }
  if (bits == 0u) { return -1.0; }
  if (bits == 2u) { return 1.0; }
  return 0.0;
}
fn alpha_eff(r: u32, k: u32) -> f32 {
  let a = buf0[P.o_alpha + r * P.basis_k + k];
  if (P.gate_mode == 0u) { return a; }
  let gamma = buf0[P.o_gates + k * 2u];
  let beta = buf0[P.o_gates + k * 2u + 1u];
  return gamma * a + beta * P.alpha_scale;
}
fn basis_dot(k: u32, r: u32, b: u32) -> f32 {
  var dot = 0.0;
  let nblocks = (P.cols + 31u) / 32u;
  for (var blk = 0u; blk < nblocks; blk++) {
    let packed = basis_block(k, r, blk);
    for (var j = 0u; j < 32u; j++) {
      let c = blk * 32u + j;
      if (c < P.cols) {
        dot += trit(packed, j) * buf1[P.o_x + b * P.cols + c];
      }
    }
  }
  return dot;
}

@compute @workgroup_size(64)
fn fwd_vtx(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.batch * P.rank) { return; }
  let b = idx / P.rank; let j = idx % P.rank;
  var acc = 0.0;
  for (var c = 0u; c < P.cols; c++) {
    acc += buf0[P.o_v + c * P.rank + j] * buf1[P.o_x + b * P.cols + c];
  }
  buf2[P.o_vtx + idx] = acc;
}

@compute @workgroup_size(64)
fn fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.batch * P.rows) { return; }
  let b = idx / P.rows; let r = idx % P.rows;
  var acc = buf0[P.o_bias + r];
  for (var j = 0u; j < P.rank; j++) {
    acc += buf0[P.o_u + r * P.rank + j] * buf2[P.o_vtx + b * P.rank + j];
  }
  for (var k = 0u; k < P.basis_k; k++) {
    let a = alpha_eff(r, k);
    if (a != 0.0) { acc += a * basis_dot(k, r, b); }
  }
  buf2[P.o_y + idx] = acc;
}

// Backward, one thread per row: dbias, dalpha, dU.
@compute @workgroup_size(64)
fn bwd_row(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= P.rows) { return; }
  var db = 0.0;
  for (var b = 0u; b < P.batch; b++) { db += buf1[P.o_dy + b * P.rows + r]; }
  buf3[P.o_dbias + r] = db;
  for (var k = 0u; k < P.basis_k; k++) {
    var gamma = 1.0;
    if (P.gate_mode != 0u) { gamma = buf0[P.o_gates + k * 2u]; }
    var acc = 0.0;
    for (var b = 0u; b < P.batch; b++) {
      acc += buf1[P.o_dy + b * P.rows + r] * basis_dot(k, r, b);
    }
    buf3[P.o_dalpha + r * P.basis_k + k] = gamma * acc;
  }
  for (var j = 0u; j < P.rank; j++) {
    var acc = 0.0;
    for (var b = 0u; b < P.batch; b++) {
      acc += buf1[P.o_dy + b * P.rows + r] * buf2[P.o_vtx + b * P.rank + j];
    }
    buf3[P.o_du + r * P.rank + j] = acc;
  }
}

// Backward, one thread per (col, rank j): dV. dvtx recomputed per thread
// (small); keeps buffers packed and stateless.
@compute @workgroup_size(64)
fn bwd_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.cols * P.rank) { return; }
  let c = idx / P.rank; let j = idx % P.rank;
  var acc = 0.0;
  for (var b = 0u; b < P.batch; b++) {
    var dvtx = 0.0;
    for (var r = 0u; r < P.rows; r++) {
      dvtx += buf1[P.o_dy + b * P.rows + r] * buf0[P.o_u + r * P.rank + j];
    }
    acc += dvtx * buf1[P.o_x + b * P.cols + c];
  }
  buf3[P.o_dv + idx] = acc;
}

// Backward, one thread per (batch, col): dx = W^T dy, W regenerated.
@compute @workgroup_size(64)
fn bwd_x(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= P.batch * P.cols) { return; }
  let b = idx / P.cols; let c = idx % P.cols;
  var acc = 0.0;
  for (var j = 0u; j < P.rank; j++) {
    var dvtx = 0.0;
    for (var r = 0u; r < P.rows; r++) {
      dvtx += buf1[P.o_dy + b * P.rows + r] * buf0[P.o_u + r * P.rank + j];
    }
    acc += buf0[P.o_v + c * P.rank + j] * dvtx;
  }
  let blk = c / 32u; let jj = c % 32u;
  for (var r = 0u; r < P.rows; r++) {
    let dy = buf1[P.o_dy + b * P.rows + r];
    if (dy != 0.0) {
      for (var k = 0u; k < P.basis_k; k++) {
        let a = alpha_eff(r, k);
        if (a != 0.0) {
          acc += dy * a * trit(basis_block(k, r, blk), jj);
        }
      }
    }
  }
  buf2[P.o_dx + idx] = acc;
}
"#;

const STATE_MATRIX_WGSL: &str = r#"
struct StateMatrixParams {
  heads: u32,
  head_dim: u32,
  decay: f32,
  write: f32,
  scale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}
@group(0) @binding(0) var<uniform> P: StateMatrixParams;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// One invocation owns one state row and its corresponding output element.
// input = [q, k, v, previous_state]; output = [y, updated_state].
@compute @workgroup_size(64)
fn state_matrix_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let hidden = P.heads * P.head_dim;
  if (row >= hidden) { return; }
  let head = row / P.head_dim;
  let i = row % P.head_dim;
  let vector_off = head * P.head_dim;
  let state_off = head * P.head_dim * P.head_dim + i * P.head_dim;
  var acc = 0.0;
  for (var j = 0u; j < P.head_dim; j++) {
    let old_index = state_off + j;
    let q_value = input[vector_off + j];
    let k_value = input[hidden + vector_off + j];
    let v_value = input[2u * hidden + row];
    let previous = input[3u * hidden + old_index];
    let updated = P.decay * previous
      + P.write * P.scale * v_value * k_value;
    output[hidden + old_index] = updated;
    acc += updated * q_value;
  }
  output[row] = P.scale * acc;
}
"#;

const DENSE_WGSL: &str = r#"
struct DenseParams { rows: u32, cols: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> P: DenseParams;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> input: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(64)
fn dense_matvec(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= P.rows) { return; }
  var acc = bias[row];
  for (var col = 0u; col < P.cols; col++) {
    acc += weights[row * P.cols + col] * input[col];
  }
  output[row] = acc;
}
"#;

// ------------------------------------------------------------- device probe
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeviceChoice {
    Auto,
    Cpu,
    Gpu,
}
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub available: bool,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub detail: String,
}
impl GpuInfo {
    pub fn unavailable(detail: impl Into<String>) -> Self {
        GpuInfo {
            available: false,
            name: String::new(),
            backend: String::new(),
            device_type: String::new(),
            detail: detail.into(),
        }
    }
    pub fn summary(&self) -> String {
        if self.available {
            format!(
                "GPU: {} ({}, {})",
                self.name, self.backend, self.device_type
            )
        } else {
            format!("GPU unavailable — CPU fallback ({})", self.detail)
        }
    }
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod engine {
    use super::*;
    use wgpu::util::DeviceExt;

    pub struct GpuEngine {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pub info: GpuInfo,
        pipelines: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
        layout: wgpu::BindGroupLayout,
        ttt_pipeline: wgpu::ComputePipeline,
        ttt_layout: wgpu::BindGroupLayout,
        gated_delta_pipeline: wgpu::ComputePipeline,
        gated_delta_layout: wgpu::BindGroupLayout,
        liv_pipeline: wgpu::ComputePipeline,
        liv_layout: wgpu::BindGroupLayout,
        state_matrix_pipeline: wgpu::ComputePipeline,
        state_matrix_layout: wgpu::BindGroupLayout,
        dense_pipeline: wgpu::ComputePipeline,
        dense_layout: wgpu::BindGroupLayout,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        rows: u32,
        cols: u32,
        basis_k: u32,
        rank: u32,
        batch: u32,
        seed_lo: u32,
        seed_hi: u32,
        alpha_scale: f32,
        gate_mode: u32,
        o_alpha: u32,
        o_u: u32,
        o_v: u32,
        o_bias: u32,
        o_gates: u32,
        o_x: u32,
        o_dy: u32,
        o_vtx: u32,
        o_y: u32,
        o_dx: u32,
        o_dalpha: u32,
        o_du: u32,
        o_dv: u32,
        o_dbias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct StateMatrixParams {
        heads: u32,
        head_dim: u32,
        decay: f32,
        write: f32,
        scale: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct DenseParams {
        rows: u32,
        cols: u32,
        pad0: u32,
        pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct TttParams {
        heads: u32,
        head_dim: u32,
        decay: f32,
        eta: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct LivParams {
        channels: u32,
        width: u32,
        history_len: u32,
        pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct KeimGatedDeltaParams {
        heads: u32,
        dim: u32,
        decay: f32,
        write: f32,
        scale: f32,
        pad: u32,
    }

    fn instance() -> wgpu::Instance {
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        })
    }

    fn panic_reason(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else if let Some(message) = payload.downcast_ref::<&'static str>() {
            (*message).to_string()
        } else {
            "unknown GPU panic".into()
        }
    }

    pub fn probe() -> GpuInfo {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let inst = instance();
            pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .map(|a| {
                let i = a.get_info();
                GpuInfo {
                    available: true,
                    name: i.name,
                    backend: format!("{:?}", i.backend),
                    device_type: format!("{:?}", i.device_type),
                    detail: String::new(),
                }
            })
        }));
        match result {
            Ok(Some(info)) => info,
            Ok(None) => GpuInfo::unavailable("no Vulkan/DX12/Metal adapter found"),
            Err(payload) => {
                GpuInfo::unavailable(format!("GPU probe failed: {}", panic_reason(payload)))
            }
        }
    }

    impl GpuEngine {
        pub fn new() -> Result<Self, String> {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(Self::new_inner)) {
                Ok(result) => result,
                Err(payload) => Err(format!(
                    "GPU engine initialization panicked: {}",
                    panic_reason(payload)
                )),
            }
        }

        fn new_inner() -> Result<Self, String> {
            let inst = instance();
            let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .ok_or("no GPU adapter found (Vulkan/DX12/Metal); CPU fallback")?;
            let ai = adapter.get_info();
            let info = GpuInfo {
                available: true,
                name: ai.name.clone(),
                backend: format!("{:?}", ai.backend),
                device_type: format!("{:?}", ai.device_type),
                detail: String::new(),
            };
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("keimkern-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| format!("request_device failed: {e}"))?;
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keimkern-proj"),
                source: wgpu::ShaderSource::Wgsl(WGSL.into()),
            });
            let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("keimkern-proj-layout"),
                entries: &[
                    entry(0, wgpu::BufferBindingType::Uniform),
                    entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
                    entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                ],
            });
            let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("keimkern-proj-pl"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let mut pipelines = std::collections::HashMap::new();
            for name in ["fwd_vtx", "fwd", "bwd_row", "bwd_v", "bwd_x"] {
                pipelines.insert(
                    name,
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(name),
                        layout: Some(&pl_layout),
                        module: &shader,
                        entry_point: Some(name),
                        compilation_options: Default::default(),
                        cache: None,
                    }),
                );
            }
            let state_matrix_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keimkern-state-matrix"),
                source: wgpu::ShaderSource::Wgsl(STATE_MATRIX_WGSL.into()),
            });
            let state_matrix_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("keimkern-state-matrix-layout"),
                    entries: &[
                        entry(0, wgpu::BufferBindingType::Uniform),
                        entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                });
            let state_matrix_pl_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("keimkern-state-matrix-pl"),
                    bind_group_layouts: &[&state_matrix_layout],
                    push_constant_ranges: &[],
                });
            let state_matrix_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("state_matrix_step"),
                    layout: Some(&state_matrix_pl_layout),
                    module: &state_matrix_shader,
                    entry_point: Some("state_matrix_step"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let ttt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keimkern-ttt"),
                source: wgpu::ShaderSource::Wgsl(super::gpu_ttt::WGSL.into()),
            });
            let ttt_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("keimkern-ttt-layout"),
                entries: &[
                    entry(0, wgpu::BufferBindingType::Uniform),
                    entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                ],
            });
            let ttt_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("keimkern-ttt-pl"),
                    bind_group_layouts: &[&ttt_layout],
                    push_constant_ranges: &[],
                });
            let ttt_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("keimkern-ttt-step"),
                layout: Some(&ttt_pipeline_layout),
                module: &ttt_shader,
                entry_point: Some("ttt_step"),
                compilation_options: Default::default(),
                cache: None,
            });
            let gated_delta_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keimkern-gated-delta"),
                source: wgpu::ShaderSource::Wgsl(super::gpu_gated_delta::KEIMKERN_WGSL.into()),
            });
            let gated_delta_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("keimkern-gated-delta-layout"),
                    entries: &[
                        entry(0, wgpu::BufferBindingType::Uniform),
                        entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                });
            let gated_delta_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("keimkern-gated-delta-pl"),
                    bind_group_layouts: &[&gated_delta_layout],
                    push_constant_ranges: &[],
                });
            let gated_delta_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("keimkern-gated-delta-step"),
                    layout: Some(&gated_delta_pipeline_layout),
                    module: &gated_delta_shader,
                    entry_point: Some("keimkern_gdn_step"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let liv_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keimkern-liv-token-step"),
                source: wgpu::ShaderSource::Wgsl(super::gpu_token_step::LIV_TOKEN_STEP_WGSL.into()),
            });
            let liv_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("keimkern-liv-layout"),
                entries: &[
                    entry(0, wgpu::BufferBindingType::Uniform),
                    entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                ],
            });
            let liv_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("keimkern-liv-pl"),
                    bind_group_layouts: &[&liv_layout],
                    push_constant_ranges: &[],
                });
            let liv_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("keimkern-liv-token-step"),
                layout: Some(&liv_pipeline_layout),
                module: &liv_shader,
                entry_point: Some("liv_token_step"),
                compilation_options: Default::default(),
                cache: None,
            });
            let dense_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keimkern-dense"),
                source: wgpu::ShaderSource::Wgsl(DENSE_WGSL.into()),
            });
            let dense_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("keimkern-dense-layout"),
                entries: &[
                    entry(0, wgpu::BufferBindingType::Uniform),
                    entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                ],
            });
            let dense_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("keimkern-dense-pl"),
                    bind_group_layouts: &[&dense_layout],
                    push_constant_ranges: &[],
                });
            let dense_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("keimkern-dense-matvec"),
                layout: Some(&dense_pipeline_layout),
                module: &dense_shader,
                entry_point: Some("dense_matvec"),
                compilation_options: Default::default(),
                cache: None,
            });
            Ok(GpuEngine {
                device,
                queue,
                info,
                pipelines,
                layout,
                ttt_pipeline,
                ttt_layout,
                gated_delta_pipeline,
                gated_delta_layout,
                liv_pipeline,
                liv_layout,
                state_matrix_pipeline,
                state_matrix_layout,
                dense_pipeline,
                dense_layout,
            })
        }

        fn validate_device_limits(
            &self,
            p: &Proj,
            x: &[f32],
            dy: Option<&[f32]>,
            batch: usize,
            backward: bool,
        ) -> Result<(), String> {
            validate_proj(p, x, dy, batch)?;
            let learned = p.alpha.len() + p.u.len() + p.v.len() + p.bias.len() + p.basis_k * 2;
            let inputs = x.len() + dy.map_or(0, <[f32]>::len);
            let vtx = batch * p.rank;
            let y = batch * p.rows;
            let dx = batch * p.cols;
            let outputs = (vtx + y + dx).max(1);
            let grads = (p.rows * p.basis_k + p.rows * p.rank + p.cols * p.rank + p.rows).max(1);
            let limits = self.device.limits();
            let max_storage_bytes = limits.max_storage_buffer_binding_size as u64;
            for (label, len) in [
                ("learned", learned),
                ("activations", inputs.max(1)),
                ("outputs", outputs),
                ("gradients", grads),
            ] {
                let bytes = (len as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("GPU {label} buffer size overflow"))?;
                if bytes > max_storage_bytes || bytes > limits.max_buffer_size {
                    return Err(format!(
                        "GPU {label} buffer needs {bytes} bytes; device limit is {} bytes",
                        max_storage_bytes.min(limits.max_buffer_size)
                    ));
                }
            }
            let max_items = limits.max_compute_workgroups_per_dimension as u64 * 64;
            let dispatches = [batch * p.rank, batch * p.rows]
                .into_iter()
                .chain(if backward {
                    vec![p.rows, p.cols * p.rank, batch * p.cols]
                } else {
                    Vec::new()
                });
            if dispatches.into_iter().any(|n| n as u64 > max_items) {
                return Err(format!(
                    "GPU dispatch exceeds the device limit of {max_items} invocations per dimension"
                ));
            }
            Ok(())
        }

        fn run(
            &self,
            p: &Proj,
            x: &[f32],
            dy: Option<&[f32]>,
            batch: usize,
            backward: bool,
        ) -> (Vec<f32>, Option<ProjGrads>) {
            // Pack buf0 learned, buf1 activations, buf2 outputs, buf3 grads.
            let gates_flat: Vec<f32> = match p.gates {
                Some(g) => g.iter().flat_map(|(a, b)| [*a, *b]).collect(),
                None => vec![0.0; p.basis_k * 2],
            };
            let o_alpha = 0u32;
            let o_u = (p.alpha.len()) as u32;
            let o_v = o_u + p.u.len() as u32;
            let o_bias = o_v + p.v.len() as u32;
            let o_gates = o_bias + p.bias.len() as u32;
            let mut buf0 = Vec::with_capacity(o_gates as usize + gates_flat.len());
            buf0.extend_from_slice(p.alpha);
            buf0.extend_from_slice(p.u);
            buf0.extend_from_slice(p.v);
            buf0.extend_from_slice(p.bias);
            buf0.extend_from_slice(&gates_flat);

            let o_x = 0u32;
            let o_dy = x.len() as u32;
            let dy_slice: &[f32] = dy.unwrap_or(&[]);
            let mut buf1 = Vec::with_capacity(x.len() + dy_slice.len().max(1));
            buf1.extend_from_slice(x);
            buf1.extend_from_slice(dy_slice);
            if buf1.is_empty() {
                buf1.push(0.0);
            }

            let vtx_len = batch * p.rank;
            let y_len = batch * p.rows;
            let dx_len = batch * p.cols;
            let o_vtx = 0u32;
            let o_y = vtx_len as u32;
            let o_dx = (vtx_len + y_len) as u32;
            let buf2_len = (vtx_len + y_len + dx_len).max(1);

            let o_dalpha = 0u32;
            let o_du = (p.rows * p.basis_k) as u32;
            let o_dv = o_du + (p.rows * p.rank) as u32;
            let o_dbias = o_dv + (p.cols * p.rank) as u32;
            let buf3_len = (o_dbias as usize + p.rows).max(1);

            let params = Params {
                rows: p.rows as u32,
                cols: p.cols as u32,
                basis_k: p.basis_k as u32,
                rank: p.rank as u32,
                batch: batch as u32,
                seed_lo: p.seed as u32,
                seed_hi: (p.seed >> 32) as u32,
                alpha_scale: p.alpha_scale,
                gate_mode: if p.gates.is_some() { 1 } else { 0 },
                o_alpha,
                o_u,
                o_v,
                o_bias,
                o_gates,
                o_x,
                o_dy,
                o_vtx,
                o_y,
                o_dx,
                o_dalpha,
                o_du,
                o_dv,
                o_dbias,
            };
            let mk = |label: &str, data: &[f32], usage: wgpu::BufferUsages| {
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents: bytemuck::cast_slice(data),
                        usage,
                    })
            };
            let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            let b_params = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let b0 = mk("learned", &buf0, storage);
            let b1 = mk("activations", &buf1, storage);
            let b2 = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("outputs"),
                size: (buf2_len * 4) as u64,
                usage: storage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let b3 = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grads"),
                size: (buf3_len * 4) as u64,
                usage: storage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("keimkern-proj-bind"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: b_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: b0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b2.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: b3.as_entire_binding(),
                    },
                ],
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            let dispatch = |enc: &mut wgpu::CommandEncoder, name: &str, n: usize| {
                if n == 0 {
                    return;
                }
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipelines[name]);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(((n + 63) / 64) as u32, 1, 1);
            };
            dispatch(&mut enc, "fwd_vtx", batch * p.rank);
            dispatch(&mut enc, "fwd", batch * p.rows);
            if backward {
                dispatch(&mut enc, "bwd_row", p.rows);
                dispatch(&mut enc, "bwd_v", p.cols * p.rank);
                dispatch(&mut enc, "bwd_x", batch * p.cols);
            }
            // Readback staging.
            let stage = |enc: &mut wgpu::CommandEncoder, src: &wgpu::Buffer, n: usize| {
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("staging"),
                    size: (n * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                enc.copy_buffer_to_buffer(src, 0, &buf, 0, (n * 4) as u64);
                buf
            };
            let s2 = stage(&mut enc, &b2, buf2_len);
            let s3 = stage(&mut enc, &b3, buf3_len);
            self.queue.submit([enc.finish()]);
            let read = |buf: &wgpu::Buffer, n: usize| -> Vec<f32> {
                let slice = buf.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                let _ = self.device.poll(wgpu::Maintain::Wait);
                rx.recv()
                    .ok()
                    .and_then(|r| r.ok())
                    .expect("gpu readback map");
                let data = slice.get_mapped_range();
                let out: Vec<f32> = bytemuck::cast_slice(&data)[..n].to_vec();
                drop(data);
                buf.unmap();
                out
            };
            let out2 = read(&s2, buf2_len);
            let y = out2[o_y as usize..o_y as usize + y_len].to_vec();
            let grads = if backward {
                let out3 = read(&s3, buf3_len);
                Some(ProjGrads {
                    dalpha: out3[o_dalpha as usize..o_dalpha as usize + p.rows * p.basis_k]
                        .to_vec(),
                    du: out3[o_du as usize..o_du as usize + p.rows * p.rank].to_vec(),
                    dv: out3[o_dv as usize..o_dv as usize + p.cols * p.rank].to_vec(),
                    dbias: out3[o_dbias as usize..o_dbias as usize + p.rows].to_vec(),
                    dx: out2[o_dx as usize..o_dx as usize + dx_len].to_vec(),
                })
            } else {
                None
            };
            (y, grads)
        }

        fn validate_state_matrix_device_limits(
            &self,
            heads: usize,
            head_dim: usize,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            s_prev: &[f32],
        ) -> Result<(usize, usize, usize, usize), String> {
            let (hidden, state_len) =
                super::validate_state_matrix_inputs(heads, head_dim, q, k, v, s_prev)?;
            let packed_input = hidden
                .checked_mul(3)
                .and_then(|n| n.checked_add(state_len))
                .ok_or_else(|| "State Matrix input buffer size overflow".to_string())?;
            let packed_output = hidden
                .checked_add(state_len)
                .ok_or_else(|| "State Matrix output buffer size overflow".to_string())?;
            if [
                heads,
                head_dim,
                hidden,
                state_len,
                packed_input,
                packed_output,
            ]
            .into_iter()
            .any(|n| n > u32::MAX as usize)
            {
                return Err("State Matrix packed offsets exceed the shader index width".into());
            }
            let limits = self.device.limits();
            let max_storage_bytes = limits.max_storage_buffer_binding_size as u64;
            for (label, len) in [("input", packed_input), ("output", packed_output)] {
                let bytes = (len as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("State Matrix {label} buffer size overflow"))?;
                if bytes > max_storage_bytes || bytes > limits.max_buffer_size {
                    return Err(format!(
                        "State Matrix {label} buffer needs {bytes} bytes; device limit is {} bytes",
                        max_storage_bytes.min(limits.max_buffer_size)
                    ));
                }
            }
            let workgroups = hidden.div_ceil(64) as u64;
            if workgroups > limits.max_compute_workgroups_per_dimension as u64 {
                return Err("State Matrix dispatch exceeds the device workgroup limit".into());
            }
            Ok((hidden, state_len, packed_input, packed_output))
        }

        fn run_state_matrix_inner(
            &self,
            heads: usize,
            head_dim: usize,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            s_prev: &[f32],
            decay: f32,
            write: f32,
            hidden: usize,
            state_len: usize,
            packed_input: usize,
            packed_output: usize,
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            let mut input = Vec::with_capacity(packed_input);
            input.extend_from_slice(q);
            input.extend_from_slice(k);
            input.extend_from_slice(v);
            input.extend_from_slice(s_prev);
            let params = StateMatrixParams {
                heads: heads as u32,
                head_dim: head_dim as u32,
                decay,
                write,
                scale: 1.0 / (head_dim as f32).sqrt(),
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            let b_params = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("state-matrix-params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let b_input = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("state-matrix-input"),
                    contents: bytemuck::cast_slice(&input),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let b_output = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("state-matrix-output"),
                size: (packed_output * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("state-matrix-bind"),
                layout: &self.state_matrix_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: b_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: b_input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b_output.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.state_matrix_pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(hidden.div_ceil(64) as u32, 1, 1);
            }
            let output_bytes = (packed_output * 4) as u64;
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("state-matrix-readback"),
                size: output_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&b_output, 0, &staging, 0, output_bytes);
            self.queue.submit([encoder.finish()]);
            let slice = staging.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            let _ = self.device.poll(wgpu::Maintain::Wait);
            receiver
                .recv()
                .map_err(|error| format!("State Matrix readback callback failed: {error}"))?
                .map_err(|error| format!("State Matrix readback mapping failed: {error}"))?;
            let mapped = slice.get_mapped_range();
            let values: Vec<f32> = bytemuck::cast_slice(&mapped)[..packed_output].to_vec();
            drop(mapped);
            staging.unmap();
            let out = values[..hidden].to_vec();
            let s_new = values[hidden..hidden + state_len].to_vec();
            Ok((out, s_new))
        }

        pub fn try_state_matrix_step(
            &self,
            heads: usize,
            head_dim: usize,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            s_prev: &[f32],
            decay: f32,
            write: f32,
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            let (hidden, state_len, packed_input, packed_output) =
                self.validate_state_matrix_device_limits(heads, head_dim, q, k, v, s_prev)?;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.run_state_matrix_inner(
                    heads,
                    head_dim,
                    q,
                    k,
                    v,
                    s_prev,
                    decay,
                    write,
                    hidden,
                    state_len,
                    packed_input,
                    packed_output,
                )
            })) {
                Ok(result) => result,
                Err(payload) => Err(format!(
                    "GPU State Matrix recurrence failed: {}",
                    panic_reason(payload)
                )),
            }
        }

        pub fn try_ttt_step(
            &self,
            heads: usize,
            head_dim: usize,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            state: &[f32],
            decay: f32,
            eta: f32,
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            let (hidden, state_len) =
                super::gpu_ttt::validate(heads, head_dim, q, k, v, state, decay, eta)?;
            let input_len = hidden
                .checked_mul(3)
                .and_then(|size| size.checked_add(state_len))
                .ok_or_else(|| "TTT packed input size overflow".to_string())?;
            let output_len = hidden
                .checked_add(state_len)
                .ok_or_else(|| "TTT packed output size overflow".to_string())?;
            let limits = self.device.limits();
            let max_storage_bytes = limits.max_storage_buffer_binding_size as u64;
            for (label, len) in [("input", input_len), ("output", output_len)] {
                let bytes = (len as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("TTT {label} byte size overflow"))?;
                if bytes > max_storage_bytes || bytes > limits.max_buffer_size {
                    return Err(format!("TTT {label} buffer exceeds device limits"));
                }
            }
            if hidden.div_ceil(64) as u64 > limits.max_compute_workgroups_per_dimension as u64 {
                return Err("TTT dispatch exceeds device workgroup limit".into());
            }
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut packed = Vec::with_capacity(input_len);
                packed.extend_from_slice(q);
                packed.extend_from_slice(k);
                packed.extend_from_slice(v);
                packed.extend_from_slice(state);
                let params = TttParams {
                    heads: heads as u32,
                    head_dim: head_dim as u32,
                    decay,
                    eta,
                };
                let b_params = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("ttt-params"),
                        contents: bytemuck::bytes_of(&params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let b_input = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("ttt-input"),
                        contents: bytemuck::cast_slice(&packed),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let output_bytes = (output_len * 4) as u64;
                let b_output = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ttt-output"),
                    size: output_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ttt-bind"),
                    layout: &self.ttt_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: b_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_output.as_entire_binding(),
                        },
                    ],
                });
                let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ttt-readback"),
                    size: output_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.ttt_pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(hidden.div_ceil(64) as u32, 1, 1);
                }
                encoder.copy_buffer_to_buffer(&b_output, 0, &staging, 0, output_bytes);
                self.queue.submit([encoder.finish()]);
                let slice = staging.slice(..);
                let (sender, receiver) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
                let _ = self.device.poll(wgpu::Maintain::Wait);
                receiver
                    .recv()
                    .map_err(|error| format!("TTT readback callback failed: {error}"))?
                    .map_err(|error| format!("TTT readback mapping failed: {error}"))?;
                let mapped = slice.get_mapped_range();
                let values = bytemuck::cast_slice::<u8, f32>(&mapped)[..output_len].to_vec();
                drop(mapped);
                staging.unmap();
                if values.iter().any(|value| !value.is_finite()) {
                    return Err("TTT GPU produced non-finite output".into());
                }
                Ok((values[..hidden].to_vec(), values[hidden..].to_vec()))
            })) {
                Ok(result) => result,
                Err(payload) => Err(format!(
                    "GPU TTT recurrence failed: {}",
                    panic_reason(payload)
                )),
            }
        }

        pub fn try_keimkern_gated_delta_step(
            &self,
            heads: usize,
            head_dim: usize,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            state: &[f32],
            decay: f32,
            write: f32,
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            let (hidden, state_len, input_len, output_len) =
                super::gpu_gated_delta::validate_keimkern(
                    heads, head_dim, q, k, v, state, decay, write,
                )?;
            let limits = self.device.limits();
            let max_storage_bytes = limits.max_storage_buffer_binding_size as u64;
            for (label, len) in [("input", input_len), ("output", output_len)] {
                let bytes = (len as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("Gated Delta {label} byte size overflow"))?;
                if bytes > max_storage_bytes || bytes > limits.max_buffer_size {
                    return Err(format!("Gated Delta {label} buffer exceeds device limits"));
                }
            }
            if hidden.div_ceil(64) as u64 > limits.max_compute_workgroups_per_dimension as u64 {
                return Err("Gated Delta dispatch exceeds device workgroup limit".into());
            }
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut packed = Vec::with_capacity(input_len);
                packed.extend_from_slice(q);
                packed.extend_from_slice(k);
                packed.extend_from_slice(v);
                packed.extend_from_slice(state);
                let params = KeimGatedDeltaParams {
                    heads: heads as u32,
                    dim: head_dim as u32,
                    decay,
                    write,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    pad: 0,
                };
                let b_params = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("gated-delta-params"),
                        contents: bytemuck::bytes_of(&params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let b_input = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("gated-delta-input"),
                        contents: bytemuck::cast_slice(&packed),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let output_bytes = (output_len as u64) * 4;
                let b_output = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gated-delta-output"),
                    size: output_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gated-delta-bind"),
                    layout: &self.gated_delta_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: b_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_output.as_entire_binding(),
                        },
                    ],
                });
                let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gated-delta-readback"),
                    size: output_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.gated_delta_pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(hidden.div_ceil(64) as u32, 1, 1);
                }
                encoder.copy_buffer_to_buffer(&b_output, 0, &staging, 0, output_bytes);
                self.queue.submit([encoder.finish()]);
                let slice = staging.slice(..);
                let (sender, receiver) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
                let _ = self.device.poll(wgpu::Maintain::Wait);
                receiver
                    .recv()
                    .map_err(|error| format!("Gated Delta readback callback failed: {error}"))?
                    .map_err(|error| format!("Gated Delta readback mapping failed: {error}"))?;
                let mapped = slice.get_mapped_range();
                let values = bytemuck::cast_slice::<u8, f32>(&mapped)[..output_len].to_vec();
                drop(mapped);
                staging.unmap();
                if values.iter().any(|value| !value.is_finite()) {
                    return Err("Gated Delta GPU produced non-finite output".into());
                }
                Ok((
                    values[..hidden].to_vec(),
                    values[hidden..hidden + state_len].to_vec(),
                ))
            })) {
                Ok(result) => result,
                Err(payload) => Err(format!(
                    "GPU Gated Delta recurrence failed: {}",
                    panic_reason(payload)
                )),
            }
        }

        pub fn try_liv_token_step(
            &self,
            channels: usize,
            width: usize,
            input: &[f32],
            history: &[f32],
            history_len: usize,
            weights: &[f32],
            input_scale: &[f32],
        ) -> Result<Vec<f32>, String> {
            super::gpu_token_step::validate_liv_token_step(
                channels,
                width,
                input,
                history,
                history_len,
                weights,
                input_scale,
            )?;
            let packed_len = input
                .len()
                .checked_add(history.len())
                .and_then(|size| size.checked_add(weights.len()))
                .and_then(|size| size.checked_add(input_scale.len()))
                .ok_or_else(|| "LIV packed input size overflow".to_string())?;
            let limits = self.device.limits();
            let max_storage_bytes = limits.max_storage_buffer_binding_size as u64;
            for (label, len) in [("input", packed_len), ("output", channels)] {
                let bytes = (len as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("LIV {label} byte size overflow"))?;
                if bytes > max_storage_bytes || bytes > limits.max_buffer_size {
                    return Err(format!("LIV {label} buffer exceeds device limits"));
                }
            }
            if channels.div_ceil(64) as u64 > limits.max_compute_workgroups_per_dimension as u64 {
                return Err("LIV dispatch exceeds device workgroup limit".into());
            }
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut packed = Vec::with_capacity(packed_len);
                packed.extend_from_slice(input);
                packed.extend_from_slice(history);
                packed.extend_from_slice(weights);
                packed.extend_from_slice(input_scale);
                let params = LivParams {
                    channels: channels as u32,
                    width: width as u32,
                    history_len: history_len as u32,
                    pad: 0,
                };
                let b_params = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("liv-params"),
                        contents: bytemuck::bytes_of(&params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let b_input = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("liv-packed-input"),
                        contents: bytemuck::cast_slice(&packed),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let output_bytes = (channels * 4) as u64;
                let b_output = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("liv-output"),
                    size: output_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("liv-bind"),
                    layout: &self.liv_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: b_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b_input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_output.as_entire_binding(),
                        },
                    ],
                });
                let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("liv-readback"),
                    size: output_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.liv_pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(channels.div_ceil(64) as u32, 1, 1);
                }
                encoder.copy_buffer_to_buffer(&b_output, 0, &staging, 0, output_bytes);
                self.queue.submit([encoder.finish()]);
                let slice = staging.slice(..);
                let (sender, receiver) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
                let _ = self.device.poll(wgpu::Maintain::Wait);
                receiver
                    .recv()
                    .map_err(|error| format!("LIV readback callback failed: {error}"))?
                    .map_err(|error| format!("LIV readback mapping failed: {error}"))?;
                let mapped = slice.get_mapped_range();
                let values = bytemuck::cast_slice::<u8, f32>(&mapped)[..channels].to_vec();
                drop(mapped);
                staging.unmap();
                if values.iter().any(|value| !value.is_finite()) {
                    return Err("LIV GPU produced non-finite output".into());
                }
                Ok(values)
            })) {
                Ok(result) => result,
                Err(payload) => Err(format!(
                    "GPU LIV token step failed: {}",
                    panic_reason(payload)
                )),
            }
        }

        pub fn try_dense_forward(
            &self,
            rows: usize,
            cols: usize,
            weights: &[f32],
            bias: &[f32],
            input: &[f32],
        ) -> Result<Vec<f32>, String> {
            if rows == 0 || cols == 0 || rows > u32::MAX as usize || cols > u32::MAX as usize {
                return Err("Dense GPU dimensions must be nonzero and fit shader indices".into());
            }
            let weight_count = rows
                .checked_mul(cols)
                .ok_or_else(|| "Dense GPU weight size overflow".to_string())?;
            if weights.len() != weight_count || bias.len() != rows || input.len() != cols {
                return Err("Dense GPU input lengths do not match the matrix dimensions".into());
            }
            if weights
                .iter()
                .chain(bias)
                .chain(input)
                .any(|value| !value.is_finite())
            {
                return Err("Dense GPU inputs must be finite".into());
            }
            let output_bytes = (rows as u64)
                .checked_mul(4)
                .ok_or_else(|| "Dense GPU output size overflow".to_string())?;
            let limits = self.device.limits();
            for (label, count) in [("weights", weight_count), ("bias", rows), ("input", cols)] {
                let bytes = (count as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("Dense GPU {label} size overflow"))?;
                if bytes > limits.max_storage_buffer_binding_size as u64
                    || bytes > limits.max_buffer_size
                {
                    return Err(format!("Dense GPU {label} exceeds device buffer limits"));
                }
            }
            if output_bytes > limits.max_storage_buffer_binding_size as u64
                || output_bytes > limits.max_buffer_size
                || (rows as u32).div_ceil(64) > limits.max_compute_workgroups_per_dimension
            {
                return Err("Dense GPU output exceeds device dispatch or buffer limits".into());
            }
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let params = DenseParams {
                    rows: rows as u32,
                    cols: cols as u32,
                    pad0: 0,
                    pad1: 0,
                };
                let make_input = |label: &'static str, values: &[f32]| {
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(label),
                            contents: bytemuck::cast_slice(values),
                            usage: wgpu::BufferUsages::STORAGE,
                        })
                };
                let weight_buffer = make_input("dense-weights", weights);
                let bias_buffer = make_input("dense-bias", bias);
                let input_buffer = make_input("dense-input", input);
                let params_buffer =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("dense-params"),
                            contents: bytemuck::bytes_of(&params),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("dense-output"),
                    size: output_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("dense-readback"),
                    size: output_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("dense-bind-group"),
                    layout: &self.dense_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: weight_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: bias_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: input_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: output_buffer.as_entire_binding(),
                        },
                    ],
                });
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("dense-encoder"),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("dense-matvec-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.dense_pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups((rows as u32).div_ceil(64), 1, 1);
                }
                encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging, 0, output_bytes);
                self.queue.submit(Some(encoder.finish()));
                let _ = self.device.poll(wgpu::Maintain::Wait);
                let slice = staging.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
                let _ = self.device.poll(wgpu::Maintain::Wait);
                rx.recv()
                    .map_err(|error| format!("Dense GPU readback callback failed: {error}"))?
                    .map_err(|error| format!("Dense GPU readback mapping failed: {error}"))?;
                let mapped = slice.get_mapped_range();
                let values = bytemuck::cast_slice::<u8, f32>(&mapped)[..rows].to_vec();
                drop(mapped);
                staging.unmap();
                if values.iter().any(|value| !value.is_finite()) {
                    return Err("Dense GPU produced non-finite output".into());
                }
                Ok(values)
            })) {
                Ok(result) => result,
                Err(payload) => Err(format!(
                    "Dense GPU matvec failed: {}",
                    panic_reason(payload)
                )),
            }
        }

        pub fn try_forward(&self, p: &Proj, x: &[f32], batch: usize) -> Result<Vec<f32>, String> {
            self.validate_device_limits(p, x, None, batch, false)?;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.run(p, x, None, batch, false).0
            })) {
                Ok(y) => Ok(y),
                Err(payload) => Err(format!("GPU forward failed: {}", panic_reason(payload))),
            }
        }

        pub fn try_backward(
            &self,
            p: &Proj,
            x: &[f32],
            dy: &[f32],
            batch: usize,
        ) -> Result<ProjGrads, String> {
            self.validate_device_limits(p, x, Some(dy), batch, true)?;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.run(p, x, Some(dy), batch, true).1
            })) {
                Ok(Some(grads)) => Ok(grads),
                Ok(None) => Err("GPU backward returned no gradients".into()),
                Err(payload) => Err(format!("GPU backward failed: {}", panic_reason(payload))),
            }
        }

        pub fn forward(&self, p: &Proj, x: &[f32], batch: usize) -> Vec<f32> {
            self.try_forward(p, x, batch).expect("GPU forward failed")
        }
        pub fn backward(&self, p: &Proj, x: &[f32], dy: &[f32], batch: usize) -> ProjGrads {
            self.try_backward(p, x, dy, batch)
                .expect("GPU backward failed")
        }
    }

    static STATE_MATRIX_ENGINE: std::sync::OnceLock<
        Result<std::sync::Mutex<Option<GpuEngine>>, String>,
    > = std::sync::OnceLock::new();

    pub fn project_forward_cached(p: &Proj, x: &[f32]) -> Result<Vec<f32>, String> {
        // Validate before touching the shared engine so malformed requests
        // remain useful errors even on hosts without a GPU adapter.
        validate_proj(p, x, None, 1)?;
        let cached = STATE_MATRIX_ENGINE
            .get_or_init(|| GpuEngine::new().map(|engine| std::sync::Mutex::new(Some(engine))));
        let mutex = cached.as_ref().map_err(Clone::clone)?;
        let guard = mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(engine) = guard.as_ref() else {
            return Err("cached GPU projection engine is unavailable".into());
        };
        engine.try_forward(p, x, 1)
    }

    pub fn dense_forward_cached(
        rows: usize,
        cols: usize,
        weights: &[f32],
        bias: &[f32],
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        let cached = STATE_MATRIX_ENGINE
            .get_or_init(|| GpuEngine::new().map(|engine| std::sync::Mutex::new(Some(engine))));
        let mutex = cached.as_ref().map_err(Clone::clone)?;
        let guard = mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(engine) = guard.as_ref() else {
            return Err("cached GPU dense engine is unavailable".into());
        };
        engine.try_dense_forward(rows, cols, weights, bias, input)
    }

    pub fn state_matrix_step_cached(
        heads: usize,
        head_dim: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        s_prev: &[f32],
        decay: f32,
        write: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cached = STATE_MATRIX_ENGINE
            .get_or_init(|| GpuEngine::new().map(|engine| std::sync::Mutex::new(Some(engine))));
        let mutex = cached.as_ref().map_err(Clone::clone)?;
        let guard = mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(engine) = guard.as_ref() else {
            return Err("cached GPU recurrence engine is unavailable".into());
        };
        // Per-request validation/limit failures must not poison the process-wide
        // engine; callers fall back for this step and later valid requests retry.
        engine.try_state_matrix_step(heads, head_dim, q, k, v, s_prev, decay, write)
    }

    pub fn ttt_step_cached(
        heads: usize,
        head_dim: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        state: &[f32],
        decay: f32,
        eta: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cached = STATE_MATRIX_ENGINE
            .get_or_init(|| GpuEngine::new().map(|engine| std::sync::Mutex::new(Some(engine))));
        let mutex = cached.as_ref().map_err(Clone::clone)?;
        let guard = mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(engine) = guard.as_ref() else {
            return Err("cached GPU recurrence engine is unavailable".into());
        };
        engine.try_ttt_step(heads, head_dim, q, k, v, state, decay, eta)
    }

    pub fn keimkern_gated_delta_cached(
        heads: usize,
        head_dim: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        state: &[f32],
        decay: f32,
        write: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cached = STATE_MATRIX_ENGINE
            .get_or_init(|| GpuEngine::new().map(|engine| std::sync::Mutex::new(Some(engine))));
        let mutex = cached.as_ref().map_err(Clone::clone)?;
        let guard = mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(engine) = guard.as_ref() else {
            return Err("cached GPU recurrence engine is unavailable".into());
        };
        engine.try_keimkern_gated_delta_step(heads, head_dim, q, k, v, state, decay, write)
    }

    pub fn liv_step_cached(
        channels: usize,
        width: usize,
        input: &[f32],
        history: &[f32],
        history_len: usize,
        weights: &[f32],
        input_scale: &[f32],
    ) -> Result<Vec<f32>, String> {
        let cached = STATE_MATRIX_ENGINE
            .get_or_init(|| GpuEngine::new().map(|engine| std::sync::Mutex::new(Some(engine))));
        let mutex = cached.as_ref().map_err(Clone::clone)?;
        let guard = mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(engine) = guard.as_ref() else {
            return Err("cached GPU recurrence engine is unavailable".into());
        };
        engine.try_liv_token_step(
            channels,
            width,
            input,
            history,
            history_len,
            weights,
            input_scale,
        )
    }
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub use engine::{probe, GpuEngine};

/// Shared Auto/CPU/GPU selection (GUI panel + API device endpoint).
/// Explicit CPU selection makes every Chimera/Pseudo-AI GPU dispatch
/// return an error so callers take their CPU reference path.
pub fn cpu_selected() -> bool {
    crate::gpu_pseudo::device_choice() == DeviceChoice::Cpu
}

/// Attempt a cached GPU projection for one input vector. Errors are returned
/// unchanged so the caller can choose its own CPU fallback.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn try_project_forward_cached(p: &Proj, x: &[f32]) -> Result<Vec<f32>, String> {
    if cpu_selected() { return Err("CPU device selected; CPU reference path".into()); }
    validate_proj(p, x, None, 1)?;
    engine::project_forward_cached(p, x)
}

/// Attempt cached GPU execution of a dense row-major matrix-vector product.
/// Returns errors for malformed inputs or unavailable adapters so the active
/// inference path can use its CPU reference.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn try_dense_forward_cached(
    rows: usize,
    cols: usize,
    weights: &[f32],
    bias: &[f32],
    input: &[f32],
) -> Result<Vec<f32>, String> {
    if cpu_selected() { return Err("CPU device selected; CPU reference path".into()); }
    engine::dense_forward_cached(rows, cols, weights, bias, input)
}

#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
pub fn try_dense_forward_cached(
    _rows: usize,
    _cols: usize,
    _weights: &[f32],
    _bias: &[f32],
    _input: &[f32],
) -> Result<Vec<f32>, String> {
    Err("GPU dense inference is unavailable in this build".into())
}

/// Attempt cached GPU execution of KeimKern's combined ROSA+SuLoRA residual.
/// The caller remains responsible for falling back to its CPU reference.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn try_rosa_sulora_cached(
    hidden: usize,
    seed: u64,
    x_in: &[f32],
    inp: &[f32],
    rosa_history: &[u16],
    rosa_codes: &[f32],
    expert_scales: &[f32],
    router_logits: &[f32],
) -> Result<Vec<f32>, String> {
    if cpu_selected() { return Err("CPU device selected; CPU reference path".into()); }
    let input = gpu_rosa_sulora::Inputs {
        hidden,
        seed,
        x_in,
        inp,
        rosa_history,
        rosa_codes,
        expert_scales,
        router_logits,
    };
    gpu_rosa_sulora::try_forward(&input)
}

/// Attempt the cached GPU State Matrix recurrence. Callers should preserve
/// the CPU reference path and fall back whenever this returns an error.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn state_matrix_step_gpu(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s_prev: &[f32],
    decay: f32,
    write: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if cpu_selected() { return Err("CPU device selected; CPU reference path".into()); }
    validate_state_matrix_inputs(heads, head_dim, q, k, v, s_prev)?;
    engine::state_matrix_step_cached(heads, head_dim, q, k, v, s_prev, decay, write)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn ttt_step_gpu(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &[f32],
    decay: f32,
    eta: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if cpu_selected() { return Err("CPU device selected; CPU reference path".into()); }
    engine::ttt_step_cached(heads, head_dim, q, k, v, state, decay, eta)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn keimkern_gated_delta_step_gpu(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &[f32],
    decay: f32,
    write: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if cpu_selected() { return Err("CPU device selected; CPU reference path".into()); }
    engine::keimkern_gated_delta_cached(heads, head_dim, q, k, v, state, decay, write)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn liv_token_step_gpu(
    channels: usize,
    width: usize,
    input: &[f32],
    history: &[f32],
    history_len: usize,
    weights: &[f32],
    input_scale: &[f32],
) -> Result<Vec<f32>, String> {
    if cpu_selected() { return Err("CPU device selected; CPU reference path".into()); }
    engine::liv_step_cached(
        channels,
        width,
        input,
        history,
        history_len,
        weights,
        input_scale,
    )
}

#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
pub fn try_project_forward_cached(_p: &Proj, _x: &[f32]) -> Result<Vec<f32>, String> {
    Err("built without the wgpu GPU feature".into())
}

#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
pub fn try_rosa_sulora_cached(
    _hidden: usize,
    _seed: u64,
    _x_in: &[f32],
    _inp: &[f32],
    _rosa_history: &[u16],
    _rosa_codes: &[f32],
    _expert_scales: &[f32],
    _router_logits: &[f32],
) -> Result<Vec<f32>, String> {
    Err("built without the wgpu GPU feature".into())
}

#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
pub fn state_matrix_step_gpu(
    _heads: usize,
    _head_dim: usize,
    _q: &[f32],
    _k: &[f32],
    _v: &[f32],
    _s_prev: &[f32],
    _decay: f32,
    _write: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    Err("built without the wgpu GPU feature".into())
}

#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
pub fn probe() -> GpuInfo {
    GpuInfo::unavailable("built without gpu feature (CPU-only build)")
}
#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
pub struct GpuEngine {
    pub info: GpuInfo,
}
#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
impl GpuEngine {
    pub fn new() -> Result<Self, String> {
        Err("built without gpu feature (CPU-only build)".into())
    }
    pub fn try_forward(&self, _p: &Proj, _x: &[f32], _batch: usize) -> Result<Vec<f32>, String> {
        Err("built without gpu feature (CPU-only build)".into())
    }
    pub fn try_backward(
        &self,
        _p: &Proj,
        _x: &[f32],
        _dy: &[f32],
        _batch: usize,
    ) -> Result<ProjGrads, String> {
        Err("built without gpu feature (CPU-only build)".into())
    }
    pub fn forward(&self, _p: &Proj, _x: &[f32], _batch: usize) -> Vec<f32> {
        unreachable!("no gpu engine in cpu-only build")
    }
    pub fn backward(&self, _p: &Proj, _x: &[f32], _dy: &[f32], _batch: usize) -> ProjGrads {
        unreachable!("no gpu engine in cpu-only build")
    }
}

/// Dispatch helper honoring the user's device choice with clean fallback:
/// Auto/Gpu try GPU once, fall back to CPU with the reason in `note`.
pub fn forward_auto(
    choice: DeviceChoice,
    engine: &Option<GpuEngine>,
    p: &Proj,
    x: &[f32],
    batch: usize,
) -> (Vec<f32>, &'static str) {
    match choice {
        DeviceChoice::Cpu => (cpu_forward(p, x, batch), "cpu"),
        DeviceChoice::Auto | DeviceChoice::Gpu => match engine {
            Some(e) => match e.try_forward(p, x, batch) {
                Ok(y) => (y, "gpu"),
                Err(_) => (cpu_forward(p, x, batch), "cpu (gpu failed)"),
            },
            None => (cpu_forward(p, x, batch), "cpu (gpu unavailable)"),
        },
    }
}

// ------------------------------------------------------------- self-test
#[derive(Clone, Debug)]
pub struct SelfTestReport {
    pub gpu: GpuInfo,
    pub cpu_forward_ok: bool,
    pub grad_check_max_rel: f64,
    pub gpu_forward_max_err: Option<f32>,
    pub gpu_backward_max_err: Option<f32>,
    pub cpu_tok_s: f64,
    pub gpu_tok_s: Option<f64>,
    pub budget: VramBudget,
    pub note: String,
}

/// Deterministic fixture projection (head-shaped at scaled config).
pub fn fixture_proj(
    rows: usize,
    cols: usize,
    basis_k: usize,
    rank: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = crate::keimkern::Rng::new(0x6017);
    let alpha: Vec<f32> = (0..rows * basis_k).map(|_| rng.gauss() * 0.05).collect();
    let u: Vec<f32> = (0..rows * rank).map(|_| rng.gauss() * 0.05).collect();
    let v: Vec<f32> = (0..cols * rank).map(|_| rng.gauss() * 0.05).collect();
    let bias: Vec<f32> = (0..rows).map(|_| rng.gauss() * 0.01).collect();
    (alpha, u, v, bias)
}

/// Runs CPU reference + gradient check, then GPU comparison if an adapter
/// exists. Used by GUI self-test button and examples/gpu_check.rs.
pub fn self_test() -> SelfTestReport {
    let (rows, cols, basis_k, rank, batch) = (512usize, 192usize, 3usize, 12usize, 8usize);
    let (alpha, u, v, bias) = fixture_proj(rows, cols, basis_k, rank);
    let gates = [(1.1f32, 0.02f32), (0.9, -0.01), (1.0, 0.0)];
    let p = Proj {
        rows,
        cols,
        basis_k,
        rank,
        seed: 0x4b45_494d_4b45_524e ^ 0xbeef,
        alpha: &alpha,
        u: &u,
        v: &v,
        bias: &bias,
        gates: Some(&gates),
        alpha_scale: 0.1,
    };
    let mut rng = crate::keimkern::Rng::new(7);
    let x: Vec<f32> = (0..batch * cols).map(|_| rng.gauss()).collect();
    let dy: Vec<f32> = (0..batch * rows).map(|_| rng.gauss() * 0.1).collect();
    let y = cpu_forward(&p, &x, batch);
    let g = cpu_backward(&p, &x, &dy, batch);
    // Finite-difference spot check on a few alpha/u/v/bias entries.
    let loss = |alpha: &[f32], u: &[f32], v: &[f32], bias: &[f32]| -> f64 {
        let pp = Proj {
            alpha,
            u,
            v,
            bias,
            ..p
        };
        cpu_forward(&pp, &x, batch)
            .iter()
            .zip(&dy)
            .map(|(a, b)| (*a as f64) * (*b as f64))
            .sum()
    };
    let eps = 1e-3f32;
    let mut max_rel = 0f64;
    let check = |base: &[f32], idx: usize, analytic: f32, which: u8, max_rel: &mut f64| {
        let mut plus = base.to_vec();
        plus[idx] += eps;
        let mut minus = base.to_vec();
        minus[idx] -= eps;
        let (lp, lm) = match which {
            0 => (loss(&plus, &u, &v, &bias), loss(&minus, &u, &v, &bias)),
            1 => (
                loss(&alpha, &plus, &v, &bias),
                loss(&alpha, &minus, &v, &bias),
            ),
            2 => (
                loss(&alpha, &u, &plus, &bias),
                loss(&alpha, &u, &minus, &bias),
            ),
            _ => (loss(&alpha, &u, &v, &plus), loss(&alpha, &u, &v, &minus)),
        };
        let numeric = (lp - lm) / (2.0 * eps as f64);
        let denom = numeric.abs().max(analytic.abs() as f64).max(1e-6);
        *max_rel = (*max_rel).max((numeric - analytic as f64).abs() / denom);
    };
    check(&alpha, 5, g.dalpha[5], 0, &mut max_rel);
    check(&u, 11, g.du[11], 1, &mut max_rel);
    check(&v, 17, g.dv[17], 2, &mut max_rel);
    check(&bias, 3, g.dbias[3], 3, &mut max_rel);

    // CPU throughput on the fixture (tokens = batch rows of x).
    let t0 = std::time::Instant::now();
    let reps = 20;
    for _ in 0..reps {
        std::hint::black_box(cpu_forward(&p, &x, batch));
    }
    let cpu_tok_s = (reps * batch) as f64 / t0.elapsed().as_secs_f64();

    let info = probe();
    let (mut gf_err, mut gb_err, mut gpu_tok_s) = (None, None, None);
    let mut note = String::new();
    if info.available {
        match GpuEngine::new() {
            Ok(e) => match e.try_forward(&p, &x, batch) {
                Ok(gy) => {
                    gf_err = Some(
                        gy.iter()
                            .zip(&y)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max),
                    );
                    match e.try_backward(&p, &x, &dy, batch) {
                        Ok(gg) => {
                            let mut m = 0f32;
                            for (a, b) in gg
                                .dalpha
                                .iter()
                                .zip(&g.dalpha)
                                .chain(gg.du.iter().zip(&g.du))
                                .chain(gg.dv.iter().zip(&g.dv))
                                .chain(gg.dbias.iter().zip(&g.dbias))
                                .chain(gg.dx.iter().zip(&g.dx))
                            {
                                m = m.max((a - b).abs());
                            }
                            gb_err = Some(m);
                            let t1 = std::time::Instant::now();
                            let mut run_error = None;
                            for _ in 0..reps {
                                if let Err(e) = e.try_forward(&p, &x, batch) {
                                    run_error = Some(e);
                                    break;
                                }
                            }
                            if let Some(e) = run_error {
                                note = format!("GPU timing run failed: {e}");
                            } else {
                                gpu_tok_s =
                                    Some((reps * batch) as f64 / t1.elapsed().as_secs_f64());
                            }
                        }
                        Err(e) => note = format!("GPU backward comparison failed: {e}"),
                    }
                }
                Err(e) => note = format!("GPU forward comparison failed: {e}"),
            },
            Err(e) => note = format!("adapter present but engine init failed: {e}"),
        }
    } else {
        note = "no GPU adapter on this host; GPU execution unproven here".into();
    }
    let model = KeimModel::new(KeimConfig {
        vocab: 2048,
        hidden: 192,
        basis_k: 3,
        rank: 12,
        emb_dim: 24,
        ..KeimConfig::default()
    });
    SelfTestReport {
        gpu: info,
        cpu_forward_ok: y.iter().all(|v| v.is_finite()),
        grad_check_max_rel: max_rel,
        gpu_forward_max_err: gf_err,
        gpu_backward_max_err: gb_err,
        cpu_tok_s,
        gpu_tok_s,
        budget: VramBudget::estimate(&model, 8, 32),
        note,
    }
}
impl SelfTestReport {
    pub fn summary(&self) -> String {
        let mut s = format!(
            "{}\nCPU forward ok={} grad-check max rel err={:.2e} cpu fixture {:.0} tok/s\n{}",
            self.gpu.summary(),
            self.cpu_forward_ok,
            self.grad_check_max_rel,
            self.cpu_tok_s,
            self.budget.summary(),
        );
        if let Some(e) = self.gpu_forward_max_err {
            s += &format!("\nGPU forward max |err| vs CPU = {e:.2e}");
        }
        if let Some(e) = self.gpu_backward_max_err {
            s += &format!("\nGPU backward max |err| vs CPU = {e:.2e}");
        }
        if let Some(t) = self.gpu_tok_s {
            s += &format!("\nGPU fixture {t:.0} tok/s");
        }
        if !self.note.is_empty() {
            s += &format!("\nNote: {}", self.note);
        }
        s
    }
}

// ---------------------------------------------------------------- GUI panel
pub struct GpuPanelState {
    pub choice: DeviceChoice,
    pub info: Option<GpuInfo>,
    pub report: Option<SelfTestReport>,
    pub seedify_report: Option<String>,
    pub status: String,
    // Per-frame render caches. The panel used to construct a whole
    // KeimModel and re-format every summary on every egui frame;
    // these are computed once (budget/estimate are constants of the
    // fixed fixture config) or only when their source changes
    // (info/report), and the pseudo-GPU status line refreshes at
    // most once per second instead of cloning adapter strings and
    // re-formatting per frame.
    cached_budget_label: Option<String>,
    cached_estimate_label: Option<String>,
    cached_info_summary: Option<String>,
    cached_report_summary: Option<String>,
    cached_pseudo_status: Option<(std::time::Instant, String)>,
}
impl Default for GpuPanelState {
    fn default() -> Self {
        GpuPanelState {
            choice: DeviceChoice::Auto,
            info: None,
            report: None,
            seedify_report: None,
            status: String::new(),
            cached_budget_label: None,
            cached_estimate_label: None,
            cached_info_summary: None,
            cached_report_summary: None,
            cached_pseudo_status: None,
        }
    }
}
impl GpuPanelState {
    fn set_info(&mut self, info: GpuInfo) {
        self.cached_info_summary = Some(info.summary());
        self.info = Some(info);
    }
    fn set_report(&mut self, report: SelfTestReport) {
        self.cached_report_summary = Some(report.summary());
        self.report = Some(report);
    }
    /// Fixture VRAM-budget + RTX 3070 estimate labels, built once.
    fn fixture_labels(&mut self) -> (&str, &str) {
        if self.cached_budget_label.is_none() {
            let model = KeimModel::new(KeimConfig {
                vocab: 2048,
                hidden: 192,
                basis_k: 3,
                rank: 12,
                emb_dim: 24,
                ..KeimConfig::default()
            });
            self.cached_budget_label = Some(VramBudget::estimate(&model, 8, 32).summary());
            let (flops, est) = rtx3070_estimate(&model.cfg);
            self.cached_estimate_label = Some(format!(
                "RTX 3070 training estimate (not measured): {:.2} MFLOP/token, ~{:.0} tok/s compute-bound ceiling",
                flops / 1e6,
                est
            ));
        }
        (
            self.cached_budget_label.as_deref().unwrap_or_default(),
            self.cached_estimate_label.as_deref().unwrap_or_default(),
        )
    }
    fn pseudo_status_label(&mut self) -> &str {
        let stale = self
            .cached_pseudo_status
            .as_ref()
            .is_none_or(|(at, _)| at.elapsed() >= std::time::Duration::from_secs(1));
        if stale {
            self.cached_pseudo_status = Some((
                std::time::Instant::now(),
                crate::gpu_pseudo::status().summary(),
            ));
        }
        self.cached_pseudo_status
            .as_ref()
            .map(|(_, label)| label.as_str())
            .unwrap_or_default()
    }
}

/// Device picker + VRAM budget + self-test, rendered inside the Procedural
/// core tab. No CLI required: Stanley picks CPU/GPU/Auto, sees the budget,
/// and runs the GPU-vs-CPU self-test on his RTX 3070 from here.
pub fn gpu_panel(ui: &mut eframe::egui::Ui, st: &mut GpuPanelState) {
    ui.heading("GPU / VRAM · wgpu kernels (8 GB budget, RTX 3070-class)");
    ui.label("Dense and procedural projections plus supported Chimera inference kernels use GPU with CPU fallback.");
    ui.label("Pseudo-AI Tier brain (Titans/CfC/DEQ/ESN-RLS/hypernetwork/HDC) uses fused wgpu kernels with identical CPU fallback; Auto prefers a physical adapter and stays on CPU for software adapters.");
    {
        let label = st.pseudo_status_label();
        ui.label(label);
    }
    ui.label("Training offloads selected backward stages, gradient averaging/clipping, and prepared-gradient Adam; most gradient production remains CPU-side. Hidden-state TTT BPTT stays CPU-only until exact GPU parity is established.");
    ui.horizontal(|ui| {
        ui.label("Device:");
        ui.radio_value(&mut st.choice, DeviceChoice::Auto, "Auto");
        ui.radio_value(&mut st.choice, DeviceChoice::Cpu, "CPU");
        ui.radio_value(&mut st.choice, DeviceChoice::Gpu, "GPU");
        crate::gpu_pseudo::set_device_choice(st.choice);
        if ui.button("Detect GPU").clicked() {
            st.set_info(probe());
        }
        if ui.button("Run GPU self-test").clicked() {
            st.set_report(self_test());
            st.status = "self-test done".into();
        }
        if ui.button("Run GPU seedify self-test").clicked() {
            st.seedify_report = Some(crate::gpu_seedify::panel_self_test());
            st.status = "seedify self-test done".into();
        }
    });
    ui.label("Device choice applies to Chimera Layers, the Pseudo-AI brain, and seedification (keimseed --gpu auto/cpu/gpu): candidate screening + least-squares + quantization on GPU, ~16 MiB VRAM streaming chunks, clean CPU fallback. Explicit CPU forces every CPU reference path.");
    if let Some(summary) = &st.cached_info_summary {
        ui.label(summary);
    }
    {
        let (budget, estimate) = st.fixture_labels();
        ui.label(budget);
        ui.label(estimate);
    }
    if let Some(summary) = &st.cached_report_summary {
        ui.label(summary);
    }
    if let Some(r) = &st.seedify_report {
        ui.label(r);
    }
    if !st.status.is_empty() {
        ui.label(&st.status);
    }
}

// ------------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_panel_labels_are_cached_not_rebuilt_per_frame() {
        let mut st = GpuPanelState::default();
        let (budget1, estimate1) = st.fixture_labels();
        let (budget1, estimate1) = (budget1.to_string(), estimate1.to_string());
        assert!(budget1.contains("VRAM est"), "{budget1}");
        assert!(estimate1.contains("RTX 3070 training estimate"), "{estimate1}");
        // Second frame: same cached strings, no model reconstruction.
        let budget_ptr = st.cached_budget_label.as_ref().unwrap().as_ptr();
        let (budget2, estimate2) = st.fixture_labels();
        assert_eq!((budget2, estimate2), (budget1.as_str(), estimate1.as_str()));
        assert_eq!(st.cached_budget_label.as_ref().unwrap().as_ptr(), budget_ptr);

        st.set_info(GpuInfo::unavailable("no adapter in test"));
        let summary = st.cached_info_summary.clone().unwrap();
        assert!(summary.contains("no adapter in test"), "{summary}");
        st.set_info(GpuInfo::unavailable("different reason"));
        assert!(st
            .cached_info_summary
            .as_deref()
            .unwrap()
            .contains("different reason"));
    }

    #[test]
    fn wgsl_mul64_mirror_matches_wrapping_u64() {
        let edges = [
            0,
            1,
            0xffff,
            0x1_0000,
            0xffff_ffff,
            0xffff_ffff_0000_0000,
            0xffff_0000_ffff_0000,
            0x8000_0000_8000_0000,
            u64::MAX,
        ];
        for &a in &edges {
            for &b in &edges {
                assert_eq!(mul64_wgsl(a, b), a.wrapping_mul(b), "{a:#x} * {b:#x}");
            }
        }

        let mut state = 0x6a09_e667_f3bc_c909u64;
        for _ in 0..10_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let a = state;
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let b = state;
            assert_eq!(mul64_wgsl(a, b), a.wrapping_mul(b), "{a:#x} * {b:#x}");
        }
    }

    #[test]
    fn projection_shape_validation_rejects_bad_buffers() {
        let (alpha, u, v, bias) = fixture_proj(4, 5, 2, 1);
        let p = Proj {
            rows: 4,
            cols: 5,
            basis_k: 2,
            rank: 1,
            seed: 7,
            alpha: &alpha,
            u: &u,
            v: &v,
            bias: &bias,
            gates: None,
            alpha_scale: 1.0,
        };
        let x = vec![0.25; 10];
        assert!(validate_proj(&p, &x, None, 2).is_ok());
        assert!(validate_proj(&p, &x, None, 0).is_err());

        let short_alpha = &alpha[..alpha.len() - 1];
        let malformed = Proj {
            alpha: short_alpha,
            ..p
        };
        assert!(validate_proj(&malformed, &x, None, 2).is_err());
    }

    #[test]
    fn cached_projection_rejects_bad_lengths_and_matches_cpu_when_available() {
        let (alpha, u, v, bias) = fixture_proj(3, 4, 2, 1);
        let p = Proj {
            rows: 3,
            cols: 4,
            basis_k: 2,
            rank: 1,
            seed: 17,
            alpha: &alpha,
            u: &u,
            v: &v,
            bias: &bias,
            gates: None,
            alpha_scale: 0.1,
        };
        assert!(try_project_forward_cached(&p, &[0.5; 3]).is_err());
        assert!(try_project_forward_cached(&p, &[0.5; 5]).is_err());

        #[cfg(all(feature = "gpu", not(target_os = "android")))]
        {
            if !probe().available {
                return;
            }
            let x = [0.25, -0.5, 0.75, 1.0];
            let actual = try_project_forward_cached(&p, &x)
                .expect("adapter reported available; cached GPU forward should succeed");
            let expected = cpu_forward(&p, &x, 1);
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
            }
        }
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn dense_shader_parses_and_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(DENSE_WGSL).expect("dense WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("dense WGSL validation");
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn cached_dense_matvec_matches_cpu_when_adapter_is_available() {
        let (rows, cols) = (5usize, 7usize);
        let weights: Vec<f32> = (0..rows * cols)
            .map(|index| (index as f32 - 11.0) * 0.013)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|index| index as f32 * -0.07).collect();
        let input: Vec<f32> = (0..cols).map(|index| (index as f32 - 2.0) * 0.11).collect();
        if !probe().available {
            return;
        }
        let actual = try_dense_forward_cached(rows, cols, &weights, &bias, &input)
            .expect("available adapter should run dense matvec");
        for row in 0..rows {
            let expected = bias[row]
                + weights[row * cols..(row + 1) * cols]
                    .iter()
                    .zip(&input)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>();
            assert!(
                (actual[row] - expected).abs() < 1e-5,
                "{} != {expected}",
                actual[row]
            );
        }
        assert!(try_dense_forward_cached(rows, cols, &weights, &bias, &input[..cols - 1]).is_err());
    }

    #[test]
    fn state_matrix_cpu_reference_matches_multihead_equations() {
        let (heads, head_dim) = (2usize, 3usize);
        let q = vec![0.2, -0.4, 0.7, 0.3, 0.1, -0.5];
        let k = vec![-0.6, 0.8, 0.2, 0.9, -0.3, 0.4];
        let v = vec![0.5, -0.2, 0.1, -0.7, 0.6, 0.3];
        let s_prev: Vec<f32> = (0..heads * head_dim * head_dim)
            .map(|index| (index as f32 - 7.0) * 0.03)
            .collect();
        let (out, s_new) =
            cpu_state_matrix_step(heads, head_dim, &q, &k, &v, &s_prev, 0.83, 0.41).unwrap();

        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut expected_state = vec![0.0; s_prev.len()];
        let mut expected_out = vec![0.0; q.len()];
        for head in 0..heads {
            for i in 0..head_dim {
                for j in 0..head_dim {
                    let index = head * head_dim * head_dim + i * head_dim + j;
                    expected_state[index] = 0.83 * s_prev[index]
                        + 0.41 * scale * v[head * head_dim + i] * k[head * head_dim + j];
                }
                let mut row = 0.0;
                for j in 0..head_dim {
                    row += expected_state[head * head_dim * head_dim + i * head_dim + j]
                        * q[head * head_dim + j];
                }
                expected_out[head * head_dim + i] = scale * row;
            }
        }
        assert_eq!(s_new, expected_state);
        assert_eq!(out, expected_out);
    }

    #[test]
    fn state_matrix_reference_rejects_malformed_shapes() {
        assert!(cpu_state_matrix_step(0, 2, &[], &[], &[], &[], 0.9, 0.1).is_err());
        assert!(
            cpu_state_matrix_step(1, 2, &[0.0], &[0.0; 2], &[0.0; 2], &[0.0; 4], 0.9, 0.1).is_err()
        );
        assert!(
            cpu_state_matrix_step(1, 2, &[0.0; 2], &[0.0; 2], &[0.0; 2], &[0.0; 3], 0.9, 0.1)
                .is_err()
        );
    }

    #[test]
    fn wgsl_basis_mirror_bit_exact() {
        for seed in [0u64, 1, 0x4b45_494d_4b45_524e, u64::MAX] {
            for k in [0usize, 1, 7] {
                for row in [0usize, 3, 511] {
                    for block in [0usize, 1, 6] {
                        assert_eq!(
                            basis_block_wgsl_mirror(seed, k, row, block),
                            basis_block(seed, k, row, block),
                            "seed={seed:#x} k={k} row={row} block={block}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_forward_backward_grad_check() {
        let r = self_test();
        assert!(r.cpu_forward_ok);
        assert!(r.grad_check_max_rel < 0.02, "rel {}", r.grad_check_max_rel);
    }

    #[test]
    fn vram_budget_far_under_8gb() {
        let model = KeimModel::new(KeimConfig {
            vocab: 2048,
            hidden: 192,
            basis_k: 3,
            rank: 12,
            emb_dim: 24,
            ..KeimConfig::default()
        });
        let b = VramBudget::estimate(&model, 8, 32);
        assert!(b.fraction_of_8gb() < 0.01, "{}", b.summary());
    }

    #[test]
    fn probe_never_panics_and_fallback_works() {
        let info = probe();
        let (alpha, u, v, bias) = fixture_proj(16, 32, 2, 4);
        let p = Proj {
            rows: 16,
            cols: 32,
            basis_k: 2,
            rank: 4,
            seed: 42,
            alpha: &alpha,
            u: &u,
            v: &v,
            bias: &bias,
            gates: None,
            alpha_scale: 0.1,
        };
        let x = vec![0.5f32; 64];
        let (y, used) = forward_auto(DeviceChoice::Auto, &None, &p, &x, 2);
        assert_eq!(y.len(), 32);
        assert!(used.starts_with("cpu"));
        let _ = info.summary();
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn wgsl_shader_compiles_via_naga() {
        // Validate WGSL through naga (wgpu's shader compiler) so shader
        // syntax/type errors fail here even with no GPU adapter present.
        let module = naga::front::wgsl::parse_str(WGSL).expect("WGSL parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("WGSL validate");
        let recurrence =
            naga::front::wgsl::parse_str(STATE_MATRIX_WGSL).expect("State Matrix WGSL parse");
        validator
            .validate(&recurrence)
            .expect("State Matrix WGSL validate");
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn gpu_matches_cpu_when_adapter_present() {
        // On GPU hosts (Stanley's RTX 3070) this is the real proof; on
        // adapter-less hosts it verifies clean fallback instead.
        let r = self_test();
        if r.gpu.available {
            assert!(r.gpu_forward_max_err.unwrap() < 1e-3);
            assert!(r.gpu_backward_max_err.unwrap() < 1e-2);
        } else {
            assert!(r.gpu_forward_max_err.is_none());
        }
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn gpu_state_matrix_matches_cpu_when_adapter_present() {
        if !probe().available {
            return;
        }
        let engine = GpuEngine::new().expect("adapter reported available");
        let (heads, head_dim) = (3usize, 5usize);
        let mut rng = crate::keimkern::Rng::new(0x5a7e);
        let hidden = heads * head_dim;
        let q: Vec<f32> = (0..hidden).map(|_| rng.gauss() * 0.4).collect();
        let k: Vec<f32> = (0..hidden).map(|_| rng.gauss() * 0.4).collect();
        let v: Vec<f32> = (0..hidden).map(|_| rng.gauss() * 0.4).collect();
        let s_prev: Vec<f32> = (0..hidden * head_dim).map(|_| rng.gauss() * 0.2).collect();
        let expected =
            cpu_state_matrix_step(heads, head_dim, &q, &k, &v, &s_prev, 0.77, 0.28).unwrap();
        let actual = engine
            .try_state_matrix_step(heads, head_dim, &q, &k, &v, &s_prev, 0.77, 0.28)
            .expect("GPU State Matrix dispatch");
        for (actual, expected) in actual.0.iter().zip(&expected.0) {
            assert!(
                (actual - expected).abs() < 2e-5,
                "output: {actual} != {expected}"
            );
        }
        for (actual, expected) in actual.1.iter().zip(&expected.1) {
            assert!(
                (actual - expected).abs() < 2e-5,
                "state: {actual} != {expected}"
            );
        }
    }
}
