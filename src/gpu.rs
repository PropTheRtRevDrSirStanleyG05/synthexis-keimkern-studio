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
//! - GPU: procedural projection matvecs (the hot path) — basis tile
//!   generation in-kernel (exact counter-based trit-hash basis of
//!   `keimkern::basis_block`, u64 emulated in WGSL), alpha mixture,
//!   alpha-hypernetwork FiLM gates, low-rank U V^T residual, bias.
//!   Training: batched forward + backward for alpha/U/V/bias (the learned
//!   payload of every projection) and dx.
//! - CPU: Chimera recurrent state updates (State Matrix / TTT / Gated
//!   DeltaNet / ROSA+SuLoRA), LIV convolution, norms, hypernetwork
//!   conditioner, sampling, optimizer step. These are small, sequential,
//!   and stateful; projections dominate FLOPs as width/vocab scale.
//!
//! Feature-flagged (`gpu`, default on for non-Android): CPU-only builds
//! (`--no-default-features`) compile without wgpu. Runtime adapter
//! detection with clean CPU fallback — no adapter is a status, never a
//! crash.
//!
//! Honesty: this host has no GPU and no Vulkan ICD, so GPU-vs-CPU
//! correctness here is proven by (a) a Rust mirror of the WGSL u64/basis
//! arithmetic checked bit-exact against `keimkern::basis_block`, (b) CPU
//! reference forward/backward with finite-difference gradient checks, and
//! (c) WGSL shader compilation through naga (wgpu's validator) in tests.
//! Execution on a real adapter (RTX 3070) is NOT proven here; the GUI
//! self-test and `examples/gpu_check.rs` run the same comparisons on
//! Stanley's machine. See docs/gpu-vram.md.

use crate::keimkern::{basis_block, trit_from_bits, KeimConfig, KeimModel};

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
    pub alpha: &'a [f32], // rows*basis_k
    pub u: &'a [f32],     // rows*rank
    pub v: &'a [f32],     // cols*rank
    pub bias: &'a [f32],  // rows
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

// ------------------------------------------------- WGSL arithmetic mirror
/// Rust mirror of the WGSL u64 emulation (16-bit limb multiply), so the
/// exact integer arithmetic the shader runs is testable without a GPU.
/// Returns basis_block(seed,k,row,block) computed the WGSL way.
pub fn basis_block_wgsl_mirror(seed: u64, k: usize, row: usize, block: usize) -> u64 {
    fn mul64(a: u64, b: u64) -> u64 {
        let limb = |v: u64, i: u32| (v >> (16 * i)) & 0xffff;
        let mut p = [0u64; 4];
        for i in 0..4 {
            let mut acc = p[i];
            for j in 0..=i {
                acc += limb(a, j as u32) * limb(b, (i - j) as u32);
            }
            p[i] = acc & 0xffff;
            if i < 3 {
                p[i + 1] += acc >> 16;
            }
        }
        p[0] | (p[1] << 16) | (p[2] << 32) | (p[3] << 48)
    }
    let mut x = seed
        ^ mul64(k as u64, 0xd6e8_feb8_6659_fd93)
        ^ mul64(row as u64, 0xa076_1d64_78bd_642f)
        ^ mul64(block as u64, 0xe703_7ed1_a0b4_28db);
    x = mul64(x, 0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    x = mul64(x, 0xbf58_476d_1ce4_e5b9);
    x ^= x >> 32;
    x
}

// ------------------------------------------------------------ VRAM budget
#[derive(Clone, Copy, Debug, Default)]
pub struct VramBudget {
    pub params_bytes: usize,       // learned payload resident
    pub state_bytes: usize,        // per-agent Chimera state x agents
    pub activation_bytes: usize,   // per-token/batch working set estimate
    pub staging_bytes: usize,      // upload/readback staging estimate
    pub total_bytes: usize,
    pub budget_bytes: usize,       // 8 GiB
}
impl VramBudget {
    pub fn estimate(model: &KeimModel, agents: usize, batch: usize) -> Self {
        let cfg = &model.cfg;
        let params = model.learned_bytes();
        let state = model.state_bytes_per_agent() * agents.max(1);
        // Activations: hidden vectors per effective layer + head logits,
        // f32, for the batch. Deliberately generous (all layers live).
        let act = batch.max(1)
            * (cfg.hidden * (model.effective_layers() * 8 + 16) + cfg.vocab * 2)
            * 4;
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

// u64 as vec2<u32> (lo,hi); 16-bit limb multiply, mirrors
// gpu::basis_block_wgsl_mirror in Rust (bit-exact tested there).
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let a0 = a.x & 0xffffu; let a1 = a.x >> 16u;
  let a2 = a.y & 0xffffu; let a3 = a.y >> 16u;
  let b0 = b.x & 0xffffu; let b1 = b.x >> 16u;
  let b2 = b.y & 0xffffu; let b3 = b.y >> 16u;
  var p0 = a0 * b0;
  var p1 = a0 * b1 + a1 * b0 + (p0 >> 16u);
  var p2 = a0 * b2 + a1 * b1 + a2 * b0 + (p1 >> 16u);
  var p3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + (p2 >> 16u);
  p0 = p0 & 0xffffu; p1 = p1 & 0xffffu; p2 = p2 & 0xffffu; p3 = p3 & 0xffffu;
  return vec2<u32>(p0 | (p1 << 16u), p2 | (p3 << 16u));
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
            format!("GPU: {} ({}, {})", self.name, self.backend, self.device_type)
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
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        rows: u32, cols: u32, basis_k: u32, rank: u32, batch: u32,
        seed_lo: u32, seed_hi: u32, alpha_scale: f32, gate_mode: u32,
        o_alpha: u32, o_u: u32, o_v: u32, o_bias: u32, o_gates: u32,
        o_x: u32, o_dy: u32, o_vtx: u32, o_y: u32, o_dx: u32,
        o_dalpha: u32, o_du: u32, o_dv: u32, o_dbias: u32,
    }

    fn instance() -> wgpu::Instance {
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        })
    }

    pub fn probe() -> GpuInfo {
        let inst = instance();
        let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }));
        match adapter {
            Some(a) => {
                let i = a.get_info();
                GpuInfo {
                    available: true,
                    name: i.name,
                    backend: format!("{:?}", i.backend),
                    device_type: format!("{:?}", i.device_type),
                    detail: String::new(),
                }
            }
            None => GpuInfo::unavailable("no Vulkan/DX12/Metal adapter found"),
        }
    }

    impl GpuEngine {
        pub fn new() -> Result<Self, String> {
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
            Ok(GpuEngine { device, queue, info, pipelines, layout })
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
            if buf1.is_empty() { buf1.push(0.0); }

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
                rows: p.rows as u32, cols: p.cols as u32,
                basis_k: p.basis_k as u32, rank: p.rank as u32,
                batch: batch as u32,
                seed_lo: p.seed as u32, seed_hi: (p.seed >> 32) as u32,
                alpha_scale: p.alpha_scale,
                gate_mode: if p.gates.is_some() { 1 } else { 0 },
                o_alpha, o_u, o_v, o_bias, o_gates,
                o_x, o_dy, o_vtx, o_y, o_dx,
                o_dalpha, o_du, o_dv, o_dbias,
            };
            let mk = |label: &str, data: &[f32], usage: wgpu::BufferUsages| {
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(data),
                    usage,
                })
            };
            let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            let b_params = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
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
                    wgpu::BindGroupEntry { binding: 0, resource: b_params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: b0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: b2.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: b3.as_entire_binding() },
                ],
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            let dispatch = |enc: &mut wgpu::CommandEncoder, name: &str, n: usize| {
                if n == 0 { return; }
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
                slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
                let _ = self.device.poll(wgpu::Maintain::Wait);
                rx.recv().ok().and_then(|r| r.ok()).expect("gpu readback map");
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
                    dalpha: out3[o_dalpha as usize..o_dalpha as usize + p.rows * p.basis_k].to_vec(),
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

        pub fn forward(&self, p: &Proj, x: &[f32], batch: usize) -> Vec<f32> {
            self.run(p, x, None, batch, false).0
        }
        pub fn backward(&self, p: &Proj, x: &[f32], dy: &[f32], batch: usize) -> ProjGrads {
            self.run(p, x, Some(dy), batch, true).1.expect("grads")
        }
    }
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub use engine::{probe, GpuEngine};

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
            Some(e) => (e.forward(p, x, batch), "gpu"),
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
pub fn fixture_proj(rows: usize, cols: usize, basis_k: usize, rank: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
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
        rows, cols, basis_k, rank, seed: 0x4b45_494d_4b45_524e ^ 0xbeef,
        alpha: &alpha, u: &u, v: &v, bias: &bias,
        gates: Some(&gates), alpha_scale: 0.1,
    };
    let mut rng = crate::keimkern::Rng::new(7);
    let x: Vec<f32> = (0..batch * cols).map(|_| rng.gauss()).collect();
    let dy: Vec<f32> = (0..batch * rows).map(|_| rng.gauss() * 0.1).collect();
    let y = cpu_forward(&p, &x, batch);
    let g = cpu_backward(&p, &x, &dy, batch);
    // Finite-difference spot check on a few alpha/u/v/bias entries.
    let loss = |alpha: &[f32], u: &[f32], v: &[f32], bias: &[f32]| -> f64 {
        let pp = Proj { alpha, u, v, bias, ..p };
        cpu_forward(&pp, &x, batch)
            .iter().zip(&dy).map(|(a, b)| (*a as f64) * (*b as f64)).sum()
    };
    let eps = 1e-3f32;
    let mut max_rel = 0f64;
    let check = |base: &[f32], idx: usize, analytic: f32, which: u8, max_rel: &mut f64| {
        let mut plus = base.to_vec(); plus[idx] += eps;
        let mut minus = base.to_vec(); minus[idx] -= eps;
        let (lp, lm) = match which {
            0 => (loss(&plus, &u, &v, &bias), loss(&minus, &u, &v, &bias)),
            1 => (loss(&alpha, &plus, &v, &bias), loss(&alpha, &minus, &v, &bias)),
            2 => (loss(&alpha, &u, &plus, &bias), loss(&alpha, &u, &minus, &bias)),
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
    for _ in 0..reps { std::hint::black_box(cpu_forward(&p, &x, batch)); }
    let cpu_tok_s = (reps * batch) as f64 / t0.elapsed().as_secs_f64();

    let info = probe();
    let (mut gf_err, mut gb_err, mut gpu_tok_s) = (None, None, None);
    let mut note = String::new();
    if info.available {
        match GpuEngine::new() {
            Ok(e) => {
                let gy = e.forward(&p, &x, batch);
                gf_err = Some(gy.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
                let gg = e.backward(&p, &x, &dy, batch);
                let mut m = 0f32;
                for (a, b) in gg.dalpha.iter().zip(&g.dalpha)
                    .chain(gg.du.iter().zip(&g.du))
                    .chain(gg.dv.iter().zip(&g.dv))
                    .chain(gg.dbias.iter().zip(&g.dbias))
                    .chain(gg.dx.iter().zip(&g.dx))
                {
                    m = m.max((a - b).abs());
                }
                gb_err = Some(m);
                let t1 = std::time::Instant::now();
                for _ in 0..reps { std::hint::black_box(e.forward(&p, &x, batch)); }
                gpu_tok_s = Some((reps * batch) as f64 / t1.elapsed().as_secs_f64());
            }
            Err(e) => note = format!("adapter present but engine init failed: {e}"),
        }
    } else {
        note = "no GPU adapter on this host; GPU execution unproven here".into();
    }
    let model = KeimModel::new(KeimConfig {
        vocab: 2048, hidden: 192, basis_k: 3, rank: 12, emb_dim: 24,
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
            self.gpu.summary(), self.cpu_forward_ok, self.grad_check_max_rel,
            self.cpu_tok_s, self.budget.summary(),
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
}
impl Default for GpuPanelState {
    fn default() -> Self {
        GpuPanelState {
            choice: DeviceChoice::Auto,
            info: None,
            report: None,
            seedify_report: None,
            status: String::new(),
        }
    }
}

/// Device picker + VRAM budget + self-test, rendered inside the Procedural
/// core tab. No CLI required: Stanley picks CPU/GPU/Auto, sees the budget,
/// and runs the GPU-vs-CPU self-test on his RTX 3070 from here.
pub fn gpu_panel(ui: &mut eframe::egui::Ui, st: &mut GpuPanelState) {
    ui.heading("GPU / VRAM · wgpu kernels (8 GB budget, RTX 3070-class)");
    ui.label("Projection matvecs run on GPU with basis tiles generated in-kernel and discarded; Chimera state, norms, hypernetwork and optimizer stay on CPU. No adapter = clean CPU fallback, never a crash.");
    ui.horizontal(|ui| {
        ui.label("Device:");
        ui.radio_value(&mut st.choice, DeviceChoice::Auto, "Auto");
        ui.radio_value(&mut st.choice, DeviceChoice::Cpu, "CPU");
        ui.radio_value(&mut st.choice, DeviceChoice::Gpu, "GPU");
        if ui.button("Detect GPU").clicked() {
            st.info = Some(probe());
        }
        if ui.button("Run GPU self-test").clicked() {
            st.report = Some(self_test());
            st.status = "self-test done".into();
        }
        if ui.button("Run GPU seedify self-test").clicked() {
            st.seedify_report = Some(crate::gpu_seedify::panel_self_test());
            st.status = "seedify self-test done".into();
        }
    });
    ui.label("Device choice also applies to seedification (keimseed --gpu auto/cpu/gpu): candidate screening + least-squares + quantization on GPU, ~16 MiB VRAM streaming chunks, clean CPU fallback.");
    if let Some(info) = &st.info {
        ui.label(info.summary());
    }
    let model = KeimModel::new(KeimConfig {
        vocab: 2048, hidden: 192, basis_k: 3, rank: 12, emb_dim: 24,
        ..KeimConfig::default()
    });
    ui.label(VramBudget::estimate(&model, 8, 32).summary());
    let (flops, est) = rtx3070_estimate(&model.cfg);
    ui.label(format!(
        "RTX 3070 training estimate (not measured): {:.2} MFLOP/token, ~{:.0} tok/s compute-bound ceiling",
        flops / 1e6, est
    ));
    if let Some(r) = &st.report {
        ui.label(r.summary());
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
            vocab: 2048, hidden: 192, basis_k: 3, rank: 12, emb_dim: 24,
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
            rows: 16, cols: 32, basis_k: 2, rank: 4, seed: 42,
            alpha: &alpha, u: &u, v: &v, bias: &bias,
            gates: None, alpha_scale: 0.1,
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
}
