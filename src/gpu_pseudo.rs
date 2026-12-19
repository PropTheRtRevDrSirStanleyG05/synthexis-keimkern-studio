//! CPU/GPU dispatch for the Pseudo-AI Tier dense brain ops and the
//! Titans layer of the Chimera stack (Stanley, 2026-12-18: the entire
//! Pseudo-AI Tier and Chimera Layers run on CPU and GPU like the GGUF
//! and Seed AI tiers).
//!
//! Audit context: Chimera inference already had wgpu kernels with CPU
//! fallback for dense/procedural projections, State Matrix, TTT-E2E,
//! Gated DeltaNet, LIV, and ROSA+SuLoRA (`src/gpu.rs`, wired in
//! `src/keimkern.rs`), plus JEPA backward (`src/gpu_active_jepa.rs`).
//! The missing piece was the Tier-1 Central Executive Brain
//! (`src/pseudo_brain.rs`): Titans read, ESN+RLS, CfC, DEQ,
//! hypernetwork, and HDC bundle/bind/cosine were CPU-only. This module
//! adds fused WGSL kernels for exactly those dense ops, each with a
//! CPU reference implementing the identical equations, device
//! selection (Auto/CPU/GPU, shared with the Chimera kernels), VRAM
//! accounting, and clean fallback.
//!
//! Honesty: parity tests exercise whatever adapter the host exposes
//! (llvmpipe software rendering on the current host,
//! `PHYSICAL_DEVICE_TYPE_CPU`). That verifies shader dispatch and
//! numerical parity against the CPU equations on a software adapter,
//! not physical-GPU behaviour or speed. RTX 3070 validation remains
//! unperformed; no GPU speedup is claimed for these tiny (DIM=32)
//! ops, where dispatch overhead may exceed CPU time. `Auto` therefore
//! prefers a physical adapter and stays on CPU for software adapters;
//! explicit `Gpu` forces dispatch so parity/self-tests can run.
//! Android and `--no-default-features` builds have no wgpu: every
//! dispatch falls back to the CPU reference with the reason recorded.

use crate::gpu::{probe, DeviceChoice, GpuInfo};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Fused-kernel dimension cap (single workgroup, shared-memory state).
pub const MAX_FUSED_DIM: usize = 128;

// ------------------------------------------------------------ selection
static CHOICE: AtomicU8 = AtomicU8::new(0); // 0 Auto, 1 Cpu, 2 Gpu
static GPU_OPS: AtomicU64 = AtomicU64::new(0);
static CPU_OPS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

pub fn device_choice() -> DeviceChoice {
    match CHOICE.load(Ordering::Relaxed) {
        1 => DeviceChoice::Cpu,
        2 => DeviceChoice::Gpu,
        _ => DeviceChoice::Auto,
    }
}
pub fn set_device_choice(choice: DeviceChoice) {
    CHOICE.store(
        match choice {
            DeviceChoice::Auto => 0,
            DeviceChoice::Cpu => 1,
            DeviceChoice::Gpu => 2,
        },
        Ordering::Relaxed,
    );
}
pub fn parse_device_choice(text: &str) -> Option<DeviceChoice> {
    match text.trim().to_ascii_lowercase().as_str() {
        "auto" => Some(DeviceChoice::Auto),
        "cpu" => Some(DeviceChoice::Cpu),
        "gpu" => Some(DeviceChoice::Gpu),
        _ => None,
    }
}
pub fn device_choice_name(choice: DeviceChoice) -> &'static str {
    match choice {
        DeviceChoice::Auto => "auto",
        DeviceChoice::Cpu => "cpu",
        DeviceChoice::Gpu => "gpu",
    }
}

#[derive(Clone, Debug)]
pub struct PseudoGpuStatus {
    pub choice: DeviceChoice,
    pub adapter: GpuInfo,
    /// True only for a physical (non-software) adapter.
    pub physical_adapter: bool,
    /// Backend `Auto` would use right now: "gpu" or "cpu".
    pub auto_backend: &'static str,
    pub fallback_reason: String,
    /// Estimated VRAM for brain weights + one op's buffers/staging.
    pub vram_estimate_bytes: usize,
    pub gpu_ops: u64,
    pub cpu_ops: u64,
    pub fallbacks: u64,
}
impl PseudoGpuStatus {
    pub fn summary(&self) -> String {
        format!(
            "pseudo-ai compute: choice={} auto_backend={} adapter={} vram_est={} KiB gpu_ops={} cpu_ops={} fallbacks={}{}",
            device_choice_name(self.choice),
            self.auto_backend,
            if self.adapter.available {
                format!("{} ({}, {})", self.adapter.name, self.adapter.backend, self.adapter.device_type)
            } else {
                "none".into()
            },
            self.vram_estimate_bytes / 1024,
            self.gpu_ops,
            self.cpu_ops,
            self.fallbacks,
            if self.fallback_reason.is_empty() {
                String::new()
            } else {
                format!(" fallback: {}", self.fallback_reason)
            },
        )
    }
}

fn cached_probe() -> &'static GpuInfo {
    static PROBE: std::sync::OnceLock<GpuInfo> = std::sync::OnceLock::new();
    PROBE.get_or_init(probe)
}

/// Brain weights (Titans w1/w2, ESN readout+P, CfC, DEQ, hypernetwork
/// at DIM=32/RESERVOIR=64/HIDDEN=64) plus the largest single-op
/// activation + staging buffers. Pipeline/driver overhead excluded.
pub fn vram_estimate_bytes() -> usize {
    let weights = (64 * 32 + 32 * 64 + 32 * 64 + 64 * 64 + 32 * 32 + 32 * 32 + 16 * 8) * 4;
    let buffers = (64 * 64 + 64 + 32) * 4; // largest packed input (ESN P) + out + staging
    weights + buffers
}

pub fn status() -> PseudoGpuStatus {
    let adapter = cached_probe().clone();
    let physical = adapter.available && adapter.device_type != "Cpu";
    let (auto_backend, fallback_reason) = if physical {
        ("gpu", String::new())
    } else if adapter.available {
        (
            "cpu",
            "software adapter (PHYSICAL_DEVICE_TYPE_CPU); Auto stays on CPU for tiny brain ops, explicit gpu forces dispatch".into(),
        )
    } else {
        ("cpu", adapter.detail.clone())
    };
    PseudoGpuStatus {
        choice: device_choice(),
        adapter,
        physical_adapter: physical,
        auto_backend,
        fallback_reason,
        vram_estimate_bytes: vram_estimate_bytes(),
        gpu_ops: GPU_OPS.load(Ordering::Relaxed),
        cpu_ops: CPU_OPS.load(Ordering::Relaxed),
        fallbacks: FALLBACKS.load(Ordering::Relaxed),
    }
}

#[derive(Clone, Debug)]
pub struct Dispatch<T> {
    pub value: T,
    /// "gpu", "cpu", or "cpu (gpu fallback)".
    pub backend: &'static str,
    pub fallback_reason: Option<String>,
}

fn dispatch<T>(
    cpu: impl FnOnce() -> T,
    gpu: impl FnOnce() -> Result<T, String>,
) -> Dispatch<T> {
    match device_choice() {
        DeviceChoice::Cpu => {
            CPU_OPS.fetch_add(1, Ordering::Relaxed);
            Dispatch { value: cpu(), backend: "cpu", fallback_reason: None }
        }
        DeviceChoice::Auto if !status().physical_adapter => {
            CPU_OPS.fetch_add(1, Ordering::Relaxed);
            Dispatch {
                value: cpu(),
                backend: "cpu",
                fallback_reason: Some(status().fallback_reason),
            }
        }
        _ => match gpu() {
            Ok(value) => {
                GPU_OPS.fetch_add(1, Ordering::Relaxed);
                Dispatch { value, backend: "gpu", fallback_reason: None }
            }
            Err(reason) => {
                CPU_OPS.fetch_add(1, Ordering::Relaxed);
                FALLBACKS.fetch_add(1, Ordering::Relaxed);
                Dispatch {
                    value: cpu(),
                    backend: "cpu (gpu fallback)",
                    fallback_reason: Some(reason),
                }
            }
        },
    }
}

// ------------------------------------------------------------ CPU refs
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Tanh,
    Silu,
    Sigmoid,
}
impl Activation {
    fn code(self) -> u32 {
        match self {
            Activation::Identity => 0,
            Activation::Tanh => 1,
            Activation::Silu => 2,
            Activation::Sigmoid => 3,
        }
    }
    fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Identity => x,
            Activation::Tanh => x.tanh(),
            Activation::Silu => x / (1.0 + (-x).exp()),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
/// Mirror of `pseudo_brain::dense_init` (ESN input weights are a
/// closed form, regenerated in-kernel on GPU).
fn dense_init(i: usize, scale: f32) -> f32 {
    ((i as f32 * 0.618_034).sin() + (i as f32 * 0.318_31).cos()) * 0.5 * scale
}

pub fn cpu_matvec_act(
    rows: usize,
    cols: usize,
    weights: &[f32],
    bias: Option<&[f32]>,
    input: &[f32],
    act: Activation,
    transpose: bool,
) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            let mut acc = bias.map_or(0.0, |b| b[r]);
            for c in 0..cols {
                let w = if transpose { weights[c * rows + r] } else { weights[r * cols + c] };
                acc += w * input[c];
            }
            act.apply(acc)
        })
        .collect()
}

pub fn cpu_cfc_step(
    dim: usize,
    weights: &[f32],
    input: &[f32],
    state: &[f32],
    dt: f32,
    gate_scale: f32,
) -> Vec<f32> {
    (0..dim)
        .map(|i| {
            let drive: f32 =
                (0..dim).map(|j| weights[i * dim + j] * input[j]).sum::<f32>() + input[i];
            let tau = 0.1 + 2.0 * sigmoid(drive * gate_scale);
            let decay = (-dt / tau).exp();
            decay * state[i] + (1.0 - decay) * drive.tanh()
        })
        .collect()
}

/// Returns (z, iterations, residual). `z0` is the starting point
/// (callers pre-apply the iteration-0 symbolic scratchpad injection).
pub fn cpu_deq_solve(
    dim: usize,
    weights: &[f32],
    input: &[f32],
    z0: &[f32],
    budget: usize,
) -> (Vec<f32>, usize, f32) {
    let mut z = z0.to_vec();
    let budget = budget.clamp(1, 32);
    let (mut iterations, mut residual) = (0usize, 0.0f32);
    for k in 0..budget {
        let next: Vec<f32> = (0..dim)
            .map(|i| {
                let s: f32 =
                    (0..dim).map(|j| weights[i * dim + j] * z[j]).sum::<f32>() + input[i];
                0.5 * z[i] + 0.5 * s.tanh()
            })
            .collect();
        residual = next.iter().zip(&z).map(|(a, b)| (a - b).abs()).sum::<f32>() / dim as f32;
        z = next;
        iterations = k + 1;
        if residual < 1e-5 {
            break;
        }
    }
    (z, iterations, residual)
}

pub fn cpu_titans_read(
    dim: usize,
    hidden: usize,
    w1: &[f32],
    w2: &[f32],
    input: &[f32],
) -> Vec<f32> {
    let h: Vec<f32> = (0..hidden)
        .map(|j| {
            let s: f32 = (0..dim).map(|i| w1[j * dim + i] * input[i]).sum();
            s * sigmoid(s)
        })
        .collect();
    (0..dim)
        .map(|i| (0..hidden).map(|j| w2[i * hidden + j] * h[j]).sum())
        .collect()
}

/// ESN reservoir step (+ optional RLS readout). Returns
/// (new_state, Option<prediction>).
pub fn cpu_esn_step(
    dim: usize,
    reservoir: usize,
    state: &[f32],
    readout: Option<&[f32]>,
    input: &[f32],
) -> (Vec<f32>, Option<Vec<f32>>) {
    let next: Vec<f32> = (0..reservoir)
        .map(|j| {
            let rec = 0.6 * state[j]
                + 0.25 * state[(j + reservoir - 1) % reservoir]
                - 0.15 * state[(j + reservoir - 7) % reservoir];
            let inp: f32 = (0..dim)
                .step_by(4)
                .map(|i| dense_init(j * dim + i, 0.8) * input[i])
                .sum();
            (rec + inp).tanh()
        })
        .collect();
    let pred = readout.map(|r| {
        (0..dim)
            .map(|i| (0..reservoir).map(|j| r[i * reservoir + j] * next[j]).sum())
            .collect()
    });
    (next, pred)
}

pub fn cpu_hdc_bundle(dim: usize, vectors: &[f32]) -> Vec<f32> {
    let n = if dim == 0 { 0 } else { vectors.len() / dim };
    let mut v = vec![0f32; dim];
    for t in 0..n {
        for i in 0..dim {
            v[i] += vectors[t * dim + i];
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}
pub fn cpu_hdc_bind(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}
pub fn cpu_hdc_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ------------------------------------------------------------ dispatch
pub fn matvec_act(
    rows: usize,
    cols: usize,
    weights: &[f32],
    bias: Option<&[f32]>,
    input: &[f32],
    act: Activation,
    transpose: bool,
) -> Dispatch<Vec<f32>> {
    dispatch(
        || cpu_matvec_act(rows, cols, weights, bias, input, act, transpose),
        || try_gpu_matvec_act(rows, cols, weights, bias, input, act, transpose),
    )
}
pub fn cfc_step(
    dim: usize,
    weights: &[f32],
    input: &[f32],
    state: &[f32],
    dt: f32,
    gate_scale: f32,
) -> Dispatch<Vec<f32>> {
    dispatch(
        || cpu_cfc_step(dim, weights, input, state, dt, gate_scale),
        || try_gpu_cfc_step(dim, weights, input, state, dt, gate_scale),
    )
}
pub fn deq_solve(
    dim: usize,
    weights: &[f32],
    input: &[f32],
    z0: &[f32],
    budget: usize,
) -> Dispatch<(Vec<f32>, usize, f32)> {
    dispatch(
        || cpu_deq_solve(dim, weights, input, z0, budget),
        || try_gpu_deq_solve(dim, weights, input, z0, budget),
    )
}
pub fn titans_read(
    dim: usize,
    hidden: usize,
    w1: &[f32],
    w2: &[f32],
    input: &[f32],
) -> Dispatch<Vec<f32>> {
    dispatch(
        || cpu_titans_read(dim, hidden, w1, w2, input),
        || try_gpu_titans_read(dim, hidden, w1, w2, input),
    )
}
pub fn esn_step(
    dim: usize,
    reservoir: usize,
    state: &[f32],
    readout: Option<&[f32]>,
    input: &[f32],
) -> Dispatch<(Vec<f32>, Option<Vec<f32>>)> {
    dispatch(
        || cpu_esn_step(dim, reservoir, state, readout, input),
        || try_gpu_esn_step(dim, reservoir, state, readout, input),
    )
}
/// Hypernetwork modulation head: 8 tanh outputs from a task vector.
pub fn hypernetwork_head(weights: &[f32], task: &[f32]) -> Dispatch<Vec<f32>> {
    matvec_act(8, task.len(), weights, None, task, Activation::Tanh, false)
}
pub fn hdc_bundle(dim: usize, vectors: &[f32]) -> Dispatch<Vec<f32>> {
    dispatch(|| cpu_hdc_bundle(dim, vectors), || try_gpu_hdc_bundle(dim, vectors))
}
pub fn hdc_bind(a: &[f32], b: &[f32]) -> Dispatch<Vec<f32>> {
    dispatch(|| cpu_hdc_bind(a, b), || try_gpu_hdc_bind(a, b))
}
pub fn hdc_dot(a: &[f32], b: &[f32]) -> Dispatch<f32> {
    dispatch(|| cpu_hdc_dot(a, b), || try_gpu_hdc_dot(a, b))
}

// ------------------------------------------------------------ WGSL
pub const PSEUDO_WGSL: &str = r#"
struct Params {
  rows: u32, cols: u32, dim: u32, hidden: u32,
  budget: u32, act: u32, transpose: u32, mode: u32,
  o_w: u32, o_bias: u32, o_x: u32, o_state: u32,
  o_aux: u32, has_bias: u32, dt: f32, gate: f32,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> data: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> sh: array<f32, 128>;
var<workgroup> sh2: array<f32, 128>;
var<workgroup> sh_scalar: f32;
var<workgroup> sh_iter: u32;

fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn activate(x: f32) -> f32 {
  if (P.act == 1u) { return tanh(x); }
  if (P.act == 2u) { return x * sigmoid(x); }
  if (P.act == 3u) { return sigmoid(x); }
  return x;
}
fn dense_init(i: u32, scale: f32) -> f32 {
  let f = f32(i);
  return (sin(f * 0.618034) + cos(f * 0.31831)) * 0.5 * scale;
}

@compute @workgroup_size(64)
fn matvec(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= P.rows) { return; }
  var acc = 0.0;
  if (P.has_bias == 1u) { acc = data[P.o_bias + r]; }
  for (var c = 0u; c < P.cols; c++) {
    var w = 0.0;
    if (P.transpose == 1u) { w = data[P.o_w + c * P.rows + r]; }
    else { w = data[P.o_w + r * P.cols + c]; }
    acc += w * data[P.o_x + c];
  }
  out[r] = activate(acc);
}

@compute @workgroup_size(64)
fn cfc_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.dim) { return; }
  var drive = data[P.o_x + i];
  for (var j = 0u; j < P.dim; j++) {
    drive += data[P.o_w + i * P.dim + j] * data[P.o_x + j];
  }
  let tau = 0.1 + 2.0 * sigmoid(drive * P.gate);
  let decay = exp(-P.dt / tau);
  out[i] = decay * data[P.o_state + i] + (1.0 - decay) * tanh(drive);
}

@compute @workgroup_size(128)
fn deq_solve(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  if (i < P.dim) { sh[i] = data[P.o_state + i]; }
  workgroupBarrier();
  for (var k = 0u; k < P.budget; k++) {
    if (i < P.dim) {
      var s = data[P.o_x + i];
      for (var j = 0u; j < P.dim; j++) {
        s += data[P.o_w + i * P.dim + j] * sh[j];
      }
      sh2[i] = 0.5 * sh[i] + 0.5 * tanh(s);
    }
    workgroupBarrier();
    if (i == 0u) {
      var resid = 0.0;
      for (var j = 0u; j < P.dim; j++) { resid += abs(sh2[j] - sh[j]); }
      sh_scalar = resid / f32(P.dim);
      sh_iter = k + 1u;
    }
    workgroupBarrier();
    if (i < P.dim) { sh[i] = sh2[i]; }
    workgroupBarrier();
    if (sh_scalar < 0.00001) { break; }
  }
  if (i < P.dim) { out[i] = sh[i]; }
  if (i == 0u) {
    out[P.dim] = f32(sh_iter);
    out[P.dim + 1u] = sh_scalar;
  }
}

@compute @workgroup_size(128)
fn titans_read(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  if (i < P.hidden) {
    var s = 0.0;
    for (var j = 0u; j < P.dim; j++) {
      s += data[P.o_w + i * P.dim + j] * data[P.o_x + j];
    }
    sh[i] = s * sigmoid(s);
  }
  workgroupBarrier();
  if (i < P.dim) {
    var acc = 0.0;
    for (var j = 0u; j < P.hidden; j++) {
      acc += data[P.o_aux + i * P.hidden + j] * sh[j];
    }
    out[i] = acc;
  }
}

@compute @workgroup_size(128)
fn esn_step(@builtin(local_invocation_id) lid: vec3<u32>) {
  let j = lid.x;
  let r = P.hidden;
  if (j < r) {
    let rec = 0.6 * data[P.o_state + j]
      + 0.25 * data[P.o_state + (j + r - 1u) % r]
      - 0.15 * data[P.o_state + (j + r - 7u) % r];
    var inp = 0.0;
    for (var i = 0u; i < P.dim; i += 4u) {
      inp += dense_init(j * P.dim + i, 0.8) * data[P.o_x + i];
    }
    sh[j] = tanh(rec + inp);
  }
  workgroupBarrier();
  if (j < r) { out[j] = sh[j]; }
  if (P.mode == 1u && j < P.dim) {
    var acc = 0.0;
    for (var t = 0u; t < r; t++) {
      acc += data[P.o_aux + j * r + t] * sh[t];
    }
    out[r + j] = acc;
  }
}

@compute @workgroup_size(128)
fn hdc_bundle(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  if (i < P.dim) {
    var acc = 0.0;
    for (var t = 0u; t < P.rows; t++) {
      acc += data[P.o_x + t * P.dim + i];
    }
    sh[i] = acc;
  }
  workgroupBarrier();
  if (i == 0u) {
    var norm = 0.0;
    for (var j = 0u; j < P.dim; j++) { norm += sh[j] * sh[j]; }
    sh_scalar = max(sqrt(norm), 0.000001);
  }
  workgroupBarrier();
  if (i < P.dim) { out[i] = sh[i] / sh_scalar; }
}

@compute @workgroup_size(64)
fn hdc_bind(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.dim) { return; }
  out[i] = data[P.o_x + i] * data[P.o_aux + i];
}

@compute @workgroup_size(1)
fn hdc_dot(@builtin(global_invocation_id) gid: vec3<u32>) {
  var acc = 0.0;
  for (var i = 0u; i < P.dim; i++) {
    acc += data[P.o_x + i] * data[P.o_aux + i];
  }
  out[0] = acc;
}
"#;

// ------------------------------------------------------------ GPU engine
#[derive(Clone, Copy, Default)]
struct Params {
    rows: u32,
    cols: u32,
    dim: u32,
    hidden: u32,
    budget: u32,
    act: u32,
    transpose: u32,
    mode: u32,
    o_w: u32,
    o_bias: u32,
    o_x: u32,
    o_state: u32,
    o_aux: u32,
    has_bias: u32,
    dt: f32,
    gate: f32,
}

fn validate_finite(label: &str, values: &[f32]) -> Result<(), String> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("pseudo GPU {label} inputs must be finite"));
    }
    Ok(())
}
fn validate_fused(dim: usize, hidden: usize) -> Result<(), String> {
    if dim == 0 || dim > MAX_FUSED_DIM || hidden > MAX_FUSED_DIM {
        return Err(format!(
            "pseudo GPU fused dims must be within 1..={MAX_FUSED_DIM} (dim={dim}, hidden={hidden}); CPU fallback"
        ));
    }
    Ok(())
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod engine {
    use super::*;
    use wgpu::util::DeviceExt;

    pub struct PseudoEngine {
        device: wgpu::Device,
        queue: wgpu::Queue,
        layout: wgpu::BindGroupLayout,
        pipelines: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct GpuParams {
        rows: u32,
        cols: u32,
        dim: u32,
        hidden: u32,
        budget: u32,
        act: u32,
        transpose: u32,
        mode: u32,
        o_w: u32,
        o_bias: u32,
        o_x: u32,
        o_state: u32,
        o_aux: u32,
        has_bias: u32,
        dt: f32,
        gate: f32,
    }
    impl From<Params> for GpuParams {
        fn from(p: Params) -> Self {
            Self {
                rows: p.rows, cols: p.cols, dim: p.dim, hidden: p.hidden,
                budget: p.budget, act: p.act, transpose: p.transpose, mode: p.mode,
                o_w: p.o_w, o_bias: p.o_bias, o_x: p.o_x, o_state: p.o_state,
                o_aux: p.o_aux, has_bias: p.has_bias, dt: p.dt, gate: p.gate,
            }
        }
    }

    fn panic_reason(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(m) = payload.downcast_ref::<String>() {
            m.clone()
        } else if let Some(m) = payload.downcast_ref::<&'static str>() {
            (*m).to_string()
        } else {
            "unknown GPU panic".into()
        }
    }

    impl PseudoEngine {
        pub fn new() -> Result<Self, String> {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(Self::new_inner)) {
                Ok(r) => r,
                Err(p) => Err(format!("pseudo GPU init panicked: {}", panic_reason(p))),
            }
        }
        fn new_inner() -> Result<Self, String> {
            let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
                ..Default::default()
            });
            let adapter = pollster::block_on(inst.request_adapter(
                &wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                },
            ))
            .ok_or("no GPU adapter found (Vulkan/DX12/Metal); CPU fallback")?;
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("keimkern-pseudo-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| format!("request_device failed: {e}"))?;
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keimkern-pseudo"),
                source: wgpu::ShaderSource::Wgsl(PSEUDO_WGSL.into()),
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("keimkern-pseudo-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("keimkern-pseudo-pipeline-layout"),
                    bind_group_layouts: &[&layout],
                    push_constant_ranges: &[],
                });
            let mut pipelines = std::collections::HashMap::new();
            for entry in [
                "matvec", "cfc_step", "deq_solve", "titans_read", "esn_step", "hdc_bundle",
                "hdc_bind", "hdc_dot",
            ] {
                pipelines.insert(
                    entry,
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: Some(&pipeline_layout),
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: None,
                    }),
                );
            }
            Ok(Self { device, queue, layout, pipelines })
        }

        pub fn run(
            &self,
            entry: &'static str,
            params: Params,
            data: &[f32],
            out_len: usize,
            workgroups: u32,
        ) -> Result<Vec<f32>, String> {
            if data.is_empty() || out_len == 0 || workgroups == 0 {
                return Err("pseudo GPU dispatch needs nonempty data/output/workgroups".into());
            }
            let limits = self.device.limits();
            for (label, count) in [("data", data.len()), ("output", out_len)] {
                let bytes = (count as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("pseudo GPU {label} size overflow"))?;
                if bytes > limits.max_storage_buffer_binding_size as u64
                    || bytes > limits.max_buffer_size
                {
                    return Err(format!("pseudo GPU {label} exceeds device buffer limits"));
                }
            }
            if workgroups > limits.max_compute_workgroups_per_dimension {
                return Err("pseudo GPU dispatch exceeds device workgroup limit".into());
            }
            let pipeline = self
                .pipelines
                .get(entry)
                .ok_or_else(|| format!("pseudo GPU pipeline {entry} missing"))?;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let gpu_params = GpuParams::from(params);
                let params_buffer = self.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("pseudo-params"),
                        contents: bytemuck::bytes_of(&gpu_params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    },
                );
                let data_buffer = self.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("pseudo-data"),
                        contents: bytemuck::cast_slice(data),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                );
                let out_bytes = (out_len * 4) as u64;
                let out_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pseudo-output"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pseudo-readback"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pseudo-bind"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: data_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: out_buffer.as_entire_binding(),
                        },
                    ],
                });
                let mut encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pseudo-encoder"),
                    });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(entry),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(workgroups, 1, 1);
                }
                encoder.copy_buffer_to_buffer(&out_buffer, 0, &staging, 0, out_bytes);
                self.queue.submit(Some(encoder.finish()));
                let _ = self.device.poll(wgpu::Maintain::Wait);
                let slice = staging.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                let _ = self.device.poll(wgpu::Maintain::Wait);
                rx.recv()
                    .map_err(|e| format!("pseudo GPU readback callback failed: {e}"))?
                    .map_err(|e| format!("pseudo GPU readback mapping failed: {e}"))?;
                let mapped = slice.get_mapped_range();
                let values = bytemuck::cast_slice::<u8, f32>(&mapped)[..out_len].to_vec();
                drop(mapped);
                staging.unmap();
                if values.iter().any(|v| !v.is_finite()) {
                    return Err("pseudo GPU produced non-finite output".into());
                }
                Ok(values)
            })) {
                Ok(r) => r,
                Err(p) => Err(format!("pseudo GPU {entry} failed: {}", panic_reason(p))),
            }
        }
    }

    static ENGINE: std::sync::OnceLock<Result<std::sync::Mutex<PseudoEngine>, String>> =
        std::sync::OnceLock::new();

    pub fn run_cached(
        entry: &'static str,
        params: Params,
        data: &[f32],
        out_len: usize,
        workgroups: u32,
    ) -> Result<Vec<f32>, String> {
        let cached = ENGINE.get_or_init(|| PseudoEngine::new().map(std::sync::Mutex::new));
        let mutex = cached.as_ref().map_err(Clone::clone)?;
        let guard = mutex.lock().unwrap_or_else(|p| p.into_inner());
        guard.run(entry, params, data, out_len, workgroups)
    }
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
fn run_gpu(
    entry: &'static str,
    params: Params,
    data: &[f32],
    out_len: usize,
    workgroups: u32,
) -> Result<Vec<f32>, String> {
    engine::run_cached(entry, params, data, out_len, workgroups)
}
#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
fn run_gpu(
    _entry: &'static str,
    _params: Params,
    _data: &[f32],
    _out_len: usize,
    _workgroups: u32,
) -> Result<Vec<f32>, String> {
    Err("built without the wgpu GPU feature (Android/CPU-only build); CPU fallback".into())
}

// ------------------------------------------------------------ try_gpu_*
fn pack(parts: &[&[f32]]) -> (Vec<f32>, Vec<u32>) {
    let mut data = Vec::new();
    let mut offsets = Vec::new();
    for part in parts {
        offsets.push(data.len() as u32);
        data.extend_from_slice(part);
    }
    if data.is_empty() {
        data.push(0.0);
    }
    (data, offsets)
}

pub fn try_gpu_matvec_act(
    rows: usize,
    cols: usize,
    weights: &[f32],
    bias: Option<&[f32]>,
    input: &[f32],
    act: Activation,
    transpose: bool,
) -> Result<Vec<f32>, String> {
    if rows == 0 || cols == 0 || rows > u32::MAX as usize || cols > u32::MAX as usize {
        return Err("pseudo GPU matvec dimensions must be nonzero".into());
    }
    if weights.len() != rows * cols || input.len() != cols || bias.is_some_and(|b| b.len() != rows)
    {
        return Err("pseudo GPU matvec lengths do not match dimensions".into());
    }
    validate_finite("matvec", weights)?;
    validate_finite("matvec", input)?;
    if let Some(b) = bias {
        validate_finite("matvec", b)?;
    }
    let empty: &[f32] = &[];
    let (data, off) = pack(&[weights, bias.unwrap_or(empty), input]);
    let params = Params {
        rows: rows as u32,
        cols: cols as u32,
        act: act.code(),
        transpose: transpose as u32,
        o_w: off[0],
        o_bias: off[1],
        o_x: off[2],
        has_bias: bias.is_some() as u32,
        ..Default::default()
    };
    run_gpu("matvec", params, &data, rows, (rows as u32).div_ceil(64))
}

pub fn try_gpu_cfc_step(
    dim: usize,
    weights: &[f32],
    input: &[f32],
    state: &[f32],
    dt: f32,
    gate_scale: f32,
) -> Result<Vec<f32>, String> {
    if dim == 0 || weights.len() != dim * dim || input.len() != dim || state.len() != dim {
        return Err("pseudo GPU CfC lengths do not match dimensions".into());
    }
    validate_finite("CfC", weights)?;
    validate_finite("CfC", input)?;
    validate_finite("CfC", state)?;
    let (data, off) = pack(&[weights, input, state]);
    let params = Params {
        dim: dim as u32,
        o_w: off[0],
        o_x: off[1],
        o_state: off[2],
        dt,
        gate: gate_scale,
        ..Default::default()
    };
    run_gpu("cfc_step", params, &data, dim, (dim as u32).div_ceil(64))
}

pub fn try_gpu_deq_solve(
    dim: usize,
    weights: &[f32],
    input: &[f32],
    z0: &[f32],
    budget: usize,
) -> Result<(Vec<f32>, usize, f32), String> {
    validate_fused(dim, 0)?;
    if weights.len() != dim * dim || input.len() != dim || z0.len() != dim {
        return Err("pseudo GPU DEQ lengths do not match dimensions".into());
    }
    validate_finite("DEQ", weights)?;
    validate_finite("DEQ", input)?;
    validate_finite("DEQ", z0)?;
    let (data, off) = pack(&[weights, input, z0]);
    let params = Params {
        dim: dim as u32,
        budget: budget.clamp(1, 32) as u32,
        o_w: off[0],
        o_x: off[1],
        o_state: off[2],
        ..Default::default()
    };
    let out = run_gpu("deq_solve", params, &data, dim + 2, 1)?;
    Ok((out[..dim].to_vec(), out[dim] as usize, out[dim + 1]))
}

pub fn try_gpu_titans_read(
    dim: usize,
    hidden: usize,
    w1: &[f32],
    w2: &[f32],
    input: &[f32],
) -> Result<Vec<f32>, String> {
    validate_fused(dim, hidden)?;
    if hidden == 0 || w1.len() != hidden * dim || w2.len() != dim * hidden || input.len() != dim {
        return Err("pseudo GPU Titans lengths do not match dimensions".into());
    }
    validate_finite("Titans", w1)?;
    validate_finite("Titans", w2)?;
    validate_finite("Titans", input)?;
    let (data, off) = pack(&[w1, input, w2]);
    let params = Params {
        dim: dim as u32,
        hidden: hidden as u32,
        o_w: off[0],
        o_x: off[1],
        o_aux: off[2],
        ..Default::default()
    };
    run_gpu("titans_read", params, &data, dim, 1)
}

pub fn try_gpu_esn_step(
    dim: usize,
    reservoir: usize,
    state: &[f32],
    readout: Option<&[f32]>,
    input: &[f32],
) -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
    validate_fused(dim, reservoir)?;
    if reservoir == 0
        || state.len() != reservoir
        || input.len() != dim
        || readout.is_some_and(|r| r.len() != dim * reservoir)
    {
        return Err("pseudo GPU ESN lengths do not match dimensions".into());
    }
    validate_finite("ESN", state)?;
    validate_finite("ESN", input)?;
    if let Some(r) = readout {
        validate_finite("ESN", r)?;
    }
    let empty: &[f32] = &[];
    let (data, off) = pack(&[input, state, readout.unwrap_or(empty)]);
    let params = Params {
        dim: dim as u32,
        hidden: reservoir as u32,
        mode: readout.is_some() as u32,
        o_x: off[0],
        o_state: off[1],
        o_aux: off[2],
        ..Default::default()
    };
    let out_len = reservoir + if readout.is_some() { dim } else { 0 };
    let out = run_gpu("esn_step", params, &data, out_len, 1)?;
    Ok((
        out[..reservoir].to_vec(),
        readout.map(|_| out[reservoir..].to_vec()),
    ))
}

pub fn try_gpu_hdc_bundle(dim: usize, vectors: &[f32]) -> Result<Vec<f32>, String> {
    validate_fused(dim, 0)?;
    if vectors.is_empty() || vectors.len() % dim != 0 {
        return Err("pseudo GPU HDC bundle needs whole vectors".into());
    }
    validate_finite("HDC", vectors)?;
    let params = Params {
        rows: (vectors.len() / dim) as u32,
        dim: dim as u32,
        o_x: 0,
        ..Default::default()
    };
    run_gpu("hdc_bundle", params, vectors, dim, 1)
}
pub fn try_gpu_hdc_bind(a: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
    if a.is_empty() || a.len() != b.len() {
        return Err("pseudo GPU HDC bind lengths must match and be nonzero".into());
    }
    validate_finite("HDC", a)?;
    validate_finite("HDC", b)?;
    let (data, off) = pack(&[a, b]);
    let params = Params {
        dim: a.len() as u32,
        o_x: off[0],
        o_aux: off[1],
        ..Default::default()
    };
    run_gpu("hdc_bind", params, &data, a.len(), (a.len() as u32).div_ceil(64))
}
pub fn try_gpu_hdc_dot(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.is_empty() || a.len() != b.len() {
        return Err("pseudo GPU HDC dot lengths must match and be nonzero".into());
    }
    validate_finite("HDC", a)?;
    validate_finite("HDC", b)?;
    let (data, off) = pack(&[a, b]);
    let params = Params {
        dim: a.len() as u32,
        o_x: off[0],
        o_aux: off[1],
        ..Default::default()
    };
    Ok(run_gpu("hdc_dot", params, &data, 1, 1)?[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| dense_init(i + seed, 0.4)).collect()
    }
    fn assert_close(label: &str, gpu: &[f32], cpu: &[f32]) {
        assert_eq!(gpu.len(), cpu.len(), "{label}");
        for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
            assert!((g - c).abs() < 1e-4, "{label}[{i}] gpu={g} cpu={c}");
        }
    }
    /// GPU parity when an adapter exists; otherwise the try_gpu_* error
    /// is the documented fallback and CPU refs still validate.
    fn gpu_or_skip<T>(label: &str, result: Result<T, String>) -> Option<T> {
        match result {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("{label}: no GPU dispatch ({e}); CPU fallback is the path");
                None
            }
        }
    }

    #[test]
    fn cpu_refs_are_deterministic_and_shaped() {
        let w = fixture(32 * 32, 7);
        let x = fixture(32, 11);
        assert_eq!(cpu_matvec_act(32, 32, &w, None, &x, Activation::Tanh, false).len(), 32);
        assert_eq!(cpu_cfc_step(32, &w, &x, &x, 1.0, 1.0).len(), 32);
        let (z, iters, resid) = cpu_deq_solve(32, &w, &x, &x, 8);
        assert_eq!(z.len(), 32);
        assert!((1..=8).contains(&iters) && resid.is_finite());
        assert_eq!(cpu_titans_read(32, 64, &fixture(64 * 32, 3), &fixture(32 * 64, 5), &x).len(), 32);
        let (state, pred) = cpu_esn_step(32, 64, &[0.0; 64], Some(&fixture(32 * 64, 9)), &x);
        assert_eq!(state.len(), 64);
        assert_eq!(pred.unwrap().len(), 32);
        let bundle = cpu_hdc_bundle(32, &[x.clone(), x.clone()].concat());
        let norm: f32 = bundle.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn gpu_kernels_match_cpu_refs_when_adapter_available() {
        let (dim, hidden, reservoir) = (32usize, 64usize, 64usize);
        let w = fixture(dim * dim, 7);
        let x = fixture(dim, 11);
        let bias = fixture(dim, 13);
        if let Some(gpu) = gpu_or_skip(
            "matvec",
            try_gpu_matvec_act(dim, dim, &w, Some(&bias), &x, Activation::Silu, false),
        ) {
            assert_close("matvec", &gpu, &cpu_matvec_act(dim, dim, &w, Some(&bias), &x, Activation::Silu, false));
        }
        if let Some(gpu) = gpu_or_skip(
            "matvec-transpose",
            try_gpu_matvec_act(dim, dim, &w, None, &x, Activation::Identity, true),
        ) {
            assert_close("matvec-transpose", &gpu, &cpu_matvec_act(dim, dim, &w, None, &x, Activation::Identity, true));
        }
        if let Some(gpu) = gpu_or_skip("cfc", try_gpu_cfc_step(dim, &w, &x, &x, 1.0, 0.9)) {
            assert_close("cfc", &gpu, &cpu_cfc_step(dim, &w, &x, &x, 1.0, 0.9));
        }
        if let Some((gpu, iters, resid)) = gpu_or_skip("deq", try_gpu_deq_solve(dim, &w, &x, &x, 8)) {
            let (cpu, cpu_iters, cpu_resid) = cpu_deq_solve(dim, &w, &x, &x, 8);
            assert_close("deq", &gpu, &cpu);
            assert_eq!(iters, cpu_iters);
            assert!((resid - cpu_resid).abs() < 1e-4, "deq resid {resid} vs {cpu_resid}");
        }
        let (w1, w2) = (fixture(hidden * dim, 3), fixture(dim * hidden, 5));
        if let Some(gpu) = gpu_or_skip("titans", try_gpu_titans_read(dim, hidden, &w1, &w2, &x)) {
            assert_close("titans", &gpu, &cpu_titans_read(dim, hidden, &w1, &w2, &x));
        }
        let readout = fixture(dim * reservoir, 9);
        if let Some((gpu_state, gpu_pred)) = gpu_or_skip(
            "esn",
            try_gpu_esn_step(dim, reservoir, &[0.1; 64], Some(&readout), &x),
        ) {
            let (cpu_state, cpu_pred) =
                cpu_esn_step(dim, reservoir, &[0.1; 64], Some(&readout), &x);
            assert_close("esn-state", &gpu_state, &cpu_state);
            assert_close("esn-pred", &gpu_pred.unwrap(), &cpu_pred.unwrap());
        }
        let task = fixture(16, 17);
        let hyper_w = fixture(8 * 16, 19);
        if let Some(gpu) = gpu_or_skip(
            "hypernetwork",
            try_gpu_matvec_act(8, 16, &hyper_w, None, &task, Activation::Tanh, false),
        ) {
            assert_close(
                "hypernetwork",
                &gpu,
                &cpu_matvec_act(8, 16, &hyper_w, None, &task, Activation::Tanh, false),
            );
        }
        let vectors = [x.clone(), fixture(dim, 23)].concat();
        if let Some(gpu) = gpu_or_skip("hdc-bundle", try_gpu_hdc_bundle(dim, &vectors)) {
            assert_close("hdc-bundle", &gpu, &cpu_hdc_bundle(dim, &vectors));
        }
        if let Some(gpu) = gpu_or_skip("hdc-bind", try_gpu_hdc_bind(&x, &bias)) {
            assert_close("hdc-bind", &gpu, &cpu_hdc_bind(&x, &bias));
        }
        if let Some(gpu) = gpu_or_skip("hdc-dot", try_gpu_hdc_dot(&x, &bias)) {
            assert!((gpu - cpu_hdc_dot(&x, &bias)).abs() < 1e-4);
        }
    }

    #[test]
    fn dispatch_honours_cpu_choice_and_status_accounts_vram() {
        let previous = device_choice();
        set_device_choice(DeviceChoice::Cpu);
        let d = matvec_act(2, 2, &[1.0, 0.0, 0.0, 1.0], None, &[3.0, 4.0], Activation::Identity, false);
        assert_eq!(d.backend, "cpu");
        assert_eq!(d.value, vec![3.0, 4.0]);
        set_device_choice(previous);
        let st = status();
        assert!(st.vram_estimate_bytes > 0 && st.vram_estimate_bytes < 1024 * 1024);
        assert!(st.summary().contains("pseudo-ai compute"));
        assert_eq!(parse_device_choice("GPU"), Some(DeviceChoice::Gpu));
        assert_eq!(parse_device_choice("bogus"), None);
    }

    #[test]
    fn validation_rejects_bad_shapes_before_dispatch() {
        assert!(try_gpu_matvec_act(2, 2, &[1.0], None, &[1.0, 2.0], Activation::Identity, false).is_err());
        assert!(try_gpu_deq_solve(200, &vec![0.0; 200 * 200], &vec![0.0; 200], &vec![0.0; 200], 8).is_err());
        assert!(try_gpu_titans_read(32, 64, &[f32::NAN; 64 * 32], &vec![0.0; 32 * 64], &[0.0; 32]).is_err());
        assert!(try_gpu_hdc_bundle(32, &[1.0, 2.0]).is_err());
    }

    #[test]
    fn wgsl_parses_with_naga() {
        let module = naga::front::wgsl::parse_str(PSEUDO_WGSL).expect("WGSL parses");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("WGSL validates");
    }
}
