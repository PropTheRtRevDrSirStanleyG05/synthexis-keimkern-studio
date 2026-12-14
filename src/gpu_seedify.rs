//! GPU-accelerated seedification (Stanley, 2026-12-12: "seedification can
//! be moved to GPU" — frontier 35B+ models are ~6 CPU-hours each at the
//! measured 1.61M weights/s; GPU should cut that to minutes).
//!
//! Same v2 format and algorithm as `seedify::seedify_file`
//! (block16/k8/256 candidates @3bpw quality preset): per block, screen all
//! candidate seed bases by screened energy, exact least-squares on the
//! top few, quantize coefficients to packed int4 with a shared scale code.
//! The candidate basis depends only on the candidate index (not the block
//! index), so it is generated ONCE in-kernel into a packed VRAM buffer
//! (2 bits/trit, 8 KiB at 3bpw) and reused for every chunk/tensor —
//! regenerating it per block would multiply hash work by the block count
//! for zero benefit. Gram inverses / diagonal are precomputed on CPU in
//! f64, uploaded as f32 (80 KiB at 3bpw).
//!
//! Kernel mapping: one thread per block. Screening is
//! candidates*basis_k*block MACs (32,768 at 3bpw) with the packed basis
//! resident in L2; exact phase recomputes the top candidates' projections
//! (cheap) instead of storing all projections. Chunks of 65,536 blocks
//! (1M weights @block16) stream through fixed VRAM buffers (~16 MiB
//! total, see `vram_bytes`), so model size does not change VRAM use.
//!
//! Determinism / equivalence vs CPU: screening sums, energy, top-N
//! insertion (ties keep the earlier candidate), quantization rounding
//! (half away from zero) and packing mirror the CPU order exactly.
//! Differences: alpha least-squares and block error are f32 here vs f64
//! on CPU, and log2/exp2 scale-code math is GPU f32. Near-tie candidates
//! can therefore flip vs CPU — equivalent MSE, not always identical
//! bytes. `reference_seedify_blocks` is a Rust mirror of the kernel
//! arithmetic for adapter-less testing; packed-byte agreement with the
//! CPU path is measured in tests/bench, not assumed.
//!
//! Fallback: no adapter / CPU-only build / DeviceChoice::Cpu all run the
//! existing multithreaded CPU `seedify_file`, with the reason reported in
//! `GpuSeedifyInfo` — never a crash, never silent.

use crate::gpu::{probe, DeviceChoice, GpuInfo};
use crate::keimkern::{basis_block, mix64, trit_from_bits};
use crate::seedify::{seedify_file, seedify_file_ex, SeedifyConfig2, SeedifyReport2};

pub const CHUNK_BLOCKS: usize = 65_536;

fn gpu_operation<T>(label: &str, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&'static str>()
                        .map(|message| (*message).to_string())
                })
                .unwrap_or_else(|| "unknown GPU panic".into());
            Err(format!("{label} panicked: {detail}"))
        }
    }
}

#[derive(Clone, Debug)]
pub struct GpuSeedifyInfo {
    pub used: &'static str, // "gpu" | "cpu"
    pub device: GpuInfo,
    pub vram_bytes: usize,
    pub chunk_blocks: usize,
    pub note: String,
}
impl GpuSeedifyInfo {
    pub fn summary(&self) -> String {
        format!(
            "seedify device={} ({}) vram={:.1} MiB chunk_blocks={}{}",
            self.used,
            self.device.summary(),
            self.vram_bytes as f64 / 1048576.0,
            self.chunk_blocks,
            if self.note.is_empty() {
                String::new()
            } else {
                format!(" note: {}", self.note)
            },
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct ChunkOut {
    pub packed: Vec<u8>, // n_blocks * bytes_per_block, v2 packed format
    pub rec: Vec<f32>,   // n_blocks * block reconstructed weights
    pub err: f64,        // sum squared error over valid weights
    pub dot: f64,
    pub norm_src: f64,
    pub norm_rec: f64,
}
impl ChunkOut {
    pub fn cosine(&self) -> f64 {
        if self.norm_src > 0.0 && self.norm_rec > 0.0 {
            self.dot / (self.norm_src.sqrt() * self.norm_rec.sqrt())
        } else {
            0.0
        }
    }
}

fn validate(cfg: &SeedifyConfig2) -> Result<(), String> {
    if cfg.block == 0
        || cfg.block > 64
        || cfg.basis_k == 0
        || cfg.basis_k > cfg.block
        || cfg.basis_k > 16
    {
        return Err("gpu_seedify: bad block/basis_k".into());
    }
    if cfg.candidates < 2 || !cfg.candidates.is_power_of_two() || cfg.candidates > 65536 {
        return Err("gpu_seedify: candidates must be a power of two in [2,65536]".into());
    }
    if !(2..=8).contains(&cfg.coeff_bits) {
        return Err("gpu_seedify: coeff_bits in [2,8]".into());
    }
    Ok(())
}

fn words_per_k(cfg: &SeedifyConfig2) -> usize {
    (cfg.block + 15) / 16 // 16 trits (2 bits each) per u32
}
fn packed_words(cfg: &SeedifyConfig2) -> usize {
    (cfg.bytes_per_block() + 3) / 4
}

#[derive(Clone, Copy)]
struct ChunkBufferElements {
    weights: usize,
    basis: usize,
    gram: usize,
    packed: usize,
    rec_stats: usize,
}

fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("gpu_seedify: {label} size overflow"))
}

fn checked_add(a: usize, b: usize, label: &str) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| format!("gpu_seedify: {label} size overflow"))
}

fn chunk_buffer_elements(
    cfg: &SeedifyConfig2,
    chunk_blocks: usize,
) -> Result<ChunkBufferElements, String> {
    validate(cfg)?;
    if chunk_blocks == 0 {
        return Err("gpu_seedify: chunk_blocks must be greater than zero".into());
    }
    let weights = checked_mul(chunk_blocks, cfg.block, "weights")?;
    let basis = checked_mul(
        checked_mul(cfg.candidates, cfg.basis_k, "basis")?,
        words_per_k(cfg),
        "basis",
    )?;
    let gram_square = checked_mul(
        checked_mul(cfg.candidates, cfg.basis_k, "Gram matrix")?,
        cfg.basis_k,
        "Gram matrix",
    )?;
    let gram_diag = checked_mul(cfg.candidates, cfg.basis_k, "Gram diagonal")?;
    let gram = checked_add(gram_square, gram_diag, "Gram buffer")?;
    let packed = checked_mul(chunk_blocks, packed_words(cfg), "packed output")?;
    let rec_stats = checked_add(
        weights,
        checked_mul(chunk_blocks, 4, "reconstruction stats")?,
        "reconstruction stats",
    )?;
    if [chunk_blocks, weights, packed, rec_stats]
        .into_iter()
        .any(|size| size > u32::MAX as usize)
    {
        return Err("gpu_seedify: chunk buffers exceed WGSL index width".into());
    }
    Ok(ChunkBufferElements {
        weights,
        basis,
        gram,
        packed,
        rec_stats,
    })
}

fn validate_chunk_device_limits(
    cfg: &SeedifyConfig2,
    chunk_blocks: usize,
    max_buffer_size: u64,
    max_storage_binding_size: u64,
    max_workgroups_per_dimension: u32,
) -> Result<(), String> {
    let sizes = chunk_buffer_elements(cfg, chunk_blocks)?;
    for (label, elements) in [
        ("weights", sizes.weights),
        ("basis", sizes.basis),
        ("Gram", sizes.gram),
        ("packed output", sizes.packed),
        ("reconstruction stats", sizes.rec_stats),
    ] {
        let bytes = elements
            .checked_mul(std::mem::size_of::<u32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| format!("gpu_seedify: {label} byte size overflow"))?;
        if bytes > max_buffer_size || bytes > max_storage_binding_size {
            return Err(format!(
                "gpu_seedify: {label} buffer ({bytes} bytes) exceeds device buffer or storage-binding limits"
            ));
        }
    }
    let max_groups = u64::from(max_workgroups_per_dimension);
    for (label, elements) in [("basis generation", sizes.basis), ("chunk", chunk_blocks)] {
        let groups = elements.div_ceil(64) as u64;
        if groups > max_groups {
            return Err(format!("gpu_seedify: {label} dispatch exceeds device workgroup limit"));
        }
    }
    Ok(())
}

/// VRAM accounting for the fixed chunk buffers + basis + gram + staging.
/// Independent of model size (streaming chunks).
pub fn vram_bytes(cfg: &SeedifyConfig2, chunk_blocks: usize) -> usize {
    let Ok(sizes) = chunk_buffer_elements(cfg, chunk_blocks) else {
        return usize::MAX;
    };
    sizes
        .basis
        .saturating_add(sizes.gram)
        .saturating_add(sizes.weights)
        .saturating_add(sizes.packed)
        .saturating_add(sizes.rec_stats)
        .saturating_add(sizes.packed)
        .saturating_add(sizes.rec_stats)
        .saturating_mul(std::mem::size_of::<u32>())
        .saturating_add(64)
}

/// Candidate basis values, layout [(c*k+kk)*block + i] — identical
/// construction to seedify::BasisSet (candidate index IS the seed).
fn basis_values(cfg: &SeedifyConfig2) -> Vec<f32> {
    let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
    let mut basis = vec![0.0f32; cand * k * block];
    for c in 0..cand {
        let seed = mix64(cfg.master_seed ^ (c as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        for kk in 0..k {
            for i in 0..block {
                basis[(c * k + kk) * block + i] =
                    trit_from_bits(basis_block(seed, kk, 0, i / 32) >> ((i % 32) * 2));
            }
        }
    }
    basis
}

/// Gram inverses (f64 -> f32) + diagonal, layout gram_inv[c*k*k+a*k+b]
/// followed by gdiag[c*k+a]. Mirrors seedify::BasisSet construction.
fn gram_upload(cfg: &SeedifyConfig2, basis: &[f32]) -> Result<Vec<f32>, String> {
    let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
    let mut out = vec![0.0f32; cand * k * k + cand * k];
    for c in 0..cand {
        let mut g = vec![vec![0.0f64; k]; k];
        for a in 0..k {
            for b in 0..k {
                let mut acc = 0.0f64;
                for i in 0..block {
                    acc += basis[(c * k + a) * block + i] as f64
                        * basis[(c * k + b) * block + i] as f64;
                }
                g[a][b] = acc;
            }
            out[cand * k * k + c * k + a] = g[a][a] as f32;
            g[a][a] += 1e-4;
        }
        let mut m: Vec<Vec<f64>> = (0..k)
            .map(|a| {
                let mut row = g[a].clone();
                row.extend((0..k).map(|b| if a == b { 1.0 } else { 0.0 }));
                row
            })
            .collect();
        for col in 0..k {
            let piv = (col..k)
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
                return Err("gpu_seedify: singular basis gram".into());
            }
            for j in 0..2 * k {
                m[col][j] /= d;
            }
            for row in 0..k {
                if row != col {
                    let f = m[row][col];
                    if f != 0.0 {
                        for j in 0..2 * k {
                            m[row][j] -= f * m[col][j];
                        }
                    }
                }
            }
        }
        for a in 0..k {
            for b in 0..k {
                out[c * k * k + a * k + b] = m[a][k + b] as f32;
            }
        }
    }
    Ok(out)
}

fn scale_to_code_f32(scale: f32) -> (u8, f32) {
    if !(scale > 0.0) || !scale.is_finite() {
        return (0, 0.0);
    }
    let code = ((scale.log2() * 8.0).ceil() as i32 + 128).clamp(1, 255) as u8;
    (code, ((code as f32 - 128.0) / 8.0).exp2())
}
fn code_to_scale_f32(code: u8) -> f32 {
    if code == 0 {
        0.0
    } else {
        ((code as f32 - 128.0) / 8.0).exp2()
    }
}

/// Rust mirror of the WGSL kernel arithmetic (f32 throughout, same sum
/// order, same tie-breaking). This is the reference the GPU output is
/// compared against, and the adapter-less chunk path.
pub fn reference_seedify_blocks(cfg: &SeedifyConfig2, vals: &[f32]) -> Result<ChunkOut, String> {
    validate(cfg)?;
    let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
    let basis = basis_values(cfg);
    let gram = gram_upload(cfg, &basis)?;
    let gram_inv = &gram[..cand * k * k];
    let gdiag = &gram[cand * k * k..];
    let n_blocks = (vals.len() + block - 1) / block;
    let bpb = cfg.bytes_per_block();
    let mut out = ChunkOut {
        packed: vec![0u8; n_blocks * bpb],
        rec: vec![0.0f32; n_blocks * block],
        ..Default::default()
    };
    let top_n = cfg.exact_top.clamp(1, 8).min(cand);
    let qmax = (1i32 << (cfg.coeff_bits - 1)) - 1;
    let cand_bits = (usize::BITS - (cand - 1).leading_zeros()) as usize;
    for b in 0..n_blocks {
        let mut w = [0.0f32; 64];
        let valid = (vals.len() - b * block).min(block);
        w[..valid].copy_from_slice(&vals[b * block..b * block + valid]);
        if w[..block].iter().all(|v| *v == 0.0) {
            continue; // packed zeros, rec zeros — matches CPU + kernel
        }
        // Screen all candidates.
        let mut top_c = [usize::MAX; 8];
        let mut top_e = [f32::NEG_INFINITY; 8];
        for c in 0..cand {
            let mut energy = 0.0f32;
            for kk in 0..k {
                let mut btw = 0.0f32;
                for i in 0..block {
                    btw += basis[(c * k + kk) * block + i] * w[i];
                }
                energy += btw * btw / gdiag[c * k + kk].max(1.0);
            }
            if energy > top_e[top_n - 1] {
                let mut j = top_n - 1;
                while j > 0 && top_e[j - 1] < energy {
                    top_e[j] = top_e[j - 1];
                    top_c[j] = top_c[j - 1];
                    j -= 1;
                }
                top_e[j] = energy;
                top_c[j] = c;
            }
        }
        // Exact least-squares + quantization on the top candidates.
        let mut best_err = f32::INFINITY;
        let (mut best_c, mut best_code, mut best_q) = (0usize, 0u8, [0i32; 16]);
        for &c in &top_c[..top_n] {
            if c == usize::MAX {
                continue;
            }
            let mut btw = [0.0f32; 16];
            for kk in 0..k {
                for i in 0..block {
                    btw[kk] += basis[(c * k + kk) * block + i] * w[i];
                }
            }
            let mut alpha = [0.0f32; 16];
            for a in 0..k {
                let mut acc = 0.0f32;
                for bb in 0..k {
                    acc += gram_inv[c * k * k + a * k + bb] * btw[bb];
                }
                alpha[a] = acc;
            }
            let max_a = alpha[..k].iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            let (code, scale) = scale_to_code_f32(max_a / qmax as f32);
            if scale == 0.0 {
                continue;
            }
            let mut q = [0i32; 16];
            for kk in 0..k {
                q[kk] = (alpha[kk] / scale)
                    .round()
                    .clamp(-(qmax as f32), qmax as f32) as i32;
            }
            if cfg.coord_descent {
                let mut rec = [0.0f32; 64];
                for i in 0..block {
                    let mut pred = 0.0f32;
                    for kk in 0..k {
                        pred += q[kk] as f32 * scale * basis[(c * k + kk) * block + i];
                    }
                    rec[i] = pred;
                }
                for _ in 0..2 {
                    for kk in 0..k {
                        let (mut num, mut den) = (0.0f32, 0.0f32);
                        for i in 0..block {
                            let bv = basis[(c * k + kk) * block + i];
                            let resid = w[i] - rec[i] + q[kk] as f32 * scale * bv;
                            num += resid * bv;
                            den += bv * bv;
                        }
                        if den < 1e-9 {
                            continue;
                        }
                        let qnew = (num / den / scale)
                            .round()
                            .clamp(-(qmax as f32), qmax as f32)
                            as i32;
                        if qnew != q[kk] {
                            let delta = (qnew - q[kk]) as f32 * scale;
                            for i in 0..block {
                                rec[i] += delta * basis[(c * k + kk) * block + i];
                            }
                            q[kk] = qnew;
                        }
                    }
                }
            }
            let mut err = 0.0f32;
            for i in 0..block {
                let mut pred = 0.0f32;
                for kk in 0..k {
                    pred += q[kk] as f32 * scale * basis[(c * k + kk) * block + i];
                }
                err += (pred - w[i]) * (pred - w[i]);
            }
            if err < best_err {
                best_err = err;
                best_c = c;
                best_code = code;
                best_q = q;
            }
        }
        // Pack LSB-first: candidate, scale code, coeffs (offset binary).
        let packed = &mut out.packed[b * bpb..(b + 1) * bpb];
        let mut bitpos = 0usize;
        let mut put = |packed: &mut [u8], val: u64, bits: usize, bitpos: &mut usize| {
            for bit in 0..bits {
                if (val >> bit) & 1 == 1 {
                    packed[*bitpos / 8] |= 1 << (*bitpos % 8);
                }
                *bitpos += 1;
            }
        };
        put(packed, best_c as u64, cand_bits, &mut bitpos);
        put(packed, best_code as u64, 8, &mut bitpos);
        let offset = 1i32 << (cfg.coeff_bits - 1);
        for kk in 0..k {
            put(
                packed,
                (best_q[kk] + offset) as u64,
                cfg.coeff_bits,
                &mut bitpos,
            );
        }
        let scale = code_to_scale_f32(best_code);
        for i in 0..block {
            let mut pred = 0.0f32;
            for kk in 0..k {
                pred += best_q[kk] as f32 * scale * basis[(best_c * k + kk) * block + i];
            }
            out.rec[b * block + i] = pred;
            if i < valid {
                out.err += (pred - w[i]) as f64 * (pred - w[i]) as f64;
                out.dot += pred as f64 * w[i] as f64;
                out.norm_src += w[i] as f64 * w[i] as f64;
                out.norm_rec += pred as f64 * pred as f64;
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------- WGSL
/// Two entry points: `gen_basis` (once per config: candidate basis ->
/// packed 2-bit trits in VRAM) and `seedify` (one thread per block:
/// screening, top-N exact least-squares, quantization, packing, rec +
/// per-block stats). u64 emulated with 16-bit limbs, same as gpu.rs.
pub const WGSL: &str = r#"
struct Params {
  block: u32, k: u32, cand: u32, coeff_bits: u32, exact_top: u32,
  coord: u32, n_blocks: u32, n_valid: u32, master_lo: u32, master_hi: u32,
  cand_bits: u32, packed_words: u32, wpk: u32, qmax: u32, pad0: u32, pad1: u32,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> basis: array<u32>;
@group(0) @binding(3) var<storage, read> gram: array<f32>;
@group(0) @binding(4) var<storage, read_write> packed_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> rec_stats: array<f32>;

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
fn shr64(v: vec2<u32>, n: u32) -> vec2<u32> {
  if (n >= 32u) { return vec2<u32>(v.y >> (n - 32u), 0u); }
  if (n == 0u) { return v; }
  return vec2<u32>((v.x >> n) | (v.y << (32u - n)), v.y >> n);
}
fn mix64(v0: vec2<u32>) -> vec2<u32> {
  var x = v0;
  x = mul64(x ^ shr64(x, 30u), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
  x = mul64(x ^ shr64(x, 27u), vec2<u32>(0x133111ebu, 0x94d049bbu));
  return x ^ shr64(x, 31u);
}
fn basis_block(seed: vec2<u32>, kk: u32, blk: u32) -> vec2<u32> {
  var x = seed
    ^ mul64(vec2<u32>(kk, 0u), vec2<u32>(0x6659fd93u, 0xd6e8feb8u))
    ^ mul64(vec2<u32>(blk, 0u), vec2<u32>(0xa0b428dbu, 0xe7037ed1u));
  x = mul64(x, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
  x = x ^ shr64(x, 29u);
  x = mul64(x, vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
  x = x ^ shr64(x, 32u);
  return x;
}
fn trit_bits(packed: vec2<u32>, j: u32) -> u32 {
  if (j < 16u) { return (packed.x >> (j * 2u)) & 3u; }
  return (packed.y >> ((j - 16u) * 2u)) & 3u;
}

@compute @workgroup_size(64)
fn gen_basis(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = P.cand * P.k * P.wpk;
  if (idx >= total) { return; }
  let wi = idx % P.wpk;
  let kk = (idx / P.wpk) % P.k;
  let c = idx / (P.wpk * P.k);
  let seed = mix64(vec2<u32>(P.master_lo, P.master_hi)
    ^ mul64(vec2<u32>(c, 0u), vec2<u32>(0x1ce4e5b9u, 0xbf58476du)));
  var word = 0u;
  for (var j = 0u; j < 16u; j++) {
    let i = wi * 16u + j;
    if (i < P.block) {
      let packed = basis_block(seed, kk, i / 32u);
      word = word | (trit_bits(packed, i % 32u) << (j * 2u));
    }
  }
  basis[idx] = word;
}

fn basis_trit(c: u32, kk: u32, i: u32) -> f32 {
  let word = basis[(c * P.k + kk) * P.wpk + i / 16u];
  let bits = (word >> ((i % 16u) * 2u)) & 3u;
  if (bits == 0u) { return -1.0; }
  if (bits == 2u) { return 1.0; }
  return 0.0;
}
fn round_half_away(x: f32) -> f32 {
  return sign(x) * floor(abs(x) + 0.5);
}

@compute @workgroup_size(64)
fn seedify(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= P.n_blocks) { return; }
  let block = P.block; let k = P.k; let cand = P.cand;
  var w: array<f32, 64>;
  var valid = 0u;
  if (P.n_valid > b * block) { valid = min(block, P.n_valid - b * block); }
  var all_zero = true;
  for (var i = 0u; i < block; i++) {
    var v = 0.0;
    if (i < valid) { v = weights[b * block + i]; }
    w[i] = v;
    if (v != 0.0) { all_zero = false; }
  }
  let stats_base = P.n_blocks * block + b * 4u;
  if (all_zero) {
    for (var j = 0u; j < P.packed_words; j++) { packed_out[b * P.packed_words + j] = 0u; }
    for (var i = 0u; i < block; i++) { rec_stats[b * block + i] = 0.0; }
    rec_stats[stats_base] = 0.0; rec_stats[stats_base + 1u] = 0.0;
    rec_stats[stats_base + 2u] = 0.0; rec_stats[stats_base + 3u] = 0.0;
    return;
  }
  let top_n = min(min(P.exact_top, 8u), cand);
  var top_c: array<u32, 8>;
  var top_e: array<f32, 8>;
  for (var t = 0u; t < 8u; t++) { top_c[t] = 0xffffffffu; top_e[t] = -3.4028235e38; }
  let gdiag_base = cand * k * k;
  for (var c = 0u; c < cand; c++) {
    var energy = 0.0;
    for (var kk = 0u; kk < k; kk++) {
      var btw = 0.0;
      for (var i = 0u; i < block; i++) { btw += basis_trit(c, kk, i) * w[i]; }
      energy += btw * btw / max(gram[gdiag_base + c * k + kk], 1.0);
    }
    if (energy > top_e[top_n - 1u]) {
      var j = top_n - 1u;
      while (j > 0u && top_e[j - 1u] < energy) {
        top_e[j] = top_e[j - 1u]; top_c[j] = top_c[j - 1u]; j -= 1u;
      }
      top_e[j] = energy; top_c[j] = c;
    }
  }
  let qmax = f32(P.qmax);
  var best_err = 3.4028235e38;
  var best_c = 0u;
  var best_code = 0u;
  var best_q: array<i32, 16>;
  for (var t = 0u; t < 16u; t++) { best_q[t] = 0; }
  for (var t = 0u; t < top_n; t++) {
    let c = top_c[t];
    if (c == 0xffffffffu) { continue; }
    var btw: array<f32, 16>;
    for (var kk = 0u; kk < k; kk++) {
      var acc = 0.0;
      for (var i = 0u; i < block; i++) { acc += basis_trit(c, kk, i) * w[i]; }
      btw[kk] = acc;
    }
    var alpha: array<f32, 16>;
    var max_a = 0.0;
    for (var a = 0u; a < k; a++) {
      var acc = 0.0;
      for (var bb = 0u; bb < k; bb++) { acc += gram[c * k * k + a * k + bb] * btw[bb]; }
      alpha[a] = acc;
      max_a = max(max_a, abs(acc));
    }
    if (max_a == 0.0) { continue; }
    let code_f = clamp(ceil(log2(max_a / qmax) * 8.0) + 128.0, 1.0, 255.0);
    let code = u32(code_f);
    let scale = exp2((code_f - 128.0) / 8.0);
    var q: array<i32, 16>;
    for (var kk = 0u; kk < k; kk++) {
      q[kk] = i32(clamp(round_half_away(alpha[kk] / scale), -qmax, qmax));
    }
    if (P.coord != 0u) {
      var rec: array<f32, 64>;
      for (var i = 0u; i < block; i++) {
        var pred = 0.0;
        for (var kk = 0u; kk < k; kk++) { pred += f32(q[kk]) * scale * basis_trit(c, kk, i); }
        rec[i] = pred;
      }
      for (var sweep = 0u; sweep < 2u; sweep++) {
        for (var kk = 0u; kk < k; kk++) {
          var num = 0.0; var den = 0.0;
          for (var i = 0u; i < block; i++) {
            let bv = basis_trit(c, kk, i);
            let resid = w[i] - rec[i] + f32(q[kk]) * scale * bv;
            num += resid * bv; den += bv * bv;
          }
          if (den < 1e-9) { continue; }
          let qnew = i32(clamp(round_half_away(num / den / scale), -qmax, qmax));
          if (qnew != q[kk]) {
            let delta = f32(qnew - q[kk]) * scale;
            for (var i = 0u; i < block; i++) { rec[i] += delta * basis_trit(c, kk, i); }
            q[kk] = qnew;
          }
        }
      }
    }
    var err = 0.0;
    for (var i = 0u; i < block; i++) {
      var pred = 0.0;
      for (var kk = 0u; kk < k; kk++) { pred += f32(q[kk]) * scale * basis_trit(c, kk, i); }
      err += (pred - w[i]) * (pred - w[i]);
    }
    if (err < best_err) {
      best_err = err; best_c = c; best_code = code;
      for (var kk = 0u; kk < 16u; kk++) { best_q[kk] = q[kk]; }
    }
  }
  var words: array<u32, 8>;
  for (var j = 0u; j < 8u; j++) { words[j] = 0u; }
  var bitpos = 0u;
  // candidate, scale code, coeffs (offset binary), LSB-first
  for (var bit = 0u; bit < P.cand_bits; bit++) {
    if (((best_c >> bit) & 1u) == 1u) { words[bitpos / 32u] |= 1u << (bitpos % 32u); }
    bitpos += 1u;
  }
  for (var bit = 0u; bit < 8u; bit++) {
    if (((best_code >> bit) & 1u) == 1u) { words[bitpos / 32u] |= 1u << (bitpos % 32u); }
    bitpos += 1u;
  }
  let offset = i32(1u << (P.coeff_bits - 1u));
  for (var kk = 0u; kk < k; kk++) {
    let val = u32(best_q[kk] + offset);
    for (var bit = 0u; bit < P.coeff_bits; bit++) {
      if (((val >> bit) & 1u) == 1u) { words[bitpos / 32u] |= 1u << (bitpos % 32u); }
      bitpos += 1u;
    }
  }
  for (var j = 0u; j < P.packed_words; j++) { packed_out[b * P.packed_words + j] = words[j]; }
  var scale = 0.0;
  if (best_code != 0u) { scale = exp2((f32(best_code) - 128.0) / 8.0); }
  var s_err = 0.0; var s_dot = 0.0; var s_ns = 0.0; var s_nr = 0.0;
  for (var i = 0u; i < block; i++) {
    var pred = 0.0;
    for (var kk = 0u; kk < k; kk++) { pred += f32(best_q[kk]) * scale * basis_trit(best_c, kk, i); }
    rec_stats[b * block + i] = pred;
    if (i < valid) {
      s_err += (pred - w[i]) * (pred - w[i]);
      s_dot += pred * w[i]; s_ns += w[i] * w[i]; s_nr += pred * pred;
    }
  }
  rec_stats[stats_base] = s_err; rec_stats[stats_base + 1u] = s_dot;
  rec_stats[stats_base + 2u] = s_ns; rec_stats[stats_base + 3u] = s_nr;
}
"#;

// ------------------------------------------------------------- GPU engine
#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod engine {
    use super::*;
    use wgpu::util::DeviceExt;

    pub struct GpuSeedifier {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pub info: GpuInfo,
        cfg: SeedifyConfig2,
        chunk_blocks: usize,
        pipelines: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
        bind: wgpu::BindGroup,
        b_params: wgpu::Buffer,
        b_weights: wgpu::Buffer,
        b_packed: wgpu::Buffer,
        b_rec_stats: wgpu::Buffer,
    }

    fn params_bytes(cfg: &SeedifyConfig2, n_blocks: usize, n_valid: usize) -> [u8; 64] {
        let fields: [u32; 16] = [
            cfg.block as u32,
            cfg.basis_k as u32,
            cfg.candidates as u32,
            cfg.coeff_bits as u32,
            cfg.exact_top.clamp(1, 8) as u32,
            if cfg.coord_descent { 1 } else { 0 },
            n_blocks as u32,
            n_valid as u32,
            cfg.master_seed as u32,
            (cfg.master_seed >> 32) as u32,
            (usize::BITS - (cfg.candidates - 1).leading_zeros()) as u32,
            packed_words(cfg) as u32,
            words_per_k(cfg) as u32,
            ((1i32 << (cfg.coeff_bits - 1)) - 1) as u32,
            0,
            0,
        ];
        let mut out = [0u8; 64];
        for (i, f) in fields.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        out
    }

    impl GpuSeedifier {
        pub fn new(cfg: &SeedifyConfig2) -> Result<Self, String> {
            Self::with_chunk(cfg, CHUNK_BLOCKS)
        }
        pub fn with_chunk(cfg: &SeedifyConfig2, chunk_blocks: usize) -> Result<Self, String> {
            if chunk_blocks == 0 {
                return Err("gpu_seedify: chunk_blocks must be greater than zero".into());
            }
            gpu_operation("GPU seedifier initialization", || {
                Self::with_chunk_inner(cfg, chunk_blocks)
            })
        }

        fn with_chunk_inner(cfg: &SeedifyConfig2, chunk_blocks: usize) -> Result<Self, String> {
            validate(cfg)?;
            let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
                ..Default::default()
            });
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
                    label: Some("keimkern-gpu-seedify"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| format!("request_device failed: {e}"))?;
            let limits = device.limits();
            validate_chunk_device_limits(
                cfg,
                chunk_blocks,
                limits.max_buffer_size,
                limits.max_storage_buffer_binding_size as u64,
                limits.max_compute_workgroups_per_dimension,
            )?;
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keimkern-seedify"),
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
                label: Some("keimkern-seedify-layout"),
                entries: &[
                    entry(0, wgpu::BufferBindingType::Uniform),
                    entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                    entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                ],
            });
            let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("keimkern-seedify-pl"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let mut pipelines = std::collections::HashMap::new();
            for name in ["gen_basis", "seedify"] {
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
            let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            let mk = |label: &str, size: usize, usage: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size.max(4) as u64,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let b_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("seedify-params"),
                contents: &params_bytes(cfg, 0, 0),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let b_weights = mk(
                "seedify-weights",
                chunk_blocks * cfg.block * 4,
                storage | wgpu::BufferUsages::COPY_DST,
            );
            let b_basis = mk(
                "seedify-basis",
                cfg.candidates * cfg.basis_k * words_per_k(cfg) * 4,
                storage,
            );
            let gram = gram_upload(cfg, &basis_values(cfg))?;
            let b_gram = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("seedify-gram"),
                contents: bytemuck::cast_slice(&gram),
                usage: storage,
            });
            let b_packed = mk(
                "seedify-packed",
                chunk_blocks * packed_words(cfg) * 4,
                storage,
            );
            let b_rec_stats = mk(
                "seedify-rec-stats",
                (chunk_blocks * cfg.block + chunk_blocks * 4) * 4,
                storage,
            );
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("keimkern-seedify-bind"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: b_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: b_weights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b_basis.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b_gram.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: b_packed.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: b_rec_stats.as_entire_binding(),
                    },
                ],
            });
            let engine = GpuSeedifier {
                device,
                queue,
                info,
                cfg: cfg.clone(),
                chunk_blocks,
                pipelines,
                bind,
                b_params,
                b_weights,
                b_packed,
                b_rec_stats,
            };
            // Generate the candidate basis in-kernel, once per config.
            let total = cfg.candidates * cfg.basis_k * words_per_k(cfg);
            let mut enc = engine.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&engine.pipelines["gen_basis"]);
                pass.set_bind_group(0, &engine.bind, &[]);
                pass.dispatch_workgroups(((total + 63) / 64) as u32, 1, 1);
            }
            engine.queue.submit([enc.finish()]);
            Ok(engine)
        }

        pub fn vram_bytes(&self) -> usize {
            vram_bytes(&self.cfg, self.chunk_blocks)
        }

        /// Seedify one chunk (any length; split internally at chunk_blocks).
        pub fn seedify_chunk(&self, vals: &[f32]) -> Result<ChunkOut, String> {
            gpu_operation("GPU seedify chunk", || self.seedify_chunk_inner(vals))
        }

        fn seedify_chunk_inner(&self, vals: &[f32]) -> Result<ChunkOut, String> {
            let cfg = &self.cfg;
            let (block, bpb) = (cfg.block, cfg.bytes_per_block());
            let n_blocks = (vals.len() + block - 1) / block;
            let mut out = ChunkOut {
                packed: vec![0u8; n_blocks * bpb],
                rec: vec![0.0f32; n_blocks * block],
                ..Default::default()
            };
            let mut done_blocks = 0usize;
            while done_blocks < n_blocks {
                let nb = self.chunk_blocks.min(n_blocks - done_blocks);
                let valid = (vals.len() - done_blocks * block).min(nb * block);
                let mut padded = vec![0.0f32; nb * block];
                padded[..valid]
                    .copy_from_slice(&vals[done_blocks * block..done_blocks * block + valid]);
                self.queue
                    .write_buffer(&self.b_params, 0, &params_bytes(cfg, nb, valid));
                self.queue
                    .write_buffer(&self.b_weights, 0, bytemuck::cast_slice(&padded));
                let packed_len = nb * packed_words(cfg);
                let rec_stats_len = nb * block + nb * 4;
                let stage_packed = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("seedify-stage-packed"),
                    size: (packed_len * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let stage_rec = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("seedify-stage-rec"),
                    size: (rec_stats_len * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipelines["seedify"]);
                    pass.set_bind_group(0, &self.bind, &[]);
                    pass.dispatch_workgroups(((nb + 63) / 64) as u32, 1, 1);
                }
                enc.copy_buffer_to_buffer(
                    &self.b_packed,
                    0,
                    &stage_packed,
                    0,
                    (packed_len * 4) as u64,
                );
                enc.copy_buffer_to_buffer(
                    &self.b_rec_stats,
                    0,
                    &stage_rec,
                    0,
                    (rec_stats_len * 4) as u64,
                );
                self.queue.submit([enc.finish()]);
                let read_u32 = |buf: &wgpu::Buffer, n: usize| -> Result<Vec<u32>, String> {
                    let slice = buf.slice(..);
                    let (tx, rx) = std::sync::mpsc::channel();
                    slice.map_async(wgpu::MapMode::Read, move |r| {
                        let _ = tx.send(r);
                    });
                    let _ = self.device.poll(wgpu::Maintain::Wait);
                    rx.recv()
                        .map_err(|e| e.to_string())?
                        .map_err(|e| format!("gpu readback map: {e:?}"))?;
                    let data = slice.get_mapped_range();
                    let v: Vec<u32> = bytemuck::cast_slice(&data)[..n].to_vec();
                    drop(data);
                    buf.unmap();
                    Ok(v)
                };
                let words = read_u32(&stage_packed, packed_len)?;
                for b in 0..nb {
                    for j in 0..bpb {
                        out.packed[(done_blocks + b) * bpb + j] =
                            (words[b * packed_words(cfg) + j / 4] >> ((j % 4) * 8)) as u8;
                    }
                }
                let rec_words = read_u32(&stage_rec, rec_stats_len)?;
                let rec_f: Vec<f32> = rec_words.iter().map(|w| f32::from_bits(*w)).collect();
                out.rec[done_blocks * block..(done_blocks + nb) * block]
                    .copy_from_slice(&rec_f[..nb * block]);
                for b in 0..nb {
                    let s = nb * block + b * 4;
                    out.err += rec_f[s] as f64;
                    out.dot += rec_f[s + 1] as f64;
                    out.norm_src += rec_f[s + 2] as f64;
                    out.norm_rec += rec_f[s + 3] as f64;
                }
                done_blocks += nb;
            }
            Ok(out)
        }
    }
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub use engine::GpuSeedifier;

#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
pub struct GpuSeedifier {
    pub info: GpuInfo,
    cfg: SeedifyConfig2,
    chunk_blocks: usize,
}
#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
impl GpuSeedifier {
    pub fn new(cfg: &SeedifyConfig2) -> Result<Self, String> {
        Self::with_chunk(cfg, CHUNK_BLOCKS)
    }
    pub fn with_chunk(_cfg: &SeedifyConfig2, _chunk_blocks: usize) -> Result<Self, String> {
        Err("built without gpu feature (CPU-only build); CPU fallback".into())
    }
    pub fn vram_bytes(&self) -> usize {
        vram_bytes(&self.cfg, self.chunk_blocks)
    }
    pub fn seedify_chunk(&self, _vals: &[f32]) -> Result<ChunkOut, String> {
        unreachable!("no gpu seedifier in cpu-only build")
    }
}

/// Chunk-level dispatch honoring device choice with clean fallback to the
/// f32 reference mirror (single-threaded; file-level fallback uses the
/// multithreaded CPU seedify_file instead).
pub fn seedify_blocks_auto(
    choice: DeviceChoice,
    cfg: &SeedifyConfig2,
    vals: &[f32],
) -> Result<(ChunkOut, GpuSeedifyInfo), String> {
    validate(cfg)?;
    match choice {
        DeviceChoice::Cpu => Ok((
            reference_seedify_blocks(cfg, vals)?,
            GpuSeedifyInfo {
                used: "cpu",
                device: probe(),
                vram_bytes: vram_bytes(cfg, CHUNK_BLOCKS),
                chunk_blocks: CHUNK_BLOCKS,
                note: "CPU chosen".into(),
            },
        )),
        DeviceChoice::Auto | DeviceChoice::Gpu => {
            let attempt = gpu_operation("GPU seedify", || {
                let engine = GpuSeedifier::new(cfg)?;
                let out = engine.seedify_chunk(vals)?;
                Ok((out, engine.info.clone(), engine.vram_bytes()))
            });
            match attempt {
                Ok((out, device, vram_bytes)) => Ok((
                    out,
                    GpuSeedifyInfo {
                        used: "gpu",
                        device,
                        vram_bytes,
                        chunk_blocks: CHUNK_BLOCKS,
                        note: String::new(),
                    },
                )),
                Err(e) => Ok((
                    reference_seedify_blocks(cfg, vals)?,
                    GpuSeedifyInfo {
                        used: "cpu",
                        device: probe(),
                        vram_bytes: vram_bytes(cfg, CHUNK_BLOCKS),
                        chunk_blocks: CHUNK_BLOCKS,
                        note: format!("GPU failed, CPU fallback: {e}"),
                    },
                )),
            }
        }
    }
}

/// File-level seedify with device choice. GPU path streams through the
/// same v2 writer as CPU (`seedify_file_ex` chunk hook); fallback is the
/// existing multithreaded CPU path, byte-identical to `seedify_file`.
pub fn seedify_file_device(
    input: &str,
    output: &str,
    cfg: &SeedifyConfig2,
    choice: DeviceChoice,
) -> Result<(SeedifyReport2, GpuSeedifyInfo), String> {
    validate(cfg)?;
    if choice == DeviceChoice::Cpu {
        let rep = seedify_file(input, output, cfg)?;
        return Ok((
            rep,
            GpuSeedifyInfo {
                used: "cpu",
                device: probe(),
                vram_bytes: vram_bytes(cfg, CHUNK_BLOCKS),
                chunk_blocks: CHUNK_BLOCKS,
                note: "CPU chosen".into(),
            },
        ));
    }
    let engine = match gpu_operation("GPU seedify initialization", || GpuSeedifier::new(cfg)) {
        Ok(engine) => engine,
        Err(e) => {
            let rep = seedify_file(input, output, cfg)?;
            return Ok((
                rep,
                GpuSeedifyInfo {
                    used: "cpu",
                    device: probe(),
                    vram_bytes: vram_bytes(cfg, CHUNK_BLOCKS),
                    chunk_blocks: CHUNK_BLOCKS,
                    note: format!("GPU failed, CPU fallback: {e}"),
                },
            ));
        }
    };
    let info = GpuSeedifyInfo {
        used: "gpu",
        device: engine.info.clone(),
        vram_bytes: engine.vram_bytes(),
        chunk_blocks: CHUNK_BLOCKS,
        note: String::new(),
    };
    let gpu_error = std::cell::Cell::new(None);
    let hook = |vals: &[f32], packed: &mut [u8], rec: &mut [f32]| -> Result<(), String> {
        let out = match gpu_operation("GPU seedify chunk", || engine.seedify_chunk(vals)) {
            Ok(out) => out,
            Err(e) => {
                gpu_error.set(Some(e.clone()));
                return Err(e);
            }
        };
        packed.copy_from_slice(&out.packed);
        rec.copy_from_slice(&out.rec);
        Ok(())
    };
    let gpu_result = seedify_file_ex(input, output, cfg, Some(&hook));
    match (gpu_result, gpu_error.into_inner()) {
        (Ok(rep), None) => Ok((rep, info)),
        (Err(_), Some(e)) => {
            let rep = seedify_file(input, output, cfg)?;
            Ok((
                rep,
                GpuSeedifyInfo {
                    used: "cpu",
                    device: probe(),
                    vram_bytes: vram_bytes(cfg, CHUNK_BLOCKS),
                    chunk_blocks: CHUNK_BLOCKS,
                    note: format!("GPU execution failed, CPU fallback: {e}"),
                },
            ))
        }
        (Err(e), None) => Err(e),
        (Ok(rep), Some(e)) => {
            let rep = seedify_file(input, output, cfg)?;
            Ok((
                rep,
                GpuSeedifyInfo {
                    used: "cpu",
                    device: probe(),
                    vram_bytes: vram_bytes(cfg, CHUNK_BLOCKS),
                    chunk_blocks: CHUNK_BLOCKS,
                    note: format!("GPU execution failed, CPU fallback: {e}"),
                },
            ))
        }
    }
}

// ---------------------------------------------------------- 3070 estimate
#[derive(Clone, Debug)]
pub struct SeedifyEstimate {
    pub weights: u64,
    pub blocks: u64,
    pub macs_per_block: f64,
    pub total_tflop: f64,
    /// Compute seconds at 10% / 25% / 50% of RTX 3070 FP32 peak (20.3 TFLOPS).
    pub compute_seconds: [f64; 3],
    /// Packed-basis L2 traffic seconds at an assumed 3 TB/s L2 bandwidth.
    pub basis_l2_seconds: f64,
    /// Host<->VRAM transfer seconds at assumed 12 GB/s effective PCIe.
    pub transfer_seconds: f64,
    pub vram_bytes: usize,
}
/// ESTIMATE (not measured): RTX 3070 seedify time from FLOP/bandwidth
/// math. Screening dominates: candidates*k*block MACs per block.
/// Basis is packed (2 bits/trit) and L2-resident; weights upload as f32
/// and packed+rec read back per chunk (rec readback is for stats and
/// could be dropped for a further saving — counted here honestly).
pub fn rtx3070_seedify_estimate(cfg: &SeedifyConfig2, weights: u64) -> SeedifyEstimate {
    let blocks = weights.div_ceil(cfg.block as u64);
    let screen = cfg.candidates as f64 * cfg.basis_k as f64 * cfg.block as f64;
    let exact = cfg.exact_top.clamp(1, 8) as f64
        * (cfg.basis_k as f64 * cfg.basis_k as f64
            + cfg.basis_k as f64 * cfg.block as f64 * if cfg.coord_descent { 5.0 } else { 2.0 });
    let macs = screen + exact;
    let tflop = blocks as f64 * macs * 2.0 / 1e12;
    let peak = 20.3; // TFLOPS FP32, RTX 3070
    let basis_bytes_per_block = (cfg.candidates * cfg.basis_k * words_per_k(cfg) * 4) as f64;
    let transfer_bytes = weights as f64 * 4.0 // f32 upload
        + blocks as f64 * (cfg.bytes_per_block() as f64 + cfg.block as f64 * 4.0 + 16.0);
    SeedifyEstimate {
        weights,
        blocks,
        macs_per_block: macs,
        total_tflop: tflop,
        compute_seconds: [
            tflop / (peak * 0.10),
            tflop / (peak * 0.25),
            tflop / (peak * 0.50),
        ],
        basis_l2_seconds: blocks as f64 * basis_bytes_per_block / 3.0e12,
        transfer_seconds: transfer_bytes / 12.0e9,
        vram_bytes: vram_bytes(cfg, CHUNK_BLOCKS),
    }
}
impl SeedifyEstimate {
    pub fn summary(&self) -> String {
        format!(
            "RTX 3070 seedify ESTIMATE (not measured): {:.1}B weights, {} blocks, {:.0} MAC/block, {:.1} TFLOP; \
             compute {:.0}s @10% / {:.0}s @25% / {:.0}s @50% FP32 peak; packed-basis L2 ~{:.0}s @3TB/s assumed; \
             PCIe transfer ~{:.0}s @12GB/s assumed; VRAM {:.1} MiB. Source read + seed write on disk not counted.",
            self.weights as f64 / 1e9,
            self.blocks,
            self.macs_per_block,
            self.total_tflop,
            self.compute_seconds[0],
            self.compute_seconds[1],
            self.compute_seconds[2],
            self.basis_l2_seconds,
            self.transfer_seconds,
            self.vram_bytes as f64 / 1048576.0,
        )
    }
}

/// Small self-test for the GUI panel: reference vs auto device on a
/// deterministic fixture, packed-byte agreement + cosine + timing.
pub fn panel_self_test() -> String {
    let cfg = SeedifyConfig2::quality_3bpw();
    let mut rng = crate::keimkern::Rng::new(0x5eed);
    let vals: Vec<f32> = (0..65_536).map(|_| rng.gauss() * 0.05).collect();
    let t0 = std::time::Instant::now();
    let reference = match reference_seedify_blocks(&cfg, &vals) {
        Ok(r) => r,
        Err(e) => return format!("GPU seedify self-test failed: {e}"),
    };
    let ref_s = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    match seedify_blocks_auto(DeviceChoice::Auto, &cfg, &vals) {
        Ok((out, info)) => {
            let secs = t1.elapsed().as_secs_f64();
            let agree = out
                .packed
                .iter()
                .zip(&reference.packed)
                .filter(|(a, b)| a == b)
                .count() as f64
                / reference.packed.len().max(1) as f64;
            format!(
                "GPU seedify self-test: {} | packed agreement vs f32 reference {:.2}% | cosine {:.4} | \
                 reference {:.0} w/s single-thread, auto {:.0} w/s | {}",
                info.summary(),
                agree * 100.0,
                out.cosine(),
                vals.len() as f64 / ref_s.max(1e-9),
                vals.len() as f64 / secs.max(1e-9),
                rtx3070_seedify_estimate(&cfg, 35_000_000_000).summary(),
            )
        }
        Err(e) => format!("GPU seedify self-test failed: {e}"),
    }
}

// ------------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;
    use crate::keimkern::Rng;
    use crate::seedify::{open_seed_file, write_safetensors, Tensor};

    fn fixture_vals(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|i| rng.gauss() * (0.02 + (i % 7) as f32 * 0.01))
            .collect()
    }
    fn tmp(name: &str) -> String {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CTR: AtomicUsize = AtomicUsize::new(0);
        let n = CTR.fetch_add(1, Ordering::SeqCst);
        std::env::temp_dir()
            .join(format!(
                "gpu-seedify-test-{}-{n}-{name}",
                std::process::id()
            ))
            .to_string_lossy()
            .into_owned()
    }
    fn cpu_packed_payload(path: &str) -> Vec<u8> {
        let seed = open_seed_file(path).unwrap();
        let bytes = std::fs::read(path).unwrap();
        let t = &seed.tensors[0];
        bytes[t.offset as usize..(t.offset + t.byte_len) as usize].to_vec()
    }

    #[test]
    fn reference_matches_cpu_path_equivalent() {
        // f32 kernel mirror vs f64 CPU seedify_file: near-tie candidate
        // flips allowed, quality must match.
        // 3bpw-v2 geometry (deeper search + coord descent) constructed
        // manually so this module does not depend on preset additions.
        let v2 = SeedifyConfig2 {
            block: 16,
            basis_k: 10,
            candidates: 1024,
            coeff_bits: 3,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: true,
        };
        for cfg in [
            SeedifyConfig2::quality_3bpw(),
            v2,
            SeedifyConfig2::compact_1bpw(),
        ] {
            let vals = fixture_vals(256 * 256, 11);
            let tensors = vec![Tensor {
                name: "a.weight".into(),
                shape: vec![256, 256],
                data: vals.clone(),
            }];
            let src = tmp("src.safetensors");
            std::fs::write(&src, write_safetensors(&tensors)).unwrap();
            let out = tmp("cpu.keimseed");
            let rep = crate::seedify::seedify_file_test_allow_below_min(&src, &out, &cfg).unwrap();
            let cpu_packed = cpu_packed_payload(&out);
            let reference = reference_seedify_blocks(&cfg, &vals).unwrap();
            assert_eq!(reference.packed.len(), cpu_packed.len());
            let agree = reference
                .packed
                .iter()
                .zip(&cpu_packed)
                .filter(|(a, b)| a == b)
                .count() as f64
                / cpu_packed.len() as f64;
            // Coord-descent refinement shifts some coefficients by +-1
            // vs a CPU path without it; quality (cosine) is the gate.
            let agree_min = if cfg.coord_descent { 0.70 } else { 0.90 };
            assert!(agree > agree_min, "packed agreement {agree} cfg {cfg:?}");
            assert!(
                (reference.cosine() - rep.cosine).abs() < 0.01,
                "cosine ref {} cpu {}",
                reference.cosine(),
                rep.cosine
            );
        }
    }

    #[test]
    fn reference_deterministic_zero_and_partial() {
        let cfg = SeedifyConfig2::quality_3bpw();
        let mut vals = fixture_vals(1000, 3); // not a multiple of block
        vals[..64].fill(0.0); // zero blocks
        let a = reference_seedify_blocks(&cfg, &vals).unwrap();
        let b = reference_seedify_blocks(&cfg, &vals).unwrap();
        assert_eq!(a.packed, b.packed);
        assert_eq!(a.rec, b.rec);
        assert!(a.packed[..4 * cfg.bytes_per_block()]
            .iter()
            .all(|v| *v == 0));
        assert!(a.rec[..64].iter().all(|v| *v == 0.0));
        assert_eq!(a.rec.len(), 63 * cfg.block);
    }

    #[test]
    fn rejects_zero_gpu_chunk_size() {
        let cfg = SeedifyConfig2::quality_3bpw();
        assert!(GpuSeedifier::with_chunk(&cfg, 0).is_err());
    }

    #[test]
    fn checked_chunk_sizing_rejects_binding_dispatch_and_overflow_limits() {
        let cfg = SeedifyConfig2::quality_3bpw();
        assert!(validate_chunk_device_limits(&cfg, 1, 100_000, 65_536, 64).is_err());
        assert!(validate_chunk_device_limits(&cfg, 1, 100_000, 100_000, 31).is_err());
        assert!(validate_chunk_device_limits(&cfg, 1, 100_000, 100_000, 64).is_ok());
        assert!(chunk_buffer_elements(&cfg, usize::MAX).is_err());
        assert_eq!(vram_bytes(&cfg, usize::MAX), usize::MAX);
    }

    #[test]
    fn fallback_cpu_file_byte_identical_and_auto_labeled() {
        let cfg = SeedifyConfig2::quality_3bpw();
        let vals = fixture_vals(256 * 256, 5);
        let tensors = vec![Tensor {
            name: "a.weight".into(),
            shape: vec![256, 256],
            data: vals,
        }];
        let src = tmp("src.safetensors");
        std::fs::write(&src, write_safetensors(&tensors)).unwrap();
        let (o1, o2, o3) = (tmp("a.keimseed"), tmp("b.keimseed"), tmp("c.keimseed"));
        seedify_file(&src, &o1, &cfg).unwrap();
        let (_, info) = seedify_file_device(&src, &o2, &cfg, DeviceChoice::Cpu).unwrap();
        assert_eq!(info.used, "cpu");
        assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o2).unwrap());
        // Auto: GPU if an adapter exists (equivalent bytes), else CPU
        // fallback (identical bytes). Either way it must succeed + label.
        let (rep, info) = seedify_file_device(&src, &o3, &cfg, DeviceChoice::Auto).unwrap();
        assert!(rep.cosine > 0.8, "cosine {}", rep.cosine);
        if info.used == "cpu" {
            assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o3).unwrap());
            assert!(!info.note.is_empty());
        }
    }

    #[test]
    fn vram_and_estimate_sane() {
        let cfg = SeedifyConfig2::quality_3bpw();
        let v = vram_bytes(&cfg, CHUNK_BLOCKS);
        assert!(v < 64 * 1024 * 1024, "vram {v}");
        let est = rtx3070_seedify_estimate(&cfg, 35_000_000_000);
        // 35B frontier model: minutes, not the ~6 CPU-hours.
        assert!(est.compute_seconds[1] < 600.0, "{}", est.summary());
        assert!(est.macs_per_block > 30_000.0);
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn wgsl_shader_compiles_via_naga() {
        let module = naga::front::wgsl::parse_str(WGSL).expect("WGSL parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("WGSL validate");
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn gpu_matches_reference_when_adapter_present() {
        let cfg = SeedifyConfig2::quality_3bpw();
        let vals = fixture_vals(65_536, 9);
        let reference = reference_seedify_blocks(&cfg, &vals).unwrap();
        match GpuSeedifier::new(&cfg) {
            Ok(engine) => {
                let out = engine.seedify_chunk(&vals).unwrap();
                let agree = out
                    .packed
                    .iter()
                    .zip(&reference.packed)
                    .filter(|(a, b)| a == b)
                    .count() as f64
                    / reference.packed.len() as f64;
                assert!(agree > 0.98, "gpu/reference packed agreement {agree}");
                assert!((out.cosine() - reference.cosine()).abs() < 0.005);
                // Deterministic across dispatches.
                let out2 = engine.seedify_chunk(&vals).unwrap();
                assert_eq!(out.packed, out2.packed);
            }
            Err(e) => {
                // Adapter-less host: fallback must be clean + labeled.
                let (_, info) = seedify_blocks_auto(DeviceChoice::Gpu, &cfg, &vals).unwrap();
                assert_eq!(info.used, "cpu");
                assert!(info.note.contains("fallback"), "{} ({e})", info.note);
            }
        }
    }
}
