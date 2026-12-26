//! Frontier-gap item 7: latency engineering (2026-12-25).
//!
//!   * **Preset latency harness** — measures `ReasoningCore` presets
//!     Off/1B/4B/9B (ms/run, ms/pass, passes executed vs cap, resident
//!     bytes, parameter count). The tiny config (d=64) is measured at
//!     every preset; the full config (d=768, ~104M params) is only
//!     measured for presets within a caller-set pass cap, so test and
//!     GUI paths stay bounded — the harness function is separate from
//!     any test and full-config numbers are produced only when a
//!     caller explicitly asks for them.
//!   * **Tile cache for packed ternary matvec** — weights stored
//!     2 bits/code (4 codes/byte); decoded row-tiles are kept in a
//!     bounded LRU cache with hit/miss/eviction stats. Cached results
//!     are bit-identical to the uncached path (same summation order).
//!   * **Kernel fusion** — fused L2-norm + ternary matvec + tanh in
//!     one scalar pass (no materialised normalised vector or
//!     pre-activation buffer), checked against the unfused reference
//!     and timed honestly: the report carries the measured speedup,
//!     including when it is <= 1 (no speedup).
//!   * **GPU dispatch with CPU fallback** — reasoning matvecs route
//!     through the existing wgpu infrastructure
//!     (`gpu::try_dense_forward_cached`, the same cached dense entry
//!     the Chimera dense path uses) when a capability probe
//!     (`gpu::probe`) finds an adapter and the matrix is small enough
//!     to dequantise within a bounded transient buffer. Every failure
//!     — no adapter, CPU device selected, oversize matrix, dispatch
//!     error — falls back to the scalar CPU path with the reason
//!     recorded. GPU results are **unvalidated in environments
//!     without a GPU**; the dispatch struct labels its backend on
//!     every call so callers never have to guess.
//!
//! CPU paths are plain scalar loops: no SIMD intrinsics, no AVX
//! assumption, so the N4000 (no AVX) fallback runs the same code.
//! Low RAM: packed weights are rows*cols/4 bytes, the tile cache is
//! capacity-bounded, and GPU dequantisation is capped.

use std::time::Instant;

use crate::gpu::GpuInfo;
use crate::reasoning_core::{ReasoningConfig, ReasoningCore, ReasoningPreset};

// ================= packed ternary matrix =================

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Ternary matrix packed 2 bits per code (00=0, 01=+1, 10=-1),
/// row-major, with a per-matrix scale — the stored-weight shape the
/// reasoning core uses, at a quarter byte per parameter.
#[derive(Clone, Debug)]
pub struct PackedTernaryMatrix {
    pub rows: usize,
    pub cols: usize,
    packed: Vec<u8>,
    pub scale: f32,
    /// Content hash; tile-cache keys include it so tiles from a
    /// different matrix are never served for this one.
    pub id: u64,
}

impl PackedTernaryMatrix {
    pub fn from_codes(rows: usize, cols: usize, codes: &[i8], scale: f32) -> Option<Self> {
        if rows == 0 || cols == 0 || codes.len() != rows.checked_mul(cols)? {
            return None;
        }
        if codes.iter().any(|c| !(-1..=1).contains(c)) || !scale.is_finite() {
            return None;
        }
        let mut packed = vec![0u8; (codes.len() + 3) / 4];
        let mut id = 0xcbf2_9ce4_8422_2325u64; // FNV-1a offset basis
        for (i, code) in codes.iter().enumerate() {
            let bits: u8 = match code {
                1 => 0b01,
                -1 => 0b10,
                _ => 0b00,
            };
            packed[i / 4] |= bits << ((i % 4) * 2);
            id ^= (*code as i64 + 2) as u64;
            id = id.wrapping_mul(0x0000_0100_0000_01b3);
        }
        id ^= (rows as u64) << 32 | cols as u64;
        Some(PackedTernaryMatrix {
            rows,
            cols,
            packed,
            scale,
            id,
        })
    }

    /// Deterministic ~50%-zero ternary matrix (reasoning-core shape).
    pub fn deterministic(rows: usize, cols: usize, seed: u64) -> Self {
        let codes: Vec<i8> = (0..rows * cols)
            .map(
                |i| match splitmix64(seed ^ (i as u64).wrapping_mul(0x100_0193)) % 4 {
                    0 => -1,
                    1 => 1,
                    _ => 0,
                },
            )
            .collect();
        let scale = (2.0 / (rows + cols).max(1) as f32).sqrt();
        PackedTernaryMatrix::from_codes(rows, cols, &codes, scale)
            .expect("deterministic codes are ternary")
    }

    pub fn code_at(&self, row: usize, col: usize) -> i8 {
        let i = row * self.cols + col;
        match (self.packed[i / 4] >> ((i % 4) * 2)) & 0b11 {
            0b01 => 1,
            0b10 => -1,
            _ => 0,
        }
    }

    /// Exact resident bytes: struct + packed codes.
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.packed.capacity()
    }

    /// Scalar reference matvec, decoding codes on the fly.
    /// `None` on input-length mismatch.
    pub fn matvec_uncached(&self, x: &[f32]) -> Option<Vec<f32>> {
        if x.len() != self.cols {
            return None;
        }
        let mut y = vec![0.0f32; self.rows];
        for (row, out) in y.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for col in 0..self.cols {
                let code = self.code_at(row, col);
                if code != 0 {
                    acc += code as f32 * x[col];
                }
            }
            *out = acc * self.scale;
        }
        Some(y)
    }

    /// Dequantised f32 weights for the GPU dense path. Transient:
    /// rows*cols*4 bytes — callers must bound the matrix size.
    pub fn dequantized_weights(&self) -> Vec<f32> {
        let mut w = Vec::with_capacity(self.rows * self.cols);
        for row in 0..self.rows {
            for col in 0..self.cols {
                w.push(self.code_at(row, col) as f32 * self.scale);
            }
        }
        w
    }
}

// ================= tile cache =================

#[derive(Clone, Copy, Debug, Default)]
pub struct TileCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub capacity_tiles: usize,
    pub hit_rate: f64,
    pub resident_bytes: usize,
}

/// Bounded LRU cache of decoded row-tiles for packed ternary matvec.
/// A tile is `tile_rows` consecutive rows decoded to i8 codes; the
/// cache never holds more than `capacity_tiles` tiles.
pub struct TileCache {
    capacity_tiles: usize,
    tile_rows: usize,
    /// (matrix_id, tile_index, decoded codes), front = least recent.
    entries: Vec<(u64, usize, Vec<i8>)>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl TileCache {
    pub fn new(capacity_tiles: usize, tile_rows: usize) -> Self {
        TileCache {
            capacity_tiles: capacity_tiles.max(1),
            tile_rows: tile_rows.max(1),
            entries: Vec::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn stats(&self) -> TileCacheStats {
        let lookups = self.hits + self.misses;
        TileCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.entries.len(),
            capacity_tiles: self.capacity_tiles,
            hit_rate: if lookups > 0 {
                self.hits as f64 / lookups as f64
            } else {
                0.0
            },
            resident_bytes: std::mem::size_of::<Self>()
                + self
                    .entries
                    .iter()
                    .map(|(_, _, tile)| tile.capacity() + 32)
                    .sum::<usize>(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn tile(&mut self, matrix: &PackedTernaryMatrix, tile_index: usize) -> &[i8] {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|(id, idx, _)| *id == matrix.id && *idx == tile_index)
        {
            self.hits += 1;
            let entry = self.entries.remove(pos);
            self.entries.push(entry);
            let last = self.entries.len() - 1;
            return &self.entries[last].2;
        }
        self.misses += 1;
        let row_start = tile_index * self.tile_rows;
        let row_end = (row_start + self.tile_rows).min(matrix.rows);
        let mut tile = Vec::with_capacity((row_end - row_start) * matrix.cols);
        for row in row_start..row_end {
            for col in 0..matrix.cols {
                tile.push(matrix.code_at(row, col));
            }
        }
        self.entries.push((matrix.id, tile_index, tile));
        while self.entries.len() > self.capacity_tiles {
            self.entries.remove(0);
            self.evictions += 1;
        }
        let last = self.entries.len() - 1;
        &self.entries[last].2
    }

    /// Matvec through the tile cache. Bit-identical to
    /// `PackedTernaryMatrix::matvec_uncached` (same summation order).
    pub fn matvec(&mut self, matrix: &PackedTernaryMatrix, x: &[f32]) -> Option<Vec<f32>> {
        if x.len() != matrix.cols {
            return None;
        }
        let mut y = vec![0.0f32; matrix.rows];
        let tile_count = matrix.rows.div_ceil(self.tile_rows);
        for tile_index in 0..tile_count {
            let row_start = tile_index * self.tile_rows;
            let tile = self.tile(matrix, tile_index).to_vec();
            let rows_in_tile = tile.len() / matrix.cols.max(1);
            for r in 0..rows_in_tile {
                let codes = &tile[r * matrix.cols..(r + 1) * matrix.cols];
                let mut acc = 0.0f32;
                for (code, v) in codes.iter().zip(x) {
                    if *code != 0 {
                        acc += *code as f32 * v;
                    }
                }
                y[row_start + r] = acc * matrix.scale;
            }
        }
        Some(y)
    }
}

// ================= kernel fusion =================

/// Unfused reference: materialise L2-normalised input, matvec,
/// materialise pre-activations, tanh.
pub fn unfused_norm_matvec_tanh(matrix: &PackedTernaryMatrix, x: &[f32]) -> Option<Vec<f32>> {
    if x.len() != matrix.cols {
        return None;
    }
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    let normalized: Vec<f32> = x.iter().map(|v| v / norm).collect();
    let pre = matrix.matvec_uncached(&normalized)?;
    Some(pre.iter().map(|v| v.tanh()).collect())
}

/// Fused norm + ternary matvec + tanh: one scalar pass, no
/// intermediate buffers. The norm folds into a single scalar applied
/// per row (`scale / ||x||`), so the inner loop is the same
/// add/subtract pattern as the plain matvec.
pub fn fused_norm_matvec_tanh(matrix: &PackedTernaryMatrix, x: &[f32]) -> Option<Vec<f32>> {
    if x.len() != matrix.cols {
        return None;
    }
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    let factor = matrix.scale / norm;
    let mut y = vec![0.0f32; matrix.rows];
    for (row, out) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for col in 0..matrix.cols {
            let code = matrix.code_at(row, col);
            if code != 0 {
                acc += code as f32 * x[col];
            }
        }
        *out = (acc * factor).tanh();
    }
    Some(y)
}

#[derive(Clone, Copy, Debug)]
pub struct FusionReport {
    pub rows: usize,
    pub cols: usize,
    pub iterations: usize,
    pub fused_us_per_iter: f64,
    pub unfused_us_per_iter: f64,
    /// unfused / fused; <= 1.0 means fusion did not help here.
    pub speedup: f64,
}

impl FusionReport {
    pub fn summary(&self) -> String {
        format!(
            "fusion {}x{} iters={} fused={:.1}us unfused={:.1}us speedup={:.2}x{}",
            self.rows,
            self.cols,
            self.iterations,
            self.fused_us_per_iter,
            self.unfused_us_per_iter,
            self.speedup,
            if self.speedup <= 1.0 {
                " (no speedup measured)"
            } else {
                ""
            }
        )
    }
}

/// Time fused vs unfused on the same matrix/input. Honest numbers:
/// whatever the clock says is what the report carries.
pub fn measure_fusion(matrix: &PackedTernaryMatrix, x: &[f32], iterations: usize) -> FusionReport {
    let iterations = iterations.max(1);
    let mut sink = 0.0f32;
    for _ in 0..3 {
        if let Some(y) = fused_norm_matvec_tanh(matrix, x) {
            sink += y[0];
        }
        if let Some(y) = unfused_norm_matvec_tanh(matrix, x) {
            sink += y[0];
        }
    }
    let t0 = Instant::now();
    for _ in 0..iterations {
        if let Some(y) = fused_norm_matvec_tanh(matrix, x) {
            sink += std::hint::black_box(y[0]);
        }
    }
    let fused_us = t0.elapsed().as_micros() as f64 / iterations as f64;
    let t0 = Instant::now();
    for _ in 0..iterations {
        if let Some(y) = unfused_norm_matvec_tanh(matrix, x) {
            sink += std::hint::black_box(y[0]);
        }
    }
    let unfused_us = t0.elapsed().as_micros() as f64 / iterations as f64;
    std::hint::black_box(sink);
    FusionReport {
        rows: matrix.rows,
        cols: matrix.cols,
        iterations,
        fused_us_per_iter: fused_us,
        unfused_us_per_iter: unfused_us,
        speedup: if fused_us > 0.0 {
            unfused_us / fused_us
        } else {
            0.0
        },
    }
}

// ================= GPU dispatch with CPU fallback =================

/// Dequantisation bound for the GPU path: at most this many matrix
/// elements (16 MiB of transient f32 weights) — larger matvecs stay
/// on the packed CPU path to protect low-RAM devices.
pub const MAX_GPU_ELEMENTS: usize = 4_194_304;

#[derive(Clone, Debug)]
pub struct DispatchOutcome {
    pub y: Vec<f32>,
    /// "gpu" or "cpu".
    pub backend: &'static str,
    /// Why the CPU path was taken, when it was.
    pub fallback_reason: Option<String>,
}

/// Reasoning-matvec dispatch: existing wgpu dense infrastructure when
/// a probe finds an adapter, scalar CPU always available. Backend is
/// labelled per call; GPU execution is unvalidated wherever no GPU
/// was present to run it.
pub struct ReasoningMatvecDispatch {
    pub gpu_info: GpuInfo,
    pub prefer_gpu: bool,
    pub gpu_attempts: u64,
    pub gpu_successes: u64,
    pub cpu_fallbacks: u64,
}

impl ReasoningMatvecDispatch {
    /// Probe the GPU once (existing `gpu::probe`) and prefer it.
    pub fn new() -> Self {
        ReasoningMatvecDispatch {
            gpu_info: crate::gpu::probe(),
            prefer_gpu: true,
            gpu_attempts: 0,
            gpu_successes: 0,
            cpu_fallbacks: 0,
        }
    }

    /// CPU-only dispatch (no probe): the N4000 / no-GPU path.
    pub fn cpu_only() -> Self {
        ReasoningMatvecDispatch {
            gpu_info: GpuInfo::unavailable("CPU-only dispatch requested"),
            prefer_gpu: false,
            gpu_attempts: 0,
            gpu_successes: 0,
            cpu_fallbacks: 0,
        }
    }

    /// Dispatch with caller-supplied capability info (testable
    /// fallback without depending on the host's adapters).
    pub fn with_info(gpu_info: GpuInfo, prefer_gpu: bool) -> Self {
        ReasoningMatvecDispatch {
            gpu_info,
            prefer_gpu,
            gpu_attempts: 0,
            gpu_successes: 0,
            cpu_fallbacks: 0,
        }
    }

    /// A wgpu adapter with device_type Cpu is a software/CPU
    /// adapter, not a GPU, whatever `available` says.
    fn is_software_adapter(&self) -> bool {
        self.gpu_info
            .device_type
            .trim()
            .eq_ignore_ascii_case("cpu")
    }

    pub fn capability_summary(&self) -> String {
        let adapter = if self.is_software_adapter() {
            format!(
                "cpu/software adapter: {} ({}, {}) — not a GPU",
                self.gpu_info.name, self.gpu_info.backend, self.gpu_info.device_type
            )
        } else {
            self.gpu_info.summary()
        };
        format!(
            "{}; prefer_gpu={} gpu_attempts={} gpu_successes={} cpu_fallbacks={}",
            adapter,
            self.prefer_gpu,
            self.gpu_attempts,
            self.gpu_successes,
            self.cpu_fallbacks
        )
    }

    fn cpu(
        &mut self,
        matrix: &PackedTernaryMatrix,
        x: &[f32],
        reason: String,
    ) -> Option<DispatchOutcome> {
        let y = matrix.matvec_uncached(x)?;
        self.cpu_fallbacks += 1;
        Some(DispatchOutcome {
            y,
            backend: "cpu",
            fallback_reason: Some(reason),
        })
    }

    /// Matvec with GPU attempt + labelled CPU fallback.
    /// `None` only on input-length mismatch.
    pub fn matvec(&mut self, matrix: &PackedTernaryMatrix, x: &[f32]) -> Option<DispatchOutcome> {
        if x.len() != matrix.cols {
            return None;
        }
        if !self.prefer_gpu {
            return self.cpu(matrix, x, "GPU not preferred (CPU dispatch)".into());
        }
        if !self.gpu_info.available {
            let reason = format!("no GPU adapter: {}", self.gpu_info.summary());
            return self.cpu(matrix, x, reason);
        }
        if self.is_software_adapter() {
            return self.cpu(
                matrix,
                x,
                format!(
                    "cpu/software adapter (device_type={}) is not a GPU; CPU dispatch",
                    self.gpu_info.device_type
                ),
            );
        }
        if matrix.rows.saturating_mul(matrix.cols) > MAX_GPU_ELEMENTS {
            return self.cpu(
                matrix,
                x,
                format!(
                    "matrix {}x{} exceeds GPU dequantisation bound {MAX_GPU_ELEMENTS} elements",
                    matrix.rows, matrix.cols
                ),
            );
        }
        self.gpu_attempts += 1;
        let weights = matrix.dequantized_weights();
        let bias = vec![0.0f32; matrix.rows];
        match crate::gpu::try_dense_forward_cached(matrix.rows, matrix.cols, &weights, &bias, x) {
            Ok(y) => match validate_gpu_result(y, matrix.rows) {
                Ok(y) => {
                    self.gpu_successes += 1;
                    Some(DispatchOutcome {
                        y,
                        backend: "gpu",
                        fallback_reason: None,
                    })
                }
                Err(reason) => self.cpu(matrix, x, reason),
            },
            Err(e) => self.cpu(matrix, x, format!("GPU dispatch failed: {e}")),
        }
    }
}

/// A GPU result is usable only at the exact length with every
/// value finite; NaN/inf output falls back to CPU, never ships
/// labelled "gpu".
fn validate_gpu_result(y: Vec<f32>, rows: usize) -> Result<Vec<f32>, String> {
    if y.len() != rows {
        return Err("GPU returned wrong-length result".into());
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err("GPU returned non-finite result".into());
    }
    Ok(y)
}

/// Capability probe passthrough (existing wgpu infrastructure).
pub fn probe_capability() -> GpuInfo {
    crate::gpu::probe()
}

// ================= preset latency harness =================

pub const ALL_PRESETS: [ReasoningPreset; 4] = [
    ReasoningPreset::Off,
    ReasoningPreset::OneB,
    ReasoningPreset::FourB,
    ReasoningPreset::NineB,
];

#[derive(Clone, Debug)]
pub struct PresetLatency {
    pub preset: &'static str,
    pub config_name: &'static str,
    pub dim: usize,
    pub blocks: usize,
    pub pass_cap: usize,
    pub passes_executed: usize,
    pub repeats: usize,
    pub ms_per_run: f64,
    pub ms_per_pass: f64,
    pub resident_bytes: usize,
    pub parameter_count: usize,
    pub halt_reason: String,
}

impl PresetLatency {
    pub fn summary(&self) -> String {
        format!(
            "preset={} config={} d={} blocks={} passes={}/{} repeats={} ms/run={:.3} ms/pass={:.3} resident={}B params={} halt={}",
            self.preset,
            self.config_name,
            self.dim,
            self.blocks,
            self.passes_executed,
            self.pass_cap,
            self.repeats,
            self.ms_per_run,
            self.ms_per_pass,
            self.resident_bytes,
            self.parameter_count,
            self.halt_reason
        )
    }
}

fn anchor(dim: usize) -> Vec<f32> {
    let mut a: Vec<f32> = (0..dim)
        .map(|i| ((i as f32) * 0.37).sin() * 0.5 + ((i as f32) * 0.11).cos() * 0.5)
        .collect();
    let norm = a.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for v in a.iter_mut() {
        *v /= norm;
    }
    a
}

fn config_name(config: &ReasoningConfig) -> &'static str {
    if config.dim == ReasoningConfig::full().dim && config.blocks == ReasoningConfig::full().blocks
    {
        "full"
    } else if config.dim == ReasoningConfig::tiny().dim
        && config.blocks == ReasoningConfig::tiny().blocks
    {
        "tiny"
    } else {
        "custom"
    }
}

/// Measure one preset on an existing core. Repeats clamp to 1..=8 so
/// a caller cannot accidentally turn the harness into a benchmark run.
pub fn measure_preset(
    core: &ReasoningCore,
    preset: ReasoningPreset,
    repeats: usize,
) -> PresetLatency {
    let repeats = repeats.clamp(1, 8);
    let anchor = anchor(core.config.dim);
    // Time exactly the requested repeats (no hidden warmup runs).
    let t0 = Instant::now();
    let mut passes = 0usize;
    let mut halt_reason = String::new();
    for _ in 0..repeats {
        let out = core.reason(&anchor, preset, None, &[]);
        passes = out.report.passes_executed;
        halt_reason = out.report.halt_reason.clone();
        std::hint::black_box(out.score);
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    PresetLatency {
        preset: preset.label(),
        config_name: config_name(&core.config),
        dim: core.config.dim,
        blocks: core.config.blocks,
        pass_cap: preset.pass_cap(),
        passes_executed: passes,
        repeats,
        ms_per_run: total_ms / repeats as f64,
        ms_per_pass: if passes > 0 {
            total_ms / (passes * repeats) as f64
        } else {
            0.0
        },
        resident_bytes: core.resident_bytes(),
        parameter_count: core.parameter_count(),
        halt_reason,
    }
}

/// Measure every preset (Off/1B/4B/9B) on an existing core.
pub fn measure_all_presets(core: &ReasoningCore, repeats: usize) -> Vec<PresetLatency> {
    ALL_PRESETS
        .iter()
        .map(|p| measure_preset(core, *p, repeats))
        .collect()
}

/// Tiny config (d=64, 2 blocks) at every preset — cheap enough for
/// tests and GUI refresh.
pub fn measure_tiny_presets(repeats: usize) -> Vec<PresetLatency> {
    let core = ReasoningCore::new(ReasoningConfig::tiny());
    measure_all_presets(&core, repeats)
}

/// Presets whose pass cap fits a bound (pure selection, no core
/// construction): cap 1 -> [Off], 10 -> [Off, 1B], 90 -> all.
pub fn presets_within_pass_cap(max_pass_cap: usize) -> Vec<ReasoningPreset> {
    ALL_PRESETS
        .iter()
        .copied()
        .filter(|p| p.pass_cap() <= max_pass_cap)
        .collect()
}

#[derive(Clone, Debug)]
pub struct FullBoundedReport {
    pub measured: Vec<PresetLatency>,
    /// Preset labels skipped by the pass-cap bound.
    pub skipped: Vec<&'static str>,
    /// Actual resident bytes when the full core was constructed.
    pub resident_bytes: Option<usize>,
    pub parameter_count: usize,
    pub packed_bytes: usize,
    pub q8_bytes: usize,
}

/// Full config (d=768) measured only for presets within
/// `max_pass_cap` passes, `repeats` each. With `max_pass_cap < 1`
/// the full core is not even constructed (parameter/packed sizes are
/// arithmetic) — this is the bounded path tests use. A caller that
/// wants real full-config numbers passes e.g. cap 1 (Off) or 10
/// (Off+1B) explicitly.
pub fn measure_full_presets_bounded(max_pass_cap: usize, repeats: usize) -> FullBoundedReport {
    let config = ReasoningConfig::full();
    let within = presets_within_pass_cap(max_pass_cap);
    let skipped: Vec<&'static str> = ALL_PRESETS
        .iter()
        .filter(|p| !within.contains(p))
        .map(|p| p.label())
        .collect();
    let (measured, resident_bytes) = if within.is_empty() {
        (Vec::new(), None)
    } else {
        let core = ReasoningCore::new(config);
        let resident = core.resident_bytes();
        let measured = within
            .iter()
            .map(|p| measure_preset(&core, *p, repeats))
            .collect();
        (measured, Some(resident))
    };
    FullBoundedReport {
        measured,
        skipped,
        resident_bytes,
        parameter_count: config.parameter_count(),
        packed_bytes: config.packed_bytes(),
        q8_bytes: config.q8_bytes(),
    }
}

#[derive(Clone, Debug)]
pub struct LatencyReport {
    pub tiny: Vec<PresetLatency>,
    pub full: FullBoundedReport,
}

impl LatencyReport {
    pub fn summary(&self) -> String {
        let mut lines: Vec<String> = self.tiny.iter().map(|p| p.summary()).collect();
        lines.extend(self.full.measured.iter().map(|p| p.summary()));
        lines.push(format!(
            "full config: params={} packed={}B q8={}B resident={} skipped_presets={:?}",
            self.full.parameter_count,
            self.full.packed_bytes,
            self.full.q8_bytes,
            self.full
                .resident_bytes
                .map(|b| b.to_string())
                .unwrap_or_else(|| "not constructed (bounded)".into()),
            self.full.skipped
        ));
        lines.join("\n")
    }
}

/// Combined harness: tiny at every preset + full within the pass cap.
pub fn latency_report(
    tiny_repeats: usize,
    full_max_pass_cap: usize,
    full_repeats: usize,
) -> LatencyReport {
    LatencyReport {
        tiny: measure_tiny_presets(tiny_repeats),
        full: measure_full_presets_bounded(full_max_pass_cap, full_repeats),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_x(cols: usize) -> Vec<f32> {
        (0..cols).map(|i| ((i as f32) * 0.31).sin()).collect()
    }

    #[test]
    fn packed_ternary_roundtrip_and_known_matvec() {
        let codes = [1i8, 0, -1, 1, -1, -1, 0, 0];
        let m = PackedTernaryMatrix::from_codes(2, 4, &codes, 0.5).unwrap();
        for (i, c) in codes.iter().enumerate() {
            assert_eq!(m.code_at(i / 4, i % 4), *c);
        }
        let y = m.matvec_uncached(&[2.0, 3.0, 4.0, 5.0]).unwrap();
        // row0: (2 - 4 + 5) * 0.5 = 1.5 ; row1: (-2 - 3) * 0.5 = -2.5
        assert_eq!(y, vec![1.5, -2.5]);
        assert!(m.matvec_uncached(&[1.0]).is_none());
        assert!(PackedTernaryMatrix::from_codes(1, 2, &[2, 0], 1.0).is_none());
        // Packed size: 8 codes = 2 bytes + struct.
        assert_eq!(
            m.resident_bytes(),
            std::mem::size_of::<PackedTernaryMatrix>() + 2
        );
    }

    #[test]
    fn tile_cache_correctness_hits_and_bound() {
        let m = PackedTernaryMatrix::deterministic(70, 37, 0x7e57);
        let x = sample_x(37);
        let reference = m.matvec_uncached(&x).unwrap();

        // Capacity >= tile count (ceil(70/16)=5): second run all hits.
        let mut cache = TileCache::new(8, 16);
        let y1 = cache.matvec(&m, &x).unwrap();
        let y2 = cache.matvec(&m, &x).unwrap();
        assert_eq!(y1, reference, "cached == uncached bit-exact");
        assert_eq!(y2, reference);
        let stats = cache.stats();
        assert_eq!(stats.misses, 5);
        assert_eq!(stats.hits, 5);
        assert!((stats.hit_rate - 0.5).abs() < 1e-9);
        assert!(stats.entries <= stats.capacity_tiles);
        eprintln!(
            "tile cache: hits={} misses={} hit_rate={:.2} resident={}B",
            stats.hits, stats.misses, stats.hit_rate, stats.resident_bytes
        );

        // Tight bound: entries never exceed capacity, evictions occur,
        // results stay correct under thrash.
        let mut tight = TileCache::new(2, 16);
        for _ in 0..3 {
            assert_eq!(tight.matvec(&m, &x).unwrap(), reference);
            assert!(tight.stats().entries <= 2);
        }
        assert!(tight.stats().evictions > 0);

        // A different matrix never gets this matrix's tiles.
        let other = PackedTernaryMatrix::deterministic(70, 37, 0xbeef);
        let y_other = cache.matvec(&other, &x).unwrap();
        assert_eq!(y_other, other.matvec_uncached(&x).unwrap());
    }

    #[test]
    fn fusion_correctness_vs_unfused() {
        let m = PackedTernaryMatrix::deterministic(96, 128, 0xf00d);
        let x = sample_x(128);
        let fused = fused_norm_matvec_tanh(&m, &x).unwrap();
        let unfused = unfused_norm_matvec_tanh(&m, &x).unwrap();
        let max_err = fused
            .iter()
            .zip(&unfused)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "max fusion error {max_err}");
        // Norm folding: scaling the input does not change the output.
        let scaled: Vec<f32> = x.iter().map(|v| v * 7.0).collect();
        let fused_scaled = fused_norm_matvec_tanh(&m, &scaled).unwrap();
        let scale_err = fused
            .iter()
            .zip(&fused_scaled)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(scale_err < 1e-5, "scale invariance error {scale_err}");
        assert!(fused_norm_matvec_tanh(&m, &[1.0]).is_none());
    }

    #[test]
    fn fusion_measurement_report_is_honest() {
        let m = PackedTernaryMatrix::deterministic(256, 256, 0x1234);
        let x = sample_x(256);
        let report = measure_fusion(&m, &x, 50);
        eprintln!("{}", report.summary());
        assert!(report.fused_us_per_iter > 0.0);
        assert!(report.unfused_us_per_iter > 0.0);
        assert!(report.speedup > 0.0);
        // Summary labels a non-speedup instead of hiding it.
        if report.speedup <= 1.0 {
            assert!(report.summary().contains("no speedup"));
        }
    }

    #[test]
    fn preset_harness_tiny_all_presets_and_full_bounded() {
        let report = latency_report(1, 0, 1);
        eprintln!("\n{}", report.summary());
        assert_eq!(report.tiny.len(), 4);
        let labels: Vec<&str> = report.tiny.iter().map(|p| p.preset).collect();
        assert_eq!(labels, vec!["off", "1b", "4b", "9b"]);
        for p in &report.tiny {
            assert_eq!(p.config_name, "tiny");
            assert!(p.passes_executed >= 1 && p.passes_executed <= p.pass_cap);
            assert!(p.ms_per_run >= 0.0 && p.ms_per_pass >= 0.0);
            assert!(p.resident_bytes > 0);
            assert!(p.summary().contains("ms/pass="));
        }
        // Full config bounded out of the test: not constructed, sizes
        // are arithmetic, every preset reported skipped.
        assert!(report.full.measured.is_empty());
        assert_eq!(report.full.skipped, vec!["off", "1b", "4b", "9b"]);
        assert!(report.full.resident_bytes.is_none());
        assert!(report.full.parameter_count > 100_000_000);
        assert_eq!(
            report.full.parameter_count,
            ReasoningConfig::full().parameter_count()
        );
        // Selection logic for bounded full measurement.
        assert_eq!(presets_within_pass_cap(1), vec![ReasoningPreset::Off]);
        assert_eq!(
            presets_within_pass_cap(10),
            vec![ReasoningPreset::Off, ReasoningPreset::OneB]
        );
        assert_eq!(presets_within_pass_cap(90).len(), 4);
        assert!(presets_within_pass_cap(0).is_empty());
    }

    #[test]
    fn gpu_dispatch_fallback_without_gpu() {
        let m = PackedTernaryMatrix::deterministic(64, 64, 0xabcd);
        let x = sample_x(64);
        let reference = m.matvec_uncached(&x).unwrap();

        // Forced CPU-only: fallback path taken, labelled, exact.
        let mut cpu = ReasoningMatvecDispatch::cpu_only();
        let out = cpu.matvec(&m, &x).unwrap();
        assert_eq!(out.backend, "cpu");
        assert_eq!(out.y, reference);
        assert!(out.fallback_reason.is_some());
        assert_eq!(cpu.cpu_fallbacks, 1);
        assert_eq!(cpu.gpu_attempts, 0);

        // Prefer-GPU but probe says unavailable: same fallback.
        let mut no_gpu =
            ReasoningMatvecDispatch::with_info(GpuInfo::unavailable("no adapter in test"), true);
        let out = no_gpu.matvec(&m, &x).unwrap();
        assert_eq!(out.backend, "cpu");
        assert_eq!(out.y, reference);
        assert!(out.fallback_reason.unwrap().contains("no GPU adapter"));

        // Real capability probe never panics; whatever it finds, the
        // dispatch result must match the CPU reference. On a host
        // with a GPU this exercises the wgpu path; without one it
        // must report the fallback. GPU is unvalidated where absent.
        let info = probe_capability();
        eprintln!("gpu probe: {}", info.summary());
        let mut dispatch = ReasoningMatvecDispatch::with_info(info.clone(), true);
        let out = dispatch.matvec(&m, &x).unwrap();
        eprintln!(
            "dispatch backend={} reason={:?} capability: {}",
            out.backend,
            out.fallback_reason,
            dispatch.capability_summary()
        );
        if info.available {
            assert_eq!(out.y.len(), reference.len());
            let max_err = out
                .y
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "gpu vs cpu max err {max_err}");
        } else {
            assert_eq!(out.backend, "cpu");
            assert_eq!(out.y, reference);
        }
        assert!(dispatch.matvec(&m, &[1.0]).is_none());
    }
    #[test]
    fn cpu_adapter_labeled_software_not_gpu() {
        let m = PackedTernaryMatrix::deterministic(16, 16, 0x1234);
        let x = sample_x(16);
        let reference = m.matvec_uncached(&x).unwrap();
        let info = GpuInfo {
            available: true,
            name: "llvmpipe".into(),
            backend: "Vulkan".into(),
            device_type: "Cpu".into(),
            detail: String::new(),
        };
        let mut dispatch = ReasoningMatvecDispatch::with_info(info, true);
        let out = dispatch.matvec(&m, &x).unwrap();
        assert_eq!(out.backend, "cpu");
        assert_eq!(out.y, reference);
        assert_eq!(dispatch.gpu_attempts, 0);
        assert_eq!(dispatch.gpu_successes, 0);
        let reason = out.fallback_reason.unwrap();
        assert!(reason.contains("cpu/software"), "reason={reason}");
        let summary = dispatch.capability_summary();
        assert!(summary.contains("cpu/software"), "summary={summary}");
        assert!(!summary.starts_with("GPU:"), "summary={summary}");
    }

    #[test]
    fn gpu_result_finite_check() {
        assert!(validate_gpu_result(vec![1.0, -2.0], 2).is_ok());
        assert!(validate_gpu_result(vec![1.0], 2).is_err());
        assert!(validate_gpu_result(vec![1.0, f32::NAN], 2).is_err());
        assert!(validate_gpu_result(vec![f32::INFINITY, 0.0], 2).is_err());
        assert!(validate_gpu_result(vec![f32::NEG_INFINITY, 0.0], 2).is_err());
    }

}
