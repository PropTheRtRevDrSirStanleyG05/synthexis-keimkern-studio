//! Grouped-scale seeded codec (G128 experiment, Stanley 2026-12-12).
//!
//! Current v2 quality preset spends 8 scale bits per 16-weight block
//! (0.5 bpw of the 3.0 bpw budget). Grouping shares one scale over
//! G weights (G=128: f16 scale = 0.125 bpw), reinvesting the saved
//! bits in basis dimension k and/or candidate search depth at fixed
//! total bpw. Optional per-group zero-point (group mean, f16).
//!
//! Standalone (basis math replicated from keimkern.rs so this file
//! tests with `rustc --test src/seedify_g128.rs` while parallel rounds
//! edit lib.rs/seedify.rs). Same basis/candidate definition as v2:
//! candidate index is the seed, trit basis, least-squares alpha,
//! integer coordinate-descent refinement.

pub fn mix64(mut v: u64) -> u64 {
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    v ^ (v >> 31)
}
fn basis_block(seed: u64, k: usize, row: usize, block: usize) -> u64 {
    let mut x = seed
        ^ (k as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
        ^ (row as u64).wrapping_mul(0xa076_1d64_78bd_642f)
        ^ (block as u64).wrapping_mul(0xe703_7ed1_a0b4_28db);
    x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 32;
    x
}
fn trit(bits: u64) -> f32 {
    match bits & 3 {
        0 => -1.0,
        2 => 1.0,
        _ => 0.0,
    }
}
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 112;
    let frac = bits & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = frac | 0x80_0000;
        let shift = (14 - exp) as u32;
        let mut h = (m >> shift) as u16;
        if (m >> (shift - 1)) & 1 == 1 {
            h += 1;
        }
        return sign | h;
    }
    sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32 & 0x8000) << 16) as i32;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x3ff) as u32;
    let bits: u32 = if exp == 0 {
        if frac == 0 {
            sign as u32
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign as u32) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign as u32) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign as u32) | (((exp as i32 - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}
fn scale_to_code8(scale: f32) -> (u8, f32) {
    if !(scale > 0.0) || !scale.is_finite() {
        return (0, 0.0);
    }
    let code = ((scale.log2() * 8.0).ceil() as i32 + 128).clamp(1, 255) as u8;
    (code, ((code as f32 - 128.0) / 8.0).exp2())
}
fn code8_to_scale(code: u8) -> f32 {
    if code == 0 {
        0.0
    } else {
        ((code as f32 - 128.0) / 8.0).exp2()
    }
}

/// Batched candidate screening: for `batch` blocks (w = batch*block,
/// btw_all = batch*k*cand, zeroed here), btw_all[(b*k+kk)*cand+c] =
/// sum_i basis_t[(kk*block+i)*cand+c] * w[b*block+i]. Sharing each
/// basis load across the batch is the main CPU win (screening was
/// cache-bound streaming basis_t per block); AVX-512/AVX2+FMA kernels
/// are runtime-detected, scalar batched fallback is portable
/// (NEON autovectorizes the same loop on aarch64).
pub fn screen_batch(
    basis_t: &[f32],
    k: usize,
    block: usize,
    cand: usize,
    w: &[f32],
    btw_all: &mut [f32],
    batch: usize,
) {
    for v in btw_all[..batch * k * cand].iter_mut() {
        *v = 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if batch > 1 && cand % 16 == 0 && k <= 16 && is_x86_feature_detected!("avx512f") {
            unsafe {
                screen_batch_avx512_tiled(basis_t, k, block, cand, w, btw_all, batch);
            }
            return;
        }
        if batch > 1 && cand % 16 == 0 && is_x86_feature_detected!("avx512f") {
            unsafe {
                screen_batch_avx512(basis_t, k, block, cand, w, btw_all, batch);
            }
            return;
        }
        if batch > 1
            && cand % 8 == 0
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            unsafe {
                screen_batch_avx2(basis_t, k, block, cand, w, btw_all, batch);
            }
            return;
        }
    }
    for kk in 0..k {
        for i in 0..block {
            let src = &basis_t[(kk * block + i) * cand..(kk * block + i + 1) * cand];
            for b in 0..batch {
                let wi = w[b * block + i];
                if wi == 0.0 {
                    continue;
                }
                let dst = &mut btw_all[(b * k + kk) * cand..(b * k + kk + 1) * cand];
                for c in 0..cand {
                    dst[c] += src[c] * wi;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn screen_batch_avx2(
    basis_t: &[f32],
    k: usize,
    block: usize,
    cand: usize,
    w: &[f32],
    btw_all: &mut [f32],
    batch: usize,
) {
    use std::arch::x86_64::*;
    for kk in 0..k {
        for i in 0..block {
            let srcp = basis_t.as_ptr().add((kk * block + i) * cand);
            let mut wis = [_mm256_setzero_ps(); 8];
            for (b, wi) in wis.iter_mut().enumerate().take(batch.min(8)) {
                *wi = _mm256_set1_ps(*w.get_unchecked(b * block + i));
            }
            for c in (0..cand).step_by(8) {
                let sv = _mm256_loadu_ps(srcp.add(c));
                for b in 0..batch.min(8) {
                    let dp = btw_all.as_mut_ptr().add((b * k + kk) * cand + c);
                    let dv = _mm256_loadu_ps(dp);
                    _mm256_storeu_ps(dp, _mm256_fmadd_ps(sv, wis[b], dv));
                }
            }
        }
    }
    if batch > 8 {
        // Rare tail: recurse scalar-batched on the remainder.
        let (w2, btw2) = (w, btw_all);
        screen_batch_scalar_tail(basis_t, k, block, cand, w2, btw2, batch);
    }
}

/// Register-tiled AVX-512 screening: candidate tile of 16 x batch 4 x
/// k<=8 accumulators live in zmm registers, eliminating btw memory
/// traffic (the previous kernel re-read/wrote btw per (k,i) step).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn screen_batch_avx512_tiled(
    basis_t: &[f32],
    k: usize,
    block: usize,
    cand: usize,
    w: &[f32],
    btw_all: &mut [f32],
    batch: usize,
) {
    use std::arch::x86_64::*;
    let mut b0 = 0;
    while b0 < batch {
        let nb = (32 / k.max(1)).clamp(1, 4).min(batch - b0);
        for c0 in (0..cand).step_by(16) {
            let mut acc = [[_mm512_setzero_ps(); 16]; 4];
            for kk in 0..k {
                for i in 0..block {
                    let sv = _mm512_loadu_ps(basis_t.as_ptr().add((kk * block + i) * cand + c0));
                    for bb in 0..nb {
                        let wi = _mm512_set1_ps(*w.get_unchecked((b0 + bb) * block + i));
                        acc[bb][kk] = _mm512_fmadd_ps(sv, wi, acc[bb][kk]);
                    }
                }
            }
            for bb in 0..nb {
                for kk in 0..k {
                    _mm512_storeu_ps(
                        btw_all.as_mut_ptr().add(((b0 + bb) * k + kk) * cand + c0),
                        acc[bb][kk],
                    );
                }
            }
        }
        b0 += nb;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn screen_batch_avx512(
    basis_t: &[f32],
    k: usize,
    block: usize,
    cand: usize,
    w: &[f32],
    btw_all: &mut [f32],
    batch: usize,
) {
    use std::arch::x86_64::*;
    for kk in 0..k {
        for i in 0..block {
            let srcp = basis_t.as_ptr().add((kk * block + i) * cand);
            let mut wis = [_mm512_setzero_ps(); 8];
            for (b, wi) in wis.iter_mut().enumerate().take(batch.min(8)) {
                *wi = _mm512_set1_ps(*w.get_unchecked(b * block + i));
            }
            for c in (0..cand).step_by(16) {
                let sv = _mm512_loadu_ps(srcp.add(c));
                for b in 0..batch.min(8) {
                    let dp = btw_all.as_mut_ptr().add((b * k + kk) * cand + c);
                    let dv = _mm512_loadu_ps(dp);
                    _mm512_storeu_ps(dp, _mm512_fmadd_ps(sv, wis[b], dv));
                }
            }
        }
    }
    if batch > 8 {
        screen_batch_scalar_tail(basis_t, k, block, cand, w, btw_all, batch);
    }
}

/// Blocks 8..batch of an already-zeroed btw_all (SIMD kernels cap at 8).
#[cfg(target_arch = "x86_64")]
fn screen_batch_scalar_tail(
    basis_t: &[f32],
    k: usize,
    block: usize,
    cand: usize,
    w: &[f32],
    btw_all: &mut [f32],
    batch: usize,
) {
    for kk in 0..k {
        for i in 0..block {
            let src = &basis_t[(kk * block + i) * cand..(kk * block + i + 1) * cand];
            for b in 8..batch {
                let wi = w[b * block + i];
                if wi == 0.0 {
                    continue;
                }
                let dst = &mut btw_all[(b * k + kk) * cand..(b * k + kk + 1) * cand];
                for c in 0..cand {
                    dst[c] += src[c] * wi;
                }
            }
        }
    }
}

/// Fused-energy AVX-512 screening (host fast path, runtime-detected;
/// general fallback is screen_batch + scalar energy in finish_block).
/// Computes energy_all[b*cand+c] = sum_k btw[k,c]^2 / gdiag[k,c]
/// directly from register accumulators, never materializing btw
/// (k*cand f32 per block written + re-read). Const-generic K/KC/TILES
/// so accumulators stay in zmm registers: the previous runtime-indexed
/// acc[bb][kk] array spills to stack. NB=4 blocks share each basis
/// load; TILES=2 candidate tiles share each w broadcast. btw for the
/// top candidates is recomputed exactly in finish (top_n*k*block MAC,
/// negligible). Energy accumulation order (kk ascending, FMA) matches
/// the scalar path to last-ulp; candidate flips only on near-ties.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn screen_energy_avx512<const K: usize, const KC: usize>(
    basis_t: &[f32],
    inv_gdiag_t: &[f32],
    cand: usize,
    w: &[f32],
    energy_all: &mut [f32],
    batch: usize,
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(K % KC, 0);
    debug_assert_eq!(cand % 32, 0);
    let mut b0 = 0;
    while b0 < batch {
        let nb = (batch - b0).min(4);
        for c0 in (0..cand).step_by(32) {
            let mut energy = [[_mm512_setzero_ps(); 2]; 4];
            let mut chunk = 0;
            while chunk < K {
                let mut acc = [[[_mm512_setzero_ps(); 2]; KC]; 4];
                for kci in 0..KC {
                    let kk = chunk + kci;
                    for i in 0..16 {
                        let s0 = _mm512_loadu_ps(basis_t.as_ptr().add((kk * 16 + i) * cand + c0));
                        let s1 =
                            _mm512_loadu_ps(basis_t.as_ptr().add((kk * 16 + i) * cand + c0 + 16));
                        for bb in 0..4 {
                            let wi =
                                _mm512_set1_ps(*w.get_unchecked((b0 + bb.min(nb - 1)) * 16 + i));
                            acc[bb][kci][0] = _mm512_fmadd_ps(s0, wi, acc[bb][kci][0]);
                            acc[bb][kci][1] = _mm512_fmadd_ps(s1, wi, acc[bb][kci][1]);
                        }
                    }
                }
                for kci in 0..KC {
                    let kk = chunk + kci;
                    let inv0 = _mm512_loadu_ps(inv_gdiag_t.as_ptr().add(kk * cand + c0));
                    let inv1 = _mm512_loadu_ps(inv_gdiag_t.as_ptr().add(kk * cand + c0 + 16));
                    for bb in 0..4 {
                        energy[bb][0] = _mm512_fmadd_ps(
                            _mm512_mul_ps(acc[bb][kci][0], acc[bb][kci][0]),
                            inv0,
                            energy[bb][0],
                        );
                        energy[bb][1] = _mm512_fmadd_ps(
                            _mm512_mul_ps(acc[bb][kci][1], acc[bb][kci][1]),
                            inv1,
                            energy[bb][1],
                        );
                    }
                }
                chunk += KC;
            }
            for bb in 0..nb {
                _mm512_storeu_ps(
                    energy_all.as_mut_ptr().add((b0 + bb) * cand + c0),
                    energy[bb][0],
                );
                _mm512_storeu_ps(
                    energy_all.as_mut_ptr().add((b0 + bb) * cand + c0 + 16),
                    energy[bb][1],
                );
            }
        }
        b0 += 4;
    }
}

/// Dispatch fused-energy screening; returns false when no fast path
/// applies (caller falls back to screen_batch + finish_block).
fn screen_energy_fast(
    basis_t: &[f32],
    inv_gdiag_t: &[f32],
    k: usize,
    block: usize,
    cand: usize,
    w: &[f32],
    energy_all: &mut [f32],
    batch: usize,
) -> bool {
    if block != 16 || cand % 32 != 0 || batch == 0 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe {
                match k {
                    8 => screen_energy_avx512::<8, 2>(
                        basis_t,
                        inv_gdiag_t,
                        cand,
                        w,
                        energy_all,
                        batch,
                    ),
                    9 => screen_energy_avx512::<9, 1>(
                        basis_t,
                        inv_gdiag_t,
                        cand,
                        w,
                        energy_all,
                        batch,
                    ),
                    10 => screen_energy_avx512::<10, 2>(
                        basis_t,
                        inv_gdiag_t,
                        cand,
                        w,
                        energy_all,
                        batch,
                    ),
                    12 => screen_energy_avx512::<12, 2>(
                        basis_t,
                        inv_gdiag_t,
                        cand,
                        w,
                        energy_all,
                        batch,
                    ),
                    _ => return false,
                }
            }
            return true;
        }
    }
    let _ = (basis_t, inv_gdiag_t, w, energy_all);
    false
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupedConfig {
    pub block: usize, // weights per seeded block (16)
    pub basis_k: usize,
    pub candidates: usize, // power of two
    pub coeff_bits: usize,
    pub group: usize,      // weights sharing one scale (multiple of block)
    pub scale_bits: usize, // 16 = f16 scale, 8 = log-code scale
    pub zero_point: bool,  // per-group mean, f16
    pub master_seed: u64,
}
impl GroupedConfig {
    pub fn cand_bits(&self) -> usize {
        (usize::BITS - (self.candidates - 1).leading_zeros()) as usize
    }
    /// Honest bits per block including amortized scale (+zero-point).
    pub fn bits_per_block(&self) -> f64 {
        let per_group = self.scale_bits as f64 + if self.zero_point { 16.0 } else { 0.0 };
        self.cand_bits() as f64
            + (self.basis_k * self.coeff_bits) as f64
            + per_group * self.block as f64 / self.group as f64
    }
    pub fn nominal_bpw(&self) -> f64 {
        self.bits_per_block() / self.block as f64
    }
    fn validate(&self) -> Result<(), String> {
        if self.block == 0
            || self.block > 64
            || self.basis_k == 0
            || self.basis_k > self.block
            || self.basis_k > 16
        {
            return Err("g128: bad block/basis_k".into());
        }
        if self.candidates < 2 || !self.candidates.is_power_of_two() || self.candidates > 65536 {
            return Err("g128: candidates power of two in [2,65536]".into());
        }
        if !(2..=8).contains(&self.coeff_bits) {
            return Err("g128: coeff_bits in [2,8]".into());
        }
        if self.group < self.block || self.group % self.block != 0 {
            return Err("g128: group must be a multiple of block".into());
        }
        if self.scale_bits != 8 && self.scale_bits != 16 {
            return Err("g128: scale_bits 8 or 16".into());
        }
        Ok(())
    }
    fn base() -> Self {
        GroupedConfig {
            block: 16,
            basis_k: 8,
            candidates: 256,
            coeff_bits: 4,
            group: 16,
            scale_bits: 8,
            zero_point: false,
            master_seed: 0x5eed_1f1e,
        }
    }
    /// Current v2 quality preset, expressed in grouped terms (G16).
    pub fn baseline_3bpw() -> Self {
        Self::base()
    }
    /// Sweep at fixed 48 bits/block = 3.0 bpw, f16 group scale:
    /// saved scale bits reinvested in k (G64+) and candidates.
    pub fn sweep(group: usize) -> Option<Self> {
        let mut c = Self::base();
        c.group = group;
        c.scale_bits = 16;
        match group {
            32 => {} // 8+32+8
            64 => {
                c.basis_k = 9;
            } // 8+36+4
            128 => {
                c.basis_k = 9;
                c.candidates = 1024;
            } // 10+36+2
            256 => {
                c.basis_k = 9;
                c.candidates = 2048;
            } // 11+36+1
            _ => return None,
        }
        Some(c)
    }
    /// G128 with baseline k/candidates: isolates scale-sharing cost
    /// at 42 bits/block = 2.625 bpw.
    pub fn g128_same_k() -> Self {
        let mut c = Self::base();
        c.group = 128;
        c.scale_bits = 16;
        c
    }
    /// G128 + zero-point (f16 mean), candidates back to 256: 48 b/blk.
    pub fn g128_zero_point() -> Self {
        let mut c = Self::sweep(128).unwrap();
        c.candidates = 256;
        c.zero_point = true;
        c
    }
    /// Recommended preset (measured winner, docs/seedify-g128.md):
    /// G128 f16 group scale, k9, 1024 candidates, 3.0 bpw nominal,
    /// ~2.64 bpw order-0 entropy estimate on SmolLM2-135M sample.
    /// New format option only; v2 .keimseed files are unchanged and
    /// remain readable by the existing v2 path (backward compatible).
    pub fn quality_3bpw_g128() -> Self {
        Self::sweep(128).unwrap()
    }
    /// G128 with 8-bit log scale (1 b/blk), deeper search: 48 b/blk.
    pub fn g128_log_scale() -> Self {
        let mut c = Self::sweep(128).unwrap();
        c.scale_bits = 8;
        c.candidates = 2048;
        c
    }
}

pub struct GroupedBasis {
    cfg: GroupedConfig,
    basis_t: Vec<f32>, // [(k*block+i)*cand + c]
    basis_c: Vec<f32>, // [(c*k+kk)*block + i]
    gram_inv: Vec<f64>,
    gram_inv_t: Vec<f32>, // [c*k*16 + b*16 + a]
    gdiag: Vec<f32>,
    inv_gdiag_t: Vec<f32>, // [k*cand + c]
}
impl GroupedBasis {
    pub fn new(cfg: &GroupedConfig) -> Result<Self, String> {
        cfg.validate()?;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        let mut basis_c = vec![0.0f32; cand * k * block];
        for c in 0..cand {
            let seed = mix64(cfg.master_seed ^ (c as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            for kk in 0..k {
                for i in 0..block {
                    basis_c[(c * k + kk) * block + i] =
                        trit(basis_block(seed, kk, 0, i / 32) >> ((i % 32) * 2));
                }
            }
        }
        let mut basis_t = vec![0.0f32; k * block * cand];
        for c in 0..cand {
            for kk in 0..k {
                for i in 0..block {
                    basis_t[(kk * block + i) * cand + c] = basis_c[(c * k + kk) * block + i];
                }
            }
        }
        let mut gram_inv = vec![0.0f64; cand * k * k];
        let mut gdiag = vec![0.0f32; cand * k];
        for c in 0..cand {
            let mut g = vec![vec![0.0f64; k]; k];
            for a in 0..k {
                for b in 0..k {
                    let mut acc = 0.0f64;
                    for i in 0..block {
                        acc += basis_c[(c * k + a) * block + i] as f64
                            * basis_c[(c * k + b) * block + i] as f64;
                    }
                    g[a][b] = acc;
                }
                gdiag[c * k + a] = g[a][a] as f32;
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
                    return Err("g128: singular gram".into());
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
                    gram_inv[c * k * k + a * k + b] = m[a][k + b];
                }
            }
        }
        let mut inv_gdiag_t = vec![0.0f32; k * cand];
        for c in 0..cand {
            for kk in 0..k {
                inv_gdiag_t[kk * cand + c] = 1.0 / gdiag[c * k + kk].max(1.0);
            }
        }
        let mut gram_inv_t = vec![0.0f32; cand * k * 16];
        for c in 0..cand {
            for a in 0..k {
                for b in 0..k {
                    gram_inv_t[c * k * 16 + b * 16 + a] = gram_inv[c * k * k + a * k + b] as f32;
                }
            }
        }
        Ok(GroupedBasis {
            cfg: *cfg,
            basis_t,
            basis_c,
            gram_inv,
            gram_inv_t,
            gdiag,
            inv_gdiag_t,
        })
    }

    fn alpha_for(&self, btw: &[f32], c: usize, alpha: &mut [f64; 16]) {
        let (k, cand) = (self.cfg.basis_k, self.cfg.candidates);
        for a in 0..k {
            let mut acc = 0.0f64;
            for b in 0..k {
                acc += self.gram_inv[c * k * k + a * k + b] * btw[b * cand + c] as f64;
            }
            alpha[a] = acc;
        }
    }

    /// AVX-512 phase-2 candidate eval (block16): pred + coordinate
    /// descent at fixed group scale + exact MSE. Returns (err, pred).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn eval_candidate_avx512(
        &self,
        c: usize,
        q: &mut [i32; 16],
        scale: f32,
        bw: &[f32],
        qmax: i32,
    ) -> (f32, [f32; 16]) {
        use std::arch::x86_64::*;
        let k = self.cfg.basis_k;
        let wv = _mm512_loadu_ps(bw.as_ptr());
        let mut pred = _mm512_setzero_ps();
        for kk in 0..k {
            if q[kk] != 0 {
                pred = _mm512_fmadd_ps(
                    _mm512_loadu_ps(self.basis_c.as_ptr().add((c * k + kk) * 16)),
                    _mm512_set1_ps(q[kk] as f32 * scale),
                    pred,
                );
            }
        }
        if scale > 0.0 {
            for _ in 0..2 {
                let mut changed = false;
                for kk in 0..k {
                    let bv = _mm512_loadu_ps(self.basis_c.as_ptr().add((c * k + kk) * 16));
                    let resid = _mm512_fmadd_ps(
                        _mm512_set1_ps(q[kk] as f32 * scale),
                        bv,
                        _mm512_sub_ps(wv, pred),
                    );
                    let num = _mm512_reduce_add_ps(_mm512_mul_ps(resid, bv));
                    let den = self.gdiag[c * k + kk];
                    if den < 1e-9 {
                        continue;
                    }
                    let qnew = (num / den / scale)
                        .round()
                        .clamp(-(qmax as f32), qmax as f32) as i32;
                    if qnew != q[kk] {
                        pred = _mm512_fmadd_ps(
                            bv,
                            _mm512_set1_ps((qnew - q[kk]) as f32 * scale),
                            pred,
                        );
                        q[kk] = qnew;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        let diff = _mm512_sub_ps(pred, wv);
        let err = _mm512_reduce_add_ps(_mm512_mul_ps(diff, diff));
        let mut pred_arr = [0.0f32; 16];
        _mm512_storeu_ps(pred_arr.as_mut_ptr(), pred);
        (err, pred_arr)
    }

    /// Encode weights (any length; zero-padded to group). Returns
    /// (packed blob, reconstructed same length, stream symbol histograms
    /// for entropy accounting: candidate/coeff/scale symbol counts).
    pub fn encode(&self, w: &[f32]) -> (Vec<u8>, Vec<f32>, StreamStats) {
        let cfg = &self.cfg;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        let blocks_per_group = cfg.group / block;
        let n_groups = (w.len() + cfg.group - 1) / cfg.group;
        let n_blocks = n_groups * blocks_per_group;
        let qmax = (1i32 << (cfg.coeff_bits - 1)) - 1;
        let mut rec = vec![0.0f32; n_blocks * block];
        let mut stats = StreamStats::default();
        // Packed LSB-first stream: per group [scale][zp?] then per block
        // [candidate][coeffs]. Self-delimiting given cfg + numel.
        let mut bits: Vec<u8> = Vec::new();
        let mut bitpos = 0usize;
        let put = |bits: &mut Vec<u8>, val: u64, n: usize, bitpos: &mut usize| {
            for b in 0..n {
                if *bitpos / 8 >= bits.len() {
                    bits.push(0);
                }
                if (val >> b) & 1 == 1 {
                    bits[*bitpos / 8] |= 1 << (*bitpos % 8);
                }
                *bitpos += 1;
            }
        };
        let mut btw_all = vec![0.0f32; blocks_per_group * k * cand];
        let mut energy = vec![0.0f32; cand];
        // Per-block phase-1 results for the current group.
        struct Cand {
            c: usize,
            alpha: [f64; 16],
        }
        for g in 0..n_groups {
            let gstart = g * cfg.group;
            let mut group_w = vec![0.0f32; cfg.group];
            for i in 0..cfg.group {
                if gstart + i < w.len() {
                    let v = w[gstart + i];
                    group_w[i] = if v.is_finite() { v } else { 0.0 };
                }
            }
            let zp = if cfg.zero_point {
                let valid = (w.len() - gstart).min(cfg.group);
                let mean = group_w[..valid].iter().sum::<f32>() / valid.max(1) as f32;
                let zp = f16_to_f32(f32_to_f16(mean));
                for v in group_w.iter_mut() {
                    *v -= zp;
                }
                zp
            } else {
                0.0
            };
            // Phase 1: per block, top-4 candidates + least-squares alpha.
            let mut per_block: Vec<Vec<Cand>> = Vec::with_capacity(blocks_per_group);
            let mut max_a = 0.0f32;
            // Batched screening over the group's blocks (shared basis
            // loads). Fast path: fused-energy AVX-512, energy_all in
            // the head of btw_all, btw recomputed for top candidates.
            let fast = screen_energy_fast(
                &self.basis_t,
                &self.inv_gdiag_t,
                k,
                block,
                cand,
                &group_w,
                &mut btw_all[..blocks_per_group * cand],
                blocks_per_group,
            );
            if !fast {
                screen_batch(
                    &self.basis_t,
                    k,
                    block,
                    cand,
                    &group_w,
                    &mut btw_all,
                    blocks_per_group,
                );
            }
            for b in 0..blocks_per_group {
                if fast {
                    energy[..cand].copy_from_slice(&btw_all[b * cand..(b + 1) * cand]);
                } else {
                    let btw = &btw_all[b * k * cand..(b + 1) * k * cand];
                    for c in 0..cand {
                        let mut e = 0.0f32;
                        for kk in 0..k {
                            let bv = btw[kk * cand + c];
                            e += bv * bv / self.gdiag[c * k + kk].max(1.0);
                        }
                        energy[c] = e;
                    }
                }
                let top_n = 4usize.min(cand);
                let mut top = [usize::MAX; 4];
                let mut top_e = [f32::NEG_INFINITY; 4];
                for c in 0..cand {
                    let e = energy[c];
                    if e > top_e[top_n - 1] {
                        let mut j = top_n - 1;
                        while j > 0 && top_e[j - 1] < e {
                            top_e[j] = top_e[j - 1];
                            top[j] = top[j - 1];
                            j -= 1;
                        }
                        top_e[j] = e;
                        top[j] = c;
                    }
                }
                let mut cands = Vec::new();
                for &c in &top[..top_n] {
                    if c == usize::MAX {
                        continue;
                    }
                    let mut alpha = [0.0f64; 16];
                    if fast {
                        // Recompute btw for this candidate, alpha via
                        // f32 gram_inv_t (near-tie flips only).
                        let bw = &group_w[b * block..(b + 1) * block];
                        let mut btw_k = [0.0f32; 16];
                        for kk in 0..k {
                            let row =
                                &self.basis_c[(c * k + kk) * block..(c * k + kk) * block + block];
                            let (mut a0, mut a1) = (0.0f32, 0.0f32);
                            for i in (0..block).step_by(2) {
                                a0 += row[i] * bw[i];
                                a1 += row[i + 1] * bw[i + 1];
                            }
                            btw_k[kk] = a0 + a1;
                        }
                        for a in 0..k {
                            let mut acc = 0.0f32;
                            for bb in 0..k {
                                acc += self.gram_inv_t[c * k * 16 + bb * 16 + a] * btw_k[bb];
                            }
                            alpha[a] = acc as f64;
                        }
                    } else {
                        let btw = &btw_all[b * k * cand..(b + 1) * k * cand];
                        self.alpha_for(btw, c, &mut alpha);
                    }
                    cands.push(Cand { c, alpha });
                }
                if let Some(best) = cands.first() {
                    for a in &best.alpha[..k] {
                        max_a = max_a.max(a.abs() as f32);
                    }
                }
                per_block.push(cands);
            }
            // Group scale from the largest best-candidate alpha.
            let raw_scale = max_a / qmax as f32;
            let (scale, scale_val): (f32, u64) = if cfg.scale_bits == 16 {
                let h = f32_to_f16(raw_scale);
                (f16_to_f32(h), h as u64)
            } else {
                let (code, s) = scale_to_code8(raw_scale);
                (s, code as u64)
            };
            put(&mut bits, scale_val, cfg.scale_bits, &mut bitpos);
            stats.bump_scale(scale_val as u32);
            if cfg.zero_point {
                put(&mut bits, f32_to_f16(zp) as u64, 16, &mut bitpos);
                stats.bump_zp(f32_to_f16(zp) as u32);
            }
            // Phase 2: per block pick candidate minimizing exact MSE
            // under the shared group scale (quantize + coord descent).
            for (b, cands) in per_block.iter().enumerate() {
                let bw = &group_w[b * block..(b + 1) * block];
                let mut best_mse = f64::INFINITY;
                let mut best_c = 0usize;
                let mut best_q = [0i32; 16];
                let mut best_pred = [0.0f32; 16];
                for cand_rec in cands {
                    let c = cand_rec.c;
                    let mut q = [0i32; 16];
                    if scale > 0.0 {
                        for kk in 0..k {
                            q[kk] = (cand_rec.alpha[kk] as f32 / scale)
                                .round()
                                .clamp(-(qmax as f32), qmax as f32)
                                as i32;
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    if fast && block == 16 {
                        let (err, pred) =
                            unsafe { self.eval_candidate_avx512(c, &mut q, scale, bw, qmax) };
                        if (err as f64) < best_mse {
                            best_mse = err as f64;
                            best_c = c;
                            best_q = q;
                            best_pred = pred;
                        }
                        continue;
                    }
                    if scale > 0.0 {
                        // Coordinate descent at fixed group scale.
                        let mut pred = [0.0f32; 64];
                        for i in 0..block {
                            let mut p = 0.0f32;
                            for kk in 0..k {
                                p += q[kk] as f32 * scale * self.basis_c[(c * k + kk) * block + i];
                            }
                            pred[i] = p;
                        }
                        for _ in 0..2 {
                            for kk in 0..k {
                                let (mut num, mut den) = (0.0f32, 0.0f32);
                                for i in 0..block {
                                    let bv = self.basis_c[(c * k + kk) * block + i];
                                    let resid = bw[i] - pred[i] + q[kk] as f32 * scale * bv;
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
                                        pred[i] += delta * self.basis_c[(c * k + kk) * block + i];
                                    }
                                    q[kk] = qnew;
                                }
                            }
                        }
                    }
                    let mut err = 0.0f64;
                    for i in 0..block {
                        let mut p = 0.0f32;
                        for kk in 0..k {
                            p += q[kk] as f32 * scale * self.basis_c[(c * k + kk) * block + i];
                        }
                        err += (p - bw[i]) as f64 * (p - bw[i]) as f64;
                    }
                    if err < best_mse {
                        best_mse = err;
                        best_c = c;
                        best_q = q;
                    }
                }
                put(&mut bits, best_c as u64, cfg.cand_bits(), &mut bitpos);
                stats.bump_cand(best_c as u32);
                let offset = 1i32 << (cfg.coeff_bits - 1);
                for kk in 0..k {
                    put(
                        &mut bits,
                        (best_q[kk] + offset) as u64,
                        cfg.coeff_bits,
                        &mut bitpos,
                    );
                    stats.bump_coeff((best_q[kk] + offset) as u32);
                }
                let rstart = (g * blocks_per_group + b) * block;
                if fast && block == 16 {
                    for i in 0..block {
                        rec[rstart + i] = zp + best_pred[i];
                    }
                } else {
                    for i in 0..block {
                        let mut p = zp;
                        for kk in 0..k {
                            p += best_q[kk] as f32
                                * scale
                                * self.basis_c[(best_c * k + kk) * block + i];
                        }
                        rec[rstart + i] = p;
                    }
                }
            }
        }
        rec.truncate(w.len());
        (bits, rec, stats)
    }

    pub fn decode(&self, blob: &[u8], numel: usize) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let (block, k) = (cfg.block, cfg.basis_k);
        let blocks_per_group = cfg.group / block;
        let n_groups = (numel + cfg.group - 1) / cfg.group;
        let mut bitpos = 0usize;
        let get = |blob: &[u8], n: usize, bitpos: &mut usize| -> Result<u64, String> {
            let mut v = 0u64;
            for b in 0..n {
                let byte = blob.get(*bitpos / 8).ok_or("g128: truncated blob")?;
                if (byte >> (*bitpos % 8)) & 1 == 1 {
                    v |= 1 << b;
                }
                *bitpos += 1;
            }
            Ok(v)
        };
        let offset = 1i32 << (cfg.coeff_bits - 1);
        let mut out = vec![0.0f32; n_groups * cfg.group];
        for g in 0..n_groups {
            let scale_val = get(blob, cfg.scale_bits, &mut bitpos)?;
            let scale = if cfg.scale_bits == 16 {
                f16_to_f32(scale_val as u16)
            } else {
                code8_to_scale(scale_val as u8)
            };
            let zp = if cfg.zero_point {
                f16_to_f32(get(blob, 16, &mut bitpos)? as u16)
            } else {
                0.0
            };
            for b in 0..blocks_per_group {
                let c = (get(blob, cfg.cand_bits(), &mut bitpos)? as usize).min(cfg.candidates - 1);
                let mut q = [0i32; 16];
                for kk in 0..k {
                    q[kk] = get(blob, cfg.coeff_bits, &mut bitpos)? as i32 - offset;
                }
                let start = (g * blocks_per_group + b) * block;
                for i in 0..block {
                    let mut p = zp;
                    for kk in 0..k {
                        p += q[kk] as f32 * scale * self.basis_c[(c * k + kk) * block + i];
                    }
                    out[start + i] = p;
                }
            }
        }
        out.truncate(numel);
        Ok(out)
    }
}

/// Order-0 symbol histograms per stream (bounded memory: alphabet
/// counts only, never per-symbol storage — full-model encodes must
/// not accumulate hundreds of MB of symbol vectors).
#[derive(Default)]
pub struct StreamStats {
    pub cand_hist: std::collections::HashMap<u32, u64>,
    pub coeff_hist: std::collections::HashMap<u32, u64>,
    pub scale_hist: std::collections::HashMap<u32, u64>,
    pub zp_hist: std::collections::HashMap<u32, u64>,
}
impl StreamStats {
    fn bump(hist: &mut std::collections::HashMap<u32, u64>, sym: u32) {
        *hist.entry(sym).or_insert(0) += 1;
    }
    pub fn bump_cand(&mut self, s: u32) {
        Self::bump(&mut self.cand_hist, s);
    }
    pub fn bump_coeff(&mut self, s: u32) {
        Self::bump(&mut self.coeff_hist, s);
    }
    pub fn bump_scale(&mut self, s: u32) {
        Self::bump(&mut self.scale_hist, s);
    }
    pub fn bump_zp(&mut self, s: u32) {
        Self::bump(&mut self.zp_hist, s);
    }
    fn entropy_bits(hist: &std::collections::HashMap<u32, u64>) -> f64 {
        let n: u64 = hist.values().sum();
        if n == 0 {
            return 0.0;
        }
        let n = n as f64;
        hist.values()
            .map(|&c| {
                let p = c as f64 / n;
                -p * p.log2()
            })
            .sum::<f64>()
            * n
    }
    /// Order-0 entropy-coded size estimate (bits), streams coded
    /// separately as in v3 transposed layout. Lower bound for an
    /// adaptive range coder up to small overhead.
    pub fn entropy_bits_total(&self) -> f64 {
        Self::entropy_bits(&self.cand_hist)
            + Self::entropy_bits(&self.coeff_hist)
            + Self::entropy_bits(&self.scale_hist)
            + Self::entropy_bits(&self.zp_hist)
    }
    pub fn merge(&mut self, other: StreamStats) {
        for (dst, src) in [
            (&mut self.cand_hist, other.cand_hist),
            (&mut self.coeff_hist, other.coeff_hist),
            (&mut self.scale_hist, other.scale_hist),
            (&mut self.zp_hist, other.zp_hist),
        ] {
            for (k, v) in src {
                *dst.entry(k).or_insert(0) += v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(n: usize) -> Vec<f32> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = |x: u64| (x % 10000) as f32 / 10000.0 - 0.5;
                (u(s) + u(s >> 16) + u(s >> 32)) * 0.05
            })
            .collect()
    }
    fn cos(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut x, mut y) = (0.0, 0.0, 0.0);
        for i in 0..a.len() {
            d += a[i] as f64 * b[i] as f64;
            x += (a[i] as f64).powi(2);
            y += (b[i] as f64).powi(2);
        }
        d / (x.sqrt() * y.sqrt())
    }
    #[test]
    fn bpw_accounting() {
        assert!((GroupedConfig::baseline_3bpw().nominal_bpw() - 3.0).abs() < 1e-9);
        for g in [32, 64, 128, 256] {
            let c = GroupedConfig::sweep(g).unwrap();
            assert!(
                (c.nominal_bpw() - 3.0).abs() < 1e-9,
                "g{g} {}",
                c.nominal_bpw()
            );
        }
        assert!((GroupedConfig::g128_same_k().nominal_bpw() - 2.625).abs() < 1e-9);
        assert!((GroupedConfig::g128_zero_point().nominal_bpw() - 3.0).abs() < 1e-9);
        assert!((GroupedConfig::g128_log_scale().nominal_bpw() - 3.0).abs() < 1e-9);
        // f16 scale per 128 weights = 0.125 bpw.
        assert!((16.0f64 / 128.0 - 0.125).abs() < 1e-9);
    }
    #[test]
    fn roundtrip_all_configs() {
        let w = sample(128 * 512 + 37); // odd tail exercises padding
        for cfg in [
            GroupedConfig::baseline_3bpw(),
            GroupedConfig::sweep(32).unwrap(),
            GroupedConfig::sweep(64).unwrap(),
            GroupedConfig::sweep(128).unwrap(),
            GroupedConfig::sweep(256).unwrap(),
            GroupedConfig::g128_zero_point(),
            GroupedConfig::g128_log_scale(),
        ] {
            let basis = GroupedBasis::new(&cfg).unwrap();
            let (blob, rec, stats) = basis.encode(&w);
            let back = basis.decode(&blob, w.len()).unwrap();
            assert_eq!(back.len(), w.len());
            for i in 0..w.len() {
                assert!(
                    (back[i] - rec[i]).abs() < 1e-6,
                    "cfg {cfg:?} i {i} {} vs {}",
                    back[i],
                    rec[i]
                );
            }
            let c = cos(&w, &rec);
            assert!(c > 0.85, "cfg {cfg:?} cos {c}");
            // Packed size is nominal over the group-padded length.
            let padded = (w.len() + cfg.group - 1) / cfg.group * cfg.group;
            let packed_bpw = blob.len() as f64 * 8.0 / padded as f64;
            assert!(
                packed_bpw <= cfg.nominal_bpw() + 0.01,
                "packed {packed_bpw} > nominal {}",
                cfg.nominal_bpw()
            );
            assert!(stats.entropy_bits_total() <= blob.len() as f64 * 8.0 + 1.0);
        }
    }
    #[test]
    fn zeros_and_truncated() {
        let cfg = GroupedConfig::sweep(128).unwrap();
        let basis = GroupedBasis::new(&cfg).unwrap();
        let (blob, rec, _) = basis.encode(&vec![0.0f32; 1024]);
        assert!(rec.iter().all(|v| *v == 0.0));
        assert!(basis.decode(&blob[..2], 1024).is_err());
    }
}
