//! Native binary/ternary tensor storage for the seedified library.
//!
//! Native low-bit models (PrismML Bonsai binary Q1_0 at 1.125 bpw,
//! Ternary Bonsai PTQ1_0 at 1.75 bpw, DeepGrove Maple per-row ternary,
//! Microsoft BitNet b1.58) already store less information per weight
//! than the 3 bpw seedify tier. Seedifying them would EXPAND them and
//! add reconstruction error. This module stores them natively instead:
//! codes + group scales, bit-exact round-trip, same byte accounting the
//! combined-intelligence selector uses for seed tensors (byte_len).
//!
//! Container: `KEIMNAT1`, version 1. Tensor kinds:
//! - Binary: 1 sign bit/weight + f16 scale per group (Q1_0-style,
//!   group 128 => 1.125 bpw). Codes {-1,+1}.
//! - TernaryDense: base-3 packing, 5 trits/byte + f16 scale per group
//!   (PTQ1_0-style, group 128 => 28 B/128 = 1.75 bpw). Codes {-1,0,+1}.
//! - Ternary2Bit: 2-bit slots + f16 scale per group (PQ2_0/TQ2_0-style,
//!   group 128 => 34 B/128 = 2.125 bpw). Faster kernels, larger file.
//! - RawF16 / RawF32: norms, routers, embeddings stored denser by
//!   native models (Maple keeps k_proj/head/embed/router dense).
//!
//! Group size is per-tensor: 128 for Bonsai, row length for Maple
//! per-row scales, 0 for raw kinds.
//!
//! Transform flag: Bonsai 2 weights are stored in a Walsh-Hadamard
//! rotated basis; the runtime must apply the matching transform to
//! activations or refuse. The flag + block width are preserved here;
//! `reconstruct` returns stored-basis weights and callers MUST check
//! `transform` before using them as plain weights.
//!
//! Registration: `pub mod native_lowbit;` in lib.rs (deferred while
//! parallel rounds edit lib.rs; module is self-contained and its tests
//! also pass standalone via `rustc --test src/native_lowbit.rs`).

pub const NATIVE_MAGIC: &[u8; 8] = b"KEIMNAT1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeKind {
    Binary,
    TernaryDense,
    Ternary2Bit,
    RawF16,
    RawF32,
}
impl NativeKind {
    fn code(self) -> u8 {
        match self {
            NativeKind::Binary => 1,
            NativeKind::TernaryDense => 2,
            NativeKind::Ternary2Bit => 3,
            NativeKind::RawF16 => 4,
            NativeKind::RawF32 => 5,
        }
    }
    fn from_code(c: u8) -> Result<Self, String> {
        Ok(match c {
            1 => NativeKind::Binary,
            2 => NativeKind::TernaryDense,
            3 => NativeKind::Ternary2Bit,
            4 => NativeKind::RawF16,
            5 => NativeKind::RawF32,
            other => return Err(format!("native_lowbit: unknown kind {other}")),
        })
    }
    pub fn is_lowbit(self) -> bool {
        matches!(
            self,
            NativeKind::Binary | NativeKind::TernaryDense | NativeKind::Ternary2Bit
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightTransform {
    None,
    /// Weights stored after blockwise Walsh-Hadamard rotation of this
    /// width; activations need the matching transform (Bonsai 2).
    Hadamard {
        block_width: u32,
    },
}

#[derive(Clone, Debug)]
pub struct NativeTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub kind: NativeKind,
    /// Weights per scale group (128 Bonsai, row length Maple, 0 raw).
    pub group: usize,
    pub transform: WeightTransform,
    pub offset: u64,
    pub byte_len: u64,
}
impl NativeTensor {
    pub fn checked_numel(&self) -> Result<usize, String> {
        self.shape.iter().try_fold(1usize, |count, &dimension| {
            count.checked_mul(dimension)
                .ok_or_else(|| format!("native tensor {} element count overflows", self.name))
        })
    }
    pub fn numel(&self) -> usize {
        self.checked_numel().unwrap_or(usize::MAX)
    }
    pub fn bits_per_weight(&self) -> f64 {
        if self.numel() == 0 {
            0.0
        } else {
            self.byte_len as f64 * 8.0 / self.numel() as f64
        }
    }
}

/// Payload bytes for `numel` weights of `kind` with `group` per scale.
pub fn payload_bytes(kind: NativeKind, group: usize, numel: usize) -> Result<u64, String> {
    let bytes = match kind {
        NativeKind::RawF16 => numel.checked_mul(2),
        NativeKind::RawF32 => numel.checked_mul(4),
        NativeKind::Binary | NativeKind::TernaryDense | NativeKind::Ternary2Bit => {
            if group == 0 {
                return Err("native_lowbit: low-bit kind needs group > 0".into());
            }
            let groups = numel / group + (if numel % group != 0 { 1 } else { 0 });
            let code_bytes = match kind {
                NativeKind::Binary => numel / 8 + (if numel % 8 != 0 { 1 } else { 0 }),
                NativeKind::TernaryDense => numel / 5 + (if numel % 5 != 0 { 1 } else { 0 }),
                _ => numel / 4 + (if numel % 4 != 0 { 1 } else { 0 }),
            };
            groups.checked_mul(2).and_then(|scales| scales.checked_add(code_bytes))
        }
    }.ok_or_else(|| "native_lowbit: payload byte length overflows".to_string())?;
    u64::try_from(bytes).map_err(|_| "native_lowbit: payload exceeds u64".into())
}

// f16 <-> f32 (round-to-nearest-even), self-contained.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as u32;
    let value = if exp == 0 {
        (frac as f32) * (2.0f32).powi(-24)
    } else if exp == 31 {
        if frac == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + frac as f32 / 1024.0) * (2.0f32).powi(exp - 15)
    };
    if sign == 1 { -value } else { value }
}

pub fn f32_to_f16(value: f32) -> u16 {
    if value.is_nan() { return 0x7e00; }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x7fffff;
    if exp >= 31 { return sign | 0x7c00; }
    if exp <= 0 {
        if exp < -10 { return sign; }
        let mantissa = frac | 0x800000;
        let shift = (14 - exp) as u32;
        let mut half = (mantissa >> shift) as u16;
        let rem = mantissa & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && half & 1 == 1) { half += 1; }
        return sign | half;
    }
    let mut half = sign | ((exp as u16) << 10) | (frac >> 13) as u16;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) { half += 1; }
    half
}

/// Encode codes (-1/0/+1; binary forbids 0) + per-group f16 scales.
/// Scales are stored as exact f16 bit patterns: round-trip is bit-exact.
pub fn encode_lowbit(
    kind: NativeKind,
    group: usize,
    codes: &[i8],
    scale_bits: &[u16],
) -> Result<Vec<u8>, String> {
    if !kind.is_lowbit() {
        return Err("native_lowbit: encode_lowbit needs a low-bit kind".into());
    }
    let groups = (codes.len() + group - 1) / group.max(1);
    if group == 0 || scale_bits.len() != groups {
        return Err(format!(
            "native_lowbit: {} scales for {} groups",
            scale_bits.len(),
            groups
        ));
    }
    for &c in codes {
        let ok = match kind {
            NativeKind::Binary => c == -1 || c == 1,
            NativeKind::Ternary2Bit => (-1..=2).contains(&c), // ggml q=3 => +2
            _ => (-1..=1).contains(&c),
        };
        if !ok {
            return Err(format!("native_lowbit: bad code {c} for {kind:?}"));
        }
    }
    let mut out = Vec::with_capacity(payload_bytes(kind, group, codes.len())? as usize);
    for s in scale_bits {
        out.extend_from_slice(&s.to_le_bytes());
    }
    match kind {
        NativeKind::Binary => {
            for chunk in codes.chunks(8) {
                let mut b = 0u8;
                for (i, &c) in chunk.iter().enumerate() {
                    if c > 0 {
                        b |= 1 << i;
                    }
                }
                out.push(b);
            }
        }
        NativeKind::TernaryDense => {
            for chunk in codes.chunks(5) {
                let mut v: u16 = 0;
                let mut mul: u16 = 1;
                for &c in chunk {
                    v += (c + 1) as u16 * mul;
                    mul *= 3;
                }
                out.push(v as u8);
            }
        }
        NativeKind::Ternary2Bit => {
            for chunk in codes.chunks(4) {
                let mut b = 0u8;
                for (i, &c) in chunk.iter().enumerate() {
                    b |= ((c + 1) as u8) << (2 * i);
                }
                out.push(b);
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Decode payload back to codes + scale bit patterns (bit-exact inverse
/// of `encode_lowbit`). Fails closed on length mismatch / bad codes.
pub fn decode_lowbit(
    kind: NativeKind,
    group: usize,
    numel: usize,
    payload: &[u8],
) -> Result<(Vec<i8>, Vec<u16>), String> {
    let expect = payload_bytes(kind, group, numel)? as usize;
    if payload.len() != expect {
        return Err(format!(
            "native_lowbit: payload {} != expected {expect}",
            payload.len()
        ));
    }
    let groups = (numel + group - 1) / group;
    let mut scales = Vec::with_capacity(groups);
    for g in 0..groups {
        scales.push(u16::from_le_bytes([payload[2 * g], payload[2 * g + 1]]));
    }
    let codes_bytes = &payload[groups * 2..];
    let mut codes = Vec::with_capacity(numel);
    match kind {
        NativeKind::Binary => {
            for i in 0..numel {
                codes.push(if codes_bytes[i / 8] >> (i % 8) & 1 == 1 {
                    1
                } else {
                    -1
                });
            }
        }
        NativeKind::TernaryDense => {
            for &byte in codes_bytes {
                if byte > 242 {
                    return Err(format!("native_lowbit: dense trit byte {byte} > 242"));
                }
                let mut v = byte;
                for _ in 0..5 {
                    if codes.len() < numel {
                        codes.push((v % 3) as i8 - 1);
                    }
                    v /= 3;
                }
            }
        }
        NativeKind::Ternary2Bit => {
            for i in 0..numel {
                let c = (codes_bytes[i / 4] >> (2 * (i % 4))) & 3;
                codes.push(c as i8 - 1); // 3 => +2 (ggml TQ2_0/PQ2_0)
            }
        }
        _ => return Err("native_lowbit: decode_lowbit needs a low-bit kind".into()),
    }
    codes.truncate(numel);
    Ok((codes, scales))
}

/// Detect native structure in unpacked values: every group must cluster
/// exactly (within `tol` relative) on {-s,0,+s} (ternary) or {-s,+s}
/// (binary). Returns codes + f16 scale bits, or None if not native.
/// This is the import path for unpacked safetensors releases
/// (e.g. *-unpacked FP16 repos) — no seedify, no error added beyond
/// f16 scale rounding, which is reported by `verify_against`.
pub fn detect_native(
    values: &[f32],
    group: usize,
    allow_zero: bool,
    tol: f32,
) -> Option<(Vec<i8>, Vec<u16>)> {
    if group == 0 || values.is_empty() {
        return None;
    }
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::new();
    for chunk in values.chunks(group) {
        let s = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        if !s.is_finite() {
            return None;
        }
        let scale_bits = f32_to_f16(s);
        let scale = f16_to_f32(scale_bits);
        scales.push(scale_bits);
        for &v in chunk {
            if scale == 0.0 {
                if v != 0.0 || !allow_zero {
                    return None;
                }
                codes.push(0);
                continue;
            }
            let r = v / scale;
            let c = if (r - 1.0).abs() <= tol {
                1
            } else if (r + 1.0).abs() <= tol {
                -1
            } else if allow_zero && r.abs() <= tol {
                0
            } else {
                return None;
            };
            codes.push(c);
        }
    }
    Some((codes, scales))
}

pub fn reconstruct_values(codes: &[i8], scale_bits: &[u16], group: usize) -> Vec<f32> {
    codes
        .iter()
        .enumerate()
        .map(|(i, &c)| c as f32 * f16_to_f32(scale_bits[i / group]))
        .collect()
}

/// (mse, cosine, max_abs_err) of reconstruction vs source values.
pub fn verify_against(values: &[f32], rec: &[f32]) -> (f64, f64, f32) {
    let (mut err, mut dot, mut ns, mut nr, mut max_e) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&v, &r) in values.iter().zip(rec.iter()) {
        err += (r - v) as f64 * (r - v) as f64;
        dot += r as f64 * v as f64;
        ns += v as f64 * v as f64;
        nr += r as f64 * r as f64;
        max_e = max_e.max((r - v).abs());
    }
    let mse = if values.is_empty() {
        0.0
    } else {
        err / values.len() as f64
    };
    let cos = if ns > 0.0 && nr > 0.0 {
        dot / (ns.sqrt() * nr.sqrt())
    } else if ns == 0.0 && nr == 0.0 {
        1.0
    } else {
        0.0
    };
    (mse, cos, max_e)
}

/// Ideal entropy bpw of ternary codes given zero fraction (scales
/// excluded): how far below native packing lossless coding could go.
/// Maple ~39% zeros => ~1.52 bpw ideal vs 2.06 stored TQ2_0.
pub fn ternary_entropy_bpw(zero_fraction: f64) -> f64 {
    let z = zero_fraction.clamp(0.0, 1.0);
    let p = (1.0 - z) / 2.0;
    let h = |q: f64| if q > 0.0 { -q * q.log2() } else { 0.0 };
    h(z) + 2.0 * h(p)
}

/// Seedifying a native model at `seed_bpw` expands it by this factor
/// (plus reconstruction error). >1 means: do not seedify, store native.
pub fn seedify_expansion_factor(native_bpw: f64, seed_bpw: f64) -> f64 {
    seed_bpw / native_bpw
}

/// Hybrid sizing: native base + seed residual at `residual_bpw` on a
/// `fraction` of tensors. Only worth it if residual buys generation
/// quality the native model lacks (e.g. heretic LoRA baked as residual
/// instead of re-ternarizing: exact merge, no code flipping).
pub fn hybrid_bpw(native_bpw: f64, residual_bpw: f64, fraction: f64) -> f64 {
    native_bpw + residual_bpw * fraction.clamp(0.0, 1.0)
}

// ------------------------------------------------------------ bpw policy
/// Stanley rule (2026-12-12): native binary/ternary models are stored
/// at native bpw (binary ~1.125 with scales, ternary ~1.58-1.75);
/// every non-native-quantized model stays at minimum 3 bpw. Seedify
/// below 3 bpw is refused unless a native tensor type is detected or
/// declared — and then the native lossless path is used instead of
/// seedifying (seedifying native weights only expands + adds error).
pub const NON_NATIVE_MIN_BPW: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BpwDecision {
    /// Store natively at this bpw (lossless codes+scales).
    NativeLossless { bpw: f64 },
    /// Seedify at requested bpw (>= 3 for non-native).
    Seedify { bpw: f64 },
}

/// Decide storage for one tensor/model.
/// `native_bpw`: Some(bpw) if native binary/ternary detected/declared.
/// `requested_bpw`: seedify preset bpw the caller asked for.
pub fn bpw_policy(native_bpw: Option<f64>, requested_bpw: f64) -> Result<BpwDecision, String> {
    if let Some(nb) = native_bpw {
        if !(nb > 0.0) || nb >= NON_NATIVE_MIN_BPW {
            return Err(format!(
                "native_lowbit: declared native bpw {nb} is not below {NON_NATIVE_MIN_BPW}; \
                 not a native low-bit tensor"
            ));
        }
        // Native always wins: lossless and smaller than any seed tier.
        return Ok(BpwDecision::NativeLossless { bpw: nb });
    }
    if requested_bpw < NON_NATIVE_MIN_BPW {
        return Err(format!(
            "seedify refused: {requested_bpw:.2} bpw is below the {NON_NATIVE_MIN_BPW:.0} bpw \
             minimum for non-native models (Stanley rule 2026-12-12); below-3bpw is only \
             for detected/declared native binary/ternary tensors, stored losslessly"
        ));
    }
    Ok(BpwDecision::Seedify { bpw: requested_bpw })
}

/// Guard for seedify entry points: call before seedifying a source.
/// `native_detected` = detect_native() found binary/ternary structure,
/// or the source format declares a native type (Q1_0/PTQ1_0/PQ2_0/
/// TQ2_0/I2_S GGUF types, Maple/Bonsai/BitNet manifests).
pub fn guard_seedify_bpw(requested_bpw: f64, native_detected: bool) -> Result<(), String> {
    if native_detected {
        return Err(
            "seedify refused: native binary/ternary source detected — store via \
             native_lowbit lossless path at native bpw, do not seedify"
                .into(),
        );
    }
    match bpw_policy(None, requested_bpw)? {
        BpwDecision::Seedify { .. } => Ok(()),
        BpwDecision::NativeLossless { .. } => unreachable!(),
    }
}

// ------------------------------------------------------------ container
pub struct NativeFile {
    pub tensors: Vec<NativeTensor>,
    pub payloads: Vec<Vec<u8>>,
}
impl NativeFile {
    pub fn total_bytes(&self) -> u64 {
        self.tensors.iter().fold(0u64, |total, tensor| total.saturating_add(tensor.byte_len))
    }
    pub fn total_weights(&self) -> usize {
        self.tensors.iter().fold(0usize, |total, tensor| total.saturating_add(tensor.numel()))
    }
    pub fn bits_per_weight(&self) -> f64 {
        if self.total_weights() == 0 {
            0.0
        } else {
            self.total_bytes() as f64 * 8.0 / self.total_weights() as f64
        }
    }
    /// Selector-compatible accounting: (name, shape, byte_len) triples,
    /// same shape combined.rs consumes for seed tensors.
    pub fn selector_table(&self) -> Vec<(String, Vec<usize>, u64)> {
        self.tensors
            .iter()
            .map(|t| (t.name.clone(), t.shape.clone(), t.byte_len))
            .collect()
    }
    pub fn serialize(&self) -> Result<Vec<u8>, String> {
        let mut header = Vec::new();
        header.extend_from_slice(NATIVE_MAGIC);
        header.extend_from_slice(&1u32.to_le_bytes());
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        for t in &self.tensors {
            header.extend_from_slice(&(t.name.len() as u32).to_le_bytes());
            header.extend_from_slice(t.name.as_bytes());
            header.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
            for d in &t.shape {
                header.extend_from_slice(&(*d as u64).to_le_bytes());
            }
            header.push(t.kind.code());
            header.extend_from_slice(&(t.group as u64).to_le_bytes());
            match t.transform {
                WeightTransform::None => {
                    header.push(0);
                    header.extend_from_slice(&0u32.to_le_bytes());
                }
                WeightTransform::Hadamard { block_width } => {
                    header.push(1);
                    header.extend_from_slice(&block_width.to_le_bytes());
                }
            }
            header.extend_from_slice(&t.byte_len.to_le_bytes());
        }
        if self.tensors.len() != self.payloads.len() {
            return Err("native_lowbit: tensor/payload count mismatch".into());
        }
        let mut out = header;
        // Offsets are recomputed on parse; store payloads in table order.
        for (t, p) in self.tensors.iter().zip(self.payloads.iter()) {
            let numel = t.checked_numel()?;
            if payload_bytes(t.kind, t.group, numel)? != t.byte_len {
                return Err(format!("native_lowbit: tensor {} shape/byte length mismatch", t.name));
            }
            if p.len() as u64 != t.byte_len {
                return Err(format!(
                    "native_lowbit: tensor {} payload len mismatch",
                    t.name
                ));
            }
            out.extend_from_slice(p);
        }
        Ok(out)
    }
    pub fn parse(bytes: &[u8]) -> Result<NativeFile, String> {
        let mut pos = 0usize;
        let take = |n: usize, pos: &mut usize| -> Result<&[u8], String> {
            let end = (*pos).checked_add(n)
                .filter(|&end| end <= bytes.len())
                .ok_or_else(|| "native_lowbit: truncated or length overflow".to_string())?;
            let s = &bytes[*pos..end];
            *pos = end;
            Ok(s)
        };
        if take(8, &mut pos)? != NATIVE_MAGIC {
            return Err("native_lowbit: bad magic".into());
        }
        let version = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap());
        if version != 1 {
            return Err(format!("native_lowbit: version {version}"));
        }
        let n = u64::from_le_bytes(take(8, &mut pos)?.try_into().unwrap());
        if n > 1_000_000 {
            return Err("native_lowbit: implausible tensor count".into());
        }
        let mut tensors = Vec::new();
        for _ in 0..n {
            let name_len = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap()) as usize;
            if name_len > 4096 {
                return Err("native_lowbit: name too long".into());
            }
            let name = String::from_utf8_lossy(take(name_len, &mut pos)?).into_owned();
            let ndim = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap()) as usize;
            if ndim > 8 {
                return Err("native_lowbit: ndim too large".into());
            }
            let mut shape = Vec::new();
            for _ in 0..ndim {
                shape.push(usize::try_from(u64::from_le_bytes(
                    take(8, &mut pos)?.try_into().unwrap(),
                )).map_err(|_| "native_lowbit: tensor dimension exceeds this platform")?);
            }
            let kind = NativeKind::from_code(take(1, &mut pos)?[0])?;
            let group = usize::try_from(u64::from_le_bytes(take(8, &mut pos)?.try_into().unwrap()))
                .map_err(|_| "native_lowbit: scale group exceeds this platform")?;
            let tcode = take(1, &mut pos)?[0];
            let width = u32::from_le_bytes(take(4, &mut pos)?.try_into().unwrap());
            let transform = match tcode {
                0 => WeightTransform::None,
                1 => WeightTransform::Hadamard { block_width: width },
                other => return Err(format!("native_lowbit: transform code {other}")),
            };
            let byte_len = u64::from_le_bytes(take(8, &mut pos)?.try_into().unwrap());
            let numel = shape.iter().try_fold(1usize, |count, &dimension| {
                count.checked_mul(dimension)
                    .ok_or_else(|| format!("native_lowbit: tensor {name} element count overflows"))
            })?;
            let expect = payload_bytes(kind, group, numel)?;
            if byte_len != expect {
                return Err(format!(
                    "native_lowbit: tensor {name} byte_len {byte_len} != expected {expect}"
                ));
            }
            tensors.push(NativeTensor {
                name,
                shape,
                kind,
                group,
                transform,
                offset: 0,
                byte_len,
            });
        }
        let mut payloads = Vec::new();
        for t in &mut tensors {
            t.offset = pos as u64;
            let payload_len = usize::try_from(t.byte_len)
                .map_err(|_| format!("native_lowbit: tensor {} payload too large", t.name))?;
            payloads.push(take(payload_len, &mut pos)?.to_vec());
            // Validate low-bit payloads decode (fail closed on bad codes).
            if t.kind.is_lowbit() {
                decode_lowbit(t.kind, t.group, t.numel(), payloads.last().unwrap())?;
            }
        }
        if pos != bytes.len() {
            return Err("native_lowbit: trailing bytes".into());
        }
        Ok(NativeFile { tensors, payloads })
    }
    /// Reconstruct one tensor's stored-basis values.
    pub fn reconstruct(&self, idx: usize) -> Result<Vec<f32>, String> {
        let t = self
            .tensors
            .get(idx)
            .ok_or_else(|| format!("native_lowbit: tensor index {idx} out of range"))?;
        let p = &self.payloads[idx];
        Ok(match t.kind {
            NativeKind::RawF16 => p
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            NativeKind::RawF32 => p
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            kind => {
                let (codes, scales) = decode_lowbit(kind, t.group, t.numel(), p)?;
                reconstruct_values(&codes, &scales, t.group)
            }
        })
    }
}

/// Build a NativeFile from unpacked tensors, detecting native binary/
/// ternary structure per tensor (group 128, then per-row group) and
/// falling back to RawF16. `hadamard_width` marks Bonsai-2-style
/// rotated weights. Returns file + per-tensor (name, kind, bpw).
pub fn import_unpacked(
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    hadamard_width: Option<u32>,
) -> Result<(NativeFile, Vec<(String, NativeKind, f64)>), String> {
    let mut out_tensors = Vec::new();
    let mut payloads = Vec::new();
    let mut report = Vec::new();
    for (name, shape, values) in tensors {
        let numel = shape.iter().try_fold(1usize, |count, &dimension| {
            count.checked_mul(dimension)
                .ok_or_else(|| format!("native_lowbit: tensor {name} element count overflows"))
        })?;
        if values.len() != numel {
            return Err(format!(
                "native_lowbit: {name} values {} != numel {numel}",
                values.len()
            ));
        }
        let row = shape.last().copied().unwrap_or(0);
        let mut chosen: Option<(NativeKind, usize, Vec<u8>)> = None;
        // Norms/biases/small tensors stay raw (seedify v2 same rule);
        // a constant 1-D tensor would otherwise "detect" as binary.
        let eligible = shape.len() >= 2 && numel >= 4096;
        // Prefer densest exact representation: binary, ternary dense.
        for (group, allow_zero, kind) in [
            (128usize, false, NativeKind::Binary),
            (128, true, NativeKind::TernaryDense),
            (row, false, NativeKind::Binary),
            (row, true, NativeKind::TernaryDense),
        ] {
            if !eligible || group == 0 || numel < group {
                continue;
            }
            if let Some((codes, scales)) = detect_native(values, group, allow_zero, 1e-3) {
                // Binary detection also matches ternary-without-zeros;
                // ternary detection matches binary too — order above
                // picks binary first, which is denser and exact.
                chosen = Some((kind, group, encode_lowbit(kind, group, &codes, &scales)?));
                break;
            }
        }
        let (kind, group, payload) = match chosen {
            Some(c) => c,
            None => {
                let mut p = Vec::with_capacity(numel * 2);
                for &v in values {
                    p.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                (NativeKind::RawF16, 0, p)
            }
        };
        let byte_len = payload.len() as u64;
        report.push((
            name.clone(),
            kind,
            if numel > 0 {
                byte_len as f64 * 8.0 / numel as f64
            } else {
                0.0
            },
        ));
        out_tensors.push(NativeTensor {
            name: name.clone(),
            shape: shape.clone(),
            kind,
            group,
            transform: match hadamard_width {
                Some(w) if kind.is_lowbit() => WeightTransform::Hadamard { block_width: w },
                _ => WeightTransform::None,
            },
            offset: 0,
            byte_len,
        });
        payloads.push(payload);
    }
    Ok((
        NativeFile {
            tensors: out_tensors,
            payloads,
        },
        report,
    ))
}

// ------------------------------------------------ GGUF native decoders
/// GGUF native low-bit tensor types. Layouts verified against ggml
/// (Q1_0/TQ1_0/TQ2_0), PrismML fork (PQ2_0/PTQ1_0), Microsoft BitNet
/// (I2_S: 2-bit codes in 128-blocks, one f32 scale after all codes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufNativeType {
    Q1_0,
    Tq1_0,
    Tq2_0,
    I2S,
    Pq2_0,
    Ptq1_0,
}
impl GgufNativeType {
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            41 => Self::Q1_0,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            36 => Self::I2S,
            142 => Self::Pq2_0,
            143 => Self::Ptq1_0,
            _ => return None,
        })
    }
    pub fn id(self) -> u32 {
        match self {
            Self::Q1_0 => 41,
            Self::Tq1_0 => 34,
            Self::Tq2_0 => 35,
            Self::I2S => 36,
            Self::Pq2_0 => 142,
            Self::Ptq1_0 => 143,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Q1_0 => "Q1_0",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::I2S => "I2_S",
            Self::Pq2_0 => "PQ2_0",
            Self::Ptq1_0 => "PTQ1_0",
        }
    }
    pub fn group(self) -> usize {
        match self {
            Self::Q1_0 | Self::Pq2_0 | Self::Ptq1_0 => 128,
            Self::Tq1_0 | Self::Tq2_0 => 256,
            Self::I2S => 0,
        }
    } // I2_S: one scale/tensor
    pub fn kind(self) -> NativeKind {
        match self {
            Self::Q1_0 => NativeKind::Binary,
            Self::Tq1_0 | Self::Ptq1_0 => NativeKind::TernaryDense,
            _ => NativeKind::Ternary2Bit,
        }
    }
    pub fn byte_len(self, numel: usize) -> Result<u64, String> {
        let (block, bytes) = match self {
            Self::Q1_0 => (128, 18),
            Self::Tq1_0 => (256, 54),
            Self::Tq2_0 => (256, 66),
            Self::Pq2_0 => (128, 34),
            Self::Ptq1_0 => (128, 28),
            Self::I2S => {
                if numel % 128 != 0 {
                    return Err(format!("I2_S numel {numel} not multiple of 128"));
                }
                let byte_len = (numel / 4).checked_add(4)
                    .ok_or("I2_S tensor byte length overflows")?;
                return u64::try_from(byte_len).map_err(|_| "I2_S tensor exceeds u64".into());
            }
        };
        if numel % block != 0 {
            return Err(format!(
                "{} numel {numel} not multiple of {block}", self.name()
            ));
        }
        u64::try_from(numel / block).ok()
            .and_then(|blocks| blocks.checked_mul(bytes))
            .ok_or_else(|| format!("{} tensor byte length overflows", self.name()))
    }

    pub fn nominal_bpw(self) -> f64 {
        match self {
            Self::Q1_0 => 1.125,
            Self::Tq1_0 => 1.6875,
            Self::Tq2_0 => 2.0625,
            Self::I2S => 2.0,
            Self::Pq2_0 => 2.125,
            Self::Ptq1_0 => 1.75,
        }
    }
}
fn trit_byte(b: u8, n: usize) -> i8 {
    // ggml trick: digit n of base-3 packed byte
    let pow3 = [1u16, 3, 9, 27, 81];
    (((b.wrapping_mul(pow3[n] as u8) as u16) * 3) >> 8) as i8 - 1 // ggml uint8 overflow is load-bearing
}
/// Decode one GGUF native tensor to (codes, f16 scale bits per group).
/// I2_S scale is f32/tensor: returned separately via decode_gguf_native_ex.
pub fn decode_gguf_native(
    ty: GgufNativeType,
    bytes: &[u8],
    numel: usize,
) -> Result<(Vec<i8>, Vec<u16>), String> {
    let (codes, scales, _) = decode_gguf_native_ex(ty, bytes, numel)?;
    Ok((codes, scales))
}
pub fn decode_gguf_native_ex(
    ty: GgufNativeType,
    bytes: &[u8],
    numel: usize,
) -> Result<(Vec<i8>, Vec<u16>, Option<f32>), String> {
    let expect = ty.byte_len(numel)? as usize;
    if bytes.len() != expect {
        return Err(format!(
            "{} bytes {} != expected {expect}",
            ty.name(),
            bytes.len()
        ));
    }
    let mut codes = Vec::with_capacity(numel);
    let mut scales = Vec::new();
    match ty {
        GgufNativeType::Q1_0 => {
            for blk in bytes.chunks_exact(18) {
                scales.push(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
                for j in 0..128 {
                    codes.push(if blk[2 + j / 8] >> (j % 8) & 1 == 1 {
                        1
                    } else {
                        -1
                    });
                }
            }
        }
        GgufNativeType::Pq2_0 => {
            for blk in bytes.chunks_exact(34) {
                scales.push(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
                for j in 0..128 {
                    codes.push(((blk[2 + j / 4] >> ((j % 4) * 2)) & 3) as i8 - 1);
                }
            }
        }
        GgufNativeType::Tq2_0 => {
            for blk in bytes.chunks_exact(66) {
                scales.push(u16::from_le_bytes(blk[64..66].try_into().unwrap()));
                // exact ggml loop: j in {0,32}, l 0..4, m 0..32
                let start = codes.len();
                codes.resize(start + 256, 0);
                let mut idx = start;
                for j in [0usize, 32] {
                    for l in 0..4 {
                        for m in 0..32 {
                            codes[idx] = ((blk[j + m] >> (l * 2)) & 3) as i8 - 1;
                            idx += 1;
                        }
                    }
                }
            }
        }
        GgufNativeType::Tq1_0 | GgufNativeType::Ptq1_0 => {
            let (blk_len, qs_len, qh_len, stages): (usize, usize, usize, &[usize]) =
                if ty == GgufNativeType::Tq1_0 {
                    (54, 48, 4, &[32, 16])
                } else {
                    (28, 24, 2, &[32, 16, 8])
                };
            for blk in bytes.chunks_exact(blk_len) {
                scales.push(u16::from_le_bytes(
                    blk[qs_len + qh_len..qs_len + qh_len + 2]
                        .try_into()
                        .unwrap(),
                ));
                let mut j = 0usize;
                for &c in stages {
                    while j + c <= qs_len {
                        for n in 0..5 {
                            for m in 0..c {
                                codes.push(trit_byte(blk[j + m], n));
                            }
                        }
                        j += c;
                    }
                }
                for n in 0..4 {
                    for h in 0..qh_len {
                        codes.push(trit_byte(blk[qs_len + h], n));
                    }
                }
            }
        }
        GgufNativeType::I2S => {
            let scale = f32::from_le_bytes(bytes[numel / 4..numel / 4 + 4].try_into().unwrap());
            codes.resize(numel, 0);
            for i in 0..numel / 128 {
                for j in 0..128 {
                    let g = j / 32;
                    let pos = j % 32;
                    let q = (bytes[i * 32 + pos] >> (6 - 2 * g)) & 3;
                    if q == 3 {
                        return Err("I2_S code 3 invalid".into());
                    }
                    codes[i * 128 + j] = q as i8 - 1;
                }
            }
            return Ok((codes, scales, Some(scale)));
        }
    }
    if codes.len() != numel {
        return Err(format!("{} decoded {} != {numel}", ty.name(), codes.len()));
    }
    Ok((codes, scales, None))
}

// ------------------------------------------------ Hadamard (Bonsai)
/// Normalized Sylvester Walsh-Hadamard transform, blockwise, in place.
/// Self-inverse. Bonsai folded weights: y = W' * (H * (s * x)).
pub fn fwht_normalized(x: &mut [f32], block_width: usize) -> Result<(), String> {
    if block_width == 0 || !block_width.is_power_of_two() || x.len() % block_width != 0 {
        return Err(format!(
            "hadamard: width {block_width} does not divide len {}",
            x.len()
        ));
    }
    for chunk in x.chunks_exact_mut(block_width) {
        let mut h = 1;
        while h < block_width {
            for i in (0..block_width).step_by(h * 2) {
                for j in i..i + h {
                    let (a, b) = (chunk[j], chunk[j + h]);
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
            }
            h *= 2;
        }
        let s = 1.0 / (block_width as f32).sqrt();
        for v in chunk.iter_mut() {
            *v *= s;
        }
    }
    Ok(())
}
/// Activation-side transform for folded Bonsai weights: H*(s*x).
/// `signs` must match x.len() (per input width) or be empty (all +1).
pub fn hadamard_activate(x: &[f32], signs: &[f32], block_width: usize) -> Result<Vec<f32>, String> {
    if !signs.is_empty() && signs.len() != x.len() {
        return Err(format!(
            "hadamard: {} signs for width {}",
            signs.len(),
            x.len()
        ));
    }
    let mut y: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| if signs.is_empty() { v } else { v * signs[i] })
        .collect();
    fwht_normalized(&mut y, block_width)?;
    Ok(y)
}
/// Inverse for embedding lookup rows: s*(H*z) (H self-inverse).
pub fn hadamard_inverse_row(
    z: &[f32],
    signs: &[f32],
    block_width: usize,
) -> Result<Vec<f32>, String> {
    if !signs.is_empty() && signs.len() != z.len() {
        return Err(format!(
            "hadamard: {} signs for width {}",
            signs.len(),
            z.len()
        ));
    }
    let mut y = z.to_vec();
    fwht_normalized(&mut y, block_width)?;
    if !signs.is_empty() {
        for i in 0..y.len() {
            y[i] *= signs[i];
        }
    }
    Ok(y)
}
/// Matvec with a Hadamard-folded native tensor; refuses if transform
/// metadata is missing/mismatched instead of silently producing garbage.
pub fn native_matvec_folded(
    codes: &[i8],
    scale_bits: &[u16],
    group: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
    transform: WeightTransform,
    signs: &[f32],
) -> Result<Vec<f32>, String> {
    if codes.len() != rows * cols || x.len() != cols {
        return Err("native_matvec: shape mismatch".into());
    }
    let input = match transform {
        WeightTransform::None => x.to_vec(),
        WeightTransform::Hadamard { block_width } => {
            if signs.is_empty() {
                return Err(
                    "hadamard-folded tensor: sign vector required, refusing plain matvec".into(),
                );
            }
            hadamard_activate(x, signs, block_width as usize)?
        }
    };
    let mut y = vec![0f32; rows];
    for r in 0..rows {
        let mut acc = 0f32;
        for c in 0..cols {
            let i = r * cols + c;
            acc += codes[i] as f32 * f16_to_f32(scale_bits[i / group]) * input[c];
        }
        y[r] = acc;
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_seed::gguf_tensor_byte_len;

    #[test]
    fn tensor_byte_length_arithmetic_is_checked() {
        assert!(GgufNativeType::I2S.byte_len(usize::MAX).is_err());
        assert!(gguf_tensor_byte_len(0, usize::MAX).is_err());
        assert!(payload_bytes(NativeKind::RawF32, 0, usize::MAX).is_err());
    }

    fn codes_fixture(n: usize, ternary: bool) -> Vec<i8> {
        (0..n)
            .map(|i| {
                let v = ((i * 2654435761usize) >> 13) % 3;
                if ternary {
                    v as i8 - 1
                } else if v == 0 {
                    -1
                } else {
                    1
                }
            })
            .collect()
    }

    #[test]
    fn roundtrip_bit_exact_all_kinds_odd_sizes() {
        for (kind, ternary, expect_bpw) in [
            (NativeKind::Binary, false, 1.125),
            (NativeKind::TernaryDense, true, 1.75),
            (NativeKind::Ternary2Bit, true, 2.125),
        ] {
            for n in [128usize, 129, 1000, 4097] {
                let codes = codes_fixture(n, ternary);
                let groups = (n + 127) / 128;
                let scales: Vec<u16> = (0..groups)
                    .map(|g| f32_to_f16(0.01 + g as f32 * 0.003))
                    .collect();
                let payload = encode_lowbit(kind, 128, &codes, &scales).unwrap();
                assert_eq!(payload.len() as u64, payload_bytes(kind, 128, n).unwrap());
                let (codes2, scales2) = decode_lowbit(kind, 128, n, &payload).unwrap();
                assert_eq!(codes, codes2, "{kind:?} n={n} codes");
                assert_eq!(scales, scales2, "{kind:?} n={n} scales bit-exact");
                if n == 4097 {
                    let bpw = payload.len() as f64 * 8.0 / n as f64;
                    assert!((bpw - expect_bpw).abs() < 0.02, "{kind:?} bpw {bpw}");
                }
            }
        }
        // Per-row group (Maple style).
        let codes = codes_fixture(2048 * 4, true);
        let scales: Vec<u16> = (0..4).map(|_| f32_to_f16(0.02)).collect();
        let p = encode_lowbit(NativeKind::TernaryDense, 2048, &codes, &scales).unwrap();
        let (c2, s2) = decode_lowbit(NativeKind::TernaryDense, 2048, codes.len(), &p).unwrap();
        assert_eq!(codes, c2);
        assert_eq!(scales, s2);
    }

    #[test]
    fn container_roundtrip_and_corrupt_refusal() {
        let tensors = vec![
            ("blk.0.attn_q.weight".to_string(), vec![256, 128], {
                let codes = codes_fixture(256 * 128, true);
                let scales: Vec<u16> = (0..256).map(|_| f32_to_f16(0.015)).collect();
                reconstruct_values(&codes, &scales, 128)
            }),
            (
                "blk.0.attn_norm.weight".to_string(),
                vec![128],
                vec![0.5f32; 128],
            ),
            ("output.weight".to_string(), vec![64, 128], {
                let codes = codes_fixture(64 * 128, false);
                let scales: Vec<u16> = (0..64).map(|_| f32_to_f16(0.03)).collect();
                reconstruct_values(&codes, &scales, 128)
            }),
        ];
        let (file, report) = import_unpacked(&tensors, Some(512)).unwrap();
        assert_eq!(report[0].1, NativeKind::TernaryDense);
        assert_eq!(report[1].1, NativeKind::RawF16);
        assert_eq!(report[2].1, NativeKind::Binary);
        assert_eq!(
            file.tensors[0].transform,
            WeightTransform::Hadamard { block_width: 512 }
        );
        let bytes = file.serialize().unwrap();
        let parsed = NativeFile::parse(&bytes).unwrap();
        assert_eq!(parsed.serialize().unwrap(), bytes, "container bit-exact");
        for i in 0..3 {
            let rec = parsed.reconstruct(i).unwrap();
            let (mse, cos, _) = verify_against(&tensors[i].2, &rec);
            assert!(
                mse < 1e-12 && cos > 0.999999,
                "tensor {i} mse {mse} cos {cos}"
            );
        }
        // Selector accounting matches payload bytes.
        let table = parsed.selector_table();
        assert_eq!(table.iter().map(|t| t.2).sum::<u64>(), parsed.total_bytes());
        for cut in [0usize, 8, 20, bytes.len() / 2, bytes.len() - 1] {
            assert!(
                NativeFile::parse(&bytes[..cut]).is_err(),
                "truncated {cut} accepted"
            );
        }
        let mut bad = bytes.clone();
        *bad.last_mut().unwrap() ^= 0xff;
        // Corruption either refuses or changes reconstruction (never panics).
        if let Ok(f) = NativeFile::parse(&bad) {
            let _ = f.reconstruct(2);
        }
    }

    #[test]
    fn detection_rejects_dense_weights() {
        let dense: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.001).sin() * 0.05).collect();
        assert!(detect_native(&dense, 128, true, 1e-3).is_none());
        assert!(detect_native(&dense, 128, false, 1e-3).is_none());
    }

    #[test]
    fn analysis_math() {
        // Seedifying native models at 3bpw expands them.
        assert!(seedify_expansion_factor(1.125, 3.0) > 2.6);
        assert!(seedify_expansion_factor(1.75, 3.0) > 1.7);
        // Maple zero fraction entropy headroom.
        let e = ternary_entropy_bpw(0.39);
        assert!(e > 1.45 && e < 1.6, "entropy {e}");
        assert!((ternary_entropy_bpw(1.0 / 3.0) - 3.0f64.log2()).abs() < 1e-9);
        // Hybrid: native + residual on 10% of tensors at 3bpw.
        assert!((hybrid_bpw(1.75, 3.0, 0.1) - 2.05).abs() < 1e-9);
    }

    #[test]
    fn bpw_policy_stanley_rule() {
        // Non-native: below 3bpw refused, 3+ allowed.
        assert!(bpw_policy(None, 1.0).is_err());
        assert!(bpw_policy(None, 2.99).is_err());
        assert_eq!(
            bpw_policy(None, 3.0).unwrap(),
            BpwDecision::Seedify { bpw: 3.0 }
        );
        assert_eq!(
            bpw_policy(None, 6.0).unwrap(),
            BpwDecision::Seedify { bpw: 6.0 }
        );
        // Native binary/ternary: stored losslessly at native bpw,
        // whatever seedify preset was requested.
        assert_eq!(
            bpw_policy(Some(1.125), 3.0).unwrap(),
            BpwDecision::NativeLossless { bpw: 1.125 }
        );
        assert_eq!(
            bpw_policy(Some(1.75), 1.0).unwrap(),
            BpwDecision::NativeLossless { bpw: 1.75 }
        );
        // Fake native declaration at/above 3bpw refused.
        assert!(bpw_policy(Some(3.0), 3.0).is_err());
        // Seedify guard: native source must not be seedified at all.
        assert!(guard_seedify_bpw(3.0, true).is_err());
        assert!(guard_seedify_bpw(1.0, false).is_err());
        assert!(guard_seedify_bpw(3.0, false).is_ok());
    }
}
