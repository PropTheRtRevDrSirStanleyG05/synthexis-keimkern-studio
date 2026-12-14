//! Quality-per-bit frontier for seedified library storage.
//!
//! Measured motivation (SmolLM2-135M, docs/seedify-quality-frontier.md):
//! seed-basis 3bpw reconstruction (cosine 0.915) and scalar 3-bit
//! (cosine 0.964) both destroy generation; scalar 4-bit group-64
//! (cosine 0.993, PPL 28.7 vs 22.0 orig) is generation-usable, and its
//! symbol entropy is only ~3.18 bits + ~0.07 scale bits = ~3.24
//! effective bpw when range-coded. This module implements that
//! entropy-coded scalar tier plus sensitivity allocation (MLP tensors
//! are the most quantization-sensitive, then embedding, then attention)
//! so library bytes drop at equal generation quality.
//!
//! Standalone (no crate deps): test with
//! `rustc --test src/seedify_frontier.rs`. Wiring into lib.rs/CLI is
//! deferred while parallel rounds edit those files.

use std::collections::HashMap;

// ------------------------------------------------------------ range coder
// Same adaptive order-0 coder as seedify_v3 (kept local so this module
// stays standalone; deduplicate when wired into lib.rs).
pub struct RangeEncoder {
    low: u32,
    high: u32,
    pending: u64,
    out: Vec<u8>,
    cur: u8,
    nbits: u32,
}
impl RangeEncoder {
    pub fn new() -> Self {
        RangeEncoder {
            low: 0,
            high: 0xffff_ffff,
            pending: 0,
            out: Vec::new(),
            cur: 0,
            nbits: 0,
        }
    }
    fn bit(&mut self, b: u8) {
        self.cur = (self.cur << 1) | b;
        self.nbits += 1;
        if self.nbits == 8 {
            self.out.push(self.cur);
            self.cur = 0;
            self.nbits = 0;
        }
    }
    fn bit_plus_pending(&mut self, b: u8) {
        self.bit(b);
        for _ in 0..self.pending {
            self.bit(b ^ 1);
        }
        self.pending = 0;
    }
    pub fn encode(&mut self, cum: u32, freq: u32, total: u32) {
        let range = self.high as u64 - self.low as u64 + 1;
        self.high = self.low + ((range * (cum + freq) as u64 / total as u64) - 1) as u32;
        self.low = self.low + (range * cum as u64 / total as u64) as u32;
        loop {
            if self.high < 0x8000_0000 {
                self.bit_plus_pending(0);
            } else if self.low >= 0x8000_0000 {
                self.bit_plus_pending(1);
                self.low -= 0x8000_0000;
                self.high -= 0x8000_0000;
            } else if self.low >= 0x4000_0000 && self.high < 0xc000_0000 {
                self.pending += 1;
                self.low -= 0x4000_0000;
                self.high -= 0x4000_0000;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }
    pub fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < 0x4000_0000 {
            self.bit_plus_pending(0);
        } else {
            self.bit_plus_pending(1);
        }
        if self.nbits > 0 {
            self.cur <<= 8 - self.nbits;
            self.out.push(self.cur);
        }
        self.out
    }
}
pub struct RangeDecoder<'a> {
    low: u32,
    high: u32,
    code: u32,
    data: &'a [u8],
    bitpos: usize,
}
impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut d = RangeDecoder {
            low: 0,
            high: 0xffff_ffff,
            code: 0,
            data,
            bitpos: 0,
        };
        for _ in 0..32 {
            d.code = (d.code << 1) | d.next_bit() as u32;
        }
        d
    }
    fn next_bit(&mut self) -> u8 {
        let byte = self.data.get(self.bitpos / 8).copied().unwrap_or(0);
        let b = (byte >> (7 - (self.bitpos % 8))) & 1;
        self.bitpos += 1;
        b
    }
    pub fn decode_cum(&mut self, total: u32) -> u32 {
        let range = self.high as u64 - self.low as u64 + 1;
        (((self.code as u64 - self.low as u64 + 1) * total as u64 - 1) / range) as u32
    }
    pub fn update(&mut self, cum: u32, freq: u32, total: u32) {
        let range = self.high as u64 - self.low as u64 + 1;
        self.high = self.low + ((range * (cum + freq) as u64 / total as u64) - 1) as u32;
        self.low = self.low + (range * cum as u64 / total as u64) as u32;
        loop {
            if self.high < 0x8000_0000 {
            } else if self.low >= 0x8000_0000 {
                self.low -= 0x8000_0000;
                self.high -= 0x8000_0000;
                self.code -= 0x8000_0000;
            } else if self.low >= 0x4000_0000 && self.high < 0xc000_0000 {
                self.low -= 0x4000_0000;
                self.high -= 0x4000_0000;
                self.code -= 0x4000_0000;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.code = (self.code << 1) | self.next_bit() as u32;
        }
    }
}
pub struct AdaptiveModel {
    pub freq: Vec<u32>,
    pub total: u32,
}
impl AdaptiveModel {
    pub fn new(alphabet: usize) -> Self {
        AdaptiveModel {
            freq: vec![1; alphabet],
            total: alphabet as u32,
        }
    }
    fn cum(&self, sym: usize) -> u32 {
        self.freq[..sym].iter().sum()
    }
    fn bump(&mut self, sym: usize) {
        self.freq[sym] += 16;
        self.total += 16;
        if self.total > 1 << 14 {
            self.total = 0;
            for f in &mut self.freq {
                *f = (*f + 1) >> 1;
                self.total += *f;
            }
        }
    }
    pub fn encode_sym(&mut self, enc: &mut RangeEncoder, sym: usize) {
        enc.encode(self.cum(sym), self.freq[sym], self.total);
        self.bump(sym);
    }
    pub fn decode_sym(&mut self, dec: &mut RangeDecoder) -> usize {
        let cum = dec.decode_cum(self.total);
        let mut acc = 0u32;
        let mut sym = 0usize;
        while acc + self.freq[sym] <= cum {
            acc += self.freq[sym];
            sym += 1;
        }
        dec.update(acc, self.freq[sym], self.total);
        self.bump(sym);
        sym
    }
}
pub fn entropy_encode(symbols: &[u8], alphabet: usize) -> Vec<u8> {
    let mut m = AdaptiveModel::new(alphabet);
    let mut e = RangeEncoder::new();
    for &s in symbols {
        m.encode_sym(&mut e, s as usize);
    }
    e.finish()
}
pub fn entropy_decode(data: &[u8], alphabet: usize, count: usize) -> Vec<u8> {
    let mut m = AdaptiveModel::new(alphabet);
    let mut d = RangeDecoder::new(data);
    (0..count).map(|_| m.decode_sym(&mut d) as u8).collect()
}

// ------------------------------------------------- entropy-coded scalar tier
/// Symmetric group scalar quantization, entropy-coded.
/// Symbols are offset-binary codes in [0, 2*qmax]; scales are log2 codes
/// (same scheme as seedify v2: code = ceil(log2(scale)*8)+128).
/// Context separation: symbol stream and scale stream coded separately;
/// callers should code per tensor-type (mlp/attn/emb) for context gain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarTier {
    pub bits: usize,
    pub group: usize,
}
impl ScalarTier {
    /// FLAGSHIP/TEACHER DEFAULT (Stanley, 2026-12-12): entropy-coded
    /// 4-bit scalar coefficients with G128 weight grouping. Nominal
    /// 4.0625 bpw before entropy coding; effective bpw is measured
    /// per file (target ~3.24, the g64 measured value; G128 halves
    /// scale overhead vs g64). This is the tier flagships/teachers
    /// seedify at by default — seed-basis 3bpw is archive-only
    /// (generation garbage at small scale, docs/seedify-fidelity.md).
    pub fn flagship_entropy4_g128() -> Self {
        ScalarTier {
            bits: 4,
            group: 128,
        }
    }
    pub fn nominal_bpw(&self) -> f64 {
        self.bits as f64 + 8.0 / self.group as f64
    }
    /// Measured effective bpw after entropy coding on SmolLM2-135M
    /// (symbol entropy + scale entropy); see frontier doc.
    pub fn measured_effective_bpw(&self) -> Option<f64> {
        match (self.bits, self.group) {
            (4, 64) => Some(3.24),
            (3, 64) => Some(2.09),
            (3, 32) => Some(2.40),
            (2, 32) => Some(0.99),
            _ => None,
        }
    }
}

fn scale_to_code(scale: f32) -> (u8, f32) {
    if !(scale > 0.0) || !scale.is_finite() {
        return (0, 0.0);
    }
    let code = ((scale.log2() * 8.0).ceil() as i32 + 128).clamp(1, 255) as u8;
    (code, ((code as f32 - 128.0) / 8.0).exp2())
}
fn code_to_scale(code: u8) -> f32 {
    if code == 0 {
        0.0
    } else {
        ((code as f32 - 128.0) / 8.0).exp2()
    }
}

/// Quantize + entropy-code one tensor. Blob: u32 sym_len, sym stream,
/// u32 scale_len, scale stream. Returns (blob, reconstructed).
pub fn scalar_encode(w: &[f32], tier: ScalarTier) -> (Vec<u8>, Vec<f32>) {
    let qmax = (1i32 << (tier.bits - 1)) - 1;
    let groups = (w.len() + tier.group - 1) / tier.group;
    let mut symbols = Vec::with_capacity(w.len());
    let mut scales = Vec::with_capacity(groups);
    let mut rec = vec![0.0f32; w.len()];
    for g in 0..groups {
        let start = g * tier.group;
        let end = (start + tier.group).min(w.len());
        let max_a = w[start..end].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let (code, scale) = scale_to_code(max_a / qmax as f32);
        scales.push(code);
        for i in start..end {
            let q = if scale == 0.0 {
                0
            } else {
                (w[i] / scale).round().clamp(-(qmax as f32), qmax as f32) as i32
            };
            symbols.push((q + qmax) as u8);
            rec[i] = q as f32 * scale;
        }
    }
    let alphabet = (2 * qmax + 1) as usize;
    let sym_coded = entropy_encode(&symbols, alphabet);
    let scale_coded = entropy_encode(&scales, 256);
    let mut blob = Vec::new();
    blob.extend_from_slice(&(sym_coded.len() as u32).to_le_bytes());
    blob.extend_from_slice(&sym_coded);
    blob.extend_from_slice(&(scale_coded.len() as u32).to_le_bytes());
    blob.extend_from_slice(&scale_coded);
    (blob, rec)
}

pub fn scalar_decode(blob: &[u8], numel: usize, tier: ScalarTier) -> Result<Vec<f32>, String> {
    if blob.len() < 8 {
        return Err("frontier: truncated blob".into());
    }
    let sym_len = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    if 4 + sym_len + 4 > blob.len() {
        return Err("frontier: truncated symbols".into());
    }
    let scale_len = u32::from_le_bytes(blob[4 + sym_len..8 + sym_len].try_into().unwrap()) as usize;
    if 8 + sym_len + scale_len > blob.len() {
        return Err("frontier: truncated scales".into());
    }
    let qmax = (1i32 << (tier.bits - 1)) - 1;
    let alphabet = (2 * qmax + 1) as usize;
    let symbols = entropy_decode(&blob[4..4 + sym_len], alphabet, numel);
    let groups = (numel + tier.group - 1) / tier.group;
    let scales = entropy_decode(&blob[8 + sym_len..8 + sym_len + scale_len], 256, groups);
    let mut out = vec![0.0f32; numel];
    for (i, &s) in symbols.iter().enumerate() {
        let scale = code_to_scale(scales[i / tier.group]);
        out[i] = (s as i32 - qmax) as f32 * scale;
    }
    Ok(out)
}

// ------------------------------------------------- sensitivity allocation
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorClass {
    Mlp,
    Attention,
    Embedding,
    Other,
}
pub fn classify(name: &str) -> TensorClass {
    let n = name.to_ascii_lowercase();
    if n.contains("mlp") || n.contains("ffn") {
        TensorClass::Mlp
    } else if n.contains("attn") || n.contains("mamba") || n.contains("recurrent") {
        TensorClass::Attention
    } else if n.contains("emb") || n.contains("lm_head") || n.contains("output.weight") {
        TensorClass::Embedding
    } else {
        TensorClass::Other
    }
}

/// Measured sensitivity order on SmolLM2-135M (scalar3 on one class,
/// rest original; PPL vs 22.0 orig): MLP 75.6 > embedding 60.5 >
/// attention 36.8. Allocation spends bits in that order.
#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    pub mlp: ScalarTier,
    pub attn: ScalarTier,
    pub emb: ScalarTier,
    pub other: ScalarTier,
}
impl Allocation {
    pub fn tier(&self, class: TensorClass) -> ScalarTier {
        match class {
            TensorClass::Mlp => self.mlp,
            TensorClass::Attention => self.attn,
            TensorClass::Embedding => self.emb,
            TensorClass::Other => self.other,
        }
    }
    /// Generation-usable tier: 4-bit everywhere, entropy-coded
    /// (~3.24 effective bpw measured at g64).
    pub fn usable() -> Self {
        let t = ScalarTier { bits: 4, group: 64 };
        Allocation {
            mlp: t,
            attn: t,
            emb: t,
            other: t,
        }
    }
    /// FLAGSHIP DEFAULT allocation: entropy-4bit + G128 everywhere.
    pub fn flagship() -> Self {
        let t = ScalarTier::flagship_entropy4_g128();
        Allocation {
            mlp: t,
            attn: t,
            emb: t,
            other: t,
        }
    }
    /// Compact tier: MLP stays 4-bit (most sensitive), attn/emb 3-bit.
    /// Effective ~2.77 bpw at SmolLM2 class fractions; generation
    /// quality measured in frontier doc.
    pub fn compact() -> Self {
        Allocation {
            mlp: ScalarTier { bits: 4, group: 64 },
            attn: ScalarTier { bits: 3, group: 64 },
            emb: ScalarTier { bits: 3, group: 64 },
            other: ScalarTier { bits: 4, group: 64 },
        }
    }
    pub fn effective_bpw(&self, fractions: &HashMap<TensorClass, f64>) -> f64 {
        fractions
            .iter()
            .map(|(c, f)| {
                f * self
                    .tier(*c)
                    .measured_effective_bpw()
                    .unwrap_or_else(|| self.tier(*c).nominal_bpw())
            })
            .sum()
    }
}

// ------------------------------------------------- attention stripping
/// Parameter fractions by class for a tensor table (name, numel).
pub fn class_fractions(tensors: &[(String, usize)]) -> HashMap<TensorClass, f64> {
    let total: usize = tensors.iter().map(|(_, n)| n).sum();
    let mut out: HashMap<TensorClass, f64> = HashMap::new();
    if total == 0 {
        return out;
    }
    for (name, n) in tensors {
        *out.entry(classify(name)).or_insert(0.0) += *n as f64 / total as f64;
    }
    out
}

/// Library GB saved by stripping attention/recurrent tensors, given
/// total library GB and attention fraction. Variants: strip all,
/// keep 1-in-N attention layers.
pub fn strip_saving_gb(library_gb: f64, attn_fraction: f64, keep_one_in: Option<usize>) -> f64 {
    let removed = match keep_one_in {
        None => attn_fraction,
        Some(n) if n > 0 => attn_fraction * (1.0 - 1.0 / n as f64),
        Some(_) => 0.0,
    };
    library_gb * removed
}

// ------------------------------------------------- library tier policy
/// Library storage tiers (Stanley policy, 2026-12-12):
/// - Flagship/teacher: entropy-4bit + G128 (this module), generation-
///   usable, effective ~3.24 bpw target measured per file.
/// - Archive/bulk: seed-basis quality_3bpw_v2 (src/seedify.rs),
///   3.00 bpw nominal, reconstruction/archive only at small scale.
/// - Native binary/ternary: seeded at native bpw (src/native_seed.rs),
///   never raised to 3bpw, never lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibraryTier {
    Flagship,
    Archive,
    Native,
}
impl LibraryTier {
    pub fn preset_name(&self) -> &'static str {
        match self {
            LibraryTier::Flagship => "flagship (entropy-4bit + G128)",
            LibraryTier::Archive => "archive (seed quality_3bpw_v2)",
            LibraryTier::Native => "native (seeded at native bpw)",
        }
    }
    /// Default tier for a library entry. Native low-bit always wins;
    /// flagship/teacher entries get entropy-4bit+G128; bulk gets archive.
    pub fn default_for(is_native_lowbit: bool, is_flagship_or_teacher: bool) -> Self {
        if is_native_lowbit {
            LibraryTier::Native
        } else if is_flagship_or_teacher {
            LibraryTier::Flagship
        } else {
            LibraryTier::Archive
        }
    }
}

// ------------------------------------------------- flagship container
/// One tensor for the flagship container (name, shape, f32 data).
pub struct FlagshipTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
pub struct FlagshipReport {
    pub weights: usize,
    pub file_bytes: usize,
    pub effective_bpw: f64,
    pub cosine: f64,
    pub mse: f64,
    pub raw_tensors: usize,
}
const FLAGSHIP_MAGIC: &[u8; 8] = b"KEIMF4G1";
/// Tensors below this numel (norms/biases/routers) are stored raw f32:
/// they are quantization-sensitive and a tiny fraction of weights.
pub const FLAGSHIP_RAW_THRESHOLD: usize = 4096;

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn get_u32(b: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > b.len() {
        return Err("flagship: truncated".into());
    }
    let v = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

/// Encode tensors at the flagship tier. Returns (blob, report) where
/// report.effective_bpw is the honest whole-file rate including raw
/// tensors and container overhead.
pub fn flagship_encode(tensors: &[FlagshipTensor]) -> (Vec<u8>, FlagshipReport) {
    let tier = ScalarTier::flagship_entropy4_g128();
    let mut out = Vec::new();
    out.extend_from_slice(FLAGSHIP_MAGIC);
    put_u32(&mut out, tensors.len() as u32);
    let (mut weights, mut dot, mut na, mut nb, mut se, mut raw_tensors) =
        (0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    for t in tensors {
        put_u32(&mut out, t.name.len() as u32);
        out.extend_from_slice(t.name.as_bytes());
        put_u32(&mut out, t.shape.len() as u32);
        for &d in &t.shape {
            put_u32(&mut out, d as u32);
        }
        let raw = t.data.len() < FLAGSHIP_RAW_THRESHOLD;
        out.push(if raw { 1 } else { 0 });
        let rec: Vec<f32> = if raw {
            raw_tensors += 1;
            put_u32(&mut out, (t.data.len() * 4) as u32);
            for v in &t.data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            t.data.clone()
        } else {
            let (blob, rec) = scalar_encode(&t.data, tier);
            put_u32(&mut out, blob.len() as u32);
            out.extend_from_slice(&blob);
            rec
        };
        weights += t.data.len();
        for (a, b) in t.data.iter().zip(&rec) {
            dot += *a as f64 * *b as f64;
            na += (*a as f64).powi(2);
            nb += (*b as f64).powi(2);
            se += (*a as f64 - *b as f64).powi(2);
        }
    }
    let report = FlagshipReport {
        weights,
        file_bytes: out.len(),
        effective_bpw: if weights > 0 {
            out.len() as f64 * 8.0 / weights as f64
        } else {
            0.0
        },
        cosine: if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            1.0
        },
        mse: if weights > 0 {
            se / weights as f64
        } else {
            0.0
        },
        raw_tensors,
    };
    (out, report)
}

pub fn flagship_decode(blob: &[u8]) -> Result<Vec<FlagshipTensor>, String> {
    if blob.len() < 12 || &blob[..8] != FLAGSHIP_MAGIC {
        return Err("flagship: bad magic (expected KEIMF4G1)".into());
    }
    let tier = ScalarTier::flagship_entropy4_g128();
    let mut pos = 8usize;
    let count = get_u32(blob, &mut pos)? as usize;
    let mut tensors = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = get_u32(blob, &mut pos)? as usize;
        if pos + name_len > blob.len() {
            return Err("flagship: truncated name".into());
        }
        let name = String::from_utf8_lossy(&blob[pos..pos + name_len]).into_owned();
        pos += name_len;
        let ndim = get_u32(blob, &mut pos)? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(get_u32(blob, &mut pos)? as usize);
        }
        if pos >= blob.len() {
            return Err("flagship: truncated flag".into());
        }
        let raw = blob[pos] != 0;
        pos += 1;
        let byte_len = get_u32(blob, &mut pos)? as usize;
        if pos + byte_len > blob.len() {
            return Err("flagship: truncated payload".into());
        }
        let payload = &blob[pos..pos + byte_len];
        pos += byte_len;
        let numel: usize = shape.iter().product();
        let data = if raw {
            if payload.len() != numel * 4 {
                return Err("flagship: raw size mismatch".into());
            }
            payload
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        } else {
            scalar_decode(payload, numel, tier)?
        };
        tensors.push(FlagshipTensor { name, shape, data });
    }
    Ok(tensors)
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
                // approx normal via sum of uniforms, scaled like weights
                let u = |x: u64| (x % 10000) as f32 / 10000.0 - 0.5;
                (u(s) + u(s >> 16) + u(s >> 32)) * 0.05
            })
            .collect()
    }
    #[test]
    fn scalar_roundtrip_and_entropy_shrinks() {
        let w = sample(64 * 4096);
        let tier = ScalarTier { bits: 4, group: 64 };
        let (blob, rec) = scalar_encode(&w, tier);
        let back = scalar_decode(&blob, w.len(), tier).unwrap();
        assert_eq!(back, rec);
        let bpw = blob.len() as f64 * 8.0 / w.len() as f64;
        assert!(
            bpw < tier.nominal_bpw(),
            "entropy-coded {bpw} !< nominal {}",
            tier.nominal_bpw()
        );
        assert!(bpw < 3.7, "effective bpw {bpw}");
        let cos: f64 = {
            let (mut d, mut a, mut b) = (0.0, 0.0, 0.0);
            for i in 0..w.len() {
                d += w[i] as f64 * rec[i] as f64;
                a += (w[i] as f64).powi(2);
                b += (rec[i] as f64).powi(2);
            }
            d / (a.sqrt() * b.sqrt())
        };
        assert!(cos > 0.99, "cos {cos}");
    }
    #[test]
    fn allocation_and_strip_math() {
        let tensors = vec![
            ("model.layers.0.mlp.gate_proj.weight".to_string(), 592usize),
            ("model.layers.0.self_attn.q_proj.weight".to_string(), 197),
            ("model.embed_tokens.weight".to_string(), 211),
        ];
        let fr = class_fractions(&tensors);
        let compact = Allocation::compact().effective_bpw(&fr);
        assert!(compact < 3.0 && compact > 2.5, "compact {compact}");
        assert!((strip_saving_gb(423.0, 0.197, None) - 83.3).abs() < 0.5);
        assert!((strip_saving_gb(423.0, 0.197, Some(4)) - 62.5).abs() < 0.5);
        assert_eq!(classify("blk.3.attn_q.weight"), TensorClass::Attention);
        assert_eq!(classify("blk.3.ffn_down.weight"), TensorClass::Mlp);
    }
    #[test]
    fn flagship_preset_and_policy() {
        let t = ScalarTier::flagship_entropy4_g128();
        assert_eq!((t.bits, t.group), (4, 128));
        assert!((t.nominal_bpw() - 4.0625).abs() < 1e-9);
        assert_eq!(Allocation::flagship().mlp, t);
        assert_eq!(LibraryTier::default_for(true, true), LibraryTier::Native);
        assert_eq!(LibraryTier::default_for(false, true), LibraryTier::Flagship);
        assert_eq!(LibraryTier::default_for(false, false), LibraryTier::Archive);
    }
    #[test]
    fn flagship_container_roundtrip() {
        let tensors = vec![
            FlagshipTensor {
                name: "blk.0.ffn_down.weight".into(),
                shape: vec![64, 256],
                data: sample(64 * 256),
            },
            FlagshipTensor {
                name: "blk.0.attn_norm.weight".into(),
                shape: vec![64],
                data: sample(64),
            },
        ];
        let (blob, rep) = flagship_encode(&tensors);
        assert_eq!(rep.raw_tensors, 1);
        assert!(rep.cosine > 0.99, "cos {}", rep.cosine);
        assert!(rep.effective_bpw < 4.0625, "eff {}", rep.effective_bpw);
        let back = flagship_decode(&blob).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[1].data, tensors[1].data); // raw exact
        assert!(flagship_decode(b"nope").is_err());
    }
    #[test]
    fn decode_rejects_truncated() {
        assert!(scalar_decode(&[1, 2, 3], 64, ScalarTier { bits: 4, group: 64 }).is_err());
    }
}
