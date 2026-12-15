//! Seeded native binary/ternary models at native bpw (Stanley rule
//! 2026-12-12, clarified): native models are SEEDED, not merely stored
//! raw — seed representation at <= native bpw average, lossless /
//! generation-exact. Non-native models stay >= 3 bpw seeded.
//!
//! Representation: W = scale * B(seed_payload), where the ternary /
//! binary basis tile B is generated from a per-tensor seed payload:
//! codes are permuted within each scale group by a master-seed PRNG
//! (seeded whitening), then arithmetic-coded with an adaptive model.
//! The payload is information-bearing — a master seed alone cannot
//! invent 27B ternary weights (entropy bound: ~1.585 bpw ternary,
//! 1 bpw binary) — but the stored rate is the code entropy plus
//! scales, which is <= the native packed rate (PTQ1_0 1.75, TQ1_0
//! 1.6875, TQ2_0 2.0625, Q1_0 1.125, I2_S 2.0 bpw). Reconstruction is
//! bit-exact: codes, scales, dense tensors, GGUF metadata (incl.
//! prism.hadamard.*) all round-trip. Dense tensors (F16/F32/BF16/Q8_0)
//! are byte-arithmetic-coded exact; whole-file bpw is reported
//! against the source file bpw.
//!
//! Container `KEIMNSD1`: master seed, raw GGUF metadata KV section,
//! tensor table (name/shape/gguf type/transform), chunked payloads.

use crate::native_lowbit::*;
use std::io::{Read, Seek, SeekFrom, Write};

pub const NATIVE_SEED_MAGIC: &[u8; 8] = b"KEIMNSD1";
pub const MASTER_SEED: u64 = 0x4b45_494d_4e41_5456; // "KEIMNATV"
pub const CHUNK_CODES: usize = 1 << 22; // 4M codes per arithmetic stream

// ---------------------------------------------------------- arithmetic coder
// Witten-Neal-Cleary arithmetic coder, 32-bit, E1/E2/E3 scaling.
struct BitWriter {
    out: Vec<u8>,
    cur: u8,
    nbits: u32,
}
impl BitWriter {
    fn bit(&mut self, b: u32) {
        self.cur = (self.cur << 1) | b as u8;
        self.nbits += 1;
        if self.nbits == 8 {
            self.out.push(self.cur);
            self.cur = 0;
            self.nbits = 0;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.cur <<= 8 - self.nbits;
            self.out.push(self.cur);
        }
        self.out
    }
}
struct ArithEncoder {
    low: u32,
    high: u32,
    pending: u64,
    w: BitWriter,
}
impl ArithEncoder {
    fn new() -> Self {
        Self {
            low: 0,
            high: 0xffff_ffff,
            pending: 0,
            w: BitWriter {
                out: Vec::new(),
                cur: 0,
                nbits: 0,
            },
        }
    }
    fn out_bit(&mut self, b: u32) {
        self.w.bit(b);
        for _ in 0..self.pending {
            self.w.bit(b ^ 1);
        }
        self.pending = 0;
    }
    fn encode(&mut self, cum: u32, freq: u32, total: u32) {
        let range = self.high as u64 - self.low as u64 + 1;
        self.high = (self.low as u64 + range * (cum + freq) as u64 / total as u64 - 1) as u32;
        self.low = (self.low as u64 + range * cum as u64 / total as u64) as u32;
        loop {
            if self.high < 0x8000_0000 {
                self.out_bit(0);
            } else if self.low >= 0x8000_0000 {
                self.out_bit(1);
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
    fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        self.out_bit(if self.low >= 0x4000_0000 { 1 } else { 0 });
        self.w.finish()
    }
}
struct ArithDecoder<'a> {
    data: &'a [u8],
    bitpos: usize,
    low: u32,
    high: u32,
    code: u32,
}
impl<'a> ArithDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            bitpos: 0,
            low: 0,
            high: 0xffff_ffff,
            code: 0,
        };
        for _ in 0..32 {
            d.code = (d.code << 1) | d.next_bit();
        }
        d
    }
    fn next_bit(&mut self) -> u32 {
        let byte = self.data.get(self.bitpos / 8).copied().unwrap_or(0);
        let b = (byte >> (7 - (self.bitpos % 8))) & 1;
        self.bitpos += 1;
        b as u32
    }
    fn cum_freq(&self, total: u32) -> u32 {
        let range = self.high as u64 - self.low as u64 + 1;
        (((self.code as u64 - self.low as u64 + 1) * total as u64 - 1) / range) as u32
    }
    fn update(&mut self, cum: u32, freq: u32, total: u32) {
        let range = self.high as u64 - self.low as u64 + 1;
        self.high = (self.low as u64 + range * (cum + freq) as u64 / total as u64 - 1) as u32;
        self.low = (self.low as u64 + range * cum as u64 / total as u64) as u32;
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
            self.code = (self.code << 1) | self.next_bit();
        }
    }
}
struct Adaptive {
    counts: Vec<u32>,
    total: u32,
}
impl Adaptive {
    fn new(alphabet: usize) -> Self {
        Self {
            counts: vec![1; alphabet],
            total: alphabet as u32,
        }
    }
    fn cum(&self, sym: usize) -> (u32, u32) {
        (self.counts[..sym].iter().sum(), self.counts[sym])
    }
    fn bump(&mut self, sym: usize) {
        self.counts[sym] += 1;
        self.total += 1;
        if self.total >= 1 << 14 {
            self.total = 0;
            for c in &mut self.counts {
                *c = (*c + 1) >> 1;
                self.total += *c;
            }
        }
    }
    fn find(&self, cum: u32) -> (usize, u32, u32) {
        let mut acc = 0;
        for (i, &c) in self.counts.iter().enumerate() {
            if cum < acc + c {
                return (i, acc, c);
            }
            acc += c;
        }
        let last = self.counts.len() - 1;
        (last, self.total - self.counts[last], self.counts[last])
    }
}
// Byte-oriented range coder (Subbotin) with static frequencies:
// O(1) per symbol, ~entropy rate, orders of magnitude faster than
// bit-at-a-time arithmetic coding on multi-GB native tensors.
struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}
impl RangeEncoder {
    fn new() -> Self {
        Self {
            low: 0,
            range: 0xffff_ffff,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }
    fn shift_low(&mut self) {
        if self.low < 0xff00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xff;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00ff_ffff) << 8;
    }
    fn encode(&mut self, cum: u32, freq: u32, total: u32) {
        self.range /= total;
        self.low += cum as u64 * self.range as u64;
        self.range *= freq;
        while self.range < 0x0100_0000 {
            self.range <<= 8;
            self.shift_low();
        }
    }
    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}
struct RangeDecoder<'a> {
    code: u32,
    range: u32,
    data: &'a [u8],
    pos: usize,
}
impl<'a> RangeDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            code: 0,
            range: 0xffff_ffff,
            data,
            pos: 0,
        };
        for _ in 0..5 {
            d.code = (d.code << 8) | d.next();
        }
        d
    }
    fn next(&mut self) -> u32 {
        let b = if self.pos < self.data.len() {
            self.data[self.pos]
        } else {
            0
        };
        self.pos += 1;
        b as u32
    }
    fn cum_freq(&mut self, total: u32) -> u32 {
        self.range /= total;
        (self.code / self.range).min(total - 1)
    }
    fn update(&mut self, cum: u32, freq: u32) {
        self.code -= cum * self.range;
        self.range *= freq;
        while self.range < 0x0100_0000 {
            self.code = (self.code << 8) | self.next();
            self.range <<= 8;
        }
    }
}
pub fn arith_encode(symbols: &[u8], alphabet: usize) -> Vec<u8> {
    let mut counts = vec![1u32; alphabet];
    for &s in symbols {
        counts[s as usize] += 1;
    }
    let total: u32 = counts.iter().sum();
    let mut cum = vec![0u32; alphabet];
    for i in 1..alphabet {
        cum[i] = cum[i - 1] + counts[i - 1];
    }
    let mut enc = RangeEncoder::new();
    for &s in symbols {
        enc.encode(cum[s as usize], counts[s as usize], total);
    }
    let mut out = Vec::new();
    for c in &counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&enc.finish());
    out
}
pub fn arith_decode(data: &[u8], alphabet: usize, n: usize) -> Vec<u8> {
    let mut counts = vec![0u32; alphabet];
    for i in 0..alphabet {
        counts[i] = u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let total: u32 = counts.iter().sum();
    let mut cum = vec![0u32; alphabet];
    for i in 1..alphabet {
        cum[i] = cum[i - 1] + counts[i - 1];
    }
    let mut dec = RangeDecoder::new(&data[alphabet * 4..]);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let c = dec.cum_freq(total);
        let mut lo = 0usize;
        let mut hi = alphabet;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if cum[mid] <= c {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        dec.update(cum[lo], counts[lo]);
        out.push(lo as u8);
    }
    out
}

// ---------------------------------------------------------- seeded permutation
fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
/// Permute codes within each group using master-seed PRNG (seeded
/// whitening). Inverse applies the same permutation generation.
fn permute_groups(codes: &mut [i8], group: usize, seed: u64, inverse: bool) {
    permute_groups_at(codes, group, seed, inverse, 0)
}
pub fn permute_groups_at(
    codes: &mut [i8],
    group: usize,
    seed: u64,
    inverse: bool,
    group_offset: usize,
) {
    if group <= 1 {
        return;
    }
    // Stack buffers (group <= 256): no per-group allocation on
    // multi-billion-code tensors.
    let mut perm = [0usize; 256];
    let mut orig = [0i8; 256];
    for (gi, chunk) in codes.chunks_mut(group).enumerate() {
        let n = chunk.len();
        for i in 0..n {
            perm[i] = i;
        }
        let mut state =
            splitmix(seed ^ ((gi + group_offset) as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
        for i in (1..n).rev() {
            state = splitmix(state);
            let j = (state % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        orig[..n].copy_from_slice(chunk);
        if inverse {
            for dst in 0..n {
                chunk[perm[dst]] = orig[dst];
            }
        } else {
            for dst in 0..n {
                chunk[dst] = orig[perm[dst]];
            }
        }
    }
}

// ---------------------------------------------------------- GGUF reading
#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub ty: u32,
    pub offset: u64,
}
impl GgufTensorInfo {
    pub fn checked_numel(&self) -> Result<usize, String> {
        self.shape.iter().try_fold(1usize, |count, &dimension| {
            count.checked_mul(dimension)
                .ok_or_else(|| format!("gguf: tensor {} element count overflows", self.name))
        })
    }
    pub fn numel(&self) -> usize {
        self.checked_numel().unwrap_or(usize::MAX)
    }
}
pub struct GgufFile {
    pub path: String,
    pub file_bytes: u64,
    pub metadata_raw: Vec<u8>, // exact KV section bytes
    pub arch: String,
    pub name: String,
    pub hadamard_block: u32,
    pub hadamard_weights: std::collections::HashSet<String>,
    pub hadamard_inverse: std::collections::HashSet<String>,
    pub sign_widths: Vec<u64>,
    pub sign_values: Vec<i32>,
    pub tensors: Vec<GgufTensorInfo>,
    pub data_start: u64,
}
struct Reader<'a> {
    f: &'a mut std::fs::File,
    pos: u64,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<Vec<u8>, String> {
        if n > 512 * 1024 * 1024 {
            return Err("gguf: field too large".into());
        }
        let mut b = vec![0u8; n];
        self.f
            .read_exact(&mut b)
            .map_err(|_| "gguf: unexpected EOF".to_string())?;
        self.pos += n as u64;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        if n > 64 * 1024 * 1024 {
            return Err("gguf: string too long".into());
        }
        Ok(String::from_utf8_lossy(&self.take(n as usize)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<MetaVal, String> {
        Ok(match ty {
            0 | 7 => MetaVal::Num(self.take(1)?[0] as i64),
            1 => MetaVal::Num(self.take(1)?[0] as i8 as i64),
            2 => MetaVal::Num(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            3 => MetaVal::Num(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => MetaVal::Num(self.u32()? as i64),
            5 => MetaVal::Num(self.u32()? as i32 as i64),
            6 => {
                self.take(4)?;
                MetaVal::Other
            }
            8 => MetaVal::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > 8_000_000 {
                    return Err("gguf: metadata array too large".into());
                }
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                MetaVal::Arr(v)
            }
            10 => MetaVal::Num(self.u64()? as i64),
            11 => MetaVal::Num(self.u64()? as i64),
            12 => {
                self.take(8)?;
                MetaVal::Other
            }
            other => return Err(format!("gguf: unsupported metadata type {other}")),
        })
    }
}
enum MetaVal {
    Num(i64),
    Str(String),
    Arr(Vec<MetaVal>),
    Other,
}

pub fn open_gguf(path: &str) -> Result<GgufFile, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let file_bytes = f.metadata().map_err(|e| format!("inspect {path}: {e}"))?.len();
    let mut r = Reader { f: &mut f, pos: 0 };
    if r.take(4)? != b"GGUF" {
        return Err("gguf: bad magic".into());
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("gguf: version {version}"));
    }
    let tensor_count = r.u64()?;
    let kv_count = r.u64()?;
    if tensor_count > 1_000_000 || kv_count > 1_000_000 {
        return Err("gguf: implausible counts".into());
    }
    let kv_start = r.pos;
    let (mut arch, mut name) = (String::new(), String::new());
    let mut alignment = 32u64;
    let mut hadamard_block = 0u32;
    let mut hadamard_weights = std::collections::HashSet::new();
    let mut hadamard_inverse = std::collections::HashSet::new();
    let (mut sign_widths, mut sign_values) = (Vec::new(), Vec::new());
    for _ in 0..kv_count {
        let key = r.string()?;
        let ty = r.u32()?;
        let v = r.value(ty)?;
        match (key.as_str(), v) {
            ("general.architecture", MetaVal::Str(s)) => arch = s,
            ("general.name", MetaVal::Str(s)) => name = s,
            ("general.alignment", MetaVal::Num(n)) => alignment = n as u64,
            ("prism.hadamard.block_size", MetaVal::Num(n)) => hadamard_block = n as u32,
            ("prism.hadamard.weight_names", MetaVal::Arr(a)) => {
                for x in a {
                    if let MetaVal::Str(s) = x {
                        hadamard_weights.insert(s);
                    }
                }
            }
            ("prism.hadamard.inverse_weight_names", MetaVal::Arr(a)) => {
                for x in a {
                    if let MetaVal::Str(s) = x {
                        hadamard_inverse.insert(s);
                    }
                }
            }
            ("prism.hadamard.sign_widths", MetaVal::Arr(a)) => {
                for x in a {
                    if let MetaVal::Num(n) = x {
                        sign_widths.push(n as u64);
                    }
                }
            }
            ("prism.hadamard.sign_values", MetaVal::Arr(a)) => {
                for x in a {
                    if let MetaVal::Num(n) = x {
                        sign_values.push(n as i32);
                    }
                }
            }
            _ => {}
        }
    }
    let kv_end = r.pos;
    // Capture exact KV bytes for lossless metadata round-trip.
    let mut metadata_raw = vec![0u8; (kv_end - kv_start) as usize];
    r.f.seek(SeekFrom::Start(kv_start))
        .map_err(|e| e.to_string())?;
    r.f.read_exact(&mut metadata_raw)
        .map_err(|e| e.to_string())?;
    r.f.seek(SeekFrom::Start(kv_end))
        .map_err(|e| e.to_string())?;
    r.pos = kv_end;
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 4096 {
        return Err(format!("gguf: bad alignment {alignment}"));
    }
    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let tname = r.string()?;
        let nd = r.u32()?;
        if nd > 8 {
            return Err(format!("gguf: tensor {tname} ndim {nd}"));
        }
        let mut dims = Vec::new();
        for _ in 0..nd {
            dims.push(usize::try_from(r.u64()?)
                .map_err(|_| format!("gguf: tensor {tname} dimension exceeds this platform"))?);
        }
        dims.reverse();
        let ty = r.u32()?;
        let offset = r.u64()?;
        tensors.push(GgufTensorInfo {
            name: tname,
            shape: dims,
            ty,
            offset,
        });
    }
    let data_start = (r.pos + alignment - 1) / alignment * alignment;
    for tensor in &tensors {
        let numel = tensor.checked_numel()?;
        let byte_len = gguf_tensor_byte_len(tensor.ty, numel)?;
        let start = data_start.checked_add(tensor.offset)
            .ok_or_else(|| format!("gguf: tensor {} offset overflows", tensor.name))?;
        if start.checked_add(byte_len).is_none_or(|end| end > file_bytes) {
            return Err(format!("gguf: tensor {} payload exceeds source file", tensor.name));
        }
    }
    Ok(GgufFile {
        path: path.to_string(),
        file_bytes,
        metadata_raw,
        arch,
        name,
        hadamard_block,
        hadamard_weights,
        hadamard_inverse,
        sign_widths,
        sign_values,
        tensors,
        data_start,
    })
}

pub fn gguf_tensor_byte_len(ty: u32, numel: usize) -> Result<u64, String> {
    if let Some(nt) = GgufNativeType::from_id(ty) {
        return nt.byte_len(numel);
    }
    let n = u64::try_from(numel).map_err(|_| "gguf: tensor element count exceeds u64")?;
    Ok(match ty {
        0 => n.checked_mul(4).ok_or("gguf: F32 tensor byte length overflows")?,
        1 | 30 => n.checked_mul(2).ok_or("gguf: F16/BF16 tensor byte length overflows")?,
        8 => {
            if numel % 32 != 0 {
                return Err("Q8_0 numel not multiple of 32".into());
            }
            u64::try_from(numel / 32).ok()
                .and_then(|blocks| blocks.checked_mul(34))
                .ok_or("gguf: Q8_0 tensor byte length overflows")?
        }
        other => return Err(format!("gguf: unsupported tensor type {other}")),
    })
}

fn read_tensor_bytes(g: &GgufFile, t: &GgufTensorInfo) -> Result<Vec<u8>, String> {
    let len = gguf_tensor_byte_len(t.ty, t.checked_numel()?)?;
    let start = g.data_start.checked_add(t.offset)
        .ok_or_else(|| format!("gguf: tensor {} offset overflows", t.name))?;
    let allocation_len = usize::try_from(len)
        .map_err(|_| format!("gguf: tensor {} is too large for this platform", t.name))?;
    if start.checked_add(len).is_none_or(|end| end > g.file_bytes) {
        return Err(format!("gguf: tensor {} payload exceeds source file", t.name));
    }
    let mut f = std::fs::File::open(&g.path).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
    let mut b = vec![0u8; allocation_len];
    f.read_exact(&mut b)
        .map_err(|e| format!("read {}: {e}", t.name))?;
    Ok(b)
}

// ---------------------------------------------------------- seeded container
#[derive(Clone, Debug)]
pub struct NativeSeedTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub gguf_ty: u32,
    /// 0 none, 1 hadamard-folded, 2 hadamard-inverse (embedding)
    pub transform: u8,
    pub block_width: u32,
    pub offset: u64,
    pub byte_len: u64,
}
impl NativeSeedTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}
pub struct NativeSeedReport {
    pub source_bytes: u64,
    pub seeded_bytes: u64,
    pub weights: usize,
    pub source_bpw: f64,
    pub seeded_bpw: f64,
    pub native_weights: usize,
    pub native_seeded_bytes: u64,
    pub native_bpw: f64,
    pub tensors: usize,
    pub seconds: f64,
    pub arch: String,
    pub hadamard_tensors: usize,
}

/// Order-preserving parallel map over chunk jobs (4 scoped threads).
fn parallel_map<T, R, F>(jobs: Vec<T>, f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(T) -> R + Sync,
{
    if jobs.len() <= 1 {
        return jobs.into_iter().map(f).collect();
    }
    let nthreads = 4usize.min(jobs.len());
    let mut buckets: Vec<Vec<(usize, T)>> = (0..nthreads).map(|_| Vec::new()).collect();
    for (i, job) in jobs.into_iter().enumerate() {
        buckets[i % nthreads].push((i, job));
    }
    let f = &f;
    let mut results: Vec<(usize, R)> = std::thread::scope(|scope| {
        let handles: Vec<_> = buckets
            .into_iter()
            .map(|bucket| {
                scope.spawn(move || {
                    bucket
                        .into_iter()
                        .map(|(i, job)| (i, f(job)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    results.sort_by_key(|(i, _)| *i);
    results.into_iter().map(|(_, r)| r).collect()
}

fn encode_tensor_payload(
    g: &GgufFile,
    t: &GgufTensorInfo,
    tensor_idx: usize,
) -> Result<Vec<u8>, String> {
    let raw = read_tensor_bytes(g, t)?;
    let seed = MASTER_SEED ^ (tensor_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::new();
    if let Some(nt) = GgufNativeType::from_id(t.ty) {
        let group = if nt.group() == 0 { 128 } else { nt.group() };
        let alphabet = match nt.kind() {
            NativeKind::Binary => 2,
            NativeKind::TernaryDense => 3,
            _ => 4,
        };
        // Chunked decode+permute+encode bounds RAM on 1B+ tensors.
        // I2_S scale trailer handled separately; codes region is raw[..numel/4].
        let mut scales: Vec<u16> = Vec::new();
        let mut i2_scale: Option<f32> = None;
        let bpc = nt.byte_len(group)? as usize;
        let numel = t.numel();
        let mut jobs = Vec::new();
        let mut done = 0usize;
        while done < numel {
            let want = CHUNK_CODES.min(numel - done);
            jobs.push((done, want));
            done += want;
        }
        let raw_ref = &raw;
        let results = parallel_map(jobs, |(done, want)| {
            let (mut codes, cscales, ci2) = if nt == GgufNativeType::I2S {
                let part = &raw_ref[done / 4..(done + want) / 4];
                let mut buf = part.to_vec();
                buf.extend_from_slice(&raw_ref[numel / 4..numel / 4 + 4]);
                decode_gguf_native_ex(nt, &buf, want)?
            } else {
                let start = done / group * bpc;
                let end = (done + want) / group * bpc;
                decode_gguf_native_ex(nt, &raw_ref[start..end], want)?
            };
            permute_groups_at(&mut codes, group, seed, false, done / group);
            // Binary codes {-1,+1} map to symbols {0,1}; ternary
            // {-1,0,+1} (and PQ2_0 +2) map to {0,1,2} ({0..3}).
            let syms: Vec<u8> = codes
                .iter()
                .map(|&c| {
                    if alphabet == 2 {
                        ((c + 1) / 2) as u8
                    } else {
                        (c + 1) as u8
                    }
                })
                .collect();
            Ok::<_, String>((arith_encode(&syms, alphabet), cscales, ci2))
        });
        let mut chunks = Vec::new();
        for r in results {
            let (chunk, cscales, ci2) = r?;
            if ci2.is_some() {
                i2_scale = ci2;
            }
            scales.extend_from_slice(&cscales);
            chunks.push(chunk);
        }
        out.push(0u8); // mode 0 = seeded codes
        out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for c in &chunks {
            out.extend_from_slice(&(c.len() as u32).to_le_bytes());
            out.extend_from_slice(c);
        }
        // scales: f16 streams split even/odd bytes; I2_S single f32.
        if let Some(s) = i2_scale {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&s.to_le_bytes());
        } else {
            let sb: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
            let even: Vec<u8> = sb.iter().step_by(2).copied().collect();
            let odd: Vec<u8> = sb.iter().skip(1).step_by(2).copied().collect();
            for stream in [arith_encode(&even, 256), arith_encode(&odd, 256)] {
                out.extend_from_slice(&(stream.len() as u32).to_le_bytes());
                out.extend_from_slice(&stream);
            }
            out.extend_from_slice(&(scales.len() as u32).to_le_bytes());
        }
    } else if raw.len() > 1 << 20 {
        // Dense exact, chunked (8 MiB) even/odd byte streams: bounds RAM
        // on 600+ MB embedding/head tensors. Mode 3.
        out.push(3u8);
        let nchunks = (raw.len() + (8 << 20) - 1) / (8 << 20);
        out.extend_from_slice(&(nchunks as u32).to_le_bytes());
        let parts: Vec<&[u8]> = raw.chunks(8 << 20).collect();
        for (plen, e, o) in parallel_map(parts, |part| {
            let even: Vec<u8> = part.iter().step_by(2).copied().collect();
            let odd: Vec<u8> = part.iter().skip(1).step_by(2).copied().collect();
            (
                part.len(),
                arith_encode(&even, 256),
                arith_encode(&odd, 256),
            )
        }) {
            out.extend_from_slice(&(plen as u32).to_le_bytes());
            out.extend_from_slice(&(e.len() as u32).to_le_bytes());
            out.extend_from_slice(&e);
            out.extend_from_slice(&(o.len() as u32).to_le_bytes());
            out.extend_from_slice(&o);
        }
    } else {
        // Dense exact: byte arithmetic, even/odd streams, raw fallback.
        let even: Vec<u8> = raw.iter().step_by(2).copied().collect();
        let odd: Vec<u8> = raw.iter().skip(1).step_by(2).copied().collect();
        let (e, o) = (arith_encode(&even, 256), arith_encode(&odd, 256));
        if e.len() + o.len() + 9 < raw.len() {
            out.push(1u8);
            out.extend_from_slice(&(e.len() as u32).to_le_bytes());
            out.extend_from_slice(&e);
            out.extend_from_slice(&(o.len() as u32).to_le_bytes());
            out.extend_from_slice(&o);
        } else {
            out.push(2u8);
            out.extend_from_slice(&raw);
        }
    }
    Ok(out)
}

fn decode_tensor_payload(
    t: &NativeSeedTensor,
    payload: &[u8],
    tensor_idx: usize,
) -> Result<(Vec<i8>, Vec<u16>, Option<f32>, Vec<u8>), String> {
    // Returns (codes, scales, i2_scale, dense_bytes); one side empty.
    let seed = MASTER_SEED ^ (tensor_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut pos = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        if pos + n > payload.len() {
            return Err("native_seed: truncated payload".into());
        }
        let s = &payload[pos..pos + n];
        pos += n;
        Ok(s)
    };
    let mode = take(1)?[0];
    match mode {
        0 => {
            let nt = GgufNativeType::from_id(t.gguf_ty)
                .ok_or("native_seed: mode0 on non-native tensor")?;
            let alphabet = match nt.kind() {
                NativeKind::Binary => 2,
                NativeKind::TernaryDense => 3,
                _ => 4,
            };
            let nchunks = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let mut jobs = Vec::new();
            let mut scheduled = 0usize;
            for _ in 0..nchunks {
                let len = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
                let stream = take(len)?.to_vec();
                let want = CHUNK_CODES.min(t.numel() - scheduled);
                scheduled += want;
                jobs.push((stream, want));
            }
            let mut codes: Vec<i8> = Vec::with_capacity(t.numel());
            for part in parallel_map(jobs, |(stream, want)| {
                arith_decode(&stream, alphabet, want)
                    .iter()
                    .map(|&s| {
                        if alphabet == 2 {
                            s as i8 * 2 - 1
                        } else {
                            s as i8 - 1
                        }
                    })
                    .collect::<Vec<i8>>()
            }) {
                codes.extend_from_slice(&part);
            }
            if codes.len() != t.numel() {
                return Err(format!(
                    "native_seed: {} codes {} != {}",
                    t.name,
                    codes.len(),
                    t.numel()
                ));
            }
            let group = if nt.group() == 0 { 128 } else { nt.group() };
            permute_groups(&mut codes, group, seed, true);
            if nt == GgufNativeType::I2S {
                let _n = u32::from_le_bytes(take(4)?.try_into().unwrap());
                let s = f32::from_le_bytes(take(4)?.try_into().unwrap());
                Ok((codes, Vec::new(), Some(s), Vec::new()))
            } else {
                let elen = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
                let even_s = take(elen)?.to_vec();
                let olen = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
                let odd_s = take(olen)?.to_vec();
                let nscales = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
                let even = arith_decode(&even_s, 256, nscales);
                let odd = arith_decode(&odd_s, 256, nscales);
                let scales: Vec<u16> = (0..nscales)
                    .map(|i| u16::from_le_bytes([even[i], odd[i]]))
                    .collect();
                Ok((codes, scales, None, Vec::new()))
            }
        }
        1 => {
            let raw_len = gguf_tensor_byte_len(t.gguf_ty, t.numel())? as usize;
            let elen = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let even_s = take(elen)?.to_vec();
            let olen = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let odd_s = take(olen)?.to_vec();
            let even = arith_decode(&even_s, 256, (raw_len + 1) / 2);
            let odd = arith_decode(&odd_s, 256, raw_len / 2);
            let mut raw = vec![0u8; raw_len];
            for i in 0..even.len() {
                raw[2 * i] = even[i];
            }
            for i in 0..odd.len() {
                raw[2 * i + 1] = odd[i];
            }
            Ok((Vec::new(), Vec::new(), None, raw))
        }
        2 => Ok((Vec::new(), Vec::new(), None, payload[1..].to_vec())),
        3 => {
            let nchunks = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let mut jobs = Vec::new();
            for _ in 0..nchunks {
                let part_len = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
                let elen = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
                let even_s = take(elen)?.to_vec();
                let olen = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
                let odd_s = take(olen)?.to_vec();
                jobs.push((part_len, even_s, odd_s));
            }
            let mut raw = Vec::new();
            for part in parallel_map(jobs, |(part_len, even_s, odd_s)| {
                let even = arith_decode(&even_s, 256, (part_len + 1) / 2);
                let odd = arith_decode(&odd_s, 256, part_len / 2);
                let mut part = vec![0u8; part_len];
                for i in 0..even.len() {
                    part[2 * i] = even[i];
                }
                for i in 0..odd.len() {
                    part[2 * i + 1] = odd[i];
                }
                part
            }) {
                raw.extend_from_slice(&part);
            }
            Ok((Vec::new(), Vec::new(), None, raw))
        }
        other => Err(format!("native_seed: unknown payload mode {other}")),
    }
}

/// Seed a native GGUF into KEIMNSD1 at <= native bpw, lossless.
pub fn seed_native_gguf(input: &str, output: &str) -> Result<NativeSeedReport, String> {
    let start = std::time::Instant::now();
    let g = open_gguf(input)?;
    let tmp_path = format!("{output}.payload.tmp");
    let mut tmp = std::fs::File::create(&tmp_path).map_err(|e| e.to_string())?;
    let mut payload_lens: Vec<u64> = Vec::new();
    let (mut native_weights, mut native_bytes) = (0usize, 0u64);
    let mut hadamard_tensors = 0usize;
    for (i, t) in g.tensors.iter().enumerate() {
        let p = encode_tensor_payload(&g, t, i)?;
        if GgufNativeType::from_id(t.ty).is_some() {
            native_weights += t.numel();
            native_bytes += p.len() as u64;
        }
        if g.hadamard_weights.contains(&t.name) {
            hadamard_tensors += 1;
        }
        tmp.write_all(&p).map_err(|e| e.to_string())?;
        payload_lens.push(p.len() as u64);
    }
    drop(tmp);
    // Header
    let mut header = Vec::new();
    header.extend_from_slice(NATIVE_SEED_MAGIC);
    header.extend_from_slice(&1u32.to_le_bytes());
    header.extend_from_slice(&MASTER_SEED.to_le_bytes());
    header.extend_from_slice(&(g.metadata_raw.len() as u64).to_le_bytes());
    header.extend_from_slice(&g.metadata_raw);
    header.extend_from_slice(&(g.tensors.len() as u64).to_le_bytes());
    let mut offset = 0u64; // filled after header size known; two-pass below
    let mut table_len = 0usize;
    for t in &g.tensors {
        table_len += 4 + t.name.len() + 4 + t.shape.len() * 8 + 4 + 1 + 4 + 8 + 8;
    }
    offset = (header.len() + table_len) as u64;
    for (t, plen) in g.tensors.iter().zip(payload_lens.iter()) {
        header.extend_from_slice(&(t.name.len() as u32).to_le_bytes());
        header.extend_from_slice(t.name.as_bytes());
        header.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for d in &t.shape {
            header.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        header.extend_from_slice(&t.ty.to_le_bytes());
        let transform = if g.hadamard_weights.contains(&t.name) {
            1
        } else if g.hadamard_inverse.contains(&t.name) {
            2
        } else {
            0
        };
        header.push(transform);
        header.extend_from_slice(&g.hadamard_block.to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
        header.extend_from_slice(&plen.to_le_bytes());
        offset += plen;
    }
    let mut out = std::fs::File::create(output).map_err(|e| format!("create {output}: {e}"))?;
    out.write_all(&header).map_err(|e| e.to_string())?;
    {
        let mut tmp = std::fs::File::open(&tmp_path).map_err(|e| e.to_string())?;
        std::io::copy(&mut tmp, &mut out).map_err(|e| e.to_string())?;
    }
    let _ = std::fs::remove_file(&tmp_path);
    let seeded_bytes = offset;
    let weights: usize = g.tensors.iter().map(|t| t.numel()).sum();
    Ok(NativeSeedReport {
        source_bytes: g.file_bytes,
        seeded_bytes,
        weights,
        source_bpw: g.file_bytes as f64 * 8.0 / weights as f64,
        seeded_bpw: seeded_bytes as f64 * 8.0 / weights as f64,
        native_weights,
        native_seeded_bytes: native_bytes,
        native_bpw: if native_weights > 0 {
            native_bytes as f64 * 8.0 / native_weights as f64
        } else {
            0.0
        },
        tensors: g.tensors.len(),
        seconds: start.elapsed().as_secs_f64(),
        arch: g.arch.clone(),
        hadamard_tensors,
    })
}

pub struct NativeSeedFile {
    pub tensors: Vec<NativeSeedTensor>,
    pub metadata_raw: Vec<u8>,
    pub path: String,
    pub file_bytes: u64,
}
pub fn open_native_seed(path: &str) -> Result<NativeSeedFile, String> {
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    // Header = magic..table; metadata ~11MB max in practice. Read a
    // bounded front slice, growing if table extends beyond it.
    let front = (64 * 1024 * 1024u64).min(file_bytes) as usize;
    let mut bytes = vec![0u8; front];
    {
        let mut f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        f.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    }
    let mut pos = 0usize;
    let mut take = |n: usize, bytes: &[u8]| -> Result<Vec<u8>, String> {
        if pos + n > bytes.len() {
            return Err("native_seed: truncated".into());
        }
        let s = bytes[pos..pos + n].to_vec();
        pos += n;
        Ok(s)
    };
    if take(8, &bytes)? != NATIVE_SEED_MAGIC {
        return Err("native_seed: bad magic".into());
    }
    let version = u32::from_le_bytes(take(4, &bytes)?.try_into().unwrap());
    if version != 1 {
        return Err(format!("native_seed: version {version}"));
    }
    let _seed = u64::from_le_bytes(take(8, &bytes)?.try_into().unwrap());
    let meta_len = u64::from_le_bytes(take(8, &bytes)?.try_into().unwrap()) as usize;
    let metadata_raw = take(meta_len, &bytes)?;
    let n = u64::from_le_bytes(take(8, &bytes)?.try_into().unwrap()) as usize;
    if n > 1_000_000 {
        return Err("native_seed: implausible tensor count".into());
    }
    let mut tensors = Vec::new();
    for _ in 0..n {
        let name_len = u32::from_le_bytes(take(4, &bytes)?.try_into().unwrap()) as usize;
        let name = String::from_utf8_lossy(&take(name_len, &bytes)?).into_owned();
        let nd = u32::from_le_bytes(take(4, &bytes)?.try_into().unwrap()) as usize;
        let mut shape = Vec::new();
        for _ in 0..nd {
            shape.push(u64::from_le_bytes(take(8, &bytes)?.try_into().unwrap()) as usize);
        }
        let gguf_ty = u32::from_le_bytes(take(4, &bytes)?.try_into().unwrap());
        let transform = take(1, &bytes)?[0];
        let block_width = u32::from_le_bytes(take(4, &bytes)?.try_into().unwrap());
        let offset = u64::from_le_bytes(take(8, &bytes)?.try_into().unwrap());
        let byte_len = u64::from_le_bytes(take(8, &bytes)?.try_into().unwrap());
        if offset + byte_len > file_bytes {
            return Err(format!("native_seed: tensor {name} out of range"));
        }
        tensors.push(NativeSeedTensor {
            name,
            shape,
            gguf_ty,
            transform,
            block_width,
            offset,
            byte_len,
        });
    }
    Ok(NativeSeedFile {
        tensors,
        metadata_raw,
        path: path.to_string(),
        file_bytes,
    })
}

/// Verify seeded file reconstructs source GGUF bit-exactly (codes,
/// scales, dense bytes, metadata). Returns report of seeded file.
pub fn verify_native_seed(source: &str, seeded: &str) -> Result<NativeSeedReport, String> {
    let start = std::time::Instant::now();
    let g = open_gguf(source)?;
    let s = open_native_seed(seeded)?;
    if s.metadata_raw != g.metadata_raw {
        return Err("verify: metadata KV bytes differ".into());
    }
    if s.tensors.len() != g.tensors.len() {
        return Err("verify: tensor count differs".into());
    }
    let mut seeded_file = std::fs::File::open(seeded).map_err(|e| e.to_string())?;
    let (mut native_weights, mut native_bytes) = (0usize, 0u64);
    let mut hadamard_tensors = 0usize;
    for (i, (gt, st)) in g.tensors.iter().zip(s.tensors.iter()).enumerate() {
        if gt.name != st.name || gt.shape != st.shape || gt.ty != st.gguf_ty {
            return Err(format!("verify: tensor {i} table mismatch"));
        }
        if st.transform == 1 {
            hadamard_tensors += 1;
        }
        let mut payload = vec![0u8; st.byte_len as usize];
        seeded_file
            .seek(SeekFrom::Start(st.offset))
            .map_err(|e| e.to_string())?;
        seeded_file
            .read_exact(&mut payload)
            .map_err(|e| e.to_string())?;
        let (codes, scales, i2, dense) = decode_tensor_payload(st, &payload, i)?;
        let raw = read_tensor_bytes(&g, gt)?;
        if let Some(nt) = GgufNativeType::from_id(gt.ty) {
            native_weights += gt.numel();
            native_bytes += st.byte_len;
            let (scodes, sscales, si2) = decode_gguf_native_ex(nt, &raw, gt.numel())?;
            if codes != scodes {
                return Err(format!("verify: {} codes differ", gt.name));
            }
            if scales != sscales {
                return Err(format!("verify: {} scales differ", gt.name));
            }
            if i2.map(|v| v.to_bits()) != si2.map(|v| v.to_bits()) {
                return Err(format!("verify: {} I2_S scale differs", gt.name));
            }
        } else if dense != raw {
            return Err(format!("verify: {} dense bytes differ", gt.name));
        }
    }
    let weights: usize = g.tensors.iter().map(|t| t.numel()).sum();
    Ok(NativeSeedReport {
        source_bytes: g.file_bytes,
        seeded_bytes: s.file_bytes,
        weights,
        source_bpw: g.file_bytes as f64 * 8.0 / weights as f64,
        seeded_bpw: s.file_bytes as f64 * 8.0 / weights as f64,
        native_weights,
        native_seeded_bytes: native_bytes,
        native_bpw: if native_weights > 0 {
            native_bytes as f64 * 8.0 / native_weights as f64
        } else {
            0.0
        },
        tensors: g.tensors.len(),
        seconds: start.elapsed().as_secs_f64(),
        arch: g.arch.clone(),
        hadamard_tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arith_roundtrip() {
        for (alpha, n) in [
            (2usize, 100_000usize),
            (3, 100_000),
            (4, 50_000),
            (256, 50_000),
        ] {
            let syms: Vec<u8> = (0..n)
                .map(|i| {
                    let v = splitmix(i as u64 * 2654435761);
                    // skewed distribution
                    if v % 10 < 6 {
                        (1 % alpha) as u8
                    } else {
                        (v % alpha as u64) as u8
                    }
                })
                .collect();
            let enc = arith_encode(&syms, alpha);
            let dec = arith_decode(&enc, alpha, n);
            let first_diff = dec.iter().zip(syms.iter()).position(|(a, b)| a != b);
            assert_eq!(
                first_diff,
                None,
                "alpha {alpha} first_diff {first_diff:?} enc {}",
                enc.len()
            );
            if alpha == 3 {
                // entropy of skewed ternary << 1.585bpw packed
                assert!(enc.len() * 8 < n * 2, "coded {} bytes", enc.len());
            }
        }
    }
    #[test]
    fn permutation_inverse() {
        let mut codes: Vec<i8> = (0..1280).map(|i| (i % 3) as i8 - 1).collect();
        let orig = codes.clone();
        permute_groups(&mut codes, 128, MASTER_SEED, false);
        assert_ne!(codes, orig);
        permute_groups(&mut codes, 128, MASTER_SEED, true);
        assert_eq!(codes, orig);
    }
    #[test]
    fn gguf_native_decoders_synthetic() {
        // Q1_0: scale + bits
        let mut blk = vec![0u8; 18];
        blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        blk[2] = 0b1010_0101;
        let (codes, scales) = decode_gguf_native(GgufNativeType::Q1_0, &blk, 128).unwrap();
        assert_eq!(scales.len(), 1);
        assert_eq!(&codes[..8], &[1, -1, 1, -1, -1, 1, -1, 1]);
        // PQ2_0 code 3 => +2
        let mut blk = vec![0u8; 34];
        blk[2] = 0b1110_0100; // q = 0,1,2,3
        let (codes, _) = decode_gguf_native(GgufNativeType::Pq2_0, &blk, 128).unwrap();
        assert_eq!(&codes[..4], &[-1, 0, 1, 2]);
        // TQ2_0 ggml order
        let mut blk = vec![0u8; 66];
        blk[0] = 0b1110_0100;
        let (codes, _) = decode_gguf_native(GgufNativeType::Tq2_0, &blk, 256).unwrap();
        assert_eq!(codes[0], -1);
        assert_eq!(codes[32], 0);
        assert_eq!(codes[64], 1);
        assert_eq!(codes[96], 2);
        // PTQ1_0 / TQ1_0 trit packing: byte for codes [2,1,0,...] base3
        // ggml quantize packs q = sum xi*3^(4-n) scaled; dequant trick
        // must invert: build via known byte 242 = all 2s (3^5-1)
        let mut blk = vec![255u8; 28]; // scaled all-2 trits
        blk[24] = 253;
        blk[25] = 253; // qh: 4 trits scaled differently
        blk[26..28].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        let (codes, scales) = decode_gguf_native(GgufNativeType::Ptq1_0, &blk, 128).unwrap();
        assert!(codes.iter().all(|&c| c == 1), "all +1: {:?}", codes);
        assert_eq!(f16_to_f32(scales[0]), 0.25);
        let mut blk = vec![0u8; 54];
        let (codes, _) = decode_gguf_native(GgufNativeType::Tq1_0, &blk, 256).unwrap();
        assert!(codes.iter().all(|&c| c == -1));
        // I2_S packing + trailing f32 scale
        let mut data = vec![0u8; 128 / 4 + 4];
        data[0] = 0b10_01_00_10; // j=0..3 groups: q at shifts 6,4,2,0
        data[32..36].copy_from_slice(&0.125f32.to_le_bytes());
        let (codes, _, scale) = decode_gguf_native_ex(GgufNativeType::I2S, &data, 128).unwrap();
        assert_eq!(scale, Some(0.125));
        assert_eq!(codes[0], 1);
        assert_eq!(codes[32], 0);
        assert_eq!(codes[64], -1);
        assert_eq!(codes[96], 1);
        // fail closed
        assert!(decode_gguf_native(GgufNativeType::Q1_0, &[0u8; 17], 128).is_err());
        assert!(GgufNativeType::from_id(99).is_none());
        assert!(gguf_tensor_byte_len(99, 128).is_err());
    }
    #[test]
    fn hadamard_roundtrip_and_refusal() {
        let x: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.01).sin()).collect();
        let signs: Vec<f32> = (0..1024)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let y = hadamard_activate(&x, &signs, 1024).unwrap();
        let back = hadamard_inverse_row(&y, &signs, 1024).unwrap();
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
        // folded matvec refuses without signs
        let codes = vec![1i8; 128];
        let scales = vec![f32_to_f16(0.5)];
        assert!(native_matvec_folded(
            &codes,
            &scales,
            128,
            1,
            128,
            &vec![1f32; 128],
            WeightTransform::Hadamard { block_width: 128 },
            &[]
        )
        .is_err());
        let y = native_matvec_folded(
            &codes,
            &scales,
            128,
            1,
            128,
            &vec![1f32; 128],
            WeightTransform::Hadamard { block_width: 128 },
            &vec![1f32; 128],
        )
        .unwrap();
        // H*(1..) first component = sqrt(128); W row all +0.5 => 0.5*sqrt(128)
        assert!((y[0] - 0.5 * (128f32).sqrt()).abs() < 1e-3, "{}", y[0]);
    }
}
