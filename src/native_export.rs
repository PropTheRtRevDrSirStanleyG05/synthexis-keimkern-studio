//! Export seeded native models (.keimnsd, KEIMNSD1) back to GGUF, and
//! verify the export against the seeded file. Stanley 2026-12-12.
//!
//! Two modes:
//! - `Exact`: reconstruct the original GGUF tensor types (Q1_0=41,
//!   TQ1_0=34, TQ2_0=35, I2_S=36, PQ2_0=142, PTQ1_0=143, dense
//!   F32/F16/BF16/Q8_0) and the original metadata KV bytes verbatim.
//!   Codes, f16 scale bits, dense bytes and metadata are bit-exact;
//!   only tensor offsets/padding and (for base-3 packing, where 13 of
//!   256 byte values are duplicate encodings) the choice among
//!   equivalent trit bytes may differ from the source file. This file
//!   runs wherever the original ran: PrismML fork for Bonsai
//!   PTQ1_0+Hadamard, DeepGrove/stamsam fork for Maple arch, bitnet.cpp
//!   fork for BitNet I2_S (type 36 is unused in upstream ggml).
//! - `Stock`: reblock to tensor types upstream llama.cpp runs, keeping
//!   metadata (incl. prism.hadamard.*) verbatim:
//!   PTQ1_0/PQ2_0 (g128) -> Q2_0 (type 42, g64, scale duplicated per
//!   half-group, codes exact): upstream llama.cpp b11556+ merged the
//!   Hadamard activation runtime (ggml-org/llama.cpp#29600), so Bonsai
//!   Q2_0 is the stock-runnable packing (PrismML formats doc).
//!   I2_S -> TQ2_0 (type 35, g256): codes exact, per-tensor f32 scale
//!   rounded to f16 per block (relative error reported, ~1e-4 max).
//!   Arch `maple` has no upstream runtime at any tensor type, so
//!   Stock refuses it instead of emitting a file stock cannot load.
//!
//! Streaming: payload chunks (4M codes) are arithmetic-decoded in
//! parallel batches of 4 and encoded/written sequentially; dense
//! tensors stream in 8 MiB chunks. Peak extra RAM is bounded by the
//! batch plus one tensor's scale table, independent of model size.
//! Every encoded chunk is re-decoded and compared to the source codes
//! before writing (exactness is checked during export, not assumed);
//! `verify_export` independently re-opens both files and compares
//! codes/scales/dense/metadata with cosine accumulation.
//!
//! Standalone pattern (lib.rs registration deferred, parallel edits):
//! examples/native_export.rs #[path]-includes native_lowbit + native_seed +
//! this file; tests: rustc --edition=2021 --test examples/native_export.rs

use crate::native_lowbit::*;
use crate::native_seed::{
    arith_decode, open_native_seed, permute_groups_at, NativeSeedFile, NativeSeedTensor,
    CHUNK_CODES, MASTER_SEED,
};
use std::io::{Read, Seek, SeekFrom, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportMode {
    Exact,
    Stock,
}

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        8 => "Q8_0",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        36 => "I2_S",
        41 => "Q1_0",
        42 => "Q2_0",
        142 => "PQ2_0",
        143 => "PTQ1_0",
        _ => "UNKNOWN",
    }
}

pub fn gguf_byte_len(ty: u32, numel: usize) -> Result<u64, String> {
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
        42 => {
            if numel % 64 != 0 {
                return Err("Q2_0 numel not multiple of 64".into());
            }
            u64::try_from(numel / 64).ok()
                .and_then(|blocks| blocks.checked_mul(18))
                .ok_or("gguf: Q2_0 tensor byte length overflows")?
        }
        other => return Err(format!("unsupported gguf tensor type {other}")),
    })
}

fn stock_type(arch: &str, ty: u32) -> Result<u32, String> {
    if arch == "maple" {
        return Err("stock export refused: arch 'maple' exists only in the \
                    DeepGrove/stamsam llama.cpp fork (no upstream runtime at \
                    any tensor type); use exact export for the fork"
            .into());
    }
    Ok(match ty {
        142 | 143 => 42, // PQ2_0/PTQ1_0 g128 -> Q2_0 g64 (Hadamard metadata kept)
        36 => 35,        // I2_S -> TQ2_0
        other => other,
    })
}

// ------------------------------------------------------------- metadata KV
#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(u32, Vec<Meta>),
    U64(u64),
    I64(i64),
    F64(f64),
}
impl Meta {
    pub fn as_str(&self) -> Option<&str> {
        if let Meta::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Meta::U8(v) => Some(*v as i64),
            Meta::I8(v) => Some(*v as i64),
            Meta::U16(v) => Some(*v as i64),
            Meta::I16(v) => Some(*v as i64),
            Meta::U32(v) => Some(*v as i64),
            Meta::I32(v) => Some(*v as i64),
            Meta::U64(v) => Some(*v as i64),
            Meta::I64(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Meta::F32(v) => Some(*v as f64),
            Meta::F64(v) => Some(*v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_str_arr(&self) -> Option<Vec<String>> {
        if let Meta::Arr(_, items) = self {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(it.as_str()?.to_string());
            }
            Some(out)
        } else {
            None
        }
    }
}

pub fn parse_metadata(raw: &[u8]) -> Result<Vec<(String, Meta)>, String> {
    struct P<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl<'a> P<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
            let end = self.pos.checked_add(n)
                .filter(|&end| end <= self.b.len())
                .ok_or_else(|| "metadata: truncated or length overflow".to_string())?;
            let s = &self.b[self.pos..end];
            self.pos = end;
            Ok(s)
        }
        fn u32(&mut self) -> Result<u32, String> {
            Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
        }
        fn u64(&mut self) -> Result<u64, String> {
            Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
        }
        fn string(&mut self) -> Result<String, String> {
            let n = usize::try_from(self.u64()?)
                .map_err(|_| "metadata: string length exceeds this platform")?;
            Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
        }
        fn value(&mut self, ty: u32) -> Result<Meta, String> {
            Ok(match ty {
                0 => Meta::U8(self.take(1)?[0]),
                1 => Meta::I8(self.take(1)?[0] as i8),
                2 => Meta::U16(u16::from_le_bytes(self.take(2)?.try_into().unwrap())),
                3 => Meta::I16(i16::from_le_bytes(self.take(2)?.try_into().unwrap())),
                4 => Meta::U32(self.u32()?),
                5 => Meta::I32(self.u32()? as i32),
                6 => Meta::F32(f32::from_bits(self.u32()?)),
                7 => Meta::Bool(self.take(1)?[0] != 0),
                8 => Meta::Str(self.string()?),
                9 => {
                    let et = self.u32()?;
                    let n = usize::try_from(self.u64()?)
                        .map_err(|_| "metadata: array length exceeds this platform")?;
                    if n > 16_000_000 || n > self.b.len().saturating_sub(self.pos) {
                        return Err("metadata: array too large or truncated".into());
                    }
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(self.value(et)?);
                    }
                    Meta::Arr(et, v)
                }
                10 => Meta::U64(self.u64()?),
                11 => Meta::I64(self.u64()? as i64),
                12 => Meta::F64(f64::from_bits(self.u64()?)),
                other => return Err(format!("metadata: unsupported type {other}")),
            })
        }
    }
    let mut p = P { b: raw, pos: 0 };
    let mut out = Vec::new();
    while p.pos < raw.len() {
        let key = p.string()?;
        let ty = p.u32()?;
        let v = p.value(ty)?;
        out.push((key, v));
    }
    Ok(out)
}

pub fn meta_get<'a>(kv: &'a [(String, Meta)], key: &str) -> Option<&'a Meta> {
    kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

// ------------------------------------------------------------- GGUF reader
#[derive(Clone, Debug)]
pub struct GgufTensor {
    pub name: String,
    pub shape: Vec<usize>, // row-major as in .keimnsd (file dims reversed)
    pub ty: u32,
    pub offset: u64, // relative to data_start
}
impl GgufTensor {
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
pub struct Gguf {
    pub path: String,
    pub file_bytes: u64,
    pub metadata_raw: Vec<u8>,
    pub kv: Vec<(String, Meta)>,
    pub tensors: Vec<GgufTensor>,
    pub data_start: u64,
}
impl Gguf {
    pub fn arch(&self) -> String {
        meta_get(&self.kv, "general.architecture")
            .and_then(|m| m.as_str())
            .unwrap_or("")
            .to_string()
    }
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn read_tensor(&self, t: &GgufTensor) -> Result<Vec<u8>, String> {
        let numel = t.checked_numel()?;
        let len = gguf_byte_len(t.ty, numel)?;
        let start = self.data_start.checked_add(t.offset)
            .ok_or_else(|| format!("gguf: tensor {} offset overflows", t.name))?;
        let _end = start.checked_add(len)
            .filter(|&end| end <= self.file_bytes)
            .ok_or_else(|| format!("gguf: tensor {} payload exceeds source file", t.name))?;
        let allocation_len = usize::try_from(len)
            .map_err(|_| format!("gguf: tensor {} is too large for this platform", t.name))?;
        let mut f = std::fs::File::open(&self.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
        let mut b = vec![0u8; allocation_len];
        f.read_exact(&mut b)
            .map_err(|e| format!("read {}: {e}", t.name))?;
        Ok(b)
    }
}

pub fn open_gguf2(path: &str) -> Result<Gguf, String> {
    let file_bytes = std::fs::metadata(path).map_err(|e| format!("inspect {path}: {e}"))?.len();
    let front = (64 * 1024 * 1024u64).min(file_bytes) as usize;
    let mut head = vec![0u8; front];
    {
        let mut f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        f.read_exact(&mut head).map_err(|e| e.to_string())?;
    }
    let mut pos = 0usize;
    fn take(head: &[u8], pos: &mut usize, n: usize) -> Result<Vec<u8>, String> {
        let end = (*pos).checked_add(n)
            .filter(|&end| end <= head.len())
            .ok_or_else(|| "gguf: header beyond front slice or length overflow".to_string())?;
        let s = head[*pos..end].to_vec();
        *pos = end;
        Ok(s)
    }
    if take(&head, &mut pos, 4)? != b"GGUF" {
        return Err("gguf: bad magic".into());
    }
    let version = u32::from_le_bytes(take(&head, &mut pos, 4)?.try_into().unwrap());
    if !(2..=3).contains(&version) {
        return Err(format!("gguf: version {version}"));
    }
    let tensor_count = u64::from_le_bytes(take(&head, &mut pos, 8)?.try_into().unwrap());
    let kv_count = u64::from_le_bytes(take(&head, &mut pos, 8)?.try_into().unwrap());
    if tensor_count > 1_000_000 || kv_count > 1_000_000 {
        return Err("gguf: implausible counts".into());
    }
    let kv_start = pos;
    // Walk KV section by parsing values from the front slice.
    {
        // Find KV end: parse with a cursor over head[kv_start..].
        let mut p = kv_start;
        let rd_u32 = |p: &mut usize| -> Result<u32, String> {
            if (*p).checked_add(4).is_none_or(|end| end > head.len()) {
                return Err("gguf: kv truncated".into());
            }
            let v = u32::from_le_bytes(head[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let rd_u64 = |p: &mut usize| -> Result<u64, String> {
            if (*p).checked_add(8).is_none_or(|end| end > head.len()) {
                return Err("gguf: kv truncated".into());
            }
            let v = u64::from_le_bytes(head[*p..*p + 8].try_into().unwrap());
            *p += 8;
            Ok(v)
        };
        fn skip_val(head: &[u8], p: &mut usize, ty: u32) -> Result<(), String> {
            let n = match ty {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4 | 5 | 6 => 4,
                10 | 11 | 12 => 8,
                8 => {
                    if (*p).checked_add(8).is_none_or(|end| end > head.len()) {
                        return Err("gguf: kv truncated".into());
                    }
                    let len = u64::from_le_bytes(head[*p..*p + 8].try_into().unwrap());
                    *p += 8;
                    usize::try_from(len).map_err(|_| "gguf: metadata string too large")?
                }
                9 => {
                    if (*p).checked_add(12).is_none_or(|end| end > head.len()) {
                        return Err("gguf: kv truncated".into());
                    }
                    let et = u32::from_le_bytes(head[*p..*p + 4].try_into().unwrap());
                    let cnt = u64::from_le_bytes(head[*p + 4..*p + 12].try_into().unwrap());
                    *p += 12;
                    if cnt > 16_000_000 {
                        return Err("gguf: kv array too large".into());
                    }
                    for _ in 0..cnt {
                        skip_val(head, p, et)?;
                    }
                    return Ok(());
                }
                other => return Err(format!("gguf: metadata type {other}")),
            };
            let end = (*p).checked_add(n)
                .filter(|&end| end <= head.len())
                .ok_or_else(|| "gguf: kv truncated or length overflow".to_string())?;
            *p = end;
            Ok(())
        }
        for _ in 0..kv_count {
            let klen = usize::try_from(rd_u64(&mut p)?)
                .map_err(|_| "gguf: metadata key too large")?;
            p = p.checked_add(klen)
                .filter(|&end| end <= head.len())
                .ok_or_else(|| "gguf: kv truncated or key length overflow".to_string())?;
            let ty = rd_u32(&mut p)?;
            skip_val(&head, &mut p, ty)?;
        }
        pos = p;
    }
    let metadata_raw = head[kv_start..pos].to_vec();
    let kv = parse_metadata(&metadata_raw)?;
    if kv.len() as u64 != kv_count {
        return Err("gguf: kv count mismatch".into());
    }
    let alignment = meta_get(&kv, "general.alignment")
        .and_then(|m| m.as_i64())
        .unwrap_or(32) as u64;
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 4096 {
        return Err(format!("gguf: bad alignment {alignment}"));
    }
    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let nlen = u64::from_le_bytes(take(&head, &mut pos, 8)?.try_into().unwrap()) as usize;
        let name = String::from_utf8_lossy(&take(&head, &mut pos, nlen)?).into_owned();
        let nd = u32::from_le_bytes(take(&head, &mut pos, 4)?.try_into().unwrap()) as usize;
        if nd > 8 {
            return Err(format!("gguf: tensor {name} ndim {nd}"));
        }
        let mut dims = Vec::new();
        for _ in 0..nd {
            let dimension = u64::from_le_bytes(take(&head, &mut pos, 8)?.try_into().unwrap());
            dims.push(usize::try_from(dimension)
                .map_err(|_| format!("gguf: tensor {name} dimension exceeds this platform"))?);
        }
        dims.reverse();
        let ty = u32::from_le_bytes(take(&head, &mut pos, 4)?.try_into().unwrap());
        let offset = u64::from_le_bytes(take(&head, &mut pos, 8)?.try_into().unwrap());
        tensors.push(GgufTensor {
            name,
            shape: dims,
            ty,
            offset,
        });
    }
    let data_start = (pos as u64 + alignment - 1) / alignment * alignment;
    for tensor in &tensors {
        let numel = tensor.checked_numel()?;
        let byte_len = gguf_byte_len(tensor.ty, numel)?;
        let start = data_start.checked_add(tensor.offset)
            .ok_or_else(|| format!("gguf: tensor {} offset overflows", tensor.name))?;
        if start.checked_add(byte_len).is_none_or(|end| end > file_bytes) {
            return Err(format!("gguf: tensor {} payload exceeds source file", tensor.name));
        }
    }
    Ok(Gguf {
        path: path.to_string(),
        file_bytes,
        metadata_raw,
        kv,
        tensors,
        data_start,
    })
}

// ------------------------------------------------------------- encoders
fn trit_digit(b: u8, n: usize) -> i8 {
    let pow3 = [1u16, 3, 9, 27, 81];
    (((b.wrapping_mul(pow3[n] as u8) as u16) * 3) >> 8) as i8 - 1
}
/// Canonical byte for 5 trits (digits -1..=1). The ggml decode trick
/// maps 256 bytes onto all 243 tuples; first preimage wins.
fn trit_byte5(d: [i8; 5]) -> u8 {
    // Build once per call site batch via thread-local-free static table.
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = vec![0u8; 243];
        let mut seen = vec![false; 243];
        for b in 0..=255u8 {
            let mut idx = 0usize;
            for n in 0..5 {
                idx = idx * 3 + (trit_digit(b, n) + 1) as usize;
            }
            if !seen[idx] {
                seen[idx] = true;
                t[idx] = b;
            }
        }
        t
    });
    let mut idx = 0usize;
    for n in 0..5 {
        idx = idx * 3 + (d[n] + 1) as usize;
    }
    table[idx]
}
fn trit_byte4(d: [i8; 4]) -> u8 {
    trit_byte5([d[0], d[1], d[2], d[3], -1])
}

/// Encode codes+scales into GGUF blocks for `ty`. `scales` are f16 bits
/// per source group (128 for Q1_0/PQ2_0/PTQ1_0, 256 for TQ1_0/TQ2_0);
/// for Q2_0 output the g128 scale is duplicated; for I2_S `scales` is
/// empty and `i2_scale` carries the f32 tensor scale (trailer written
/// by caller when encoding a whole tensor; chunk encodes omit it).
pub fn encode_blocks(
    ty: u32,
    codes: &[i8],
    scales: &[u16],
    i2_scale: Option<f32>,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    match ty {
        41 => {
            // Q1_0: f16 scale + 128 bits
            for (bi, blk) in codes.chunks_exact(128).enumerate() {
                out.extend_from_slice(&scales[bi].to_le_bytes());
                let mut bytes = [0u8; 16];
                for (j, &c) in blk.iter().enumerate() {
                    if c > 0 {
                        bytes[j / 8] |= 1 << (j % 8);
                    } else if c != -1 {
                        return Err("Q1_0 code not +-1".into());
                    }
                }
                out.extend_from_slice(&bytes);
            }
        }
        142 => {
            // PQ2_0: f16 scale + 2-bit slots, q = code+1 (code 2 => q 3)
            for (bi, blk) in codes.chunks_exact(128).enumerate() {
                out.extend_from_slice(&scales[bi].to_le_bytes());
                let mut bytes = [0u8; 32];
                for (j, &c) in blk.iter().enumerate() {
                    if !(-1..=2).contains(&c) {
                        return Err("PQ2_0 code range".into());
                    }
                    bytes[j / 4] |= ((c + 1) as u8) << ((j % 4) * 2);
                }
                out.extend_from_slice(&bytes);
            }
        }
        42 => {
            // Q2_0: f16 scale + 64 codes in 2-bit slots, q = code+1.
            // Source scales are per-128; duplicate into both halves.
            for (bi, blk) in codes.chunks_exact(64).enumerate() {
                out.extend_from_slice(&scales[bi / 2].to_le_bytes());
                let mut bytes = [0u8; 16];
                for (j, &c) in blk.iter().enumerate() {
                    if !(-1..=2).contains(&c) {
                        return Err("Q2_0 code range".into());
                    }
                    bytes[j / 4] |= ((c + 1) as u8) << ((j % 4) * 2);
                }
                out.extend_from_slice(&bytes);
            }
        }
        35 => {
            // TQ2_0: 64 qs bytes + f16 scale; ggml order j in {0,32},
            // l in 0..4, m in 0..32 -> byte j+m, shift 2l.
            for (bi, blk) in codes.chunks_exact(256).enumerate() {
                let mut bytes = [0u8; 64];
                let mut idx = 0usize;
                for j in [0usize, 32] {
                    for l in 0..4 {
                        for m in 0..32 {
                            let c = blk[idx];
                            idx += 1;
                            if !(-1..=2).contains(&c) {
                                return Err("TQ2_0 code range".into());
                            }
                            bytes[j + m] |= ((c + 1) as u8) << (l * 2);
                        }
                    }
                }
                out.extend_from_slice(&bytes);
                out.extend_from_slice(&scales[bi].to_le_bytes());
            }
        }
        34 | 143 => {
            // TQ1_0 (256: qs48+qh4+d) / PTQ1_0 (128: qs24+qh2+d).
            // Inverse of decoder stage order.
            let (blk_len, qs_len, qh_len, stages): (usize, usize, usize, &[usize]) = if ty == 34 {
                (256, 48, 4, &[32, 16])
            } else {
                (128, 24, 2, &[32, 16, 8])
            };
            for (bi, blk) in codes.chunks_exact(blk_len).enumerate() {
                // order[pos] = list of (byte_index, digit_n)
                let mut digits = vec![[-1i8; 5]; qs_len + qh_len];
                let mut idx = 0usize;
                let mut j = 0usize;
                for &c in stages {
                    while j + c <= qs_len {
                        for n in 0..5 {
                            for m in 0..c {
                                digits[j + m][n] = blk[idx];
                                idx += 1;
                            }
                        }
                        j += c;
                    }
                }
                for n in 0..4 {
                    for h in 0..qh_len {
                        digits[qs_len + h][n] = blk[idx];
                        idx += 1;
                    }
                }
                if idx != blk_len {
                    return Err("trit block order mismatch".into());
                }
                for (i, d) in digits.iter().enumerate() {
                    if d.iter().any(|&c| !(-1..=1).contains(&c)) {
                        return Err("trit code range".into());
                    }
                    out.push(if i < qs_len {
                        trit_byte5(*d)
                    } else {
                        trit_byte4([d[0], d[1], d[2], d[3]])
                    });
                }
                out.extend_from_slice(&scales[bi].to_le_bytes());
            }
        }
        36 => {
            // I2_S codes region: per 128-block, byte pos holds codes
            // pos, 32+pos, 64+pos, 96+pos at shifts 6,4,2,0.
            for blk in codes.chunks_exact(128) {
                let mut bytes = [0u8; 32];
                for pos in 0..32 {
                    for g in 0..4 {
                        let c = blk[g * 32 + pos];
                        if !(-1..=1).contains(&c) {
                            return Err("I2_S code range".into());
                        }
                        bytes[pos] |= ((c + 1) as u8) << (6 - 2 * g);
                    }
                }
                out.extend_from_slice(&bytes);
            }
            if let Some(s) = i2_scale {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        other => return Err(format!("encode_blocks: unsupported type {other}")),
    }
    if codes.len()
        % match ty {
            34 | 35 => 256,
            42 => 64,
            _ => 128,
        }
        != 0
    {
        return Err("encode_blocks: codes not multiple of block".into());
    }
    Ok(out)
}

/// Decode Q2_0 (not in native_lowbit) for verification.
pub fn decode_q2_0(bytes: &[u8], numel: usize) -> Result<(Vec<i8>, Vec<u16>), String> {
    if bytes.len() as u64 != gguf_byte_len(42, numel)? {
        return Err("Q2_0 byte length mismatch".into());
    }
    let mut codes = Vec::with_capacity(numel);
    let mut scales = Vec::new();
    for blk in bytes.chunks_exact(18) {
        scales.push(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
        for j in 0..64 {
            codes.push(((blk[2 + j / 4] >> ((j % 4) * 2)) & 3) as i8 - 1);
        }
    }
    Ok((codes, scales))
}

/// Decode any supported native/stock tensor bytes to codes+scales.
/// I2_S returns empty scales and Some(f32).
pub fn decode_any(
    ty: u32,
    bytes: &[u8],
    numel: usize,
) -> Result<(Vec<i8>, Vec<u16>, Option<f32>), String> {
    if ty == 42 {
        let (c, s) = decode_q2_0(bytes, numel)?;
        return Ok((c, s, None));
    }
    let nt =
        GgufNativeType::from_id(ty).ok_or_else(|| format!("decode_any: type {ty} not native"))?;
    decode_gguf_native_ex(nt, bytes, numel)
}

// ------------------------------------------------- streaming .keimnsd decode
struct ChunkRef {
    offset: u64,
    len: usize,
    want: usize,
}
enum Payload {
    Native {
        chunks: Vec<ChunkRef>,
        scales: Vec<u16>,
        i2_scale: Option<f32>,
        group: usize,
        alphabet: usize,
    },
    DenseChunks {
        chunks: Vec<(u64, usize, u64, usize)>,
    }, // (even_off, even_len, odd_off, odd_len) + part_len in want via separate vec
    DenseWhole {
        bytes: Vec<u8>,
    },
}

fn read_at(f: &mut std::fs::File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    f.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    let mut b = vec![0u8; len];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b)
}
fn u32_at(f: &mut std::fs::File, offset: u64) -> Result<u32, String> {
    Ok(u32::from_le_bytes(
        read_at(f, offset, 4)?.try_into().unwrap(),
    ))
}

/// Parse one tensor payload header (seeking over chunk streams) and
/// decode its scale table. Codes/dense bytes are streamed afterwards.
fn open_payload(
    f: &mut std::fs::File,
    t: &NativeSeedTensor,
) -> Result<(Payload, Vec<usize>), String> {
    let base = t.offset;
    let mode = read_at(f, base, 1)?[0];
    match mode {
        0 => {
            let nt =
                GgufNativeType::from_id(t.gguf_ty).ok_or("payload mode0 on non-native tensor")?;
            let alphabet = match nt.kind() {
                NativeKind::Binary => 2,
                NativeKind::TernaryDense => 3,
                _ => 4,
            };
            let group = if nt.group() == 0 { 128 } else { nt.group() };
            let nchunks = u32_at(f, base + 1)? as usize;
            let mut chunks = Vec::with_capacity(nchunks);
            let mut pos = base + 5;
            let mut scheduled = 0usize;
            for _ in 0..nchunks {
                let len = u32_at(f, pos)? as usize;
                pos += 4;
                let want = CHUNK_CODES.min(t.numel() - scheduled);
                scheduled += want;
                chunks.push(ChunkRef {
                    offset: pos,
                    len,
                    want,
                });
                pos += len as u64;
            }
            if scheduled != t.numel() {
                return Err(format!(
                    "{}: chunk codes {scheduled} != {}",
                    t.name,
                    t.numel()
                ));
            }
            let (scales, i2_scale) = if nt == GgufNativeType::I2S {
                let _n = u32_at(f, pos)?;
                let s = f32::from_le_bytes(read_at(f, pos + 4, 4)?.try_into().unwrap());
                (Vec::new(), Some(s))
            } else {
                let elen = u32_at(f, pos)? as usize;
                let even_s = read_at(f, pos + 4, elen)?;
                let olen = u32_at(f, pos + 4 + elen as u64)? as usize;
                let odd_s = read_at(f, pos + 8 + elen as u64, olen)?;
                let nscales = u32_at(f, pos + 8 + elen as u64 + olen as u64)? as usize;
                let even = arith_decode(&even_s, 256, nscales);
                let odd = arith_decode(&odd_s, 256, nscales);
                let scales: Vec<u16> = (0..nscales)
                    .map(|i| u16::from_le_bytes([even[i], odd[i]]))
                    .collect();
                (scales, None)
            };
            Ok((
                Payload::Native {
                    chunks,
                    scales,
                    i2_scale,
                    group,
                    alphabet,
                },
                Vec::new(),
            ))
        }
        1 | 2 => {
            let payload = read_at(f, base, t.byte_len as usize)?;
            let raw_len = gguf_byte_len(t.gguf_ty, t.numel())? as usize;
            let raw = if mode == 2 {
                payload[1..].to_vec()
            } else {
                let elen = u32::from_le_bytes(payload[1..5].try_into().unwrap()) as usize;
                let even = arith_decode(&payload[5..5 + elen], 256, (raw_len + 1) / 2);
                let olen =
                    u32::from_le_bytes(payload[5 + elen..9 + elen].try_into().unwrap()) as usize;
                let odd = arith_decode(&payload[9 + elen..9 + elen + olen], 256, raw_len / 2);
                let mut raw = vec![0u8; raw_len];
                for i in 0..even.len() {
                    raw[2 * i] = even[i];
                }
                for i in 0..odd.len() {
                    raw[2 * i + 1] = odd[i];
                }
                raw
            };
            if raw.len() != raw_len {
                return Err(format!("{}: dense {} != {raw_len}", t.name, raw.len()));
            }
            Ok((Payload::DenseWhole { bytes: raw }, Vec::new()))
        }
        3 => {
            let nchunks = u32_at(f, base + 1)? as usize;
            let mut chunks = Vec::with_capacity(nchunks);
            let mut part_lens = Vec::with_capacity(nchunks);
            let mut pos = base + 5;
            for _ in 0..nchunks {
                let part_len = u32_at(f, pos)? as usize;
                let elen = u32_at(f, pos + 4)? as usize;
                let even_off = pos + 8;
                let olen = u32_at(f, even_off + elen as u64)? as usize;
                let odd_off = even_off + elen as u64 + 4;
                chunks.push((even_off, elen, odd_off, olen));
                part_lens.push(part_len);
                pos = odd_off + olen as u64;
            }
            Ok((Payload::DenseChunks { chunks }, part_lens))
        }
        other => Err(format!("unknown payload mode {other}")),
    }
}

/// Stream a native tensor's codes in parallel-decoded batches of 4
/// chunks. Callback receives the whole batch (in order) so callers
/// can process chunks in parallel instead of serializing per code.
fn stream_code_batches<F: FnMut(Vec<(usize, Vec<i8>)>) -> Result<(), String>>(
    path: &str,
    _t: &NativeSeedTensor,
    tensor_idx: usize,
    payload: &Payload,
    mut cb: F,
) -> Result<(), String> {
    let (chunks, group, alphabet) = match payload {
        Payload::Native {
            chunks,
            group,
            alphabet,
            ..
        } => (chunks, *group, *alphabet),
        _ => return Err("stream_codes on dense payload".into()),
    };
    let seed = MASTER_SEED ^ (tensor_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut done = 0usize;
    let mut ci = 0usize;
    while ci < chunks.len() {
        let batch_end = (ci + 4).min(chunks.len());
        let mut streams = Vec::new();
        for c in &chunks[ci..batch_end] {
            streams.push((read_at(&mut f, c.offset, c.len)?, c.want, done));
            done += c.want;
        }
        let decoded: Vec<(usize, Vec<i8>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = streams
                .into_iter()
                .map(|(stream, want, start)| {
                    scope.spawn(move || {
                        let mut codes: Vec<i8> = arith_decode(&stream, alphabet, want)
                            .iter()
                            .map(|&s| {
                                if alphabet == 2 {
                                    s as i8 * 2 - 1
                                } else {
                                    s as i8 - 1
                                }
                            })
                            .collect();
                        permute_groups_at(&mut codes, group, seed, true, start / group);
                        (start, codes)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        cb(decoded)?;
        ci = batch_end;
    }
    Ok(())
}

fn stream_codes<F: FnMut(usize, &[i8]) -> Result<(), String>>(
    path: &str,
    t: &NativeSeedTensor,
    tensor_idx: usize,
    payload: &Payload,
    mut cb: F,
) -> Result<(), String> {
    stream_code_batches(path, t, tensor_idx, payload, |batch| {
        for (start, codes) in &batch {
            cb(*start, codes)?;
        }
        Ok(())
    })
}

fn stream_dense_batches<F: FnMut(Vec<Vec<u8>>) -> Result<(), String>>(
    path: &str,
    payload: &Payload,
    part_lens: &[usize],
    mut cb: F,
) -> Result<(), String> {
    match payload {
        Payload::DenseWhole { bytes } => cb(vec![bytes.clone()]),
        Payload::DenseChunks { chunks } => {
            let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let mut ci = 0usize;
            while ci < chunks.len() {
                let batch_end = (ci + 4).min(chunks.len());
                let mut jobs = Vec::new();
                for (k, &(eo, el, oo, ol)) in chunks[ci..batch_end].iter().enumerate() {
                    jobs.push((
                        part_lens[ci + k],
                        read_at(&mut f, eo, el)?,
                        read_at(&mut f, oo, ol)?,
                    ));
                }
                let parts: Vec<Vec<u8>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = jobs
                        .into_iter()
                        .map(|(part_len, even_s, odd_s)| {
                            scope.spawn(move || {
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
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                cb(parts)?;
                ci = batch_end;
            }
            Ok(())
        }
        _ => Err("stream_dense on native payload".into()),
    }
}

fn stream_dense<F: FnMut(&[u8]) -> Result<(), String>>(
    path: &str,
    payload: &Payload,
    part_lens: &[usize],
    mut cb: F,
) -> Result<(), String> {
    stream_dense_batches(path, payload, part_lens, |batch| {
        for part in &batch {
            cb(part)?;
        }
        Ok(())
    })
}

/// Combine a per-chunk hash into a running hash (order-sensitive).
fn hash_combine(h: u64, chunk_hash: u64) -> u64 {
    fnv1a(h, &chunk_hash.to_le_bytes())
}
fn chunk_hash(bytes: &[u8]) -> u64 {
    fnv1a(0xcbf2_9ce4_8422_2325u64, bytes)
}

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
pub fn peak_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

#[derive(Debug)]
pub struct ExportReport {
    pub arch: String,
    pub mode: ExportMode,
    pub tensors: usize,
    pub weights: usize,
    pub in_bytes: u64,
    pub out_bytes: u64,
    pub seconds: f64,
    pub peak_rss_kib: u64,
    /// FNV-1a over all source codes/scales/dense bytes in tensor order.
    pub source_fnv: u64,
    /// FNV-1a over header + tensor bytes (alignment padding excluded).
    pub output_fnv: u64,
    /// Max relative scale error introduced (0 exact; I2_S->TQ2_0 f16).
    pub max_scale_rel_err: f64,
    pub type_map: Vec<(u32, u32, usize)>, // (from, to, count)
}

pub fn export_gguf(input: &str, output: &str, mode: ExportMode) -> Result<ExportReport, String> {
    let start = std::time::Instant::now();
    let seeded: NativeSeedFile = open_native_seed(input)?;
    let kv = parse_metadata(&seeded.metadata_raw)?;
    let arch = meta_get(&kv, "general.architecture")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .to_string();
    // Plan output types/offsets.
    let alignment = 32u64;
    let mut plan: Vec<(u32, u64, u64)> = Vec::new(); // (ty, offset, len)
    let mut type_map: Vec<(u32, u32, usize)> = Vec::new();
    for t in &seeded.tensors {
        let out_ty = match mode {
            ExportMode::Exact => t.gguf_ty,
            ExportMode::Stock => stock_type(&arch, t.gguf_ty)?,
        };
        let len = gguf_byte_len(out_ty, t.numel())?;
        plan.push((out_ty, 0, len));
        if let Some(e) = type_map
            .iter_mut()
            .find(|e| e.0 == t.gguf_ty && e.1 == out_ty)
        {
            e.2 += 1;
        } else {
            type_map.push((t.gguf_ty, out_ty, 1));
        }
    }
    // Header
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(seeded.tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    header.extend_from_slice(&seeded.metadata_raw);
    let table_len: usize = seeded
        .tensors
        .iter()
        .map(|t| 8 + t.name.len() + 4 + t.shape.len() * 8 + 4 + 8)
        .sum();
    let data_start = ((header.len() + table_len) as u64 + alignment - 1) / alignment * alignment;
    let mut offset = 0u64;
    for p in plan.iter_mut() {
        offset = (offset + alignment - 1) / alignment * alignment;
        p.1 = offset;
        offset += p.2;
    }
    for (t, p) in seeded.tensors.iter().zip(plan.iter()) {
        header.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        header.extend_from_slice(t.name.as_bytes());
        header.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for d in t.shape.iter().rev() {
            header.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        header.extend_from_slice(&p.0.to_le_bytes());
        header.extend_from_slice(&p.1.to_le_bytes());
    }
    header.resize(data_start as usize, 0);
    let mut out = std::io::BufWriter::with_capacity(
        8 << 20,
        std::fs::File::create(output).map_err(|e| format!("create {output}: {e}"))?,
    );
    out.write_all(&header).map_err(|e| e.to_string())?;
    let mut written = data_start;
    let mut source_fnv = 0xcbf2_9ce4_8422_2325u64;
    let mut output_fnv = fnv1a(0xcbf2_9ce4_8422_2325u64, &header);
    let mut max_scale_rel_err = 0f64;
    let mut weights = 0usize;
    let mut in_file = std::fs::File::open(input).map_err(|e| e.to_string())?;
    for (i, t) in seeded.tensors.iter().enumerate() {
        let (out_ty, t_off, t_len) = plan[i];
        let target = data_start + t_off;
        if written < target {
            out.write_all(&vec![0u8; (target - written) as usize])
                .map_err(|e| e.to_string())?;
            written = target;
        }
        weights += t.numel();
        let (payload, part_lens) = open_payload(&mut in_file, t)?;
        let mut tensor_written = 0u64;
        match &payload {
            Payload::Native {
                scales,
                i2_scale,
                group,
                ..
            } => {
                source_fnv = fnv1a(source_fnv, t.name.as_bytes());
                for s in scales {
                    source_fnv = fnv1a(source_fnv, &s.to_le_bytes());
                }
                if let Some(s) = i2_scale {
                    source_fnv = fnv1a(source_fnv, &s.to_le_bytes());
                }
                // Output scale table for this tensor.
                let out_scales: Vec<u16> = if out_ty == 35 && t.gguf_ty == 36 {
                    let s32 = i2_scale.ok_or("I2_S without scale")?;
                    let s16 = f32_to_f16(s32);
                    let rel = ((f16_to_f32(s16) - s32) / s32).abs() as f64;
                    if rel > max_scale_rel_err {
                        max_scale_rel_err = rel;
                    }
                    vec![s16; t.numel() / 256]
                } else {
                    scales.clone()
                };
                let group = *group;
                let mut hash = source_fnv;
                let mut ohash = output_fnv;
                let mut tw = 0u64;
                let out_scales_ref = &out_scales;
                let i2 = *i2_scale;
                let tname = t.name.clone();
                let src_ty = t.gguf_ty;
                stream_code_batches(input, t, i, &payload, |batch| {
                    // Encode + inline-verify + hash chunks in parallel;
                    // write in order.
                    let results: Vec<Result<(Vec<u8>, u64, u64), String>> =
                        std::thread::scope(|scope| {
                            let handles: Vec<_> = batch
                                .into_iter()
                                .map(|(start, codes)| {
                                    let tname = tname.clone();
                                    scope.spawn(move || {
                                        let src_hash = chunk_hash(unsafe {
                                            std::slice::from_raw_parts(
                                                codes.as_ptr() as *const u8,
                                                codes.len(),
                                            )
                                        });
                                        let chunk_scales: &[u16] = if out_ty == 36 {
                                            &[]
                                        } else if out_ty == 35 && src_ty == 36 {
                                            &out_scales_ref
                                                [start / 256..(start + codes.len()) / 256]
                                        } else {
                                            &out_scales_ref
                                                [start / group..(start + codes.len()) / group]
                                        };
                                        let encoded =
                                            encode_blocks(out_ty, &codes, chunk_scales, None)?;
                                        let (dcodes, dscales, _) = if out_ty == 36 {
                                            let mut with_trailer = encoded.clone();
                                            with_trailer.extend_from_slice(
                                                &i2.unwrap_or(0.0).to_le_bytes(),
                                            );
                                            decode_any(out_ty, &with_trailer, codes.len())?
                                        } else {
                                            decode_any(out_ty, &encoded, codes.len())?
                                        };
                                        if dcodes != codes {
                                            return Err(format!(
                                                "{tname}: encode/decode code mismatch"
                                            ));
                                        }
                                        if out_ty == 42 {
                                            for (k, ds) in dscales.iter().enumerate() {
                                                if *ds != chunk_scales[k / 2] {
                                                    return Err(format!(
                                                        "{tname}: Q2_0 scale mismatch"
                                                    ));
                                                }
                                            }
                                        } else if out_ty != 36 && dscales != chunk_scales {
                                            return Err(format!("{tname}: scale mismatch"));
                                        }
                                        let out_hash = chunk_hash(&encoded);
                                        Ok((encoded, src_hash, out_hash))
                                    })
                                })
                                .collect();
                            handles.into_iter().map(|h| h.join().unwrap()).collect()
                        });
                    for r in results {
                        let (encoded, src_hash, out_hash) = r?;
                        hash = hash_combine(hash, src_hash);
                        ohash = hash_combine(ohash, out_hash);
                        out.write_all(&encoded).map_err(|e| e.to_string())?;
                        tw += encoded.len() as u64;
                    }
                    Ok(())
                })?;
                source_fnv = hash;
                output_fnv = ohash;
                tensor_written = tw;
                if out_ty == 36 {
                    let s = i2_scale.ok_or("I2_S without scale")?;
                    output_fnv = fnv1a(output_fnv, &s.to_le_bytes());
                    out.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
                    tensor_written += 4;
                }
            }
            _ => {
                source_fnv = fnv1a(source_fnv, t.name.as_bytes());
                let mut hash = source_fnv;
                let mut ohash = output_fnv;
                let mut tw = 0u64;
                stream_dense_batches(input, &payload, &part_lens, |batch| {
                    let hashes: Vec<u64> = std::thread::scope(|scope| {
                        let handles: Vec<_> = batch
                            .iter()
                            .map(|part| scope.spawn(move || chunk_hash(part)))
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for (part, h) in batch.iter().zip(hashes.iter()) {
                        hash = hash_combine(hash, *h);
                        ohash = hash_combine(ohash, *h);
                        out.write_all(part).map_err(|e| e.to_string())?;
                        tw += part.len() as u64;
                    }
                    Ok(())
                })?;
                source_fnv = hash;
                output_fnv = ohash;
                tensor_written = tw;
            }
        }
        if tensor_written != t_len {
            return Err(format!(
                "{}: wrote {tensor_written} != planned {t_len}",
                t.name
            ));
        }
        written += tensor_written;
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    Ok(ExportReport {
        arch,
        mode,
        tensors: seeded.tensors.len(),
        weights,
        in_bytes: seeded.file_bytes,
        out_bytes: written,
        seconds: start.elapsed().as_secs_f64(),
        peak_rss_kib: peak_rss_kib(),
        source_fnv,
        output_fnv,
        max_scale_rel_err,
        type_map,
    })
}

#[derive(Debug)]
pub struct VerifyReport {
    pub tensors: usize,
    pub weights: usize,
    pub metadata_exact: bool,
    pub codes_exact: bool,
    pub scales_exact: bool,
    pub dense_exact: bool,
    /// Cosine over all native-tensor values (code*scale); 1.0 = exact.
    pub native_cosine: f64,
    pub max_scale_rel_err: f64,
    pub seconds: f64,
    pub peak_rss_kib: u64,
}

/// Independent verification: re-open .keimnsd and exported GGUF, compare
/// metadata bytes, tensor inventory, codes, scales, dense bytes.
/// Handles exact exports and stock reblocks (Q2_0/TQ2_0).
pub fn verify_export(seeded_path: &str, gguf_path: &str) -> Result<VerifyReport, String> {
    let start = std::time::Instant::now();
    let seeded = open_native_seed(seeded_path)?;
    let gguf = open_gguf2(gguf_path)?;
    let metadata_exact = seeded.metadata_raw == gguf.metadata_raw;
    if seeded.tensors.len() != gguf.tensors.len() {
        return Err("verify: tensor count differs".into());
    }
    let mut codes_exact = true;
    let mut scales_exact = true;
    let mut dense_exact = true;
    let mut max_scale_rel_err = 0f64;
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    let mut weights = 0usize;
    let mut in_file = std::fs::File::open(seeded_path).map_err(|e| e.to_string())?;
    for (i, (st, gt)) in seeded.tensors.iter().zip(gguf.tensors.iter()).enumerate() {
        if st.name != gt.name || st.shape != gt.shape {
            return Err(format!("verify: tensor {i} inventory mismatch"));
        }
        weights += st.numel();
        let (payload, part_lens) = open_payload(&mut in_file, st)?;
        match &payload {
            Payload::Native {
                scales,
                i2_scale,
                group,
                ..
            } => {
                let group = *group;
                let g_len = gguf_byte_len(gt.ty, gt.numel())?;
                let mut g_pos = 0u64;
                let src_scales = scales.clone();
                let src_i2 = *i2_scale;
                let gt_ty = gt.ty;
                let gt_numel = gt.numel();
                let gt_base = gguf.data_start + gt.offset;
                let mut gguf_file2 = std::fs::File::open(gguf_path).map_err(|e| e.to_string())?;
                // (codes_exact, scales_exact, dot, na, nb, max_rel_err)
                let mut stats = (true, true, 0f64, 0f64, 0f64, 0f64);
                stream_code_batches(seeded_path, st, i, &payload, |batch| {
                    // Pre-read GGUF spans sequentially, compare in parallel.
                    let mut jobs = Vec::new();
                    for (start, codes) in batch {
                        let (span, trailer) = if gt_ty == 36 {
                            ((codes.len() / 4) as u64, start + codes.len() == gt_numel)
                        } else {
                            (gguf_byte_len(gt_ty, codes.len())?, false)
                        };
                        let mut bytes = read_at(&mut gguf_file2, gt_base + g_pos, span as usize)?;
                        g_pos += span;
                        if trailer {
                            let tr = read_at(&mut gguf_file2, gt_base + g_pos, 4)?;
                            bytes.extend_from_slice(&tr);
                            g_pos += 4;
                        } else if gt_ty == 36 {
                            // decode_any expects the I2_S trailer;
                            // dummy for non-final chunks (scale is
                            // checked only on the final chunk).
                            bytes.extend_from_slice(&[0u8; 4]);
                        }
                        jobs.push((start, codes, bytes, trailer));
                    }
                    let src_scales_ref = &src_scales;
                    let results: Vec<Result<(bool, bool, f64, f64, f64, f64), String>> =
                        std::thread::scope(|scope| {
                            let handles: Vec<_> = jobs
                                .into_iter()
                                .map(|(start, codes, bytes, trailer)| {
                                    scope.spawn(move || {
                                        let (dcodes, dscales, di2) =
                                            decode_any(gt_ty, &bytes, codes.len())?;
                                        let mut ce = dcodes == codes;
                                        let mut se = true;
                                        let mut mre = 0f64;
                                        let src_scale = |idx: usize| -> f32 {
                                            if let Some(s) = src_i2 {
                                                s
                                            } else {
                                                f16_to_f32(src_scales_ref[(start + idx) / group])
                                            }
                                        };
                                        let dst_scale = |idx: usize| -> f32 {
                                            if gt_ty == 36 {
                                                src_scale(idx)
                                            } else if gt_ty == 42 {
                                                f16_to_f32(dscales[idx / 64])
                                            } else if gt_ty == 35 && src_i2.is_some() {
                                                f16_to_f32(dscales[idx / 256])
                                            } else {
                                                f16_to_f32(dscales[idx / group])
                                            }
                                        };
                                        if gt_ty == 42 {
                                            for (k, ds) in dscales.iter().enumerate() {
                                                if *ds != src_scales_ref[start / group + k / 2] {
                                                    se = false;
                                                }
                                            }
                                        } else if gt_ty == 35 && src_i2.is_some() {
                                            let s32 = src_i2.unwrap();
                                            for ds in &dscales {
                                                let rel =
                                                    ((f16_to_f32(*ds) - s32) / s32).abs() as f64;
                                                if rel > mre {
                                                    mre = rel;
                                                }
                                                if *ds != f32_to_f16(s32) {
                                                    se = false;
                                                }
                                            }
                                        } else if gt_ty == 36 && trailer {
                                            if let Some(ds) = di2 {
                                                if ds.to_bits() != src_i2.unwrap_or(0.0).to_bits() {
                                                    se = false;
                                                }
                                            }
                                        } else if gt_ty == 36 {
                                            // non-final chunk: trailer dummy
                                        } else if dscales
                                            != src_scales_ref
                                                [start / group..(start + codes.len()) / group]
                                        {
                                            se = false;
                                        }
                                        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                                        for (idx, (&c, &dc)) in
                                            codes.iter().zip(dcodes.iter()).enumerate()
                                        {
                                            let a = c as f64 * src_scale(idx) as f64;
                                            let b = dc as f64 * dst_scale(idx) as f64;
                                            dot += a * b;
                                            na += a * a;
                                            nb += b * b;
                                        }
                                        if !ce {
                                            ce = false;
                                        }
                                        Ok((ce, se, dot, na, nb, mre))
                                    })
                                })
                                .collect();
                            handles.into_iter().map(|h| h.join().unwrap()).collect()
                        });
                    for r in results {
                        let (ce, se, d, a, b, mre) = r?;
                        stats.0 &= ce;
                        stats.1 &= se;
                        stats.2 += d;
                        stats.3 += a;
                        stats.4 += b;
                        if mre > stats.5 {
                            stats.5 = mre;
                        }
                    }
                    Ok(())
                })?;
                codes_exact &= stats.0;
                scales_exact &= stats.1;
                dot += stats.2;
                na += stats.3;
                nb += stats.4;
                if stats.5 > max_scale_rel_err {
                    max_scale_rel_err = stats.5;
                }
                if g_pos != g_len {
                    return Err(format!("verify: {} gguf bytes {g_pos} != {g_len}", st.name));
                }
            }
            _ => {
                // Stream both sides; never materialize a dense tensor
                // (embedding is 656 MB on BitNet, GBs on Bonsai).
                let g_len = gguf_byte_len(gt.ty, gt.numel())?;
                let mut g_pos = 0u64;
                let mut exact = true;
                let mut gguf_file2 = std::fs::File::open(gguf_path).map_err(|e| e.to_string())?;
                stream_dense_batches(seeded_path, &payload, &part_lens, |batch| {
                    for part in &batch {
                        let g_bytes = read_at(
                            &mut gguf_file2,
                            gguf.data_start + gt.offset + g_pos,
                            part.len(),
                        )?;
                        if g_bytes != *part {
                            exact = false;
                        }
                        g_pos += part.len() as u64;
                    }
                    Ok(())
                })?;
                if g_pos != g_len {
                    exact = false;
                }
                if !exact {
                    dense_exact = false;
                }
            }
        }
    }
    Ok(VerifyReport {
        tensors: seeded.tensors.len(),
        weights,
        metadata_exact,
        codes_exact,
        scales_exact,
        dense_exact,
        native_cosine: if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
        } else {
            1.0
        },
        max_scale_rel_err,
        seconds: start.elapsed().as_secs_f64(),
        peak_rss_kib: peak_rss_kib(),
    })
}

/// Fully decode one seeded tensor (bounded by that tensor's size).
/// Used by runners loading a single model; export/verify stream.
pub enum SeededTensor {
    Native {
        codes: Vec<i8>,
        scales: Vec<u16>,
        i2_scale: Option<f32>,
    },
    Dense(Vec<u8>),
}
pub fn decode_seeded_tensor(path: &str, tensor_idx: usize) -> Result<SeededTensor, String> {
    let seeded = open_native_seed(path)?;
    let t = seeded
        .tensors
        .get(tensor_idx)
        .ok_or_else(|| format!("tensor index {tensor_idx} out of range"))?
        .clone();
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let (payload, part_lens) = open_payload(&mut f, &t)?;
    match &payload {
        Payload::Native {
            scales, i2_scale, ..
        } => {
            let mut codes = Vec::with_capacity(t.numel());
            stream_codes(path, &t, tensor_idx, &payload, |_start, chunk| {
                codes.extend_from_slice(chunk);
                Ok(())
            })?;
            Ok(SeededTensor::Native {
                codes,
                scales: scales.clone(),
                i2_scale: *i2_scale,
            })
        }
        _ => {
            let mut bytes = Vec::new();
            stream_dense(path, &payload, &part_lens, |chunk| {
                bytes.extend_from_slice(chunk);
                Ok(())
            })?;
            Ok(SeededTensor::Dense(bytes))
        }
    }
}

/// Real-data encoder proof for models too large to full-export under
/// host contention: decode the smallest tensor of each native type,
/// re-encode exact and (where applicable) stock, decode and compare
/// codes/scales exactly. Returns human-readable lines.
pub fn sample_check(path: &str) -> Result<Vec<String>, String> {
    let seeded = open_native_seed(path)?;
    let kv = parse_metadata(&seeded.metadata_raw)?;
    let arch = meta_get(&kv, "general.architecture")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .to_string();
    let mut lines = vec![format!(
        "{path}: arch={arch} tensors={} weights={}",
        seeded.tensors.len(),
        seeded.tensors.iter().map(|t| t.numel()).sum::<usize>()
    )];
    // Projected export sizes (deterministic from inventory).
    for mode in [ExportMode::Exact, ExportMode::Stock] {
        match projected_size(&seeded, &arch, mode) {
            Ok(bytes) => lines.push(format!("  projected {mode:?} export bytes={bytes}")),
            Err(e) => lines.push(format!("  projected {mode:?} export: {e}")),
        }
    }
    let mut types: Vec<u32> = Vec::new();
    for t in &seeded.tensors {
        if GgufNativeType::from_id(t.gguf_ty).is_some() && !types.contains(&t.gguf_ty) {
            types.push(t.gguf_ty);
        }
    }
    for ty in types {
        let (idx, t) = seeded
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, t)| t.gguf_ty == ty)
            .min_by_key(|(_, t)| t.numel())
            .unwrap();
        let (codes, scales, i2_scale) = match decode_seeded_tensor(path, idx)? {
            SeededTensor::Native {
                codes,
                scales,
                i2_scale,
            } => (codes, scales, i2_scale),
            _ => return Err("sample: expected native".into()),
        };
        let zeros = codes.iter().filter(|&&c| c == 0).count();
        lines.push(format!(
            "  type {ty} {}: smallest {} shape={:?} codes={} zero_frac={:.3} scales={} i2_scale={:?}",
            type_name(ty), t.name, t.shape, codes.len(),
            zeros as f64 / codes.len() as f64, scales.len(), i2_scale));
        for mode in [ExportMode::Exact, ExportMode::Stock] {
            let out_ty = match mode {
                ExportMode::Exact => ty,
                ExportMode::Stock => match stock_type(&arch, ty) {
                    Ok(v) => v,
                    Err(e) => {
                        lines.push(format!("    {mode:?}: refused ({e})"));
                        continue;
                    }
                },
            };
            let out_scales: Vec<u16> = if out_ty == 35 && ty == 36 {
                vec![f32_to_f16(i2_scale.ok_or("I2_S scale")?); codes.len() / 256]
            } else {
                scales.clone()
            };
            let encoded = encode_blocks(
                out_ty,
                &codes,
                if out_ty == 36 { &[] } else { &out_scales },
                if out_ty == 36 { i2_scale } else { None },
            )?;
            let (dcodes, dscales, di2) = decode_any(out_ty, &encoded, codes.len())?;
            let codes_ok = dcodes == codes;
            let scales_ok = if out_ty == 42 {
                dscales
                    .iter()
                    .enumerate()
                    .all(|(k, ds)| *ds == scales[k / 2])
            } else if out_ty == 36 {
                di2.map(|v| v.to_bits()) == i2_scale.map(|v| v.to_bits())
            } else {
                dscales == out_scales
            };
            // Cosine of represented values.
            let group = if ty == 34 || ty == 35 { 256 } else { 128 };
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (i2, (&c, &dc)) in codes.iter().zip(dcodes.iter()).enumerate() {
                let sa = if let Some(s) = i2_scale {
                    s
                } else {
                    f16_to_f32(scales[i2 / group])
                };
                let sb = if out_ty == 36 {
                    i2_scale.unwrap_or(0.0)
                } else if out_ty == 42 {
                    f16_to_f32(dscales[i2 / 64])
                } else if out_ty == 35 && ty == 36 {
                    f16_to_f32(dscales[i2 / 256])
                } else {
                    f16_to_f32(dscales[i2 / group])
                };
                let (a, b) = (c as f64 * sa as f64, dc as f64 * sb as f64);
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            let cos = if na > 0.0 && nb > 0.0 {
                (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
            } else {
                1.0
            };
            lines.push(format!(
                "    {mode:?} -> type {out_ty} {}: bytes={} codes_exact={codes_ok} scales_exact={scales_ok} cosine={cos:.12}",
                type_name(out_ty), encoded.len()));
            if !codes_ok || !scales_ok {
                return Err(format!("sample check FAILED for {} {mode:?}", t.name));
            }
        }
    }
    Ok(lines)
}

fn projected_size(seeded: &NativeSeedFile, arch: &str, mode: ExportMode) -> Result<u64, String> {
    let kv = parse_metadata(&seeded.metadata_raw)?;
    let header_len = 4
        + 4
        + 8
        + 8
        + seeded.metadata_raw.len()
        + seeded
            .tensors
            .iter()
            .map(|t| 8 + t.name.len() + 4 + t.shape.len() * 8 + 4 + 8)
            .sum::<usize>();
    let data_start = ((header_len as u64) + 31) / 32 * 32;
    let mut offset = 0u64;
    for t in &seeded.tensors {
        let out_ty = match mode {
            ExportMode::Exact => t.gguf_ty,
            ExportMode::Stock => stock_type(arch, t.gguf_ty)?,
        };
        offset = (offset + 31) / 32 * 32;
        offset += gguf_byte_len(out_ty, t.numel())?;
    }
    let _ = kv;
    Ok(data_start + offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_seed::seed_native_gguf;

    fn fixture_codes(n: usize, ternary: bool) -> Vec<i8> {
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
    fn encoders_roundtrip_all_types() {
        // (ty, block, group for scales, ternary)
        for (ty, blk, ternary) in [
            (41u32, 128usize, false),
            (142, 128, true),
            (143, 128, true),
            (34, 256, true),
            (35, 256, true),
            (36, 128, true),
        ] {
            let n = blk * 37;
            let codes = fixture_codes(n, ternary);
            let group = if ty == 34 || ty == 35 { 256 } else { 128 };
            let scales: Vec<u16> = (0..n / group)
                .map(|g| f32_to_f16(0.01 + g as f32 * 0.001))
                .collect();
            let bytes = if ty == 36 {
                encode_blocks(ty, &codes, &[], Some(0.125)).unwrap()
            } else {
                encode_blocks(ty, &codes, &scales, None).unwrap()
            };
            assert_eq!(bytes.len() as u64, gguf_byte_len(ty, n).unwrap(), "ty {ty}");
            let (dcodes, dscales, di2) = decode_any(ty, &bytes, n).unwrap();
            assert_eq!(dcodes, codes, "ty {ty} codes");
            if ty == 36 {
                assert_eq!(di2, Some(0.125));
            } else {
                assert_eq!(dscales, scales, "ty {ty} scales");
            }
        }
        // Q2_0 stock reblock of g128 ternary: codes exact, scale duplicated.
        let codes = fixture_codes(128 * 11, true);
        let scales: Vec<u16> = (0..11)
            .map(|g| f32_to_f16(0.02 + g as f32 * 0.001))
            .collect();
        let bytes = encode_blocks(42, &codes, &scales, None).unwrap();
        let (dcodes, dscales) = decode_q2_0(&bytes, codes.len()).unwrap();
        assert_eq!(dcodes, codes);
        for (k, ds) in dscales.iter().enumerate() {
            assert_eq!(*ds, scales[k / 2]);
        }
        // Trit table covers all 243 tuples.
        for a in -1..=1 {
            for b in -1..=1 {
                for c in -1..=1 {
                    for d in -1..=1 {
                        for e in -1..=1 {
                            let byte = trit_byte5([a, b, c, d, e]);
                            let got: Vec<i8> = (0..5).map(|n| trit_digit(byte, n)).collect();
                            assert_eq!(got, vec![a, b, c, d, e]);
                        }
                    }
                }
            }
        }
    }

    fn write_synthetic_gguf(path: &str) {
        // Metadata: arch + name only.
        let mut kv = Vec::new();
        let mut kv_count = 0u64;
        for (k, v) in [
            ("general.architecture", "qwen35"),
            ("general.name", "synthetic"),
        ] {
            kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
            kv.extend_from_slice(k.as_bytes());
            kv.extend_from_slice(&8u32.to_le_bytes());
            kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
            kv.extend_from_slice(v.as_bytes());
            kv_count += 1;
        }
        // (name, shape, ty, bytes)
        let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
        for (name, ty, rows, cols, ternary) in [
            ("blk.0.ffn_gate.weight", 143u32, 64usize, 256usize, true),
            ("blk.0.attn_q.weight", 36, 2048, 2560, true), // >4M codes: multi-chunk I2_S
            ("blk.0.attn_k.weight", 34, 32, 256, true),
            ("blk.0.attn_v.weight", 41, 32, 256, false),
            ("blk.0.attn_output.weight", 142, 32, 256, true),
            ("blk.0.ffn_up.weight", 35, 32, 256, true),
        ] {
            let n = rows * cols;
            let codes = fixture_codes(n, ternary);
            let group = if ty == 34 || ty == 35 { 256 } else { 128 };
            let scales: Vec<u16> = (0..n / group)
                .map(|g| f32_to_f16(0.01 + g as f32 * 0.0007))
                .collect();
            let bytes = if ty == 36 {
                encode_blocks(ty, &codes, &[], Some(0.03125)).unwrap()
            } else {
                encode_blocks(ty, &codes, &scales, None).unwrap()
            };
            tensors.push((name.to_string(), vec![rows, cols], ty, bytes));
        }
        // Dense F32 norm + F16 embedding-ish (chunked dense path needs
        // >1MiB; keep small here, real files cover mode 3).
        let norm: Vec<u8> = (0..256)
            .flat_map(|i| (0.5f32 + i as f32 * 0.001).to_le_bytes())
            .collect();
        tensors.push(("blk.0.attn_norm.weight".into(), vec![256], 0, norm));
        let emb: Vec<u8> = (0..64 * 256)
            .flat_map(|i| f32_to_f16((i as f32 * 0.0001).sin()).to_le_bytes())
            .collect();
        tensors.push(("token_embd.weight".into(), vec![64, 256], 1, emb));

        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&kv_count.to_le_bytes());
        header.extend_from_slice(&kv);
        let table_len: usize = tensors
            .iter()
            .map(|t| 8 + t.0.len() + 4 + t.1.len() * 8 + 4 + 8)
            .sum();
        let data_start = ((header.len() + table_len) as u64 + 31) / 32 * 32;
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for t in &tensors {
            offset = (offset + 31) / 32 * 32;
            offsets.push(offset);
            offset += t.3.len() as u64;
        }
        for (t, off) in tensors.iter().zip(offsets.iter()) {
            header.extend_from_slice(&(t.0.len() as u64).to_le_bytes());
            header.extend_from_slice(t.0.as_bytes());
            header.extend_from_slice(&(t.1.len() as u32).to_le_bytes());
            for d in t.1.iter().rev() {
                header.extend_from_slice(&(*d as u64).to_le_bytes());
            }
            header.extend_from_slice(&t.2.to_le_bytes());
            header.extend_from_slice(&off.to_le_bytes());
        }
        header.resize(data_start as usize, 0);
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&header).unwrap();
        let mut written = data_start;
        for (t, off) in tensors.iter().zip(offsets.iter()) {
            let target = data_start + off;
            if written < target {
                f.write_all(&vec![0u8; (target - written) as usize])
                    .unwrap();
                written = target;
            }
            f.write_all(&t.3).unwrap();
            written += t.3.len() as u64;
        }
    }

    #[test]
    fn gguf_tensor_sizes_reject_overflow_and_out_of_file_ranges() {
        let tensor = GgufTensor {
            name: "hostile".into(),
            shape: vec![usize::MAX, 2],
            ty: 0,
            offset: 0,
        };
        assert!(tensor.checked_numel().is_err());
        assert!(gguf_byte_len(0, usize::MAX).is_err());
        let file = Gguf {
            path: String::new(),
            file_bytes: 8,
            metadata_raw: Vec::new(),
            kv: Vec::new(),
            tensors: Vec::new(),
            data_start: 8,
        };
        let valid_shape_but_outside = GgufTensor {
            name: "outside".into(), shape: vec![4], ty: 0, offset: 0,
        };
        assert!(file.read_tensor(&valid_shape_but_outside).is_err());
    }

    #[test]
    fn seed_export_verify_exact_and_stock() {
        // Standalone-compiled module (examples/native_export.rs), so no
        // crate::test_support: inline pid+counter+nanos uniqueness.
        static NEXT_DIR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "keim-native-export-test-{}-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("synthetic.gguf").to_string_lossy().into_owned();
        let seeded = dir.join("synthetic.keimnsd").to_string_lossy().into_owned();
        write_synthetic_gguf(&src);
        seed_native_gguf(&src, &seeded).unwrap();
        for (mode, name) in [
            (ExportMode::Exact, "exact.gguf"),
            (ExportMode::Stock, "stock.gguf"),
        ] {
            let out = dir.join(name).to_string_lossy().into_owned();
            let rep = export_gguf(&seeded, &out, mode).unwrap();
            assert_eq!(rep.tensors, 8);
            let v = verify_export(&seeded, &out).unwrap();
            assert!(v.metadata_exact, "{mode:?} metadata");
            assert!(v.codes_exact, "{mode:?} codes");
            assert!(v.dense_exact, "{mode:?} dense");
            assert!(v.scales_exact, "{mode:?} scales");
            if mode == ExportMode::Exact {
                assert_eq!(v.native_cosine, 1.0);
                assert_eq!(rep.max_scale_rel_err, 0.0);
            } else {
                // I2_S scale 0.03125 is exact in f16; cosine still 1.
                assert_eq!(v.native_cosine, 1.0);
                let g = open_gguf2(&out).unwrap();
                let tys: Vec<u32> = g.tensors.iter().map(|t| t.ty).collect();
                assert!(tys.contains(&42), "stock has Q2_0: {tys:?}");
                assert!(
                    !tys.contains(&143) && !tys.contains(&36),
                    "stock types {tys:?}"
                );
            }
        }
        // Maple stock refusal.
        assert!(stock_type("maple", 34).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
