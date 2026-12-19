//! Seedify import: compress existing Safetensors/GGUF weights into per-block
//! PRNG seeds + quantized coefficients (SeedLM-style), reconstruct on demand
//! tile-by-tile. The seedified artifact is a derivative of the source
//! weights — the source model's license travels with it. It can be
//! reconstructed/exported back to Safetensors; arbitrary-architecture
//! inference inside KeimKern is NOT claimed.
//!
//! Supported: Safetensors F32/F16/BF16; GGUF F32/F16/BF16 + quant
//! Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q4_K/Q5_K/Q6_K/Q8_K/ (Q4 minimum source; no Q3/Q2)
//! IQ4_NL/IQ4_XS (gguf_dequant; mixed Q4_K_M-style files included). Anything
//! else fails closed with a clear error — never silently mis-decoded.

use crate::keimkern::{basis_block, mix64, trit_from_bits};

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

fn checked_tensor_numel(shape: &[usize], format: &str, name: &str) -> Result<usize, String> {
    shape.iter().try_fold(1usize, |numel, dimension| {
        numel
            .checked_mul(*dimension)
            .ok_or_else(|| format!("{format}: tensor {name} shape element count overflows"))
    })
}

fn checked_tensor_bytes<'a>(
    bytes: &'a [u8],
    start: usize,
    numel: usize,
    bytes_per_element: usize,
    format: &str,
) -> Result<&'a [u8], String> {
    let length = numel
        .checked_mul(bytes_per_element)
        .ok_or_else(|| format!("{format}: tensor byte length overflows"))?;
    let end = start
        .checked_add(length)
        .ok_or_else(|| format!("{format}: tensor data range overflows"))?;
    bytes
        .get(start..end)
        .ok_or_else(|| format!("{format}: tensor data out of range"))
}

pub fn f16_to_f32(bits: u16) -> f32 {
    // 64K-entry table: powi-based decode was a serial bottleneck when
    // streaming F16 sources (one call per weight).
    static TABLE: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = Box::new([0.0f32; 65536]);
        for i in 0..65536 {
            t[i] = f16_to_f32_slow(i as u16);
        }
        t
    });
    table[bits as usize]
}
fn f16_to_f32_slow(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as u32;
    let v = if exp == 0 {
        (frac as f32) * (2f32).powi(-24)
    } else if exp == 31 {
        if frac == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + frac as f32 / 1024.0) * (2f32).powi(exp - 15)
    };
    if sign == 1 {
        -v
    } else {
        v
    }
}
pub fn f32_to_f16(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    let sign = if v.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = v.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_infinite() || a >= 65520.0 {
        return sign | 0x7c00;
    }
    let e = a.log2().floor() as i32;
    if e < -14 {
        let frac = (a / (2f32).powi(-24)).round() as u16;
        return sign | frac.min(0x3ff);
    }
    let frac = ((a / (2f32).powi(e) - 1.0) * 1024.0).round() as u16;
    if frac >= 1024 {
        return sign | (((e + 16) as u16) << 10);
    }
    sign | (((e + 15) as u16) << 10) | frac
}
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

// ------------------------------------------------------------- Safetensors
pub fn parse_safetensors(bytes: &[u8]) -> Result<Vec<Tensor>, String> {
    if bytes.len() < 8 {
        return Err("safetensors: file too small".into());
    }
    let header_len = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap()))
        .map_err(|_| "safetensors: header length overflows this platform")?;
    let data_start = 8usize
        .checked_add(header_len)
        .filter(|end| *end <= bytes.len())
        .ok_or("safetensors: header overruns file")?;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| format!("safetensors header JSON: {e}"))?;
    let obj = header
        .as_object()
        .ok_or("safetensors: header not an object")?;
    let mut tensors = Vec::new();
    let mut names: Vec<&String> = obj.keys().filter(|k| *k != "__metadata__").collect();
    names.sort();
    for name in names {
        let info = &obj[name];
        let dtype = info["dtype"].as_str().ok_or("safetensors: missing dtype")?;
        let mut shape: Vec<usize> = Vec::new();
        for v in info["shape"]
            .as_array()
            .ok_or("safetensors: missing shape")?
        {
            shape.push(
                usize::try_from(v.as_u64().ok_or("safetensors: bad shape value")?)
                    .map_err(|_| "safetensors: shape dimension overflows this platform")?,
            );
        }
        let offsets = info["data_offsets"]
            .as_array()
            .ok_or("safetensors: missing data_offsets")?;
        if offsets.len() != 2 {
            return Err("safetensors: data_offsets len != 2".into());
        }
        let start = usize::try_from(offsets[0].as_u64().ok_or("safetensors: bad offset")?)
            .map_err(|_| format!("safetensors: tensor {name} offset overflows this platform"))?;
        let end = usize::try_from(offsets[1].as_u64().ok_or("safetensors: bad offset")?)
            .map_err(|_| format!("safetensors: tensor {name} offset overflows this platform"))?;
        let absolute_start = data_start.checked_add(start);
        let absolute_end = data_start.checked_add(end);
        let (Some(absolute_start), Some(absolute_end)) = (absolute_start, absolute_end) else {
            return Err(format!("safetensors: tensor {name} offsets out of range"));
        };
        if end < start || absolute_end > bytes.len() {
            return Err(format!("safetensors: tensor {name} offsets out of range"));
        }
        let raw = &bytes[absolute_start..absolute_end];
        let numel = checked_tensor_numel(&shape, "safetensors", name)?;
        let data: Vec<f32> = match dtype {
            "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "F16" => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            "BF16" => raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            other => return Err(format!("safetensors: unsupported dtype {other} for tensor {name} (supported: F32/F16/BF16)")),
        };
        if data.len() != numel {
            return Err(format!(
                "safetensors: tensor {name} has {} values, shape implies {numel}",
                data.len()
            ));
        }
        tensors.push(Tensor {
            name: name.clone(),
            shape,
            data,
        });
    }
    Ok(tensors)
}

pub fn write_safetensors(tensors: &[Tensor]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for t in tensors {
        let bytes_len = t.numel() * 4;
        header.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": t.shape,
                "data_offsets": [offset, offset + bytes_len],
            }),
        );
        offset += bytes_len;
    }
    let header_json = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(header_json.as_bytes());
    for t in tensors {
        for v in &t.data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

// -------------------------------------------------------------------- GGUF
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self
            .pos
            .checked_add(n)
            .map_or(true, |e| e > self.bytes.len())
        {
            return Err("gguf: unexpected end of file".into());
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }
    fn skip_metadata_value(&mut self, ty: u32) -> Result<Option<u64>, String> {
        // GGUF metadata types: 0 u8,1 i8,2 u16,3 i16,4 u32,5 i32,6 f32,
        // 7 bool,8 string,9 array,10 u64,11 i64,12 f64
        match ty {
            0 | 1 | 7 => {
                let b = self.take(1)?;
                return Ok(Some(b[0] as u64));
            }
            2 | 3 => {
                let b = self.take(2)?;
                return Ok(Some(u16::from_le_bytes(b.try_into().unwrap()) as u64));
            }
            4 | 5 => {
                let v = self.u32()?;
                return Ok(Some(v as u64));
            }
            6 => {
                self.take(4)?;
            }
            8 => {
                self.string()?;
            }
            9 => {
                let elem_ty = self.u32()?;
                let count = self.u64()?;
                for _ in 0..count {
                    self.skip_metadata_value(elem_ty)?;
                }
            }
            10 | 11 | 12 => {
                let v = self.u64()?;
                return Ok(Some(v));
            }
            other => return Err(format!("gguf: unsupported metadata type {other}")),
        }
        Ok(None)
    }
}

pub fn parse_gguf(bytes: &[u8]) -> Result<Vec<Tensor>, String> {
    let mut r = Reader { bytes, pos: 0 };
    if r.take(4)? != b"GGUF" {
        return Err("gguf: bad magic".into());
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("gguf: unsupported version {version}"));
    }
    let tensor_count =
        usize::try_from(r.u64()?).map_err(|_| "gguf: tensor count overflows this platform")?;
    let kv_count =
        usize::try_from(r.u64()?).map_err(|_| "gguf: metadata count overflows this platform")?;
    let mut alignment = 32usize;
    for _ in 0..kv_count {
        let key = r.string()?;
        let ty = r.u32()?;
        let val = r.skip_metadata_value(ty)?;
        if key == "general.alignment" {
            if let Some(v) = val {
                alignment =
                    usize::try_from(v).map_err(|_| "gguf: alignment overflows this platform")?;
            }
        }
    }
    struct Info {
        name: String,
        shape: Vec<usize>,
        ty: u32,
        offset: usize,
    }
    let mut infos = Vec::new();
    for _ in 0..tensor_count {
        let name = r.string()?;
        let n_dims = usize::try_from(r.u32()?)
            .map_err(|_| "gguf: dimension count overflows this platform")?;
        let mut dims = Vec::new();
        for _ in 0..n_dims {
            dims.push(
                usize::try_from(r.u64()?)
                    .map_err(|_| "gguf: tensor dimension overflows this platform")?,
            );
        }
        // GGUF dims are innermost-first; reverse to row-major shape.
        dims.reverse();
        let ty = r.u32()?;
        let offset =
            usize::try_from(r.u64()?).map_err(|_| "gguf: tensor offset overflows this platform")?;
        infos.push(Info {
            name,
            shape: dims,
            ty,
            offset,
        });
    }
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 4096 {
        return Err(format!("gguf: bad alignment {alignment}"));
    }
    let data_start = r
        .pos
        .checked_add(alignment - 1)
        .map(|position| position / alignment * alignment)
        .ok_or("gguf: tensor data offset overflows")?;
    let mut tensors = Vec::new();
    for info in infos {
        let numel = checked_tensor_numel(&info.shape, "gguf", &info.name)?;
        let start = data_start
            .checked_add(info.offset)
            .ok_or("gguf: tensor data offset overflows")?;
        let data: Vec<f32> = match info.ty {
            0 => {
                // F32
                let raw = checked_tensor_bytes(bytes, start, numel, 4, "gguf")?;
                raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            }
            1 => {
                // F16
                let raw = checked_tensor_bytes(bytes, start, numel, 2, "gguf")?;
                raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect()
            }
            30 => {
                // BF16
                let raw = checked_tensor_bytes(bytes, start, numel, 2, "gguf")?;
                raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect()
            }
            8 => {
                // Q8_0: blocks of 32, f16 scale + 32 int8
                if numel % 32 != 0 {
                    return Err(format!("gguf: Q8_0 tensor {} numel {numel} not multiple of 32", info.name));
                }
                let blocks = numel / 32;
                let raw = checked_tensor_bytes(bytes, start, blocks, 34, "gguf")?;
                let mut out = Vec::with_capacity(numel);
                for b in 0..blocks {
                    let scale = f16_to_f32(u16::from_le_bytes(raw[b * 34..b * 34 + 2].try_into().unwrap()));
                    for i in 0..32 {
                        out.push(raw[b * 34 + 2 + i] as i8 as f32 * scale);
                    }
                }
                out
            }
            ty if crate::gguf_dequant::is_supported_quant(ty) => {
                let nbytes = usize::try_from(crate::gguf_dequant::byte_len(ty, numel)?)
                    .map_err(|_| "gguf: tensor byte length overflows this platform")?;
                let end = start
                    .checked_add(nbytes)
                    .ok_or("gguf: tensor data range overflows")?;
                let raw = bytes
                    .get(start..end)
                    .ok_or("gguf: tensor data out of range")?;
                let mut out = vec![0.0f32; numel];
                crate::gguf_dequant::dequant(ty, raw, &mut out)?;
                out
            }
            other => {
                return Err(format!(
                    "gguf: unsupported tensor type {other} for {} (supported: F32=0, F16=1, Q8_0=8, BF16=30, quant Q4_0=2 Q4_1=3 Q5_0=6 Q5_1=7 Q8_1=9 Q4_K=12 Q5_K=13 Q6_K=14 Q8_K=15 IQ4_NL=20 IQ4_XS=23)",
                    info.name
                ))
            }
        };
        tensors.push(Tensor {
            name: info.name,
            shape: info.shape,
            data,
        });
    }
    Ok(tensors)
}

pub fn parse_model_file(path: &str) -> Result<Vec<Tensor>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if bytes.starts_with(b"GGUF") {
        parse_gguf(&bytes)
    } else {
        parse_safetensors(&bytes)
    }
}

// ------------------------------------------------------------------ seedify
#[derive(Clone, Debug)]
pub struct SeedifyConfig {
    pub block: usize,      // weights per block
    pub basis_k: usize,    // basis vectors per block
    pub candidates: usize, // seed candidates searched per block
    pub master_seed: u64,
}
impl Default for SeedifyConfig {
    fn default() -> Self {
        SeedifyConfig {
            block: 64,
            basis_k: 4,
            candidates: 128,
            master_seed: 0x5eed_1f1e,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SeedBlock {
    pub candidate: u16,
    pub scale_f16: u16,
    pub alpha_q: Vec<i8>,
}
#[derive(Clone, Debug)]
pub struct SeedTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub blocks: Vec<SeedBlock>,
}
#[derive(Clone, Debug)]
pub struct SeedCheckpoint {
    pub cfg: SeedifyConfig,
    pub tensors: Vec<SeedTensor>,
}
#[derive(Clone, Debug)]
pub struct SeedifyReport {
    pub source_bytes: usize,
    pub checkpoint_bytes: usize,
    pub weights: usize,
    pub bits_per_weight: f64,
    pub mse: f64,
    pub cosine: f64,
    pub per_tensor: Vec<(String, f64, f64)>, // name, mse, cosine
}

fn basis_value(master: u64, block_idx: usize, candidate: usize, k: usize, i: usize) -> f32 {
    let seed = mix64(
        master
            ^ (block_idx as u64).wrapping_mul(0x9e37_79b9)
            ^ (candidate as u64).wrapping_mul(0xbf58_476d),
    );
    trit_from_bits(basis_block(seed, k, 0, i / 32) >> ((i % 32) * 2))
}

/// Least-squares alpha for w ~= sum_k alpha_k B_k (normal equations, k small).
fn basis_matrix(
    cfg: &SeedifyConfig,
    block_idx: usize,
    candidate: usize,
    len: usize,
) -> Vec<Vec<f32>> {
    (0..cfg.basis_k)
        .map(|k| {
            (0..len)
                .map(|i| basis_value(cfg.master_seed, block_idx, candidate, k, i))
                .collect()
        })
        .collect()
}
fn solve_alpha_basis(basis: &[Vec<f32>], w: &[f32]) -> Vec<f32> {
    let k = basis.len();
    let mut ata = vec![vec![0.0f64; k]; k];
    let mut atw = vec![0.0f64; k];
    for a in 0..k {
        for b in 0..k {
            let mut acc = 0.0;
            for i in 0..w.len() {
                acc += basis[a][i] as f64 * basis[b][i] as f64;
            }
            ata[a][b] = acc;
        }
        let mut acc = 0.0;
        for i in 0..w.len() {
            acc += basis[a][i] as f64 * w[i] as f64;
        }
        atw[a] = acc;
    }
    for a in 0..k {
        ata[a][a] += 1e-6;
    }
    // Gaussian elimination.
    let mut m: Vec<Vec<f64>> = (0..k)
        .map(|a| {
            let mut row = ata[a].clone();
            row.push(atw[a]);
            row
        })
        .collect();
    for col in 0..k {
        let piv = (col..k)
            .max_by(|&a, &b| m[a][col].abs().partial_cmp(&m[b][col].abs()).unwrap())
            .unwrap();
        m.swap(col, piv);
        let d = m[col][col];
        for j in col..=k {
            m[col][j] /= d;
        }
        for row in 0..k {
            if row != col {
                let f = m[row][col];
                for j in col..=k {
                    m[row][j] -= f * m[col][j];
                }
            }
        }
    }
    (0..k).map(|a| m[a][k] as f32).collect()
}

fn block_mse_basis(basis: &[Vec<f32>], alpha: &[f32], w: &[f32]) -> f64 {
    let mut err = 0.0f64;
    for i in 0..w.len() {
        let mut pred = 0.0f32;
        for (k, a) in alpha.iter().enumerate() {
            pred += a * basis[k][i];
        }
        err += (pred - w[i]) as f64 * (pred - w[i]) as f64;
    }
    err / w.len() as f64
}

pub fn seedify(
    tensors: &[Tensor],
    cfg: &SeedifyConfig,
    source_bytes: usize,
) -> (SeedCheckpoint, SeedifyReport) {
    let mut out_tensors = Vec::new();
    let mut total_weights = 0usize;
    let mut total_sq_err = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_src = 0.0f64;
    let mut norm_rec = 0.0f64;
    let mut per_tensor = Vec::new();
    for t in tensors {
        let numel = t.numel();
        total_weights += numel;
        let n_blocks = (numel + cfg.block - 1) / cfg.block;
        let mut blocks = Vec::with_capacity(n_blocks);
        let mut t_err = 0.0f64;
        let mut t_dot = 0.0f64;
        let mut t_ns = 0.0f64;
        let mut t_nr = 0.0f64;
        for b in 0..n_blocks {
            let start = b * cfg.block;
            let end = (start + cfg.block).min(numel);
            let mut w = vec![0.0f32; cfg.block];
            w[..end - start].copy_from_slice(&t.data[start..end]);
            // Seed search: best candidate by least-squares MSE.
            let mut best: Option<(f64, usize, Vec<f32>)> = None;
            for cand in 0..cfg.candidates {
                let basis = basis_matrix(cfg, b, cand, w.len());
                let alpha = solve_alpha_basis(&basis, &w);
                let mse = block_mse_basis(&basis, &alpha, &w);
                if best.as_ref().map_or(true, |(bm, _, _)| mse < *bm) {
                    best = Some((mse, cand, alpha));
                }
            }
            let (_, cand, alpha) = best.unwrap();
            // Quantize alpha to int8 with shared per-block scale (f16).
            let max_a = alpha
                .iter()
                .map(|a| a.abs())
                .fold(0.0f32, f32::max)
                .max(1e-12);
            let scale = max_a / 127.0;
            let alpha_q: Vec<i8> = alpha
                .iter()
                .map(|a| (a / scale).round().clamp(-127.0, 127.0) as i8)
                .collect();
            let scale_deq = f16_to_f32(f32_to_f16(scale));
            let alpha_deq: Vec<f32> = alpha_q.iter().map(|q| *q as f32 * scale_deq).collect();
            for i in 0..(end - start) {
                let mut pred = 0.0f32;
                for (k, a) in alpha_deq.iter().enumerate() {
                    pred += a * basis_value(cfg.master_seed, b, cand, k, i);
                }
                let src = t.data[start + i];
                t_err += (pred - src) as f64 * (pred - src) as f64;
                t_dot += pred as f64 * src as f64;
                t_ns += src as f64 * src as f64;
                t_nr += pred as f64 * pred as f64;
            }
            blocks.push(SeedBlock {
                candidate: cand as u16,
                scale_f16: f32_to_f16(scale),
                alpha_q,
            });
        }
        total_sq_err += t_err;
        dot += t_dot;
        norm_src += t_ns;
        norm_rec += t_nr;
        per_tensor.push((
            t.name.clone(),
            if numel > 0 { t_err / numel as f64 } else { 0.0 },
            if t_ns > 0.0 && t_nr > 0.0 {
                t_dot / (t_ns.sqrt() * t_nr.sqrt())
            } else {
                0.0
            },
        ));
        out_tensors.push(SeedTensor {
            name: t.name.clone(),
            shape: t.shape.clone(),
            blocks,
        });
    }
    let ckpt = SeedCheckpoint {
        cfg: cfg.clone(),
        tensors: out_tensors,
    };
    let checkpoint_bytes = serialize_seed_checkpoint(&ckpt).len();
    let report = SeedifyReport {
        source_bytes,
        checkpoint_bytes,
        weights: total_weights,
        bits_per_weight: if total_weights > 0 {
            checkpoint_bytes as f64 * 8.0 / total_weights as f64
        } else {
            0.0
        },
        mse: if total_weights > 0 {
            total_sq_err / total_weights as f64
        } else {
            0.0
        },
        cosine: if norm_src > 0.0 && norm_rec > 0.0 {
            dot / (norm_src.sqrt() * norm_rec.sqrt())
        } else {
            0.0
        },
        per_tensor,
    };
    (ckpt, report)
}

/// Reconstruct one block on demand (tile-by-tile; no whole-matrix materialize
/// needed by callers that stream blocks).
pub fn reconstruct_block(
    ckpt: &SeedCheckpoint,
    tensor_idx: usize,
    block_idx: usize,
    out: &mut [f32],
) {
    let block = &ckpt.tensors[tensor_idx].blocks[block_idx];
    let scale = f16_to_f32(block.scale_f16);
    for (i, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (k, q) in block.alpha_q.iter().enumerate() {
            acc += *q as f32
                * scale
                * basis_value(
                    ckpt.cfg.master_seed,
                    block_idx,
                    block.candidate as usize,
                    k,
                    i,
                );
        }
        *slot = acc;
    }
}

pub fn reconstruct_tensor(ckpt: &SeedCheckpoint, tensor_idx: usize) -> Tensor {
    let st = &ckpt.tensors[tensor_idx];
    let numel: usize = st.shape.iter().product();
    let mut data = vec![0.0f32; numel];
    let mut tile = vec![0.0f32; ckpt.cfg.block];
    for (b, _) in st.blocks.iter().enumerate() {
        reconstruct_block(ckpt, tensor_idx, b, &mut tile);
        let start = b * ckpt.cfg.block;
        let end = (start + ckpt.cfg.block).min(numel);
        data[start..end].copy_from_slice(&tile[..end - start]);
    }
    Tensor {
        name: st.name.clone(),
        shape: st.shape.clone(),
        data,
    }
}

const SEED_MAGIC: &[u8; 8] = b"KEIMSEED";
pub fn serialize_seed_checkpoint(ckpt: &SeedCheckpoint) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(SEED_MAGIC);
    for v in [
        ckpt.cfg.block as u64,
        ckpt.cfg.basis_k as u64,
        ckpt.cfg.candidates as u64,
        ckpt.cfg.master_seed,
    ] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&(ckpt.tensors.len() as u64).to_le_bytes());
    for t in &ckpt.tensors {
        buf.extend_from_slice(&(t.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(t.name.as_bytes());
        buf.extend_from_slice(&(t.shape.len() as u64).to_le_bytes());
        for d in &t.shape {
            buf.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&(t.blocks.len() as u64).to_le_bytes());
        for b in &t.blocks {
            buf.extend_from_slice(&b.candidate.to_le_bytes());
            buf.extend_from_slice(&b.scale_f16.to_le_bytes());
            for q in &b.alpha_q {
                buf.push(*q as u8);
            }
        }
    }
    buf
}
pub fn deserialize_seed_checkpoint(bytes: &[u8]) -> Result<SeedCheckpoint, String> {
    let mut r = Reader { bytes, pos: 0 };
    if r.take(8)? != SEED_MAGIC {
        return Err("seed checkpoint: bad magic".into());
    }
    let cfg = SeedifyConfig {
        block: r.u64()? as usize,
        basis_k: r.u64()? as usize,
        candidates: r.u64()? as usize,
        master_seed: r.u64()?,
    };
    if cfg.block == 0 || cfg.basis_k == 0 || cfg.basis_k > 1024 || cfg.candidates == 0 {
        return Err("seed checkpoint: bad config".into());
    }
    let n = r.u64()? as usize;
    if n > 1_000_000 {
        return Err("seed checkpoint: implausible tensor count".into());
    }
    let mut tensors = Vec::new();
    for _ in 0..n {
        let name_len = u32::from_le_bytes(r.take(4)?.try_into().unwrap()) as usize;
        if name_len > 4096 {
            return Err("seed checkpoint: name too long".into());
        }
        let name = String::from_utf8_lossy(r.take(name_len)?).into_owned();
        let n_dims = r.u64()? as usize;
        let mut shape = Vec::new();
        for _ in 0..n_dims {
            shape.push(r.u64()? as usize);
        }
        let n_blocks = r.u64()? as usize;
        let mut blocks = Vec::new();
        for _ in 0..n_blocks {
            let candidate = u16::from_le_bytes(r.take(2)?.try_into().unwrap());
            let scale_f16 = u16::from_le_bytes(r.take(2)?.try_into().unwrap());
            let alpha_q: Vec<i8> = r.take(cfg.basis_k)?.iter().map(|b| *b as i8).collect();
            blocks.push(SeedBlock {
                candidate,
                scale_f16,
                alpha_q,
            });
        }
        tensors.push(SeedTensor {
            name,
            shape,
            blocks,
        });
    }
    Ok(SeedCheckpoint { cfg, tensors })
}

/// Build a small GGUF fixture (F32/F16/Q8_0/BF16 tensors) for tests/demo.
pub fn write_gguf_fixture(tensors: &[Tensor], types: &[u32]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // one metadata kv
    let key = "general.alignment";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes()); // u32 type... value stored as u64 slot in our reader path? use type 10
                                                // NOTE: rewrite type as u64 (10) to match skip logic returning value.
    let n = buf.len();
    buf[n - 4..n].copy_from_slice(&10u32.to_le_bytes());
    buf.extend_from_slice(&32u64.to_le_bytes());
    // tensor infos with offsets
    let mut offset = 0usize;
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    for (t, ty) in tensors.iter().zip(types.iter()) {
        buf.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        buf.extend_from_slice(t.name.as_bytes());
        buf.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for d in t.shape.iter().rev() {
            buf.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(offset as u64).to_le_bytes());
        let blob: Vec<u8> = match ty {
            0 => t.data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            1 => t
                .data
                .iter()
                .flat_map(|v| f32_to_f16(*v).to_le_bytes())
                .collect(),
            30 => t
                .data
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            8 => {
                let mut out = Vec::new();
                for chunk in t.data.chunks(32) {
                    let max = chunk
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0f32, f32::max)
                        .max(1e-12);
                    let scale = max / 127.0;
                    out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
                    for v in chunk {
                        out.push((v / scale).round().clamp(-127.0, 127.0) as i8 as u8);
                    }
                }
                out
            }
            2 => {
                // Q4_0 fixture encoder
                let mut out = Vec::new();
                for chunk in t.data.chunks(32) {
                    let max = chunk
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0f32, f32::max)
                        .max(1e-12);
                    let scale = max / 7.0;
                    out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
                    for j in 0..16 {
                        let lo = ((chunk[j] / scale).round() as i32 + 8).clamp(0, 15) as u8;
                        let hi = ((chunk[j + 16] / scale).round() as i32 + 8).clamp(0, 15) as u8;
                        out.push(lo | (hi << 4));
                    }
                }
                out
            }
            12 => {
                // Q4_K fixture encoder (d=dmin=0.001; small-magnitude data)
                let mut out = Vec::new();
                for chunk in t.data.chunks(256) {
                    let (d, dmin) = (0.001f32, 0.001f32);
                    let mut sc = [0u8; 8];
                    let mut mn = [0u8; 8];
                    let mut codes = [0u8; 256];
                    for j in 0..8 {
                        let sub = &chunk[j * 32..j * 32 + 32];
                        let lo = sub.iter().cloned().fold(f32::INFINITY, f32::min);
                        let hi = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        sc[j] = (((hi - lo) / 15.0 / d).ceil() as i32).clamp(1, 63) as u8;
                        mn[j] = ((-lo / dmin).round() as i32).clamp(0, 63) as u8;
                        for l in 0..32 {
                            codes[j * 32 + l] = (((sub[l] + dmin * mn[j] as f32)
                                / (d * sc[j] as f32))
                                .round() as i32)
                                .clamp(0, 15) as u8;
                        }
                    }
                    out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    out.extend_from_slice(&f32_to_f16(dmin).to_le_bytes());
                    let mut scales = [0u8; 12];
                    for j in 0..4 {
                        scales[j] = sc[j] | ((sc[j + 4] >> 4) << 6);
                        scales[j + 4] = mn[j] | ((mn[j + 4] >> 4) << 6);
                        scales[j + 8] = (sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4);
                    }
                    out.extend_from_slice(&scales);
                    for grp in 0..4 {
                        for l in 0..32 {
                            out.push(codes[grp * 64 + l] | (codes[grp * 64 + 32 + l] << 4));
                        }
                    }
                }
                out
            }
            14 => {
                // Q6_K fixture encoder (d=0.001)
                let mut out = Vec::new();
                for chunk in t.data.chunks(256) {
                    let d = 0.001f32;
                    let mut scales = [0i8; 16];
                    let mut codes = [0u8; 256];
                    // scale index per position follows dequant layout:
                    // half h, l in 0..32, quadrant q: sc[h*8 + (l/16) + 2q]
                    for h in 0..2 {
                        for q in 0..4 {
                            for half_l in 0..2 {
                                let is = h * 8 + half_l + 2 * q;
                                let mut max = 0.0f32;
                                for l in half_l * 16..half_l * 16 + 16 {
                                    max = max.max(chunk[h * 128 + q * 32 + l].abs());
                                }
                                scales[is] = ((max / 32.0 / d).ceil() as i32).clamp(1, 127) as i8;
                            }
                        }
                    }
                    for h in 0..2 {
                        for q in 0..4 {
                            for l in 0..32 {
                                let is = h * 8 + (l / 16) + 2 * q;
                                let v = chunk[h * 128 + q * 32 + l];
                                codes[h * 128 + q * 32 + l] = ((v / (d * scales[is] as f32)).round()
                                    as i32
                                    + 32)
                                    .clamp(0, 63)
                                    as u8;
                            }
                        }
                    }
                    let mut ql = [0u8; 128];
                    let mut qh = [0u8; 64];
                    for h in 0..2 {
                        for l in 0..32 {
                            let q1 = codes[h * 128 + l];
                            let q2 = codes[h * 128 + 32 + l];
                            let q3 = codes[h * 128 + 64 + l];
                            let q4 = codes[h * 128 + 96 + l];
                            ql[h * 64 + l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
                            ql[h * 64 + 32 + l] = (q2 & 0xF) | ((q4 & 0xF) << 4);
                            qh[h * 32 + l] = ((q1 >> 4) & 3)
                                | (((q2 >> 4) & 3) << 2)
                                | (((q3 >> 4) & 3) << 4)
                                | (((q4 >> 4) & 3) << 6);
                        }
                    }
                    out.extend_from_slice(&ql);
                    out.extend_from_slice(&qh);
                    out.extend(scales.iter().map(|v| *v as u8));
                    out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                }
                out
            }
            _ => Vec::new(),
        };
        offset += blob.len();
        // align next tensor to 32
        let pad = (32 - (offset % 32)) % 32;
        offset += pad;
        blobs.push(blob);
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for blob in blobs {
        buf.extend_from_slice(&blob);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keimkern::Rng;
    fn fixture_tensors() -> Vec<Tensor> {
        let mut rng = Rng::new(7);
        vec![
            Tensor {
                name: "a.weight".into(),
                shape: vec![64, 64],
                data: (0..4096).map(|_| rng.gauss() * 0.1).collect(),
            },
            Tensor {
                name: "b.weight".into(),
                shape: vec![32, 32],
                data: (0..1024).map(|_| rng.gauss() * 0.05).collect(),
            },
        ]
    }
    #[test]
    fn safetensors_roundtrip_and_seedify() {
        let tensors = fixture_tensors();
        let bytes = write_safetensors(&tensors);
        let parsed = parse_safetensors(&bytes).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].data, tensors[0].data);
        let (ckpt, report) = seedify(&parsed, &SeedifyConfig::default(), bytes.len());
        assert!(
            report.bits_per_weight < 2.0,
            "bpw {}",
            report.bits_per_weight
        );
        assert!(report.cosine > 0.4, "cosine {}", report.cosine); // random-Gaussian fixture is near worst-case
        let ser = serialize_seed_checkpoint(&ckpt);
        assert_eq!(ser.len(), report.checkpoint_bytes);
        let loaded = deserialize_seed_checkpoint(&ser).unwrap();
        let rec = reconstruct_tensor(&loaded, 0);
        let mse: f64 = rec
            .data
            .iter()
            .zip(tensors[0].data.iter())
            .map(|(a, b)| (*a - *b) as f64 * (*a - *b) as f64)
            .sum::<f64>()
            / rec.data.len() as f64;
        assert!((mse - report.per_tensor[0].1).abs() < 1e-9);
    }

    #[test]
    fn safetensors_rejects_shape_product_overflow() {
        let header = serde_json::json!({
            "tensor": {
                "dtype": "F32",
                "shape": [4_294_967_296u64, 4_294_967_296u64],
                "data_offsets": [0, 0]
            }
        })
        .to_string();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());

        assert!(parse_safetensors(&bytes)
            .unwrap_err()
            .contains("element count overflows"));
    }

    #[test]
    fn gguf_rejects_shape_product_overflow() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(b"t");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&4_294_967_296u64.to_le_bytes());
        bytes.extend_from_slice(&4_294_967_296u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());

        assert!(parse_gguf(&bytes)
            .unwrap_err()
            .contains("element count overflows"));
    }
    #[test]
    fn gguf_fixture_types_and_fail_closed() {
        let tensors = fixture_tensors();
        for ty in [0u32, 1, 30, 8] {
            let bytes = write_gguf_fixture(&tensors, &[ty, ty]);
            let parsed = parse_gguf(&bytes).unwrap();
            assert_eq!(parsed[0].shape, vec![64, 64]);
            let mse: f64 = parsed[0]
                .data
                .iter()
                .zip(tensors[0].data.iter())
                .map(|(a, b)| (*a - *b) as f64 * (*a - *b) as f64)
                .sum::<f64>()
                / 4096.0;
            assert!(mse < 1e-4, "type {ty} mse {mse}");
        }
        // Lower quants (Q4_0/Q4_K/Q6_K) decode via gguf_dequant.
        let small: Vec<Tensor> = tensors
            .iter()
            .map(|t| Tensor {
                name: t.name.clone(),
                shape: t.shape.clone(),
                data: t.data.iter().map(|v| v * 0.1).collect(),
            })
            .collect();
        for ty in [2u32, 12, 14] {
            let bytes = write_gguf_fixture(&small, &[ty, ty]);
            let parsed = parse_gguf(&bytes).unwrap();
            let mse: f64 = parsed[0]
                .data
                .iter()
                .zip(small[0].data.iter())
                .map(|(a, b)| (*a - *b) as f64 * (*a - *b) as f64)
                .sum::<f64>()
                / 4096.0;
            assert!(mse < 1e-5, "type {ty} mse {mse}");
            // Streaming path agrees with legacy parse.
            let path = crate::test_support::unique_temp_path(&format!("keim-ggufq-{ty}.gguf"));
            std::fs::write(&path, &bytes).unwrap();
            let src = open_model(path.to_str().unwrap()).unwrap();
            let mut streamed = Vec::new();
            stream_tensor(&src, &src.tensors[0], 256, |vals| {
                streamed.extend_from_slice(vals);
                Ok(())
            })
            .unwrap();
            assert_eq!(streamed, parsed[0].data);
            std::fs::remove_file(&path).ok();
        }
        let bytes = write_gguf_fixture(&tensors, &[999, 0]); // unknown type unsupported
        assert!(parse_gguf(&bytes).is_err());
    }

    #[test]
    fn selected_q6k_embedding_rows_decode_exactly_and_remain_bounded() {
        let fixture = Tensor {
            name: "token_embd.weight".into(),
            shape: vec![3, 256],
            data: (0..768)
                .map(|index| ((index as f32 * 0.013).sin()) * 0.08)
                .collect(),
        };
        let bytes = write_gguf_fixture(&[fixture], &[14]);
        let path = crate::test_support::unique_temp_path("keim-selected-q6k-rows.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let parsed = parse_gguf(&bytes).unwrap();
        let source = open_model(path.to_str().unwrap()).unwrap();
        let tensor = source
            .tensors
            .iter()
            .find(|tensor| tensor.name == "token_embd.weight")
            .unwrap();
        assert_eq!(tensor.dtype, SourceDtype::GgufQuant(14));
        let selected = read_tensor_rows(tensor, &[0, 2]).unwrap();
        assert_eq!(selected.len(), 2);
        for (row_id, row) in selected {
            assert_eq!(row.len(), 256);
            assert_eq!(row, parsed[0].data[row_id * 256..(row_id + 1) * 256]);
        }
        std::fs::remove_file(&path).unwrap();

        let artifact = "/tmp/Qwen3.5-0.8B-Q4_K_M.gguf";
        if std::path::Path::new(artifact).is_file() {
            let source = open_model(artifact).unwrap();
            let tensor = source
                .tensors
                .iter()
                .find(|tensor| tensor.name == "token_embd.weight")
                .unwrap();
            assert_eq!(tensor.dtype, SourceDtype::GgufQuant(14));
            assert_eq!(tensor.shape, vec![248_320, 1_024]);
            let selected = read_tensor_rows(tensor, &[0, 17, 248_319]).unwrap();
            assert_eq!(selected.len(), 3);
            assert!(selected.iter().all(|(id, row)| {
                *id < 248_320 && row.len() == 1_024 && row.iter().all(|value| value.is_finite())
            }));
        }
    }
}

// =====================================================================
// Seedify v2: packed format, fast candidate screening, streaming file IO.
//
// Why v2: v1 (block64/k4/cand128, unpacked int8 coefficients) measured
// ~51k weights/s and cosine 0.468 at ~1bpw on structured weights — a 9B
// model would take ~49 hours and reconstruct poorly. v2 uses SeedLM-style
// small blocks with packed int4 coefficients:
//   quality 3bpw: block16, k8, 256 candidates (8b seed + 8x4b coeff + 8b scale)
//   compact 1bpw: block32, k4, 256 candidates (8b + 4x4b + 8b)
// Candidate basis sets are precomputed once (candidate index IS the seed)
// and screened with a vectorizable energy approximation; the top few are
// solved exactly (least squares + quantized-coefficient MSE). File IO is
// streaming tensor-by-tensor/chunk-by-chunk: bounded RAM regardless of
// model size. 1-D tensors and tiny tensors are stored raw-f16 (norms and
// biases are cheap and seedifying them is disproportionately harmful).
// v1 checkpoints remain readable via deserialize_seed_checkpoint.
// =====================================================================

use std::io::{Read, Seek, SeekFrom, Write};

/// Hard cap on seedify worker threads regardless of config/CLI
/// value: each worker allocates its own screening buffers, so an
/// unbounded `threads` is a memory-amplification knob, not just CPU.
pub const MAX_SEEDIFY_THREADS: usize = 16;

/// Effective worker count for `requested` threads over `n_blocks`
/// blocks: at least 1, never more than the cap, the block count, or
/// the machine's parallelism.
pub fn capped_seedify_threads(requested: usize, n_blocks: usize) -> usize {
    let machine = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    requested
        .max(1)
        .min(MAX_SEEDIFY_THREADS)
        .min(machine.max(1))
        .min(n_blocks.max(1))
}

#[derive(Clone, Debug)]
pub struct SeedifyConfig2 {
    pub block: usize,
    pub basis_k: usize,
    pub candidates: usize, // power of two
    pub coeff_bits: usize,
    pub master_seed: u64,
    pub threads: usize,
    pub exact_top: usize,
    pub raw_threshold: usize, // numel below this (or ndim<2) stored raw-f16
    pub coord_descent: bool,  // integer coordinate-descent refinement of coeffs
}
impl SeedifyConfig2 {
    pub fn quality_3bpw() -> Self {
        SeedifyConfig2 {
            block: 16,
            basis_k: 8,
            candidates: 256,
            coeff_bits: 4,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: false,
        }
    }
    /// Higher-fidelity preset for teacher copies: 3bpw reconstruction
    /// (cosine ~0.915 on SmolLM2-135M) destroys small-model generation;
    /// teaching needs a fidelity tier above storage tier. block8/k8:
    /// (8 seed + 8x4 coeff + 8 scale)/8 = 6 bits/weight.
    pub fn quality_6bpw() -> Self {
        SeedifyConfig2 {
            block: 8,
            basis_k: 8,
            candidates: 256,
            coeff_bits: 4,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: false,
        }
    }
    pub fn compact_1bpw() -> Self {
        SeedifyConfig2 {
            block: 32,
            basis_k: 4,
            candidates: 256,
            coeff_bits: 4,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: false,
        }
    }
    /// Fidelity-improved 3bpw: deeper seed search paid for with 3-bit
    /// coefficients and a wider basis (10 seed + 10x3 coeff + 8 scale
    /// = 48 bits/block16), plus integer coordinate-descent refinement.
    /// Measured on SmolLM2-135M sampled blocks: cosine 0.940 vs 0.915
    /// for quality_3bpw at identical bpw (generation verdict in
    /// docs/seedify-fidelity.md).
    pub fn quality_3bpw_v2() -> Self {
        SeedifyConfig2 {
            block: 16,
            basis_k: 10,
            candidates: 1024,
            coeff_bits: 3,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: true,
        }
    }
    pub fn quality_35bpw() -> Self {
        SeedifyConfig2 {
            block: 16,
            basis_k: 10,
            candidates: 256,
            coeff_bits: 4,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: true,
        }
    }
    pub fn quality_4bpw() -> Self {
        // k12/coeff4 (cos 0.969) beats k8/coeff6 (cos 0.918) at same bpw:
        // basis dimension matters more than coefficient precision.
        SeedifyConfig2 {
            block: 16,
            basis_k: 12,
            candidates: 256,
            coeff_bits: 4,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: true,
        }
    }
    pub fn quality_45bpw() -> Self {
        SeedifyConfig2 {
            block: 16,
            basis_k: 14,
            candidates: 256,
            coeff_bits: 4,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: true,
        }
    }
    pub fn quality_5bpw() -> Self {
        SeedifyConfig2 {
            block: 8,
            basis_k: 6,
            candidates: 256,
            coeff_bits: 4,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: true,
        }
    }
    pub fn quality_55bpw() -> Self {
        SeedifyConfig2 {
            block: 8,
            basis_k: 7,
            candidates: 256,
            coeff_bits: 4,
            master_seed: 0x5eed_1f1e,
            threads: 4,
            exact_top: 4,
            raw_threshold: 4096,
            coord_descent: true,
        }
    }
    pub fn bits_per_block(&self) -> usize {
        (usize::BITS - (self.candidates - 1).leading_zeros()) as usize
            + self.basis_k * self.coeff_bits
            + 8
    }
    pub fn bytes_per_block(&self) -> usize {
        (self.bits_per_block() + 7) / 8
    }
    pub fn nominal_bpw(&self) -> f64 {
        self.bytes_per_block() as f64 * 8.0 / self.block as f64
    }
    fn validate(&self) -> Result<(), String> {
        if self.block == 0
            || self.block > 64
            || self.basis_k == 0
            || self.basis_k > self.block
            || self.basis_k > 16
        {
            return Err("seedify2: bad block/basis_k".into());
        }
        if self.candidates < 2 || !self.candidates.is_power_of_two() || self.candidates > 65536 {
            return Err("seedify2: candidates must be a power of two in [2,65536]".into());
        }
        if !(2..=8).contains(&self.coeff_bits) {
            return Err("seedify2: coeff_bits in [2,8]".into());
        }
        Ok(())
    }
}

fn scale_to_code(scale: f32) -> (u8, f32) {
    if !(scale > 0.0) || !scale.is_finite() {
        return (0, 0.0);
    }
    let code = (scale.log2() * 8.0).ceil() as i32 + 128;
    let code = code.clamp(1, 255) as u8;
    (code, ((code as f32 - 128.0) / 8.0).exp2())
}
fn code_to_scale(code: u8) -> f32 {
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
pub(crate) fn screen_batch(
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

struct BasisSet {
    cfg: SeedifyConfig2,
    // screening layout: basis_t[(k*block+i)*cand + c]
    basis_t: Vec<f32>,
    // exact layout: basis_c[(c*k+k)*block + i]
    basis_c: Vec<f32>,
    gram_inv: Vec<f64>,    // [c*k*k + a*k + b]
    gram_inv_t: Vec<f32>,  // [c*k*16 + b*16 + a] f32 transposed, padded a<16
    gdiag: Vec<f32>,       // [c*k + k]
    inv_gdiag_t: Vec<f32>, // [k*cand + c] reciprocal, energy-screen layout
}
impl BasisSet {
    fn new(cfg: &SeedifyConfig2) -> Result<BasisSet, String> {
        cfg.validate()?;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        let mut basis_c = vec![0.0f32; cand * k * block];
        for c in 0..cand {
            let seed = mix64(cfg.master_seed ^ (c as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            for kk in 0..k {
                for i in 0..block {
                    basis_c[(c * k + kk) * block + i] =
                        trit_from_bits(basis_block(seed, kk, 0, i / 32) >> ((i % 32) * 2));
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
            // Invert via Gauss-Jordan.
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
                    return Err("seedify2: singular basis gram".into());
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
        Ok(BasisSet {
            cfg: cfg.clone(),
            basis_t,
            basis_c,
            gram_inv,
            gram_inv_t,
            gdiag,
            inv_gdiag_t,
        })
    }

    /// Seedify one block (len == cfg.block, zero-padded by caller).
    /// Returns packed bytes; also reconstructed values in `rec`.
    fn seedify_block(
        &self,
        w: &[f32],
        btw: &mut [f32],
        energy: &mut [f32],
        packed: &mut [u8],
        rec: &mut [f32],
    ) {
        let cfg = &self.cfg;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        for v in packed.iter_mut() {
            *v = 0;
        }
        if w.iter().all(|v| *v == 0.0) {
            for v in rec.iter_mut() {
                *v = 0.0;
            }
            return; // candidate 0, scale code 0, coeffs 0 -> reconstructs zeros
        }
        // Screen: btw[k*cand + c] = sum_i basis_t[(k*block+i)*cand+c] * w[i]
        screen_batch(&self.basis_t, k, block, cand, w, btw, 1);
        self.finish_block(w, btw, energy, packed, rec);
    }

    /// Seedify `n_blocks` consecutive blocks (vals zero-padded to
    /// n_blocks*block by caller). Batched screening shares each basis
    /// load across 8 blocks; per-block finish is identical to
    /// seedify_block, so output is byte-identical to the single path
    /// (FMA vs mul+add can differ in last ulp of btw; candidate choice
    /// flips only on exact near-ties, documented in docs/cpu-seedify.md).
    fn seedify_blocks_batch(
        &self,
        vals: &[f32],
        packed_all: &mut [u8],
        rec_all: &mut [f32],
        btw_all: &mut [f32],
        energy: &mut [f32],
    ) {
        let cfg = &self.cfg;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        let bpb = cfg.bytes_per_block();
        let n_blocks = packed_all.len() / bpb;
        const BATCH: usize = 8;
        let mut b = 0;
        while b < n_blocks {
            let nb = BATCH.min(n_blocks - b);
            // Fast path: fused-energy AVX-512 screening (energy_all
            // reuses the head of btw_all) + vectorized finish.
            if screen_energy_fast(
                &self.basis_t,
                &self.inv_gdiag_t,
                k,
                block,
                cand,
                &vals[b * block..(b + nb) * block],
                &mut btw_all[..nb * cand],
                nb,
            ) {
                for bb in 0..nb {
                    let w = &vals[(b + bb) * block..(b + bb + 1) * block];
                    let packed = &mut packed_all[(b + bb) * bpb..(b + bb + 1) * bpb];
                    let rec = &mut rec_all[(b + bb) * block..(b + bb + 1) * block];
                    for v in packed.iter_mut() {
                        *v = 0;
                    }
                    if w.iter().all(|v| *v == 0.0) {
                        for v in rec.iter_mut() {
                            *v = 0.0;
                        }
                        continue;
                    }
                    energy[..cand].copy_from_slice(&btw_all[bb * cand..(bb + 1) * cand]);
                    self.finish_block_fast(w, &energy[..cand], packed, rec);
                }
                b += nb;
                continue;
            }
            // Zero blocks skip screening in finish via packed/rec zeroing;
            // screen anyway (cheap relative) but finish handles zeros.
            screen_batch(
                &self.basis_t,
                k,
                block,
                cand,
                &vals[b * block..(b + nb) * block],
                &mut btw_all[..nb * k * cand],
                nb,
            );
            for bb in 0..nb {
                let w = &vals[(b + bb) * block..(b + bb + 1) * block];
                let packed = &mut packed_all[(b + bb) * bpb..(b + bb + 1) * bpb];
                let rec = &mut rec_all[(b + bb) * block..(b + bb + 1) * block];
                for v in packed.iter_mut() {
                    *v = 0;
                }
                if w.iter().all(|v| *v == 0.0) {
                    for v in rec.iter_mut() {
                        *v = 0.0;
                    }
                    continue;
                }
                let btw = &btw_all[bb * k * cand..(bb + 1) * k * cand];
                self.finish_block(w, btw, energy, packed, rec);
            }
            b += nb;
        }
    }

    fn finish_block(
        &self,
        w: &[f32],
        btw: &[f32],
        energy: &mut [f32],
        packed: &mut [u8],
        rec: &mut [f32],
    ) {
        let cfg = &self.cfg;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        for e in energy[..cand].iter_mut() {
            *e = 0.0;
        }
        for kk in 0..k {
            let brow = &btw[kk * cand..(kk + 1) * cand];
            let irow = &self.inv_gdiag_t[kk * cand..(kk + 1) * cand];
            for c in 0..cand {
                energy[c] += brow[c] * brow[c] * irow[c];
            }
        }
        // Top exact_top candidates by screened energy (allocation-free scan).
        let top_n = cfg.exact_top.min(cand).min(8);
        let mut top = [usize::MAX; 8];
        let mut top_e = [f32::NEG_INFINITY; 8];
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
        let qmax = (1i32 << (cfg.coeff_bits - 1)) - 1;
        let mut best_mse = f64::INFINITY;
        let mut best_c = 0usize;
        let mut best_code = 0u8;
        let mut best_q = [0i32; 16];
        let mut alpha = [0.0f64; 16];
        for &c in &top[..top_n] {
            if c == usize::MAX {
                continue;
            }
            for a in 0..k {
                let mut acc = 0.0f64;
                for b in 0..k {
                    acc += self.gram_inv[c * k * k + a * k + b] * btw[b * cand + c] as f64;
                }
                alpha[a] = acc;
            }
            let max_a = alpha[..k].iter().map(|a| a.abs()).fold(0.0f64, f64::max) as f32;
            let (code, scale) = scale_to_code(max_a / qmax as f32);
            if scale == 0.0 {
                continue;
            }
            let mut q = [0i32; 16];
            for kk in 0..k {
                q[kk] = (alpha[kk] as f32 / scale)
                    .round()
                    .clamp(-(qmax as f32), qmax as f32) as i32;
            }
            if cfg.coord_descent {
                // Integer coordinate descent: independent rounding of the
                // least-squares alpha ignores gram off-diagonals; refine
                // each coefficient against the exact residual (2 passes).
                let mut rec = [0.0f32; 64];
                for i in 0..block {
                    let mut pred = 0.0f32;
                    for kk in 0..k {
                        pred += q[kk] as f32 * scale * self.basis_c[(c * k + kk) * block + i];
                    }
                    rec[i] = pred;
                }
                for _ in 0..2 {
                    for kk in 0..k {
                        let (mut num, mut den) = (0.0f32, 0.0f32);
                        for i in 0..block {
                            let b = self.basis_c[(c * k + kk) * block + i];
                            let resid = w[i] - rec[i] + q[kk] as f32 * scale * b;
                            num += resid * b;
                            den += b * b;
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
                                rec[i] += delta * self.basis_c[(c * k + kk) * block + i];
                            }
                            q[kk] = qnew;
                        }
                    }
                }
            }
            let mut err = 0.0f64;
            for i in 0..block {
                let mut pred = 0.0f32;
                for kk in 0..k {
                    pred += q[kk] as f32 * scale * self.basis_c[(c * k + kk) * block + i];
                }
                err += (pred - w[i]) as f64 * (pred - w[i]) as f64;
            }
            if err < best_mse {
                best_mse = err;
                best_c = c;
                best_code = code;
                best_q = q;
            }
        }
        let (c, code, q) = (best_c, best_code, &best_q[..k]);
        // Pack LSB-first: candidate, scale code, coeffs (offset binary).
        let cand_bits = (usize::BITS - (cand - 1).leading_zeros()) as usize;
        let offset = 1i32 << (cfg.coeff_bits - 1);
        let total_bits = cand_bits + 8 + k * cfg.coeff_bits;
        if total_bits <= 64 {
            let mut acc = c as u64 | (code as u64) << cand_bits;
            let mut shift = cand_bits + 8;
            for &qq in q {
                acc |= ((qq + offset) as u64) << shift;
                shift += cfg.coeff_bits;
            }
            let bytes = acc.to_le_bytes();
            let n = bytes.len().min(packed.len());
            packed[..n].copy_from_slice(&bytes[..n]);
        } else {
            let mut bitpos = 0usize;
            let mut put = |packed: &mut [u8], val: u64, bits: usize, bitpos: &mut usize| {
                for b in 0..bits {
                    if (val >> b) & 1 == 1 {
                        packed[*bitpos / 8] |= 1 << (*bitpos % 8);
                    }
                    *bitpos += 1;
                }
            };
            put(packed, c as u64, cand_bits, &mut bitpos);
            put(packed, code as u64, 8, &mut bitpos);
            for &qq in q {
                put(packed, (qq + offset) as u64, cfg.coeff_bits, &mut bitpos);
            }
        }
        let scale = code_to_scale(code);
        for i in 0..block {
            let mut pred = 0.0f32;
            for kk in 0..k {
                pred += q[kk] as f32 * scale * self.basis_c[(c * k + kk) * block + i];
            }
            rec[i] = pred;
        }
    }

    /// Vectorized finish for block16 (AVX-512 hosts; only called after
    /// screen_energy_fast succeeded). Same algorithm as finish_block:
    /// top candidates by screened energy, exact least-squares alpha
    /// (f32 gram_inv_t vs f64 gram_inv: near-tie q flips only),
    /// quantized coefficients, optional coordinate descent (pass 2
    /// skipped when pass 1 changed nothing — identical result),
    /// exact MSE pick. btw recomputed for top candidates only.
    fn finish_block_fast(&self, w: &[f32], energy: &[f32], packed: &mut [u8], rec: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            self.finish_block_avx512(w, energy, packed, rec)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (w, energy, packed, rec);
            unreachable!("finish_block_fast requires AVX-512 fast path")
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn finish_block_avx512(
        &self,
        w: &[f32],
        energy: &[f32],
        packed: &mut [u8],
        rec: &mut [f32],
    ) {
        use std::arch::x86_64::*;
        let cfg = &self.cfg;
        let (k, cand) = (cfg.basis_k, cfg.candidates);
        let top_n = cfg.exact_top.min(cand).min(8);
        let mut top = [usize::MAX; 8];
        let mut top_e = [f32::NEG_INFINITY; 8];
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
        let qmax = (1i32 << (cfg.coeff_bits - 1)) - 1;
        let wv = _mm512_loadu_ps(w.as_ptr());
        let mut best_mse = f32::INFINITY;
        let mut best_c = 0usize;
        let mut best_code = 0u8;
        let mut best_q = [0i32; 16];
        let mut best_pred = _mm512_setzero_ps();
        for &c in &top[..top_n] {
            if c == usize::MAX {
                continue;
            }
            // btw[kk] = dot(basis_c[c,kk], w), scalar 2-accumulator.
            let mut btw = [0.0f32; 16];
            for kk in 0..k {
                let row = &self.basis_c[(c * k + kk) * 16..(c * k + kk) * 16 + 16];
                let (mut a0, mut a1) = (0.0f32, 0.0f32);
                for i in (0..16).step_by(2) {
                    a0 += row[i] * w[i];
                    a1 += row[i + 1] * w[i + 1];
                }
                btw[kk] = a0 + a1;
            }
            // alpha[a] = sum_b gram_inv_t[c][b][a] * btw[b] (vector over a).
            let mut alpha_v = _mm512_setzero_ps();
            for b in 0..k {
                alpha_v = _mm512_fmadd_ps(
                    _mm512_loadu_ps(self.gram_inv_t.as_ptr().add(c * k * 16 + b * 16)),
                    _mm512_set1_ps(btw[b]),
                    alpha_v,
                );
            }
            let mut alpha = [0.0f32; 16];
            _mm512_storeu_ps(alpha.as_mut_ptr(), alpha_v);
            let max_a = alpha[..k].iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            let (code, scale) = scale_to_code(max_a / qmax as f32);
            if scale == 0.0 {
                continue;
            }
            let mut q = [0i32; 16];
            for kk in 0..k {
                q[kk] = (alpha[kk] / scale)
                    .round()
                    .clamp(-(qmax as f32), qmax as f32) as i32;
            }
            // pred = sum_kk q[kk]*scale*basis_c[c,kk] (one zmm row each).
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
            if cfg.coord_descent {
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
                            .clamp(-(qmax as f32), qmax as f32)
                            as i32;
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
            if err < best_mse {
                best_mse = err;
                best_c = c;
                best_code = code;
                best_q = q;
                best_pred = pred;
            }
        }
        let (c, code, q) = (best_c, best_code, &best_q[..k]);
        let cand_bits = (usize::BITS - (cand - 1).leading_zeros()) as usize;
        let offset = 1i32 << (cfg.coeff_bits - 1);
        let total_bits = cand_bits + 8 + k * cfg.coeff_bits;
        if total_bits <= 64 {
            let mut acc = c as u64 | (code as u64) << cand_bits;
            let mut shift = cand_bits + 8;
            for &qq in q {
                acc |= ((qq + offset) as u64) << shift;
                shift += cfg.coeff_bits;
            }
            let bytes = acc.to_le_bytes();
            let n = bytes.len().min(packed.len());
            packed[..n].copy_from_slice(&bytes[..n]);
        } else {
            let mut bitpos = 0usize;
            let mut put = |packed: &mut [u8], val: u64, bits: usize, bitpos: &mut usize| {
                for b in 0..bits {
                    if (val >> b) & 1 == 1 {
                        packed[*bitpos / 8] |= 1 << (*bitpos % 8);
                    }
                    *bitpos += 1;
                }
            };
            put(packed, c as u64, cand_bits, &mut bitpos);
            put(packed, code as u64, 8, &mut bitpos);
            for &qq in q {
                put(packed, (qq + offset) as u64, cfg.coeff_bits, &mut bitpos);
            }
        }
        _mm512_storeu_ps(rec.as_mut_ptr(), best_pred);
    }

    fn unpack_block(&self, packed: &[u8], rec: &mut [f32]) {
        let cfg = &self.cfg;
        let (block, k, cand) = (cfg.block, cfg.basis_k, cfg.candidates);
        let cand_bits = (usize::BITS - (cand - 1).leading_zeros()) as usize;
        let mut bitpos = 0usize;
        let mut get = |bits: usize, bitpos: &mut usize| -> u64 {
            let mut v = 0u64;
            for b in 0..bits {
                if packed[*bitpos / 8] >> (*bitpos % 8) & 1 == 1 {
                    v |= 1 << b;
                }
                *bitpos += 1;
            }
            v
        };
        let c = (get(cand_bits, &mut bitpos) as usize).min(cand - 1);
        let code = get(8, &mut bitpos) as u8;
        let scale = code_to_scale(code);
        let offset = 1i32 << (cfg.coeff_bits - 1);
        let mut q = vec![0i32; k];
        for kk in 0..k {
            q[kk] = get(cfg.coeff_bits, &mut bitpos) as i32 - offset;
        }
        for i in 0..block {
            let mut pred = 0.0f32;
            for kk in 0..k {
                pred += q[kk] as f32 * scale * self.basis_c[(c * k + kk) * block + i];
            }
            rec[i] = pred;
        }
    }
}

// ------------------------------------------------------- streaming sources
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SourceDtype {
    F32,
    F16,
    BF16,
    Q8_0,
    Native(u32),
    GgufQuant(u32),
}
impl SourceDtype {
    pub fn name(&self) -> String {
        match self {
            SourceDtype::F32 => "F32".into(),
            SourceDtype::F16 => "F16".into(),
            SourceDtype::BF16 => "BF16".into(),
            SourceDtype::Q8_0 => "Q8_0".into(),
            SourceDtype::Native(id) => format!("Native({id})"),
            SourceDtype::GgufQuant(id) => crate::gguf_dequant::quant_type(*id)
                .map(|q| q.0.to_string())
                .unwrap_or_else(|| format!("GgufQuant({id})")),
        }
    }
    fn bytes_per_weight(&self) -> f64 {
        match self {
            SourceDtype::F32 => 4.0,
            SourceDtype::F16 | SourceDtype::BF16 => 2.0,
            SourceDtype::Q8_0 => 34.0 / 32.0,
            SourceDtype::Native(id) => crate::native_lowbit::GgufNativeType::from_id(*id)
                .map(|t| t.nominal_bpw() / 8.0)
                .unwrap_or(0.0),
            SourceDtype::GgufQuant(id) => crate::gguf_dequant::nominal_bpw(*id)
                .map(|b| b / 8.0)
                .unwrap_or(0.0),
        }
    }
}
#[derive(Clone, Debug)]
pub struct SourceTensor {
    pub file: String,
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: SourceDtype,
    pub offset: u64, // absolute file offset of data
    pub byte_len: u64,
}
impl SourceTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}
pub struct ModelSource {
    pub path: String,
    pub format: &'static str,
    pub tensors: Vec<SourceTensor>,
    pub metadata: Vec<(String, String)>,
    pub file_bytes: u64,
}

fn checked_numel(shape: &[usize], name: &str) -> Result<usize, String> {
    let mut n: usize = 1;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| format!("tensor {name}: shape overflow"))?;
    }
    Ok(n)
}

pub fn open_model(path: &str) -> Result<ModelSource, String> {
    if path.ends_with(".safetensors.index.json") {
        return open_safetensors_sharded(path);
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let file_bytes = f.metadata().map(|m| m.len()).unwrap_or(0);
    let mut magic = [0u8; 8];
    let n = f
        .read(&mut magic)
        .map_err(|e| format!("read {path}: {e}"))?;
    f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    if n >= 4 && &magic[..4] == b"GGUF" {
        open_gguf(&mut f, path, file_bytes)
    } else {
        open_safetensors(&mut f, path, file_bytes)
    }
}

fn open_safetensors_sharded(index_path: &str) -> Result<ModelSource, String> {
    let text =
        std::fs::read_to_string(index_path).map_err(|e| format!("read {index_path}: {e}"))?;
    let index: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("safetensors index JSON: {e}"))?;
    let weight_map = index["weight_map"]
        .as_object()
        .ok_or("safetensors index: missing weight_map")?;
    let dir = std::path::Path::new(index_path)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default();
    let mut shard_names: Vec<String> = weight_map
        .values()
        .filter_map(|v| v.as_str().map(|s| s.to_string()))
        .collect();
    shard_names.sort();
    shard_names.dedup();
    let mut tensors = Vec::new();
    let mut total_bytes = 0u64;
    let mut seen = std::collections::HashSet::new();
    for shard in &shard_names {
        let shard_path = dir.join(shard).to_string_lossy().into_owned();
        let src = open_model(&shard_path)?;
        total_bytes += src.file_bytes;
        for t in src.tensors {
            if weight_map.get(&t.name).and_then(|v| v.as_str()) != Some(shard.as_str()) {
                continue; // tensor listed in another shard (or unlisted): index is authoritative
            }
            if !seen.insert(t.name.clone()) {
                return Err(format!("safetensors index: duplicate tensor {}", t.name));
            }
            tensors.push(t);
        }
    }
    if tensors.len() != weight_map.len() {
        return Err(format!(
            "safetensors index: {} tensors found, weight_map has {}",
            tensors.len(),
            weight_map.len()
        ));
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(ModelSource {
        path: index_path.to_string(),
        format: "safetensors-sharded",
        tensors,
        metadata: Vec::new(),
        file_bytes: total_bytes,
    })
}

fn open_safetensors(
    f: &mut std::fs::File,
    path: &str,
    file_bytes: u64,
) -> Result<ModelSource, String> {
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|_| "safetensors: file too small".to_string())?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > 512 * 1024 * 1024 || 8 + header_len > file_bytes {
        return Err("safetensors: header length out of range".into());
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes)
        .map_err(|e| format!("safetensors header read: {e}"))?;
    let header: serde_json::Value = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("safetensors header JSON: {e}"))?;
    let obj = header
        .as_object()
        .ok_or("safetensors: header not an object")?;
    let data_start = 8 + header_len;
    let mut metadata = Vec::new();
    if let Some(md) = obj.get("__metadata__").and_then(|v| v.as_object()) {
        for (k, v) in md {
            if let Some(s) = v.as_str() {
                metadata.push((k.clone(), s.to_string()));
            }
        }
    }
    let mut names: Vec<&String> = obj.keys().filter(|k| *k != "__metadata__").collect();
    names.sort();
    let mut tensors = Vec::new();
    for name in names {
        let info = &obj[name];
        let dtype_s = info["dtype"]
            .as_str()
            .ok_or_else(|| format!("safetensors: {name} missing dtype"))?;
        let dtype = match dtype_s {
            "F32" => SourceDtype::F32, "F16" => SourceDtype::F16, "BF16" => SourceDtype::BF16,
            other => return Err(format!(
                "safetensors: unsupported dtype {other} for tensor {name} (supported: F32/F16/BF16)")),
        };
        let shape_arr = info["shape"]
            .as_array()
            .ok_or_else(|| format!("safetensors: {name} missing shape"))?;
        let mut shape = Vec::new();
        for v in shape_arr {
            shape.push(
                v.as_u64()
                    .ok_or_else(|| format!("safetensors: {name} bad shape"))?
                    as usize,
            );
        }
        let offsets = info["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("safetensors: {name} missing data_offsets"))?;
        if offsets.len() != 2 {
            return Err(format!("safetensors: {name} data_offsets len != 2"));
        }
        let start = offsets[0].as_u64().ok_or("safetensors: bad offset")?;
        let end = offsets[1].as_u64().ok_or("safetensors: bad offset")?;
        if end < start || data_start + end > file_bytes {
            return Err(format!("safetensors: tensor {name} offsets out of range"));
        }
        let numel = checked_numel(&shape, name)?;
        let expect = (numel as f64 * dtype.bytes_per_weight()) as u64;
        if end - start != expect {
            return Err(format!(
                "safetensors: tensor {name} byte len {} != shape-implied {expect}",
                end - start
            ));
        }
        tensors.push(SourceTensor {
            file: path.to_string(),
            name: name.clone(),
            shape,
            dtype,
            offset: data_start + start,
            byte_len: end - start,
        });
    }
    Ok(ModelSource {
        path: path.to_string(),
        format: "safetensors",
        tensors,
        metadata,
        file_bytes,
    })
}

struct FileReader<'a> {
    f: &'a mut std::fs::File,
}
impl<'a> FileReader<'a> {
    fn take(&mut self, n: usize) -> Result<Vec<u8>, String> {
        if n > 256 * 1024 * 1024 {
            return Err("gguf: field too large".into());
        }
        let mut buf = vec![0u8; n];
        self.f
            .read_exact(&mut buf)
            .map_err(|_| "gguf: unexpected end of file".to_string())?;
        Ok(buf)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()?;
        if len > 16 * 1024 * 1024 {
            return Err("gguf: string too long".into());
        }
        Ok(String::from_utf8_lossy(&self.take(len as usize)?).into_owned())
    }
    /// Returns the unsigned numeric value when useful for structural metadata,
    /// plus a textual representation for scalar values.
    fn metadata_value(
        &mut self,
        ty: u32,
        depth: usize,
    ) -> Result<(Option<u64>, Option<String>), String> {
        if depth > 4 {
            return Err("gguf: metadata nesting too deep".into());
        }
        match ty {
            0 => {
                let b = self.take(1)?;
                let value = b[0] as u64;
                Ok((Some(value), Some(value.to_string())))
            }
            1 => {
                let b = self.take(1)?;
                Ok((None, Some((b[0] as i8).to_string())))
            }
            2 => {
                let b = self.take(2)?;
                let value = u16::from_le_bytes(b.try_into().unwrap()) as u64;
                Ok((Some(value), Some(value.to_string())))
            }
            3 => {
                let b = self.take(2)?;
                Ok((
                    None,
                    Some(i16::from_le_bytes(b.try_into().unwrap()).to_string()),
                ))
            }
            4 => {
                let v = self.u32()?;
                Ok((Some(v as u64), Some(v.to_string())))
            }
            6 => {
                let b = self.take(4)?;
                let value = f32::from_le_bytes(b.try_into().unwrap());
                Ok((None, Some(value.to_string())))
            }
            5 => {
                let v = self.u32()?;
                Ok((None, Some((v as i32).to_string())))
            }
            7 => {
                let b = self.take(1)?;
                Ok((None, Some((b[0] != 0).to_string())))
            }
            8 => {
                let s = self.string()?;
                Ok((None, Some(s)))
            }
            9 => {
                let elem_ty = self.u32()?;
                let count = self.u64()?;
                if count > 4_000_000 {
                    return Err("gguf: metadata array too large".into());
                }
                for _ in 0..count {
                    self.metadata_value(elem_ty, depth + 1)?;
                }
                Ok((None, None))
            }
            10 => {
                let v = self.u64()?;
                Ok((Some(v), Some(v.to_string())))
            }
            11 => {
                let v = self.u64()?;
                Ok((None, Some((v as i64).to_string())))
            }
            12 => {
                let b = self.take(8)?;
                let value = f64::from_le_bytes(b.try_into().unwrap());
                Ok((None, Some(value.to_string())))
            }
            other => Err(format!("gguf: unsupported metadata type {other}")),
        }
    }
}

fn is_sampler_metadata_key(key: &str) -> bool {
    matches!(
        key.rsplit('.')
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "temperature"
            | "temp"
            | "top_p"
            | "top_k"
            | "min_p"
            | "typical_p"
            | "repeat_penalty"
            | "repetition_penalty"
            | "repeat_last_n"
            | "frequency_penalty"
            | "presence_penalty"
    )
}

fn open_gguf(f: &mut std::fs::File, path: &str, file_bytes: u64) -> Result<ModelSource, String> {
    let mut r = FileReader { f };
    if r.take(4)? != b"GGUF" {
        return Err("gguf: bad magic".into());
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("gguf: unsupported version {version}"));
    }
    let tensor_count = r.u64()?;
    let kv_count = r.u64()?;
    if tensor_count > 1_000_000 || kv_count > 1_000_000 {
        return Err("gguf: implausible counts".into());
    }
    let mut alignment: u64 = 32;
    let mut metadata = Vec::new();
    for _ in 0..kv_count {
        let key = r.string()?;
        let ty = r.u32()?;
        let (num, s) = r.metadata_value(ty, 0)?;
        if key == "general.alignment" {
            if let Some(v) = num {
                alignment = v;
            }
        }
        if is_sampler_metadata_key(&key) {
            if let Some(value) = s.or_else(|| num.map(|value| value.to_string())) {
                if value.len() <= 128 {
                    metadata.push((key, value));
                }
            }
        } else if key.starts_with("general.") {
            if let Some(value) = s.filter(|value| value.len() <= 512) {
                metadata.push((key, value));
            }
        }
    }
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 4096 {
        return Err(format!("gguf: bad alignment {alignment}"));
    }
    struct Info {
        name: String,
        shape: Vec<usize>,
        ty: u32,
        offset: u64,
    }
    let mut infos = Vec::new();
    for _ in 0..tensor_count {
        let name = r.string()?;
        let n_dims = r.u32()?;
        if n_dims > 8 {
            return Err(format!("gguf: tensor {name} n_dims {n_dims}"));
        }
        let mut dims = Vec::new();
        for _ in 0..n_dims {
            dims.push(r.u64()? as usize);
        }
        dims.reverse(); // GGUF innermost-first -> row-major
        let ty = r.u32()?;
        let offset = r.u64()?;
        infos.push(Info {
            name,
            shape: dims,
            ty,
            offset,
        });
    }
    let pos = r.f.stream_position().map_err(|e| e.to_string())?;
    let data_start = (pos + alignment - 1) / alignment * alignment;
    let mut tensors = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for info in infos {
        if !seen.insert(info.name.clone()) {
            return Err(format!("gguf: duplicate tensor {}", info.name));
        }
        let dtype = match info.ty {
            0 => SourceDtype::F32, 1 => SourceDtype::F16, 30 => SourceDtype::BF16,
            8 => SourceDtype::Q8_0,
            34 | 35 | 36 | 41 | 142 | 143 => SourceDtype::Native(info.ty),
            ty if crate::gguf_dequant::is_supported_quant(ty) => SourceDtype::GgufQuant(ty),
            other => return Err(format!(
                "gguf: unsupported tensor type {other} for {} (supported: F32=0, F16=1, Q8_0=8, BF16=30, quant Q4_0=2 Q4_1=3 Q5_0=6 Q5_1=7 Q8_1=9 Q4_K=12 Q5_K=13 Q6_K=14 Q8_K=15 IQ4_NL=20 IQ4_XS=23, native TQ1_0=34 TQ2_0=35 I2_S=36 Q1_0=41 PQ2_0=142 PTQ1_0=143)",
                info.name)),
        };
        let numel = checked_numel(&info.shape, &info.name)?;
        if dtype == SourceDtype::Q8_0 && numel % 32 != 0 {
            return Err(format!(
                "gguf: Q8_0 tensor {} numel {numel} not multiple of 32",
                info.name
            ));
        }
        let byte_len = match dtype {
            SourceDtype::Native(id) => crate::native_lowbit::GgufNativeType::from_id(id)
                .unwrap()
                .byte_len(numel)?,
            SourceDtype::GgufQuant(id) => crate::gguf_dequant::byte_len(id, numel)
                .map_err(|e| format!("{e} ({})", info.name))?,
            _ => (numel as f64 * dtype.bytes_per_weight()) as u64,
        };
        let offset = data_start
            .checked_add(info.offset)
            .ok_or("gguf: offset overflow")?;
        if offset + byte_len > file_bytes {
            return Err(format!("gguf: tensor {} data out of range", info.name));
        }
        tensors.push(SourceTensor {
            file: path.to_string(),
            name: info.name,
            shape: info.shape,
            dtype,
            offset,
            byte_len,
        });
    }
    Ok(ModelSource {
        path: path.to_string(),
        format: "gguf",
        tensors,
        metadata,
        file_bytes,
    })
}

/// Stream one tensor's values in chunks (chunk_weights multiple of block and 32).
/// SIMD source decode (exact values; runtime-detected, scalar
/// fallback in stream_tensor). BF16: shift; F16: F16C vcvtph2ps;
/// Q8_0: i8->i32->f32*scale; F32: memcpy.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c")]
unsafe fn decode_simd(dtype: SourceDtype, raw: &[u8], vals: &mut [f32]) -> bool {
    use std::arch::x86_64::*;
    let want = vals.len();
    match dtype {
        SourceDtype::F32 => {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), vals.as_mut_ptr() as *mut u8, want * 4);
            true
        }
        SourceDtype::BF16 => {
            let mut i = 0;
            while i + 16 <= want {
                let h = _mm256_loadu_si256(raw.as_ptr().add(i * 2) as *const __m256i);
                let wide = _mm512_cvtepu16_epi32(h);
                _mm512_storeu_ps(
                    vals.as_mut_ptr().add(i),
                    _mm512_castsi512_ps(_mm512_slli_epi32(wide, 16)),
                );
                i += 16;
            }
            while i < want {
                vals[i] = bf16_to_f32(u16::from_le_bytes(
                    raw[i * 2..i * 2 + 2].try_into().unwrap(),
                ));
                i += 1;
            }
            true
        }
        SourceDtype::F16 => {
            let mut i = 0;
            while i + 16 <= want {
                let h = _mm256_loadu_si256(raw.as_ptr().add(i * 2) as *const __m256i);
                _mm512_storeu_ps(vals.as_mut_ptr().add(i), _mm512_cvtph_ps(h));
                i += 16;
            }
            while i < want {
                vals[i] = f16_to_f32(u16::from_le_bytes(
                    raw[i * 2..i * 2 + 2].try_into().unwrap(),
                ));
                i += 1;
            }
            true
        }
        SourceDtype::Q8_0 => {
            for b in 0..want / 32 {
                let scale = f16_to_f32(u16::from_le_bytes(
                    raw[b * 34..b * 34 + 2].try_into().unwrap(),
                ));
                let sv = _mm512_set1_ps(scale);
                for half in 0..2 {
                    let bytes =
                        _mm_loadu_si128(raw.as_ptr().add(b * 34 + 2 + half * 16) as *const __m128i);
                    let wide = _mm512_cvtepi8_epi32(bytes);
                    _mm512_storeu_ps(
                        vals.as_mut_ptr().add(b * 32 + half * 16),
                        _mm512_mul_ps(_mm512_cvtepi32_ps(wide), sv),
                    );
                }
            }
            true
        }
        SourceDtype::Native(_) | SourceDtype::GgufQuant(_) => false,
    }
}

fn stats_partial(rec: &[f32], vals: &[f32]) -> (f64, f64, f64, f64) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { stats_partial_avx512(rec, vals) };
        }
    }
    let (mut e2, mut d2, mut ns2, mut nr2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..vals.len() {
        let (r, v) = (rec[i], vals[i]);
        e2 += (r - v) as f64 * (r - v) as f64;
        d2 += r as f64 * v as f64;
        ns2 += v as f64 * v as f64;
        nr2 += r as f64 * r as f64;
    }
    (e2, d2, ns2, nr2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn stats_partial_avx512(rec: &[f32], vals: &[f32]) -> (f64, f64, f64, f64) {
    use std::arch::x86_64::*;
    let (mut e2, mut d2, mut ns2, mut nr2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut i = 0;
    // Flush f32 accumulators to f64 every 1024 weights: pure f32
    // summation over a chunk drifts ~1e-6 in cosine vs f64 verify.
    while i + 16 <= vals.len() {
        let (mut ve, mut vd, mut vns, mut vnr) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        let end = (i + 1024).min(vals.len() / 16 * 16);
        while i < end {
            let r = _mm512_loadu_ps(rec.as_ptr().add(i));
            let v = _mm512_loadu_ps(vals.as_ptr().add(i));
            let d = _mm512_sub_ps(r, v);
            ve = _mm512_fmadd_ps(d, d, ve);
            vd = _mm512_fmadd_ps(r, v, vd);
            vns = _mm512_fmadd_ps(v, v, vns);
            vnr = _mm512_fmadd_ps(r, r, vnr);
            i += 16;
        }
        e2 += _mm512_reduce_add_ps(ve) as f64;
        d2 += _mm512_reduce_add_ps(vd) as f64;
        ns2 += _mm512_reduce_add_ps(vns) as f64;
        nr2 += _mm512_reduce_add_ps(vnr) as f64;
    }
    while i < vals.len() {
        let (r, v) = (rec[i], vals[i]);
        e2 += (r - v) as f64 * (r - v) as f64;
        d2 += r as f64 * v as f64;
        ns2 += v as f64 * v as f64;
        nr2 += r as f64 * r as f64;
        i += 1;
    }
    (e2, d2, ns2, nr2)
}

pub fn stream_tensor<F: FnMut(&[f32]) -> Result<(), String>>(
    src: &ModelSource,
    t: &SourceTensor,
    chunk_weights: usize,
    mut cb: F,
) -> Result<(), String> {
    let mut f = std::fs::File::open(&t.file).map_err(|e| format!("open {}: {e}", t.file))?;
    f.seek(SeekFrom::Start(t.offset))
        .map_err(|e| e.to_string())?;
    let numel = t.numel();
    let mut done = 0usize;
    let mut raw: Vec<u8> = Vec::new();
    let mut vals: Vec<f32> = Vec::new();
    // GGUF quant blocks are 32/256 weights: never split a block across
    // chunks (final chunk is whole blocks by open_gguf validation).
    let block_elems = match t.dtype {
        SourceDtype::GgufQuant(id) => crate::gguf_dequant::quant_type(id)
            .map(|q| q.1)
            .unwrap_or(1),
        _ => 1,
    };
    let chunk_weights = (chunk_weights / block_elems).max(1) * block_elems;
    while done < numel {
        let want = chunk_weights.min(numel - done);
        let raw_len = match t.dtype {
            SourceDtype::GgufQuant(id) => crate::gguf_dequant::byte_len(id, want)? as usize,
            _ => (want as f64 * t.dtype.bytes_per_weight()).ceil() as usize,
        };
        raw.resize(raw_len, 0);
        f.read_exact(&mut raw)
            .map_err(|e| format!("read tensor {}: {e}", t.name))?;
        vals.clear();
        vals.resize(want, 0.0);
        #[cfg(target_arch = "x86_64")]
        let simd_done = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("f16c")
            && unsafe { decode_simd(t.dtype, &raw, &mut vals) };
        #[cfg(not(target_arch = "x86_64"))]
        let simd_done = false;
        if !simd_done {
            match t.dtype {
                SourceDtype::F32 => {
                    vals.resize(want, 0.0);
                    for i in 0..want {
                        vals[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
                    }
                }
                SourceDtype::F16 => {
                    vals.resize(want, 0.0);
                    for i in 0..want {
                        vals[i] = f16_to_f32(u16::from_le_bytes(
                            raw[i * 2..i * 2 + 2].try_into().unwrap(),
                        ));
                    }
                }
                SourceDtype::BF16 => {
                    vals.resize(want, 0.0);
                    for i in 0..want {
                        vals[i] = bf16_to_f32(u16::from_le_bytes(
                            raw[i * 2..i * 2 + 2].try_into().unwrap(),
                        ));
                    }
                }
                SourceDtype::Q8_0 => {
                    vals.resize(want, 0.0);
                    for b in 0..want / 32 {
                        let scale = f16_to_f32(u16::from_le_bytes(
                            raw[b * 34..b * 34 + 2].try_into().unwrap(),
                        ));
                        let src = &raw[b * 34 + 2..b * 34 + 34];
                        let dst = &mut vals[b * 32..b * 32 + 32];
                        for i in 0..32 {
                            dst[i] = src[i] as i8 as f32 * scale;
                        }
                    }
                }
                SourceDtype::Native(id) => {
                    vals.clear();
                    let nt = crate::native_lowbit::GgufNativeType::from_id(id).unwrap();
                    let (codes, scales, i2) =
                        crate::native_lowbit::decode_gguf_native_ex(nt, &raw, want)?;
                    let group = if nt.group() == 0 {
                        want.max(1)
                    } else {
                        nt.group()
                    };
                    for (i, &c) in codes.iter().enumerate() {
                        let scale = i2
                            .unwrap_or_else(|| crate::native_lowbit::f16_to_f32(scales[i / group]));
                        vals.push(c as f32 * scale);
                    }
                }
                SourceDtype::GgufQuant(id) => {
                    vals.resize(want, 0.0);
                    crate::gguf_dequant::dequant(id, &raw, &mut vals)?;
                }
            }
        }
        vals.truncate(want);
        cb(&vals)?;
        done += want;
    }
    Ok(())
}

/// Read selected rows from a row-major tensor without materializing the full
/// matrix. GGUF vocabulary embedding rows are commonly block-aligned; reject
/// layouts that cannot be sliced exactly instead of silently mis-decoding.
pub fn read_tensor_rows(
    tensor: &SourceTensor,
    row_indices: &[usize],
) -> Result<Vec<(usize, Vec<f32>)>, String> {
    if tensor.shape.len() < 2 {
        return Err(format!("tensor {} is not a row matrix", tensor.name));
    }
    let row_count = tensor.shape[0];
    let row_width = tensor.shape[1..].iter().product::<usize>();
    if row_count == 0 || row_width == 0 {
        return Err(format!("tensor {} has an empty row shape", tensor.name));
    }
    let row_bytes = match tensor.dtype {
        SourceDtype::F32 => row_width.checked_mul(4),
        SourceDtype::F16 | SourceDtype::BF16 => row_width.checked_mul(2),
        SourceDtype::Q8_0 => (row_width % 32 == 0).then_some(row_width / 32 * 34),
        SourceDtype::GgufQuant(id) => {
            crate::gguf_dequant::quant_type(id).and_then(|(_, block_elems, block_bytes)| {
                (row_width % block_elems == 0).then_some(row_width / block_elems * block_bytes)
            })
        }
        SourceDtype::Native(_) => None,
    }
    .ok_or_else(|| {
        format!(
            "tensor {} row width {row_width} is not supported for exact row reads ({})",
            tensor.name,
            tensor.dtype.name()
        )
    })?;
    let expected_bytes = row_bytes
        .checked_mul(row_count)
        .ok_or_else(|| format!("tensor {} row-byte count overflow", tensor.name))?;
    if expected_bytes as u64 != tensor.byte_len {
        return Err(format!(
            "tensor {} row layout requires {expected_bytes} bytes, metadata reports {}",
            tensor.name, tensor.byte_len
        ));
    }

    let mut file = std::fs::File::open(&tensor.file)
        .map_err(|error| format!("open {}: {error}", tensor.file))?;
    let mut raw = vec![0u8; row_bytes];
    let mut output = Vec::with_capacity(row_indices.len());
    for &row in row_indices {
        if row >= row_count {
            return Err(format!(
                "tensor {} row {row} exceeds row count {row_count}",
                tensor.name
            ));
        }
        let offset = tensor
            .offset
            .checked_add((row * row_bytes) as u64)
            .ok_or_else(|| format!("tensor {} row offset overflow", tensor.name))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|error| error.to_string())?;
        file.read_exact(&mut raw)
            .map_err(|error| format!("read tensor {} row {row}: {error}", tensor.name))?;
        let mut values = vec![0.0f32; row_width];
        match tensor.dtype {
            SourceDtype::F32 => {
                for (index, value) in values.iter_mut().enumerate() {
                    *value = f32::from_le_bytes(raw[index * 4..index * 4 + 4].try_into().unwrap());
                }
            }
            SourceDtype::F16 => {
                for (index, value) in values.iter_mut().enumerate() {
                    *value = f16_to_f32(u16::from_le_bytes(
                        raw[index * 2..index * 2 + 2].try_into().unwrap(),
                    ));
                }
            }
            SourceDtype::BF16 => {
                for (index, value) in values.iter_mut().enumerate() {
                    *value = bf16_to_f32(u16::from_le_bytes(
                        raw[index * 2..index * 2 + 2].try_into().unwrap(),
                    ));
                }
            }
            SourceDtype::Q8_0 => {
                for block in 0..row_width / 32 {
                    let scale = f16_to_f32(u16::from_le_bytes(
                        raw[block * 34..block * 34 + 2].try_into().unwrap(),
                    ));
                    for index in 0..32 {
                        values[block * 32 + index] =
                            raw[block * 34 + 2 + index] as i8 as f32 * scale;
                    }
                }
            }
            SourceDtype::GgufQuant(id) => crate::gguf_dequant::dequant(id, &raw, &mut values)?,
            SourceDtype::Native(_) => unreachable!("unsupported native type rejected above"),
        }
        output.push((row, values));
    }
    Ok(output)
}

// ------------------------------------------------------------ v2 file format
#[derive(Clone, Debug)]
pub struct SeedTensor2 {
    pub name: String,
    pub shape: Vec<usize>,
    pub raw: bool,
    pub offset: u64,
    pub byte_len: u64,
}
impl SeedTensor2 {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Clone, Debug)]
pub struct TensorStat {
    pub name: String,
    pub numel: usize,
    pub mse: f64,
    pub cosine: f64,
    pub raw: bool,
}
#[derive(Clone, Debug)]
pub struct SeedifyReport2 {
    pub source_bytes: u64,
    pub checkpoint_bytes: u64,
    pub weights: usize,
    pub bits_per_weight: f64,
    pub mse: f64,
    pub cosine: f64,
    pub nonfinite_sanitized: usize,
    pub seconds: f64,
    pub per_tensor: Vec<TensorStat>,
}

fn v2_header_len(cfg: &SeedifyConfig2, tensors: &[SeedTensor2]) -> usize {
    let mut n = 8 + 4 + 4 * 4 + 8 + 8; // magic, version, cfg x4, master, count
    for t in tensors {
        n += 4 + t.name.len() + 4 + t.shape.len() * 8 + 1 + 8 + 8;
    }
    let _ = cfg;
    n
}
fn write_v2_header<W: Write>(
    w: &mut W,
    cfg: &SeedifyConfig2,
    tensors: &[SeedTensor2],
) -> Result<(), String> {
    let mut buf = Vec::new();
    buf.extend_from_slice(SEED_MAGIC);
    buf.extend_from_slice(&2u32.to_le_bytes());
    for v in [
        cfg.block as u32,
        cfg.basis_k as u32,
        cfg.candidates as u32,
        cfg.coeff_bits as u32,
    ] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&cfg.master_seed.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    for t in tensors {
        buf.extend_from_slice(&(t.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(t.name.as_bytes());
        buf.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for d in &t.shape {
            buf.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        buf.push(if t.raw { 1 } else { 0 });
        buf.extend_from_slice(&t.offset.to_le_bytes());
        buf.extend_from_slice(&t.byte_len.to_le_bytes());
    }
    w.write_all(&buf).map_err(|e| e.to_string())
}

pub struct SeedFile2 {
    pub cfg: SeedifyConfig2,
    pub tensors: Vec<SeedTensor2>,
    pub path: String,
    pub file_bytes: u64,
}
pub fn open_seed_file(path: &str) -> Result<SeedFile2, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let file_bytes = f.metadata().map(|m| m.len()).unwrap_or(0);
    let mut r = FileReader { f: &mut f };
    if r.take(8)? != SEED_MAGIC {
        return Err("seed checkpoint: bad magic".into());
    }
    let version = r.u32()?;
    if version != 2 {
        return Err(format!(
            "seed checkpoint: version {version} (v1: use deserialize_seed_checkpoint)"
        ));
    }
    let cfg = SeedifyConfig2 {
        block: r.u32()? as usize,
        basis_k: r.u32()? as usize,
        candidates: r.u32()? as usize,
        coeff_bits: r.u32()? as usize,
        master_seed: r.u64()?,
        threads: 4,
        exact_top: 4,
        raw_threshold: 4096,
        coord_descent: false,
    };
    cfg.validate()?;
    let n = r.u64()?;
    if n > 1_000_000 {
        return Err("seed checkpoint: implausible tensor count".into());
    }
    let mut tensors = Vec::new();
    for _ in 0..n {
        let name_len = r.u32()? as usize;
        if name_len > 4096 {
            return Err("seed checkpoint: name too long".into());
        }
        let name = String::from_utf8_lossy(&r.take(name_len)?).into_owned();
        let ndim = r.u32()? as usize;
        if ndim > 8 {
            return Err("seed checkpoint: ndim too large".into());
        }
        let mut shape = Vec::new();
        for _ in 0..ndim {
            shape.push(r.u64()? as usize);
        }
        let raw = r.take(1)?[0] != 0;
        let offset = r.u64()?;
        let byte_len = r.u64()?;
        let numel = checked_numel(&shape, &name)?;
        let expect = if raw {
            numel as u64 * 2
        } else {
            ((numel + cfg.block - 1) / cfg.block) as u64 * cfg.bytes_per_block() as u64
        };
        if byte_len != expect {
            return Err(format!(
                "seed checkpoint: tensor {name} byte_len {byte_len} != expected {expect}"
            ));
        }
        if offset + byte_len > file_bytes {
            return Err(format!("seed checkpoint: tensor {name} out of range"));
        }
        tensors.push(SeedTensor2 {
            name,
            shape,
            raw,
            offset,
            byte_len,
        });
    }
    Ok(SeedFile2 {
        cfg,
        tensors,
        path: path.to_string(),
        file_bytes,
    })
}

/// Seedify a whole model file, streaming. Bounded RAM.
pub fn seedify_file(
    input: &str,
    output: &str,
    cfg: &SeedifyConfig2,
) -> Result<SeedifyReport2, String> {
    seedify_file_ex(input, output, cfg, None)
}

/// Test-only: exercise sub-3bpw format geometry without weakening the
/// production min-3bpw policy for non-native models (Stanley rule).
#[cfg(test)]
pub(crate) fn seedify_file_test_allow_below_min(
    input: &str,
    output: &str,
    cfg: &SeedifyConfig2,
) -> Result<SeedifyReport2, String> {
    seedify_file_inner(input, output, cfg, None, None, true)
}

/// Chunk hook for alternate seedify engines (GPU): given a chunk of
/// weights, fill packed v2 bytes (n_blocks * bytes_per_block) and
/// reconstructed weights (n_blocks * block). Same format/stats path.
pub type SeedifyChunkHook<'a> = &'a dyn Fn(&[f32], &mut [u8], &mut [f32]) -> Result<(), String>;

/// MLP/expert knowledge tensors only (Stanley revised flagship rule:
/// native attention/recurrence/multimodality removed, Chimera core
/// conducts). Keeps ffn/mlp/expert/router tensors + norms (raw, tiny);
/// drops attention, SSM/recurrent, embed/head, vision/audio towers.
pub fn is_mlp_tensor(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    if [
        "attn",
        "attention",
        "ssm",
        "recurrent",
        "mamba",
        "vision",
        "audio",
        "mm_",
        "multimodal",
        "embed",
        "token_embd",
        "lm_head",
        "output.weight",
        "rope",
        "conv1d",
        "in_proj",
        "out_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "wq",
        "wk",
        "wv",
        "wo",
        "self_attn",
    ]
    .iter()
    .any(|p| n.contains(p))
        && !n.contains("ffn")
        && !n.contains("mlp")
    {
        return false;
    }
    [
        "ffn",
        "mlp",
        "expert",
        "gate_proj",
        "up_proj",
        "down_proj",
        "router",
        "shared_expert",
        "_norm",
        "norm.weight",
        "ln_",
        "layernorm",
    ]
    .iter()
    .any(|p| n.contains(p))
}

/// Seedify MLP/expert tensors only (attention/multimodal stripped).
pub fn seedify_file_mlp_only(
    input: &str,
    output: &str,
    cfg: &SeedifyConfig2,
) -> Result<SeedifyReport2, String> {
    seedify_file_inner(input, output, cfg, None, Some(is_mlp_tensor), false)
}

pub fn seedify_file_ex(
    input: &str,
    output: &str,
    cfg: &SeedifyConfig2,
    chunk_hook: Option<SeedifyChunkHook>,
) -> Result<SeedifyReport2, String> {
    seedify_file_inner(input, output, cfg, chunk_hook, None, false)
}

fn seedify_file_inner(
    input: &str,
    output: &str,
    cfg: &SeedifyConfig2,
    chunk_hook: Option<SeedifyChunkHook>,
    tensor_filter: Option<fn(&str) -> bool>,
    test_allow_below_min: bool,
) -> Result<SeedifyReport2, String> {
    let start = std::time::Instant::now();
    cfg.validate()?;
    let mut src = open_model(input)?;
    if let Some(keep) = tensor_filter {
        src.tensors.retain(|t| keep(&t.name));
        if src.tensors.is_empty() {
            return Err("seedify: tensor filter kept no tensors".into());
        }
    }
    let native_detected = src
        .tensors
        .iter()
        .any(|t| matches!(t.dtype, SourceDtype::Native(_)));
    if !test_allow_below_min {
        crate::native_lowbit::guard_seedify_bpw(cfg.nominal_bpw(), native_detected).map_err(
            |e| format!("{e} (use: keimseed native-seed --input <gguf> --out <file.keimnsd>)"),
        )?;
    }
    let basis = BasisSet::new(cfg)?;
    // Plan tensor table.
    let mut table: Vec<SeedTensor2> = Vec::new();
    for t in &src.tensors {
        let numel = t.numel();
        let raw = t.shape.len() < 2 || numel < cfg.raw_threshold;
        let byte_len = if raw {
            numel as u64 * 2
        } else {
            ((numel + cfg.block - 1) / cfg.block) as u64 * cfg.bytes_per_block() as u64
        };
        table.push(SeedTensor2 {
            name: t.name.clone(),
            shape: t.shape.clone(),
            raw,
            offset: 0,
            byte_len,
        });
    }
    let header_len = v2_header_len(cfg, &table) as u64;
    let mut off = header_len;
    for t in &mut table {
        t.offset = off;
        off += t.byte_len;
    }
    let tmp_out = format!("{output}.tmp");
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(&tmp_out).map_err(|e| format!("create {tmp_out}: {e}"))?,
    );
    write_v2_header(&mut out, cfg, &table)?;

    // GPU hook gets bigger chunks (fewer dispatches); RAM stays bounded.
    let chunk_weights = if chunk_hook.is_some() {
        cfg.block * 65536
    } else {
        cfg.block * 262144
    };
    let mut total_weights = 0usize;
    let mut total_err = 0.0f64;
    let (mut dot, mut ns, mut nr) = (0.0f64, 0.0f64, 0.0f64);
    let mut nonfinite = 0usize;
    let mut per_tensor = Vec::new();

    for (ti, t) in src.tensors.iter().enumerate() {
        let numel = t.numel();
        total_weights += numel;
        let (mut t_err, mut t_dot, mut t_ns, mut t_nr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        if table[ti].raw {
            let mut nf = 0usize;
            stream_tensor(&src, t, chunk_weights, |vals| {
                let mut buf = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    let v = if v.is_finite() {
                        v
                    } else {
                        nf += 1;
                        0.0
                    };
                    let rec = f16_to_f32(f32_to_f16(v));
                    t_err += (rec - v) as f64 * (rec - v) as f64;
                    t_dot += rec as f64 * v as f64;
                    t_ns += v as f64 * v as f64;
                    t_nr += rec as f64 * rec as f64;
                    buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                out.write_all(&buf).map_err(|e| e.to_string())
            })?;
            nonfinite += nf;
        } else {
            // Accumulate partial chunk across stream callbacks.
            let mut pending: Vec<f32> = Vec::new();
            let mut process = |vals: &[f32],
                               out: &mut std::io::BufWriter<std::fs::File>,
                               t_err: &mut f64,
                               t_dot: &mut f64,
                               t_ns: &mut f64,
                               t_nr: &mut f64,
                               nf: &mut usize|
             -> Result<(), String> {
                let n_blocks = (vals.len() + cfg.block - 1) / cfg.block;
                let bpb = cfg.bytes_per_block();
                let mut packed_all = vec![0u8; n_blocks * bpb];
                let mut rec_all = vec![0.0f32; n_blocks * cfg.block];
                if let Some(hook) = chunk_hook {
                    hook(vals, &mut packed_all, &mut rec_all)?;
                    out.write_all(&packed_all).map_err(|e| e.to_string())?;
                    for i in 0..vals.len() {
                        let (rec, v) = (rec_all[i], vals[i]);
                        *t_err += (rec - v) as f64 * (rec - v) as f64;
                        *t_dot += rec as f64 * v as f64;
                        *t_ns += v as f64 * v as f64;
                        *t_nr += rec as f64 * rec as f64;
                    }
                    let _ = nf;
                    return Ok(());
                }
                let threads = capped_seedify_threads(cfg.threads, n_blocks);
                let blocks_per = (n_blocks + threads - 1) / threads;
                let basis_ref = &basis;
                let partials: Vec<(f64, f64, f64, f64)> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let mut p_rest: &mut [u8] = &mut packed_all;
                    let mut r_rest: &mut [f32] = &mut rec_all;
                    let mut start_block = 0usize;
                    while start_block < n_blocks {
                        let nb = blocks_per.min(n_blocks - start_block);
                        let (p_chunk, p_tail) = p_rest.split_at_mut(nb * bpb);
                        let (r_chunk, r_tail) = r_rest.split_at_mut(nb * cfg.block);
                        p_rest = p_tail;
                        r_rest = r_tail;
                        let sb = start_block;
                        handles.push(scope.spawn(move || {
                            let mut btw_all = vec![0.0f32; 8 * cfg.basis_k * cfg.candidates];
                            let mut energy = vec![0.0f32; cfg.candidates];
                            // Zero-pad tail block into a scratch copy.
                            let s = sb * cfg.block;
                            let e = (s + nb * cfg.block).min(vals.len());
                            if e - s == nb * cfg.block {
                                basis_ref.seedify_blocks_batch(
                                    &vals[s..e],
                                    p_chunk,
                                    r_chunk,
                                    &mut btw_all,
                                    &mut energy,
                                );
                            } else {
                                let mut padded = vec![0.0f32; nb * cfg.block];
                                padded[..e - s].copy_from_slice(&vals[s..e]);
                                basis_ref.seedify_blocks_batch(
                                    &padded,
                                    p_chunk,
                                    r_chunk,
                                    &mut btw_all,
                                    &mut energy,
                                );
                            }
                            // Per-thread stats partials (AVX-512 f32
                            // accumulators when available; stats only).
                            stats_partial(&r_chunk[..e - s], &vals[s..e])
                        }));
                        start_block += nb;
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                out.write_all(&packed_all).map_err(|e| e.to_string())?;
                for (e2, d2, ns2, nr2) in partials {
                    *t_err += e2;
                    *t_dot += d2;
                    *t_ns += ns2;
                    *t_nr += nr2;
                }
                let _ = nf;
                Ok(())
            };
            let mut nf = 0usize;
            stream_tensor(&src, t, chunk_weights, |vals| {
                let start = pending.len();
                pending.extend_from_slice(vals);
                for v in &mut pending[start..] {
                    if !v.is_finite() {
                        *v = 0.0;
                        nf += 1;
                    }
                }
                if pending.len() >= chunk_weights {
                    let take = pending.len() / cfg.block * cfg.block;
                    process(
                        &pending[..take],
                        &mut out,
                        &mut t_err,
                        &mut t_dot,
                        &mut t_ns,
                        &mut t_nr,
                        &mut nf,
                    )?;
                    pending.drain(..take);
                }
                Ok(())
            })?;
            if !pending.is_empty() {
                let chunk = std::mem::take(&mut pending);
                process(
                    &chunk, &mut out, &mut t_err, &mut t_dot, &mut t_ns, &mut t_nr, &mut nf,
                )?;
            }
            nonfinite += nf;
        }
        total_err += t_err;
        dot += t_dot;
        ns += t_ns;
        nr += t_nr;
        per_tensor.push(TensorStat {
            name: t.name.clone(),
            numel,
            mse: if numel > 0 { t_err / numel as f64 } else { 0.0 },
            cosine: if t_ns > 0.0 && t_nr > 0.0 {
                t_dot / (t_ns.sqrt() * t_nr.sqrt())
            } else if t_ns == 0.0 && t_nr == 0.0 {
                1.0
            } else {
                0.0
            },
            raw: table[ti].raw,
        });
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    std::fs::rename(&tmp_out, output).map_err(|e| format!("rename to {output}: {e}"))?;
    let checkpoint_bytes = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    Ok(SeedifyReport2 {
        source_bytes: src.file_bytes,
        checkpoint_bytes,
        weights: total_weights,
        bits_per_weight: if total_weights > 0 {
            checkpoint_bytes as f64 * 8.0 / total_weights as f64
        } else {
            0.0
        },
        mse: if total_weights > 0 {
            total_err / total_weights as f64
        } else {
            0.0
        },
        cosine: if ns > 0.0 && nr > 0.0 {
            dot / (ns.sqrt() * nr.sqrt())
        } else {
            0.0
        },
        nonfinite_sanitized: nonfinite,
        seconds: start.elapsed().as_secs_f64(),
        per_tensor,
    })
}

/// Stream-reconstruct one seed tensor in chunks.
fn stream_seed_tensor<F: FnMut(&[f32]) -> Result<(), String>>(
    seed: &SeedFile2,
    basis: &BasisSet,
    t: &SeedTensor2,
    chunk_weights: usize,
    mut cb: F,
) -> Result<(), String> {
    let mut f = std::fs::File::open(&seed.path).map_err(|e| format!("open {}: {e}", seed.path))?;
    f.seek(SeekFrom::Start(t.offset))
        .map_err(|e| e.to_string())?;
    let numel = t.numel();
    if t.raw {
        let mut done = 0usize;
        let mut raw = Vec::new();
        while done < numel {
            let want = chunk_weights.min(numel - done);
            raw.resize(want * 2, 0);
            f.read_exact(&mut raw).map_err(|e| e.to_string())?;
            let vals: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect();
            cb(&vals)?;
            done += want;
        }
        return Ok(());
    }
    let bpb = seed.cfg.bytes_per_block();
    let n_blocks = (numel + seed.cfg.block - 1) / seed.cfg.block;
    let blocks_per_chunk = (chunk_weights / seed.cfg.block).max(1);
    let mut done_blocks = 0usize;
    let mut packed = Vec::new();
    let mut rec = vec![0.0f32; seed.cfg.block];
    while done_blocks < n_blocks {
        let nb = blocks_per_chunk.min(n_blocks - done_blocks);
        packed.resize(nb * bpb, 0);
        f.read_exact(&mut packed).map_err(|e| e.to_string())?;
        let mut vals = Vec::with_capacity(nb * seed.cfg.block);
        for b in 0..nb {
            basis.unpack_block(&packed[b * bpb..(b + 1) * bpb], &mut rec);
            vals.extend_from_slice(&rec);
        }
        let valid = (numel - done_blocks * seed.cfg.block).min(vals.len());
        cb(&vals[..valid])?;
        done_blocks += nb;
    }
    Ok(())
}

fn read_source_range(
    src: &ModelSource,
    t: &SourceTensor,
    start: usize,
    len: usize,
) -> Result<Vec<f32>, String> {
    let mut f = std::fs::File::open(&t.file).map_err(|e| e.to_string())?;
    let byte_off = t.offset
        + match t.dtype {
            SourceDtype::GgufQuant(id) => crate::gguf_dequant::byte_offset(id, start)?,
            _ => (start as f64 * t.dtype.bytes_per_weight()) as u64,
        };
    f.seek(SeekFrom::Start(byte_off))
        .map_err(|e| e.to_string())?;
    let raw_len = match t.dtype {
        SourceDtype::GgufQuant(id) => crate::gguf_dequant::byte_len(id, len)? as usize,
        _ => (len as f64 * t.dtype.bytes_per_weight()).ceil() as usize,
    };
    let mut raw = vec![0u8; raw_len];
    f.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut vals = Vec::with_capacity(len);
    match t.dtype {
        SourceDtype::F32 => vals.extend(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap())),
        ),
        SourceDtype::F16 => vals.extend(
            raw.chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))),
        ),
        SourceDtype::BF16 => vals.extend(
            raw.chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))),
        ),
        SourceDtype::Q8_0 => {
            for b in 0..len / 32 {
                let scale = f16_to_f32(u16::from_le_bytes(
                    raw[b * 34..b * 34 + 2].try_into().unwrap(),
                ));
                for i in 0..32 {
                    vals.push(raw[b * 34 + 2 + i] as i8 as f32 * scale);
                }
            }
        }
        SourceDtype::Native(id) => {
            let nt = crate::native_lowbit::GgufNativeType::from_id(id).unwrap();
            let (codes, scales, i2) = crate::native_lowbit::decode_gguf_native_ex(nt, &raw, len)?;
            let group = if nt.group() == 0 {
                len.max(1)
            } else {
                nt.group()
            };
            for (i, &c) in codes.iter().enumerate() {
                let scale =
                    i2.unwrap_or_else(|| crate::native_lowbit::f16_to_f32(scales[i / group]));
                vals.push(c as f32 * scale);
            }
        }
        SourceDtype::GgufQuant(id) => {
            vals.resize(len, 0.0);
            crate::gguf_dequant::dequant(id, &raw, &mut vals)?;
        }
    }
    vals.truncate(len);
    Ok(vals)
}

fn read_seed_range(
    seed: &SeedFile2,
    basis: &BasisSet,
    t: &SeedTensor2,
    start: usize,
    len: usize,
) -> Result<Vec<f32>, String> {
    // start/len are block-aligned except possibly final len.
    let mut f = std::fs::File::open(&seed.path).map_err(|e| e.to_string())?;
    if t.raw {
        f.seek(SeekFrom::Start(t.offset + start as u64 * 2))
            .map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; len * 2];
        f.read_exact(&mut raw).map_err(|e| e.to_string())?;
        return Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect());
    }
    let bpb = seed.cfg.bytes_per_block();
    let start_block = start / seed.cfg.block;
    let n_blocks = (len + seed.cfg.block - 1) / seed.cfg.block;
    f.seek(SeekFrom::Start(t.offset + start_block as u64 * bpb as u64))
        .map_err(|e| e.to_string())?;
    let mut packed = vec![0u8; n_blocks * bpb];
    f.read_exact(&mut packed).map_err(|e| e.to_string())?;
    let mut vals = Vec::with_capacity(n_blocks * seed.cfg.block);
    let mut rec = vec![0.0f32; seed.cfg.block];
    for b in 0..n_blocks {
        basis.unpack_block(&packed[b * bpb..(b + 1) * bpb], &mut rec);
        vals.extend_from_slice(&rec);
    }
    vals.truncate(len);
    Ok(vals)
}

/// Verify a .keimseed against its source, streaming in bounded chunks.
pub fn verify_seed_file(source: &str, seed_path: &str) -> Result<SeedifyReport2, String> {
    let start_t = std::time::Instant::now();
    let src = open_model(source)?;
    let seed = open_seed_file(seed_path)?;
    if src.tensors.len() != seed.tensors.len() {
        return Err(format!(
            "tensor count mismatch: source {} vs seed {}",
            src.tensors.len(),
            seed.tensors.len()
        ));
    }
    let basis = BasisSet::new(&seed.cfg)?;
    let chunk = seed.cfg.block * 16384;
    let mut total_weights = 0usize;
    let mut total_err = 0.0f64;
    let (mut dot, mut ns, mut nr) = (0.0f64, 0.0f64, 0.0f64);
    let mut per_tensor = Vec::new();
    for (st, tt) in src.tensors.iter().zip(seed.tensors.iter()) {
        if st.name != tt.name || st.shape != tt.shape {
            return Err(format!(
                "tensor mismatch: {} {:?} vs {} {:?}",
                st.name, st.shape, tt.name, tt.shape
            ));
        }
        let (mut t_err, mut t_dot, mut t_ns, mut t_nr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let numel = st.numel();
        let mut pos = 0usize;
        while pos < numel {
            let len = chunk.min(numel - pos);
            // Q8_0 source ranges must stay 32-aligned; chunk is, final len may
            // end mid-block only if numel%32!=0 which Q8_0 forbids.
            let src_vals = read_source_range(&src, st, pos, len)?;
            let rec_vals = read_seed_range(&seed, &basis, tt, pos, len)?;
            for i in 0..len {
                let v = if src_vals[i].is_finite() {
                    src_vals[i]
                } else {
                    0.0
                };
                let rec = rec_vals[i];
                t_err += (rec - v) as f64 * (rec - v) as f64;
                t_dot += rec as f64 * v as f64;
                t_ns += v as f64 * v as f64;
                t_nr += rec as f64 * rec as f64;
            }
            pos += len;
        }
        total_weights += numel;
        total_err += t_err;
        dot += t_dot;
        ns += t_ns;
        nr += t_nr;
        per_tensor.push(TensorStat {
            name: st.name.clone(),
            numel,
            mse: if numel > 0 { t_err / numel as f64 } else { 0.0 },
            cosine: if t_ns > 0.0 && t_nr > 0.0 {
                t_dot / (t_ns.sqrt() * t_nr.sqrt())
            } else if t_ns == 0.0 && t_nr == 0.0 {
                1.0
            } else {
                0.0
            },
            raw: tt.raw,
        });
    }
    Ok(SeedifyReport2 {
        source_bytes: src.file_bytes,
        checkpoint_bytes: seed.file_bytes,
        weights: total_weights,
        bits_per_weight: if total_weights > 0 {
            seed.file_bytes as f64 * 8.0 / total_weights as f64
        } else {
            0.0
        },
        mse: if total_weights > 0 {
            total_err / total_weights as f64
        } else {
            0.0
        },
        cosine: if ns > 0.0 && nr > 0.0 {
            dot / (ns.sqrt() * nr.sqrt())
        } else {
            0.0
        },
        nonfinite_sanitized: 0,
        seconds: start_t.elapsed().as_secs_f64(),
        per_tensor,
    })
}

/// Export .keimseed back to Safetensors (F32), streaming.
pub fn export_safetensors(seed_path: &str, output: &str) -> Result<(), String> {
    let seed = open_seed_file(seed_path)?;
    let basis = BasisSet::new(&seed.cfg)?;
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    for t in &seed.tensors {
        let bytes_len = t.numel() as u64 * 4;
        if header
            .insert(
                t.name.clone(),
                serde_json::json!({
                    "dtype": "F32", "shape": t.shape,
                    "data_offsets": [offset, offset + bytes_len],
                }),
            )
            .is_some()
        {
            return Err(format!("duplicate tensor name {}", t.name));
        }
        offset += bytes_len;
    }
    let header_json = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(output).map_err(|e| format!("create {output}: {e}"))?,
    );
    out.write_all(&(header_json.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    out.write_all(header_json.as_bytes())
        .map_err(|e| e.to_string())?;
    let chunk = seed.cfg.block * 16384;
    for t in &seed.tensors {
        stream_seed_tensor(&seed, &basis, t, chunk, |vals| {
            let mut buf = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            out.write_all(&buf).map_err(|e| e.to_string())
        })?;
    }
    out.flush().map_err(|e| e.to_string())
}

/// Dequantize a source model (GGUF quant / safetensors) to F32
/// Safetensors, streaming tensor-by-tensor. This is the exact values
/// seedify sees from a lower-quant source (double-quant experiments,
/// inspection); output is 4 bytes/weight, so it is not a storage tier.
pub fn export_source_safetensors(input: &str, output: &str) -> Result<(), String> {
    let src = open_model(input)?;
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    for t in &src.tensors {
        let bytes_len = t.numel() as u64 * 4;
        if header
            .insert(
                t.name.clone(),
                serde_json::json!({
                    "dtype": "F32", "shape": t.shape,
                    "data_offsets": [offset, offset + bytes_len],
                }),
            )
            .is_some()
        {
            return Err(format!("duplicate tensor name {}", t.name));
        }
        offset += bytes_len;
    }
    let header_json = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
    let tmp_out = format!("{output}.tmp");
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(&tmp_out).map_err(|e| format!("create {tmp_out}: {e}"))?,
    );
    out.write_all(&(header_json.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    out.write_all(header_json.as_bytes())
        .map_err(|e| e.to_string())?;
    for t in &src.tensors {
        stream_tensor(&src, t, 1 << 20, |vals| {
            let mut buf = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            out.write_all(&buf).map_err(|e| e.to_string())
        })?;
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    std::fs::rename(&tmp_out, output).map_err(|e| format!("rename to {output}: {e}"))
}

/// Reconstruct one v2 seed tensor fully into memory (teacher-runner path;
/// caller bounds model size). Streaming export remains export_safetensors.
pub fn reconstruct_seed_tensor(seed: &SeedFile2, tensor_idx: usize) -> Result<Tensor, String> {
    let t = seed
        .tensors
        .get(tensor_idx)
        .ok_or_else(|| format!("seed tensor index {tensor_idx} out of range"))?;
    let basis = BasisSet::new(&seed.cfg)?;
    let mut data = Vec::with_capacity(t.numel());
    stream_seed_tensor(seed, &basis, t, seed.cfg.block * 16384, |vals| {
        data.extend_from_slice(vals);
        Ok(())
    })?;
    data.truncate(t.numel());
    Ok(Tensor {
        name: t.name.clone(),
        shape: t.shape.clone(),
        data,
    })
}

/// Reconstruct every v2 seed tensor (one shared basis set).
pub fn reconstruct_seed_file(seed: &SeedFile2) -> Result<Vec<Tensor>, String> {
    let basis = BasisSet::new(&seed.cfg)?;
    let mut out = Vec::with_capacity(seed.tensors.len());
    for t in &seed.tensors {
        let mut data = Vec::with_capacity(t.numel());
        stream_seed_tensor(seed, &basis, t, seed.cfg.block * 16384, |vals| {
            data.extend_from_slice(vals);
            Ok(())
        })?;
        data.truncate(t.numel());
        out.push(Tensor {
            name: t.name.clone(),
            shape: t.shape.clone(),
            data,
        });
    }
    Ok(out)
}

pub fn peak_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests_v2 {
    use super::*;
    use crate::keimkern::Rng;
    fn tmp(name: &str) -> String {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CTR: AtomicUsize = AtomicUsize::new(0);
        let n = CTR.fetch_add(1, Ordering::SeqCst);
        std::env::temp_dir()
            .join(format!("keimseed-test-{}-{n}-{name}", std::process::id()))
            .to_string_lossy()
            .into_owned()
    }
    fn structured(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let s = 0.02 + (r % 7) as f32 * 0.01;
            for _ in 0..cols {
                data.push(rng.gauss() * s);
            }
        }
        data
    }
    #[test]
    fn v2_roundtrip_bpw_and_quality() {
        let tensors = vec![
            Tensor {
                name: "big.weight".into(),
                shape: vec![512, 512],
                data: structured(512, 512, 1),
            },
            Tensor {
                name: "odd.weight".into(),
                shape: vec![17, 19],
                data: structured(17, 19, 2),
            },
            Tensor {
                name: "norm.weight".into(),
                shape: vec![512],
                data: structured(1, 512, 3),
            },
            Tensor {
                name: "scalar".into(),
                shape: vec![],
                data: vec![1.5],
            },
            Tensor {
                name: "zeros.weight".into(),
                shape: vec![64, 64],
                data: vec![0.0; 4096],
            },
        ];
        let src = tmp("src.safetensors");
        std::fs::write(&src, write_safetensors(&tensors)).unwrap();
        for (cfg, bpw_lo, bpw_hi, cos_min) in [
            (SeedifyConfig2::quality_3bpw(), 2.8, 3.3, 0.85),
            (SeedifyConfig2::compact_1bpw(), 0.9, 1.4, 0.55),
        ] {
            let out = tmp("out.keimseed");
            let rep = seedify_file_test_allow_below_min(&src, &out, &cfg).unwrap();
            assert!(
                rep.bits_per_weight > bpw_lo && rep.bits_per_weight < bpw_hi,
                "bpw {} not in ({bpw_lo},{bpw_hi})",
                rep.bits_per_weight
            );
            assert!(rep.cosine > cos_min, "cosine {} <= {cos_min}", rep.cosine);
            let ver = verify_seed_file(&src, &out).unwrap();
            // f32 fast-path encode stats vs f64 verify decode: agree to 1e-6.
            assert!(
                (ver.cosine - rep.cosine).abs() < 1e-6,
                "ver {} rep {}",
                ver.cosine,
                rep.cosine
            );
            assert!(
                (ver.mse - rep.mse).abs() < 1e-9,
                "ver {} rep {}",
                ver.mse,
                rep.mse
            );
            // Export back and re-parse.
            let exp = tmp("exp.safetensors");
            export_safetensors(&out, &exp).unwrap();
            let parsed = parse_model_file(&exp).unwrap();
            assert_eq!(parsed.len(), tensors.len());
            let zero = parsed.iter().find(|t| t.name == "zeros.weight").unwrap();
            assert!(zero.data.iter().all(|v| *v == 0.0));
            let scalar = parsed.iter().find(|t| t.name == "scalar").unwrap();
            assert!((scalar.data[0] - 1.5).abs() < 0.01);
        }
    }
    #[test]
    fn v2_gguf_types_and_nonfinite() {
        let mut data = structured(128, 128, 4);
        data[0] = f32::NAN;
        data[1] = f32::INFINITY;
        data[2] = -f32::INFINITY;
        let tensors = vec![
            Tensor {
                name: "a.weight".into(),
                shape: vec![128, 128],
                data,
            },
            Tensor {
                name: "b.weight".into(),
                shape: vec![64, 64],
                data: structured(64, 64, 5),
            },
        ];
        for ty in [0u32, 1, 30, 8] {
            let src = tmp(&format!("src{ty}.gguf"));
            std::fs::write(&src, write_gguf_fixture(&tensors, &[ty, ty])).unwrap();
            let out = tmp("g.keimseed");
            let rep = seedify_file(&src, &out, &SeedifyConfig2::quality_3bpw()).unwrap();
            assert!(rep.cosine > 0.8, "ty {ty} cosine {}", rep.cosine);
            if ty == 0 {
                assert_eq!(rep.nonfinite_sanitized, 3);
            }
            let ver = verify_seed_file(&src, &out).unwrap();
            // f32 fast-path encode stats vs f64 verify decode: agree to 1e-6.
            assert!(
                (ver.cosine - rep.cosine).abs() < 1e-6,
                "ver {} rep {}",
                ver.cosine,
                rep.cosine
            );
        }
        // Unsupported quant fails closed.
        let src = tmp("bad.gguf");
        std::fs::write(&src, write_gguf_fixture(&tensors, &[999, 0])).unwrap(); // unknown type
        assert!(open_model(&src).is_err());
    }
    #[test]
    fn v2_corrupt_refusal() {
        let tensors = vec![Tensor {
            name: "a.weight".into(),
            shape: vec![64, 64],
            data: structured(64, 64, 6),
        }];
        let bytes = write_safetensors(&tensors);
        for cut in [0usize, 4, 8, 20, bytes.len() / 2, bytes.len() - 1] {
            let src = tmp("trunc.safetensors");
            std::fs::write(&src, &bytes[..cut]).unwrap();
            assert!(open_model(&src).is_err(), "truncated at {cut} accepted");
        }
        let gguf = write_gguf_fixture(&tensors, &[8]);
        for cut in [0usize, 4, 16, gguf.len() / 2, gguf.len() - 1] {
            let src = tmp("trunc.gguf");
            std::fs::write(&src, &gguf[..cut]).unwrap();
            assert!(
                open_model(&src).is_err(),
                "gguf truncated at {cut} accepted"
            );
        }
        // Corrupt seed file.
        let src = tmp("ok.safetensors");
        std::fs::write(&src, &bytes).unwrap();
        let out = tmp("ok.keimseed");
        seedify_file(&src, &out, &SeedifyConfig2::quality_3bpw()).unwrap();
        let seed_bytes = std::fs::read(&out).unwrap();
        for cut in [0usize, 8, 30, seed_bytes.len() - 1] {
            let bad = tmp("bad.keimseed");
            std::fs::write(&bad, &seed_bytes[..cut]).unwrap();
            assert!(
                open_seed_file(&bad).is_err(),
                "seed truncated at {cut} accepted"
            );
        }
    }
    #[test]
    fn v2_deterministic_across_threads() {
        let tensors = vec![Tensor {
            name: "a.weight".into(),
            shape: vec![256, 256],
            data: structured(256, 256, 7),
        }];
        let src = tmp("det.safetensors");
        std::fs::write(&src, write_safetensors(&tensors)).unwrap();
        let mut cfg1 = SeedifyConfig2::quality_3bpw();
        cfg1.threads = 1;
        let mut cfg4 = SeedifyConfig2::quality_3bpw();
        cfg4.threads = 4;
        let (o1, o4) = (tmp("d1.keimseed"), tmp("d4.keimseed"));
        seedify_file(&src, &o1, &cfg1).unwrap();
        seedify_file(&src, &o4, &cfg4).unwrap();
        assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o4).unwrap());
    }
    #[test]
    fn seedify_threads_are_capped() {
        assert_eq!(capped_seedify_threads(0, 100), 1);
        assert_eq!(capped_seedify_threads(4, 2), 2);
        assert!(capped_seedify_threads(usize::MAX, usize::MAX) <= MAX_SEEDIFY_THREADS);
        assert!(capped_seedify_threads(10_000, 10_000) <= MAX_SEEDIFY_THREADS);
    }
    #[test]
    fn v2_batch_matches_single_block() {
        // Batched SIMD screening vs single-block path: packed bytes must
        // agree on >=99.9% of blocks (FMA last-ulp near-tie flips only).
        for cfg in [
            SeedifyConfig2::quality_3bpw(),
            SeedifyConfig2::quality_3bpw_v2(),
        ] {
            let basis = BasisSet::new(&cfg).unwrap();
            let vals = structured(256, 256, 11);
            let n_blocks = vals.len() / cfg.block;
            let bpb = cfg.bytes_per_block();
            let mut packed_batch = vec![0u8; n_blocks * bpb];
            let mut rec_batch = vec![0.0f32; vals.len()];
            let mut btw_all = vec![0.0f32; 8 * cfg.basis_k * cfg.candidates];
            let mut energy = vec![0.0f32; cfg.candidates];
            basis.seedify_blocks_batch(
                &vals,
                &mut packed_batch,
                &mut rec_batch,
                &mut btw_all,
                &mut energy,
            );
            let mut btw = vec![0.0f32; cfg.basis_k * cfg.candidates];
            let (mut agree, mut dot, mut ns, mut nr) = (0usize, 0.0f64, 0.0f64, 0.0f64);
            for b in 0..n_blocks {
                let mut packed = vec![0u8; bpb];
                let mut rec = vec![0.0f32; cfg.block];
                basis.seedify_block(
                    &vals[b * cfg.block..(b + 1) * cfg.block],
                    &mut btw,
                    &mut energy,
                    &mut packed,
                    &mut rec,
                );
                if packed == packed_batch[b * bpb..(b + 1) * bpb] {
                    agree += 1;
                }
            }
            for i in 0..vals.len() {
                dot += rec_batch[i] as f64 * vals[i] as f64;
                ns += vals[i] as f64 * vals[i] as f64;
                nr += rec_batch[i] as f64 * rec_batch[i] as f64;
            }
            assert!(
                agree as f64 / n_blocks as f64 >= 0.999,
                "batch agreement {agree}/{n_blocks}"
            );
            assert!(dot / (ns.sqrt() * nr.sqrt()) > 0.85);
        }
    }
}
