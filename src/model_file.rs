//! Model-file tensor reading (GGUF / Safetensors) for the local GGUF
//! escalation tier and Chimera bridge. This is plain file parsing and
//! dequantization of stored weights — no seed generation or
//! regeneration (Seed AI / seedification removed 2026-12-25, Stanley).
//!
//! Supported: Safetensors F32/F16/BF16; GGUF F32/F16/BF16 + quant
//! types via gguf_dequant. Anything else fails closed.

use std::io::{Read, Seek, SeekFrom};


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

