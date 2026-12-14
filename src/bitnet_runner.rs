//! Native Rust runner for BitNet b1.58 (arch `bitnet-b1.58`, I2_S
//! ternary tensors, tied F16 embedding/head, attn/ffn sub-norms,
//! ReLU^2 gated FFN) reading an exact-export GGUF from
//! native_export. Stanley 2026-12-12: simplest of the four native
//! architectures, proves generation end-to-end from .keimnsd via
//! export; Bonsai (qwen35+GDN+Hadamard) and Maple (MoE/SWA) runners
//! are not implemented here — their exact/stock GGUF exports target
//! the PrismML / DeepGrove forks and stock llama.cpp (Q2_0) resp.
//!
//! Semantics (BitNet b1.58 2B4T): RMSNorm -> q/k/v ternary matvecs ->
//! RoPE (NEOX pairing, theta from metadata) -> GQA attention ->
//! attn_sub_norm -> attn_output ternary -> residual; RMSNorm ->
//! gate/up ternary -> relu(gate)^2 * up -> ffn_sub_norm -> down
//! ternary -> residual; final RMSNorm -> tied embedding head.
//! Activation int8 quantization from BitLinear training is not
//! applied (float path = bf16-equivalent reference behaviour).
//!
//! Weights are preloaded packed (I2_S bytes + F16 embedding,
//! ~1.2 GB for 2B4T); matvecs parallelize over rows on 4 threads.

use crate::native_export::{
    decode_seeded_tensor, encode_blocks, meta_get, open_gguf2, parse_metadata, peak_rss_kib, Gguf,
    Meta, SeededTensor,
};
use crate::native_lowbit::f16_to_f32;
use std::collections::HashMap;

// ------------------------------------------------------------- BPE tokenizer
fn bytes_to_unicode() -> Vec<char> {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(b'!' as u32..=b'~' as u32);
    bs.extend(0xa1..=0xac);
    bs.extend(0xae..=0xff);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = vec!['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        table[*b as usize] = char::from_u32(*c).unwrap();
    }
    table
}

pub struct Bpe {
    tokens: Vec<String>,
    byte_ids: [u32; 256],
    /// (id_a, id_b) -> (rank, merged_id); id-based to bound RAM
    /// (280k merges as string pairs cost hundreds of MB).
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_enc: Vec<char>,
    byte_dec: HashMap<char, u8>,
}
impl Bpe {
    pub fn from_gguf(g: &Gguf) -> Result<Bpe, String> {
        Self::from_kv(&g.kv)
    }
    pub fn from_kv(kv: &[(String, Meta)]) -> Result<Bpe, String> {
        let tokens = meta_get(kv, "tokenizer.ggml.tokens")
            .and_then(|m| m.as_str_arr())
            .ok_or("tokenizer.ggml.tokens missing")?;
        let merge_strs = meta_get(kv, "tokenizer.ggml.merges")
            .and_then(|m| m.as_str_arr())
            .ok_or("tokenizer.ggml.merges missing")?;
        let id_of: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut merges = HashMap::with_capacity(merge_strs.len());
        for (rank, m) in merge_strs.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                if let (Some(&ia), Some(&ib)) = (id_of.get(a), id_of.get(b)) {
                    let merged = format!("{a}{b}");
                    if let Some(&im) = id_of.get(&merged) {
                        merges.insert((ia, ib), (rank as u32, im));
                    }
                }
            }
        }
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let mut byte_ids = [u32::MAX; 256];
        for b in 0..256 {
            let sym = byte_enc[b].to_string();
            if let Some(&id) = id_of.get(&sym) {
                byte_ids[b] = id;
            }
        }
        Ok(Bpe {
            tokens,
            byte_ids,
            merges,
            byte_enc,
            byte_dec,
        })
    }
    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<(), String> {
        let mut syms: Vec<u32> = Vec::with_capacity(piece.len());
        for b in piece.bytes() {
            let id = self.byte_ids[b as usize];
            if id == u32::MAX {
                return Err(format!("bpe: byte {b} not in vocab"));
            }
            syms.push(id);
        }
        loop {
            if syms.len() < 2 {
                break;
            }
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..syms.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.map(|(r, _, _)| rank < r).unwrap_or(true) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            let Some((_, i, merged)) = best else { break };
            syms.splice(i..i + 2, [merged]);
        }
        out.extend_from_slice(&syms);
        Ok(())
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        // Llama-3-style pre-tokenization approximation: optional leading
        // space attaches to a following word/number/punct run; digits
        // group in 1-3; whitespace runs stay separate. Exact for plain
        // ASCII prose prompts; exotic spacing may tokenize differently
        // from the reference regex (generation still valid, just a
        // different tokenization of the same text).
        let chars: Vec<char> = text.chars().collect();
        let mut pieces: Vec<String> = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            let start = i;
            if chars[i] == ' ' && i + 1 < chars.len() && !chars[i + 1].is_whitespace() {
                i += 1; // leading space joins the next run
            }
            if i >= chars.len() {
                pieces.push(chars[start..].iter().collect());
                break;
            }
            let c = chars[i];
            if c.is_alphabetic() {
                while i < chars.len() && chars[i].is_alphabetic() {
                    i += 1;
                }
            } else if c.is_ascii_digit() {
                let mut n = 0;
                while i < chars.len() && chars[i].is_ascii_digit() && n < 3 {
                    i += 1;
                    n += 1;
                }
            } else if c.is_whitespace() {
                while i < chars.len() && chars[i].is_whitespace() {
                    i += 1;
                }
            } else {
                while i < chars.len() && !chars[i].is_alphanumeric() && !chars[i].is_whitespace() {
                    i += 1;
                }
            }
            pieces.push(chars[start..i].iter().collect());
        }
        let mut out = Vec::new();
        for p in &pieces {
            self.bpe_piece(p, &mut out)?;
        }
        Ok(out)
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        let mut text = String::new();
        for &id in ids {
            let piece = &self.tokens[id as usize];
            if piece.starts_with("<|") && piece.ends_with("|>") {
                text.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
                text.push_str(piece);
            } else {
                for ch in piece.chars() {
                    match self.byte_dec.get(&ch) {
                        Some(&b) => bytes.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
        text.push_str(&String::from_utf8_lossy(&bytes));
        text
    }
}

// ------------------------------------------------------------- model
/// Ternary matrix: RAM-packed or file-backed (cache/GGUF pread).
enum Mat {
    Ram(Vec<u8>, f32),
    File(std::sync::Arc<std::fs::File>, u64, usize, f32),
}
impl Mat {
    fn bytes_scale(&self) -> (std::borrow::Cow<'_, [u8]>, f32) {
        match self {
            Mat::Ram(b, s) => (std::borrow::Cow::Borrowed(b), *s),
            Mat::File(f, off, len, s) => {
                use std::os::unix::fs::FileExt;
                let mut buf = vec![0u8; *len];
                f.read_exact_at(&mut buf, *off).expect("mat pread");
                (std::borrow::Cow::Owned(buf), *s)
            }
        }
    }
}
enum Emb {
    Ram(Vec<u16>),
    File(std::sync::Arc<std::fs::File>, u64),
}
struct Layer {
    attn_norm: Vec<f32>,
    attn_sub_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_sub_norm: Vec<f32>,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
}
pub struct BitNet {
    pub hidden: usize,
    pub layers_n: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub ff: usize,
    pub vocab: usize,
    eps: f32,
    rope_base: f32,
    emb: Emb, // [vocab, hidden] f16 bits, tied head
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    f16_table: Vec<f32>,
    pub bos: u32,
    pub eos: u32,
}

/// Reinterpret LE u16 bytes without a second 656 MB copy when the
/// allocation is 2-aligned (large allocations are page-aligned).
fn bytes_to_u16(bytes: Vec<u8>) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    if (bytes.as_ptr() as usize) % 2 == 0 {
        let mut bytes = std::mem::ManuallyDrop::new(bytes);
        unsafe {
            Vec::from_raw_parts(
                bytes.as_mut_ptr() as *mut u16,
                bytes.len() / 2,
                bytes.capacity() / 2,
            )
        }
    } else {
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

fn load_norm(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
    let bytes = g.read_tensor(t)?;
    Ok(match t.ty {
        0 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        1 => bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect(),
        other => return Err(format!("{name}: norm type {other}")),
    })
}
fn load_i2s(g: &Gguf, name: &str) -> Result<Mat, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
    if t.ty != 36 {
        return Err(format!(
            "{name}: expected I2_S (36), got {} — run exact export first",
            t.ty
        ));
    }
    let bytes = g.read_tensor(t)?;
    let scale = f32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
    Ok(Mat::Ram(bytes[..bytes.len() - 4].to_vec(), scale))
}

impl BitNet {
    pub fn load(path: &str) -> Result<BitNet, String> {
        let g = open_gguf2(path)?;
        if g.arch() != "bitnet-b1.58" {
            return Err(format!("arch {} != bitnet-b1.58", g.arch()));
        }
        let get = |k: &str| -> Result<i64, String> {
            meta_get(&g.kv, k)
                .and_then(|m| m.as_i64())
                .ok_or_else(|| format!("metadata {k} missing"))
        };
        let hidden = get("bitnet-b1.58.embedding_length")? as usize;
        let layers_n = get("bitnet-b1.58.block_count")? as usize;
        let heads = get("bitnet-b1.58.attention.head_count")? as usize;
        let kv_heads = get("bitnet-b1.58.attention.head_count_kv")? as usize;
        let ff = get("bitnet-b1.58.feed_forward_length")? as usize;
        let vocab = get("bitnet-b1.58.vocab_size")? as usize;
        let eps = meta_get(&g.kv, "bitnet-b1.58.attention.layer_norm_rms_epsilon")
            .and_then(|m| m.as_f64())
            .unwrap_or(1e-5) as f32;
        let rope_base = meta_get(&g.kv, "bitnet-b1.58.rope.freq_base")
            .and_then(|m| m.as_f64())
            .unwrap_or(500000.0) as f32;
        let bos = meta_get(&g.kv, "tokenizer.ggml.bos_token_id")
            .and_then(|m| m.as_i64())
            .unwrap_or(128000) as u32;
        let eos = meta_get(&g.kv, "tokenizer.ggml.eos_token_id")
            .and_then(|m| m.as_i64())
            .unwrap_or(128001) as u32;
        let emb_t = g
            .tensor("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        if emb_t.ty != 1 {
            return Err(format!("token_embd type {} != F16", emb_t.ty));
        }
        let emb: Vec<u16> = bytes_to_u16(g.read_tensor(emb_t)?);
        if emb.len() != vocab * hidden {
            return Err("embedding size mismatch".into());
        }
        let mut layers = Vec::with_capacity(layers_n);
        for l in 0..layers_n {
            let p = format!("blk.{l}");
            layers.push(Layer {
                attn_norm: load_norm(&g, &format!("{p}.attn_norm.weight"))?,
                attn_sub_norm: load_norm(&g, &format!("{p}.attn_sub_norm.weight"))?,
                ffn_norm: load_norm(&g, &format!("{p}.ffn_norm.weight"))?,
                ffn_sub_norm: load_norm(&g, &format!("{p}.ffn_sub_norm.weight"))?,
                q: load_i2s(&g, &format!("{p}.attn_q.weight"))?,
                k: load_i2s(&g, &format!("{p}.attn_k.weight"))?,
                v: load_i2s(&g, &format!("{p}.attn_v.weight"))?,
                o: load_i2s(&g, &format!("{p}.attn_output.weight"))?,
                gate: load_i2s(&g, &format!("{p}.ffn_gate.weight"))?,
                up: load_i2s(&g, &format!("{p}.ffn_up.weight"))?,
                down: load_i2s(&g, &format!("{p}.ffn_down.weight"))?,
            });
        }
        Ok(BitNet {
            hidden,
            layers_n,
            heads,
            kv_heads,
            ff,
            vocab,
            eps,
            rope_base,
            emb: Emb::Ram(emb),
            layers,
            output_norm: load_norm(&g, "output_norm.weight")?,
            f16_table: (0..65536).map(|i| f16_to_f32(i as u16)).collect(),
            bos,
            eos,
        })
    }

    /// Load directly from .keimnsd (decode each tensor, repack I2_S
    /// in RAM). Proves generation from the seeded file with no
    /// intermediate GGUF on disk.
    pub fn load_keimnsd(path: &str) -> Result<(BitNet, Vec<(String, Meta)>), String> {
        let seeded = crate::native_seed::open_native_seed(path)?;
        let kv = parse_metadata(&seeded.metadata_raw)?;
        let arch = meta_get(&kv, "general.architecture")
            .and_then(|m| m.as_str())
            .unwrap_or("");
        if arch != "bitnet-b1.58" {
            return Err(format!("arch {arch} != bitnet-b1.58"));
        }
        let get = |k: &str| -> Result<i64, String> {
            meta_get(&kv, k)
                .and_then(|m| m.as_i64())
                .ok_or_else(|| format!("metadata {k} missing"))
        };
        let hidden = get("bitnet-b1.58.embedding_length")? as usize;
        let layers_n = get("bitnet-b1.58.block_count")? as usize;
        let heads = get("bitnet-b1.58.attention.head_count")? as usize;
        let kv_heads = get("bitnet-b1.58.attention.head_count_kv")? as usize;
        let ff = get("bitnet-b1.58.feed_forward_length")? as usize;
        let vocab = get("bitnet-b1.58.vocab_size")? as usize;
        let eps = meta_get(&kv, "bitnet-b1.58.attention.layer_norm_rms_epsilon")
            .and_then(|m| m.as_f64())
            .unwrap_or(1e-5) as f32;
        let rope_base = meta_get(&kv, "bitnet-b1.58.rope.freq_base")
            .and_then(|m| m.as_f64())
            .unwrap_or(500000.0) as f32;
        let bos = meta_get(&kv, "tokenizer.ggml.bos_token_id")
            .and_then(|m| m.as_i64())
            .unwrap_or(128000) as u32;
        let eos = meta_get(&kv, "tokenizer.ggml.eos_token_id")
            .and_then(|m| m.as_i64())
            .unwrap_or(128001) as u32;
        let idx_of: HashMap<String, usize> = seeded
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        let dense = |name: &str| -> Result<Vec<u8>, String> {
            let idx = *idx_of.get(name).ok_or_else(|| format!("missing {name}"))?;
            match decode_seeded_tensor(path, idx)? {
                SeededTensor::Dense(b) => Ok(b),
                _ => Err(format!("{name}: expected dense")),
            }
        };
        let norm = |name: &str| -> Result<Vec<f32>, String> {
            let bytes = dense(name)?;
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let i2s = |name: &str| -> Result<Mat, String> {
            let idx = *idx_of.get(name).ok_or_else(|| format!("missing {name}"))?;
            match decode_seeded_tensor(path, idx)? {
                SeededTensor::Native {
                    codes, i2_scale, ..
                } => Ok(Mat::Ram(
                    encode_blocks(36, &codes, &[], None)?,
                    i2_scale.ok_or("I2_S scale missing")?,
                )),
                _ => Err(format!("{name}: expected native")),
            }
        };
        let emb: Vec<u16> = bytes_to_u16(dense("token_embd.weight")?);
        if emb.len() != vocab * hidden {
            return Err("embedding size mismatch".into());
        }
        let mut layers = Vec::with_capacity(layers_n);
        for l in 0..layers_n {
            let p = format!("blk.{l}");
            layers.push(Layer {
                attn_norm: norm(&format!("{p}.attn_norm.weight"))?,
                attn_sub_norm: norm(&format!("{p}.attn_sub_norm.weight"))?,
                ffn_norm: norm(&format!("{p}.ffn_norm.weight"))?,
                ffn_sub_norm: norm(&format!("{p}.ffn_sub_norm.weight"))?,
                q: i2s(&format!("{p}.attn_q.weight"))?,
                k: i2s(&format!("{p}.attn_k.weight"))?,
                v: i2s(&format!("{p}.attn_v.weight"))?,
                o: i2s(&format!("{p}.attn_output.weight"))?,
                gate: i2s(&format!("{p}.ffn_gate.weight"))?,
                up: i2s(&format!("{p}.ffn_up.weight"))?,
                down: i2s(&format!("{p}.ffn_down.weight"))?,
            });
        }
        Ok((
            BitNet {
                hidden,
                layers_n,
                heads,
                kv_heads,
                ff,
                vocab,
                eps,
                rope_base,
                emb: Emb::Ram(emb),
                layers,
                output_norm: norm("output_norm.weight")?,
                f16_table: (0..65536).map(|i| f16_to_f32(i as u16)).collect(),
                bos,
                eos,
            },
            kv,
        ))
    }

    /// Load from .keimnsd via a packed cache file (emb F16 + I2_S
    /// bytes + scales), then run file-backed: generation RSS stays
    /// ~200 MB instead of preloading 1.13 GB (host OOM under
    /// parallel-agent memory pressure). Cache is reused when its
    /// size matches the expected layout.
    pub fn load_keimnsd_cached(
        path: &str,
        cache_path: &str,
    ) -> Result<(BitNet, Vec<(String, Meta)>), String> {
        use std::io::Write;
        use std::os::unix::fs::FileExt;
        let seeded = crate::native_seed::open_native_seed(path)?;
        let kv = parse_metadata(&seeded.metadata_raw)?;
        let arch = meta_get(&kv, "general.architecture")
            .and_then(|m| m.as_str())
            .unwrap_or("");
        if arch != "bitnet-b1.58" {
            return Err(format!("arch {arch} != bitnet-b1.58"));
        }
        let get = |k: &str| -> Result<i64, String> {
            meta_get(&kv, k)
                .and_then(|m| m.as_i64())
                .ok_or_else(|| format!("metadata {k} missing"))
        };
        let hidden = get("bitnet-b1.58.embedding_length")? as usize;
        let layers_n = get("bitnet-b1.58.block_count")? as usize;
        let heads = get("bitnet-b1.58.attention.head_count")? as usize;
        let kv_heads = get("bitnet-b1.58.attention.head_count_kv")? as usize;
        let ff = get("bitnet-b1.58.feed_forward_length")? as usize;
        let vocab = get("bitnet-b1.58.vocab_size")? as usize;
        let eps = meta_get(&kv, "bitnet-b1.58.attention.layer_norm_rms_epsilon")
            .and_then(|m| m.as_f64())
            .unwrap_or(1e-5) as f32;
        let rope_base = meta_get(&kv, "bitnet-b1.58.rope.freq_base")
            .and_then(|m| m.as_f64())
            .unwrap_or(500000.0) as f32;
        let bos = meta_get(&kv, "tokenizer.ggml.bos_token_id")
            .and_then(|m| m.as_i64())
            .unwrap_or(128000) as u32;
        let eos = meta_get(&kv, "tokenizer.ggml.eos_token_id")
            .and_then(|m| m.as_i64())
            .unwrap_or(128001) as u32;
        let idx_of: HashMap<String, usize> = seeded
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        let mat_names: Vec<String> = (0..layers_n)
            .flat_map(|l| {
                [
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_output",
                    "ffn_gate",
                    "ffn_up",
                    "ffn_down",
                ]
                .iter()
                .map(move |n| format!("blk.{l}.{n}.weight"))
            })
            .collect();
        let mat_lens: Vec<usize> = mat_names
            .iter()
            .map(|n| seeded.tensors[idx_of[n]].numel() / 4)
            .collect();
        let header_len = 8 + mat_names.len() * 4;
        let emb_len = vocab * hidden * 2;
        let expected = (header_len + emb_len + mat_lens.iter().sum::<usize>()) as u64;
        let cache_ok = std::fs::metadata(cache_path)
            .map(|m| m.len() == expected)
            .unwrap_or(false);
        let scales: Vec<f32>;
        if cache_ok {
            let f = std::fs::File::open(cache_path).map_err(|e| e.to_string())?;
            let mut hdr = vec![0u8; header_len];
            f.read_exact_at(&mut hdr, 0).map_err(|e| e.to_string())?;
            if &hdr[..8] != b"KEIMBN1\0" {
                return Err("bitnet cache: bad magic (delete cache)".into());
            }
            scales = hdr[8..]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            eprintln!("bitnet cache hit: {cache_path} ({expected} bytes)");
        } else {
            eprintln!("building bitnet cache {cache_path} ({expected} bytes)...");
            let dense = |name: &str| -> Result<Vec<u8>, String> {
                let idx = *idx_of.get(name).ok_or_else(|| format!("missing {name}"))?;
                match decode_seeded_tensor(path, idx)? {
                    SeededTensor::Dense(b) => Ok(b),
                    _ => Err(format!("{name}: expected dense")),
                }
            };
            // Decode mats first (scales for header), streaming each
            // packed tensor to a temp body file to bound RAM.
            let body_path = format!("{cache_path}.body");
            let mut body = std::io::BufWriter::new(
                std::fs::File::create(&body_path).map_err(|e| e.to_string())?,
            );
            let mut sc = Vec::with_capacity(mat_names.len());
            for name in &mat_names {
                let idx = idx_of[name];
                match decode_seeded_tensor(path, idx)? {
                    SeededTensor::Native {
                        codes, i2_scale, ..
                    } => {
                        let packed = encode_blocks(36, &codes, &[], None)?;
                        body.write_all(&packed).map_err(|e| e.to_string())?;
                        sc.push(i2_scale.ok_or("I2_S scale missing")?);
                    }
                    _ => return Err(format!("{name}: expected native")),
                }
            }
            body.flush().map_err(|e| e.to_string())?;
            drop(body);
            let emb_bytes = dense("token_embd.weight")?;
            if emb_bytes.len() != emb_len {
                return Err("embedding size mismatch".into());
            }
            let mut out = std::io::BufWriter::new(
                std::fs::File::create(cache_path).map_err(|e| e.to_string())?,
            );
            out.write_all(b"KEIMBN1\0").map_err(|e| e.to_string())?;
            for s in &sc {
                out.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            out.write_all(&emb_bytes).map_err(|e| e.to_string())?;
            drop(emb_bytes);
            let mut body = std::fs::File::open(&body_path).map_err(|e| e.to_string())?;
            std::io::copy(&mut body, &mut out).map_err(|e| e.to_string())?;
            out.flush().map_err(|e| e.to_string())?;
            drop(out);
            let _ = std::fs::remove_file(&body_path);
            scales = sc;
            eprintln!("bitnet cache built");
        }
        let file = std::sync::Arc::new(std::fs::File::open(cache_path).map_err(|e| e.to_string())?);
        let norm = |name: &str| -> Result<Vec<f32>, String> {
            let idx = *idx_of.get(name).ok_or_else(|| format!("missing {name}"))?;
            match decode_seeded_tensor(path, idx)? {
                SeededTensor::Dense(bytes) => Ok(bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()),
                _ => Err(format!("{name}: expected dense")),
            }
        };
        let mut offset = (header_len + emb_len) as u64;
        let mut mat_iter = mat_lens.iter().zip(scales.iter()).map(|(&len, &scale)| {
            let m = Mat::File(file.clone(), offset, len, scale);
            offset += len as u64;
            m
        });
        let mut layers = Vec::with_capacity(layers_n);
        for l in 0..layers_n {
            let p = format!("blk.{l}");
            layers.push(Layer {
                attn_norm: norm(&format!("{p}.attn_norm.weight"))?,
                attn_sub_norm: norm(&format!("{p}.attn_sub_norm.weight"))?,
                ffn_norm: norm(&format!("{p}.ffn_norm.weight"))?,
                ffn_sub_norm: norm(&format!("{p}.ffn_sub_norm.weight"))?,
                q: mat_iter.next().unwrap(),
                k: mat_iter.next().unwrap(),
                v: mat_iter.next().unwrap(),
                o: mat_iter.next().unwrap(),
                gate: mat_iter.next().unwrap(),
                up: mat_iter.next().unwrap(),
                down: mat_iter.next().unwrap(),
            });
        }
        Ok((
            BitNet {
                hidden,
                layers_n,
                heads,
                kv_heads,
                ff,
                vocab,
                eps,
                rope_base,
                emb: Emb::File(file, header_len as u64),
                layers,
                output_norm: norm("output_norm.weight")?,
                f16_table: (0..65536).map(|i| f16_to_f32(i as u16)).collect(),
                bos,
                eos,
            },
            kv,
        ))
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (ms + self.eps).sqrt();
        x.iter().zip(w.iter()).map(|(v, wi)| v * inv * wi).collect()
    }

    /// Ternary matvec: y = scale * W x, W codes in I2_S packing.
    fn matvec_i2s(&self, w: &Mat, rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let (bytes_cow, scale) = w.bytes_scale();
        let bytes: &[u8] = &bytes_cow;
        let row_bytes = cols / 4;
        let mut y = vec![0f32; rows];
        let nthreads = 4usize.min(rows.max(1));
        let chunk = rows.div_ceil(nthreads);
        std::thread::scope(|scope| {
            for (ci, ychunk) in y.chunks_mut(chunk).enumerate() {
                let bytes = bytes;
                scope.spawn(move || {
                    for (ri, out) in ychunk.iter_mut().enumerate() {
                        let r = ci * chunk + ri;
                        let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                        let mut acc = 0f32;
                        for (bi, blk) in row.chunks_exact(32).enumerate() {
                            let xb = &x[bi * 128..bi * 128 + 128];
                            for pos in 0..32 {
                                let b = blk[pos];
                                acc += ((b >> 6) & 3) as f32 * xb[pos]
                                    + ((b >> 4) & 3) as f32 * xb[32 + pos]
                                    + ((b >> 2) & 3) as f32 * xb[64 + pos]
                                    + (b & 3) as f32 * xb[96 + pos]
                                    - (xb[pos] + xb[32 + pos] + xb[64 + pos] + xb[96 + pos]);
                            }
                        }
                        *out = acc * scale;
                    }
                });
            }
        });
        y
    }

    fn emb_row(&self, token: u32) -> Vec<u16> {
        match &self.emb {
            Emb::Ram(emb) => {
                emb[token as usize * self.hidden..(token as usize + 1) * self.hidden].to_vec()
            }
            Emb::File(f, base) => {
                use std::os::unix::fs::FileExt;
                let mut buf = vec![0u8; self.hidden * 2];
                f.read_exact_at(&mut buf, base + token as u64 * self.hidden as u64 * 2)
                    .expect("emb pread");
                bytes_to_u16(buf)
            }
        }
    }

    fn head_logits(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; self.vocab];
        // Stream embedding in row chunks (file-backed) or slice it
        // (RAM); parallel over rows within each chunk.
        let rows_per_chunk = 8192usize;
        let mut row0 = 0usize;
        while row0 < self.vocab {
            let rows = rows_per_chunk.min(self.vocab - row0);
            let chunk_emb: Vec<u16> = match &self.emb {
                Emb::Ram(emb) => emb[row0 * self.hidden..(row0 + rows) * self.hidden].to_vec(),
                Emb::File(f, base) => {
                    use std::os::unix::fs::FileExt;
                    let mut buf = vec![0u8; rows * self.hidden * 2];
                    f.read_exact_at(&mut buf, base + row0 as u64 * self.hidden as u64 * 2)
                        .expect("emb head pread");
                    bytes_to_u16(buf)
                }
            };
            let table = &self.f16_table;
            let hidden = self.hidden;
            let ychunk = &mut y[row0..row0 + rows];
            let sub = rows.div_ceil(4);
            std::thread::scope(|scope| {
                for (ci, ys) in ychunk.chunks_mut(sub).enumerate() {
                    let chunk_emb = &chunk_emb;
                    scope.spawn(move || {
                        for (ri, out) in ys.iter_mut().enumerate() {
                            let r = ci * sub + ri;
                            let row = &chunk_emb[r * hidden..(r + 1) * hidden];
                            let mut acc = 0f32;
                            for (i, &bits) in row.iter().enumerate() {
                                acc += table[bits as usize] * x[i];
                            }
                            *out = acc;
                        }
                    });
                }
            });
            row0 += rows;
        }
        y
    }

    fn rope(&self, v: &mut [f32], heads: usize, pos: usize) {
        let head_dim = self.hidden / self.heads;
        let half = head_dim / 2;
        for h in 0..heads {
            let base = h * head_dim;
            for i in 0..half {
                let freq = 1.0 / self.rope_base.powf(2.0 * i as f32 / head_dim as f32);
                let ang = pos as f32 * freq;
                let (s, c) = ang.sin_cos();
                let (a, b) = (v[base + i], v[base + i + half]);
                v[base + i] = a * c - b * s;
                v[base + i + half] = a * s + b * c;
            }
        }
    }

    /// One forward step; kv cache: per layer (keys, values) each
    /// [seq][kv_heads*head_dim]. Returns logits.
    pub fn forward(&self, token: u32, pos: usize, kv: &mut Vec<(Vec<f32>, Vec<f32>)>) -> Vec<f32> {
        let head_dim = self.hidden / self.heads;
        let kv_dim = self.kv_heads * head_dim;
        let mut x: Vec<f32> = self
            .emb_row(token)
            .iter()
            .map(|&b| self.f16_table[b as usize])
            .collect();
        for (li, layer) in self.layers.iter().enumerate() {
            // attention
            let h = self.rmsnorm(&x, &layer.attn_norm);
            let mut q = self.matvec_i2s(&layer.q, self.hidden, self.hidden, &h);
            let mut k = self.matvec_i2s(&layer.k, kv_dim, self.hidden, &h);
            let v = self.matvec_i2s(&layer.v, kv_dim, self.hidden, &h);
            self.rope(&mut q, self.heads, pos);
            self.rope(&mut k, self.kv_heads, pos);
            kv[li].0.extend_from_slice(&k);
            kv[li].1.extend_from_slice(&v);
            let seq = pos + 1;
            let group = self.heads / self.kv_heads;
            let mut attn = vec![0f32; self.hidden];
            for head in 0..self.heads {
                let kv_head = head / group;
                let qh = &q[head * head_dim..(head + 1) * head_dim];
                let mut scores = vec![0f32; seq];
                for s in 0..seq {
                    let kh = &kv[li].0
                        [s * kv_dim + kv_head * head_dim..s * kv_dim + (kv_head + 1) * head_dim];
                    scores[s] = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>()
                        / (head_dim as f32).sqrt();
                }
                let max = scores.iter().cloned().fold(f32::MIN, f32::max);
                let mut sum = 0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for s in scores.iter_mut() {
                    *s /= sum;
                }
                for s in 0..seq {
                    let vh = &kv[li].1
                        [s * kv_dim + kv_head * head_dim..s * kv_dim + (kv_head + 1) * head_dim];
                    for d in 0..head_dim {
                        attn[head * head_dim + d] += scores[s] * vh[d];
                    }
                }
            }
            let attn = self.rmsnorm(&attn, &layer.attn_sub_norm);
            let o = self.matvec_i2s(&layer.o, self.hidden, self.hidden, &attn);
            for i in 0..self.hidden {
                x[i] += o[i];
            }
            // FFN ReLU^2 gated
            let h = self.rmsnorm(&x, &layer.ffn_norm);
            let gate = self.matvec_i2s(&layer.gate, self.ff, self.hidden, &h);
            let up = self.matvec_i2s(&layer.up, self.ff, self.hidden, &h);
            let mut act: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(g, u)| {
                    let r = g.max(0.0);
                    r * r * u
                })
                .collect();
            act = self.rmsnorm(&act, &layer.ffn_sub_norm);
            let down = self.matvec_i2s(&layer.down, self.hidden, self.ff, &act);
            for i in 0..self.hidden {
                x[i] += down[i];
            }
        }
        let x = self.rmsnorm(&x, &self.output_norm);
        self.head_logits(&x)
    }

    /// Greedy generation. Returns (generated ids, seconds, peak rss kib).
    pub fn generate(&self, prompt_ids: &[u32], n: usize) -> (Vec<u32>, f64, u64) {
        let start = std::time::Instant::now();
        let mut kv: Vec<(Vec<f32>, Vec<f32>)> = (0..self.layers_n)
            .map(|_| (Vec::new(), Vec::new()))
            .collect();
        let mut logits = Vec::new();
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            logits = self.forward(tok, pos, &mut kv);
        }
        let mut out = Vec::new();
        let mut pos = prompt_ids.len();
        for _ in 0..n {
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap_or(self.eos);
            out.push(next);
            if next == self.eos || next == 128009 {
                break;
            }
            logits = self.forward(next, pos, &mut kv);
            pos += 1;
        }
        (out, start.elapsed().as_secs_f64(), peak_rss_kib())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bpe_roundtrip_synthetic() {
        let g_kv = vec![
            (
                "tokenizer.ggml.tokens".to_string(),
                crate::native_export::Meta::Arr(
                    8,
                    vec![
                        "H", "e", "l", "o", "Ġ", "He", "ll", "Ġw", "w", "r", "d", "Hell", "Hello",
                        "Ġwor", "Ġworld", "Ġwo", "Ġworl",
                    ]
                    .into_iter()
                    .map(|s| crate::native_export::Meta::Str(s.to_string()))
                    .collect(),
                ),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                crate::native_export::Meta::Arr(
                    8,
                    vec![
                        "H e", "l l", "He ll", "Hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l",
                        "Ġworl d",
                    ]
                    .into_iter()
                    .map(|s| crate::native_export::Meta::Str(s.to_string()))
                    .collect(),
                ),
            ),
        ];
        let g = Gguf {
            path: String::new(),
            file_bytes: 0,
            metadata_raw: Vec::new(),
            kv: g_kv,
            tensors: Vec::new(),
            data_start: 0,
        };
        let bpe = Bpe::from_gguf(&g).unwrap();
        let ids = bpe.encode("Hello world").unwrap();
        assert_eq!(bpe.decode(&ids), "Hello world");
        assert_eq!(ids.len(), 2);
    }
}
