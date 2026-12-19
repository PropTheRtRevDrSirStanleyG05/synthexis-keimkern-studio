//! Seedified-teacher training pipeline: a seedified library model trains
//! the KeimKern core by distillation.
//!
//! Route chosen: minimal native inference for the small Llama-architecture
//! models already in the seedified library, NOT an external engine.
//! Rationale: (1) no llama.cpp/ollama/torch on the host and building an
//! external engine is a large unpinned dependency for a GUI-first app;
//! (2) the library's small teachers (SmolLM/SmolLM2/Granite-Nano class)
//! share the Llama block (RMSNorm + RoPE GQA + SwiGLU), so one small
//! verified runner covers them and scales to larger Llama-arch teachers
//! (Ornith/Qwen-class GGUF tensor naming included) as RAM allows;
//! (3) reconstruction quality is then measured on exactly the weights
//! seedify produced, with no format-conversion confound.
//!
//! What .keimseed carries: tensor names/shapes + seed/coefficient payload
//! ONLY. No architecture config, tokenizer, or chat template. Those live
//! in a teacher sidecar directory beside the library:
//!   <library>/teachers/<name>/teacher.json   (this module's format)
//!   <library>/teachers/<name>/config.json    (HF config, copied at fetch)
//!   <library>/teachers/<name>/tokenizer.json (HF tokenizer, ditto)
//! Sidecar fields are additive; the parallel library agent's manifest.jsonl
//! is not modified by this module.
//!
//! Teacher vocab != student BPE vocab, so top-k soft targets are captured
//! as (piece-string, prob) and mapped into the student vocab only where a
//! teacher piece is exactly one student token; coverage is reported.
//! Answer-token CE is the primary distillation signal.

use crate::keimkern::*;
use crate::seedify::{open_seed_file, peak_rss_kib, reconstruct_seed_file, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

// ------------------------------------------------------------------ sidecar
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherSidecar {
    pub name: String,
    /// Path to the .keimseed, relative to the sidecar dir or absolute.
    pub seed_file: String,
    pub source_repo: String,
    /// Architecture family the native runner must implement ("llama").
    pub arch: String,
    pub config_path: String,
    pub tokenizer_path: String,
    /// "chatml" (<|im_start|>role\n...<|im_end|>) or "raw".
    pub chat_template: String,
    pub system_prompt: String,
    pub eos_id: usize,
    pub license: String,
}

impl TeacherSidecar {
    pub fn load(dir: &str) -> Result<(Self, String), String> {
        let path = format!("{dir}/teacher.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
        let sc: TeacherSidecar =
            serde_json::from_str(&text).map_err(|e| format!("parse {path}: {e}"))?;
        Ok((sc, dir.to_string()))
    }
    fn resolve(&self, dir: &str, p: &str) -> String {
        if p.starts_with('/') {
            p.to_string()
        } else {
            format!("{dir}/{p}")
        }
    }
}

// ------------------------------------------------------- byte-level BPE tok
fn byte_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = ((b'!')..=(b'~')).collect();
    bs.extend(0xa1..=0xac);
    bs.extend(0xae..=0xff);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut fwd = ['\0'; 256];
    let mut rev = HashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(*c).unwrap();
        fwd[*b as usize] = ch;
        rev.insert(ch, *b);
    }
    (fwd, rev)
}

pub struct TeacherTokenizer {
    vocab: HashMap<String, usize>,
    id_piece: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    added: Vec<(String, usize)>, // longest first
    byte_fwd: [char; 256],
    byte_rev: HashMap<char, u8>,
}

impl TeacherTokenizer {
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("parse {path}: {e}"))?;
        let model = &v["model"];
        if model["type"].as_str() != Some("BPE") {
            return Err(format!(
                "teacher tokenizer: unsupported model type {:?}",
                model["type"]
            ));
        }
        let mut vocab = HashMap::new();
        let mut id_piece: Vec<String> = Vec::new();
        for (piece, id) in model["vocab"].as_object().ok_or("tokenizer: no vocab")? {
            let id = id.as_u64().ok_or("tokenizer: bad id")? as usize;
            vocab.insert(piece.clone(), id);
            if id >= id_piece.len() {
                id_piece.resize(id + 1, String::new());
            }
            id_piece[id] = piece.clone();
        }
        let mut ranks = HashMap::new();
        for (i, m) in model["merges"]
            .as_array()
            .ok_or("tokenizer: no merges")?
            .iter()
            .enumerate()
        {
            // merges are "A B" strings (older) or ["A","B"] pairs (newer).
            let (a, b) = if let Some(s) = m.as_str() {
                let mut it = s.splitn(2, ' ');
                (
                    it.next().unwrap_or("").to_string(),
                    it.next().unwrap_or("").to_string(),
                )
            } else if let Some(arr) = m.as_array() {
                (
                    arr[0].as_str().unwrap_or("").to_string(),
                    arr[1].as_str().unwrap_or("").to_string(),
                )
            } else {
                continue;
            };
            ranks.insert((a, b), i);
        }
        let mut added: Vec<(String, usize)> = Vec::new();
        if let Some(arr) = v["added_tokens"].as_array() {
            for a in arr {
                if let (Some(c), Some(id)) = (a["content"].as_str(), a["id"].as_u64()) {
                    added.push((c.to_string(), id as usize));
                    if (id as usize) >= id_piece.len() {
                        id_piece.resize(id as usize + 1, String::new());
                    }
                    if id_piece[id as usize].is_empty() {
                        id_piece[id as usize] = c.to_string();
                    }
                }
            }
        }
        added.sort_by_key(|(c, _)| std::cmp::Reverse(c.len()));
        let (byte_fwd, byte_rev) = byte_unicode();
        Ok(Self {
            vocab,
            id_piece,
            ranks,
            added,
            byte_fwd,
            byte_rev,
        })
    }

    fn pretokenize(&self, text: &str) -> Vec<String> {
        // Approximation of GPT-2 byte-level pretokenizer + individual digits
        // (SmolLM2 tokenizer.json: Sequence[Digits(individual), ByteLevel]).
        let chars: Vec<char> = text.chars().collect();
        let mut pieces = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c.is_ascii_digit() {
                pieces.push(c.to_string());
                i += 1;
            } else if c == ' ' && i + 1 < chars.len() && chars[i + 1].is_alphabetic() {
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_alphabetic() {
                    j += 1;
                }
                pieces.push(chars[i..j].iter().collect());
                i = j;
            } else if c.is_alphabetic() {
                let mut j = i;
                while j < chars.len() && chars[j].is_alphabetic() {
                    j += 1;
                }
                pieces.push(chars[i..j].iter().collect());
                i = j;
            } else if c == ' ' && i + 1 < chars.len() && !chars[i + 1].is_whitespace() {
                pieces.push(chars[i..i + 2].iter().collect());
                i += 2;
            } else if c.is_whitespace() {
                let mut j = i;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                // Keep trailing space attached to next word when possible:
                // GPT-2 pattern leaves last space for the next piece.
                let end = if j < chars.len() && j - i > 1 {
                    j - 1
                } else {
                    j
                };
                pieces.push(chars[i..end].iter().collect());
                i = end;
            } else {
                let mut j = i;
                while j < chars.len() && !chars[j].is_alphanumeric() && !chars[j].is_whitespace() {
                    j += 1;
                }
                pieces.push(chars[i..j].iter().collect());
                i = j;
            }
        }
        pieces.into_iter().filter(|p| !p.is_empty()).collect()
    }

    fn bpe(&self, piece: &str, out: &mut Vec<usize>) {
        let mut word: Vec<String> = piece
            .bytes()
            .map(|b| self.byte_fwd[b as usize].to_string())
            .collect();
        if word.is_empty() {
            return;
        }
        loop {
            if word.len() < 2 {
                break;
            }
            let mut best: Option<(usize, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.ranks.get(&(word[i].clone(), word[i + 1].clone())) {
                    if best.map(|(br, _)| r < br).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", word[i], word[i + 1]);
            word.splice(i..i + 2, [merged]);
        }
        for w in word {
            if let Some(&id) = self.vocab.get(&w) {
                out.push(id);
            } else {
                for ch in w.chars() {
                    if let Some(&id) = self.vocab.get(&ch.to_string()) {
                        out.push(id);
                    }
                }
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Earliest added/special token occurrence wins.
            let mut hit: Option<(usize, usize, usize)> = None; // (byte idx, len, id)
            for (content, id) in &self.added {
                if let Some(pos) = rest.find(content.as_str()) {
                    if hit
                        .map(|(p, l, _)| pos < p || (pos == p && content.len() > l))
                        .unwrap_or(true)
                    {
                        hit = Some((pos, content.len(), *id));
                    }
                }
            }
            match hit {
                Some((0, len, id)) => {
                    out.push(id);
                    rest = &rest[len..];
                }
                Some((pos, _, _)) => {
                    for piece in self.pretokenize(&rest[..pos]) {
                        self.bpe(&piece, &mut out);
                    }
                    rest = &rest[pos..];
                }
                None => {
                    for piece in self.pretokenize(rest) {
                        self.bpe(&piece, &mut out);
                    }
                    break;
                }
            }
        }
        out
    }

    pub fn decode_piece(&self, id: usize) -> String {
        let Some(piece) = self.id_piece.get(id) else {
            return String::new();
        };
        if self.added.iter().any(|(_, aid)| *aid == id) {
            return piece.clone();
        }
        let bytes: Vec<u8> = piece
            .chars()
            .filter_map(|c| self.byte_rev.get(&c).copied())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&id| self.decode_piece(id)).collect()
    }
}

// ------------------------------------------------------------ llama runner
#[derive(Clone, Debug)]
pub struct LlamaConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub eos_id: usize,
}

impl LlamaConfig {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let g = |k: &str| v[k].as_u64().ok_or_else(|| format!("config: missing {k}"));
        let hidden = g("hidden_size")? as usize;
        let heads = g("num_attention_heads")? as usize;
        Ok(Self {
            hidden,
            layers: g("num_hidden_layers")? as usize,
            heads,
            kv_heads: v["num_key_value_heads"].as_u64().unwrap_or(heads as u64) as usize,
            head_dim: v["head_dim"]
                .as_u64()
                .map(|d| d as usize)
                .unwrap_or(hidden / heads),
            intermediate: g("intermediate_size")? as usize,
            vocab: g("vocab_size")? as usize,
            rope_theta: v["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
            rms_eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            eos_id: v["eos_token_id"].as_u64().unwrap_or(2) as usize,
        })
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

pub struct LlamaTeacher {
    pub cfg: LlamaConfig,
    pub tok: TeacherTokenizer,
    embd: Vec<f32>, // [vocab, hidden], tied head
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    pub weights: usize,
    pub load_seconds: f64,
    interleaved_rope: bool,
}

fn take(map: &mut HashMap<String, Tensor>, names: &[String]) -> Result<Vec<f32>, String> {
    for n in names {
        if let Some(t) = map.remove(n) {
            return Ok(t.data);
        }
    }
    Err(format!("teacher: missing tensor, tried {names:?}"))
}

impl LlamaTeacher {
    /// Load from a .keimseed + sidecar dir (config.json + tokenizer.json).
    pub fn load(sidecar_dir: &str) -> Result<(Self, TeacherSidecar), String> {
        let (sc, dir) = TeacherSidecar::load(sidecar_dir)?;
        if sc.arch != "llama" {
            return Err(format!(
                "teacher: native runner supports arch=llama, sidecar says {}",
                sc.arch
            ));
        }
        let start = Instant::now();
        let cfg_text = std::fs::read_to_string(sc.resolve(&dir, &sc.config_path))
            .map_err(|e| format!("config: {e}"))?;
        let cfg = LlamaConfig::from_json(&cfg_text)?;
        let tok = TeacherTokenizer::load(&sc.resolve(&dir, &sc.tokenizer_path))?;
        let seed_path = sc.resolve(&dir, &sc.seed_file);
        // .keimseed = reconstructed seedified weights (the product path).
        // A raw .safetensors/.gguf path is also accepted for A/B diagnosis
        // of reconstruction damage vs runner bugs.
        let tensors = if seed_path.ends_with(".keimseed") {
            let seed = open_seed_file(&seed_path)?;
            reconstruct_seed_file(&seed)?
        } else {
            crate::seedify::parse_model_file(&seed_path)?
        };
        let weights: usize = tensors.iter().map(|t| t.data.len()).sum();
        let mut map: HashMap<String, Tensor> =
            tensors.into_iter().map(|t| (t.name.clone(), t)).collect();
        let interleaved_rope = map.contains_key("blk.0.attn_q.weight");
        let embd = take(
            &mut map,
            &[
                "token_embd.weight".into(),
                "model.embed_tokens.weight".into(),
                "embed_tokens.weight".into(),
            ],
        )?;
        if embd.len() != cfg.vocab * cfg.hidden {
            return Err(format!(
                "teacher: embedding {} != vocab {} x hidden {}",
                embd.len(),
                cfg.vocab,
                cfg.hidden
            ));
        }
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let g = |suffix: &str| vec![format!("blk.{l}.{suffix}")];
            let h = |suffix: &str| {
                vec![
                    format!("model.layers.{l}.{suffix}"),
                    format!("layers.{l}.{suffix}"),
                ]
            };
            let both = |gg: &str, hh: &str| {
                let mut v = g(gg);
                v.extend(h(hh));
                v
            };
            layers.push(Layer {
                attn_norm: take(
                    &mut map,
                    &both("attn_norm.weight", "input_layernorm.weight"),
                )?,
                wq: take(&mut map, &both("attn_q.weight", "self_attn.q_proj.weight"))?,
                wk: take(&mut map, &both("attn_k.weight", "self_attn.k_proj.weight"))?,
                wv: take(&mut map, &both("attn_v.weight", "self_attn.v_proj.weight"))?,
                wo: take(
                    &mut map,
                    &both("attn_output.weight", "self_attn.o_proj.weight"),
                )?,
                ffn_norm: take(
                    &mut map,
                    &both("ffn_norm.weight", "post_attention_layernorm.weight"),
                )?,
                w_gate: take(&mut map, &both("ffn_gate.weight", "mlp.gate_proj.weight"))?,
                w_up: take(&mut map, &both("ffn_up.weight", "mlp.up_proj.weight"))?,
                w_down: take(&mut map, &both("ffn_down.weight", "mlp.down_proj.weight"))?,
            });
        }
        let final_norm = take(
            &mut map,
            &[
                "output_norm.weight".into(),
                "model.norm.weight".into(),
                "norm.weight".into(),
            ],
        )?;
        // Tied embeddings assumed when no separate output head (SmolLM2);
        // a separate output.weight, if present and same shape, replaces it.
        let embd = match map
            .remove("output.weight")
            .or_else(|| map.remove("lm_head.weight"))
        {
            Some(t) if t.data.len() == embd.len() => {
                // NOTE: separate head would need separate storage; for tied
                // models this tensor is absent. If present we keep embd for
                // input and stash head by swapping only if shapes match and
                // caller accepts approximation — refuse instead.
                return Err(
                    "teacher: separate lm_head not yet supported (tied-embedding models only)"
                        .into(),
                );
            }
            _ => embd,
        };
        Ok((
            Self {
                cfg,
                tok,
                embd,
                layers,
                final_norm,
                weights,
                load_seconds: start.elapsed().as_secs_f64(),
                interleaved_rope,
            },
            sc,
        ))
    }

    fn dot(row: &[f32], x: &[f32]) -> f32 {
        // 8-lane accumulation so the compiler can vectorize (FP sum order
        // differs from naive; inference-only, documented).
        let mut acc = [0.0f32; 8];
        let mut i = 0;
        while i + 8 <= row.len() {
            for l in 0..8 {
                acc[l] += row[i + l] * x[i + l];
            }
            i += 8;
        }
        let mut s: f32 = acc.iter().sum();
        while i < row.len() {
            s += row[i] * x[i];
            i += 1;
        }
        s
    }

    fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        // Thread spawn per matvec only pays off on the big matrices
        // (embedding head, FFN); attention projections stay single-thread.
        let threads = if rows * cols >= 2_000_000 { 4 } else { 1 };
        if threads == 1 {
            for r in 0..rows {
                out[r] = Self::dot(&w[r * cols..(r + 1) * cols], x);
            }
            return out;
        }
        let chunk = (rows + threads - 1) / threads;
        std::thread::scope(|scope| {
            for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let start_row = ci * chunk;
                scope.spawn(move || {
                    for (i, o) in out_chunk.iter_mut().enumerate() {
                        let r = start_row + i;
                        *o = Self::dot(&w[r * cols..(r + 1) * cols], x);
                    }
                });
            }
        });
        out
    }

    fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w.iter()).map(|(a, b)| a * inv * b).collect()
    }

    fn rope(vec: &mut [f32], pos: usize, head_dim: usize, theta: f32, interleaved: bool) {
        // GGUF-sourced weights (blk.* names): llama.cpp conversion permutes
        // q/k rows, so RoPE pairs are adjacent (interleaved). HF-named
        // weights use rotate_half pairing (i, i+head_dim/2).
        for h in 0..vec.len() / head_dim {
            let base = h * head_dim;
            for i in 0..head_dim / 2 {
                let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
                let ang = pos as f32 * freq;
                let (s, c) = ang.sin_cos();
                let (ia, ib) = if interleaved {
                    (base + 2 * i, base + 2 * i + 1)
                } else {
                    (base + i, base + i + head_dim / 2)
                };
                let a = vec[ia];
                let b = vec[ib];
                vec[ia] = a * c - b * s;
                vec[ib] = b * c + a * s;
            }
        }
    }

    /// Greedy generation. Returns (text, per-token top-k (piece, prob),
    /// generated token count, seconds). KV cache is per-call.
    pub fn generate(
        &self,
        prompt_ids: &[usize],
        max_new: usize,
        eos_id: usize,
        topk: usize,
    ) -> (String, Vec<Vec<(String, f32)>>, usize, f64) {
        let start = Instant::now();
        let cfg = &self.cfg;
        let mut k_cache: Vec<Vec<f32>> = vec![Vec::new(); cfg.layers];
        let mut v_cache: Vec<Vec<f32>> = vec![Vec::new(); cfg.layers];
        let mut ids: Vec<usize> = prompt_ids.to_vec();
        let mut out_ids: Vec<usize> = Vec::new();
        let mut topks: Vec<Vec<(String, f32)>> = Vec::new();
        let total = prompt_ids.len() + max_new;
        for pos in 0..total {
            let token = ids[pos];
            let mut x: Vec<f32> = self.embd[token * cfg.hidden..(token + 1) * cfg.hidden].to_vec();
            for (l, layer) in self.layers.iter().enumerate() {
                let h = Self::rms_norm(&x, &layer.attn_norm, cfg.rms_eps);
                let mut q = Self::matvec(&layer.wq, &h, cfg.heads * cfg.head_dim, cfg.hidden);
                let mut k = Self::matvec(&layer.wk, &h, cfg.kv_heads * cfg.head_dim, cfg.hidden);
                let v = Self::matvec(&layer.wv, &h, cfg.kv_heads * cfg.head_dim, cfg.hidden);
                Self::rope(
                    &mut q,
                    pos,
                    cfg.head_dim,
                    cfg.rope_theta,
                    self.interleaved_rope,
                );
                Self::rope(
                    &mut k,
                    pos,
                    cfg.head_dim,
                    cfg.rope_theta,
                    self.interleaved_rope,
                );
                k_cache[l].extend_from_slice(&k);
                v_cache[l].extend_from_slice(&v);
                let group = cfg.heads / cfg.kv_heads;
                let mut attn = vec![0.0f32; cfg.heads * cfg.head_dim];
                for head in 0..cfg.heads {
                    let kv_head = head / group;
                    let mut scores = Vec::with_capacity(pos + 1);
                    for t in 0..=pos {
                        let kk = &k_cache[l][(t * cfg.kv_heads + kv_head) * cfg.head_dim
                            ..(t * cfg.kv_heads + kv_head + 1) * cfg.head_dim];
                        let s: f32 = q[head * cfg.head_dim..(head + 1) * cfg.head_dim]
                            .iter()
                            .zip(kk.iter())
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            / (cfg.head_dim as f32).sqrt();
                        scores.push(s);
                    }
                    let max = scores.iter().cloned().fold(f32::MIN, f32::max);
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - max).exp();
                        sum += *s;
                    }
                    for t in 0..=pos {
                        let wgt = scores[t] / sum;
                        let vv = &v_cache[l][(t * cfg.kv_heads + kv_head) * cfg.head_dim
                            ..(t * cfg.kv_heads + kv_head + 1) * cfg.head_dim];
                        for d in 0..cfg.head_dim {
                            attn[head * cfg.head_dim + d] += wgt * vv[d];
                        }
                    }
                }
                let o = Self::matvec(&layer.wo, &attn, cfg.hidden, cfg.heads * cfg.head_dim);
                for i in 0..cfg.hidden {
                    x[i] += o[i];
                }
                let h2 = Self::rms_norm(&x, &layer.ffn_norm, cfg.rms_eps);
                let gate = Self::matvec(&layer.w_gate, &h2, cfg.intermediate, cfg.hidden);
                let up = Self::matvec(&layer.w_up, &h2, cfg.intermediate, cfg.hidden);
                let act: Vec<f32> = gate
                    .iter()
                    .zip(up.iter())
                    .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let down = Self::matvec(&layer.w_down, &act, cfg.hidden, cfg.intermediate);
                for i in 0..cfg.hidden {
                    x[i] += down[i];
                }
            }
            if pos + 1 < prompt_ids.len() {
                continue;
            }
            let h = Self::rms_norm(&x, &self.final_norm, cfg.rms_eps);
            let logits = Self::matvec(&self.embd, &h, cfg.vocab, cfg.hidden);
            let max = logits.iter().cloned().fold(f32::MIN, f32::max);
            let sum: f64 = logits.iter().map(|v| (*v - max).exp() as f64).sum();
            // Top-k by insertion (k<=8); full vocab sort per token is waste.
            let k_want = topk.max(1).min(cfg.vocab);
            let mut idx: Vec<usize> = Vec::with_capacity(k_want);
            for i in 0..cfg.vocab {
                if idx.len() < k_want {
                    let p = idx
                        .iter()
                        .position(|&j| logits[i] > logits[j])
                        .unwrap_or(idx.len());
                    idx.insert(p, i);
                } else if logits[i] > logits[*idx.last().unwrap()] {
                    idx.pop();
                    let p = idx
                        .iter()
                        .position(|&j| logits[i] > logits[j])
                        .unwrap_or(idx.len());
                    idx.insert(p, i);
                }
            }
            let next = idx[0];
            if topk > 0 {
                topks.push(
                    idx[..topk.min(cfg.vocab)]
                        .iter()
                        .map(|&i| {
                            (
                                self.tok.decode_piece(i),
                                ((logits[i] - max).exp() as f64 / sum) as f32,
                            )
                        })
                        .collect(),
                );
            }
            if next == eos_id {
                break;
            }
            out_ids.push(next);
            ids.push(next);
            if out_ids.len() >= max_new {
                break;
            }
        }
        (
            self.tok.decode(&out_ids),
            topks,
            out_ids.len(),
            start.elapsed().as_secs_f64(),
        )
    }

    pub fn chat_prompt(&self, sc: &TeacherSidecar, user: &str) -> Vec<usize> {
        let text = if sc.chat_template == "chatml" {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                sc.system_prompt, user
            )
        } else {
            user.to_string()
        };
        self.tok.encode(&text)
    }
}

// ------------------------------------------------------------- records/io
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherRecord {
    pub prompt: String,
    pub answer: String,
    /// Per generated token: top-k (piece, prob) in teacher vocab.
    #[serde(default)]
    pub topk: Vec<Vec<(String, f32)>>,
    #[serde(default)]
    pub teacher: String,
}

pub fn write_teacher_jsonl(path: &str, records: &[TeacherRecord]) -> Result<(), String> {
    let mut s = String::new();
    for r in records {
        s.push_str(&serde_json::to_string(r).map_err(|e| e.to_string())?);
        s.push('\n');
    }
    std::fs::write(path, s).map_err(|e| format!("write {path}: {e}"))
}

pub fn read_teacher_jsonl(path: &str) -> Result<Vec<TeacherRecord>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        out.push(serde_json::from_str(line).map_err(|e| format!("teacher jsonl: {e}"))?);
    }
    Ok(out)
}

pub const GENERAL_PROMPTS: &[&str] = &[
    "What is the capital of France?",
    "Explain photosynthesis in two sentences.",
    "What is 17 + 25?",
    "Write a haiku about autumn leaves.",
    "Who wrote Romeo and Juliet?",
    "What is the boiling point of water at sea level?",
    "Name three primary colors.",
    "How many days are in a leap year?",
    "What does DNA stand for?",
    "Translate 'thank you' into Spanish.",
    "What is the largest planet in our solar system?",
    "Give one tip for staying healthy.",
    "What is the chemical symbol for gold?",
    "How many continents are there on Earth?",
    "What year did humans first land on the Moon?",
    "Write a one-sentence summary of why the sky is blue.",
    "What is 9 times 8?",
    "Name a mammal that can fly.",
    "What is the main function of red blood cells?",
    "Give an example of a renewable energy source.",
    "What is the square root of 144?",
    "Who painted the Mona Lisa?",
    "What gas do plants absorb from the air?",
    "How many sides does a hexagon have?",
    "Write a polite way to ask for help.",
    "What is the freezing point of water in Celsius?",
    "Name the process by which water vapor becomes liquid.",
    "What is the fastest land animal?",
    "Give one difference between a virus and a bacterium.",
    "What is 100 divided by 4?",
    "Write a short greeting for a birthday card.",
    "What organ pumps blood through the body?",
];

fn clean_answer(raw: &str, first_line_only: bool) -> String {
    let mut s = raw.trim().to_string();
    for stop in ["<|im_end|>", "<|im_start|>", "<|endoftext|>"] {
        if let Some(p) = s.find(stop) {
            s.truncate(p);
        }
    }
    let s = s.trim();
    if first_line_only {
        s.lines().next().unwrap_or("").trim().to_string()
    } else {
        s.chars().take(600).collect::<String>().trim().to_string()
    }
}

// ---------------------------------------------------------------- pipeline
#[derive(Clone, Debug)]
pub struct PipelineConfig {
    pub sidecar_dir: String,
    pub out_jsonl: String,
    pub out_checkpoint: String,
    pub n_general: usize,
    pub n_procedural: usize,
    pub max_new_tokens: usize,
    pub steps: usize,
    pub student_vocab: usize,
    /// Reuse an existing teacher JSONL instead of regenerating.
    pub reuse_records: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PipelineReport {
    pub teacher: String,
    pub teacher_weights: usize,
    pub teacher_load_seconds: f64,
    pub records: usize,
    pub heldout_records: usize,
    pub gen_tokens: usize,
    pub gen_seconds: f64,
    pub gen_tok_per_sec: f64,
    pub peak_rss_kib: u64,
    pub topk_student_coverage: f64,
    pub samples: Vec<(String, String)>,
    pub student_heldout_before: f64,
    pub student_heldout_after_distill: f64,
    pub student_heldout_control: f64,
    pub procedural_heldout_after_distill: f64,
    pub procedural_heldout_control: f64,
    pub steps: usize,
    pub checkpoint_bytes: usize,
}

/// End-to-end: seedified teacher generates -> teacher JSONL -> multi-teacher
/// distillation (single real teacher registered; add more sidecars later)
/// vs matched-step no-teacher control trained on procedural pool only.
pub fn run_teacher_pipeline(cfg: &PipelineConfig) -> Result<PipelineReport, String> {
    let (teacher, sc) = LlamaTeacher::load(&cfg.sidecar_dir)?;
    if cfg.reuse_records {
        // Generation skipped; records loaded below from out_jsonl.
        let records = read_teacher_jsonl(&cfg.out_jsonl)?;
        return distill_from_records(cfg, &sc, &teacher, records, 0, 0.0);
    }
    // Prompt set: general + procedural task prompts (answers discarded;
    // teacher's own answer is the target).
    let mut prompts: Vec<(String, bool)> = GENERAL_PROMPTS
        .iter()
        .take(cfg.n_general)
        .map(|p| (p.to_string(), false))
        .collect();
    for t in gen_tasks(cfg.n_procedural, false, 777).iter() {
        prompts.push((t.prompt.trim().to_string(), true));
    }
    let mut records = Vec::new();
    let (mut gen_tokens, mut gen_seconds) = (0usize, 0.0f64);
    for (prompt, first_line) in &prompts {
        let ids = teacher.chat_prompt(&sc, prompt);
        let (text, topk, n, secs) = teacher.generate(&ids, cfg.max_new_tokens, sc.eos_id, 8);
        gen_tokens += n;
        gen_seconds += secs;
        let answer = clean_answer(&text, *first_line);
        if answer.is_empty() {
            continue;
        }
        records.push(TeacherRecord {
            prompt: prompt.clone(),
            answer,
            topk,
            teacher: sc.name.clone(),
        });
    }
    if records.len() < 10 {
        return Err(format!(
            "teacher produced only {} usable records",
            records.len()
        ));
    }
    write_teacher_jsonl(&cfg.out_jsonl, &records)?;
    distill_from_records(cfg, &sc, &teacher, records, gen_tokens, gen_seconds)
}

fn distill_from_records(
    cfg: &PipelineConfig,
    sc: &TeacherSidecar,
    teacher: &LlamaTeacher,
    records: Vec<TeacherRecord>,
    gen_tokens: usize,
    gen_seconds: f64,
) -> Result<PipelineReport, String> {
    let samples: Vec<(String, String)> = records
        .iter()
        .take(5)
        .map(|r| (r.prompt.clone(), r.answer.clone()))
        .collect();

    // Student tokenizer trained on teacher text + procedural text.
    let mut tok_text = String::new();
    for r in &records {
        tok_text.push_str(&format!("{}{}\n", r.prompt, r.answer));
    }
    for t in gen_tasks(2000, false, 111).iter() {
        tok_text.push_str(&format!("{}{}\n", t.prompt, t.answer));
    }
    let tok = train_tokenizer(&tok_text, cfg.student_vocab)?;
    let vocab_map: HashMap<String, usize> = tok
        .vocabulary()
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i))
        .collect();
    // Map teacher top-k pieces into student vocab where exact; coverage =
    // fraction of teacher top-1 pieces that are single student tokens.
    let (mut cov_hit, mut cov_tot) = (0usize, 0usize);
    let to_example = |r: &TeacherRecord| -> (Example, SoftTargets) {
        let task = Task {
            family: "seedified-teacher",
            prompt: r.prompt.clone(),
            answer: r.answer.clone(),
            role: ROLE_CHAT,
        };
        let ex = task.example(&tok);
        (ex, Vec::new())
    };
    let split = records.len() / 5;
    let heldout: Vec<Example> = records[..split].iter().map(|r| to_example(r).0).collect();
    let mut train_records: Vec<(Example, SoftTargets)> = Vec::new();
    for r in &records[split..] {
        let (ex, _) = to_example(r);
        // Soft targets aligned to answer positions: answer tokens start
        // after prompt tokens; teacher top-k is per generated token, which
        // only approximately aligns after cleaning — attach only when the
        // counts match the encoded answer length.
        let prompt_len = tok.encode(&r.prompt).len();
        let answer_len = ex.tokens.len() - prompt_len;
        let mut soft: SoftTargets = Vec::new();
        if r.topk.len() >= answer_len.saturating_sub(1) && answer_len > 1 {
            for (i, tk) in r.topk.iter().take(answer_len - 1).enumerate() {
                if let Some((piece, _)) = tk.first() {
                    cov_tot += 1;
                    if vocab_map.contains_key(piece.trim()) {
                        cov_hit += 1;
                    }
                }
                let mapped: Vec<(usize, f32)> = tk
                    .iter()
                    .filter_map(|(piece, p)| vocab_map.get(piece.trim()).map(|&id| (id, *p)))
                    .collect();
                if !mapped.is_empty() {
                    soft.push((prompt_len + i, mapped));
                }
            }
        }
        train_records.push((ex, soft));
    }
    let coverage = if cov_tot > 0 {
        cov_hit as f64 / cov_tot as f64
    } else {
        0.0
    };

    let mk_student = || {
        let mut c = KeimConfig::default();
        c.vocab = tok.vocabulary().len();
        let mut m = KeimModel::new(c);
        m.tokenizer = Some(tok.clone());
        m
    };
    let proc_held: Vec<Example> = gen_tasks(120, true, 999_999)
        .iter()
        .map(|t| t.example(&tok))
        .collect();

    // Distilled student.
    let mut student = mk_student();
    let (before, _) = eval_loss_fast(&student, &heldout);
    // Mix procedural pool as a second registered teacher: distilling on
    // ~50 teacher records alone destroys procedural skills (measured
    // held-out 12.28 vs 4.02 control); the mix is the honest recipe.
    let proc_records: Vec<(Example, SoftTargets)> = gen_tasks(2000, false, 222)
        .iter()
        .map(|t| (t.example(&tok), Vec::new()))
        .collect();
    let specs = vec![
        TeacherSpec {
            name: sc.name.clone(),
            source_type: "seedified-checkpoint".into(),
            weight: 1.0,
            records: train_records,
            heldout: heldout.clone(),
        },
        TeacherSpec {
            name: "procedural-pool".into(),
            source_type: "procedural".into(),
            weight: 1.0,
            records: proc_records,
            heldout: proc_held.clone(),
        },
    ];
    let rep = train_multi_distill(&mut student, &specs, 0.5, cfg.steps, 32, 4e-3, 5, 0);
    let after = rep
        .per_teacher
        .first()
        .map(|(_, _, a)| *a)
        .unwrap_or(f64::NAN);
    let (proc_after, _) = eval_loss_fast(&student, &proc_held);
    let ckpt_bytes = save_checkpoint(&student, &cfg.out_checkpoint)
        .map_err(|e| format!("save checkpoint: {e}"))?;

    // No-teacher control: same init, matched steps on procedural pool.
    let mut control = mk_student();
    let pool: Vec<Example> = gen_tasks(4000, false, 111)
        .iter()
        .map(|t| t.example(&tok))
        .collect();
    train(&mut control, &pool, cfg.steps, 32, 4e-3, 5, 0);
    let (control_loss, _) = eval_loss_fast(&control, &heldout);
    let (proc_control, _) = eval_loss_fast(&control, &proc_held);

    Ok(PipelineReport {
        teacher: sc.name.clone(),
        teacher_weights: teacher.weights,
        teacher_load_seconds: teacher.load_seconds,
        records: records.len(),
        heldout_records: split,
        gen_tokens,
        gen_seconds,
        gen_tok_per_sec: if gen_seconds > 0.0 {
            gen_tokens as f64 / gen_seconds
        } else {
            0.0
        },
        peak_rss_kib: peak_rss_kib(),
        topk_student_coverage: coverage,
        samples,
        student_heldout_before: before,
        student_heldout_after_distill: after,
        student_heldout_control: control_loss,
        procedural_heldout_after_distill: proc_after,
        procedural_heldout_control: proc_control,
        steps: cfg.steps,
        checkpoint_bytes: ckpt_bytes,
    })
}

// ------------------------------------------------- direct weight transfer
/// Stanley's hypothesis: seed-based core + seedified models => smarter
/// without distillation, via direct weight-space transfer. Fair test:
/// regress core alpha/U/V onto cropped teacher matrices (no teacher data),
/// measure held-out before/after. Shape reality: core projections are
/// hidden x hidden (128 default) vs teacher 576x576 etc.; we crop the
/// top-left block (documented truncation — coordinate systems differ, so
/// this is the strongest naive form of the idea). Head/embedding vocab
/// mismatch (student ~1k BPE vs teacher 49k) makes head transplant
/// meaningless by row index; it is fitted anyway and labeled as such.
#[derive(Clone, Debug, Serialize)]
pub struct DirectFitReport {
    pub teacher: String,
    pub fits: Vec<(String, String, f64, f64)>, // core proj, teacher tensor, mse before/after
    pub procedural_heldout_before: f64,
    pub procedural_heldout_after_fit: f64,
    pub teacher_heldout_before: f64,
    pub teacher_heldout_after_fit: f64,
    pub notes: Vec<String>,
}

fn crop_matrix(
    data: &[f32],
    rows: usize,
    cols: usize,
    want_rows: usize,
    want_cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; want_rows * want_cols];
    for r in 0..want_rows.min(rows) {
        for c in 0..want_cols.min(cols) {
            out[r * want_cols + c] = data[r * cols + c];
        }
    }
    out
}

pub fn run_direct_fit(sidecar_dir: &str, records_path: &str) -> Result<DirectFitReport, String> {
    let (sc, dir) = TeacherSidecar::load(sidecar_dir)?;
    let seed_path = sc.resolve(&dir, &sc.seed_file);
    let tensors = if seed_path.ends_with(".keimseed") {
        reconstruct_seed_file(&open_seed_file(&seed_path)?)?
    } else {
        crate::seedify::parse_model_file(&seed_path)?
    };
    let map: HashMap<String, Tensor> = tensors.into_iter().map(|t| (t.name.clone(), t)).collect();
    let get = |names: &[String]| -> Option<&Tensor> { names.iter().find_map(|n| map.get(n)) };
    // Student identical in shape/init to pipeline student.
    let records = read_teacher_jsonl(records_path).unwrap_or_default();
    let mut tok_text = String::new();
    for r in &records {
        tok_text.push_str(&format!("{}{}\n", r.prompt, r.answer));
    }
    for t in gen_tasks(2000, false, 111).iter() {
        tok_text.push_str(&format!("{}{}\n", t.prompt, t.answer));
    }
    let tok = train_tokenizer(&tok_text, 1024)?;
    let mut cfg = KeimConfig::default();
    cfg.vocab = tok.vocabulary().len();
    let mut model = KeimModel::new(cfg);
    model.tokenizer = Some(tok.clone());
    let proc_held: Vec<Example> = gen_tasks(120, true, 999_999)
        .iter()
        .map(|t| t.example(&tok))
        .collect();
    let split = records.len() / 5;
    let teacher_held: Vec<Example> = records[..split]
        .iter()
        .map(|r| {
            Task {
                family: "seedified-teacher",
                prompt: r.prompt.clone(),
                answer: r.answer.clone(),
                role: ROLE_CHAT,
            }
            .example(&tok)
        })
        .collect();
    let (proc_before, _) = eval_loss_fast(&model, &proc_held);
    let (teach_before, _) = if teacher_held.is_empty() {
        (f64::NAN, 0)
    } else {
        eval_loss_fast(&model, &teacher_held)
    };
    // Map core projections to teacher layers spread across depth.
    let layer_for = |comp: &str| match comp {
        "sm" => 0,
        "ttt" => 10,
        _ => 20,
    };
    let mut fits = Vec::new();
    for (name, rows, cols) in model.projection_shapes() {
        let (comp, kind) = name.split_once('.').unwrap_or((&name, ""));
        let l = layer_for(comp);
        let candidates: Vec<String> = match (comp, kind) {
            (_, "q") => vec![
                format!("blk.{l}.attn_q.weight"),
                format!("model.layers.{l}.self_attn.q_proj.weight"),
            ],
            (_, "k") => vec![
                format!("blk.{l}.attn_k.weight"),
                format!("model.layers.{l}.self_attn.k_proj.weight"),
            ],
            (_, "v") => vec![
                format!("blk.{l}.attn_v.weight"),
                format!("model.layers.{l}.self_attn.v_proj.weight"),
            ],
            (_, "gate") => vec![
                format!("blk.{l}.ffn_gate.weight"),
                format!("model.layers.{l}.mlp.gate_proj.weight"),
            ],
            ("sulora", "router") => vec![
                "blk.0.ffn_gate.weight".into(),
                "model.layers.0.mlp.gate_proj.weight".into(),
            ],
            ("head", _) => vec![
                "token_embd.weight".into(),
                "model.embed_tokens.weight".into(),
            ],
            _ => vec![],
        };
        let Some(t) = get(&candidates) else {
            fits.push((name, "MISSING".into(), f64::NAN, f64::NAN));
            continue;
        };
        let (trows, tcols) = if t.shape.len() == 2 {
            (t.shape[0], t.shape[1])
        } else {
            (1, t.data.len())
        };
        let target = crop_matrix(&t.data, trows, tcols, rows, cols);
        match model.fit_projection(&name, &target, 16) {
            Ok((before, after)) => fits.push((name, t.name.clone(), before, after)),
            Err(e) => fits.push((
                name,
                format!("{} (fit error: {e})", t.name),
                f64::NAN,
                f64::NAN,
            )),
        }
    }
    let (proc_after, _) = eval_loss_fast(&model, &proc_held);
    let (teach_after, _) = if teacher_held.is_empty() {
        (f64::NAN, 0)
    } else {
        eval_loss_fast(&model, &teacher_held)
    };
    Ok(DirectFitReport {
        teacher: sc.name.clone(),
        fits,
        procedural_heldout_before: proc_before,
        procedural_heldout_after_fit: proc_after,
        teacher_heldout_before: teach_before,
        teacher_heldout_after_fit: teach_after,
        notes: vec![
            "crop = top-left block of teacher matrix; no learned alignment between coordinate systems".into(),
            "head rows are student BPE ids vs teacher vocab ids: index correspondence is meaningless".into(),
            "seed values themselves carry no knowledge: seed = address into a random basis; knowledge is coefficients/alphas relative to one architecture+basis".into(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_unicode_roundtrip() {
        let (fwd, rev) = byte_unicode();
        for b in 0..=255u8 {
            assert_eq!(rev[&fwd[b as usize]], b);
        }
        assert_eq!(fwd[b' ' as usize], 'Ġ');
    }

    #[test]
    fn clean_answer_strips_specials() {
        assert_eq!(clean_answer(" Paris<|im_end|>\nmore", false), "Paris");
        assert_eq!(clean_answer("42\nexplanation", true), "42");
    }

    #[test]
    fn llama_config_parse() {
        let cfg = LlamaConfig::from_json(
            r#"{"hidden_size":576,"num_hidden_layers":30,"num_attention_heads":9,
                "num_key_value_heads":3,"intermediate_size":1536,"vocab_size":49152,
                "rope_theta":100000,"rms_norm_eps":1e-5,"eos_token_id":2}"#,
        )
        .unwrap();
        assert_eq!(cfg.head_dim, 64);
        assert_eq!(cfg.kv_heads, 3);
    }

    #[test]
    fn teacher_record_jsonl_roundtrip() {
        let recs = vec![TeacherRecord {
            prompt: "Q?".into(),
            answer: "A.".into(),
            topk: vec![vec![("A".into(), 0.9)]],
            teacher: "t".into(),
        }];
        let path = crate::test_support::unique_temp_path("keimkern_teacher_test.jsonl");
        write_teacher_jsonl(path.to_str().unwrap(), &recs).unwrap();
        let back = read_teacher_jsonl(path.to_str().unwrap()).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].answer, "A.");
        assert_eq!(back[0].topk[0][0].0, "A");
    }

    #[test]
    fn sidecar_json_roundtrip() {
        let sc = TeacherSidecar {
            name: "x".into(),
            seed_file: "../../x.keimseed".into(),
            source_repo: "a/b".into(),
            arch: "llama".into(),
            config_path: "config.json".into(),
            tokenizer_path: "tokenizer.json".into(),
            chat_template: "chatml".into(),
            system_prompt: "sys".into(),
            eos_id: 2,
            license: "Apache-2.0".into(),
        };
        let s = serde_json::to_string(&sc).unwrap();
        let back: TeacherSidecar = serde_json::from_str(&s).unwrap();
        assert_eq!(back.name, "x");
        assert_eq!(
            back.resolve("/lib/teachers/x", "../../x.keimseed"),
            "/lib/teachers/x/../../x.keimseed"
        );
    }
}
