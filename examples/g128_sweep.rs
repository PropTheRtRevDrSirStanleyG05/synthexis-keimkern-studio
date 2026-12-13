//! G128 grouped-scale sweep harness (Stanley 2026-12-12).
//!   g128_sweep sample <model.gguf>            sampled cosine/bpw per config
//!   g128_sweep full <model.gguf> <cfg> <out.safetensors>
//!   g128_sweep ppl <weights.safetensors|gguf> <sidecar_dir>
//! Configs: base3 g32 g64 g128 g256 g128k8 g128zp g128log
#[path = "../src/seedify_g128.rs"]
mod g128;

use g128::{GroupedBasis, GroupedConfig, StreamStats};
use seedcore_lab::seedify::{parse_model_file, Tensor};
use std::collections::HashMap;

fn cfg_named(name: &str) -> GroupedConfig {
    match name {
        "base3" => GroupedConfig::baseline_3bpw(),
        "g32" => GroupedConfig::sweep(32).unwrap(),
        "g64" => GroupedConfig::sweep(64).unwrap(),
        "g128" => GroupedConfig::sweep(128).unwrap(),
        "g256" => GroupedConfig::sweep(256).unwrap(),
        "g128k8" => GroupedConfig::g128_same_k(),
        "g128zp" => GroupedConfig::g128_zero_point(),
        "g128log" => GroupedConfig::g128_log_scale(),
        other => panic!("unknown config {other}"),
    }
}
const CONFIGS: [&str; 8] = ["base3", "g32", "g64", "g128", "g256", "g128k8", "g128zp", "g128log"];

/// Encode in parallel chunks aligned to group; returns (rec, stats, blob_bytes).
fn encode_parallel(basis: &GroupedBasis, cfg: &GroupedConfig, w: &[f32], threads: usize)
    -> (Vec<f32>, StreamStats, usize)
{
    let chunk = (w.len() / threads / cfg.group).max(1) * cfg.group;
    let mut rec = vec![0.0f32; w.len()];
    let mut stats = StreamStats::default();
    let mut blob_bytes = 0usize;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut start = 0usize;
        while start < w.len() {
            let end = (start + chunk).min(w.len());
            let slice = &w[start..end];
            handles.push(scope.spawn(move || {
                let (blob, r, s) = basis.encode(slice);
                (start, r, s, blob.len())
            }));
            start = end;
        }
        for h in handles {
            let (start, r, s, bl) = h.join().unwrap();
            rec[start..start + r.len()].copy_from_slice(&r);
            stats.merge(s);
            blob_bytes += bl;
        }
    });
    (rec, stats, blob_bytes)
}

fn metrics(w: &[f32], rec: &[f32]) -> (f64, f64) {
    let (mut d, mut x, mut y, mut err) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..w.len() {
        d += w[i] as f64 * rec[i] as f64;
        x += (w[i] as f64).powi(2);
        y += (rec[i] as f64).powi(2);
        err += (w[i] - rec[i]) as f64 * (w[i] - rec[i]) as f64;
    }
    (d / (x.sqrt() * y.sqrt()), err / w.len() as f64)
}

fn sample(path: &str) {
    let tensors = parse_model_file(path).expect("parse");
    // Representative sample: embedding slice + early/mid/late layer matrices.
    let mut sample_w: Vec<f32> = Vec::new();
    for t in &tensors {
        let take = t.name == "token_embd.weight"
            || [0usize, 15, 29].iter().any(|l| {
                t.name == format!("blk.{l}.ffn_gate.weight")
                    || t.name == format!("blk.{l}.ffn_down.weight")
                    || t.name == format!("blk.{l}.attn_q.weight")
                    || t.name == format!("blk.{l}.attn_output.weight")
            });
        if take {
            let n = t.data.len().min(1_048_576);
            sample_w.extend_from_slice(&t.data[..n]);
        }
    }
    println!("sample weights: {}", sample_w.len());
    for name in CONFIGS {
        let cfg = cfg_named(name);
        let basis = GroupedBasis::new(&cfg).unwrap();
        let t0 = std::time::Instant::now();
        let (rec, stats, blob_bytes) = encode_parallel(&basis, &cfg, &sample_w, 4);
        let (cos, mse) = metrics(&sample_w, &rec);
        println!("{}", serde_json::json!({
            "config": name, "group": cfg.group, "k": cfg.basis_k,
            "candidates": cfg.candidates, "coeff_bits": cfg.coeff_bits,
            "scale_bits": cfg.scale_bits, "zero_point": cfg.zero_point,
            "nominal_bpw": cfg.nominal_bpw(),
            "packed_bpw": blob_bytes as f64 * 8.0 / sample_w.len() as f64,
            "entropy_bpw_est": stats.entropy_bits_total() / sample_w.len() as f64,
            "cosine": cos, "mse": mse,
            "seconds": t0.elapsed().as_secs_f64(),
        }));
    }
}

fn write_safetensors(path: &str, tensors: &[Tensor]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for t in tensors {
        header.insert(t.name.clone(), serde_json::json!({
            "dtype": "F32", "shape": t.shape,
            "data_offsets": [offset, offset + t.data.len() * 4],
        }));
        offset += t.data.len() * 4;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for t in tensors {
        for v in &t.data { out.extend_from_slice(&v.to_le_bytes()); }
    }
    std::fs::write(path, out).expect("write safetensors");
}

fn full(path: &str, cfg_name: &str, out_path: &str) {
    let cfg = cfg_named(cfg_name);
    let basis = GroupedBasis::new(&cfg).unwrap();
    let tensors = parse_model_file(path).expect("parse");
    let t0 = std::time::Instant::now();
    let mut out_tensors = Vec::new();
    let (mut dot, mut ns, mut nr, mut err, mut weights, mut coded_weights) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize, 0usize);
    let mut stats = StreamStats::default();
    let mut blob_bytes = 0usize;
    for t in &tensors {
        weights += t.data.len();
        if t.shape.len() < 2 || t.data.len() < 4096 {
            out_tensors.push(Tensor { name: t.name.clone(), shape: t.shape.clone(),
                data: t.data.clone() });
            for &v in &t.data { dot += (v as f64).powi(2); ns += (v as f64).powi(2); nr += (v as f64).powi(2); }
            continue;
        }
        coded_weights += t.data.len();
        let (rec, s, bl) = encode_parallel(&basis, &cfg, &t.data, 4);
        stats.merge(s);
        blob_bytes += bl;
        for i in 0..t.data.len() {
            dot += t.data[i] as f64 * rec[i] as f64;
            ns += (t.data[i] as f64).powi(2);
            nr += (rec[i] as f64).powi(2);
            err += (t.data[i] - rec[i]) as f64 * (t.data[i] - rec[i]) as f64;
        }
        out_tensors.push(Tensor { name: t.name.clone(), shape: t.shape.clone(), data: rec });
    }
    write_safetensors(out_path, &out_tensors);
    println!("{}", serde_json::json!({
        "config": cfg_name, "nominal_bpw": cfg.nominal_bpw(),
        "packed_bpw_coded": blob_bytes as f64 * 8.0 / coded_weights as f64,
        "entropy_bpw_est_coded": stats.entropy_bits_total() / coded_weights as f64,
        "cosine_all": dot / (ns.sqrt() * nr.sqrt()),
        "mse_coded": err / coded_weights as f64,
        "weights": weights, "coded_weights": coded_weights,
        "seconds": t0.elapsed().as_secs_f64(),
    }));
}

// ------------------------------------------------------------- PPL forward
fn ppl(weights_path: &str, sidecar_dir: &str) {
    let cfg_text = std::fs::read_to_string(format!("{sidecar_dir}/config.json")).unwrap();
    let cj: serde_json::Value = serde_json::from_str(&cfg_text).unwrap();
    let hidden = cj["hidden_size"].as_u64().unwrap() as usize;
    let inter = cj["intermediate_size"].as_u64().unwrap() as usize;
    let layers = cj["num_hidden_layers"].as_u64().unwrap() as usize;
    let heads = cj["num_attention_heads"].as_u64().unwrap() as usize;
    let kv_heads = cj["num_key_value_heads"].as_u64().unwrap() as usize;
    let vocab = cj["vocab_size"].as_u64().unwrap() as usize;
    let eps = cj["rms_norm_eps"].as_f64().unwrap() as f32;
    let theta = cj["rope_theta"].as_f64().unwrap() as f32;
    let head_dim = hidden / heads;
    let tensors = parse_model_file(weights_path).expect("parse weights");
    let map: HashMap<String, Vec<f32>> =
        tensors.into_iter().map(|t| (t.name, t.data)).collect();
    let interleaved = map.contains_key("blk.0.attn_q.weight");
    let embd = &map["token_embd.weight"];
    let tok = seedcore_lab::teacher::TeacherTokenizer::load(
        &format!("{sidecar_dir}/tokenizer.json")).expect("tokenizer");
    // Fixed held-out paragraph (same style as frontier harness).
    let text = "The history of the steam engine stretches back into the ancient \
        world, but it was only in the eighteenth century that practical engines \
        began to power factories, mines, and locomotives across Britain. Engineers \
        improved boiler design and machining precision, allowing higher pressures \
        and greater efficiency. By the middle of the nineteenth century, steamships \
        crossed the Atlantic on regular schedules, and railway networks linked \
        industrial cities to ports and coalfields. The technology reshaped labor, \
        trade, and the daily experience of time itself, as standardized schedules \
        replaced local solar time in town after town.";
    let ids = tok.encode(text);
    let dot = |row: &[f32], x: &[f32]| -> f32 {
        row.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
    };
    let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
        (0..rows).map(|r| dot(&w[r * cols..(r + 1) * cols], x)).collect()
    };
    let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w.iter()).map(|(a, b)| a * inv * b).collect()
    };
    let rope = |vec: &mut [f32], pos: usize| {
        for h in 0..vec.len() / head_dim {
            let base = h * head_dim;
            for i in 0..head_dim / 2 {
                let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
                let (s, c) = (pos as f32 * freq).sin_cos();
                let (ia, ib) = if interleaved {
                    (base + 2 * i, base + 2 * i + 1)
                } else {
                    (base + i, base + i + head_dim / 2)
                };
                let (a, b) = (vec[ia], vec[ib]);
                vec[ia] = a * c - b * s;
                vec[ib] = b * c + a * s;
            }
        }
    };
    let mut k_cache: Vec<Vec<f32>> = vec![Vec::new(); layers];
    let mut v_cache: Vec<Vec<f32>> = vec![Vec::new(); layers];
    let (mut nll, mut count) = (0.0f64, 0usize);
    for pos in 0..ids.len() {
        let token = ids[pos];
        let mut x: Vec<f32> = embd[token * hidden..(token + 1) * hidden].to_vec();
        for l in 0..layers {
            let g = |suffix: &str| &map[&format!("blk.{l}.{suffix}")];
            let h = rms(&x, g("attn_norm.weight"));
            let mut q = matvec(g("attn_q.weight"), &h, heads * head_dim, hidden);
            let mut k = matvec(g("attn_k.weight"), &h, kv_heads * head_dim, hidden);
            let v = matvec(g("attn_v.weight"), &h, kv_heads * head_dim, hidden);
            rope(&mut q, pos);
            rope(&mut k, pos);
            k_cache[l].extend_from_slice(&k);
            v_cache[l].extend_from_slice(&v);
            let group = heads / kv_heads;
            let mut attn = vec![0.0f32; heads * head_dim];
            for head in 0..heads {
                let kv_head = head / group;
                let mut scores = Vec::with_capacity(pos + 1);
                for t in 0..=pos {
                    let kk = &k_cache[l][(t * kv_heads + kv_head) * head_dim
                        ..(t * kv_heads + kv_head + 1) * head_dim];
                    scores.push(dot(&q[head * head_dim..(head + 1) * head_dim], kk)
                        / (head_dim as f32).sqrt());
                }
                let max = scores.iter().cloned().fold(f32::MIN, f32::max);
                let mut sum = 0.0f32;
                for s in scores.iter_mut() { *s = (*s - max).exp(); sum += *s; }
                for t in 0..=pos {
                    let wgt = scores[t] / sum;
                    let vv = &v_cache[l][(t * kv_heads + kv_head) * head_dim
                        ..(t * kv_heads + kv_head + 1) * head_dim];
                    for d in 0..head_dim { attn[head * head_dim + d] += wgt * vv[d]; }
                }
            }
            let o = matvec(g("attn_output.weight"), &attn, hidden, heads * head_dim);
            for i in 0..hidden { x[i] += o[i]; }
            let h2 = rms(&x, g("ffn_norm.weight"));
            let gate = matvec(g("ffn_gate.weight"), &h2, inter, hidden);
            let up = matvec(g("ffn_up.weight"), &h2, inter, hidden);
            let act: Vec<f32> = gate.iter().zip(up.iter())
                .map(|(gv, u)| (gv / (1.0 + (-gv).exp())) * u).collect();
            let down = matvec(g("ffn_down.weight"), &act, hidden, inter);
            for i in 0..hidden { x[i] += down[i]; }
        }
        if pos + 1 < ids.len() {
            let h = rms(&x, &map["output_norm.weight"]);
            let logits = matvec(embd, &h, vocab, hidden);
            let max = logits.iter().cloned().fold(f32::MIN, f32::max);
            let lse = max as f64
                + logits.iter().map(|v| (*v - max).exp() as f64).sum::<f64>().ln();
            nll += lse - logits[ids[pos + 1]] as f64;
            count += 1;
        }
    }
    println!("{}", serde_json::json!({
        "weights": weights_path, "tokens": ids.len(),
        "ppl": (nll / count as f64).exp(), "mean_nll": nll / count as f64,
    }));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("sample") => sample(&args[2]),
        Some("full") => full(&args[2], &args[3], &args[4]),
        Some("ppl") => ppl(&args[2], &args[3]),
        _ => panic!("usage: g128_sweep sample <gguf> | full <gguf> <cfg> <out> | ppl <weights> <sidecar>"),
    }
}
