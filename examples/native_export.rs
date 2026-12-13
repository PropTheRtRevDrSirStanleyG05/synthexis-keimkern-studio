//! CLI for native .keimnsd -> GGUF export/verify + BitNet runner.
//! Standalone include pattern (lib.rs registration deferred):
//!   rustc --edition=2021 -O -C target-cpu=native examples/native_export.rs -o native_export
//!   ./native_export info <model.keimnsd>
//!   ./native_export export <model.keimnsd> <out.gguf> [exact|stock]
//!   ./native_export verify <model.keimnsd> <out.gguf>
//!   ./native_export run-bitnet <exact.gguf> "<prompt>" <n_tokens> [--chat]
//! Tests: rustc --edition=2021 --test examples/native_export.rs

#[allow(dead_code)]
#[path = "../src/native_lowbit.rs"]
mod native_lowbit;
#[allow(dead_code)]
#[path = "../src/native_seed.rs"]
mod native_seed;
#[allow(dead_code)]
#[path = "../src/native_export.rs"]
mod native_export;
#[allow(dead_code)]
#[path = "../src/bitnet_runner.rs"]
mod bitnet_runner;

use native_export::{export_gguf, meta_get, open_gguf2, parse_metadata, type_name,
                    verify_export, ExportMode};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let run = || -> Result<(), String> {
        match cmd {
            "info" => {
                let path = args.get(2).ok_or("usage: info <model.keimnsd>")?;
                let seeded = native_seed::open_native_seed(path)?;
                let kv = parse_metadata(&seeded.metadata_raw)?;
                let arch = meta_get(&kv, "general.architecture")
                    .and_then(|m| m.as_str()).unwrap_or("?");
                let name = meta_get(&kv, "general.name")
                    .and_then(|m| m.as_str()).unwrap_or("?");
                println!("{path}\n  arch={arch} name={name} bytes={} tensors={} kv={}",
                    seeded.file_bytes, seeded.tensors.len(), kv.len());
                for (k, v) in &kv {
                    if k.contains("tokenizer.ggml.tokens") || k.contains("merges")
                        || k.contains("sign_values") || k.contains("weight_names")
                        || k.contains("chat_template") {
                        continue;
                    }
                    match v {
                        native_export::Meta::Arr(_, items) =>
                            println!("  {k} = [array len={}]", items.len()),
                        _ => println!("  {k} = {v:?}"),
                    }
                }
                let mut types: Vec<(u32, usize, usize)> = Vec::new();
                for t in &seeded.tensors {
                    if let Some(e) = types.iter_mut().find(|e| e.0 == t.gguf_ty) {
                        e.1 += 1;
                        e.2 += t.numel();
                    } else {
                        types.push((t.gguf_ty, 1, t.numel()));
                    }
                }
                for (ty, count, numel) in types {
                    println!("  type {ty} {}: {count} tensors, {numel} weights",
                        type_name(ty));
                }
                let weights: usize = seeded.tensors.iter().map(|t| t.numel()).sum();
                let hadamard = seeded.tensors.iter().filter(|t| t.transform == 1).count();
                let inverse = seeded.tensors.iter().filter(|t| t.transform == 2).count();
                println!("  total weights={weights} hadamard_folded={hadamard} inverse={inverse}");
                Ok(())
            }
            "sample" => {
                let path = args.get(2).ok_or("usage: sample <model.keimnsd>")?;
                for line in native_export::sample_check(path)? {
                    println!("{line}");
                }
                Ok(())
            }
            "export" => {
                let input = args.get(2).ok_or("usage: export <in.keimnsd> <out.gguf> [exact|stock]")?;
                let output = args.get(3).ok_or("usage: export <in.keimnsd> <out.gguf> [exact|stock]")?;
                let mode = match args.get(4).map(|s| s.as_str()) {
                    Some("stock") => ExportMode::Stock,
                    _ => ExportMode::Exact,
                };
                let rep = export_gguf(input, output, mode)?;
                println!("exported {input} -> {output}");
                println!("  arch={} mode={:?} tensors={} weights={}", rep.arch, rep.mode, rep.tensors, rep.weights);
                println!("  in_bytes={} out_bytes={} seconds={:.2} peak_rss_kib={}",
                    rep.in_bytes, rep.out_bytes, rep.seconds, rep.peak_rss_kib);
                println!("  source_fnv={:016x} output_fnv={:016x} max_scale_rel_err={:.3e}",
                    rep.source_fnv, rep.output_fnv, rep.max_scale_rel_err);
                for (from, to, count) in &rep.type_map {
                    println!("  type {} {} -> {} {}: {count} tensors",
                        from, type_name(*from), to, type_name(*to));
                }
                Ok(())
            }
            "verify" => {
                let seeded = args.get(2).ok_or("usage: verify <model.keimnsd> <out.gguf>")?;
                let gguf = args.get(3).ok_or("usage: verify <model.keimnsd> <out.gguf>")?;
                let v = verify_export(seeded, gguf)?;
                println!("verify {seeded} vs {gguf}");
                println!("  tensors={} weights={} metadata_exact={} codes_exact={} scales_exact={} dense_exact={}",
                    v.tensors, v.weights, v.metadata_exact, v.codes_exact, v.scales_exact, v.dense_exact);
                println!("  native_cosine={:.12} max_scale_rel_err={:.3e} seconds={:.2} peak_rss_kib={}",
                    v.native_cosine, v.max_scale_rel_err, v.seconds, v.peak_rss_kib);
                if !(v.metadata_exact && v.codes_exact && v.dense_exact) {
                    return Err("verify FAILED".into());
                }
                Ok(())
            }
            "run-bitnet" => {
                let path = args.get(2).ok_or("usage: run-bitnet <exact.gguf> \"<prompt>\" <n> [--chat]")?;
                let prompt = args.get(3).map(|s| s.as_str()).unwrap_or("The capital of France is");
                let n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(24);
                let chat = args.iter().any(|a| a == "--chat");
                let load_start = std::time::Instant::now();
                let (model, bpe) = if path.ends_with(".keimnsd") {
                    let cache = std::env::var("KEIM_BITNET_CACHE")
                        .unwrap_or_else(|_| "/var/tmp/bitnet-cache.bin".to_string());
                    let (m, kv) = bitnet_runner::BitNet::load_keimnsd_cached(path, &cache)?;
                    let b = bitnet_runner::Bpe::from_kv(&kv)?;
                    (m, b)
                } else {
                    let g = open_gguf2(path)?;
                    let b = bitnet_runner::Bpe::from_gguf(&g)?;
                    (bitnet_runner::BitNet::load(path)?, b)
                };
                println!("loaded {} layers={} hidden={} vocab={} in {:.2}s peak_rss_kib={}",
                    path, model.layers_n, model.hidden, model.vocab,
                    load_start.elapsed().as_secs_f64(), native_export::peak_rss_kib());
                let text = if chat {
                    format!("Human: {prompt}\n\nAssistant:")
                } else {
                    prompt.to_string()
                };
                let mut ids = vec![model.bos];
                ids.extend(bpe.encode(&text)?);
                println!("prompt_ids={ids:?}");
                println!("prompt_decoded={:?}", bpe.decode(&ids[1..]));
                let (out, secs, rss) = model.generate(&ids, n);
                println!("generated_ids={out:?}");
                println!("generated={:?}", bpe.decode(&out));
                println!("full={:?}", format!("{}{}", text, bpe.decode(&out)));
                println!("gen_seconds={secs:.2} tokens={} tok_per_sec={:.2} peak_rss_kib={rss}",
                    out.len(), out.len() as f64 / secs);
                Ok(())
            }
            _ => Err("usage: native_export <info|export|verify|run-bitnet> ...".into()),
        }
    };
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
