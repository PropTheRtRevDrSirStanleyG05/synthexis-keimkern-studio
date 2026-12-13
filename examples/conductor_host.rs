//! Standalone harness for src/conductor_host.rs (lib.rs contended).
//! Build: cargo build --release --example conductor_host
//! (standalone rustc also works with a serde_json rlib via --extern,
//! since seedify.rs uses serde_json for safetensors headers; the
//! measured run in docs/conductor-host.md used that route with a
//! minimal stub because the workspace quota was full.)
#[path = "../src/tokenizer.rs"]
mod tokenizer;
#[path = "../src/keimkern.rs"]
mod keimkern;
#[path = "../src/native_lowbit.rs"]
mod native_lowbit;
#[path = "../src/gguf_dequant.rs"]
mod gguf_dequant;
#[path = "../src/seedify.rs"]
mod seedify;
#[path = "../src/ttt_bridge.rs"]
mod ttt_bridge;
#[path = "../src/jepa_bridge.rs"]
mod jepa_bridge;
#[path = "../src/conductor_host.rs"]
mod conductor_host;

use conductor_host::*;
use std::time::Instant;

const LIB: &str = "/home/hatch/workspace/seedify-library";
const HOST_SEED: &str = "/home/hatch/workspace/seedify-library/teachers/SmolLM2-135M/SmolLM2-135M-6bpw.keimseed";
const TOK: &str = "/home/hatch/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json";

fn arg(args: &[String], key: &str, default: &str) -> String {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("selftest");
    match mode {
        "selftest" => {
            let n = run_self_tests().expect("self tests");
            println!("selftest assertions passed: {n}");
            // streamer vs seedify decode, unaligned slice
            let d = verify_streamer(&format!("{LIB}/SmolLM-135M.keimseed"),
                "model.layers.3.mlp.gate_proj.weight", 1000, 5000).expect("verify");
            println!("streamer vs reconstruct_seed_tensor max|diff| (SmolLM gate slice): {d:e}");
            assert!(d == 0.0, "streamer decode must be bit-exact");
            let tok = ConductorTokenizer::load(TOK).expect("tokenizer");
            let text = "The capital of France is Paris. 12345!";
            let ids = tok.encode(text);
            let back = tok.decode(&ids);
            println!("tokenizer roundtrip: {ids:?} -> {back:?}");
            assert_eq!(back, text);
            println!("ALL OK");
        }
        "gen" => {
            // gen --expert PATH|none --mix N|all --alpha A --prompt TEXT --max-new N --topk K
            let expert_path = arg(&args, "--expert", "none");
            let mix = arg(&args, "--mix", "all");
            let alpha: f32 = arg(&args, "--alpha", "0.1").parse().unwrap();
            let prompt = arg(&args, "--prompt", "The capital of France is");
            let max_new: usize = arg(&args, "--max-new", "12").parse().unwrap();
            let topk: usize = arg(&args, "--topk", "2").parse().unwrap();
            let tok = ConductorTokenizer::load(TOK).expect("tokenizer");
            let t0 = Instant::now();
            let host = HostBackbone::load(HOST_SEED, HostConfig::smollm2_135m()).expect("host");
            println!("host loaded in {:.1}s resident {:.0} MB", host.load_seconds,
                     host.resident_bytes() as f64 / 1e6);
            let expert = if expert_path == "none" { None } else {
                let e = ExpertMlp::open(&expert_path, topk).expect("expert");
                println!("expert {} layers={} hidden={} inter={} experts/layer={} streamer resident {:.1} MB",
                         expert_path, e.layers.len(), e.hidden, e.inter,
                         e.layers[0].experts, e.resident_bytes() as f64 / 1e6);
                Some(e)
            };
            let cfg = ConductorConfig {
                alpha,
                max_mix_layers: if mix == "all" { None } else { Some(mix.parse().unwrap()) },
                ..Default::default()
            };
            let mut cond = ConductorHost::new(host, expert, cfg);
            println!("mixed host layers: {}/30 alpha={alpha}", cond.mixed_layers());
            let prompt_ids = tok.encode(&prompt);
            println!("prompt ids {prompt_ids:?}");
            let (out, secs) = cond.generate(&prompt_ids, max_new, 2).expect("generate");
            println!("generated {} tokens in {:.1}s ({:.3} tok/s)", out.len(), secs,
                     out.len() as f64 / secs.max(1e-9));
            println!("PROMPT: {prompt}");
            println!("CONTINUATION: {:?}", tok.decode(&out));
            let rep = cond.resident_report();
            println!("resident: host {:.0} MB, expert streamer {:.1} MB, peak chunk {:.1} MB, adapters+bridges fp16 {:.2} MB, peak RSS {:.0} MB, expert decoded {:.2} G elems, total wall {:.1}s",
                     rep.host_bytes as f64 / 1e6, rep.expert_streamer_bytes as f64 / 1e6,
                     rep.expert_peak_chunk_bytes as f64 / 1e6,
                     rep.adapter_bridge_bytes_fp16 as f64 / 1e6,
                     rep.peak_rss_kib as f64 / 1024.0,
                     rep.expert_decoded_elems as f64 / 1e9, t0.elapsed().as_secs_f64());
        }
        "adapt" => {
            // mechanism pair delta adaptation demo (SmolLM expert, all layers)
            let tok = ConductorTokenizer::load(TOK).expect("tokenizer");
            let host = HostBackbone::load(HOST_SEED, HostConfig::smollm2_135m()).expect("host");
            let expert = ExpertMlp::open(&format!("{LIB}/SmolLM-135M.keimseed"), 1).expect("expert");
            let mut cond = ConductorHost::new(host, Some(expert), ConductorConfig::default());
            let corpus = std::fs::read_to_string(
                "/home/hatch/workspace/research/synthexis-keimkern-studio/docs/keimkern-core.md").unwrap();
            let ids = tok.encode(&corpus);
            let chunks: Vec<Vec<usize>> = ids.chunks(32).take(24)
                .filter(|c| c.len() == 32).map(|c| c.to_vec()).collect();
            let eval_text = "Learning a new language takes time and patience, but it can also be a lot of fun. The best way to begin is to listen to the language every day, even if you only understand a few words at first.";
            let eval_ids = tok.encode(eval_text);
            let eval_chunks: Vec<Vec<usize>> = eval_ids.chunks(32)
                .filter(|c| c.len() == 32).map(|c| c.to_vec()).collect();
            println!("identity fused prose PPL {:.2}", cond.ppl(&eval_chunks).unwrap());
            for (i, ch) in chunks.iter().enumerate() {
                let loss = cond.adapt_delta(ch).unwrap();
                if (i + 1) % 6 == 0 {
                    let factors: Vec<f32> = cond.gates.iter().map(|g| g.factor()).collect();
                    let (mn, mx) = (factors.iter().cloned().fold(f32::MAX, f32::min),
                                    factors.iter().cloned().fold(f32::MIN, f32::max));
                    println!("after {} tok: rel delta loss {:.3}, JEPA factor min {:.3} max {:.3}, prose PPL {:.2}",
                             (i + 1) * 32, loss, mn, mx, cond.ppl(&eval_chunks).unwrap());
                }
            }
            let rep = cond.resident_report();
            println!("peak RSS {:.0} MB", rep.peak_rss_kib as f64 / 1024.0);
        }
        _ => eprintln!("usage: selftest | gen --expert PATH --mix N --alpha A | adapt"),
    }
}
