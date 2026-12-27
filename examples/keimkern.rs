//! Headless KeimKern core CLI (GUI remains the product surface; this is the
//! verification path). Usage:
//!   keimkern train [--steps N] [--batch N] [--lr F] [--dense-matched]
//!                  [--out checkpoint] [--report report.json]
//!   keimkern eval --checkpoint PATH [--patch-out outputs.jsonl]
//!   keimkern bench --checkpoint PATH [--tokens N]
//!   keimkern generate --checkpoint PATH --role N --prompt TEXT
use keimkern_studio::keimkern::*;
use keimkern_studio::model_file::{write_safetensors, Tensor};
use std::time::Instant;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}
fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn load_jsonl_tasks(path: &str) -> Vec<Task> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    text.lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .map(|v| {
            let family = match v["family"].as_str().unwrap_or("") {
                "code_patch" => "ext_code_patch",
                "tool_call" => "ext_tool_call",
                "recall" => "ext_recall",
                "arithmetic" => "ext_arithmetic",
                _ => "ext_other",
            };
            let role = match family {
                "ext_code_patch" => ROLE_CODE,
                "ext_tool_call" => ROLE_TOOL,
                _ => ROLE_CHAT,
            };
            Task {
                family,
                prompt: v["prompt"].as_str().unwrap_or("").to_string(),
                answer: v["answer"].as_str().unwrap_or("").to_string(),
                role,
            }
        })
        .collect()
}

fn repo_text() -> Vec<u8> {
    let mut text = Vec::new();
    for f in [
        "README.md",
        "docs/standalone-capability-roadmap.md",
        "docs/procedural-seed-evolution.md",
        "docs/chimera-component-research.md",
    ] {
        if let Ok(b) = std::fs::read(f) {
            text.extend(b);
            text.push(b'\n');
        }
    }
    text
}

fn eval_all(model: &KeimModel, label: &str) -> serde_json::Value {
    let tok = model.tokenizer.clone().expect("model tokenizer");
    let held = gen_tasks(240, true, 999_999);
    let held_ex: Vec<Example> = held.iter().map(|t| t.example(&tok)).collect();
    let (loss, tokens) = eval_loss_fast(model, &held_ex);
    let (fams, samples) = eval_tasks_exact(model, &held, 12);
    let ext = load_jsonl_tasks("eval/heldout_tasks.jsonl");
    let ext_ex: Vec<Example> = ext.iter().map(|t| t.example(&tok)).collect();
    let (ext_loss, ext_tokens) = if ext.is_empty() {
        (f64::NAN, 0)
    } else {
        eval_loss_fast(model, &ext_ex)
    };
    let (ext_fams, ext_samples) = if ext.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        eval_tasks_exact(model, &ext, 8)
    };
    eprintln!("[{label}] heldout loss {loss:.4} ({tokens} tok), ext loss {ext_loss:.4} ({ext_tokens} tok)");
    for (f, ok, tot) in fams.iter().chain(ext_fams.iter()) {
        eprintln!("[{label}] {f}: {ok}/{tot}");
    }
    let fam_json = |fams: &Vec<(String, usize, usize)>| {
        fams.iter()
            .map(|(f, ok, tot)| serde_json::json!({"family": f, "correct": ok, "total": tot}))
            .collect::<Vec<_>>()
    };
    let sample_json = |samples: &Vec<(String, String, String, String)>| {
        samples
            .iter()
            .map(|(fam, prompt, exp, got)| {
                serde_json::json!({"family": fam, "prompt_tail": prompt, "expected": exp, "got": got})
            })
            .collect::<Vec<_>>()
    };
    serde_json::json!({
        "heldout_loss_nats": loss,
        "heldout_loss_tokens": tokens,
        "heldout_exact": fam_json(&fams),
        "heldout_samples": sample_json(&samples),
        "ext_heldout_loss_nats": ext_loss,
        "ext_heldout_loss_tokens": ext_tokens,
        "ext_heldout_exact": fam_json(&ext_fams),
        "ext_heldout_samples": sample_json(&ext_samples),
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "train" => {
            let steps: usize = arg(&args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(300);
            let batch: usize = arg(&args, "--batch").and_then(|s| s.parse().ok()).unwrap_or(24);
            let lr: f32 = arg(&args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(3e-3);
            let out = arg(&args, "--out").unwrap_or_else(|| "keimkern.ckpt".into());
            let dense = flag(&args, "--dense-matched");
            let vocab_target: usize = arg(&args, "--vocab").and_then(|s| s.parse().ok()).unwrap_or(1024);
            let loops: usize = arg(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let hidden: usize = arg(&args, "--hidden").and_then(|s| s.parse().ok()).unwrap_or(128);
            let basis_k: usize = arg(&args, "--basis").and_then(|s| s.parse().ok()).unwrap_or(2);
            let rank: usize = arg(&args, "--rank").and_then(|s| s.parse().ok()).unwrap_or(8);
            let emb_dim: usize = arg(&args, "--emb").and_then(|s| s.parse().ok()).unwrap_or(16);
            let pool_n: usize = arg(&args, "--pool").and_then(|s| s.parse().ok()).unwrap_or(8000);
            let eval_every: usize = arg(&args, "--eval-every").and_then(|s| s.parse().ok()).unwrap_or(0);
            // BPE tokenizer: merges learned from TRAINING text only.
            let train_tasks = gen_tasks(pool_n, false, 111);
            let ext_train = load_jsonl_tasks("eval/train_tasks.jsonl");
            let repo = repo_text();
            let mut tok_text: String = train_tasks.iter().take(3000)
                .map(|t| format!("{}{}\n", t.prompt, t.answer)).collect();
            for t in &ext_train { tok_text.push_str(&format!("{}{}\n", t.prompt, t.answer)); }
            tok_text.push_str(&String::from_utf8_lossy(&repo));
            let tok_start = Instant::now();
            let tok = train_tokenizer(&tok_text, vocab_target).expect("train tokenizer");
            eprintln!("BPE tokenizer: vocab {} ({} merges) trained on {} chars in {:.1}s",
                tok.vocabulary().len(), tok.merges().len(), tok_text.chars().count(), tok_start.elapsed().as_secs_f64());
            let mut base_cfg = KeimConfig::default();
            base_cfg.vocab = tok.vocabulary().len();
            base_cfg.hidden = hidden;
            base_cfg.basis_k = basis_k;
            base_cfg.rank = rank;
            base_cfg.emb_dim = emb_dim;
            base_cfg.loops = loops;
            base_cfg.adaptive_halting = flag(&args, "--adaptive");
            let proc_model = KeimModel::new(base_cfg.clone());
            let cfg = if dense {
                matched_dense_config(proc_model.learned_params(), 2, tok.vocabulary().len())
            } else {
                base_cfg
            };
            let mut model = KeimModel::new(cfg);
            model.tokenizer = Some(tok.clone());
            eprintln!(
                "config hidden={} layers={} dense={} learned_params={} learned_bytes={} logical_weights={}",
                model.cfg.hidden, model.cfg.layers, model.cfg.dense,
                model.learned_params(), model.learned_bytes(), model.logical_weights
            );
            // Training pool: internal procedural tasks + eval/ train-split
            // tasks (generated on the fly by gen_tasks.py if present as file)
            // + repo text. Held-out pools/seeds are disjoint (see keimkern.rs
            // and eval/README.md). All task data is procedurally generated.
            let mut pool: Vec<Example> = train_tasks.iter().map(|t| t.example(&tok)).collect();
            eprintln!("ext train tasks: {}", ext_train.len());
            // Repeat ext tasks so their formats are well represented.
            for _ in 0..6 {
                pool.extend(ext_train.iter().map(|t| t.example(&tok)));
            }
            let text = repo_text();
            let text_str = String::from_utf8_lossy(&text).into_owned();
            let text_ex = text_examples(&text_str, &tok, 256, 8);
            eprintln!("pool: {} task examples, {} text chunks ({} repo bytes)", pool.len(), text_ex.len(), text.len());
            pool.extend(text_ex);

            // Oversample historically-zero families (arithmetic/copy/tool_call)
            // x3 on top of per-example loss normalization.
            let zero: Vec<Example> = train_tasks.iter()
                .filter(|t| matches!(t.family, "arithmetic" | "copy" | "tool_call"))
                .map(|t| t.example(&tok)).collect();
            eprintln!("oversampling {} zero-family examples x2 extra", zero.len());
            pool.extend(zero.iter().cloned());
            pool.extend(zero.iter().cloned());
            let untrained = if flag(&args, "--skip-untrained") { serde_json::json!({"skipped": true}) } else { eval_all(&model, "untrained") };
            let held_tasks = gen_tasks(240, true, 999_999);
            let held_ex: Vec<Example> = held_tasks.iter().map(|t| t.example(&tok)).collect();
            let rep = if eval_every > 0 {
                train_with_eval_ckpt(&mut model, &pool, steps, batch, lr, 42, 100, &held_ex, eval_every, &out)
            } else {
                train(&mut model, &pool, steps, batch, lr, 42, 100)
            };
            eprintln!("trained {} steps, final batch loss {:.4}, {} tokens, {:.1}s best {}@{:.4} final_heldout {:.4}",
                rep.steps, rep.final_loss, rep.tokens, rep.seconds, rep.best_step, rep.best_heldout_loss, rep.final_heldout_loss);
            let trained_final = eval_all(&model, "trained-final");
            // Best-checkpoint selection: swap in best params, eval, keep best
            // as the saved checkpoint; final metrics stay in the report.
            let trained = if !rep.best_params.is_empty() && rep.best_step < steps {
                model.params = rep.best_params.clone();
                eval_all(&model, "trained-best")
            } else { trained_final.clone() };
            let ckpt_bytes = save_checkpoint(&model, &out).expect("save checkpoint");
            let report = serde_json::json!({
                "config": {
                    "hidden": model.cfg.hidden, "layers": model.cfg.layers,
                    "basis_k": model.cfg.basis_k, "rank": model.cfg.rank,
                    "emb_dim": model.cfg.emb_dim, "dense": model.cfg.dense, "loops": model.cfg.loops, "random_loops": model.cfg.random_loops, "adaptive_halting": model.cfg.adaptive_halting,
                    "vocab": model.cfg.vocab, "loops": model.cfg.loops, "adaptive_halting": model.cfg.adaptive_halting, "tokenizer_merges": tok.merges().len(), "tokenizer_bytes": tokenizer_bytes(&model), "seed": model.cfg.seed,
                },
                "learned_params": model.learned_params(),
                "chimera_schedule": model.chimera_schedule(),
                "state_bytes_per_agent": model.state_bytes_per_agent(),
                "heads": model.cfg.heads,
                "learned_bytes": model.learned_bytes(),
                "logical_generated_weights": model.logical_weights,
                "checkpoint_bytes": ckpt_bytes,
                "checkpoint_path": out,
                "train_steps": rep.steps, "train_batch": batch, "train_lr": lr,
                "train_tokens": rep.tokens, "train_seconds": rep.seconds,
                "final_batch_loss": rep.final_loss,
                "data": "procedurally generated tasks (disjoint held-out pools/seeds) + repo README/docs text; no external weights/corpus",
                "untrained": untrained,
                "trained": trained,
                "trained_final": trained_final,
                "curve": rep.curve.iter().map(|(st, tl, hl)| serde_json::json!({"step": st, "train_loss": tl, "heldout_loss": hl})).collect::<Vec<_>>(),
                "best_step": rep.best_step,
                "best_heldout_loss": rep.best_heldout_loss,
                "final_heldout_loss": rep.final_heldout_loss,
                "pool_examples": pool.len(),
                "peak_rss_kib_train_process": keimkern_studio::keimkern::peak_rss_kib(),
            });
            if let Some(path) = arg(&args, "--report") {
                std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
                eprintln!("report written to {path}");
            }
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        "eval" => {
            let ckpt = arg(&args, "--checkpoint").expect("--checkpoint required");
            let model = load_checkpoint(&ckpt).expect("load checkpoint");
            let report = eval_all(&model, "eval");
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            if let Some(patch_out) = arg(&args, "--patch-out") {
                // Model patch proposals for eval/ held-out code_patch tasks,
                // for eval/run_patch_harness.py (compiler/test feedback loop).
                let text = std::fs::read_to_string("eval/heldout_tasks.jsonl").unwrap_or_default();
                let mut lines = Vec::new();
                for line in text.lines() {
                    let v: serde_json::Value = serde_json::from_str(line).unwrap();
                    if v["family"].as_str() == Some("code_patch") {
                        let prompt = v["prompt"].as_str().unwrap_or("");
                        let patch = generate(&model, ROLE_CODE, prompt, 90);
                        lines.push(serde_json::json!({
                            "id": v["id"], "patch": patch,
                        }).to_string());
                    }
                }
                std::fs::write(&patch_out, lines.join("\n") + "\n").unwrap();
                eprintln!("wrote {} patch proposals to {patch_out}", lines.len());
            }
        }
        "bench" => {
            let ckpt = arg(&args, "--checkpoint").expect("--checkpoint required");
            let n: usize = arg(&args, "--bytes").and_then(|s| s.parse().ok()).unwrap_or(200);
            let mut model = load_checkpoint(&ckpt).expect("load checkpoint");
            if let Some(l) = arg(&args, "--loops").and_then(|s| s.parse::<usize>().ok()) { model.cfg.loops = l; }
            if flag(&args, "--adaptive") { model.cfg.adaptive_halting = true; }
            let prompt = "Name: Ada. City: Paris. Color: red. Age: 30.\nQ: What city?\nA: ";
            let tok = model.tokenizer.clone().expect("model tokenizer");
            let prompt_tokens = tok.encode(prompt);
            let start = Instant::now();
            let mut st = model.new_state(ROLE_CHAT);
            let mut logits = Vec::new();
            for t in &prompt_tokens {
                logits = model.step(&mut st, *t);
            }
            let prompt_secs = start.elapsed().as_secs_f64();
            let gen_start = Instant::now();
            let mut produced_tokens = 0usize;
            let mut produced_bytes = 0usize;
            for _ in 0..n {
                let next = logits.iter().enumerate()
                    .filter(|(i, _)| *i > 0 && tok.vocabulary()[*i].chars().all(|c| c == '\n' || (' '..='~').contains(&c)))
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i).unwrap_or(1);
                produced_bytes += tok.decode(&[next]).len();
                logits = model.step(&mut st, next);
                produced_tokens += 1;
            }
            let gen_secs = gen_start.elapsed().as_secs_f64();
            println!("{}", serde_json::json!({
                "checkpoint": ckpt,
                "vocab": model.cfg.vocab, "loops": model.cfg.loops, "adaptive_halting": model.cfg.adaptive_halting,
                "learned_bytes": model.learned_bytes(),
                "tokenizer_bytes": tokenizer_bytes(&model),
                "logical_generated_weights": model.logical_weights,
                "chimera_schedule": model.chimera_schedule(),
                "state_bytes_per_agent": model.state_bytes_per_agent(),
                "prompt_bytes": prompt.len(),
                "prompt_tokens": prompt_tokens.len(),
                "prompt_seconds": prompt_secs,
                "generated_tokens": produced_tokens,
                "generated_bytes_equiv": produced_bytes,
                "generate_seconds": gen_secs,
                "tokens_per_sec": produced_tokens as f64 / gen_secs,
                "bytes_per_sec_equiv": produced_bytes as f64 / gen_secs,
                "peak_rss_kib": keimkern_studio::keimkern::peak_rss_kib(),
            }));
        }
        "generate" => {
            let ckpt = arg(&args, "--checkpoint").expect("--checkpoint required");
            let role: usize = arg(&args, "--role").and_then(|s| s.parse().ok()).unwrap_or(0);
            let prompt = arg(&args, "--prompt").unwrap_or_default();
            let model = load_checkpoint(&ckpt).expect("load checkpoint");
            println!("{}", generate(&model, role, &prompt, 120));
        }

        "fixtures" => {
            // Local synthetic fixtures only — no external weights downloaded.
            let dir = arg(&args, "--dir").unwrap_or_else(|| "fixtures".into());
            std::fs::create_dir_all(&dir).unwrap();
            let mut rng = Rng::new(42);
            let tensors = vec![
                Tensor { name: "sm.q".into(), shape: vec![128, 128], data: (0..16384).map(|_| rng.gauss() * 0.08).collect() },
                Tensor { name: "ttt.v".into(), shape: vec![128, 128], data: (0..16384).map(|_| rng.gauss() * 0.08).collect() },
                Tensor { name: "head".into(), shape: vec![1024, 128], data: (0..131072).map(|_| rng.gauss() * 0.03).collect() },
            ];
            std::fs::write(format!("{dir}/demo.safetensors"), write_safetensors(&tensors)).unwrap();
            eprintln!("fixtures written to {dir}/demo.safetensors (synthetic)");
        }
        "chat" => {
            // Core conversation inference: streaming + sampling + persistent
            // Chimera state across two turns (headless GUI-panel equivalent).
            let ckpt = arg(&args, "--checkpoint").unwrap_or_else(|| "keimkern-scaled.ckpt".into());
            let model = load_checkpoint(&ckpt).expect("load checkpoint");
            let mut state = model.new_state(ROLE_CHAT);
            let params = SamplingParams {
                temperature: arg(&args, "--temp").and_then(|s| s.parse().ok()).unwrap_or(0.0),
                max_tokens: arg(&args, "--max-new").and_then(|s| s.parse().ok()).unwrap_or(40),
                ..Default::default()
            };
            for (i, prompt) in [
                arg(&args, "--prompt").unwrap_or_else(|| "Q: What is 2 + 2? A:".into()),
                arg(&args, "--prompt2").unwrap_or_else(|| "Q: And 3 + 3? A:".into()),
            ].iter().enumerate() {
                print!("turn{} prompt={prompt:?} -> ", i + 1);
                use std::io::Write;
                let rep = generate_streaming(&model, &mut state, Some(ROLE_CHAT),
                    &format!("{prompt}"), &params, |piece| {
                        print!("{piece}");
                        std::io::stdout().flush().ok();
                        true
                    });
                println!("\n  [{} tokens, {:.1} tok/s, state {} B/agent, stopped {}]",
                    rep.tokens, rep.tok_per_sec, rep.state_bytes, rep.stopped_by);
            }
        }
        _ => {
            eprintln!("usage: keimkern train|eval|bench|generate|fixtures|chat (see examples/keimkern.rs)");
            std::process::exit(2);
        }
    }
}
