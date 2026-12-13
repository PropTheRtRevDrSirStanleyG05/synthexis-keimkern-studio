//! Headless KeimKern core CLI (GUI remains the product surface; this is the
//! verification path). Usage:
//!   keimkern train [--steps N] [--batch N] [--lr F] [--dense-matched]
//!                  [--out checkpoint] [--report report.json]
//!   keimkern eval --checkpoint PATH [--patch-out outputs.jsonl]
//!   keimkern bench --checkpoint PATH [--tokens N]
//!   keimkern generate --checkpoint PATH --role N --prompt TEXT
use seedcore_lab::keimkern::*;
use seedcore_lab::seedify::*;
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
                "peak_rss_kib_train_process": seedcore_lab::keimkern::peak_rss_kib(),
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
                "peak_rss_kib": seedcore_lab::keimkern::peak_rss_kib(),
            }));
        }
        "generate" => {
            let ckpt = arg(&args, "--checkpoint").expect("--checkpoint required");
            let role: usize = arg(&args, "--role").and_then(|s| s.parse().ok()).unwrap_or(0);
            let prompt = arg(&args, "--prompt").unwrap_or_default();
            let model = load_checkpoint(&ckpt).expect("load checkpoint");
            println!("{}", generate(&model, role, &prompt, 120));
        }

        "mechanisms-demo" => {
            // Synthetic/local fixtures only. Demonstrates: multi-teacher
            // distillation vs single-teacher controls, seedified library +
            // router, same-architecture weight merging (linear/TIES/DARE +
            // mismatch refusal), fit-from-merged -> multi-teacher chain.
            use seedcore_lab::library::*;
            let steps: usize = arg(&args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(150);
            let train_tasks = gen_tasks(6000, false, 777);
            let tok_text: String = train_tasks.iter().take(3000)
                .map(|t| format!("{}{}\n", t.prompt, t.answer)).collect();
            let tok = train_tokenizer(&tok_text, 1024).expect("tokenizer");
            let mk_student = |tok: &seedcore_lab::tokenizer::BpeTokenizer| {
                let mut cfg = KeimConfig::default();
                cfg.vocab = tok.vocabulary().len();
                let mut m = KeimModel::new(cfg);
                m.tokenizer = Some(tok.clone());
                m
            };
            let fam_records = |tasks: &[Task], fams: &[&str]| -> Vec<(Example, SoftTargets)> {
                tasks.iter().filter(|t| fams.contains(&t.family))
                    .map(|t| (t.example(&tok), Vec::new())).collect()
            };
            let held_tasks = gen_tasks(600, true, 555_555);
            let fam_held = |fams: &[&str]| -> Vec<Example> {
                held_tasks.iter().filter(|t| fams.contains(&t.family))
                    .map(|t| t.example(&tok)).collect()
            };
            let teacher_a = TeacherSpec {
                name: "teacher-arith-recall".into(), source_type: "teacher-jsonl".into(), weight: 1.0,
                records: fam_records(&train_tasks, &["arithmetic", "recall", "copy"]),
                heldout: fam_held(&["arithmetic", "recall", "copy"]),
            };
            let teacher_b = TeacherSpec {
                name: "teacher-code-tool".into(), source_type: "keimkern-checkpoint".into(), weight: 1.0,
                records: fam_records(&train_tasks, &["code_patch", "tool_call", "instruction"]),
                heldout: fam_held(&["code_patch", "tool_call", "instruction"]),
            };
            // Dedup/conflict demo.
            let (kept, dropped) = dedup_teacher_records(vec![
                ("a".into(), "Q: 2+2=\nA: ".into(), "4".into()),
                ("b".into(), "Q: 2+2=\nA: ".into(), "4".into()),
                ("c".into(), "Q: 2+2=\nA: ".into(), "5".into()),
            ]);
            let all_held: Vec<Example> = held_tasks.iter().map(|t| t.example(&tok)).collect();
            let mut results = serde_json::Map::new();
            for (label, teachers) in [
                ("single_a", vec![&teacher_a]),
                ("single_b", vec![&teacher_b]),
            ] {
                let mut student = mk_student(&tok);
                let owned: Vec<TeacherSpec> = teachers.iter().map(|t| TeacherSpec {
                    name: t.name.clone(), source_type: t.source_type.clone(), weight: t.weight,
                    records: t.records.clone(), heldout: t.heldout.clone(),
                }).collect();
                let rep = train_multi_distill(&mut student, &owned, 1.0, steps, 32, 4e-3, 5, 0);
                let (hl, _) = eval_loss_fast(&student, &all_held);
                results.insert(label.into(), serde_json::json!({
                    "heldout_loss_all": hl,
                    "per_teacher": rep.per_teacher.iter().map(|(n, b, a)| serde_json::json!({"teacher": n, "before": b, "after": a})).collect::<Vec<_>>(),
                }));
            }
            let mut student = mk_student(&tok);
            let both = vec![
                TeacherSpec { name: teacher_a.name.clone(), source_type: teacher_a.source_type.clone(), weight: 1.0, records: teacher_a.records.clone(), heldout: teacher_a.heldout.clone() },
                TeacherSpec { name: teacher_b.name.clone(), source_type: teacher_b.source_type.clone(), weight: 1.0, records: teacher_b.records.clone(), heldout: teacher_b.heldout.clone() },
            ];
            let rep = train_multi_distill(&mut student, &both, 1.0, steps, 32, 4e-3, 5, 0);
            let (hl, _) = eval_loss_fast(&student, &all_held);
            results.insert("multi".into(), serde_json::json!({
                "heldout_loss_all": hl,
                "per_teacher": rep.per_teacher.iter().map(|(n, b, a)| serde_json::json!({"teacher": n, "before": b, "after": a})).collect::<Vec<_>>(),
            }));

            // Library + router demo.
            let mut lib = Library::default();
            for (id, roles, bytes, cos, params) in [
                ("general-7b", vec!["general"], 2_600_000_000usize, 0.98, 7_000_000_000usize),
                ("coder-3b", vec!["coding", "tool"], 1_100_000_000, 0.97, 3_000_000_000),
                ("coder-32b", vec!["coding"], 12_000_000_000, 0.99, 32_000_000_000),
                ("reasoner-14b", vec!["reasoning", "general"], 5_200_000_000, 0.985, 14_000_000_000),
            ] {
                lib.upsert(LibraryEntry {
                    id: id.into(), name: id.into(), source_model: id.into(), family: "synthetic".into(),
                    params, bits_per_weight: 3.0, license: "synthetic-fixture".into(),
                    roles: roles.iter().map(|s| s.to_string()).collect(),
                    path: format!("{id}.keimseed"), checkpoint_bytes: bytes,
                    recon_mse: 0.001, recon_cosine: cos, context_tokens: 32768,
                });
            }
            let lib_path = arg(&args, "--library").unwrap_or_else(|| "keimkern-library.json".into());
            lib.save(&lib_path).expect("save library");
            let (routed, reason) = route(&lib, &RouteRequest {
                role: "coding".into(), max_checkpoint_bytes: 8_000_000_000, min_context_tokens: 8192,
            }).expect("route");

            // Weight merging demo (same architecture) + mismatch refusal.
            let mut rng = Rng::new(123);
            let mk_tensors = |rng: &mut Rng, delta: f32| -> Vec<Tensor> {
                vec![
                    Tensor { name: "sm.q".into(), shape: vec![128, 128],
                        data: (0..16384).map(|_| rng.gauss() * 0.08 + delta).collect() },
                    Tensor { name: "head".into(), shape: vec![tok.vocabulary().len(), 128],
                        data: (0..tok.vocabulary().len() * 128).map(|_| rng.gauss() * 0.03).collect() },
                ]
            };
            let parent_a = mk_tensors(&mut rng, 0.0);
            let parent_b: Vec<Tensor> = parent_a.iter().map(|t| Tensor {
                name: t.name.clone(), shape: t.shape.clone(),
                data: t.data.iter().map(|v| v + rng.gauss() * 0.02).collect(),
            }).collect();
            let mut merge_results = serde_json::Map::new();
            let mut merged_tensors = Vec::new();
            for (label, method) in [
                ("linear", MergeMethod::Linear),
                ("ties", MergeMethod::Ties { density: 0.2 }),
                ("dare", MergeMethod::Dare { drop: 0.5, seed: 7 }),
            ] {
                let (merged, mrep) = merge_tensors(&[parent_a.clone(), parent_b.clone()], &[1.0, 1.0], method)
                    .expect("merge");
                if label == "linear" { merged_tensors = merged.clone(); }
                merge_results.insert(label.into(), serde_json::json!({
                    "tensors": mrep.tensors, "weights": mrep.weights,
                    "vs_parents": mrep.vs_parents.iter().map(|(i, mse, cos)| serde_json::json!({"parent": i, "mse": mse, "cosine": cos})).collect::<Vec<_>>(),
                }));
            }
            let bad = vec![Tensor { name: "other".into(), shape: vec![4], data: vec![0.0; 4] }];
            let mismatch_refused = merge_tensors(&[parent_a.clone(), bad], &[1.0, 1.0], MergeMethod::Linear).is_err();

            // Fit-from-merged -> multi-teacher chain.
            let mut fitted = mk_student(&tok);
            let (held_before, _) = eval_loss_fast(&fitted, &all_held);
            let mut fit_notes = Vec::new();
            for t in &merged_tensors {
                match fitted.fit_projection(&t.name, &t.data, 8) {
                    Ok((b, a)) => fit_notes.push(serde_json::json!({"tensor": t.name, "mse_before": b, "mse_after": a})),
                    Err(e) => fit_notes.push(serde_json::json!({"tensor": t.name, "error": e})),
                }
            }
            let (held_after_fit, _) = eval_loss_fast(&fitted, &all_held);
            let rep2 = train_multi_distill(&mut fitted, &both, 1.0, steps, 32, 4e-3, 5, 0);
            let (held_after_chain, _) = eval_loss_fast(&fitted, &all_held);

            let report = serde_json::json!({
                "demo": "synthetic/local fixtures only; no external weights",
                "steps_per_student": steps,
                "dedup": {"kept": kept.len(), "conflicts_dropped": dropped},
                "distillation": results,
                "library": {"path": lib_path, "entries": lib.entries.len(),
                    "routed_coding_under_8gb": routed.id, "reason": reason},
                "merge": merge_results,
                "merge_mismatch_refused": mismatch_refused,
                "fit_chain": {"fit": fit_notes, "heldout_before": held_before,
                    "heldout_after_fit": held_after_fit, "heldout_after_distill": held_after_chain,
                    "per_teacher": rep2.per_teacher.iter().map(|(n, b, a)| serde_json::json!({"teacher": n, "before": b, "after": a})).collect::<Vec<_>>()},
                "peak_rss_kib": seedcore_lab::keimkern::peak_rss_kib(),
            });
            if let Some(path) = arg(&args, "--report") {
                std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
                eprintln!("report written to {path}");
            }
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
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
            std::fs::write(format!("{dir}/demo.gguf"), write_gguf_fixture(&tensors[..2], &[8, 1])).unwrap();
            eprintln!("fixtures written to {dir}/demo.safetensors and {dir}/demo.gguf (synthetic)");
        }
        "seedify" => {
            let input = arg(&args, "--input").expect("--input required");
            let out = arg(&args, "--out").unwrap_or_else(|| "seedified.keimseed".into());
            let source_bytes = std::fs::metadata(&input).map(|m| m.len() as usize).unwrap_or(0);
            let tensors = match parse_model_file(&input) {
                Ok(t) => t,
                Err(e) => { eprintln!("seedify error: {e}"); std::process::exit(1); }
            };
            let cfg = SeedifyConfig {
                block: arg(&args, "--block").and_then(|s| s.parse().ok()).unwrap_or(64),
                basis_k: arg(&args, "--basis-k").and_then(|s| s.parse().ok()).unwrap_or(4),
                candidates: arg(&args, "--candidates").and_then(|s| s.parse().ok()).unwrap_or(128),
                ..SeedifyConfig::default()
            };
            let start = Instant::now();
            let (ckpt, report) = seedify(&tensors, &cfg, source_bytes);
            let seedify_secs = start.elapsed().as_secs_f64();
            std::fs::write(&out, serialize_seed_checkpoint(&ckpt)).unwrap();
            // Reconstruction throughput, tile-by-tile.
            let start = Instant::now();
            let mut tile = vec![0.0f32; cfg.block];
            let mut checksum = 0.0f64;
            for ti in 0..ckpt.tensors.len() {
                for b in 0..ckpt.tensors[ti].blocks.len() {
                    reconstruct_block(&ckpt, ti, b, &mut tile);
                    checksum += tile[0] as f64;
                }
            }
            let recon_secs = start.elapsed().as_secs_f64();
            println!("{}", serde_json::json!({
                "input": input, "output": out,
                "license_note": "derivative of source weights; source license travels",
                "runnable_in": "reconstruction/export to Safetensors; no arbitrary-architecture inference claimed",
                "source_bytes": report.source_bytes,
                "seed_checkpoint_bytes": report.checkpoint_bytes,
                "weights": report.weights,
                "bits_per_weight": report.bits_per_weight,
                "mse": report.mse, "cosine": report.cosine,
                "per_tensor": report.per_tensor.iter().map(|(n,m,c)| serde_json::json!({"name":n,"mse":m,"cosine":c})).collect::<Vec<_>>(),
                "seedify_seconds": seedify_secs,
                "reconstruct_seconds": recon_secs,
                "reconstruct_weights_per_sec": report.weights as f64 / recon_secs.max(1e-9),
                "peak_rss_kib": seedcore_lab::keimkern::peak_rss_kib(),
                "checksum": checksum,
            }));
        }
        "reconstruct" => {
            let input = arg(&args, "--input").expect("--input required (.keimseed)");
            let out = arg(&args, "--out").unwrap_or_else(|| "reconstructed.safetensors".into());
            let bytes = std::fs::read(&input).expect("read seed checkpoint");
            let ckpt = deserialize_seed_checkpoint(&bytes).expect("parse seed checkpoint");
            let tensors: Vec<Tensor> = (0..ckpt.tensors.len()).map(|i| reconstruct_tensor(&ckpt, i)).collect();
            std::fs::write(&out, write_safetensors(&tensors)).unwrap();
            eprintln!("reconstructed {} tensors -> {out}", tensors.len());
        }
        "distill" => {
            // Teacher: --teacher-jsonl (prompt/answer[/topk]) or --teacher-ckpt
            // (larger KeimKern checkpoint teaches via greedy answers + top-k).
            let steps: usize = arg(&args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(300);
            let kl: f32 = arg(&args, "--kl-weight").and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let mut records: Vec<(String, String, Vec<Vec<(String, f32)>>)> = Vec::new();
            let mut teacher_model: Option<KeimModel> = None;
            if let Some(path) = arg(&args, "--teacher-jsonl") {
                for line in std::fs::read_to_string(&path).expect("teacher jsonl").lines() {
                    let v: serde_json::Value = serde_json::from_str(line).unwrap();
                    let topk: Vec<Vec<(String, f32)>> = v["topk"].as_array().map(|arr| arr.iter().map(|pos| {
                        pos.as_array().map(|items| items.iter().map(|it| {
                            (it[0].as_str().unwrap_or("").to_string(), it[1].as_f64().unwrap_or(0.0) as f32)
                        }).collect()).unwrap_or_default()
                    }).collect()).unwrap_or_default();
                    records.push((v["prompt"].as_str().unwrap_or("").into(), v["answer"].as_str().unwrap_or("").into(), topk));
                }
            } else if let Some(path) = arg(&args, "--teacher-ckpt") {
                teacher_model = Some(load_checkpoint(&path).expect("teacher checkpoint"));
            } else {
                eprintln!("distill requires --teacher-jsonl or --teacher-ckpt");
                std::process::exit(2);
            }
            // Student tokenizer: teacher's if checkpoint, else trained on teacher text.
            let tok = if let Some(tm) = &teacher_model {
                tm.tokenizer.clone().unwrap()
            } else {
                let text: String = records.iter().map(|(p, a, _)| format!("{p}{a}\n")).collect();
                train_tokenizer(&text, 1024).expect("tokenizer")
            };
            if let Some(tm) = &teacher_model {
                for task in gen_tasks(800, false, 777) {
                    let prompt_tokens = tok.encode(&task.prompt);
                    let mut st = tm.new_state(task.role);
                    let mut logits = Vec::new();
                    for t in &prompt_tokens { logits = tm.step(&mut st, *t); }
                    let mut answer = String::new();
                    let mut topk: Vec<Vec<(String, f32)>> = Vec::new();
                    for _ in 0..40 {
                        let max = logits.iter().cloned().fold(f32::MIN, f32::max);
                        let sum: f64 = logits.iter().map(|v| (*v - max).exp() as f64).sum();
                        let mut idx: Vec<usize> = (0..logits.len()).collect();
                        idx.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
                        topk.push(idx[..8].iter().map(|i| (tok.decode(&[*i]), ((logits[*i] - max).exp() as f64 / sum) as f32)).collect());
                        let next = idx[0];
                        let piece = tok.decode(&[next]);
                        if piece.contains('\n') { break; }
                        answer.push_str(&piece);
                        logits = tm.step(&mut st, next);
                    }
                    if !answer.is_empty() { records.push((task.prompt.clone(), answer, topk)); }
                }
            }
            let pool: Vec<(Example, SoftTargets)> = records.iter().map(|(prompt, answer, topk)| {
                let task = Task { family: "distill", prompt: prompt.clone(), answer: answer.clone(), role: ROLE_CHAT };
                let ex = task.example(&tok);
                let prompt_len = tok.encode(prompt).len();
                let soft: SoftTargets = topk.iter().enumerate().filter_map(|(i, items)| {
                    let pairs: Vec<(usize, f32)> = items.iter().filter_map(|(text, q)| {
                        let ids = tok.encode(text);
                        if ids.len() == 1 { Some((ids[0], *q)) } else { None }
                    }).collect();
                    if pairs.is_empty() { None } else { Some((prompt_len - 1 + i, pairs)) }
                }).collect();
                (ex, soft)
            }).collect();
            let held = gen_tasks(240, true, 999_999);
            let held_ex: Vec<Example> = held.iter().map(|t| t.example(&tok)).collect();
            let make_student = || {
                let mut m = KeimModel::new(KeimConfig::default());
                m.tokenizer = Some(tok.clone());
                m
            };
            let mut control = make_student();
            let (ctrl_before, _) = eval_loss_fast(&control, &held_ex);
            train(&mut control, &pool.iter().map(|(e, _)| e.clone()).collect::<Vec<_>>(), steps, 32, 0.004, 5, 0);
            let (ctrl_after, _) = eval_loss_fast(&control, &held_ex);
            let mut student = make_student();
            train_distill(&mut student, &pool, kl, steps, 32, 0.004, 5, 0);
            let (dist_after, _) = eval_loss_fast(&student, &held_ex);
            if let Some(out) = arg(&args, "--out") { save_checkpoint(&student, &out).unwrap(); }
            println!("{}", serde_json::json!({
                "teacher_records": records.len(), "steps": steps, "kl_weight": kl,
                "heldout_loss_before": ctrl_before,
                "heldout_loss_control_ce_only": ctrl_after,
                "heldout_loss_distilled": dist_after,
            }));
        }
        "fit" => {
            // Middle path: fit alpha/U/V to imported tensors matching core
            // projection shapes, then optionally fine-tune by distillation.
            let input = arg(&args, "--input").expect("--input required");
            let tensors = match parse_model_file(&input) {
                Ok(t) => t,
                Err(e) => { eprintln!("fit error: {e}"); std::process::exit(1); }
            };
            let mut model = if let Some(ckpt) = arg(&args, "--student-ckpt") {
                load_checkpoint(&ckpt).expect("student checkpoint")
            } else {
                let text: String = gen_tasks(500, false, 1).iter().map(|t| format!("{}{}\n", t.prompt, t.answer)).collect();
                let mut m = KeimModel::new(KeimConfig::default());
                m.tokenizer = Some(train_tokenizer(&text, 1024).expect("tokenizer"));
                m
            };
            let tok = model.tokenizer.clone().unwrap();
            let held = gen_tasks(240, true, 999_999);
            let held_ex: Vec<Example> = held.iter().map(|t| t.example(&tok)).collect();
            let (loss_before, _) = eval_loss_fast(&model, &held_ex);
            let mut fits = Vec::new();
            for t in &tensors {
                match model.fit_projection(&t.name, &t.data, 8) {
                    Ok((before, after)) => fits.push(serde_json::json!({"name": t.name, "mse_before": before, "mse_after_fit": after})),
                    Err(e) => eprintln!("skip {}: {e}", t.name),
                }
            }
            let (loss_after_fit, _) = eval_loss_fast(&model, &held_ex);
            let mut loss_after_ft = None;
            if let Some(path) = arg(&args, "--teacher-jsonl") {
                let steps: usize = arg(&args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(300);
                let pool: Vec<(Example, SoftTargets)> = std::fs::read_to_string(&path).expect("teacher jsonl")
                    .lines().map(|line| {
                        let v: serde_json::Value = serde_json::from_str(line).unwrap();
                        let task = Task { family: "distill", prompt: v["prompt"].as_str().unwrap_or("").into(),
                                          answer: v["answer"].as_str().unwrap_or("").into(), role: ROLE_CHAT };
                        (task.example(&tok), Vec::new())
                    }).collect();
                train_distill(&mut model, &pool, 1.0, steps, 32, 0.004, 5, 0);
                loss_after_ft = Some(eval_loss_fast(&model, &held_ex).0);
                // MSE after fine-tune per fitted projection
                for (i, t) in tensors.iter().enumerate() {
                    if let Some(w) = model.projection_matrix(&t.name) {
                        let mse = w.iter().zip(t.data.iter()).map(|(a,b)| (*a-*b) as f64 * (*a-*b) as f64).sum::<f64>() / t.data.len() as f64;
                        if i < fits.len() { fits[i]["mse_after_finetune"] = serde_json::json!(mse); }
                    }
                }
            }
            if let Some(out) = arg(&args, "--out") { save_checkpoint(&model, &out).unwrap(); }
            println!("{}", serde_json::json!({
                "fits": fits,
                "heldout_loss_random_init": loss_before,
                "heldout_loss_after_fit": loss_after_fit,
                "heldout_loss_after_finetune": loss_after_ft,
            }));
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
        "teacher-generate" => {
            let sidecar = arg(&args, "--sidecar")
                .unwrap_or_else(|| "/home/hatch/workspace/seedify-library/teachers/SmolLM2-135M".into());
            let prompt = arg(&args, "--prompt").unwrap_or_else(|| "What is the capital of France?".into());
            let max_new: usize = arg(&args, "--max-new").and_then(|s| s.parse().ok()).unwrap_or(48);
            match seedcore_lab::teacher::LlamaTeacher::load(&sidecar) {
                Ok((teacher, sc)) => {
                    let ids = teacher.chat_prompt(&sc, &prompt);
                    eprintln!("prompt tokens: {} load {:.2}s weights {}", ids.len(), teacher.load_seconds, teacher.weights);
                    let (text, topk, n, secs) = teacher.generate(&ids, max_new, sc.eos_id, 5);
                    println!("{text}");
                    eprintln!("generated {n} tokens in {secs:.2}s ({:.2} tok/s) top1 first: {:?}",
                        n as f64 / secs.max(1e-9), topk.first());
                }
                Err(e) => { eprintln!("teacher-generate error: {e}"); std::process::exit(1); }
            }
        }
        "direct-fit" => {
            let sidecar = arg(&args, "--sidecar")
                .unwrap_or_else(|| "/home/hatch/workspace/seedify-library/teachers/SmolLM2-135M".into());
            let records = arg(&args, "--records").unwrap_or_else(|| "teacher-records.jsonl".into());
            match seedcore_lab::teacher::run_direct_fit(&sidecar, &records) {
                Ok(rep) => println!("{}", serde_json::to_string_pretty(&rep).unwrap()),
                Err(e) => { eprintln!("direct-fit error: {e}"); std::process::exit(1); }
            }
        }
        "teacher-pipeline" => {
            // Seedified library model teaches the core end-to-end:
            // reconstruct .keimseed -> native Llama teacher generation ->
            // teacher JSONL -> multi-teacher distillation vs control.
            let sidecar = arg(&args, "--sidecar")
                .unwrap_or_else(|| "/home/hatch/workspace/seedify-library/teachers/SmolLM2-135M".into());
            let cfg = seedcore_lab::teacher::PipelineConfig {
                sidecar_dir: sidecar,
                out_jsonl: arg(&args, "--out-jsonl").unwrap_or_else(|| "teacher-records.jsonl".into()),
                out_checkpoint: arg(&args, "--out").unwrap_or_else(|| "keimkern-teacher-distilled.ckpt".into()),
                n_general: arg(&args, "--n-general").and_then(|s| s.parse().ok()).unwrap_or(32),
                n_procedural: arg(&args, "--n-procedural").and_then(|s| s.parse().ok()).unwrap_or(48),
                max_new_tokens: arg(&args, "--max-new").and_then(|s| s.parse().ok()).unwrap_or(48),
                steps: arg(&args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(200),
                student_vocab: arg(&args, "--vocab").and_then(|s| s.parse().ok()).unwrap_or(1024),
                reuse_records: flag(&args, "--reuse-records"),
            };
            match seedcore_lab::teacher::run_teacher_pipeline(&cfg) {
                Ok(rep) => {
                    let json = serde_json::to_string_pretty(&rep).unwrap();
                    if let Some(path) = arg(&args, "--report") {
                        std::fs::write(&path, &json).expect("write report");
                    }
                    println!("{json}");
                }
                Err(e) => { eprintln!("teacher-pipeline error: {e}"); std::process::exit(1); }
            }
        }
        _ => {
            eprintln!("usage: keimkern train|eval|bench|generate|teacher-pipeline (see examples/keimkern.rs)");
            std::process::exit(2);
        }
    }
}
