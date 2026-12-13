//! Library-ops demo + standalone test harness for the update
//! channel, provenance dashboard, and evaluation harness modules.
//! Run:  cargo run --release --example library_ops_demo [library_dir] [out_dir]
//! Test: cargo test --example library_ops_demo
//!
//! Uses the registered library modules. The demo reads the real
//! seedify-library manifest/enumeration/prune files and
//! eval/heldout_tasks.jsonl, runs the eval harness with the empty
//! baseline, oracle sanity predictor, AND the real cascade+core
//! predictor (checkpoint: $KEIMKERN_CHECKPOINT or
//! keimkern-scaled.ckpt; predictions exported as JSONL so
//! eval/run_patch_harness.py can execution-score code_patch), and
//! exercises the update channel on a local file:// fixture.

use seedcore_lab::{combined, eval_harness, provenance, update_channel};

use combined::{model_entry_from_tensors, LayerRegistry};
use seedcore_lab::seedify::open_seed_file;
use std::path::Path;

fn run_one(
    reg: &LayerRegistry,
    tasks: &[eval_harness::EvalTask],
    label: &str,
    predictor: &mut dyn FnMut(&eval_harness::EvalTask) -> eval_harness::Prediction,
    out_dir: &str,
    batch_nll: Option<f64>,
) {
    let mut report = eval_harness::run_eval(
        &eval_harness::EvalConfig::default(),
        reg,
        tasks,
        label,
        predictor,
    );
    if report.mean_nll.is_none() {
        if let Some(nll) = batch_nll {
            report.mean_nll = Some(nll);
            report.perplexity = Some(nll.exp());
            report.notes.push(
                "mean_nll is token-weighted core gold-answer NLL (batch_answer_nll), scoring-only"
                    .into(),
            );
        }
    }
    println!(
        "  [{label}] exact-match {:?}, tiers {:?}, mean_nll {:?}, selector {:.1} us/call, {:.0} tasks/s",
        report.overall_exact_match.map(|x| format!("{x:.3}")),
        report.predictor_tiers,
        report.mean_nll.map(|x| format!("{x:.4}")),
        report.selector_us_per_call,
        report.predictor_tasks_per_s
    );
    for (fam, sc) in &report.per_family {
        println!(
            "    {fam}: {}/{} correct, {} unscored",
            sc.correct, sc.scored, sc.unscored
        );
    }
    for row in &report.budget_rows {
        println!(
            "    budget {:.2} GB cap {:.1}B: backbone {:?} {}/{} layers, working set {:.1} MB, active {:.3}B, violations {:?}",
            row.budget_bytes as f64 / 1e9,
            row.active_cap_params as f64 / 1e9,
            row.backbone,
            row.layers_selected,
            row.layers_total,
            row.working_set_seed_bytes as f64 / 1e6,
            row.active_params as f64 / 1e9,
            row.violations
        );
    }
    match eval_harness::write_report(&report, Path::new(out_dir)) {
        Ok((j, m)) => println!("    wrote {} + {}", j.display(), m.display()),
        Err(e) => println!("    report write failed: {e}"),
    }
}

fn main() {
    let lib_dir = std::env::args().nth(1).unwrap_or_else(|| {
        format!("{}/workspace/seedify-library", std::env::var("HOME").unwrap_or_default())
    });
    let out_dir = std::env::args().nth(2).unwrap_or_else(|| "/tmp/keim-library-ops".into());
    let dir = Path::new(&lib_dir);
    std::fs::create_dir_all(&out_dir).expect("out dir");

    // ---- 1. Provenance / license dashboard on the real library.
    match provenance::load_dashboard(
        &dir.join("manifest.jsonl"),
        Some(&dir.join("enumeration.json")),
        Some(&dir.join("prune-recommendation.json")),
    ) {
        Ok(dash) => {
            let s = &dash.summary;
            println!(
                "provenance: {} manifest rows -> {} models ({} superseded), {:.2} GB seeds, \
                 heretic {} yes / {} unknown, {} flagged, weighted cosine {:?}",
                s.manifest_rows,
                s.models,
                s.superseded_rows,
                s.total_seed_bytes as f64 / 1e9,
                s.heretic_yes,
                s.heretic_unknown,
                s.flagged_models,
                s.weighted_cosine.map(|c| format!("{c:.4}"))
            );
            println!("  by_status: {:?}", s.by_status);
            println!(
                "  enumeration: {:?} {:?}; prune keep {:?} / prune {:?}",
                s.enumeration_total, s.enumeration_by_verdict, s.prune_keep, s.prune_prune
            );
            let md = format!("{out_dir}/provenance-report.md");
            std::fs::write(&md, dash.export_markdown()).expect("write provenance md");
            std::fs::write(format!("{out_dir}/provenance-report.json"), dash.export_json())
                .expect("write provenance json");
            println!("  wrote {md} (+ .json)");
        }
        Err(e) => println!("provenance: {e}"),
    }

    // ---- 2. Evaluation harness: real registry from seed files,
    // held-out tasks, empty baseline + oracle sanity predictor.
    let mut reg = LayerRegistry::default();
    if let Ok(manifest) = std::fs::read_to_string(dir.join("manifest.jsonl")) {
        let mut seen = std::collections::HashSet::new();
        for line in manifest.lines() {
            let v: serde_json::Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => continue,
            };
            // Landed seeds carry three statuses; excluding mlp-only /
            // native would drop the flagship hot set from the registry.
            if !matches!(
                v["status"].as_str(),
                Some("seedified" | "seedified-mlp-only" | "native-seeded")
            ) {
                continue;
            }
            let name = v["name"].as_str().unwrap_or("?").to_string();
            if !seen.insert(name.clone()) {
                continue;
            }
            let seed_file = v["seed_file"].as_str().unwrap_or("");
            let seed = match open_seed_file(&format!("{lib_dir}/{seed_file}")) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("skip {name}: {e}");
                    continue;
                }
            };
            let tensors: Vec<(String, Vec<usize>, u64)> = seed
                .tensors
                .iter()
                .map(|t| (t.name.clone(), t.shape.clone(), t.byte_len))
                .collect();
            let roles: Vec<String> = v["role"]
                .as_str()
                .unwrap_or("")
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            reg.models.push(model_entry_from_tensors(
                &name,
                v["family"].as_str().unwrap_or("?"),
                roles,
                seed_file,
                v["cosine"].as_f64().unwrap_or(0.0),
                &tensors,
            ));
        }
    }
    let mut tasks = eval_harness::load_tasks(Path::new("eval/heldout_tasks.jsonl"))
        .unwrap_or_else(|e| {
            eprintln!("tasks: {e} (run from repo root)");
            Vec::new()
        });
    if let Ok(n) = std::env::var("KEIM_EVAL_TASKS") {
        if let Ok(n) = n.parse::<usize>() {
            tasks.truncate(n);
            println!("eval: KEIM_EVAL_TASKS={n} (subset run, not the full held-out set)");
        }
    }
    println!(
        "eval: registry {} models / {} layers / {:.2} GB; {} held-out tasks",
        reg.models.len(),
        reg.total_layers(),
        reg.total_seed_bytes() as f64 / 1e9,
        tasks.len()
    );
    // Empty baseline + oracle sanity, then the real predictor.
    let mut runs: Vec<(String, Box<dyn FnMut(&eval_harness::EvalTask) -> eval_harness::Prediction>)> =
        vec![
            (
                "empty baseline".into(),
                Box::new(|_| eval_harness::Prediction::default()),
            ),
            (
                "oracle (gold answers) — scoring sanity only, not a model".into(),
                Box::new(|t: &eval_harness::EvalTask| {
                    eval_harness::Prediction::text(t.answer.clone())
                }),
            ),
        ];
    let checkpoint = std::env::var("KEIMKERN_CHECKPOINT")
        .unwrap_or_else(|_| "keimkern-scaled.ckpt".into());
    let mut real_predictions: Vec<serde_json::Value> = Vec::new();
    match eval_harness::RealPredictor::load(&checkpoint) {
        Ok(mut real) => {
            let label = real.label();
            let batch_nll = real.batch_answer_nll(&tasks);
            println!("  real predictor batch gold-answer NLL: {batch_nll:?}");
            // Record predictions for the patch-execution harness.
            let recorded = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let sink = recorded.clone();
            runs.push((
                label,
                Box::new(move |t: &eval_harness::EvalTask| {
                    let pred = real.predict(t);
                    sink.borrow_mut().push(serde_json::json!({
                        "id": t.id, "family": t.family,
                        "output": pred.text, "patch": pred.text,
                        "tier": pred.tier, "mechanism": pred.mechanism,
                    }));
                    pred
                }),
            ));
            let recorded2 = recorded.clone();
            let n = runs.len();
            for (i, (label, predictor)) in runs.iter_mut().enumerate() {
                // Batch NLL belongs to the real run (last) only.
                run_one(&reg, &tasks, label, predictor, &out_dir,
                        if i + 1 == n { batch_nll } else { None });
            }
            real_predictions = recorded2.borrow().clone();
        }
        Err(e) => {
            eprintln!("real predictor unavailable ({e}); baseline/oracle only");
            for (label, predictor) in runs.iter_mut() {
                run_one(&reg, &tasks, label, predictor, &out_dir, None);
            }
        }
    }
    if !real_predictions.is_empty() {
        let path = format!("{out_dir}/real-predictions.jsonl");
        let body: Vec<String> = real_predictions.iter().map(|v| v.to_string()).collect();
        std::fs::write(&path, body.join("\n") + "\n").expect("write predictions");
        println!("    wrote {path} ({} predictions; patch-score with eval/run_patch_harness.py)", real_predictions.len());
    }

    // ---- 3. Update channel fixture: opt-in plan, delta, resumable
    // file:// download with interruption. Temp dir only.
    let tmp = std::env::temp_dir().join(format!("keim-update-demo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("tmp");
    let base: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let mut target = base.clone();
    for i in (0..target.len()).step_by(60_000) {
        target[i] ^= 0x5a;
    }
    let delta = update_channel::make_delta(&base, &target);
    let src_path = tmp.join("target.keimseed");
    std::fs::write(&src_path, &target).unwrap();
    let manifest = update_channel::UpdateManifest {
        format: update_channel::UPDATE_FORMAT.into(),
        model: "Fixture-1B".into(),
        version: "2".into(),
        url: format!("file://{}", src_path.display()),
        sha256: update_channel::sha256_hex(&target),
        size_bytes: target.len() as u64,
        license: "Apache-2.0".into(),
        delta_from: Some(update_channel::DeltaFrom {
            version: "1".into(),
            sha256: update_channel::sha256_hex(&base),
            delta_url: "file:///tmp/fixture.delta".into(),
            delta_sha256: update_channel::sha256_hex(&delta),
            delta_size_bytes: delta.len() as u64,
        }),
        notes: "fixture".into(),
    };
    let installed = update_channel::Installed {
        version: "1".into(),
        sha256: update_channel::sha256_hex(&base),
        size_bytes: base.len() as u64,
    };
    let mut opt_in = update_channel::OptInRegistry::default();
    println!(
        "update: plan before opt-in = {:?}; delta {} bytes vs full {} ({:.1}x smaller)",
        update_channel::plan_update(&manifest, Some(&installed), &opt_in).unwrap(),
        delta.len(),
        target.len(),
        target.len() as f64 / delta.len() as f64
    );
    opt_in.set("Fixture-1B", true);
    println!(
        "update: plan after opt-in = {:?}",
        update_channel::plan_update(&manifest, Some(&installed), &opt_in).unwrap()
    );
    let dest = tmp.join("installed.keimseed");
    let mut source = update_channel::open_source(&manifest.url).unwrap();
    let p1 = update_channel::download_resumable(
        &mut *source, &dest, manifest.size_bytes, &manifest.sha256, 16384, Some(4),
    )
    .unwrap();
    let p2 = update_channel::download_resumable(
        &mut *source, &dest, manifest.size_bytes, &manifest.sha256, 16384, None,
    )
    .unwrap();
    println!(
        "update: interrupted at {}/{} bytes, resumed from {}, complete={}, verified={}",
        p1.downloaded_bytes,
        p1.total_bytes,
        p2.resumed_from,
        p2.complete,
        std::fs::read(&dest).map(|b| b == target).unwrap_or(false)
    );
}
