//! Combined-intelligence prototype demo: registry extraction from the
//! real seedified library, budget-aware selection, stitching spike.
//! Run: cargo run --release --example combined_demo [library_dir]

#[path = "../src/combined.rs"]
mod combined;

use combined::*;
use seedcore_lab::seedify::{open_seed_file, reconstruct_seed_tensor};

fn main() {
    let lib_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| format!("{}/workspace/seedify-library", std::env::var("HOME").unwrap()));
    // Manifest: name/family/role/cosine/seed_file per seedified model.
    let manifest = std::fs::read_to_string(format!("{lib_dir}/manifest.jsonl"))
        .expect("manifest.jsonl");
    let mut reg = LayerRegistry::default();
    let mut seen = std::collections::HashSet::new();
    for line in manifest.lines() {
        let v: serde_json::Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if v["status"] != "seedified" {
            continue;
        }
        let name = v["name"].as_str().unwrap_or("?").to_string();
        if !seen.insert(name.clone()) {
            continue;
        }
        let seed_file = v["seed_file"].as_str().unwrap_or("");
        let path = format!("{lib_dir}/{seed_file}");
        let seed = match open_seed_file(&path) {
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
    println!(
        "registry: {} models, {} layers, {:.2} GB seed bytes total",
        reg.models.len(),
        reg.total_layers(),
        reg.total_seed_bytes() as f64 / 1e9
    );
    for m in &reg.models {
        println!(
            "  {:28} {:8} hidden={:5} layers={:3} embed+head={:6.1}MB seed={:6.1}MB cos={:.3} roles={}",
            m.name,
            m.family,
            m.hidden_dim,
            m.layers.len(),
            m.embed_head_seed_bytes as f64 / 1e6,
            m.seed_bytes as f64 / 1e6,
            m.cosine,
            m.roles.join(",")
        );
    }

    for (budget, label) in [
        (8_000_000_000u64, "8GB"),
        (2_000_000_000, "2GB"),
        (512_000_000, "512MB"),
        (128_000_000, "128MB"),
        (64_000_000, "64MB"),
    ] {
        for role in ["coding", "tool", "multimodal", "edge"] {
            match select(&reg, budget, role) {
                Some(sel) => println!(
                    "select[{label} role={role}] backbone={} layers={} working_set={:.1}MB peak_tile={:.1}MB f16_equiv={:.1}MB",
                    sel.backbone,
                    sel.selected_layers.len(),
                    sel.working_set_seed_bytes as f64 / 1e6,
                    sel.peak_tile_bytes as f64 / 1e6,
                    sel.f16_equivalent_bytes as f64 / 1e6
                ),
                None => println!("select[{label} role={role}] none fits"),
            }
        }
    }

    // ---- stitching spike: same-family layer swap sanity.
    // SmolLM-135M vs SmolLM2-135M: same hidden dim, different training.
    // Compare attn_q layer-0 outputs on fixture inputs: (a) each model
    // vs itself (seedify reconstruction sanity via cosine of weights),
    // (b) cross-model output cosine (residual-stream compatibility),
    // (c) ridge adapter fit mapping one to the other.
    let load_q = |file: &str, names: &[&str]| -> Option<(Vec<f32>, usize, usize)> {
        let seed = open_seed_file(&format!("{lib_dir}/{file}")).ok()?;
        for want in names {
            if let Some((i, _)) = seed.tensors.iter().enumerate().find(|(_, t)| &t.name == want) {
                let t = reconstruct_seed_tensor(&seed, i).ok()?;
                if t.shape.len() == 2 {
                    return Some((t.data, t.shape[0], t.shape[1]));
                }
            }
        }
        None
    };
    let a = load_q(
        "SmolLM-135M.keimseed",
        &["model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"],
    );
    let b = load_q(
        "SmolLM2-135M.keimseed",
        &["blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"],
    );
    if let (Some((wa, ra, ca)), Some((wb, rb, cb))) = (a, b) {
        println!("stitch spike: SmolLM q {ra}x{ca}, SmolLM2 q {rb}x{cb}");
        if ca == cb && ra == rb {
            // Fixture inputs: deterministic pseudo-random unit vectors.
            let mut state = 0x1234_5678u64;
            let mut rnd = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            };
            let xs: Vec<Vec<f32>> = (0..128)
                .map(|_| (0..ca).map(|_| rnd()).collect())
                .collect();
            let apply = |w: &[f32], x: &[f32]| -> Vec<f32> {
                (0..ra)
                    .map(|r| (0..ca).map(|c| w[r * ca + c] * x[c]).sum())
                    .collect()
            };
            let ya: Vec<Vec<f32>> = xs.iter().map(|x| apply(&wa, x)).collect();
            let yb: Vec<Vec<f32>> = xs.iter().map(|x| apply(&wb, x)).collect();
            let cross: f64 = ya
                .iter()
                .zip(&yb)
                .map(|(p, q)| cosine(p, q))
                .sum::<f64>()
                / ya.len() as f64;
            println!("  cross-model layer-0 q output cosine (no adapter): {cross:.4}");
            // Adapter on subsampled dims (full 576^3 solve is prototype-heavy):
            let d = 64;
            let xs_s: Vec<Vec<f32>> = ya.iter().map(|v| v[..d].to_vec()).collect();
            let ys_s: Vec<Vec<f32>> = yb.iter().map(|v| v[..d].to_vec()).collect();
            if let Some((_, _, _, cos)) = fit_adapter_ridge(&xs_s, &ys_s, 1.0) {
                println!("  ridge adapter (64-dim slice) fit cosine: {cos:.4}");
            }
        }
    } else {
        println!("stitch spike: library models not found, skipped");
    }

    // ---- multi-agent quantification: shared backbone, marginal agents.
    if let Some(sel) = select(&reg, 8_000_000_000, "coding") {
        let root = AgentEntry {
            id: "root".into(),
            role: "coding".into(),
            state_bytes: AGENT_STATE_BYTES,
            latent_bytes: AGENT_LATENT_BYTES,
            backbone: sel.backbone.clone(),
            layer_indices: sel.selected_layers.iter().map(|l| l.layer).collect(),
            parent: None,
            budget_scope_bytes: 8_000_000_000,
            verified_claims: 0,
            pending_claims: 0,
        };
        for n in [1usize, 10, 100, 1000] {
            let mut agents = vec![root.clone()];
            for i in 1..n {
                agents.push(delegate(&root, &format!("sub{i}"), "tool", 100_000_000).unwrap());
            }
            for budget in [8_000_000_000u64, 2_000_000_000, 512_000_000] {
                let rep = agent_budget_report(&reg, &agents, budget);
                println!(
                    "agents n={n} budget={:.0}MB shared={:.1}MB per_agent={:.1}MB total={:.1}MB fits={} more_fit={}",
                    budget as f64 / 1e6,
                    rep.shared_bytes as f64 / 1e6,
                    rep.per_agent_total_bytes as f64 / 1e6,
                    rep.total_bytes as f64 / 1e6,
                    rep.fits,
                    rep.additional_agents_fit
                );
            }
        }
    }
}
