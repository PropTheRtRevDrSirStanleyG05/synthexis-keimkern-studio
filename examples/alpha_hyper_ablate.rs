//! Alpha-hypernetwork ablation: gate-only conditioning vs hypernetwork-
//! generated alpha FiLM vs per-role separate models (upper bound).
//! Matched steps/data/seed; gate arm gets +2 emb_dim to byte-match the
//! alpha generator. Headless verification; GUI is the product surface.
use keimkern_studio::keimkern::*;
use keimkern_studio::tokenizer::BpeTokenizer;
use std::time::Instant;

fn role_name(r: usize) -> &'static str {
    ["chat", "code", "tool", "text"][r.min(3)]
}

fn report(name: &str, model: &KeimModel, held: &[Task], tok: &BpeTokenizer, secs: f64) {
    let held_ex: Vec<Example> = held.iter().map(|t| t.example(tok)).collect();
    let (loss, _) = eval_loss(model, &held_ex);
    let mut per = String::new();
    for r in 0..4 {
        let ex: Vec<Example> = held
            .iter()
            .filter(|t| t.role == r)
            .map(|t| t.example(tok))
            .collect();
        if ex.is_empty() {
            per.push_str(&format!(" {}=n/a", role_name(r)));
        } else {
            let (l, _) = eval_loss(model, &ex);
            per.push_str(&format!(" {}={l:.4}(n={})", role_name(r), ex.len()));
        }
    }
    // tok/s: greedy generate timing on a fixed prompt.
    let t0 = Instant::now();
    let mut toks = 0usize;
    for _ in 0..4 {
        let out = generate(model, ROLE_CODE, "Fix the bug. Reply with the corrected line only.\nfn calc(a: i64) -> i64 {\n    a - 3\n}\nTest: assert_eq!(calc(10), 13);\nPatch:", 24);
        toks += out.chars().count().max(1);
    }
    let gen_s = t0.elapsed().as_secs_f64();
    println!(
        "{name}: learned_bytes={} alpha_hyper_bytes={} held_loss={loss:.4}{per} train_s={secs:.1} gen_chars_s={:.0}",
        model.learned_bytes(),
        model.alpha_hyper_bytes(),
        toks as f64 / gen_s.max(1e-9)
    );
    if model.cfg.alpha_hyper_rank > 0 {
        for r in 0..4 {
            let gates = model.alpha_gates(r);
            let gdev: f32 = gates.iter().map(|(g, _)| (g - 1.0).abs()).sum::<f32>()
                / gates.len() as f32;
            let bdev: f32 =
                gates.iter().map(|(_, b)| b.abs()).sum::<f32>() / gates.len() as f32;
            println!("  gates {} mean|gamma-1|={gdev:.4} mean|beta|={bdev:.4}", role_name(r));
        }
    }
}

fn main() {
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let train_tasks = gen_tasks(6000, false, 111);
    let tok_text: String = train_tasks
        .iter()
        .take(3000)
        .map(|t| format!("{}{}\n", t.prompt, t.answer))
        .collect();
    let tok = train_tokenizer(&tok_text, 512).expect("tokenizer");
    let pool: Vec<Example> = train_tasks.iter().map(|t| t.example(&tok)).collect();
    let held = gen_tasks(480, true, 999_999);
    println!("steps={steps} vocab={} pool={} held={}", tok.vocabulary().len(), pool.len(), held.len());

    let mk = |alpha_rank: usize, emb_dim: usize| {
        let mut cfg = KeimConfig::default();
        cfg.vocab = tok.vocabulary().len();
        cfg.hidden = 64;
        cfg.basis_k = 8; // PRANC ablation winner config
        cfg.rank = 0;
        cfg.loops = 2;
        cfg.emb_dim = emb_dim;
        cfg.alpha_hyper_rank = alpha_rank;
        let mut m = KeimModel::new(cfg);
        m.tokenizer = Some(tok.clone());
        m
    };

    let only = std::env::args().nth(2).unwrap_or_default();
    // Gate-only, byte-matched (+2 emb_dim ~= generator params).
    if only.is_empty() || only == "gate" {
    let mut gate = mk(0, 18);
    let t0 = Instant::now();
    train(&mut gate, &pool, steps, 32, 3e-3, 5, 0);
    report("gate-only   ", &gate, &held, &tok, t0.elapsed().as_secs_f64());

    }
    // Alpha-hypernetwork R=4.
    if only.is_empty() || only == "hyper" {
    let mut hyper = mk(4, 16);
    let t0 = Instant::now();
    train(&mut hyper, &pool, steps, 32, 3e-3, 5, 0);
    report("alpha-hyper ", &hyper, &held, &tok, t0.elapsed().as_secs_f64());

    }
    // Per-role separate models (upper bound; 4x system bytes, 4x compute).
    if only.is_empty() || only == "separate" {
    let mut total_bytes = 0usize;
    for r in 0..4 {
        let role_pool: Vec<Example> = pool.iter().filter(|e| e.role == r).cloned().collect();
        if role_pool.is_empty() {
            println!("separate {}: no train tasks", role_name(r));
            continue;
        }
        let mut m = mk(0, 16);
        total_bytes += m.learned_bytes();
        let t0 = Instant::now();
        train(&mut m, &role_pool, steps, 32, 3e-3, 5, 0);
        let role_held: Vec<Task> = held.iter().filter(|t| t.role == r).cloned().collect();
        report(
            &format!("separate-{} ", role_name(r)),
            &m,
            &role_held,
            &tok,
            t0.elapsed().as_secs_f64(),
        );
    }
    println!("separate total system learned_bytes={total_bytes}");
    }
}
