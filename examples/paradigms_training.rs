//! Ablations for src/paradigms_training.rs (docs/paradigms-training.md).
//! Standalone: `rustc -O examples/paradigms_training.rs -o /tmp/pt && /tmp/pt`
//! (no cargo / crate deps). Four seeds per surface, mean+-sd reported.
#[path = "../src/paradigms_training.rs"]
mod paradigms_training;

use paradigms_training::*;

fn agg(label: &str, xs: &[f32]) {
    let (m, sd) = mean_sd(xs);
    println!("  {label:<28} {m:.5} +- {sd:.5}   seeds={xs:?}");
}

fn main() {
    let only: Vec<String> = std::env::args().skip(1).collect();
    let want = |n: &str| only.is_empty() || only.iter().any(|a| a == n);
    let seeds = [1u64, 2, 3, 4];

    if want("es") {
    println!("== 1. Evolution strategies vs gradient descent ==");
    println!("discrete routing: K=4 experts, dim=16, theta=64, train n=1024, test n=2000,");
    println!("deployed loss = argmax + capacity(1.0x mean) + theta quantised to 0.25 grid");
    let es: Vec<EsAblation> = seeds.iter().map(|&s| run_es_ablation(s)).collect();
    println!("  budget_evals={} es_evals={} fd_evals={} ce_steps={} (grad=3 evals)",
        es[0].budget_evals, es[0].es_evals, es[0].fd_evals, es[0].ce_steps);
    agg("init test deployed err", &es.iter().map(|a| a.init_test_err).collect::<Vec<_>>());
    agg("ES test deployed err", &es.iter().map(|a| a.es_test_err).collect::<Vec<_>>());
    agg("FD-GD test deployed err", &es.iter().map(|a| a.fd_test_err).collect::<Vec<_>>());
    agg("CE->ES hybrid err", &es.iter().map(|a| a.ce_es_test_err).collect::<Vec<_>>());
    agg("CE+ES extra (1.5x budget)", &es.iter().map(|a| a.ce_plus_es_extra_err).collect::<Vec<_>>());
    agg("CE-surrogate GD err", &es.iter().map(|a| a.ce_test_err).collect::<Vec<_>>());
    println!("smooth quadratic control (dim=32, same eval budget):");
    agg("ES final loss", &es.iter().map(|a| a.quad_es).collect::<Vec<_>>());
    agg("analytic GD final loss", &es.iter().map(|a| a.quad_gd).collect::<Vec<_>>());

    }
    if want("curr") {
    println!("\n== 2a. Curriculum vs shuffled vs anti (same multiset, 9000 SGD steps) ==");
    let cur: Vec<CurriculumAblation> =
        seeds.iter().map(|&s| run_curriculum_ablation(s)).collect();
    println!("  model_bytes_f32={} checkpoints=[500,1500,3000,6000,9000]", cur[0].model_bytes);
    for (name, get) in [
        ("curriculum easy->hard", &(|a: &CurriculumAblation| a.curriculum.clone()) as &dyn Fn(&CurriculumAblation) -> Vec<f32>),
        ("shuffled", &(|a: &CurriculumAblation| a.shuffled.clone()) as &dyn Fn(&CurriculumAblation) -> Vec<f32>),
        ("anti hard->easy", &(|a: &CurriculumAblation| a.anti.clone()) as &dyn Fn(&CurriculumAblation) -> Vec<f32>),
    ] {
        let curves: Vec<Vec<f32>> = cur.iter().map(|a| get(a)).collect();
        let means: Vec<String> = (0..5)
            .map(|i| {
                let col: Vec<f32> = curves.iter().map(|c| c[i]).collect();
                let (m, sd) = mean_sd(&col);
                format!("{m:.4}+-{sd:.4}")
            })
            .collect();
        println!("  {name:<28} {}", means.join("  "));
    }

    agg("high-lr0.05 curriculum final", &cur.iter().map(|a| a.high_lr_curriculum_final).collect::<Vec<_>>());
    agg("high-lr0.05 shuffled final", &cur.iter().map(|a| a.high_lr_shuffled_final).collect::<Vec<_>>());
    }
    if want("synth") {
    println!("\n== 2b. Synthetic augmentation (6000 SGD steps, matched compute/bytes) ==");
    let syn: Vec<SyntheticAblation> =
        seeds.iter().map(|&s| run_synthetic_ablation(s)).collect();
    println!("  real_n={} (label noise sd=0.15) synth_n={} checkpoints=[500,1500,3000,6000]",
        syn[0].real_n, syn[0].synth_n);
    for (name, get) in [
        ("real only", &(|a: &SyntheticAblation| a.real_only.clone()) as &dyn Fn(&SyntheticAblation) -> Vec<f32>),
        ("real+synth (true rule)", &(|a: &SyntheticAblation| a.real_plus_synth.clone()) as &dyn Fn(&SyntheticAblation) -> Vec<f32>),
        ("real+synth (shifted rule)", &(|a: &SyntheticAblation| a.real_plus_shifted.clone()) as &dyn Fn(&SyntheticAblation) -> Vec<f32>),
        ("synth only (true rule)", &(|a: &SyntheticAblation| a.synth_only.clone()) as &dyn Fn(&SyntheticAblation) -> Vec<f32>),
    ] {
        let curves: Vec<Vec<f32>> = syn.iter().map(|a| get(a)).collect();
        let means: Vec<String> = (0..4)
            .map(|i| {
                let col: Vec<f32> = curves.iter().map(|c| c[i]).collect();
                let (m, sd) = mean_sd(&col);
                format!("{m:.4}+-{sd:.4}")
            })
            .collect();
        println!("  {name:<28} {}", means.join("  "));
    }

    }
    if want("mod") {
    println!("\n== 3. Mixture-of-depths vs fixed loops (matched total token-loop steps) ==");
    for (label, hetero, noise) in [
        ("heterogeneous, router noise 0.00", true, 0.0f32),
        ("heterogeneous, router noise 0.35", true, 0.35),
        ("heterogeneous, router noise 1.00", true, 1.0),
        ("homogeneous control, noise 0.35", false, 0.35),
    ] {
        let runs: Vec<ModAblation> =
            seeds.iter().map(|&s| run_mod_ablation(s, hetero, noise)).collect();
        println!("{label}: tokens={} total_steps={} (fixed-deep context: {} steps)",
            runs[0].tokens, runs[0].total_steps, runs[0].fixed_deep_steps);
        agg("fixed depth 3", &runs.iter().map(|a| a.fixed).collect::<Vec<_>>());
        agg("MoD router {1,3,8}", &runs.iter().map(|a| a.mod_router).collect::<Vec<_>>());
        agg("oracle allocation", &runs.iter().map(|a| a.oracle).collect::<Vec<_>>());
        agg("random allocation", &runs.iter().map(|a| a.random_alloc).collect::<Vec<_>>());
        agg("fixed depth 8 (2.67x compute)", &runs.iter().map(|a| a.fixed_deep_mse).collect::<Vec<_>>());
    }

    }
    if want("sparse") {
    println!("\n== 4. Sparse activation (8000 SGD steps, lr val-selected per arm, clustered task) ==");
    let sparse: Vec<Vec<SparseArm>> = seeds.iter().map(|&s| run_sparse_ablation(s)).collect();
    for i in 0..sparse[0].len() {
        let a = &sparse[0][i];
        let mses: Vec<f32> = sparse.iter().map(|r| r[i].test_mse).collect();
        let (m, sd) = mean_sd(&mses);
        let live: Vec<f32> = sparse.iter().map(|r| r[i].live_fraction).collect();
        let (lm, _) = mean_sd(&live);
        println!("  {:<16} hid={:<4} topk={:<6} bytes_f32={:<7} active_macs={:<5} test_mse={m:.5}+-{sd:.5} lr={} live={lm:.3} seeds={mses:?}",
            a.name, a.hid,
            a.topk.map(|k| k.to_string()).unwrap_or_else(|| "-".into()),
            a.bytes_f32, a.active_macs, a.chosen_lr);
    }
    }
}
