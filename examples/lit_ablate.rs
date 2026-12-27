//! Literature-technique ablations at matched steps (see docs/literature-map.md).
//! Headless verification path; GUI remains the product surface.
#[path = "../src/lit_tech.rs"]
mod lit_tech;

use lit_tech::*;
use keimkern_studio::keimkern::*;

fn main() {
    // ---- LFSR basis vs core trit-hash basis: fit quality at matched k ----
    let (rows, cols) = (64, 128);
    let mut rng = Rng::new(1234);
    // Structured target: low-rank + noise, like a trained projection.
    let u: Vec<f32> = (0..rows * 4).map(|_| rng.gauss()).collect();
    let v: Vec<f32> = (0..cols * 4).map(|_| rng.gauss()).collect();
    let target: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let (r, c) = (i / cols, i % cols);
            (0..4).map(|j| u[r * 4 + j] * v[c * 4 + j]).sum::<f32>() * 0.25 + rng.gauss() * 0.05
        })
        .collect();
    for k in [1usize, 2, 4, 8] {
        let lfsr: Vec<Vec<f32>> = (0..k).map(|j| lfsr_basis_tile(99, j, rows, cols)).collect();
        let (_, mse_lfsr) = fit_basis_rows(&target, rows, cols, &lfsr);
        let trit: Vec<Vec<f32>> = (0..k)
            .map(|j| {
                (0..rows * cols)
                    .map(|i| basis_trit(99, j, i / cols, i % cols))
                    .collect()
            })
            .collect();
        let (_, mse_trit) = fit_basis_rows(&target, rows, cols, &trit);
        println!("basis_fit k={k} lfsr_mse={mse_lfsr:.6} trit_mse={mse_trit:.6}");
    }

    // ---- KD: logit standardization under teacher confidence scaling ----
    let student = vec![1.2, 0.4, -0.3, 0.1, -1.0];
    let teacher = vec![2.0, 0.8, -0.5, 0.2, -1.5];
    let teacher_hot: Vec<f32> = teacher.iter().map(|v| v * 4.0).collect();
    println!(
        "kd plain={:.4} plain_hot_teacher={:.4} standardized_hot={:.4}",
        kd_loss(&student, &teacher, 2.0, false),
        kd_loss(&student, &teacher_hot, 2.0, false),
        kd_loss(&student, &teacher_hot, 2.0, true)
    );
    let (tckd, nckd, total) = dkd_loss(&student, &teacher, 0, 2.0, 1.0, 8.0);
    println!("dkd tckd={tckd:.4} nckd={nckd:.4} total={total:.4}");

    // ---- Core ablations: basis_k (PRANC/intrinsic), rank (residual),
    //      loops (recurrent depth), matched steps/data/seed ----
    let train_tasks = gen_tasks(4000, false, 111);
    let tok_text: String = train_tasks
        .iter()
        .take(2000)
        .map(|t| format!("{}{}\n", t.prompt, t.answer))
        .collect();
    let tok = train_tokenizer(&tok_text, 512).expect("tokenizer");
    let pool: Vec<Example> = train_tasks.iter().map(|t| t.example(&tok)).collect();
    let held: Vec<Example> = gen_tasks(240, true, 999_999)
        .iter()
        .map(|t| t.example(&tok))
        .collect();
    let steps = 60;
    for (name, basis_k, rank, loops) in [
        ("base k2 r8 L2", 2, 8, 2),
        ("pranc k4 r0 L2", 4, 0, 2),
        ("pranc k8 r0 L2", 8, 0, 2),
        ("k2 r16 L2", 2, 16, 2),
        ("k2 r8 L1", 2, 8, 1),
        ("k2 r8 L4", 2, 8, 4),
    ] {
        let mut cfg = KeimConfig::default();
        cfg.vocab = tok.vocabulary().len();
        cfg.hidden = 64;
        cfg.basis_k = basis_k;
        cfg.rank = rank;
        cfg.loops = loops;
        let mut model = KeimModel::new(cfg);
        model.tokenizer = Some(tok.clone());
        let bytes = model.learned_bytes();
        let (before, _) = eval_loss(&model, &held);
        let rep = train(&mut model, &pool, steps, 32, 0.005, 42, 0);
        let (after, _) = eval_loss(&model, &held);
        println!(
            "ablate {name}: learned_bytes={bytes} heldout {before:.4}->{after:.4} train_s={:.1}",
            rep.seconds
        );
    }
}
