//! Dynamics-paradigms ablation harness (docs/paradigms-dynamics.md).
//! Predictive coding, active inference/EFE, Koopman, neural ODE/SSM,
//! and EBM reranking vs matched-byte/compute baselines.
//! Standalone: `rustc -O examples/paradigms_dynamics.rs -o /tmp/pd && /tmp/pd`
#[path = "../src/paradigms_dynamics.rs"]
mod paradigms_dynamics;

use paradigms_dynamics::*;
use std::time::Instant;

fn main() {
    let t0 = Instant::now();

    println!("== 1. Predictive coding vs amortized encoder ==");
    let pc = ablate_predictive_coding();
    println!(
        "bytes: PC dictionary {} B | encoder {} B (incl. bias) ; MACs/infer: PC(80 it) {} | encoder {}",
        pc.pc_bytes, pc.encoder_bytes, pc.pc_macs_80, pc.encoder_macs
    );
    for (name, pc_z, pc_d, enc_z, enc_d) in &pc.regimes {
        println!(
            "  {name}: z-MSE PC {pc_z:.4} vs enc {enc_z:.4} | denoise MSE PC {pc_d:.4} vs enc {enc_d:.4}"
        );
    }
    let curve: Vec<String> = pc
        .iter_curve
        .iter()
        .map(|(it, e)| format!("{it}it:{e:.4}"))
        .collect();
    println!("  PC in-dist z-MSE by iterations: {}", curve.join(" "));

    println!("\n== 2. Active inference (EFE) vs greedy (+ UCB reference) ==");
    let ai = ablate_active_inference();
    println!(
        "posterior state {} B for every policy (identical bytes/compute class)",
        ai.bytes
    );
    println!("  regime A: 8 unknown arms, horizon 60, 400 episodes");
    for r in &ai.explore_regime {
        println!(
            "    {:<14} cum_reward {:7.2} regret {:6.2} best-identified {:.3}",
            r.name, r.cum_reward, r.regret, r.best_identified
        );
    }
    println!("  regime B: known good arm (0.8), 7 unknown, horizon 15, 400 episodes");
    for r in &ai.exploit_regime {
        println!(
            "    {:<14} cum_reward {:7.2} regret {:6.2} best-identified {:.3}",
            r.name, r.cum_reward, r.regret, r.best_identified
        );
    }

    println!("\n== 3. Koopman linear latent predictor vs MLP predictor ==");
    let ko = ablate_koopman();
    println!(
        "bytes: Koopman {} B | MLP {} B ; MACs/step: Koopman {} | MLP {}",
        ko.koopman_bytes, ko.mlp_bytes, ko.koopman_macs, ko.mlp_macs
    );
    for (name, k1, k_roll, k_relift, m1, m_roll) in &ko.systems {
        println!(
            "  {name}: 1-step MSE Koopman {k1:.6} vs MLP {m1:.6} | rollout50 MSE Koopman {k_roll:.6} (relift {k_relift:.6}) vs MLP {m_roll:.5}"
        );
    }

    println!("\n== 4. Neural ODE / SSM vs dt-blind discrete recurrence ==");
    let ode = ablate_ode_ssm();
    println!(
        "SSM bytes {} B (identical (a,B,C) both arms; only dt handling differs)",
        ode.ssm_bytes
    );
    for (name, exact, disc, recal) in &ode.ssm_regimes {
        println!(
            "  SSM {name}: readout MSE exact-ZOH {exact:.6} vs dt-blind(dt=1) {disc:.6} vs dt-blind(recalibrated) {recal:.6}"
        );
    }
    println!(
        "neural-ODE MLP bytes {} B, {} MACs/eval (RK4 = 4 evals/step, Euler/discrete = 1)",
        ode.node_bytes, ode.node_macs_per_eval
    );
    for (name, rk4, euler, disc) in &ode.node_regimes {
        println!(
            "  NODE {name}: rollout MSE RK4 {rk4:.5} vs Euler-dt {euler:.5} vs discrete(dt-blind) {disc:.5}"
        );
    }

    println!("\n== 5. EBM reranking vs softmax classifier head ==");
    let ebm = ablate_ebm();
    println!(
        "bytes: EBM scorer {} B | softmax head {} B ; MACs: EBM {}/candidate (x{} pool = {}) | head {} total",
        ebm.ebm_bytes,
        ebm.clf_bytes,
        ebm.ebm_macs_per_candidate,
        ebm.pool_size,
        ebm.ebm_macs_per_candidate * ebm.pool_size,
        ebm.clf_macs
    );
    println!(
        "  in-pool accuracy:   EBM {:.3} vs softmax {:.3}",
        ebm.in_pool_ebm_acc, ebm.in_pool_clf_acc
    );
    println!(
        "  novel-pool accuracy: EBM {:.3} vs softmax+nearest-prototype fallback {:.3}",
        ebm.novel_ebm_acc, ebm.novel_clf_fallback_acc
    );
    println!(
        "  no-good-match abstention AUROC: EBM min-energy {:.3} vs -max-softmax-prob {:.3}",
        ebm.abstain_auroc_ebm, ebm.abstain_auroc_clf
    );
    println!(
        "  OOD-context AUROC: EBM min-energy {:.3} vs -max-softmax-prob {:.3}",
        ebm.ood_ctx_auroc_ebm, ebm.ood_ctx_auroc_clf
    );

    println!("\ntotal secs {:.1}", t0.elapsed().as_secs_f64());
}
