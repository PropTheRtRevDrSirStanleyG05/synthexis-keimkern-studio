//! Per-component JEPA inside Chimera (synthetic component dynamics).
//! Each component gets a latent predictor head: state_t -> state_{t+1}
//! embedding, energy = prediction MSE. Ablation per component + all:
//! JEPA predictor vs identity (state persists) vs zero baseline.
//! Full Chimera kept regardless; this measures head value per component.
//! Standalone: rustc -O examples/jepa_chimera.rs
#[path = "../src/jepa.rs"]
mod jepa;
use jepa::*;

fn rand_vec(rng: &mut Rng, dim: usize, scale: f32) -> Vec<f32> {
    (0..dim).map(|_| rng.gauss() * scale).collect()
}

/// Simulate one component's state trajectory under its update rule.
fn trajectory(comp: &str, rng: &mut Rng, dim: usize, steps: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    let mut s = rand_vec(rng, dim, 0.5);
    // fixed random mixing per trajectory family member
    let mix: Vec<Vec<f32>> = (0..dim)
        .map(|_| (0..dim).map(|_| rng.gauss() / (dim as f32).sqrt()).collect())
        .collect();
    let mut out = Vec::new();
    for _ in 0..steps {
        let x = rand_vec(rng, dim, 1.0);
        let mixed: Vec<f32> = (0..dim)
            .map(|j| (0..dim).map(|i| s[i] * mix[i][j]).sum::<f32>())
            .collect();
        s = match comp {
            // State Matrix: decay + outer-product write (linear-ish)
            "state_matrix" => (0..dim).map(|j| 0.85 * s[j] + 0.3 * x[j] * mixed[j].tanh()).collect(),
            // LIV: depthwise conv smoothing
            "liv" => (0..dim).map(|j| 0.6 * s[j] + 0.4 * x[j]).collect(),
            // TTT-E2E: prediction-error rank-one update (error-correcting)
            "ttt_e2e" => (0..dim).map(|j| s[j] + 0.2 * (x[j] - mixed[j])).collect(),
            // SuLoRA: routed subspace scaling (sparse expert gate)
            "sulora" => (0..dim).map(|j| {
                let gate = if (j % 4) == ((x[0].abs() * 10.0) as usize % 4) { 1.0 } else { 0.1 };
                0.9 * s[j] + gate * 0.3 * x[j]
            }).collect(),
            // ROSA: discrete suffix-route jumps (sign-pattern dependent)
            "rosa" => (0..dim).map(|j| {
                let pat = if x[j] >= 0.0 { 0.4 } else { -0.4 };
                0.7 * s[j] + pat + 0.1 * x[j]
            }).collect(),
            // Gated DeltaNet: gated delta rule
            _ => (0..dim).map(|j| {
                let g = 1.0 / (1.0 + (-x[j]).exp());
                (1.0 - 0.3 * g) * s[j] + 0.3 * g * x[j]
            }).collect(),
        };
        out.push((x.clone(), s.clone()));
    }
    out
}

fn main() {
    let dim = 16;
    let comps = ["state_matrix", "liv", "ttt_e2e", "sulora", "rosa", "gated_deltanet"];
    let mut total_jepa = 0.0f32;
    let mut total_id = 0.0f32;
    for (ci, comp) in comps.iter().enumerate() {
        let mut rng = Rng::new(1000 + ci as u64);
        let mut ctxs = Vec::new();
        let mut tgts = Vec::new();
        let mut prevs = Vec::new();
        for _ in 0..120 {
            let traj = trajectory(comp, &mut rng, dim, 12);
            for t in 0..traj.len() - 1 {
                // Predictor conditioned on state + next input (as in
                // Chimera comp_forward inp), target = next state.
                let mut ctx = traj[t].1.clone();
                for j in 0..dim { ctx[j] += traj[t + 1].0[j]; }
                ctxs.push(ctx);
                tgts.push(traj[t + 1].1.clone());
                prevs.push(traj[t].1.clone());
            }
        }
        let split = ctxs.len() * 3 / 4;
        let (p, e0, e1) = train_residual_predictor(
            &ctxs[..split], &prevs[..split], &tgts[..split], 2000, 32, 0.03, 50 + ci as u64);
        let held = ctxs.len() - split;
        let jepa_e: f32 = ctxs[split..].iter().zip(&prevs[split..]).zip(&tgts[split..])
            .map(|((c, pv), t)| residual_energy(&p, c, pv, t)).sum::<f32>() / held as f32;
        let id_e: f32 = prevs[split..].iter().zip(&tgts[split..])
            .map(|(c, t)| c.iter().zip(t).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / dim as f32)
            .sum::<f32>() / held as f32;
        total_jepa += jepa_e;
        total_id += id_e;
        println!("{comp}: train_energy {e0:.4}->{e1:.4} heldout jepa {jepa_e:.4} vs identity {id_e:.4} {}",
            if jepa_e < id_e { "WIN" } else { "LOSE" });
    }
    println!("all_components mean heldout jepa {:.4} vs identity {:.4}",
        total_jepa / 6.0, total_id / 6.0);
}
