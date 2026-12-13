//! Inference/planning paradigm ablations for KeimKern (synthetic,
//! deterministic, matched bytes). Each surface: paradigm vs baseline,
//! honest win/lose/neutral, compute counted. Standalone:
//!   rustc -O examples/paradigms_planning.rs -o /tmp/pp && /tmp/pp
//!   rustc --test src/paradigms_planning.rs -o /tmp/pp_test && /tmp/pp_test
#[path = "../src/paradigms_planning.rs"]
mod paradigms_planning;
use paradigms_planning::*;

fn pct(x: f32) -> String {
    format!("{:.1}%", 100.0 * x)
}

// ---------------------------------------------------------- 1. diffusion

fn diffusion_ablation() {
    println!("== 1. Diffusion LM head vs autoregressive (matched scorer bytes) ==");
    let (v, l, n) = (16usize, 24usize, 300usize);
    let scorer = ChainScorer::delta_chain(v, 2.0, -1.0);
    println!(
        "scorer learned bytes {} (pair table {}x{} f32); unary head identical for all arms",
        scorer.learned_bytes(),
        v,
        v
    );
    for (regime, unary_strength, noise) in
        [("main", 1.6f32, 0.9f32), ("easy", 2.5, 0.7), ("hard", 1.0, 1.0)]
    {
        let mut rng = Rng::new(42);
        let mut cases = Vec::new();
        for _ in 0..n {
            let mut truth = vec![rng.range(v)];
            for _ in 1..l {
                let prev = *truth.last().unwrap();
                truth.push((prev + rng.range(2)) % v);
            }
            let unary: Vec<Vec<f32>> = (0..l)
                .map(|i| {
                    let mut u: Vec<f32> = (0..v).map(|_| noise * rng.gauss()).collect();
                    u[truth[i]] += unary_strength;
                    u
                })
                .collect();
            cases.push((truth, unary));
        }
        let arms: Vec<(&str, Box<dyn Fn(&[Vec<f32>]) -> DecodeResult>)> = vec![
            ("ar_greedy", Box::new(|u| ar_greedy(&scorer, u, &[]))),
            ("ar_beam8", Box::new(|u| ar_beam(&scorer, u, &[], 8))),
            ("diff4+pol2", Box::new(|u| diffusion_denoise(&scorer, u, &[], 4, 2, None))),
            ("diff8+pol2", Box::new(|u| diffusion_denoise(&scorer, u, &[], 8, 2, None))),
            ("diff16+pol2", Box::new(|u| diffusion_denoise(&scorer, u, &[], 16, 2, None))),
        ];
        for (name, f) in &arms {
            let (mut tok, mut exact, mut viol, mut evals, mut depth) = (0f32, 0f32, 0f32, 0usize, 0usize);
            for (truth, unary) in &cases {
                let r = f(unary);
                tok += r.seq.iter().zip(truth).filter(|(a, b)| a == b).count() as f32 / l as f32;
                exact += if &r.seq == truth { 1.0 } else { 0.0 };
                viol += scorer.violations(&r.seq) as f32 / (l - 1) as f32;
                evals = r.evals;
                depth = r.serial_depth;
            }
            println!(
                "  {regime:5} {name:12} tok_acc {} exact {} viol {} evals {} serial_depth {}",
                pct(tok / n as f32),
                pct(exact / n as f32),
                pct(viol / n as f32),
                evals,
                depth
            );
        }
    }
    // Infill: anchors at both ends + scattered; AR cannot use right context.
    {
        let mut rng = Rng::new(43);
        let (mut ar_acc, mut beam_acc, mut diff_acc) = (0f32, 0f32, 0f32);
        for _ in 0..n {
            let mut truth = vec![rng.range(v)];
            for _ in 1..l {
                let prev = *truth.last().unwrap();
                truth.push((prev + rng.range(2)) % v);
            }
            let unary: Vec<Vec<f32>> = (0..l)
                .map(|i| {
                    let mut u: Vec<f32> = (0..v).map(|_| 0.9 * rng.gauss()).collect();
                    u[truth[i]] += 1.2;
                    u
                })
                .collect();
            let anchors: Vec<(usize, usize)> =
                [0usize, 5, 11, 17, 23].iter().map(|&i| (i, truth[i])).collect();
            let gap: Vec<usize> = (0..l).filter(|i| !anchors.iter().any(|&(p, _)| p == *i)).collect();
            let acc = |seq: &[usize]| {
                gap.iter().filter(|&&i| seq[i] == truth[i]).count() as f32 / gap.len() as f32
            };
            ar_acc += acc(&ar_greedy(&scorer, &unary, &anchors).seq);
            beam_acc += acc(&ar_beam(&scorer, &unary, &anchors, 8).seq);
            diff_acc += acc(&diffusion_denoise(&scorer, &unary, &anchors, 8, 2, None).seq);
        }
        println!(
            "  infill gap_acc ar_greedy {} ar_beam8 {} diff8+pol2 {}",
            pct(ar_acc / n as f32),
            pct(beam_acc / n as f32),
            pct(diff_acc / n as f32)
        );
    }
    // Global constraint: sum(seq) mod 16 == target (checksum-style).
    {
        let mut rng = Rng::new(44);
        let (mut ar_sat, mut beam_sat, mut diff_sat, mut diff_acc, mut beam_acc) =
            (0f32, 0f32, 0f32, 0f32, 0f32);
        for _ in 0..n {
            let mut truth = vec![rng.range(v)];
            for _ in 1..l {
                let prev = *truth.last().unwrap();
                truth.push((prev + rng.range(2)) % v);
            }
            let target = truth.iter().sum::<usize>() % 16;
            let unary: Vec<Vec<f32>> = (0..l)
                .map(|i| {
                    let mut u: Vec<f32> = (0..v).map(|_| 0.9 * rng.gauss()).collect();
                    u[truth[i]] += 1.2;
                    u
                })
                .collect();
            let g = GlobalConstraint { modulus: 16, target, weight: 2.0 };
            let sat = |seq: &[usize]| if seq.iter().sum::<usize>() % 16 == target { 1.0 } else { 0.0 };
            ar_sat += sat(&ar_greedy(&scorer, &unary, &[]).seq);
            let beam = ar_beam(&scorer, &unary, &[], 8);
            beam_sat += sat(&beam.seq);
            beam_acc += beam.seq.iter().zip(&truth).filter(|(a, b)| a == b).count() as f32 / l as f32;
            let diff = diffusion_denoise(&scorer, &unary, &[], 8, 3, Some(g));
            diff_sat += sat(&diff.seq);
            diff_acc += diff.seq.iter().zip(&truth).filter(|(a, b)| a == b).count() as f32 / l as f32;
        }
        println!(
            "  global-constraint satisfied ar_greedy {} ar_beam8 {} (tok_acc {}) diff8+pol3 guided {} (tok_acc {})",
            pct(ar_sat / n as f32),
            pct(beam_sat / n as f32),
            pct(beam_acc / n as f32),
            pct(diff_sat / n as f32),
            pct(diff_acc / n as f32)
        );
    }
}

// --------------------------------------------------------------- 2. MCTS

fn mcts_ablation() {
    println!("\n== 2. Latent MCTS (JEPA-energy value) vs greedy energy descent ==");
    println!("same predictor for all arms; planner_evals ~ predictor calls/nodes");
    for (regime, world, noise) in [
        ("trap-wall", GridWorld::trap(), 0.0f32),
        ("open", GridWorld::open(), 0.0),
        ("trap+model-noise0.3", GridWorld::trap(), 0.3),
    ] {
        for (name, policy, sims) in [
            ("greedy_replan", 0u8, 0usize),
            ("mcts100_replan", 1, 100),
            ("mcts400_replan", 1, 400),
            ("mcts400_openloop", 2, 400),
        ] {
            let mut rng = Rng::new(100);
            let (mut reached, mut steps, mut evals, mut episodes) = (0usize, 0usize, 0usize, 0usize);
            for start_y in 1..10 {
                for _ in 0..2 {
                    let r = run_episode(&world, (1, start_y), policy, sims, noise, 45, &mut rng);
                    episodes += 1;
                    reached += r.reached as usize;
                    steps += r.steps;
                    evals += r.planner_evals;
                }
            }
            println!(
                "  {regime:20} {name:18} reached {}/{} mean_steps {:.1} mean_planner_evals {}",
                reached,
                episodes,
                steps as f32 / episodes as f32,
                evals / episodes
            );
        }
    }
}

// ----------------------------------------------------------- 3. verifier

fn verifier_ablation() {
    println!("\n== 3. Verifier-guided test-time compute (best-of-k) ==");
    println!("verifier = patch-test execution analogue: 0 learned bytes; compute = k generations + k verifier evals at 0.2x gen cost");
    let regimes: Vec<(&str, f32, f32, f32, VerifierParams)> = vec![
        // name, p_correct, systematic_share, blind_spot_rate, verifier
        ("strong-verifier,diverse-wrong", 0.35, 0.1, 0.0,
         VerifierParams { mu_correct: 1.0, mu_wrong: 0.0, sigma: 0.5, blind_spot_boost: 0.0 }),
        ("strong-verifier,systematic-wrong", 0.35, 0.6, 0.0,
         VerifierParams { mu_correct: 1.0, mu_wrong: 0.0, sigma: 0.5, blind_spot_boost: 0.0 }),
        ("weak-verifier", 0.35, 0.1, 0.0,
         VerifierParams { mu_correct: 0.3, mu_wrong: 0.0, sigma: 1.0, blind_spot_boost: 0.0 }),
        ("blind-spot30%", 0.35, 0.6, 0.3,
         VerifierParams { mu_correct: 1.0, mu_wrong: 0.0, sigma: 0.5, blind_spot_boost: 1.4 }),
    ];
    let problems = 4000usize;
    for (regime, p, systematic, blind_rate, vp) in regimes {
        for k in [1usize, 4, 8, 16, 32] {
            let mut rng = Rng::new(200 + k as u64);
            let (mut single, mut majority, mut best, mut hybrid) = (0usize, 0usize, 0usize, 0usize);
            for _ in 0..problems {
                let blind = rng.uniform() < blind_rate;
                let cands = sample_candidates(&mut rng, k, p, systematic, blind, &vp);
                single += (select_single(&cands) == 0) as usize;
                majority += (select_majority(&cands) == 0) as usize;
                best += (select_best_of_k(&cands) == 0) as usize;
                hybrid += (select_verifier_majority(&cands) == 0) as usize;
            }
            println!(
                "  {regime:34} k={k:2} compute_x{:.1} single {} majority {} best_of_k {} verifier_majority {}",
                k as f32 * 1.2,
                pct(single as f32 / problems as f32),
                pct(majority as f32 / problems as f32),
                pct(best as f32 / problems as f32),
                pct(hybrid as f32 / problems as f32)
            );
        }
    }
}

// ------------------------------------------------------- 4. self-distill

fn gen_classification(
    rng: &mut Rng,
    n: usize,
    shift: f32,
    corrupt_class0: bool,
) -> (Vec<Vec<f32>>, Vec<usize>) {
    let (classes, dim) = (6usize, 12usize);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for _ in 0..n {
        let y = rng.range(classes);
        let shown = if corrupt_class0 && y == 0 { 1 } else { y };
        let mut x: Vec<f32> = (0..dim).map(|_| 1.1 * rng.gauss()).collect();
        x[shown] += 2.2;
        x[0] += shift;
        xs.push(x);
        ys.push(y);
    }
    (xs, ys)
}

fn self_distill_ablation() {
    println!("\n== 4. Self-distillation / self-consistency self-training ==");
    println!("same classifier bytes all arms; consistency = 2 extra pool forward passes");
    for (regime, pool_shift, test_shift, corrupt) in [
        ("clean-pool", 0.0f32, 0.0f32, false),
        ("shifted-pool+test", 0.8, 0.8, false),
        ("corrupt-pool(class0 looks like 1)", 0.0, 0.0, true),
    ] {
        let trials = 10;
        let (mut base_a, mut plain_a, mut cons_a, mut soft_a, mut cons_used) =
            (0f32, 0f32, 0f32, 0f32, 0usize);
        for t in 0..trials {
            let mut rng = Rng::new(300 + t);
            let (lx, ly) = gen_classification(&mut rng, 90, 0.0, false);
            let (px, _py) = gen_classification(&mut rng, 1500, pool_shift, corrupt);
            let (tx, ty) = gen_classification(&mut rng, 1000, test_shift, false);
            let mut base = SoftmaxClassifier::new(12, 6);
            let targets: Vec<Vec<f32>> = ly.iter().map(|&y| one_hot(y, 6)).collect();
            base.train(&lx, &targets, 300, 0.5, 1e-3);
            base_a += base.accuracy(&tx, &ty);
            let (plain, _) = self_train(&base, &lx, &ly, &px, SelfTrainMode::Plain, 200, &mut rng);
            plain_a += plain.accuracy(&tx, &ty);
            let (cons, used) = self_train(
                &base,
                &lx,
                &ly,
                &px,
                SelfTrainMode::Consistency { tau: 0.7, aug_sigma: 0.5 },
                200,
                &mut rng,
            );
            cons_a += cons.accuracy(&tx, &ty);
            cons_used += used;
            let (soft, _) =
                self_train(&base, &lx, &ly, &px, SelfTrainMode::Soft { temperature: 2.0 }, 200, &mut rng);
            soft_a += soft.accuracy(&tx, &ty);
        }
        let t = trials as f32;
        println!(
            "  {regime:34} base {} plain {} consistency {} (pool used {}/1500) soft {}",
            pct(base_a / t),
            pct(plain_a / t),
            pct(cons_a / t),
            cons_used / trials as usize,
            pct(soft_a / t)
        );
    }
}

// -------------------------------------------------------------- 5. Bayes

fn bayes_ablation() {
    println!("\n== 5. Bayesian uncertainty routing vs point-estimate routing ==");
    println!("matched storage 8B/expert-cluster both arms (alpha+beta vs mean+count)");
    let strategies: Vec<(&str, RouteStrategy)> = vec![
        ("point", RouteStrategy::Point),
        ("posterior_mean", RouteStrategy::PosteriorMean),
        ("lcb1.0", RouteStrategy::Lcb(1.0)),
        ("thompson", RouteStrategy::Thompson),
    ];
    // (a) One-shot, unequal calibration evidence (new seeded experts
    // with 2 trials next to proven ones with ~100).
    {
        let trials = 2000;
        let mut totals = vec![0f32; strategies.len()];
        let mut oracle = 0f32;
        for t in 0..trials {
            let mut rng = Rng::new(400 + t);
            let e = 8;
            let mut true_p: Vec<f32> =
                (0..e).map(|_| (0.55 + 0.12 * rng.gauss()).clamp(0.05, 0.95)).collect();
            true_p[rng.range(e)] = 0.8 + 0.12 * rng.uniform();
            let stats: Vec<(u32, u32)> = true_p
                .iter()
                .map(|&p| {
                    // log-uniform trial counts 2..100
                    let n = (2.0f32 * (50.0f32).powf(rng.uniform())) as u32;
                    let wins = (0..n).filter(|_| rng.uniform() < p).count() as u32;
                    (wins, n)
                })
                .collect();
            oracle += true_p.iter().cloned().fold(0f32, f32::max);
            for (i, (_, s)) in strategies.iter().enumerate() {
                totals[i] += true_p[route(&stats, (2.0, 2.0), *s, &mut rng)];
            }
        }
        print!("  one-shot unequal-evidence E=8: ");
        for (i, (name, _)) in strategies.iter().enumerate() {
            print!("{name} {:.3}  ", totals[i] / trials as f32);
        }
        println!("oracle {:.3}", oracle / trials as f32);
    }
    // (b) One-shot, equal evidence: shrinkage cannot change the ranking.
    for ncal in [3u32, 50] {
        let trials = 2000;
        let mut totals = vec![0f32; strategies.len()];
        for t in 0..trials {
            let mut rng = Rng::new(500 + t);
            let e = 8;
            let mut true_p: Vec<f32> =
                (0..e).map(|_| (0.55 + 0.12 * rng.gauss()).clamp(0.05, 0.95)).collect();
            true_p[rng.range(e)] = 0.8 + 0.12 * rng.uniform();
            let stats: Vec<(u32, u32)> = true_p
                .iter()
                .map(|&p| ((0..ncal).filter(|_| rng.uniform() < p).count() as u32, ncal))
                .collect();
            for (i, (_, s)) in strategies.iter().enumerate() {
                totals[i] += true_p[route(&stats, (2.0, 2.0), *s, &mut rng)];
            }
        }
        print!("  one-shot equal-evidence n={ncal}: ");
        for (i, (name, _)) in strategies.iter().enumerate() {
            print!("{name} {:.3}  ", totals[i] / trials as f32);
        }
        println!();
    }
    // (c) Misspecified prior favouring a mediocre expert 0.
    {
        let trials = 2000;
        let (mut point, mut post) = (0f32, 0f32);
        for t in 0..trials {
            let mut rng = Rng::new(600 + t);
            let e = 8;
            let mut true_p: Vec<f32> =
                (0..e).map(|_| (0.55 + 0.12 * rng.gauss()).clamp(0.05, 0.95)).collect();
            true_p[0] = 0.55;
            true_p[1 + rng.range(e - 1)] = 0.85;
            let stats: Vec<(u32, u32)> = true_p
                .iter()
                .map(|&p| ((0..10).filter(|_| rng.uniform() < p).count() as u32, 10))
                .collect();
            point += true_p[route(&stats, (2.0, 2.0), RouteStrategy::Point, &mut rng)];
            // Prior alpha inflated for expert 0 only: emulate by adding
            // phantom wins to its stats for the Bayesian arm.
            let mut biased = stats.clone();
            biased[0].0 += 10;
            biased[0].1 += 10;
            post += true_p[route(&biased, (2.0, 2.0), RouteStrategy::PosteriorMean, &mut rng)];
        }
        println!(
            "  misspecified-prior (expert0 favoured): point {:.3} posterior_mean {:.3}",
            point / trials as f32,
            post / trials as f32
        );
    }
    // (d) Sequential routing (bandit): exploration pays over rounds.
    {
        let (trials, rounds, e) = (200usize, 200usize, 6usize);
        let seq_strategies: Vec<(&str, RouteStrategy)> = vec![
            ("greedy_point", RouteStrategy::Point),
            ("greedy_posterior_mean", RouteStrategy::PosteriorMean),
            ("thompson", RouteStrategy::Thompson),
            ("ucb(mean+1std)", RouteStrategy::Lcb(-1.0)),
        ];
        let mut totals = vec![0f32; seq_strategies.len()];
        let mut oracle = 0f32;
        for t in 0..trials {
            let mut setup = Rng::new(700 + t as u64);
            let mut true_p: Vec<f32> =
                (0..e).map(|_| (0.5 + 0.15 * setup.gauss()).clamp(0.05, 0.95)).collect();
            true_p[setup.range(e)] = 0.85;
            oracle += true_p.iter().cloned().fold(0f32, f32::max) * rounds as f32;
            for (i, (_, s)) in seq_strategies.iter().enumerate() {
                let mut rng = Rng::new(800 + t as u64);
                let mut stats = vec![(0u32, 0u32); e];
                // one calibration pull each
                for a in 0..e {
                    stats[a].1 += 1;
                    if rng.uniform() < true_p[a] {
                        stats[a].0 += 1;
                    }
                }
                let mut reward = 0f32;
                for _ in 0..rounds {
                    let pick = route(&stats, (2.0, 2.0), *s, &mut rng);
                    stats[pick].1 += 1;
                    if rng.uniform() < true_p[pick] {
                        stats[pick].0 += 1;
                        reward += 1.0;
                    }
                }
                totals[i] += reward;
            }
        }
        print!("  sequential T={rounds} cumulative reward: ");
        for (i, (name, _)) in seq_strategies.iter().enumerate() {
            print!("{name} {:.1}  ", totals[i] / trials as f32);
        }
        println!("oracle {:.1}", oracle / trials as f32);
    }
    // (e) Fallback generalist when specialists are unknown quantities.
    // Utility: specialist success +1 / failure -3 (catastrophic),
    // generalist success +1 / failure -0.5 (cheap). Under plain
    // success rate risk aversion should cost; under asymmetric cost
    // it should pay. Both reported.
    {
        let trials = 2000;
        let (mut post, mut fallback, mut post_u, mut fallback_u) = (0f32, 0f32, 0f32, 0f32);
        let utility = |pick: usize, p: f32| {
            if pick == 4 {
                p - 0.5 * (1.0 - p)
            } else {
                p - 3.0 * (1.0 - p)
            }
        };
        for t in 0..trials {
            let mut rng = Rng::new(900 + t);
            let mut true_p: Vec<f32> = (0..4).map(|_| 0.3 + 0.6 * rng.uniform()).collect();
            true_p.push(0.68); // generalist
            let mut stats: Vec<(u32, u32)> = true_p[..4]
                .iter()
                .map(|&p| ((0..3).filter(|_| rng.uniform() < p).count() as u32, 3))
                .collect();
            stats.push((136, 200));
            let a = route(&stats, (2.0, 2.0), RouteStrategy::PosteriorMean, &mut rng);
            let b = route(
                &stats,
                (2.0, 2.0),
                RouteStrategy::Fallback { k: 1.0, fallback: 4 },
                &mut rng,
            );
            post += true_p[a];
            fallback += true_p[b];
            post_u += utility(a, true_p[a]);
            fallback_u += utility(b, true_p[b]);
        }
        println!(
            "  fallback-generalist: success posterior_mean {:.3} fallback {:.3} | asym-utility posterior_mean {:.3} fallback {:.3}",
            post / trials as f32,
            fallback / trials as f32,
            post_u / trials as f32,
            fallback_u / trials as f32
        );
    }
}

fn main() {
    diffusion_ablation();
    mcts_ablation();
    verifier_ablation();
    self_distill_ablation();
    bayes_ablation();
}
