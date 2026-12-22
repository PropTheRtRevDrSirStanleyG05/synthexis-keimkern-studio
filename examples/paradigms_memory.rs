//! Memory-paradigm ablations for KeimKern (deterministic, synthetic).
//! Run: rustc -O examples/paradigms_memory.rs -o /tmp/paradigms_memory && /tmp/paradigms_memory
//! Each paradigm vs a matched-byte baseline; bytes printed for both arms.
//! Paradigm hyperparameters were swept on these same tasks (Hopfield beta,
//! ESN leak/spectral-radius/input-scale) and the best settings used —
//! disclosed in docs/paradigms-memory.md so wins/losses are not artifacts
//! of untuned defaults in either direction.
//! Verdicts + fit notes: docs/paradigms-memory.md

#[path = "../src/paradigms_memory.rs"]
mod paradigms_memory;
use paradigms_memory::*;

fn main() {
    println!("=== KeimKern memory paradigms: matched-byte ablations (deterministic) ===\n");
    titans();
    hopfield();
    hdc();
    echo_state();
    hebbian_stdp();
}

// --- 1. Titans: generalization + surprise-gate write savings vs KV buffer ---
fn titans() {
    println!("-- 1. Titans neural LTM (surprise-gated MLP memory) --");
    let (d, h) = (12usize, 24usize);
    // Value = fixed nonlinear function of key (generalization required).
    let mut rng = Rng::new(1001);
    let a: Vec<Vec<f32>> = (0..d).map(|_| (0..d).map(|_| rng.gauss() * 0.35).collect()).collect();
    let value_of = |k: &[f32]| -> Vec<f32> {
        (0..d).map(|i| {
            let lin: f32 = (0..d).map(|j| a[i][j] * k[j]).sum();
            let quad = 0.6 * k[i] * k[(i + 1) % d];
            (lin + quad).tanh()
        }).collect()
    };
    let rand_key = |rng: &mut Rng| -> Vec<f32> { (0..d).map(|_| rng.gauss() * 0.7).collect() };

    let trials = 5;
    let (mut mse_gated, mut mse_ungated, mut mse_buf) = (0f32, 0f32, 0f32);
    let (mut writes_gated, mut writes_ungated) = (0usize, 0usize);
    let (mut exact_titans, mut exact_buf) = (0f32, 0f32);
    let mut payload = 0usize;
    let mut buf_bytes = 0usize;
    for t in 0..trials {
        let mut rng = Rng::new(2000 + t);
        // Stream: 70% repeats from a 30-pair pool, 30% novel keys, 1200 steps.
        let pool: Vec<Vec<f32>> = (0..30).map(|_| rand_key(&mut rng)).collect();
        let stream: Vec<Vec<f32>> = (0..1200).map(|_| {
            if rng.unit() < 0.7 { pool[rng.below(pool.len())].clone() } else { rand_key(&mut rng) }
        }).collect();
        let test: Vec<Vec<f32>> = (0..200).map(|_| rand_key(&mut rng)).collect();

        let mut gated = TitansMemory::new(d, h, &mut Rng::new(3000 + t));
        let mut ungated = TitansMemory::new(d, h, &mut Rng::new(3000 + t));
        payload = gated.payload_bytes();
        let cap = payload / (2 * d * 4); // matched-byte KV buffer capacity
        let mut buf = KvBuffer::new(cap);
        buf_bytes = buf.payload_bytes(d);
        for k in &stream {
            let v = value_of(k);
            gated.present(k, &v, true);
            ungated.present(k, &v, false);
            buf.present(k, &v);
        }
        writes_gated += gated.writes;
        writes_ungated += ungated.writes;
        for k in &test {
            let v = value_of(k);
            mse_gated += mse(&gated.read(k), &v) / test.len() as f32;
            mse_ungated += mse(&ungated.read(k), &v) / test.len() as f32;
            mse_buf += mse(&buf.read(k), &v) / test.len() as f32;
        }
        // Exact-recall subtask: cap pairs stored once, queried exactly.
        let exact: Vec<Vec<f32>> = (0..cap).map(|_| rand_key(&mut rng)).collect();
        let mut mem2 = TitansMemory::new(d, h, &mut Rng::new(4000 + t));
        let mut buf2 = KvBuffer::new(cap);
        for _ in 0..40 { for k in &exact { mem2.present(k, &value_of(k), false); } }
        for k in &exact { buf2.present(k, &value_of(k)); }
        for k in &exact {
            exact_titans += mse(&mem2.read(k), &value_of(k)) / exact.len() as f32;
            exact_buf += mse(&buf2.read(k), &value_of(k)) / exact.len() as f32;
        }
    }
    let tr = trials as f32;
    println!("payload: Titans {payload} B (+ equal momentum runtime state) | KV buffer {buf_bytes} B ({} pairs)", buf_bytes / (2 * d * 4));
    println!("generalization MSE (unseen keys, {trials} trials): gated {:.4} | ungated {:.4} | KV buffer {:.4}",
        mse_gated / tr, mse_ungated / tr, mse_buf / tr);
    println!("writes over {} presentations: gated {} | ungated {} ({:.0}% saved)",
        1200 * trials, writes_gated, writes_ungated,
        100.0 * (1.0 - writes_gated as f32 / writes_ungated as f32));
    println!("exact-recall MSE (stored pairs): Titans {:.4} | KV buffer {:.4}", exact_titans / tr, exact_buf / tr);
    println!();
}

// --- 2. Modern Hopfield vs NN (same bytes) and classical (N=d matched) ---
fn hopfield() {
    println!("-- 2. Modern Hopfield associative memory --");
    let d = 64usize;
    for &n in &[32usize, 64, 128] {
        let trials: usize = 20;
        let (mut acc_mod, mut acc_nn, mut acc_cls) = (0f32, 0f32, 0f32);
        let (mut ov_mod, mut ov_cls) = (0f32, 0f32);
        let mut bytes = (0usize, 0usize);
        for t in 0..trials {
            let mut rng = Rng::new(5000 + 131 * t as u64 + n as u64);
            let patterns: Vec<Vec<f32>> = (0..n).map(|_| {
                (0..d).map(|_| if rng.unit() < 0.5 { -1.0 } else { 1.0 }).collect()
            }).collect();
            let modern = ModernHopfield::new(patterns.clone(), 48.0);
            let classical = ClassicalHopfield::new(&patterns);
            bytes = (modern.payload_bytes(), classical.payload_bytes());
            for p in &patterns {
                let mut cue = p.clone();
                for i in 0..d { if rng.unit() < 0.30 { cue[i] = -cue[i]; } }
                let rm = modern.retrieve(&cue);
                if &rm == p { acc_mod += 1.0; }
                ov_mod += dot(&rm, p) / d as f32;
                if &modern.retrieve_nn(&cue) == p { acc_nn += 1.0; }
                let rc = classical.retrieve(&cue, 20);
                if &rc == p { acc_cls += 1.0; }
                ov_cls += dot(&rc, p) / d as f32;
            }
        }
        let total = (trials * n) as f32;
        println!("N={n} patterns, d={d}, 30% cue flips: modern {:.1}% exact (overlap {:.3}) | NN same-bytes {:.1}% | classical {:.1}% (overlap {:.3})",
            100.0 * acc_mod / total, ov_mod / total, 100.0 * acc_nn / total,
            100.0 * acc_cls / total, ov_cls / total);
        println!("   bytes: modern/NN {} B | classical {} B{}", bytes.0, bytes.1,
            if n == d { " (matched at N=d)" } else { "" });
    }
    println!();
}

// --- 3. HDC/VSA vs matched-byte float VSA: role-filler capacity ---
fn hdc() {
    println!("-- 3. HDC / VSA hyperdimensional computing --");
    let dim_bits = 4096usize; // 512 B per hypervector
    let float_dim = dim_bits / 32; // 128 f32 = same 512 B
    let codebook_n = 256usize;
    for &r in &[4usize, 8, 16, 32] {
        let trials: usize = 200;
        let (mut hits_hdc, mut hits_float) = (0usize, 0usize);
        let (mut hdc_true, mut hdc_wrong, mut hdc_margin, mut hdc_unknown) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut float_true, mut float_wrong, mut float_unknown) =
            (Vec::new(), Vec::new(), Vec::new());
        for t in 0..trials {
            let mut rng = Rng::new(7000 + 17 * t as u64 + r as u64);
            let roles: Vec<HyperVec> = (0..r).map(|_| HyperVec::random(dim_bits, &mut rng)).collect();
            let fillers: Vec<HyperVec> = (0..codebook_n).map(|_| HyperVec::random(dim_bits, &mut rng)).collect();
            let chosen: Vec<usize> = (0..r).map(|_| rng.below(codebook_n)).collect();
            let bound: Vec<HyperVec> = roles.iter().zip(&chosen)
                .map(|(role, &c)| role.bind(&fillers[c])).collect();
            let record = HyperVec::bundle(&bound);
            let mut neg_rng = Rng::new(0x51a7_0000 + t as u64);
            let unknown_role = HyperVec::random(dim_bits, &mut neg_rng);
            let unknown_probe = record.unbind(&unknown_role);
            hdc_unknown.push(fillers.iter().map(|f| unknown_probe.similarity(f))
                .fold(f32::NEG_INFINITY, f32::max));
            for i in 0..r {
                let probe = record.unbind(&roles[i]);
                let scores: Vec<f32> = fillers.iter().map(|f| probe.similarity(f)).collect();
                let best = scores.iter().enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
                hits_hdc += usize::from(best.0 == chosen[i]);
                let correct = scores[chosen[i]];
                let incorrect = scores.iter().enumerate().filter(|(j, _)| *j != chosen[i])
                    .map(|(_, score)| *score).fold(f32::NEG_INFINITY, f32::max);
                hdc_true.push(correct);
                hdc_wrong.push(incorrect);
                hdc_margin.push(correct - incorrect);
            }
            // Float baseline, same bytes per vector, same task shape.
            let fv = FloatVsa { dim: float_dim };
            let froles: Vec<Vec<f32>> = (0..r).map(|_| fv.random_vec(&mut rng)).collect();
            let ffillers: Vec<Vec<f32>> = (0..codebook_n).map(|_| fv.random_vec(&mut rng)).collect();
            let fbound: Vec<Vec<f32>> = froles.iter().zip(&chosen)
                .map(|(role, &c)| FloatVsa::bind(role, &ffillers[c])).collect();
            let frecord = FloatVsa::bundle(&fbound);
            let mut fneg_rng = Rng::new(0x19a7_0000 + t as u64);
            let funknown_role = fv.random_vec(&mut fneg_rng);
            let funknown_probe = FloatVsa::bind(&frecord, &funknown_role);
            float_unknown.push(ffillers.iter().map(|f| FloatVsa::similarity(&funknown_probe, f))
                .fold(f32::NEG_INFINITY, f32::max));
            for i in 0..r {
                let probe = FloatVsa::bind(&frecord, &froles[i]);
                let scores: Vec<f32> = ffillers.iter()
                    .map(|f| FloatVsa::similarity(&probe, f)).collect();
                let best = scores.iter().enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
                hits_float += usize::from(best.0 == chosen[i]);
                float_true.push(scores[chosen[i]]);
                float_wrong.push(scores.iter().enumerate().filter(|(j, _)| *j != chosen[i])
                    .map(|(_, score)| *score).fold(f32::NEG_INFINITY, f32::max));
            }
        }
        let total = trials * r;
        let mean = |xs: &[f32]| xs.iter().sum::<f32>() / xs.len() as f32;
        let min = |xs: &[f32]| xs.iter().copied().fold(f32::INFINITY, f32::min);
        let max = |xs: &[f32]| xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        println!("record of {r} pairs, {codebook_n}-candidate codebook: HDC top1 {:.1}% (true mean {:.4}, max-incorrect mean {:.4}, min margin {:.4}, absent-role top mean/max {:.4}/{:.4}) | float-VSA top1 {:.1}% (true mean {:.4}, max-incorrect mean {:.4}, absent-role top mean/max {:.4}/{:.4})",
            100.0 * hits_hdc as f32 / total as f32,
            mean(&hdc_true), mean(&hdc_wrong), min(&hdc_margin), mean(&hdc_unknown), max(&hdc_unknown),
            100.0 * hits_float as f32 / total as f32,
            mean(&float_true), mean(&float_wrong), mean(&float_unknown), max(&float_unknown));
    }
    println!("bytes per vector: HDC {} B ({} bits) | float-VSA {} B ({} f32 dims)",
        dim_bits / 8, dim_bits, float_dim * 4, float_dim);
    println!();
}

// --- 4. Echo-state reservoir on NARMA-10 vs AR + random features ---
fn echo_state() {
    println!("-- 4. Echo-state reservoir (NARMA-10) --");
    let n = 128usize;
    let trials = 5;
    let (mut e_esn, mut e_ar, mut e_rf) = (0f32, 0f32, 0f32);
    let (mut proc_bytes, mut mat_bytes) = (0usize, 0usize);
    for t in 0..trials {
        let mut rng = Rng::new(9000 + t);
        let total = 3200usize;
        let u: Vec<f32> = (0..total).map(|_| rng.unit() * 0.5).collect();
        let mut y = vec![0f32; total];
        for i in 10..total - 1 {
            let s: f32 = (0..10).map(|k| y[i - k]).sum();
            y[i + 1] = 0.3 * y[i] + 0.05 * y[i] * s + 1.5 * u[i - 9] * u[i] + 0.1;
        }
        let (train_end, wash) = (2200usize, 200usize);
        // ESN features.
        let mut esn = EchoState::new(n, 0.1, 0.99, 0.5, 1.0, &mut Rng::new(9100 + t));
        proc_bytes = esn.procedural_bytes();
        mat_bytes = esn.materialized_bytes();
        let mut states: Vec<Vec<f32>> = Vec::new();
        for i in 0..total { states.push(esn.step(u[i]).to_vec()); }
        let fit_eval = |feats: &[Vec<f32>]| -> f32 {
            let xtr: Vec<Vec<f32>> = feats[wash..train_end].to_vec();
            let ytr: Vec<f32> = (wash..train_end).map(|i| y[i + 1]).collect();
            let w = ridge_fit(&xtr, &ytr, 1e-4);
            let yte: Vec<f32> = (train_end..total - 1).map(|i| y[i + 1]).collect();
            let mean = yte.iter().sum::<f32>() / yte.len() as f32;
            let var = yte.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / yte.len() as f32;
            let mse_te: f32 = (train_end..total - 1)
                .map(|i| { let e = ridge_predict(&w, &feats[i]) - y[i + 1]; e * e })
                .sum::<f32>() / yte.len() as f32;
            (mse_te / var).sqrt() // NRMSE
        };
        e_esn += fit_eval(&states);
        // AR baseline: raw input window of length n (same readout size).
        let ar_feats: Vec<Vec<f32>> = (0..total).map(|i| {
            (0..n).map(|k| if i >= k { u[i - k] } else { 0.0 }).collect()
        }).collect();
        e_ar += fit_eval(&ar_feats);
        // Random-feature baseline: nonlinear window, no recurrence.
        let rf = RandomFeatures::new(n, 16, &mut Rng::new(9200 + t));
        let rf_feats: Vec<Vec<f32>> = (0..total).map(|i| rf.features(&u[..=i])).collect();
        e_rf += fit_eval(&rf_feats);
    }
    let tr = trials as f32;
    println!("NARMA-10 test NRMSE ({trials} trials, lower better): ESN {:.4} | linear AR({n}) {:.4} | random-features(window16) {:.4}",
        e_esn / tr, e_ar / tr, e_rf / tr);
    println!("bytes: ESN procedural (seed+readout) {proc_bytes} B | ESN materialized {mat_bytes} B | AR readout {} B | RF procedural {} B",
        (n + 1) * 4, 8 + (n + 1) * 4);
    println!();
}

// --- 5. Hebbian (Oja) feature learning + STDP sequence direction ---
fn hebbian_stdp() {
    println!("-- 5. Hebbian / STDP local learning --");
    // 5a. Oja vs random projection vs PCA (same bytes), few-label probe.
    let (d, m, classes) = (32usize, 8usize, 8usize);
    let trials = 5;
    let (mut acc_oja, mut acc_rand, mut acc_pca) = (0f32, 0f32, 0f32);
    for t in 0..trials {
        let mut rng = Rng::new(11000 + t);
        let protos: Vec<Vec<f32>> = (0..classes).map(|_| {
            (0..d).map(|_| if rng.unit() < 0.25 { 1.0 } else { 0.0 }).collect()
        }).collect();
        let sample = |rng: &mut Rng| -> (Vec<f32>, usize) {
            let c = rng.below(classes);
            let x: Vec<f32> = protos[c].iter()
                .map(|&p| if rng.unit() < 0.15 { 1.0 - p } else { p }).collect();
            (x, c)
        };
        let unlabeled: Vec<Vec<f32>> = (0..3000).map(|_| sample(&mut rng).0).collect();
        let labeled: Vec<(Vec<f32>, usize)> = (0..40).map(|_| sample(&mut rng)).collect(); // 5/class avg
        let test: Vec<(Vec<f32>, usize)> = (0..500).map(|_| sample(&mut rng)).collect();

        let mut oja = OjaUnits::new(d, m, &mut Rng::new(11100 + t));
        for epoch in 0..3 {
            let lr = 0.02 / (1.0 + epoch as f32);
            for x in &unlabeled { oja.present(x, lr); }
        }
        let pca = pca_units(&unlabeled, m, &mut Rng::new(11200 + t));
        let rand_units: Vec<Vec<f32>> = (0..m).map(|_| {
            let mut v: Vec<f32> = (0..d).map(|_| rng.gauss()).collect();
            let nv = norm(&v); for x in v.iter_mut() { *x /= nv; } v
        }).collect();
        let probe = |units: &[Vec<f32>]| -> f32 {
            let feat = |x: &[f32]| units.iter().map(|row| dot(row, x)).collect::<Vec<f32>>();
            let mut centroids = vec![vec![0f32; m]; classes];
            let mut counts = vec![0usize; classes];
            for (x, c) in &labeled {
                let f = feat(x);
                for j in 0..m { centroids[*c][j] += f[j]; }
                counts[*c] += 1;
            }
            for c in 0..classes { if counts[c] > 0 { for j in 0..m { centroids[c][j] /= counts[c] as f32; } } }
            let correct = test.iter().filter(|(x, c)| {
                let f = feat(x);
                let best = (0..classes)
                    .min_by(|&x2, &y2| mse(&f, &centroids[x2]).partial_cmp(&mse(&f, &centroids[y2])).unwrap())
                    .unwrap();
                best == *c
            }).count();
            correct as f32 / test.len() as f32
        };
        acc_oja += probe(&oja.w);
        acc_pca += probe(&pca);
        acc_rand += probe(&rand_units);
    }
    let tr = trials as f32;
    println!("few-label probe acc ({trials} trials): Oja-Hebbian {:.1}% | PCA {:.1}% | random projection {:.1}% (all {} B)",
        100.0 * acc_oja / tr, 100.0 * acc_pca / tr, 100.0 * acc_rand / tr, m * d * 4);

    // 5b. STDP vs symmetric Hebbian vs supervised counts (same matrix bytes).
    let n = 16usize;
    let (mut acc_stdp, mut acc_sym, mut acc_cnt) = (0f32, 0f32, 0f32);
    for t in 0..trials {
        let mut rng = Rng::new(12000 + t);
        // Asymmetric Markov chain: each state has a preferred successor.
        let pref: Vec<usize> = (0..n).map(|_| rng.below(n)).collect();
        let gen = |rng: &mut Rng, len: usize| -> Vec<usize> {
            let mut s = rng.below(n);
            (0..len).map(|_| {
                let cur = s;
                s = if rng.unit() < 0.8 { pref[s] } else { rng.below(n) };
                cur
            }).collect()
        };
        let train = gen(&mut rng, 20000);
        let test = gen(&mut rng, 2000);
        let mut stdp = StdpTransitions::new(n);
        let mut sym = vec![vec![0f32; n]; n];
        let mut cnt = vec![vec![0f32; n]; n];
        for w in train.windows(2) {
            stdp.observe_pair(w[0], w[1]);
            sym[w[0]][w[1]] += 1.0;
            sym[w[1]][w[0]] += 1.0; // symmetric: direction erased
            cnt[w[0]][w[1]] += 1.0;
        }
        let argmax = |row: &[f32]| row.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap();
        for w in test.windows(2) {
            if stdp.predict_next(w[0]) == w[1] { acc_stdp += 1.0; }
            if argmax(&sym[w[0]]) == w[1] { acc_sym += 1.0; }
            if argmax(&cnt[w[0]]) == w[1] { acc_cnt += 1.0; }
        }
    }
    let total = (trials * 1999) as f32;
    println!("next-state acc: STDP {:.1}% | symmetric Hebbian {:.1}% | supervised counts {:.1}% (all {} B)",
        100.0 * acc_stdp / total, 100.0 * acc_sym / total, 100.0 * acc_cnt / total, n * n * 4);
    println!();
}
