//! JEPA into universal tokenizer + TTT bridge: four-surface ablation.
//! Stanley (2026-12-12): see if JEPA fits. Arms always include
//! tokenizer+TTT alone; JEPA kept per surface only where it wins at
//! matched bytes/data. Synthetic structured fixture (topic-clustered
//! universal tokens, rotated expert dialect) — directional mechanism
//! evidence, not product claims. See docs/jepa-tokenizer-ttt.md.
//! Run: rustc --edition 2021 -O examples/jepa_bridge_ablate.rs -o /tmp/jba && /tmp/jba
#[path = "../src/jepa_bridge.rs"]
mod jepa_bridge;
#[path = "../src/ttt_bridge.rs"]
mod ttt_bridge;

use jepa_bridge::*;
use ttt_bridge::TttBridge;

const D: usize = 32; // latent / hidden dim
const VOCAB: usize = 384; // universal tokens
const TOPICS: usize = 12;
const RANK: usize = 8; // bridge rank

fn gauss_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gauss() * scale).collect()
}

/// True semantic token vectors: topic center + token offset. The
/// semantic subspace is ~TOPICS-dimensional inside D — the structure
/// JEPA is hypothesised to recover and random codes lack.
fn semantic_table(seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let per = VOCAB / TOPICS;
    let centers: Vec<Vec<f32>> = (0..TOPICS)
        .map(|_| {
            let mut c = gauss_vec(&mut rng, D, 1.0);
            let n = c.iter().map(|x| x * x).sum::<f32>().sqrt();
            c.iter_mut().for_each(|x| *x /= n);
            c
        })
        .collect();
    let mut table = vec![0.0; VOCAB * D];
    for t in 0..VOCAB {
        let topic = t / per;
        for d in 0..D {
            table[t * D + d] = centers[topic][d] + 0.35 * rng.gauss() / (D as f32).sqrt() * 3.0;
        }
    }
    table
}

/// Topic-persistent token sequences (universal-id stream stand-in).
fn gen_seqs(rng: &mut Rng, n: usize, len: usize) -> Vec<Vec<u32>> {
    let per = VOCAB / TOPICS;
    (0..n)
        .map(|_| {
            let mut topic = rng.below(TOPICS);
            (0..len)
                .map(|_| {
                    if rng.unit() < 0.08 {
                        topic = rng.below(TOPICS);
                    }
                    (topic * per + rng.below(per)) as u32
                })
                .collect()
        })
        .collect()
}

/// Random orthogonal matrix (Gram-Schmidt), expert dialect rotation.
fn orthogonal(rng: &mut Rng, d: usize) -> Vec<f32> {
    let mut rows: Vec<Vec<f32>> = (0..d).map(|_| gauss_vec(rng, d, 1.0)).collect();
    for i in 0..d {
        for j in 0..i {
            let dot: f32 = rows[i].iter().zip(&rows[j]).map(|(a, b)| a * b).sum();
            for k in 0..d {
                rows[i][k] -= dot * rows[j][k];
            }
        }
        let n = rows[i].iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        rows[i].iter_mut().for_each(|x| *x /= n);
    }
    rows.concat()
}

fn apply_mat(m: &[f32], x: &[f32], d: usize) -> Vec<f32> {
    (0..d)
        .map(|i| (0..d).map(|j| m[i * d + j] * x[j]).sum())
        .collect()
}

/// Bridge chunk from an embedding table: host delta da = emb[token],
/// expert delta db = R emb[token] + noise. Returns (db, da).
fn emb_chunk(
    rng: &mut Rng,
    emb: &[f32],
    rot: &[f32],
    n: usize,
    noise: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut db = Vec::with_capacity(n * D);
    let mut da = Vec::with_capacity(n * D);
    for _ in 0..n {
        let t = rng.below(VOCAB);
        let row = &emb[t * D..(t + 1) * D];
        da.extend_from_slice(row);
        let r = apply_mat(rot, row, D);
        db.extend(r.iter().map(|x| x + noise * rng.gauss() / (D as f32).sqrt()));
    }
    (db, da)
}

fn bridge_cos_loss(bridge: &TttBridge, db: &[f32], da: &[f32]) -> (f32, f32) {
    let mut pred = vec![0.0; db.len()];
    bridge.apply(db, &mut pred);
    (batch_cosine(&pred, da, D), relative_mse(&pred, da))
}

// ------------------------------------------------------------------
// Exp 1: masked-span JEPA embeddings -> adapter/bridge alignment.
// ------------------------------------------------------------------
fn exp1(seed: u64) -> Vec<(String, Vec<(f32, f32)>, Option<usize>, f32)> {
    let semantic = semantic_table(seed);
    let mut rng = Rng::new(seed ^ 0x1111);
    let rot = orthogonal(&mut rng, D);
    let train_seqs = gen_seqs(&mut rng, 256, 24);

    // JEPA pretrain universal embeddings.
    let mut jepa = MaskedSpanJepa::new(VOCAB, D, seed ^ 0x2222, 0.99);
    jepa.target_last_token = true;
    jepa.normalize_rows = true;
    let random_emb = jepa.emb.clone();
    let mut jrng = Rng::new(seed ^ 0x3333);
    let mut energy = 0.0;
    for step in 0..1500 {
        let batch: Vec<Vec<u32>> = (0..64)
            .map(|_| train_seqs[jrng.below(train_seqs.len())].clone())
            .collect();
        energy = jepa.train_step(&batch, 2.0, &mut jrng);
        let _ = step;
    }
    let (norm, std) = jepa.embedding_stats();
    // Topic structure: same-topic vs cross-topic embedding cosine.
    let topic_cos = |emb: &[f32]| -> (f32, f32) {
        let per = VOCAB / TOPICS;
        let (mut same, mut cross, mut n) = (0.0f32, 0.0f32, 0usize);
        for t in 0..TOPICS {
            for a in 0..per {
                let i = t * per + a;
                let j = t * per + (a + 1) % per;
                let k = ((t + 1) % TOPICS) * per + a;
                same += cosine(&emb[i * D..(i + 1) * D], &emb[j * D..(j + 1) * D]);
                cross += cosine(&emb[i * D..(i + 1) * D], &emb[k * D..(k + 1) * D]);
                n += 1;
            }
        }
        (same / n as f32, cross / n as f32)
    };
    let (js, jc) = topic_cos(&jepa.emb);
    let (rs, rc) = topic_cos(&random_emb);
    eprintln!(
        "  seed {seed}: JEPA energy {energy:.4} norm {norm:.2} std {std:.3} topic cos same/cross JEPA {js:.3}/{jc:.3} random {rs:.3}/{rc:.3}"
    );

    let arms: Vec<(String, Vec<f32>)> = vec![
        ("random emb + TTT".into(), random_emb),
        ("JEPA emb + TTT".into(), jepa.emb.clone()),
        ("oracle semantic + TTT".into(), semantic),
    ];
    let mut out = Vec::new();
    for (name, emb) in arms {
        // Rescale table to unit mean row norm (matched bytes/scale).
        let mean_norm = (0..VOCAB)
            .map(|t| {
                emb[t * D..(t + 1) * D]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt()
            })
            .sum::<f32>()
            / VOCAB as f32;
        let emb: Vec<f32> = emb.iter().map(|x| x / mean_norm).collect();
        let mut bridge = TttBridge::new(D, RANK, 0.2, 0.02, seed);
        let mut crng = Rng::new(seed ^ 0x4444); // identical chunks per arm
        let (eval_db, eval_da) = emb_chunk(&mut Rng::new(seed ^ 0x5555), &emb, &rot, 512, 0.3);
        let mut marks = Vec::new();
        let mut tokens_to = None;
        for step in 1..=120usize {
            let (db, da) = emb_chunk(&mut crng, &emb, &rot, 32, 0.3);
            bridge.update(&db, &da);
            let (cos, loss) = bridge_cos_loss(&bridge, &eval_db, &eval_da);
            if tokens_to.is_none() && cos >= 0.5 {
                tokens_to = Some(step * 32);
            }
            if [10, 30, 60, 120].contains(&step) {
                marks.push((cos, loss));
            }
        }
        out.push((name, marks, tokens_to, energy));
    }
    out
}

// ------------------------------------------------------------------
// Exp 2: energy-gated TTT writes on a redundant + novel stream.
// ------------------------------------------------------------------
fn task_chunk(rng: &mut Rng, n: usize, shift: usize) -> (Vec<f32>, Vec<f32>) {
    let db: Vec<f32> = (0..n * D).map(|_| rng.gauss()).collect();
    let mut da = db.clone();
    for t in 0..n {
        for i in 0..D {
            da[t * D + i] += 0.6 * db[t * D + (i + shift) % D];
        }
    }
    (db, da)
}

/// Latent-state chunk: rows are z + noise, da adds the expert's
/// dialect delta; z evolves under the expert's dynamics. Chunk means
/// therefore carry expert identity (mean db ~ z, mean da ~ z +
/// 0.6 roll(z, shift)) — the latent JEPA predicts over.
fn z_chunk(rng: &mut Rng, z: &[f32], shift: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut db = vec![0.0; 32 * D];
    for t in 0..32 {
        for i in 0..D {
            db[t * D + i] = z[i] + 0.5 * rng.gauss();
        }
    }
    let mut da = db.clone();
    for t in 0..32 {
        for i in 0..D {
            da[t * D + i] += 0.6 * db[t * D + (i + shift) % D];
        }
    }
    let new_z: Vec<f32> = (0..D)
        .map(|i| 0.7 * z[i] + 0.2 * z[(i + shift) % D] + 0.3 * rng.gauss())
        .collect();
    (db, da, new_z)
}

fn chunk_mean(x: &[f32]) -> Vec<f32> {
    (0..D)
        .map(|d| (0..32).map(|t| x[t * D + d]).sum::<f32>() / 32.0)
        .collect()
}

struct StreamChunk {
    db: Vec<f32>,
    da: Vec<f32>,
    energy: f32, // JEPA energy of chunk mean transition
    phase: usize, // 0 = A, 1 = B, 2 = A return
}

fn exp2(seed: u64) -> Vec<(String, usize, f32, f32, f32)> {
    // Predictor trained on domain-A latent transitions (chunk means).
    let mut rng = Rng::new(seed ^ 0x6666);
    let mut predictor = LatentPredictor::new(D, seed ^ 0x7777);
    let mut z = gauss_vec(&mut rng, D, 1.0);
    for _ in 0..300 {
        let (db, da, nz) = z_chunk(&mut rng, &z, 1);
        z = nz;
        predictor.train_batch(&chunk_mean(&db), &chunk_mean(&da), 0.5, None);
    }
    let chunk_energy = |pred: &LatentPredictor, db: &[f32], da: &[f32]| -> f32 {
        let (m_db, m_da) = (chunk_mean(db), chunk_mean(da));
        let scale = (m_da.iter().map(|x| x * x).sum::<f32>() / D as f32).max(1e-9);
        pred.energy(&m_db, &m_da) / scale
    };

    // Stream: A (70% exact repeats) -> B fresh -> A return fresh.
    let mut srng = Rng::new(seed ^ 0x8888);
    let mut stream: Vec<StreamChunk> = Vec::new();
    let mut z = gauss_vec(&mut srng, D, 1.0);
    let mut prev: Option<(Vec<f32>, Vec<f32>)> = None;
    for i in 0..40 {
        let (db, da) = if i > 0 && srng.unit() < 0.7 {
            prev.clone().unwrap()
        } else {
            let (db, da, nz) = z_chunk(&mut srng, &z, 1);
            z = nz;
            (db, da)
        };
        prev = Some((db.clone(), da.clone()));
        let e = chunk_energy(&predictor, &db, &da);
        stream.push(StreamChunk { db, da, energy: e, phase: 0 });
    }
    for _ in 0..40 {
        let (db, da, nz) = z_chunk(&mut srng, &z, 7);
        z = nz;
        let e = chunk_energy(&predictor, &db, &da);
        stream.push(StreamChunk { db, da, energy: e, phase: 1 });
    }
    for _ in 0..20 {
        let (db, da, nz) = z_chunk(&mut srng, &z, 1);
        z = nz;
        let e = chunk_energy(&predictor, &db, &da);
        stream.push(StreamChunk { db, da, energy: e, phase: 2 });
    }
    let (eval_a_db, eval_a_da) = task_chunk(&mut Rng::new(seed ^ 0x9999), 256, 1);
    let (eval_b_db, eval_b_da) = task_chunk(&mut Rng::new(seed ^ 0xaaaa), 256, 7);

    // First pass: energy gate, to get matched write fraction.
    let run = |mode: &str, write_prob: f32| -> (usize, f32, f32, f32) {
        let mut bridge = TttBridge::new(D, RANK, 0.1, 0.02, seed);
        let mut gate = EnergyGate::new(1.3, 0.0, 15);
        let mut loss_gate = EnergyGate::new(1.3, 0.0, 15);
        let mut rrng = Rng::new(seed ^ 0xbbbb);
        let mut writes = 0usize;
        let mut a_after_a = 0.0;
        for (i, chunk) in stream.iter().enumerate() {
            if i == 40 {
                a_after_a = bridge.eval_loss(&eval_a_db, &eval_a_da);
                bridge.snapshot_anchor();
            }
            let write = match mode {
                "always" => true,
                "energy" => gate.decide(chunk.energy),
                "delta-loss" => {
                    let l = bridge.eval_loss(&chunk.db, &chunk.da);
                    loss_gate.decide(l)
                }
                "random" => rrng.unit() < write_prob,
                _ => unreachable!(),
            };
            if write {
                bridge.update(&chunk.db, &chunk.da);
                writes += 1;
            }
        }
        let a_final = bridge.eval_loss(&eval_a_db, &eval_a_da);
        let b_final = bridge.eval_loss(&eval_b_db, &eval_b_da);
        (writes, a_after_a, a_final, b_final)
    };

    let energy_res = run("energy", 0.0);
    let frac = energy_res.0 as f32 / stream.len() as f32;
    vec![
        ("always write".into(), run("always", 1.0)),
        ("JEPA energy gate".into(), energy_res),
        ("delta-loss gate".into(), run("delta-loss", 0.0)),
        ("random matched".into(), run("random", frac)),
    ]
    .into_iter()
    .map(|(name, (w, a0, a1, b))| (name, w, a0, a1, b))
    .collect()
}

// ------------------------------------------------------------------
// Exp 3: JEPA alignment loss added to delta imitation.
// ------------------------------------------------------------------
fn exp3(seed: u64) -> Vec<(String, f32, f32, f32)> {
    let semantic = semantic_table(seed);
    let mut rng = Rng::new(seed ^ 0xcccc);
    let rot = orthogonal(&mut rng, D);
    // Future universal latent dynamics F: 0.7 I + 0.3 roll1.
    let future = |da: &[f32]| -> Vec<f32> {
        let n = da.len() / D;
        let mut out = vec![0.0; da.len()];
        for t in 0..n {
            for i in 0..D {
                out[t * D + i] = 0.7 * da[t * D + i] + 0.3 * da[t * D + (i + 1) % D];
            }
        }
        out
    };
    // Predictor pretrained on clean host (da -> future) pairs.
    let mut predictor = LatentPredictor::new(D, seed ^ 0xdddd);
    let mut prng = Rng::new(seed ^ 0xeeee);
    for _ in 0..300 {
        let (_, da) = emb_chunk(&mut prng, &semantic, &rot, 32, 0.0);
        let fut = future(&da);
        predictor.train_batch(&da, &fut, 0.5, None);
    }

    let mut out = Vec::new();
    // (name, lambda, delta_updates_per_chunk) — delta x2 is the
    // matched-compute control for the extra alignment step;
    // align-only (0 delta updates) tests JEPA term standalone.
    for (name, lambda, delta_updates) in [
        ("delta only", 0.0f32, 1usize),
        ("delta x2 (matched compute)", 0.0, 2),
        ("delta + JEPA align 0.5", 0.5, 1),
        ("delta + JEPA align 2.0", 2.0, 1),
        ("JEPA align only 2.0", 2.0, 0),
    ] {
        let mut bridge = TttBridge::new(D, RANK, 0.1, 0.02, seed);
        let mut crng = Rng::new(seed ^ 0xffff); // identical chunks
        for _ in 0..40 {
            // Noisy teacher delta (host delta + noise); future latent clean.
            let (db, da_clean) = emb_chunk(&mut crng, &semantic, &rot, 32, 0.3);
            let da_noisy: Vec<f32> = da_clean
                .iter()
                .map(|x| x + 0.8 * crng.gauss() / (D as f32).sqrt())
                .collect();
            for _ in 0..delta_updates {
                bridge.update(&db, &da_noisy);
            }
            if lambda > 0.0 {
                // Extra alignment step: backprop grad wrt adapted rows
                // into bridge (U, V). adapted = db + gate*(db@V)@U^T.
                let mut adapted = vec![0.0; db.len()];
                bridge.apply(&db, &mut adapted);
                let fut = future(&da_clean);
                let (_, g_adapted) = alignment_loss_grad(&predictor, &adapted, &fut);
                let gate = bridge.gate();
                let n = db.len() / D;
                let mut gu = vec![0.0f32; D * RANK];
                let mut gv = vec![0.0f32; D * RANK];
                for t in 0..n {
                    let mut h = vec![0.0f32; RANK];
                    for j in 0..RANK {
                        h[j] = (0..D).map(|i| db[t * D + i] * bridge.v[i * RANK + j]).sum();
                    }
                    let mut eu = vec![0.0f32; RANK];
                    for j in 0..RANK {
                        eu[j] = (0..D)
                            .map(|i| g_adapted[t * D + i] * bridge.u[i * RANK + j])
                            .sum();
                    }
                    for i in 0..D {
                        for j in 0..RANK {
                            gu[i * RANK + j] += gate * g_adapted[t * D + i] * h[j];
                            gv[i * RANK + j] += gate * db[t * D + i] * eu[j];
                        }
                    }
                }
                let lr = 0.1 * lambda;
                for i in 0..D * RANK {
                    bridge.u[i] -= lr * gu[i];
                    bridge.v[i] -= lr * gv[i];
                }
            }
        }
        let (eval_db, eval_da) = emb_chunk(&mut Rng::new(seed ^ 0x1234), &semantic, &rot, 512, 0.3);
        let (cos, loss) = bridge_cos_loss(&bridge, &eval_db, &eval_da);
        let mut adapted = vec![0.0; eval_db.len()];
        bridge.apply(&eval_db, &mut adapted);
        let fut = future(&eval_da);
        let (align_energy, _) = alignment_loss_grad(&predictor, &adapted, &fut);
        out.push((name.into(), cos, loss, align_energy));
    }
    out
}

// ------------------------------------------------------------------
// Exp 4: latent future-state prediction across expert switches.
// ------------------------------------------------------------------
fn exp4(seed: u64) -> Vec<(String, f32, f32, usize)> {
    // Chunk stream alternating A/B tasks every 30 chunks, 4 phases.
    // Detector observes chunk-mean latent transitions; on detection
    // the bridge snapshots its anchor (protect previous expert).
    // Arms: no detector, JEPA detector, oracle switch snapshot.
    let mut srng = Rng::new(seed ^ 0x2345);
    let mut stream: Vec<(Vec<f32>, Vec<f32>, usize)> = Vec::new();
    let mut z = gauss_vec(&mut srng, D, 1.0);
    for phase in 0..4 {
        let shift = if phase % 2 == 0 { 1 } else { 7 };
        for _ in 0..30 {
            let (db, da, nz) = z_chunk(&mut srng, &z, shift);
            z = nz;
            stream.push((db, da, phase));
        }
    }
    let (eval_a_db, eval_a_da) = task_chunk(&mut Rng::new(seed ^ 0x3456), 256, 1);
    let (eval_b_db, eval_b_da) = task_chunk(&mut Rng::new(seed ^ 0x4567), 256, 7);

    let mut out = Vec::new();
    for mode in ["no detector", "JEPA switch detector", "oracle snapshot"] {
        let mut bridge = TttBridge::new(D, RANK, 0.1, 0.02, seed);
        let mut det = SwitchDetector::new(D, 2.5, seed ^ 0x5678);
        let mut detections = 0usize;
        let mut prev_mean: Option<Vec<f32>> = None;
        let mut loss_area = 0.0f32; // sum of eval loss on current phase
        for (i, (db, da, phase)) in stream.iter().enumerate() {
            let switch = i > 0 && stream[i - 1].2 != *phase;
            match mode {
                "oracle snapshot" => {
                    if switch {
                        bridge.snapshot_anchor();
                        detections += 1;
                    }
                }
                "JEPA switch detector" => {
                    let _ = &prev_mean;
                    let (_, detected) =
                        det.observe(&chunk_mean(db), &chunk_mean(da), 0.5);
                    if detected {
                        bridge.snapshot_anchor();
                        detections += 1;
                    }
                }
                _ => {}
            }
            bridge.update(db, da);
            // Loss on the phase just trained (spike area proxy).
            let (edb, eda) = if phase % 2 == 0 {
                (&eval_a_db, &eval_a_da)
            } else {
                (&eval_b_db, &eval_b_da)
            };
            loss_area += bridge.eval_loss(edb, eda);
        }
        let a_final = bridge.eval_loss(&eval_a_db, &eval_a_da);
        let b_final = bridge.eval_loss(&eval_b_db, &eval_b_da);
        out.push((
            mode.into(),
            loss_area / stream.len() as f32,
            (a_final + b_final) / 2.0,
            detections,
        ));
    }
    out
}

fn main() {
    let seeds = [101u64, 202, 303];
    println!("JEPA into universal tokenizer + TTT bridge — ablation (3 seeds, mean)");
    println!("fixture: D={D} vocab={VOCAB} topics={TOPICS} bridge rank={RANK}\n");

    println!("== Exp1 masked-span JEPA embeddings -> bridge alignment ==");
    let mut agg: Vec<(String, Vec<(f32, f32)>, Vec<f32>)> = Vec::new();
    for seed in seeds {
        for (name, marks, tokens_to, _) in exp1(seed) {
            let entry = agg.iter_mut().find(|(n, _, _)| *n == name);
            match entry {
                Some((_, m, t)) => {
                    for (i, (c, l)) in marks.iter().enumerate() {
                        m[i].0 += c / seeds.len() as f32;
                        m[i].1 += l / seeds.len() as f32;
                    }
                    t.push(tokens_to.map(|x| x as f32).unwrap_or(f32::NAN));
                }
                None => {
                    let marks: Vec<(f32, f32)> = marks
                        .iter()
                        .map(|(c, l)| (c / seeds.len() as f32, l / seeds.len() as f32))
                        .collect();
                    agg.push((
                        name,
                        marks,
                        vec![tokens_to.map(|x| x as f32).unwrap_or(f32::NAN)],
                    ));
                }
            }
        }
    }
    for (name, marks, tokens) in &agg {
        let tok = tokens.iter().filter(|x| !x.is_nan()).sum::<f32>()
            / tokens.iter().filter(|x| !x.is_nan()).count().max(1) as f32;
        println!(
            "{name:26} cos@10/30/60/120 chunks: {:.3}/{:.3}/{:.3}/{:.3}  loss@120 {:.3}  tokens-to-cos0.5 {:.0}",
            marks[0].0, marks[1].0, marks[2].0, marks[3].0, marks[3].1, tok
        );
    }

    println!("\n== Exp2 energy-gated TTT writes (100-chunk redundant+novel stream) ==");
    let mut agg2: Vec<(String, [f32; 4])> = Vec::new();
    for seed in seeds {
        for (name, writes, a0, a1, b) in exp2(seed) {
            let vals = [writes as f32, a0, a1, b];
            match agg2.iter_mut().find(|(n, _)| *n == name) {
                Some((_, m)) => {
                    for i in 0..4 {
                        m[i] += vals[i] / seeds.len() as f32;
                    }
                }
                None => agg2.push((
                    name,
                    vals.map(|v| v / seeds.len() as f32),
                )),
            }
        }
    }
    for (name, m) in &agg2 {
        println!(
            "{name:22} writes {:5.1}/100  A loss after-A {:.3} -> final {:.3} (forget {:+.3})  B final {:.3}",
            m[0],
            m[1],
            m[2],
            m[2] - m[1],
            m[3]
        );
    }

    println!("\n== Exp3 JEPA alignment loss vs delta imitation (noisy teacher) ==");
    let mut agg3: Vec<(String, [f32; 3])> = Vec::new();
    for seed in seeds {
        for (name, cos, loss, align) in exp3(seed) {
            let vals = [cos, loss, align];
            match agg3.iter_mut().find(|(n, _)| *n == name) {
                Some((_, m)) => {
                    for i in 0..3 {
                        m[i] += vals[i] / seeds.len() as f32;
                    }
                }
                None => agg3.push((name, vals.map(|v| v / seeds.len() as f32))),
            }
        }
    }
    for (name, m) in &agg3 {
        println!(
            "{name:26} held cos {:.3}  delta loss {:.3}  future-latent energy {:.3}",
            m[0], m[1], m[2]
        );
    }

    println!("\n== Exp4 expert-switch prediction (4 phases x 30 chunks) ==");
    let mut agg4: Vec<(String, [f32; 3])> = Vec::new();
    for seed in seeds {
        for (name, area, final_loss, detections) in exp4(seed) {
            let vals = [area, final_loss, detections as f32];
            match agg4.iter_mut().find(|(n, _)| *n == name) {
                Some((_, m)) => {
                    for i in 0..3 {
                        m[i] += vals[i] / seeds.len() as f32;
                    }
                }
                None => agg4.push((name, vals.map(|v| v / seeds.len() as f32))),
            }
        }
    }
    for (name, m) in &agg4 {
        println!(
            "{name:24} mean phase loss {:.3}  final A/B loss {:.3}  snapshots/detections {:.1}",
            m[0], m[1], m[2]
        );
    }

    println!("\n== Bytes ==");
    let pred = LatentPredictor::new(D, 1);
    let bridge = TttBridge::new(D, RANK, 0.1, 0.02, 1);
    println!(
        "fixture D={D}: predictor {} B fp16, bridge state {} B/layer, gate {} B",
        pred.bytes_fp16(),
        bridge.state_bytes(),
        EnergyGate::new(1.5, 0.0, 4).bytes()
    );
    for dim in [192usize, 576, 4096] {
        let full = (dim * dim + dim) * 2;
        let lowrank = (2 * dim * 32 + dim) * 2;
        println!(
            "flagship dim {dim}: full predictor {} KiB, rank-32 factorised {} KiB (shared across layers, not per-layer)",
            full / 1024,
            lowrank / 1024
        );
    }
}
