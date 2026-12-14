//! Speculative decoding + persistent agent memory bench.
//! Run: cargo run --release --example speculative_memory_bench
//! (from repo root; real-checkpoint section reads keimkern*.ckpt if present)
//!
//! Sections:
//! 1. Fixture cost models: Markov draft/target with busy-work step costs.
//!    Batched verify (transformer/seeded-expert style: one forward scores
//!    all gamma positions) vs sequential verify (recurrent Chimera style).
//!    The batched arm's verify cost is *simulated* (work done once), and
//!    labeled as such — no batched expert exists in-tree yet to measure.
//! 2. Real checkpoints: draft=keimkern.ckpt, target=
//!    keimkern-teacher-distilled.ckpt (same BPE vocab 1024, same hidden
//!    128 — equal step cost, sequential verify). Measures acceptance,
//!    greedy exactness vs target-only, and honest tok/s (expect < 1x).
//! 3. Agent memory capacity: recall@1 vs fact count for HDC-only,
//!    Titans-only, combined; persisted kilobytes; save/load round-trip.

use seedcore_lab::agent_memory::*;
use seedcore_lab::keimkern;
use seedcore_lab::speculative::*;
use std::time::Instant;

// ---------------------------------------------------------- fixture models
/// Markov model with calibrated busy-work per step. `batched` verify does
/// the work once for the whole batch (simulated parallel forward).
struct WorkMarkov {
    rows: Vec<Vec<f32>>,
    work: usize,
    batched: bool,
    sink: std::cell::Cell<f64>,
}
impl WorkMarkov {
    fn burn(&self, units: usize) {
        let mut acc = self.sink.get();
        for i in 0..units {
            acc += ((i as f64) * 1.000_000_1).sin();
        }
        self.sink.set(acc);
    }
}
impl SeqModel for WorkMarkov {
    type State = usize;
    fn vocab(&self) -> usize {
        self.rows.len()
    }
    fn fresh_state(&self) -> usize {
        0
    }
    fn step(&self, state: &mut usize, token: usize) -> Vec<f32> {
        self.burn(self.work);
        *state = token;
        self.rows[token].clone()
    }
    fn verify_batch(&self, state: &mut usize, tokens: &[usize]) -> Vec<Vec<f32>> {
        if self.batched {
            // Simulated parallel forward: one step's work scores all
            // positions (state still advances through them in order).
            self.burn(self.work);
            tokens
                .iter()
                .map(|&t| {
                    *state = t;
                    self.rows[t].clone()
                })
                .collect()
        } else {
            tokens.iter().map(|&t| self.step(state, t)).collect()
        }
    }
    fn verify_is_batched(&self) -> bool {
        self.batched
    }
    fn rewind(&self, state: &mut usize, snapshot: &usize, tokens: &[usize]) -> (Vec<f32>, usize) {
        if self.batched {
            // KV-truncate analogue: O(1), no recomputation.
            *state = *tokens.last().unwrap_or(snapshot);
            (self.rows[*state].clone(), 0)
        } else {
            *state = *snapshot;
            let mut logits = Vec::new();
            for &t in tokens {
                logits = self.step(state, t);
            }
            (logits, tokens.len())
        }
    }
}

fn markov_rows(
    seed: u64,
    vocab: usize,
    scale: f32,
    base: Option<&[Vec<f32>]>,
    mix: f32,
) -> Vec<Vec<f32>> {
    let mut rng = Rng::new(seed);
    (0..vocab)
        .map(|i| {
            (0..vocab)
                .map(|j| {
                    let noise = (rng.unit() as f32 * 2.0 - 1.0) * scale;
                    match base {
                        Some(b) => mix * b[i][j] + (1.0 - mix) * noise,
                        None => noise,
                    }
                })
                .collect()
        })
        .collect()
}

fn fixture_bench() {
    println!("-- 1. Fixture cost models (Markov, vocab 64, busy-work steps) --");
    println!("   draft step work = 1 unit, target step work = 10 units (c=0.1)");
    let vocab = 64;
    let target_rows = markov_rows(101, vocab, 2.0, None, 0.0);
    // Draft correlated with target (mix 0.75) -> realistic acceptance.
    let draft_rows = markov_rows(102, vocab, 2.0, Some(&target_rows), 0.75);
    for batched in [true, false] {
        for gamma in [2usize, 4, 8] {
            let draft = WorkMarkov {
                rows: draft_rows.clone(),
                work: 2_000,
                batched: false,
                sink: std::cell::Cell::new(0.0),
            };
            let target = WorkMarkov {
                rows: target_rows.clone(),
                work: 20_000,
                batched,
                sink: std::cell::Cell::new(0.0),
            };
            let cfg = SpecConfig {
                gamma,
                temperature: 0.8,
                max_tokens: 400,
                seed: 7,
                ..Default::default()
            };
            let t0 = Instant::now();
            let (_, st) = speculative_generate(&draft, &target, &[3, 1, 4], &cfg);
            let spec_s = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let (_, ar) = autoregressive_generate(&target, &[3, 1, 4], &cfg);
            let ar_s = t0.elapsed().as_secs_f64();
            let modelled = SpecStats::modelled_speedup(st.acceptance_rate(), gamma, 0.1, batched);
            // Deterministic work accounting (target-step units): wall
            // tok/s on this shared box is contention-noisy, work units
            // are not. AR work = 1 unit/token.
            let work = st.draft_steps as f64 * 0.1
                + st.verify_calls as f64 * if batched { 1.0 } else { gamma as f64 }
                + st.target_steps as f64;
            println!(
                "   verify={} gamma={} acceptance={:.3} spec {:.0} tok/s vs AR {:.0} tok/s \
                 wall_speedup={:.2}x work_speedup={:.2}x (modelled {:.2}x) rounds={} replay={}",
                if batched {
                    "batched(sim)"
                } else {
                    "sequential  "
                },
                gamma,
                st.acceptance_rate(),
                st.emitted as f64 / spec_s,
                ar.emitted as f64 / ar_s,
                (st.emitted as f64 / spec_s) / (ar.emitted as f64 / ar_s),
                st.emitted as f64 / work,
                modelled,
                st.rounds,
                st.replay_steps
            );
        }
    }
    // Adaptive gamma, batched.
    let draft = WorkMarkov {
        rows: draft_rows.clone(),
        work: 2_000,
        batched: false,
        sink: std::cell::Cell::new(0.0),
    };
    let target = WorkMarkov {
        rows: target_rows.clone(),
        work: 20_000,
        batched: true,
        sink: std::cell::Cell::new(0.0),
    };
    let cfg = SpecConfig {
        gamma: 2,
        temperature: 0.8,
        max_tokens: 400,
        seed: 7,
        adaptive_gamma: true,
        gamma_max: 12,
        ..Default::default()
    };
    let (_, st) = speculative_generate(&draft, &target, &[3, 1, 4], &cfg);
    println!(
        "   adaptive gamma (batched): final_gamma={} acceptance={:.3} {}",
        st.final_gamma,
        st.acceptance_rate(),
        st.summary_line()
    );
}

// ------------------------------------------------------- real checkpoints
struct KeimAdapter<'a> {
    model: &'a keimkern::KeimModel,
    role: usize,
}
impl SeqModel for KeimAdapter<'_> {
    type State = keimkern::KeimState;
    fn vocab(&self) -> usize {
        self.model.cfg.vocab
    }
    fn fresh_state(&self) -> keimkern::KeimState {
        self.model.new_state(self.role)
    }
    fn step(&self, state: &mut keimkern::KeimState, token: usize) -> Vec<f32> {
        self.model.step(state, token)
    }
    // verify_batch: default sequential — Chimera recurrence has no
    // parallel position axis. This is the honest recurrent cost.
}

fn checkpoint_bench() {
    println!("\n-- 2. Real checkpoints (sequential verify, equal-size draft/target) --");
    let (Ok(draft_m), Ok(target_m)) = (
        keimkern::load_checkpoint("keimkern.ckpt"),
        keimkern::load_checkpoint("keimkern-teacher-distilled.ckpt"),
    ) else {
        println!("   checkpoints not found in cwd; skipped (run from repo root)");
        return;
    };
    println!(
        "   draft keimkern.ckpt vocab={} hidden={} layers={} loops={}; \
              target keimkern-teacher-distilled.ckpt vocab={} hidden={}",
        draft_m.cfg.vocab,
        draft_m.cfg.hidden,
        draft_m.cfg.layers,
        draft_m.cfg.loops,
        target_m.cfg.vocab,
        target_m.cfg.hidden
    );
    let tok = target_m.tokenizer.as_ref().expect("target tokenizer");
    let prompt_text = "The capital of France is";
    let prompt = tok.encode(prompt_text);
    println!("   prompt {:?} -> {} BPE tokens", prompt_text, prompt.len());
    let draft = KeimAdapter {
        model: &draft_m,
        role: keimkern::ROLE_CHAT,
    };
    let target = KeimAdapter {
        model: &target_m,
        role: keimkern::ROLE_CHAT,
    };

    for (label, temperature) in [("greedy", 0.0f32), ("temp0.8", 0.8)] {
        for gamma in [2usize, 4] {
            let cfg = SpecConfig {
                gamma,
                temperature,
                max_tokens: 64,
                seed: 42,
                ..Default::default()
            };
            let t0 = Instant::now();
            let (spec, st) = speculative_generate(&draft, &target, &prompt, &cfg);
            let spec_s = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let (ar, ar_st) = autoregressive_generate(&target, &prompt, &cfg);
            let ar_s = t0.elapsed().as_secs_f64();
            let exact = if temperature == 0.0 {
                format!(" greedy_exact_vs_AR={}", spec == ar)
            } else {
                String::new()
            };
            println!(
                "   {} gamma={} acceptance={:.3} ({}/{}) spec {:.1} tok/s vs AR {:.1} tok/s \
                 speedup={:.2}x{} replay={} verify_tokens={}",
                label,
                gamma,
                st.acceptance_rate(),
                st.accepted,
                st.drafted,
                st.emitted as f64 / spec_s,
                ar_st.emitted as f64 / ar_s,
                (st.emitted as f64 / spec_s) / (ar_st.emitted as f64 / ar_s),
                exact,
                st.replay_steps,
                st.verify_tokens
            );
            if gamma == 2 {
                println!("      spec text: {:?}", tok.decode(&spec));
                println!("      AR   text: {:?}", tok.decode(&ar));
            }
        }
    }
    // Teacher-forced agreement: both models stepped on the SAME
    // (target-greedy) prefix — distinguishes "models genuinely disagree"
    // from an algorithm bug when acceptance is ~0.
    {
        let cfg = SpecConfig {
            max_tokens: 32,
            ..Default::default()
        };
        let (seq, _) = autoregressive_generate(&target, &prompt, &cfg);
        let mut d_st = draft.fresh_state();
        let mut t_st = target.fresh_state();
        let (mut dl, mut tl) = (Vec::new(), Vec::new());
        for &tok in &prompt {
            dl = draft.step(&mut d_st, tok);
            tl = target.step(&mut t_st, tok);
        }
        let (mut agree, mut p_draft_argmax) = (0usize, 0f64);
        for &tok in &seq {
            let d_best = argmax(&dl);
            if d_best == argmax(&tl) {
                agree += 1;
            }
            p_draft_argmax += probs_from_logits(&tl, 1.0, 0)[d_best];
            dl = draft.step(&mut d_st, tok);
            tl = target.step(&mut t_st, tok);
        }
        println!("   teacher-forced on target-greedy prefix ({} tok):                   argmax agreement {}/{} mean p_target(draft argmax)={:.4}",
                 seq.len(), agree, seq.len(), p_draft_argmax / seq.len() as f64);
    }
    // Self-draft sanity: draft == target must accept 100% (greedy).
    let cfg = SpecConfig {
        gamma: 4,
        max_tokens: 48,
        ..Default::default()
    };
    let (spec, st) = speculative_generate(&target, &target, &prompt, &cfg);
    let (ar, _) = autoregressive_generate(&target, &prompt, &cfg);
    println!(
        "   self-draft greedy: acceptance={:.3} exact={} {}",
        st.acceptance_rate(),
        spec == ar,
        st.summary_line()
    );
}

// ------------------------------------------------------------ agent memory
fn memory_bench() {
    println!("\n-- 3. Persistent agent memory capacity --");
    let cfg = MemoryConfig::default();
    println!(
        "   config d={} h={} hdc_dim={} write_passes={}",
        cfg.d, cfg.h, cfg.hdc_dim, cfg.write_passes
    );
    for n in [4usize, 8, 16, 32, 64, 128] {
        let mut mem = AgentMemory::new("bench-agent", "bench-project", cfg.clone());
        let facts: Vec<(String, String)> = (0..n)
            .map(|i| (format!("key{i} attribute"), format!("value{i}")))
            .collect();
        let t0 = Instant::now();
        let mut writes = 0usize;
        for (k, v) in &facts {
            writes += mem.remember(k, v);
        }
        let write_s = t0.elapsed().as_secs_f64();
        let (mut hdc_ok, mut tit_ok, mut comb_ok, mut abstain) = (0, 0, 0, 0);
        for (k, v) in &facts {
            let ranked = mem.recall_ranked(k);
            let by = |f: fn(&RecallHit) -> f32| {
                ranked
                    .iter()
                    .max_by(|a, b| f(a).partial_cmp(&f(b)).unwrap())
                    .map(|h| &h.value)
            };
            if by(|h| h.hdc_sim) == Some(v) {
                hdc_ok += 1;
            }
            if by(|h| h.titans_cos) == Some(v) {
                tit_ok += 1;
            }
            if ranked.first().map(|h| &h.value) == Some(v) {
                comb_ok += 1;
            }
            if mem.recall(k).is_none() {
                abstain += 1;
            }
        }
        let (titans_b, hdc_b, strings_b, total_b) = mem.byte_breakdown();
        println!(
            "   facts={:3} recall@1 HDC {}/{} Titans {}/{} combined {}/{} abstain {} \
             | {:.1} KiB (titans {} B, hdc {} B, strings {} B, total {} B) \
             writes={} write_time={:.2}s",
            n,
            hdc_ok,
            n,
            tit_ok,
            n,
            comb_ok,
            n,
            abstain,
            total_b as f64 / 1024.0,
            titans_b,
            hdc_b,
            strings_b,
            total_b,
            writes,
            write_s
        );
    }
    // Save/load round-trip through the store + paraphrase probe.
    let dir = std::env::temp_dir().join("keimmem-bench");
    let store = MemoryStore::new(&dir);
    let mut mem = AgentMemory::new("orion", "keimkern", cfg.clone());
    for (k, v) in [
        ("favorite color", "teal"),
        ("home city", "tacoma"),
        ("main model", "rwkv"),
        ("gpu model", "rtx3070"),
        ("project name", "synthexis"),
        ("preferred editor", "vscode"),
    ] {
        mem.remember(k, v);
    }
    let saved = store.save(&mem).expect("save");
    let back = store
        .load("orion", "keimkern")
        .expect("load")
        .expect("present");
    println!(
        "   store round-trip: saved {} B ({:.1} KiB), reload identical={}",
        saved,
        saved as f64 / 1024.0,
        back.to_bytes() == mem.to_bytes()
    );
    for probe in [
        "favorite color",
        "color favorite",
        "home city",
        "city home",
        "quantum lattice spacing",
    ] {
        match back.recall(probe) {
            Some(hit) => println!(
                "   recall {:?} -> {:?} score={:.3} (hdc {:.3}, titans {:.3})",
                probe, hit.value, hit.score, hit.hdc_sim, hit.titans_cos
            ),
            None => {
                let r = back.recall_ranked(probe);
                println!(
                    "   recall {:?} -> ABSTAIN (top {:?} score {:.3})",
                    probe, r[0].value, r[0].score
                );
            }
        }
    }
    for line in back.panel_lines() {
        println!("   panel: {line}");
    }
    println!("   json: {}", back.summary_json());
    std::fs::remove_dir_all(&dir).ok();
}

fn main() {
    println!("=== KeimKern speculative decoding + persistent agent memory ===\n");
    let section = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if section == "all" || section == "fixture" {
        fixture_bench();
    }
    if section == "all" || section == "ckpt" {
        checkpoint_bench();
    }
    if section == "all" || section == "memory" {
        memory_bench();
    }
}
