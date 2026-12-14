//! Speculative decoding for KeimKern (standalone; no crate deps).
//!
//! A small/fast **draft** model proposes `gamma` BPE tokens; a larger
//! **target** (seeded expert / teacher) verifies them. Two modes:
//!
//! * **Sampling (distribution-preserving)** — Leviathan et al. 2023
//!   (arXiv:2211.17192) / Chen et al. 2023 (arXiv:2302.01318): draft token
//!   `x ~ q` is accepted with probability `min(1, p(x)/q(x))`; on the first
//!   rejection the replacement is sampled from `norm(max(0, p - q))`; if
//!   all `gamma` are accepted a bonus token is sampled from the target's
//!   next distribution. The emitted sequence is distributed *exactly* as
//!   autoregressive sampling from the target `p` (at the same temperature /
//!   top-k truncation applied to both `p` and `q` — truncation is part of
//!   the defined target distribution, so exactness is w.r.t. truncated p).
//! * **Greedy-exact** — accept iff the draft token equals the target's
//!   argmax; correction/bonus = target argmax. Output is token-for-token
//!   identical to target-only greedy decoding (tested).
//!
//! ## The recurrent-state problem (why this is not a free win here)
//!
//! Speculative decoding pays off when the target can score `gamma`
//! positions in **one batched forward** (transformer prefill / seeded-expert
//! batched matmul): cost per round ≈ `gamma * draft + 1 * target` instead
//! of `gamma * target`. KeimKern's Chimera recurrence is sequential in the
//! token axis — there is no KV cache to truncate and no parallel position
//! axis — so a KeimKern target verifying a KeimKern draft pays `gamma`
//! sequential target steps **plus** draft steps **plus** snapshot-replay on
//! rejection. That configuration is implemented and measured anyway
//! (correctness exact, speedup < 1 — see `docs/speculative-memory.md`);
//! the win is reserved for draft=KeimKern-core → target=batched
//! expert/teacher, which the [`SeqModel::verify_batch`] seam models.
//!
//! State handling: both models' states must be snapshot-able
//! (`State: Clone`). On rejection at position `a`, states are restored to
//! the round-start snapshot and replayed over the `a` accepted tokens +
//! correction (counted in [`SpecStats::replay_steps`]). A transformer
//! target would truncate its KV cache in O(1) instead; a recurrent target
//! cannot un-consume tokens, hence replay. `KeimState: Clone` (one derive
//! in `keimkern.rs`) is the only core change this needs.
//!
//! Standalone (own RNG, no crate deps) like the `paradigms_*` spikes, so
//! parallel rounds can wire it into lib.rs / the API later without
//! clobbering. Example/bench: `examples/speculative_memory_bench.rs`.

/// Deterministic RNG (splitmix64), same family as core / paradigms.
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A sequential token model with snapshot-able state.
///
/// `step(state, token)` consumes `token` and returns next-token logits.
/// `verify_batch(state, tokens)` consumes `tokens` in order and returns,
/// for each consumed token, the logits that follow it — i.e. row `i` is
/// the distribution for the position after `tokens[i]`. The default
/// implementation is a sequential loop (correct for any model, no batch
/// discount); a batched expert/teacher overrides it with one parallel
/// forward over all positions.
pub trait SeqModel {
    type State: Clone;
    fn vocab(&self) -> usize;
    fn fresh_state(&self) -> Self::State;
    fn step(&self, state: &mut Self::State, token: usize) -> Vec<f32>;
    fn verify_batch(&self, state: &mut Self::State, tokens: &[usize]) -> Vec<Vec<f32>> {
        tokens.iter().map(|&t| self.step(state, t)).collect()
    }
    /// True if `verify_batch` is cheaper than `tokens.len()` sequential
    /// steps (batched expert/teacher). Reporting only; never affects output.
    fn verify_is_batched(&self) -> bool {
        false
    }
    /// Roll state back to `snapshot`, then advance over `tokens`
    /// (accepted + correction), returning next-token logits and the
    /// number of model steps actually paid. Default: restore + replay
    /// (the only option for a recurrent state, which cannot un-consume
    /// tokens). A KV-cache target overrides this with O(1) truncation:
    /// restore the snapshot length, no re-computation.
    fn rewind(
        &self,
        state: &mut Self::State,
        snapshot: &Self::State,
        tokens: &[usize],
    ) -> (Vec<f32>, usize) {
        *state = snapshot.clone();
        let mut logits = Vec::new();
        for &t in tokens {
            logits = self.step(state, t);
        }
        (logits, tokens.len())
    }
}

#[derive(Clone, Debug)]
pub struct SpecConfig {
    /// Draft tokens proposed per round (initial value if adaptive).
    pub gamma: usize,
    /// 0 = greedy-exact mode; > 0 = distribution-preserving sampling.
    pub temperature: f32,
    /// 0 = off. Applied identically to draft q and target p.
    pub top_k: usize,
    pub max_tokens: usize,
    /// Stop (without emitting) when this token would be emitted.
    pub eos: Option<usize>,
    pub seed: u64,
    /// Adapt gamma: +1 (to `gamma_max`) after a fully-accepted round,
    /// halve (to 1) after a round accepting < gamma/2. Simple controller;
    /// the optimum depends on acceptance rate and draft/target cost ratio.
    pub adaptive_gamma: bool,
    pub gamma_max: usize,
}
impl Default for SpecConfig {
    fn default() -> Self {
        SpecConfig {
            gamma: 4,
            temperature: 0.0,
            top_k: 0,
            max_tokens: 128,
            eos: None,
            seed: 42,
            adaptive_gamma: false,
            gamma_max: 16,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Tokens emitted (accepted + one correction/bonus per round,
    /// minus any truncated by max_tokens / eos).
    pub emitted: usize,
    pub draft_steps: usize,
    /// Target `step` calls outside verify (prompt priming excluded;
    /// includes replay + bonus consumption).
    pub target_steps: usize,
    pub verify_calls: usize,
    /// Tokens fed to verify_batch across all rounds.
    pub verify_tokens: usize,
    /// State-replay steps (draft + target) after rejections / bonus.
    pub replay_steps: usize,
    pub final_gamma: usize,
    pub seconds: f64,
}
impl SpecStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
    pub fn mean_accepted_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.accepted as f64 / self.rounds as f64
        }
    }
    pub fn tok_per_sec(&self) -> f64 {
        if self.seconds > 0.0 {
            self.emitted as f64 / self.seconds
        } else {
            0.0
        }
    }
    /// Expected tokens per round at per-token acceptance `alpha` and
    /// draft length `gamma`: (1 - alpha^(gamma+1)) / (1 - alpha).
    /// (Standard result; assumes iid acceptance — an approximation.)
    pub fn expected_tokens_per_round(alpha: f64, gamma: usize) -> f64 {
        if alpha >= 1.0 {
            (gamma + 1) as f64
        } else {
            (1.0 - alpha.powi(gamma as i32 + 1)) / (1.0 - alpha)
        }
    }
    /// Modelled speedup vs target-only AR given draft/target step-cost
    /// ratio `c = draft_cost / target_cost`. Batched verify: round cost
    /// `gamma*c + 1` target-steps (bonus token's KV/state folds into the
    /// next round's batch). Sequential recurrent verify: `gamma*c + gamma
    /// + 1` — the bonus/correction token must also be stepped to advance
    /// the recurrent state, it cannot be deferred (+ replay on rejection,
    /// ignored here, so this is an upper bound for recurrent targets;
    /// even at alpha=1 it is < 1 for any c > 0).
    /// Speedup = tokens-per-round / round-cost.
    pub fn modelled_speedup(alpha: f64, gamma: usize, c: f64, batched_verify: bool) -> f64 {
        let toks = Self::expected_tokens_per_round(alpha, gamma);
        let cost = gamma as f64 * c
            + if batched_verify {
                1.0
            } else {
                gamma as f64 + 1.0
            };
        toks / cost
    }
    pub fn summary_line(&self) -> String {
        format!(
            "rounds={} drafted={} accepted={} acceptance={:.3} emitted={} \
             draft_steps={} target_steps={} verify_calls={} verify_tokens={} \
             replay_steps={} gamma_final={} tok/s={:.1}",
            self.rounds,
            self.drafted,
            self.accepted,
            self.acceptance_rate(),
            self.emitted,
            self.draft_steps,
            self.target_steps,
            self.verify_calls,
            self.verify_tokens,
            self.replay_steps,
            self.final_gamma,
            self.tok_per_sec()
        )
    }
    /// JSON for API/GUI exposure (hand-rolled; no serde dep in this module).
    pub fn to_json(&self) -> String {
        format!(
            "{{\"rounds\":{},\"drafted\":{},\"accepted\":{},\"acceptance_rate\":{:.4},\
             \"emitted\":{},\"draft_steps\":{},\"target_steps\":{},\"verify_calls\":{},\
             \"verify_tokens\":{},\"replay_steps\":{},\"final_gamma\":{},\"tok_per_sec\":{:.2}}}",
            self.rounds,
            self.drafted,
            self.accepted,
            self.acceptance_rate(),
            self.emitted,
            self.draft_steps,
            self.target_steps,
            self.verify_calls,
            self.verify_tokens,
            self.replay_steps,
            self.final_gamma,
            self.tok_per_sec()
        )
    }
    /// Standalone GUI panel content (render as label lines; wiring into
    /// lib.rs deferred while parallel rounds own that file).
    pub fn panel_lines(&self, batched_verify: bool) -> Vec<String> {
        vec![
            format!(
                "Speculative decoding ({})",
                if batched_verify {
                    "batched verify"
                } else {
                    "sequential verify"
                }
            ),
            format!(
                "acceptance {:.1}%  ({}/{} drafted, {:.2}/round)",
                100.0 * self.acceptance_rate(),
                self.accepted,
                self.drafted,
                self.mean_accepted_per_round()
            ),
            format!(
                "emitted {} tokens in {} rounds, {:.1} tok/s",
                self.emitted,
                self.rounds,
                self.tok_per_sec()
            ),
            format!(
                "draft steps {} · target steps {} · verify {} calls/{} tok · replay {}",
                self.draft_steps,
                self.target_steps,
                self.verify_calls,
                self.verify_tokens,
                self.replay_steps
            ),
        ]
    }
}

/// Logits -> probabilities at `temperature` with optional top-k truncation
/// (renormalized). Temperature <= 0 yields a one-hot at argmax (greedy is
/// handled separately in the accept test, but this keeps q well-defined).
pub fn probs_from_logits(logits: &[f32], temperature: f32, top_k: usize) -> Vec<f64> {
    let n = logits.len();
    let mut p = vec![0f64; n];
    if temperature <= 0.0 {
        p[argmax(logits)] = 1.0;
        return p;
    }
    let keep: Vec<usize> = if top_k > 0 && top_k < n {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        idx.truncate(top_k);
        idx
    } else {
        (0..n).collect()
    };
    let max = keep.iter().map(|&i| logits[i]).fold(f32::MIN, f32::max);
    let mut z = 0f64;
    for &i in &keep {
        let e = (((logits[i] - max) / temperature) as f64).exp();
        p[i] = e;
        z += e;
    }
    if z > 0.0 {
        for v in p.iter_mut() {
            *v /= z;
        }
    }
    p
}

pub fn argmax(xs: &[f32]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn sample_from(p: &[f64], rng: &mut Rng) -> usize {
    let mut r = rng.unit();
    for (i, &pi) in p.iter().enumerate() {
        if r < pi {
            return i;
        }
        r -= pi;
    }
    p.len() - 1
}

/// One speculative accept/reject decision for a single drafted token.
/// Returns `Ok(())` if accepted, `Err(correction)` if rejected (sampling
/// mode: correction ~ norm(max(0, p-q)); greedy: correction = argmax p).
/// Exposed for distribution tests.
pub fn accept_or_correct(
    p_logits: &[f32],
    q: &[f64],
    draft_token: usize,
    temperature: f32,
    top_k: usize,
    rng: &mut Rng,
) -> Result<(), usize> {
    if temperature <= 0.0 {
        let best = argmax(p_logits);
        return if draft_token == best {
            Ok(())
        } else {
            Err(best)
        };
    }
    let p = probs_from_logits(p_logits, temperature, top_k);
    let qx = q[draft_token];
    let accept_prob = if qx > 0.0 {
        (p[draft_token] / qx).min(1.0)
    } else {
        0.0
    };
    if rng.unit() < accept_prob {
        Ok(())
    } else {
        // Residual distribution norm(max(0, p - q)).
        let mut resid: Vec<f64> = p.iter().zip(q).map(|(pi, qi)| (pi - qi).max(0.0)).collect();
        let z: f64 = resid.iter().sum();
        if z <= 0.0 {
            // p == q up to fp error and we still rejected (measure-zero);
            // fall back to sampling p itself.
            return Err(sample_from(&p, rng));
        }
        for v in resid.iter_mut() {
            *v /= z;
        }
        Err(sample_from(&resid, rng))
    }
}

/// Run speculative decoding. `prompt` is primed through both models
/// (draft and target must share the BPE vocabulary). Returns emitted
/// tokens (excluding prompt, excluding eos) and stats.
///
/// Invariants (tested): greedy output == target-only greedy output;
/// sampling output distribution == target-only sampling distribution.
pub fn speculative_generate<D: SeqModel, T: SeqModel>(
    draft: &D,
    target: &T,
    prompt: &[usize],
    cfg: &SpecConfig,
) -> (Vec<usize>, SpecStats) {
    assert_eq!(
        draft.vocab(),
        target.vocab(),
        "draft and target must share the BPE vocabulary"
    );
    assert!(!prompt.is_empty(), "prompt must contain at least one token");
    let start = std::time::Instant::now();
    let mut stats = SpecStats::default();
    let mut rng = Rng::new(cfg.seed);
    let mut gamma = cfg.gamma.max(1);

    // Prime both states on the prompt; keep next-token logits for each.
    let mut d_state = draft.fresh_state();
    let mut t_state = target.fresh_state();
    let mut d_logits = Vec::new();
    let mut t_logits = Vec::new();
    for &tok in prompt {
        d_logits = draft.step(&mut d_state, tok);
        t_logits = target.step(&mut t_state, tok);
    }

    let mut out: Vec<usize> = Vec::new();
    'outer: while out.len() < cfg.max_tokens {
        let g = gamma.min(cfg.max_tokens - out.len());
        // Snapshot round-start states for rollback on rejection.
        let d_snap = d_state.clone();
        let t_snap = t_state.clone();

        // --- Draft proposes g tokens autoregressively. ---
        let mut draft_tokens: Vec<usize> = Vec::with_capacity(g);
        let mut draft_qs: Vec<Vec<f64>> = Vec::with_capacity(g);
        let mut cur_d_logits = d_logits.clone();
        for i in 0..g {
            let q = probs_from_logits(&cur_d_logits, cfg.temperature, cfg.top_k);
            let tok = if cfg.temperature <= 0.0 {
                argmax(&cur_d_logits)
            } else {
                sample_from(&q, &mut rng)
            };
            draft_tokens.push(tok);
            draft_qs.push(q);
            if i + 1 < g {
                cur_d_logits = draft.step(&mut d_state, tok);
                stats.draft_steps += 1;
            }
        }
        stats.rounds += 1;
        stats.drafted += g;

        // --- Target verifies. p_rows[i] = target distribution for the
        // position of draft_tokens[i]; bonus row follows the last one. ---
        let verify_rows = target.verify_batch(&mut t_state, &draft_tokens);
        stats.verify_calls += 1;
        stats.verify_tokens += g;
        debug_assert_eq!(verify_rows.len(), g);

        // --- Accept / reject walk. ---
        let mut accepted = 0usize;
        let mut correction: Option<usize> = None;
        for i in 0..g {
            let p_logits = if i == 0 {
                &t_logits
            } else {
                &verify_rows[i - 1]
            };
            match accept_or_correct(
                p_logits,
                &draft_qs[i],
                draft_tokens[i],
                cfg.temperature,
                cfg.top_k,
                &mut rng,
            ) {
                Ok(()) => accepted += 1,
                Err(c) => {
                    correction = Some(c);
                    break;
                }
            }
        }
        stats.accepted += accepted;

        // Emitted this round: accepted draft tokens + correction or bonus.
        let mut round_tokens: Vec<usize> = draft_tokens[..accepted].to_vec();
        let tail = match correction {
            Some(c) => c,
            None => {
                // All accepted: bonus from distribution after last draft tok.
                let bonus_logits = &verify_rows[g - 1];
                if cfg.temperature <= 0.0 {
                    argmax(bonus_logits)
                } else {
                    sample_from(
                        &probs_from_logits(bonus_logits, cfg.temperature, cfg.top_k),
                        &mut rng,
                    )
                }
            }
        };
        round_tokens.push(tail);

        // --- Rebuild states to have consumed exactly the committed
        // prefix (prompt + out + round_tokens). On full accept the target
        // state already consumed all draft tokens; only the bonus needs
        // consuming (draft state consumed g-1 draft tokens). On rejection
        // both states roll back to the snapshot and replay. ---
        if correction.is_none() {
            // Target: consume bonus. Draft: consume last draft token + bonus.
            t_logits = target.step(&mut t_state, tail);
            stats.target_steps += 1;
            let _ = draft.step(&mut d_state, draft_tokens[g - 1]);
            d_logits = draft.step(&mut d_state, tail);
            stats.draft_steps += 2;
            stats.replay_steps += 3;
        } else {
            let (dl, d_steps) = draft.rewind(&mut d_state, &d_snap, &round_tokens);
            let (tl, t_steps) = target.rewind(&mut t_state, &t_snap, &round_tokens);
            d_logits = dl;
            t_logits = tl;
            stats.draft_steps += d_steps;
            stats.target_steps += t_steps;
            stats.replay_steps += d_steps + t_steps;
        }

        // --- Commit, honoring eos / max_tokens. ---
        for tok in round_tokens {
            if Some(tok) == cfg.eos || out.len() >= cfg.max_tokens {
                stats.emitted = out.len();
                stats.final_gamma = gamma;
                stats.seconds = start.elapsed().as_secs_f64();
                break 'outer;
            }
            out.push(tok);
        }

        // --- Adaptive gamma. ---
        if cfg.adaptive_gamma {
            if accepted == g {
                gamma = (gamma + 1).min(cfg.gamma_max.max(1));
            } else if accepted * 2 < g {
                gamma = (gamma / 2).max(1);
            }
        }
    }
    stats.emitted = out.len();
    stats.final_gamma = gamma;
    stats.seconds = start.elapsed().as_secs_f64();
    (out, stats)
}

/// Target-only autoregressive baseline (same prompt priming, same
/// temperature/top-k/eos semantics) for exactness + tok/s comparison.
pub fn autoregressive_generate<T: SeqModel>(
    target: &T,
    prompt: &[usize],
    cfg: &SpecConfig,
) -> (Vec<usize>, SpecStats) {
    assert!(!prompt.is_empty());
    let start = std::time::Instant::now();
    let mut stats = SpecStats::default();
    let mut rng = Rng::new(cfg.seed);
    let mut state = target.fresh_state();
    let mut logits = Vec::new();
    for &tok in prompt {
        logits = target.step(&mut state, tok);
    }
    let mut out = Vec::new();
    while out.len() < cfg.max_tokens {
        let tok = if cfg.temperature <= 0.0 {
            argmax(&logits)
        } else {
            sample_from(
                &probs_from_logits(&logits, cfg.temperature, cfg.top_k),
                &mut rng,
            )
        };
        if Some(tok) == cfg.eos {
            break;
        }
        out.push(tok);
        stats.target_steps += 1;
        if out.len() < cfg.max_tokens {
            logits = target.step(&mut state, tok);
        }
    }
    stats.emitted = out.len();
    stats.rounds = out.len();
    stats.seconds = start.elapsed().as_secs_f64();
    (out, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Markov fixture: next-token logits depend only on the last token.
    /// `rows[last]` = logits. State = last token (Clone, trivially).
    struct Markov {
        rows: Vec<Vec<f32>>,
    }
    impl SeqModel for Markov {
        type State = usize;
        fn vocab(&self) -> usize {
            self.rows.len()
        }
        fn fresh_state(&self) -> usize {
            0
        }
        fn step(&self, state: &mut usize, token: usize) -> Vec<f32> {
            *state = token;
            self.rows[token].clone()
        }
    }
    fn fixture(seed: u64, vocab: usize, scale: f32) -> Markov {
        let mut rng = Rng::new(seed);
        Markov {
            rows: (0..vocab)
                .map(|_| {
                    (0..vocab)
                        .map(|_| (rng.unit() as f32 * 2.0 - 1.0) * scale)
                        .collect()
                })
                .collect(),
        }
    }

    #[test]
    fn greedy_exact_vs_target_only() {
        for (dseed, tseed) in [(1u64, 2u64), (3, 4), (5, 6)] {
            let draft = fixture(dseed, 16, 2.0);
            let target = fixture(tseed, 16, 2.0);
            for gamma in [1usize, 3, 5, 8] {
                let cfg = SpecConfig {
                    gamma,
                    max_tokens: 64,
                    ..Default::default()
                };
                let (spec, st) = speculative_generate(&draft, &target, &[3, 1, 4], &cfg);
                let (ar, _) = autoregressive_generate(&target, &[3, 1, 4], &cfg);
                assert_eq!(spec, ar, "gamma={gamma} seeds {dseed}/{tseed}");
                assert_eq!(st.emitted, 64);
                assert!(st.accepted <= st.drafted);
            }
        }
    }

    #[test]
    fn greedy_exact_when_draft_equals_target() {
        // Identical models: every draft token accepted, 1 bonus per round.
        let m = fixture(9, 12, 3.0);
        let cfg = SpecConfig {
            gamma: 4,
            max_tokens: 50,
            ..Default::default()
        };
        let (spec, st) = speculative_generate(&m, &m, &[2], &cfg);
        let (ar, _) = autoregressive_generate(&m, &[2], &cfg);
        assert_eq!(spec, ar);
        assert_eq!(st.acceptance_rate(), 1.0);
        // 50 tokens = 10 rounds x (4 accepted + 1 bonus).
        assert_eq!(st.rounds, 10);
    }

    #[test]
    fn sampling_distribution_matches_target() {
        // Single emitted token, many trials: empirical distribution of the
        // speculative sampler must match target p (TV distance small),
        // even though draft q is quite different.
        let vocab = 8;
        let draft = fixture(21, vocab, 1.5);
        let target = fixture(22, vocab, 1.5);
        let prompt = [5usize];
        let p = probs_from_logits(&target.rows[5], 1.0, 0);
        let trials = 40_000;
        let mut counts = vec![0usize; vocab];
        for t in 0..trials {
            let cfg = SpecConfig {
                gamma: 3,
                temperature: 1.0,
                max_tokens: 1,
                seed: 1000 + t as u64,
                ..Default::default()
            };
            let (out, _) = speculative_generate(&draft, &target, &prompt, &cfg);
            counts[out[0]] += 1;
        }
        let tv: f64 = counts
            .iter()
            .zip(&p)
            .map(|(c, pi)| (*c as f64 / trials as f64 - pi).abs())
            .sum::<f64>()
            / 2.0;
        assert!(tv < 0.02, "TV distance {tv} counts {counts:?} p {p:?}");
    }

    #[test]
    fn acceptance_rate_matches_analytic() {
        // E[accept] for x~q is sum_x min(p(x), q(x)).
        let vocab = 10;
        let draft = fixture(31, vocab, 1.0);
        let target = fixture(32, vocab, 1.0);
        let q = probs_from_logits(&draft.rows[0], 1.0, 0);
        let p = probs_from_logits(&target.rows[0], 1.0, 0);
        let analytic: f64 = p.iter().zip(&q).map(|(a, b)| a.min(*b)).sum();
        let mut rng = Rng::new(7);
        let trials = 40_000;
        let mut acc = 0usize;
        for _ in 0..trials {
            let x = sample_from(&q, &mut rng);
            if accept_or_correct(&target.rows[0], &q, x, 1.0, 0, &mut rng).is_ok() {
                acc += 1;
            }
        }
        let measured = acc as f64 / trials as f64;
        assert!(
            (measured - analytic).abs() < 0.015,
            "measured {measured} analytic {analytic}"
        );
    }

    #[test]
    fn eos_and_max_tokens_respected() {
        let draft = fixture(41, 8, 2.0);
        let target = fixture(42, 8, 2.0);
        // Find target greedy first token, set it as eos: nothing emitted.
        let cfg0 = SpecConfig {
            max_tokens: 8,
            ..Default::default()
        };
        let (ar, _) = autoregressive_generate(&target, &[1], &cfg0);
        let cfg = SpecConfig {
            gamma: 4,
            max_tokens: 8,
            eos: Some(ar[0]),
            ..Default::default()
        };
        let (spec, _) = speculative_generate(&draft, &target, &[1], &cfg);
        assert!(
            spec.is_empty(),
            "eos first token must stop emission: {spec:?}"
        );
        // Sampling mode also stops at eos and never emits it.
        let cfg2 = SpecConfig {
            gamma: 4,
            temperature: 0.8,
            max_tokens: 32,
            eos: Some(3),
            seed: 5,
            ..Default::default()
        };
        let (spec2, _) = speculative_generate(&draft, &target, &[1], &cfg2);
        assert!(!spec2.contains(&3));
        assert!(spec2.len() <= 32);
    }

    #[test]
    fn adaptive_gamma_grows_on_full_accept_shrinks_on_reject() {
        let m = fixture(51, 10, 3.0);
        let cfg = SpecConfig {
            gamma: 2,
            max_tokens: 60,
            adaptive_gamma: true,
            gamma_max: 8,
            ..Default::default()
        };
        let (_, st) = speculative_generate(&m, &m, &[1], &cfg);
        assert_eq!(st.final_gamma, 8, "identical draft must grow gamma to cap");
        // Anti-correlated draft: argmax always differs -> gamma collapses.
        let vocab = 10;
        let target = fixture(52, vocab, 3.0);
        let anti = Markov {
            rows: target
                .rows
                .iter()
                .map(|r| r.iter().map(|x| -x).collect())
                .collect(),
        };
        let cfg2 = SpecConfig {
            gamma: 8,
            max_tokens: 40,
            adaptive_gamma: true,
            gamma_max: 8,
            ..Default::default()
        };
        let (_, st2) = speculative_generate(&anti, &target, &[1], &cfg2);
        assert!(
            st2.final_gamma <= 2,
            "gamma should shrink, got {}",
            st2.final_gamma
        );
        assert!(st2.acceptance_rate() < 0.2);
    }

    #[test]
    fn modelled_speedup_sanity() {
        // Perfect draft, cheap draft, batched verify: big win.
        let s = SpecStats::modelled_speedup(1.0, 4, 0.1, true);
        assert!((s - 5.0 / 1.4).abs() < 1e-9, "{s}");
        // Sequential verify can never beat 1.0 when draft costs anything:
        // tokens/round <= gamma+1, cost >= gamma + gamma*c.
        for alpha in [0.0, 0.5, 0.9, 1.0] {
            assert!(SpecStats::modelled_speedup(alpha, 4, 0.1, false) <= 1.0 + 1e-9);
        }
        // Useless draft (alpha=0), batched: 1 token per round at cost 1+4c.
        assert!(SpecStats::modelled_speedup(0.0, 4, 0.1, true) < 1.0);
    }

    #[test]
    fn top_k_sampling_still_exact_wrt_truncated_p() {
        let vocab = 12;
        let draft = fixture(61, vocab, 2.0);
        let target = fixture(62, vocab, 2.0);
        let p = probs_from_logits(&target.rows[4], 1.0, 3);
        let trials = 30_000;
        let mut counts = vec![0usize; vocab];
        for t in 0..trials {
            let cfg = SpecConfig {
                gamma: 2,
                temperature: 1.0,
                top_k: 3,
                max_tokens: 1,
                seed: 5000 + t as u64,
                ..Default::default()
            };
            let (out, _) = speculative_generate(&draft, &target, &[4], &cfg);
            counts[out[0]] += 1;
        }
        let tv: f64 = counts
            .iter()
            .zip(&p)
            .map(|(c, pi)| (*c as f64 / trials as f64 - pi).abs())
            .sum::<f64>()
            / 2.0;
        assert!(tv < 0.025, "top-k TV {tv}");
    }
}
