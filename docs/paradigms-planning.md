# Inference/planning paradigms for KeimKern

Stanley (2026-12-12): add ALL JEPA/TTT-class paradigms everywhere
possible, keep where they win, honest lose list. This note covers the
inference/planning family: diffusion language-model head, latent MCTS,
verifier-guided test-time compute, self-distillation/self-consistency,
and Bayesian uncertainty routing.

Implementation: `src/paradigms_planning.rs` (standalone, no crate deps,
own RNG — not yet wired into `lib.rs`/conductor/harness),
`examples/paradigms_planning.rs` (deterministic synthetic ablations).
Reproduce:

```
rustc -O examples/paradigms_planning.rs -o target/pp_example && ./target/pp_example
rustc --test -O src/paradigms_planning.rs -o target/pp_test && ./target/pp_test   # 7 tests
```

Matched-bytes discipline: every arm in a comparison shares the same
learned tables; extra state (MCTS tree, Beta posteriors, verifier) is
counted, not hidden. All numbers below are from the synthetic
ablations above — mechanism evidence, not KeimKern-quality claims.
Nothing here is measured on the production Chimera/GGUF paths or Craft Anything
Harness yet; that wiring is the follow-up each verdict names.

## Verdicts

| Paradigm | Verdict | Where it wins | Where it loses |
|---|---|---|---|
| Diffusion LM head | **Keep, narrow** | vs single-pass AR; parallel depth; global-constraint guidance; infill/editing | vs beam search at matched compute on causal chains; pure compute waste when unary signal is already strong |
| Latent MCTS | **Keep** | trap/local-minimum planning greedy cannot escape; replanning under model error | open/easy worlds (same result, ~100x planner evals); open-loop under model noise |
| Verifier best-of-k | **Keep, strongest** | strong verifier (patch tests): 35% -> 88% at k=8 | weak verifier loses to majority vote; blind spots cap gains and waste compute past k~8 |
| Self-consistency self-training | **Keep, small** | consistent small win over plain pseudo-labelling in all regimes | soft self-distillation ~neutral; gains are ~1pt, not transformative |
| Bayesian routing | **Keep** | unequal calibration evidence (new vs proven backends); sequential routing (UCB/Thompson) | equal evidence = exact tie with point estimate; misspecified prior hurts; Thompson loses one-shot |

## 1. Diffusion LM head

Iterative denoising (MaskGIT/discrete-diffusion style): all positions
start masked/uniform, then `steps` parallel mean-field updates anneal
neighbour coupling and temperature, plus ICM polish sweeps. Anchors
clamp known tokens (infill). Optional global-constraint guidance
(sum mod m == target, checksum/budget stand-in). Baselines share the
exact scorer tables (1024 B pair table in the ablation; unary head
identical): AR greedy (today's decoding) and AR beam-8 as the
matched-compute control. Sequence L=24, vocab 16, n=300/regime.
Compute counted in position-evaluations and serial depth (diffusion
positions within a step are parallel; AR positions are not).

Main regime (unary 1.6, noise 0.9):

| arm | tok acc | exact | violations | evals | serial depth |
|---|---|---|---|---|---|
| ar_greedy | 58.6% | 4.3% | 2.1% | 24 | 24 |
| ar_beam8 | 89.0% | 18.3% | 0.3% | 192 | 24 |
| diff4+pol2 | 83.4% | 9.0% | 3.9% | 144 | 6 |
| diff8+pol2 | 85.5% | 12.7% | 2.8% | 240 | 10 |
| diff16+pol2 | 86.6% | 12.7% | 2.1% | 432 | 18 |

Easy regime: everything saturates (ar_greedy 97.4%, beam/diffusion
99.7%) — diffusion is pure compute waste there. Hard regime:
ar_greedy 24.0%, beam8 54.1%, diff16 46.0% with 12.0% violations —
diffusion degrades worse than beam when the signal is weak.
Infill (anchors both ends + scattered): gap acc ar_greedy 72.9%,
beam8 85.1%, diff8 84.3%.

Honest read: diffusion crushes single-pass AR (+27pts main regime)
and cuts serial depth 24 -> 10 at diff8, but beam search at matched
evals beats it on causal chain structure (89.0% vs 85.5%) because a
chain is exactly what beam search is for. Diffusion's defensible
niches in KeimKern are (a) patch infill/editing where both sides of
the edit are known and revisability matters, (b) parallel-depth
latency on wide hardware, (c) global-constraint guidance beam cannot
see until the sequence ends: guided diffusion satisfied the checksum
constraint 60.0% vs beam 15.3% / greedy 7.3%, at a token-accuracy
cost (67.1% vs beam 73.1%) — guidance strength trades fidelity for
constraint satisfaction and must be tuned per constraint. It is not
a chat-decoding replacement.

Cost/fit: zero extra learned bytes if the denoiser reuses the Chimera
state + LM head (a time/step embedding would be the only addition);
compute multiplier = steps+polish vs 1 AR pass in evals, but serial
depth divides by ~L/(steps+polish) when positions run parallel.
Needs a denoising training objective (masked-token prediction) the
core does not have yet — that training change, not the sampler, is
the real cost. **Lose list: beam-matched causal accuracy, easy-regime
compute, weak-signal violations.**

## 2. Latent MCTS / planning

UCT tree search over latent actions; leaf value = -JEPA energy
(latent distance to goal) from an epsilon-greedy energy-descent
rollout under the learned predictor. Pure greedy rollouts are
deceptive in trap worlds (every rollout stalls at the wall, no leaf
signals the detour) — epsilon=0.25 rollout exploration is load-bearing,
found by ablation, not assumed. Same predictor for all arms; tree is
transient state (~nodes counted as planner evals).

18 episodes/regime (starts along the left edge), max 45 steps:

| regime | arm | reached | mean steps | planner evals |
|---|---|---|---|---|
| trap wall | greedy_replan | 2/18 | 41.6 | 166 |
| trap wall | mcts100_replan | 6/18 | 41.5 | 4,174 |
| trap wall | mcts400_replan | 15/18 | 35.2 | 13,820 |
| trap wall | mcts400_openloop | 15/18 | 35.2 | 13,820 |
| open | greedy_replan | 18/18 | 12.2 | 48 |
| open | mcts400_replan | 18/18 | 12.2 | 4,537 |
| trap + model noise 0.3 | greedy_replan | 2/18 | 42.3 | 169 |
| trap + model noise 0.3 | mcts400_replan | 9/18 | 40.0 | 15,529 |
| trap + model noise 0.3 | mcts400_openloop | 0/18 | 45.0 | 17,892 |

Sims matter (100 is too few for this horizon: 6/18 vs 15/18 at 400),
and even 400 does not solve every start — search budget vs horizon is
the binding constraint, not the idea.

Honest read: greedy energy descent is optimal when there is no trap
and MCTS is then pure overhead; MCTS earns its compute exactly where
the conductor/tool-planning problem has local minima (a tool sequence
that must temporarily raise goal energy). Replanning every step is
what survives predictor error; open-loop plans decay under model
noise. Fit: planner over tool-call / backend-selection actions with the
existing JEPA energy as value and the patch verifier as terminal
reward; sims budget is the compute knob (100 vs 400 below).

## 3. Verifier-guided test-time compute

Best-of-k candidates scored by a verifier — in KeimKern the patch
harness executing tests, so zero learned bytes; cost is compute:
k generations + k verifier evals (charged 0.2x generation each).
p(correct)=0.35/candidate, 4000 problems/regime. Selectors: single,
majority vote, best-of-k, verifier-weighted majority (hybrid).

Strong verifier (mu gap 1.0, sigma 0.5), diverse wrong answers:
k=4 best-of-k 73.8% vs majority 53.5% vs single ~35%; k=8 88.3% vs
82.7%; k=16 95.4% vs 96.8% (majority catches up when wrong answers
are diverse); hybrid best at every k (91.8% at k=8, 99.0% at k=16).
Systematic wrong mode (60% of errors are the same wrong answer):
majority collapses (39.0% at k=32 — it converges on the wrong mode)
while best-of-k still reaches 98.3%. This is the coding-harness
regime: models make the *same* plausible mistake repeatedly, so
majority vote is the wrong aggregator and the verifier is the asset.

Weak verifier (mu gap 0.3, sigma 1.0): best-of-k 43.8% at k=8 vs
majority 82.7% — verifier selection actively wastes the samples.
Blind spots (30% of problems, systematic wrong answer scores above
correct — plausible patch, weak tests): best-of-k plateaus ~73% from
k=16 to k=32; extra compute buys nothing until tests improve.

Fit: default patch generation to best-of-8 + hybrid selection
(~9.6x single-sample compute) when tests are strong; spend on test
quality before k>8. **Lose list: weak-verifier selection, blind-spot
plateau, majority vote under systematic error.**

## 4. Self-distillation / self-consistency

Softmax classifier (expert-head stand-in), 90 labelled, 1500-example
unlabelled pool, 10 trials/regime, identical parameter bytes.
Arms: plain hard pseudo-labelling, consistency-filtered (two
augmented views agree + confidence >= 0.7; uses ~923/1500 pool),
soft temperature-2 self-distillation.

| regime | base | plain | consistency | soft |
|---|---|---|---|---|
| clean pool | 64.4% | 65.4% | 66.1% | 64.7% |
| shifted pool+test | 61.5% | 62.2% | 62.7% | 61.9% |
| corrupt pool (class0 looks like 1) | 64.4% | 65.3% | 65.9% | 64.8% |

Consistency filtering is a consistent ~+0.6pt over plain and ~+1.5pt
over base; soft self-distillation is near-neutral (+0.3-0.4pt).
Even the corrupt pool does not hurt much at this scale — one round,
labelled data anchoring — so confirmation-bias catastrophe is not
demonstrated here and should not be claimed either way. Fit: retain verified patches that (a) pass tests and (b) are self-consistent
across prompt perturbations as candidate supervised data; expect small
steady gains, not a capability jump. Cost: 2 extra pool
forward passes. **Lose list: soft distillation neutral; effect size
small everywhere.**

## 5. Bayesian uncertainty routing

Beta posterior per expert (per context cluster) vs point-estimate
routing, matched storage 8 B/expert-cluster both arms.

- Unequal evidence (E=8, calibration trials log-uniform 2..100 — new
  backend next to proven options): point 0.765, posterior mean
  **0.812**, LCB(1.0) 0.798, Thompson 0.761, oracle 0.863. Shrinkage
  kills the winner's curse; this is the conductor's actual regime
  whenever a new backend enters the configured set.
- Equal evidence (n=3 or n=50 for everyone): point = posterior mean
  = LCB exactly (0.708 / 0.854) — symmetric shrinkage cannot change
  the ranking. Bayesian routing is not magic; it prices *unequal*
  evidence. Thompson loses one-shot (0.664 at n=3): exploration is
  waste when there is no tomorrow.
- Misspecified prior (phantom wins favouring a mediocre expert):
  posterior mean 0.722 vs point 0.774. Priors are a liability when
  wrong; keep them weak (Beta(2,2) here) and earned from data.
- Sequential routing (T=200 rounds, E=6): cumulative reward greedy
  point 156.6, greedy posterior mean 154.4, Thompson 157.2,
  UCB(mean+1std) **160.0**, oracle 170.4. Exploration pays only
  across repeated decisions — which conductor routing is.
- Fallback generalist (4 unknown specialists, n=3 calibration each,
  known generalist p=0.68): plain success posterior mean 0.716 vs
  fallback 0.680 — risk aversion costs expected success, as it must
  under linear utility. Under asymmetric utility (specialist failure
  -3, generalist failure -0.5): posterior mean 0.087 vs fallback
  **0.520**. Fallback/LCB routing is insurance, priced in success
  rate, worth it only where failure is catastrophic.

Fit: conductor stores Beta(alpha,beta) per backend-cluster (8 B),
routes posterior-mean one-shot, UCB/Thompson across sessions, LCB /
fallback only where failure cost is asymmetric (e.g. an expert that
can corrupt state vs a safe generalist). **Lose list: equal-evidence
tie, misspecified prior, one-shot Thompson, greedy posterior mean
sequentially (under-explores).**

## Integration order (proposed, not done)

1. Verifier best-of-8 + hybrid in the coding harness (no training
   change, biggest measured win).
2. Bayesian conductor routing (8 B/expert-cluster, no training change).
3. Latent MCTS over tool/backend-route sequences with JEPA energy + verifier
   terminal reward, replanned per step, sims budgeted.
4. Consistency-filtered self-training data harvest from passing patches.
5. Diffusion head only with a masked-denoising training objective,
   scoped to patch infill/editing and constraint-guided generation —
   not chat decoding, where beam search is the matched-compute winner.
