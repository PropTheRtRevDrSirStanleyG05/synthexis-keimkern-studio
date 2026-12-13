# Training / architecture paradigms for KeimKern

Stanley directive (2026-12-12): add ALL JEPA/TTT-class paradigms
everywhere possible, keep where they win, honest lose list. This note
covers four training/architecture paradigms: evolution strategies,
curriculum + synthetic data, mixture-of-depths, sparse activation.
Implementation: `src/paradigms_training.rs` (standalone, no crate deps,
own RNG, not wired into `lib.rs`), ablation runner:
`examples/paradigms_training.rs`. All numbers below are from that
runner, 4 seeds (1–4), mean ± sd, deterministic synthetic tasks.

Reproduce:

```
rustc -O --edition 2021 examples/paradigms_training.rs -o /tmp/pt && /tmp/pt
rustc --test -O --edition 2021 src/paradigms_training.rs -o /tmp/pt-test && /tmp/pt-test
```

Tests: 11 passed, 0 failed (RNG determinism/moments, MLP gradient vs
finite difference, top-k count, ES on a plateau objective, FD gradient
exactly zero on a plateau, capacity+quantisation bite, MoD budget
exactness + homogeneous lose, curriculum permutation, synthetic label
consistency, ablation determinism).

## Verdict summary

| Paradigm | Verdict | Keep for |
|---|---|---|
| Evolution strategies | **Win vs black-box FD-GD; lose vs any usable gradient/surrogate** | Small truly non-differentiable blocks only (halting/routing thresholds, discrete alpha choices) where no surrogate exists |
| Curriculum ordering | **Lose / neutral here** | Nothing yet; do not add ordering machinery on this evidence |
| Synthetic data (true-rule procedural) | **Win, large** | Procedural-task augmentation where the generator rule is known-correct; catastrophic when the rule is shifted, so gate on rule fidelity |
| Mixture-of-depths | **Win when token difficulty is heterogeneous and router signal is decent; lose badly otherwise** | Chimera loop allocation, only behind a measured difficulty signal (JEPA energy / halting head) with a fixed-depth fallback |
| Sparse activation (top-k) | **Neutral quality, win compute at matched bytes; lose as a width multiplier at matched compute** | Top-k at same width to cut active MACs; do not buy width with sparsity at this scale/step budget |

## 1. Evolution strategies vs gradient descent

Implementation: OpenAI-ES style (Salimans et al. 2017) — antithetic
perturbations, centered-rank fitness shaping, Adam on the estimated
gradient (`es_optimize`), plus central finite-difference GD with the
same Adam (`fd_gd`) as the black-box gradient baseline.

Surface: capacity-constrained expert routing, the KeimKern conductor
analogue. θ = 4 expert prototypes × dim 16 = 64 parameters. Deployed
loss is non-differentiable three ways: argmax assignment, per-expert
capacity = 1.0× mean load (overflow tokens count as errors,
lowest-margin first), θ quantised to a 0.25 grid before use (low-bit
seeded storage). Train n=1024, test n=2000. Budget matched at 4096
loss evaluations for ES and FD-GD; CE-surrogate GD gets 1365 steps
(gradient eval counted as 3 forwards). ES config pop=32, σ=0.2,
lr=0.03; FD ε=0.2, lr=0.03.

Test deployed error rate:

| Arm | Error |
|---|---|
| init | 0.6619 ± 0.0626 |
| **ES** | **0.1043 ± 0.0110** |
| FD-GD (black-box gradient) | 0.2269 ± 0.0123 |
| CE-surrogate GD (smooth, ignores capacity+quantisation) | 0.0673 ± 0.0031 |
| CE→ES hybrid, matched budget (half CE, half ES polish) | 0.0724 ± 0.0040 |
| CE + ES polish on top (1.5× budget, not matched) | 0.0666 ± 0.0043 |

Smooth control (ill-conditioned quadratic, dim 32, same 4096-eval
budget): ES final loss 0.00767 ± 0.00852 vs analytic GD ~1e-12. ES is
not a gradient replacement, full stop.

Reading: ES crushes the only gradient available from the deployed
loss itself (FD: 0.104 vs 0.227 — FD wastes 128 evals/step in 64 dims
and sees mostly plateau; unit test shows FD gradient exactly zero on
a rounded objective). But a differentiable surrogate, even one that
ignores capacity and quantisation, beats ES outright (0.067 vs
0.104), and splitting budget to ES-polish the true deployed loss
*hurt* at matched budget (0.072 vs 0.067); free polish (1.5×) gained
only 0.0006. Fit for KeimKern: keep ES in the toolbox for small
parameter blocks where no surrogate exists — halting thresholds,
discrete routing/alpha choices scored by exact-match procedural
tasks. Cost: pop× generations of full loss evals, embarrassingly
parallel, zero learned bytes. Do not use it where backprop or a
surrogate reaches.

## 2a. Curriculum ordering — lose/neutral

Nested-difficulty procedural task: level d∈0..4 activates 4+3d of 16
input dims and adds input noise (sd 0.15d); fixed nonlinear teacher;
test is always hardest level. 3000 examples (600/level), identical
multiset for every arm, curriculum = easy→hard first epoch then the
same shuffled epochs as other arms, 9000 SGD steps, model 2308 bytes
f32, lr 0.02 (grad-clip ±2, all arms).

Test MSE at steps [500, 1500, 3000, 6000, 9000]:

| Arm | Curve |
|---|---|
| curriculum easy→hard | 1.7130, 0.3141, 0.1743, 0.1340, **0.1156 ± 0.0213** |
| shuffled | 0.4643, 0.2351, 0.1531, 0.1290, **0.1156 ± 0.0232** |
| anti-curriculum hard→easy | 0.2248, 0.1762, 0.1929, 0.1333, **0.1126 ± 0.0198** |

Curriculum is far worse early (test is hard-only; easy examples delay
hard-distribution learning), identical at the end, and the
anti-curriculum is if anything best. At aggressive lr 0.05 the final
is also a wash (curriculum 0.1047 ± 0.0192 vs shuffled
0.1057 ± 0.0175), so it is not even buying stability here once
grad-clip is on. Caveat: this difficulty axis (more dims + more
noise, hard examples containing the easy substructure) is exactly
where curriculum theory predicts little benefit (Bengio et al. 2009
benefits need the easy task to teach a reusable sub-skill the hard
task's gradients cannot find alone). Verdict: do not add curriculum
ordering to KeimKern training on this evidence; revisit only with a
compositional task where hard = composition of separately-learnable
easy skills, and re-ablate there.

## 2b. Synthetic data — win if the rule is true, disaster if shifted

Same teacher task, hardest level only. Real pool: 240 examples, label
noise sd 0.15. Synthetic pool: 4000 fresh inputs labelled by the
procedural generator. Matched 6000 SGD steps and model bytes; arms
differ only in data pool (synthetic's extra unique examples are the
point — compute, not data, is matched).

Test MSE at steps [500, 1500, 3000, 6000]:

| Arm | Curve |
|---|---|
| real only | 0.3176, 0.2492, 0.1861, **0.1658 ± 0.0280** |
| real + synth (true rule) | 0.3364, 0.2155, 0.1386, **0.0961 ± 0.0065** |
| real + synth (shifted rule: tanh(0.5y+0.3)) | 0.3338, 0.3043, 0.3148, **0.2882 ± 0.0092** |
| synth only (true rule) | 0.2973, 0.1846, 0.1485, **0.0919 ± 0.0058** |

True-rule synthetic cuts final MSE 42% vs real-only and reaches
real-only's final quality by ~1500 steps (4× sample efficiency in
SGD steps). Synth-only ≈ real+synth: when the generator is the true
rule, the 240 noisy real examples add nothing measurable. Shifted-rule
synthetic is catastrophic (0.288, 74% worse than real-only) and gets
worse with more steps — the model confidently learns the wrong rule.
Fit for KeimKern: procedural eval/train tasks are exactly the
true-rule case, so generate aggressively there; anywhere the
generator is an approximation (teacher distillation, self-generated
data), the shifted arm is the warning — validate generator fidelity
on held-out real data before mixing, and cap synthetic fraction until
fidelity is measured. Cost: generation is CPU-cheap; zero learned
bytes.

## 3. Mixture-of-depths — win gated on heterogeneity + router quality

Per-token loop allocation (Raposo et al. 2024) for a recurrent
refinement block — the Chimera-loops surface. Token state contracts
toward its target at token-specific rate α (easy 0.9 / med 0.45 /
hard 0.18, mix 50/30/20%), each loop adds drift noise sd 0.02 so
over-looping is not free. Router sees a noisy difficulty proxy
(−ln α + noise; in KeimKern: JEPA energy / halting head / token norm)
and allocates depths {1,3,8} to the easiest/middle/hardest 50/30/20%.
Mean depth exactly 3: total token-loop steps 9000 for every arm,
identical to fixed depth 3. n=3000 tokens, paired noise realisations.

Test MSE (state vs target):

| Condition | fixed-3 | MoD router | oracle | random alloc | fixed-8 (2.67× compute) |
|---|---|---|---|---|---|
| heterogeneous, router noise 0.00 | 0.06833 | **0.02204** | 0.02208 | 0.13732 | 0.00882 |
| heterogeneous, router noise 0.35 | 0.06833 | **0.04244 ± 0.00113** | 0.02208 | 0.13637 | 0.00882 |
| heterogeneous, router noise 1.00 | 0.06833 | 0.08734 | 0.02208 | 0.13454 | 0.00882 |
| homogeneous control (all α=0.45), noise 0.35 | **0.02833** | 0.16067 | 0.02833 | 0.16070 | 0.00064 |

Reading: with a decent router signal MoD cuts MSE 38% at matched
compute (noise 0.35), 68% with a clean signal (≈ oracle). With a poor
signal (noise 1.0) it loses to fixed depth, and when tokens are
homogeneous it loses catastrophically (0.161 vs 0.028 — depth variance
is pure harm when nothing needs saving; random allocation ≈ MoD
there). Fixed depth 8 still beats MoD in absolute MSE, at 2.67× the
loop compute: MoD is a compute-allocation win, not a quality ceiling
win. Fit for KeimKern: allocate Chimera loops per token only behind a
measured difficulty signal, and measure that signal's noise first —
the crossover here is between router-noise 0.35 (win) and 1.0 (lose)
in units of the −ln α spread. Keep fixed-depth as the fallback when
the signal is unproven. Cost: router is a scalar score per token;
zero learned bytes if the score reuses JEPA energy/halting state.

## 4. Sparse activation — compute win at matched bytes, width lose

Top-k ReLU hidden layer on a clustered task (8 subpopulations, sparse
cluster patterns, cluster-specific teacher rules — the specialisation
regime where width should help if sparsity works). 8000 SGD steps,
lr per arm selected on a validation split from {0.005…0.16} with
equal tuning budget (all arms chose 0.08); test never used for
selection. Active MACs count only units that fire; top-k selection
cost is excluded (see caveat).

| Arm | Bytes f32 | Active MACs | Test MSE |
|---|---|---|---|
| dense64 | 8,708 | 2,112 | 0.12818 ± 0.01630 |
| sparse256/k64 (matched compute, 4× bytes) | 34,820 | 2,112 | 0.13394 ± 0.01162 |
| **sparse64/k16 (matched bytes, ¼ compute)** | 8,708 | **528** | **0.12499 ± 0.02241** |
| dense256 (4× bytes, 4× compute ceiling) | 34,820 | 8,448 | 0.13573 ± 0.02092 |
| sparse256/k32 (4× bytes, ½ compute) | 34,820 | 1,056 | 0.13513 ± 0.01317 |

Live-unit fraction ≈ 1.000 (0.998 for the 256-wide sparse arms): no
dead-unit collapse at these k. Reading: top-k at the *same* width is
quality-neutral-to-slightly-better (0.1250 vs 0.1282, within noise)
at ¼ the active MACs — that is the keepable win. Buying 4× width
with sparsity at matched compute *lost* (0.1339 vs 0.1282), and even
dense256 lost to dense64: at 8000 single-example steps the wider
models are optimisation/sample-starved, so this does not refute
sparse width at larger step budgets — it refutes it at KeimKern's
current small-scale training budgets. Caveat that decides whether
the compute win is real: this spike computes all pre-activations then
masks, so wall-clock here is dense; the MAC saving materialises only
with a sublinear selection mechanism (hashed/product-key routing,
structured blocks) — a full gate matvec to pick top-k costs as much
as the dense layer it replaces. Fit: top-k same-width in MLP blocks
if selection can be made cheap; do not widen via sparsity until
training steps grow enough that dense width itself wins.

## Honest lose list

- ES vs any analytic gradient or differentiable surrogate (quadratic:
  0.0077 vs ~1e-12; routing surrogate 0.067 vs ES 0.104). ES polish
  of a surrogate-trained block did not pay for its budget.
- Curriculum ordering on nested-difficulty procedural data: worse
  sample efficiency, identical final, anti-curriculum ≥ curriculum.
- Synthetic data from a shifted/wrong generator: 74% worse than
  real-only, worsening with training.
- MoD with a noisy router signal (lose) and on homogeneous tokens
  (catastrophic lose, 5.7× MSE). MoD never beats simply spending
  2.67× compute on fixed depth in absolute quality.
- Sparse-as-width-multiplier at matched compute and current step
  budgets (also dense width lost — a scale/budget limit, stated as
  such). Sparse compute saving is accounting-only until selection is
  sublinear.

## Evidence limits

All tasks are small deterministic synthetics (4 seeds); they establish
mechanism and sign, not KeimKern-scale effect sizes. The MLP learner
is single-hidden-layer SGD with grad-clip; the MoD block is a linear
contraction model of loop refinement, not Chimera itself; the router
signal is a noisy proxy, not a trained halting head. Next evidence
step for the two keeps (synthetic procedural data, MoD behind JEPA
energy) is wiring into the real core behind the same matched-budget
ablation discipline — not done here, per standalone-spike scope.
