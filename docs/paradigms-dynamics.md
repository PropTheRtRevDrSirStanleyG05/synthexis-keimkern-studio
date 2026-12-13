# Dynamics paradigms for KeimKern

Stanley (2026-12-12): add ALL JEPA/TTT-class paradigms everywhere
possible, keep each only where it wins at matched bytes/compute, and
publish the honest lose list. This note covers the five *dynamics*
paradigms next to JEPA (`docs/jepa-keimkern.md`): predictive coding,
active inference / free energy, Koopman operator latent dynamics,
neural ODE / SSM, and energy-based models.

Implemented standalone in `src/paradigms_dynamics.rs` (own RNG, no
crate deps, same pattern as `src/jepa.rs`), ablated deterministically
in `examples/paradigms_dynamics.rs`:

```
rustc -O examples/paradigms_dynamics.rs -o /tmp/pd && /tmp/pd
rustc --test -O src/paradigms_dynamics.rs -o /tmp/pd_test && /tmp/pd_test  # 9/9
```

All fixtures are synthetic and deterministic. They are directional
evidence for each mechanism, not product claims. Bytes are stored f32
parameters × 4; compute is multiply-accumulates (MACs) per call.
Full Chimera is kept regardless; these are candidate additions to its
surfaces (state inference, routing/action selection, latent
prediction, state update, candidate scoring), not replacements.

## Scoreboard

| Paradigm | KeimKern surface | Verdict |
|---|---|---|
| Predictive coding | Sparse latent / adapter inference, denoising, iterative refinement | **Win** in-dist + latent-OOD; **lose** compute (160× MACs at 80 iters) and stale-precision heavy noise |
| Active inference (EFE) | Conductor/tool/agent selection, exploration pricing | **Win** vs greedy where exploration pays; **neutral-to-lose** vs UCB on identification; **lose** when β over-explores short horizons |
| Koopman operator | JEPA-style latent predictor, long-horizon planning rollout | **Win** smooth dynamics rollout (12×); **lose** kinked/switching dynamics (10× worse) |
| Neural ODE / SSM | Chimera state update under irregular timing (tool latency, variable token gaps) | **Win** irregular/shifted dt; **neutral** at fixed nominal dt; RK4 costs 4× evals |
| Energy-based model | Candidate/tool-plan/expert-output reranking, novel candidates | **Win** reranking + novel candidates; **lose** abstention/OOD as contrastively trained; **lose** compute (69× MACs over a 64-pool) |

---

## 1. Predictive coding

**Mechanism.** Generative model `x = W z + noise`, sparse Laplace
prior on `z`. Inference iteratively minimizes
`F(z) = ½‖x − Wz‖² + λ‖z‖₁` with error units `e = x − Wz` driving
latent updates (FISTA form of the PC update
`dz/dt = Wᵀe − λ·sign(z)`; Rao & Ballard 1999, Friston's
precision-weighted formulation — λ here is the precision ratio
σ²/b). Baseline: amortized linear encoder `E` ridge-trained
noisy `x → z`, one matvec.

**Fit.** KeimKern already loops; PC gives the loop a principled
objective: infer a sparse adapter/expert mixture or denoise a seeded
expert output by descending prediction error instead of one
feedforward pass. Error magnitude is also a free uncertainty signal
(same role as JEPA energy).

**Ablation** (obs 32, latent 16, 300 held-out/regime; PC dictionary
2,048 B vs encoder 2,112 B incl. bias — encoder gets slightly *more*
bytes; MACs/inference PC-80iter 81,920 vs encoder 512):

| Regime | z-MSE PC | z-MSE enc | denoise MSE PC | denoise MSE enc |
|---|---|---|---|---|
| in-dist (p=.15, amp=1.5, noise=.30) | **0.0437** | 0.0938 | **0.0183** | 0.0314 |
| OOD denser/louder (p=.40, amp=3.0) | **0.0967** | 0.4775 | **0.0319** | 0.1179 |
| OOD heavy noise (noise=.80, λ stale) | 0.5902 | **0.4677** | 0.2098 | **0.1818** |
| OOD heavy noise, λ rescaled by σ² | **0.1711** | 0.4589 | **0.0770** | 0.1737 |

Iteration curve (in-dist z-MSE): 1 iter 0.1527, 5 iter 0.0524,
20 iter 0.0438, 80 iter 0.0437 — most of the win arrives by ~20
iterations (20,480 MACs, still 40× the encoder).

**Verdict: win, with two honest costs.** Iterative inference beats
amortization 2.1× in-distribution and 4.9× under latent-distribution
shift, because it re-optimizes per input instead of replaying the
training distribution. It **loses** (a) on compute — never
compute-matched, only byte-matched; and (b) under heavy observation
noise when the precision λ is stale: PC overfits noise until λ is
rescaled by σ², after which it wins 2.7×. Precision must be
estimated online, not fixed at training time. **Keep** for
sparse-selection/denoising surfaces where ~20 extra small matvecs are
affordable and noise level is tracked; do not put it in the per-token
hot path.

## 2. Active inference / expected free energy

**Mechanism.** Gaussian posterior per arm; action minimizes expected
free energy `G(a) = −μ_a − β·IG_a`, where the pragmatic term is
expected preference satisfaction (posterior mean reward) and the
epistemic term is exact Gaussian information gain
`IG_a = ½·ln(1 + var_a/σ²)` (Friston et al.). β=0 is exactly greedy.
UCB is included as a reference arm: in a stationary bandit EFE is
expected to reduce to something UCB-like, so beating greedy alone
would prove little.

**Fit.** Conductor routing, tool/agent selection, and delegation are
bandit-shaped: unknown experts/tools with uncertain payoff, where
greedy routing starves unexplored options. EFE prices exploration in
the same units as reward instead of forcing it.

**Ablation** (8 arms, 400 episodes/regime; posterior state 64 B for
every policy — identical bytes and compute class):

Regime A — all arms unknown, horizon 60 (exploration pays):

| Policy | cum. reward | regret | best-arm identified |
|---|---|---|---|
| greedy | 56.81 | 28.12 | 0.435 |
| UCB (c=1) | 61.17 | 23.76 | **0.845** |
| EFE β=0.5 | 59.09 | 25.85 | 0.472 |
| EFE β=1 | 62.40 | 22.54 | 0.530 |
| EFE β=2 | 66.01 | 18.93 | 0.608 |
| EFE β=4 | **68.30** | **16.64** | 0.760 |
| EFE β=8 | 61.89 | 23.05 | 0.795 |

Regime B — known good arm (μ=0.8, tight prior), 7 unknown, horizon 15
(exploration mostly costs):

| Policy | cum. reward | regret | best-arm identified |
|---|---|---|---|
| greedy | **11.78** | **4.20** | 0.352 |
| UCB (c=1) | 5.46 | 10.51 | 0.557 |
| EFE β=1 | **11.78** | **4.20** | 0.352 |
| EFE β=2 | **11.78** | **4.20** | 0.352 |
| EFE β=4 | 6.18 | 9.79 | 0.623 |

**Verdict: win vs greedy, honest non-win vs UCB.** EFE β=4 earns
+20% cumulative reward over greedy in regime A and beats UCB on
reward/regret, but UCB identifies the best arm more often (0.845 vs
0.760) — if the goal is *identification* (e.g. picking the expert to
keep), UCB's forced exploration is better; if the goal is reward
along the way, EFE's priced exploration is better. In regime B,
EFE β≤2 correctly refuses to explore (epistemic value 0.69 < reward
gap 0.8) and ties greedy while UCB collapses; β=4 over-explores and
**loses** to greedy (6.18 vs 11.78), and β=8 in regime A shows the
same over-exploration downturn. β is a real hyperparameter with a
failure mode on both sides, not a free lunch. **Keep** as the
conductor/tool-selection policy with β tuned to horizon (β≈2–4 long,
β≤2 short); report UCB alongside in any real routing trial.

## 3. Koopman operator latent dynamics

**Mechanism.** Nonlinear dynamics `x' = F(x)` become linear in a
lifted observable space `z = φ(x)`, `z' ≈ Kz` (Koopman 1931; EDMD —
Williams et al. 2015; deep Koopman — Lusch et al. 2018). Here φ is a
degree-≤3 polynomial lift of a 2-D state (10 observables), K fit by
ridge regression on lifted transitions. JEPA-style reading: φ is the
encoder and K is a *linear* latent predictor (vs JEPA's MLP
predictor); rollout is repeated matvec in latent space with no
re-encoding. Baseline: byte-matched MLP one-step predictor rolled out
autoregressively.

**Fit.** A linear latent predictor is cheap, stable, and analyzable
(eigenvalues = timescales) — attractive for long-horizon planning
over Chimera state or seeded-expert dynamics, and as the predictor
inside JEPA surfaces where the MLP predictor currently sits.

**Ablation** (Koopman 400 B / 100 MACs-per-step vs MLP 408 B /
80 MACs-per-step; 8,000 training transitions; rollout = mean MSE over
50 steps, 60 held-out starts):

| System | 1-step Koopman | 1-step MLP | rollout-50 Koopman | rollout-50 (re-lift) | rollout-50 MLP |
|---|---|---|---|---|---|
| Duffing oscillator (smooth) | **0.000000** | 0.000015 | **0.000231** | **0.000000** | 0.00282 |
| Saturated switching map (kinked) | 0.007141 | **0.000771** | 0.034377 | 0.054695 | **0.00354** |

**Verdict: split decision, exactly as theory predicts.** On smooth
dynamics the lift contains near-invariant observables, so Koopman
rollout is 12× better than the MLP (and re-lifting each step is
better still); on kinked/saturating dynamics the polynomial lift
cannot represent the map and Koopman is ~10× worse at both horizons.
Token/tool dynamics in KeimKern are switching-like, not oscillator-
like, so the burden of proof is on the surface. **Keep** only where
the latent dynamics are demonstrably smooth (continuous state
trajectories, planning over slowly-varying task state); **lose** as a
general JEPA-predictor replacement. A learned lift (deep Koopman)
might close the kinked gap but spends the byte advantage on the
encoder — untested here.

## 4. Neural ODE / SSM

**Mechanism.** (a) Diagonal SSM `dh/dt = −a·h + B·u` with exact
zero-order-hold discretization
`h(t+dt) = exp(−a·dt)·h + (1−exp(−a·dt))/a · B·u` (Gu et al. S4
2022; selective SSM/Mamba 2023). (b) Neural ODE `dh/dt = MLP(h)`
integrated with RK4 (Chen et al. 2018). Baselines store identical
bytes and differ only in dt handling: dt-blind discrete recurrence
(fixed update every step), plus compute-matched Euler-with-dt for the
neural ODE (1 eval/step vs RK4's 4).

**Fit.** Chimera's LIV/Mamba components are already SSM-adjacent;
the importable idea is *dt-awareness*: tool-call latency, variable
token gaps, and multi-rate agent loops all make "one step" mean
different elapsed times. A dt-blind recurrence silently changes its
timescales when the rate changes.

**Ablation (a) SSM** (192 B identical (a,B,C) both arms; ground truth
is the exact ZOH system, so exact-ZOH error is 0 by construction —
this isolates discretization given true parameters; learned-parameter
behavior is a separate question):

| dt regime | exact ZOH | dt-blind (dt=1) | dt-blind (recalibrated to geomean dt) |
|---|---|---|---|
| fixed dt=1.0 | 0.000000 | 0.000000 | 0.000000 |
| irregular dt~logU[0.05,3] | **0.000000** | 1.936091 | 1.766287 |
| shifted dt~logU[0.02,0.3] | **0.000000** | 1.952656 | 0.123154 |

Recalibration (the best a learned discrete recurrence can compromise
to) rescues the shifted regime partially but not the irregular one:
per-step dt information is simply not in a dt-blind update.

**Ablation (b) neural ODE** (MLP derivative model, 968 B, 192
MACs/eval, trained on pendulum derivative samples; rollout MSE over
equal total time T≈3.75 in all regimes; discrete arm calibrated at
nominal dt=0.15):

| dt regime | RK4 (4 evals) | Euler-dt (1 eval) | discrete dt-blind (1 eval) |
|---|---|---|---|
| fixed dt=0.15 (nominal) | **0.00903** | 0.04167 | 0.04167 |
| irregular dt~U[0.05,0.25] | **0.00554** | 0.05347 | 0.06986 |
| shifted dt~U[0.25,0.5] (coarser) | **0.04446** | 0.21368 | 1.34597 |

**Verdict: win under irregular timing, neutral at fixed rate.**
At the nominal fixed dt all three are the same recurrence up to
integrator order; the paradigm only pays when dt actually varies —
which is precisely the tool/agent-loop regime and precisely not the
per-token regime. Euler-with-dt is the compute-matched winner over
dt-blind (0.053 vs 0.070 irregular; 0.21 vs 1.35 shifted) at identical
bytes and evals: dt-awareness is nearly free, RK4's extra 3 evals buy
another ~5–10×. **Keep**: make Chimera's continuous components
dt-aware (exact-ZOH decay where linear, dt-scaled update where
nonlinear) wherever step duration varies; do not pay RK4 in the
fixed-rate token path.

## 5. Energy-based models

**Mechanism.** Scalar energy `E(context, candidate) = −MLP([context,
candidate])`, trained contrastively (cross-entropy over −E within a
candidate set with hard negatives; LeCun et al. EBM tutorial 2006).
Baseline: softmax classifier head `MLP(context) → logits` over a
fixed 64-candidate pool, byte-matched (EBM scorer 2,308 B vs head
2,300 B). Honest framing: contrastive EBM training over a candidate
set *is* softmax over that set with energy logits. The paradigm
difference is what can be scored at inference — arbitrary/novel
candidates and an absolute energy — not the loss.

**Fit.** Reranking candidate tool plans, seeded-expert outputs, or
generated continuations; scoring candidates that did not exist at
training time (new tools/experts); abstention when no candidate is
compatible.

**Ablation** (context/candidate dim 8, pool 64, 6,000 training
examples/arm, 500 held-out/regime; MACs: EBM 544/candidate × 64 =
34,816 vs head 504 total):

| Regime | EBM | softmax head |
|---|---|---|
| in-pool top-1 accuracy | **0.688** | 0.594 |
| novel-pool top-1 accuracy | **0.416** | 0.104 (nearest-prototype fallback) |
| no-good-match abstention AUROC | 0.357 | 0.500 |
| OOD-context AUROC | 0.494 | 0.335 |

**Verdict: win at reranking, lose at abstention and compute.** The
EBM beats the head even in-pool (0.688 vs 0.594 — the interaction
term is easier to learn as a scorer than as 64 memorized logits) and
dominates on novel candidates (0.416 vs 0.104), which the head
structurally cannot emit. But the abstention story **fails as
trained**: contrastive loss only fixes *relative* energies within a
set, so absolute min-energy is uncalibrated — AUROC 0.357 on
no-good-match pools (worse than chance; the scorer extrapolates
toward large-norm shifted candidates) and 0.494 (chance) on OOD
contexts. The softmax head is also bad there (0.500 by construction
on no-match — it never sees the pool — and 0.335, confidently wrong,
on OOD contexts), so neither arm abstains. And reranking a 64-pool
costs 69× the head's MACs. **Keep** for reranking small candidate
sets (top-k tool plans/expert outputs) and novel-candidate scoring;
**do not** claim energy-based abstention until the scorer is trained
with an absolute-energy objective (noise-contrastive / margin against
a fixed threshold) and re-ablated. That calibration variant is the
obvious next experiment, not a result.

---

## Honest lose list (all five)

- **Predictive coding** loses on compute everywhere (40–160× the
  encoder's MACs) and on accuracy when its precision λ is stale
  under heavier noise (0.590 vs 0.468 z-MSE).
- **Active inference** does not beat UCB at best-arm identification
  (0.760 vs 0.845) and loses to plain greedy when β over-explores a
  short horizon (6.18 vs 11.78). In a stationary bandit it is
  priced exploration, not magic.
- **Koopman** loses ~10× on kinked/switching dynamics at both
  horizons; token/tool dynamics look more like the losing fixture
  than the winning one.
- **Neural ODE/SSM** gains nothing at fixed nominal dt (all arms
  identical up to integrator order); RK4 costs 4× evals, and the SSM
  result assumes true parameters — learned (a,B,C) under irregular
  sampling is untested.
- **EBM** abstention/OOD detection fails as contrastively trained
  (AUROC 0.357 / 0.494), and pool reranking costs 69× the classifier
  head's MACs.

## Keep / next steps

1. **EFE action selection** for conductor/tool/agent routing, β by
   horizon, UCB reported alongside. Cheapest keep: 64 B of posterior
   state, no new learned bytes.
2. **dt-aware state update** in Chimera's continuous components
   (exact-ZOH decay / dt-scaled nonlinear update) for tool/agent
   loops; Euler-dt first, RK4 only where evals are cheap.
3. **EBM reranking** over small candidate sets (tool plans, expert
   outputs, novel tools); next experiment is absolute-energy
   calibration for abstention.
4. **Predictive-coding inference** for sparse adapter/expert-mixture
   selection and denoising, ~20 iterations, with online noise/
   precision estimation. Not in the per-token path.
5. **Koopman predictor** only on demonstrably smooth latent surfaces
   (slow task-state planning); MLP/JEPA predictor stays default for
   switching dynamics.

Wiring (`pub mod paradigms_dynamics;` in lib.rs) waits for parallel
rounds to settle, same as `src/jepa.rs`. Nothing here replaces full
Chimera; each keep is an addition to one surface, gated on repeating
the win on a real KeimKern surface rather than a synthetic fixture.
