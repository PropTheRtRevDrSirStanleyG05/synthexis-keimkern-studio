# JEPA inspiration for KeimKern

Stanley question (2026-12-12): can JEPA make the Procedural Generative
Seed AI smarter? Short answer: yes as an **auxiliary latent-predictive
objective + energy-based planning signal**, not as a replacement for
generative BPE training. Spike implemented in `src/jepa.rs` +
`examples/jepa_ablate.rs`; numbers below.

## The JEPA line

- **LeCun 2022**, *A Path Towards Autonomous Machine Intelligence*:
  modular cognitive architecture (configurator, perception, world model,
  actor, cost, memory); JEPA predicts the *embedding* of a target from a
  context embedding, optionally conditioned on action/latent variables.
  Energy-based view: low energy = compatible (context, target) pair.
  Hierarchical JEPA stacks predictors at increasing abstraction/horizon.
- **I-JEPA** (Assran et al., CVPR 2023, arXiv:2301.08243): from one
  context image block, predict representations of masked target blocks.
  Non-generative; EMA target encoder + predictor asymmetry prevent
  collapse. Semantic features without pixel reconstruction or handcrafted
  augmentations.
- **V-JEPA** (Bardes et al., NeurIPS 2024, arXiv:2404.08471): block
  prediction extended to video/time.
- **V-JEPA 2** (Assran et al. 2025, arXiv:2506.09985): >1M hours video,
  ~1B encoder, mask-denoising in representation space; **V-JEPA 2-AC**
  freezes the encoder and trains an action-conditioned latent predictor
  on <62h robot video; planning = minimize latent energy to a goal
  embedding via CEM-MPC, zero-shot on real arms. Latent planning is far
  cheaper than pixel-space video generation.
- **LeJEPA / SIGReg** (Balestriero & LeCun 2025, arXiv:2511.08544):
  optimal embedding distribution argued isotropic Gaussian; SIGReg
  enforces it via random 1-D projections matched to N(0,1), replacing
  EMA/stop-gradient heuristics with an explicit regularizer.

Core hypothesis worth importing: token/pixel reconstruction wastes
capacity on unpredictable detail; predicting in latent space forces the
representation to keep predictable semantic structure and discard noise.

## Mapping to KeimKern

| JEPA concept | KeimKern analogue |
|---|---|
| Context encoder | BPE embeddings + Chimera recurrence (State Matrix / TTT-E2E / Gated DeltaNet / ROSA+SuLoRA) producing constant-size state |
| Target encoder (EMA) | EMA copy of embedding codes / future Chimera state, stop-gradient |
| Predictor | Small training-only MLP (discarded; zero learned-byte cost) or alpha-hypernetwork-conditioned predictor per role |
| Masked target blocks | Masked/future BPE span embedding; masked media patches in encoder-free multimodality |
| Action conditioning | Role latent + tool-call action embedding: predict post-tool state embedding |
| Energy E(ctx,target) | Latent MSE: uncertainty for routing (which seeded expert), halting (loop exit), planning (rank candidate tool sequences by predicted goal energy) |
| SIGReg anti-collapse | Moment matching on embedding codes / Chimera state projections |
| Hierarchical JEPA | Short-horizon token-span predictor + long-horizon task-state predictor (multi-agent delegation goals) |
| World model | Conductor predicts expert-output embedding before running expert; verify after, energy = surprise |

Specific opportunities, ranked:

1. **Auxiliary latent loss during core training** (spike below): context
   codes predict future-span codes. Cheap, training-only predictor,
   may improve sample efficiency where CE alone starves short-answer
   families.
2. **Encoder-free multimodality JEPA**: image patches / audio frames
   projected into core space; predict masked patch embeddings from
   visible ones (I-JEPA shape exactly). This is where JEPA is most
   proven and our multimodal projection is currently untrained.
3. **Tool-use world model**: state embedding + candidate tool action ->
   predicted next-state embedding; plan by energy to goal state
   (V-JEPA 2-AC shape). Multi-agent: delegate to agent whose predicted
   energy-to-goal is lowest.
4. **Energy routing/halting**: predictor energy as uncertainty signal
   for expert selection and adaptive loop halting, replacing/augmenting
   latent-delta heuristics.
5. **Conductor verification**: predict seeded-expert output embedding;
   high surprise energy flags adapter mismatch (mixing-spike failure
   mode) before committing tokens.

Exception (Stanley): seedification candidate screening stays exact —
a learned predictor does not replace exact screening there. JEPA is kept
per surface only where it wins at matched bytes.

Caveats: JEPA is non-generative — it cannot replace next-token CE for a
coding/conversation model; value is representation shaping + planning.
Collapse is the standing failure mode (hence EMA + SIGReg). Language
JEPA evidence is thinner than vision/video; treat as hypothesis.

## Spike implemented

`src/jepa.rs` (standalone, tests 2/2): embedding-code JEPA pretraining
(context mean code -> future span mean code, EMA target codes,
stop-gradient, analytic gradients), SIGReg-style moment matching,
energy scoring, layout-guarded embedding offset (fail-closed if param
layout drifts). Predictor discarded after pretraining: learned bytes
identical across arms.

`examples/jepa_ablate.rs`: hidden 64, basis_k 8, rank 0, loops 2,
vocab 512, pool 4000 procedural tasks, held-out 480 disjoint tasks.
Arms: baseline CE; JEPA(300 updates)+SIGReg then CE; JEPA no-SIGReg
then CE; baseline repeat (variance check). Held-out loss at 30/60/120
CE steps (sample efficiency) + exact-match families at 120.

## Results

### Surfaces (synthetic, deterministic; `examples/jepa_surfaces.rs`)

Stanley expansion (2026-12-12): JEPA everywhere possible. Each surface
implemented in `src/jepa.rs` and ablated vs a naive baseline. Synthetic
fixtures — directional evidence for mechanism, not product claims.

| Surface | JEPA/energy | Baseline | Verdict |
|---|---|---|---|
| Expert/library selection + conductor routing | 294/300 | prototype cosine 271/300 | **win** |
| Adapter alignment (ridge, latent) | cosine 1.0000 held-out | 0.0265 unaligned | **win** (linear fixture; real bases nonlinear — mixing spike caveat) |
| Distillation probe | 151/200 | raw student 163/200 | **lose** at this noise/scale |
| Multimodal masked patch | held-out energy 0.2175 | identity 0.2145 | **lose** (slight; predictor undertrained vs identity shortcut) |
| Agent planning/world model | goal MSE 0.2754 | random action 0.5016 | **win** |
| Loop halting | 3.90 avg loops | fixed 4.00 | marginal win, threshold-sensitive |

### Core training auxiliary

Hidden 64, basis_k 8, rank 0, loops 2, vocab 512, learned 83,612 B
all arms (predictor training-only). Held-out 240 tasks, exact on 120.

| Arm | held@30 | held@60 | held@120 | exact |
|---|---|---|---|---|
| baseline CE | 4.9746 | 4.0331 | 3.3332 | instruction 4/11, rest 0 |
| JEPA+SIGReg pretrain + CE | 4.9734 | 4.0339 | 3.3375 | same |
| JEPA no-SIGReg + CE | 4.9745 | 4.0329 | 3.3321 | same |

**Verdict: neutral.** Embedding-code JEPA pretraining neither helps nor
hurts downstream CE at this scale (differences <0.005, within noise);
JEPA energy fell 0.0764->0.0677, no collapse (code_std 0.509). The
auxiliary must move to future Chimera state (dx_top injection) or
multimodal patches to matter; embedding codes alone are too shallow.

### Per-component JEPA inside Chimera

Stanley: can JEPA go directly into Chimera layers? Yes — residual
latent predictor per component: pred = state_t + MLP(state_t + inp),
target state_{t+1} (EMA/stop-grad in real training), energy per
component for routing/halting. Synthetic component dynamics
(`examples/jepa_chimera.rs`), held-out energy vs identity persistence:

| Component | JEPA residual | Identity | Verdict |
|---|---|---|---|
| State Matrix | 0.0084 | 0.0083 | tie/lose |
| LIV | 0.1361 | 0.2001 | win |
| TTT-E2E | 0.0590 | 0.1232 | win |
| SuLoRA | 0.0195 | 0.0238 | win |
| ROSA | 0.2228 | 0.2692 | win |
| Gated DeltaNet | 0.0185 | 0.0289 | win |
| **All mean** | **0.0774** | **0.1089** | **win** |

Key finding: direct (non-residual) predictor loses to persistence on
slow-moving state; residual parameterization wins 5/6. Real integration:
per-component head in batch_grad (CompCache.out / mat_state already
materialized), aux loss weight per component, energy readout for
halting/routing. Full Chimera kept regardless. Predictor bytes are
training-only unless energy is used at inference, then count them.

## Next steps if positive

- Wire `pub mod jepa;` + GUI toggle (JEPA pretrain button, energy
  readout) once parallel lib.rs edits settle.
- Move predictor target from embedding codes to future Chimera state
  (needs dx_top injection in batch_grad; x_final already materialized).
- Multimodal masked-patch JEPA for core_multimodal projection training.
- Action-conditioned predictor for tool-use planning + energy routing.

## Future-state JEPA (fix for the neutral core aux)

Implemented in `src/jepa.rs`: `FutureStateJepa` — per-component residual
heads predict the EMA-encoder Chimera state embedding at t+k from
state_t + current input (`pred = state_t + MLP(state_t, inp)`, small
output init so heads start at persistence), stop-gradient EMA target
(`ema_update`), optional SIGReg on the state batch (weight 0 = EMA-only),
per-component energy readout, and `grad_states` returned for dx_top-style
injection into the online encoder. Direct (non-residual) mode retained
as an ablation arm. Conditioning caveat: input should be the current
token/action, not intervening future inputs — future-input conditioning
lets the predictor explain the transition without shaping state_t
(shortcut; fine for planning energy, weak as a representation aux).

Ablation (test `future_state_vs_code_aux_ablation`, synthetic
Chimera-like dynamics): latent z (dim 6, AR 0.92) drives observations; a
fixed 6-component recurrent summary (dim 36, per-component decay/gate,
upper half fast nuisance noise) is projected by a trainable linear
encoder to a 12-dim state embedding (6 components x 2). Arms shape the
encoder at matched predictor params (1,644), updates (300), batch (64)
and lrs; mean of 2 seeds. Primary metric is held-out ridge probe
state_t -> z_{t+4} MSE — energies are not comparable across arms
(representation scale differs), probe is.

| Arm | probe | probe@500 | persistence E | head E | state std |
|---|---|---|---|---|---|
| identity / untrained | 0.3769 | 0.4370 | 0.8325 | — | 0.769 |
| embedding-code aux | 0.3767 | 0.4370 | 0.8612 | 0.0720 | 0.794 |
| future-state + SIGReg 0.1 | 0.3245 | 0.3816 | 0.1209 | 0.1030 | 0.562 |
| future-state, no SIGReg | 0.3234 | 0.3813 | 0.1106 | 0.0956 | 0.521 |

Verdict: embedding-code aux is again exactly neutral vs untrained
(0.3767 vs 0.3769, replicating the core-training result), while
future-state JEPA improves the probe ~14% and its head beats persistence
in its own shaped space (0.1030 vs 0.1209). SIGReg was not needed for
probe quality here — EMA target + residual parameterization already
prevented collapse (std 0.521 without vs 0.562 with) — keep it as an
option for real training where collapse pressure is higher. Caveats:
synthetic fixture whose nuisance construction embodies the JEPA
hypothesis (discard fast unpredictable detail), linear encoder over a
fixed recurrent summary rather than backprop through full Chimera, and
the code arm is direct-parameterized (residual is meaningless across
code/state spaces) though params/updates are matched. This is
directional evidence for the target move, not proof on the real core:
wiring into `batch_grad` (dx_top injection, EMA encoder copy, aux
weight per component) is still required and untested, and the kept-only-
where-it-wins rule applies to that real ablation.
