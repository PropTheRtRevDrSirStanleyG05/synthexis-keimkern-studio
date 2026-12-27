# KeimKern literature map

Stanley's order (2026-12-11): "If it's based on work I want it all" — every
published technique this design is based on, surveyed and, where it fits,
implemented. Labels: **canonical** = as demonstrated in the primary source;
**bounded/project-defined** = KeimKern's adaptation, no parity claim.
Core: BPE token-level, `W = Σ_k α_k B_k(seed) + UVᵀ + bias`, full Chimera
(State Matrix / LIV / TTT-E2E Hidden State / SuLoRA / ROSA / Gated DeltaNet)
inside a looped procedural seed core, 8 GB VRAM-viable design.

## 1. Seeded basis / procedural weights

### PRANC (Nooralinejad et al., ICCV 2023) — https://arxiv.org/abs/2206.08464
θ = Σ_j α_j θ̂_j, θ̂_j frozen random basis networks from one seed; train α
only. Canonical: ResNet/CIFAR, ~100× compaction, 10k coefficients. KeimKern:
this is the Σ α_k B_k(seed) term (per-row α, plus UVᵀ residual PRANC lacks).
Gaps: α granularity, exempt norms/gates (already exempt), seed search,
α quantization accounting. Verdict: core ancestor; tuning granularity is
first-order. Ablation: basis_k sweep in examples/lit_ablate.rs.

### SeedLM (Shafipour et al., ICLR 2025) — https://arxiv.org/abs/2410.10714
Per-block seed search, LFSR basis U(s), ŵ = U(s)t, 3–4 bits/weight,
97.9% zero-shot retention at 4-bit on Llama 3 70B. KeimKern: stored-weight GGUF import
is this regime. Implemented: LFSR basis generator (src/lit_tech.rs) as
GPU-kernel-friendly alternative to trit-hash basis; fit MSE comparable at
matched k (see ablation table).

### Intrinsic dimensionality (Li et al. ICLR 2018 https://arxiv.org/abs/1804.08838; Aghajanyan et al. 2020 https://arxiv.org/pdf/2012.13255)
θ = θ₀ + Pθ_d, frozen random P; d_int90 small for classification/fine-tuning.
Justifies random-subspace training, bounds it: no LM-pretraining evidence at
0.2–0.6 MB payload. Gap: measured d_int curve via basis_k/rank sweeps
(ablation below); participation-ratio estimator implemented.

### Lottery tickets / supermasks / WANN (Frankle & Carbin ICLR 2019 https://arxiv.org/abs/1803.03635; Zhou et al. NeurIPS 2019 https://arxiv.org/abs/1905.01067; Gaier & Ha NeurIPS 2019)
Sparse masks/signs over random weights can solve low-intrinsic-dimension
tasks. KeimKern: seed is a ticket tuned via α. Gap: seed-variance reporting;
supermask only if mask bits count against payload. Verdict: report variance,
defer topology search.

### Hypernetworks (Ha, Dai & Le, ICLR 2017) — https://arxiv.org/abs/1609.09106
W_j = H_φ(z_j); dynamic form emits per-step row scalings. KeimKern: α-mixing
is a degenerate linear hypernetwork; role conditioner maps latent to
gate/scale offsets only. Implemented: FiLM conditioning primitive
(src/lit_tech.rs). Gap: dynamic per-token FiLM on Chimera gates.

### Fast weights (Schmidhuber 1992; Ba et al. NeurIPS 2016 https://arxiv.org/abs/1610.06258)
A(t) = λA(t−1) + η h hᵀ. Already present: Chimera state/TTT/delta recurrence
is canonical fast-weight memory. Gap: fast-weight programmer over ΔW/α,
only with ablation vs plain state.

### Neural functional networks (Zhou et al., NeurIPS 2023)
Networks over weight space; needs a corpus of networks. Verdict: defer,
related-work citation only.

## 2. Recurrence stack (Chimera components)

All six are **bounded/project-defined** in KeimKern: heterogeneous schedule
(layers×loops), head-split matrix states, stop-gradient state carry, ROSA
routes locally constant, SuLoRA soft-routed. No canonical-parity claims.

### RWKV-7 (Peng et al., 2025) — https://arxiv.org/abs/2503.14456
Generalized delta rule with vector-valued gating/decay, matrix state per
head: S_t = S_{t-1}(diag(w_t) - k_t^T(a_t ⊙ k_t)) + v_t^T k_t (form varies
by notation). KeimKern: TTT-E2E Hidden State is RWKV-7-inspired
(prediction-error rank-one update, trainable bounded eta). Gap: fuller
vector gating, in-context learning rate adaptation. Benefit: medium;
cost: medium, must ablate vs current bounded form.

### RWKV-8 / ROSA (BlinkDL, 2025) — https://github.com/BlinkDL/RWKV-LM
Rapid Online Suffix Automaton: 1-bit suffix-automaton routes for exact
substring/recall matching, O(1) state per channel in principle. KeimKern:
bounded ROSA channels/patterns + code table. Gap: larger automaton,
exact-match recall eval (copy family still 0 — ROSA is the component that
should fix copy; prioritize diagnosing why it doesn't yet).

### Mamba 1/2/3 (Gu & Dao 2023 https://arxiv.org/abs/2312.00752; Dao & Gu 2024 https://arxiv.org/abs/2405.21060)
Selective SSM: h_t = Ā_t h_{t-1} + B̄_t x_t, input-dependent Δ/B/C;
Mamba-2 = structured state-space duality with attention. KeimKern: State
Matrix is Mamba-inspired matrix recurrence. Gap: input-dependent Δ
selectivity tuning, SSD-style chunkwise training for GPU phase.

### LFM2 / LIV (Liquid AI, 2025)
Hybrid short-convolution (LIV) + gated recurrence blocks, designed for
edge inference. KeimKern: LIV depthwise conv precedes every Chimera pass.
Gap: conv width/kernel ablation.

### TTT / TTT-E2E (Sun et al. 2024 https://arxiv.org/abs/2407.04620)
Hidden state is a model updated by gradient step on self-supervised loss:
W_t = W_{t-1} - η ∇ℓ(W_{t-1}; x_t). KeimKern: bounded prediction-error
rank-one form. Gap: learned per-head eta, inner-loss variants; eta
meta-learning is a candidate ablation.

### DeltaNet / Gated DeltaNet (Yang et al. 2024 https://arxiv.org/abs/2412.06464)
Delta rule S_t = S_{t-1}(I - β k kᵀ) + β v kᵀ with gating; q/k normalized.
KeimKern: proper gated delta pass in schedule. Gap: beta/gate
parameterization variants, WY-representation chunkwise form for GPU.

### SuLoRA / subspace LoRA (project-defined; cf. LoRA https://arxiv.org/abs/2106.09685)
Routed subspace residual over shared seeded basis. KeimKern: 8 experts,
soft routing. Gap: top-r hard routing with straight-through estimator,
expert-count ablation.

### Linear attention (Katharopoulos et al. 2020) — https://arxiv.org/abs/2006.16236
O(N) attention via feature maps, KV state matrix. Ancestor of the whole
matrix-state family; already embodied via delta/TTT passes. No separate
implementation needed.

## 3. Looped / recurrent-depth

### Universal Transformer (Dehghani et al. 2018) — https://arxiv.org/abs/1807.03819
Weight-tied layer applied recurrently with ACT halting. KeimKern: looped
Chimera, per-iteration conditioning + input injection, randomized loop
training, latent-delta adaptive halting. Implemented additionally: ACT
cumulative-probability halting + ponder cost primitive (src/lit_tech.rs).

### ACT (Graves 2016) — https://arxiv.org/abs/1603.08983
Halt when Σ p_t ≥ 1-ε, remainder weight, ponder penalty ρ = N + R.
Implemented as primitive; wiring learned halting head into core is next.

### Huginn / recurrent-depth (Geiping et al. 2025) — https://arxiv.org/abs/2502.05171
Prelude/recurrent/coda blocks, latent state iterated, test-time compute
scaling. KeimKern: loops already; gap: prelude/coda split, latent
initialization distribution, loop-count curriculum.

### Ouro / looped LMs; Nanbeige looped; Mixture-of-Recursions
Looping as depth-for-parameters trade; Nanbeige4.3-3B: 22 layers ×2 loops.
MoR: per-token recursion depth routing. KeimKern gap: per-token depth
routing (ACT/MoR hybrid) — candidate after halting head.

Ablation (below): loops 1 vs 2 vs 4 at matched bytes/steps — L2 best of
the three in this small run; L4 untrained loss much worse (9.13) and only
recovered to L2 level, consistent with needing loop-curriculum training.

## 4. Compression / distillation / merging

### Quantization-aware training (Jacob et al. 2018) — https://arxiv.org/abs/1712.05877
Fake-quant in forward pass so weights adapt. KeimKern: α/coefficients are
f32; QAT for α (int8) would cut payload ~4×. Gap: implement fake-quant α
training + payload accounting. High value for intelligence-per-byte.

### TIES (Yadav et al. 2023 https://arxiv.org/abs/2306.01708), DARE (Yu et al. 2023 https://arxiv.org/abs/2311.03099), Model Soups (Wortsman et al. 2022 https://arxiv.org/abs/2203.05482)
Already implemented in library merging (linear/TIES/DARE, fail-closed on
architecture mismatch). Gap: weight-soup ordering is already the
documented path; greedy soup selection by held-out score is a candidate.

### Distillation: Hinton KD, DKD (Zhao et al. CVPR 2023 https://arxiv.org/abs/2203.08679), logit standardization (Sun et al. CVPR 2024), sequence-level KD (Kim & Rush 2016 https://arxiv.org/abs/1606.07947)
KeimKern: multi-teacher CE+KL with per-teacher tracking. Implemented:
logit-standardized KD loss + DKD decomposition primitives
(src/lit_tech.rs). Measured: standardization makes KD invariant to
teacher logit scaling (hot-teacher KD 2.93 plain → 0.001 standardized in
the synthetic check) — directly relevant when teachers differ in
confidence calibration across families.

## 5. Implemented this round + ablations

New module `src/lit_tech.rs` (standalone; register `pub mod lit_tech;` in
lib.rs when parallel teacher work lands — avoided here to not clobber):
LFSR basis generation + block least-squares fit, ACT halting, logit
standardization + KD loss, DKD loss, participation-ratio intrinsic-dim
estimator, FiLM conditioning. Tests: 7 passed / 0 failed
(`cargo test --example lit_ablate`). Ablation runner:
`examples/lit_ablate.rs` (hidden 64, vocab ~512, 60 steps, batch 32,
matched data/seed; small-run numbers, directional only).

Basis fit (64×128 structured target, per-row α):
| k | LFSR MSE | trit-hash MSE |
|---|---|---|
| 1 | 0.212979 | 0.213083 |
| 2 | 0.210892 | 0.211151 |
| 4 | 0.207764 | 0.207808 |
| 8 | 0.200337 | 0.201353 |
LFSR ≈ trit-hash quality at every k, slightly better; LFSR is cheaper in
GPU kernels (shift+xor vs hash avalanche). Recommend LFSR basis option for
GPU phase.

Core ablations (held-out loss, lower better):
| config | learned bytes | held-out |
|---|---|---|
| base k2 r8 L2 | 121,100 | 6.8724 → 4.5009 |
| PRANC k4 r0 L2 | 65,980 | 6.6435 → 4.5355 |
| PRANC k8 r0 L2 | 83,612 | 6.6609 → **4.0394** |
| k2 r16 L2 | 185,036 | 6.7296 → 4.2569 |
| k2 r8 L1 | 121,100 | 6.4236 → 4.5813 |
| k2 r8 L4 | 121,100 | 9.1295 → 4.5290 |

Read: coefficient-only PRANC mode with more basis (k8, rank 0) beat the
α+UVᵀ base with 31% fewer learned bytes in this run — basis count is a
better byte spend than low-rank residual at this scale. Loops=2 > 1 and 4.
Caveat: 60 steps, one seed, hidden 64 — rerun at scaled config before
changing defaults.

## 6. Rejected / deferred with reasons
- Neural functional networks: needs checkpoint corpus; speculative.
- WANN topology search: expensive search, bounded gain, LM-unproven.
- Supermasks without payload-counted mask bits: voids compression claim.
- Full nonlinear hypernetwork generator: φ counts against payload,
  optimization harder; FiLM dynamic modulation first.
- Canonical RWKV-7/Mamba parity rewrites: bounded forms kept per Stanley;
  improvements must ablate in, not replace the stack.
- Sequence-level KD as separate system: teacher-answer CE already covers
  it in multi-teacher records.

## 7. Next candidates by intelligence-per-byte
1. basis_k↑ / rank↓ rebalance at scaled config (ablation above).
2. α int8 QAT (payload ~4× cut) + α quantization accounting.
3. Logit-standardized multi-teacher KD wiring into train_multi_distill.
4. Learned ACT halting head + ponder cost in loop training.
5. ROSA copy-family diagnosis (exact-match recall should be its win).
6. LFSR basis option in core config for GPU kernels.

## 8. Addendum: corrections and sharper findings from full survey

- **TTT-E2E canonical form** (Tandon et al. 2025, https://arxiv.org/abs/2512.23675)
  is NOT a small hidden-state layer: a sliding-window Transformer keeps
  training its MLP weights at test time on next-token loss, meta-learned
  initialization. KeimKern's "TTT-E2E Hidden State" is a project-defined
  analog; never claim parity. Transferable idea: inner next-token
  adaptation restricted to a small subspace (e.g. SuLoRA-like), unproven.
- **ROSA is not constant-memory** unless capped: suffix automaton is O(T)
  states. Capped KeimKern ROSA = bounded, not lossless/infinite recall.
  No canonical peer-reviewed RWKV-8 paper found; ROSA-Tuning:
  https://www.arxiv.org/abs/2602.02499. Match-length/confidence gate and
  null embedding are essential; state bytes must count in footprint.
- **SuLoRA canonical** (Ding et al., Findings ACL 2025) is a PEFT adapter
  with instance-level routing, not a recurrence; per-token routing in
  Chimera is project-defined. Monitor router load balance.
- **Mamba-3** (Lahoti et al. 2026, https://arxiv.org/abs/2603.15569):
  trapezoidal + rotational + MIMO SSM; rotation attractive for
  parity/counting/modular arithmetic. Ablate pieces separately.
- **Huginn recipe** (Geiping et al. 2025): randomized loop count +
  input re-injection every iteration + truncated BPTT + sandwich norm;
  no step conditioning (depth extrapolation). Highest-benefit looped
  recipe; KeimKern already has randomized loops + input injection.
- **Ouro/LoopLM** (Zhu et al. 2025, https://arxiv.org/abs/2510.25741):
  per-loop CE + entropy-regularized exit gate prevents early-loop laziness
  and gate collapse. Caveat: per-token halting only saves real compute if
  state design tolerates ragged depths — Chimera recurrent state may.
- **Nanbeige looped** as control arm: fixed K=2, trained looped from
  scratch; adaptivity must beat fixed-2 at equal FLOPs to justify itself.
- **Mixture-of-Recursions** (Bae et al. NeurIPS 2025,
  https://arxiv.org/abs/2507.10524): middle-cycle topology useful;
  router complexity likely not worth it at tiny hidden size. Gate first.
- **Relaxed Recursive Transformers** (Bae et al. ICLR 2025): per-loop
  low-rank adapters as escape hatch from pure tying.
- **DARE/TIES constants don't transfer:** p=0.9 drop / 20% trim are
  large-model redundancy artifacts; sweep 0.1–0.5 drop, 20–80% keep at
  KeimKern scale. Merge in generated-weight space unless seed-linearity
  is proven.
- **KD tokenizer mismatch is binding:** logit KL needs shared vocab;
  cross-tokenizer teachers need sequence-level KD (teacher text
  re-tokenized into KeimKern BPE) or lossy vocab projection. Arithmetic
  mean of teacher probabilities is the safer multi-teacher aggregation
  for a capacity-limited student.
- **QAT through loops:** quantization error re-applies every iteration
  (~||J||^K amplification); keep state/norms fp16, count scale metadata
  in payload budget, unroll loops during QAT.
- **Redundancy warning:** linear attention / DeltaNet / GDN / RWKV-7 /
  TTT-Linear are all matrix associative memories; heterogeneous Chimera
  vs repeating best one/two mechanisms at equal state bytes is the key
  ablation (full Chimera kept per Stanley; ablate to understand, not to
  relitigate).

## JEPA addendum (2026-12-12)

- **LeCun 2022** world-model program; **I-JEPA** (Assran et al. CVPR
  2023): predict masked target-block embeddings from context, EMA target
  encoder. **V-JEPA/V-JEPA 2** (2024/2025): temporal latent prediction;
  V-JEPA 2-AC action-conditioned predictor + energy-minimization (CEM-MPC)
  latent planning. **LeJEPA/SIGReg** (Balestriero & LeCun 2025): isotropic
  Gaussian embedding distribution enforced via random projections,
  replacing EMA heuristics.
- KeimKern mapping: auxiliary latent loss (context codes -> future span
  codes, EMA target + SIGReg), masked-patch JEPA for encoder-free
  multimodality, action-conditioned tool-use world model, energy-based
  routing/halting/conductor verification. Non-generative: complements,
  never replaces, next-token CE. Spike + ablation: docs/jepa-keimkern.md,
  src/jepa.rs, examples/jepa_ablate.rs.

## Paradigms addendum (2026-12-12, Stanley: add them all)

Implemented + ablated per surface, matched bytes, synthetic mechanism
evidence; full tables in docs/paradigms-pitch.md and per-group docs
(paradigms-{memory,dynamics,planning,training}.md), code
src/paradigms_*.rs (34/34 tests). Keep: HDC/VSA binding (100% vs 22.9%
float @512B), Titans surprise-gated memory (4.5x unseen-key MSE vs KV
buffer; absolute surprise floor required; not verbatim), verifier
best-of-k hybrid (91.8% vs 35% single), Bayesian routing (0.812 vs
0.765 point), EFE active inference (beta by horizon), latent MCTS with
replanning, predictive coding (online precision), EBM reranking (not
abstention), dt-aware SSM/ODE, sparse activation, MoD behind difficulty
signal, synthetic data gated on generator fidelity, consistency
self-training (+0.6pt), diffusion head for infill/constraints only,
Koopman on smooth latents only, Hebbian/STDP label-free online, ES only
without surrogate. Lose: curriculum ordering (identical to shuffled),
echo-state reservoir (random features win), modern Hopfield hard recall
(argmax wins). None replaces Chimera/CE; conductor/memory/routing/
planning/training surfaces around the core.
