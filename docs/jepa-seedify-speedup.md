# Can JEPA speed up seedification? Measured verdict: no

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley question (2026-12-12): JEPA-style learned predictor /
latent embedding / energy ranking to shortcut candidate screening
(256–1024 candidates/block, 1.3–2.2M w/s CPU)?

## Why it can't win, structurally

Screening energy is an **exact quadratic form** in the block:
`E_c(w) = w^T P_c w` (verified numerically, max err 2.6e-7).
Any learned scorer approximates a known operator. That operator's
spectrum is flat — singular values for k10/cand1024:
80, 9.6, 9.1, 8.5, 7.4, ... — because candidate subspaces are
hash-random ternary sets with no semantic structure to amortize.
A JEPA embedding scorer (encoder + candidate embeddings) has the
same inference shape and cost class as the optimal low-rank
factorization of this operator, so the SVD spike below bounds it.

Screening is also already cheap per candidate (k·block = 160 MAC)
and SIMD-batched with basis sharing; the exact finish (top-4 LS +
coordinate descent, ~3.6k MAC) is ~2% of screening at cand1024.

## Measured (12k real blocks, SmolLM2-135M tensors, exact LS energy)

k10/cand1024, full screen cos-proxy 0.9858, 163,840 MAC/block.
Cos-proxy = sqrt(mean exact projection-energy fraction), before
coefficient quantization; deltas are what matter.

| Method | MAC/block | MAC speedup | Δcos | top4 recall |
|---|---:|---:|---:|---:|
| subset 64 candidates | 10,240 | 16.0x | -0.0238 | 0.062 |
| subset 16 | 2,560 | 64.0x | -0.0497 | 0.018 |
| hierarchical m8 S64 | 92,160 | 1.78x | -0.0137 | 0.155 |
| hierarchical m4 S64 | 51,200 | 3.20x | -0.0188 | 0.100 |
| low-rank quad r32 S32 | 42,376 | 3.87x | -0.0100 | 0.220 |
| low-rank quad r16 S32 | 23,816 | 6.88x | -0.0150 | 0.131 |
| low-rank quad r8 S32 | 14,536 | 11.27x | -0.0199 | 0.090 |
| low-rank quad r4 S32 | 9,896 | 16.56x | -0.0250 | 0.062 |
| prev-block top32 reuse | 5,120 | 32.0x | -0.0358 | 0.033 |
| random32 control | 5,120 | 32.0x | -0.0354 | 0.031 |

k8/cand256 shows the same ordering (full 0.9486; low-rank r32 S32
-0.0044 at 1.95x; subset64 -0.0249 at 4x).

**The killer comparison:** at equal MACs, screening a plain
candidate subset matches or beats every predictor. Low-rank r4 S32
(9,896 MAC, -0.0250) vs subset64 (10,240 MAC, -0.0238). The
predictor spends its budget scoring all 1024 candidates
approximately; brute force spends it scoring 64 exactly.
Block-cache reuse is exactly random (neighboring blocks share no
candidate structure; pooled block covariance spectrum is flat).

Factorized candidate space (per-slot basis pools, separable
screening, 320 MAC at k10/P2/3bpw) collapses quality: cos-proxy
0.846 vs 0.986 — candidate diversity is the quality.

## What actually speeds seedification

1. **Fewer candidates, bits reinvested** in k/coeff/G128 — the
   quality-per-MAC frontier is candidate count, already the
   preset design space (cand256 in top-5 pipeline).
2. **GPU screening** (implemented, ~1–3 min/35B estimated on
   RTX 3070): screening is embarrassingly parallel; a predictor
   would add a sequential dependency for negative gain.
3. **CPU SIMD/batching** (done: 2.0–2.2M w/s contended).

JEPA belongs in core training (latent prediction, energy
routing), where the target is genuinely unknown structure — not
in seedify screening, where the "target" is an exact quadratic
form over hash-random candidates.

## Spike code

`src/seedify_predict.rs`: low-rank quadratic predictor +
shortlist + MAC accounting, standalone tests
(`rustc --test src/seedify_predict.rs`). Deliberately NOT wired
into the production seedify path; format/decoder unaffected
(predictor would only change encode choices, determinism pinned
by predictor version if ever used).
