# Seedify fidelity: can 3 bpw generate?

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley decision 2026-12-12: improve 3 bpw fidelity first (deeper seed
search) before accepting tier splits. Context: library 3 bpw copy of
SmolLM2-135M (cosine 0.9146) generates garbage; 6 bpw (cosine 0.9953)
generates exactly (teacher round). Metric here is generation quality
(greedy, 8 fixed prompts, native teacher runner), not cosine alone.
Original weights: "The capital of France is Paris.", "17 + 25 = 42."

## What was tested

Sampled-block sweep (SmolLM2-135M real tensors, exact basis replica):
deeper seed search, block/k geometry, coefficient bits, scale
granularity, integer coordinate-descent refinement, sparse residual
correction, error feedback, per-tensor-class sensitivity. Winners were
then run full-model through `examples/seed_fidelity.rs`.

Sampled results (cosine, ~3 bpw unless noted):

| Config | bpw | Cosine |
|---|---|---|
| Current quality_3bpw (block16/k8/cand256/coeff4) | 3.00 | 0.9145 |
| Deeper search cand4096 | 3.25 | 0.9356 |
| block16/k12/cand16/coeff3 | 3.00 | 0.9208 |
| block16/k10/cand1024/coeff3 | 3.00 | 0.9364 |
| + coordinate descent | 3.00 | 0.9404 |
| block32/k20/cand256/coeff4 | 3.00 | 0.9127 |
| block64/k44/cand256/coeff4 | 3.00 | 0.9023 |
| block8/k4/cand16/coeff3 | 3.00 | 0.9026 |
| Sparse 1-weight correction variants | 2.81–3.25 | 0.879–0.932 |
| Error feedback 0.5 / 1.0 | 3.00 | 0.895 / 0.837 (rejected) |

Per-class cosine is uniform (embed/attn/mlp, early/late layers all
0.911–0.915 base, 0.937–0.941 v2): sensitivity allocation by tensor
class buys no cosine. (Generation sensitivity differs by class —
frontier round: MLP > embedding > attention — but at 3 bpw every
class is below floor, so reallocation cannot rescue the total.)

## Full-model generation results (SmolLM2-135M, 134.5M weights)

| Preset | Config | bpw | Cosine | Seedify s* | Generation |
|---|---|---|---|---|---|
| quality_3bpw | b16/k8/c256/cf4 | 3.00 | 0.9146 | — | garbage (teacher round) |
| quality_3bpw_v2 | b16/k10/c1024/cf3+coord | 3.00 | 0.9405 | 822 | garbage ("the the family that…") |
| quality_35bpw | b16/k10/c256/cf4+coord | 3.50 | 0.9460 | 371 | garbage (punctuation loops) |
| quality_4bpw (k8/cf6) | b16/k8/c256/cf6+coord | 4.00 | 0.9184 | 412 | garbage |
| quality_4bpw (k12/cf4) | b16/k12/c256/cf4+coord | 4.00 | 0.9691 | 484 | repetitive ("together-together…") |
| quality_45bpw | b16/k14/c256/cf4+coord | 4.50 | 0.9846 | 617 | English, incoherent, wrong |
| quality_5bpw | b8/k6/c256/cf4+coord | 5.00 | 0.9851 | 492 | broken (empty/loop outputs) |
| quality_55bpw | b8/k7/c256/cf4+coord | 5.50 nominal, 6.00 file* | 0.9930 | 512 | near-usable: Paris correct, photosynthesis/Romeo/colors coherent, arithmetic wrong (40), Rust broken |
| quality_6bpw | b8/k8/c256/cf4 | 6.00 | 0.9953 | — | exact (teacher round) |

*Seedify seconds under heavy parallel-round contention (load 5–12 on
4 cores); relative cost only. v2's cand1024 screening is ~2–5x the
seedify compute of cand256 presets — a real library-wide cost.

Key lessons:
- Basis dimension beats coefficient precision: k12/cf4 (0.969) crushes
  k8/cf6 (0.918) at identical 4 bpw. quality_4bpw now uses k12/cf4.
- Deeper seed search helps cosine (+0.021 at cand4096 sampled) but
  candidate-index bits raise bpw; paying for search with coeff3 +
  wider k (v2) is the best 3.00 bpw point found: 0.9405 full-model.
- Coordinate descent is a free +0.004 cosine; now in all quality
  presets (`coord_descent` flag, format unchanged).
- Cosine 0.94–0.985 still does not generate usefully at 135M scale.
  Generation floor is far above reconstruction-metric intuition.

## Verdict / tier policy

3 bpw seed-basis storage cannot be made generation-usable at small
scale with search/geometry/refinement tricks; the best 3.00 bpw
config (quality_3bpw_v2, cosine 0.9405) still generates garbage.
Minimum usable bpw is above 5.0 (cosine 0.9851, broken); the
b8/k7 config (5.50 nominal bits, cosine 0.9930) is near-usable and
6 bpw (b8/k8, cosine 0.9953) is exact. *Format v2 byte-aligns each
block, so 44-bit blocks occupy 6 bytes = 6.00 file bpw; bit-stream
packing (v3 entropy layer) is required to actually realize 5.50. This matches the
frontier round: scalar 4-bit entropy-coded (3.24 eff. bpw, PPL 28.7)
is the usable tier, seed 3 bpw is archive/storage tier.

Recommended policy: library bulk at quality_3bpw_v2 + v3 entropy
(archive, best 3 bpw reconstruction); teachers/flagships additionally
at quality_6bpw seed (exact) or entropy-coded scalar 4-bit (usable,
3.24 eff. bpw); do not teach from 3 bpw reconstructions. Larger
models may tolerate lower bpw (Q3 GGUF works at 7B class) — retest
floor per scale class before applying 135M conclusions library-wide.
Calibration (GPTQ/AWQ-style, activation-aware) remains the open lever
that could move the floor; not implemented here.
