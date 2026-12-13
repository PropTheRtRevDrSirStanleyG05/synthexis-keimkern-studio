# Product-VQ whole-model PPL: decisive measurement

Question (Stanley, 2026-12-12): PQ d=4 K=4096 @3 bpw reached embedding
cosine 0.984 — scalar4 band — in `seedify-shared-vocab-vq.md`. Does
that survive whole-model PPL, i.e. does 3 bpw stop being archive-tier?

**Answer: no. Cosine lied again.** Whole-model PQ at 3 bpw generates
garbage at 135M scale, worse than scalar3, despite cosine 0.9835.

## Method

SmolLM2-135M, source = 6 bpw keimseed teacher export (generation-exact
vs original; original prose PPL on this text 22.4). Every 2D tensor
quantized, 1D norms raw. Numpy Llama forward, byte-BPE tokenizer from
the teacher sidecar. PPL on fixed prose (126 tokens) + code (93
tokens); greedy generation, 3 prompts × 8 tokens. Script:
`examples/pq_ppl.py`. Host heavily contended (load 5–22 on 4 cores,
one VM restart mid-run); wall times are contended, CPU rates labeled.

PQ variants: subvectors along rows, d=4, K=4096 (12 bits / 4 weights
= 3.0 bpw nominal), per-tensor RMS scale, codebook k-means trained
(300k sampled subvectors shared / 150k per layer, 12 Lloyd iters,
exact KD-tree assignment). Entropy bpw = measured index entropy / 4
+ codebook bytes amortized.

## Results (SmolLM2-135M)

| Method | Eff. bpw | Cos | Prose PPL | Code PPL | Generation |
|---|---:|---:|---:|---:|---|
| Original (6bpw export) | 6.0 | ~0.995 | **22.4** | **2.58** | coherent |
| Scalar4 g64 | 3.64* | — | 58.3 | 4.84 | coherent-ish |
| Scalar3 g64 | 2.47* | — | 1,013 | 457 | garbage |
| **PQ shared codebook** | **2.968** | **0.9835** | **6,012** | **41,082** | garbage |
| PQ per-layer codebooks | 3.037 | 0.9841 | 13,651 | 5,135 | garbage |
| Seed3 v2 (prior, diff. text) | 2.73 coded | 0.9405 | garbage (fidelity doc) | — | garbage |
| G128 seed (prior, diff. text) | 2.64 coded | 0.9375 | 87,051 (g128 doc) | — | garbage |

*Scalar entropy bpw here counts f16 scale per 64 raw (0.25 bpw);
frontier doc entropy-coded scales too and measured 3.24 eff. bpw for
scalar4. Ordering is unaffected.

Generation samples: PQ shared — "The capital of France is solidi
cope, rout: i" / "17 + 25 =warf… Bacillusк meк". Scalar3 — "The
capital of France is, or, or if one exists exists". Scalar4 — "Water
is made of hydrogen and oxygen, the most commonly accepted elements
in" (coherent). Original — coherent.

## Speed (CPU, contended host)

- PQ shared: codebook train 78.5 s, encode 558 s (**0.24 Mw/s**
  wall under load; exact KD-tree assignment), decode gather
  **9.2 Mw/s** contended. Encode is ~5–9× slower than seedify CPU
  (1.3–2.2 Mw/s) even before contention correction; decode is a
  gather, comparable to seed reconstruction.
- Scalar quantize: ~38–44 s wall (3.4 Mw/s) contended.

## Interpretation

PQ's cosine advantage is real but concentrated where cosine is
measured — large-magnitude weights — while PPL is destroyed by
correlated errors in sensitive directions (the same MLP-sensitivity
story as scalar3, frontier doc). A shared codebook + per-tensor RMS
scale also cannot represent per-row/per-group scale variation that
scalar g64 gets from group scales. Per-layer codebooks are worse on prose (13,651 vs 6,012) at +0.07 bpw
codebook overhead (31 × 32 KB) — codebook sharing was not the
failure. PQ encode 0.24–0.41 Mw/s contended, decode gather
9–28 Mw/s contended.

**Verdict: do not implement PQ as a seedify tier.** 3 bpw remains
archive-tier at 135M scale for every method measured (seed, G128,
scalar, PQ). Usable tier remains entropy-coded scalar4 (~3.24 bpw)
or seed 6 bpw exact, per frontier/fidelity docs. PQ could revisit at
flagship scale (7B+ tolerates Q3-class rates) or with
activation-aware codebook training (calibration), but cosine alone
must never again be the gate — whole-model PPL or it didn't happen.

360M: not measured — source download incomplete (487 MB of ~724 MB
BF16) and host contention made a second whole-model sweep
impractical this round; 135M result is decisive for the tier
question at small scale, and frontier doc already showed 360M does
not rescue scalar3 (PPL 421.9).
