# G128 grouped weights in seedify

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Question (Stanley, 2026-12-12): can seeding do G128 grouped weights —
one scale per 128 weights instead of per 16-weight block?

Answer: **yes, and it wins quality-per-bit at fixed 3.0 bpw.**
Implemented in `src/seedify_g128.rs` (standalone, tests 3/3;
lib.rs/CLI wiring deferred while parallel rounds edit those files,
same pattern as `seedify_frontier.rs`). Harness:
`examples/g128_sweep.rs`.

## Why it should work

v2 quality preset spends 8 scale bits per 16-weight block =
0.5 bpw of the 3.0 bpw budget on scales alone. A G128 group with an
f16 scale costs 16/128 = **0.125 bpw**, freeing 0.375 bpw to
reinvest in basis dimension k and candidate search depth. The risk
is coefficient quantization: blocks in a group share one scale set
by the largest alpha in the group, so quiet blocks lose precision.
Measured: that cost is small — G128 at baseline k8/cand256
(2.625 bpw) already matches baseline cosine at 3.0 bpw.

Codec: per group, phase 1 finds each block's top-4 candidates +
least-squares alpha; group scale from the largest best-candidate
alpha; phase 2 re-picks each block's candidate by exact MSE under
the shared scale with integer coordinate descent. Optional
zero-point = per-group mean (f16), subtracted before seeding.
Streams (candidate/coeff/scale) are separable for v3-style entropy
coding; effective bpw below is the order-0 entropy estimate of
those streams.

## Sampled sweep (SmolLM2-135M Q8_0 source, SHA matches library manifest)

8,347,648 sampled weights (embedding slice + layers 0/15/29
ffn_gate/ffn_down/attn_q/attn_output), all configs 48 bits/block
= 3.0 bpw nominal unless noted. Host under heavy parallel load;
seconds are contended, not performance numbers.

| Config | Group | k | Cand | Nominal bpw | Entropy bpw est | Cosine | MSE |
|---|---|---|---|---|---|---|---|
| base3 (v2 quality) | 16 | 8 | 256 | 3.000 | 2.703 | 0.9103 | 0.00560 |
| g32 | 32 | 8 | 256 | 3.000 | 2.741 | 0.9116 | 0.00552 |
| g64 | 64 | 9 | 256 | 3.000 | 2.714 | 0.9285 | 0.00450 |
| **g128** | **128** | **9** | **1024** | **3.000** | **2.644** | **0.9373** | **0.00396** |
| g128k8 (isolate) | 128 | 8 | 256 | 2.625 | 2.345 | 0.9119 | 0.00550 |
| g128zp (+zero-point) | 128 | 9 | 256 | 3.000 | 2.646 | 0.9285 | 0.00450 |

Reading:

- **Scale sharing is nearly free.** g128k8 at 2.625 bpw (0.375 bpw
  cheaper) matches base3 cosine (0.9119 vs 0.9103). The per-block
  scale was mostly wasted bits.
- **Reinvestment pays.** g128 (k9 + 1024 candidates) reaches cosine
  0.9373 at the same 3.0 bpw nominal and *lower* entropy-coded
  size (2.644 vs 2.703 bpw est) — better on both axes. MSE down
  29% vs baseline.
- **Zero-point does not pay at G128.** Spending the saved bits on
  a group mean (g128zp, candidates back to 256) gives 0.9285,
  same as g64; candidate depth beats mean removal. Weight means
  per 128 are already small and the trit basis is near zero-mean.
- g256 / g128-log-scale (2048 candidates) timed out under parallel
  load on the full sample; deeper search gains were already
  flattening in the fidelity round, and seedify cost doubles per
  candidate doubling. Not claimed.

Context: fidelity round's quality_3bpw_v2 (k10/coeff3/cand1024,
per-block scale) measured cosine 0.940 on sampled blocks. G128 at
0.9373 on this sample is in that class with a simpler change, and
the two compose (grouped scale + coeff3/k10 geometry is the
obvious next preset to test).

## Full-model PPL / generation

Full SmolLM2-135M encode (134,479,872 coded weights, norms raw),
PPL on a fixed 110-token held-out paragraph, greedy generation on
"What is the capital of France?" (ChatML). Original Q8_0 weights:
PPL 31.57, generation correct ("The capital of France is Paris…").

| Config | Cosine (all) | Entropy bpw est | PPL | Generation |
|---|---|---|---|---|
| base3 | 0.9106 | 2.694 | 720,718 | garbage |
| **g128** | **0.9375** | **2.640** | **87,051** | garbage (dots) |

G128 is 8.3× better PPL than baseline at equal nominal bpw and
lower entropy-coded size — but at 135M scale both remain far below
the generation floor, consistent with the frontier finding that
seed 3 bpw is an archive tier for small models. G128 narrows the
gap; it does not close it. Where it matters most is larger models
closer to the 3-bit tolerance threshold, and as a composition with
fidelity geometry (k10/coeff3) and calibration.

Encode time under heavy parallel load (load avg 12–24 on 4 cores):
base3 636 s, g128 1,431 s for the full model — candidate depth is
the cost; GPU seedify or the k9/cand256 variant removes it.

## Compatibility / integration

- New format option only. Existing v2 `.keimseed` files unchanged,
  readable by the existing path; grouped blobs decode given their
  `GroupedConfig` (group/scale_bits/zero_point in header when wired
  into the file format).
- Preset: `GroupedConfig::quality_3bpw_g128()`.
- Wiring TODO (after parallel rounds settle): `pub mod
  seedify_g128;` in lib.rs, keimseed `--group 128` flag, header
  fields, GPU seedify kernel group-scale variant (screening is
  unchanged; only quantization scale source changes).
- Seedify cost: candidate depth 256→1024 quadruples screening
  work on CPU; GPU seedify makes this cheap. k9/cand256 G128
  (2.875 bpw, untested) is the CPU-cheap variant to measure.
