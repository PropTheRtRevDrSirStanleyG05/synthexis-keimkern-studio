# Seeded-model mixing spike: does mixing increase intelligence?

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley question (2026-12-12): whether seeded models mix together to
increase intelligence, running in 8 GB via budget selection, MLP-only
experts, Chimera conductor, adapters. Script:
`examples/mixing_spike.py` (numpy, memmap-lazy weights).

## Setup (available scale)

- Host A: SmolLM2-135M, 6 bpw keimseed export (generation-usable tier).
- Expert B: SmolLM-135M, 3 bpw library keimseed export.
- Same family/dims: hidden 576, 30 layers, vocab 49152. This is the
  easiest possible mixing case; cross-family is strictly harder
  (prior basis cosine 0.0016, ridge held-out 0.20–0.38).
- Per layer, B's MLP is bridged into A's residual stream by ridge
  basis adapters: in-map A_xn→B_xn and reverse out-map, fitted on
  paired activations (384 train tokens, disjoint held-out prose/code).
  B is not trained to imitate A's delta.
- Host attention retained in the primary comparison to isolate mixing
  (stripped+EMA-conductor was measured separately: PPL 179 vs 23.5,
  `docs/conductor-layerdrop-moe.md`).
- Working-set accounting at seed rates: MLP expert 29.9 MB,
  embed/head 10.6 MB, attention 10.0 MB, adapters 7.5 MB.
  Single expert 50.4 MB; mixed 87.8 MB. Both ≪ 8 GB budget — memory
  is not the constraint at this scale; adapter quality is.

## Results (held-out, seq 64)

| Variant | Prose PPL | Code PPL | Working set |
|---|---:|---:|---:|
| A alone (single best expert) | 20.72 | 9.11 | 50.4 MB |
| B alone | 5,932,807 | 88,046,699 | 50.4 MB |
| Fused α=0.25 | 273,459,974 | 2,497,543,407 | 87.8 MB |
| Fused α=0.02 (prose chunk 1) | 27.35 | — | 87.8 MB |
| Fused α=0.05 / 0.1 (prose chunk 1) | 38,988 / 14,824,585 | — | 87.8 MB |
| Routed alternate layers (prose chunk 1) | 1.8×10¹⁰ | — | 87.8 MB |
| Core alone, MLP zeroed (prose chunk 1) | 1.8×10⁹ | — | 20.6 MB |
| A alone (prose/code chunk 1) | 7.95 | 2.76 | 50.4 MB |
| Fused+norm-match α=0.1 (prose chunk 1) | 13.90 | — | 87.8 MB |
| Fused+norm-match α=0.25 (prose/code chunk 1) | 3,831 | 4,194 | 87.8 MB |
| Fused+norm-match α=0.5 (prose chunk 1) | 1,393,371 | — | 87.8 MB |

Diagnostics: adapter in-map train cosine 0.999 (384 tokens vs 576
dims — overfit), held-out cosine only 0.32–0.44 by layer; bridged B
delta norm 7–17× A's delta norm. Errors compound through 30 layers:
even α=0.02 degrades, α≥0.05 is catastrophic.

## Honest verdict

**No — mixing did not increase intelligence at this scale/tier; it
destroyed it.** Three stacked causes, in order:

1. **Expert tier:** B at 3 bpw is itself generation-garbage
   (PPL ~10⁷). Mixing a garbage expert into a usable host cannot
   help. This confounds the test: the library's current small-model
   tier is archive-grade, not expert-grade.
2. **Adapter data:** 384 fit tokens for 576×576 maps overfits
   (train cos 0.999, held-out 0.32–0.44). Ridge bridging needs
   orders of magnitude more paired tokens and/or low-rank structure
   trained end-to-end, not closed-form per-layer fits.
3. **Norm blowup:** bridged deltas are 7–17× host scale; without
   FiLM norm matching the residual stream diverges layer by layer.
   Norm matching helps enormously (α=0.25: PPL 3,831 vs 2.7×10⁸)
   but still loses to A alone (7.95) by ~480× — necessary, not
   sufficient.

What this does **not** prove: that mixing cannot work with
generation-usable experts (≥6 bpw small / flagship-class at 3 bpw),
massive paired-activation training, norm matching, and
distillation-with-conductor end-to-end training. Those are exactly
the unproven requirements. Equal-bytes note: mixed used 87.8 MB vs
50.4 MB single and still lost by orders of magnitude, so the
equal-bytes comparison is not close at this tier.

## Scaling path to the flagship list

1. Experts must be generation-usable first (fidelity gate): flagship
   27–35B models may tolerate 3 bpw where 135M does not; verify per
   model before mixing.
2. Adapter training as a real training run: millions of paired
   tokens, low-rank α/U/V adapters + FiLM norm matching, end-to-end
   distillation loss through the conductor (not per-layer ridge).
3. Start same-family flagship pairs, α small with learned gates;
   route whole backbones (already working, `src/combined.rs`) until
   a trained-adapter spike beats single-best at equal bytes.
4. Budget: even flagship MLP experts + adapters fit the 8 GB
   working-set accounting by selection; compute/adapter quality bind,
   not memory.

GUI: `combined_panel` in `src/combined.rs` shows budget slider,
selected backbone/layers, working set, and this verdict; wiring into
the main app awaits `pub mod combined;` (parallel lib.rs edits).
Exact-match generation checks were dropped under host OOM/load;
PPL/loss is the reported metric.
