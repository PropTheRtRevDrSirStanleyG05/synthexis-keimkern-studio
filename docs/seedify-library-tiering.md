# Library tiering: delta-vs-flagship, functional merging, hot/cold

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Plan: 113 frontier-scenario models + 4 native = 117 entries, 261.4 GB raw
(3bpw seed; native at native bpw), 237.9 GB entropy-coded (v3 x0.910).
Library is KEPT: nothing below deletes anything. "Pruned generic" (59
models, 139.4 GB entropy-coded) means functionally covered by a frontier
expert and archived cold, not deleted. Tools: `tools/seedify_library_plan.py`
(emits `docs/seedify-library-plan.json`), `src/library_tiering.rs`
(standalone, 3/3 tests), `tools/coeff_predictor.py`.

## Ranked GB table (all lossless unless noted)

| Lever | GB effect | Running total | Gate |
|---|---:|---:|---|
| Raw plan (113+4) | — | 261.4 | — |
| v3 entropy coding x0.910 | −23.5 | 237.9 | none, measured |
| Fork XOR deltas (11 siblings, below) | −3.8 | **234.1** | verify tensor geometry at seedify |
| Retrained-gen deltas 0.92–0.99 | −0.1 gross | not applied | measured: not worth complexity |
| Cross-model coefficient predictor | **0** | 234.1 | measured dead end (below) |
| Attention-strip (other stream) | ~−39 | ~195 | conductor + adapters proven; capability change |
| Hot/cold split @100 GB hot | hot 99.9 / cold 273.7* | 373.6 total kept | cold storage exists |
| Hot/cold split @50 GB hot | hot 49.6 / cold 324.0* | 373.6 total kept | cold storage exists |

\* Cold includes the 59 pruned generics (139.4 GB). Total kept =
234.1 (plan after delta) + 139.4 (pruned generics archived) = 373.6 GB.
**50–100 GB is a HOT-set size, never a total-library size, while the
library is kept.** Anyone quoting 50 GB total is proposing deletion.

## 1. Delta-vs-family-flagship, full keep list

Key constraint the v3 doc implied but never stated library-wide: XOR delta
needs **same tensor geometry**. Most siblings are different sizes than
their flagship (e.g. RWKV 7.2B/2.9B/1.5B, LFM 8B/3B/2B), so no delta is
possible at any correlation. Only same-geometry fine-tune groups qualify,
at the measured true-fork factor 0.84 (on entropy-coded size):

| Sibling(s) | Delta base | Saved GB |
|---|---|---:|
| TxGemma 9B | ShieldGemma 9B | 0.51 |
| Dolphin-3.0, Stheno, Llama Guard 3 (8B) | OpenBioLLM-8B | 1.31 |
| SaulLM-7B, Mathstral 7B | BioMistral-7B | 0.79 |
| Nemotron Safety Guard 8B | Nemotron-H 8B | 0.44 |
| MedGemma 1.5 4B | ShieldGemma 2 4B | 0.24 |
| StableZephyr-3B, StableCode-3B | StableLM-3B | 0.33 |
| TxGemma 2B | Gemma 2 2B | 0.14 |
| **Total** | | **3.75** |

Note the Llama-8B group: the base model itself was pruned as generic, so
one fork (OpenBioLLM) becomes the delta base — delta bases need not be
flagships, just same-geometry survivors. Falcon-Mamba→Falcon-H1 is the
only retrained/arch-mismatch candidate (0.95, −0.12 GB): not recommended,
shapes likely differ anyway. Verdict: delta is a rounding error library-
wide (−1.6%); do it opportunistically at seedify time, plan nothing on it.

## 2. Functional merging via distillation, originals cold

Design: each role cluster gets ONE hot expert (already in the plan);
cluster originals move to cold archive and serve as distillation teachers
on demand (restore → generate role-prompt outputs → distill into expert/
adapter → re-archive). Acceptance gate before an original leaves hot:
expert matches original on a held-out role probe within agreed margin.
Merging saves HOT bytes only; archive bytes are unchanged by design.

| Hot expert(s) | Covers (pruned generics) | Originals cold GB |
|---|---|---:|
| Ornith-35B-A3B + Bonsai 2.5 27B heretic | coding-agent | 15.8 |
| Qwen3.5-35B-A3B + Maple-Preview | general/reasoning | 86.4 |
| Gemma 4 26B-A4B | multimodal | 37.0 |
| LFM2.5-24B-A2B + MiniCPM5-15B | tool/agent | 17.0 |

(Clusters overlap by role; unique pruned total is 139.4 GB.)
Cold classification: **must-keep** = heretic/abliterated (may vanish
upstream), unknown source, native form. **Re-downloadable-source** = known
official repo — the source can be re-fetched, but the seedified form is
still archived (re-seedifying costs CPU-hours). At hot-100: cold must-keep
28.5 GB + re-downloadable 109.5 GB within plan, plus 139.4 GB pruned.

## 3. Tiered storage: 100 GB and 50 GB hot sets

Phased fill (`tier()` / planner): native four first, frontier ceiling-first
to 70% of budget, then niche/edge by value density, family cap 3
(multiple companies retained: 27 families @100, 26 @50).
Frontier-10 + native alone is ~99 GB entropy-coded, so a 100 GB hot set
cannot hold all flagships AND niche breadth — the planner trades the
lowest-priority flagships (Granite-30B, Nemotron-30B, Phi-4, RWKV-13.3B at 100;
also Qwen3.5-35B, GLM, LFM-24B, MiniCPM-15B at 50, leaving Ornith+Gemma) for 40+ niche/edge
models. That trade is explicit in the manifest, not hidden.

| | Hot 100 | Hot 50 |
|---|---|---|
| Hot models / families | 56 / 27 | 43 / 26 |
| Hot GB (entropy+delta) | 99.9 | 49.6 |
| Cold GB (plan only) | 134.3 | 184.6 |
| Cold GB (library kept, +pruned) | 273.7 | 324.0 |
| Native-quality models hot | 4/4 | 4/4 |
| Frontier flagships hot | 6/10 | 2/10 |

Quality tiers: **A** native four (native bpw, native quality — the only
hot models with no fidelity caveat); **B** frontier 3bpw seeds (ceiling
tier, generation fidelity at 3bpw still gated by the fidelity round);
**C** niche/edge 3bpw seeds (conductor-expert/archive tier); **Cold** =
identical bytes, restore latency only, no quality difference. Hot/cold is
a latency decision, never a quality decision.

## 4. Cross-model coefficient prediction: measured dead end

Ridge predictor (source coefficients + scale + candidate-match → target
coefficients), held-out, on real library payloads (`tools/coeff_predictor.py`):

| Pair | Coeff corr | Ridge resid entropy | Marginal entropy |
|---|---:|---:|---:|
| SmolLM→SmolLM2 135M | 0.000 | 3.813 | 3.813 |
| SmolLM→SmolLM2 360M | −0.000 | 3.813 | 3.813 |
| LFM2→LFM2.5 350M | 0.004 | 3.814 | 3.814 |
| LFM2→LFM2-VL (fork) | 0.335 | 3.861 | 3.814 |
| LFM2.5→LFM2.5-VL (fork) | 0.162 | 3.887 | 3.814 |

Retrained generations: prediction gain exactly zero. True forks: ridge
cuts MSE 11% yet residual entropy is *worse* than marginal — residual
storage loses to plain entropy coding. The only exploitable structure is
candidate-match conditioning (copy-residual H 2.42 on candidate-same
blocks), which v3 XOR delta already captures. **Do not build a predictor.**
