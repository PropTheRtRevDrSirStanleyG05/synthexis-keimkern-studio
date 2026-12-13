# Path to 50–100 GB: all ideas implemented/measured

Stanley, 2026-12-12: "Do it all" + G128 (separate agent). Constraints:
min 3 bpw non-native, native binary/ternary seeded at native bpw,
library kept (no distill-delete; cold archive allowed), multiple
companies retained. Baseline stacked ledger: 117 models (113 + 4
native), 261.4 GB raw / 237.9 GB v3-entropy / ~195 GB if
attention-strip worked free.

## Ranked pitch table (measured)

| Lever | GB saved | Quality risk | Effort | Evidence |
|---|---:|---|---|---|
| Hot/cold tiering (100 / 50 hot) | hot 99.9 / 49.6 | none (latency only) | done | planner over enumeration; total kept 373.6 GB incl. pruned cold |
| Product VQ d4 K4096 @3bpw | quality lever, ~0 GB | unknown until PPL | done (module) | cos 0.984 emb / 0.980 MLP vs seed3 0.915, scalar4 band |
| Conductor EMA rank-128 attn-strip | 11.5% net (~28 GB) | high: PPL 201 vs 23.5 | spike done | mixing = active ingredient; needs trained low-rank + e2e |
| Layer drop middle-6/30 | 15.8% blocks (~35 GB) | high: PPL 47 vs 23.5 | policy done | middle-contiguous only sane blind policy |
| AWQ3 + LoRA recovery | to 234 GB tier | degraded PPL 235 | done | calibration ≠ usable 3-bit at 135M/128 tok |
| MoE expert subset keep-50% | 5.2–5.9 | unmeasured (no router stats) | selector done | only 7/265 PASS are MoE |
| Fork XOR delta vs flagship | 3.8 | none | planner done | only 11 same-geometry siblings qualify |
| Vocab prune to 1/3 | ~17 | severe coverage loss | accounting done | niche: embedding-dominated only |
| Context entropy > v3 | ~1 (238→237) | none | coder done | candidate near-uniform; close v3 gap = 238→232 |
| Structured prune MLP20% | 11.8% params | destroys (PPL 258–270) | done | needs recovery FT |
| Shared/canonical embeddings | 0 exact; ≤10 unusable | fatal (PPL 10^15) | store done | dead |
| Coefficient prediction | 0 | — | prototype done | measured dead end, residual entropy ≥ marginal |
| GPTQ3 | — | catastrophe at 128 tok | done | rank-aware damping required; retry ≥128×2048 tok |
| Seed3 + LoRA recovery | — | garbage (53,983) | done | 217× better, still unusable |

Own prototype (parent, SmolLM2-135M 6bpw recon, PPL base 34.0 on its
paragraph): even-stride layer-drop 3/6/10/15 of 30 → PPL
126.9/534/35,097/189,823 — confirms middle-contiguous superiority
(child stream: drop-6 middle = 47.1). Vocab-mask PPL is invalid
(renormalization artifact) — child stream's coverage accounting is
the correct metric. GPTQ arm timed out under host load; child
stream's calibration results supersede it.

## Path to 100 GB

- **Hot-set (quality-preserving):** 99.9 GB hot / 273.7 GB cold,
  56 models, 27 families, 6/10 flagships, 4/4 native. This is the
  only honest 100 GB today.
- **Total-size (degraded):** entropy 237.9 → fork deltas 234.1 →
  conductor attn-strip −11.5% ≈207 → middle layer-drop −15.8% of
  blocks ≈175 → MoE subset −5.5 ≈170 → vocab niche −5 ≈165 GB at
  PPL roughly 2–8× original on small models. Still not 100.
- **Total-size (research):** PQ@3bpw proving PPL-usable makes 3 bpw
  a teaching tier (no GB change, huge quality change); usable
  sub-3bpw would need PQ+AWQ+recovery compounding — unproven.

## Path to 50 GB

- **Hot-set:** 49.6 GB hot / 324.0 GB cold, 43 models, 26 families,
  2/10 flagships (Ornith+Gemma), 4/4 native.
- **Total-size:** not reachable under constraints (min 3 bpw,
  library kept, multi-company). 50 GB total at 3 bpw = 133B params
  vs current ~700B kept — that is deleting ~80% of knowledge or
  ~0.57 bpw, below the rejected 1 bpw. Quoting 50 GB total =
  proposing deletion; 50 GB hot is the honest version.

## Quality tiers

A: native ternary/binary (lossless at native bpw, uncaveated).
B: frontier seed-3bpw (fidelity-gated; big models may tolerate).
C: niche/edge archive tier. Cold: same bytes, latency only.
Degraded-composed tier (strip+drop+subset): ~165 GB, PPL 2–8×.

## Commits (local, nothing pushed)

- `d72203d` tiering/delta/functional-merge/coeff-predictor
- `d067c70` conductor spike/layer-drop/MoE policies (7/7 tests)
- `6fb570c` shared-vocab/VQ/context-entropy (4/4 tests)
- `28b1cc7` calibration/recovery/pruning (7/7 tests)
- this doc: synthesis

lib.rs wiring deferred across streams (parallel-owned files);
modules are standalone-tested.
