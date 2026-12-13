# Conductor adapters, layer dropping, MoE expert subsets

Question: three structural levers to shrink the seedified library
(~262 GB raw / 238 entropy / 195 attention-strip accounting in the
current round; 423 GB for the full 265-model PASS catalog at 3 bpw)
toward 50–100 GB without dropping below 3 bpw. Measured on
SmolLM2-135M (6 bpw keimseed teacher export, numpy-only forward,
seq 128, 6 train / 3 eval chunks of authored plain-English prose,
disjoint; script `examples/conductor_adapter_spike.py`, numbers in
`docs/conductor-layerdrop-moe-report.json`). Small corpus — treat
PPL ratios as directional, not final.

## 1. Conductor adapter spike (stripped attention + ridge bridge)

Per layer, the teacher attention output is replaced by a ridge map
fitted on paired activations. Features: current normed residual
only (`cur`, no token mixing — control), or current + causal EMA
states at decays 0.5/0.9/0.99 (`ema`, a Chimera-style recurrence
conductor). Low-rank variants are SVD truncations of the full map.
Adapters are evaluated free-running through the whole stack, and
adapter parameters are charged against the attention removed
(26.5M params, 19.7% of the model).

| Config | Adapter params | Net saving vs attn | PPL |
|---|---|---|---|
| Full teacher | — | — | 23.5 |
| Attention stripped, no conductor | 0 | 19.7% of model | 106,165 |
| cur full-rank (no mixing) | 10.0M | 12.3% | 2,946 |
| ema full-rank | 39.8M | **−9.9% (costs more)** | 179 |
| ema rank-192 | 16.6M | 7.4% | 194 |
| ema rank-128 | 11.1M | **11.5%** | 201 |
| ema rank-64 | 5.5M | 15.6% | 1,732 |
| ema rank-32 | 2.8M | 17.7% | 13,669 |

Findings:

- **Token mixing is the active ingredient.** Current-token-only
  adapters recover 36× (106k→2.9k); EMA recurrence features recover
  590× (→179). A conductor without recurrence is not a conductor.
- **Rank ~128 is the cliff edge.** r128 ≈ full-rank quality
  (201 vs 179) at 11.5% net model saving; r64 collapses 8.6×.
  The ridge map's spectrum is flat (train R² 0.98 full, 0.60 at
  r64) — attention output is genuinely high-rank in this basis,
  or 384 fit tokens overfit noise directions. Either way,
  truncation is the wrong way to get low rank; direct low-rank
  training with more data is the follow-up.
- **Still not generation-usable.** PPL 179–201 vs 23.5 is a proof
  that recurrence bridging works directionally, not a shippable
  tier. Closing the remaining 8× needs: far more fit tokens,
  end-to-end fine-tuning of adapters (distribution shift compounds
  through 30 layers), richer conductor state (gated delta /
  multi-scale state matrix instead of 3 EMAs), and probably
  keeping 1-in-N real attention layers as anchors.
- Library scale if it worked at r128 quality: 11.5% ≈ 30 GB of
  262 GB, 49 GB of 423 GB — real, but not by itself a path to
  50–100 GB, and not claimable at current PPL.

## 2. Layer dropping

Whole-layer removal, same eval. Layer = 3.54M params (attn+MLP).

| Policy | Layers dropped | Params removed | PPL |
|---|---|---|---|
| middle-2 | 14–15 | 5.3% | 31.9 |
| middle-4 | 13–16 | 10.5% | 43.5 |
| middle-6 | 12–17 | 15.8% | 47.1 |
| middle-10 | 10–19 | 26.3% | 264.5 |
| even-6 | stride | 15.8% | 190.5 |
| even-10 | stride (9 layers) | 23.7% | 1,529.7 |
| last-4 | 26–29 | 10.5% | 4,752.7 |
| first-2 | 0–1 | 5.3% | 1,236,317 |

- **Middle-contiguous is the only sane blind policy.** At equal
  bytes it beats even-stride 4× (47 vs 191 at 6 layers). First
  layers are catastrophic, last layers nearly so — edges carry
  embedding/readout alignment.
- Middle-6 removes 15.8% of params for 2.0× PPL; middle-2 removes
  5.3% for 1.36×. At 135M scale that is degraded-but-coherent
  territory, far gentler than attention stripping. Larger models
  are known to tolerate middle dropping better; unmeasured here.
- Library scale: middle-20%-of-layers ≈ 15.8% ≈ 41 GB of 262 GB
  (67 GB of 423 GB), *if* applied to every model and *if* quality
  holds at scale — both unproven. Sensitivity-scored selection
  (drop cheapest measured layers, edges protected) should beat
  blind middle; selector implemented, per-layer scores not yet
  measured (needs 30 single-layer evals).
- Dropping and stripping compose sequentially, not additively:
  dropped layers take their attention with them. Accounting in
  `compose_shrink` enforces this.

## 3. MoE expert subset selection

Catalog reality check (enumeration.json, 265 PASS models, 423.2 GB
at 3 bpw): only **7 PASS models are MoE** — the 8 GB rule excludes
the big MoEs. They total 12.36 GB (2.9% of the catalog).

| Model | Total | Active* | Seed GB | Expert pool GB† | Save keep-50% | Save keep-25% |
|---|---|---|---|---|---|---|
| LFM2-8B-A1B | 8.34B | ~1B | 3.13 | 2.75–3.02 | 1.38–1.51 | 2.06–2.26 |
| LFM2.5-8B-A1B | 8.47B | ~1B | 3.18 | 2.80–3.06 | 1.40–1.53 | 2.10–2.30 |
| Granite 3.0 MoE 1B-A400M | 1.33B | 0.4B | 0.50 | 0.35–0.45 | 0.17–0.23 | 0.26–0.34 |
| Granite 3.0 MoE 3B-A800M | 3.30B | 0.8B | 1.24 | 0.94–1.15 | 0.47–0.57 | 0.70–0.86 |
| Granite 3.1 MoE 1B-A400M | 1.33B | 0.4B | 0.50 | 0.35–0.45 | 0.17–0.23 | 0.26–0.34 |
| Granite 3.1 MoE 3B-A800M | 3.30B | 0.8B | 1.24 | 0.94–1.15 | 0.47–0.57 | 0.70–0.86 |
| OLMoE-1B-7B-A1B | 6.90B | ~1B | 2.59 | 2.21–2.48 | 1.11–1.24 | 1.66–1.86 |
| **Library total** | | | **12.36** | | **5.2–5.9 GB** | **7.8–8.8 GB** |

\* Name-derived, approximate. † Bounds: pool ≥ inactive params
(total−active), ≤ total − 0.3·active (shared embed/attn/router
assumption). No router statistics exist in the catalog, so quality
vs keep-fraction is **unmeasured** — the selector takes usage
scores (router mass when available; router-row/expert-norm proxy
otherwise) and reports routing-mass coverage retained, which is
the honest pre-measurement: uniform usage ⇒ coverage = keep
fraction (no free lunch); Zipf usage ⇒ top-half can retain ~88%.

Verdict: expert subsetting is a per-model win (up to ~44% of an
MoE model's seed at keep-50%) but a rounding error library-wide
(≤8.8 GB of 423 GB) under the current PASS rules. It matters if
big MoEs ever enter the library, not before.

## Implemented

`src/shrink_policies.rs` (standalone, `rustc --test` 7/7):
conductor adapter accounting (feature width, per-rank cost,
breakeven rank 307 for SmolLM2 geometry, net strip saving),
layer-drop selectors (middle/even/last/first + sensitivity-greedy
with edge protection, fail-closed) and GB accounting, MoE expert
selector (top-k by usage, coverage, coverage-target k, catalog
pool bounds), and sequential `compose_shrink` so lever savings
never double-count. lib.rs/CLI wiring deferred (parallel rounds).

## Bottom line for 50–100 GB

None of these three levers is a quality-preserving path there
alone at measured quality: conductor r128 nets 11.5% at 8.5× PPL,
middle-drop nets ~16% at 2× PPL, MoE subsets ≤2% of catalog.
Composed optimistically (drop 16% → strip-net 11.5% of remainder
→ MoE ~1.3%): 262 → ~205 GB, 423 → ~331 GB, at degraded quality.
The gap to 50–100 GB still has to come from bpw/entropy tiers,
model-count curation, or a conductor trained properly (more data,
end-to-end, richer state) — this spike shows the recurrence
bridge is real (590× recovery) but nowhere near done.
