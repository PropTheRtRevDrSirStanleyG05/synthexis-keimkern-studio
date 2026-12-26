# Chimera conductor host + LM-loss adapters + JEPA gating (Risk 1 follow-up)

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley (2026-12-12): build the runnable conductor host the Risk1 test
was blocked on (docs/conductor-mixing-risk1.md), stream flagship MLP
experts through it, train bridge/gate adapters on LM loss vs delta
loss, gate layers by JEPA energy, scale adaptation to >=10k tokens,
decisive mixed-vs-single PPL.

## What landed

- `src/conductor_host.rs` (~1460 lines): `SeedStreamer` bounded-chunk
  .keimseed v2 decoder (row-slice decode, MoE expert-slice decode;
  bit-exact vs `reconstruct_seed_tensor`, max|diff| 0 on a SmolLM
  slice), `DimAdapter` (identity-pad + low-rank, B zero-init so an
  untrained conductor is exactly the Risk1 identity bridge),
  `JepaLayerGate` (energy = 1-cos(db_corrected, da), EMA,
  factor = exp(-E/0.5)), safeguarded TTT correction via
  `ttt_bridge::TttBridge`, resident SmolLM2-135M host backbone
  (attention/embedding/tied head), greedy generation, PPL eval,
  delta-loss adaptation, analytic LM-loss gradients
  (`bridge_lm_grad`, `DimAdapter::grad`, Adam) finite-difference
  tested, serde-free byte-level BPE tokenizer.
  Not wired into `lib.rs` (contended by parallel work; one line
  `pub mod conductor_host;` wires it once ttt_bridge/jepa_bridge are
  in). Standalone harness: `examples/conductor_host.rs`
  (`cargo build --release --example conductor_host`; the measured
  runs used standalone rustc with a minimal serde_json stub rlib
  because the workspace quota was full and the working-tree
  seedify.rs was mid-edit by a parallel agent).
- `examples/conductor_host_ppl.py`: mechanism-pair decisive test,
  weights decoded directly from the .keimseed files (numpy unpack,
  bit-exact vs the scratch safetensors export, max|diff| 0),
  per-snapshot checkpoints + results merge (OOM/restart resilient;
  replay/Adam state resets on resume, noted where it happened).
- Tests: 25 self-test assertions (adapter identity both directions,
  adapter/bridge LM grads vs finite differences, JEPA gate
  monotonicity, norm-match RMS, mini-JSON, f16, Adam) + streamer
  bit-exactness + tokenizer roundtrip, all passing. Python backward
  gradcheck: layer-29 U analytic -0.001650 vs FD -0.001751; smaller
  grads (layer-0 V, gate) are below the float32 FD noise floor.

Host backbone choice: SmolLM2-135M 6bpw seed resident (538 MB f32);
experts contribute MLP deltas only. Mixing per host layer l (expert
layer mapped proportionally): delta = (1-a_eff)*da +
a_eff*bridge(norm_match(adapter_out(expert_mlp(norm(adapter_in(xn2)))))),
a_eff = alpha * JEPA factor, alpha = 0.1.

## Flagship experts through the conductor (streaming, bounded RAM)

Expert weights are never reconstructed whole: the streamer decodes
only the row-chunk being multiplied (4 MB chunk bound; MoE decodes
only router top-2 expert slices). Generation recomputes the prefix
each step (no KV cache), alpha=0.1, untrained identity-pad adapters,
prompt "The capital of France is". Host alone continues
" a beautiful and bustling city.\n\nThe City of Light, on the other"
(16 tok, 0.136 tok/s under parallel load, peak RSS 552 MB).

| Expert | Mixed layers | Continuation | Gen tok/s* | Peak RSS | Expert decoded |
|---|---:|---|---:|---:|---:|
| Spark-X2.6-4B MLP (1.06 GB seed, 36L, hidden 2560) | 4/30 | " a city.\n\nHere's a" (8 tok) | 0.012 | 555 MB | 2.52 G elems |
| Mellum2.1-12B MLP MoE (4.16 GB seed, 28L, hidden 2304, 64 experts) | 2/30 | " a place to visit.\n" (6 tok) | 0.010 | 557 MB | 1.12 G elems |

*Wall tok/s on a 4-core host shared with parallel agents (load
5-22, CPU quota binds); streaming decode dominates. Resident: host
538 MB + expert streamer ~4.7 MB + adapters/bridges 0.7-1.4 MB fp16
at 2-4 mixed layers. The 4.16 GB Mellum seed runs in the same
~0.56 GB envelope as Spark: resident bytes do not bind; decode
bandwidth does. Generation with untrained adapters at alpha=0.1 on
a subset of layers stays coherent but is worse than host alone, as
expected before adaptation. This closes Risk1 gap (a): flagship
MLP-only experts now generate through a conductor host.

## Mechanism pair: mixed vs single, adaptation scaling

Protocol = Risk1 (host SmolLM2-135M 6bpw, expert SmolLM-135M 3bpw
archive-tier confound retained, seq 32, alpha 0.1, rank 32, held-out
prose/code 2 chunks each; adaptation on repo corpus ids, 10,240
tokens planned). Sanity: single-best prose 13.90 / code 3.71 and
identity fused 45.98 / 12.13 reproduce Risk1 exactly (12.12 with
f32 expert storage; 12.13 with the f16-resident expert used here).
Compute-bound adaptations, stated plainly: batches of up to 16
chunks per optimizer step (22 steps/arm to 10,240 tokens), LM loss
on 8/32 positions per chunk (head is 59% of FLOPs), delta arm uses
all delta rows, delta LR scaled x8 for batch steps (0.4, clip 5).
Arms share identical parameterisation (V, U, gate logit per layer).
Host CPU quota starvation (effective ~0.27 GFLOPS, repeated OOM
kills and a VM restart) truncated the run; checkpoints resume with
`python3 examples/conductor_host_ppl.py --skip-gradcheck
--arms delta,lm,jepa`. Table as measured so far:

| Arm | 0 | 192 | 384 | 768 | 2048 | 5120 | 10240 |
|---|---|---|---|---|---|---|---|
| single-best prose/code | 13.90/3.71 | — | — | — | — | — | — |
| identity fused | 45.98/12.13 | — | — | — | — | — | — |
| delta-TTT | =identity | 38.76/10.38 | 33.55/11.39 | 45.12/12.35† | 46.98/9.01 | running | running |
| LM-loss (Adam lr 6e-3) | =identity | 43.11/8.33 | 48.42/9.54 | 91.49/17.03 | diverged, stopped | — | — |
| LM-loss (Adam lr 1.5e-3) | =identity | 44.16/11.32 | 43.28/9.60 | 42.06/7.99 | 46.75/7.52 | running | running |
| LM+JEPA-gated (lr 1.5e-3) | =identity | 47.78/12.02 | 46.21/9.97 | 47.45/8.11 | 59.51/10.31 | running | running |
| identity routed (equal-active) | 3.13e6/1.26e7 | — | — | — | — | — | — |
| LM routed (equal-active) | — | — | — | — | 3.31e7/2.17e7 | — | pending |
| LM+JEPA routed | — | — | — | — | 1.55e7/1.21e7 | — | pending |

†Delta resumed from the 384 checkpoint after a VM restart with
replay/anchor reset; the uninterrupted pre-restart trajectory had
768 at 37.98/10.58. Delta rel. loss: 1.993 (192) -> 1.819 (384) ->
2.839 (768) -> 3.934 (2048): batch-scaled LR adapts fast then
destabilises; prose PPL regresses past identity by 2048 while code
keeps improving. LM-loss at 192 already beats delta on code
(8.33 vs 10.38) and loses on prose (43.11 vs 38.76) — one step,
not yet decisive between the two training objectives.

Equal-active-bytes: host MLP seed 59.7 MB (6bpw) + expert MLP seed
29.9 MB (3bpw) = 89.6 MB active MLP bytes fused vs 59.7 MB
single-best (1.5x; 2x at equal bpw); bridge state 2.21 MB fp16.
Routed-alternate (one MLP/layer, equal-active) is catastrophic
(PPL 1e7) for identity and adapted arms alike, as in Risk1's prior:
whole-layer replacement by an archive-tier expert destroys the
residual stream regardless of bridge training at alpha=1.
JEPA energies (1-cos(db,da), first 768 tok): min 0.902 / median
1.001 / max 1.040 — every layer near-orthogonal, so per-layer alpha
only ranged 0.092-0.121 and gating as implemented hurt prose at
every snapshot (47.78 vs 44.16 at 192; 59.51 vs 46.75 at 2048) and
was neutral-to-worse on code. The Risk1 rel-MSE energy signal does
not survive as a 1-cos signal on identity deltas.

## Honest verdict (partial, bounded)

1. **Conductor host: done and measured.** Flagship MLP-only experts
   (Spark dense, Mellum MoE) stream through the SmolLM2 host in
   ~0.56 GB RSS and generate coherently at alpha=0.1 untrained.
   Resident bytes do not bind; streamed decode bandwidth does
   (~0.01 tok/s under shared load, prefix recompute, subset of
   layers mixed — a KV cache + decode kernel is the next lever,
   not memory).
2. **Mixed vs single: still loses, decisively at measured tokens.**
   Every fused arm at every measured snapshot (192-2048) is
   2.4-3.4x worse prose PPL than single-best at 2x active MLP
   bytes, consistent with Risk1. Adaptation helps (identity 45.98
   -> delta 33.55 prose at 384) but the archive-tier expert caps
   it; nothing measured suggests a crossover by 10k tokens, but
   the 5120/10240 snapshots are **not yet measured** — do not
   quote a 10k verdict until the checkpointed run lands.
3. **LM-loss vs delta-loss: LM wins code, delta wins early prose,
   both destabilise.** At lr 1.5e-3 LM code PPL improves monotonic-
   ally to 7.52 at 2048 (best fused code; delta 9.01, identity
   12.13) while prose regresses after 768 (42.06 -> 46.75). Delta's
   best prose is 33.55 at 384, then it too regresses. At lr 6e-3 LM
   diverges outright by 768 (91.49). Batch-step LR sensitivity is
   the binding training-recipe issue for both objectives; neither
   objective rescues an archive-tier expert. JEPA gating as
   implemented (1-cos energy) hurts; see above.
4. Remaining, in order: finish the checkpointed 10k run (LM +
   JEPA arms), routed equal-active evals, KV-cache generation,
   generation-usable expert fidelity at flagship scale (Risk1
   gap b, unchanged).
