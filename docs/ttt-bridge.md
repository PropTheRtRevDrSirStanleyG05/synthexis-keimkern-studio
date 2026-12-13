# TTT bridge: test-time-trained fast weights between seeded experts

Stanley (2026-12-12): TTT in some form could combine seeded models
into a singular intelligence and make them smarter long-run; then
TTT everywhere possible, same as JEPA. Script:
`examples/ttt_bridge_spike.py`; Rust primitive `src/ttt_bridge.rs`
(standalone tests 3/3; lib.rs wiring awaits integration pass).

## Design: how TTT combines experts

The hard problem (mixing spike): expert MLP deltas live in an
effectively orthogonal residual basis (held-out delta cosine 0.001
identity here; prior basis cosine 0.0016). Static ridge adapters
overfit small paired sets. TTT answer: make the translation layer
itself a fast-weight memory that keeps learning at test time.

Per layer, expert delta is norm-matched to host delta scale, then
corrected by a low-rank fast-weight map:

    db' = db + (db @ V) @ U^T        rank 32, U zero-init = identity

(U, V) update online, chunk by chunk, by gradient steps on a
self-supervised delta-prediction loss `||db' - da||^2 / ||da||^2`
(host/conductor delta as teacher signal). This is TTT's KV-binding
form (Sun et al. 2024, arXiv:2407.04620) applied to basis
translation instead of sequence memory: the bridge memorizes the
alignment between two experts' residual dialects. The TTT-E2E
variant (Tandon et al. 2025, arXiv:2512.23675) replaces the
delta loss with next-token LM loss through the frozen stack —
no host delta needed, at backprop cost; that is the deployment
form when the expert replaces (not augments) host MLP.
Titans (Behrouz et al. 2025, arXiv:2501.00663) contributes the
forgetting gate; here simplified to decay-to-anchor + norm clip.
Fast weights are the common currency: 2.21 MB fp16 state for
30 layers at hidden 576/rank 32 (vs 39.8 MB full ridge fp16),
per-agent, resettable, expert-pair-specific, continually updated
from user interaction = long-run smarter, with safeguards below.

## Spike setup

Host A SmolLM2-135M 6bpw (usable), expert B SmolLM-135M 3bpw seed
(archive tier, known confound), host attention retained, fused
delta `(1-alpha)*da + alpha*db'`. Adaptation: 3 chunks x 64
tokens repo prose, online 1 step/chunk. Static arm: same rank-32
correction fit offline (ridge + truncated SVD) on same tokens —
equal state bytes, equal data. Held-out prose/code PPL, 2 chunks
each. Host load high; timings not speed claims.

## Results

| Variant | Prose PPL | Code PPL | Held-out delta cos |
|---|---:|---:|---:|
| A alone | 15.50 | 4.90 | — |
| Identity bridge alpha=0.1 | 35.07 | 10.56 | 0.001 |
| Identity alpha=0.25 | 2,740 | 8,497 | 0.001 |
| Static rank32 alpha=0.1 | 23.92 | 7.36 | 0.202 |
| Static rank32 alpha=0.25 | 1,783 | 1,220 | 0.202 |
| **TTT lr=0.05 alpha=0.1** | **19.39** | **6.12** | **0.214** |
| **TTT lr=0.05 alpha=0.25** | **510** | **168** | 0.214 |
| TTT prose->code alpha=0.25 | 865 | 1,776 | — |
| TTT prose->code + decay | 874 | 1,828 | — |
| TTT lr=0.2 alpha=0.25 | 7,354 | 15,153 | 0.043 |

Adaptation loss (relative) 1.999 -> 1.622 in 3 chunk steps at
lr=0.05; lr=0.2 diverges (loss 10.8). State 2.21 MB.

## Honest verdict

**TTT bridge beats static adapter at equal bytes/data, and both
beat identity by orders of magnitude at alpha=0.25 — but mixing
still loses to host alone** (19.4 vs 15.5 prose at alpha=0.1).
Stanley's instinct is directionally right: online fast-weight
translation is the best bridge measured so far at this scale
(TTT alpha=0.25 PPL 510 vs static 1,783 vs identity 2,740;
alpha=0.1: 19.4 vs 23.9 vs 35.1), learned from only 192 tokens
in 3 steps. It does not yet make the combination smarter than
the single best expert, because expert B is archive-tier garbage
and 192 adaptation tokens cannot align 30 layers. Continual
prose->code adaptation hurt both domains (865/1,776): domain
switch without replay/anchor strength = forgetting + overfit;
decay 0.02 was too weak to matter. LR sensitivity is sharp
(0.05 works, 0.2 diverges) — meta-learned init/lr (TTT-E2E
outer loop) is the principled fix, not hand tuning.

What would change the verdict: generation-usable experts
(flagship-class), adaptation over thousands of chunks during
real use (the long-run-smarter path), LM-loss TTT-E2E objective
so alignment optimizes predictions not delta imitation (delta
imitation also caps diversity — bridged expert can at best copy
host), learned gates per layer/token, replay buffer + stronger
anchor for continual safeguards.

## TTT everywhere: surface map

| Surface | TTT form | Status |
|---|---|---|
| Core recurrence | TTT-E2E Hidden State delta-rule fast weights in Chimera (eta bounded 0.25*sigmoid, prediction-error rank-one) | Implemented; strengthen: per-head learned eta, surprise gate |
| Expert translation | This bridge | **Measured win vs static** |
| Adapter online refinement | Same bridge, continual | Measured; forgetting unsolved |
| Conductor routing | Online gate-logit updates from per-expert loss (bandit/TTT) | Designed, unmeasured |
| Distillation continual | Fast-weight alpha/coeff updates on teacher stream | Designed |
| Multimodal alignment | Bridge media projection -> core space, online | Designed (core_multimodal untrained) |
| Agent memory/planning | Titans-style fast-weight memory + surprise | Chimera state is this; planning unmeasured |
| Seedify coefficient recovery at load | TTT refine alpha on calibration activations after load | Designed; cf. recovery LoRA measured |
| Per-user personalization | Per-user bridge/alpha fast weights, decay anchor, local only | Designed; privacy = never leaves device |

Keep where it wins: expert translation now; others ablate per
surface before adopting. JEPA note: JEPA predicts latents,
TTT writes fast weights — complementary: JEPA energy can gate
when/where TTT updates (surprise), TTT state is a JEPA target.

## Forgetting fix (2026-12-12): replay + anchor + gated LR

Implemented in `src/ttt_bridge.rs` (standalone, 7/7 tests;
`rustc --edition 2021 --test src/ttt_bridge.rs`; lib.rs wiring
still integration pass). Against the two measured failures above —
continual prose->code forgetting (865/1,776) and lr 0.2 divergence:

- **Replay buffer**: bounded ring, 16 chunks x 4 strided rows;
  each update optimises `L_current + 1.5 * L_replay` (rotating
  32-row window) in ONE gradient step, sampled before pushing the
  current chunk so replay is strictly past data.
- **Anchor snapshot + stronger decay-to-anchor**: pull toward a
  snapshot of (U, V) (`snapshot_anchor()` at domain boundaries),
  total coefficient `decay + anchor_strength` (default +0.06; the
  spike's decay 0.02 alone was too weak), V at half strength. The
  anchor slow-follows by EMA 0.01/update (half-life ~69 updates)
  so protection decays gracefully instead of freezing adaptation.
- **Surprise/energy-gated LR**: `clamp(sqrt(loss_ema/loss), 0.2,
  1.25) * loss/(loss+0.02)` — a loss spike (domain switch /
  divergence onset) damps the write. Inverted vs Titans on
  purpose: the measured bridge failure was overwrite, not
  under-writing.
- **Learned gate scalar**: `db' = db + sigmoid(gate_logit) *
  (db@V)@U^T`, gradient-trained on the joint loss with a
  curvature-normalised (Newton) step — plain gradient measured as
  a gate that never moves (sigmoid derivative 0.045 at near-open
  init; identity-Jacobian dL/dgate ~0.01/step; gate 0.970->0.969
  over 30 harmful-target steps). Newton ratio is scale-free:
  gate saturates open (0.982) when the correction helps, closes
  to 0.778 over 30 identity-target steps when it is pure harm.
  With replay on, the joint objective correctly keeps it open.
- **Warmup/clip/trust region**: sqrt LR warmup over 4 updates,
  gradient clip 1.0 (was 10.0, never bound at spike scale),
  per-step ||dU||/||dV|| capped at 0.35*sqrt(dim*rank/256).

### Sequential two-task forgetting benchmark (synthetic)

30 chunks task A (da = db + 0.6*roll(db,1)), snapshot, 30 chunks
task B (roll 7), held-out relative delta loss, dim 32/rank 8,
identical data/seed/lr/decay 0.02 both arms; baseline = original
bridge config (decay-to-zero only, clip 10, no safeguards).
Identity loss ~0.26.

| lr | Baseline A after A->B (forget) | Safeguarded A (forget) | Baseline B | Safeguarded B |
|---:|---:|---:|---:|---:|
| 0.05 | 0.2382->0.2612 (+0.0230) | 0.2467->0.2492 (+0.0025, -89%) | 0.2289 | 0.2376 |
| 0.10 | 0.2186->0.2732 (+0.0546) | 0.2246->0.2478 (+0.0232, -58%) | 0.2063 | 0.2120 |
| 0.20 | 0.2073->0.2932 (+0.0859) | 0.2075->0.2693 (+0.0617, -28%) | 0.1991 | 0.2016 |

Final A loss is better at every lr; the cost is slightly slower
initial/B learning (anchor pull + warmup + surprise damping),
largest at lr 0.05. Forgetting is reduced, not eliminated —
at lr 0.2 the B phase still overwrites substantially once A
chunks age out of the 16-chunk ring; the anchor is what remains.

### Divergence guard

Same task, 50 chunks: baseline eval loss 459.7 at lr 2.0 and
25,620 at lr 5.0 (diverged); safeguarded 0.2007 / 0.2006,
|U| ~2.0 — bounded and still learning at 25-100x the spike's
divergent lr 0.2. Identity at init and reset-to-identity
preserved exactly (U=0; reset also clears replay/EMA, reopens
gate; V basis retained, fresh bridge for pristine V).

### State bytes (honest accounting)

Persistent fp16 (U+V+anchor U+V) 147,456 B/layer at hidden
576/rank 32 = 4.42 MB/30 layers (2x the pre-safeguard 2.21 MB).
Replay ring at capacity another 147,456 B/layer fp16 (held f32
in RAM, 2x) = total 8.85 MB/30 layers if replicated per layer.
Integration should share ONE chunk store across layers (token
ids or deltas stored once, per-layer rows derived) rather than
replicating the ring 30x; `replay_capacity_chunks` /
`replay_rows_per_chunk` are the knobs. `state_bytes()` /
`replay_bytes()` / `total_state_bytes()` expose the accounting.

Caveat: synthetic two-task benchmark, not a prose/code PPL
rerun — the spike script rerun with safeguards (does
prose->code still hurt both domains? does lr 0.2 survive?) is
the next measurement, and needs the integration wiring.
