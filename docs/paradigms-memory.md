# Memory paradigms for KeimKern — implementation + matched-byte ablations

Stanley directive (2026-12-12): add ALL JEPA/TTT-class paradigms everywhere
possible, keep where they win, publish the honest lose list. This round is
the **memory family**: Titans/neural long-term memory, modern Hopfield,
HDC/VSA, echo-state reservoir, Hebbian/STDP.

- Code: `src/paradigms_memory.rs` (standalone, no crate deps, own RNG —
  same pattern as `src/jepa.rs`; not yet wired into `lib.rs`)
- Ablations: `examples/paradigms_memory.rs`
  (`rustc --edition 2021 -O examples/paradigms_memory.rs`)
- Tests: `rustc --edition 2021 --test -O src/paradigms_memory.rs` — 7/7 pass
- Untouched: procedural seed core (BPE), full Chimera recurrence (State
  Matrix / LIV / TTT-E2E Hidden State / SuLoRA / ROSA / Gated DeltaNet),
  conductor, seeded MLP library, min-3-bpw / native-bpw seedification
  rules. These paradigms are runtime-state mechanisms; the bpw rules do
  not apply to them, but byte accounting follows the same discipline:
  stored payload counted explicitly, both arms, every time.

All tasks are deterministic synthetic spikes. They measure mechanism
behavior at matched bytes, not KeimKern end-task quality. Paradigm
hyperparameters were swept on the same tasks and the best settings used
(disclosed per paradigm) so neither wins nor losses are untuned-default
artifacts.

## Verdict summary

| Paradigm | Verdict | One line |
|---|---|---|
| Titans surprise-gated MLP memory | **WIN (generalization) / LOSE (exact recall)** | 4.5× lower MSE than matched-byte KV buffer on unseen keys; gate saves 25% of writes at equal MSE; buffer is exact where Titans is approximate |
| Modern Hopfield | **NEUTRAL-to-LOSE vs NN; WIN vs classical** | Softmax retrieval never beats argmax over the same stored patterns for hard recall; crushes classical Hopfield at matched bytes |
| HDC / VSA | **WIN** | 100% role-filler decode at 32 pairs/record where matched-byte float VSA is at 22.9% |
| Echo-state reservoir | **LOSE (narrowly) / mixed** | Beats linear AR, loses to feedforward random features at identical procedural bytes; materialized bytes are 22× the procedural accounting |
| Hebbian (Oja) / STDP | **NEUTRAL (matches classical ceilings)** | Ties PCA and supervised counts at matched bytes; crushes random/symmetric baselines; edge is online/local, not accuracy |

## 1. Titans / neural long-term memory — WIN with a named loss

Behrouz et al. 2025 (arXiv:2501.00663): MLP memory written at test time by
gradient descent on an associative loss; surprise (loss/gradient) gates
and scales writes, momentum carries past surprise
(`S_t = η·S_{t-1} − θ·∇L`), forgetting gate decays weights
(`M_t = (1−α)·M_{t-1} + S_t`). Implemented as `TitansMemory` (d=12, h=24
in the spike) plus a surprise gate: skip the write when current loss is
below both `0.3 × surprise_EMA` and an absolute floor (0.005 MSE).

**Implementation finding:** a purely relative surprise gate does not work.
Once everything presented is memorized, the EMA sinks to the memorized
loss level and nothing looks redundant anymore (measured: gate skipped
only 13 of 300 redundant presentations). The absolute floor is what
actually recognizes "already known". Anyone wiring this in needs both.

Task: value = fixed nonlinear function of key; stream of 1200 pairs (70%
repeats from a 30-pair pool, 30% novel); test on 200 unseen keys; 5 trials.

- Payload: Titans **2448 B** (+ equal momentum runtime state) vs FIFO
  KV-buffer baseline **2400 B** (25 pairs, nearest-key retrieval)
- Generalization MSE: gated **0.0754** | ungated 0.0751 | KV buffer **0.3419**
- Writes: gated 4524 / 6000 presentations (**25% saved**, MSE unchanged)
- Exact recall of stored pairs: Titans MSE 0.0062 | KV buffer **0.0000**

Fit: this is the natural long-term-memory companion to the Chimera state —
the recurrent state is fixed-size and lossy; a Titans memory gives the
core a writable, generalizing associative store whose surprise signal is
also a routing/halting cue (same role JEPA energy plays). Cost: a gradient
step per write (small MLP, cheap), momentum state doubles runtime bytes,
and it is **not** a verbatim store — anything needing exact recall
(ROSA's lane, code, names) must not live here. Keep: yes, as the
generalizing memory; never as the exact memory.

## 2. Modern Hopfield — NEUTRAL-to-LOSE (honest)

Ramsauer et al. 2021 (arXiv:2008.02217): retrieval =
`X·softmax(β·Xᵀq/d)`, i.e. one attention step over stored patterns.
Task: N bipolar patterns, d=64, cues with 30% bits flipped, exact-recovery
rate; β swept {6,12,24,48,96}, β=48 used (saturates; β=12 gives 56.9%
at N=64).

| N | modern (β=48) | NN, same stored patterns | classical Hopfield |
|---|---|---|---|
| 32 | 82.5% exact, overlap 0.860 | **84.7%** | 0.0%, overlap 0.269 |
| 64 | 78.4%, 0.838 | **81.6%** | 0.0%, 0.219 |
| 128 | 69.8%, 0.769 | **73.0%** | 0.0%, 0.181 |

Bytes: modern/NN = N·d·4 (8192 / 16384 / 32768 B); classical = d²·4 =
16384 B, matched at N=d=64 — where classical still recovers nothing
(capacity ~0.14d ≈ 9 patterns; it is simply dead at these loads).

Verdict: for hard pattern recall, softmax retrieval is a slightly worse
argmax — the soft mixture flips bits the nearest pattern would get right.
Modern Hopfield's real value is differentiability, soft blending, and the
energy function, none of which this task rewards. If KeimKern needs
associative recall over stored codes, plain nearest-neighbor over the
same bytes wins; adopt modern Hopfield only where gradients must flow
through retrieval (e.g. inside a trained conductor path). Classical
Hopfield: do not adopt at any load above ~0.14d.

## 3. HDC / VSA hyperdimensional computing — WIN

Kanerva 2009; Gayler 2003. Bipolar hypervectors, bind = XOR, bundle =
majority, permute = rotate; 1 bit/dimension, bit-packed (`HyperVec`).
Task: record = bundle of R role⊕filler bindings, decode each filler by
unbinding + nearest of a 256-filler codebook; 200 trials per R.
Baseline: float VSA (bind = elementwise product, bundle = sum) at
identical bytes — 512 B buys 4096 HDC bits or 128 f32 dims.

| pairs/record R | HDC (4096 bits) | float VSA (128 dims) |
|---|---|---|
| 4 | 100.0% | 100.0% |
| 8 | 100.0% | 89.6% |
| 16 | 100.0% | 52.6% |
| 32 | **100.0%** | **22.9%** |

This is the clearest win in the round and it is a bytes story, which is
KeimKern's home turf: symbolic structure (role-filler records, sequences
via permute, sets via bundle) at 1 bit/dim with exact bind/unbind and
graceful capacity scaling. Fit: structured working state for the agent
harness / conductor (task frames, tool-call records, entity bindings)
where float embeddings waste 32× the bytes; also a candidate code format
anywhere ROSA-style codes are stored. Cost: codebook decode is a linear
scan (256 × 64-word XOR+popcount here — trivial), and HDC vectors are
not differentiable. Keep: yes.

### Stage 3 retrieval controls

The seeded benchmark now records each correct candidate score, the strongest
incorrect codebook candidate, and an absent-role query. At 32 bindings per
record (200 trials; 6,400 known-role queries; 256 candidates), packed HDC
retrieved all correct fillers. Its mean true score was 0.14000, mean strongest
incorrect score 0.04403, and minimum per-query margin 0.03223. The 128-float
matched-byte baseline reached 22.91% top-1; its mean true score was 0.17820
against a 0.24724 mean strongest incorrect score. Absent-role top-score mean
and maximum were 0.04467 / 0.06787 for HDC and 0.24957 / 0.34362 for FloatVsa.

For this fixed fixture only, the HDC test uses a 0.07 similarity floor: the
measured lowest true score was 0.07715 and highest absent-role score 0.06787.
That calibrated test assertion is not a general retrieval-policy cutoff; the
separate `AgentMemory` thresholds were not changed. Tests also cover seeded
bind/unbind round trips across packed-word boundaries, bundled role swaps, and
retrieval as orthogonal role/filler bindings are added. Product binding itself
is commutative, so role identity is asserted only in a multi-binding record.

## 4. Echo-state reservoir — LOSE narrowly, accounting caveat

Jaeger 2001; Maass et al. 2002. Fixed sparse random recurrence scaled to
spectral radius < 1 (power-iteration estimate), only a ridge readout
trained. **Distinct from `src/reservoir.rs`** (Rule-110 cellular
reservoir, already in tree) — this is the classic ESN for sequence/state;
the two are alternatives/complements, neither replaces the other here.

Task: NARMA-10, train 2000 / test 1000, N=128, 5 trials; leak/spectral
radius/input-scale swept, best (leak 1.0, ρ 0.99, input 0.5) used.
Baselines at the same readout size: linear AR(128) on raw inputs, and
feedforward random features (tanh over a 16-step window, no recurrence).

- Test NRMSE: ESN **0.3697** | linear AR 0.4176 | random features **0.3549**
- Bytes: ESN procedural (8 B seed + readout) **524 B** | ESN materialized
  **11456 B** | AR readout 516 B | random-features procedural 524 B

Verdict: recurrence buys real signal over linear AR but a plain
nonlinear window beats it at identical procedural bytes on this task —
NARMA-10's memory horizon (10 steps) fits inside the window, so the
reservoir's unbounded fading memory earns nothing here. And the flattering
524 B figure is only honest under seed-regeneration (which KeimKern's
procedural core does legitimately use); materialized, the reservoir is
22× that. Keep only if a KeimKern surface needs genuinely long fading
memory with a trained-once readout and seed regeneration is acceptable;
otherwise the random-feature window is the better buy. Not adopted on
this evidence.

## 5. Hebbian / STDP — NEUTRAL (ties the classical ceilings)

Oja 1982 (normalized Hebbian, converges to PC1; deflation for m units);
STDP (Bi & Poo 1998) for directional sequence structure. Both local,
online, label-free.

**5a. Feature learning:** 8 sparse-prototype classes in 32 dims, 3000
unlabeled samples, few-label (~5/class) nearest-centroid probe, m=8 units,
all arms 1024 B, 5 trials:
Oja-Hebbian **97.4%** | batch PCA 97.3% | random projection 55.8%.

**5b. Sequence direction:** asymmetric Markov chain, 16 states, 20k train
steps, next-state accuracy, all arms 1024 B (16×16 matrix):
STDP **81.5%** | symmetric Hebbian 55.7% | supervised counts 81.5%.

Verdict: local learning exactly matches the batch/supervised ceilings at
matched bytes and destroys the naive baselines — which means its value is
entirely in *how* it learns (online, local, no labels, no backprop, no
stored dataset), not in accuracy. That profile fits on-device adaptation
surfaces (per-user feature drift, transition statistics for the harness)
where batch PCA / count tables would need stored data or a training pass.
Where a batch pass is available, PCA/counts are simpler and equal. Keep
as the online-adaptation tool; do not expect accuracy wins from it.

## Honest lose list

- **Modern Hopfield loses to nearest-neighbor** at identical bytes for
  hard recall (78.4% vs 81.6% at N=d=64, tuned β). Adopt only for
  differentiable retrieval.
- **Classical Hopfield is dead** above ~0.14d stored patterns (0% exact
  recovery at every load tested, including matched bytes).
- **Echo-state loses to feedforward random features** at identical
  procedural bytes on NARMA-10 (0.3697 vs 0.3549 NRMSE), and its
  materialized size (11456 B) is 22× its seed accounting (524 B).
- **Titans memory loses exact recall** to a dumb KV buffer (MSE 0.0062 vs
  0.0000) and carries a momentum state equal to its payload. It is a
  generalizing memory, never a verbatim one.
- **Pure relative surprise gating fails** (EMA sinks to memorized loss);
  an absolute floor is required.
- **Hebbian/STDP buy no accuracy** over PCA / supervised counts at
  matched bytes — only online/local/label-free operation.

## Recommended adoption order

1. **HDC/VSA** — clearest win, pure bytes advantage, fits structured
   state in the harness/conductor.
2. **Titans memory** — generalizing long-term store + surprise signal,
   alongside (never instead of) exact stores.
3. **Hebbian/STDP** — only where online label-free adaptation is the
   requirement.
4. **Modern Hopfield** — only where retrieval must be differentiable.
5. **Echo-state** — not on this evidence; revisit only for a surface
   with memory horizon beyond a practical window.
