# KeimKern core — trainable Procedurally Generated Seed AI (BPE token-level)

KeimKern is **BPE token-level**: it reuses the existing `BpeTokenizer`
(`src/tokenizer.rs`, merges learned from training data only, case and
punctuation preserved, checkpoint-persisted merges). Byte-level /
no-tokenizer is Orion, a different project — not this design. (An earlier
byte-level prototype run in this round is reported only as an ablation in
the build report, not as the product direction.)

Hierarchy: the procedural seed core is the core; the full Chimera stack
lives inside it, heterogeneously scheduled across effective (looped) layers
(default layers=2, loops=2): eff0 LIV+State Matrix, eff1 LIV+TTT-E2E Hidden
State, eff2 LIV+Gated DeltaNet, eff3 LIV+ROSA+SuLoRA. All six components
(State Matrix, LIV, TTT-E2E Hidden State, ROSA, Gated DeltaNet, SuLoRA) are
present and trainable in the shipped configuration; all are
bounded/project-defined versions (State Matrix Mamba-inspired, TTT
RWKV-7-inspired, ROSA RWKV-8-inspired), no canonical-parity claim. Matrix
states are head-split (4 heads x 32x32); per-agent state bytes are reported
in the JSON reports. State carry across tokens is stop-gradient (truncated);
gradients flow through each step's q/k/v/gate/eta/embedding paths, ROSA
route identities and SuLoRA routing are smooth/locally-constant as
documented in src/keimkern.rs. The harness
(retrieval/context, constrained patch format, compiler/test loop in `eval/`)
externalizes facts and verification.

## Parameterization

Every projection (candidate/gate input+recurrent in each Chimera layer, and
the BPE output head) is

```text
W = sum_k alpha[row,k] * B_k(seed) + U V^T + bias
```

- `B_k`: frozen ternary PRNG basis tiles (packed 2 bits/value, one 64-bit
  hash per 32 columns), generated row-by-row inside the inference matvec and
  discarded — no whole matrix is materialized at inference.
- Gradients train `alpha`, `U`, `V`, biases, conv kernels, norms, factorized
  token embeddings (learned `emb_dim` code per token, expanded by a seeded
  ternary basis), and a hypernetwork conditioner that maps a learned role
  latent to per-layer gate-bias offsets / candidate scales only. It never
  generates matrices. There is no seed search in the main path.
- Constant-size recurrent state; no KV cache. Context is unbounded by state
  size (quality over long contexts is a separate, unmeasured question).
- Checkpoint = config + seeds + BPE tokenizer (vocab/merges, counted in
  checkpoint bytes) + learned f32 payload. Logical generated weight count is
  reported separately from learned bytes; it is not model size.

## Looped Chimera (recurrent depth)

Inspired by looped/recurrent-depth transformers, translated to KeimKern:
the Chimera block stack is applied for K loop iterations per token with
weight tying — same seeds/alphas/residuals reused, so learned payload and
resident RAM do not grow with K; compute does. Iterations differ via learned
per-iteration conditioning offsets (hypernetwork conditioner) and input
injection (token embedding re-added at each loop). Training randomizes loop
count per step in 1..=K so inference loop count can vary; adaptive halting
exits a loop early when the latent delta norm falls below a threshold.
Config: `loops`, `random_loops`, `adaptive_halting`, `halt_threshold`
(CLI: `--loops N`, `--adaptive`). Ablation reports:
`docs/keimkern-report-loops1.json`, `docs/keimkern-report.json` (loops 2),
`docs/keimkern-report-partial-loops2.json` — matched learned bytes, same data/steps (loops=4 training completed but its eval was interrupted; no loops=4 held-out numbers are claimed).

## Agents sharing one core (design mapping)

Role latents (chat/code/tool/text, extensible) condition the shared
procedural core per agent; each sub-agent carries only its constant-size
Chimera state + role latent, not a copy of the weights. The harness spawns
agents by allocating state, delegates bounded tasks (patch proposal, tool
call, recall), and verifies with compiler/tests (`eval/run_patch_harness.py`)
before accepting — plan/delegate/verify with one resident core far under
8 GB. This mapping is implemented at the state/role/harness level; a
multi-agent scheduler UI is future work, not claimed here.

## Config (measured run)

- BPE vocab 1024 (911 merges, trained on training text only), hidden 128,
  2 Chimera layers, basis_k 2, low-rank residual rank 8, emb_dim 16.
- Learned payload and logical weights: see `docs/keimkern-report.json`.
- Learned payload 231,948 B (57,987 params), tokenizer 19,296 B, logical
  generated weights 333,568, per-agent state 57,408 B (loops=2).
- Vocab choice: 1024; 2048+ would roughly double embedding/head learned
  bytes and head compute for unmeasured quality gain on this host.

## Data

Procedurally generated tasks (labeled as such) + repo README/docs text.
Families: in-context recall, arithmetic, code patch (one corrected Rust
line), tool-call JSON, conversation recall, sequence, copy. Train entities
are freshly synthesized per example so copying/computing is the only
strategy; held-out entities/pools/seeds are disjoint. The `eval/` harness
adds an independent held-out set (recall/arithmetic/code_patch/tool_call)
with its own train split used in training, and a patch runner that applies
model patches in a disposable project and runs real `rustc` tests.
No external weights, no external corpus. This is bounded-task intelligence
evidence, not general chat/coding capability.

## Measured results (2026-12-11, this host)

600 steps, batch 32, same data, BPE vocab 1024 (reports in docs/):

| model | learned B | held-out loss | ext loss | code_patch | conv | seq |
|---|---|---|---|---|---|---|
| partial core loops=1 | 198,544 | 3.319 | 4.788 | 32/34 | 16/39 | 11/40 |
| partial core loops=2 | 198,544 | 3.486 | 4.595 | 30/34 | 16/39 | 8/40 |
| full Chimera loops=2 | 231,948 | 3.907 | 6.173 | 29/34 | 16/39 | 2/40 |
| dense-matched (hidden 28) | 225,484 | 3.827 | 5.779 | 29/34 | 16/39 | 2/40 |
| untrained full | 231,948 | 7.361 | 7.440 | 0/34 | 0/39 | 0/40 |

Honest read: at 600 steps the full Chimera does not yet beat the partial
core or the dense baseline on loss; loops=1 beat loops=2 on the partial
core. Longer full-Chimera run (2400 steps, lr 0.005, less text dilution):
exact-match improved (code_patch 32/34, conversation 16/39, recall 4/38,
sequence 20/40, ext_code_patch 7/15; arithmetic/copy/tool_call still 0)
but held-out loss rose to 4.855 (sharpening/overfit) — exact-match and
loss disagree, both are reported. Patch harness on that checkpoint:
9/15 held-out patches pass real rustc tests (gold 15/15, no-op 0/15).
Bench (loops=2): 164 tokens/sec, 293 bytes/sec equiv, peak RSS 3,888 KiB
for the bench process. Loops bench: 1 -> 222 tok/s, 2 -> 173, 4 -> 114,
adaptive -> 178 (600-step checkpoint).

## Seedify import (historical), teacher distillation, middle path

> **Historical (pre-2026-12-25 seed era).** Seedify import was removed
> with Seed AI / seedification on 2026-12-25: `src/seedify.rs`, the
> `.keimseed` format, and the `seedify|reconstruct` CLI/GUI paths no
> longer exist. Item 1 below is dated history. Teacher distillation
> (item 2) and the middle path (item 3) remain in the Procedural core
> tab.

1. **Seedify** (historical, `src/seedify.rs`, deleted 2026-12-25): imports Safetensors F32/F16/BF16 or GGUF
   F32/F16/BF16/Q8_0 (other quant types fail closed with a clear error),
   compresses per 64-weight block via seed search (128 candidates) +
   least-squares coefficients quantized to int8 with a shared f16 scale
   (~1.0 bits/weight), exports a `.keimseed` checkpoint, and reconstructs
   tile-by-tile / exports back to Safetensors. The artifact is a derivative
   of the source weights — the source license travels. Arbitrary-
   architecture inference in KeimKern is not claimed. Demo (synthetic
   fixture, 163,840 weights): 655,580 B -> 20,649 B (1.01 bpw), MSE
   1.56e-3, cosine 0.468 (random-Gaussian weights are near-worst-case for
   this codec; do not extrapolate to trained weights), reconstruction
   18.0M weights/sec, peak RSS 4,172 KiB. GGUF fixture (Q8_0+F16):
   50,336 B -> 4,225 B (1.03 bpw), cosine 0.467.
2. **Teacher distillation**: teacher = larger KeimKern checkpoint
   (greedy answers + top-k logits) or teacher JSONL
   `{prompt, answer, topk?}` so external models run elsewhere can teach
   without embedding a foreign engine. Loss = CE to teacher answers +
   KL to teacher top-k, answer-token masking. Demo: teacher checkpoint
   (2400-step core), 800 records, 200 steps — held-out loss 7.361 ->
   CE-only control 7.254, distilled 5.707.
3. **Middle path**: fit alpha/U/V directly to imported tensors matching
   core projection names/shapes (sm.q, ttt.v, head, ...) by alternating
   least squares, then fine-tune by distillation. Demo fixture fit MSE:
   head 9.02e-3 -> 7.97e-4, sm.q 1.45e-2 -> 4.98e-3, ttt.v 1.43e-2 ->
   4.95e-3; held-out loss random-init 7.473 -> after fit 6.934.
   Fine-tuning on a narrow teacher file with a mismatched tokenizer
   degraded loss badly (15.04) — teacher text must cover the tokenizer
   domain; that failure is recorded, not hidden.

## How to run

```sh
python3 eval/gen_tasks.py --split train --count 240 --out eval/train_tasks.jsonl
python3 eval/gen_tasks.py --split heldout --count 60 --out eval/heldout_tasks.jsonl
cargo run --release --example keimkern -- train --steps 600 --batch 32 --lr 0.004 --vocab 1024 --out keimkern.ckpt --report docs/keimkern-report.json
cargo run --release --example keimkern -- eval --checkpoint keimkern.ckpt --patch-out /tmp/patch_outputs.jsonl
python3 eval/run_patch_harness.py --tasks eval/heldout_tasks.jsonl --outputs /tmp/patch_outputs.jsonl
cargo run --release --example keimkern -- bench --checkpoint keimkern.ckpt --tokens 200
```

GUI: Procedural core tab, panel 0 trains the same core in the background and
saves `keimkern.ckpt`.

## Limits

- Narrow procedural task shapes; held-out success = generalization across
  unseen names/values/combinations within these templates.
- Resident RAM is small (checkpoint-scale learned payload + constant state +
  runtime), not zero; peak RSS is measured, not asserted.
- Compute-for-memory price: basis regeneration makes each token cost roughly
  basis_k x a dense matvec of the same logical size.

## GPU path and the 8 GB budget (Stanley, 2026-12-11)

The 8 GB cap is a **VRAM budget**: the plan is to add GPU inference and
training kernels so the whole AI stays within an average GPU like an
RTX 3070 (8 GB VRAM). Design decisions must keep that path viable:

- Tile/block sizes for basis generation and seedified reconstruction stay
  GPU-friendly (power-of-two blocks, counter-based PRNG so any tile can be
  generated independently in a shader/kernel, no sequential dependencies).
- State layout stays dense f32 arrays (head-split matrix states) that map
  directly to GPU buffers; per-agent state is small enough for many agents
  to share one resident core in VRAM.
- Checkpoint format stays a flat config + seeds + learned-coefficient
  payload that can be uploaded once; generated weights are never stored.
- VRAM accounting for any future claim = learned payload + per-agent
  states + activations + harness buffers, measured, within 8 GB total.

Kernel design (wgpu for portability vs CUDA for the 3070) is the next
phase after the seedified-library mechanisms (multi-teacher distillation,
library/router, weight merging, fit chain). No GPU implementation is
claimed in the current CPU round.

## Scaling round (2026-12-11, measured)

Diagnosis of zero families (arithmetic/copy/tool_call) and held-out loss
rise: token-weighted gradient domination by long code-patch answers,
finite-pool memorization, narrow task variants, no checkpoint selection.
Fixes: per-example loss normalization, x3 oversampling of short-answer
families, expanded families (instruction following, multi-turn recall,
longer patches, arithmetic curriculum incl. two-step/missing-operand,
tool-call variants), warmup+cosine LR, AdamW decay, periodic held-out
eval with best-checkpoint selection (checkpoint written at every
improvement), BPE merge-rank caching + merge cap 3072, train-only basis
tile cache.

Scaled config: BPE vocab 2048, hidden 192, layers 2 x loops 2 full
Chimera, basis_k 3, rank 12, emb_dim 24, pool 24,000 (+oversampling),
batch 32, lr 0.005, 2000 steps. Learned payload 582,436 B, logical
generated weights 832,128, per-agent state 122,944 B, checkpoint
626,279 B, bench 45.5 tok/s, peak RSS 4,696 KiB.

Held-out loss curve: 250:4.073, 500:4.204, 750:4.160, 1000:4.290,
1250:4.446, 1500:4.428, 1750:4.524, 2000:4.654. Best-by-loss checkpoint
(step 250) exact-match: code_patch 17/50, conversation 5/26,
instruction 8/24, arithmetic/copy/tool_call/recall/multiturn/sequence 0;
patch harness 1/15. Final checkpoint (step 2000, worse loss, better
exact): code_patch 28/50, sequence 12/26, conversation 5/26,
instruction 4/24, ext_code_patch 3/15, arithmetic/copy/tool_call still 0.
Honest read: format is learned (e.g. arithmetic answers are well-formed
numbers, wrong values); value-level generalization on short-answer
families is not yet achieved at this scale/data. Loss-based selection
and exact-match diverge — both are reported, neither cherry-picked.
Next scale step: lower LR + larger/fresher procedural pool (streaming
generation instead of finite pool) before more capacity; estimated
~1.3 s/step at this config on 4 cores under shared load.

## Library mechanisms (2026-12-11, synthetic fixtures)

All four approved mechanisms landed (GUI + library + tests; demo report
docs/keimkern-mechanisms-report.json, 80 steps/student):
1. Multi-teacher distillation (registry, weighted sampling, dedup with
   majority-answer conflict handling, per-teacher held-out tracking):
   multi held-out 5.351 vs single-teacher controls 6.921 / 5.777.
2. Seedified library + rule router (role tags, license, bpw, recon
   error; routes for reconstruction/export/distillation/fit roles —
   no arbitrary-architecture inference claim): coding role under 8 GB
   routed to the 3B coder entry over 32B/7B entries.
3. Same-architecture weight merging (linear/TIES/DARE, mismatch refused
   fail-closed): merged-vs-parent cosine 0.94-0.98 on fixtures.
4. Fit-then-fine-tune extended: fit from merged checkpoint (MSE
   1.46e-2->5.07e-3 sm.q, 9.12e-3->8.87e-4 head) chained into
   multi-teacher distillation in one flow (held-out 7.540 -> 6.932 fit
   -> 5.466 after distill).
