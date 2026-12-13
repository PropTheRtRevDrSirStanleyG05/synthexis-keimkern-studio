# Conductor adapter training run (2026-12-12)

End-to-end LM-loss training of low-rank in/out adapters + FiLM + RMS
norm-matching + learned per-layer gates bridging a seeded MLP expert
into a host residual stream. Follow-up to `seeded-mixing-spike.md`
(ridge adapters: held-out cos 0.32–0.44, mixing catastrophic; FiLM
norm-matching helped).

## Setup

- Host A: SmolLM2-135M, 6bpw seed export (generation-usable tier).
  Host attention retained as conductor proxy to isolate MLP mixing —
  this is **not yet the Chimera-core conductor**.
- Expert B: SmolLM-135M, 3bpw seed export, MLP tensors only. Same
  dims (hidden 576, 30 layers, vocab 49152). B at 3bpw is
  generation-garbage standalone (fidelity floor, see
  `seedify-fidelity.md`) — a deliberate hard case and a confound.
- Per layer: `xin_b = xn2 + (xn2@Din)@Uin` (Uin zero-init = identity),
  B MLP, `db += (db@Dout)@Uout`, FiLM `db*(1+gamma)+beta`, per-token
  RMS norm-match to host MLP delta, learned gate `g=sigmoid(logit)`,
  init logit −2 (g≈0.119). Fused delta `(1−g)·da + g·db_nm`.
  Rank 32 → 2,246,430 adapter params (0.84 MB @3bpw).
- Training: Adam lr 1e-2, batch 1 × seq 32, grad clip 1.0, corpus
  170,793 tokens (repo docs/eval/README, BPE). **10 steps = 320
  tokens total.** Millions of paired tokens were not feasible on
  this host: system reference BLAS made numpy ~0.5 GFLOPS, and the
  PyTorch CPU run shared 4 vCPUs / 7.8 GiB with parallel rounds
  (repeated OOM kills; checkpointed per step and resumed).
- Eval: held-out authored prose/code, seq 64, 3 chunks each.
  Generation: 4 greedy tokens × 4 prompts (conv/code/arith/tool),
  exact-substring hits.
- Code: `examples/conductor_train.py` (numpy manual backprop,
  gradient-checked: rel err ≤0.097 on gate/gamma/uin/dout/beta at
  eps 1e-2) and `examples/conductor_train_torch.py` (bf16 weights,
  fp32 adapters; init A PPL matched numpy/fp32: 21.35/9.46 bf16 vs
  21.44/9.43 fp32). Results: `examples/conductor-train-results.json`.

## Results (PPL, seq 64; lower is better)

| mode | prose | code |
|---|---:|---:|
| A alone (single-best) | 21.35 | 9.46 |
| fused, untrained adapters (fp32 init) | 92.06 | 29.25 |
| fused, trained 10 steps / 320 tok | 63.88 | 32.74 |
| routed (alternate layers fully expert), trained | 3.9e15 | 1.2e13 |
| expert-only, trained | OOM-killed, not measured | — |

Train losses (per step, single chunk each, chunk variance dominates):
5.50, 6.79, 8.03, 5.32, 7.78, 5.65, 10.96, 6.94, 7.27, 5.48.
Grad norms 2.9–30.7 (clipped at 1.0 every step).
Gate mean moved 0.119 → 0.115 (min 0.110, max 0.121): the clearest
learned signal is slight expert suppression, not expert use.

Generation exact hits: A 1/4 (code `a + b`; conv/arith/tool miss).
Fused generation OOM-killed repeatedly under parallel load; not
measured. No exact-match claim for the mix.

## Equal-bytes accounting

Seed working set @3bpw: single = embed/head 10.62 + attention 9.95 +
one MLP expert 29.86 = **50.43 MB**. Mixed = single + second MLP
expert 29.86 + adapters 0.84 = **81.13 MB (+61%)**. The mix loses
badly despite 61% more bytes, so no equal-byte control is needed to
reject a mixing win at this scale/tier/token count. (With host A at
its actual 6bpw tier: single 100.9 MB vs mixed 131.6 MB, same
conclusion.)

## Verdict

Trained adapters are far less catastrophic than ridge stitching
(fused prose 92 → 64 after only 320 tokens) but nowhere near
single-best (21.4), code got worse (29.3 → 32.7), and hard routing
to the expert on alternate layers is total destruction (PPL ~1e15).
At 135M scale with a garbage-tier 3bpw expert and 320 training
tokens, seeded MLP mixing does **not** increase intelligence; the
adapter mostly learns to turn the expert down. This does not falsify
mixing with a usable-tier expert (6bpw / entropy-coded 4-bit),
millions of tokens, larger batch, and lower LR — those are the
untested variables, in that order. Cross-family/different-dim
adapters were not reached.

## Scaling cost to the flagship list

Adapter params per layer ≈ 4·D·R + 2D. At D=4096, R=32: ~0.53M/layer,
~17M per 32-layer expert pair ≈ 6.4 MB @3bpw — storage is not the
problem. Training compute is: gradients flow through host + expert
MLPs, ~6·N_active FLOPs/token. At the 1B–2B active cap, 10M paired
tokens ≈ 60–120 PFLOP, i.e. hours on an RTX 3070 at realistic
5–10 TFLOPS effective. At full flagship scale (27–35B, uncapped),
10M tokens ≈ 1.6–2.1 EFLOP ≈ 45–60 h per expert pair on the same
GPU; a dozen pairs is weeks. Adapter training therefore belongs
behind the active-parameter cap (route to a few experts per token),
on GPU, with usable-tier experts — not on this CPU host.
