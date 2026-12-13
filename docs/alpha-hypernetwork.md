# Alpha-hypernetwork: per-role alpha mixtures over the shared seed basis

Stanley approved 2026-12-11: hypernetwork generates alpha coefficients per
role/task, not just gate offsets.

## Design

- **Delta/FiLM, not full alpha.** For each projection `spec` (14 total:
  StateMatrix/TTT/GatedDeltaNet q/k/v/gate, SuLoRA router, head) and each
  basis index `k`, the role latent generates `(gamma, beta)`:
  `alpha_eff[spec,row,k] = gamma[spec,k]*alpha[row,k] + beta[spec,k]*alpha_scale(spec)`
  where `alpha_scale = gain/sqrt(cols)*1.41` (typical alpha magnitude).
  Same seed basis for every role; only the mixture changes. This is FiLM
  conditioning (Perez et al. 2018) applied to PRANC coefficients instead of
  activations, composing with the existing gate/candidate-scale conditioner.
- **Per-projection granularity** (not per-row): per-row generation would
  cost rows*basis_k outputs and blow the payload; per-projection/per-basis
  is where role specialization (chat vs code vs tool vs text) plausibly
  lives — which basis components each projection leans on.
- **Low-rank generator**: role latent (role_dim) -> tanh hidden R
  (`cfg.alpha_hyper_rank`) -> 2*14*basis_k outputs.
  Params = role_dim*R + R + R*outs + outs. At role_dim=8, R=4, basis_k=8:
  1,156 params = 4,624 B. Per-role separate alphas would cost
  roles*sum(rows)*basis_k params (orders of magnitude more).
- **Zero-init identity**: W2/biases zero => gamma=1, beta=0 at init.
  Enabling it on an existing checkpoint layout (generator appended at end
  of params) preserves behavior exactly at init (tested: loss identical).
- **Checkpoint**: `alpha_hyper_rank>0` writes KEIMKRN3 magic with rank in
  header; legacy KEIMKRN2 checkpoints load with rank 0 unchanged (tested).
- **Inference**: gates computed once per role/state (new_state / role
  switch in generate_streaming), applied inside matvec_infer; basis tiles
  still generated row-by-row and discarded. No per-token generator cost.
- **Training**: per-role materialized matrices + per-role dW, gradients
  flow through gates into generator and role latent (gradient-checked,
  train/infer parity asserted). Train-only memory grows by roles x dense
  matrices; inference footprint unchanged apart from gate vector.
- BPE token-level, full Chimera, looped passes unchanged. 8GB/VRAM:
  generator is a few KB; gates are 14*basis_k pairs per agent.

## Ablation

Runner: `examples/alpha_hyper_ablate.rs` (hidden 64, basis_k 8, rank 0 —
the PRANC-ablation config — vocab 512, matched steps/data/seed; gate arm
gets +2 emb_dim to byte-match generator params; per-role separate models
are the upper bound at 4x system bytes/compute).

Measured 2026-12-12, 150 steps, batch 32, held-out 480 tasks
(chat n=322, code n=100, tool n=58, text n=0 in this generator):

| arm | learned B | held loss | chat | code | tool |
|---|---|---|---|---|---|
| gate-only (emb_dim 18, byte-matched) | 87,708 | **3.3194** | **3.7977** | 1.4054 | **3.7150** |
| alpha-hyper R=4 (generator 4,624 B) | 88,236 | 3.3802 | 3.9607 | **1.1614** | 3.7496 |
| per-role separate (upper bound, 3 models) | 250,836 total | — | 3.7104 | 0.6384 | 2.7632 | |

Honest read: alpha-hyper did NOT win overall at this scale/steps — worse
held-out loss (+0.061) and chat (+0.163), better code (-0.244), tool
~flat (+0.035). Gates did move (mean |gamma-1| 0.14-0.26, |beta|
0.08-0.15 by role, code largest), so the mechanism trains and specializes,
but at 150 steps the shared-alpha interference cost on chat outweighs the
code gain. Separate per-role models remain the upper bound on every role
(chat 3.7104, code 0.6384, tool 2.7632) at 3x system bytes — alpha-hyper
closes part of the code gap (1.4054->1.1614 toward 0.6384) but none of
the chat/tool gap at this scale. Gen speed ~equal (12 vs 13 chars/s under shared load; gates
are per-role, not per-token). Next candidates: longer training, larger R,
code/tool-weighted role mix, per-row factors. Default remains gate-only
(alpha_hyper_rank=0) until a scaled run wins.

## Limits

- Gates are shared across rows within a projection; row-level role
  specialization still needs separate alphas or larger R with row factors.
- Directional small-scale numbers only; scaled-config confirmation pending.
