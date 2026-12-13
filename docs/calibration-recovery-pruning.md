# Calibration seedify: GPTQ/AWQ, recovery LoRA, structured pruning

Question (Stanley, 2026-12-12): the seedified library plan is ~262 GB raw
at 3 bpw / ~238 GB entropy-stacked / ~195 GB if attention-strip works,
against a 50–100 GB goal, with a 3 bpw floor for non-native models,
native binary/ternary seeded at native bpw, library kept (no
distill-delete), multiple companies retained. Frontier round
(`docs/seedify-quality-frontier.md`) left calibration as the most
promising open lever: scalar 3-bit RTN is garbage (PPL 622 vs 22.0 orig),
entropy-coded 4-bit is usable at 3.24 effective bpw (PPL 28.7), and
seed-basis 3 bpw is archive tier. This round measures the three
calibration levers on SmolLM2-135M:

1. **GPTQ/AWQ calibration seedify** — activation-aware quantization.
2. **Recovery fine-tuning after seedify** — LoRA-style low-rank residual
   trained on calibration text (closed-form optimum of the layer-output
   distillation objective; see blockers for LM-loss fine-tuning).
3. **Structured pruning + seedify** — whole MLP neurons / attention
   heads removed by calibration importance, remainder at ≥3 bpw nominal.
   Fewer params is the only shrink that respects the 3 bpw floor without
   relying on entropy coding below it.

## Method

- Source weights: 6 bpw keimseed reconstruction of SmolLM2-135M
  (cosine 0.9953 vs original, generates exactly; teacher round). All
  deltas are against this reconstruction, not the original checkpoint.
- Calibration: 2×64 = 128 tokens of repo-docs prose, spread across the
  corpus. Small by GPTQ standards (128×2048 for 7B models); results are
  a lower bound on what more calibration data would give, and the
  Hessian is rank-deficient for `down_proj` (input 1536 > 128 samples),
  handled by 1%-of-mean-diagonal damping. Host CPU was heavily shared
  with parallel rounds; 128 tokens was the feasible budget.
- GPTQ: sequential layer-wise — calibration residual stream propagates
  through already-quantized layers, per-linear Hessian `H = X^T X` from
  actual quantized-model inputs, Cholesky error feedback, static groups
  of 64 along the input dim. Symmetric codes (levels −3..3 at 3-bit)
  unless noted: asymmetric min/max codes measured symbol entropy 3.73
  at 4-bit vs 3.14–3.43 symmetric, so asymmetric loses on effective
  bpw after entropy coding despite finer levels. **Damping must scale
  with Hessian rank deficiency**: textbook 1% damp at 128 calibration
  tokens (inn 576/1536) exploded in the Hessian null space (PPL
  4×10¹⁰; synthetic held-out layer error 16× RTN). Measured fix:
  `damp = clamp(inn/tokens × 0.25, 0.01, 2) × mean(diag H)` (synthetic
  error 0.55–0.69× RTN). Same damping in the LoRA whitening.
- AWQ: per-linear alpha grid {0, .25, .5, .75, 1} on
  `s_j = mean|x_j|^alpha`, diagonal-Hessian objective
  `Σ_j H_jj ||E[:,j]||²` (cross terms dropped for CPU; alpha ranking
  preserved in selftest). Scales fold into the preceding norm in
  deployment; counted anyway.
- Recovery LoRA: rank-r residual `B A` minimizing `||(E − B A) X||_F`,
  `E = W_orig − W_quant`, closed form via whitened SVD
  (`H = L L^T`, SVD of `E L`). Factors RTN-quantized to 4-bit before
  forming the product, so storage accounting is honest. Applied inside
  the same sequential pass, so later layers see recovered activations.
  Randomized rank-r SVD (oversample 8, 2 power iterations; identical
  selftest error to full SVD).
- Pruning: MLP neuron score `mean|silu(gate)·up| · ||down[:,j]||` on
  calibration data; top-k kept per layer, rest zeroed (identical math
  to removal; accounting counts removal). Then GPTQ on the remainder.
- Embedding (tied lm_head, no input Hessian): RTN group-64, 4-bit in
  calibrated configs (embedding-only 3-bit was PPL 60.5 in frontier).
- Metric: PPL on held-out steam-engine paragraph (first 80 tokens;
  frontier orig 22.0 on the full paragraph) + second held-out paragraph
  (64 tokens, tide pools, not in calibration) + greedy generation.
- Effective bpw: measured order-0 symbol entropy + 0.07 scale bpw
  (frontier log-scale estimate at g64), weighted over original param
  count; pruned params excluded from storage. Library GB scales
  linearly from 262 GB at 3.0 bpw.
- Code: `src/calibration.rs` (standalone, `rustc --test`, 6/6) mirrors
  the algorithms; `examples/calibration_seedify.py` is the measured
  harness (numpy, no torch). Raw results: `docs/calibration-results.json`.

## Results

| Config | Eff. bpw | Library GB* | PPL† | PPL2† | Generation |
|---|---|---|---|---|---|
| Original (6 bpw recon) | 6.00 | 524 | 38.0 | 131.8 | coherent |
| RTN 3-bit asym g64 | 2.75 | 240 | 1,605 | 2,864 | garbage |
| RTN 4-bit asym g64 | 3.81 | 333 | 74.3 | 320 | usable |
| GPTQ 3-bit sym, damp 1% | 2.68 | 234 | 4×10¹⁰ | 3.5×10¹⁰ | catastrophe |
| GPTQ 3-bit sym + emb4 | 2.54 | 222 | 6,445 | 24,838 | garbage |
| AWQ 3-bit sym + emb4 | 2.53 | 221 | 444 | 1,725 | degraded |
| AWQ 3-bit + LoRA r16 recovery | 2.68 | 234 | 235 | 771 | coherent-ish, short |
| AWQ 4-bit sym + emb4 | 3.46 | 302 | 76.7 | 236 | coherent |
| Prune MLP 20% + RTN4 asym | 2.91 | 254 | 270 | 844 | garbage |
| Prune MLP 20% + AWQ4 sym | 2.64 | 230 | 258 | 929 | garbage |
| Seed 3 bpw recon (cos 0.915) | 2.73 | 239 | 1.17×10⁷ | 3.2×10⁷ | garbage |
| Seed 3 bpw + LoRA r16 recovery | 2.89 | 252 | 53,983 | 76,043 | garbage |

*Library GB = 262 × eff_bpw/3. †PPL on truncated held-out paragraphs
(80/64 tokens); orig 38.0 here vs frontier 22.0 on the full paragraph —
compare within this table, not across docs. Raw JSON:
`docs/calibration-results.json`.

## Interpretation

1. **Calibration does not make 3-bit usable at 135M** (at 128
   calibration tokens): AWQ 3-bit PPL 444 and GPTQ 3-bit 6,445 vs orig
   38 and usable-tier ~75. AWQ ≫ GPTQ here — GPTQ's error feedback
   through a rank-deficient, domain-shifted Hessian hurts more than it
   helps at this scale/calibration size, even with rank-aware damping.
   This does not contradict GPTQ's record at 7B+ with 128×2048
   calibration; it says the small-model + tiny-calibration corner is
   hostile. More calibration data is the first thing to retry.
2. **Recovery LoRA helps, not enough.** AWQ3 + r16 residual: PPL
   444 → 235 (+0.15 eff bpw, generation becomes locally coherent).
   Seed3 + r16: PPL 1.17×10⁷ → 53,983 (217×) but still garbage — a
   rank-16 residual cannot rebuild a seed-basis reconstruction that
   starts at cosine 0.915. Closed-form layer-output recovery is not a
   substitute for LM-loss fine-tuning (unmeasured, see blockers), and
   neither rescues an archive-tier base at this rank.
3. **Structured pruning 20% MLP without recovery destroys quality**
   (AWQ4 76.7 → prune+AWQ4 258; RTN4 74.3 → 270) while saving only
   11.8% of params (eff bpw 3.46 → 2.64). Pruning must ship with
   recovery fine-tuning to be viable; prune+LoRA combined is the
   obvious next measurement. Head pruning was implemented in the
   harness but not measured (CPU).
4. **No usable tier below ~3.4 eff bpw in this round.** Best usable:
   AWQ4 sym 3.46 eff bpw / 302 GB library-equivalent, PPL 76.7 —
   *above* the frontier entropy-coded 4-bit tier (3.24 bpw / 283 GB,
   usable), because AWQ4 symbol entropy here (3.43) exceeds frontier
   scalar-4 entropy (3.18). Calibration as measured does not beat the
   frontier tier, and nothing here approaches the 50–100 GB goal
   (which needs ~0.6–1.1 eff bpw at usable quality — attention-strip
   + conductor territory, or much larger models tolerating low bits,
   or accepting archive tier for the bulk).
5. **What would change the answer**, in expected-value order:
   (a) real calibration sets (≥128×2048 tokens, in-domain per family)
   for GPTQ/AWQ — the 128-token budget is this round's biggest
   caveat; (b) LM-loss recovery fine-tuning of LoRA+norms after
   AWQ3/prune (the closed-form residual is its initialization);
   (c) prune+recovery combined, gentler prune (10%) with head pruning;
   (d) repeat at 360M–1B+ where 3-bit tolerance is known to improve;
   (e) mixed allocation (AWQ4 MLP + AWQ3 attention/embedding) to land
   ~3.0 eff bpw usable, spending the entropy saving where sensitivity
   is lowest (frontier sensitivity order: MLP > embedding > attention).

## Blockers / not measured

- **LM-loss recovery fine-tuning** (true quantization-aware FT of the
  LoRA factors + norm gains on calibration text, QLoRA-style): no torch
  on this host; a numpy manual-backprop transformer trainer is feasible
  but was not built under parallel-round CPU load (load 8–22 on a
  1.5-CPU cell; each config below took minutes of wall time). The
  closed-form residual is the exact optimum of the layer-output
  distillation objective, so LM-loss FT starts from there and can only
  improve held-out PPL in principle — magnitude unmeasured.
- **SmolLM2-360M**: no weights on disk (teachers dir has only 135M).
  Frontier scale check stands: 360M scalar-3 still garbage (421.9),
  scalar-4 usable (27.1). Whether GPTQ-3 crosses to usable at 360M is
  unmeasured here.
- **GPTQ+LoRA and prune+LoRA combined**: implemented, not measured
  (CPU quota; AWQ+LoRA and seed3+LoRA bound the recovery effect).
- **Host CPU**: numpy links reference BLAS (~0.7 GFLOPS) and the agent
  CPU share was ~0.3 core under parallel rounds; each config took
  3–20 min wall. A cache-blocked sgemm preload (scratch, not shipped)
  and the C GPTQ loop (`examples/gptq_accel.c`, shipped) were needed
  to finish the table at all.
- **Calibration size**: 128 tokens. More calibration (and in-domain
  calibration text per model family) should improve GPTQ/AWQ/LoRA;
  treat PPLs as pessimistic.
- **Format**: no `.keimseed` geometry change (G128 stream owns that).
  Calibration output is a sidecar per tensor — method, bits, group,
  AWQ alpha, LoRA rank/factor-bits, prune keep-indices — documented in
  `src/calibration.rs`. lib.rs/CLI wiring deferred (parallel edits).
- **Policy note**: GPTQ/AWQ at 3-bit codes entropy-code below 3
  effective bpw. If the 3 bpw floor is read as effective rather than
  nominal, the saved bits should be spent back (LoRA residual, 4-bit
  MLP) to land at ~3.0 effective with much better quality than seed-3
  archive tier at the same bytes — the table's LoRA rows show that
  trade directly.
