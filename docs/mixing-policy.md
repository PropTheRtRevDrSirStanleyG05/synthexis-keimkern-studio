# Mixing policy: single priority, blend when needed

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley, 2026-12-12: *"mixing is just meant to blend intelligence
between seeded models when it is needed, when a single model can
handle it then it can take priority."*

## Why this is the policy, not a fallback

Measured conductor mixing so far loses to single-best at the scale
and tiers tested (trained fused PPL 63.9 vs single 21.4;
`docs/conductor-adapter-training.md`), and the learned gate's
clearest signal was slight expert **suppression** (0.119 → 0.115).
Read correctly, the gate was learning Stanley's rule on its own:
the single model usually suffices. The policy promotes that
suppression to a first-class, learned prior instead of fighting it.

Mixing remains the mechanism for tasks no single seeded model owns:
cross-domain work, unfamiliar territory, and verifier-demonstrated
single-model failure. Whole-backbone routing / single-best is the
default serving mode; blending is the exception with a reason code.

## Implementation

- `src/mixing_policy.rs` — standalone policy (no crate deps).
  - `MixSignals`: single-confidence estimate, JEPA energy,
    cross-domain score, domain bucket.
  - Need score = 0.45·(1−confidence) + 0.30·energy +
    0.55·cross-domain, discounted by the learned suppression prior
    for the domain bucket (cross-domain need is never fully
    suppressed).
  - `decide()`: need < 0.45 → Single (`single-capable`); else Blend
    with dominant-contributor reason (`cross-domain` /
    `high-jepa-energy` / `low-confidence`). Active-byte cap is a
    hard gate (`budget-blocked` → single serves, shortfall logged).
  - `run()`: single-first execution with verifier gate (bar 0.8).
    Verifier pass → single served, suppression prior strengthens.
    Verifier fail → blend rescue; blend served only if it verifies
    **better** than single — blending can rescue, never degrade.
    Direct blend (pre-demonstrated need) skips the single run.
  - Alpha scales with need: threshold-edge ≈ 0.25·alpha_max,
    extreme need = alpha_max (default 0.25). Marginal need whispers.
  - `conductor_plan()`: alpha + mixed-layer fraction for
    `ConductorConfig` (single = alpha 0, fraction 0 — pure host).
  - Stats: single/blend served, direct vs rescue, rejected-worse,
    budget-blocked, blend share (`panel_line()` for GUI).
- `src/cascade.rs` — `MixingExpert<S, B>` wraps the expert tier:
  `single` = single-best seeded model, `blend` = conductor-blended
  pair, verifier closure, router-supplied confidence/JEPA-energy
  fields, cross-domain heuristic from query text. Resident bytes =
  single working set + policy state (blend streams on need).
  Policy included via `#[path]` until integration registers
  `pub mod mixing_policy` in lib.rs (parallel rounds own lib.rs).

## Conductor wiring (integration)

Per request: `let plan = policy.conductor_plan(&signals, blend_bytes);`
then `cfg.alpha = plan.alpha`,
`cfg.max_mix_layers = Some((plan.mix_layer_fraction * layers) as usize)`
(None/0 for single). JEPA layer gate still picks which layers mix;
policy decides whether/how much. Learned per-layer gate suppression
and policy suppression prior are the same signal at two granularities
— feed observed outcomes to both.

## Tests

- `rustc --edition 2021 --test src/mixing_policy.rs` — 12/12:
  single priority, need triggers, alpha scaling/cap, budget block,
  verifier pass/rescue/never-degrade, direct blend, suppression
  learning (incl. cross-domain override), conductor plan purity,
  cross-domain heuristic, blend-share stats.
- Cascade tests: `mixing_expert_single_priority_and_rescue`,
  `mixing_expert_cross_domain_blends_directly`.

## Honest limits

- Signals are estimates: confidence/JEPA-energy quality bounds
  policy quality. Cross-domain score is a keyword heuristic until a
  learned router replaces it.
- Verifier is only as good as its scorer; default accept-all means
  blending triggers on pre-need only.
- Suppression prior is per-bucket EMA, not per-task; bucket design
  is integration's call.
- Policy does not make blending good — it makes blending rare,
  reasoned, and never worse than single by verifier construction.
  Blend quality itself remains the conductor-training problem
  (usable-tier experts, GPU-scale adapter training).
