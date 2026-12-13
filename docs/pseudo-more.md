# Pseudo-AI round 2 — 25 more mechanisms

Stanley (2026-12-12 19:44 PST): "Add all" — with his correction
19:46 PST: **except spam/abuse filters; local tool, no moderation
filters.** Naive Bayes spam was removed before landing; the other
25 pitched mechanisms are in.

Modules (standalone, no crate deps, fail-upward like `pseudo_ai.rs`):

- `src/pseudo_more_symbolic.rs` — FSM dialogue scripts (stateful
  support/onboarding), regex synthesis (verified vs examples),
  program enumeration synthesis (smallest exact), SAT (DPLL) +
  SMT-lite difference logic, minimax/alpha-beta tic-tac-toe,
  expert systems (cited rules; computer/home-repair, never medical
  diagnosis), IFTTT workflow rules, SQL template generation
  (schema-validated), music theory, chemistry (molar mass,
  equation balancing).
- `src/pseudo_more_ml.rs` — anomaly detection, forecasting
  (Holt + trend), collaborative filtering, language ID
  (char-trigram en/es/fr/de/pt), LDA topics (Gibbs), k-means,
  PCA, PageRank + BFS shortest path, PPM prediction, genetic
  programming.
- `src/pseudo_more_media.rs` — classical CV (Sobel edges, NCC
  template match), audio fingerprint (Goertzel spectral peaks,
  shift-invariant hash), data cleaning (CSV dedupe/type/fill),
  chart generation (ASCII + SVG), physics sim (projectile,
  pendulum, free fall, circular orbit).

## Wiring

- Cascade: same `Tier::Pseudo` after round-1 pseudo, same
  `pseudo_enabled` ablation switch and `pseudo_conf_min` bar;
  symbolic engine (FSM session) lives in
  `Thresholds::pseudo_symbolic`. An active FSM session never
  hijacks unrelated queries: payload shapes (`anomalies: ...`)
  and long non-matching queries decline with session preserved;
  short bare replies get the reprompt.
- API: chat cascade tries round-2 after round-1; explicit tool
  `pseudo_more` and endpoint `POST /v1/orion-synthexis/more`
  `{query}`; tier attribution unchanged (`tier: "pseudo-ai"`,
  mechanism named, `expert_wakes: 0`).
- `lib.rs`: all three modules public.

## Measured

- Standalone tests: ML 12/12, symbolic 14/14, media 8/8.
- Bench `examples/pseudo_more_bench.rs` (28 queries: one per
  mechanism + 3 novel must-escalate, through the real cascade):
  pseudo OFF resolved 0/28, expert wakes 28; pseudo ON resolved
  **25/28** (all 25 mechanisms), expert wakes **3** (only the
  novel queries). Pseudo tier resident total **46,756 B**
  (round 1 + tools + round 2) vs 1 GiB expert stub.
- Synthetic mechanism-shaped queries; wake reduction shows
  mechanism coverage, not a traffic forecast. Payload-shape
  queries (`forecast: ...`, `sql users(...): ...`) are explicit;
  natural phrasing routes into them via `src/natural_intent.rs`
  (docs/natural-intent.md).
