# Pseudo-AI round 2 — 25 more mechanisms

Stanley (2026-12-12 19:44 PST): "Add all" — with his correction
19:46 PST: **except spam/abuse filters; local tool, no moderation
filters.** Naive Bayes spam was removed before landing; the other
25 pitched mechanisms are in.

Modules (standalone, no crate deps, fail-upward like `pseudo_ai.rs`):

- `src/pseudo_more_symbolic.rs` — FSM dialogue scripts (stateful
  support/onboarding), regex synthesis (verified vs examples),
  program enumeration synthesis (smallest exact), SAT (DPLL),
  WalkSAT-style randomized local search, SMT-lite difference logic,
  minimax/alpha-beta tic-tac-toe,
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

## Added after the original 25-mechanism pass

- `src/pseudo_csp.rs` adds finite-domain constraint satisfaction: AC-3
  propagation plus MRV backtracking, with equality, inequality, and
  `all-different` constraints. This is a no-training mechanism, uses an
  explicit `csp:` payload, and was not part of the historical measurements
  below; see [pseudo-csp.md](pseudo-csp.md) for syntax and bounds.
- `src/pseudo_bayes.rs` adds bounded exact Bayesian-network inference from
  user-supplied priors, conditional probability tables, evidence, and a query
  variable, plus separate likelihood-weighting posterior sampling for larger
  joint state spaces. Both use no training and are not in the historical
  measurements; see [pseudo-bayes.md](pseudo-bayes.md) for syntax, limits, and
  the boundary that exact and sampled answers depend on supplied probabilities.

`src/pseudo_more_symbolic.rs` also adds bounded WalkSAT-style randomized SAT
search alongside DPLL. It returns only a satisfying assignment verified
against the original formula; exhausting its step/restart budget declines
without claiming UNSAT. The explicit `walksat:` form accepts steps, restarts,
noise, and a reproducibility seed. This mechanism is outside the historical
benchmark figures above.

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
- `lib.rs`: the round-two specialist modules plus the public CSP and Bayesian-network modules are available to callers.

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

## Additional reasoning suite

`src/pseudo_more_reasoning.rs` adds thirteen bounded, training-free solvers:
HMM Viterbi decoding, finite-MDP value iteration, exact 0/1 knapsack,
minimum-cost assignment, Quine–McCluskey Boolean minimization, weighted
Dijkstra paths, global sequence alignment, two-variable linear programming,
convex hull, point-in-polygon, exact integer segment intersection, critical-path
scheduling, and positive function-free Datalog. The public API and cascade both dispatch these explicit
prefixes through the existing Pseudo-AI tier; unsupported, malformed,
oversized, cyclic, or unbounded cases decline upward. Formats and limits are
in [pseudo-reasoning.md](pseudo-reasoning.md).

The algorithms compute exactly (or to a stated numeric tolerance) relative to
the model and values supplied by the caller. They do not estimate missing
probabilities, durations, utilities, costs, or real-world facts. These new
mechanisms have module-level tests; they are not part of the earlier round-two
benchmark figures above.

## Additional formal-analysis and planning mechanisms

`src/pseudo_abstract.rs` adds integer interval abstract interpretation for
explicit expression/range inputs, including possible division-by-zero and
overflow findings. `src/pseudo_formal.rs` adds grounded STRIPS-style shortest-
plan search plus finite-state `AG`/`EF` checking with witness/counterexample
paths. These are deterministic, no-training solvers, dispatched through the
regular cascade and API; bounds, syntax, and interpretation limits are in
[pseudo-formal.md](pseudo-formal.md).
They are not included in the historical 25/28 coverage or 46,756-byte totals.
`src/pseudo_equality.rs` adds bounded congruence-closure equality for ground
terms with uninterpreted functions; it distinguishes “not entailed” from
“unequal.” See [pseudo-equality.md](pseudo-equality.md). It is also outside the
historical benchmark and memory totals.


## Additional bounded formal and graph algorithms

`src/pseudo_foundations.rs` adds seven explicit-prefix mechanisms across six families: CNF grammar recognition/counting, DFA minimization, bounded Petri-net reachability and deadlocks, tolerance-aware linear solving, maximum flow/minimum cut, and Kruskal minimum spanning forests. They are dispatched through the same Pseudo-AI routes and resident-memory accounting; syntax and per-method bounds are in [pseudo-foundations.md](pseudo-foundations.md). These are deterministic additions, not a limit on the broader training-free Pseudo-AI scope, which may also include stochastic inference and search without weight training.
