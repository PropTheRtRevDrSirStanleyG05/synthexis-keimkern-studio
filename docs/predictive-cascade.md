# Predictive cascade before Orion-Synthexis

Stanley (2026-12-12): rely on predictive mechanisms that aren't technically
AI (or are a different type) before reaching Orion-Synthexis, keeping
overall memory low. Implemented in `src/cascade.rs` (standalone, no crate
deps; `pub mod cascade;` + GUI wiring at integration while parallel rounds
own lib.rs — `panel_lines()` renders the tier indicator/stats rows the egui
panel displays, `>` marks the tier that resolved the last request).

## Tiers (cheapest first, fail-upward on confidence)

| # | Tier | Mechanism | Resident (bench) |
|---|---|---|---:|
| 0 | cache | exact memoization, normalized query, byte-capped LRU | ~29 KB |
| 1 | rules | arithmetic parser, unit conversion, templates | ~2 KB |
| 2 | ngram/rosa | suffix (≤4 tok) continuation counts, non-question prompts only | ~14 KB |
| 3 | hdc | 4096-bit hypervector bind/unbind + cleanup vocab | ~21 KB |
| 4 | retrieval | TF-IDF (stopword-filtered) over doc set | ~3 KB |
| 5 | JEPA gate | novelty energy (unseen-token fraction; integration: latent prediction MSE from per-component heads) decides core vs expert | — |
| 6 | keimkern-core | small procedural core via `Responder` trait | 582,436 B |
| 7 | orion-synthexis | seeded experts, 1–2B active via `Responder` trait | ~1.5 GB working set (stub) |

Confident answers (≥0.9) are memoized, so repeats resolve at tier 0.
Thresholds (`Thresholds::default`): ngram 0.85, hdc 0.25, retrieval 0.45,
core energy max 0.6, core confidence min 0.5. Below bar = escalate, never
guess cheap.

## Measured (synthetic workload, deterministic stubs — mechanics, not model quality)

`examples/cascade_bench.rs`, 1,000 requests/pass ×2 (25% arithmetic,
15% phrase continuation, 15% fact recall, 15% retrieval, 15% familiar-novel,
15% unfamiliar-novel; core stub skill 0.70, expert stub 0.95):

- Pass 1: cascade **95.2% correct vs 94.2% always-expert** (cheap tiers are
  exact where they apply; expert stub errs everywhere at 5%).
- Resolution share over 2,000: cache 34.7%, rules 12.5%, ngram 0.3%
  (repeats memoize before ngram re-fires), hdc 15.0%, retrieval 15.0%,
  core 15.0%, **expert only 7.5%**.
- Per-tier accuracy: rules/hdc/retrieval/ngram 100%, cache 99.0%,
  core 72.7%, expert 95.3%.
- Cheap tiers total **68,328 B resident** vs 1.5 GB expert working set.
  Avg bytes touched/request: 225 MB pass 1 (expert escalations dominate),
  **134 KB pass 2** (memoization) — three orders below always-expert.
- Latency: cache ~1–14 µs, rules ~2 µs, ngram ~6 µs, hdc ~21 µs,
  retrieval ~46–278 µs (host contention), core/expert stub-bound.

## Honest limits

- Workload is synthetic and repeat-heavy by design; real resolution shares
  depend on traffic mix. Quality comparison inherits stub skills.
- JEPA gate is novelty-energy proxy; latent-MSE energy from `src/jepa.rs`
  heads is the integration upgrade.
- Core/expert are traits: wiring real KeimKern generation + combined.rs
  budget selector (1–2B active) is integration work.
- HDC recall degrades with pair count (bundle interference); cleanup
  confidence threshold is the guard. Rules cover arithmetic/units only —
  template library grows per domain.

Tests: `rustc -O --edition 2021 --test src/cascade.rs` — **4 passed / 0 failed**
(tier ordering incl. question-vs-continuation guard, escalation on low core
confidence, cache eviction, arithmetic/units).

## Update 2026-12-12: JEPA latent-predictor gate (supersedes tier-5 row + JEPA limit above)

Tier 5 is no longer the novelty-energy proxy. `JepaGate` in
`src/cascade.rs` is a latent predictor in the JEPA sense: the prompt is
embedded HDC-style (bipolar hashed token vectors, normalized sum,
`LATENT_DIM=32`); context = embedding of the known-vocab tokens in the
prompt's first half (unknown tokens masked out of context, UNK-style, but
present in the target) plus 8 scalar context features (bias, unseen-token
fraction, ngram/hdc/retrieval confidences at the gate point, length,
digit fraction, question flag). A linear predictor (40x32) maps context
to the full-prompt latent; **energy = relative latent MSE**
`||pred-target||^2/||target||^2`. Energy above the calibrated threshold
skips the core straight to experts; core-confidence escalation below the
gate is unchanged.

- **Seeding**: from the cascade's own material — retrieval docs, longest
  suffix phrases, familiar vocabulary — plus 384 deterministic random
  combos of known vocab (novel arrangements of familiar tokens, the
  core's expected input class), 25 SGD epochs. `seed_gate()` pre-warms;
  `ask()` seeds lazily otherwise. With nothing to seed from, the gate
  stays unseeded and the novelty proxy decides (`core_energy_max`) until
  64 non-expert resolutions bootstrap it.
- **Calibration**: threshold = mean + 1.5 sd of energies on a held-out
  familiar-combo stream at seed time (never trained on, so it reflects
  novel-familiar prompts, not memorized seed prompts), then EMA-tracked
  over core-accepted energies, floored at 0.7x the seed threshold —
  unanchored, the threshold chased in-sample energy deflation
  (0.641 -> 0.249 in the bench) and started escalating ordinary familiar
  prompts; anchored, bench routing matches the proxy exactly.
- **Online update**: only core-accepted requests train the predictor and
  recalibrate. Expert-escalated requests never train it (training on them
  teaches the gate to accept what it escalated — feedback collapse);
  their repeats are cache-memoized instead. Known vocab grows (cap 8192,
  digit tokens excluded as open-class) with core-accepted prompts.
- Gate state lives in `Thresholds::gate` so existing `Cascade`
  struct-literal construction (bench, integration) keeps compiling.

Measured (synthetic mix, deterministic stubs; host heavily contended by
parallel rounds, so latencies are same-run relative, not absolute):

- Escalation accuracy, 150 familiar-novel + 150 unfamiliar:
  **latent gate 100% / 100%, novelty proxy 100% / 100%** — the proxy was
  already perfect on vocab-novelty classes; the gate matches it while
  giving a graded, calibrated, adaptive energy (mean energy
  familiar-novel 0.389, mixed familiar/unseen 0.513, unfamiliar 0.989,
  seed threshold 0.626). It does not beat the proxy on this mix and is
  not claimed to.
- Unmodified `examples/cascade_bench.rs`: pass 1/2 **95.2% / 95.2%**
  (identical to proxy baseline), expert share **7.5%**, pass-2 avg bytes
  touched 134,873 (baseline 133,650; delta = gate bytes on core/expert
  touches). Gate accepted 300 / escalated 150 over the bench.
- Gate resident **8,153 B** (5,120 B predictor + vocab); counted in
  `resident_bytes()` and in `bytes_to_tier` for core/expert, shown as a
  `jepa-gate` row in `panel_lines()`.
- Gate eval latency ~12x the novelty proxy same-run (~57 us vs ~4.7 us
  under contention; both are tokenize+hash dominated at this size, the
  predictor itself is 1,280 MACs). One-time seed ~0.2-0.6 s under the
  same contention (~10k predictor updates); pre-warm with `seed_gate()`.
- Online update check: 30 core-accepted repeats of one prompt lowered
  its energy 0.503 -> 0.347; 10 expert escalations of a novel prompt
  left its energy bit-identical (anti-collapse).

Honest limits: seed combos are random familiar-token arrangements, so
the gate detects distribution/vocab novelty, not word-order incoherence
(scrambled familiar tokens read as familiar — same blind spot as the
proxy, by construction of the seed class). A permanently shifted traffic
distribution the core never gets to try will keep escalating until the
vocab/corpora are re-seeded; that is the anti-collapse tradeoff, taken
deliberately. Predictor is linear over hashed embeddings — wiring the
real per-component JEPA heads from `src/jepa.rs` as the latent source is
the integration upgrade, same energy/threshold interface.

Tests: `rustc -O --edition 2021 --test src/cascade.rs` — **8 passed /
0 failed** (4 original + latent-vs-novelty synthetic mix, online
update/anti-collapse, unseeded fallback, seed determinism).

## Update 2026-12-12: pseudo-AI tier (Tier::Pseudo, between rules and ngram)

Deterministic/classical mechanisms before generated AI — symbolic math,
units/dates, extraction, templates/macros, BM25, dictionary/KG,
spell/grammar, code oracles, A*/HTN planners, rule engine, decision
tree, compression classification, calendar/contacts, JSON-schema,
citations. Full pitch table + limits: `docs/pseudo-ai.md`. Bench
ablation (37 queries): expert wakes 34 -> 4, correct 8/37 -> 37/37,
pseudo resident 10,097 B. Ablation switch `thresholds.pseudo_enabled`.
