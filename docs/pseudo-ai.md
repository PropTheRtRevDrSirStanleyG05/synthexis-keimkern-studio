# Pseudo-AI harness tiers

Stanley (2026-12-12): "Any more Pseudo-AI things that can be added to the
harness to keep reliance on the real generated AI low?" → "add them all."

Implemented in `src/pseudo_ai.rs` (standalone, no crate deps), wired into
the predictive cascade as **Tier::Pseudo** between rules and ngram
(`src/cascade.rs`, engine in `Thresholds::pseudo`, ablation switch
`pseudo_enabled`, confidence bar `pseudo_conf_min=0.8`). Every mechanism
answers only exactly or above its bar; otherwise it declines and the
cascade escalates (fail-upward). Nothing here generates text freely:
outputs are computed, looked up, extracted, filled, or classified.

## Pitch table — every idea, verdict

| Idea | Verdict | Implementation |
|---|---|---|
| Symbolic math | **in** | recursive-descent parser: `+ - * / ^ % !`, functions (sqrt/abs/ln/log/sin/cos/tan/floor/ceil/round/exp/min/max), constants, implicit multiplication, percent-of, gcd/lcm, primality, fraction simplify, linear solve (linearity verified at x=2, nonlinear declines), polynomial derivative |
| Unit conversion | **in** | length/mass/time/data (SI + IEC KiB/MiB/GiB)/volume table with dimension check (km→kg declines), temperature C/F/K |
| Date arithmetic | **in** | civil-date algorithms: weekday, days-between, date ± days, leap year; invalid dates (2026-02-31) rejected by round-trip |
| Regex/grammar extraction | **in** | hand scanners (no regex dep): emails, urls, IPs (octet-validated), hex colors, ISO dates, numbers, hashtags, mentions |
| Template/slot filling | **in** | registered templates, `name=value` slots, positional fill; builtins greeting/email/commit/bug-report |
| BM25 search docs/code | **in** | BM25 (k1=1.5, b=0.75) index; explicit `search:` or strong-margin natural match only |
| Embedding search | already | TF-IDF retrieval tier + JEPA/HDC latents in cascade; BM25 is the lexical complement |
| Spell rules | **in** | Damerau-Levenshtein ≤2 over vocab (transposition = 1: recieve→receive), deterministic tie-break |
| Grammar rules | **in** | doubled-word removal, a/an agreement, punctuation spacing, sentence capitalization |
| Code formatters | **in** | brace-indent formatter; external formatters via `CodeOracle` trait |
| Linters | **in** | delimiter balance (string-aware), trailing whitespace, line length, mixed tabs/spaces |
| Type checkers | **in (simple)** | `let x: T = literal` mismatch detection; real checkers (rustc/tsc) via `CodeOracle` + sandbox execution |
| Test-runner feedback | **in** | parses passed/failed counts + first failure from test output; running tests stays sandbox-owned |
| Deterministic planners | **in** | A* grid pathfinding; HTN-style decomposition templates (deploy/backup/migrate/release) |
| Rule engines | **in** | forward chaining to fixpoint; "can we conclude X" |
| Decision trees | **in** | ID3 (information gain) training + classification |
| Markov/ngram | already | cascade suffix/ROSA tier |
| Compression classification | **in** | greedy LZ77 length + normalized compression distance vs class exemplars, margin-gated |
| Dictionary lookup | **in** | registered definitions |
| Knowledge graph | **in** | (subject, predicate) → object triples, "what/who is the P of S" |
| Calendar/contacts | **in** | deterministic date/contact lookup (no match on a valid date = "no events", exact) |
| Shell/tool macros | **in** | macro expansion only — **never executes**; execution stays in tool sandbox with approval |
| Diff/patch appliers | **in** | unified-diff apply with context/removal verification, overlap refusal |
| JSON-schema validators | **in** | own JSON parser + schema subset (type/required/properties/items/enum/min/max/minLength/minItems), path-qualified violations |
| Citation checkers | **in** | cited-vs-listed reference cross-check |

Not feasible as pseudo-AI (needs generated AI or external data, by
design): open-ended writing, novel reasoning, live web facts, image
understanding. Those escalate — that is the point of the tier.

## Safety shape

- Macros expand to text; nothing executes. Code oracles return verdicts;
  running external tools is `tool_sandbox` territory (allowlist, bwrap,
  approval ledger).
- Exact mechanisms report confidence 1.0 and get memoized by cascade
  cache like other confident answers. Fuzzy ones (BM25 natural match,
  compression classify, HTN templates, decision tree) report <1.0 and
  must clear `pseudo_conf_min`.
- Declining is a feature: dimension mismatch, invalid date, nonlinear
  equation, unknown word — all escalate instead of guessing.

## Measured

Bench: `examples/pseudo_ai_bench.rs` (37-query workload, one+ per
mechanism + 4 novel must-escalate; deterministic core/expert stubs;
pseudo on/off ablation):

- Pseudo OFF: correct 8/37, **expert wakes 34**, core 1.
- Pseudo ON: correct **37/37**, **expert wakes 4** (only the novel
  must-escalate queries), pseudo tier resolves 32, rules 1.
- Pseudo resident **10,097 B** with bench registries + builtin spell
  vocab/templates/macros — vs 1 GiB expert stub working set.
- Latency ~3.1 ms/req under heavy parallel host contention (same-run
  relative only; spell scan + gate seeding dominate, not mechanism
  cost). Mechanism counts: symbolic-math 6, unit-date 5, code-oracle 3,
  extraction 2, json-schema 2, all others 1 each (20 mechanisms fired).

Rerun with
`rustc -O --edition 2021 examples/pseudo_ai_bench.rs -o /tmp/pab && /tmp/pab`.

Tests: `rustc -O --edition 2021 --test src/pseudo_ai.rs` — 8 passed /
0 failed (math, units/dates, extraction/templates/macros,
search/dict/KG/calendar/contacts, spell/grammar/code-oracles,
planners/rules/tree/compression, JSON/diff/citations, declines-unknown).
Cascade: pseudo tier + ablation test in `src/cascade.rs`.

## Honest limits

- Payload mechanisms accept explicit shapes ("extract emails from:",
  "spellcheck:", "classify k=v", "search:"); natural phrasing is
  rewritten into those shapes by the intent router
  (`src/natural_intent.rs`, docs/natural-intent.md) with confidence,
  ambiguity-margin and anti-hijack declines. Paraphrases outside its
  pattern vocabulary still escalate.
- Spell vocab is a small builtin set; integration loads a real wordlist
  (resident bytes scale ~word length + 24 B/word, reported honestly).
- BM25/dictionary/KG/calendar/contacts are only as good as registered
  data; empty registries decline.
- Formatter/typechecker are shape-level, not language-complete;
  `CodeOracle` is the seam for rustc/clippy/tsc/prettier verdicts.
- Workload is synthetic and mechanism-shaped by design; real expert-wake
  reduction depends on traffic mix. The ablation shows the mechanism,
  not a traffic forecast.
