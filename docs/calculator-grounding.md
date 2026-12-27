# Calculator stage: grounding in the unified executive (2026-12-25)

Stanley's ruling: implement the STANBEYOND Labs Calculator into the
Pseudo-AI "not as a callable tool but as an active part of the
Pseudo-AI doing accurate calculations to ground it and prevent
hallucinations." No tool-call round trip; no model discretion about
whether to compute. Per Stanley's 2026-12-26 framing, the calculator
is a stage of the one unified executive architecture (Pseudo-AI +
calculator + 100M reasoning core: perception (including calculator
numeric perception) → the 100M reasoning core → candidate generation
→ verification → selection), which reads/writes the Chimera Memory
Layers shared across all tiers (Tier 1 executive, Tier 2
No-Auth/BYOK, Tier 3 GGUF) via the `ChimeraState` bus:
it supplies numeric perception at the front of the pipeline and the
numeric verification gate near the end, and its verified traces are
captured into that shared cross-tier Chimera memory (trace
capture/apply preserved). It is not an optional
bolt-on or a sidecar beside Pseudo-AI/the reasoning core, and Chimera
is not absorbed solely into Tier 1;
its on/off setting is an executive stage control.

## Engines (Rust ports of the JS engines)

| Module | Port of | Contents |
|---|---|---|
| `src/calc.rs` | `calc-engine.js` | Recursive-descent expression parser (no eval), implicit multiplication, scientific functions, degree/radian trig, factorial incl. gamma/Lanczos, unicode × ÷ − √ π. **Exactness upgrade:** decimal literals are exact rationals (0.1 = 1/10); `+ - * /`, integer powers, factorial, nCr/nPr, gcd/lcm, abs/floor/ceil/round and perfect-square roots stay exact (i128 numerator/denominator, checked; overflow falls back to f64 and is documented). Transcendentals (sin/ln/exp/…) and irrational results are f64 — that is the exact-vs-f64 boundary. Errors (unknown identifier, domain, division by zero, trailing garbage) are `Err`, fail closed. |
| `src/calc_tools.rs` | `tools-engine.js` | Units + dimensional unit-expression evaluation, temperature offsets, programmer bases/bitwise, matrix add/sub/mul/transpose/det/inverse/linear solve, stats + regression/fits, quadratic/linear/3-var solvers, numeric derivative/integral/root/sigma, number theory (mod-pow/inverse, primality, factors, totient, nth prime, prime pi, continued fractions), erf/normal/binomial/Poisson, TVM solver, complex parser/arithmetic, Julian day numbers, triangle solvers, DFT, truth tables, element info, RK4, eigen2 — everything present in the JS engine. |
| `src/calc_symbolic.rs` | `diff-engine.js` | Symbolic differentiate/integrate/expand/Taylor + steps for single-variable x expressions; unsupported forms are `Err`, never guessed. |
| `src/calc_nl.rs` | `tools-engine.js` nlAsk + CLI ask patterns | Word numbers, "X plus/times/divided by Y", percent-of (incl. nested chains), unit conversion phrasings, integrate-from-to, derivative-of, expand; `Err` on anything unmatched. |

The calculator `.exe`/`.apk` binaries were never run; only engine
source was read/ported, per Stanley's approval.

## Grounding mechanism (`src/calc_grounding.rs`)

Every Pseudo-AI answer traverses `CentralExecutive::finalize_answer`
(the CfC+DEQ brain bottleneck). With this stage enabled (default ON;
`CentralExecutive::calculator_grounding` is the executive stage
control for it):

1. **Numeric perception** — `perceive(query)` runs NL ask, then scans
   for explicit arithmetic substrings and evaluates each exactly.
2. **Grounding injection** — the first computed value enters the DEQ
   latent (squashed), replacing the old scratchpad microcall when a
   calculation exists; calculator result text joins the protected
   values that fluency candidates must preserve verbatim.
3. **Verification gate** — `ground_answer(query, draft)`:
   - explicit step claims `expr = num` are recomputed; wrong results
     are corrected in place;
   - draft numerals are traced against query input numerals and
     calculator results (`verified_numerals` count);
   - a bare numeric answer to a math question that disagrees with
     the calculator is replaced by the calculator result;
   - an explicit expression the calculator rejects (division by
     zero, domain error) fails closed: the draft is replaced with a
     cannot-compute-exactly statement instead of a guessed numeral;
   - untraced numerals in prose are counted for status but prose is
     not rewritten (knowledge-pack numerals are legitimate).
4. **Memory** — verified traces are written to brain Titans inside
   `finalize_answer`; `calc_grounding::absorb_traces(model, state,
   report)` writes them into the Chimera Titans branch via the model
   absorb path for session-state callers (into the shared cross-tier
   Chimera memory, not a Tier-1-only store).
5. **Surface** — grounding status rides the brain attribution on
   every finalized answer
   (`calculator-grounding=on calculations=N verified_numerals=N
   corrected=N hedged=N`) and `FinalizedAnswer::grounding`. It is
   **not** exposed as a callable calculator tool endpoint — it is an
   internal stage of the executive, not a tool beside it. The NL
   tier also answers directly in `PseudoEngine::answer`
   (mechanism `calculator-grounding`) for phrasings the older exact
   tiers miss.

## Measured evidence (2026-12-25)

- **Differential fuzz vs JS engines** (vectors generated by running
  `calc-engine.js`/`diff-engine.js` under Node; checker
  `examples/calc_fuzz_check.rs`): **2,600 expression vectors,
  0 mismatches, 1,951 exact-rational results; 40 symbolic vectors
  (differentiate/integrate/expand compared numerically at sample
  points), 0 mismatches.**
- **Numeric QA** (`examples/calc_qa_bench.rs`, 30 questions:
  arithmetic, percents, units, word numbers, powers/roots):
  grounding OFF 30/30 correct, 0 hallucinated-numeral answers;
  grounding ON 30/30, 0 hallucinated. The existing exact tiers
  already answer this set — grounding's measured value is the gate:
  **4/4 deliberately wrong drafts** (`17*24 → "400"`,
  `15% of 240 → "35"`, `99*99 = 9701`, `5/0 → "5"`) were corrected
  or hedged fail-closed.
- Unit tests: 129 calc-module tests pass (`cargo test --lib calc`),
  including gate correction/hedge/identity cases.

## Honest bounds

- Exact arithmetic is i128-bounded; overflow degrades to f64
  (documented in `src/calc.rs`), never silently wraps.
- The gate corrects explicit claims and bare numeric answers; it
  does not rewrite prose numerals it cannot trace (by design — they
  may come from knowledge packs), it only counts them.
- Chimera-branch trace absorption is an API for session-state
  callers; the cascade/API finalize paths write brain Titans only,
  because they hold no `KeimState`.
- Symbolic support is the JS engine's rule set; unsupported forms
  fail closed with `Err`.

## Interconnection audit (2026-12-26): ordering fixes

Pass-1 evidence (calculator calculations 649/19,221, winner=
calculator 82, corrections 5; GSM8K/SVAMP up slightly, MATH/AQuA
down) traced to stage ordering, not engine accuracy:

1. **Calculator candidate existed only downstream of a structured
   candidate.** `executive_select` ran only when a structured head
   already answered; a verified value was discarded when the head
   declined or was low-confidence. Fix: `cascade::executive_candidate`
   is perception-first — calculator/compositional candidates stand
   alone for MC/explicit-numeric shapes.
2. **Production never ran the stage at all.** `api.rs` cascade had
   no structured heads / executive selection (bench-only wiring);
   generic pseudo at ≥0.8 pre-empted, finalize grounding annotated
   the chosen draft. Fix: explicit-format executive stage in both
   production cascades, after rules/tool-route, before generic
   pseudo, selection record preserved in brain attribution.
3. **Verified perception abstained on ~95% of story problems**
   (all-numerals-consumed templates), so the heuristic structured
   guess (fixed 0.72) won by default. Fix: `src/calc_ledger.rs`
   compositional quantity ledger (rate products, fraction/percent
   of tracked quantities, remainder sales, missing-part, asked-noun
   division, average-needed, profit threshold, multiple chains,
   overtime, inverse percent, ratio share, sum-difference,
   percent-of-remaining, group products, sequential growth,
   bundle/salary/zip purchases, clause-level balance simulation).
   It abstains unless a general shape consumes the numerals; its
   value is a candidate at honest confidence, not a verified trace.
   Numeric-target provenance (`Exact`/`Compositional`/`Heuristic`)
   now drives confidence and MC letter mapping: only computed
   targets hard-override the MC ensemble; heuristic matches vote.
4. **LaTeX perception gap.** `$…$`, `\frac`, `\%`, `\cdot`, `^{…}`
   reached no handler. `normalize_latex` runs at ask/word-problem/
   math2/structured entry (a `$` with no backslash commands stays
   money).
5. **Router decided before evidence; voting was fluency-only;
   citation skipped exact payloads; code repair ignored verifier
   feedback.** Router final decision now follows grounding/
   citation/code evidence; the calculator-verified rendering joins
   voting with an evidence bonus; letter/span/numeric payloads are
   citation-checked and recorded; `feedback_repair_candidates`
   generates repairs from the failing report.
6. **Corpus grounding absent in bench, present in production**
   (HOME=/tmp hid the index), and corpus support hurt numeric MC.
   The eval harness binds the production index read-only and
   records it; `solve_mc` zeroes corpus weight when every choice
   is numeric.

Targeted first-200 (pass-1 conditions: fresh per case, reasoning
Off/full core, no corpus): GSM8K 11→22, MATH 8→11, SVAMP 38→52,
AQuA 52→54, MMLU 46→46. With production corpus bound: AQuA 54
(no longer hurt), MMLU 70. No full benchmark was run for this
audit; remainders: reasoning latent still does not rerank
candidates (untrained; checkpoints/penalty only), knowledge/
longdoc indexes are empty in both paths, bench runner retrieval/
suffix/HDC are empty while production cascade does not use them
either.
