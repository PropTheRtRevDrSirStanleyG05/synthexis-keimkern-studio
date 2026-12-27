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
