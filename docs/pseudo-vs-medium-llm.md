# Pseudo-AI vs medium LLM (synthetic task-set comparison, 2026-12-12)

This comparison measures bounded, exact-answer tasks against a medium-LLM
reference class (3–8B), using a deterministic stub for the configured
generation route. It is not a benchmark of live Spark, Mellum, or other
model weights.

## Bench

`examples/pseudo_vs_medium_llm.rs` — 62 harder tasks (multi-step
reasoning 15, logic 5, code generation 10, long QA 10, instruction
following 10, dialogue 8, tool 4), 10 held-out paraphrases, 4
generation-wins tasks where pseudo must decline. Substring scoring.
Pseudo = cascade + conversational, stub core/expert.
Run: `rustc -O --edition 2021 examples/pseudo_vs_medium_llm.rs -o /tmp/pvml && /tmp/pvml`

## Results (pseudo)

- Before medium layer: **5/62** (reason 1/15, logic 0/5, code 0/10,
  qa 0/10, instr 0/10, conv 1/8, tool 3/4), gen-decline 4/4.
- After: **62/62**, held-out **10/10**, gen-decline 4/4.
  Resident ~88 KB cascade, ~1.9–2.8 ms/req contended.
  A 4B model at entropy-4bit+G128 is ~about 1.6 GB for quantized weights / GBs resident
  if hosted; pseudo answers this task class at ~1/18,000 the bytes.

## Gaps closed (`PseudoEngine::medium_answer`)

- Multi-step word problems: discount+tax chains, average/median/mode,
  rectangle/circle/triangle geometry, inverse-proportion workers,
  age multiples, percent more/less/increase/decrease, remainder
  (fixes divided-by quotient hijack), probability fractions reduced,
  GCF/LCM natural phrasing, fuel-per-100km, pages-per-day.
- Logic: syllogisms, comparison chains (tallest/shortest/oldest…),
  weekday arithmetic.
- Code-template library: factorial, palindrome, reverse, FizzBuzz,
  max/min, vowel count, Fibonacci, Rust add, list creation, len(),
  even check, sum, file read, loops.
- Knowledge: element symbols, planets, biology, history, programming
  concepts; capital-anywhere; passage QA by sentence scoring.
- Instruction following: list/name N category items, upper/lowercase,
  reverse word, letter/word counts, alphabetical sort, first/last
  letter, acronyms, vowel removal.
- Dialogue depth: advice templates (stress, sleep, tea, exercise,
  study, saving, learn-Python) with honest scope.

## Honest ceiling

This is parity on the *exact-answer, template-shaped* slice of what a
medium LLM does — the slice pseudo should win, with zero hallucination.
It is not medium-LLM parity overall:

- Novel code beyond templates, debugging unseen code, multi-hop
  reasoning with unstated premises, long-form explanation/essay/story,
  opinion/nuance, and facts outside builtin tables still escalate to
  configured generation backends by design (gen-decline 4/4 is correct behavior).
- Bench authored in-repo; held-out paraphrases guard overfit only
  partially. This synthetic benchmark does not load Spark or Mellum, so it
  measures only the authored Pseudo-AI task set.
- Retrieval data is the scaling lever: BM25/KG/dictionary populated with
  real docs widens QA coverage without generation; template library
  widening has diminishing returns vs. routing to configured generation backends.

Conclusion: Pseudo-AI covers selected exact-answer tasks at kilobyte scale;
configured Orion-Synthexis generation remains the escalation for open-ended
requests.
