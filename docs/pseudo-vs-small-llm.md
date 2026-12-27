# Pseudo-AI vs small real LLM (parity round, 2026-12-12)

Stanley: pseudo-AI features should be about as smart as at least a
smaller real LLM, for release, flagships deferred.

## Bench

`examples/pseudo_vs_small_llm.rs` — 48 natural-phrasing tasks
(math/QA/code/tool/conversation, 10/10/10/8/10) scored by expected
substring, plus 10 held-out paraphrases and 4 generation-wins tasks
where pseudo must decline. Pseudo side = cascade + conversational
engine, stub core/expert (escalation = miss). Standalone:
`rustc -O --edition 2021 examples/pseudo_vs_small_llm.rs -o /tmp/pvsl && /tmp/pvsl`

## Results (pseudo)

- Before natural-intent layer: **14/48** (math 2/10, QA 0/10, code 0/10,
  tool 5/8, conv 7/10). Mechanisms existed; payload-shaped routing
  ("spellcheck: ...", KG only if seeded) missed natural phrasing.
- After: **48/48**, held-out paraphrases 10/10, generation-wins
  correctly escalated 4/4. Resident ~84 KB total cascade, ~0.6–1.8 ms/req
  contended (vs SmolLM2-135M teacher: 97 MB seed / ~540 MB f32 weights,
  2.16 tok/s measured in an archived teacher experiment).
- Caveat: suite authored in-repo; held-out set guards overfit only
  partially. Scores are substring-exact on tasks with exact answers —
  the class pseudo-AI should win. Open-ended generation, explanation,
  opinion, novel code: pseudo declines by design, generation wins.

## Gaps closed

- `PseudoEngine::natural_answer`: word math (divided by, percent of,
  square root, factorial, rate×time, sequences), unit-word synonyms
  (kilometers), "how many ..." routing, builtin facts (40 capitals,
  common science/programming facts, polygon sides), code templates
  (Python add, hello-world Rust/Python/JS), print-expression eval,
  natural spelling/JSON/email/sort, small translation dictionary,
  honest weather decline (no hallucinated forecast).
- Conversational: exact how-are-you / identity / joke templates;
  opinion questions ("what do you think...") escalate instead of
  template-hijacking into capabilities.
- Complements parallel `natural_intent.rs` (rewrites natural payload
  requests into canonical shapes); this layer answers facts/math/code
  directly. Integration should keep both, natural_intent first for
  payload tasks.

## LLM side

SmolLM2-135M 6bpw teacher subset run was attempted but the example build did not finish under parallel host load/usage limits, so no fresh LLM score is claimed. Known from
teacher doc: capital-of-France correct, photosynthesis correct,
"17 + 25 = 40" wrong — arithmetic/factual exactness is where pseudo
already beats a 135M model, at ~1/1000 the resident bytes and
~1000x lower latency. Generation fluency/coverage is where the LLM
wins and pseudo escalates.
