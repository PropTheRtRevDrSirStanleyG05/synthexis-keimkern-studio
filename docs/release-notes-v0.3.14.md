# Synthexis KeimKern Studio v0.3.14

Unified executive selection fix. Pseudo-AI, calculator grounding, and the
100M-parameter reasoning core are one architecture with one answer-selection
path; Chimera Memory Layers remain shared across Tier 1 (Pseudo-AI),
Tier 2 (No-Auth/BYOK APIs), and Tier 3 (local GGUF) via the ChimeraState bus.

## Why benchmark scores were not moving

- The benchmark prompt wrapper ("Give the final numeric answer.") disabled
  word-problem perception entirely: extractor fired 0/400 on
  GSM8K/SVAMP/AQuA/MATH samples and the verification gate corrected 0/400.
- First-hit structured heads with floored confidence (0.81-0.86) preempted
  every other mechanism; no candidate competition existed.
- Finalize was post-selection annotation: reasoning-core output, router
  decisions, code verification (fenced-only, label-only), citation hybrid,
  and voting could not change the selected answer.

## Fixes

- Wrapper-proof perception (instruction lines / options blocks normalized)
  with precision guards and must-abstain fixtures.
- `executive_select`: structured heads are candidate generators at honest
  confidence; the calculator-perception candidate competes, and a verified
  value overrides numeric / multiple-choice selection (AQuA letter mapping
  included).
- Code verification is an active stage: unfenced code drafts are verified,
  bounded repair candidates re-verified, first passing candidate replaces
  the block, otherwise the answer is labeled UNVERIFIED.
- Citation hybrid drops unsupported sentences in finalize; router
  abstain/escalate decisions act; reasoning checkpoint failures penalize
  confidence/candidates.
- Benchmark validity: `--preset` implies reasoning-core install, actual git
  revision recorded, mechanism invocation counts aggregated, invalid env
  exits instead of silently degrading.

## Measured (targeted subsets, not a full benchmark)

- First 100 x 4 math suites: before word-problem perception 0/400, gate
  corrections 0; after: fired 8, correct 8/8, gate corrected 4, all to gold
  (GSM8K 1/1, SVAMP 7/7; MATH/AQuA 0 fired — coverage remainder).
- Full test suite: 1,778 passed / 0 failed / 2 ignored.

No updated full-benchmark result is claimed in this release; the full
46-suite run follows separately.
