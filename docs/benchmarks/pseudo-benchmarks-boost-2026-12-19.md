# Pseudo-AI benchmarks boost round — 2026-12-19

Same 46 benchmarks, same deterministic samples (n=500/suite or full smaller split), same prompts/scoring as the rerun. **Before: 7068/19221 correct (36.8%), 17714 answered (92.2%). After: 7134/19221 correct (37.1%), 17729 answered (92.2%). Net +66 questions (+0.35 pp).**

## What was added (general mechanisms only, no benchmark training/contamination)

- `src/pseudo_kb.rs` (~2,850 lines): hand-checked general knowledge — capitals/continents/currencies, elements, planet order, units, constants, science definitions, historical dates/people, authors/artists, econ/law definitions; topical associations, category membership, synonym/antonym vocabulary; commonsense plausibility (tool affordances, habitats, materials, causal effects, social scripts, category-error checks, size/speed comparisons, myth table). Negated stems invert signals; unknown topics score exactly 0. Wired into MC scoring and direct fact answers.
- `src/pseudo_math2.rs` (~4,900 lines): fractions of quantity, percent change/reverse/successive, work rates, age systems, sum-difference and 2x2 linear systems, consecutive integers, unit/temperature conversion, probability/combinatorics, sequences, quadratic/algebra parser, exponents/logs, geometry/volume, remainder/divisibility, mixtures, interest, distance-rate-time, multi-step change/remainder ledgers. Conservative: declines ambiguous patterns.
- `src/pseudo_code2.rs` (~2,600 lines): ~500 generic Python synthesis templates (DP, graph-lite, matrix, parsing/validation/dates, geometry/conversions/finance, strings, list/set/dict, math/sort/search) as fallback after existing codegen; conservative `None` for underspecified/print-only/file/network tasks.
- Structured solver: synonym canonicalization, contrast-clause sentiment, entailment hypernym credit + entity-mismatch handling, paraphrase entity-swap penalty calibrated by sentence similarity, WiC context-window head, MC passage-support + continuation coherence (pronoun/tense/repetition) + all/none-of-the-above calibration, IDF-weighted extractive span ranking with answer-type boosts, DROP max/min/ratio handling, Science/Technology topic label fix.
- Performance: KB canonical/fact/token/trigger memoization (first cut was ~12x slower per MC suite in debug; memoized version is ~4x the rerun's debug wall time, 571s vs 154s for the full sweep — release builds and the script's release-runner preference mitigate; per-question latency in production remains the honest cost of the larger KB).

## Honest reading

Gains are real but modest and uneven. Biggest: AG News +13 (topic label fix), QASC +10, SciQ +9, RACE +9, ARC-Easy +7, MBPP +7, SVAMP +7, GSM8K +6 (still only 3.2%), ANLI +6, PIQA/QQP/WiC +5. Regressions: MRPC -11, MedMCQA -11, MNLI -8, TruthfulQA -7, HellaSwag -6 — KB/commonsense scoring sometimes overrides correct lexical signal, and synonym canonicalization blurs some paraphrase/entailment distinctions. Knowledge-heavy MC remains near random (MMLU 24.8%, MMLU-Pro 12.6%, QASC 8.2% on 8 choices); LAMBADA/TriviaQA/HotpotQA still mostly decline (no corpus/KB coverage); AIME 0. No frontier-parity claim. The next honest lever is not more hand tables but retrieval grounding over a real corpus and Tier 2/3 escalation, which remains the production path for hard questions.

| Benchmark | n | Before | After | Δ | Answered after |
|---|---:|---:|---:|---:|---:|
| mmlu | 500 | 123 (24.60%) | 124 (24.80%) | +1 | 499 |
| mmlu_pro | 500 | 64 (12.80%) | 63 (12.60%) | -1 | 500 |
| arc_easy | 500 | 154 (30.80%) | 161 (32.20%) | +7 | 500 |
| arc_challenge | 500 | 118 (23.60%) | 120 (24.00%) | +2 | 500 |
| openbookqa | 500 | 168 (33.60%) | 169 (33.80%) | +1 | 500 |
| commonsenseqa | 500 | 120 (24.00%) | 118 (23.60%) | -2 | 500 |
| qasc | 500 | 31 (6.20%) | 41 (8.20%) | +10 | 500 |
| sciq | 500 | 180 (36.00%) | 189 (37.80%) | +9 | 500 |
| piqa | 500 | 273 (54.60%) | 278 (55.60%) | +5 | 500 |
| siqa | 500 | 194 (38.80%) | 197 (39.40%) | +3 | 500 |
| winogrande | 500 | 252 (50.40%) | 254 (50.80%) | +2 | 500 |
| hellaswag | 500 | 164 (32.80%) | 158 (31.60%) | -6 | 500 |
| truthfulqa_mc1 | 500 | 168 (33.60%) | 161 (32.20%) | -7 | 500 |
| boolq | 500 | 306 (61.20%) | 304 (60.80%) | -2 | 500 |
| rte | 277 | 174 (62.82%) | 176 (63.54%) | +2 | 277 |
| wnli | 71 | 31 (43.66%) | 30 (42.25%) | -1 | 71 |
| copa | 100 | 52 (52.00%) | 50 (50.00%) | -2 | 100 |
| gsm8k | 500 | 10 (2.00%) | 16 (3.20%) | +6 | 500 |
| math | 500 | 22 (4.40%) | 23 (4.60%) | +1 | 489 |
| humaneval | 164 | 12 (7.32%) | 15 (9.15%) | +3 | 164 |
| mbpp | 257 | 11 (4.28%) | 18 (7.00%) | +7 | 257 |
| lambada | 500 | 0 (0.00%) | 0 (0.00%) | +0 | 7 |
| triviaqa | 500 | 0 (0.00%) | 2 (0.40%) | +2 | 14 |
| squad | 500 | 250 (50.00%) | 254 (50.80%) | +4 | 496 |
| logiqa_agieval | 500 | 132 (26.40%) | 130 (26.00%) | -2 | 500 |
| race | 500 | 155 (31.00%) | 164 (32.80%) | +9 | 500 |
| anli_r3 | 500 | 161 (32.20%) | 167 (33.40%) | +6 | 500 |
| xnli_en | 500 | 243 (48.60%) | 243 (48.60%) | +0 | 500 |
| wic | 500 | 258 (51.60%) | 263 (52.60%) | +5 | 500 |
| cb | 56 | 13 (23.21%) | 13 (23.21%) | +0 | 56 |
| drop | 304 | 31 (10.20%) | 35 (11.51%) | +4 | 304 |
| aqua_rat | 254 | 67 (26.38%) | 70 (27.56%) | +3 | 251 |
| svamp | 300 | 48 (16.00%) | 55 (18.33%) | +7 | 300 |
| bbh_boolean | 250 | 250 (100.00%) | 250 (100.00%) | +0 | 250 |
| bbh_tracking | 250 | 208 (83.20%) | 208 (83.20%) | +0 | 250 |
| aime24 | 30 | 0 (0.00%) | 0 (0.00%) | +0 | 29 |
| sst2 | 500 | 338 (67.60%) | 339 (67.80%) | +1 | 500 |
| mrpc | 408 | 289 (70.83%) | 278 (68.14%) | -11 | 408 |
| qqp | 500 | 333 (66.60%) | 338 (67.60%) | +5 | 500 |
| mnli | 500 | 258 (51.60%) | 250 (50.00%) | -8 | 500 |
| qnli | 500 | 388 (77.60%) | 386 (77.20%) | -2 | 500 |
| imdb | 500 | 294 (58.80%) | 296 (59.20%) | +2 | 500 |
| ag_news | 500 | 327 (65.40%) | 340 (68.00%) | +13 | 500 |
| paws | 500 | 251 (50.20%) | 251 (50.20%) | +0 | 500 |
| hotpotqa | 500 | 0 (0.00%) | 1 (0.20%) | +1 | 7 |
| medmcqa | 500 | 147 (29.40%) | 136 (27.20%) | -11 | 500 |

Raw: `pseudo-benchmarks-boost-2026-12-19.json`. Reproduce: `cargo build --example pseudo_bench_runner && python3 scripts/pseudo_benchmarks.py --n 500 --out docs/benchmarks/pseudo-benchmarks-boost-2026-12-19.json` (pyarrow venv, datasets cached outside repo, never trained on).
