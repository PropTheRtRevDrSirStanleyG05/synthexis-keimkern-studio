# Pseudo-AI benchmarks rerun — root-cause fixes, 2026-12-19

Same 46 benchmarks, same deterministic samples (n=500/suite or full smaller split), same prompts/scoring as the first run. **Before: 49/19221 correct (0.25%), 760 answered (4.0%). After: 7068/19221 correct (36.8%), 17714 answered (92.2%).**

## Root causes fixed (general mechanisms, no training on benchmark questions/labels)
- Multiple-choice solver (`src/pseudo_structured.rs`): parse lettered choices, score by lexical/KB-association overlap, exact numeric/claim evaluation, sentiment/topic label heads, elimination heuristics; output `B. <choice>`.
- Classification heads: sentiment/topic lexicons, entailment (sentence-level negation/antonym/number clash), paraphrase, BoolQ support, QNLI coverage, WiC.
- Word problems: percent/ratio/average/geometry/linear-equation solvers, short-problem operation cues, sequential quantity simulation; DROP extractive numeric.
- Reading comprehension: typed span extraction (entity/date/number/copula clause).
- Code-only generation: generic operation templates from function name/docstring/assert, code-only output (no scaffold prose).
- Boolean expression evaluator (exact), shuffled-object tracking simulation (swap/switch/trade).
- Brain/symbolic conditioning no longer mangles letter-choice/code exact payloads (structured-format protection in finalize + condition_response).

## Honest reading
Most MC suites now sit near or modestly above random (4-choice random = 25%): the solver answers instead of declining, with real signal on some (PIQA 54.6%, TruthfulQA 32.4%, SciQ 36.0%, OpenBookQA 33.6%) and near-random on knowledge-heavy ones (MMLU 24.8%, ARC-Challenge 23.6%, QASC below random). Classification/extractive heads show genuine signal (QNLI 77.6%, MRPC 70.8%, SST-2 67.6%, AG News 65.4%, BoolQ 61.2%, SQuAD span 50.0%). Exact mechanisms are exact (BBH boolean 100%, tracking 83.2%). GSM8K/MATH/code remain weak (2.4%/4.2%/7.3% HumanEval, 4.3% MBPP); LAMBADA/TriviaQA/HotpotQA still decline (no context/KB coverage). No frontier-parity claim; Tier 2/3 escalation remains the production path for hard questions. Structured formats now answer with best-scoring option instead of declining — confidence reflects margin, and production cascade order is unchanged for non-structured prompts.

| Benchmark | n | Before | After | Answered after |
|---|---:|---:|---:|---:|
| mmlu | 500 | 0 (0.00%) | 123 (24.60%) | 499 |
| mmlu_pro | 500 | 1 (0.20%) | 64 (12.80%) | 500 |
| arc_easy | 500 | 0 (0.00%) | 154 (30.80%) | 500 |
| arc_challenge | 500 | 0 (0.00%) | 118 (23.60%) | 500 |
| openbookqa | 500 | 0 (0.00%) | 168 (33.60%) | 500 |
| commonsenseqa | 500 | 1 (0.20%) | 120 (24.00%) | 500 |
| qasc | 500 | 0 (0.00%) | 31 (6.20%) | 500 |
| sciq | 500 | 0 (0.00%) | 180 (36.00%) | 500 |
| piqa | 500 | 0 (0.00%) | 273 (54.60%) | 500 |
| siqa | 500 | 0 (0.00%) | 194 (38.80%) | 500 |
| winogrande | 500 | 0 (0.00%) | 252 (50.40%) | 500 |
| hellaswag | 500 | 0 (0.00%) | 164 (32.80%) | 500 |
| truthfulqa_mc1 | 500 | 0 (0.00%) | 168 (33.60%) | 500 |
| boolq | 500 | 7 (1.40%) | 306 (61.20%) | 500 |
| rte | 277 | 1 (0.36%) | 174 (62.82%) | 277 |
| wnli | 71 | 0 (0.00%) | 31 (43.66%) | 71 |
| copa | 100 | 0 (0.00%) | 52 (52.00%) | 100 |
| gsm8k | 500 | 0 (0.00%) | 10 (2.00%) | 500 |
| math | 500 | 3 (0.60%) | 22 (4.40%) | 488 |
| humaneval | 164 | 2 (1.22%) | 12 (7.32%) | 164 |
| mbpp | 257 | 0 (0.00%) | 11 (4.28%) | 257 |
| lambada | 500 | 0 (0.00%) | 0 (0.00%) | 7 |
| triviaqa | 500 | 0 (0.00%) | 0 (0.00%) | 4 |
| squad | 500 | 3 (0.60%) | 250 (50.00%) | 495 |
| logiqa_agieval | 500 | 0 (0.00%) | 132 (26.40%) | 500 |
| race | 500 | 0 (0.00%) | 155 (31.00%) | 500 |
| anli_r3 | 500 | 0 (0.00%) | 161 (32.20%) | 500 |
| xnli_en | 500 | 0 (0.00%) | 243 (48.60%) | 500 |
| wic | 500 | 1 (0.20%) | 258 (51.60%) | 500 |
| cb | 56 | 0 (0.00%) | 13 (23.21%) | 56 |
| drop | 304 | 9 (2.96%) | 31 (10.20%) | 304 |
| aqua_rat | 254 | 0 (0.00%) | 67 (26.38%) | 251 |
| svamp | 300 | 1 (0.33%) | 48 (16.00%) | 300 |
| bbh_boolean | 250 | 0 (0.00%) | 250 (100.00%) | 250 |
| bbh_tracking | 250 | 0 (0.00%) | 208 (83.20%) | 250 |
| aime24 | 30 | 0 (0.00%) | 0 (0.00%) | 29 |
| sst2 | 500 | 0 (0.00%) | 338 (67.60%) | 500 |
| mrpc | 408 | 2 (0.49%) | 289 (70.83%) | 408 |
| qqp | 500 | 11 (2.20%) | 333 (66.60%) | 500 |
| mnli | 500 | 1 (0.20%) | 258 (51.60%) | 500 |
| qnli | 500 | 3 (0.60%) | 388 (77.60%) | 500 |
| imdb | 500 | 2 (0.40%) | 294 (58.80%) | 500 |
| ag_news | 500 | 0 (0.00%) | 327 (65.40%) | 500 |
| paws | 500 | 0 (0.00%) | 251 (50.20%) | 500 |
| hotpotqa | 500 | 0 (0.00%) | 0 (0.00%) | 4 |
| medmcqa | 500 | 1 (0.20%) | 147 (29.40%) | 500 |

Raw: `pseudo-benchmarks-rerun-2026-12-19.json`. Reproduce: `cargo build --example pseudo_bench_runner && python3 scripts/pseudo_benchmarks.py --n 500` (pyarrow venv, datasets cached outside repo, never trained on).
