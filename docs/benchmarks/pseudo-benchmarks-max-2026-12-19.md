# Pseudo-AI benchmarks maximize round — 2026-12-19

Same 46 benchmarks, same deterministic samples (n=500/suite or full smaller split), same prompts/scoring as the boost round. **Pseudo-only: before 7,134/19,221 correct (37.1%), 17,729 answered (92.2%). After: 7,604/19,221 correct (39.6%), 18,086 answered (94.1%). Net +470 questions (+2.45 pp).** No benchmark training/contamination — general mechanisms and a general encyclopaedia corpus only.

## What was added

- **Real corpus retrieval grounding** (`src/pseudo_corpus.rs`, `scripts/build_corpus_index.py`, `docs/pseudo-corpus.md`): Simple English Wikipedia (HF `wikimedia/wikipedia` `20231101.simple`, CC BY-SA 3.0/4.0 with attribution) built into a local index outside the repo — 236,742 articles, 155.8 MB TSV, ~68 MB resident BM25 index, article text on disk. Wired as an ensemble view in MC scoring (weight by question type: General/Definition 1.0, Medical 0.6, TruthfulStyle 0.35, social-scenario 0.25, Passage/Continuation 0), plus corpus fact extraction for question-shaped prompts and corpus phrase-tail completion. Negated stems flip inside `mc_bonus`. Corpus absent ⇒ view is exactly 0 (previous behaviour).
- **Ensemble voting / self-consistency** (`src/pseudo_structured.rs`): 10 independent scorer views (strict/loose lexical, assoc, calibrated KB+commonsense, passage, coherence, definition, priors, label heads, exact numeric, corpus) combined continuously plus margin-gated ballots per view; duplicate/near-duplicate choice calibration; confidence includes ballot agreement.
- **Calibration fixes**: KB/commonsense soft-capped by question type (tanh caps: Definition 3.0, General 2.2, TruthfulStyle 1.2, Passage 1.0, Medical 0.9, Continuation 0.45) with margin-relative shrink; strict/loose synonym tiers; paraphrase entity penalty only for subject-position/swap-like disjoint entities; entailment new-info limits; negated-stem detection on the interrogative tail only (plus a unicode char-boundary panic fix found by this run).
- **Tier 2/3 escalation** (`examples/pseudo_bench_runner.rs`, `scripts/pseudo_benchmarks.py --combined`): shape-aware escalation to a local GGUF (declines/empty always; numeric/code/open below `--escalate-below` 0.86; structured MC/yes-no only below 0.80, since a 0.6B GGUF was measured *worse* than corpus-grounded Pseudo on MC smoke). `qwen3` architecture added to the GGUF runtime gate. Combined numbers are reported separately below and never mixed into Pseudo-only.

## Honest reading

Corpus grounding is the big lever where it applies: QASC +126 (8.2%→33.4%, 8-choice), SciQ +115 (→60.8%), ARC-Easy +106 (→53.4%), IMDB +67, TriviaQA +50 (0.4%→10.4%), CommonsenseQA +48, RACE +39, MedMCQA +24, HotpotQA +15, LogiQA +14, MMLU +12 (→27.2%). Regressions remain: OpenBookQA −51 (23.6%), TruthfulQA −27, MNLI −20, PAWS −18, QQP −17, SIQA −17, RTE −10 — corpus co-occurrence saturates for plausible-but-wrong choices, encyclopaedias describe myths, and entailment/paraphrase calibration trades against the previous round. GSM8K/MATH/code/LAMBADA/AIME unchanged Pseudo-only (3.2%/4.6%/9.1%/0%/0) — those need generation, i.e. Tier 2/3 escalation. No frontier-parity claim.

## Combined (Pseudo + Qwen3-0.6B-Q8_0 GGUF escalation), subset

Escalation path built and smoke-tested (GGUF loads/generates after the `qwen3` gate fix; shape-aware policy above). A combined subset run (n=100, escalation-heavy suites) was started but stopped before completion to wrap up — **no combined score is claimed this round**. Reproduce: `python3 scripts/pseudo_benchmarks.py --n 100 --only gsm8k,math,svamp,drop,humaneval,mbpp,triviaqa,hotpotqa,lambada,aime24 --combined /path/Qwen3-0.6B-Q8_0.gguf --escalate-below 0.86`.

| Benchmark | n | Before | After | Δ | Answered after |
|---|---:|---:|---:|---:|---:|
| mmlu | 500 | 124 (24.8%) | 136 (27.2%) | +12 | 499 |
| mmlu_pro | 500 | 63 (12.6%) | 59 (11.8%) | -4 | 500 |
| arc_easy | 500 | 161 (32.2%) | 267 (53.4%) | +106 | 500 |
| arc_challenge | 500 | 120 (24.0%) | 113 (22.6%) | -7 | 500 |
| openbookqa | 500 | 169 (33.8%) | 118 (23.6%) | -51 | 500 |
| commonsenseqa | 500 | 118 (23.6%) | 166 (33.2%) | +48 | 500 |
| qasc | 500 | 41 (8.2%) | 167 (33.4%) | +126 | 500 |
| sciq | 500 | 189 (37.8%) | 304 (60.8%) | +115 | 500 |
| piqa | 500 | 278 (55.6%) | 284 (56.8%) | +6 | 500 |
| siqa | 500 | 197 (39.4%) | 180 (36.0%) | -17 | 500 |
| winogrande | 500 | 254 (50.8%) | 253 (50.6%) | -1 | 500 |
| hellaswag | 500 | 158 (31.6%) | 155 (31.0%) | -3 | 500 |
| truthfulqa_mc1 | 500 | 161 (32.2%) | 134 (26.8%) | -27 | 500 |
| boolq | 500 | 304 (60.8%) | 304 (60.8%) | +0 | 500 |
| rte | 277 | 176 (63.5%) | 166 (59.9%) | -10 | 277 |
| wnli | 71 | 30 (42.3%) | 30 (42.3%) | +0 | 71 |
| copa | 100 | 50 (50.0%) | 62 (62.0%) | +12 | 100 |
| gsm8k | 500 | 16 (3.2%) | 16 (3.2%) | +0 | 500 |
| math | 500 | 23 (4.6%) | 23 (4.6%) | +0 | 489 |
| humaneval | 164 | 15 (9.1%) | 15 (9.1%) | +0 | 164 |
| mbpp | 257 | 18 (7.0%) | 18 (7.0%) | +0 | 257 |
| lambada | 500 | 0 (0.0%) | 0 (0.0%) | +0 | 10 |
| triviaqa | 500 | 2 (0.4%) | 52 (10.4%) | +50 | 241 |
| squad | 500 | 254 (50.8%) | 254 (50.8%) | +0 | 496 |
| logiqa_agieval | 500 | 130 (26.0%) | 144 (28.8%) | +14 | 500 |
| race | 500 | 164 (32.8%) | 203 (40.6%) | +39 | 500 |
| anli_r3 | 500 | 167 (33.4%) | 173 (34.6%) | +6 | 500 |
| xnli_en | 500 | 243 (48.6%) | 241 (48.2%) | -2 | 500 |
| wic | 500 | 263 (52.6%) | 264 (52.8%) | +1 | 500 |
| cb | 56 | 13 (23.2%) | 12 (21.4%) | -1 | 56 |
| drop | 304 | 35 (11.5%) | 35 (11.5%) | +0 | 304 |
| aqua_rat | 254 | 70 (27.6%) | 61 (24.0%) | -9 | 251 |
| svamp | 300 | 55 (18.3%) | 55 (18.3%) | +0 | 300 |
| bbh_boolean | 250 | 250 (100.0%) | 250 (100.0%) | +0 | 250 |
| bbh_tracking | 250 | 208 (83.2%) | 208 (83.2%) | +0 | 250 |
| aime24 | 30 | 0 (0.0%) | 0 (0.0%) | +0 | 29 |
| sst2 | 500 | 339 (67.8%) | 346 (69.2%) | +7 | 500 |
| mrpc | 408 | 278 (68.1%) | 274 (67.2%) | -4 | 408 |
| qqp | 500 | 338 (67.6%) | 321 (64.2%) | -17 | 500 |
| mnli | 500 | 250 (50.0%) | 230 (46.0%) | -20 | 500 |
| qnli | 500 | 386 (77.2%) | 387 (77.4%) | +1 | 500 |
| imdb | 500 | 296 (59.2%) | 363 (72.6%) | +67 | 500 |
| ag_news | 500 | 340 (68.0%) | 352 (70.4%) | +12 | 500 |
| paws | 500 | 251 (50.2%) | 233 (46.6%) | -18 | 500 |
| hotpotqa | 500 | 1 (0.2%) | 16 (3.2%) | +15 | 134 |
| medmcqa | 500 | 136 (27.2%) | 160 (32.0%) | +24 | 500 |

Raw: `pseudo-benchmarks-max-2026-12-19.json`. Reproduce: build corpus (`python3 scripts/build_corpus_index.py`), `cargo build --release --example pseudo_bench_runner`, `python3 scripts/pseudo_benchmarks.py --n 500 --out docs/benchmarks/pseudo-benchmarks-max-2026-12-19.json`.
