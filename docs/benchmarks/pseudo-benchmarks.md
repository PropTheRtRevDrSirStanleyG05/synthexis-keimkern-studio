# Pseudo-AI public benchmarks — all runs, old and new in one doc

Consolidated 2026-12-26 per Stanley: every benchmark run in one place, old results alongside new, never hidden. Historical docs remain linked at the bottom. Accuracy = correct ÷ selected; unanswered stay in denominator.

## Headline — every run

| Run | Correct / answered / selected | Accuracy | Notes |
|---|---:|---:|---|
| Dec 19 first run | 49 / 760 / 19,221 | 0.25% | Pre-structured-heads; mostly declined |
| Dec 19 rerun | 7,068 / 17,714 / 19,221 | 36.8% | Structured heads answer instead of declining |
| Dec 19 boost | 7,134 / 17,729 / 19,221 | 37.1% | +66 |
| Dec 19 max (corpus grounding) | 7,604 / 18,086 / 19,221 | 39.6% | Encyclopaedia corpus in path; not in later bench runner |
| Dec 23 baseline (v0.3.11) | 7,185 / 17,732 / 19,221 | 37.38% | Same rows/scorers as Dec 26 |
| Dec 23 exact-reference-memory repeat | 16,554 / 18,925 / 19,221 | 86.12% | Exposure-assisted retrieval, not learned weights; hits 15,344, hit precision 98.39%, no-hit 37.58% |
| Dec 26 aborted pass 1 (pre-unification) | 7,183 / — / 19,221 | 37.4% | Identical per-suite: calculator/code-verify/reasoning were sidecars, selection unchanged; run2 partial (32/46 suites) also identical |
| **Dec 26 pass 1 pre-memory, preset OFF, unified executive (v0.3.14, 063ed46)** | **7,188 / 17,723 / 19,221** | **37.40%** | **+3 vs Dec 23 baseline (+0.016 pp)** |
| Dec 26 pass 2 post-memory, preset 9B | could-not-complete | — | See infeasibility section below; memory built (46 files, 15,337 records), 0/46 suites finished in 9 min before stop |

## Dec 26 pass 1 — what actually moved

Unified executive confirmed firing in attribution, not annotation: calculator calculations=649, corrected=5, hedged=3, executive-selection cases=17722, winner=calculator 82, winner=agree 23, structured-no-competitor 11566, reasoning-core cases=17736 (preset off, 1 pass), code-verify blocks=421 (unverified 265, repair applied 0), citation checked=0, router abstain/escalate=0/0.

Per-suite movement vs Dec 23: SVAMP 55→62 (+7), GSM8K 16→20 (+4), MATH 23→22 (−1), ANLI-R3 173→172 (−1), DROP 35→32 (−3), AQuA-RAT 70→67 (−3); all other 40 suites identical. Net +3. The executive now *can* change selection (82 calculator wins) but word-problem coverage is still the binding constraint: 649 calculations across 19,221 cases.

Latency pass 1 (release runner, 4 shards × 2 jobs, shared-CPU box): mean 412 ms/case, p95 795 ms, max 5803 ms; wall ~18 min for 46 suites. Answered 17,723/19,221 (92.21%); wrong among answered 10,535 (59.44%).

## Per-suite — old vs new side by side

Each cell `correct / answered / selected`. Δ = Dec 26 pass 1 correct − Dec 23 baseline correct.

| Suite | Dec 23 baseline | Dec 23 memory repeat | Dec 26 pass 1 (Off) | Δ vs baseline |
|---|---:|---:|---:|---:|
| `mmlu` | 119 / 499 / 500 | 432 / 500 / 500 | 119 / 499 / 500 | +0 |
| `mmlu_pro` | 58 / 500 / 500 | 411 / 500 / 500 | 58 / 499 / 500 | +0 |
| `arc_easy` | 159 / 500 / 500 | 432 / 500 / 500 | 159 / 500 / 500 | +0 |
| `arc_challenge` | 126 / 500 / 500 | 423 / 500 / 500 | 126 / 500 / 500 | +0 |
| `openbookqa` | 165 / 500 / 500 | 438 / 500 / 500 | 165 / 500 / 500 | +0 |
| `commonsenseqa` | 118 / 500 / 500 | 425 / 500 / 500 | 118 / 500 / 500 | +0 |
| `qasc` | 42 / 500 / 500 | 408 / 500 / 500 | 42 / 500 / 500 | +0 |
| `sciq` | 181 / 500 / 500 | 435 / 500 / 500 | 181 / 500 / 500 | +0 |
| `piqa` | 271 / 500 / 500 | 450 / 500 / 500 | 271 / 500 / 500 | +0 |
| `siqa` | 197 / 500 / 500 | 441 / 500 / 500 | 197 / 500 / 500 | +0 |
| `winogrande` | 252 / 500 / 500 | 445 / 500 / 500 | 252 / 500 / 500 | +0 |
| `hellaswag` | 155 / 500 / 500 | 431 / 500 / 500 | 155 / 500 / 500 | +0 |
| `truthfulqa_mc1` | 162 / 500 / 500 | 435 / 500 / 500 | 162 / 500 / 500 | +0 |
| `boolq` | 304 / 500 / 500 | 461 / 500 / 500 | 304 / 500 / 500 | +0 |
| `rte` | 166 / 277 / 277 | 261 / 277 / 277 | 166 / 277 / 277 | +0 |
| `wnli` | 30 / 71 / 71 | 62 / 71 / 71 | 30 / 71 / 71 | +0 |
| `copa` | 50 / 100 / 100 | 89 / 100 / 100 | 50 / 100 / 100 | +0 |
| `gsm8k` | 16 / 500 / 500 | 394 / 500 / 500 | 20 / 500 / 500 | +4 |
| `math` | 23 / 489 / 500 | 308 / 499 / 500 | 22 / 489 / 500 | -1 |
| `humaneval` | 15 / 164 / 164 | 2 / 164 / 164 | 15 / 164 / 164 | +0 |
| `mbpp` | 18 / 257 / 257 | 196 / 257 / 257 | 18 / 257 / 257 | +0 |
| `lambada` | 0 / 10 / 500 | 398 / 403 / 500 | 0 / 10 / 500 | +0 |
| `triviaqa` | 2 / 14 / 500 | 398 / 402 / 500 | 2 / 14 / 500 | +0 |
| `squad` | 254 / 496 / 500 | 449 / 498 / 500 | 254 / 495 / 500 | +0 |
| `logiqa_agieval` | 150 / 500 / 500 | 436 / 500 / 500 | 150 / 500 / 500 | +0 |
| `race` | 205 / 500 / 500 | 444 / 500 / 500 | 205 / 500 / 500 | +0 |
| `anli_r3` | 173 / 500 / 500 | 436 / 500 / 500 | 172 / 499 / 500 | -1 |
| `xnli_en` | 241 / 500 / 500 | 451 / 500 / 500 | 241 / 500 / 500 | +0 |
| `wic` | 264 / 500 / 500 | 453 / 500 / 500 | 264 / 500 / 500 | +0 |
| `cb` | 12 / 56 / 56 | 48 / 56 / 56 | 12 / 56 / 56 | +0 |
| `drop` | 35 / 304 / 304 | 251 / 304 / 304 | 32 / 303 / 304 | -3 |
| `aqua_rat` | 70 / 251 / 254 | 216 / 254 / 254 | 67 / 246 / 254 | -3 |
| `svamp` | 55 / 300 / 300 | 245 / 300 / 300 | 62 / 300 / 300 | +7 |
| `bbh_boolean` | 250 / 250 / 250 | 250 / 250 / 250 | 250 / 250 / 250 | +0 |
| `bbh_tracking` | 208 / 250 / 250 | 241 / 250 / 250 | 208 / 250 / 250 | +0 |
| `aime24` | 0 / 29 / 30 | 24 / 30 / 30 | 0 / 29 / 30 | +0 |
| `sst2` | 339 / 500 / 500 | 471 / 500 / 500 | 339 / 500 / 500 | +0 |
| `mrpc` | 274 / 408 / 408 | 380 / 408 / 408 | 274 / 408 / 408 | +0 |
| `qqp` | 321 / 500 / 500 | 460 / 500 / 500 | 321 / 500 / 500 | +0 |
| `mnli` | 230 / 500 / 500 | 445 / 500 / 500 | 230 / 500 / 500 | +0 |
| `qnli` | 387 / 500 / 500 | 469 / 500 / 500 | 387 / 500 / 500 | +0 |
| `imdb` | 363 / 500 / 500 | 472 / 500 / 500 | 363 / 500 / 500 | +0 |
| `ag_news` | 345 / 500 / 500 | 463 / 500 / 500 | 345 / 500 / 500 | +0 |
| `paws` | 233 / 500 / 500 | 453 / 500 / 500 | 233 / 500 / 500 | +0 |
| `hotpotqa` | 1 / 7 / 500 | 398 / 402 / 500 | 1 / 7 / 500 | +0 |
| `medmcqa` | 146 / 500 / 500 | 424 / 500 / 500 | 146 / 500 / 500 | +0 |

## Pass 2 (9B post-memory) — could-not-complete, measured infeasibility

Memory built from new pass 1 exactly as Dec 23 methodology: 46 files, 15,337 accepted records, deterministic 4/5 folds. Pass 2 launched 4 shards × 2 jobs, preset 9b, escalation off. **0/46 suites completed in 9 minutes** and the run was stopped rather than let case-timeouts corrupt results. Measured single-case 9B probe (release binary, contended box): reasoning latency 45,803 ms, 90/90 passes, 15.0 CPU-seconds user time. At ~17,736 reasoning-invoked cases that is ~74 CPU-hours; this box is capped at 1.5 shared CPUs, i.e. ~49 wall-hours, and per-case time exceeds the 20 s case timeout, so suites would error, not score. Parallelizing harder cannot fix a CPU cap already oversubscribed (load 9.5 on 4 vCPUs). This is a compute-feasibility result, not a score: **no pass-2 number is claimed**. Options that keep protocol integrity: (1) run pass 2 on Stanley's RTX 3070/i9 hardware, (2) bit-identical SIMD/GPU optimization of reasoning-core inference then rerun, (3) memory-hit short-circuit before reasoning (changes what pass 2 measures; needs Stanley ruling). Dec 23 memory repeat (86.12%) remains the last completed post-memory number, without reasoning-core looping.

## Error taxonomy — Dec 26 pass 1

12,033 failures: reasoning 5,934 (49.3%), parse 2,089 (17.4%), arithmetic 2,030 (16.9%), missing-knowledge 1,975 (16.4%), format 5, retrieval/code/timeout 0. Vs aborted Dec 26 taxonomy: arithmetic 2,036→2,030, parse 2,086→2,089. Full taxonomy generated by `examples/bench_taxonomy.rs` over pass-1 receipts. Pass-2 taxonomy: could-not-check (pass 2 incomplete).

## Ranked next levers

1. **Multi-step word-problem compositional ledger** — coverage, not precision, binds: 649 calculations/19,221 cases; GSM8K 20/500, MATH 22/500, AQuA 67/254, DROP 32/304. Arithmetic+parse+reasoning failures = 83.6% of failures.

2. **Reasoning-core inference speed** — 9B preset is unusable at bench scale on CPU (15 CPU-s/case); SIMD packed-ternary or GPU dispatch is prerequisite for the 9B protocol and for phone latency.

3. **Corpus grounding back in runner path** — Dec 19 max hit 39.6% with encyclopaedia corpus; Dec 23/26 runner lacks it (QASC 42 vs 167, SciQ 181 vs 304, ARC-Easy 159 vs 267). Biggest single known delta.

4. **Code generation, not just verification** — HumanEval 15/164, MBPP 18/257 unchanged; code-verify ran 421 blocks, 0 repairs applied. Verification without a stronger generator cannot move these.

5. **Knowledge/continuation coverage** — LAMBADA 0/500, TriviaQA 2/500, HotpotQA 1/500, MMLU-Pro 58/500: retrieval/KB or Tier 2/3 escalation territory, honestly not Tier-1-fixable alone.


## Method / confounds

Same 46 suites, selected rows, prompts, scorers as Dec 23; cached datasets. Release runner built from 063ed46 (v0.3.14); preset OFF implies full 104M core installed, 1 pass; escalation off, Tier 1 only; Chimera Memory Layers shared across tiers in production (not absorbed into Tier-1 runner). Confounds: Dec 19 max had corpus grounding absent here; pass 2 confound unresolved (no number); shared-CPU latency not phone/N4000 latency; exact-memory repeat measures exposure-assisted retrieval, not learning. No frontier-parity claim; AI Mode projections not claimed.

## Historical docs

- [Dec 19 first run](pseudo-benchmarks-2026-12-19.md) · [rerun](pseudo-benchmarks-rerun-2026-12-19.md) · [boost](pseudo-benchmarks-boost-2026-12-19.md) · [max](pseudo-benchmarks-max-2026-12-19.md) · [Dec 23 comparison](pseudo-benchmarks-2026-12-23.md)
