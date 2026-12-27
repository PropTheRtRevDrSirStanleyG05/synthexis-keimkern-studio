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
| **Dec 26/27 pass 1 rerun, preset OFF, interconnection+latency+hedge-fix (v0.3.17, 58899f9)** | **7,698 / 18,081 / 19,221** | **40.05%** | **+510 vs unified pass 1 (7,188), +513 vs Dec 23 baseline, +94 vs Dec 19 max corpus run (7,604)** |
| Dec 26 pass 2 post-memory, preset 9B | could-not-complete | — | See infeasibility section below; memory built (46 files, 15,337 records), 0/46 suites finished in 9 min before stop |
| **Dec 26 pass 1 rerun, preset OFF, interconnection+latency/parity (v0.3.16, 378c29d)** | **7,054 / 16,651 / 19,221** | **36.70%** | **−134 vs unified pass 1, −131 vs Dec 23; math/knowledge gains outweighed by NLI collapse (see below)** |
| Dec 26 pass 2 rerun, preset 9B, timeout 600s | dropped per Stanley 30s rule | — | Memory built (46 files, 15,337 records); 0 suites/cases completed in first ~40s, speed unchanged vs 45.8s/case, dropped, no number claimed |

## Dec 26 pass 1 — what actually moved

Unified executive confirmed firing in attribution, not annotation: calculator calculations=649, corrected=5, hedged=3, executive-selection cases=17722, winner=calculator 82, winner=agree 23, structured-no-competitor 11566, reasoning-core cases=17736 (preset off, 1 pass), code-verify blocks=421 (unverified 265, repair applied 0), citation checked=0, router abstain/escalate=0/0.

Per-suite movement vs Dec 23: SVAMP 55→62 (+7), GSM8K 16→20 (+4), MATH 23→22 (−1), ANLI-R3 173→172 (−1), DROP 35→32 (−3), AQuA-RAT 70→67 (−3); all other 40 suites identical. Net +3. The executive now *can* change selection (82 calculator wins) but word-problem coverage is still the binding constraint: 649 calculations across 19,221 cases.

Latency pass 1 (release runner, 4 shards × 2 jobs, shared-CPU box): mean 412 ms/case, p95 795 ms, max 5803 ms; wall ~18 min for 46 suites. Answered 17,723/19,221 (92.21%); wrong among answered 10,535 (59.44%).

## Per-suite — old vs new side by side

Each cell `correct / answered / selected`. Δ = Dec 26 pass 1 correct − Dec 23 baseline correct.

| Suite | Dec 23 baseline | Dec 23 memory repeat | Dec 26 pass 1 (Off) | Δ vs baseline | Dec 26 rerun pass 1 (Off, 378c29d) | Δ vs Dec 26 pass 1 |
|---|---:|---:|---:|---:|---:|---:|
| `mmlu` | 119 / 499 / 500 | 432 / 500 / 500 | 119 / 499 / 500 | +0 | 131 / 499 / 500 | +12 |
| `mmlu_pro` | 58 / 500 / 500 | 411 / 500 / 500 | 58 / 499 / 500 | +0 | 60 / 499 / 500 | +2 |
| `arc_easy` | 159 / 500 / 500 | 432 / 500 / 500 | 159 / 500 / 500 | +0 | 266 / 500 / 500 | +107 |
| `arc_challenge` | 126 / 500 / 500 | 423 / 500 / 500 | 126 / 500 / 500 | +0 | 112 / 500 / 500 | -14 |
| `openbookqa` | 165 / 500 / 500 | 438 / 500 / 500 | 165 / 500 / 500 | +0 | 117 / 500 / 500 | -48 |
| `commonsenseqa` | 118 / 500 / 500 | 425 / 500 / 500 | 118 / 500 / 500 | +0 | 166 / 500 / 500 | +48 |
| `qasc` | 42 / 500 / 500 | 408 / 500 / 500 | 42 / 500 / 500 | +0 | 167 / 500 / 500 | +125 |
| `sciq` | 181 / 500 / 500 | 435 / 500 / 500 | 181 / 500 / 500 | +0 | 303 / 500 / 500 | +122 |
| `piqa` | 271 / 500 / 500 | 450 / 500 / 500 | 271 / 500 / 500 | +0 | 284 / 500 / 500 | +13 |
| `siqa` | 197 / 500 / 500 | 441 / 500 / 500 | 197 / 500 / 500 | +0 | 180 / 500 / 500 | -17 |
| `winogrande` | 252 / 500 / 500 | 445 / 500 / 500 | 252 / 500 / 500 | +0 | 253 / 500 / 500 | +1 |
| `hellaswag` | 155 / 500 / 500 | 431 / 500 / 500 | 155 / 500 / 500 | +0 | 155 / 500 / 500 | +0 |
| `truthfulqa_mc1` | 162 / 500 / 500 | 435 / 500 / 500 | 162 / 500 / 500 | +0 | 134 / 500 / 500 | -28 |
| `boolq` | 304 / 500 / 500 | 461 / 500 / 500 | 304 / 500 / 500 | +0 | 304 / 500 / 500 | +0 |
| `rte` | 166 / 277 / 277 | 261 / 277 / 277 | 166 / 277 / 277 | +0 | 166 / 277 / 277 | +0 |
| `wnli` | 30 / 71 / 71 | 62 / 71 / 71 | 30 / 71 / 71 | +0 | 30 / 71 / 71 | +0 |
| `copa` | 50 / 100 / 100 | 89 / 100 / 100 | 50 / 100 / 100 | +0 | 62 / 100 / 100 | +12 |
| `gsm8k` | 16 / 500 / 500 | 394 / 500 / 500 | 20 / 500 / 500 | +4 | 24 / 500 / 500 | +4 |
| `math` | 23 / 489 / 500 | 308 / 499 / 500 | 22 / 489 / 500 | -1 | 33 / 489 / 500 | +11 |
| `humaneval` | 15 / 164 / 164 | 2 / 164 / 164 | 15 / 164 / 164 | +0 | 15 / 164 / 164 | +0 |
| `mbpp` | 18 / 257 / 257 | 196 / 257 / 257 | 18 / 257 / 257 | +0 | 18 / 257 / 257 | +0 |
| `lambada` | 0 / 10 / 500 | 398 / 403 / 500 | 0 / 10 / 500 | +0 | 0 / 10 / 500 | +0 |
| `triviaqa` | 2 / 14 / 500 | 398 / 402 / 500 | 2 / 14 / 500 | +0 | 52 / 241 / 500 | +50 |
| `squad` | 254 / 496 / 500 | 449 / 498 / 500 | 254 / 495 / 500 | +0 | 254 / 495 / 500 | +0 |
| `logiqa_agieval` | 150 / 500 / 500 | 436 / 500 / 500 | 150 / 500 / 500 | +0 | 144 / 500 / 500 | -6 |
| `race` | 205 / 500 / 500 | 444 / 500 / 500 | 205 / 500 / 500 | +0 | 202 / 500 / 500 | -3 |
| `anli_r3` | 173 / 500 / 500 | 436 / 500 / 500 | 172 / 499 / 500 | -1 | 0 / 0 / 500 | -172 |
| `xnli_en` | 241 / 500 / 500 | 451 / 500 / 500 | 241 / 500 / 500 | +0 | 24 / 45 / 500 | -217 |
| `wic` | 264 / 500 / 500 | 453 / 500 / 500 | 264 / 500 / 500 | +0 | 264 / 500 / 500 | +0 |
| `cb` | 12 / 56 / 56 | 48 / 56 / 56 | 12 / 56 / 56 | +0 | 0 / 0 / 56 | -12 |
| `drop` | 35 / 304 / 304 | 251 / 304 / 304 | 32 / 303 / 304 | -3 | 31 / 303 / 304 | -1 |
| `aqua_rat` | 70 / 251 / 254 | 216 / 254 / 254 | 67 / 246 / 254 | -3 | 71 / 246 / 254 | +4 |
| `svamp` | 55 / 300 / 300 | 245 / 300 / 300 | 62 / 300 / 300 | +7 | 77 / 300 / 300 | +15 |
| `bbh_boolean` | 250 / 250 / 250 | 250 / 250 / 250 | 250 / 250 / 250 | +0 | 250 / 250 / 250 | +0 |
| `bbh_tracking` | 208 / 250 / 250 | 241 / 250 / 250 | 208 / 250 / 250 | +0 | 208 / 250 / 250 | +0 |
| `aime24` | 0 / 29 / 30 | 24 / 30 / 30 | 0 / 29 / 30 | +0 | 0 / 29 / 30 | +0 |
| `sst2` | 339 / 500 / 500 | 471 / 500 / 500 | 339 / 500 / 500 | +0 | 346 / 500 / 500 | +7 |
| `mrpc` | 274 / 408 / 408 | 380 / 408 / 408 | 274 / 408 / 408 | +0 | 274 / 408 / 408 | +0 |
| `qqp` | 321 / 500 / 500 | 460 / 500 / 500 | 321 / 500 / 500 | +0 | 321 / 500 / 500 | +0 |
| `mnli` | 230 / 500 / 500 | 445 / 500 / 500 | 230 / 500 / 500 | +0 | 45 / 84 / 500 | -185 |
| `qnli` | 387 / 500 / 500 | 469 / 500 / 500 | 387 / 500 / 500 | +0 | 387 / 500 / 500 | +0 |
| `imdb` | 363 / 500 / 500 | 472 / 500 / 500 | 363 / 500 / 500 | +0 | 363 / 500 / 500 | +0 |
| `ag_news` | 345 / 500 / 500 | 463 / 500 / 500 | 345 / 500 / 500 | +0 | 352 / 500 / 500 | +7 |
| `paws` | 233 / 500 / 500 | 453 / 500 / 500 | 233 / 500 / 500 | +0 | 233 / 500 / 500 | +0 |
| `hotpotqa` | 1 / 7 / 500 | 398 / 402 / 500 | 1 / 7 / 500 | +0 | 16 / 134 / 500 | +15 |
| `medmcqa` | 146 / 500 / 500 | 424 / 500 / 500 | 146 / 500 / 500 | +0 | 160 / 500 / 500 | +14 |


## Dec 26 rerun pass 1 (interconnection + latency/parity, 378c29d) — what moved

**7,054 / 16,651 answered / 19,221 = 36.70%**, down 134 from unified-executive pass 1 (7,188) and 131 from Dec 23 baseline (7,185), despite real math/knowledge gains. Wall ~34 min (4 shards × 2 jobs, duplicate run5 shards killed at 21:01 PST to free CPU; run4 receipts adopted). Case latency mean 726 ms, p95 1,491 ms, max 14,680 ms (probe before full: GSM8K/MMLU/MBPP first-20 mean 1.26/1.42/2.22 s incl. ~9 s first-case startup; corpus .kbin sidecar removed the 32–42 s re-parse loop).

Gains: QASC 42→167 (+125), SciQ 181→303 (+122), ARC-Easy 159→266 (+107), CommonsenseQA 118→166 (+48), TriviaQA 2→52 (+50), PIQA 271→284, SVAMP 62→77, MATH 22→33, GSM8K 20→24, AQuA 67→71, HotpotQA 1→16, MMLU 119→131, MedMCQA 146→160, COPA 50→62. Corpus grounding bound in runner is doing exactly what Dec 19 max predicted.

Losses, concentrated: **NLI collapse** — ANLI-R3 172→0 (0 answered), CB 12→0 (0 answered), MNLI 230→45 (84 answered), XNLI 241→24 (45 answered): −586 combined, swamping +569 of gains elsewhere (total losses −703). Also OpenBookQA 165→117, TruthfulQA 162→134, ARC-Challenge 126→112, SIQA 197→180, LogiQA 150→144. NLI answered-rate collapse (not wrong-answer drift) points at citation-hedge/decline or corpus-bonus interference with the entailment head — next fix target, measured, not hidden.

Mechanism counts: calculator calculations=653, corrected=5, hedged=3, executive-selection cases=18,077, winner=calculator 83 (compositional 17), winner=agree 299, structured-no-competitor 11,215, reasoning-core cases=18,090 (Off, 1 pass), citation checked=2,704 sentences, dropped=0, hedged cases=1,434, code-verify blocks=421 (unverified 298, repair applied 0), router abstain/escalate=0/0. Runner errors: 4 cases (incl. 2 char-boundary panics in calc_tools/drop paths — fix owed).

Pass 2 rerun: memory built from rerun pass 1 (46 files, 15,337 records), preset 9B, case timeout raised to 600 s per Stanley. First-30-seconds probe: 0 suites and 0 cases completed in ~40 s across 4 shards — inference speed unchanged vs prior 45.8 s/case probe — so pass 2 was **dropped per Stanley's rule** and pass 1 reported. No pass-2 number claimed; Dec 23 memory repeat 86.12% remains last completed post-memory number.

Taxonomy rerun pass 1: 12,167 failures — reasoning 6,087 (50.0%), missing-knowledge 2,072 (17.0%), parse 2,024 (16.6%), arithmetic 1,979 (16.3%), format 5. Arithmetic failures fell 2,030→1,979; reasoning failures rose with NLI declines classified there.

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

## Dec 26/27 hedge-fixed rerun pass 1 (v0.3.17) — new headline

**7,698 / 18,081 answered / 19,221 = 40.05%**, preset OFF pre-memory, 4 shards x 2 jobs, escalation off, corpus parity bound (.kbin sidecar). +510 vs unified-executive pass 1 (7,188 = 37.40%), +513 vs Dec 23 baseline (7,185), +94 vs Dec 19 max corpus run (7,604 = 39.6%). The v0.3.16 rerun (7,054) NLI collapse was citation-hedge format breakage, fixed in v0.3.17 (ANLI 173, CB 12, MNLI 230, XNLI 241 restored). Pass 2 post-memory 9B dropped per Stanley 30-second rule: 600s case timeout applied, 0 suites in probe window, inference rate unchanged (~45.8s/case prior probe); no pass-2 number claimed, Dec 23 memory repeat 86.12% remains last completed post-memory result.

Mechanism counts: calculator calculations=653 corrected=5 hedged=3, executive winner=calculator 83 + compositional 17, agree 299, structured-no-competitor 11218, citation checked=2707 hedged cases=2280 (metadata-only for structured), code-verify blocks=421 unverified=317 repair applied=0, router abstain/escalate 0/0. Latency mean 693ms p95 1508ms max 15412ms. Taxonomy failures 11,523: reasoning 5,553 (48.2%), parse 2,020 (17.5%), arithmetic 1,984 (17.2%), missing-knowledge 1,961 (17.0%), format 5.

| Suite | Dec 26 unified pass1 | Hedge-fixed rerun | Delta |
|---|---:|---:|---:|

| ag_news | 345/500/500 | 351/500/500 | +6 |

| aime24 | 0/29/30 | 0/29/30 | +0 |

| anli_r3 | 172/499/500 | 173/500/500 | +1 |

| aqua_rat | 67/246/254 | 69/246/254 | +2 |

| arc_challenge | 126/500/500 | 125/500/500 | -1 |

| arc_easy | 159/500/500 | 263/500/500 | +104 |

| bbh_boolean | 250/250/250 | 250/250/250 | +0 |

| bbh_tracking | 208/250/250 | 208/250/250 | +0 |

| boolq | 304/500/500 | 304/500/500 | +0 |

| cb | 12/56/56 | 12/56/56 | +0 |

| commonsenseqa | 118/500/500 | 164/500/500 | +46 |

| copa | 50/100/100 | 64/100/100 | +14 |

| drop | 32/303/304 | 31/304/304 | -1 |

| gsm8k | 20/500/500 | 24/500/500 | +4 |

| hellaswag | 155/500/500 | 155/500/500 | +0 |

| hotpotqa | 1/7/500 | 16/134/500 | +15 |

| humaneval | 15/164/164 | 15/164/164 | +0 |

| imdb | 363/500/500 | 364/500/500 | +1 |

| lambada | 0/10/500 | 0/10/500 | +0 |

| logiqa_agieval | 150/500/500 | 150/500/500 | +0 |

| math | 22/489/500 | 33/489/500 | +11 |

| mbpp | 18/257/257 | 18/257/257 | +0 |

| medmcqa | 146/500/500 | 152/500/500 | +6 |

| mmlu | 119/499/500 | 130/499/500 | +11 |

| mmlu_pro | 58/499/500 | 64/500/500 | +6 |

| mnli | 230/500/500 | 230/500/500 | +0 |

| mrpc | 274/408/408 | 274/408/408 | +0 |

| openbookqa | 165/500/500 | 128/500/500 | -37 |

| paws | 233/500/500 | 233/500/500 | +0 |

| piqa | 271/500/500 | 292/500/500 | +21 |

| qasc | 42/500/500 | 168/500/500 | +126 |

| qnli | 387/500/500 | 387/500/500 | +0 |

| qqp | 321/500/500 | 321/500/500 | +0 |

| race | 205/500/500 | 203/500/500 | -2 |

| rte | 166/277/277 | 166/277/277 | +0 |

| sciq | 181/500/500 | 301/500/500 | +120 |

| siqa | 197/500/500 | 200/500/500 | +3 |

| squad | 254/495/500 | 254/496/500 | +0 |

| sst2 | 339/500/500 | 344/500/500 | +5 |

| svamp | 62/300/300 | 77/300/300 | +15 |

| triviaqa | 2/14/500 | 52/241/500 | +50 |

| truthfulqa_mc1 | 162/500/500 | 146/500/500 | -16 |

| wic | 264/500/500 | 264/500/500 | +0 |

| winogrande | 252/500/500 | 252/500/500 | +0 |

| wnli | 30/71/71 | 30/71/71 | +0 |

| xnli_en | 241/500/500 | 241/500/500 | +0 |
