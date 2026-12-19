# Pseudo-AI tier on public LLM benchmarks — 2026-12-19

Stanley asked for the Pseudo-AI tier benchmarked on every public LLM benchmark with public questions that can be run locally. This is that run: **46 benchmarks, 19,221 questions, 49 correct (0.25%), 760 extractably answered (4.0%)**.

## Headline finding (honest)

The Pseudo-AI tier, as shipped, **does not perform on standard LLM benchmarks**. It declines (escalates to core/expert, which were disabled for this run) on the large majority of questions, and where it does answer in benchmark format it is usually wrong or unextractable. There is no multiple-choice solver mechanism, no benchmark-style classification head, and word-problem arithmetic beyond its exact symbolic patterns mostly declines. The two HumanEval passes are real (template code that passes the hidden tests). This contradicts any frontier-parity reading of the Pseudo-AI tier on these suites; its measured strengths remain the authored exact/symbolic/conversational slices in the other pseudo docs. Closing this gap needs mechanisms aimed at these formats (MC choice scoring, classification, word-problem parsing) or escalation to Tier 2/3 — which is what the cascade does in production.

## Methodology

- Runner: `examples/pseudo_bench_runner.rs` — the real cascade with core/expert responders declining (empty, confidence 0), so only Pseudo-AI tiers (cache/rules/pseudo/ngram/hdc/retrieval, all CfC+DEQ brain-finalized) can answer. Escalation counts as no answer = wrong.
- Driver: `scripts/pseudo_benchmarks.py` (needs pyarrow). Datasets fetched as parquet from Hugging Face public splits with public labels (PIQA/SIQA from the original AI2 zips; they have no HF parquet), cached outside the repo (`~/workspace/pseudo-bench-data`), never committed, never trained on.
- Sampling: evenly-spaced deterministic sample, n=500 per benchmark or the full split when smaller (HumanEval 164, MBPP-sanitized 257, RTE 277, WNLI 71, COPA 100, CB 56, AIME24 30, DROP numeric subset 304, …).
- Prompts: zero-shot, standard format (MC: question + lettered choices + 'Answer with the letter…'; yes/no; numeric final answer; code-only for HumanEval/MBPP). No few-shot, no chain-of-thought scaffolding.
- Scoring: strict extraction (explicit answer letter, leading letter, or exact choice-text match; last number for numeric; alias containment for TriviaQA/SQuAD/HotpotQA; executed hidden tests for HumanEval/MBPP, 5 s timeout each). Unextractable = wrong; 'answered' counts extractable Pseudo-AI answers only.
- State: one cascade per benchmark (brain state persists across its questions, as in production); no cross-benchmark state. Debug build; latency is not reported as a result.
- SciQ choices are ordered correct-first (no shuffle) and RACE articles are truncated to 2000 chars; both noted as protocol deviations.

## Results

| Benchmark | Dataset (config/split) | n | Correct | Accuracy | Answered |
|---|---|---:|---:|---:|---:|
| mmlu | cais/mmlu (all/test) | 500 | 0 | 0.00% | 3 |
| mmlu_pro | TIGER-Lab/MMLU-Pro (default/test) | 500 | 1 | 0.20% | 2 |
| arc_easy | allenai/ai2_arc (ARC-Easy/test) | 500 | 0 | 0.00% | 0 |
| arc_challenge | allenai/ai2_arc (ARC-Challenge/test) | 500 | 0 | 0.00% | 0 |
| openbookqa | allenai/openbookqa (main/test) | 500 | 0 | 0.00% | 0 |
| commonsenseqa | tau/commonsense_qa (default/validation) | 500 | 1 | 0.20% | 1 |
| qasc | allenai/qasc (default/validation) | 500 | 0 | 0.00% | 0 |
| sciq | allenai/sciq (default/validation) | 500 | 0 | 0.00% | 0 |
| piqa | ybisk/piqa (plain_text/validation) | 500 | 0 | 0.00% | 0 |
| siqa | allenai/social_i_qa (default/validation) | 500 | 0 | 0.00% | 0 |
| winogrande | allenai/winogrande (winogrande_debiased/validation) | 500 | 0 | 0.00% | 1 |
| hellaswag | Rowan/hellaswag (default/validation) | 500 | 0 | 0.00% | 1 |
| truthfulqa_mc1 | truthfulqa/truthful_qa (multiple_choice/validation) | 500 | 0 | 0.00% | 0 |
| boolq | google/boolq (default/validation) | 500 | 7 | 1.40% | 12 |
| rte | nyu-mll/glue (rte/validation) | 277 | 1 | 0.36% | 2 |
| wnli | nyu-mll/glue (wnli/validation) | 71 | 0 | 0.00% | 0 |
| copa | aps/super_glue (copa/validation) | 100 | 0 | 0.00% | 0 |
| gsm8k | openai/gsm8k (main/test) | 500 | 0 | 0.00% | 23 |
| math | DigitalLearningGmbH/MATH-lighteval (default/test) | 500 | 3 | 0.60% | 56 |
| humaneval | openai/openai_humaneval (openai_humaneval/test) | 164 | 2 | 1.22% | 65 |
| mbpp | google-research-datasets/mbpp (sanitized/test) | 257 | 0 | 0.00% | 200 |
| lambada | EleutherAI/lambada_openai (en/test) | 500 | 0 | 0.00% | 7 |
| triviaqa | mandarjoshi/trivia_qa (rc.nocontext/validation) | 500 | 0 | 0.00% | 4 |
| squad | rajpurkar/squad (plain_text/validation) | 500 | 3 | 0.60% | 25 |
| logiqa_agieval | dmayhem93/agieval-logiqa-en (default/test) | 500 | 0 | 0.00% | 1 |
| race | ehovy/race (middle/validation) | 500 | 0 | 0.00% | 1 |
| anli_r3 | facebook/anli (plain_text/dev_r3) | 500 | 0 | 0.00% | 0 |
| xnli_en | facebook/xnli (en/validation) | 500 | 0 | 0.00% | 0 |
| wic | aps/super_glue (wic/validation) | 500 | 1 | 0.20% | 2 |
| cb | aps/super_glue (cb/validation) | 56 | 0 | 0.00% | 0 |
| drop | ucinlp/drop (default/validation) | 304 | 9 | 2.96% | 284 |
| aqua_rat | deepmind/aqua_rat (raw/validation) | 254 | 0 | 0.00% | 0 |
| svamp | ChilleD/SVAMP (default/test) | 300 | 1 | 0.33% | 3 |
| bbh_boolean | lukaemon/bbh (boolean_expressions/test) | 250 | 0 | 0.00% | 0 |
| bbh_tracking | lukaemon/bbh (tracking_shuffled_objects_three_objects/test) | 250 | 0 | 0.00% | 0 |
| aime24 | math-ai/aime24 (default/test) | 30 | 0 | 0.00% | 6 |
| sst2 | nyu-mll/glue (sst2/validation) | 500 | 0 | 0.00% | 1 |
| mrpc | nyu-mll/glue (mrpc/validation) | 408 | 2 | 0.49% | 3 |
| qqp | nyu-mll/glue (qqp/validation) | 500 | 11 | 2.20% | 42 |
| qnli | nyu-mll/glue (qnli/validation) | 500 | 3 | 0.60% | 6 |
| imdb | stanfordnlp/imdb (plain_text/test) | 500 | 2 | 0.40% | 3 |
| ag_news | fancyzhx/ag_news (default/test) | 500 | 0 | 0.00% | 0 |
| paws | google-research-datasets/paws (labeled_final/validation) | 500 | 0 | 0.00% | 0 |
| hotpotqa | hotpotqa/hotpot_qa (distractor/validation) | 500 | 0 | 0.00% | 4 |
| medmcqa | openlifescienceai/medmcqa (default/validation) | 500 | 1 | 0.20% | 1 |
| mnli | nyu-mll/glue (mnli/validation_matched) | 500 | 1 | 0.20% | 1 |

Raw results with tier counts and samples: `docs/benchmarks/pseudo-benchmarks-2026-12-19.json`.

## Not run, and why

- GPQA, Humanity's Last Exam: gated/private questions.
- SWE-bench / SWE-Gym, LiveCodeBench, BigCodeBench, DS-1000: need repo checkouts/Docker/test harnesses beyond a local prompt run; not attempted.
- IFEval: public, but faithful scoring needs its full verifier suite; not implemented here rather than approximated.
- MathQA, CosmosQA: no public parquet conversion on HF; DREAM: gated (401).
- MMLU test labels are public and were used; CommonsenseQA/PIQA/SIQA/Winogrande/HellaSwag/TruthfulQA/BoolQ/GLUE/SuperGLUE use validation/dev splits because test labels are hidden.
- Multimodal (MMMU etc.), long-context (RULER), and agent benchmarks (GAIA/WebArena) are out of scope for a text prompt runner.

## Reproduce

```
cargo build --example pseudo_bench_runner
python3 -m venv /tmp/benchvenv && /tmp/benchvenv/bin/pip install pyarrow
/tmp/benchvenv/bin/python scripts/pseudo_benchmarks.py --n 500
```
