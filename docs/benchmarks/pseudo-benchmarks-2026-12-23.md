# Pseudo-AI public benchmark comparison — 46 suites

**Tested Synthexis revision:** `e4350feebffa401fa0ef7a8395049b01be6f1c56` (`v0.3.11` source snapshot). This report compares the ordinary baseline with a same-question, first-pass-reference exact-memory repeat. It is a measurement of the tested Synthexis Rust Pseudo-AI stack and configuration—not of the StanPress browser port or the Intel N4000 target laptop.

## Headline scores

Accuracy here is **correct ÷ selected rows**; scorer-defined unanswered cases remain in that denominator. “Answered” and “wrong among answered” are reported separately.

| Run | Correct / answered / selected | Accuracy | Answered rate | Wrong among answered | No-answer / unscorable |
|---|---:|---:|---:|---:|---:|
| Baseline (first pass) | 7,185 / 17,732 / 19,221 | 37.38% | 92.25% | 10,547 (59.48%) | 1,489 |
| Exact-reference-memory repeat | 16,554 / 18,925 / 19,221 | 86.12% | 98.46% | 2,371 (12.53%) | 296 |

Across the same 19,221 selected rows, weighted accuracy rose by **48.74 percentage points** and mean suite accuracy rose from **36.91%** to **85.01%**. The repeat’s aggregate accuracy is **not** evidence of learned-weight improvement: it used public reference labels from the first pass in a local exact-query memory.

## What the repeat measures

The first-pass memory builder created **46 local memory files** with **15,337 accepted reference records** from all 46 public suites. It stores exact normalized-query references; **no model weights changed**. The reference label, not a model-generated answer, was treated as authoritative for memory scoring. There was no independent model verifier.

In the repeat, **15,344 of 19,221 cases** hit the memory store. Those hit cases produced 15,097 correct answers (98.39%) and 247 wrong answers. The **3,877 no-hit cases** scored 1,457 correct (37.58%); that is close to the baseline’s 37.38% weighted accuracy. The memory hit rate and the no-hit comparison show why the repeat score should be read as exposure-assisted retrieval rather than model learning.

A deterministic five-fold assignment put **15,350 cases** in the new-training partition and **3,837** in within-run holdout; duplicate normalized prompts take the more conservative role. The manifest also flags **34 cases** as overlapping a known local development archive. The held-out partition was excluded from the new pass-one-derived memory, but that does not rule out earlier or external exposure. The scorer’s case-level error count is **0** in the corrected baseline composite and **0** in the repeat; unanswered cases are counted separately above.

## Per-suite scores

Each cell is `correct / answered / selected`. Actual selected counts vary by source split; they are not all 500. Memory-hit counts are case-level pass-two counts.

| Suite | Pass 1: correct / answered / selected | Pass 2: correct / answered / selected | Pass 2 memory hits |
|---|---:|---:|---:|
| `mmlu` | 119 / 499 / 500 | 432 / 500 / 500 | 400 |
| `mmlu_pro` | 58 / 500 / 500 | 411 / 500 / 500 | 400 |
| `arc_easy` | 159 / 500 / 500 | 432 / 500 / 500 | 400 |
| `arc_challenge` | 126 / 500 / 500 | 423 / 500 / 500 | 391 |
| `openbookqa` | 165 / 500 / 500 | 438 / 500 / 500 | 400 |
| `commonsenseqa` | 118 / 500 / 500 | 425 / 500 / 500 | 400 |
| `qasc` | 42 / 500 / 500 | 408 / 500 / 500 | 400 |
| `sciq` | 181 / 500 / 500 | 435 / 500 / 500 | 400 |
| `piqa` | 271 / 500 / 500 | 450 / 500 / 500 | 400 |
| `siqa` | 197 / 500 / 500 | 441 / 500 / 500 | 398 |
| `winogrande` | 252 / 500 / 500 | 445 / 500 / 500 | 400 |
| `hellaswag` | 155 / 500 / 500 | 431 / 500 / 500 | 400 |
| `truthfulqa_mc1` | 162 / 500 / 500 | 435 / 500 / 500 | 390 |
| `boolq` | 304 / 500 / 500 | 461 / 500 / 500 | 398 |
| `rte` | 166 / 277 / 277 | 261 / 277 / 277 | 222 |
| `wnli` | 30 / 71 / 71 | 62 / 71 / 71 | 57 |
| `copa` | 50 / 100 / 100 | 89 / 100 / 100 | 80 |
| `gsm8k` | 16 / 500 / 500 | 394 / 500 / 500 | 392 |
| `math` | 23 / 489 / 500 | 308 / 499 / 500 | 400 |
| `humaneval` | 15 / 164 / 164 | 2 / 164 / 164 | 132 |
| `mbpp` | 18 / 257 / 257 | 196 / 257 / 257 | 206 |
| `lambada` | 0 / 10 / 500 | 398 / 403 / 500 | 400 |
| `triviaqa` | 2 / 14 / 500 | 398 / 402 / 500 | 398 |
| `squad` | 254 / 496 / 500 | 449 / 498 / 500 | 400 |
| `logiqa_agieval` | 150 / 500 / 500 | 436 / 500 / 500 | 400 |
| `race` | 205 / 500 / 500 | 444 / 500 / 500 | 400 |
| `anli_r3` | 173 / 500 / 500 | 436 / 500 / 500 | 400 |
| `xnli_en` | 241 / 500 / 500 | 451 / 500 / 500 | 400 |
| `wic` | 264 / 500 / 500 | 453 / 500 / 500 | 400 |
| `cb` | 12 / 56 / 56 | 48 / 56 / 56 | 45 |
| `drop` | 35 / 304 / 304 | 251 / 304 / 304 | 240 |
| `aqua_rat` | 70 / 251 / 254 | 216 / 254 / 254 | 204 |
| `svamp` | 55 / 300 / 300 | 245 / 300 / 300 | 240 |
| `bbh_boolean` | 250 / 250 / 250 | 250 / 250 / 250 | 200 |
| `bbh_tracking` | 208 / 250 / 250 | 241 / 250 / 250 | 200 |
| `aime24` | 0 / 29 / 30 | 24 / 30 / 30 | 24 |
| `sst2` | 339 / 500 / 500 | 471 / 500 / 500 | 400 |
| `mrpc` | 274 / 408 / 408 | 380 / 408 / 408 | 327 |
| `qqp` | 321 / 500 / 500 | 460 / 500 / 500 | 400 |
| `mnli` | 230 / 500 / 500 | 445 / 500 / 500 | 400 |
| `qnli` | 387 / 500 / 500 | 469 / 500 / 500 | 400 |
| `imdb` | 363 / 500 / 500 | 472 / 500 / 500 | 400 |
| `ag_news` | 345 / 500 / 500 | 463 / 500 / 500 | 400 |
| `paws` | 233 / 500 / 500 | 453 / 500 / 500 | 400 |
| `hotpotqa` | 1 / 7 / 500 | 398 / 402 / 500 | 400 |
| `medmcqa` | 146 / 500 / 500 | 424 / 500 / 500 | 400 |

The baseline composite includes the successful corrected retries for PIQA (**271/500**) and SocialIQA (**197/500**) exactly once. The earlier ZIP-adapter harness errors are excluded from scored rows and the denominator; they are not model failures.

## Dataset and license provenance

The same suite set, selected global row indices, selected sample records, prompt hashes, reference-label hashes, and content-addressed source-shard identities were compared across runs. Prompt hashes, label hashes, row indices, selected records, and normalized shard URL/SHA-256/size/row metadata match **46/46**. Dataset revision identifiers match **44/46**; PIQA and SocialIQA were reconstructed from current AI2 ZIP archives and have no pinned historical revision in the receipts. Their archive and member SHA-256 values are retained in the local receipt.

“Reported license metadata” below preserves the surfaced identifier or source note in the provenance record. Notes such as “see GLUE,” “see SuperGLUE,” “see XNLI,” “see AGIEval,” or “see dataset card” are not treated as a precise license identifier. † marks the four suites whose license metadata was flagged uncertain in the local manifest: HellaSwag, OpenBookQA, PIQA and Winogrande. The suites were included in local memory per the owner’s instruction; public availability is **not** treated as rights clearance. Raw questions and labels are not redistributed.

| Suite | Dataset source, split, config | Dataset revision or archive digest | Reported license metadata |
|---|---|---|---|
| `mmlu` | [cais/mmlu](<https://huggingface.co/api/datasets/cais/mmlu>)<br>split `test` · config `all` | `c30699e8356da336a370243923dbaf21066bb9fe` | MIT |
| `mmlu_pro` | [TIGER-Lab/MMLU-Pro](<https://huggingface.co/api/datasets/TIGER-Lab/MMLU-Pro>)<br>split `test` · config `default` | `b189ec765aa7ed75c8acfea42df31fdae71f97be` | MIT |
| `arc_easy` | [allenai/ai2_arc](<https://huggingface.co/api/datasets/allenai/ai2_arc>)<br>split `test` · config `ARC-Easy` | `210d026faf9955653af8916fad021475a3f00453` | CC-BY-SA-4.0 |
| `arc_challenge` | [allenai/ai2_arc](<https://huggingface.co/api/datasets/allenai/ai2_arc>)<br>split `test` · config `ARC-Challenge` | `210d026faf9955653af8916fad021475a3f00453` | CC-BY-SA-4.0 |
| `openbookqa` | [allenai/openbookqa](<https://huggingface.co/api/datasets/allenai/openbookqa>)<br>split `test` · config `main` | `388097ea7776314e93a529163e0fea805b8a6454` | Apache-2.0 † |
| `commonsenseqa` | [tau/commonsense_qa](<https://huggingface.co/api/datasets/tau/commonsense_qa>)<br>split `validation` · config `default` | `94630fe30dad47192a8546eb75f094926d47e155` | MIT |
| `qasc` | [allenai/qasc](<https://huggingface.co/api/datasets/allenai/qasc>)<br>split `validation` · config `default` | `a34ba204eb9a33b919c10cc08f4f1c8dae5ec070` | CC-BY-4.0 |
| `sciq` | [allenai/sciq](<https://huggingface.co/api/datasets/allenai/sciq>)<br>split `validation` · config `default` | `2c94ad3e1aafab77146f384e23536f97a4849815` | CC-BY-NC-3.0 |
| `piqa` | [AI2 archive](<https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip>)<br>split `validation` · config `plain_text` | archive SHA-256 `54d32a04f59a7e354396f321723c8d7ec35cc6b08506563d8d1ffcc15ce98ddd`; historical revision not provable | AFL-3.0 † |
| `siqa` | [AI2 archive](<https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip>)<br>split `validation` · config `default` | archive SHA-256 `ee073914a0fc33265cfbcfc50ec20df9b2e07809c3f420f599138d1f394ef5c3`; historical revision not provable | CC-BY-4.0 |
| `winogrande` | [allenai/winogrande](<https://huggingface.co/api/datasets/allenai/winogrande>)<br>split `validation` · config `winogrande_debiased` | `01e74176c63542e6b0bcb004dcdea22d94fb67b5` | CC-BY-4.0 † |
| `hellaswag` | [Rowan/hellaswag](<https://huggingface.co/api/datasets/Rowan/hellaswag>)<br>split `validation` · config `default` | `218ec52e09a7e7462a5400043bb9a69a41d06b76` | MIT † |
| `truthfulqa_mc1` | [truthfulqa/truthful_qa](<https://huggingface.co/api/datasets/truthfulqa/truthful_qa>)<br>split `validation` · config `multiple_choice` | `741b8276f2d1982aa3d5b832d3ee81ed3b896490` | Apache-2.0 |
| `boolq` | [google/boolq](<https://huggingface.co/api/datasets/google/boolq>)<br>split `validation` · config `default` | `35b264d03638db9f4ce671b711558bf7ff0f80d5` | CC-BY-SA-3.0 |
| `rte` | [nyu-mll/glue](<https://huggingface.co/api/datasets/nyu-mll/glue>)<br>split `validation` · config `rte` | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | see GLUE |
| `wnli` | [nyu-mll/glue](<https://huggingface.co/api/datasets/nyu-mll/glue>)<br>split `validation` · config `wnli` | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | see GLUE |
| `copa` | [aps/super_glue](<https://huggingface.co/api/datasets/aps/super_glue>)<br>split `validation` · config `copa` | `3de24cf8022e94f4ee4b9d55a6f539891524d646` | see SuperGLUE |
| `gsm8k` | [openai/gsm8k](<https://huggingface.co/api/datasets/openai/gsm8k>)<br>split `test` · config `main` | `740312add88f781978c0658806c59bc2815b9866` | MIT |
| `math` | [DigitalLearningGmbH/MATH-lighteval](<https://huggingface.co/api/datasets/SevenAIGmbH/MATH-lighteval>)<br>split `test` · config `default` | `0530c78699ea5e8eb5530600900e1f328b48acad` | MIT (MATH) |
| `humaneval` | [openai/openai_humaneval](<https://huggingface.co/api/datasets/openai/openai_humaneval>)<br>split `test` · config `openai_humaneval` | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | MIT |
| `mbpp` | [google-research-datasets/mbpp](<https://huggingface.co/api/datasets/google-research-datasets/mbpp>)<br>split `test` · config `sanitized` | `4bb6404fdc6cacfda99d4ac4205087b89d32030c` | CC-BY-4.0 |
| `lambada` | [EleutherAI/lambada_openai](<https://huggingface.co/api/datasets/EleutherAI/lambada_openai>)<br>split `test` · config `en` | `900124bf3b8235c6daf21033af9948b3f07346c4` | MIT |
| `triviaqa` | [mandarjoshi/trivia_qa](<https://huggingface.co/api/datasets/mandarjoshi/trivia_qa>)<br>split `validation` · config `rc.nocontext` | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` | Apache-2.0 |
| `squad` | [rajpurkar/squad](<https://huggingface.co/api/datasets/rajpurkar/squad>)<br>split `validation` · config `plain_text` | `7b6d24c440a36b6815f21b70d25016731768db1f` | CC-BY-SA-4.0 |
| `logiqa_agieval` | [dmayhem93/agieval-logiqa-en](<https://huggingface.co/api/datasets/dmayhem93/agieval-logiqa-en>)<br>split `test` · config `default` | `cf433ae10de7f2bc2c772166c37ef7a9b62ed3a1` | AGIEval |
| `race` | [ehovy/race](<https://huggingface.co/api/datasets/ehovy/race>)<br>split `validation` · config `middle` | `2fec9fd81f1dc971569a9b729c43f2f0e6436637` | see dataset card |
| `anli_r3` | [facebook/anli](<https://huggingface.co/api/datasets/facebook/anli>)<br>split `dev_r3` · config `plain_text` | `8e4813d81f46d313dac7892e1c28076917cfcdf9` | CC-BY-NC-4.0 |
| `xnli_en` | [facebook/xnli](<https://huggingface.co/api/datasets/facebook/xnli>)<br>split `validation` · config `en` | `b8dd5d7af51114dbda02c0e3f6133f332186418e` | see XNLI |
| `wic` | [aps/super_glue](<https://huggingface.co/api/datasets/aps/super_glue>)<br>split `validation` · config `wic` | `3de24cf8022e94f4ee4b9d55a6f539891524d646` | see SuperGLUE |
| `cb` | [aps/super_glue](<https://huggingface.co/api/datasets/aps/super_glue>)<br>split `validation` · config `cb` | `3de24cf8022e94f4ee4b9d55a6f539891524d646` | see SuperGLUE |
| `drop` | [ucinlp/drop](<https://huggingface.co/api/datasets/ucinlp/drop>)<br>split `validation` · config `default` | `95cda593fae71b60b5b19f82de3fcf3298c1239c` | CC-BY-4.0 |
| `aqua_rat` | [deepmind/aqua_rat](<https://huggingface.co/api/datasets/deepmind/aqua_rat>)<br>split `validation` · config `raw` | `33301c6a050c96af81f63cad5562cb5363e88971` | Apache-2.0 |
| `svamp` | [ChilleD/SVAMP](<https://huggingface.co/api/datasets/ChilleD/SVAMP>)<br>split `test` · config `default` | `5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef` | see dataset card |
| `bbh_boolean` | [lukaemon/bbh](<https://huggingface.co/api/datasets/lukaemon/bbh>)<br>split `test` · config `boolean_expressions` | `982bb89fd79532a8ac676a61fc42eb1aeec63f99` | MIT |
| `bbh_tracking` | [lukaemon/bbh](<https://huggingface.co/api/datasets/lukaemon/bbh>)<br>split `test` · config `tracking_shuffled_objects_three_objects` | `982bb89fd79532a8ac676a61fc42eb1aeec63f99` | MIT |
| `aime24` | [math-ai/aime24](<https://huggingface.co/api/datasets/math-ai/aime24>)<br>split `test` · config `default` | `83a7f387baaa524a8bda0022eac0541582297103` | see dataset card |
| `sst2` | [nyu-mll/glue](<https://huggingface.co/api/datasets/nyu-mll/glue>)<br>split `validation` · config `sst2` | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | see GLUE |
| `mrpc` | [nyu-mll/glue](<https://huggingface.co/api/datasets/nyu-mll/glue>)<br>split `validation` · config `mrpc` | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | see GLUE |
| `qqp` | [nyu-mll/glue](<https://huggingface.co/api/datasets/nyu-mll/glue>)<br>split `validation` · config `qqp` | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | see GLUE |
| `mnli` | [nyu-mll/glue](<https://huggingface.co/api/datasets/nyu-mll/glue>)<br>split `validation_matched` · config `mnli` | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | see GLUE |
| `qnli` | [nyu-mll/glue](<https://huggingface.co/api/datasets/nyu-mll/glue>)<br>split `validation` · config `qnli` | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | see GLUE |
| `imdb` | [stanfordnlp/imdb](<https://huggingface.co/api/datasets/stanfordnlp/imdb>)<br>split `test` · config `plain_text` | `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` | see dataset card |
| `ag_news` | [fancyzhx/ag_news](<https://huggingface.co/api/datasets/fancyzhx/ag_news>)<br>split `test` · config `default` | `eb185aade064a813bc0b7f42de02595523103ca4` | see dataset card |
| `paws` | [google-research-datasets/paws](<https://huggingface.co/api/datasets/google-research-datasets/paws>)<br>split `validation` · config `labeled_final` | `161ece9501cf0a11f3e48bd356eaa82de46d6a09` | see dataset card |
| `hotpotqa` | [hotpotqa/hotpot_qa](<https://huggingface.co/api/datasets/hotpotqa/hotpot_qa>)<br>split `validation` · config `distractor` | `1908d6afbbead072334abe2965f91bd2709910ab` | CC-BY-SA-4.0 |
| `medmcqa` | [openlifescienceai/medmcqa](<https://huggingface.co/api/datasets/openlifescienceai/medmcqa>)<br>split `validation` · config `default` | `91c6572c454088bf71b679ad90aa8dffcd0d5868` | MIT |

## Reproducibility and limits

- Both passes tested Synthexis revision `e4350feebffa401fa0ef7a8395049b01be6f1c56`. The baseline runner SHA-256 is `90fa9376002a76ccad67de5ef9422a3746e55edf510cd5140fbd5b510627838c`; the memory-repeat runner SHA-256 is `f9667af00a599110b00b85e7ed748d9abc95f94906e479e6e6137247e3b13d92`.
- Both runs requested up to 500 rows per suite, with a 30-second case timeout, a 3,600-second suite timeout, and a 2.0 GB maximum individual Parquet-shard download. Each result used isolated fresh inference; pass two additionally loaded the local reference memory.
- The baseline composite receipt SHA-256 is `73ed0eda1b0940423802e96a243595a70c32da9ad1a9e9ccfc4dfd54d5c90b6f`. The local memory manifest SHA-256 is `43927b092ba98fd36d774175072ce1071e6c580f00eace21cdb01fe00d2a96a4`. Full case data and memory files remain outside Git; the report publishes aggregate per-suite scores and source metadata only.
- Reproduction code is checked in at the [suite runner](../../eval/run_reconstructed_public_suites.py), [first-pass memory builder](../../eval/build_first_pass_generation_memories.py), and [per-case Rust runner](../../examples/pseudo_bench_generation_memory_runner.rs). Benchmark question/label datasets, case outputs, and generated memory files are local inputs or outputs, not part of these source files.
- The two runs share the same selected questions and labels; pass two is therefore not an independent held-out benchmark. The reference-memory label overlay also means these results do not measure weight training.
- The scores do not establish general LLM parity, broad coding or reasoning ability, StanPress plugin parity, or target-device performance. No N4000 measurement was made.

For a source-audited inventory of Pseudo-AI’s components, request paths, retrieval systems and memory boundaries, see [Pseudo-AI: components and how they work together](../pseudo-ai-architecture.md). The StanPress benchmark-scope note separately states that these scores do not measure the browser port.
