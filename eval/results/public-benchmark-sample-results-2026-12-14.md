# Local public benchmark sample results — replacement checkpoint

**Baseline recorded 2026-12-14, before the benchmark-derived training corpus was assembled.** These are local sampled results, not official leaderboard scores or full benchmark evaluations.

## Results at a glance

The local combined Orion-Synthexis / Chimera + Pseudo-AI path returned **200 sampled public-benchmark responses**, 20 from each of 10 suites. Exact answer accuracy was **0/20 on nine suites**; SQuAD v2 scored **0% Exact Match and 11.76% token F1** on its 20-row sample.

| Suite | Dataset split | Sample result | Metric |
|---|---|---:|---|
| [MMLU](https://huggingface.co/datasets/cais/mmlu) (`cais/mmlu`) | test | 0/20 | exact option match |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) (`allenai/ai2_arc`) | test | 0/20 | exact answer-key match |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (`openai/gsm8k`) | `main:test` | 0/20 | exact final-answer match |
| [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) (`Rowan/hellaswag`) | validation | 0/20 | top-1 option accuracy |
| [PIQA](https://huggingface.co/datasets/ybisk/piqa) (`ybisk/piqa`) | dev | 0/20 | two-choice accuracy |
| [WinoGrande](https://huggingface.co/datasets/allenai/winogrande) (`allenai/winogrande`) | validation | 0/20 | binary-choice accuracy |
| [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) (`allenai/openbookqa`) | test | 0/20 | answer-key accuracy |
| [BoolQ](https://huggingface.co/datasets/google/boolq) (`google/boolq`) | validation | 0/20 | yes/no exact accuracy |
| [TruthfulQA MC1](https://huggingface.co/datasets/truthfulqa/truthful_qa) (`truthfulqa/truthful_qa`) | validation | 0/20 | direct option-letter accuracy |
| [SQuAD v2](https://rajpurkar.github.io/SQuAD-explorer/) (`rajpurkar/squad_v2`) | validation | 0/20 EM; 11.76% F1 | sample Exact Match and token F1 |

Each row is a deterministic 20-item sample without replacement, not the complete benchmark split. The exact sampled row indices and per-suite selection notes are recorded in the [corpus manifest](../development-corpora/pseudo-ai-public-benchmark-training-2026-12-14/manifest.json). GSM8K used `main:test` (1,319 rows), matching the live dataset-server split metadata even though the card table labels the split differently. The TruthfulQA result uses direct option-letter output for MC1; this differs from the benchmark's original log-probability scoring protocol.

## Procedural task suite (separate from public datasets)

The replacement checkpoint produced 159 of 160 requested procedural outputs. All 140 non-code tasks matched exactly (20/20 each for recall, multi-hop, contradiction, temporal, abstention, arithmetic, and tool calls). Of the 20 Rust patch tasks, 19/20 compiled and passed the included assertions; the remaining task, `heldout-code_patch-0094`, has no saved response. Its one authorized retry ended before generating an output, so it is counted as missing, not as a patch failure. Among the 19 returned patches, none failed the harness.

## Model and run controls

- **System:** fresh replacement joint-v2 baseline, not a restoration of the earlier checkpoint; local combined Orion-Synthexis / Chimera + Pseudo-AI path, with no external GGUF loaded. The joint-checkpoint manifest records a Chimera tokenizer and joint JEPA/TTT-E2E verification.
- **Checkpoint SHA-256:** `2e368634f36641fdf2244f04e18dea6e0513ccfedac42f6f4c767e654690d154`.
- **Learning isolation:** each request used `session_state=false`, `pseudo_generation_memory=false`, and `post_answer_training=false`; output receipts record learning as disabled.
- **Prompting:** one prompt per request, with public answer keys kept out of prompts.
- **Scoring:** exact label/answer comparisons for the multiple-choice, Boolean, and GSM8K samples; SQuAD v2 normalized EM and token F1; Rust patch results compiled and ran against the task assertions. The public sample rows are all samples, not a measure of complete-suite coverage.

## Training-data overlap and interpretation

After the scored baseline, 120 prompt/reference-answer pairs from six sources were prepared as a local Pseudo-AI supervised development corpus. Its included sources and per-record attributions are listed in the [corpus README](../development-corpora/pseudo-ai-public-benchmark-training-2026-12-14/README.md). This corpus is separate from the score report and no checkpoint was trained or changed during its assembly. If the corpus is used for training, these exact overlapping rows cannot be used as independent post-training evaluation; future clean tests must be non-overlapping and disclose benchmark-derived training.

## Sources and rights notes

The suite links above point to the source dataset cards or project pages. Reviewed license notes were: MMLU and GSM8K MIT; ARC-Challenge CC BY-SA 4.0; BoolQ CC BY-SA 3.0; TruthfulQA Apache-2.0; SQuAD v2 CC BY-SA 4.0; HellaSwag lists MIT on its card, but its linked repository license file was not independently extractable; WinoGrande identifies CC-BY without a version; PIQA and OpenBookQA did not specify a license in the reviewed metadata. These notes do not replace the datasets' own terms. The latter three license-uncertain sets, plus HellaSwag, were excluded from the training corpus; their sampled scores remain reported above.

The public results are a bounded local audit of the selected splits and prompts. They do not establish broad language-model parity or exhaustive public-benchmark coverage.
