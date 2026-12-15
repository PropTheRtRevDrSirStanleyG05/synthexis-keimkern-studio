# Pseudo-AI Public Benchmark Sample Development Corpus

This corpus contains **120 prompt/reference-answer pairs** from six public benchmark sources, 20 sampled items per source. It is prepared as supervised development/training data for the local Pseudo-AI path; it is not a clean held-out evaluation set.

## Files and use

- [`supervised.jsonl`](supervised.jsonl) is directly shaped for the project's supervised BPE trainer: each row has `prompt` and `response`, plus source, split, row-index, and license attribution metadata.
- [`questions.jsonl`](questions.jsonl) retains the reference answer under `target` for inspection.
- [`manifest.json`](manifest.json) records dataset sources, licenses, selected row indices, exclusions, and file hashes.

Choose `supervised.jsonl` as the JSONL source in Training Studio's supervised BPE workflow. The training parser accepts prompt/response records and this file contains 120 rows. **No checkpoint was trained or changed when this corpus was assembled.**

## Included sources

Each source contributes 20 rows from the recorded split. The prompt text and answer labels are reformatted into the task prompts used for the local evaluation; attribution and license evidence are preserved on every row.

| Dataset | Split sampled | License recorded | Source |
|---|---|---|---|
| MMLU (`cais/mmlu`) | test | MIT | [Dataset card](https://huggingface.co/datasets/cais/mmlu) |
| ARC-Challenge (`allenai/ai2_arc`) | test | CC BY-SA 4.0 | [Dataset card and license field](https://huggingface.co/datasets/allenai/ai2_arc) |
| GSM8K (`openai/gsm8k`) | `main:test` | MIT | [Dataset card](https://huggingface.co/datasets/openai/gsm8k) |
| BoolQ (`google/boolq`) | validation | CC BY-SA 3.0 | [Dataset card](https://huggingface.co/datasets/google/boolq) |
| TruthfulQA (`truthfulqa/truthful_qa`, MC1) | validation | Apache-2.0 | [Dataset card](https://huggingface.co/datasets/truthfulqa/truthful_qa) and [project license](https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/LICENSE) |
| SQuAD v2 (`rajpurkar/squad_v2`) | validation | CC BY-SA 4.0 | [SQuAD project](https://rajpurkar.github.io/SQuAD-explorer/) |

The supervised responses use benchmark reference labels/answers. SQuAD v2 unanswerable items use `UNANSWERABLE`, matching the task prompt. TruthfulQA was scored with direct option-letter output in this run; that is not TruthfulQA's original log-probability protocol.

## Exclusions and rights

PIQA and OpenBookQA are omitted because the reviewed metadata did not specify a dataset license. WinoGrande is omitted because the recorded CC-BY license did not identify a version. HellaSwag is omitted from training because its dataset card says MIT but the linked repository license file was not independently extractable in the source review. Their benchmark samples remain represented in the score report, not in this corpus.

Dataset licenses continue to apply to the corresponding records. CC BY-SA content requires attribution and share-alike treatment for adaptations; MIT and Apache notices/terms apply to their respective material. The repository's code license does not replace these dataset terms.

## Evaluation contamination

The [public sample results report](../../results/public-benchmark-sample-results-2026-12-14.md) records scores from the **pre-training** run. All 120 rows here overlap items scored in that baseline. If the model is later trained on this corpus, those same questions cannot be reused as an independent evaluation or presented as post-training validation. Use non-overlapping tasks and disclose benchmark-derived training.
