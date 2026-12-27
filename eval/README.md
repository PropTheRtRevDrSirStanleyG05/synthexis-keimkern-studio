# Evaluation suite — KeimKern and Orion-Synthexis

This directory contains bounded deterministic task fixtures, Pseudo-AI benchmark corpora, API runners, and output comparators. The procedural task set evaluates narrow model/dev workflows; it is not a standalone product tier or evidence of general conversation/coding capability. The Craft Anything Harness is the project-aware editing and verification workflow.

**The generated task manifests are procedural** (deterministic template generation, stdlib Python only). Public benchmark corpora in this directory are separate inputs and must be evaluated under their own manifests. Scores remain limited to the exact task sets and do not establish general conversation or coding ability.

## Files

| File | What |
|---|---|
| `gen_tasks.py` | Deterministic generator: `--split train\|heldout --count N [--seed 0..8] [--families ...] --out PATH` |
| `test_gen_tasks.py` | Generator determinism, family balance, and task-label checks |
| `compare_outputs.py` | Paired scoring of two model output files on the same held-out task IDs |
| `test_compare_outputs.py` | Paired-score, missing-output, JSON-call, and ID-validation tests |
| `run_patch_harness.py` | Applies model patch outputs, compiles and runs each with `rustc`, reports exact pass/fail per task |
| `heldout_tasks.jsonl` | Sample held-out set: 160 tasks, 20 per family (seed offset 0) |

## Task families

Families are interleaved round-robin, so generated counts are balanced, and sub-kinds/templates rotate deterministically.

1. **recall** — Q&A over 4–6 short facts of one attribute (`code`, favorite color, home city, or item). A name is queried among same-attribute distractors.
2. **multi_hop** — three explicit links connect a project lead to a project, a reporting person, and that person's office city. The answer is the city supported by the chain.
3. **contradiction** — two same-date records either assert incompatible values or agree. The expected answer is exactly `conflict` or `consistent`.
4. **temporal** — three dated status changes and an as-of question. The expected answer is the latest status on or before the query date.
5. **abstain** — a requested person-attribute is absent while nearby facts are present. The expected answer is exactly `INSUFFICIENT_EVIDENCE`.
6. **arithmetic** — `add`, `sub`, `mul`, and two-step `(a+b)*c` / `a*b+c`, rotating. The expected answer is the bare integer.
7. **code_patch** — a small Rust function with one buggy line, failing assertions, and a constrained format: exactly one replacement line for the given line number. There are 16 template shapes; each record includes `buggy_code`, `test_code`, `buggy_line`, `line_number`, and `gold_patch`.
8. **tool_call** — a single tool schema (`read`, `search`, `test`, or `list`), a request, and a required one-line JSON call. The record includes both serialized `answer` and structured `answer_json`.

## Train / held-out split discipline

Held-out uses unseen surface names, values, and combinations, not just a new seed over the same pools:

- **Disjoint seed ranges:** train starts at `1_000`, held-out at `1_000_000`; `--seed` offsets `0..8` are multiplied by `100_000` inside each range. Generation is deterministic for `(split, count, seed offset)`.
- **Disjoint pools:** recall names/colors/cities/items and numeric codes are split-specific; arithmetic operands are even for train and odd for held-out; code-patch function names are split-specific, constants use even/odd pools, and `starts_with` letters use `a–h` versus `p–w`; tool names, file names, query words, and directories are split-specific.
- **Date ranges:** temporal and contradiction tasks use separate train and held-out year bands. Dates are explicit synthetic values, not extracted from real timelines.
- **Shared by design:** task formats, prompt scaffolding, template structures, and operation kinds. Held-out checks transfer across new surface forms within known task shapes; it does not measure learning a new format.
- **Leakage rule:** train only on `--split train` output and permitted repository text. Never train or tune against `heldout_tasks.jsonl`; use a fresh seed offset for a clean re-measure.

## Scoring

Report results per family, not only as an aggregate.

- `recall`, `multi_hop`, `contradiction`, `temporal`, `abstain`, and `arithmetic` use exact match after trimming surrounding whitespace. Abstention is tested only on generated missing-fact cases; this is not a calibration metric.
- `tool_call` parses the output as JSON and compares the object to `answer_json`; wrong arguments, invalid JSON, and extra non-JSON text fail.
- `code_patch` requires execution. `run_patch_harness.py` substitutes the model's single line, compiles the function plus assertions using `rustc --edition=2021`, and runs it. Any patch passing the assertions counts, whether gold or not. Empty/multi-line patches, missing outputs, compile/assertion failures, and timeouts are reported separately. Exit code is zero only if every patch task passes.

The patch harness compiles dependency-free one-function fixtures directly instead of creating a Cargo project per task. The timeout bounds each compile and run; this is not a security sandbox.

Patch output format (JSONL, one item per line):

```json
{"id": "heldout-code_patch-0006", "patch": "    if x < 0 { -x } else { x }"}
```

`replacement_line` or `output` are accepted aliases for `patch`.

## Practical comparator, ultimate target, and IBM Watson hypothesis

**Use Google's instruction-tuned checkpoint [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it)
for practical matched-task comparisons now.** Label every result and output file
explicitly as an E2B measurement; it is a placeholder, not a proxy measurement
of the larger model. **Gemma 4 31B remains the
ultimate target comparator** and must be measured separately when a 31B run is
available. For either model, run both systems on the exact same held-out
manifest and prompts, then score their JSONL outputs with `compare_outputs.py`:

```bash
python3 eval/compare_outputs.py \
  --tasks eval/heldout_tasks.jsonl \
  --local /path/to/synthexis-outputs.jsonl \
  --target /path/to/google-gemma-4-E2B-it-outputs.jsonl \
  --local-label "Synthexis KeimKern" \
  --target-label "Gemma 4 E2B (google/gemma-4-E2B-it; practical placeholder)" \
  --out eval/gemma-4-e2b-comparison.md
```

Each output file uses one JSONL row per response: `{"id":"...","output":"..."}`.
The report includes per-family exact match, missing outputs, paired wins/ties/
losses, Wilson intervals, and an exact two-sided sign test on discordant pairs.
For coding, run each model's patch responses separately through the Rust
execution harness; string matches are not a substitute for passing tests.
Pin checkpoint/model revision, prompt, decoding, context budget, and available
tools, and state these settings beside any published comparison.

The statement that this architecture should outperform the **original IBM
Watson** is a hypothesis, not a measured result. It needs an explicitly named
historical Watson system and a reproducible task set appropriate to its
capabilities; this synthetic coding/conversation suite alone cannot establish
that claim. No Gemma E2B, Gemma 4 31B, or Watson baseline has been run in the
current receipts. E2B results must never be presented as 31B results.

## Verified receipts

The checked-in held-out manifest was regenerated with seed offset 0. The generator/comparator Python suite passes (9 tests); generation was also checked at 400 train tasks and 160 held-out tasks with all eight families balanced. The held-out manifest has 20 items per family.

- **Gold patch control:** 20/20 passed compile-and-run assertions.
- **No-op control** (the original buggy line): 0/20 passed; all 20 failed assertions.
- Existing broader patch-template check: 64/64 gold patches passed and 0/64 no-op patches passed across all 16 templates.

Commands to reproduce the held-out patch controls:

```bash
python3 eval/gen_tasks.py --split heldout --count 160 --out eval/heldout_tasks.jsonl
python3 - <<'PY' > /tmp/gold.jsonl
import json
for line in open("eval/heldout_tasks.jsonl", encoding="utf-8"):
    row = json.loads(line)
    if row["family"] == "code_patch":
        print(json.dumps({"id": row["id"], "patch": row["gold_patch"]}))
PY
python3 eval/run_patch_harness.py --tasks eval/heldout_tasks.jsonl --outputs /tmp/gold.jsonl
```

## Limits and next measurements

These tasks are short, synthetic, and template-based. They do not test general conversation, open-domain facts, real document extraction, real-world entity resolution, multimodal understanding, or calibration curves. Multi-hop tasks provide all three links directly; temporal and contradiction cases use clean dates and values. Patch tasks are single-function, single-line fixes with the failing test shown; they do not test locating a bug unaided, multi-file edits, or creating a feature from a natural-language request. The current in-app harness checks exact-answer rates and optional answer NLL, but not claim-level evidence quality or calibration. A Gemma comparison is a planned, matched-task measurement; the IBM Watson statement remains unverified until its system and benchmark are operationalized.

Useful next additions are source-backed document QA and evidence citation checks; noisy temporal and conflicting-source cases; schema-valid tool execution with measured completion; multi-file coding tasks scored by compilation and tests; multimodal inputs with source-grounded OCR/layout/audio/video answers; and calibration measures (Brier score, expected calibration error, risk-coverage curves) with explicit abstain/clarify thresholds. Run the first matched comparison against Gemma 4 E2B, then repeat against Gemma 4 31B as the ultimate target when available. These additions should retain the procedural-only standalone architecture.
