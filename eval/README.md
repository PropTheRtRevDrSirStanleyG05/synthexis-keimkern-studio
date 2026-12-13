# Procedural eval — Synthexis KeimKern Studio

Evaluation design for the Procedurally Generated Seed AI core (Chimera
recurrence layers inside it) and its own harness: retrieval/context
injection, constrained patch format, compiler/test feedback.

**All data here is procedural** (deterministic template generation, stdlib
Python only). Every record carries `"source": "procedural"` and
`"procedural": true`. Nothing here is human-authored benchmark data, and
scores on it are evidence about learning these procedural task families —
not about general coding or conversation ability.

## Files

| File | What |
|---|---|
| `gen_tasks.py` | Deterministic generator: `--split train\|heldout --count N [--seed 0..8] [--families ...] --out PATH` |
| `run_patch_harness.py` | Applies model patch outputs, compiles+runs each with `rustc`, reports exact pass/fail per task |
| `heldout_tasks.jsonl` | Sample held-out set: 60 tasks, 15 per family (seed offset 0) |

## Task families

Families are interleaved round-robin, so any count is balanced across
families, and sub-kinds/templates rotate deterministically for coverage.

1. **recall** — in-context recall Q&A. 4–6 facts of one attribute
   (`code` / `favorite color` / `home city` / `item`), one name asked.
   Tests binding a value to the right name among same-attribute
   distractors — the retrieval/context-injection behaviour in miniature.
   Answer: the bare value.
2. **arithmetic** — `add`, `sub`, `mul`, and two-step `(a+b)*c` /
   `a*b+c`, rotating. Answer: the bare integer.
3. **code_patch** — a small Rust function with exactly one buggy line
   (numbered in the prompt), the failing assertions, and a constrained
   patch format: **exactly one replacement line** for the named line
   number, nothing else. 16 templates (off-by-one loop bound, swapped
   branch, wrong operator/constant, `>=` vs `>`, `len()` vs `len()-1`,
   parity/remainder, clamp direction, string ops, …). Record carries
   `buggy_code`, `test_code`, `buggy_line`, `line_number`, `gold_patch`.
4. **tool_call** — one tool schema in the prompt (`read` / `search` /
   `test` / `list` kinds, rotating), a request, and the constrained
   reply format: exactly one JSON line `{"tool": "...", "args": {...}}`.
   Record carries `answer` (JSON string) and `answer_json` (object).

## Train / held-out split discipline

Held-out means **unseen names, values, and combinations** — never the
same surface items with a different seed alone:

- **Disjoint seed ranges.** Train seeds start at `1_000`, heldout at
  `1_000_000`. `--seed` is an offset `0..8` multiplied by `100_000`
  inside the split's own range, so no train seed can collide with a
  heldout seed at any offset. Generation is a pure function of
  (split, count, seed offset): regenerating reproduces the file
  byte-for-byte (verified with `diff`).
- **Disjoint name/value pools** (verified programmatically over
  400 train + 400 heldout records):
  - recall: names, colors, cities, items disjoint; numeric codes
    100–499 (train) vs 500–899 (heldout);
  - arithmetic: even operands (train) vs odd operands (heldout) —
    disjoint values at the same magnitude, so heldout tests unseen
    combinations, not extrapolation to larger numbers;
  - code_patch: function names disjoint per template; constants even
    (train) vs odd (heldout); `starts_with` letters a–h vs p–w;
  - tool_call: tool names are unseen synonyms in heldout
    (`read_file`→`open_document`, `search_text`→`grep_workspace`,
    `run_tests`→`execute_checks`, `list_dir`→`enumerate_folder`) and
    must be copied from the schema in the prompt; file names, query
    words, and directories are disjoint pools.
- **What is shared on purpose:** the task *formats*, prompt scaffolding,
  template structures, and operation kinds. That is the point — the
  model may learn the format and the operation from train; heldout
  checks whether it applies them to surface forms it has never seen.
  A heldout score therefore does not measure learning a new format.
- **Leakage rule:** train on `--split train` output (plus repo text)
  only. Never train on `heldout_tasks.jsonl` or any `--split heldout`
  output, and do not tune prompts/hyperparameters against heldout
  beyond reporting the score; generate a fresh heldout set with a
  different `--seed` offset if a clean re-measure is needed.

## Scoring

Report per family, never only an aggregate (families test different
things and a mean hides a zero):

- **recall / arithmetic:** exact match after stripping surrounding
  whitespace. No partial credit.
- **tool_call:** parse the reply as JSON; correct iff it equals
  `answer_json` exactly (same tool, same args). Unparseable or
  multi-line output is wrong — format compliance is part of the task.
- **code_patch:** execution, not string match. `run_patch_harness.py`
  replaces `line_number` with the model's one line, compiles the
  function plus the task's assertions as a single file with
  `rustc --edition=2021`, and runs it (per-task timeout, default 10 s
  for compile and 10 s for run; 8 parallel workers). Any patch that
  makes the assertions pass counts, gold or not. Empty/multi-line
  patches are `format_error`, absent outputs `missing`, compile or
  assertion failures `fail`, overruns `timeout` — all reported
  separately, plus unknown output ids are listed rather than dropped.
  Exit code 0 iff every patch task passed.

  Why `rustc` single-file instead of a disposable cargo project: each
  task is one dependency-free function, so cargo would add scaffolding
  and lockfile work per task for zero extra checking power. Same
  compiler, same code, ~1.3 s for 15 tasks, one temp dir per run,
  deleted afterwards.

Model-output format for the patch harness (JSONL, one per line):

```json
{"id": "heldout-code_patch-0002", "patch": "    if x < 0 { -x } else { x }"}
```

(`replacement_line` or `output` are accepted instead of `patch`.)

## Verified receipts (2026-12-11)

```bash
export PATH="$HOME/.cargo/bin:$PATH"
python3 eval/gen_tasks.py --split heldout --count 60 --out eval/heldout_tasks.jsonl
# gold patches (from gold_patch) and no-op patches (buggy_line) as outputs:
python3 eval/run_patch_harness.py --tasks eval/heldout_tasks.jsonl --outputs /tmp/gold.jsonl
python3 eval/run_patch_harness.py --tasks eval/heldout_tasks.jsonl --outputs /tmp/noop.jsonl
```

- Heldout set: 60 tasks = 15 recall / 15 arithmetic / 15 code_patch /
  15 tool_call; patch templates 15 distinct of 16 (rotation),
  arithmetic kinds 3 each, recall attributes 4/4/4/3, tool kinds 4/4/4/3.
- **Gold patches: 15/15 passed** (exit 0, ~1.3 s). **No-op (buggy-line)
  patches: 0/15 passed**, all assertion failures (exit 1, ~1.2 s) —
  every heldout patch test actually discriminates the bug.
- All-template check on train split (256 tasks, 64 patch = 4 per each
  of 16 templates): **gold 64/64, no-op 0/64** (~5.3 s per run).
- Determinism: regenerating the heldout set is byte-identical.
- Format handling: a two-line patch → `format_error`, missing outputs
  counted, unknown ids listed (0/15, exit 1).

## Limitations

- Procedural templates are narrow by design: 16 patch shapes, 5
  arithmetic kinds, 4 recall attributes, 4 tool kinds. Passing heldout
  shows generalization across names/values/combinations *within* these
  shapes, not open-ended coding or chat ability.
- Patch tasks are single-function, single-line fixes with the failing
  test shown. They do not test multi-file edits, finding the bug
  location unaided (the line number is given), or writing new code.
- Recall facts are short (4–6) and single-attribute; this does not
  stress long-context retrieval.
- Arithmetic operands stay ≤ 99 (two-step factors ≤ 19); no division,
  fractions, or negatives in operands.
- The harness trusts the task file: it compiles model-supplied lines
  as Rust. Run it only on outputs you are willing to execute locally;
  the timeout bounds runtime but this is not a security sandbox.
