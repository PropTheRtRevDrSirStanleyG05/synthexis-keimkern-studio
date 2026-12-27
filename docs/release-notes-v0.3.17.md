# Synthexis KeimKern Studio v0.3.17

Citation-hedge format regression fix + calculator byte-boundary
panic fix. Validation-only; not production-ready. No full
benchmark was run for this release; targeted suites only
(numbers below, run4 pass1 Off shown side by side).

## Citation hedge must not alter structured answers (root cause)

Run4 pass1: ANLI answered 0/500, CB 0/56, MNLI 84/500, XNLI
45/500 — predicted_output was "Based on the passage, neutral".
The citation-hybrid exact branch prefixed every unsupported
short span (<=6 words) that was not a letter choice, numeral, or
yes/no — including one-word entailment labels — so one-word/
structured scorers marked correct-format answers unanswered.

Fix (general, `citation_stage` in src/pseudo_brain.rs):
structured/short-form surface is never rewritten (entailment
label, MC letter, numeral, yes/no, short span stay
byte-identical); the hedge is recorded in attribution/metadata
only (`hedged=true exact=true`). Textual hedging applies to
multi-sentence prose only. Structured label/answer sentences
("Neutral.", "Answer: (B) ...", "B. asleep") are also protected
from dropping in the prose branch. StanPress parity: same fix
in Orion-Synthexis 0.6.10 (app v0.1.17).

## Calculator byte-boundary panic

`unit_calc` error preview sliced `&rest[..10]` by bytes and
panicked mid-char on multibyte input (runner panic
src/calc_tools.rs:614). Now previews the first 10 chars.
Regression test `unit_calc_multibyte_parse_error_no_panic`.

## Targeted verification (fresh, preset Off, n=500 unless suite smaller)

Entailment/short-form (run4 -> fixed): ANLI answered 0/500 correct 0 -> 500/500, 173; CB 0/56, 0 ->
56/56, 12; MNLI 84/500, 45 -> 500/500, 230; XNLI 45/500, 24 ->
500/500, 241. Guards unchanged: RTE 277/277, 166; QNLI 500/500,
387. Zero "Based on the passage" strings in targeted outputs.

Math hold (run4 -> fixed): identical to run4 — GSM8K 500 answered, 24 correct; MATH
489, 33; SVAMP 300, 77; AQuA-RAT 246, 71. No runner panic.

Tests: full lib suite 1782 passed / 1 failed / 2 ignored under
parallel load; the 1 failure (code_verification_gate_in_finalize)
passes alone in 0.84s (load flake, unrelated); new/extended
citation + calc multibyte regressions pass. Packages: Windows .EXE, Android .APK, Linux .tar.gz/.deb/AppImage
(14 assets in v0.3.13-v0.3.16 pattern; no latest.json).
