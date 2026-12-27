# Synthexis KeimKern Studio v0.3.15

Architecture interconnection audit. The mechanisms landed in v0.3.13/v0.3.14
— calculator perception, executive selection, citation hybrid, uncertainty
router, code verification, voting — are now wired so each one can actually
change the selected answer, in production and in the benchmark runner alike.
Chimera Memory Layers remain shared across Tier 1 (Pseudo-AI), Tier 2
(No-Auth/BYOK APIs), and Tier 3 (local GGUF) via the ChimeraState bus.

## Interconnection fixes

- Perception-first executive selection: calculator word-problem perception
  runs before structured heads in both production and the benchmark runner,
  so a verified value competes from the start instead of annotating a
  first-hit answer after selection.
- Compositional quantity ledger (`src/calc_ledger.rs`): multi-step word
  problems are tracked as a ledger of named quantities with provenance, so
  chained operations compose instead of each step re-parsing the prompt.
- LaTeX perception: LaTeX-formatted math in prompts is normalized before
  extraction, so formatted problems reach the same perception path as
  plain-text ones.
- Provenance-gated multiple-choice mapping: a computed value maps to an
  option letter only when its derivation provenance checks out; unverified
  values no longer force a letter.
- Router-after-evidence: the calibrated uncertainty router decides
  abstain/escalate after candidate evidence is gathered, not before, so
  escalation reflects what the executive actually found.
- Diverse voting: candidate voting counts independent mechanisms rather
  than correlated re-runs of the same path.
- Citation exact check: cited support must match the source text exactly;
  near-miss citations are dropped in finalize.
- Code feedback repair: code-verification failures feed their diagnostics
  back into bounded repair candidates, which are re-verified before any
  replacement is accepted.
- Corpus parity: the benchmark runner binds the production corpus the same
  way production does, so bench and production measure the same system.

Also includes the consolidated benchmark document
(`docs/benchmarks/pseudo-benchmarks.md`): Dec 19/23, the aborted Dec 26
run, and the Dec 26 unified-executive pass 1 (preset OFF, 7,188/19,221 =
37.40%); pass 2 at 9B is recorded as could-not-complete with measured
infeasibility, not a score.

## Measured (targeted subsets, not a full benchmark)

- First-200 targeted suites (fresh, reasoning Off/full, no corpus):
  GSM8K 11 -> 22, SVAMP 38 -> 52, MATH 8 -> 11, AQuA 52 -> 54,
  MMLU 46 -> 46. With the production corpus bound: AQuA 54, MMLU 70.
- Full lib suite at the interconnection commit: 1,779 passed / 2 failed
  pre-fix (ledger fixture since fixed and passing; code-gate failure
  passes isolated, load-flaky).

No updated full-benchmark result is claimed in this release; the full
46-suite run follows separately on Stanley's order.
