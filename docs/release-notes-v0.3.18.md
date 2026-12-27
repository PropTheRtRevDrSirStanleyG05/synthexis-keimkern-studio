# Synthexis KeimKern Studio v0.3.18

Corpus MC integration calibration + ordinal char-boundary panic
fix. Validation-only; not production-ready. No full benchmark
run for this release (Stanley: push + actions only); targeted
numbers from the fix commit below.

## Corpus MC calibration (remaining Dec 26 losses)

Corpus view flipped base-correct answers (OpenBookQA 165->117,
TruthfulQA 162->134, ARC-Challenge 126->112, SIQA 197->180)
while driving QASC/SciQ/ARC-Easy gains. Shape-specific fix:
negative corpus bonus (absence evidence) damped x0.25, corpus
ballot 0.55w -> 0.10w (no double-count), corpus reliability
factor x0.15 named-person social vignette / x0.25 full-sentence
choices on a question stem, TruthfulStyle corpus weight -> 0
(myth stems topically supported true or not).

Targeted fresh Off n=500 (run4 -> fixed): OpenBookQA 117->128,
TruthfulQA 134->146, ARC-Challenge 112->125, SIQA 180->200,
LogiQA 144->150; gains held QASC 168, SciQ 301, ARC-Easy 263,
GSM8K 24; NLI restored ANLI 173, MNLI 230, XNLI 241, CB 12;
0 runner errors in 20 targeted suites. Lib suite 1785/0/2.
OpenBookQA/TruthfulQA remain below pre-corpus (165/162):
relation-aware retrieval is the next lever, not calibration.

## Panic fix

calc_nl ordinal check split_at(len-2) panicked mid-char on
multibyte tokens; suffix-strip + regression test.

StanPress parity: same calibration in Orion-Synthexis 0.6.11
(app v0.1.18); prose-label protection present in both.
