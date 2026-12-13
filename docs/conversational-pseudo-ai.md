# Conversational pseudo-AI tiers

Stanley (2026-12-12): look for more conversational things to add, so
reliance on the real generated AI stays low. Implemented in
`src/conversational.rs` (standalone, no crate deps) — the
conversational counterpart of `src/pseudo_ai.rs`. Nothing here
generates novel content: every answer is a template, a retrieved
verified answer, an extracted span/sentence, a slot-filled form, or
a Markov continuation of a known phrase. Open-ended turns return
`None` and escalate to core/experts (fail-upward).

## Mechanisms

| Mechanism | How | Answers when |
|---|---|---|
| Intent classification | hashed-hypervector (512-dim bipolar) centroids + compression-NCD second opinion; exact patterns override | routes fuzzy phrasing; low confidence = Unknown |
| Dialogue state | slots, pending form, topic stack (≤8), sentiment EMA, last answer/mechanism, history (≤64) | always tracked, per conversation |
| Slot filling | reminder / meeting / bug-report forms, validators (when/who/email/number/text), inline extraction ("remind me to X tomorrow"), "actually …" correction, cancel | form complete or next prompt |
| Retrieval dialogue | TF-IDF cosine over **verified** Q&A only (`learn_verified`), light stemming | cosine ≥ 0.55 |
| Smalltalk / persona | rotating templates, configurable persona name (default Orion-Synthexis), user-name capture/recall, capabilities | greeting/farewell/thanks/identity/how-are-you |
| Markov continuation | order-2 counts, deterministic argmax + tie-break, graceful dead-end | known phrase, winner share ≥ 0.5 (≥ 0.75 unprompted) |
| Clarification / repair | vague referents ("do it") → targeted question; "what do you mean" / "why?" explain last tier; repeat | ambiguity detected |
| Sentiment rules | lexicon + negation + intensifiers, empathy/celebration templates; crisis wording → fixed safe response (988 US) | strong sentiment, no task attached |
| Topic tracking | keyword lexicon (coding/models/hardware/…) + stack | "what were we talking about", "back to X" |
| Extractive summary | TF sentence scoring, verbatim, original order; also conversation summary | `summarize:` payload ≥ 2 sentences |
| Paraphrase templates | synonym/contraction/politeness swaps | `paraphrase:` and something changed |
| Extractive QA span | `context:` passage + question → best sentence → typed span (who/when/where/how-many, noun-adjacent number) | sentence overlap above bar |

## Cascade wiring

`ConversationalCascade` wraps any expert closure: conversational
tier resolves first, expert wakes only on decline; tier names match
`cascade.rs` ("conversational" / "orion-synthexis"). Integration:
register `pub mod conversational;` in lib.rs and call
`ConversationalEngine::respond` between the pseudo-AI tier and the
n-gram tier in `cascade.rs` — session state lives on the engine, so
one engine per conversation/agent. (Not edited here: parallel rounds
own lib.rs/cascade.rs.) `panel_lines()` renders mechanism stats +
topic for the GUI panel. Verified expert answers should be fed back
via `retrieval.learn_verified` (self-improvement loop), so repeats
stop waking experts.

## Measured (synthetic script, deterministic; host contended)

`examples/conversational_bench.rs`, 30-turn script ×2 (25
conversational turns: smalltalk, name slots, forms, topic, repair,
sentiment, Markov, paraphrase, summary, extractive QA; 5 open-ended
that must escalate):

- **30/30 correct both passes; conversational coverage 83.3%**
  (25/30 resolved without generation), **expert wakes 5 vs 30**
  always-expert — and all 5 wakes are the deliberately open-ended
  turns, correctly escalated, none faked.
- Resident **37,255 B** pre-script (classifier prototypes dominate:
  14 intents × 512 × f32 ≈ 28.7 KB), 41,289 B after 61 turns
  (history/slots). ~400 µs/turn under parallel host contention
  (classifier embedding + NCD dominate; exact-pattern turns are
  cheaper).
- Retrieval spot check: verified "capital of france → Paris."
  resolves conversationally after one verified learn.

## Honest limits

- Script is synthetic and mechanism-shaped; real coverage depends on
  traffic mix. Templates are finite — paraphrased smalltalk beyond
  classifier reach escalates (by design, never guesses).
- Intent classifier is centroid/NCD classical ML, not semantic:
  novel phrasings of known intents may miss; exact patterns carry
  the common cases.
- Extractive QA/summary are verbatim spans/sentences — no synthesis,
  no multi-hop. Paraphrase is lexical swaps, can sound stiff.
- Forms are three builtins; new domains = new `FormSpec` rows.
  Slot validators are shallow (when = digit/weekday word).
- Sentiment lexicon is small and English-only; crisis template is a
  fixed safe response, not counseling.
- Markov corpus is a tiny builtin phrase set; train on verified
  conversation history at integration for real coverage.

Tests: `rustc -O --edition 2021 --test src/conversational.rs` —
**13 passed / 0 failed** (smalltalk/persona/name, classifier,
sentiment negation, form flow/correction/cancel/invalid, retrieval
verified-only, Markov, clarification/repair, topic, summary/
paraphrase, QA spans, open-ended escalation, cascade wakes, crisis).
