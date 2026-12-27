# Pseudo-AI fluency: anti-canned templates + long-form

Stanley, 2026-12-12: "Can we fix templates feeling canned on
novel phrasing, and long-form fluency?" Module:
`src/pseudo_fluency.rs`, wired into the cascade pseudo tier
(`src/cascade.rs`, explicit shapes only, voice seed varies per
turn). Bench: `examples/pseudo_fluency_bench.rs`. Tests: 9/9
standalone (`rustc --test src/pseudo_fluency.rs`).

## Mechanisms

- **Paraphrase variation engine** — ~70 synonym groups with
  seeded choice among alternatives, contraction toggling by
  voice formality, structure transforms (`A because B` →
  `Since B, A`; long `, and` sentences split with a connector;
  adjacent short sentences joined), discourse openers gated by
  warmth/verbosity. Seeded RNG: same (seed, turn) reproduces,
  different turns vary — persona-consistent, not canned.
  Protected tokens are never altered: numbers, proper nouns
  (including sentence-initial names), acronyms, URLs, code.
  Nothing safe to change → `None` (fail upward, never echo
  pretending to paraphrase).
- **Template variant banks** — `render_variants`: seeded
  template choice + `{slot}` filling + light variation.
  Unfilled slot declines.
- **Compositional facts/KG** — `compose_facts`: subject
  grouping, pronoun substitution after first mention, `is`
  facts folded into relative clauses, discourse connectors
  rotated by voice, optional `[n]` citations.
- **Extractive long-form** — `long_form(topic, sources, voice)`:
  outline from keyword clusters → headed sections → MMR-selected
  verbatim cited sentences with additive/contrast connectors →
  composed intro/conclusion from variant banks. Body sentences
  are never fabricated; every one carries a citation. Fewer
  than 4 usable source sentences → declines. Long-form without
  sources declines in cascade dispatch rather than inventing.
- **Constrained Markov blending** — order-2 chain, seeded
  weighted sampling (argmax is the canned failure mode),
  topic-keyword + neighbour bias, rejection sampling until a
  keyword appears.
- **Fuzzy intent for novel phrasing** — canonical synonyms
  (wanna/pls/thx/heyy/program→code/error→repair…), stopword
  removal, soft token Dice with edit-distance alignment +
  exemplar-coverage + char-trigram Dice against intent
  exemplars.
- **Persona voice** — `Voice { formality, warmth, verbosity,
  seed }`, presets orion/formal/casual, `for_turn` advancement.
- **Naturalness metrics** — distinct-1/2, repetition, sentence
  length mean/variance, connector density.

Cascade shapes: `paraphrase:` / `reword:` / `say this
differently:`, `compose from facts: a | is | b; …`,
`write a report about TOPIC based on: TEXT` (also `sources:` /
`using:`). Resident tables ≈ 11 KB.

## Measured (bench, synthetic/authored suites)

- Fuzzy intent held-out novel phrasing: **20/20**, unrelated
  queries declined 3/3.
- Variation: **20/20 distinct** surfaces of one template
  answer, protected tokens (23, 12, Orion-Synthexis, Stanley)
  intact in all.
- Template bank: 9–10/12 distinct renders across turns.
- Long-form from 3 short sources: 178 words, 4 content
  sections + conclusion, 15 citations; no-source request
  declines.
- Constrained Markov keyword inclusion: 10/10.
- Naturalness distinct-2: canned repeat 0.083 → varied 0.124
  (same underlying template, so this understates bank+fact
  composition variety; repetition stays high by construction).

## Honest ceiling vs generation

This varies and stitches; it does not invent content.
Paraphrase is lexical/structural, not semantic rewriting —
idioms and complex syntax can still read mechanical, and
synonym swaps are guarded (risky groups like done/free/thing
removed after bench showed awkwardness) rather than free.
Long-form quality is bounded by source quality and clustering;
headings are keyword-derived, transitions are connectors, not
argument. Novel long-form without sources, opinion, and
open-ended writing still escalate to configured generation backends by
design — fluency here removes the canned feel and the
blank-page problem for sourced writing, it does not replace
generation.
