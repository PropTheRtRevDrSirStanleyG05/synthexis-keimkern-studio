# Pseudo-AI gap closure: long-form, opinion, creative, multi-hop, codegen

`src/pseudo_longform.rs`, wired into cascade (grounded in retrieval
docs) and API `pseudo_more`; every answer still passes the CfC+DEQ
brain finalize bottleneck with attribution.

- **Long-form**: outline → Framing / How it works / Evidence /
  Trade-offs / Implications / Conclusion. Retrieved or supplied
  (`sources:`) sentences are cited inline `[n]`; without sources it
  composes an analytic scaffold and says so — facts are not invented.
- **Opinion**: argument graph (case for / against / deciding
  criteria / conditional recommendation), never one asserted view.
- **Creative**: story arc (setup → failed attempts → reframed
  question → honest choice → change) and poem/haiku forms, seeded
  deterministically by prompt.
- **Multi-hop**: stated facts parsed to triples, BFS shortest chain
  with each hop shown; conclusions are chains of given facts.
- **Codegen breadth**: 12 tasks (fibonacci, factorial, prime,
  palindrome, fizzbuzz, binary search, quicksort, BFS, LRU,
  debounce, reverse string, word count) × Python/Rust/JavaScript;
  other languages get the Python template with an explicit note;
  unlisted tasks get an honest scaffold, not fake code.

Honest limits: composition is structural/grounded, not frontier
invention. Novel factual specifics without sources, deep domain
code, and truly original long-form still escalate to the configured generation backend.
No LLM-parity claim. Tests: 8 module + cascade integration;
bench in module tests (400 compositions).

## Lessening the limit (2026-12-18, round 2)

- **Automatic retrieval grounding**: BM25 document ranking +
  MMR-diverse sentence selection over whatever the caller supplies —
  cascade retrieval corpus, API installed community knowledge, or
  web-summary snippets (their URLs are surfaced as the citation
  list). Top-ranked documents contribute opening sentences even when
  they use pronouns instead of repeating the topic keyword.
- **Hand-checked local knowledge base**: 26 conservative
  general-knowledge entries (photosynthesis, gravity, encryption,
  batteries, …) auto-appended as a cited grounding source on topic
  match, labelled as KB — never presented as web evidence.
- **Compositional sentence generation**: triples parsed from sources
  are verbalized into connected prose ("Connected facts" section)
  with relation templates and connectives.
- **Analogy/metaphor engine**: structural analogies with explicit
  mappings and stated break points (12 domains + generic fallback);
  embedded in long-form and available standalone ("analogy for X").
- **Factuality checker**: cited/numeric claims verified against
  source word support; every number must appear in sources
  (citation markers excluded, decimals handled). Report line:
  "Factuality check: n/m … supported".
- **Self-critique revision loop**: critique (duplicates, unsupported
  claims, over-hedging, overlong sentences) → revise (drop
  duplicates/unsupported claims) until stable, ≤3 rounds, before
  the CfC+DEQ brain finalize bottleneck.
- **Code templates expanded**: 12 → 22 tasks (merge sort, DFS,
  Dijkstra, two-sum, anagram, flatten, retry/backoff, CSV, HTTP
  server, file read) × Python/Rust/JavaScript.

Measured: module tests 16/16, cascade 176/176, API 61/61,
`cargo check --all-targets` exit 0. Bench (debug): ~2.5 ms/plain
composition, ~14 ms grounded composition over 50 documents.
Resident accounting +16 KiB for KB/analogy tables (24 KiB total).

Honest limits, lessened not removed: grounding is only as good as
the local corpus/KB/web snippets supplied; the KB covers 26 topics,
not the world; factuality checking is lexical support, not truth;
composition remains structural. Novel specifics with no grounding
anywhere still escalate. No LLM-parity claim.
