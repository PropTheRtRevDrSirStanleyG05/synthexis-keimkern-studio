# Pseudo-AI: components and how they work together

**Audited source:** Synthexis KeimKern Studio revision `e4350feebffa401fa0ef7a8395049b01be6f1c56` (`v0.3.11` review snapshot). This is a source-and-test map, not a claim that every component provides broad natural-language capability. The measured public-suite results are in [the 46-suite benchmark report](benchmarks/pseudo-benchmarks-2026-12-23.md).

## The short version

Pseudo-AI is one unified executive architecture (Stanley's framing, 2026-12-26), not a set of separate modules: Pseudo-AI + calculator + 100M reasoning core form the Tier 1 executive, its stages running perception (including calculator numeric perception) → the 100M reasoning core → candidate generation → verification → selection. The candidate-generation stage is a routed collection of deterministic responders, bounded algorithms, heuristic structured-answer scoring, retrieval, and exact-query stores; the calculator is its numeric-perception and numeric-verification stage and the 100M core its latent-reasoning stage. **Chimera Memory Layers are not a stage of this Tier 1 executive alone: they are the shared memory layer across all tiers** — Tier 1 executive, Tier 2 No-Auth/BYOK APIs, and Tier 3 GGUF — synchronized via the `ChimeraState` bus with cross-tier trace capture/apply preserved. The executive reads/writes that shared memory; it does not absorb Chimera solely into Tier 1. Settings toggles and separate source files are executive stage controls and packaging, not bolt-on AIs. It is not one trained language model. A request is offered to applicable lower-cost mechanisms; a mechanism can answer only when its parser, pattern, input format, or evidence matches. Unsupported, ambiguous, or low-confidence requests may decline or move to another route.

The one architecture is reached through two separately implemented request pipelines (entry surfaces, not separate architectures): the standalone Rust cascade and the OpenAI-compatible API cascade. They share many mechanisms but do not have identical ordering or coverage. A successful Pseudo-AI answer may be conditioned and then sent through the Central Executive finalizer — the verification/selection end of the same executive. That finalizer scores constrained text variants; it does not establish factual correctness or replace the specialist that produced the answer. The selection-path unification, interconnection, latency/parity, and citation-hedge fixes landed 2026-12-26 (v0.3.14–v0.3.17): perception-first ordering, candidates compete in selection, calculator/reasoning/code-verification as active executive stages, corpus grounding with `.kbin` sidecar, hedge metadata-only on structured answers; hedge-fixed pass 1 (OFF) = 7,698/19,221 = 40.05% (docs/benchmarks/pseudo-benchmarks.md), and the audited-snapshot bounds below still apply.

## Request paths

### Standalone cascade

`src/cascade.rs` implements `Cascade::ask_with_context`. Its audited path checks contextual exact cache and deterministic rules, structured solvers, an explicit high-confidence tool-plan exception, direct Pseudo-AI mechanisms and specialist rounds, fluency/IR/symbolic layers, deterministic English natural-intent rewriting, additional bounded handlers such as media and long-form composition, then prediction/retrieval and a gate-controlled generation boundary. The exact order is source-specific and should not be inferred from the module's older introductory tier list.

Pseudo-tier responses pass through symbolic-response conditioning and `CentralExecutive::finalize_answer` on the audited standalone paths. Generated core/expert output is outside this Pseudo-AI finalizer.

### OpenAI-compatible API

`src/api.rs` implements a separate cascade under the combined model ID `orion-synthexis`. The audited order is approximately: context-aware exact cache → rules → high-confidence natural tool-plan preemption → direct Pseudo-AI → `pseudo_more` specialists → natural-intent rewrite/re-dispatch (with dialogue routed to session conversation handling) → ordinary conversational engine → generation/backend handling on a miss. API pseudo hits receive symbolic conditioning and Central Executive finalization, with tier/mechanism attribution.

This API does not simply call the standalone `Cascade::ask`; its ordering and list of handlers differ. In particular, do not assume the API includes every standalone structured, JEPA-gate, n-gram, HDC, or retrieval stage.

### Natural intent and tools

`src/natural_intent.rs` is a deterministic, English-only pattern rewrite layer. It converts recognized request-shaped inputs into canonical mechanism payloads and assigns route confidence; it is not general semantic intent understanding. Ambiguous, compound, unsupported, or incidental mentions can decline. A natural tool route produces a **plan**, not a completed external action; execution belongs to a separate executor such as an explicitly configured tool/MCP path.

## Answer-producing components

| Component family | What it does | Main implementation and boundary |
|---|---|---|
| Exact cache and rules | Context-aware exact-response memoization plus small deterministic rule/template answers. | `src/cascade.rs`, `src/api.rs`; cache is in-process/volatile, not a general fact store. |
| Structured QA and classification | Heuristic multiple-choice scoring combines lexical evidence, local associations, answer-type/negation handling, numeric checks and related views. Yes/no, paraphrase and NLI-like heads are rule/lexical methods, not a trained NLI model. | `src/pseudo_structured.rs`; prompt-shape-dependent. Confidence/margins are heuristics, not calibrated probabilities. |
| Math, units, dates and selected word problems | Expression parsing and recognized text templates; bounded arithmetic, unit and civil-date handlers. | `src/pseudo_math2.rs`, `src/pseudo_ai.rs`; unsupported wording can decline. Not unrestricted theorem proving or calendar scheduling. |
| Explicit finite reasoning | Separate solvers for supplied graph/sequence/geometry/optimization data, positive function-free Datalog, ground equality, interval analysis, grounded planning, and finite model checking. | `src/pseudo_more_reasoning.rs`, `src/pseudo_equality.rs`, `src/pseudo_abstract.rs`, `src/pseudo_formal.rs`, and related modules. Exactness is conditional on supported syntax, bounds and caller-supplied models; e.g. the temporal checker covers `AG`/`EF`, not general CTL. |
| Bayesian and classical statistical/ML specialists | Explicit finite Bayesian networks (exact enumeration or approximate sampling) and a broad set of bounded classical algorithms. | `src/pseudo_bayes.rs`, `src/pseudo_more_ml.rs`, `src/pseudo_sweep_ml.rs`; method-specific input assumptions and evidence apply. An inventory of algorithms is not a broad accuracy result. |
| Request-supplied grammar generation | Weighted PCFG and finite-state transducer output from grammar/rules included in the request. | `src/pseudo_generation.rs`; bounded generation, no learned weights or persistent facts, and conformance confidence is not truth confidence. |
| Code and templates | Known-task templates, structural/extractive explanations, limited diagnoses, text refactors and test scaffolds. | `src/pseudo_ai.rs`, `src/pseudo_ai_coding_tasks.rs` and companion modules; not general code synthesis, and returned code is not thereby executed or tested. |
| Long-form and creative composition | Source-conditioned report/essay structure, fixed-form story/poem patterns, explicit-fact chains and bounded code composition. | `src/pseudo_longform.rs`; callers supply retrieval/community sources. Ranking and factuality checks are lexical; citations indicate supplied-source positions, not independent fact-checking. |
| Media-lite handlers | Explicit numeric/data operations such as image edge statistics/template matching, audio fingerprints, CSV cleanup, charts and formula-based simulations. | `src/pseudo_more_media.rs`; not general image/audio/video understanding or OCR. |

Many specialist functions accept explicit prefixes or narrow, recognized forms. A module being present does not mean arbitrary prose is routed to it.

## Retrieval is several different things

- **Local project corpus:** `src/corpus_index.rs` indexes selected local files with exact n-gram retrieval and bounded corpus-derived Random Indexing expansion from `src/corpus_semantics.rs`. It can supply project context; it is not proven open-domain factual QA.
- **Optional Simple English Wikipedia index:** `src/pseudo_corpus.rs` exposes BM25-style search, multiple-choice evidence bonuses and conservative extractive answers over an external, optional index. The index is not bundled. In the audited long-form request call sites, the Wikipedia API was not shown being called, so this document does not claim it grounds those responses.
- **Long-form source ranking:** `src/pseudo_longform.rs` ranks caller-provided documents, selects source sentences, and may append a small local knowledge base. Cascade retrieval documents and API community-knowledge sources are separate inputs. The module does not itself fetch the web; its support/factuality checks are lexical, not independent truth verification.

## Memory and knowledge stores are not interchangeable

| Store | Scope and trigger | Trust and persistence boundary |
|---|---|---|
| Exact response cache | Normalized query plus request/session/profile context; populated by eligible confident responses. | Volatile in-process cache, not durable user memory. |
| `AgentMemory` / `MemoryStore` | Explicit key/value facts with HDC-based retrieval and surprise-gated Titans updates. | Implemented and tested as a module; routine production-request wiring was not established by the audited call sites. Saved bytes are plaintext with a checksum, not encryption. |
| `UnifiedSession` | Per-model/per-session conversation state, facts and verified Q&A; API session endpoints also expose state/reset operations. | Process-local unless persistence is configured; persisted snapshots include readable text and no at-rest encryption was evidenced. |
| Entity/event graph | Explicitly supplied assertions, provenance labels, polarity and optional time buckets; can report conflicts. | Caller-provided provenance is not independently checked. The graph is not automatically extracted from prose or injected into every generation prompt. |
| App verified-generation memory | Exact normalized-query recall for generated answers accepted by the app's local verifier threshold. | Separate from model-weight training and shared Chimera updates; bounded local JSON storage. “Verified” means accepted by that verifier, not proven universally true. No at-rest encryption was evidenced. |
| Community knowledge packs | Separate local store with schema/hash/catalog checks and exact-question retrieval of eligible records. | Pack integrity and declared verifier-attestation fields are checked, but the original answer verifier is not rerun at retrieval. Packs do not merge into private generation memory. |
| Benchmark-only first-pass memory | Offline evaluation utility creates local exact-query records from first-pass public benchmark references for a repeated benchmark pass. | Not connected to app production memory, not a weight update, and not benchmark-independent evidence. Reference labels are assigned a local proxy score; benchmark questions and labels remain outside Git. Public availability is not the same as rights clearance. |

The audited code and documentation did not establish encryption at rest for these stores. “Local” describes where data is handled, not cryptographic protection.

## Central Executive: what it does and does not do

`src/pseudo_brain.rs` contains a small, formula-initialized dense-f32 state and several deterministic mechanisms: HDC query encoding, hypernetwork gates/budget, CfC/ESN/Titans signals, a DEQ-style fixed-point calculation, simple arithmetic scratch input, uncertainty/action heuristics, and a text-finalization path. The finalizer can compare the raw answer with constrained prose variants, preserve selected spans, use a similarity threshold, and fall back to raw text. It can apply a fixed-table denoising rewrite to eligible prose.

This is a text-processing and state module, not a general answer generator or truth verifier. `finalize_answer` does not independently verify factual correctness, rerun an upstream specialist verifier, or create missing answer content. Its protected-span extraction and HDC similarity are heuristics, not universal parser-level guarantees.

Other helpers in the file include teacher/negative memory utilities, callback-driven promotion, shallow caller-supplied MCTS, skill strings, role-state allocation, HDC blending, MAP-Elites descriptors and analogical templates. They have varying helper-level tests, but the audit did not find all of them wired into the central `process` or `finalize_answer` hot path. Predictive-coding is a standalone helper; widening is not shown generating new answer behavior. Names such as JEPA, RSI, “self-play,” or “multi-agent” should not be read as evidence of autonomous model-scale learning, a full JEPA predictor, or a deployed multi-agent reasoning system.

## StanPress browser port

StanPress Beyond’s Orion-Synthexis plugin is a web-native, client-side port of the unified executive architecture (its Chimera-memory, calculator, reasoning-core, candidate-generation, verification, and selection stages), with selected mechanisms ported so far. Distinction (Stanley, 2026-12-26): StanPress is **fully unified including Chimera** because the plugin has no GGUF/API tiers for Chimera to be shared across; in KeimKern, by contrast, Chimera stays the shared memory layer across Tier 1/Tier 2/Tier 3 via `ChimeraState`. The v0.1.9 release contains plugin 0.6.4. It uses browser-side retrieval over site/pack content and lazy JavaScript modules; browser hosting, numeric precision, data availability and module coverage differ from Synthexis. Seed AI and GGUF are excluded. Mechanism ports and selected fixtures do not establish line-by-line equivalence or behavioral parity.

The Synthexis 46-suite scores in the linked report apply only to the tested Synthexis Rust source and configuration. They are **not** measurements of the StanPress plugin and must not be presented as its scores or performance claims.

## Evidence and limits

Source wiring and unit tests establish that named paths and bounded mechanisms exist. They do not establish broad natural-language generalization, calibrated confidence, truthfulness, or parity with trained language models. The benchmark report describes one reconstructed public-suite run and a same-question exact-reference-memory-assisted repeat; the latter is not an independent held-out test or learned-weight performance. No benchmark or device measurement here is a measurement on the user’s Intel N4000 laptop.
