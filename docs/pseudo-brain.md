# Pseudo-AI Central Executive

**Source audited:** Synthexis revision `e4350feebffa401fa0ef7a8395049b01be6f1c56`. The Central Executive in `src/pseudo_brain.rs` is the executive that runs the one unified Tier 1 architecture (Pseudo-AI + calculator + 100M reasoning core) — perception (including calculator numeric perception) → the 100M reasoning core → candidate generation → verification → selection — coordinating the calculator and reasoning-core stages rather than sitting beside them as a separate module, and reading/writing the Chimera Memory Layers that are **shared across all tiers** (Tier 1, Tier 2 No-Auth/BYOK, Tier 3 GGUF) via the `ChimeraState` bus. Chimera is not a Tier-1-only stage of this executive; cross-tier trace capture/apply is preserved. Its own state is a small deterministic dense-f32 state. It is not a trained language model, general factual solver, or independent answer verifier. The complete Pseudo-AI component map is in [Pseudo-AI architecture](pseudo-ai-architecture.md); benchmark results are in the [completed 46-suite report](benchmarks/pseudo-benchmarks-2026-12-23.md).

## What runs in the central processing path

`CentralExecutive::process` encodes the query with HDC, derives route/gate/compute-budget signals from the hypernetwork, runs compact CfC, Titans-read and ESN signals through a DEQ-style fixed-point calculation, and may inject a simple arithmetic scratch value. Active inference maps ensemble uncertainty to a small set of actions. The process path also updates selected state such as Titans memory and observes surprise for widening logic. These are formula-initialized, bounded computations; their names do not imply model-scale learned reasoning or LLM capability.

The file includes additional helpers, but not all are part of `process` or `finalize_answer`:

| Helper | Current scope |
|---|---|
| Predictive-coding update | A separately tested helper; not called by the central process/finalization path audited here. |
| Teacher distiller | Rejects records not marked verified, applies local state updates and anchor replay. Its caller supplies the verification status; this utility does not prove the verifier is correct. |
| Negative memory | Bounded store and similarity scoring for failed actions. |
| RSI/self-play loop | Promotion requires caller-supplied verification and regression callbacks; it is not autonomous self-improvement. |
| MCTS | Shallow search over caller-supplied expansion and value functions, not an integrated learned JEPA planner. |
| Skill graph and role allocation | String macro expansion and fresh role/state allocation; not evidence of an executing multi-agent system. |
| HDC blending, MAP-Elites, analogical transfer | Helper-level vector/text operations. MAP-Elites uses simple descriptors; analogical transfer uses simple rhetorical slots. The finalizer does not call these helpers. |
| Widening | Stores projected directions after its configured trigger; this audit did not find it generating new answer behavior in the request path. |

## Answer finalization

In the executive's candidate-generation stage, a pseudo mechanism produces candidate text; verification and selection then run in the same executive. A selection-path unification fix is in progress (2026-12-26) so candidates compete in selection rather than an early route pre-empting later ones; no benchmark result is claimed for it yet. Depending on the caller, symbolic-response conditioning can run before `CentralExecutive::finalize_answer`. The finalizer then tracks a small discourse state, selects a response plan/style, computes state-derived uncertainty, and scores a limited set of variants such as raw text, a denoised variant, a fluency variant, or a leading-answer variant. Exact, short and structured answers keep the raw text as the selected candidate.

Before a rewritten candidate is eligible, the code checks selected protected spans and HDC-bundle cosine similarity against the original (threshold 0.55), then applies query-coverage, length, repetition and variation heuristics. The raw answer remains the fallback. The fixed-table denoising rewrite is used only for eligible non-exact prose.

These checks limit text drift; they do **not** verify correctness. `finalize_answer` does not call an answer verifier, prove entailment, fact-check against an external source, or regenerate missing answer content. The protected-span scanner is heuristic rather than a universal parser. Coreference handling contributes attribution/state metadata, not new facts. Calibration is recorded through a separate method; finalization itself does not observe benchmark correctness. Periodic consolidation operates on the selected internal stores, not a full model checkpoint.

## Where it is wired

The audited standalone resolver (`src/cascade.rs`) conditions and finalizes pseudo-tier results from its selected cache/rule/pseudo/retrieval routes. The combined OpenAI-compatible API (`src/api.rs`) has its own cascade and applies the pseudo-response pipeline to its pseudo hits. Generated core/expert output is outside this Pseudo-AI finalizer. These are source-audited paths, not a proof that every possible GUI, tool, public, or future branch is covered by one universal bottleneck; test/source-string assertions are narrower than exhaustive runtime branch coverage.

The API also exposes brain status/query diagnostics. Those diagnostics report internal routing/state information, not a correctness certificate.

## State, persistence and compute

`process_checked` applies input bounds. `save_state`/`load_state` use a versioned magic value, checksum, dimension/value validation and atomic replacement. Persistence covers a selected subset (including Titans weights, ESN readout, teacher/negative/skill data and selected calibration/discourse counters); it is **not** a complete snapshot of all process state. In particular, the audited persistence does not restore all CfC/DEQ/hypernetwork, widening, MCTS or MAP-Elites state.

Dense operations can dispatch through `src/gpu_pseudo.rs`. CPU and software-adapter paths have selected parity coverage; physical GPU validation, including an RTX 3070, has not been established in this audit. No benchmark claim about an Intel N4000 device follows from these tests.

## Evidence and limits

Unit tests cover selected state updates, answer-variant protection, persistence guards and helper behavior. A benchmark harness exists, but this guide does not claim a measured throughput or accuracy improvement for the Central Executive. The public Pseudo-AI suite results measure the complete tested Synthexis stack under a stated configuration; they do not isolate the brain's contribution. See [the full Pseudo-AI architecture map](pseudo-ai-architecture.md) for the memory, retrieval, solver and routing boundaries, and the [benchmark report](benchmarks/pseudo-benchmarks-2026-12-23.md) for measured suite outcomes.
