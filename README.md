# Synthexis KeimKern Studio

**Repository slug:** `synthexis-keimkern-studio`  
**Current package version:** `0.3.11` (validation-only; not production-ready)

Synthexis KeimKern Studio is a GUI-first research project for a **standalone Procedurally Generated Seed AI** and the development harness it is intended to power. This repository contains an early, bounded prototype (CPU, with optional wgpu GPU kernels)—not a completed general-purpose language model, semantic coding agent, or finished harness. Pseudo-AI carries this release; seeded flagship AI is held back (below).

## Orion-Synthexis: pseudo-AI first, seeded AI on escalation

The combined intelligence is **Orion-Synthexis**: a hybrid
Pseudo-AI/Real-AI engine. Deterministic pseudo-AI tiers answer
first — cache, rules, symbolic math/units/dates, conversational
dialogue with entity memory, adaptive tool-calling (incl. MCP),
extractive web-search summaries with citations, code templates /
explain / debug / refactor across languages, classical ML/media
mechanisms, planners, expert systems, exact Bayesian-network
inference from supplied probabilities, and an IR round
(mmap FM-index retrieval, Random Indexing semantics, e-graph
simplification, CEGIS sketch synthesis, ATN command parsing,
AIML patterns, case-based reasoning, HDC experience cache,
compact-IR seeded-fallback protocol, Gate1/2/3 confidence
scoring; [docs/pseudo-ir.md](docs/pseudo-ir.md); symbolic round 2: HDC-JEPA predictor, non-neural TTT CTW/PPM+HDC loss-gated, MegaHAL, lexical ontology, reservoir spike; [docs/pseudo-symbolic2.md](docs/pseudo-symbolic2.md)) — resident
in kilobytes,
exact where they answer, declining honestly outside coverage.
Central Executive Brain (`src/pseudo_brain.rs`, [docs/pseudo-brain.md](docs/pseudo-brain.md)): Titans neural memory in the Chimera stack, ESN+RLS, CfC liquid neurons, DEQ fixed-point thinking with compute scaling, hypernetwork routing, elastic widening, teacher distillation with anchor replay, verifier-gated RSI, negative memory, active inference, symbolic DEQ scratchpad, JEPA-MCTS, skill graph, multi-agent roles, HDC blending, MAP-Elites, denoising rewrite, analogical transfer — dense f32, resident under 2 MiB, wired into API/cascade/GUI.

Gap-closure composition (`src/pseudo_longform.rs`, [docs/pseudo-longform.md](docs/pseudo-longform.md)): grounded long-form essays/reports with citations, multi-perspective opinion argument graphs, story/poem generation, multi-hop fact-chain reasoning, and broader code generation, BM25+MMR automatic retrieval grounding, hand-checked local KB, triple verbalization, analogy engine, factuality checker, and self-critique revision — all brain-finalized; ungrounded factual specifics are scaffolded honestly, not invented.

Exhaustive sweep (`src/pseudo_sweep_ml.rs`, `src/pseudo_sweep_reason.rs`, `src/pseudo_sweep_nlp.rs`, [docs/pseudo-sweep-2026-12-18.md](docs/pseudo-sweep-2026-12-18.md)): 100+ additional full low-compute mechanisms — classical/online ML, conformal/GP/HMM/Kalman/particle, sketches/signal, argumentation/belief-revision/LTL/DL/causal/game-theory/graph algorithms, Porter/POS/NER/NLI/code-metrics/media-lite — wired cascade+API, brain-finalized, CPU+GPU dense dispatch.
Public-benchmark runs (Pseudo-AI tier only, 46 public LLM benchmarks, 19,221 questions, no benchmark training): first run 49 correct (0.25%, mostly declines), structured-format root-cause fixes 7,068 (36.8%), KB/commonsense/math/code boost round 7,134 (37.1%, 92.2% answered), corpus-retrieval/ensemble/calibration maximize round 7,604 (39.6%, 94.1% answered; Simple Wikipedia BM25 grounding, Tier 2/3 GGUF escalation built but combined score not yet measured) — science MC now well above random (ARC-Easy 53.4%, SciQ 60.8%, QASC 33.4% on 8 choices), math/code/LAMBADA still weak Pseudo-only, no frontier-parity claim. Reports: [first](docs/benchmarks/pseudo-benchmarks-2026-12-19.md), [rerun](docs/benchmarks/pseudo-benchmarks-rerun-2026-12-19.md), [boost](docs/benchmarks/pseudo-benchmarks-boost-2026-12-19.md), [maximize](docs/benchmarks/pseudo-benchmarks-max-2026-12-19.md).
The explicit-input reasoning suite also includes HMM/MDP inference, exact
combinatorial optimization, Boolean minimization, graph and sequence solvers,
computational geometry, and bounded positive Datalog
([docs/pseudo-reasoning.md](docs/pseudo-reasoning.md)).
Additional no-training specialists provide integer interval static analysis,
grounded STRIPS planning, finite-state `AG`/`EF` verification with explicit
counterexample or witness paths ([docs/pseudo-formal.md](docs/pseudo-formal.md)),
and ground congruence-closure equality reasoning
([docs/pseudo-equality.md](docs/pseudo-equality.md)).
Training-free generation also includes weighted probabilistic grammars and
finite-state transducers, using rules supplied inline and an optional fixed
RNG seed for repeatable pseudorandom sampling. These Pseudo-AI generators do
not use Seed AI or Seed AI weights; see
[the generative-method guide](docs/pseudo-generative-methods.md).
Only genuinely open-ended work escalates to the KeimKern core /
seeded experts (active 1–2B cap; inactive experts cost no
RAM/VRAM). Every answer carries tier attribution. The same cascade is
exposed over an OpenAI-compatible local API under the single ID
`orion-synthexis`; all requests try Pseudo-AI first, and there is no
pseudo-only model ID. Chimera/session state is shared across pseudo and
generated tiers under that same ID.

Natural intent routing is a deterministic, English-only rewrite layer: high-
confidence, request-shaped inputs are sent to existing pseudo mechanisms;
ambiguous requests and incidental mentions decline upward. Tool intents return
plans, not executed actions. See [routing coverage and limits](docs/natural-intent.md).
For local API GGUF mode, a configured model path is loaded only when a request
reaches GGUF inference after the Pseudo-AI stage. The desktop GUI can instead
pass an already-loaded runtime after an explicit model-load action; the API
reuses that runtime. See [API backend and lazy-load behavior](docs/orion-synthexis-api.md).

The normal API defaults to an unauthenticated LAN bind; an optional Cloudflare
Tunnel API is separately opt-in and restricted to Pseudo-AI + Chimera. See
[the API guide](docs/orion-synthexis-api.md#local-api-binding-and-auth) for
security details and tunnel setup.

## Merged community knowledge

Reviewed knowledge packs merged to the public repository can be synced by the
desktop client from **Library updates**. Automatic sync is on by default and
can be switched off on the device. The client validates pack schemas and
declared verifier-attestation fields, but does not rerun the original answer
verifier; maintainer review and merge approve the content. It adds only
exact-question retrieval records to Pseudo-AI; this does not train shared model
weights and sends no chats, local models, or private checkpoints. The signed
catalog remains required for release and checkpoint assets. See the
[contribution and sync policy](docs/community-contribution-prs.md).

**Seeded AI files, sources, and seeded-model licenses are not
shipped** (they do not fit; project MIT license only). Seedify
models on your own machine, ideally GPU:
[docs/seedify-your-own.md](docs/seedify-your-own.md) — the source
model's license travels with your seed. Flagship tier is
entropy-coded 4-bit + G128 grouping; Q4_K_M is the minimum
source quant (no Q3/Q2 support). Pseudo-AI benches: small-LLM
parity suite 48/48, medium-LLM exact-answer slice 62/62,
conversational 44/44, coding 40/40, tool/MCP routing 9/9
held-out, natural intent 41/41, IR-round mechanisms 11/11
tests (FM count/locate exact, e-graph/CEGIS/ATN/AIML/CBR/
experience/compact-IR/gates verified in bench). Caveats: suites are authored
in-repo with held-out paraphrase guards, not independent
benchmarks; parity claims cover the exact-answer/template slice
of small/medium-LLM work, not overall capability. Novel code,
debugging, multi-hop reasoning, long-form without sources, and
opinion escalate to generation by design. Conductor mixing of
seeded MLP experts is still in training research (single-best
priority, blend only on demonstrated need) — combined flagship
intelligence is not claimed in this release.

## KeimKern core (trainable procedural seed AI; common input, versioned output)

`src/keimkern.rs` is the evolved core: KEIMKRN6/7/8 checkpoints persist a
trainable common byte/event input encoder and versioned output behavior.
KEIMKRN6 v1/v2 checkpoints retain native-BPE generation; KEIMKRN7 v3 remains
limited to byte IDs observed as online targets; new KEIMKRN8 v4 scores all 256
byte IDs, including unseen bytes. V3/v4 buffer partial UTF-8 until a complete
valid scalar can be emitted. Unseen text is representable, not guaranteed
coherent. The dense BPE head and token IDs remain unchanged. Legacy BPE
supervised training remains supported.
Default hidden 128 / vocab 1024 (scaled checkpoint config: hidden 192 / vocab 2048, basis_k 3, rank 12, 582,436 B learned payload, 122,944 B state/agent, measured 45.5 tok/s at 4,696 KiB peak RSS on the build host), current bounded Chimera subset (State Matrix, LIV, TTT-E2E Hidden
State, TITANS, ROSA, Gated DeltaNet, SuLoRA; heterogeneously scheduled) looped
inside the procedural core. Every projection is learned coefficients x seeded ternary
basis tiles + learned low-rank residual; basis tiles are generated inside
the inference matvec and discarded. Checkpoint = seeds + BPE tokenizer +
learned coefficients, with the versioned common input encoder in migrated v6
files (231,948 B learned payload + 19,296 B tokenizer at
vocab 1024; 57,408 B state per agent). Also in the Procedural core tab:
seedify import (GGUF/Safetensors -> seeds + quantized coefficients;
tiers: flagship entropy-coded 4-bit + G128 grouping ~3.24 effective bpw target, archive seed ~3 bpw, native binary/ternary seeded at native bpw; Q4_K_M minimum source quant, no Q3/Q2; reconstruct/export; derivative of the
source weights, source license travels), teacher distillation (teacher
checkpoint or teacher JSONL), and the middle path (fit alpha/U/V to
imported tensors, then distill fine-tune), seedified-teacher training
(a seedified library model reconstructs and teaches the core natively;
chat/coding inference panel with streaming, sampling, persistent
Chimera state), and a direct-fit experiment testing weight-space
transfer without distillation: [docs/seedified-teacher.md](docs/seedified-teacher.md).
Measured held-out results,
dense-matched comparison, loop ablation, and seedify/distill/fit demos:
[docs/keimkern-core.md](docs/keimkern-core.md). Bounded procedural-task
evidence only — not general chat/coding capability, not zero RAM.

## Final product goal

The core model is intended to power the Studio's own in-app coding and research harness and is procedural/standalone by itself. Separately, the Studio can optionally seedify user-supplied third-party models (GGUF/Safetensors) into seeded experts; no such weights, sources, or seeded-model licenses ship in this release, and users seedify their own (source license travels). The target day-to-day workflow is GUI-first/zero-CLI: in-app corpus and project ingestion; visual layer/seed design; two-phase backbone training; optional seed evolution; verified Auto-Learn; durable skill snapshots; and an embedded harness runner.

**Chimera is the cooperating recurrence-layer stack inside the Procedurally Generated Seed AI, not a separate model.** Its intended editable layers are:

- Project-defined State Matrix, inspired at a high level by Mamba 1/2/3 (not a Mamba model)
- LFM2-style LIV convolution
- TTT-E2E Hidden State, with RWKV-7 as inspiration only
- TITANS
- 1-bit ROSA recurrence, with RWKV-8 as inspiration only
- Gated DeltaNet
- Subspace-LoRA (SuLoRA)
- JEPA-inspired causal latent-prediction layer

The active Chimera starter now includes JEPA after Gated DeltaNet. In this mixer, each step predicts a hidden-width state from the previous predicted state and current layer input through a learned tanh MLP; the normal width-compatible outer residual applies. It runs in inference and is trained by next-token BPTT and the bounded support/query meta-gradient path. This integration does **not** use an EMA target encoder, stop-gradient future targets, or SIGReg, so it is a causal predictor inspired by JEPA—not a full I-JEPA/LeJEPA objective. The repository's separate JEPA auxiliary APIs remain separate experiments.

The selectable State Matrix is a project-defined, matrix-valued recurrence inside Chimera, inspired at a high level by matrix/selective-state ideas from Mamba 1/2/3. It is not a Mamba model, does not claim equation or implementation parity, and uses no pretrained weights or external backend. See [the State Matrix design and implementation note](docs/state-matrix-design-proposal.md).

RWKV-7 and RWKV-8 are architectural inspirations, not selectable standalone RWKV layers. Gemma 4 12B is used only as multimodal architecture inspiration; its weights are not included or used.

GPU kernels (wgpu Vulkan/DX12/Metal, `gpu` feature default-on for non-Android, CPU fallback with `--no-default-features`) cover selected inference and active-trainer backward paths, plus prepared-gradient operations. Much of gradient production and assembly remains CPU-side; this is not end-to-end GPU training. The tested adapter is llvmpipe (`PHYSICAL_DEVICE_TYPE_CPU`), so parity checks are software-adapter evidence only. **No physical GPU or RTX 3070 validation is claimed.** See [docs/gpu-vram.md](docs/gpu-vram.md) and [docs/gpu-seedify.md](docs/gpu-seedify.md).

## What is implemented in this repository

This version is a bounded, clean-room research build with an editable recurrence architecture, a native desktop GUI, optional wgpu GPU kernels (software-adapter parity checked; physical hardware unvalidated, above), and an arm64 Android APK target (debug-signed validation build; see RELEASE-NOTES for artifact status). Fresh GUI sessions select this starter sequence:

**State Matrix → LIV convolution → TTT-E2E Hidden State → TITANS → SuLoRA → ROSA recurrence → Gated DeltaNet → JEPA-inspired causal predictor → seeded ternary readout**

SuLoRA is inserted after the third recurrence block, so later blocks consume its residual.

The current GUI includes a staged 70/15/15 corpus-training flow and a separate two-phase pretraining path with optional evolutionary seed search. Both paths can train the editable Chimera stack, including the project-defined State Matrix, LIV, TTT-E2E Hidden State, ROSA, Gated DeltaNet, JEPA-inspired causal predictor, and enabled adapters. The app also exposes editable architecture and seed settings, bounded CPU backpropagation/meta-learning experiments, local corpus phrase indexing, skill snapshots, and an Assistant area for project context and isolated checks. The **Lock Skill** action saves a durable snapshot. Auto-Learn is a guarded, seed-only experiment that may evaluate a candidate after eligible isolated checks; it is not a general model-training or code-repair loop.

The active model's readout basis is generated on demand from a deterministic counter-based PRNG seed. Its learned readout factors are compact, while recurrent, embedding, adapter, and optional media-projector tensors are still stored as learned `f32` values by default. Training Studio reports this payload split and compares the generated readout basis with dense-`f32` and packed-ternary equivalents; those figures are not total RAM or checkpoint-file size. The optional tanh-RNN exception is described below.

An opt-in experiment in staged training can also regenerate the **base input and recurrent matrices of tanh-RNN blocks** from layer-local PRNG seeds, while learning a low-rank residual. Dense tanh-RNN matrices remain the default. The experiment does not replace or remove any Chimera blocks (State Matrix, LIV, TTT-E2E Hidden State, ROSA, Gated DeltaNet) or adapters, and only applies when a tanh-RNN block is selected. Opting in also trains a same-seed, same-split dense control for an independent final-test comparison, adding a second warmup pass. Reports compare held-out next-character loss/accuracy and raw model payload; the payload counts readout/layer seeds plus learned `f32` values but excludes checkpoint/JSON metadata and runtime overhead. Small matrices or a larger residual rank can eliminate the persistent-payload savings. Compact training sequence forwards materialize their seeded base-plus-residual matrices once into a transient dense f32 cache for reuse across steps. Non-TTT evaluation passes also reuse one cache across fixed-model examples, avoiding repeated reconstruction without lowering the transient projection payload. Generation additionally builds one session-local cache and reuses it across generated tokens, avoiding both repeated per-sequence reconstruction and whole-model cloning on the standard non-TTT path. For an adapter-free stack made entirely of tanh-RNN layers, generation also advances each layer's recurrent state one token at a time while the bounded context grows; it falls back to full-window recomputation once the window slides. Other mixer blocks, adapters, multimodal conditioning, and TTT stay on the full per-context path. The incremental state stores one previous activation per layer plus the final readout vector, and is not included in the projection-cache byte estimate. These trade temporary working memory and one-time build cost for less reconstruction/recurrent work; this is not peak-RAM compression. A same-model CPU microbenchmark times cached compact inference and a dense materialization on fixed vocabulary-derived contexts, including bounded prompt adaptation; the two parameterizations can adapt differently. Eligible adapter-free all-tanh-RNN stacks also benchmark per-multiply PRNG reconstruction without a dense projection cache; this diagnostic is capped at eight passes and trades extra compute for lower transient projection memory. The `benchmark_tanh_rnn_projection_cache_budget` API compares a caller-selected full, partial, or on-demand cache budget with a full-cache reference on fixed contexts, reporting selected payload, cached-layer indices, budget-planning time, selected-cache materialization, full-reference construction, per-context CPU throughput, parity, and the planner's heuristic work estimate. When the timings show slower budgeted reuse, it estimates how many fixed contexts it takes the full cache to repay its extra setup cost after budget planning and selected-cache construction; this is a local diagnostic, not a generation-token forecast. The exported `estimate_tanh_rnn_projection_cache_budget` API previews the selected whole-layer subset and payload/work estimates without materializing weights or running inference. Training Studio exposes the same diagnostic with a 0–100% cache-payload slider and previews the selected strategy, whole-layer subset, payload, and heuristic work saved before the benchmark runs. A bounded five-point sweep (0%, 25%, 50%, 75%, 100%) is also available; it shares one full-cache reference across the points, and each point uses at most eight passes. Partial/on-demand single-budget runs are likewise capped at eight iterations. This remains a local diagnostic, not a peak-RAM measurement. The public opt-in `generate_text_with_on_demand_tanh_rnn_projections` API exposes the same no-cache strategy for generation, caps output at 512 characters, and rebuilds state from the current window after context slides. `predict_next_token_with_on_demand_tanh_rnn_projections` applies the no-dense-cache path to a single BPE prediction; both no-cache APIs require compact, adapter-free all-tanh-RNN checkpoints without TTT. `generate_text_with_tanh_rnn_projection_cache_budget` selects full caching, whole-layer partial caching, or per-multiply reconstruction from a caller-specified dense-f32 projection-cache payload budget; `predict_next_token_with_tanh_rnn_projection_cache_budget` applies the same policy to one BPE prediction. The bounded `predict_next_tokens_with_tanh_rnn_projection_cache_budget` variant shares one plan and selected cache across up to 64 BPE prompts; it reuses setup without lowering the transient cache payload or implying faster generation. These APIs report the selected path, retained projection payload, cached layer count and zero-based indices, plus total and estimated-avoided reconstruction work units per recurrent step. The work-unit score is a heuristic—not FLOPs or measured latency—and the avoided estimate excludes one-time cache construction. Partial caching uses an exhaustive whole-layer subset search to maximize it (dense projection scalar count times (residual rank + 1)) under the budget instead of favoring lower-index layers. This payload-only budget excludes activations, allocator, and other runtime memory, so it is not a peak-RAM cap; if generation reconstructs any layers on demand, the 512-character safety limit applies. Reports separate recurrent-state/cache payloads, cache-build time (outside timed batches), and probability parity. The library API and a separate Training Studio button benchmark full recomputation versus incremental state reuse for eligible all-tanh-RNN stacks (dense or compact, without adapters), reporting probability parity, recurrent-state and projection-cache payloads, and compact-cache build time; the synthetic prefixes stop before context sliding. These are local engineering diagnostics, not held-out throughput, target-device performance, or capability evidence. Checkpoint schema v33 stores this mode, integrated BPE metadata, and active JEPA predictor tensors; schemas v1–v32 remain loadable. This is a storage/compute trade-off test, not evidence of improved model capability or zero-RAM operation.

The Assistant's project runner supports bounded isolated Rust checks, Cargo tests, Clippy, TypeScript checks, and browser QA for an existing local HTML entrypoint. It runs checks against a disposable project copy and does not silently apply patches to the selected project. Browser QA is limited to already-built local pages and has no external network access. The exact execution bounds, evidence requirements, and failure behavior are in [`docs/sandbox-runner.md`](docs/sandbox-runner.md).

The Android app uses the system Storage Access Framework pickers and copies selected documents into app-private storage so the existing path-based data flows can use them; manifest export writes through the selected document provider. The Android project runner and `ffmpeg`/`ffprobe`-dependent paired-media training are unavailable in this build. The APK is debug-signed, not production-signed, and has not been exercised on an attached Android device or emulator. See [`docs/android-saf-build.md`](docs/android-saf-build.md) for package checks, import limits, build requirements, and platform boundaries.

The persistent local corpus index records bounded 2-, 3-, and 4-token phrases and returns source locations and snippets. A compact, corpus-derived Random Indexing lexicon can expand query phrases to a small set of co-occurrence neighbors; exact matches rank first, and expanded hits are labeled separately. This is lightweight local semantic retrieval, not pretrained embeddings, broad synonym knowledge, or general language understanding. The lexicon is capped at 8,192 terms and 6 MiB. The selected source files remain in place; the index is written to a chosen destination.

## What this release does not claim

The project has not completed the canonical/full Chimera architecture. Several components deliberately implement bounded, project-defined reference equations rather than every feature of their inspiration papers. In particular:

- State Matrix is a bounded, project-defined matrix-valued recurrence. Its equations are original to this project, and it is inspired at a high level by Mamba 1/2/3 ideas; it is not a Mamba model and does not claim equation or implementation parity.
- LIV is a small causal convolution mixer, not the full LFM2 hybrid decoder, schedule, or streaming system.
- The TTT-E2E-inspired Hidden State layer performs a trainable rank-one prediction-error state update. It is **not** canonical TTT-E2E's gradient step on selected model weights, and it does not maintain a persistent streaming cache.
- The bounded ROSA-inspired layer has strict sequence/channel limits and is not a full RWKV-8 layer or a canonical reproduction of every ROSA variant.
- The active JEPA-inspired Chimera mixer is a causal tanh-MLP state predictor trained by next-token loss. It has no EMA target encoder, stop-gradient future-target path, or SIGReg objective, and is not canonical JEPA pretraining.
- Gated DeltaNet uses the bounded project's scalar gates and tanh projections; it omits several elements of the published full block.
- SuLoRA's shared seeded basis and vector-valued experts are project simplifications, not a canonical paper reproduction.

The staged support/query trainer updates a broad set of continuous parameters in the implemented stack, including recurrence and enabled adapter parameters, but remains a bounded project-defined method—not the complete canonical TTT-E2E recipe or the full final-model meta-learning goal. Discrete seeds and hard route identities are not differentiated.

This is not evidence of semantic coding ability or production-quality code generation. The local index's corpus-derived Random Indexing expansion is a small, domain-local retrieval aid—not robust semantic retrieval—and the verified Auto-Learn path varies one seed bit rather than learning semantic fixes from code or QA transcripts. No performance, zero-RAM, or zero-VRAM claim is made. No external model weights or seeded-model licenses ship; optional user seedification of GGUF/Safetensors is supported (above). Streaming generation exists in the core inference panel/API (SSE). GPU parity checks ran on llvmpipe software; physical GPU performance, parity and RTX 3070 operation remain unvalidated.

The next standalone milestones are greater model capacity and held-out coding/conversation evaluation; no pretrained weights ship in this release. The bounded BPE tokenizer has from-scratch recurrent training, token-aware prediction/generation, continuation, and checkpoint schema v33. Fresh raw-corpus or supervised runs can opt into seed-regenerated tanh-RNN base projections with learned low-rank residuals; dense projections remain the default, and continuation preserves the loaded representation. Training Studio reports raw projection-payload estimates (high residual ranks can erase the savings) but does not claim lower total RAM, better quality, or demonstrated coding/chat ability from this trade-off. The tokenizer preserves case and punctuation, learns merges from training data only, and supports up to 128-token context. The Training Studio exposes raw-corpus BPE next-token training/continuation, supervised JSONL BPE training/continuation, and a bounded free-generation diagnostic on the selected JSONL's chronological test tail (up to 32 turns, with visible samples and trimmed exact/whitespace-token-overlap metrics; compact non-TTT runs reuse one transient projection cache across sampled responses; test-data provenance still requires manual verification). JSONL accepts prompt/response pairs or system/user/assistant messages; only assistant response tokens contribute to loss, conversations stay within chronological 70/15/15 splits, and exact duplicate prompts are rejected. The path is bounded to a 1 MiB file and 10–512 conversation records; these next-token measurements are not held-out capability results. Public library APIs include `TokenTrainingConfig`, `TokenTrainingReport`, `SupervisedTokenTrainingReport`, `train_tokenized_corpus_file_cancellable`, `continue_tokenized_training_from_model_cancellable`, `train_tokenized_corpus_file_with_projection_mode_cancellable`, `train_supervised_token_jsonl_cancellable`, `train_supervised_token_jsonl_with_projection_mode_cancellable`, `continue_supervised_token_jsonl_from_model_cancellable`, `evaluate_supervised_token_generation_on_test_tail`, `SupervisedTokenGenerationEvaluationCase`, `SupervisedTokenGenerationEvaluationReport`, `TanhRnnProjectionMode`, `SeedWeightStorageProfile`, `benchmark_seeded_tanh_rnn_projection_inference`, `TanhRnnProjectionInferenceBenchmark`, `benchmark_tanh_rnn_projection_cache_budget`, `TanhRnnProjectionCacheBudgetBenchmark`, `benchmark_tanh_rnn_projection_cache_budget_sweep`, `TanhRnnProjectionCacheBudgetSweep`, `TanhRnnProjectionCacheBudgetSweepPoint`, `estimate_tanh_rnn_projection_cache_budget`, `TanhRnnProjectionCacheBudgetEstimate`, `TanhRnnProjectionRegenerationBenchmark`, `TanhRnnProjectionBudgetedGeneration`, `TanhRnnProjectionBudgetedPrediction`, `TanhRnnProjectionGenerationStrategy`, `benchmark_incremental_tanh_rnn_generation`, `IncrementalTanhRnnGenerationBenchmark`, `predict_next_token`, `predict_next_token_with_on_demand_tanh_rnn_projections`, `predict_next_token_with_tanh_rnn_projection_cache_budget`, `predict_next_tokens_with_tanh_rnn_projection_cache_budget`, `generate_text_with_on_demand_tanh_rnn_projections`, `generate_text_with_tanh_rnn_projection_cache_budget`, and shared save/load/generation. The small BPE model is still not a demonstrated coding or conversational model. See the [standalone capability roadmap](docs/standalone-capability-roadmap.md) and [supervised JSONL format and limits](docs/supervised-jsonl.md).

## Current implementation details

### Chimera starter

The current editable starter is **State Matrix → LIV convolution → TTT-E2E Hidden State → SuLoRA → ROSA recurrence → Gated DeltaNet → JEPA-inspired causal predictor → seeded ternary readout**. RWKV-7 and RWKV-8 are architectural inspirations only, not selectable standalone layers. See [the component research notes](docs/chimera-component-research.md) for implemented scope and limitations.

This is a bounded, cooperating subset of Chimera inside the Procedurally Generated Seed AI, not a separate model or completed canonical architecture.

### TTT-E2E-inspired Hidden State recurrence

The starter includes an operational, clean-room, seed-initialized fast-state recurrence. Each independent sequence starts from a trainable hidden-by-hidden matrix. At each token, trainable query/key/value projections and input-dependent retention and update gates produce a rank-one prediction-error state update; the updated state is read to produce the layer output. State resets for the next sequence, and no persistent streaming cache is kept. Its editable GUI rate is an initialization value in `0.001–0.25` (default `0.05`); training can meta-learn a bounded effective rate for each Hidden State layer.

All continuous tensors, including the initial fast-state matrix and effective rate, train through CPU BPTT and are included in the bounded full-stack support/query inner update and outer meta-learning path. The effective rate participates in the same update trajectory as the other configured continuous tensors; it is not a fixed architecture value after initialization. This token-local recurrence remains project-defined: its rank-one prediction-error update is not canonical TTT-E2E's gradient step on selected model weights, and RWKV-7 is inspiration only. It is not a standalone RWKV layer or a complete implementation of the TTT-E2E paper. See [the component research notes](docs/chimera-component-research.md).

### In-stack SuLoRA routed-subspace residual

SuLoRA can be inserted after any recurrence block in the Architecture Designer; later blocks consume its sequence residual. The starter places it between TTT-E2E Hidden State and ROSA.

Ordinary manual CPU BPTT trains the router and output-subspace bank and propagates input gradients through the insertion point. The bounded support/query TTT trace uses the same placement and differentiates the selected softmax path, while treating hard top-*r* expert identities as locally constant. Its shared seeded basis and vector-valued output experts are project simplifications, not a canonical paper reproduction. See [the detailed SuLoRA method note](docs/sulora-method.md).

### Bounded ROSA recurrence

ROSA occupies an editable position in the shared ordered recurrence sequence. Within its bounded forward path, hidden-channel sign bits feed per-channel suffix-automaton routes; each selected route adds one of two learned binary embeddings as a residual. Its output is passed to the next recurrence layer. The current implementation is capped at eight recent sequence steps and sixteen channels.

The Architecture Designer exposes a fixed counterfactual input-gradient `tau` floor of `0.0001–0.01` (default `0.001`). In ordinary staged CPU BPTT, the learned embeddings and direct residual path are differentiated, and the documented counterfactual bit-flip estimator supplies ROSA's input gradient to earlier blocks. The bounded support/query meta-learning path includes ROSA's learned embeddings and differentiates through the smooth residual/model path, while treating hard route identities as locally constant; it does not substitute the counterfactual estimator for the meta-learning route gradient. `tau` affects the CPU BPTT estimator's near-zero denominator, not the hard forward route, and is configuration rather than a learned parameter.

This bounded ROSA-inspired block is not a complete RWKV-8 layer, a canonical reproduction of all ROSA variants, or the paper's complete optimized recurrence. Further math and project-specific limitations are in [the component research notes](docs/chimera-component-research.md) and [SuLoRA method note](docs/sulora-method.md).

### Configurable LIV convolution

The Architecture Designer exposes a per-LIV-layer causal depthwise kernel width from `1–8`, default `3`. The selection flows through inference, manual BPTT, and bounded TTT's second-order trace.

The runnable layer is a clean-room, small-width mixer: bias-free `B/C/x` projections, `B ⊙ x`, left-padded causal depthwise convolution, `C ⊙ conv`, and an output projection. This verifies the bounded project equations, not numeric parity with Transformers. Full LFM2 decoder normalization, residual/MLP, attention, hybrid schedule, and persistent streaming cache are not implemented; multimodal LIV conditioning remains a fixed mean-pooled heuristic.

### Project-defined State Matrix recurrence inside Chimera

The selectable State Matrix is a clean-room project mechanism, not a Mamba model. Each sequence starts from a learned square fast-state matrix `S₀` of width `d`, where `d` is the shared hidden width (bounded to 1–16). For each input `xₜ`, learned tanh projections produce key, value, and query vectors; separate sigmoid projections produce row and column retention; and a sigmoid gate controls a rank-one write:

`Sₜ[i,j] = rowₜ[i] · columnₜ[j] · Sₜ₋₁[i,j] + writeₜ · valueₜ[i] · keyₜ[j]`

The updated matrix is read by `Sₜ · queryₜ`; a learned readout projection and input skip projection produce the tanh layer output. The initial matrix is learned and resets for each independent sequence. The implementation includes deterministic initialization, shape/finite-value bounds, manual BPTT with finite-difference checks, ordinary training, and support/query meta-gradient tracing. It is inspired at a high level by Mamba 1/2/3 matrix/selective-state ideas, but its equations are project-defined and make no claim of parity with any Mamba release or paper.

See [`src/state_matrix.rs`](src/state_matrix.rs) and the [State Matrix design and implementation note](docs/state-matrix-design-proposal.md).

### Gated DeltaNet q/k normalization

Newly constructed Gated DeltaNet-style layers L2-normalize their projected q and k vectors before the gated delta-rule state update and state readout. The normalization is differentiated in ordinary CPU BPTT and in the bounded support/query meta-learning trace; a small epsilon makes zero vectors safe.

The state update follows the paper's gated delta-rule equation, but the project layer is intentionally narrower than the published block. It uses the existing tanh q/k/v projections and scalar sigmoid decay/write gates; it does not add the paper's short-convolution/SiLU path, output normalization/gating/projection, multi-head configuration, or chunkwise kernels. The paper reports q/k L2 normalization as important for its full block ([Yang et al., *Gated Delta Networks*, §3.4](https://arxiv.org/html/2412.06464)); this bounded implementation does not claim paper-level parity.

The current Gated DeltaNet block includes q/k normalization. No GPU inference or training is added.

### Bounded procedural TTT support/query method

The staged recurrent trainer uses a separate causal support/query episode: up to seven observed next-character pairs are scored before their respective inner updates, then a held-out training query is scored after adaptation. The inner-loop parameter inventory includes readout coefficients/bias, observed-path embeddings, every configured recurrence block's continuous tensors (including the JEPA predictor, ROSA's learned embeddings, and each Hidden State effective rate), enabled seeded/MoSLoRA/SuLoRA parameters (including in-stack SuLoRA), and projectors only for modalities present. The outer update differentiates the shared initializer through the implemented update trajectory using second-order products for smooth equations.

This support/query meta-learning and inference-time adaptation method is distinct from the token-local TTT-E2E-inspired Hidden State recurrence above. Both are project-defined bounded methods, not the complete canonical TTT-E2E paper recipe. Discrete routes and seeds remain outside the differentiated parameter set, and inference adaptation is ephemeral on a private model clone. See [the component research notes](docs/chimera-component-research.md) for the implemented scope and limits.

### Persistent local corpus retrieval index

In the Assistant tab, choose a local text/code/documentation file or folder, choose an existing destination folder, then build the index. The source stays in place. The index is saved under `.keimkern-corpus-index/` in the selected destination and can be rebuilt atomically. It stores normalized 2-, 3-, and 4-token phrases with source IDs and byte offsets, plus a sparse table, checksummed manifest, and source file size/mtime metadata. Exact lookups return the original relative path, byte offset, matched phrase, and a bounded snippet; the Assistant can optionally include a few matches in its prompt. Query phrases are case-insensitive ASCII tokens; non-ASCII bytes act as token separators. This is a practical phrase index, not a suffix array/tree, semantic search engine, or Infini-gram-scale system.

Ingestion is streamed through 64 KiB readers into sorted batches of at most 8,192 records, then merged with at most 32 run readers at a time. The sparse lookup table stores one key every 128 sorted records. Defaults cap selection at 256 source files, 8 MiB per file, 128 MiB total source bytes, 2,048 directories, depth 10, 8,192 entries per directory, 1,024 discovered source paths, 500,000 index records, and a 256 MiB final index. Hidden files/directories, symlinks, common build/cache folders, system roots, and names resembling credentials, secrets, tokens, or private keys are skipped by default. On Unix, index files use mode 0600 and the index directory mode 0700. The manifest keeps source paths and the canonical source root local; the index contains phrase text, not a full corpus copy.

The application working set is bounded by the record batch, merge buffers, bounded path/directory collections, and sparse table. The final index is disk-backed; it is read and checksummed when opened, and the build also needs temporary sorted-run storage before publication. These bounds do not cap total physical RAM: allocator/runtime use, thread stacks, GUI state, filesystem buffers, and OS page cache also consume memory. The checksum detects accidental corruption, not hostile tampering. Source metadata is rechecked on lookup; rebuild if a source changed. Missing or corrupt indexes fail closed instead of silently entering the assistant prompt.

### User-maintained project memory and MCP context tools

The generated `.localloop/project_state.md` is a navigation aid, not a place for requirements or decisions. The Assistant now also supports an explicitly edited `.localloop/assistant_notes.md` file for project facts, decisions, and constraints that are not present in source files. The GUI provides separate load, edit, save, clear, and discard actions; a save can only target the project whose notes were loaded. Notes are capped at 16 KiB, written atomically with restrictive Unix file permissions, and included ahead of generated project context with a 3 KiB prompt budget when project context is enabled. Refreshing the generated map never overwrites these notes.

The stdio-only MCP server exposes bounded `read_project_notes` and explicit `write_project_notes` tools for that one file, in addition to project inspection/search/read/refresh. MCP file reads reject symlinks everywhere and reject hidden or credential-like paths except for the exact two named local context files, which must still be regular non-symlink files. These tools do not run shell commands, call the network, or alter project source. MCP and project notes externalize local facts; they do not provide external live web search or broad host-environment inspection, semantic retrieval, or persistent recurrent hidden state.

### Isolated harness checks and verified idle Auto-Learn

The Assistant tab runs Cargo check, Cargo tests, Cargo Clippy, TypeScript checks, and Playwright-controlled Chromium QA for an existing local `.html`/`.htm` entrypoint, all against bounded disposable copies. Browser QA can include existing root `dist/` or `build/` output, captures bounded console/runtime/request failures, and does not build or modify the live project. Generated diffs, when selected, are applied only to the temporary copy; applying a patch to the selected project remains a separate, explicit confirmation. A successful fingerprinted compiler or browser result can queue a seed-only Auto-Learn candidate after more than 10 seconds without UI input. The candidate is evaluated against a separately selected held-out regression corpus (up to 512 examples) and adopted only when both loss and next-character accuracy pass the no-regression guard. Adoption is in-memory and session-rollbackable; use the existing **Lock Skill** action for a durable snapshot. The core model remains standalone/procedural; GPU kernels are optional acceleration with llvmpipe software-adapter checks, not physical-device validation. See the [sandbox runner guide](docs/sandbox-runner.md) for exact limits, evidence freshness, corpus-overlap caveats, rollback behavior, and unsupported features.

Browser QA uses a distinct Chromium resource profile: its 2 TiB per-process address-space ceiling accommodates V8's 1 TiB virtual reservation and is **not** a physical-memory cap; it requests one renderer and a 256 MiB V8 old-space limit. The guide documents the remaining process and file limits.

## Building for development

Build and launch the desktop GUI with Rust's standard developer workflow:

```sh
cargo run --release
```

Run tests and formatting checks with:

```sh
cargo test --locked --no-fail-fast
cargo fmt --all -- --check
```

These commands are for building and validating the application, not for the intended GUI-first training workflow. See [`RELEASE-NOTES.md`](RELEASE-NOTES.md) for v0.3.11 release notes and [`docs/release-workflow.md`](docs/release-workflow.md) for release details; the v0.3.0 package notes below are historical.

## Community knowledge contributions

Aggregate contribution diagnostics are on by default and stay local unless explicitly exported. Knowledge sharing is a separate, opt-in-per-record path: inspect exact verified-memory entries, add provenance/evidence/caveats, select records, and export a local pack before any manual user-submitted pull request. Nothing is uploaded by the app. See [`docs/community-contribution-prs.md`](docs/community-contribution-prs.md) for the workflow and coding-agent guidance.

Accepted community-pack PRs use a separate merged-main feed: clients poll a pinned repository `main` commit by default and automatically import packs that pass schema, bounds, and declared verifier-attestation checks. This feed needs no signed release catalog or per-pack install action; sync can be disabled in the app, and the documented environment opt-out is available for unattended setups. Maintainer review and merge are the semantic approval boundary—the importer validates the pack's declared attestation but does not rerun the original answer verifier. Records are retrieved locally by exact question; this does not train model weights.

Separately, signed, maintainer-curated Pseudo-AI knowledge packs can be checked through the OTA updater, individually opted into, downloaded to a staging folder, and installed only after a separate user action. The installed records live in a community-knowledge store distinct from private generation memory and the contribution review/export queue; provenance is retained, inactive entries stay inactive, and installed packs can be removed locally. This signed OTA flow is pack distribution, not an app upload or model-training pipeline. The updater also stages curated Chimera checkpoints separately; it does not silently replace an active checkpoint.

Neither merged-main polling nor signed OTA downloads upload raw chats, private memory snapshots, local checkpoints, or review-queue data. Signed OTA downloads are maintainer-published release assets, not uploads of user data.

## Historical package notes (v0.3.0)

Seeded AI files, sources, and seeded-model licenses are held back (project MIT
only) — [seedify your own](docs/seedify-your-own.md). Four v0.3.0 package
artifacts were published as validation builds, not production-ready packages.
These are historical details; the latest public release is v0.3.4, including the
Windows GNU llama.cpp fix and subsequent validation-only reliability updates:

- Linux: `synthexis-keimkern-studio_0.3.0_amd64.deb` and
  `Synthexis-KeimKern-Studio-0.3.0-x86_64.AppImage`; both require glibc 2.39.
- Windows: `Synthexis-KeimKern-Studio-0.3.0-windows-x86_64.exe`; cross-built,
  unsigned, and not run on a Windows host. This local build disables the
  optional llama.cpp GGUF inference backend because the MinGW headers on the
  build host lack a required Windows thread-power type.
- Android: `Synthexis-KeimKern-Studio-0.3.0-android-arm64-debug.apk`; debug-
  signed, not store-ready, and not tested on a device or emulator.

Package hashes are recorded in `SHA256SUMS-v0.3.0.txt` and attached to the
v0.3.0 release; the local copy is `dist/SHA256SUMS-v0.3.0.txt`.

The artifacts are excluded from the proposed source payload. See the
[release notes](RELEASE-NOTES.md) for details and the [release workflow](docs/release-workflow.md)
for remaining release-readiness gates.

Latest offline validation passes: `cargo check --offline --examples`,
`cargo test --offline --no-fail-fast` (**1,099 passed, 0 failed, 1 ignored**),
and `cargo build --offline`. The latest API smoke for Qwen3.5-0.8B Q4_K_M
finished naturally with `finish_reason=stop`, 700 completion tokens, one EOG
step, and `inference_verified=true`; startup health showed GGUF unloaded, then
Pseudo-AI declined and the router loaded GGUF on demand. This approximately
7-minute-30-second run meets the structural EOG gate for this exact artifact
only; it does not establish broader family support or semantic alignment. The
earlier 16-token and 256-token smokes did not reach EOG and remain historical
results. See the [API smoke record](docs/orion-synthexis-api.md).

Still needed for production readiness: complete Windows and Android platform
checks and prepare production-ready package builds. Ed25519 update signing keys
and an end-to-end signed-catalog test are required if curated OTA assets are
published; the current `ota-assets/assets.json` is empty, so releases without
those assets skip signing. GPU work remains parked; there is no physical GPU or
RTX 3070 validation. The v0.3.4 release remains validation-only and does not
clear these product-readiness gates. See the
[release workflow](docs/release-workflow.md).

## Craft Anything (planned)

Craft Anything integration is planned for a later round — plan only in
this release, no code shipped: [docs/craft-anything-plan.md](docs/craft-anything-plan.md).

- Clustering (v0.3.10): general universal device pool (ADB/USB-NCM/mDNS/WireGuard/LAN), capability probe (RAM/VRAM/bandwidth/ISA), tensor-split/MoE allocator, weak-node specialists, hot-swap hysteresis/checkpoint, pool tiers, Q4 KV, swap/RAM-Boost guard, pre-cache planning; exact profiles for Stanley's fleet (N4000 HP Stream + Phaser 360, i9+RTX 3070, OptiPlex 3010 i3-3220 MoE vault, Duet 5, Pixel 7 Pro, moto g stylus 2025, Nord N200, Tab A7 Lite, Honor P20 Lite) plus generic unknown-device profile — see [docs/clustering.md](docs/clustering.md). Simulated-fleet tested; real-node RPC execution needs hardware proof.
- Bug-hunt hardening (v0.3.10): cluster fuzz/backtracking/NaN/checkpoint guards, unicode/recursion panic fixes, prompt `file:` local-read removal, API bind-token/CORS/Host/worker/session limits, isolated public-profile brain, context-keyed exact cache, training/video/corpus caps, attachment routing.
