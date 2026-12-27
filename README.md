# Synthexis KeimKern Studio

**Repository slug:** `synthexis-keimkern-studio`  
**Current package version:** `0.3.20` (validation-only; not production-ready)

Synthexis KeimKern Studio is a GUI-first research project for **one unified executive architecture** — Pseudo-AI, the calculator, and the recurrent reasoning core are stages of a single executive, not separate modules or sidecars (Stanley's framing, 2026-12-26) — plus **Chimera Memory Layers as the shared memory layer across all tiers** (Tier 1 executive, Tier 2 No-Auth/BYOK APIs, Tier 3 local GGUF) via the `ChimeraState` bus, with escalation to No-Auth/BYOK APIs and local GGUF. Chimera is not absorbed solely into Tier 1 and is not a Tier-1-only stage; cross-tier trace capture/apply is preserved. **Seed AI / seedification was removed on 2026-12-25** (Stanley: "the seed stuff has turned out to be more effort than it is worth"); weights are stored (packed ternary/int8 + residuals), never regenerated from seeds. This repository contains an early, bounded prototype (CPU, with optional wgpu GPU kernels)—not a completed general-purpose language model, semantic coding agent, or finished harness.

**One executive architecture, staged; Chimera shared across tiers:** every Tier 1 answer is produced by one executive pipeline — perception (including calculator numeric perception) → the 100M reasoning core → candidate generation → verification → selection — reading/writing the shared Chimera Memory Layers through the `ChimeraState` bus. That same Chimera memory is shared with Tier 2 (No-Auth/BYOK) and Tier 3 (GGUF): all tiers capture/apply traces through the bus, so Chimera belongs to no single tier. "Pseudo-AI", "calculator grounding", and "reasoning core" name stages/mechanisms inside the Tier 1 executive, not bolt-ons beside it; separate source files, lazy loading, and settings toggles are packaging and executive stage controls (how much of a stage runs), not separate AIs. (StanPress distinction: the Orion-Synthexis plugin has no GGUF/API tiers, so there Chimera is fully unified inside the one executive.) The selection-path unification, interconnection, latency/parity, and citation-hedge fixes landed 2026-12-26 (v0.3.14–v0.3.18); the hedge-fixed full benchmark pass 1 (preset OFF, pre-memory) measured **7,698/19,221 = 40.05%**, with pass 2 (9B post-memory) dropped per Stanley's 30-second inference-speed rule — see [docs/benchmarks/pseudo-benchmarks.md](docs/benchmarks/pseudo-benchmarks.md).

**Escalation tiers (2026-12-25):** Tier 1 — the unified executive above — answers first. Tier 2 No-Auth APIs and BYOK APIs share one tier — outbound **OFF by default**, explicit opt-in, only the current prompt sent unless context sharing is separately enabled, BYOK keys are the user's own (env-var referenced, never stored/shared). Tier 3 local GGUF is the **final**, offline tier (lazy load). The Chimera Memory Layers / `ChimeraState` bus are shared across all three tiers (cross-tier trace capture/apply preserved); verified Tier 2/3 answers distill back through that shared memory so repeats answer locally. Escalated tiers can also recall Tier 1 mid-answer via bounded `pseudo_recall` (OpenAI tool_calls or text marker for Tier 2, marker generation segments for Tier 3; max 4/answer, duplicates rejected, private memory gated by the context-sharing opt-in for Tier 2) — see docs/orion-synthexis-api.md.

**Reasoning-core stage (2026-12-25):** a ~104M-parameter recurrent latent reasoning core (Chimera formula, d=768, 12 macro-blocks, no token head, no persistent-memory role) as the executive's latent-reasoning stage, between perception/shared-Chimera-memory access and candidate generation (the core itself has no persistent-memory role; persistent memory is the cross-tier Chimera layers). Its presets are an executive stage control for effective reasoning **compute**, not stored knowledge and not an optional add-on model: Off = single pass, **1B = 10 passes (default)**, 4B = 40, 9B = 90 (loops × JEPA-guided branches, FiLM conditioning, anchor re-injection, calculator checkpoints, adaptive halting). Stored packed ternary ≈ 25 MB / Q8 ≈ 104 MB. See [docs/reasoning-core.md](docs/reasoning-core.md). Architecture additions (sleep consolidation, calibrated router, proof-carrying answers, code verification loop, multi-hop retrieval, skill library, injection isolation, latency governor, per-user adapters) are documented there too.

## Orion-Synthexis and Pseudo-AI

**Orion-Synthexis** is the combined OpenAI-compatible service exposed under the
single model ID `orion-synthexis`. Its Pseudo-AI tier is a routed collection of
deterministic responders, bounded symbolic/statistical specialists, heuristic
structured-answer scoring, retrieval, templates and local exact-query stores;
it is not one trained language model. Unsupported or low-confidence requests
may decline or continue to another configured route.

The standalone cascade (`src/cascade.rs`) and API cascade (`src/api.rs`) are
separate implementations with different ordering and coverage. Natural intent
is a deterministic English pattern-rewrite layer, not general semantic intent
understanding. Natural tool requests produce plans, not completed external
actions. The Central Executive processes selected Pseudo-AI output; it does
not independently verify general factual correctness, but since 2026-12-25 it
does verify numerals: **calculator grounding** (below) recomputes numeric
claims inside the CfC+DEQ bottleneck. The current source-audited map of
the components, request flows, memory stores and limits is
[Pseudo-AI: components and how they work together](docs/pseudo-ai-architecture.md).

**Calculator stage / grounding (2026-12-25).** The calculator is the executive's numeric-perception and numeric-verification stage. The STANBEYOND Labs Calculator engines
are ported to Rust (`src/calc.rs` exact-rational expression evaluator,
`src/calc_tools.rs` units/matrix/stats/number-theory/TVM/complex,
`src/calc_symbolic.rs` differentiate/integrate/expand/Taylor,
`src/calc_nl.rs` natural-language ask incl. word numbers) and wired as an
active internal stage of the one executive architecture — not a callable tool, no tool-call
round trip, no model discretion about whether to compute. Every answer
through `CentralExecutive::finalize_answer` deterministically perceives
numeric content in the query, computes exact results, injects them into the
DEQ latent and the protected-span set, verifies draft numerals and explicit
`expr = num` step claims (wrong results are corrected; a bare numeric answer
disagreeing with the calculator is replaced; an uncomputable expression
fails closed with a cannot-compute-exactly statement), and writes verified
traces to brain Titans (`calc_grounding::absorb_traces` writes the shared
Chimera Titans branch for session-state callers — shared cross-tier memory, not Tier-1-only). Default ON; the setting
(`CentralExecutive::calculator_grounding`) is an executive stage control
for this stage, not a switch for a separate module; status rides the brain
attribution (`calculator-grounding=on calculations=N verified_numerals=N
corrected=N hedged=N`). Exactness: decimal literals and `+ - * /`, integer
powers, factorial/nCr/nPr/gcd/lcm and perfect-square roots stay exact
rational (i128, overflow falls back to f64); transcendentals and irrational
results are f64. Measured 2026-12-25: differential fuzz vs the JS engines
under Node — 2,600 expression vectors, 0 mismatches (1,951 exact-rational
results), 40 symbolic vectors, 0 mismatches
(`examples/calc_fuzz_check.rs`); numeric-QA 30 questions through Pseudo-AI
100% with grounding both off and on (existing exact tiers already answer
these), and 4/4 deliberately wrong drafts corrected/hedged by the gate
(`examples/calc_qa_bench.rs`). See
[docs/calculator-grounding.md](docs/calculator-grounding.md).

### Current public-suite comparison

The consolidated 46-suite record (Dec 19/23 runs, Dec 26 unified /
interconnection / latency-parity reruns, and the v0.3.18 hedge-fixed
rerun) is in
[docs/benchmarks/pseudo-benchmarks.md](docs/benchmarks/pseudo-benchmarks.md),
old and new results side by side. Latest: pass 1 pre-memory, preset
OFF, **7,698/19,221 = 40.05%** (v0.3.18, `58899f9`); pass 2
post-memory 9B dropped per Stanley's 30-second rule (inference rate
unchanged), so the Dec 23 exact-reference-memory repeat below remains
the last completed post-memory result. The Dec 23 baseline/repeat were
run against Synthexis revision
`e4350feebffa401fa0ef7a8395049b01be6f1c56` and are reported in the
[Dec 23 benchmark report](docs/benchmarks/pseudo-benchmarks-2026-12-23.md). The repeat
is not an independent held-out result or evidence of learned-weight
performance. Only aggregate scores are intended for publication; raw benchmark
questions, labels and memory files remain local. The report states source
revisions, configuration, overlaps and limitations.

Baseline accuracy was **37.38%** (7,185/19,221; 92.25% answered); the repeat was
**86.12%** (16,554/19,221; 98.46% answered). The repeat used 15,344 exact-memory
hits over the same public questions, and its no-hit cases scored 37.58%; this
increase is reference-memory exposure, not a learned-weight gain.

Bounded reasoning includes HMM/MDP inference, graph/sequence/geometry and
optimization solvers, positive Datalog, interval analysis, grounded STRIPS,
finite-state `AG`/`EF` checks, and ground equality reasoning. See the
[reasoning](docs/pseudo-reasoning.md), [formal methods](docs/pseudo-formal.md)
and [equality](docs/pseudo-equality.md) guides for accepted inputs and limits.
Request-supplied PCFG/FST generators are rule-driven and do not use Seed AI;
see [generation methods](docs/pseudo-generative-methods.md).

The local API defaults to an unauthenticated LAN bind; an optional Cloudflare
Tunnel API is separately opt-in and restricted to the unified executive (Tier 1; it does not expose the Tier 2/3 escalation paths — the shared Chimera memory it touches remains the cross-tier `ChimeraState` bus). In local
GGUF mode, a configured model is loaded only after a request reaches GGUF
inference; the desktop GUI can reuse an explicitly loaded runtime. See the
[API guide](docs/orion-synthexis-api.md) for routing, backend and binding details.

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

**No model weights are shipped** (project MIT license only);
weights are stored packed ternary/int8 + residuals, never
regenerated from seeds — Seed AI / seedification was removed
2026-12-25 (historical seedify notes:
[docs/seedify-your-own.md](docs/seedify-your-own.md)). Pseudo-AI benches: small-LLM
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
MLP experts is still in training research (single-best
priority, blend only on demonstrated need) — combined flagship
intelligence is not claimed in this release.

## KeimKern core (trainable procedural core, stored weights; common input, versioned output)

`src/keimkern.rs` is the evolved core: KEIMKRN6/7/8 checkpoints persist a
trainable common byte/event input encoder and versioned output behavior.
KEIMKRN6 v1/v2 checkpoints retain native-BPE generation; KEIMKRN7 v3 remains
limited to byte IDs observed as online targets; new KEIMKRN8 v4 scores all 256
byte IDs, including unseen bytes. V3/v4 buffer partial UTF-8 until a complete
valid scalar can be emitted. Unseen text is representable, not guaranteed
coherent. The dense BPE head and token IDs remain unchanged. Legacy BPE
supervised training remains supported.
Default hidden 128 / vocab 1024 (scaled checkpoint config: hidden 192 / vocab 2048, basis_k 3, rank 12, 582,436 B learned payload, 122,944 B state/agent, measured 45.5 tok/s at 4,696 KiB peak RSS on the build host), current bounded full Chimera stack (State Matrix, LIV, TTT-E2E Hidden
State, SuLoRA, ROSA, Gated DeltaNet, TITANS neural memory, RMA, JEPA;
heterogeneously scheduled) looped
inside the procedural core. Every projection is learned coefficients x stored packed-ternary
basis tiles + learned low-rank residual (Seed AI / seed regeneration was
removed 2026-12-25; full dense materialization of the KeimModel basis is a
documented remainder, not claimed done). Checkpoint = stored packed weights
+ BPE tokenizer + learned coefficients, with the versioned common input encoder in migrated v6
files (231,948 B learned payload + 19,296 B tokenizer at
vocab 1024; 57,408 B state per agent). Historical (pre-2026-12-25 seed era, removed): seedify import
(GGUF/Safetensors -> seeds + quantized coefficients), seedified-teacher
training, and seedify/distill/fit demos lived in the Procedural core tab;
that code was deleted with Seed AI / seedification on 2026-12-25 and is
not a current GUI feature. Teacher distillation from a KeimKern
checkpoint or teacher JSONL and the direct-fit middle path remain.
Dated notes: [docs/seedified-teacher.md](docs/seedified-teacher.md)
(historical), [docs/keimkern-core.md](docs/keimkern-core.md).
Measured held-out results,
dense-matched comparison, loop ablation, and distill/fit demos
(seedify demos are historical, pre-2026-12-25):
[docs/keimkern-core.md](docs/keimkern-core.md). Bounded procedural-task
evidence only — not general chat/coding capability, not zero RAM.

## Final product goal

The core model is intended to power the Studio's own in-app coding and research harness and is procedural/standalone by itself, with stored weights (Seed AI / seedification removed 2026-12-25; no weights ship in this release). The target day-to-day workflow is GUI-first/zero-CLI: in-app corpus and project ingestion; visual layer design; two-phase backbone training; verified Auto-Learn; durable skill snapshots; and an embedded harness runner.

**Chimera is the cooperating recurrence-layer stack inside the procedural core, not a separate model.** Its intended editable layers are:

- Project-defined State Matrix, inspired at a high level by Mamba 1/2/3 (not a Mamba model)
- LFM2-style LIV convolution
- TTT-E2E Hidden State, with RWKV-7 as inspiration only
- Subspace-LoRA (SuLoRA, top-r routed)
- 1-bit ROSA recurrence, with RWKV-8 as inspiration only
- Gated DeltaNet
- TITANS neural long-term memory (MAL default; MAG/MAC selectable)
- RMA (Recurrent Memory Array slot memory)
- JEPA causal latent-prediction layer (kept first-class Chimera component)

The active Chimera starter includes TITANS and RMA after Gated DeltaNet, then JEPA before the readout. TITANS is a real neural-memory layer (`src/titans.rs`): a SwiGLU associative MLP whose seeded ternary base carries a trainable low-rank residual, written online by surprise-gated momentum gradient descent (`S = eta*S - theta*grad`, forgetting `(1-alpha)`) with learned data-dependent eta/alpha/theta gates and persistent memory tokens; MAL is the default mode, MAG (gated local/memory combine; the paper's sliding-window-attention branch is substituted to keep Chimera attention-free) and MAC (memory-as-context) are selectable. Sequence training differentiates through the online write (meta-gradient to gates/projections/residual; only the write/skip gate decision is locally constant) — no straight-through identity. RMA (`src/rma.rs`) is a Recurrent Memory Array: a fixed slot array with learned keys, content-addressed read, gated least-used-biased write, and per-slot decay. JEPA is kept as a first-class Chimera component: each step predicts a hidden-width state from the previous predicted state and current layer input through a learned tanh MLP, trained by next-token BPTT plus an auxiliary latent-prediction loss against a stop-gradient EMA target predictor with a SIGReg anti-collapse penalty (EMA decay 0.99 in the staged trainer; core sequence training carries the same mechanism). This is the full JEPA mechanism at this model's scale, not a claim of canonical I-JEPA/LeJEPA pretraining or parity.

Shared Chimera synchronization is split in `src/chimera_state.rs`: `ChimeraState` (`KEIMBUS1`) is the recurrence/session bus, while `TierWeights` (`KEIMWGT1`) holds tier-specific stored weights. Tier 1 brain Titans, Tier 2 KeimModel core/trainer state, and Tier 3 external-GGUF prompt/response synchronization all persist through that bus (KEIMSES3 sessions; Lock Skill bundles); GGUF weights themselves gain no Chimera layers and are not modified.

The selectable State Matrix is a project-defined, matrix-valued recurrence inside Chimera, inspired at a high level by matrix/selective-state ideas from Mamba 1/2/3. It is not a Mamba model, does not claim equation or implementation parity, and uses no pretrained weights or external backend. See [the State Matrix design and implementation note](docs/state-matrix-design-proposal.md).

RWKV-7 and RWKV-8 are architectural inspirations, not selectable standalone RWKV layers. Gemma 4 12B is used only as multimodal architecture inspiration; its weights are not included or used.

GPU kernels (wgpu Vulkan/DX12/Metal, `gpu` feature default-on for non-Android, CPU fallback with `--no-default-features`) cover selected inference and active-trainer backward paths, plus prepared-gradient operations. Much of gradient production and assembly remains CPU-side; this is not end-to-end GPU training. The tested adapter is llvmpipe (`PHYSICAL_DEVICE_TYPE_CPU`), so parity checks are software-adapter evidence only. **No physical GPU or RTX 3070 validation is claimed.** See [docs/gpu-vram.md](docs/gpu-vram.md) and [docs/gpu-seedify.md](docs/gpu-seedify.md).

## What is implemented in this repository

This version is a bounded, clean-room research build with an editable recurrence architecture, a native desktop GUI, optional wgpu GPU kernels (software-adapter parity checked; physical hardware unvalidated, above), and an arm64 Android APK target (debug-signed validation build; see RELEASE-NOTES for artifact status). Fresh GUI sessions select this starter sequence:

**State Matrix → LIV convolution → TTT-E2E Hidden State → SuLoRA → ROSA recurrence → Gated DeltaNet → TITANS (MAL) → RMA → JEPA → seeded ternary readout**

SuLoRA is inserted after the third recurrence block, so later blocks consume its residual.

The current GUI includes a staged 70/15/15 corpus-training flow and a separate two-phase pretraining path with optional evolutionary seed search. Both paths can train the editable Chimera stack, including the project-defined State Matrix, LIV, TTT-E2E Hidden State, ROSA, Gated DeltaNet, TITANS, RMA, JEPA, and enabled adapters. The app also exposes editable architecture and seed settings, bounded CPU backpropagation/meta-learning experiments, local corpus phrase indexing, skill snapshots, and an Assistant area for project context and isolated checks. The **Lock Skill** action saves a durable, versioned Chimera snapshot bundle (trainer and/or live core checkpoint plus KEIMST5 session recurrence, `KEIMBUS1` ChimeraState, and `KEIMWGT1` TierWeights sidecars with a length+CRC manifest; legacy model-only snapshots still load). Auto-Learn is a guarded, seed-only experiment that may evaluate a candidate after eligible isolated checks; it is not a general model-training or code-repair loop.

The active model's readout basis is generated on demand from a deterministic counter-based PRNG seed. Its learned readout factors are compact, while recurrent, embedding, adapter, and optional media-projector tensors are still stored as learned `f32` values by default. Training Studio reports this payload split and compares the generated readout basis with dense-`f32` and packed-ternary equivalents; those figures are not total RAM or checkpoint-file size. The optional tanh-RNN exception is described below.

An opt-in experiment in staged training can also regenerate the **base input and recurrent matrices of tanh-RNN blocks** from layer-local PRNG seeds, while learning a low-rank residual. Dense tanh-RNN matrices remain the default. The experiment does not replace or remove any Chimera blocks (State Matrix, LIV, TTT-E2E Hidden State, ROSA, Gated DeltaNet) or adapters, and only applies when a tanh-RNN block is selected. Opting in also trains a same-seed, same-split dense control for an independent final-test comparison, adding a second warmup pass. Reports compare held-out next-character loss/accuracy and raw model payload; the payload counts readout/layer seeds plus learned `f32` values but excludes checkpoint/JSON metadata and runtime overhead. Small matrices or a larger residual rank can eliminate the persistent-payload savings. Compact training sequence forwards materialize their seeded base-plus-residual matrices once into a transient dense f32 cache for reuse across steps. Non-TTT evaluation passes also reuse one cache across fixed-model examples, avoiding repeated reconstruction without lowering the transient projection payload. Generation additionally builds one session-local cache and reuses it across generated tokens, avoiding both repeated per-sequence reconstruction and whole-model cloning on the standard non-TTT path. For an adapter-free stack made entirely of tanh-RNN layers, generation also advances each layer's recurrent state one token at a time while the bounded context grows; it falls back to full-window recomputation once the window slides. Other mixer blocks, adapters, multimodal conditioning, and TTT stay on the full per-context path. The incremental state stores one previous activation per layer plus the final readout vector, and is not included in the projection-cache byte estimate. These trade temporary working memory and one-time build cost for less reconstruction/recurrent work; this is not peak-RAM compression. A same-model CPU microbenchmark times cached compact inference and a dense materialization on fixed vocabulary-derived contexts, including bounded prompt adaptation; the two parameterizations can adapt differently. Eligible adapter-free all-tanh-RNN stacks also benchmark per-multiply PRNG reconstruction without a dense projection cache; this diagnostic is capped at eight passes and trades extra compute for lower transient projection memory. The `benchmark_tanh_rnn_projection_cache_budget` API compares a caller-selected full, partial, or on-demand cache budget with a full-cache reference on fixed contexts, reporting selected payload, cached-layer indices, budget-planning time, selected-cache materialization, full-reference construction, per-context CPU throughput, parity, and the planner's heuristic work estimate. When the timings show slower budgeted reuse, it estimates how many fixed contexts it takes the full cache to repay its extra setup cost after budget planning and selected-cache construction; this is a local diagnostic, not a generation-token forecast. The exported `estimate_tanh_rnn_projection_cache_budget` API previews the selected whole-layer subset and payload/work estimates without materializing weights or running inference. Training Studio exposes the same diagnostic with a 0–100% cache-payload slider and previews the selected strategy, whole-layer subset, payload, and heuristic work saved before the benchmark runs. A bounded five-point sweep (0%, 25%, 50%, 75%, 100%) is also available; it shares one full-cache reference across the points, and each point uses at most eight passes. Partial/on-demand single-budget runs are likewise capped at eight iterations. This remains a local diagnostic, not a peak-RAM measurement. The public opt-in `generate_text_with_on_demand_tanh_rnn_projections` API exposes the same no-cache strategy for generation, caps output at 512 characters, and rebuilds state from the current window after context slides. `predict_next_token_with_on_demand_tanh_rnn_projections` applies the no-dense-cache path to a single BPE prediction; both no-cache APIs require compact, adapter-free all-tanh-RNN checkpoints without TTT. `generate_text_with_tanh_rnn_projection_cache_budget` selects full caching, whole-layer partial caching, or per-multiply reconstruction from a caller-specified dense-f32 projection-cache payload budget; `predict_next_token_with_tanh_rnn_projection_cache_budget` applies the same policy to one BPE prediction. The bounded `predict_next_tokens_with_tanh_rnn_projection_cache_budget` variant shares one plan and selected cache across up to 64 BPE prompts; it reuses setup without lowering the transient cache payload or implying faster generation. These APIs report the selected path, retained projection payload, cached layer count and zero-based indices, plus total and estimated-avoided reconstruction work units per recurrent step. The work-unit score is a heuristic—not FLOPs or measured latency—and the avoided estimate excludes one-time cache construction. Partial caching uses an exhaustive whole-layer subset search to maximize it (dense projection scalar count times (residual rank + 1)) under the budget instead of favoring lower-index layers. This payload-only budget excludes activations, allocator, and other runtime memory, so it is not a peak-RAM cap; if generation reconstructs any layers on demand, the 512-character safety limit applies. Reports separate recurrent-state/cache payloads, cache-build time (outside timed batches), and probability parity. The library API and a separate Training Studio button benchmark full recomputation versus incremental state reuse for eligible all-tanh-RNN stacks (dense or compact, without adapters), reporting probability parity, recurrent-state and projection-cache payloads, and compact-cache build time; the synthetic prefixes stop before context sliding. These are local engineering diagnostics, not held-out throughput, target-device performance, or capability evidence. Checkpoint schema v34 stores this mode, integrated BPE metadata, active JEPA predictor + EMA tensors, and TITANS/RMA layer config, parameters, and online state; schemas v1–v33 remain loadable. This is a storage/compute trade-off test, not evidence of improved model capability or zero-RAM operation.

The Assistant's project runner supports bounded isolated Rust checks, Cargo tests, Clippy, TypeScript checks, and browser QA for an existing local HTML entrypoint. It runs checks against a disposable project copy and does not silently apply patches to the selected project. Browser QA is limited to already-built local pages and has no external network access. The exact execution bounds, evidence requirements, and failure behavior are in [`docs/sandbox-runner.md`](docs/sandbox-runner.md).

The Android app uses the system Storage Access Framework pickers and copies selected documents into app-private storage so the existing path-based data flows can use them; manifest export writes through the selected document provider. The Android project runner and `ffmpeg`/`ffprobe`-dependent paired-media training are unavailable in this build. The APK is debug-signed, not production-signed, and has not been exercised on an attached Android device or emulator. See [`docs/android-saf-build.md`](docs/android-saf-build.md) for package checks, import limits, build requirements, and platform boundaries.

The persistent local corpus index records bounded 2-, 3-, and 4-token phrases and returns source locations and snippets. A compact, corpus-derived Random Indexing lexicon can expand query phrases to a small set of co-occurrence neighbors; exact matches rank first, and expanded hits are labeled separately. This is lightweight local semantic retrieval, not pretrained embeddings, broad synonym knowledge, or general language understanding. The lexicon is capped at 8,192 terms and 6 MiB. The selected source files remain in place; the index is written to a chosen destination.

## What this release does not claim

The project has not completed the canonical/full Chimera architecture. Several components deliberately implement bounded, project-defined reference equations rather than every feature of their inspiration papers. In particular:

- State Matrix is a bounded, project-defined matrix-valued recurrence. Its equations are original to this project, and it is inspired at a high level by Mamba 1/2/3 ideas; it is not a Mamba model and does not claim equation or implementation parity.
- LIV is a small causal convolution mixer, not the full LFM2 hybrid decoder, schedule, or streaming system.
- The TTT-E2E-inspired Hidden State layer performs a trainable rank-one prediction-error state update. It is **not** canonical TTT-E2E's gradient step on selected model weights, and it does not maintain a persistent streaming cache.
- The bounded ROSA-inspired layer has strict sequence/channel limits and is not a full RWKV-8 layer or a canonical reproduction of every ROSA variant.
- JEPA is a kept first-class Chimera component (causal tanh-MLP latent predictor + stop-gradient EMA target + SIGReg auxiliary in training), but at tiny-model scale; it is not canonical I-JEPA/LeJEPA pretraining and claims no parity. The JEPA auxiliary term is not yet in the support/query meta-gradient path.
- TITANS implements the neural-memory mechanism (associative MLP, surprise-gated momentum write, forgetting, persistent tokens, MAL/MAG/MAC) at bounded width; MAG substitutes a gated local branch for the paper's sliding-window attention to keep Chimera attention-free. No Titans paper parity is claimed.
- RMA is a project-defined Recurrent Memory Array (fixed slot array, content-addressed read/write); addressing is over the fixed slots, not a sequence KV cache.
- Gated DeltaNet uses the bounded project's scalar gates and tanh projections; it omits several elements of the published full block.
- SuLoRA's shared seeded basis and vector-valued experts are project simplifications, not a canonical paper reproduction.

The staged support/query trainer updates a broad set of continuous parameters in the implemented stack, including recurrence and enabled adapter parameters, but remains a bounded project-defined method—not the complete canonical TTT-E2E recipe or the full final-model meta-learning goal. Discrete seeds and hard route identities are not differentiated.

This is not evidence of semantic coding ability or production-quality code generation. The local index's corpus-derived Random Indexing expansion is a small, domain-local retrieval aid—not robust semantic retrieval—and the verified Auto-Learn path varies one seed bit rather than learning semantic fixes from code or QA transcripts. No performance, zero-RAM, or zero-VRAM claim is made. No external model weights ship (Seed AI / seedification removed 2026-12-25; historical notes above). Streaming generation exists in the core inference panel/API (SSE). GPU parity checks ran on llvmpipe software; physical GPU performance, parity and RTX 3070 operation remain unvalidated.

The next standalone milestones are greater model capacity and held-out coding/conversation evaluation; no pretrained weights ship in this release. The bounded BPE tokenizer has from-scratch recurrent training, token-aware prediction/generation, continuation, and checkpoint schema v34 (core checkpoints KEIMKRN9; session state KEIMST5; KEIMKRN2–8 and KEIMST1–4 remain loadable). Fresh raw-corpus or supervised runs can opt into seed-regenerated tanh-RNN base projections with learned low-rank residuals; dense projections remain the default, and continuation preserves the loaded representation. Training Studio reports raw projection-payload estimates (high residual ranks can erase the savings) but does not claim lower total RAM, better quality, or demonstrated coding/chat ability from this trade-off. The tokenizer preserves case and punctuation, learns merges from training data only, and supports up to 128-token context. The Training Studio exposes raw-corpus BPE next-token training/continuation, supervised JSONL BPE training/continuation, and a bounded free-generation diagnostic on the selected JSONL's chronological test tail (up to 32 turns, with visible samples and trimmed exact/whitespace-token-overlap metrics; compact non-TTT runs reuse one transient projection cache across sampled responses; test-data provenance still requires manual verification). JSONL accepts prompt/response pairs or system/user/assistant messages; only assistant response tokens contribute to loss, conversations stay within chronological 70/15/15 splits, and exact duplicate prompts are rejected. The path is bounded to a 1 MiB file and 10–512 conversation records; these next-token measurements are not held-out capability results. Public library APIs include `TokenTrainingConfig`, `TokenTrainingReport`, `SupervisedTokenTrainingReport`, `train_tokenized_corpus_file_cancellable`, `continue_tokenized_training_from_model_cancellable`, `train_tokenized_corpus_file_with_projection_mode_cancellable`, `train_supervised_token_jsonl_cancellable`, `train_supervised_token_jsonl_with_projection_mode_cancellable`, `continue_supervised_token_jsonl_from_model_cancellable`, `evaluate_supervised_token_generation_on_test_tail`, `SupervisedTokenGenerationEvaluationCase`, `SupervisedTokenGenerationEvaluationReport`, `TanhRnnProjectionMode`, `SeedWeightStorageProfile`, `benchmark_seeded_tanh_rnn_projection_inference`, `TanhRnnProjectionInferenceBenchmark`, `benchmark_tanh_rnn_projection_cache_budget`, `TanhRnnProjectionCacheBudgetBenchmark`, `benchmark_tanh_rnn_projection_cache_budget_sweep`, `TanhRnnProjectionCacheBudgetSweep`, `TanhRnnProjectionCacheBudgetSweepPoint`, `estimate_tanh_rnn_projection_cache_budget`, `TanhRnnProjectionCacheBudgetEstimate`, `TanhRnnProjectionRegenerationBenchmark`, `TanhRnnProjectionBudgetedGeneration`, `TanhRnnProjectionBudgetedPrediction`, `TanhRnnProjectionGenerationStrategy`, `benchmark_incremental_tanh_rnn_generation`, `IncrementalTanhRnnGenerationBenchmark`, `predict_next_token`, `predict_next_token_with_on_demand_tanh_rnn_projections`, `predict_next_token_with_tanh_rnn_projection_cache_budget`, `predict_next_tokens_with_tanh_rnn_projection_cache_budget`, `generate_text_with_on_demand_tanh_rnn_projections`, `generate_text_with_tanh_rnn_projection_cache_budget`, and shared save/load/generation. The small BPE model is still not a demonstrated coding or conversational model. See the [standalone capability roadmap](docs/standalone-capability-roadmap.md) and [supervised JSONL format and limits](docs/supervised-jsonl.md).

## Current implementation details

### Chimera starter

The current editable starter is **State Matrix → LIV convolution → TTT-E2E Hidden State → SuLoRA → ROSA recurrence → Gated DeltaNet → TITANS (MAL) → RMA → JEPA → seeded ternary readout**. RWKV-7 and RWKV-8 are architectural inspirations only, not selectable standalone layers. See [the component research notes](docs/chimera-component-research.md) for implemented scope and limitations.

This is the full bounded Chimera stack inside the procedural core — every component above is implemented, wired, and trainable — not a separate model; bounded project-defined equations still do not claim canonical paper parity.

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

The Assistant tab runs Cargo check, Cargo tests, Cargo Clippy, TypeScript checks, and Playwright-controlled Chromium QA for an existing local `.html`/`.htm` entrypoint, all against bounded disposable copies. Browser QA can include existing root `dist/` or `build/` output, captures bounded console/runtime/request failures, and does not build or modify the live project. Generated diffs, when selected, are applied only to the temporary copy; applying a patch to the selected project remains a separate, explicit confirmation. A successful fingerprinted compiler or browser result can queue a seed-only Auto-Learn candidate after more than 10 seconds without UI input. The candidate is evaluated against a separately selected held-out regression corpus (up to 512 examples) and adopted only when both loss and next-character accuracy pass the no-regression guard. Adoption is in-memory and session-rollbackable; use the existing **Lock Skill** action for a durable Chimera snapshot bundle. The core model remains standalone/procedural; GPU kernels are optional acceleration with llvmpipe software-adapter checks, not physical-device validation. See the [sandbox runner guide](docs/sandbox-runner.md) for exact limits, evidence freshness, corpus-overlap caveats, rollback behavior, and unsupported features.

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

These commands are for building and validating the application, not for the intended GUI-first training workflow. See [`docs/release-notes-v0.3.20.md`](docs/release-notes-v0.3.20.md) for the current v0.3.20 release notes ([`RELEASE-NOTES.md`](RELEASE-NOTES.md) is the historical v0.3.11 notes) and [`docs/release-workflow.md`](docs/release-workflow.md) for release details; the v0.3.0 package notes below are historical.

## Community knowledge contributions

Aggregate contribution diagnostics are on by default and stay local unless explicitly exported. Knowledge sharing is a separate, opt-in-per-record path: inspect exact verified-memory entries, add provenance/evidence/caveats, select records, and export a local pack before any manual user-submitted pull request. Nothing is uploaded by the app. See [`docs/community-contribution-prs.md`](docs/community-contribution-prs.md) for the workflow and coding-agent guidance.

Accepted community-pack PRs use a separate merged-main feed: clients poll a pinned repository `main` commit by default and automatically import packs that pass schema, bounds, and declared verifier-attestation checks. This feed needs no signed release catalog or per-pack install action; sync can be disabled in the app, and the documented environment opt-out is available for unattended setups. Maintainer review and merge are the semantic approval boundary—the importer validates the pack's declared attestation but does not rerun the original answer verifier. Records are retrieved locally by exact question; this does not train model weights.

Separately, signed, maintainer-curated Pseudo-AI knowledge packs can be checked through the OTA updater, individually opted into, downloaded to a staging folder, and installed only after a separate user action. The installed records live in a community-knowledge store distinct from private generation memory and the contribution review/export queue; provenance is retained, inactive entries stay inactive, and installed packs can be removed locally. This signed OTA flow is pack distribution, not an app upload or model-training pipeline. The updater also stages curated Chimera checkpoints separately; it does not silently replace an active checkpoint.

Neither merged-main polling nor signed OTA downloads upload raw chats, private memory snapshots, local checkpoints, or review-queue data. Signed OTA downloads are maintainer-published release assets, not uploads of user data.

## Historical package notes (v0.3.0)

Historical (pre-2026-12-25 seed era): seeded AI files, sources, and
seeded-model licenses were held back (project MIT only) —
[seedify your own](docs/seedify-your-own.md). Four v0.3.0 package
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

## Craft Anything (implemented locally, unreleased)

Craft Anything (upstream `storytold/craft-anything` `fa670de`,
v0.8.0, MIT OR Apache-2.0; 320 MCP tools) is integrated as a
clean-room build harness surface of Orion-Synthexis — not a model,
and no upstream code or model weights are bundled. The sidecar is
user-installed (`craft-anything-cli`, discovered via
`$KEIMKERN_CRAFT_ANYTHING_BIN`, then bundled-adjacent beside the
Studio executable, then `PATH`) and driven through
`GET`/`POST /v1/orion-synthexis/craft-anything` and the
`craft_anything` tool, with `tier: "craft-anything"` attribution.
Rebuilds run Study → Build → Check → Ready, Clean room by default
(Deep requires `"mode": "deep"` plus `"deep_acknowledged": true`);
mutating actions
(`rebuild_start`, `job_cancel`, `job_answer`, `configure_backend`,
`mcp_call`, `engine_download`, `engine_scaffold`) require explicit
`confirm: true` in `args`. Rebuilds can target an engine
(`"engine": "unity" | "unreal" | "godot" | "rust" | "spark"`, GUI
dropdown included); the selection briefs Craft on that engine's
project format, scripting and check step. STANBEYOND Spark v0.1.2 is
discovered via `$KEIMKERN_SPARK_BIN`, the KeimKern engine store, or
`PATH`, and can be downloaded from its pinned GitHub release only via
the explicit confirm-gated `engine_download` action (checksum-verified
or SHA-256-recorded, atomic, never auto-installed or auto-run; Linux
prefers the portable AppImage, the `.deb`/APK are listed but never
installed, no macOS target); `engine_scaffold` writes a minimal Spark
project (project/scene JSON, Lua + STANBEYOND Basic, MCP guidance). The routes
inherit the private API's bearer-token auth and limits and are
absent from the public profile; no shell invocation, no autonomous
publishing, no secrets handed to the sidecar, and Android reports
the integration unavailable. Real-sidecar/agent/hardware runs are
still untested, and nothing is pushed or released yet. Guide:
[docs/craft-anything.md](docs/craft-anything.md); implementation
record: [docs/craft-anything-plan.md](docs/craft-anything-plan.md).

- Clustering (v0.3.10): general universal device pool (ADB/USB-NCM/mDNS/WireGuard/LAN), capability probe (RAM/VRAM/bandwidth/ISA), tensor-split/MoE allocator, weak-node specialists, hot-swap hysteresis/checkpoint, pool tiers, Q4 KV, swap/RAM-Boost guard, pre-cache planning; exact profiles for Stanley's fleet (N4000 HP Stream + Phaser 360, i9+RTX 3070, OptiPlex 3010 i3-3220 MoE vault, Duet 5, Pixel 7 Pro, moto g stylus 2025, Nord N200, Tab A7 Lite, Honor P20 Lite) plus generic unknown-device profile — see [docs/clustering.md](docs/clustering.md). Simulated-fleet tested; real-node RPC execution needs hardware proof.
- Bug-hunt hardening (v0.3.10): cluster fuzz/backtracking/NaN/checkpoint guards, unicode/recursion panic fixes, prompt `file:` local-read removal, API bind-token/CORS/Host/worker/session limits, isolated public-profile brain, context-keyed exact cache, training/video/corpus caps, attachment routing.

## Code-in-3D

3D assets without fal.ai: a model writes scene code and KeimKern
interprets it in a deterministic Rust sandbox, validates the mesh
(bounds/faces/materials/manifold), and exports GLB/OBJ/STL with
provenance/credits. Providers: local GGUF, Tier 1 Pseudo-AI
templates, Tier 2 No-Auth/BYOK, or any OpenAI-compatible endpoint
(`auto` prefers a real code writer, Pseudo templates as fallback).
Languages: `keim-scene` DSL (default), Three.js, Babylon, OpenSCAD,
CadQuery, Blender Python, STANBEYOND Spark Lua/Basic, and glTF
(embedded buffers only) — all bounded subset interpreters, never
arbitrary code execution; optional allowlisted OpenSCAD/Blender
external adapters are confirm-gated and never auto-run. **fal.ai is
optional legacy only: never required, never the default, never
auto-selected, and explicit selection makes no call.** Surface:
`GET`/`POST /v1/orion-synthexis/code3d`, the `code3d` tool, a
core-lab GUI panel, and a Craft Anything brief (`code3d: true` on
`rebuild_start`). Honest caveat: primitive composition with clean
topology and exact dimensions, not diffusion image-to-3D
(Tripo/fal) quality for organic/textured reconstruction. Guide:
[docs/code-in-3d.md](docs/code-in-3d.md).

## Frontier-gap round (2026-12-25, local)

Reasoning-core training at scale (terms-guarded distillation, RTX 3070
scripts), benchmark error-taxonomy tooling (fixtures only — **no
benchmark run; protocol: pre-memory preset OFF, post-memory preset
9B, only when Stanley orders it**), knowledge coverage, long-document
hierarchical memory, repo-level coding agent loop, multimodal tiny
encoders, latency engineering, and a Weight-Space Editor/Maximizer
covering every Chimera memory branch with gate/rollback. Details and
measured evidence: [docs/frontier-gap.md](docs/frontier-gap.md).

## Code verification (Phase 2, 2026-12-26, local)

All practical code-verification mechanisms run in the executive's
verification stage (like the calculator stage, not a callable tool): `finalize_answer` checks fenced code blocks in every
draft with a bounded budget, and `crate::code_verify::verify_code`
runs full budgets. 12 mechanisms (static/lint, type/shape, generated
unit tests, property testing with shrinking, fuzzing, differential,
mutation, contracts, bounded symbolic solving, taint/security,
complexity profiling, coverage + regression canary + replay proof)
plus dependency/license audit, across 18 language adapters.
Python/JavaScript are executed in an isolated subprocess (TypeScript
only after trivially-safe type stripping); every other language is
static + contract + symbolic only, and labels are fail-closed
(`verified-by-execution` / `static-checked` / `UNVERIFIED`).
Disable with `KEIMKERN_CODE_VERIFICATION=off`. Details, coverage
matrix, and bounds: [docs/code-verification.md](docs/code-verification.md).
