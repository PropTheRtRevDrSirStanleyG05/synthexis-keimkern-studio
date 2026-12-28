# Synthexis KeimKern Studio — release notes

## v0.3.22 validation candidate — small-model workflows and FIM

Adds Harness-integrated repository and project workflow tools: project-scoped contracts and verification, memory and fresh-subtask packets, deterministic scaffolding, opt-in post-edit checks, optional toolchain/MCP setup, FIM editing with explicit apply, and bounded reverse-engineering/rebuild labs. Includes the Android SAF picker fix for FIM source files. This local validation candidate makes no production-readiness or model-parity claim; see [the v0.3.22 notes](docs/release-notes-v0.3.22.md).

## v0.3.21 validation candidate — Craft Anything host migration

Integrates the Craft Anything Harness as the native studio host, removes Seed AI/Seedify functionality and obsolete artifacts, and retains Pseudo-AI, Chimera, Orion-Synthexis API, universal code-based 3D, Spark, and optional GGUF. This validation candidate is not a production-readiness or model-parity claim; see [the v0.3.21 notes](docs/release-notes-v0.3.21.md).

## v0.3.11 validation candidate — bounded reasoning work

Adds premise-support explanations and single-fact counterfactual checks; bounded symbolic traces for rule applications, derived facts, and answer support; HDC variable binding/unbinding and orthogonal updates; and supported-question decomposition with bounded re-query/scoring and abstention when evidence is unresolved. These are bounded procedural mechanisms, not neural activation interpretability. The recurrent-core feasibility study is not included. Validation-only; no production-readiness or model-parity claim.

## v0.3.10 validation release — clustering, fleet profiles, bug-hunt hardening

General clustering logic with universal device support: discovery registry
(ADB forwarding / USB NCM / mDNS / WireGuard / LAN), capability probe
(RAM/VRAM/bandwidth/ISA kernel-path selection), tensor-split allocator
weighted by RAM/bandwidth/benchmark/ISA with MoE-aware placement and
weak-node specialist roles, hot-swap at turn boundary with hysteresis and
checksummed checkpoint/restore, pool tiers, Q4 KV default, no-swap /
RAM-Boost guard (virtual RAM never counted usable), and pre-cache planning.
Exact hardware profiles for Stanley's fleet — HP Stream N4000, Lenovo
Phaser 360, i9-9900K + RTX 3070, Dell OptiPlex 3010 (i3-3220, MoE vault),
Lenovo Duet 5, Pixel 7 Pro, moto g stylus 2025, OnePlus Nord N200,
Samsung Tab A7 Lite, Honor P20 Lite — plus a generic profile for unknown
devices from probe data alone. Cluster tests 17/17 simulated fleet;
distributed shard RPC execution still needs real-hardware proof.

App-wide bug hunt fixes: allocator NaN/backtracking/fragmentation,
checkpoint corruption fuzz, duplicate/overflow guards, cached local probe,
unicode panic fixes (brain denoising/coreference), arithmetic/boolean
recursion caps, arbitrary local-file read via prompt `file:` removed,
verifier whole-token containment, non-finite answer guards, API hardening
(max_tokens cap, non-loopback bind requires token, CORS/Host validation,
bounded workers, request/session limits), isolated public-profile brain,
context-keyed exact cache, training single-job/thread caps, video/corpus
memory caps, attachments honored by Pseudo-AI, GUI per-frame clone removal.
Targeted suites 219/219; cargo check --all-targets exit 0.
Validation-only, not production-ready. Windows unsigned; Android
debug-signed arm64 APK (release/stripped), not store-ready. Corpus data are not included.

## v0.3.9 validation release — Pseudo-AI brain, sweep, multimodal, benchmarks

Central Executive Brain (CfC+DEQ bottleneck on every Pseudo-AI answer,
Titans/ESN-RLS/hypernetwork/RSI/MCTS/skill-graph/MAP-Elites), exhaustive
low-compute Pseudo-AI sweep (100+ mechanisms), grounded long-form/opinion/
creative/multi-hop/codegen, Pseudo-AI multimodal (OCR-lite, image/audio/
video analysis, document/table/chart QA), chatbar attachments, and
CPU+GPU dispatch for Pseudo-AI + Chimera dense ops (llvmpipe parity only;
no physical-GPU claim). Public benchmarks, Pseudo-AI tier only, 46 suites /
19,221 questions, no benchmark training: 49 (0.25%) first run → 7,068
(36.8%) structured-format fixes → 7,134 (37.1%) KB/math/code boost →
7,604 (39.6%, 94.1% answered) Simple Wikipedia corpus retrieval (corpus
built locally, not shipped in repo/release) + ensemble/calibration.
Math/code/LAMBADA remain weak Pseudo-only; no frontier-parity claim.
Validation-only, not production-ready. Windows unsigned; Android
debug-signed arm64 APK, not store-ready. Corpus data are not included.

## v0.3.8 validation release — integrated Pseudo-AI conditioning

Routes the supported API, generic cascade, desktop fallback, pseudo-tool text,
and offline evaluation prose through the shared CfC+DEQ response conditioner.
Adds bounded, configurable DEQ steps, mechanism-aware specialist modulation,
and bounded in-loop TTT, ontology, CSP, equality, formal, Bayesian, abstract,
IR/CEGIS/ATN, and foundations-solver hints. Keeps Forward-Forward influence
behind verifier-gated positive and negative updates and preserves structured
outputs using conservative heuristics. Tier 2 memory/runtime and compatibility
work is also included. These changes are prototypes: they do not establish
natural-tone quality, semantic gains, or full Tier acceptance. The release is
validation-only, not production-ready. Windows is unsigned; Android is a
debug-signed arm64 APK and is not store-ready.

## v0.3.7 validation release — studio-style chat workspace

Refines the Assistant into a local-LLM studio layout with a persistent workspace
rail, a searchable secondary conversation sidebar, a visible backend selector,
and a fixed composer. The app opens into Ask mode, restores the latest saved
chat, and offers a clearly bounded quick-local mode before a generative model
is configured. Chat deletion now asks for confirmation. These are validation
packages, not production-ready builds; the Windows executable is unsigned and
the Android APK is debug-signed and not store-ready.

## v0.3.6 validation release — Assistant UI and saved conversations

Refreshes the main Assistant chat experience with a locally saved conversation
sidebar, selectable and deletable sessions, restored multi-turn transcripts,
and bounded recent-turn context for follow-up prompts. Keeps advanced model,
project, attachment, review, and testing controls available in collapsible
sections. These packages are validation builds, not production-ready releases.
The Windows executable is unsigned; the Android APK is debug-signed and not
store-ready.

## v0.3.5 validation release — loader hardening and usability

Hardens model and tensor loading against malformed dimensions, overflowing
byte counts, out-of-file tensor ranges, oversized checkpoint allocations, and
non-finite checkpoint parameters. Replaces an invalid raw-vector reinterpret
cast in BitNet F16 handling, fixes the Python 3.11 eval-task generator syntax,
and changes the local API default to loopback. The desktop UI receives a
consistent dark theme, fixed navigation, clearer prototype/safety messaging,
and a masked API-token field.

The release workflow builds Linux x86_64 `.deb` and AppImage packages, an
unsigned Windows x86_64 `.exe`, and an arm64 Android debug-signed APK. These
remain validation artifacts: the Android APK is not store-ready; platform
installation and device validation are still required before production claims.

## v0.3.4 validation release — reliability fixes

This patch release hardens delta parsing against malformed lengths and
arithmetic overflow, fixes percent-decoding of non-ASCII file URLs, and rejects
unsupported loopback HTTP update URLs. Corpus folder ingestion is deterministic
under its entry cap and reports truncation only when input was actually
omitted. Media duration checks account for the longest reported stream, exact
community-question retrieval handles whitespace before trailing punctuation,
and update preferences use atomic replacement with valid XDG data-directory
handling.

Release artifacts are validation builds: the Windows executable is unsigned
and the Android APK is debug-signed, not store-ready. Remaining production
readiness gates are listed in [`docs/release-workflow.md`](docs/release-workflow.md).

## v0.3.3 release — merged-PR community knowledge
The public service and desktop client can import community packs directly from
the repository's merged `main` tree without a separately signed OTA catalog.
The public service polls every six hours by default (`KEIMKERN_AUTO_IMPORT_COMMUNITY_PACKS=0`
disables it). The client offers automatic sync by default in **Library updates**, with a clear
device-level opt-out and individual pack removal. It checks when the panel is
first opened and every six hours while that panel remains open. Both paths pin each poll
to one GitHub commit, enforce bounded pack/schema checks, and activate only
records with a valid `local_verifier_passed` attestation. Importers validate
the attestation fields but do not rerun the original verifier; maintainers
approve content by reviewing and merging the PR. Removing a merged pack retracts it on the
next successful sync. The desktop app writes the separate local community store,
and a running local Pseudo-AI API refreshes that store before answering. This is
exact-question retrieval, not model-weight training; no chats, local models, or
private checkpoints are uploaded. Pack paths that escape the selected data root
are rejected. The unsigned Windows GNU EXE imports `libstdc++-6.dll`; its ZIP
bundles that runtime, `libgcc_s_seh-1.dll`, and their license notices. The EXE
asset alone is not self-contained. Android setup now wraps the NDK clang scripts
by their real paths and provides target-prefixed `llvm-ar` for native builds.
Signed catalogs remain required for release assets and checkpoint downloads. See
[`docs/community-contribution-prs.md`](docs/community-contribution-prs.md).

## v0.3.2 release notes

This patch release fixes the Windows GNU/MinGW llama.cpp build. CPU GGUF
inference remains enabled; only the optional thread power-throttling
optimization is omitted from the affected C translation unit, while C++
dependencies retain the Windows 10 API level.

The Windows GNU release also explicitly links the bundled `ggml`, `ggml-cpu`,
and `ggml-base` archives, whose filenames are skipped by the dependency's
MinGW library scan.
It statically links the MinGW C++ runtime so the executable does not require
the separate `libstdc++-6.dll` at runtime.

## v0.3.2 package notes

The Linux x86_64 binary and its `.tar.gz`, `.deb`, and AppImage packages require
glibc 2.39; compatibility with earlier glibc versions is not established. The
Windows GNU x86_64 executable is cross-built and unsigned, and has not been run
on Windows. The arm64 Android APK targets SDK 34 (minimum SDK 23), is
debug-signed, is not store-ready, and has not been tested on a device or
emulator. These are validation packages, not production-ready artifacts; the
signed OTA catalog gate and remaining production-readiness checks are
incomplete.

## v0.3.1 release notes

This maintenance release corrects release packaging and OTA signing behavior.
Package versions are derived from and checked against the release tag. The
Linux `.deb` and AppImage, standalone Windows `.exe`, and arm64 debug-signed
Android APK are verified before publication, and a SHA-256 manifest is
attached. The Windows executable is unsigned; the Android APK is not
store-ready and has not been tested on a device. With an empty
`ota-assets/assets.json`, OTA signing is skipped and no
catalog is published; when curated OTA assets are present, a valid public trust
key and matching private signing seed remain required. No OTA signing key was
generated or changed for this release. The application remains a validation
build rather than a production-ready package.

This release also adds bounded, training-free Pseudo-AI generation with
weighted probabilistic context-free grammars and finite-state transducers.
Both use explicit user-supplied rules, bounded search, and repeatable
pseudorandom sampling controlled by a fixed RNG seed (`rng_seed` / `--rng-seed`).
They require no neural weights and do not execute generated code. See
[`docs/pseudo-generative-methods.md`](docs/pseudo-generative-methods.md).

## v0.3.0 package and validation record

**Pseudo-AI pulls the weight in this release.** Orion-Synthexis is a hybrid
Pseudo-AI/Real-AI engine: deterministic pseudo-AI tiers (symbolic,
conversational, coding, adaptive tool-calling/MCP, extractive web summaries,
classical ML/media, planners, expert systems, FM-index/Random Indexing/
e-graph/CEGIS/ATN/AIML/case-based/experience-cache IR round, Gate1/2/3 confidence cascade, symbolic round 2 HDC-JEPA/non-neural-TTT/MegaHAL/ontology/reservoir) answer first in kilobytes with tier attribution; Craft Anything is plan-only at that historical checkpoint: docs/craft-anything-plan.md. Bench caveats: authored suites with held-out
guards; parity is the exact-answer/template slice, not overall LLM parity.

## Current architecture

**Chimera is the cooperating recurrence-layer stack inside the KeimKern procedural core, not a separate model.** The editable starter combines a project-defined, matrix-valued State Matrix; LFM2-style LIV convolution; TTT-E2E-inspired Hidden State; Subspace-LoRA (SuLoRA); 1-bit ROSA recurrence; and Gated DeltaNet, followed by a seeded ternary readout.

The State Matrix is a project-defined recurrence inspired at a high level by matrix/selective-state ideas from Mamba 1/2/3. It is not a Mamba model, has its own project-defined equations and implementation, and makes no parity claim. No third-party model weights or sources are included. RWKV-7/8 and Gemma 4 12B are architectural inspirations only; no standalone RWKV layer or Gemma weights are included.

The prototype does not claim canonical reproduction of its component inspiration papers. Its corpus index is exact phrase lookup, not semantic retrieval; Optional wgpu GPU kernels are included behind the default-on `gpu` feature with CPU fallback. Adapter parity was exercised on llvmpipe (`PHYSICAL_DEVICE_TYPE_CPU`); no physical GPU or RTX 3070 validation is claimed. Active backpropagation and gradient production remain CPU-side; selected prepared-gradient operations can dispatch to wgpu. See `docs/gpu-vram.md`.

## v0.3.0 package artifacts (historical; 2026-12-14)

Four v0.3.0 package files were published as validation builds, not
production-ready packages. At that checkpoint the public v0.2.0 release
remained unchanged. The files are release assets and are excluded from the
source payload.

The verified package hashes are attached to the public release as
`SHA256SUMS-v0.3.0.txt`; the local manifest is
`dist/SHA256SUMS-v0.3.0.txt`.

### Linux x86_64

- `dist/synthexis-keimkern-studio_0.3.0_amd64.deb`
- `dist/Synthexis-KeimKern-Studio-0.3.0-x86_64.AppImage`

Both Linux artifacts require glibc 2.39; compatibility on earlier glibc
systems has not been established.

### Windows x86_64

- `dist/Synthexis-KeimKern-Studio-0.3.0-windows-x86_64.exe` — cross-built and
  unsigned; it has not been run on a Windows host. This local build disables
  the optional llama.cpp GGUF inference backend because the MinGW headers on
  the build host lack `THREAD_POWER_THROTTLING_STATE`.

### Android arm64-v8a

- `dist/Synthexis-KeimKern-Studio-0.3.0-android-arm64-debug.apk` — debug-signed,
  not production/store-ready, and not run on a device or emulator. Target
  metadata: `com.synthexis.keimkernstudio`, minimum SDK 23, target SDK 34.

At the v0.3.0 checkpoint, `ota-assets/assets.json` was empty and release
signing keys were unconfigured. That release was validation-only, and its
signed OTA catalog end-to-end gate remained incomplete.

## Historical validation (2026-12-12)

Integration pass (2026-12-12): `cargo check --all-targets` exit 0
(GUI included) and `cargo test --lib` **628 passed / 0 failed**
(docs/integration-pass-2026-12-12.md). Pseudo-AI benches (authored
in-repo suites with held-out guards, exact-answer/template slice):
small-LLM parity 48/48, medium slice 62/62, conversational 44/44,
coding 40/40, MCP routing 9/9 held-out, natural intent 41/41,
IR-round tests 11/11 in-module (22/22 runs incl. cascade path-include).
Eval harness real predictor: 0.333 exact-match on 60 held-out tasks
(arithmetic 15/15 rules; recall/tool 0/15 core; code_patch 1/15 by
execution). GPU checks used a software adapter; physical-device parity,
performance, training speedup, memory use, and RTX 3070 operation remain
unvalidated. Conductor mixing is paused research (checkpoint
preserved); combined flagship intelligence is not claimed.

## Earlier v0.3.0 preparation snapshot (2026-12-12; historical)

At that earlier checkpoint, the full validation run and default build had not
yet been recorded. API smoke evidence consisted of the 16-token and optimized
256-token runs, neither of which reached EOG; the missing-path regression tested
lazy-load routing, not successful inference. These are historical results, not
the current release status. The API guide retains their details.

## v0.3.0 release-preparation snapshot (2026-12-14; historical)

- Offline validation passes: `cargo check --offline --examples`,
  `cargo test --offline --no-fail-fast` (**1,099 passed, 0 failed, 1 ignored**),
  and `cargo build --offline`.
- The latest Qwen3.5-0.8B Q4_K_M API smoke used a 1,024-token cap and finished
  naturally (`finish_reason=stop`): 700 completion tokens, one EOG token
  stepped, and `inference_verified=true`. Startup health reported GGUF unloaded;
  Pseudo-AI tried and declined; the router loaded GGUF on demand for inference.
  Runtime was about 7 minutes 30 seconds. This meets the structural EOG gate for
  this exact artifact only; it does not establish broader model-family support
  or semantic alignment. The earlier 16-token and optimized 256-token smokes did
  not reach EOG and remain historical results. See
  [the API evidence](docs/orion-synthexis-api.md).
- At that checkpoint, four v0.3.0 packages existed locally under `dist/` as
  validation builds; they were published but not production-ready. See the
  artifact matrix above. `ota-assets/assets.json` was empty, and the Ed25519
  release signing keys were unconfigured. The remaining gates at that time were
  to prepare release-ready packages, configure the matching signing keys, and
  verify a signed OTA catalog end to end with a knowledge pack installed and
  removed.
- GPU work remained parked; there was no physical GPU or RTX 3070 validation.
  The latest public release is v0.3.2, including the Windows GNU llama.cpp fix;
  the v0.3.3 source and artifacts are a local review candidate, not published.
  See [the release workflow](docs/release-workflow.md).
