# Synthexis KeimKern Studio v0.1.0

**Pseudo-AI pulls the weight in this release.** Orion-Synthexis is a hybrid
Pseudo-AI/Real-AI engine: deterministic pseudo-AI tiers (symbolic,
conversational, coding, adaptive tool-calling/MCP, extractive web summaries,
classical ML/media, planners, expert systems, FM-index/Random Indexing/
e-graph/CEGIS/ATN/AIML/case-based/experience-cache IR round, Gate1/2/3 confidence cascade, symbolic round 2 HDC-JEPA/non-neural-TTT/MegaHAL/ontology/reservoir) answer first in kilobytes with tier attribution; seeded
AI escalates only on low confidence. **Seeded AI files, sources, and
seeded-model licenses are held back** (project MIT only) — seedify on your
own machine/GPU per docs/seedify-your-own.md (flagship entropy-4bit+G128,
Q4_K_M minimum source). Craft Anything is plan-only:
docs/craft-anything-plan.md. Bench caveats: authored suites with held-out
guards; parity is the exact-answer/template slice, not overall LLM parity.

## Current architecture

**Chimera is the cooperating recurrence-layer stack inside the Procedurally Generated Seed AI, not a separate model.** The editable starter combines a project-defined, matrix-valued State Matrix; LFM2-style LIV convolution; TTT-E2E-inspired Hidden State; Subspace-LoRA (SuLoRA); 1-bit ROSA recurrence; and Gated DeltaNet, followed by a seeded ternary readout.

The State Matrix is a project-defined recurrence inspired at a high level by matrix/selective-state ideas from Mamba 1/2/3. It is not a Mamba model, has its own project-defined equations and implementation, and makes no parity claim. The project is procedural-only: no third-party model weights, GGUF files, or external inference backend are included. RWKV-7/8 and Gemma 4 12B are architectural inspirations only; no standalone RWKV layer or Gemma weights are included.

The prototype does not claim canonical reproduction of its component inspiration papers. Its corpus index is exact phrase lookup, not semantic retrieval; Auto-Learn is a guarded, seed-only experiment. GPU inference and training are not included.

## Platform artifacts

### Linux x86_64

- `synthexis-keimkern-studio_0.1.0_amd64.deb`
- `Synthexis-KeimKern-Studio-0.1.0-x86_64.AppImage`

The Debian package was built on Ubuntu 24.04 and declares `libc6 (>= 2.39)` and `libgcc-s1`. The release executable's `--help` path was smoke-tested, and package structure and embedded executable identity were checked. No cross-distribution runtime test was performed.

### Windows x86_64

- `Synthexis-KeimKern-Studio-0.1.0-windows-x86_64.exe`

This executable is unsigned and has not been run on a Windows host.

### Android arm64-v8a

- `Synthexis-KeimKern-Studio-0.1.0-android-arm64-debug.apk`

This is an aligned, debug-signed validation APK (`com.synthexis.keimkernstudio`, minimum SDK 23, target SDK 34), not a production-signed or store-ready release. It is debuggable. No Android device or emulator was available, so installation, rendering, and picker interaction were not tested.

## Validation

`cargo fmt --all -- --check` and `cargo check --all-targets` passed. The Linux executable's help path, Linux package structure, and packaged executable identity were checked. Android archive integrity, alignment, signature, package metadata, and Java/Rust JNI linkage checks passed; this does not establish device runtime behavior.

All 202 tests passed across the observed runs, but **no single complete invocation passed all 202 tests**. One run passed 199 and missed 3: two isolated Cargo checks hit the host process limit and one TypeScript diagnostic assertion failed. Each of those three passed when rerun individually. A separate run passed 201 but could not run browser QA because Playwright was unavailable in that environment; browser QA passed in another run.
