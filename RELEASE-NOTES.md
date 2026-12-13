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

The State Matrix is a project-defined recurrence inspired at a high level by matrix/selective-state ideas from Mamba 1/2/3. It is not a Mamba model, has its own project-defined equations and implementation, and makes no parity claim. No third-party model weights, sources, or seeded-model licenses are included; optional seedification of user-supplied GGUF/Safetensors is supported (seedify-your-own). RWKV-7/8 and Gemma 4 12B are architectural inspirations only; no standalone RWKV layer or Gemma weights are included.

The prototype does not claim canonical reproduction of its component inspiration papers. Its corpus index is exact phrase lookup, not semantic retrieval; Auto-Learn is a guarded, seed-only experiment. Optional wgpu GPU kernels (inference/training payloads, seedification screening) are included behind the default-on `gpu` feature with CPU fallback, but are not yet proven on a real GPU adapter (build host has none).

## Platform artifacts — honest status at audit (2026-12-12)

Release target artifacts: Linux .deb + AppImage, Windows .exe, Android
APK, plus source. An artifact counts as shipped only when attached to
the GitHub release with checksums; status below is what was verified
locally at audit time, while the release round was still building.

### Linux x86_64

- `Synthexis-KeimKern-Studio-0.1.0-linux-x86_64` — built and staged locally.
- `Synthexis-KeimKern-Studio-0.1.0-x86_64.AppImage` — built and staged locally.
- `synthexis-keimkern-studio_0.1.0_amd64.deb` — **not yet staged at audit**;
  packaging in progress in the release round. No cross-distribution
  runtime test has been performed.

### Windows x86_64

- `Synthexis-KeimKern-Studio-0.1.0-windows-x86_64.exe` — **not yet built/staged
  at audit** (cross-compile in progress). Any shipped .exe will be unsigned
  and untested on a Windows host unless stated otherwise on the release.

### Android arm64-v8a

- `Synthexis-KeimKern-Studio-0.1.0-android-arm64-debug.apk` — **current-code
  APK not yet built at audit**; an older debug APK exists locally but
  predates the pseudo-AI rounds and must not ship as this release.
  Target metadata: `com.synthexis.keimkernstudio`, minimum SDK 23, target
  SDK 34, debug-signed validation build, not production/store-ready.
  No device/emulator runtime test has been performed.

## Validation

Integration pass (2026-12-12): `cargo check --all-targets` exit 0
(GUI included) and `cargo test --lib` **628 passed / 0 failed**
(docs/integration-pass-2026-12-12.md). Pseudo-AI benches (authored
in-repo suites with held-out guards, exact-answer/template slice):
small-LLM parity 48/48, medium slice 62/62, conversational 44/44,
coding 40/40, MCP routing 9/9 held-out, natural intent 41/41,
IR-round tests 11/11 in-module (22/22 runs incl. cascade path-include).
Eval harness real predictor: 0.333 exact-match on 60 held-out tasks
(arithmetic 15/15 rules; recall/tool 0/15 core; code_patch 1/15 by
execution). GPU kernels are mirror/gradient-checked only — no real
adapter proof yet. Conductor mixing is paused research (checkpoint
preserved); combined flagship intelligence is not claimed.
