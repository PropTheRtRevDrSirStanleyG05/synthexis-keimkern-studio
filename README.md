# Synthexis KeimKern Studio

**Repository:** `synthexis-keimkern-studio`
**Package version:** `0.3.22` (local validation candidate)

KeimKern Studio integrates the actual Craft Anything Harness with the project's Pseudo-AI, Chimera, Orion-Synthexis API, universal code-based 3D workflow, STANBEYOND Spark support, and optional GGUF inference. This v0.3.22 validation candidate makes no production-readiness claim.

## Craft Anything host

The native launcher starts the vendored Craft Anything `CraftApp` and mounts `KeimKernCraftExtension`. This uses Craft Anything's Home, Make, project, and workbench flows rather than a separate imitation panel or a CLI-download wrapper. The integration and remaining platform checks are documented in the [Craft Anything guide](docs/craft-anything.md).

The extension connects the host workflow to KeimKern's Pseudo-AI, local Orion-Synthexis API, code-based 3D asset tools, and Spark game-engine target. Spark starter-project creation and bounded manifest validation are integrated into the Craft workflow.

## Pseudo-AI, Chimera, and the API

**Pseudo-AI** is the local deterministic and bounded response stack: exact-query retrieval, templates, symbolic and statistical mechanisms, and other covered responders. It can decline unsupported requests or route them through configured backends. The source-level component map and limits are in [Pseudo-AI architecture](docs/pseudo-ai-architecture.md).

**Chimera** is KeimKern's shared recurrent architecture and memory design. Its current component family includes State Matrix, LIV, TTT-E2E-inspired Hidden State, SuLoRA, ROSA, Gated DeltaNet, TITANS, RMA, and JEPA. These are bounded project implementations; architectural inspirations do not imply paper-level parity. See the [KeimKern core overview](docs/keimkern-core.md) and [component research notes](docs/chimera-component-research.md).

The OpenAI-compatible **Orion-Synthexis** API uses the combined model ID `orion-synthexis`. Its available routing includes Pseudo-AI, configured Chimera, and optional GGUF through `llama.cpp`; No-Auth/BYOK routes are separately configured. API binding, backend labels, session behavior, and limits are documented in the [API guide](docs/orion-synthexis-api.md). The [local API smoke demo](scripts/demo.py) checks health, model discovery, and chat completion against a development server.

## Universal code-based 3D assets

The Code-in-3D path does not require fal.ai. It interprets bounded scene-code formats in a deterministic Rust sandbox, validates geometry, and can export GLB, OBJ, or STL. Supported inputs include the Keim scene DSL, Three.js, Babylon, OpenSCAD, CadQuery, Blender Python, Spark Lua/Basic, and embedded-buffer glTF. These are bounded interpreters, not general arbitrary-code execution. See the [Code-in-3D guide](docs/code-in-3d.md) for supported operations and limitations.

## GGUF and local model support

GGUF remains an optional local backend using `llama.cpp`. The Pseudo-AI-first route can apply the shared Chimera recurrence path while preserving the source model's token identities and output behavior; it does not add Chimera weights to or rewrite the GGUF model. See the API and [universal-tokenizer notes](docs/universal-tokenizer.md) for the current bridge design and its artifact-specific limits.

## Community knowledge

Reviewed Pseudo-AI knowledge packs can be distributed through the merged-main feed. Import validates the schema and declared attestations; repository review and merge approve the content. Sync can be disabled, and importing packs adds exact-query records rather than training model weights. Separately curated signed OTA assets require an explicit local install action. Neither path uploads raw chats, private memory, local models, or checkpoints. Details are in the [community contribution guide](docs/community-contribution-prs.md).

## Development checks

Run the desktop app with Rust's standard workflow:

```sh
cargo run --release
```

Useful local checks include:

```sh
cargo fmt --all -- --check
cargo check --lib --no-default-features
cargo test --locked --no-fail-fast
```

The [release workflow](docs/release-workflow.md) describes platform packaging and signing requirements. Release packages are not produced by the local development commands.

## Project status

KeimKern remains a bounded research implementation, not a general-purpose language model or a claim of semantic parity with larger models. Code-based 3D composition is not diffusion-quality organic reconstruction. Hardware-specific GPU performance and Android end-to-end behavior require their documented platform checks. The v0.3.22 versioned candidate is prepared locally from commit `2f86dfa1fcfe3d90cdc1086c0d0b874d601d6bda`; it has not been pushed, tagged, or released.
