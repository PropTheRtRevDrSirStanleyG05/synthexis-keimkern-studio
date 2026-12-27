# KeimKern shared Chimera architecture

KeimKern's reusable model path is the editable **Chimera recurrence**. It is integrated with the Craft Anything host and shared by Pseudo-AI workflows and configured generation paths. The unified Orion-Synthexis API keeps one model ID; optional GGUF inference uses llama.cpp alongside Chimera rather than replacing it.

## Recurrence components

The current Chimera recipe combines:

- State Matrix, an Mamba-inspired state update;
- LIV-style local convolution;
- TTT-E2E Hidden State;
- 1-bit ROSA recurrence;
- Gated DeltaNet;
- Subspace-LoRA routing; and
- JEPA latent-prediction signals.

These are project-specific, editable components. Their names describe design inspiration, not canonical implementation parity with the referenced research architectures.

## Compact projection storage

The model can reconstruct procedural basis values during matrix operations instead of storing a dense copy of every logical projection. Learned coefficients, low-rank residuals, biases, embeddings, and recurrence parameters remain ordinary model data. Generic PRNG seeds and deterministic initialization are storage/runtime mechanisms, not separate model tiers.

## Integration boundaries

- Pseudo-AI remains the lightweight deterministic and retrieval-first tier.
- Chimera is the shared recurrence used by configured generation and stateful API workflows.
- Optional GGUF inference retains the selected model's native graph and runtime; the Chimera bridge adds recurrence/logit guidance where enabled.
- The Craft Anything host supplies the product workflow. Its Harness provides project-aware editing and verification; universal 3D modeling, Spark support, and the GGUF path remain separate supported capabilities.

Performance claims belong to measurements for the exact checkpoint, backend, hardware, and settings tested. The old standalone procedural-core experiment reports are not treated as evidence of general chat or coding capability.
