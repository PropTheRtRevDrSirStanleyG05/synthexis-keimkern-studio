# Predictive cascade and Pseudo-AI routing

`src/cascade.rs` defines the bounded, fail-upward route chain used by KeimKern. The Craft Anything host integration lives in `src/craft_app.rs` and `src/keimkern_craft_extension.rs`; `panel_lines()` exposes route and tier telemetry to the host UI. Each tier reports residency and resolution statistics, while low-confidence answers escalate rather than guessing.

## Current route order

| Order | Tier | Role |
|---:|---|---|
| 0 | Cache | Context-aware exact memoization with a byte-capped LRU. |
| 1 | Rules | Arithmetic, unit conversion, and deterministic templates. |
| 2 | Pseudo-AI | Classical and symbolic mechanisms for covered tasks; declines when evidence is insufficient. |
| 3 | N-gram / ROSA | Suffix continuation for supported non-question prompts. |
| 4 | HDC | Associative recall through hypervector bind/unbind and cleanup. |
| 5 | Retrieval | TF-IDF lookup over the configured document set. |
| 6 | Core | KeimKern core route when configured by the integration. |
| 7 | Expert | Configured generation route, including optional GGUF or BYOK integrations. |

The JEPA latent-predictor is a gate for the core/expert decision, not a separate response tier. It estimates relative latent-prediction error from the prompt and cheap-tier context. High energy can skip the core; confidence checks can escalate a core result. Pseudo-AI can compose the response, and additional generation is considered only when the current evidence warrants it.

## JEPA gate behavior

`JepaGate` embeds known prompt vocabulary and combines that context with cheap-tier signals. Its energy is the relative mean-squared error between predicted and observed prompt latents. Calibration uses held-out familiar combinations and then tracks core-accepted energies. The gate updates only from accepted resolutions; escalated responses do not train it, preventing feedback collapse. If it has not initialized from available material, the gate uses the retained novelty-proxy fallback until enough accepted updates are collected.

The gate's initialization draws on the cascade's retrieval documents, suffix phrases, and familiar vocabulary, plus deterministic combinations of known tokens. That is generic initialization of the current routing gate, not a separate model or product tier. `seed_gate()` remains the source API name for explicitly pre-warming that gate.

## Recorded synthetic checks

The figures below are from the repository's deterministic synthetic cascade workloads and describe routing mechanics, not model quality or expected production traffic:

- An earlier 1,000-request/pass benchmark recorded 95.2% cascade accuracy versus 94.2% for its always-generation stub, with 68,328 bytes across the cheap tiers. The repeat-heavy second pass averaged 134 KB touched per request.
- The recorded latent-gate check matched the novelty proxy on its synthetic familiar/unfamiliar split (100%/100% in both classes). It did not outperform the proxy on that workload and is not claimed to.
- That check recorded 8,153 bytes for the gate, including predictor weights and vocabulary. Gate evaluation was more expensive than the novelty proxy under the measured host contention.

These are historical in-repository measurements. They are not fresh Spark, GGUF, or hosted-model benchmarks. For benchmark implementation details, see `examples/cascade_bench.rs` and the tests in `src/cascade.rs`.

## Limits

The workloads are synthetic and repeat-heavy; real route shares depend on traffic and configured backends. HDC recall can degrade as more patterns are bundled, and cleanup confidence is the guard. Rules cover only their implemented arithmetic, units, and templates. JEPA energy is a hashed-latent predictor, not a general semantic judge; scrambled familiar tokens can still look familiar. A shifted distribution can continue escalating until accepted examples expand the gate's vocabulary and calibration set.
