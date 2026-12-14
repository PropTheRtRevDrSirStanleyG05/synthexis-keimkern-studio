# Pseudo-AI Hypernetwork — design and measurement plan

## Scope

Stanley's clarification on 2026-12-13: **the missing Hypernetwork work is on the Pseudo-AI half of the Hybrid engine.** The Procedural Seed AI / Chimera side already has hypernetwork capabilities and is not the target of this addition. Keep this Pseudo-AI work separate from the existing model-core alpha hypernetwork documented in [`alpha-hypernetwork.md`](alpha-hypernetwork.md).

The shared AI Mode conversation proposes task-conditioned generation from an HDC task signature, generating small coefficients or rules on demand, then discarding them after the turn. For this Pseudo-AI integration, the target is a bounded mixture over Pseudo-AI specialist families—not another copy of the Seed/Chimera alpha layer. The router may condition on the prompt and typed intent, emit temporary expert-mix coefficients, and select/rank already available verified specialist candidates. It must not bypass exact-answer checks, argument validation, tool sandboxing, source/evidence requirements, or abstention rules.

## No-training versus learned hypernetworks

A **procedural hypernetwork** can be implemented as deterministic code that maps a task/context signature to parameters, rules, or routing coefficients. It can start without a training run, but the behavior comes from its explicit code and hand-designed features; it is not learned general intelligence. A **learned hypernetwork** instead trains generator parameters to produce task-conditioned target weights. That option is distinct and requires reviewed data, training, held-out tests, and stored learned state.

The shared link suggests an HDC task hypervector plus a deterministic hash/basis or coordinate generator, and proposes generating small alpha coefficients rather than full matrices. This is a design lead, not a validated performance result. A no-training Pseudo-AI pilot should remain transparent and inspectable; any learned generator should be a later opt-in experiment.

## Integration stages

1. Build a bounded task signature from the existing typed intent route plus normalized prompt cues. Keep feature count, query bytes, and execution work capped. Do not persist raw prompts or generated coefficients in the model library.
2. Generate temporary normalized mixture weights over the existing Pseudo-AI specialist groups (for example: rule/symbolic, ML/data, media, retrieval, and tool planning). Start with deterministic, code-defined weights; retain the current cascade as the baseline.
3. Generate candidate answers only through the existing specialist interfaces. Rank candidates using the generated coefficients only when their existing confidence values are within a narrow tie margin; materially higher confidence remains decisive. Tool routes remain plans until the sandbox authorizes execution.
4. Keep the feature disabled by default until paired held-out tests show no regression. Report family-level exact match, abstention behavior, candidate/route attribution, latency, and extra bytes touched. Compare on the same frozen task IDs against the current Pseudo-AI cascade and, when real outputs are available, Gemma 4 31B.
5. Only after a reviewed-data pipeline and stable gains exist, evaluate an optional small learned hypernetwork. Its weights and generated state must be explicit in memory/checkpoint accounting, and it must not be described as zero-training.

## Existing related work and current boundary

- `src/keimkern.rs` already contains a **learned core-side alpha hypernetwork** for per-role/per-projection FiLM coefficients, disabled when `alpha_hyper_rank == 0`. It belongs to the Procedural Seed AI path, not this new Pseudo-AI-side work.
- [`alpha-hypernetwork.md`](alpha-hypernetwork.md) reports that its rank-4 run improved code loss but worsened overall held-out loss and chat loss relative to a byte-matched gate-only arm at 150 steps. This is a reason to gate new routing changes behind paired evaluation, not a reason to claim that all hypernetworks fail.
- `src/procedural.rs` contains deterministic coordinate-conditioned weight-generation demos. They are useful mechanisms for compute-for-memory experiments, not evidence that generated values improve Pseudo-AI answer quality.
- **Implemented prototype:** `src/pseudo_hypernet.rs` builds a bounded 128-lane bipolar HDC signature from at most 96 prompt/intent tokens and generates normalized coefficients over symbolic, ML/data, and media specialists. It is deterministic, code-defined, untrained, and its temporary coefficients are discarded after candidate ranking. `ApiConfig::pseudo_hypernetwork` wires it into round-2 specialist selection; the default is `false`, preserving the existing cascade exactly.
- **Current evidence boundary:** unit tests cover determinism, normalization, cue-conditioned ranking, and confidence dominance. No held-out task comparison has yet measured quality improvement, so the prototype remains opt-in and no capability or benchmark claim is made.

## Comparison discipline

Use the same task manifest, prompts, tool access, and decoding settings for baseline and hypernetwork-enabled Pseudo-AI runs. Use Gemma 4 E2B for practical matched-task runs and label results as E2B measurements only; Gemma 4 31B remains the ultimate target and must be measured separately. The user's statement that the architecture should outperform original IBM Watson remains a hypothesis until the exact historical Watson system and a reproducible matched benchmark are identified and measured.

## Sources

- Stanley's [shared Google AI Mode conversation](https://share.google/aimode/vgsQDZMh3OdD9wKUB), especially “Could a non-LLM still be a Hypernetwork?” It proposes a deterministic HDC-conditioned generator and task-conditioned small adapter/mix coefficients; the page itself warns AI-generated answers may be wrong.
- Google's [Gemma models overview](https://ai.google.dev/gemma/docs) describes Gemma 4 as supporting text, audio, and image input and says Gemma weights can run on hardware or hosted services. The overview does not enumerate parameter-size variants; E2B is the user's selected practical comparison target, and any measured run must record the exact model revision and access path.
- Google's [Gemma 4 E2B instruction-tuned model card](https://huggingface.co/google/gemma-4-E2B-it) gives the exact model ID `google/gemma-4-E2B-it`, Apache-2.0 license, 2.3B effective parameters (5.1B including embeddings), text/image/audio input, and a 128K context window. Use this exact IT variant for the practical comparator unless the run records a different variant/revision.
- Chauhan et al., [A Brief Review of Hypernetworks in Deep Learning](https://arxiv.org/html/2306.06955v3) (2024). It defines the common learned setting as a hypernetwork generating target-network parameters from context and describes task/data conditioning, parameter sharing, adaptation, and uncertainty approaches.
- Lv et al., [HyperLoRA: Efficient Cross-task Generalization via Constrained Low-Rank Adapters Generation](https://aclanthology.org/2024.findings-emnlp.956/) (Findings of EMNLP 2024). The paper's hypernetwork is trained on instruction-following data then tuned on sparse task data; its abstract notes hypernetwork-training stability and task-representation challenges. It supports treating learned hypernetworks as a trained option, not a no-training shortcut.
- Existing local core-side experiment: [`alpha-hypernetwork.md`](alpha-hypernetwork.md).
