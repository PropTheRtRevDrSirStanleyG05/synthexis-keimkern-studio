# Seedified teachers train the core

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley asked: "Maybe the seedified models can train the core?" and then:
"If the core is seed based then I would think that the seedified models
could make it smarter without distillation." Both routes are implemented
and measured; numbers in `docs/keimkern-teacher-report.json`.

## Route A — distillation (behavior transfer)

`src/teacher.rs`: a seedified library model reconstructs from its
`.keimseed` and generates teacher answers with a minimal native Llama
runner (RMSNorm + RoPE GQA + SwiGLU, tied embeddings; GGUF `blk.*` and
HF `model.layers.*` tensor naming, interleaved vs rotate-half RoPE
selected by naming). No external inference engine: none is installed,
and building one is a large unpinned dependency for a GUI-first app.
The runner covers the library's small Llama-arch teachers and scales to
larger Llama-arch teachers (Ornith/Qwen class) as RAM allows; weights
are held f32 (135M teacher ≈ 540 MB), generation is greedy with top-k
capture.

What `.keimseed` carries: tensor names/shapes + seed/coefficient
payload only — no architecture config, tokenizer, or chat template.
Those live in a teacher sidecar (additive; the library manifest is not
modified):

```
<library>/teachers/<name>/teacher.json    (sidecar format, src/teacher.rs)
<library>/teachers/<name>/config.json     (HF config)
<library>/teachers/<name>/tokenizer.json  (HF tokenizer)
```

Pipeline (GUI "Seedified teacher" button, CLI `keimkern
teacher-pipeline`): teacher generates answers for general + procedural
prompts → teacher JSONL (`{prompt, answer, topk, teacher}`) →
multi-teacher distillation (`source_type: "seedified-checkpoint"`,
per-teacher held-out tracking) vs a matched-step no-teacher control.
Teacher vocab ≠ student BPE vocab, so top-k soft targets map only
where a teacher piece is exactly one student token (coverage reported);
answer-token CE is the primary signal.

### Measured run (SmolLM2-135M teacher, 64 records, 200 steps)

Teacher generation: 1,561 tokens in 724 s = **2.16 tok/s** (4-core host
shared with the parallel seedify batch; prefill included), peak RSS
589,156 KiB, top-k student-vocab coverage 0.52. Samples: "The capital
of France is Paris." / photosynthesis correct / "17 + 25 = 40" (wrong,
135M teacher). Student held-out (teacher records): 7.53 before →
**8.10 distilled** vs **11.03 no-teacher control**; procedural held-out
**3.58 distilled (mixed with procedural pool)** vs 4.02 control.
Distilling on teacher records alone destroyed procedural held-out
(12.28); the mixed multi-teacher recipe is the shipped default.
Honest read: pipeline works end-to-end and beats control on both
held-outs, but 52 training records from a 135M teacher do not make the
student good in absolute terms.

### Fidelity warning (measured)

Runner correctness was verified on the original SmolLM2-135M weights:
"The capital of France is Paris." The same model reconstructed from
the library's 3 bpw `.keimseed` (per-tensor cosine ≈ 0.915) generates
garbage. 3 bpw is a storage tier; teaching needs a fidelity tier.
`SeedifyConfig2::quality_6bpw()` (block 8, k 8, 6 bits/weight,
`keimseed seedify --bpw 6`) exists for teacher copies. Any teacher
whose reconstruction cosine is ~0.92 should be expected to teach
noise, whatever its original quality — check samples in the report
before trusting a distillation delta.

## Route B — direct weight transfer (Stanley's hypothesis)

CLI `keimkern direct-fit`: regress core alpha/U/V onto cropped teacher
matrices (top-left block; core projections are 128×128-class, teacher
576×576-class), no teacher-generated data, held-out measured
before/after. Measured: procedural held-out 7.58 → **7.23**, teacher
held-out 7.53 → **7.27**, zero training data — Stanley's instinct is
partly right: fitted teacher structure beats random init. But it is
nowhere near trained models (procedural control 4.02, mixed distill
3.58): direct fit is an initializer, not a training substitute.

Why seeds themselves don't transfer: a seed is an *address* into a
random basis. The knowledge lives in the coefficients/alphas *relative
to one specific architecture and basis* — a different architecture is
a different coordinate system, so transplanting seed blocks into core
tiles copies addresses, not knowledge. Where direct transfer does
work: same-architecture merging (library mechanism 3) and fit
initialization followed by training/distillation (middle path).
Tensor transplant into the hybrid core breaks on: basis mismatch
(seedify basis ≠ core basis), shape mismatch (576 vs 128 hidden),
norm/scale mismatch (teacher residual stream statistics ≠ Chimera
state statistics), and vocab mismatch (49k teacher rows vs ~1k
student BPE rows — head row indices don't correspond).

## Core inference (conversation/coding harness)

The core already had inference (`keimkern::generate`, seed-generated
tiles, adaptive halting). Added: `generate_streaming` with sampling
(temperature/top-k/top-p/repetition penalty/stop sequences),
persistent per-agent Chimera state across turns at constant bytes,
role re-conditioning without state reset; GUI chat/coding panel
(checkpoint load/save, role select, project-folder coding prompt via
`agent::make_coding_prompt`, patch check via `agent::check_git_patch`,
tool-role JSON parsed and shown, never auto-executed); CLI
`keimkern chat` two-turn verification.
