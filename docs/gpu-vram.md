# GPU / VRAM support

The GPU path uses `wgpu` and WGSL across Vulkan, DX12, and Metal. The `gpu` feature is enabled by default on non-Android builds; `--no-default-features` builds without wgpu. GPU dispatch is optional, and existing CPU equations remain the fallback.

## Active inference coverage

The shared cached GPU engine is wired into active KeimKern inference for dense matrix-vector projections, procedural projections, State Matrix, TTT recurrence, KeimKern's Gated DeltaNet component, and LIV token steps. ROSA+SuLoRA uses its own cached GPU forward kernel. Recurrent state remains in the serializable CPU-side model state between tokens. Dense and procedural projection outputs are read back for the remaining CPU-side inference pipeline; the procedural shader regenerates basis tiles from the counter-based ternary hash instead of materializing a full basis matrix.

## Pseudo-AI Tier + Titans coverage (2026-12-18)

`src/gpu_pseudo.rs` adds fused WGSL kernels for the Tier-1 Central
Executive Brain dense ops — matvec (with activation/transpose),
CfC step, DEQ fixed-point solve, Titans SwiGLU read, ESN reservoir
step + RLS readout, hypernetwork head, and HDC bundle/bind/dot —
each with a CPU reference implementing the identical equations.
`src/pseudo_brain.rs` dispatches through it (Titans write gradient,
RLS covariance update, and symbolic/text mechanisms remain CPU state
updates; their dense matvecs dispatch). Device selection is shared
with the Chimera kernels: GUI GPU panel radio (Auto/CPU/GPU),
`GET/POST /v1/orion-synthexis/device`, and an optional `device`
field on `POST /v1/orion-synthexis/brain`. Auto prefers a physical
adapter and stays on CPU for software adapters (tiny DIM=32 ops;
dispatch overhead may exceed CPU time — no speedup claimed);
explicit GPU forces dispatch; explicit CPU forces every CPU
reference path, including Chimera `try_*` kernels. Android and
`--no-default-features` builds fall back to CPU with the reason in
the compute status (`gpu_pseudo::status()`, brain attribution, API
`compute` object). VRAM estimate for brain weights + one op's
buffers/staging is reported by `gpu_pseudo::vram_estimate_bytes()`
(driver/pipeline overhead excluded).

Parity: `gpu_pseudo` tests compare every kernel against its CPU
reference (tolerance 1e-4) when an adapter is available, plus Naga
WGSL validation. On the current host that adapter is llvmpipe
software rendering — dispatch/parity evidence only, not physical-GPU
behaviour or speed. RTX 3070 validation remains unperformed.

## Training coverage: partial, not end-to-end

Selected backward components in the active trainer now have optional GPU dispatch with CPU-reference fallbacks:

- The masked cross-entropy/top-k-distillation logit-gradient kernel and the dense output-head weight, bias, and input gradients.
- The active recurrent JEPA predictor's parameter gradients and input/state cotangents.
- Local per-head State Matrix, TTT recurrence, and Gated DeltaNet update/readout gradients.
- Sequence-level LIV backward when a non-CPU adapter is available.
- The ROSA/SuLoRA router-softmax Jacobian-vector product.

These paths preserve the existing objective and equations; they do not make the complete trainer GPU-based. An experimental multi-dispatch TTT hidden-state sequence-BPTT shader is present, but it is not wired into the active trainer: llvmpipe parity currently fails at `qkv_projection[11]`, so active TTT hidden-state training remains on its CPU equations. The separate matrix-recurrence kernels still differentiate one local update and do not backpropagate through earlier recurrent states; recurrent projection-weight gradients remain CPU-computed. For ROSA/SuLoRA, code, expert, and most input/matrix gradient work stays on CPU; only the router softmax derivative is dispatched. Loss accumulation and most other active-trainer gradient production/assembly also remain on CPU.

The active training loops' optional averaging, global-norm clipping, and Adam kernels still operate on caller-prepared gradients and parameters. Their existing TTT per-coordinate gradient clamp and bounded learning-rate post-clamp are preserved. Software adapters, unsupported dimensions, or GPU errors use CPU equations; GPU speedup is unmeasured, and temporary buffer transfers/readback remain.

`gpu_jepa.rs` separately exposes an optional train-step API for the `FutureStateJepa` objective. It is not the active trainer's integrated recurrent JEPA predictor and is not called by the active app trainer.

## What has been checked

Previously recorded focused CPU-reference parity tests passed for dense backward (5 tests), active JEPA (4), LIV sequence backward (3), ROSA/SuLoRA backward (3), all three matrix-recurrence branches (1), and the integrated active-trainer GPU-preferred batch (1). For TTT hidden-state BPTT, the isolated CPU-shape, strict-validation, and Naga WGSL parse/validation tests pass. The llvmpipe GPU parity test fails (`qkv_projection[11]`: GPU `-0.0001235012`, CPU `-0.0000032031637`) and is quarantined while the kernel is debugged; the normal focused Cargo test build succeeds.

Adapter parity ran on the available **llvmpipe software adapter**, reported as `PHYSICAL_DEVICE_TYPE_CPU`. This verifies shader dispatch and parity against CPU equations on a software adapter, not physical-GPU behavior.

## RTX 3070 status

No RTX 3070 validation has been performed. Real-device throughput, memory use, numerical parity, and whether GPU dispatch beats CPU for this model's workloads remain unmeasured. The GPU panel's throughput figure is an estimate, not a benchmark.

## VRAM accounting

`gpu::VramBudget::estimate(model, agents, batch)` reports estimated parameter, per-agent state, activation, and staging use against the 8 GiB budget. Treat it as an estimate; verify actual allocations on the target device, especially for dense projections and larger batch sizes.
