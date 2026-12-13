# GPU / VRAM support

Stanley's design constraint (2026-12-11): the 8 GB cap is a **VRAM budget** —
GPU inference and training kernels so the whole AI stays inside an average
GPU like his RTX 3070 (8 GB VRAM).

## Choice: wgpu, not CUDA-only

wgpu (Vulkan/DX12/Metal from one WGSL kernel set) because Stanley runs
Windows + RTX 3070 and portability matters; CUDA would lock out
non-NVIDIA hardware for no benefit at KeimKern scale — kernels are
memory-light, basis tiles are generated in-kernel, nothing large is
materialized. Feature-flagged: `gpu` is default-on for non-Android builds;
`--no-default-features` is a CPU-only build with no wgpu dependency.
Runtime adapter detection with clean CPU fallback — no adapter is a
status line, never a crash.

## What's on GPU vs CPU

GPU (WGSL compute, `src/gpu.rs`):
- Procedural projection matvecs — the hot path. Basis tiles generated
  in-kernel via the exact counter-based trit-hash basis
  (`keimkern::basis_block`, u64 emulated with 16-bit limbs in WGSL),
  alpha mixture, alpha-hypernetwork FiLM gates, low-rank `U V^T`
  residual, bias. Batched over tokens.
- Training backward for the learned payload of every projection:
  dAlpha, dU, dV, dBias, plus dx. Gate gamma scales dAlpha; the beta
  term's gradient belongs to the hypernetwork and is computed on CPU.

CPU: Chimera recurrent state updates (State Matrix / TTT-E2E Hidden
State / Gated DeltaNet / ROSA+SuLoRA), LIV convolution, norms,
hypernetwork conditioner, sampling, optimizer step. Small, sequential,
stateful; projections dominate FLOPs as width/vocab scale.

No whole matrix is ever materialized in VRAM: learned payload is
alpha/U/V/bias only, basis tiles exist per-thread and are discarded.

## VRAM accounting

`gpu::VramBudget::estimate(model, agents, batch)` reports params +
per-agent Chimera state + activations + staging vs the 8 GiB budget,
shown in the GUI panel. At scaled config (vocab 2048, hidden 192,
basis_k 3, rank 12; 8 agents, batch 32) the estimate is well under 1%
of 8 GB — the headroom is for scaling width/vocab/teachers, not for
today's core. RTX 3070 throughput figures in the GUI are labeled
estimates from FLOP/bandwidth math, not measurements.

## Verify on the RTX 3070 (GUI, no CLI required)

1. Open Synthexis KeimKern Studio → Procedural core tab.
2. "GPU / VRAM" panel at the top: click **Detect GPU** — should name the
   RTX 3070 with Vulkan or DX12 backend.
3. Pick Auto/GPU, click **Run GPU self-test**. It runs CPU reference +
   finite-difference gradient check, then GPU forward/backward on the
   same fixture and prints max errors (tolerances: forward 1e-3,
   backward 1e-2) plus fixture tok/s and the VRAM budget.
4. Headless equivalent: `cargo run --release --example gpu_check`.

## Proven here vs unproven on hardware (honest list)

Proven on the build host (no GPU, no Vulkan ICD):
- WGSL arithmetic mirror bit-exact vs `keimkern::basis_block`
  (seed/k/row/block sweep) — the shader's integer math is the CPU's.
- CPU reference forward/backward finite-difference gradient check.
- WGSL shader parses + validates through naga in tests.
- Adapter probe + CPU fallback path; CPU-only build compiles.

NOT proven here:
- Execution on a real adapter (RTX 3070 or software llvmpipe — neither
  available on the build host). `gpu_matches_cpu_when_adapter_present`
  test + GUI self-test are the proof, to run on Stanley's machine.
- Real tok/s, occupancy, and whether per-projection dispatch overhead
  beats CPU at current tiny widths (hidden 192 projections are small;
  GPU wins as width/vocab/batch grow — measure, don't assume).
- Full-model GPU step wiring: kernels cover projections; Chimera state
  ops remain CPU by design above. Wiring `step()` to dispatch all 14
  projections per token is the next integration step, gated on the
  on-hardware self-test passing first.
