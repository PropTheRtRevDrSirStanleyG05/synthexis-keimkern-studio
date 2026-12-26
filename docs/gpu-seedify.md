# GPU-accelerated seedification

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley (2026-12-12): "seedification can be moved to GPU" — frontier
35B+ models are ~6 CPU-hours each at the measured 1.61M weights/s CPU
rate; GPU should cut that to minutes. This is that path.

## What runs where

Same v2 format and algorithm as CPU `seedify_file` (quality preset:
block16 / basis_k 8 / 256 candidates / packed int4 coefficients @3bpw):

1. **Basis generation (in-kernel, once per config):** the candidate
   basis depends only on candidate index, not block index, so
   `gen_basis` generates it once into a packed VRAM buffer (2 bits/trit,
   8 KiB at 3bpw) reused for every chunk and tensor. Regenerating per
   block would multiply hash work by the block count for zero benefit.
2. **Screening (GPU, one thread per block):** all 256 candidates × 8
   basis vectors × 16 weights = 32,768 MACs/block, screened-energy
   top-4 selection with CPU-identical tie-breaking (earlier candidate
   wins ties).
3. **Exact phase (GPU):** least-squares alpha for the top candidates
   (Gram inverses precomputed on CPU in f64, uploaded f32, 80 KiB),
   optional integer coordinate-descent refinement, coefficient
   quantization (shared scale code, half-away-from-zero rounding),
   LSB-first packing into the v2 byte format, reconstructed weights +
   per-block error/dot/norm stats.
4. **Streaming:** 65,536-block chunks (1M weights @block16) through
   fixed VRAM buffers — weights upload, packed + rec/stats readback.
   Model size does not change VRAM use. The file writer, raw-tensor
   handling, and report stats are the existing CPU streaming path
   (`seedify_file_ex` chunk hook), so format drift is impossible.

## VRAM accounting

`gpu_seedify::vram_bytes(cfg, chunk_blocks)`: basis 8 KiB + Gram 80 KiB
+ weights 4 MiB + packed 0.5 MiB + rec/stats 5 MiB + readback staging
5.5 MiB ≈ **15 MiB total** at 3bpw — 0.2% of an 8 GB card, independent
of model size.

## Equivalence vs CPU (honest)

Screening sums, energy, top-N insertion, quantization rounding, and
packing mirror CPU order exactly. Differences: alpha least-squares and
block error are f32 on GPU vs f64 on CPU; scale-code log2/exp2 is GPU
f32. Near-tie candidates can flip — equivalent MSE, not always
identical bytes. `reference_seedify_blocks` is a Rust mirror of the
kernel arithmetic; tests measure packed-byte agreement and cosine
delta vs the CPU path (see bench output), they are not assumed.
Deterministic across dispatches on the same adapter.

## Fallback

`--gpu auto|cpu|gpu` in `keimseed`, device picker + seedify self-test
button in the app's GPU/VRAM panel. No adapter, CPU-only build, or
`cpu` choice all run the existing multithreaded CPU `seedify_file`
(byte-identical output), with the reason in the JSON report
(`device_used`, `device_note`) — never a crash, never silent.

## RTX 3070 estimate (ESTIMATE, not measured)

`rtx3070_seedify_estimate(cfg, weights)` prints the math. For 35B
weights @3bpw: 2.19B blocks × ~33k MAC/block ≈ 144 TFLOP.
At 10%/25%/50% of 20.3 TFLOPS FP32 peak: ~71s / ~28s / ~14s compute;
packed-basis L2 traffic ~6s at an assumed 3 TB/s; PCIe transfer
(f32 upload + packed/rec readback) ~25s at an assumed 12 GB/s.
Realistically **1–3 minutes of GPU work per 35B model**, after which
source-disk read (Q8_0 ≈ 37 GB) and seed write (≈13 GB) dominate —
vs ~6 CPU-hours. Rec readback exists for stats; dropping it is a
further easy saving if transfer ever binds.

## Verify on the RTX 3070

1. App → Procedural core tab → GPU/VRAM panel → **Run GPU seedify
   self-test**: reports device, packed agreement vs the f32 reference,
   cosine, weights/s, and the 35B estimate.
2. CLI: `keimseed seedify --input model.gguf --out model.keimseed
   --bpw 3 --gpu auto` — JSON reports `device_used`, `vram_bytes`,
   `weights_per_sec`, cosine. Compare `--gpu cpu` output cosine;
   packed bytes may differ on near-ties (see Equivalence).
3. Headless bench: `cargo run --release --example gpu_seedify_bench`.

## Proven here vs unproven on hardware

Proven on the build host (no GPU adapter): WGSL parses + validates
through naga; f32 reference mirror vs CPU path packed-byte agreement
**100.00%** on the 262,144-weight bench fixture (cosine 0.9127 both);
tests cover 3bpw / 3bpw-v2 (coord-descent) / 1bpw equivalence,
determinism, zero/partial blocks; CPU fallback byte-identical +
labeled (CLI `--gpu gpu` smoke-tested: `device_used:"cpu"` with note);
VRAM 15.1 MiB accounted. Bench timings on this host are debug-build +
parallel-load contended and are NOT performance numbers — CPU
comparison uses the previously measured 1.61M w/s uncontended. NOT proven: execution on a real adapter (RTX 3070), real
weights/s, occupancy of the thread-per-block mapping. The self-test
button, bench example, and `gpu_matches_reference_when_adapter_present`
test are the on-hardware proof.
