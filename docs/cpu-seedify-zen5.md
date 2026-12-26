# CPU seedify optimization for the build host (Zen5) — 2026-12-12

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley: optimize CPU seedification specifically for this host, general
CPU fallback retained, so starting models can be seedified here for the
release. Host: AMD EPYC 9D25 (Zen5), 4 vCPU but **1.5-CPU shared
quota**, AVX-512F/BW/VL/VNNI/BF16, AVX-VNNI, FMA, BMI2. All rates
below measured under heavy parallel contention (SenseNova seedify +
other agents; load 5-18) — absolute w/s are lower bounds, A/B ratios
back-to-back on the same fixture are the signal.

## Diagnosis

Previous round (docs/cpu-seedify.md) added batched AVX-512 screening,
but three costs remained:

1. **btw materialization** — screening wrote k*cand f32 per block
   (10 KB at k10/cand256) and finish re-read it for energy. Only the
   top-4 candidates' btw is ever needed exactly.
2. **Runtime-indexed accumulator array** — `acc[bb][kk]` with runtime
   nb/k cannot stay in zmm registers; it spills to stack.
3. **Scalar finish + serial decode** — energy loop, f64 alpha,
   coordinate descent, MSE, stats, and BF16/F16/Q8_0 decode were all
   scalar per-weight work around the SIMD screening.

## Changes

- **Fused-energy const-generic AVX-512 screening**
  (`screen_energy_avx512<K,KC>`, src/seedify.rs + standalone copy in
  src/seedify_g128.rs): energy computed from register accumulators,
  btw never materialized; NB=4 blocks share each basis load, 2
  candidate tiles share each w broadcast. Specializations k=8/9/10/12
  (block16, cand%32==0), runtime CPUID dispatch
  (`is_x86_feature_detected!("avx512f")`); everything else keeps the
  previous screen_batch + scalar finish fallback, so the release
  binary still runs on AVX2/scalar/NEON machines.
- **Vectorized finish** (`finish_block_avx512`): btw recomputed for
  top candidates only, alpha via f32 transposed gram_inv_t (one zmm
  per basis vector), pred/coordinate-descent/MSE as zmm ops over the
  16-weight block, den = precomputed gdiag, coord pass 2 skipped
  when pass 1 changed nothing (identical result), best pred reused
  as rec. G128 phase-2 gets the same eval (`eval_candidate_avx512`).
- **SIMD decode** (`decode_simd`): BF16 shift, F16 F16C vcvtph2ps,
  Q8_0 i8->i32->f32*scale, F32 memcpy; exact values, scalar fallback.
- **Vectorized stats** partials (f32 zmm accumulators; stats only).
- **Host-native build**: scripts/build-keimseed-native.sh
  (RUSTFLAGS=-C target-cpu=native) stages keimseed-bin-native beside
  the pipeline binary. Host-specific — do not ship; swap only between
  models, never under the running detached top5 runner.

Not done, with reasons: int8 VNNI approximate screening (exact FMA
screening is no longer the bottleneck; approximation + rescore adds
near-tie risk for little gain — cf. JEPA predictor verdict, exact
subset screening wins), ternary sign-mask/vpternlog (same FMA count),
early-exit bounds (energy is a sum of squares, no cheap bound),
huge pages/prefetch (basis_t ~160 KB fits L2, sequential access),
work-stealing (blocks are uniform work; static split is balanced).

## Equivalence

Energy accumulation order (kk ascending, FMA) and alpha f32 vs f64
differ in last ulp: candidate/coefficient flips only on near-ties.
Measured: G128/base3 cosine identical to 6 decimals before/after
(0.940841 / 0.913131), blob bytes identical; keimseed fixture
packed output differs in 11-12 of 6,291,576 bytes. Existing test
`v2_batch_matches_single_block` asserts >=99.9% packed-block
agreement batch-vs-single for quality_3bpw and quality_3bpw_v2.
G128 standalone tests 3/3.

## Measured (contended host, back-to-back A/B)

G128 standalone bench, 4,194,304 weights, 4 threads:

| Config | Before w/s | After w/s | Ratio |
|---|---:|---:|---:|
| G128 k9 cand1024 | 81,477 | 200,483 | 2.46x |
| base3 k8 cand256 | 245,052 | 461,656 | 1.88x |

keimseed fixture (16,777,216 BF16 weights, 4 threads, back-to-back;
after = standalone harness over the same seedify.rs, generic build
with runtime dispatch; before = staged pre-change keimseed binary):

| Preset | Before w/s | After w/s | Ratio | Cosine before -> after |
|---|---:|---:|---:|---|
| v2 cand256 (top5) | 265,800 | 759,116 | 2.86x | 0.932638 -> 0.932618 |
| quality_3bpw k8 | 355,538 | 1,125,139 | 3.16x | 0.915283 -> 0.915263 |

Packed output differs in 11-12 bytes of 6,291,576 (~2 blocks of
1,048,576) — near-tie flips only, as documented. target-cpu=native
bench under heavier contention measured 603k w/s v2 (vs 759k generic
in a quieter window): native adds nothing measurable beyond runtime
dispatch on this host; it remains a local-build option, not a
requirement. Uncontended rates will be higher (1.5-CPU quota shared
with the top5 pipeline and parallel agents throughout).

Pipeline note: do not swap keimseed-bin under the running detached
top5 runner. Stage the new binary beside it (keimseed-bin-native via
scripts/build-keimseed-native.sh, or a generic build) and swap
between models; the runner is resumable and skips completed seeds.
