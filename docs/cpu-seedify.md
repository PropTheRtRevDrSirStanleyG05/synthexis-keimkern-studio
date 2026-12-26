# CPU seedification optimization (2026-12-12)

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley: optimize CPU seedify so starting models can be seedified on
the build host and ship in the release. Host: 4 cores, AVX-512F/BW +
VNNI, ~7.8 GiB RAM, heavily contended by parallel rounds during
measurement (load 4-8) — absolute rates are lower bounds; A/B ratios
were measured back-to-back on the same fixture.

## Diagnosis

Screening (`btw[k,c] = sum_i basis[k,i,c] * w[i]`, block16/k8/cand256)
looked dominant (32,768 MAC/block) but end-to-end was bound by:

1. **btw memory traffic** — the naive kernel re-read/wrote the
   k*cand accumulator for every (k,i) step: ~128 KB traffic/block.
2. **Serial per-weight work** — f16 decode via `powi`, per-element
   pending push, chunk drain copy, serial f64 stats loop, Q8_0
   push-per-weight decode. Thread scaling was ~1.0x (4 threads no
   faster than 1) before fixes.

## Changes (src/seedify.rs, src/seedify_g128.rs, keimseed CLI)

- **Batched screening**: 8 blocks share each basis load
  (`screen_batch`, runtime-detected AVX-512 / AVX2+FMA / scalar;
  NEON autovectorizes the scalar batched loop on aarch64).
- **Register-tiled AVX-512 kernel**: candidate tile 16 x batch
  (32/k, max 4) x k accumulators in zmm registers; btw written once.
- **Energy screen**: precomputed reciprocal gdiag in [k][cand]
  layout (was f32 division per element, strided).
- **Packing**: u64 accumulator instead of bit-by-bit (<=64-bit blocks).
- **Serial path**: f16 decode 64K table; Q8_0/F16/BF16/F32 decode
  resize+index; pending extend+sanitize scan; no drain copy;
  stats partials computed in worker threads; chunk 16x larger
  (block*262144 weights, still bounded RAM).
- **G128 codec**: same batched/tiled screening over the group's
  blocks (group 128 / block 16 = natural batch of 8).
- **`keimseed seedify --mlp-only`**: MLP/expert-only stripped
  seedify (`is_mlp_tensor`: ffn/mlp/expert/router/norms kept;
  attention/SSM/embed/head/vision/audio dropped) for the revised
  flagship library rule.

## Measured (16.7M-weight F16 fixture, 4 threads, contended host)

| Path | w/s | Output |
|---|---:|---|
| Before (target/release, 2026-12-12 09:38 build) | 0.59-0.71M | — |
| Batched SIMD screening only | 0.74M | byte-identical |
| + serial-path fixes | 1.06-1.14M | byte-identical |
| + register-tiled AVX-512 | **1.73M** | byte-identical |

Screening micro-bench (single thread, contended): 0.30M w/s scalar
-> 3.50M w/s AVX-512 batch-8 (11.6x screening alone).
Equivalence: packed output **byte-identical** to the pre-optimization
binary on the fixture at every step (cosine 0.9152 both); unit test
`v2_batch_matches_single_block` asserts >=99.9% block agreement
(FMA last-ulp near-tie flips only) for 3bpw and 3bpw-v2 geometries.
G128 standalone tests 3/3.

Uncontended rate should be higher; the historical 1.61M w/s
uncontended baseline implies ~4M w/s class uncontended now
(estimate, labeled). Even so, the full practical flagship list
(~237B MLP weights) is ~39 CPU-hours at the contended 1.73M w/s —
seedify starting models smallest-first, queue the rest, GPU path
(~1-3 min/35B on RTX 3070, estimated) for bulk.

## Release packaging note

Seeded library ships as `.keimseed` (non-native, 3 bpw MLP-only)
+ `.keimnsd` (native ternary at native bpw) files plus
`manifest.jsonl`/`index.json` with per-model source repo, file,
SHA-256, license, heretic status, cosine, bpw, seed bytes.
Practical flagship list totals ~89 GB seeded (~81 GB entropy-coded)
— too large for a single release asset on most hosts; ship as
per-model files (1-13 GB each) in a release/library directory with
the manifest, or split archives per model. License notices travel
per model (derivative of source weights): Apache-2.0 (Nanbeige,
Gemma, Granite, Mellum, SenseNova, Spark, Bonsai), MIT (Ornith,
Maple), LFM Open License $10M cap (LFM), NVIDIA OpenMDW (Nemotron),
Qwen/Inkling terms as recorded in docs/revised-flagship-library.md.
Abliterated variants are third-party derivatives; keep their
modification notices. Nothing published without Stanley's say-so.
