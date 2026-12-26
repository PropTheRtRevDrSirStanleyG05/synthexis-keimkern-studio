# Seedify library compression at 3bpw quality (measured 2026-12-11)

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley decision: stay at 3bpw; compression from lossless/near-lossless
stacking only. Library: 265 PASS models, 1,128.5B params, 423.2GB @3bpw.
Measurements on the 15 seedified library files (1.48GB, sampled payloads;
host heavily contended by parallel seedify).

## Measured table

| Technique | Size factor | Cosine cost | Verdict |
|---|---|---|---|
| Entropy coding (transposed streams, arithmetic) | **0.910** (real 6MB payload; ideal 43.68/48 bits/block) | 0 (lossless) | **Implemented v3** |
| Candidate stream entropy | 7.98/8 bits (near-uniform) | — | no gain there |
| Scale stream entropy | 5.19/8 bits, 79 distinct codes | — | main entropy win |
| Coefficient entropy | 3.81/4 bits each, zero-frac ~10.5% | — | modest win |
| Exact tensor dedup | ~0 in current 15 (emb/head hashes differ even when tied shapes) | 0 | index implemented; gains only where forks share tensors verbatim |
| Exact 6B block dedup | block-same fraction ~0.0000 between generations | 0 | no gain |
| Chunk dedup | same as tensor dedup at chunk granularity | 0 | implemented; helps true forks |
| Delta XOR (true fork LFM2->LFM2-VL) | 0.837-0.851 of payload | 0 (lossless) | implemented; use only for shared-base forks |
| Delta XOR (retrained generations) | 0.92-0.99 | 0 | not worth complexity |
| Weight correlation, generations | cos 0.008-0.052 | — | soup/delta/prediction dead for retrained gens |
| Weight correlation, true fork | cos 0.546 (shared text model) | — | soup+delta viable there |
| Shared library-wide basis | already the design (one master seed, candidate basis universal; only coefficients stored) | 0 | nothing to add |
| Coefficient transform (DCT etc.) | coeff cross-correlation mean 0.0036, max 0.025 | — | no decorrelation headroom; rejected |
| Cross-model coefficient prediction | candidate-same 0.4% (gens) / 39% (true fork) | — | fork-only, covered by delta |
| Sparse alpha (drop min coeff) | error energy ratio 0.0055 vs reconstruction | near-lossless reference | not adopted (quality floor) |
| int3/int2 coefficients (reference) | err energy 0.038 / 0.140 | quality loss | rejected per 3bpw decision |
| Vision exclusion | SmolDocling vision = 32.6MB of 96.5MB (34%); LFM VL GGUFs contain no vision tensors at all | capability loss | accounting only, not lossless |
| Raw tensors (norms/biases) | 0.13% of library bytes | — | already minimal |
| Better seed search (256->4096 cand) | +4 bits/block = +0.25bpw stored (candidate ~uniform, entropy coding can't hide it) | cosine gain unmeasured (sources deleted) | configurable later; trades size for quality, wrong direction here |
| Sensitivity allocation @ fixed avg 3bpw | size-neutral by construction | quality gain plausible (embeddings are 18-62% of small-model payload) | design noted; wiring deferred to seedify.rs owner (parallel edits) |

## Combined estimate, full 3bpw quality

- Entropy coding alone: 423.2 x 0.910 = **~385GB**
- \+ fork deltas/dedup (assume ~10% of library is true shared-base forks
  at extra 0.84/0.91 factor): **~382GB**
- \+ vision-tower exclusion (~5% library-wide, capability loss, optional):
  ~363GB

**Honest floor: 50-100GB total is not reachable at 3bpw quality.**
100GB would require ~0.78bpw effective, 50GB ~0.39bpw — both far below
the 1bpw mode Stanley rejected as probably unusable. Lossless stacking
buys ~10%, not 4-8x. The remaining levers are scope (subset of 265),
storage (~385GB), or quality (bpw) — in that order of preference.

## Implemented (src/seedify_v3.rs, standalone, 4/4 tests)

- Adaptive arithmetic coder + transposed symbol streams
  (`compress_payload`/`decompress_payload`), verified bit-exact on a real
  6MB SmolLM2 payload: factor 0.9101.
- `DedupIndex` content-addressed blob store + chunk intern/reconstruct.
- `delta_encode`/`delta_decode` fork XOR blobs.
- v2 readability preserved (v3 is a container around v2 payloads; no
  re-seedification needed). Wiring into lib.rs/keimseed CLI deferred:
  parallel agents hold uncommitted edits in those files.

## Unimplemented with blockers

- Sensitivity allocation wiring + seed-search candidate scaling: need
  seedify.rs changes (parallel-owned) and source weights for cosine
  measurement (deleted after seedify; re-download one flagship to tune).
- Soup+deltas per family: only valid for shared-base forks (measured);
  family-wide soup of retrained generations would destroy quality.
  Delta path implemented covers the valid case.
- Distill-then-delete: excluded by Stanley decision; library kept.
