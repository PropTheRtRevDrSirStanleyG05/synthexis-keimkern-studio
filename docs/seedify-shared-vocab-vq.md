# Shared embeddings, vocab pruning, product VQ, context entropy

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Question (Stanley, 2026-12-12): shrink the seedified library
(~262 GB raw / ~238 GB entropy-coded / ~195 GB attention-stripped;
goal 50–100 GB; min 3 bpw non-native, native at native bpw, library
kept, multiple companies) via (1) shared embeddings across same-vocab
models, (2) vocab pruning, (3) product VQ / shared codebooks,
(4) hyperprior/context entropy beyond v3's 0.910.

Method: the 18 seedified library files (2.30 GB payload) + enumeration
(265 PASS, 1,128.5B params) for accounting; SmolLM2-135M 6 bpw teacher
reconstruction (numpy Llama forward + byte BPE; greedy generation
sanity-checked; PPL 48.7 on a fixed 188-token English paragraph —
relative numbers only, frontier doc's paragraph differs) for quality;
real .keimseed payloads for entropy. Host heavily contended by
parallel rounds throughout; several runs OOM-killed and resumed.

## Headline table

| Lever | Measured effect | Library GB (of 262) | Quality cost | Verdict |
|---|---|---|---|---|
| Exact embedding dedup (content-addressed) | 0 B saved of 503 MB emb payload in 18 files | ~0 | none | implement (free), expect ~nothing |
| Canonical embedding per same-shape group | upper bound 42% of emb bytes in 18 files; swap cos 0.031, PPL 48.6→7.2e15 | ≤ ~10 GB upper bound, **unusable** | catastrophic | **dead** |
| Canonical + linear adapter (576×576) | emb cos 0.031→0.791, PPL 48.6→8,700 | same bound, unusable | catastrophic | **dead** at this fidelity |
| Canonical + XOR delta (lossless) | delta factor 0.93 (retrained gens) vs 0.89 entropy-coding own emb; 0.82–0.90 true forks | ~0 gens; small forks | none | fork-only, already in v3 |
| Vocab pruning keep-16k/49k (SmolLM2) | coverage 90.9% of English targets; PPL-covered 48.6→70.1 (input UNK damage) | emb-dominated models only (below) | lost tail tokens | niche: Gemma-class only |
| **Product VQ d=4 K=4096 @3 bpw** | emb cos **0.984** MSE 0.00061 vs scalar3 0.938/0.00253, scalar4 0.987/0.00050, seed3 ~0.915 | quality lever, not size: ~scalar4 quality at 3 bpw | — | **promising, needs PPL run** |
| PQ shared codebook + per-tensor scale | emb-trained codebook on MLP gate: cos 0.977 (raw transfer 0.963, scalar3 0.964) | codebook 32 KB f16 amortized library-wide | — | shared codebook works |
| RVQ d=8 3×256 @3 bpw | emb cos 0.982 MSE 0.00067; gate transfer 0.948 | same | — | ≈PQ on emb, worse transfer |
| Context entropy beyond v3 | ideal 42.4–42.6 vs 42.7 bits/block order-0 (**~0.5% relative**) | 238→~237 GB | none (lossless) | implement, small |
| Closing v3 adaptive gap (0.910→ideal ~0.888) | order-0 ideal measured 0.884–0.890 on emb payloads | 238→~232 GB if recovered | none | bigger than contexts |

None of these four levers reaches 50–100 GB. The only one that moves
the quality-per-bit frontier is product VQ: if its cosine advantage
survives to PPL (unmeasured — see blockers), 3 bpw stops being
archive-tier, which changes what the 262 GB *means*, not its size.

## 1. Shared embeddings across same-vocab models

Same-vocab groups are large (enumeration: Qwen 34 PASS, Gemma 24,
Granite 25, LFM 23, RWKV 18…; 154 of 265 models share family+size
with a sibling, duplicate-copy params = 39.7% of library params).
Measured embedding shapes in the 18 files: LFM2-family 65536×1024
(×5 files), SmolLM/SmolLM2 49152×576 and 49152×960 (×2 each),
SmolVLM/SmolDocling 49280×576 (emb+head ×2 files), Gemma-3
262144×640, Granite 100352×{1024,576}, LFM3 128000×2048, Falcon-H1
32768×512, RWKV-7 65536×1024 emb+head. Embedding payload is 503 MB
= 21.9% of payload in these small models; library-wide (params
dominated by 7–9B models, emb ≈6–13% tied/untied) estimate ~10% of
bytes ≈ 26 GB of 262 GB. Canonical one-per-shape upper bound:
42% of emb bytes in the 18 files, ~10 GB library-wide at 10% emb
fraction × 39.7% duplicate fraction.

**But the embedding matrices are not shared in any usable sense:**

- Exact dedup: hashing every tensor payload in the 18 files, total
  exact-duplicate saving is 0.05 MB of 2,296 MB (three small RWKV
  time-mix tensors); embedding dedup saving is **0 bytes** — not even
  tied emb/head pairs (SmolVLM, SmolDocling store both, payloads
  differ) or LFM2/LFM2-VL forks.
- Bare swap: SmolLM-135M embedding (same 49152×576) into SmolLM2-135M:
  cosine 0.031, row-cosine 0.030, PPL 48.6 → 7.2×10^15 (NLL 36.5);
  head-only swap NLL 27.0. Same vocab + same shape ≠ same embedding;
  residual bases differ, consistent with frontier soup results.
- Canonical + per-model linear adapter A (576×576 = 332k params,
  1.2% of the embedding): least-squares alignment lifts cosine to
  0.791 (rank-32/64/128: 0.712/0.724/0.742), PPL still 8,700.
  Linear stitching does not recover a generation-usable embedding.
- Lossless delta vs canonical: XOR-stream entropy factor 0.932–0.934
  for retrained generations (SmolLM↔SmolLM2) — *worse* than
  entropy-coding the model's own embedding (0.890); 0.82–0.90 for
  true forks (SmolVLM↔SmolDocling 0.823, LFM2↔LFM2-VL 0.869),
  already covered by v3 fork deltas.

Implemented: `EmbeddingStore` in `src/seedify_shared_vocab.rs` —
content-addressed intern with shape keying, refcounts, exact
bytes-saved accounting, and `canonical_upper_bound_saved()` so the
(unusable) bound is computed, not assumed. Expect ~0 GB; it is free
insurance for true verbatim forks, nothing more.

## 2. Vocab pruning

SmolLM2-135M, keep first-N token ids (BPE merge order ≈ frequency),
188-token paragraph, full PPL 48.7:

| Keep | Target coverage | Prob. mass outside keep | PPL, output-mask only (oracle-covered) | PPL-covered, pruned inputs→mean emb |
|---|---|---|---|---|
| 4,096 | 69.0% | 25.3% | 37.0 | — |
| 8,192 | 80.7% | 16.1% | 41.5 | — |
| 16,384 | 90.9% (87.5% on 97-token subset) | 7.5% | 45.3 | **70.1** (subset, baseline 48.6) |
| 32,768 | 97.9% | 2.1% | 47.8 | — |
| 49,152 (full) | 100% | 0 | 48.7 | 48.7 |

Output-side masking alone *lowers* PPL on covered targets
(renormalization over a smaller vocab); the real costs are (a)
coverage — pruned tokens cannot be generated and tail words are
exactly the rare/multilingual/code tokens, (b) input-side damage
when pruned input tokens map to UNK/mean (PPL-covered 48.6→70.1 at
keep-16k). Byte-fallback tokenization would fix (b) partially and
is unmeasured.

Accounting (`prune_accounting` / `prune_model_saving` in the module):
saving = emb_fraction × (1 − keep/vocab). Worth it only where
embedding dominates: Gemma-3-270M (emb 62.6% of params) keep-32k/262k
saves ~55% of the model but deletes most of its multilingual tail;
SmolLM2-135M (21%) keep-16k/49k saves 14% of model; a tied 7B
(emb ~6.5%) keep-32k/128k saves ~4.9%. Library-wide at ~10% emb
fraction, pruning every model to 1/3 vocab saves ~17 GB of 262 GB
at severe coverage cost — a scope/quality decision, not a free win.
For archive/teaching tiers the tail *is* knowledge; recommend
against except embedding-dominated small models kept for English-only
use, with byte fallback.

## 3. Product VQ / shared codebooks

Real tensors from the SmolLM2-135M 6 bpw reconstruction; subvectors
along the row; k-means trained on 30k sampled subvectors, 5 Lloyd
iters (undertrained — numbers are a floor); evaluated on 100k
held-out subvectors. Equal rate 3 bpw unless noted; index entropy
gives effective bpw after entropy-coding indices. Codebook d=4
K=4096 is 4096×4 f16 = 32 KB, shared library-wide.

| Method @bpw | Emb cos / MSE | MLP gate15 cos / MSE | Eff. bpw (index entropy) |
|---|---|---|---|
| Seed3 (frontier, whole model) | ~0.915 / — | ~0.915 / — | 3.0 (2.73 v3-coded) |
| Scalar3 g64 | 0.938 / 0.00253 | 0.964 / 0.00285 | ~2.1 (frontier) |
| Scalar4 g64 | 0.987 / 0.00050 | 0.993 / 0.00057 | ~3.24 (frontier) |
| **PQ d=4 K=4096, emb-trained** | **0.984 / 0.00061** | 0.963 / 0.00291 raw transfer; **0.977 / 0.00179** with per-tensor scale | 2.98 emb / 2.89 gate |
| PQ d=2 K=64, emb-trained | 0.975 / 0.00094 | 0.957 / 0.00341 | 2.93 / 2.92 |
| RVQ d=8 3×K256, emb-trained | 0.982 / 0.00067 | 0.948 / 0.00435 | 2.96 / 2.96 |
| PQ d=4 K=4096, gate-trained | — | **0.980 / 0.00149** | 2.98 |

PQ at 3 bpw matches scalar4 cosine on the embedding and beats
scalar3 everywhere measured; the shared-codebook story works *with*
a per-tensor scale factor (std ratio), not raw. This is the first
3 bpw method measured here whose cosine is in the generation-usable
scalar4 band (0.98+) rather than the garbage band (seed3 0.915,
scalar3 0.938–0.964). Cosine is not PPL — frontier showed scalar3
cos 0.964 still generates garbage — so the decisive next experiment
is PQ-quantize the whole SmolLM2-135M at 3 bpw and measure PPL vs
scalar4-entropy 28.7 / scalar3 622 (frontier paragraph). That run
did not fit this round's contended host (each numpy forward ~3–4 min,
repeated OOM kills); it is the top follow-up.

Implemented: `ProductQuantizer` (Lloyd training, encode/decode,
index entropy, codebook bytes) and `ResidualQuantizer` in
`src/seedify_shared_vocab.rs`, standalone tests pass.

## 4. Hyperprior / context entropy beyond v3

Train/test split (first/second half of blocks) cross-entropy on real
payloads; v3 order-0 ideal for comparison. Bits per 48-bit block:

| Payload | Order-0 | Best context combo | Factor order-0 → context |
|---|---|---|---|
| SmolLM2 emb (1.77M blocks) | 42.73 | 42.50 (scale\|cand + q\|scale,prev-q) | 0.890 → 0.885 |
| Gemma-3 emb (2M blocks) | 42.62 | 42.37 | 0.888 → 0.883 |
| LFM2 emb (2M blocks) | 42.69 | 42.52 | 0.889 → 0.886 |
| LFM3 emb (2M blocks) | 42.44 | ~42.3 (scale\|cand 3.92 vs 4.19 order-0 class) | 0.884 → ~0.881 |
| SmolLM2 MLP down (55k blocks) | 42.65 | contexts overfit at this size (cand\|above 9.10) | 0.889 → — |
| SmolLM2 attn q (21k blocks) | 43.37 | overfit | 0.904 → — |

Context gains by stream: scale|candidate −0.09…−0.28 bits,
coeff|(scale-bucket, prev-coeff) −0.10…−0.17 bits over 8 coeffs,
candidate spatial context only on the Q8-sourced SmolLM2 file
(7.69 vs 7.98 shuffled control; no gain Gemma/LFM — not general).
Candidate stream is near-uniform by seed-search design and
coefficients are near-memoryless: there is no hyperprior headroom
of consequence. Total context gain ≈0.5% relative ≈ 1 GB on 238 GB.

The larger lossless gap is v3's shipped adaptive factor 0.910 vs
measured order-0 ideal 0.884–0.890: closing it (static two-pass
tables / faster adaptation / larger blocks per stream) is worth
~5–6 GB, ~5× the context gain. Implemented here:
`context_compress_payload` / `context_decompress_payload`
(candidate order-0, scale|candidate, coeff|(scale>>5, prev-coeff),
one interleaved adaptive range stream) with roundtrip tests; its
adaptive overhead vs the ideal above is unmeasured on a full file
(host contention) and should be benchmarked against v3's coder
before adoption.

## Implemented

`src/seedify_shared_vocab.rs` (standalone, `rustc --edition 2021
--test`, 4/4): context entropy coder, `EmbeddingStore`,
prune accounting, `ProductQuantizer`, `ResidualQuantizer`.
Measurement script: `examples/shared_vocab_vq.py`.
lib.rs/CLI wiring deferred while parallel rounds edit those files.

## Blockers / not measured

- **PQ whole-model PPL** (the decisive number): needs ~30 tensor
  PQ encodes + forward on an uncontended host, or the Rust PQ wired
  into a quantize path. Cosine says promising; frontier says cosine
  is not sufficient.
- Context coder actual factor on a full .keimseed vs v3 0.910
  (ideal-only numbers above).
- Vocab pruning with byte fallback; keep-set by corpus frequency
  rather than token-id order; Gemma-class pruning PPL.
- Adapter sharing with *trained* (not least-squares) adapters is
  the conductor round's question; least-squares is dead.
- Library emb fraction (~10%) is an estimate from measured small
  files + known large-model configs, not an enumeration field;
  enumeration has no vocab/hidden columns.
