# JEPA into universal tokenizer + TTT bridge

Stanley (2026-12-12 15:00 PST): universal tokenizer + TTT bridge
compose — tokenizer solves vocabulary mismatch statically (adapters
172–348 KiB/expert, byte fallback lossless), TTT bridge learns
residual-dialect translation online (2.21 MB fast-weight state).
See if JEPA fits. Spike: `src/jepa_bridge.rs` (standalone, tests
6/6), ablation `examples/jepa_bridge_ablate.rs`. Nothing pushed;
lib.rs wiring at integration (parallel rounds own that file).

## Where JEPA could fit

| Surface | JEPA form | Hypothesis |
|---|---|---|
| Universal embeddings | Masked-span prediction over universal token embeddings (EMA target) | Structured embeddings (topic subspace) are easier for a low-rank adapter/bridge to align than random codes |
| TTT write gating | Prediction energy decides write/skip per chunk | Predictable/redundant chunks skip writes (compute + overwrite saved); novel chunks write under existing safeguards |
| Adapter alignment | Adapted expert state must predict future universal latent, added to delta imitation | Delta imitation caps expert at copying host and inherits teacher noise; latent prediction rewards predictable structure |
| Expert switches | Residual future-state predictor; energy spike = probable switch | Snapshot anchor / reopen gate before bridge overwrites itself |

Design notes: energy decides write/skip, the bridge's inverted
surprise gate still decides step size (measured overwrite failure,
docs/ttt-bridge.md). Predictor is shared across layers, never
per-layer (bytes below). JEPA does not replace byte fallback,
adapters, or delta loss — it shapes embeddings, gates writes, and
adds an alignment term.

## Fixture (synthetic, directional)

D=32, universal vocab 384, 12 topics, bridge rank 8, 3 seeds mean.
Topic-clustered semantic token vectors; expert dialect = random
orthogonal rotation + noise. Latent-state chunk streams for
gating/switches (chunk means carry expert identity). This fixture
embodies the JEPA hypothesis (predictable low-dimensional semantic
subspace); it is mechanism evidence, not a product claim. No PPL
claim — task loss is relative delta MSE, alignment is held-out
cosine. Real proof needs flagship experts + conductor training.

## Results

### 1. Masked-span JEPA embeddings → alignment: WIN (with fixes)

| Arm | cos@10/30/60/120 chunks | loss@120 | tokens to cos 0.5 |
|---|---|---:|---:|
| Random emb + TTT | 0.078/0.252/0.358/0.422 | 1.134 | never |
| **JEPA emb + TTT** | 0.082/0.331/0.457/**0.511** | **0.968** | 2,112 |
| Oracle semantic + TTT | 0.143/0.398/0.510/0.556 | 0.870 | 1,856 |

JEPA embeddings learned topic structure (same/cross-topic cosine
0.12/−0.01 vs random ~0/0) and closed most of the gap to oracle.
Two failure modes found and fixed en route, both instructive:
span-mean targets over a bare embedding table collapse toward the
zero mean (embeddings stayed random, cos identical to random arm —
replicating the neutral embedding-code JEPA in
docs/jepa-keimkern.md); single-token target + unit-norm row
projection (anti-collapse) fixed it. Gradient/update-norm clipping
was required throughout (unclipped scatter diverges).

### 2. Energy-gated TTT writes: PARTIAL — saves writes, signal weak

100-chunk stream: A (70% exact repeats) → B novel → A return.

| Arm | writes | A final | B final |
|---|---:|---:|---:|
| Always write | 100 | **0.228** | 0.263 |
| JEPA energy gate (factor 1.3) | **34.7** | 0.252 | **0.255** |
| Delta-loss gate | 16.0 | 0.252 | 0.275 |
| Random matched writes | 36.7 | 0.244 | 0.254 |

Gate cuts writes 65% and B learning is undamaged, but A-return
relearning is skipped (predictable = already known, until it
isn't), and random matched writes are comparable — the energy
signal is not clearly better than chance at matched writes in
this fixture. Factor sweep: 1.1 → 51 writes, B 0.242, A 0.257;
1.5 → 26 writes, B 0.265. Verdict: keep as compute saver with a
periodic forced write / A-return probe, not as a quality
mechanism. Warmup matters: gate must not starve initial learning
(15-chunk warmup here; 4-chunk warmup never learned A).

### 3. JEPA alignment loss: WIN vs matched compute

Noisy teacher delta, clean future latent, 40 chunks.

| Arm | held cos | delta loss | future energy |
|---|---:|---:|---:|
| Delta only | 0.181 | 1.522 | 1.828 |
| Delta ×2 (matched compute) | 0.256 | 1.365 | 1.639 |
| Delta + JEPA align λ=0.5 | 0.225 | 1.422 | 1.692 |
| **Delta + JEPA align λ=2.0** | **0.348** | **1.174** | **1.356** |
| JEPA align only λ=2.0 | 0.213 | 1.441 | 1.637 |

Alignment beats an extra delta step at equal compute, and
align-only beats delta-only — the latent term carries real
signal, not just extra gradient steps. Caveat: fixture gives
alignment a clean future latent while delta teacher is noisy;
with a clean teacher the margin should shrink. λ needs tuning
per surface; predictor must stay anchored on universal-side
dynamics (not trained on expert states, or it chases the adapter).

### 4. Expert-switch prediction: MODEST WIN

4 phases × 30 chunks alternating experts; detection triggers
anchor snapshot.

| Arm | mean phase loss | final A/B loss | detections |
|---|---:|---:|---:|
| No detector | 0.247 | 0.248 | 0 |
| JEPA switch detector | 0.245 | 0.243 | 1.7/3 |
| Oracle snapshot | 0.245 | 0.236 | 3/3 |

Detector catches ~half the switches and recovers part of the
oracle gain. Relative (scale-invariant) energy was required;
absolute energy masked switches as latent norm decayed. False
alarms cost only a snapshot, so threshold can favour recall.

## Bytes

Fixture D=32: predictor 2,112 B fp16, bridge state 2,048 B/layer,
gate 32 B. Flagship dims, predictor **shared across layers**:
dim 192 full 72 KiB / rank-32 factorised 24 KiB; dim 576 full
649 KiB / rank-32 73 KiB; dim 4096 full 32 MiB / rank-32
520 KiB. Full predictor at flagship dim is not negligible —
ship rank-32 factorised, shared. Embeddings are the universal
table already counted in adapter accounting; EMA copy is
training RAM only.

## Honest verdict

JEPA fits, in three of four surfaces: **alignment loss (strongest),
embedding pretraining (with anti-collapse fixes), switch
detection (modest)**. Energy-gated writes save compute but the
signal barely beats random matched writes here — adopt only with
forced-write safeguards. Composition: universal tokenizer =
common currency, JEPA = predictable-structure objective + energy
signals over that currency, TTT = online fast-weight translation
gated/anchored by those signals. Next real test: flagship expert
pair, adapter PPL with/without alignment term, JEPA-pretrained
universal embeddings from real corpus, switch detection on real
conductor routing traces.
