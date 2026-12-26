# Seedify quality-per-bit frontier

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Question (Stanley, 2026-12-12): shrink the seedified library total
(423 GB @ 3 bpw for the 265 strict-8GB PASS models; ~382 GB after
lossless v3 stacking) without making it stupid.

Method: SmolLM2-135M-Instruct (in library) + SmolLM-135M for
cross-model tests + SmolLM2-360M-Instruct for scale check. Metric is generation quality: perplexity on a fixed
held-out paragraph (original model 22.0) plus greedy generations.
Weight cosine alone is misleading — scalar 3-bit has cosine 0.964 and
still generates garbage.

## Headline findings

1. **3-bit anywhere poisons a small model.** Scalar 3-bit group-64
   everywhere: PPL 622. MLP-only 3-bit: 75.6. Embedding-only: 60.5.
   Attention-only: 36.8. MLP 4-bit + attn/emb 3-bit: 265.7.
   MLP/emb 4-bit + attention 3-bit: 42.7. Full 4-bit: 28.7.
   Sensitivity order: MLP > embedding > attention, and errors compound
   multiplicatively across classes.
2. **Entropy coding is the free win.** 4-bit group-64 symbols have
   measured entropy 3.18 bits + 0.07 scale bits = **3.24 effective
   bpw** at generation-usable quality (PPL 28.7). 3-bit symbols
   entropy-code to 2.09 bpw but quality is garbage at this scale.
   Implemented in `src/seedify_frontier.rs` (range-coded symbols +
   log-scale codes, per-class contexts, sensitivity allocation
   presets, tests 3/3 standalone).
3. **Seed-basis 3 bpw (cos 0.915) is below the generation floor** for
   small models; fidelity round's v2 config reaches cos 0.940 at the
   same bpw — still below scalar-3 cosine (0.964, garbage), so seed
   storage at 3 bpw is a *storage/archive tier*, not a teaching tier.
   6 bpw seed (cos 0.995) generates exactly (teacher round).
4. **Attention stripping needs the conductor, full stop.** Zeroing
   attention (strip proxy, no Chimera conductor): PPL 47,052.
   Keep-1-in-4: PPL 17,773. The MLP experts alone carry knowledge but
   no token mixing; Chimera recurrence must supply mixing + adapters
   must bridge residual bases (combined-intelligence round measured
   cross-model layer cosine 0.0016 — no free stitching).
   Size prize if conductor works: attention is 11–23% of params in
   measured library models (Gemma-3-270M 11%, LFM ~17–23%,
   Granite/SmolLM ~20–22%, Falcon-H1 hybrid ~50% recurrent).
   At ~17–20% library-wide: **strip-all saves ~72–85 GB** of 423 GB,
   keep-1-in-4 saves ~54–64 GB. Flagship-only-attention is between.
5. **Net-gain hypothesis (multi-model MLP experts > attention loss)
   is FALSE without trained adapters, unproven with them.**
   SmolLM+SmolLM2 soup at full precision: PPL 1,378,816.
   Alternating SmolLM MLP layers inside SmolLM2: PPL 6,499,482.
   Same dims, same family, still different residual bases — the
   adapter/conductor is not an optimization, it is the whole ballgame.
   Knowledge-level dedup via soup+delta is likewise dead at weight
   level; delta coding only helps true forks (v3 measured 0.84).

## Frontier table (SmolLM2-135M unless noted)

| Config | Eff. bpw | Library GB* | PPL | Generation |
|---|---|---|---|---|
| Original | 16 | 2,258 | 22.0 | coherent |
| Seed 6 bpw | 6.0 | 847 | ~orig | exact (teacher round) |
| Scalar 4-bit g64 entropy-coded | 3.24 | 457 | 28.7 | usable |
| MLP/emb 4b + attn 3b entropy | ~3.01 | 425 | 42.7 | degraded |
| Seed 3 bpw v3-entropy (0.91x) | 2.73 | 382 | garbage | garbage |
| Seed 3 bpw | 3.0 | 423 | garbage | garbage |
| Scalar 3-bit g64 entropy | 2.09 | 295 | 622 | garbage |
| Attn stripped, no conductor | 2.41 | 340 | 47,052 | none |

*Library GB = 423.2 GB × bpw/3, 265 PASS models, 1,128.5B params.

## Honest floor

At 135M scale there is no generation-usable tier below ~3.0 effective
bpw, and the comfortable tier is 3.24 bpw entropy-coded 4-bit — i.e.
*above* the current 423 GB, not below it. Shrinking below 382 GB at
equal quality requires one of: (a) larger models tolerating 3-bit
(known for 7B-class GGUF Q3; SmolLM2-360M still fails: orig PPL
18.6, scalar3 421.9, scalar4 27.1 — scale to 360M does not rescue
3-bit, threshold is higher), (b) calibration
(GPTQ/AWQ) closing the 3-bit gap, (c) attention stripping with a
working Chimera conductor + trained adapters (−72–85 GB), or
(d) accepting archive-tier quality for non-flagship models and
usable-tier only for flagships/teachers.

Recommended tiering: flagships/teachers at entropy-coded 4-bit
(3.24 bpw, usable) or seed 6 bpw for exact teaching; bulk library at
seed 3 bpw + v3 entropy (382 GB archive); attention-strip only after
conductor adapter spike proves net gain at equal working-set bytes.

## Implemented

`src/seedify_frontier.rs` — entropy-coded scalar tier, sensitivity
allocation presets (`usable`, `compact`), class fractions,
strip-saving accounting. Standalone tests pass
(`rustc --test src/seedify_frontier.rs`, 3/3). lib.rs/CLI wiring
deferred while parallel rounds edit those files.

## Not measured / open levers

GPTQ/AWQ calibration, product-VQ, pruning+seedify, low-rank+seed
hybrid, and residual second-stage runs timed out under parallel
round load (host load 10+ on 4 cores) and are not claimed here.
Calibration is the most promising open lever: it directly targets
the MLP sensitivity that poisons 3-bit. Embedding vocab pruning is
bounded by embedding fraction (21% at 135M, 13% at 360M, 67% for
Gemma-3-270M — worth it only for embedding-dominated models).
