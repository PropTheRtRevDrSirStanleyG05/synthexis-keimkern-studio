# Universal tokenizer — cross-tokenizer adapters + byte fallback

Stanley decision (2026-12-12): most efficient option. **Core BPE stays**
(KeimKern is BPE token-level; byte-level is Orion by STANBEYOND, separate).
The universal layer is common currency *above* the core so Orion-Synthexis
experts with diverse vocabs (Gemma/Qwen/LFM/Ornith/...) share one token
space through the conductor without retraining anyone's tokenizer.

## Design

- **Universal vocabulary** (`src/universal_tokenizer.rs`): 256 raw bytes +
  4 specials + learned byte-pair merges. No `<unk>` ever — any text, code,
  or media bytes encode/decode **losslessly**, including invalid UTF-8.
  This is the byte fallback: any expert token or arbitrary bytes transfer
  exactly.
- **Cross-tokenizer adapter per expert** (the efficient part):
  - Embed adapter: core hidden (192) → expert hidden via residual identity
    (truncate/pad) + low-rank correction (rank 32). Zero-init = identity,
    training learns the correction. Token rows mean-pool-initialized from
    universal embeddings (anchor tokens shared verbatim).
  - Head adapter: expert logits → universal logits by token mapping
    (max-aggregation onto first universal id), no learned params.
  - Mapping cache expert→universal ids is regenerable from vocabs;
    stored adapter is only the low-rank matrices.
- **Token healing**: prompt suffix backtracked to a universal boundary,
  continuation constrained to tokens extending the healed prefix.
- **Super-tokenizer union** evaluated and rejected as primary: union of
  flagship vocabs is 500k+ rows of embedding/head per expert — the adapter
  is kilobytes. Union/anchor statistics still computed for alignment.

## Measured

Bench: `examples/universal_tokenizer_bench.rs` (repo docs+src corpus,
held-out eval slice; SmolLM2-135M real vocab, byte-BPE markers decoded
approximately). Numbers from bench run — see commit/report.

- Sequence overhead at matched 2048 vocab, held-out 100k chars:
  core BPE 38,890 tokens (26 unk) vs universal 41,921 (**+7.8%**, merges
  trained on 250KB) and 38,440 (**−2.8%**, merges trained on 800KB,
  earlier corpus snapshot). Training-corpus size matters; universal is
  lossless with zero unk in both. Serialized universal vocab ~28–31 KB.
  4096/8192 runs timed out under parallel host load — not claimed.
- Adapter matrices rank-32 (core 192): Spark-class 172 KiB, Mellum
  268 KiB, Gemma-31B-class 348 KiB, Qwen-27B-class 332 KiB — vs expert
  embed/head 742–2,688 MiB f16, i.e. **0.013–0.026%** per expert.
- Tests 8/8 standalone: lossless arbitrary bytes/invalid UTF-8, expert
  mapping + byte fallback, unk counting, healing, union/stitching math,
  mean-pool init, adapter identity/bytes/head mapping.

## Training implications

- Core training unchanged (BPE). Universal layer trains merges once on
  representative corpus; adapters train with conductor/TTT bridge loss.
- Distillation across tokenizers becomes sequence-level via bytes:
  teacher text → universal ids → core, no vocab intersection needed.
- Cascade/HDC/retrieval tiers can key on universal ids for all experts.

## Limits / next

- Module standalone; lib.rs/GUI wiring at integration (parallel rounds own
  lib.rs). GUI: tokenizer panel showing universal vocab, per-expert adapter
  bytes, anchor fraction, healing demo — wiring pending.
- Adapter quality (PPL after projection) unmeasured — needs conductor
  training run; identity-init + mean-pool is the starting point.
- Expert vocab extraction for Gemma/Qwen/LFM flagship tokenizers pending
  their downloads; SmolLM2 measured as proxy.
