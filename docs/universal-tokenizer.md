# Universal tokenizer — cross-tokenizer adapters + byte fallback

The checkpoint-native BPE remains the dense output vocabulary and legacy
training format. KEIMKRN6/7/8 persist a trainable byte/event encoder at Chimera's
input boundary; normal text, GGUF control/EOG events, and opaque source tokens
enter the same recurrence without being converted to unrelated BPE embedding
rows. The full learned universal BPE vocabulary remains a separate tokenizer
prototype. Output versions are additive: v1 is native BPE only; v2 adds virtual
byte targets for online supervision; v3 enables only byte candidates actually
trained as online targets; and v4 scores all 256 byte candidates, including
unseen bytes. In v3 and v4, incomplete UTF-8 is buffered until a complete scalar
can be emitted. The dense BPE head and saved token IDs are unchanged.

The shared input path includes a bounded, process-wide `CommonEventCache`
(`src/keimkern.rs`). It memoizes the lossless mapping from a `UniversalInputToken`
to the `(row_id, identity_byte)` events consumed by Chimera. Keys include the
representation and mapping versions, source-vocabulary fingerprint, token ID,
and full input identity. The cache holds at most 256 entries and tracks up to
256 KiB of estimated entry cost; hits refresh recency, the oldest entries are
evicted, and an entry larger than the budget bypasses caching. It is volatile
(not persisted) and shared only within one process. It does not cache
embeddings, activations, logits, recurrent state, or inference KV state: every
event still passes through the normal Chimera step. Key construction and event
vector cloning still occur, lookups/inserts use one mutex, and performance has
not been benchmarked. This event-mapping cache is distinct from the full learned
universal BPE tokenizer prototype; it does not make that prototype the runtime
tokenizer.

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

- The full learned universal BPE vocabulary described above remains a
  prototype and is not the runtime token format. KEIMKRN6/7/8 instead persist a
  fixed, trainable 773-row input encoder (256 text bytes, 256 opaque bytes,
  three typed control/EOG rows, token-boundary markers, and 256 identity-byte
  rows). The checkpoint header versions input and output representations:
  KEIMKRN6 stores output v1 (native BPE) or v2 (online byte targets), KEIMKRN7
  stores v3 and a 256-bit mask of byte IDs observed as output targets, and
  KEIMKRN8 stores v4 with unrestricted eligibility for all 256 byte IDs.
- Seeded generation, API generation, desktop KeimKern generation, and the
  GGUF bridge now feed byte/event embeddings through the same Chimera
  recurrence. Text token fragmentation does not change the resulting byte
  event stream. GGUF controls/EOG and opaque tokens preserve type, source
  fingerprint, token ID, and raw bytes; they are not mapped through text or
  checkpoint BPE embeddings.
- No dense output rows or saved BPE IDs are added or renumbered. Online full-
  model BPTT uses the persisted common byte/event encoder for context and trains
  its embeddings alongside Chimera. The v2 target codec keeps native BPE IDs
  where possible and represents unseen Unicode as virtual UTF-8 byte IDs scored
  through the same text-byte embeddings. If byte targets were used, v3 can also
  score only those trained byte IDs at runtime; v4 scores every byte ID even
  when no matching byte was supervised. Both versions expose only complete,
  valid UTF-8 as generated text and feed emitted bytes back through common input.
  Unseen Unicode is representable, but coherent generation is not guaranteed.
  The full target round-trips without `<unk>`, while legacy `encode`/`decode`
  methods retain their behavior. KEIMKRN6 v1/v2 and KEIMKRN2–5 remain native-only
  for generation; v3 keeps its saved mask and v4 uses unrestricted byte
  eligibility.
- Legacy KEIMKRN2–7 files remain loadable. API startup and desktop loading
  initialize the input encoder in memory without rewriting the source file;
  desktop Save and online saves persist KEIMKRN6 until byte generation is
  trained, then persist KEIMKRN8 for new unrestricted generation. Existing
  KEIMKRN7/v3 checkpoints preserve their mask and trained-byte-only behavior. The
  byte encoder is fitted to existing native input embeddings during this
  migration and is preserved on subsequent loads.
- `encode_common_text_for_chimera` remains for legacy BPE training/validation
  paths. The experimental `UniversalEmbeddingAlignment` is separate from the
  persisted production encoder.

## GGUF-to-Chimera bridge

The combined-only Pseudo-AI-first GGUF route uses the *existing shared Chimera
recurrence recipe* as an additional token-processing and scoring path. It is
not a second model/checkpoint, and it does not replace the GGUF's native graph.
The GGUF source-token map has three non-interchangeable cases:

- ordinary GGUF token pieces become their literal bytes and each byte is fed
  through the persisted common input encoder; source-token boundaries do not
  alter the byte sequence. The exact-round-trip Keim BPE mapping remains for
  output candidate scoring, not active input ingress;
- control/EOG IDs retain typed identities scoped to the exact GGUF/tokenizer
  fingerprint, without inferring their meaning from printable strings;
- an active ordinary token that is empty, non-UTF-8, or contains a scalar the
  Keim BPE cannot encode keeps its exact source token ID and raw piece bytes in
  an opaque model-token identity. Its source identity and raw bytes enter the
  common event encoder; source-specific readout projection remains for output
  fusion.

The low-rank source-to-Chimera adapters are fit using all selected shared
ordinary-text tuning anchors. Their cosine metrics are in-sample fit diagnostics
only; the runtime does not split or score held-out anchors. The semantic bridge
gate is explicitly blocked until useful semantic generalization is demonstrated.
Opaque does not assign control/EOG semantics or replace an unmappable character
with `<unk>`; it preserves the source identity and exact raw bytes. The common
encoder has distinct trainable opaque-byte and identity-byte rows. GGUF
source-embedding projections remain on the readout path, while the former
route-specific input projections are no longer used to step Chimera.

The runtime steps the complete rendered prompt/history and every generated
token through Chimera, including an EOG token when sampled. Chimera candidate
scores fuse before token selection. Only vocabulary entries explicitly marked
`Unused` are masked; every other candidate must have either a complete BPE
mapping or an exact-row projection, and incomplete candidate fusion fails
closed. The exact-artifact smoke checks generated output, complete candidate
fusion, tuning-only fit metrics, and an actually stepped EOG. Passing confirms
structural wiring/coverage for that file; it does not verify semantic alignment.
A result for Qwen3.5-0.8B does not establish 9B–12B or family support.

The byte-level universal tokenizer, typed GGUF-token identity, and model-specific
low-rank readout interface are related but distinct: the common input encoder
feeds the shared Chimera core and preserves native control-ID semantics. A successful bridge
for one artifact proves only that artifact/checkpoint pair; it does not certify
another Qwen size, a Gemma family artifact, or Seed AI's and Pseudo-AI's other
family-specific adapters. Common ingress is shared across Seeded/API and GGUF
paths, and online BPTT uses that persisted input encoder plus a virtual-byte
fallback for missing BPE scalars. KEIMKRN7/v3 remains limited to its persisted
trained-byte mask, while KEIMKRN8/v4 enables all byte IDs without adding an
output head. The integrated recurrent/optimizer GPU path—including RTX 3070
execution—remains unvalidated.
