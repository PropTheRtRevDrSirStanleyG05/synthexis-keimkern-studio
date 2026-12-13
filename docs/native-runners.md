# Native runners / GGUF export for seeded native models

Stanley 2026-12-12. Fastest honest runnable path for the four
native-bpw seeded models (`.keimnsd`): **export back to GGUF**
(exact original packing, or stock-llama.cpp packing where one
exists), plus a **native Rust BitNet runner** proving generation
end-to-end from the seeded file. No Bonsai/Maple native runner is
claimed: qwen35+GDN+Hadamard and Maple MoE/SWA graphs are not
implemented here.

Code: `src/native_export.rs` (export/verify/sample),
`src/bitnet_runner.rs` (BitNet runner + BPE), CLI
`examples/native_export.rs` (standalone `#[path]` includes;
lib.rs registration deferred while parallel rounds edit it).
Build/run:

```
rustc --edition=2021 -O -C target-cpu=native examples/native_export.rs -o native_export
./native_export info   <model.keimnsd>
./native_export sample <model.keimnsd>
./native_export export <model.keimnsd> <out.gguf> exact|stock
./native_export verify <model.keimnsd> <out.gguf>
./native_export run-bitnet <model.keimnsd|exact.gguf> "<prompt>" <n> [--chat]
```

Tests: `rustc --edition=2021 --test examples/native_export.rs`
— 12/12 pass (encoder round-trips all types incl. Q2_0 reblock and
all 243 trit tuples; synthetic GGUF -> seed -> export exact+stock
-> verify, incl. multi-chunk I2_S; BPE round-trip; plus the
pre-existing native_lowbit/native_seed suites). Bug found+fixed:
binary Q1_0 seeding mapped codes {-1,+1} to symbols {0,2} with
alphabet 2 (panic/corruption); now {0,1}. No binary .keimnsd
exists in the library, so no stored file changes meaning.

## Inventory (from .keimnsd headers/metadata)

| Model | Arch | Tensors | Weights | Native tensors | Dense | Hadamard |
|---|---|---:|---:|---|---|---|
| BitNet b1.58 2B4T | bitnet-b1.58 | 332 | 2,412,820,480 | 210x I2_S (36) | F16 tied emb 128256x2560, 121x F32 norms (incl. attn/ffn sub-norms) | 0 |
| Ternary Bonsai 2 9B | qwen35 (32 blk, 24 GDN + 8 attn) | 427 | 8,953,803,264 | 202x PTQ1_0 (143) | 225x F32 (norms, ssm_a/alpha/beta/conv1d/dt) | 201 folded + 1 inverse (emb), block 4096, sign widths 4096/12288 |
| Maple-Preview 20B-A1B | maple (24 blk, 256 experts top-8, SWA-512 3:1) | 291 | 20,214,030,336 | 168x TQ1_0 (34) | F16 emb+head 151936x2048, 121x F32 | 0 |
| Ternary Bonsai 2.5 27B heretic | qwen35 (64 blk, 48 GDN + 16 attn) | 851 | 26,895,998,464 | 402x PTQ1_0 (143) | 449x F32 | 401 folded + 1 inverse, block 1024, sign widths 5120/6144/17408 |

## Export modes

- **exact**: original tensor types + metadata KV bytes verbatim.
  Codes, f16 scale bits, dense bytes, metadata bit-exact (checked
  per chunk during export and by independent `verify`). Only
  tensor offsets/padding and the choice among duplicate base-3
  byte encodings may differ from the source GGUF.
- **stock**: reblock to upstream-llama.cpp types, metadata
  (incl. `prism.hadamard.*`) verbatim:
  - PTQ1_0/PQ2_0 g128 -> **Q2_0** (type 42, g64, scale duplicated
    per half-group, codes exact). Upstream llama.cpp **b11556+**
    merged the Hadamard activation runtime
    (ggml-org/llama.cpp#29600, Oct 2026); Q2_0 is PrismML's
    stock-runnable Bonsai packing. Older builds load it and emit
    gibberish (no Hadamard runtime) — version matters.
  - I2_S -> **TQ2_0** (type 35, g256): codes exact, per-tensor
    f32 scale rounded to f16 per block (max rel. error reported
    by export/sample; ~1e-4 scale). Upstream ships TQ2_0
    format/kernels and the bitnet-b1.58 graph (converter gaps
    upstream are why TQ2_0 GGUFs are usually fork-made); not
    load-tested here — no llama-cli on this host.
  - Arch `maple`: stock export **refused**. The `maple`
    architecture/graph exists only in the DeepGrove
    (deepgrove-ai/llama.cpp) / stamsam forks; upstream rejects
    `unknown model architecture: 'maple'` at any tensor type.

## Arch-support verdict per model

| Model | exact export runs on | stock export runs on |
|---|---|---|
| BitNet 2B4T | bitnet.cpp fork (I2_S type 36 is unused in upstream ggml; upstream cannot load it) | TQ2_0: upstream llama.cpp (inferred, see above; untested here). Native Rust runner below also runs it. |
| Bonsai 2 9B | PrismML llama.cpp fork (PTQ1_0 143 unknown upstream; PR #29672 open) | Q2_0: upstream llama.cpp b11556+ |
| Bonsai 2.5 27B heretic | PrismML fork (same) | Q2_0: upstream b11556+ (7.67 GB class; tight on 8 GB VRAM, partial offload) |
| Maple-Preview | DeepGrove/stamsam fork (arch + TQ1_0 graph) | none — refused |

Sources: PrismML formats doc (docs.prismml.com/download/formats),
ggml-org/llama.cpp#29058/#29077/#29600, DeepGrove Maple fork +
ggml-org/llama.cpp#26766, bitnet.cpp I2_S fork notes. Repo doc
`docs/native-lowbit-models.md` already recorded PTQ1_0/PQ2_0 as
Prism-private and Maple as fork-only; web checks above are the
2026-12-12 update (Q2_0+Hadamard merged upstream).

## Measured runs (this host: 4 cores, 1.5 shared CPU quota,
## heavy parallel-agent contention, load avg 12-19)

Wall times are contention-dominated (user CPU ~2m25s for the
BitNet export vs 11m04s wall); peak RSS is the meaningful number.

- BitNet exact export: in 980,398,658 B -> out **1,187,801,280 B**
  (exactly the original GGUF size in native-lowbit-models.md),
  663.78 s wall, **peak RSS 157,652 KiB** (streaming, bounded),
  source_fnv be9024d78475d605, output_fnv ccaa1ffa11783e28,
  sha256 b5495fdb2ab8ebdfcee3f821dd1ad74a5a52d82f4a8b6d57573566725c98fe84.
  Exported file was written to /var/tmp (workspace disk quota was
  exhausted by parallel work) and deleted after verify; re-run
  the export command to materialize it.
- BitNet verify (independent re-open): metadata/codes/scales/
  dense all exact, native cosine **1.000000000000**, 554.89 s
  wall, peak RSS 145,636 KiB.
- BitNet generation (native Rust runner, directly from
  .keimnsd via packed cache /var/tmp/bitnet-cache.bin
  1,177,682,768 B, file-backed matvecs): prompt
  "The capital of France is" ids [128000, 791, 6864, 315, 9822, 374]
  greedy 20 tokens -> " Paris. Paris is a city that is known for
  its rich history, culture, and architecture. It" — coherent,
  semantics (sub-norms, ReLU^2, NEOX RoPE) confirmed by output.
  Load+cache-build 900.63 s wall, generation 398.61 s wall
  (0.05 tok/s wall under contention; user CPU total 3m23s),
  peak RSS 788,448 KiB (cache-build embedding transient;
  generation itself is file-backed). Cache reuse skips decode.
- Sample checks (smallest native tensor per type, real data,
  exact+stock re-encode/decode): all codes/scales exact, cosine
  1.000000000000 (BitNet stock TQ2_0 cosine 0.999999999991 from
  f32->f16 scale rounding, scale 1.7940564 on attn_k sample).
  Projected exact export sizes match the original source GGUF
  sizes exactly for all four models (BitNet 1,187,801,280;
  Bonsai 9B 1,997,486,976; Maple 5,431,316,000; Bonsai 27B
  5,993,834,848). Projected stock sizes: BitNet TQ2_0
  1,204,076,160; Bonsai 9B Q2_0 2,556,640,128; Bonsai 27B Q2_0
  7,673,194,848; Maple stock refused.

Full Bonsai/Maple exports were **not** run in-session: 9-27B
codes at this host's contended throughput (BitNet 2.4B weights
took ~11 min wall) plus workspace quota exhaustion made them
multi-hour; encoder correctness on real Bonsai/Maple tensors is
proven by `sample` above and the synthetic full-path tests.
Projected sizes are deterministic from inventory (sample output).
On Stanley's RTX 3070 machine (uncontended), export is a
CPU streaming job; then e.g.:

```
./native_export export Ternary-Bonsai-2-9B.keimnsd bonsai9-q2_0.gguf stock
./native_export verify Ternary-Bonsai-2-9B.keimnsd bonsai9-q2_0.gguf
llama-cli -m bonsai9-q2_0.gguf -ngl 99 -fa on -c 8192 -p "Write a haiku about ternary weights."
./native_export export Maple-Preview-20B-A1B.keimnsd maple-tq1_0.gguf exact
# Maple: build deepgrove-ai/llama.cpp fork, then llama-cli -m maple-tq1_0.gguf -ngl 99
./native_export export Ternary-Bonsai-2.5-27B-heretic.keimnsd bonsai27-q2_0.gguf stock
llama-cli -m bonsai27-q2_0.gguf -ngl 99 -fa on -c 4096   # partial offload on 8 GB
```

## BitNet native runner

`src/bitnet_runner.rs`: RMSNorm, ternary I2_S matvecs (packed,
4-thread row parallel), NEOX RoPE (theta 500000), GQA 20/5,
attn_sub_norm before o-proj, ReLU^2 gated FFN, ffn_sub_norm
before down-proj, tied F16 head, GPT-2-style BPE from GGUF
metadata (id-based merges). Loads from .keimnsd directly
(streaming decode, repack) or exact GGUF. Float path (no int8
activation quantization). RAM preload ~1.13 GB, or file-backed packed cache
(~1.18 GB on disk, generation RSS ~200 MB class).
