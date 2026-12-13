# Seedify from lower GGUF quants (Q4 minimum)

Stanley, 2026-12-12: Q8/full-precision sources take a ton of storage;
seedify should accept Q6/Q4-class GGUFs. Later same day: **no Q3
source support — Q4 minimum is more reliable.** Q2/Q3 tensor types
fail closed, like IQ1/IQ2/IQ3 grid types.

## Support

`src/gguf_dequant.rs` dequantizes, per ggml `dequantize_row_*` layouts:
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL,
IQ4_XS (IQ4 is Q4-class, ~4.25–4.5 bpw). Wired into the streaming
source path (`SourceDtype::GgufQuant`), legacy `parse_gguf`, flagship
entropy-4bit+G128 preset, archive seed v2, `--mlp-only`, verify, and
`keimseed export-source` (dequantize source to F32 safetensors —
exactly what seedify sees). Mixed-quant files (Q4_K_M = Q5_0/Q4_K/
Q6_K/Q8_0 tensors, etc.) work per-tensor. Chunking never splits a
32/256-weight quant block; non-multiple numel fails closed.

Tests: handcrafted layout vectors per type + Q4_0/Q4_K/Q6_K fixture
round-trips (legacy parse == streaming) in `gguf_dequant`/`seedify`
test modules; sub-Q4 types asserted unsupported.

## Double-quant measurement

SmolLM2-135M GGUFs (mradermacher/SmolLM2-135M-GGUF), same texts/
prompts as `pq_ppl.py`, numpy Llama forward with GGUF RoPE q/k
un-permutation. Per source: exact dequantized source, flagship
entropy-4bit+G128 seedify→export, archive seed-3bpw-v2 (candidates
128) cosine. Archive PPL/generation not re-measured: 3 bpw at 135M
is already measured garbage for every source
(`docs/seedify-fidelity.md`); cosine vs f16 is the informative
double-quant metric there. Script:
`examples/gguf_lower_quant_ppl.py`.

| Source | MB | Source cos vs f16 | Source PPL prose/code | Flagship cos vs f16 | Flagship PPL prose/code | Archive cos vs f16 |
|---|---:|---:|---:|---:|---:|---:|
| f16 | 270 | 1.000000 | 13.03 / 1.85 | 0.990315 | 41.6 / 3.67 | 0.926374 |
| Q8_0 | 144 | 0.999984 | 13.12 / 1.86 | 0.990299 | 53.3 / 3.91 | 0.926357 |
| Q6_K | 138 | 0.999950 | 13.96 / 1.98 | 0.990265 | 51.0 / 3.50 | 0.926325 |
| Q5_K_M | 112 | 0.999414 | 14.61 / 2.06 | 0.989748 | 44.4 / 3.60 | 0.925815 |
| Q4_K_M | 105 | 0.999034 | 15.10 / 2.16 | 0.989432 | 46.0 / 3.55 | 0.925469 |

Generation (greedy, 3 prompts): source coherent at every quant
("city of Paris" at Q4_K_M); flagship coherent-ish at every source
quant, with repetition creeping in at Q4_K_M ("province of the
province"). Flagship PPL at 135M is noisy across sources
(41.6–53.3) while cosine vs f16 moves only in the third decimal —
at this scale the flagship encode error dominates and PPL ordering
between source quants is not decisive. The cosine column is the
clean read: double-quant cost is ~0.0009 cosine at Q4_K_M flagship,
~0.0009 archive, vs encode costs of ~0.0097 / ~0.0736 from f16.
Source-quant error is an order of magnitude under encode error at
Q4, and two orders under at Q6/Q8.

Caveats: 135M only; Q6_K file here is mostly Q8_0 tensors (181/211),
Q4_K_M/Q5_K_M are mixed recipes, so per-tensor-type purity varies by
publisher. Flagship-scale (Ornith/Gemma) double-quant PPL is
unmeasured — MLP-only seeds have no runnable host yet. Re-test when
the conductor host can run them.

## Policy

`gguf_dequant::min_source_quant`:

- **Hard minimum Q4** for every tier; sub-Q4 sources unsupported.
- **Flagship/teacher: Q5_K_M preferred**, Q4_K_M acceptable minimum,
  Q6_K when storage is cheap. Entropy-4bit+G128 output is finer than
  a Q4 source, so the margin is worth ~15% source bytes over Q4_K_M.
- **Archive/bulk: Q4_K_M.** Seed-3bpw error dominates source error.
- Native binary/ternary: unchanged, seeded at native bpw.

## Two-flagship queue switch

`~/workspace/seedify-library/top5_runner.py` QUEUE switched
Q8_0 → Q5_K_M: Ornith-35B heretic 37.80 → 25.35 GB (−12.45 GB),
Gemma 4 31B heretic 32.64 → 21.85 GB (−10.79 GB); Q4_K_M would be
21.71 / 18.69 GB if storage forces the floor. Deferred
Qwen/Nanbeige/Granite entries left as-is (not queued).

**Restart caveat:** the runner process started 01:27 UTC still holds
the Q8_0 queue in memory and `keimseed-bin` on disk predates
flagship-preset + lower-quant support. SenseNova seedify (tmp
1.5/1.81 GB at last check) should finish first; then restart the
runner and swap in a current keimseed build before Ornith download/
seedify, or it will fetch Q8_0 and fail the flagship preset.
