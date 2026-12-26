# Flagship-scale 3 bpw fidelity: risk-2 measurement

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Date: 2026-12-12/13. Question: does 3 bpw stop being archive-tier at
flagship scale, i.e. can seed-basis 3 bpw v2 / G128 / PQ generate
usable text on a practical-flagship-class model, or is the usable
floor still entropy-coded scalar 4-bit (~3.24 effective bpw) /
seed 6 bpw?

## Verdict

**Not closed in favour of 3 bpw. Keep 3 bpw archive-only.**

- At 135M, every 3 bpw method measured (seed v2, seed G128,
  scalar 3-bit, PQ d4/K4096) generates garbage; entropy-coded
  scalar 4-bit at ~3.24 effective bpw is usable and seed 6 bpw is
  exact (`docs/seedify-fidelity.md`,
  `docs/seedify-quality-frontier.md`, `docs/pq-whole-model-ppl.md`).
- At 0.63B, full-model seed 3 bpw v2-geometry is still catastrophic
  (new measurement below): prose PPL 19,190 vs 12.88 original.
  Scale from 135M to 0.63B does not rescue seed 3 bpw.
- At 4.11B (Spark-X2.6-4B, smallest practical flagship), sampled
  reconstruction cosine at 3 bpw is essentially the same as at
  135M (seed v2 0.937, G128 0.938, PQ 0.986), i.e. there is no
  cosine evidence that flagship scale changes the picture, and
  cosine has repeatedly lied for PQ/scalar3. Whole-model flagship
  PPL/generation for seed/G128/PQ could not be completed on this
  host (blockers below), so flagship 3 bpw remains **unproven and
  must not be promoted** to a generation/teaching tier.
- Usable floor per scale class, measured: 135M >5 bpw seed /
  ~3.24 effective bpw entropy scalar4; 0.63B seed floor >3 bpw
  (6 bpw not re-measured at this scale); 4.11B floor not yet
  measured whole-model. Tier policy stands: flagship/teacher =
  entropy-4bit + G128 scalar, archive/bulk = seed 3 bpw v2,
  native = native bpw (`docs/seedify-flagship-tier.md`).

## New measurements

### Qwen2.5-0.5B-Instruct Q8_0 (630M weights), full model

Source GGUF Q8_0, 675,710,816 B. Seedify `--bpw 3 --preset v2
--candidates 256 --threads 4`: 630,167,424 weights, 3.0017 file
bpw, 236,445,943 B seed, 2,018 s contended (312k weights/s).
Candidates 256 instead of v2's 1024 for CPU cost: same v2 geometry
(block16/k10/coeff3), file bpw unchanged by byte alignment,
nominal 2.875 bpw before alignment. Per-tensor cosine ~0.932
(embedding/output 0.9323, worst attn_v 0.9207). Note: the seedify
report's headline cosine 0.9808 disagrees with its own per-tensor
values (~0.932); treat the headline as a reporting bug and use
per-tensor/sampled cosine.

Greedy generation prompts and PPL texts are the fixed harness
texts (steam-engine prose, quicksort code). RoPE convention was
validated first: rotate-half prose PPL 12.88 vs interleaved
106.5 on the original, so rotate-half is correct for this GGUF.

| Model | Prose PPL (131 tok) | Prose top1 | Code PPL (97 tok) | Code top1 |
|---|---:|---:|---:|---:|
| Original Q8_0 | 12.88 | 0.431 | 13.0 | 0.688 |
| Seed 3 bpw v2-geom c256 | 19,190 | 0.046 | 2,111 | 0.104 |

Generation for the seed model did not complete (OOM under host
contention); PPL/top1 already establish garbage-tier output.
Original generation also OOM-killed after step 2 in this
environment; original coherence is established by PPL/top1 and
the RoPE control.

### Spark-X2.6-4B-abliterated Q8_0 (4.11B dense), flagship class

Source `FrostWolfAI/Spark-X2.6-4B-abliterated-GGUF`,
`Spark-X2.6-4B-abliterated-Q8_0.gguf`, 4,375,022,208 B,
SHA-256 `11e5a16d58997a13cd8ee3986a4493e5c6e90c116b5483bc7f8559fa26476209`
(matches library manifest). Architecture validated in the
evaluator: rotate-half RoPE, fused QKV, headwise sigmoid gate,
GELU MLP, per-layer RoPE theta/partial, tied head.

Original PPL: prose 10.285 / top1 0.508 on first 64 tokens;
prose 13.25 / top1 0.447 on first 48 tokens. Code PPL on first
48 tokens measured 1,671 / top1 0.149, which is not credible as
a model-quality number next to prose and is treated as a
tokenizer/code-text artefact of this harness, not used for the
verdict; relative method comparisons should use prose until the
code tokenization is checked against the official tokenizer.

Sampled reconstruction, representative tensors (embedding +
attn_qkv/attn_output/ffn_gate/ffn_down at layers 0/17/35,
262,144 weights each, 3,407,872 total; PQ sample 3,899,392
weights, per-tensor RMS scale, shared codebook):

| Method | Nominal bpw | Entropy bpw est. | Sampled cosine |
|---|---:|---:|---:|
| Seed v2-geom c256 (k10/coeff3) | 2.875 | 2.435 | 0.9288 |
| Seed v2 c1024 (k10/coeff3) | 3.000 | 2.546 | 0.9374 |
| Seed G128 c256 (k9/coeff4) | 2.875 | 2.546 | 0.9287 |
| Seed G128 c1024 (k9/coeff4) | 3.000 | 2.650 | 0.9382 |
| PQ d4 K4096 shared | 3.000 | 2.983 | 0.9857 |

Compare 135M: seed v2 cosine 0.9405 garbage, G128 0.9375
garbage (PPL 87,051), PQ 0.9835 garbage (PPL 6,012). Spark
sampled cosines sit in the same band. G128's advantage over v2
at fixed 3.0 bpw is +0.0008 cosine at +0.10 entropy bpw on this
sample — much smaller than the 135M G128 win, and not a
generation-usability signal by itself.

## What could not be completed, and why

Whole-model Spark seed 3 bpw / G128 / PQ / seed 6 bpw /
scalar4-G128 PPL and greedy generation, and Spark MLP-seed
hybrid PPL (existing `Spark-X2.6-4B-mlp.keimseed`, base-3
geometry k8/coeff4/c256, MLP cosine 0.9155, rest original),
were attempted repeatedly and blocked by the host, not by the
methods:

- Disk quota exceeded at ~103 GB used despite 47 GB
  df-available; Spark download and Qwen seedify both failed on
  quota before space was reclaimed by other work. `/tmp` tmpfs
  (512 MB) also filled.
- Shared cell CPU (1.5 cores) with many parallel agents: load
  10–35, single forwards took 460–580 s wall for 48–64 tokens,
  Qwen seedify ran at 312k weights/s contended. Full Spark
  seedify at that rate is ~3.7 h; v2 c1024 roughly 4x that.
- Repeated OOM kills (7.8 GiB RAM, other agents resident):
  Spark MLP-hybrid PPL OOM-killed three times, Qwen generation
  OOM-killed, Spark debug forward OOM-killed before embedding
  row-slicing was added. Two VM restarts wiped `/tmp` scratch
  and results.
- Qwen source GGUF was deleted by parallel library cleanup
  after seedify, so Qwen scalar/PQ/seed-6 controls would need
  a re-download.

These are environment blockers. They do not show flagship
3 bpw works; they show this host cannot currently prove it.

## Recommended next measurement (uncontended / RTX 3070)

1. Spark-X2.6-4B full seedify 3 bpw v2 c1024 and G128 c1024
   (GPU seedify path), PQ d4/K4096 full encode, seed 6 bpw,
   scalar4-G128 flagship tier; greedy generation on the six
   fixed prompts (max 16 new tokens) + prose/code PPL with the
   official tokenizer, original Q8 and BF16 controls.
2. If Spark 3 bpw is still garbage, repeat MLP-only hybrid at
   12B (Mellum) before concluding for 27–35B flagships; do not
   extrapolate 4B failure to 35B without that point, and do not
   extrapolate sampled cosine to generation at any scale.
3. Fix the seedify headline-cosine reporting bug (per-tensor
   ~0.932 vs headline 0.9808 on Qwen) before quoting cosines
   from seedify JSON.

Until (1) lands, the honest tier statement is: **3 bpw seed/G128/
PQ is archive-tier at every scale measured whole-model
(135M, 0.63B), sampled flagship reconstruction shows no scale
rescue, and generation-usable flagship copies need the
entropy-4bit + G128 tier (~3.24 effective bpw target, itself
still to be whole-model measured at flagship scale) or seed
6 bpw.**
