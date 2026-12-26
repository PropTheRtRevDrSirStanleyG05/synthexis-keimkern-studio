# Revised flagship library (Stanley, 2026-12-12)

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Scope: flagship models from **Ornith, Nanbeige, Gemma, LFM, IBM Granite,
Nvidia Nemotron, Mellum, Qwen, Inkling, SenseNova, Spark**, plus
**Bonsai** and **Maple** (native ternary, seeded at native bpw).
Abliterated/heretic preferred. This replaces the flagship-per-company
Tier A/B/C scope and does not stack on the 113-model list.

Design rules:

- **Native attention/recurrence REMOVED** from the seeded library.
  Only MLP / MoE-expert knowledge tensors are seeded; the KeimKern
  core's Chimera layers provide recurrence/routing.
- **Native multimodality REMOVED** from seeded models. The core
  provides multimodality encoder-free, Gemma 4 12B-inspired
  (`src/core_multimodal.rs`, below).
- Non-native models seeded at minimum 3 bpw; native ternary seeded
  at native bpw. Embed/head excluded from MLP-only sizes (core has
  its own BPE vocab; per-model embed/head is an adapter entry fee,
  see conductor requirements).

## Verified flagships

Identities confirmed: Mellum = JetBrains, Inkling = Thinking
Machines Lab, SenseNova = SenseTime, Spark = iFlytek (讯飞星火),
Bonsai = PrismML, Maple = DeepGrove.

| Pick | Flagship (largest open) | Total/active | License | Heretic | MLP/expert params | MLP-only seed |
|---|---|---:|---|---|---:|---:|
| Ornith | Ornith-1.5-397B | 403B / ~17B | MIT | FP8/NVFP4 only, no BF16 | 387.3B (96%) | 145.2 GB @3bpw |
| Nanbeige | Nanbeige4.3-33B | 33.1B dense | Apache-2.0 | GGUF Q6_K only | 24.6B (74%) | 9.2 GB |
| Gemma | Gemma 4 31B | 31.3B dense | Apache-2.0 | Huihui BF16 ✓ (scope ⚠️) | 20.8B (67%) | 7.8 GB |
| LFM | LFM2.5-24B-A2B | 24.0B / 2.45B | LFM Open ($10M cap) | expert-edited GGUF only | 23.0B (96%) | 8.6 GB |
| IBM | Granite 4.2 30B | 29.3B dense | Apache-2.0 | GGUF; BF16 ⚠️ | 25.8B (88%) | 9.7 GB |
| Nvidia | Nemotron 3 Ultra 550B-A55B | 560B / 55B | OpenMDW-1.1 | **BF16 abliterated ✓** | 523.4B (93%) | 196.3 GB |
| Mellum | Mellum2.1-12B-A2.5B-Thinking | 12.15B / 2.5B | Apache-2.0 | abliterated BF16+GGUF ✓ | 11.10B (91.3%) | 4.16 GB |
| Qwen | Qwen3.8-2.4T-A95B | 2.45T counted / 95B | custom qwen3.8-max | none found | 2.37T (96.7%) | ~889 GB |
| Inkling | Inkling 975B largest / 2 Small 594B best | 975B/41B, 594B/17B | Apache-2.0 | 975B abliterated NVFP4 (routed experts unedited); 2 Small none | 935.9B / 586.7B (98%+) | ~351 / ~220 GB |
| SenseNova | SenseNova-Loop-9B | ~9.5B stored looped | Apache-2.0 (gated DL) | heretic ✓ 5/100 | 4.83B (50.0%) | 1.81 GB |
| Spark | Spark-X2.6-4B (293B closed) | 4.11B dense | Apache-2.0 | abliterated BF16 ✓ 2/100 | 2.83B (68.8%) | 1.06 GB |
| Bonsai | Ternary Bonsai 2.5 27B heretic | 27.4B ternary | Apache-2.0 | ✓ (attn+mlp.down) | ~17.1B (63%) | ~3.7 GB native |
| Maple | Maple-Preview 20B-A1B | 20.2B / ~1.5B ternary | MIT | experimental/partial ⚠️ | 19.33B (95.6%) | 3.83 GB @1.585bpw native |

MLP fractions for Ornith/Nanbeige/Gemma/LFM/Granite/Nemotron are
arithmetic from published configs for all entries (MoE 91–99%,
dense 50–88%; SenseNova only 50% MLP, 21% embed/head). Bonsai is
ternary-quantized Qwen3.8-27B in a Hadamard basis; Maple is
natively ternary-trained. SenseNova 27.4B models are Qwen3.8-27B
fine-tunes, excluded to avoid duplicate MLP knowledge. Full-model
seed @3bpw = total × 0.375 GB (e.g. Qwen 900 GB, Inkling 366 GB,
Nemotron 210 GB, Ornith 151 GB); stripping attention/recurrence/
multimodality saves little on MoE flagships (experts are 93–96%)
and the most on dense Gemma/Nanbeige (26–33%).

## GB ledger

**Literal flagships, MLP-only:** ≈ **1,625 GB** seeded with
Inkling-975B (≈1,479 GB entropy-coded ×0.91), ≈1,494 GB with
Inkling-2-Small. Qwen + Inkling + Nemotron + Ornith alone are
~1,580 GB. Downloads are multi-TB (Qwen FP8
~2.5 TB, Inkling BF16 ~2 TB, Nemotron BF16 abliterated ~1.1 TB,
Ornith FP8 405 GB). This does not fit current disk (~82 GB free)
and needs shard-streaming seedify + a storage decision.

**Practical flagship-class variants** (same companies, largest
seedable sibling): Qwen3.8-27B (MLP seed 6.4 GB), Inkling-2-Mini
26.4B (~8.4 GB), Ornith-1.5-35B-A3B (~12.6 GB), Nemotron-3-Nano-30B
(~10.5 GB), rest as table. Total ≈ **89 GB MLP-only seeded,
≈81 GB entropy-coded** — inside Stanley's 50–100 GB goal, every
named company represented, Bonsai/Maple native included. Decision
needed: literal vs practical (or practical now, literal queued).

## Abliteration-scope trap (critical for MLP-only)

Only abliterations that edited MLP/expert down-projections survive
attention stripping. Verified MLP-editing: Nemotron (both builds),
LFM expert-edited GGUF, Ornith biprojection (FP8), Mellum (662
tensors incl. experts), Bonsai heretic (attn.o_proj + mlp.down_proj).
Attn-only, useless once stripped: LFM BF16 heretic (3 o_proj
tensors), Gemma Heretic/ARA builds, Inkling-2-Mini abliterated.
Unverified scope: Huihui Gemma, Nanbeige, Granite, Maple adapter.
Source precision: clean BF16 uncensored masters only for Gemma and
Nemotron; Ornith FP8, Nanbeige Q6_K, LFM/Mellum GGUF — seeding from
quantized sources bakes quant error under the seed.

## Conductor adapter requirements (MLP-only experts)

Measured blocker stands: cross-model residual bases are effectively
orthogonal (cosine 0.0016 same-family; soup/alternating-MLP PPL in
the millions without adapters). MLP-only experts therefore require,
per model:

1. **Input adapter** core-hidden (192) → expert hidden (2048–8192;
   Nemotron latent 2048 via its latent projections or equivalent):
   procedural α/U/V projection, trained on paired activations
   (conductor hidden states vs native pre-MLP activations).
2. **Output adapter** expert hidden → core-hidden, same form.
   Adapter payload per model at rank r: ~2·(192·h) coefficients
   before seeding — must itself be seed-regenerated, not dense.
3. **Norm-statistics matching**: expert MLPs expect native RMSNorm
   input scale; adapter must include learned per-channel scale
   (FiLM) or experts fire off-distribution.
4. **Router preservation for MoE**: keep native router tensors
   (small) or train conductor-side routing; expert selection is
   part of the knowledge. Shared experts always-on.
5. **Loop/iteration semantics**: SenseNova-Loop, Inkling-2-Mini,
   Nanbeige looped variants — MLP weights are shared across loop
   passes; conductor must apply experts the same number of times
   or accept depth mismatch.
6. **Hadamard basis (Bonsai)**: activations must be Hadamard-
   transformed into Bonsai's rotated basis or the expert refuses;
   flag preserved in native container.
7. **Training signal**: distillation with conductor in the loop
   (teacher = full native model generation), not ridge fit alone
   (ridge held-out cosine 0.20–0.38). Equal-bytes net gain vs one
   full model is unproven until a trained-adapter spike measures it.

## Core multimodality (implemented)

Gemma 4 12B design verified (docs/gemma4-multimodal-research.md):
unified encoder-free — 48×48 RGB patches + 2D coordinates, raw
16 kHz audio in 40 ms/640-sample chunks, projected into LM
embedding space, shared backbone; video = sampled frames + audio.

`src/core_multimodal.rs` implements the core equivalent:
image bytes (PNG/JPEG/BMP) → ≤64 patches of 48×48 → patch features
(8×8 RGB downsample + channel stats + 2D position) → seeded ternary
projection → RMS-normed hidden-width tokens; WAV (PCM16/float32,
mono/stereo, resampled to 16 kHz) → 640-sample chunks → seeded
projection. `KeimModel::step_embedding` feeds media tokens through
the same Chimera path as text; state persists across turns.
GUI: panel in Procedural core tab sharing the chat session.
API: OpenAI content parts `image_url` (data: base64 only, no remote
fetch) and `input_audio` (base64 WAV); `keimkern.media_tokens` in
response. Tests 8/8 (core_multimodal + api).

Honest limits: projection is seeded/procedural, **not trained** —
media conditions Chimera state; image recognition / speech
understanding are not claimed. Paired-media training is the path
to capability. No video path in core yet (frames can be fed as
images). Existing `src/multimodal.rs` serves the old tiny model
(width ≤8), not the core; core path is separate.

Sources: flagship-per-company report
(~/workspace/your_files/flagship-per-company-library-2026-12-12.md)
plus per-model verification 2026-12-12 (Ornith/Nanbeige/Gemma/LFM/
Granite/Nemotron config arithmetic; Mellum2.1 JetBrains Apache-2.0
12B-A2.5B; Inkling 975B/41B Apache-2.0 Thinking Machines;
SenseNova-Loop-9B Apache-2.0 gated; Spark-X2.6-4B Apache-2.0,
293B flagship closed; Qwen3.8-2.4T-A95B custom license, 27B
Apache-2.0; Bonsai 2.5 27B ternary Apache-2.0 5.9 GB; Maple-Preview
20B-A1B ternary MIT 5.3 GB).
