# Native binary/ternary models in the seedified library

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Stanley rule (2026-12-12): **native binary/ternary models are stored at
native bpw** (binary ~1.125 bpw with scales, ternary ~1.58–1.75 bpw);
**all non-native-quantized models stay at minimum 3 bpw.** Seedify
below 3 bpw is refused unless a native tensor type is detected or
declared, and then the lossless native path is used instead.

Implementation: `src/native_lowbit.rs` (self-contained; register with
`pub mod native_lowbit;` — deferred while parallel rounds edit
lib.rs). Tests 5/5 standalone
(`rustc --edition=2021 --test src/native_lowbit.rs`): bit-exact
round-trip all kinds incl. odd sizes and per-row groups, container
round-trip + corrupt refusal, dense-weight detection rejection, bpw
policy. Wiring still needed: `keimseed --bpw <= 1.5` path and
`seedify_file` entry should call `guard_seedify_bpw` (files under
parallel edit at time of writing).

## Why not seedify them

Seedifying a native model at 3 bpw **expands** it and adds error:
binary 1.125 bpw → 2.67× larger; ternary 1.75 bpw → 1.71× larger;
plus reconstruction cosine < 1 on weights that were exact. There is
no quality-per-bit win available from seed search here — the codes
*are* the information. Options:

- **(a) Store native directly — chosen.** New tensor kinds in
  `KEIMNAT1` container: Binary (Q1_0-style), TernaryDense
  (PTQ1_0-style base-3, 5 trits/byte), Ternary2Bit (PQ2_0/TQ2_0-style
  2-bit slots), RawF16/RawF32 for norms/routers/dense embeddings.
  Per-tensor group size (128 Bonsai, row-length Maple). Hadamard
  transform flag preserved (Bonsai 2 weights live in a rotated basis;
  conductor must transform activations or refuse — same trap that
  makes stock llama.cpp produce garbage on PQ2_0/PTQ1_0).
  Selector accounting identical to seed tensors (`selector_table()`).
  Import: codes+scales bit-exact, or `detect_native()` on unpacked
  safetensors (exact {-s,0,+s} clustering per group; dense weights
  rejected, tested).
- **(b) Seedify below native bpw — rejected.** Below ~1.58 bpw
  ternary / 1.125 bpw binary you are discarding trained information
  with a basis that cannot represent it; generation would degrade
  like 1 bpw seedify, which Stanley already ruled unusable. Lossless
  entropy coding is the only honest squeeze: Maple's ~39% zeros give
  ideal ~1.52 bpw vs 2.06 stored — v3 entropy streams can wrap
  native payloads later for ~10–25% on 2-bit-packed files, zero
  quality cost. Dense-trit packing (1.75) already captures most of it.
- **(c) Hybrid native + seed residual — niche use.** Worth it only
  to add something native lacks without re-ternarizing: e.g. heretic
  LoRA as exact residual on the 34 target matrices instead of
  approximate code-flipping merge (OS-Software's Bonsai heretic merge
  is explicitly approximate). `hybrid_bpw()` sizes it: 1.75 + 3×0.1
  = 2.05 bpw for residual on 10% of tensors.

GGUF reality check: current seedify source parser supports only
F32/F16/BF16/Q8_0. Native GGUF types are Q1_0=41, Q2_0=42 (g64),
TQ1_0=34, TQ2_0=35, I2_S=36 (BitNet), and Prism-private PQ2_0=142 /
PTQ1_0=143 (g128, Hadamard). Importing those files directly needs
per-type block decoders + Hadamard metadata handling — next step;
unpacked safetensors repos work today via detection.

## Candidates (verified Dec 2026, vendor benchmarks unless noted)

| Model | Native form | Size | License | Intelligence | Heretic |
|---|---|---:|---|---|---|
| Ternary Bonsai 2.5 27B (PrismML, Qwen3.8-27B base) | ternary g128 PTQ1_0 1.76bpw | 5.93 GB | Apache-2.0 | SWE-V 75.6 (base 80.6), agent/tool focus | **Yes** OS-Software heretic GGUF, same formats/sizes, refusals 0/100 (2.0) |
| Bonsai 27B binary (Qwen3.6-27B base) | binary Q1_0 1.125bpw | ~3.9 GB | Apache-2.0 | ~89.5% FP16 retention vendor | not found |
| Ternary Bonsai 2 9B/4B/2B (Qwen3.5 base) | ternary g128, Hadamard | 2.00/0.95/0.43 GB | Apache-2.0 | 9B: AIME26 82.5, HumanEval+ 89.0, GPQA-D 69.9; retention ~92% | not found |
| Bonsai 8B/4B/1.7B binary (Qwen3 base) | binary Q1_0 | 1.15/0.57/0.24 GB | Apache-2.0 | 8B avg 70.5 vendor, Llama-3-8B class | not found |
| Maple-Preview 20B-A1B (DeepGrove) | native ternary MoE, per-row scale, ~39% zeros | 5.31 GB ckpt / 5.45 TQ2_0 | MIT | AIME26 87.5, HMMT 78.8, LCBv6 75.1, GPQA-D 73.5 (vendor); weak agentic (preview) | not found |
| BitNet b1.58 2B4T (Microsoft) | native ternary, I2_S GGUF | 0.4 GB non-emb | MIT | avg 54.19, ~Qwen2.5-1.5B class, 4K ctx, English | not found |
| Falcon3 1.58bit 1B/3B/7B/10B (TII) | ternary derivative | ~0.2–2 GB est | Falcon License 2.0 | older, dominated | not found |

## Recommendation vs Frontier-10 plan

Add four, ~14.1 GB total, no seedify time (download + native store):

1. **Ternary Bonsai 2.5 27B heretic** (5.93 GB) — frontier-class
   agentic coding at less than half the seed bytes of Ornith-35B
   (13.1 GB) and already heretic. Does not replace Ornith (SWE 79,
   different family) but dominates Qwen3.5-35B-A3B seed entry
   (13.1 GB) on size at comparable tier — candidate swap saves
   ~7.2 GB net.
2. **Maple-Preview** (5.45 GB) — reasoning specialist, MoE expert
   selection fits conductor perfectly, MIT. Weak agentic noted;
   role = math/code reasoning expert, not generalist.
3. **Ternary Bonsai 2 9B** (2.0 GB) — phone/edge flagship, vision
   mmproj optional +0.62 GB Q8_0.
4. **BitNet b1.58 2B4T** (~0.7 GB) — constant small teacher /
   ternary-native research baseline, MIT.

Skip: binary Bonsai 27B/8B (dominated by ternary siblings on quality
per model; binary only wins bytes), Falcon3-1.58bit (dominated,
license friction). Net effect if Qwen-35B seed swapped out:
Frontier plan 247.6 GB → ~254.5 GB with all four added, or
~247.3 GB with swap — same size, smarter, plus a phone-tier and a
reasoning specialist the plan lacked. Attention-stripping applies
the same (MLP/expert tensors keep native codes; conductor supplies
recurrence), shrinking these further.

Caveats: Bonsai/Maple benchmarks vendor-reported, independent
reproduction thin; Hadamard-basis tensors must never be fed to the
conductor as plain weights; Maple runtime architecture is fork-only
in llama.cpp today (library storage does not depend on that).

## Update 2026-12-12 01:00-01:02 PST: seeded at native bpw

Stanley clarified: native models are **seeded at native bpw**, not
merely stored raw; Qwen3.5-35B **stays** on the Frontier-10 list
(native four are additions, not replacements).

Implemented `src/native_seed.rs` (`KEIMNSD1`, `.keimnsd`):
W = scale * B(seed_payload) — codes permuted within scale groups by
master-seed PRNG, arithmetic-coded adaptive; scales and dense
tensors byte-arithmetic-coded; GGUF metadata (incl.
`prism.hadamard.*` sign vectors / weight lists) preserved exact.
Bit-exact reconstruction (codes/scales/dense/metadata verified
per-tensor). Stored rate = code entropy + scales <= native packed
rate (ternary entropy <=1.585 + 0.125 scale = 1.71 < PTQ1_0 1.75;
binary <=1 + 0.125 = Q1_0 1.125). Honest bound: the seed payload is
information-bearing; no master seed invents ternary weights below
entropy. `KEIMNAT1` raw container remains fallback only.

GGUF native decoders added (seedify parser + native_seed):
Q1_0=41, TQ1_0=34, TQ2_0=35, I2_S=36, PQ2_0=142, PTQ1_0=143,
fail-closed unknown types. Hadamard: normalized FWHT +
sign activation transform + inverse embedding row + folded matvec
that refuses without sign vector. CLI: `keimseed native-seed`,
`verify-native`, `info` (.keimnsd); seedify refuses native sources
and <3bpw non-native.

## Imported 2026-12-12 (seeded at native bpw, bit-exact verified)

| Model | License | Source B | Seed B | Whole bpw | Native-tensor bpw | Hadamard |
|---|---|---:|---:|---:|---:|---:|
| BitNet b1.58 2B4T | MIT | 1,187,801,280 | 980,398,658 | 3.251 | 1.583 | 0 |
| Ternary Bonsai 2 9B | Apache-2.0 | 1,997,486,976 | 1,908,110,564 | 1.705 | 1.684 | 201 |
| Maple-Preview 20B-A1B | MIT | 5,431,316,000 | 4,832,397,990 | 1.912 | 1.623 | 0 |
| Ternary Bonsai 2.5 27B heretic | Apache-2.0 | 5,993,834,848 | 5,709,003,966 | 1.698 | 1.682 | 401 |

Whole-file bpw exceeds native-tensor bpw where dense F16
embedding/head tensors ride along (BitNet/Maple); native tensors
seed at/below their packed native rate (PTQ1_0 1.75, TQ1_0 1.6875,
I2_S 2.0 packed vs 1.583 entropy). All four verified bit-exact
(codes/scales/dense/metadata) against source GGUF; sources deleted
after verify, hashes in seedify-library/manifest.jsonl.
Generation smoke: not run — teacher runner is Llama-arch only;
qwen35 (Hadamard+GDN), maple (MoE/SWA), bitnet-b1.58 (sub-norms)
runners remain. Exact reconstruction is the evidence; no generation
claim.
