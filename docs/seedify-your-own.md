# Seedify your own models

> **Historical (pre-2026-12-25 seed era).** Seed AI / seedification — the
> seedify family, seeded flagship library, seedified-teacher pipeline,
> conductor host, and keimseed CLI — was removed on 2026-12-25; the code
> and GUI paths described below no longer exist in this repository.
> Kept as dated research history only; do not follow as current
> instructions. (The deterministic seeded ternary basis inside the
> Chimera core is a separate mechanism and remains.)

Seeded AI files and their sources are **not shipped** with this
release (they do not fit). The app, pseudo-AI cascade, and KeimKern
core work with no seeds at all. If you want seeded flagship
knowledge, seedify models on your own machine — ideally with a GPU.

## What you need

- A model you have the rights to use: GGUF (Q4_K_M minimum source
  quant; Q5_K_M preferred for flagship tier, Q6_K/Q8_0 also work;
  sub-Q4 sources are refused) or Safetensors (F32/F16/BF16, sharded
  index supported). Native binary/ternary models (BitNet, Bonsai,
  Maple class) seed at native bits-per-weight.
- Disk: source + seed. Flagship tier output is entropy-coded
  4-bit with G128 grouping (~3.24 effective bpw target); archive
  tier is seed 3 bpw. A 27–35B model at Q5_K_M is ~22–25 GB source,
  ~11–14 GB flagship seed (MLP-only less). Delete the source after
  verifying the seed if disk is tight.
- GPU (optional, recommended): wgpu Vulkan/DX12/Metal. Seedify
  screening runs in-kernel; a 35B model is minutes on GPU vs hours
  CPU. CPU fallback is automatic and never crashes.

## GUI (preferred)

1. Open the Procedural core / Seedify panel.
2. Detect GPU → Run GPU self-test (verifies kernels on your card).
3. Pick source file, tier: **Flagship (entropy-4bit + G128)** is
   the default primary button; Archive seed-3bpw is secondary.
   Optionally MLP-only (attention/recurrence stripped, Chimera
   conducts) for the combined-intelligence library.
4. Seedify → Verify. Check the report: effective bpw, cosine,
   whole-file size. Generation-usable tier is flagship; archive
   3 bpw is storage tier, not generation tier at small scale.
5. The seed registers in your local library; per-model opt-in,
   checksum-verified. Derivative license travels with the seed —
   the source model's license applies to your seed file. No seeded
   models or seeded-model license notices ship with this project
   (project MIT license only); when you seedify your own model,
   obtain and keep the source model's license yourself, and include
   it if you redistribute the seed.

## CLI (verification / batch)

```sh
cargo build --release --bin keimseed
# Flagship tier (default for teachers/flagships)
./target/release/keimseed seedify --preset flagship \
  --input MODEL.Q5_K_M.gguf --out MODEL.keimf4g --gpu auto
# Archive tier
./target/release/keimseed seedify --preset v2 --bpw 3 \
  --input MODEL.Q4_K_M.gguf --out MODEL.keimseed
# MLP-only library expert
./target/release/keimseed seedify --preset flagship --mlp-only \
  --input MODEL.Q5_K_M.gguf --out MODEL-mlp.keimf4g
./target/release/keimseed verify MODEL.keimf4g
./target/release/keimseed info MODEL.keimf4g
```

`--gpu auto|cpu|gpu`; auto falls back to CPU with a clean message
on non-GPU hardware.

## Honest limits

- Double-quantization is measured small (Q4_K_M source error an
  order of magnitude under encode error), but flagship-scale
  generation fidelity is still being measured; whole-model PPL /
  generation is the gate, never cosine alone.
- Conductor mixing of MLP-only experts is research in progress;
  single-best routing is the shipped mode, blending only on
  demonstrated need.
- Abliterated/heretic sources seedify the same way; provenance
  and license are yours to track (dashboard surfaces flags).
