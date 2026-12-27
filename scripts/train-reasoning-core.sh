#!/usr/bin/env bash
# Reasoning-core training (Linux) - Stanley's 9th-gen i9 / 16GB / RTX 3070 8GB.
# Training math in src/reasoning_training.rs is CPU f32; the RTX 3070 is
# NOT used by this path yet (see docs/reasoning-training.md). RAM use is
# a few hundred MB at full config, far under 16GB; VRAM use is zero.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cargo >/dev/null || { echo "ERROR: cargo not found. Install Rust from https://rustup.rs then re-run."; exit 1; }

echo "=== Step 1: build release ==="
cargo build --release --lib

echo "=== Step 2: tiny-config training test (measured held-out gain) ==="
cargo test --release --lib reasoning_training::tests::training_held_out_gain_is_real_and_measured -- --nocapture

echo "=== Step 3: full-config bounded training run (d=768, ~104M params) ==="
cargo test --release --lib reasoning_training::tests::full_config_bounded_run -- --ignored --nocapture

echo
echo "Done. For larger runs / checkpoints / trace ingestion, use the CLI"
echo "surface run_training_cli (see docs/reasoning-training.md) once wired"
echo "into the binary, e.g.:"
echo "  keimkern-studio train-reasoning --full --train 8192 --held 1024 --epochs 40 --core-epochs 25 --checkpoint reasoning-ckpt.bin"
echo "Resume with:  --resume reasoning-ckpt.bin"
