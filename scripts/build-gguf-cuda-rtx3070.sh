#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
cd "$repo_root"

# llama-cpp-sys-2 forwards CMAKE_* environment variables to its CMake build.
# Let callers override the target, but default to GeForce RTX 3070 (SM 8.6).
export CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-86}"

exec cargo build --release --features gguf-llama-cuda "$@"
