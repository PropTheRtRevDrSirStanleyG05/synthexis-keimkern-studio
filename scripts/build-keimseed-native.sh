#!/bin/sh
# Host-native keimseed build (this build host: AMD EPYC 9D25 Zen5,
# AVX-512F/BW/VL/VNNI/BF16). The resulting binary is host-specific
# (target-cpu=native) and must NOT ship as the general release binary;
# the general build keeps runtime CPUID dispatch (AVX-512/AVX2/scalar)
# so it runs anywhere. Stage beside the pipeline binary, swap only
# between models (never under a running detached runner).
set -eu
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")/.."
RUSTFLAGS="-C target-cpu=native" cargo build --release --no-default-features --bin keimseed
cp target/release/keimseed "${1:-$HOME/workspace/seedify-library/keimseed-bin-native}"
echo "staged ${1:-$HOME/workspace/seedify-library/keimseed-bin-native} (host-native, do not ship)"
