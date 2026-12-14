param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $CargoArgs
)

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    # llama-cpp-sys-2 forwards CMAKE_* environment variables to its CMake build.
    # Let callers override the target, but default to GeForce RTX 3070 (SM 8.6).
    if (-not $env:CMAKE_CUDA_ARCHITECTURES) {
        $env:CMAKE_CUDA_ARCHITECTURES = "86"
    }
    cargo build --release --features gguf-llama-cuda @CargoArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
