# RTX 3070 llama.cpp CUDA build

CUDA support for GGUF inference is optional. The RTX 3070 preset targets NVIDIA compute capability 8.6 (SM 86), requests all model layers for GPU offload, and does not enable GPU training.

- Linux/macOS shell: `scripts/build-gguf-cuda-rtx3070.sh`
- Windows PowerShell: `scripts/build-gguf-cuda-rtx3070.ps1`

Both presets run a release build with `gguf-llama-cuda`. The CUDA toolkit and a compatible NVIDIA driver must be installed. To build for a different GPU, set `CMAKE_CUDA_ARCHITECTURES` before running the preset; the default is `86` for the RTX 3070.

At runtime, `Auto` tries GPU only when the build includes a GPU backend and `supports_gpu_offload()` reports a usable device, then falls back to CPU if GPU loading fails. Explicit `Gpu` mode returns the device/load error rather than silently selecting CPU. GGUF inference uses the model's native graph; it does not substitute Chimera layers.
