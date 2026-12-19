# Release workflow

`.github/workflows/release.yml` builds the Linux `.deb` and AppImage, an unsigned standalone Windows `.exe`, and an arm64 Android debug-signed APK (plus Linux/Windows convenience archives). It checks the artifacts and creates a SHA-256 manifest before publishing the tagged GitHub Release. Package versions must match the `vMAJOR.MINOR.PATCH` tag. If `ota-assets/assets.json` is empty, no OTA catalog is emitted and no signing key is needed. If it lists curated assets, the workflow requires the matching Ed25519 trust key and signing seed, then publishes only those listed files with a signed catalog. The app rejects unsigned, expired, malformed, incompatible, or untrusted catalogs.

Separately, the public Pseudo-AI service worker polls the repository's `main` branch every six hours by default; operators can disable it with `KEIMKERN_AUTO_IMPORT_COMMUNITY_PACKS=0`. The desktop client also syncs merged packs from **Library updates** by default, with a device-level opt-out. In both cases, each poll is pinned to a GitHub commit and does not require a separate signed catalog. Importers validate bounded pack schemas and the declared `local_verifier_passed` attestation fields, but do not rerun the original answer verifier; maintainer review and merge approve the content. Desktop imports go to a separate local community store that a running local Pseudo-AI API refreshes before answering. This provides exact-question retrieval only, not model-weight training. Signed, per-asset opt-in and install flows still apply to release assets and checkpoint downloads.

The release workflow runs on a `v*` tag or from **Actions → Release → Run workflow**. A manual run defaults to `publish=false`, building and uploading verified artifacts without creating a release; manual publication requires `publish=true`. A tag push is the normal release path. Publication waits for the Linux, Windows, and Android jobs, verifies the `.deb`, AppImage, standalone `.exe`, APK, package versions, and checksums, then attaches the artifacts. Its `contents: write` permission is needed to attach release files.

v0.3.10 is the current validation release: general clustering with universal device support and exact fleet hardware profiles, plus app-wide bug-hunt hardening (API bind/CORS/Host/worker/session limits, brain isolation, cache context, memory caps), on top of v0.3.9 Pseudo-AI brain/sweep/multimodal/benchmarks (Pseudo-only 7,604/19,221 = 39.6%). A passing package build is not production readiness: v0.3.10 remains validation-only, not production-ready, and makes no frontier-parity claim. Earlier release details below are historical.

## Pre-release gates

Do not treat a passing package build as production readiness. The gates below remain required before a release is represented as production-ready: run focused community-store, router, API, and GGUF-lazy-load regression tests plus the full project validation suite and default-feature build. Also run a successful GGUF inference smoke that satisfies the API's structural gate; a loader-attempt test using a missing model path is not enough. When signed OTA assets are shipped, verify their signed catalog and per-asset flow end to end. Separately test merged-pack validation, local Pseudo-AI retrieval, and retraction. Curated Chimera checkpoint downloads are staged for separate user handling; they do not silently replace the active checkpoint. No raw chat, private memory snapshot, local checkpoint, or review-queue data is part of the uploader.

## Prior v0.3.0 validation status (2026-12-14)

- Offline validation passes: `cargo check --offline --examples`,
  `cargo test --offline --no-fail-fast` (**1,099 passed, 0 failed, 1 ignored**),
  and `cargo build --offline`.
- The latest Qwen3.5-0.8B Q4_K_M API smoke used a 1,024-token cap and finished
  naturally (`finish_reason=stop`): 700 completion tokens, one EOG token
  stepped, and `inference_verified=true`. Startup health reported GGUF unloaded;
  Pseudo-AI tried and declined; the router loaded GGUF on demand for inference.
  Runtime was about 7 minutes 30 seconds. This meets the structural EOG gate
  for this exact artifact only, not for a model family or semantic alignment.
  The earlier 16-token and optimized 256-token runs did not reach EOG and remain
  historical results. The missing-path regression still tests lazy-load
  routing only; it does not establish successful model inference.
- Four v0.3.0 package artifacts are attached to the public validation release;
  they are not production-ready packages. The Linux `.deb` and AppImage require
  glibc 2.39; the Windows `.exe` is cross-built, unsigned, and not run on Windows;
  it also omits the optional llama.cpp GGUF inference backend because the host
  MinGW headers lack `THREAD_POWER_THROTTLING_STATE`. The Android APK is
  debug-signed, not store-ready, and not tested on a device or emulator. See the
  [artifact inventory](../RELEASE-NOTES.md).
- Package hashes are attached as `SHA256SUMS-v0.3.0.txt`; the local manifest is
  `dist/SHA256SUMS-v0.3.0.txt`.
- `ota-assets/assets.json` is empty, and release signing keys are unconfigured.
  End-to-end verification of a signed OTA catalog with an installed and removed
  knowledge pack remains outstanding.
- GPU work remains parked. No physical GPU or RTX 3070 validation was run. The
  public v0.2.0 release remains unchanged.

The bounded shared byte/event `CommonEventCache` is implemented (256 entries and an approximately 256 KiB accounted limit); it caches event mappings, not inference KV state. GPU parity evidence remains limited to the llvmpipe software adapter, not physical-GPU or RTX 3070 validation. Selected active-trainer backward components now have GPU dispatch, but TTT hidden-state BPTT and much of gradient production/assembly remain CPU-side; do not claim end-to-end GPU training or hardware validation. A local code change or package build does not publish a release or upload community data; publication requires explicit owner authorization and a release action.

## Required GitHub configuration

Configure these values in the repository’s **Settings → Secrets and variables → Actions** only when `ota-assets/assets.json` lists one or more curated assets. Releases with an empty manifest do not build an OTA catalog and do not require either value:

- Repository variable `KEIMKERN_UPDATE_PUBLIC_KEY_HEX`: the 32-byte Ed25519 public key encoded as 64 lowercase hexadecimal characters. Linux and Windows release builds compile this key into the app when OTA assets are included.
- Repository secret `KEIMKERN_UPDATE_SIGNING_SEED_HEX`: the matching 32-byte Ed25519 private seed encoded as 64 lowercase hexadecimal characters. The release job uses it only to sign the catalog. The catalog builder checks that it derives the configured public key and fails if they do not match.

Keep the signing seed private and backed up securely. The app has a single compiled trust key; rotating it requires coordinating a build containing the new public key with the release catalog signed by its matching key.

## Curating OTA assets

The curation manifest is intentionally empty by default, and the current `ota-assets/assets.json` lists no signed release assets; no community pack or checkpoint is included in the signed OTA release payload from this checkout. To include an asset later, place the reviewed file under `ota-assets/assets/` and add an entry to `ota-assets/assets.json`; see [the curation guide](../ota-assets/README.md) for exact fields and examples. The release script checks checkpoint magic, validates Pseudo-AI knowledge-pack structure, computes hashes and sizes, and generates HTTPS download URLs. GitHub Release checkpoints are capped at 2 GiB per file and knowledge packs at 2 MiB.

The app checks the signed catalog only when the user requests it. Every signed asset defaults to opted out; opt-ins are saved on that device. A selected download is staged, checksum-verified, checked against its declared format, then stored in the dedicated OTA downloads directory. A staged signed knowledge pack enters the separate local community-knowledge store only after **Install into local Pseudo-AI**; provenance is retained and users can remove installed packs. Separately, merged-main packs sync by default in **Library updates** without a signed catalog; users can opt out and remove local copies there. Both paths affect exact-question retrieval only and never modify private generation memory or replace a local checkpoint.

No contribution data is uploaded by the updater or release workflow. User-reviewed local exports remain separate; only maintainer-curated files listed in `assets.json` become release assets.
