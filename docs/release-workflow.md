# Release workflow

`.github/workflows/release.yml` builds the Linux `.deb` and AppImage, a Windows `.exe` and `.zip`, and an arm64 Android APK signed with the required production keystore (plus a Linux tarball). The Android workflow uses `cargo apk build --release` and applies the configured production key; run 52304867367 verified that signer. Device installation and store-submission checks remain separate. The workflow checks the artifacts and creates a SHA-256 manifest (`Synthexis-KeimKern-Studio_<version>_SHA256SUMS.txt`) before publishing the tagged GitHub Release. Package versions must match the `vMAJOR.MINOR.PATCH` tag. If `ota-assets/assets.json` is empty, no OTA catalog is emitted and no OTA signing key is needed. If it lists curated assets, the workflow requires the matching Ed25519 trust key and signing seed, then publishes only those listed files with a signed catalog. The app rejects unsigned, expired, malformed, incompatible, or untrusted catalogs.

Separately, the public Pseudo-AI service worker polls the repository's `main` branch every six hours by default; operators can disable it with `KEIMKERN_AUTO_IMPORT_COMMUNITY_PACKS=0`. The desktop client also syncs merged packs from **Library updates** by default, with a device-level opt-out. In both cases, each poll is pinned to a GitHub commit and does not require a separate signed catalog. Importers validate bounded pack schemas and the declared `local_verifier_passed` attestation fields, but do not rerun the original answer verifier; maintainer review and merge approve the content. Desktop imports go to a separate local community store that a running local Pseudo-AI API refreshes before answering. This provides exact-question retrieval only, not model-weight training. Signed, per-asset opt-in and install flows still apply to release assets and checkpoint downloads.

The release workflow runs on a `v*` tag or from **Actions → Release → Run workflow**. A manual run defaults to `publish=false`, building and uploading verified artifacts without creating a release; manual publication requires `publish=true`. A tag push is the normal release path. Publication waits for the Linux, Windows, and Android jobs, verifies the `.deb`, AppImage, standalone `.exe`, APK, package versions, and checksums, then attaches the artifacts. The release job uses `contents: write` to publish assets and `id-token: write` for keyless Sigstore signatures.

## Artifact naming scheme

All release assets use one uniform scheme —
`Synthexis-KeimKern-Studio_<version>_<platform>-<arch>.<ext>`:

| Asset | Name |
|---|---|
| Linux tarball | `Synthexis-KeimKern-Studio_<version>_linux-x86_64.tar.gz` |
| Linux .deb | `Synthexis-KeimKern-Studio_<version>_linux-amd64.deb` |
| Linux AppImage | `Synthexis-KeimKern-Studio_<version>_linux-x86_64.AppImage` |
| Windows exe | `Synthexis-KeimKern-Studio_<version>_windows-x86_64.exe` |
| Windows zip | `Synthexis-KeimKern-Studio_<version>_windows-x86_64.zip` |
| Android APK | `Synthexis-KeimKern-Studio_<version>_android-arm64.apk` |
| Checksums | `Synthexis-KeimKern-Studio_<version>_SHA256SUMS.txt` |

Each asset also gets a detached `<asset>.sigstore.json` bundle. (Renamed
2026-12-27; earlier releases used mixed lowercase/underscore and
`-production-key` names.)

## Signing and Android update continuity

Every built package, binary, archive, and the SHA256SUMS file receives a detached Sigstore bundle named `<artifact>.sigstore.json`; the release job verifies each bundle against its GitHub Actions OIDC workflow identity. This does not require a long-lived Sigstore private key. Detached Sigstore signatures are separate from native package-manager signatures and do not make a Windows executable Authenticode-trusted.

Every Actions build, including a manual preflight, fails closed unless these four GitHub Actions repository secrets are set: `SYNTHEXIS_ANDROID_PRODUCTION_KEYSTORE_BASE64` (base64-encoded production keystore), `SYNTHEXIS_ANDROID_PRODUCTION_KEYSTORE_PASSWORD`, `SYNTHEXIS_ANDROID_PRODUCTION_KEY_ALIAS`, and `SYNTHEXIS_ANDROID_PRODUCTION_KEY_PASSWORD`. Also set repository variable `SYNTHEXIS_ANDROID_PRODUCTION_CERT_SHA256` to the new certificate's SHA-256 fingerprint; CI accepts plain or colon-separated hex. CI uses the keystore only in the ephemeral runner's temporary directory, validates the alias and APK signature against that fingerprint, then removes the temporary file. It never falls back to a runner-generated debug key.

Generate the new keystore on a trusted machine, not in a workflow that uploads it as an artifact; for example: `keytool -genkeypair -v -keystore synthexis-production.keystore -alias synthexis-prod -keyalg RSA -keysize 2048 -validity 10000`. Read the certificate fingerprint with `keytool -list -v -keystore synthexis-production.keystore -alias synthexis-prod`, then add the keystore and passwords directly to the repository's **Settings → Secrets and variables → Actions** under the exact names above, and add the fingerprint as the repository variable. Keep a secure backup of the keystore and passwords; never commit or send the encoded keystore in chat. Build-only Actions run 52304867367 subsequently passed the v0.3.21 Android production-key signer check; verify the repository signing settings remain configured before the v0.3.22 build.

The new signer differs from the certificate used by v0.3.10/v0.3.9. Those installations cannot update in place with the new certificate and may require uninstall/reinstall; uninstalling can remove app-private data, so export or back it up first. The workflow builds the APK with the release profile and verifies it is non-debuggable and signed by the configured production certificate. This does not substitute for device installation or store-submission checks.

The Windows `.exe` and `.zip` receive detached Sigstore bundles, but this candidate does not perform native Authenticode signing. Windows-trusted signing would require the existing code-signing PFX and password to be available to CI, plus an Authenticode signing step.

v0.3.22 is a local validation candidate based on source commit `2f86dfa1fcfe3d90cdc1086c0d0b874d601d6bda`, adding small-model workflow, FIM, and bounded reverse-engineering tooling. Build-only Actions run `52304867367` passed all three platform jobs for package version v0.3.21 and verified Android production-key signing; it did not publish a GitHub Release. The v0.3.22 versioned candidate still needs its own build-only Actions run after its commit is approved and available to Actions. No tag or release has been created. Earlier release details below are historical.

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
