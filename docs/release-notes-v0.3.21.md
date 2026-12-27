# Synthexis KeimKern Studio v0.3.21 validation candidate

This is a local source candidate for review. Release packages have not been built or published.

## Craft Anything host migration

The native launcher now uses the Craft Anything `CraftApp` and mounts the KeimKern extension into the actual Harness flow. The integration is intended to provide the native Home, Make, project, and workbench experience rather than a standalone CLI-download wrapper.

The extension connects the host to retained KeimKern capabilities: Pseudo-AI, Chimera, the Orion-Synthexis API, universal code-based 3D asset generation, Spark project support, and optional GGUF inference. Seed AI/Seedify functionality and obsolete artifacts were removed.

## Verification and remaining limits

Both `cargo check --lib --no-default-features` and `cargo check --tests --no-default-features` pass. Focused runtime results were:

| Test filter | Result |
|---|---:|
| conversational | 28/28 passed |
| pseudo-fluency | 10/10 passed |
| pseudo-tools | 38/38 passed |
| cascade | 188/188 passed |
| generation memory | 4/4 passed |
| Craft integration | 23/23 passed |

`git diff --check`, Python syntax checks, schema parsing, and targeted obsolete-reference checks pass. The workspace still has broad `cargo fmt --all -- --check` differences across existing and vendored files; mass formatting was not applied. The compiler reported 640 library warnings and 100 test warnings.

Android-specific packaging has not been run in this environment. The Actions workflow requires the production Android keystore secrets and certificate fingerprint. The Android Cargo APK build currently uses the debug profile; production-key signing does not make it optimized or Play Store-ready. The Windows executable receives a detached Sigstore bundle in Actions, but Authenticode signing is not configured. A successful Actions package build would not establish production readiness or model parity.

## Planned release asset names

For version `0.3.21`, the Actions workflow expects these files; they have not yet been built and have no hashes:

| Platform | Expected filename |
|---|---|
| Linux `.deb` | `Synthexis-KeimKern-Studio_0.3.21_linux-amd64.deb` |
| Linux AppImage | `Synthexis-KeimKern-Studio_0.3.21_linux-x86_64.AppImage` |
| Linux tarball | `Synthexis-KeimKern-Studio_0.3.21_linux-x86_64.tar.gz` |
| Windows executable | `Synthexis-KeimKern-Studio_0.3.21_windows-x86_64.exe` |
| Windows archive | `Synthexis-KeimKern-Studio_0.3.21_windows-x86_64.zip` |
| Android arm64 APK | `Synthexis-KeimKern-Studio_0.3.21_android-arm64.apk` |
| Checksums | `Synthexis-KeimKern-Studio_0.3.21_SHA256SUMS.txt` |

The workflow creates a detached `<asset>.sigstore.json` bundle for every packaged artifact and the checksum file. These are expected filenames, not built artifacts or hashes.
