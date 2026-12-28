# Synthexis KeimKern Studio v0.3.22 validation candidate

This local versioned candidate is based on source commit `2f86dfa1fcfe3d90cdc1086c0d0b874d601d6bda`. It is not tagged, published, or built as v0.3.22.

## Candidate highlights

- Adds Harness-integrated workflow tools for repository/project maps, interface-first contracts and verification packets, project memory, fresh-subtask packets, deterministic scaffolding, opt-in post-edit checks, and a local toolchain/MCP broker.
- Adds a FIM editor with a separate HTTP provider adapter, UTF-8-safe selections, version-bound edits, and explicit apply/undo/save; Android uses the SAF picker for source files.
- Adds bounded reverse-engineering workflows for deterministic artifact rebuild/repack, firmware/rehosting, service fixtures, environment capsules, executable specifications, and provenance-linked evidence/replay. These are integrated tool slices, not complete production-grade emulation or independent evidence acquisition.

## Validation and remaining limits

Build-only GitHub Actions run `52304867367` passed the Linux, Windows, and Android platform jobs for version `0.3.21`; Android production-key signing was verified. It did not publish a GitHub Release. That run used the `0.3.21` package version, so it does not validate the new `0.3.22` versioned candidate. A fresh build-only run with `publish=false` is still required after the candidate commit is approved and available to Actions.

The recorded broad engine suite had 1,201 passes and one environment-related failure caused by invoking a prebuilt test without Cargo's `CARGO` environment; that exact filter passed 1/1 with Rustup Cargo, but the broad suite was not rerun. The feature index records remaining gaps in real third-party MCP package launch/tool invocation, complete service virtualization and environment replay, independent Ghidra/runtime evidence acquisition, semantic/ABI-verified rebuilds, production firmware boot/trust, staged-content/pre-commit wiring, and broad route/viewport browser QA. This candidate is validation-only, not a production-readiness or model-parity claim.

## Expected v0.3.22 assets

These are workflow naming expectations, not local artifacts or verified hashes. The v0.3.22 packages and checksums do not exist until the versioned build-only Actions run completes.

| Platform | Expected filename |
|---|---|
| Linux `.deb` | `Synthexis-KeimKern-Studio_0.3.22_linux-amd64.deb` |
| Linux AppImage | `Synthexis-KeimKern-Studio_0.3.22_linux-x86_64.AppImage` |
| Linux tarball | `Synthexis-KeimKern-Studio_0.3.22_linux-x86_64.tar.gz` |
| Windows executable | `Synthexis-KeimKern-Studio_0.3.22_windows-x86_64.exe` |
| Windows archive | `Synthexis-KeimKern-Studio_0.3.22_windows-x86_64.zip` |
| Android arm64 APK | `Synthexis-KeimKern-Studio_0.3.22_android-arm64.apk` |
| Checksums | `Synthexis-KeimKern-Studio_0.3.22_SHA256SUMS.txt` |

The release workflow also creates a detached `.sigstore.json` bundle for every published artifact and checksum file.
