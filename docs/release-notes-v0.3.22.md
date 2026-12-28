# Synthexis KeimKern Studio v0.3.22 validation candidate

The package artifacts below were built from source commit `b281fac97dd548a5d7973dedffab314bf3a340a0`. This is a build-only validation result: `publish=false`, no v0.3.22 tag exists, and no GitHub Release was published. The current local review adds documentation only after that source commit.

## Candidate highlights

- Adds Harness-integrated workflow tools for repository/project maps, interface-first contracts and verification packets, project memory, fresh-subtask packets, deterministic scaffolding, opt-in post-edit checks, and a local toolchain/MCP broker.
- Adds a FIM editor with a separate HTTP provider adapter, UTF-8-safe selections, version-bound edits, and explicit apply/undo/save; Android uses the SAF picker for source files.
- Adds bounded reverse-engineering workflows for deterministic artifact rebuild/repack, firmware/rehosting, service fixtures, environment capsules, executable specifications, and provenance-linked evidence/replay. These are integrated tool slices, not complete production-grade emulation or independent evidence acquisition.
- Adds BYOK and local GGUF planner/actor configuration: use one model for both tasks or select a separate planning model, plus an optional Vision Sub-Agent model. The tier order remains **Pseudo-AI → No-Auth → BYOK → GGUF**; planning, acting, and vision roles apply only after escalation reaches BYOK or GGUF. No-Auth remains a text-only single-model stage, and Pseudo-AI composes the final answer from escalated evidence.
- Keeps external image sharing off unless explicitly enabled for BYOK vision. Only inline images attached to the latest user turn are eligible; previous-turn images and remote image URLs are not forwarded, and No-Auth never receives images. Session context remains off by default. Local GGUF vision uses llama.cpp MTMD and requires a compatible model/mmproj pair.

## Validation and remaining limits

Focused verification for the model-role/vision changes passed: `cargo check --lib --no-default-features --features gguf-llama-mtmd`; `cargo test --lib --no-default-features --features gguf-llama-mtmd escalation::tests` (**9 passed**); and the private PseudoOnly escalation regression, public PseudoOnly no-escalation regression, GGUF task-model validation, and invalid-startup-settings tests (**1 passed each**). `git diff --check` passed. These focused results are not a full project test-suite run.

The MTMD integration compiles, but successful local image inference has **not** been verified: no compatible real GGUF/mmproj model pair was available for a runtime smoke test.

Build-only GitHub Actions run `52325447965` for commit `b281fac97dd548a5d7973dedffab314bf3a340a0` passed the Validation, Linux, Windows, and Android jobs; Android production-key signing passed. The downloaded `verified-release-v0.3.22` bundle contains the six packages, `SHA256SUMS`, and seven Sigstore sidecars. Local `sha256sum -c Synthexis-KeimKern-Studio_0.3.22_SHA256SUMS.txt` passed for all six packages. The Release job skipped publication because `publish=false`.

| Artifact | SHA-256 |
|---|---|
| `Synthexis-KeimKern-Studio_0.3.22_android-arm64.apk` | `c67f006f39a7f141e5d43071ad42f37194d9586ffec693f14e9bcc7af0a6b674` |
| `Synthexis-KeimKern-Studio_0.3.22_linux-amd64.deb` | `270af8d9cc0fbe286a2b95cde6cbc9345fd504d9da530a972ccb514f7b3aeb14` |
| `Synthexis-KeimKern-Studio_0.3.22_linux-x86_64.AppImage` | `ebf841fcf5bd1fa399223a00c7f03badf185e95a4a9782aa9cf1a64f318929ac` |
| `Synthexis-KeimKern-Studio_0.3.22_linux-x86_64.tar.gz` | `8c89faa5884b736f04585162dea27d4c313e86e60460bf0c2f9f66544d6e57cd` |
| `Synthexis-KeimKern-Studio_0.3.22_windows-x86_64.exe` | `9c3f1e5acec75115ebe20f6d3d5cacc6c123f9f6bfd8d0cd486247ff77da2e2d` |
| `Synthexis-KeimKern-Studio_0.3.22_windows-x86_64.zip` | `354510caeba03c889d9af6c9fea2137670f7c3a3399ae4c86a4401f16b9aece5` |
| `Synthexis-KeimKern-Studio_0.3.22_SHA256SUMS.txt` | `a3fa2e3e1080219dbca359f6c2dee4ab7646813eff7e957c27b9d68feacb3a53` |

The verified bundle included one detached `.sigstore.json` sidecar for each of the six package files and the checksum file.

The recorded broad engine suite had 1,201 passes and one environment-related failure caused by invoking a prebuilt test without Cargo's `CARGO` environment; that exact filter passed 1/1 with Rustup Cargo, but the broad suite was not rerun. Remaining coding and reverse-engineering gaps include real third-party MCP package launch/tool invocation, complete service virtualization and environment replay, independent Ghidra/runtime evidence acquisition, semantic/ABI-verified rebuilds, production firmware boot/trust, staged-content/pre-commit wiring, and broad route/viewport browser QA. This candidate is validation-only, not a production-readiness or model-parity claim.
