# Synthexis KeimKern Studio v0.3.22 local review

The existing package bundle and build-only GitHub Actions run were produced from source commit `b281fac97dd548a5d7973dedffab314bf3a340a0`. The local review candidate includes later No-Auth vision and typed-handoff changes beyond that source commit; those changes are not included in the earlier build. The Actions run used `publish=false`; no v0.3.22 tag or GitHub Release was created.

## Candidate highlights

- Adds Harness-integrated workflow tools for repository/project maps, interface-first contracts and verification packets, project memory, fresh-subtask packets, deterministic scaffolding, opt-in post-edit checks, and a local toolchain/MCP broker.
- Adds a FIM editor with a separate HTTP provider adapter, UTF-8-safe selections, version-bound edits, and explicit apply/undo/save; Android uses the SAF picker for source files.
- Adds bounded reverse-engineering workflows for deterministic artifact rebuild/repack, firmware/rehosting, service fixtures, environment capsules, executable specifications, and provenance-linked evidence/replay. These are integrated tool slices, not complete production-grade emulation or independent evidence acquisition.
- Keeps escalation ordered **Pseudo-AI → No-Auth → BYOK → GGUF**. BYOK and GGUF support one shared planning/acting model or distinct planner and actor models, plus a selectable Vision Sub-Agent. Those role settings apply only after escalation reaches BYOK or GGUF; Pseudo-AI composes the final answer from escalated evidence.
- No-Auth remains a text-only stage, but image requests can first use the configured on-device Vision Sub-Agent. It analyzes only inline images attached to the latest user turn; remote image URLs are not fetched. It selects the Vision Sub-Agent GGUF path, falling back to the acting-model path or default local GGUF path, and requires a compatible vision `mmproj`. No-Auth is skipped for an image request if local vision cannot produce observations; the image itself is never sent to No-Auth.
- Sharing locally produced image observations with No-Auth requires separate, default-off consent. With consent, only untrusted text observations are added to the No-Auth prompt; raw image bytes and image URLs remain local. Without consent, observations stay on-device for Pseudo-AI's final composition. BYOK image sharing is a separate opt-in and only the latest user-turn inline images are eligible; remote image URLs and earlier-turn images are not forwarded. Session context sharing also remains off by default.
- Adds a compact typed Fresh Dispatch handoff persisted in Project Memory and shown in the UI: goal, constraints, Git-derived changed files, verified checks, open blocker, and next action. Check evidence is included only when a completed ACP check call has explicit successful tool output; assistant prose is not accepted as verification. Path and symlink checks protect persisted handoff file references.

## Focused verification and remaining limits

- `cargo check --lib --no-default-features --features gguf-llama-mtmd` completed successfully after the final functional change, with warnings and no errors. The final local-vision edit after that check only adjusted formatting.
- Focused handoff/evidence unit tests were added for persistence and backward compatibility, path rejection, Git changed-file collection, missing check evidence, and ACP success classification. They were not run: only 148 MB remained on the filesystem after the MTMD build.
- Rust 2021 `rustfmt --check` passes for `src/fresh_dispatch.rs`, `src/project_memory.rs`, and `src/repo_agent.rs`. Checks of the broader vision files still report formatting differences outside the latest local-vision edits; no whole-file formatting pass was applied to avoid unrelated churn. `git diff --check` is recorded in the local review manifest after the final edits.
- The MTMD integration compiles, but real GGUF/mmproj image inference has **not** been verified: no compatible model/mmproj pair was available for a runtime smoke test.
- Build-only GitHub Actions run `52325447965` for the earlier source commit `b281fac97dd548a5d7973dedffab314bf3a340a0` passed Validation, Linux, Windows, and Android jobs; Android production-key signing passed. Those results do not validate the current local review edits. The downloaded `verified-release-v0.3.22` bundle contains six packages, `SHA256SUMS`, and seven Sigstore sidecars. Local `sha256sum -c Synthexis-KeimKern-Studio_0.3.22_SHA256SUMS.txt` passed for all six packages. The Release job skipped publication because `publish=false`.

| Artifact | SHA-256 |
|---|---|
| `Synthexis-KeimKern-Studio_0.3.22_android-arm64.apk` | `c67f006f39a7f141e5d43071ad42f37194d9586ffec693f14e9bcc7af0a6b674` |
| `Synthexis-KeimKern-Studio_0.3.22_linux-amd64.deb` | `270af8d9cc0fbe286a2b95cde6cbc9345fd504d9da530a972ccb514f7b3aeb14` |
| `Synthexis-KeimKern-Studio_0.3.22_linux-x86_64.AppImage` | `ebf841fcf5bd1fa399223a00c7f03badf185e95a4a9782aa9cf1a64f318929ac` |
| `Synthexis-KeimKern-Studio_0.3.22_linux-x86_64.tar.gz` | `8c89faa5884b736f04585162dea27d4c313e86e60460bf0c2f9f66544d6e57cd` |
| `Synthexis-KeimKern-Studio_0.3.22_windows-x86_64.exe` | `9c3f1e5acec75115ebe20f6d3d5cacc6c123f9f6bfd8d0cd486247ff77da2e2d` |
| `Synthexis-KeimKern-Studio_0.3.22_windows-x86_64.zip` | `354510caeba03c889d9af6c9fea2137670f7c3a3399ae4c86a4401f16b9aece5` |
| `Synthexis-KeimKern-Studio_0.3.22_SHA256SUMS.txt` | `a3fa2e3e1080219dbca359f6c2dee4ab7646813eff7e957c27b9d68feacb3a53` |

The earlier broad engine suite recorded 1,201 passes and one environment-related failure caused by invoking a prebuilt test without Cargo's `CARGO` environment; that exact filter passed 1/1 with Rustup Cargo, but the broad suite was not rerun. Remaining coding and reverse-engineering gaps include real third-party MCP package launch/tool invocation, complete service virtualization and environment replay, independent Ghidra/runtime evidence acquisition, semantic/ABI-verified rebuilds, production firmware boot/trust, staged-content/pre-commit wiring, and broad route/viewport browser QA. This is a validation candidate, not a production-readiness or model-parity claim.
