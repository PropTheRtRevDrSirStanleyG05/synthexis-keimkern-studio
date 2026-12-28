# Coding-workflow and Ghidra feature candidate — status index

This index distinguishes code present in the local candidate from design guidance and integrations that still need runtime wiring. The branch remains based on released `main` and is intended to stay local and unpublished.

## Implemented in the candidate

- **Repository map, project memory, and closed verification loop:** retained from earlier local feature commits. The existing workspace map and project-memory/checkpoint tools remain in place; focused baseline tests previously passed before this follow-up.
- **Toolchain broker:** the stdio MCP broker remains local and non-executing. It reports bounded language/toolchain observations and setup guidance.
- **Optional MCP recommendations:** the broker now lists jcodemunch-mcp (preferred over Serena for a narrower opt-in code-index/search complement), MAST (preferred over RepoMapper for targeted JS/TS declaration and relationship search), ast-grep-mcp, `@modelcontextprotocol/server-memory`, and mcp-server-git. The Craft Anything Plugins panel shows their sources, prerequisites, scope cautions, and alternatives. This is discovery and recommendation only: KeimKern does not install, launch, configure, or index with these servers.
- **Interface-First contract validation:** validates bounded requirement/interface/file/proof records and checks for duplicate IDs and incomplete “complete” claims. It does not create stubs or establish that behavior works.
- **Fresh-subtask packet validation:** checks bounded scope, acceptance criteria, isolation/base metadata, and preservation requirements. It does not start a session, create a worktree, or dispatch a task.
- **Living project records:** a tool can create root `PROGRESS.md` and `DECISIONS.md` templates only when both paths are absent. It does not infer repository status, update existing records, or make them automatically current.
- **Project-scoped test workflows:** the Harness discovers Cargo/pytest manifests and `proptest`, `insta`, and Hypothesis markers, reports runners already on PATH, and can run fixed `cargo test --workspace` or `pytest -q` commands with bounded output. It never installs packages or accepts snapshot updates.
- **Opt-in post-edit project checks:** an explicit project-panel setting pins a preinstalled runner's canonical path and SHA-256 under that project's inbox. Only successful Harness writes/edits to supported app files can trigger it; multiple enabled runners are aggregated. External edits, pre-commit hooks, and Git-hook installation are not watched or changed.
- **FIM request contract:** a capability-gated Rust API keeps prefix and suffix separate, bounds payloads, binds results to document/version/capability identities, rejects stale outputs, and returns a proposed edit rather than applying it. There is no provider adapter or editor UI connected yet.
- **Local deterministic scaffold planner/apply API:** accepts supplied file bytes, validates bounded relative paths and conflicts, previews a content digest, and can stage then create a new destination with provenance after the caller supplies the exact digest. It performs no network fetch, template-hook execution, command execution, dependency installation, or overwrite. It does not yet integrate `cargo generate`, `degit`, remote repositories, or a user-facing confirmation UI.
- **Ghidra and optional Deep-mode companions:** existing candidate support is preserved from prior commits; this follow-up does not replace or bundle those tools.

## Integrated build and reverse-engineering labs

These six workflows received hardening and focused fixture coverage. They remain **not production-ready**; the combined test suite has not passed after these changes.

- **Service virtualization:** fixture publication now stages and syncs a same-directory file and publishes it create-only; identical fixtures are idempotent, differing fixtures are refused, and concurrent publishers have coverage. Fixtures remain static HTTP stand-ins—not native database, authentication, or queue-protocol emulators. Project-list/start wiring, hostile-filesystem race resistance, and directory-entry crash durability remain open.
- **Environment capsules:** capsules now validate versions, project/path/hash/size/order fields, reject symlinks and traversal, bound reads, and publish without overwriting existing files. Capture still fingerprints metadata rather than preserving complete inputs; path operations retain race windows, and offline Nix input fetching does not make executed project code hermetic.
- **Ghidra Deep-mode evidence graph:** saved records require SHA-256 integrity fields, replay cases bind to the recorded evidence identities, and input scans are bounded. Comparison remains structural JSON only; hashes are unauthenticated, tool/locator metadata is caller supplied, original artifacts are not re-hashed, and cases do not execute target programs or independently acquire Ghidra/Frida/LLDB/network evidence.
- **Deterministic rebuild/repack and feasibility:** rebuild tree fingerprints are bounded and sorted; create-only publication syncs the destination directory and rolls back on sync failure; ELF export comparison filters to externally bound, defined, non-hidden symbols. Feasibility and matrix tools were not changed in this pass. Builds still execute foreign code without hermetic containment; full ABI/signature and semantic equivalence are not proven, APK output remains unsigned, and matrix rollback/recovery gaps remain.
- **Project executable specifications:** bounded file existence/content/JSON-pointer assertions produce immutable content-hashed spec and run records.
- **Incremental firmware rehosting:** memory is byte-addressed little-endian, so overlapping accesses across widths share bytes; ordered replay validates record version, sequence, and model hash. Transactions/concurrent updates are not atomic, architecture endianness is fixed, and no guest CPU, boot-chain, vendor-signature, or device emulation is provided.
- **Differential replay and minimization:** saved cases now require matching project/artifact/runner/argv/evidence provenance, evidence must cover both artifact hashes, and a total budget spans corpus runs and shrinking. QEMU user-mode plus bubblewrap is not an OS sandbox; cgroup CPU/memory limits and end-to-end public tool/approval/persistence validation remain absent.

## Guidance only; not yet implemented or runtime-wired

- Framework-specific property/snapshot generation and replay capture; detection and the generic Cargo/pytest test runs are implemented, but snapshot baselines are never accepted or rewritten.
- Pre-commit watchers, staged-content runs, and detection of edits made outside Harness build tools; the opt-in post-edit check is limited to successful in-app writes/edits.
- Headless Playwright/visual-verification policy; no browser runner, loopback/egress enforcement, screenshot capture, or visual-baseline management was added.
- A full Fresh Session Per Sub-Task workflow; only task-packet validation exists, not session creation, worktree isolation, or dispatch.
- FIM editor completion wiring and backend-specific capability negotiation/adapters.
- End-to-end MCP client management and server launching/version verification; only optional recommendations and PATH-presence hints exist.
- `cargo generate`, `degit`, and starter-repository acquisition; only a local data-only planner/apply API exists.

## Local verification

| Area | Result |
|---|---|
| Scaffold safety | **6/6 passed**, including apply-time plan revalidation, unsafe-path rejection, symlink-escape rejection, and destination no-replace race coverage. |
| Ghidra and Deep-mode focused checks | Ghidra release parser **3/3**, Ghidra UI smoke **5/5**, Deep-mode-without-Ghidra smoke **1/1**. |
| Craft Anything UI | Focused plugin interactions **3/3**; responsive-settings UI smoke **1/1**. The host lacked U+2318 in the app fonts, so tests append installed Noto Sans Symbols 2 only as a test fallback; assertions were unchanged and the actual layout, click, keyboard, and resize checks ran. |
| Core-lab formatting | `rustfmt --edition 2024 --check` passed for the seven owned Rust modules; `git diff --check` passed. |
| Engine library suite | The prior baseline at `b39f13b` was **1,155 passed, 0 failed, 0 ignored**. The current combined run stopped at compilation before tests: the evidence-graph borrow error found in this pass was fixed; compilation remains blocked by the concurrent `remote_scaffolding.rs:106` `Option::map_err` error. No post-change suite pass is claimed. |
| Remaining macOS-only ignored cases | The Linux engine run reports no ignores. Two source cases remain gated for macOS: native window capture requires a desktop and Screen Recording permission; LLDB integration requires macOS developer tools and permission to launch the debugger. Neither was counted as passed on Linux. |
| macOS CI availability | The regular gate matrix is Ubuntu/Windows and selects Windows for the platform crate. The vendored release workflow specifies `macos-15` for macOS build/packaging, not these integration tests; no Screen Recording permission grant or macOS test command is configured. |
| Prior target-dir and engine-list fixes | The target-dir test invokes Cargo's test-provided executable to avoid the sandbox PATH wrapper overriding `CARGO_HOME`; the engine-listing test checks all five current builders (Unity, Unreal, Godot, Spark, Rust). |
| Headless parity | **8 passed, 0 failed.** `set_keimkern_extension` and `set_android_file_dialog` are classified as app-startup registration plumbing, not user-facing actions. |
| Full UI smoke suite | **189 passed, 0 failed, 0 ignored**, with assertions intact and the test-only Noto Sans Symbols 2 fallback. |
| Windows GNU no-replace cross-check | **Passed:** `cargo check --target x86_64-pc-windows-gnu --no-default-features --lib` type-checked the Windows `MoveFileExW` path using the installed MinGW toolchain. This was compile-time validation; Windows runtime execution was not performed. The check emitted 640 library warnings. |

See [Toolchain broker](toolchain-broker.md), [Workflow contracts, memory, and sessions](workflow-contracts-memory-sessions.md), [Testing, watchers, and browser verification](workflow-testing-watchers-browser.md), [FIM and scaffolding](workflow-fim-scaffolding.md), and [implementation standards](workflow-implementation-standards.md) for safety constraints and source references. Standards sources: [accessibility](https://github.com/storytold/craft-contrib/blob/main/standards/accessibility.md), [naming](https://github.com/storytold/craft-contrib/blob/main/standards/naming.md), and [testing](https://github.com/storytold/craft-contrib/blob/main/standards/testing.md).
