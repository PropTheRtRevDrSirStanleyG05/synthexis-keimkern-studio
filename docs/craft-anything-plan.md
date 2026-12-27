# Craft Anything — implemented integration

Status: **implemented locally, unreleased** (2026-12-27). This file
keeps its original filename; it formerly held the integration plan
(Stanley, 2026-12-12, plan only, nothing shipped in v0.2.0). The
plan has now been built. User-facing guide:
[docs/craft-anything.md](craft-anything.md). Nothing here is pushed
or released until Stanley approves it.

## Upstream verification (plan step 1, done)

- Upstream: `storytold/craft-anything`, commit `fa670de`,
  version **v0.8.0**.
- Licence: **MIT OR Apache-2.0** (permissive; compatible with this
  project's licensing rules).
- Surface: clean-room build harness driving an existing coding
  agent; **320 MCP tools**; rebuild pipeline
  **Study → Build → Check → Ready**.
- No upstream code is vendored. Craft Anything runs as a separate,
  user-installed sidecar process (`craft-anything-cli`; the desktop
  `craft-anything` binary has no CLI mode in v0.8.0 and is never
  spawned); it is **not bundled** in this repo or in release
  packages. Discovery order: `$KEIMKERN_CRAFT_ANYTHING_BIN` →
  bundled-adjacent beside the Studio executable (including
  `craft-anything/` and `sidecars/` subdirectories) → `PATH`. A
  set-but-unusable env override is an error, not a silent fallthrough.

## What was built

Core module `src/craft_anything.rs` (separate change) owns sidecar
discovery, process execution, job state, backend configuration, and
per-action argument validation, behind this contract:

- `status_value() -> Value`
- `tool_definition() -> Value`
- `handle_action(action: &str, args: &Value) -> Result<Value, String>`

Actions: `status`, `doctor`, `commands`, `mcp_tools`, `mcp_call`,
`rebuild_start`, `job_status`, `job_list`, `job_cancel`, `job_logs`,
`job_answer`, `project_state`, `configure_backend`.

API/tool integration in `src/api.rs`:

- `GET /v1/orion-synthexis/craft-anything` — status, wrapped with
  attribution (`tier: "craft-anything"`,
  `mechanism: "craft-anything-status"`, `expert_wakes: 0`).
- `POST /v1/orion-synthexis/craft-anything` — `{"action", "args"}`
  dispatch. Unknown actions, non-object `args`, and unknown
  top-level fields fail closed with 400.
- `craft_anything` tool: core `tool_definition()` added to
  `tools_list` (normalized to the standard function envelope, with
  the API layer's `confirm` and nested-`args` fields declared in
  the schema) and dispatched in `call_tool_raw`. The core schema is
  flat (`{action, ...fields}`); nested `{action, args}` is also
  accepted. Both normalize to `(action, args)`; mixing them is
  rejected.
- **Confirm gate:** mutating actions (`rebuild_start`, `job_cancel`,
  `job_answer`, `configure_backend`, and `mcp_call`, since an
  arbitrary upstream tool may mutate) require explicit
  `confirm: true` inside `args`, enforced in the API layer before
  any core/sidecar code runs.
- **Auth/limits inherited, not reinvented:** the routes sit behind
  the existing private-profile bearer-token auth, Host/Origin
  policy, header/body limits, and bounded worker pool. The
  public/tunnel profile's route allowlist excludes them, so
  anonymous callers get 404.
- **Attribution:** results carry tier `craft-anything` and mechanism
  `craft-anything-<action>`; the tier is registered in the unified
  attribution stats and listed by `GET /v1/orion-synthexis/tiers`
  as kind `external-sidecar`. It is neither a Pseudo-AI tier nor a
  generator expert wake, and structured results are returned
  unaltered (no Pseudo-AI text conditioning).
- Tests in `src/api.rs` cover the tool schema/action enum, the
  confirm gate for every mutating action, endpoint/tool argument
  parsing, and live HTTP status dispatch (including token auth and
  public-profile exclusion) using the `status` action, which needs
  no installed sidecar.

## Behaviour rules (from the plan, enforced)

- Craft Anything is a harness surface, not a model: Pseudo-AI tiers
  and the Chimera/GGUF backends remain the intelligence; the sidecar
  orchestrates build tasks. No bundled third-party model weights.
- **Clean room is the default** study mode. **Deep** mode requires
  `"mode": "deep"` plus `"deep_acknowledged": true` in the job
  arguments; it is never the default and never implied.
- `configure_backend` points Craft Anything at the **local
  Orion-Synthexis backend** (loopback base URL enforced; default
  `http://127.0.0.1:8765/v1`, model `orion-synthexis`) only when
  explicitly called with `confirm: true`. It writes/merges a marked
  block in `config.toml` only if the file is absent, carries the
  integration's marker, or already has the Orion-Synthexis backend;
  a foreign config is refused untouched, and any change is preceded
  by a timestamped backup. Key/token arguments are refused.
- **No shell:** sidecar invocation uses an allowlisted argv, never a
  shell command string built from request data.
- **No autonomous publishing/pushing** from the harness; jobs end at
  Ready (local artifact) for human inspection.
- **No secrets:** API tokens/credentials are not written into Craft
  Anything configuration, passed to the sidecar, or logged.
- **Android: unavailable.** No sidecar execution path in the Android
  build; status reports unavailability.

## Not done / caveats

- **Real sidecar/agent/hardware untested.** This round's tests use
  the `status` action with no sidecar installed. An end-to-end
  rebuild against installed upstream v0.8.0, a real coding-agent
  backend, and Stanley's hardware still needs to happen before any
  capability claim.
- A GUI panel ships in the core module (Settings/core lab, beside
  the cluster panel); it has not been exercised on a real device or
  with a real sidecar in this round.
- No build-task benchmark run (plan step 4). Benchmarks run only on
  Stanley's order under the standing protocol (pre-memory looping
  Off, post-memory 9B; new vs old side by side).
- Local only: no push, no release, until Stanley's go-ahead.
