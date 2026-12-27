# Craft Anything in Orion-Synthexis

Craft Anything is integrated as a clean-room build harness surface of
Orion-Synthexis: it orchestrates build/rebuild jobs through an
external sidecar process, while Pseudo-AI, the Chimera core, and the
local GGUF tier remain the intelligence. It is not a model, it ships
no model weights, and it does not replace any existing tier.

Upstream: `storytold/craft-anything`, verified at commit `fa670de`,
version **v0.8.0**, licensed **MIT OR Apache-2.0**. No upstream code
is vendored into this repository; the sidecar is a separate program
you install yourself (see below). Upstream exposes **320 MCP tools**,
reachable here through the `mcp_tools` / `mcp_call` actions.

Status: implemented locally (API endpoint + tool). Not yet released,
and not yet validated against a real installed sidecar, a real
coding agent, or Stanley's hardware — see Caveats.

## How a rebuild runs

A rebuild job moves through four phases:

1. **Study** — the harness studies the target's behaviour/spec.
2. **Build** — it drives the configured coding-agent backend to
   produce the implementation.
3. **Check** — the result is verified (tests/type checks as the
   project provides) before anything is presented as done.
4. **Ready** — the verified artifact is ready for you to inspect.
   Ready never means published: there is no autonomous publishing,
   pushing, or releasing from the harness. That stays a separate,
   manual, explicit step by you.

Two study modes:

- **Clean room (default).** The rebuild is done from behaviour and
  specification, without copying the original source. This is the
  default for every job; you do not have to ask for it.
- **Deep.** A deeper mode that lets Craft Anything read a target's
  code, files, and page source. Deep is never the default and never
  implied: it requires both `"mode": "deep"` and
  `"deep_acknowledged": true` in the job arguments. Without that
  explicit acknowledgement the job is refused Deep and Clean room
  (`"mode": "clean_room"`, the default) is the only mode that runs.

## Installing the sidecar

The Craft Anything binary is **not bundled** with Synthexis KeimKern
Studio — not in this repo and not in release packages. Install
upstream v0.8.0 yourself; the integration drives its
`craft-anything-cli` executable (the plain `craft-anything` desktop
app has no CLI mode in v0.8.0, so it is reported as desktop-only and
never spawned). Discovery order:

1. `$KEIMKERN_CRAFT_ANYTHING_BIN`, if set (an explicitly configured
   binary is trusted whatever its file name; if it is set but not an
   executable file, discovery reports that error instead of silently
   falling through),
2. bundled-adjacent locations beside the Studio executable (its
   directory, plus `craft-anything/` and `sidecars/` subdirectories)
   — only relevant if a future package ever ships one there,
3. your `PATH`.

The `status` and `doctor` actions report what was found and where,
so run those first if the sidecar is not detected. With no sidecar
installed, `status` still answers and reports the sidecar as
unavailable; actions that need the sidecar fail closed with an
error instead of guessing.

On **Android** the integration is unavailable: there is no sidecar
execution path in the Android build, and status reports that rather
than pretending otherwise.

## Pointing Craft Anything at Orion-Synthexis

`configure_backend` explicitly configures Craft Anything's agent
backend to use this local Orion-Synthexis API (default base URL
`http://127.0.0.1:8765/v1`, model id `orion-synthexis`) instead of
some other provider. Rules:

- It only ever runs when you explicitly call it with
  `confirm: true`; nothing configures itself on startup, on status,
  or as a side effect of another action.
- It writes/merges a marked Orion-Synthexis backend block in Craft
  Anything's `config.toml` only when the file is absent, already
  carries this integration's marker block, or already contains the
  Orion-Synthexis backend. A foreign config is **refused untouched**
  — never overwritten. Before any change to an existing file, a
  timestamped backup (`config.toml.keimkern-backup-<ms>`) is made
  beside it; if the backup fails, nothing changes.
- The base URL must be loopback; a non-loopback backend URL is
  refused.
- Secrets are not embedded: key/token/password arguments are
  refused outright, and the local API token (if you configured one)
  is not written into Craft Anything's configuration or handed to
  the sidecar.

## API

Both routes are on the private API profile only. They inherit the
existing bearer-token auth (required when a token is configured),
Host/Origin policy, request size/header limits, and bounded worker
pool. The public/tunnel profile does not expose them at all
(anonymous callers get 404).

### Status

```
GET /v1/orion-synthexis/craft-anything
```

Returns the core status value (sidecar discovery, availability,
platform support) wrapped with Orion-Synthexis attribution:
`tier: "craft-anything"`, `mechanism: "craft-anything-status"`,
`expert_wakes: 0`. Craft Anything is attributed as its own
external-sidecar tier — it is neither a Pseudo-AI answer nor a
generator expert wake.

### Actions

```
POST /v1/orion-synthexis/craft-anything
{"action": "<action>", "args": { ... }}
```

`args` must be a JSON object (it may be omitted for actions that
need none). Unknown actions and unknown top-level fields are
rejected. Action-specific fields inside `args` are validated by the
core; the `commands` and `doctor` actions describe what the
installed sidecar supports.

| Action | Purpose | Mutates |
|---|---|---|
| `status` | Sidecar discovery/availability status | no |
| `doctor` | Environment/configuration diagnostics | no |
| `commands` | Commands the sidecar exposes | no |
| `mcp_tools` | List the upstream MCP tools (320 in v0.8.0) | no |
| `mcp_call` | Invoke one upstream MCP tool | **yes — confirm** |
| `rebuild_start` | Start a Study → Build → Check → Ready job | **yes — confirm** |
| `job_status` | Status of one job | no |
| `job_list` | List jobs | no |
| `job_cancel` | Cancel a running job | **yes — confirm** |
| `job_logs` | Logs for one job | no |
| `job_answer` | Answer a question a job is waiting on | **yes — confirm** |
| `project_state` | State of a Craft Anything project | no |
| `configure_backend` | Point the backend at local Orion-Synthexis | **yes — confirm** |
| `engines` | Engine catalog + discovery (`probe: true` = bounded Spark `--version`) | no |
| `engine_download` | Download STANBEYOND Spark v0.1.2 into the engine store | **yes — confirm** |
| `engine_scaffold` | Write a minimal STANBEYOND Spark project scaffold | **yes — confirm** |

Every mutating action requires explicit `"confirm": true` inside
`args`, enforced at the API layer before any core or sidecar code
runs. `mcp_call` is gated too, because an arbitrary upstream tool
may itself mutate state. A missing, `false`, or non-boolean confirm
is a 400 error; nothing runs.

Example (read-only):

```
curl -s http://127.0.0.1:8765/v1/orion-synthexis/craft-anything \
  -H 'Content-Type: application/json' \
  -d '{"action": "job_list", "args": {}}'
```

Add `-H 'Authorization: Bearer <token>'` if your API is configured
with a token. A mutating call looks the same, with the confirm flag
inside `args`, e.g. `"args": {"confirm": true, ...}` plus whatever
action-specific fields `commands`/`doctor` describe for your
installed sidecar version.

### Tool surface

The same dispatch is available as the `craft_anything` tool in
`GET /v1/orion-synthexis/tools` (definition supplied by the core
module) and via `POST /v1/orion-synthexis/tools/call`:

```
{"tool": "craft_anything",
 "arguments": {"action": "status"}}
```

Tool arguments are flat per the tool schema (`{action, ...fields}`,
e.g. `target`/`request`/`mode` for `rebuild_start`, `job_id` for
job actions, `tool`/`arguments` for `mcp_call`); the nested
`{action, args}` shape mirroring the endpoint is also accepted.
For mutating actions pass `"confirm": true` (declared in the tool
schema). The
action allowlist, args-object check, and confirm gate apply
identically; results carry `tier: "craft-anything"` and mechanism
`craft-anything-<action>` attribution, and structured results are
returned unaltered (they do not pass through Pseudo-AI text
conditioning).

## Engine targets (Unity / Unreal / Godot / Rust / STANBEYOND Spark)

`rebuild_start` accepts `"engine": "unity" | "unreal" | "godot" |
"rust" | "spark"` (display names like `"STANBEYOND Spark"` also work;
the GUI panel has the same selector as a dropdown). The selection is
recorded on the job (`engine` / `engine_display_name`) and appended to
the Craft request as a structured brief: project format, scripting,
scaffold layout, MCP guidance and the check step that must pass
before the build counts as Ready. Craft Anything has no engine flag,
so the brief travels inside the request text; the person's original
request stays verbatim at its head.

The `engines` action lists the catalog with per-engine discovery.
Unity, Unreal Engine, Godot and Rust are user-installed: KeimKern
reports a PATH hit if one exists and never downloads or installs
them. **STANBEYOND Spark** (Stanley's engine, v0.1.2, MIT OR
Apache-2.0) is fully wired:

- **Discovery** (never executes anything): `$KEIMKERN_SPARK_BIN`,
  then the KeimKern engine store (`$KEIMKERN_ENGINE_STORE`, else the
  platform data dir under `keimkern/engines/spark/0.1.2/`), then
  `PATH` (`stanbeyond-spark` / `stanbeyond-engine`). An unusable env
  var fails closed with an error instead of falling through.
- **Download** (`engine_download`, `confirm: true` required): fetches
  the platform-appropriate asset from the pinned GitHub release
  `PropTheRtRevDrSirStanleyG05/stanbeyond-spark` `v0.1.2` — Windows
  `stanbeyond-spark.exe`, Linux
  `STANBEYOND-Spark-0.1.2-x86_64.AppImage` (portable, preferred).
  The Debian package (`stanbeyond-spark_0.1.2_amd64.deb`) and Android
  package (`stanbeyond-spark-release.apk`) are listed in the catalog
  and fetched only when named explicitly via `"asset"`; there is no
  macOS target. HTTPS GitHub hosts only (redirects included),
  512 MiB cap, checksum verified against the GitHub release-metadata
  digest when one is published, otherwise the SHA-256 is recorded in
  `spark-download.json` beside the asset. The write is atomic
  (`.part` + rename); a different existing asset needs
  `"replace": true`. **The download is never installed or executed
  automatically** — the only execution is an explicit
  `engines` call with `"probe": true`, which runs one bounded
  `--version` on the discovered binary.
- **Use**: the Spark brief tells Craft to build `project.json`
  (format `stanbeyond-1`, scenes with objects and linear
  When / If / Do event rows — dropdowns/checkboxes, no node graph),
  `scripts/main.lua` and/or `scripts/main.basic` (Lua and STANBEYOND
  Basic are both first-class), `mods/` + `addons/` folders, and to
  drive Spark's MCP server (`stanbeyond-engine --mcp-stdio`, or
  `--mcp-http [ADDR]` on localhost): `get_lua_reference` /
  `get_basic_reference` before writing code, `create_object` /
  `set_property` / `add_event_row` / `run_lua` / `run_basic` /
  `create_script` to build, `list_objects` to inspect, and the
  `run_play_test` check step before Ready. If Spark is not installed,
  the brief says so and points at `engine_download` instead of
  letting the agent fetch anything itself.
- **Scaffold** (`engine_scaffold`, `confirm: true`): writes that
  minimal Spark project (project/scene JSON, Lua + Basic starter
  scripts, `mods/`/`addons/`/`scripts/`) into a new or empty folder.
  Other engines are guidance-only.

## Security rules

- **No shell.** The sidecar is invoked as a process with an
  allowlisted argument vector; request data is never interpolated
  into a shell command string.
- **No autonomous publish.** Jobs end at Ready (local artifact).
  Publishing, pushing, and releasing are never done by the harness.
- **No secrets.** API tokens and other credentials are not written
  into Craft Anything configuration, passed to the sidecar, or
  logged by this integration.
- **Confirm gate.** Mutating actions need explicit `confirm: true`
  in `args` (see above), so a bare model/script tool call cannot
  start, cancel, or answer a job, invoke an arbitrary MCP tool,
  reconfigure the backend, download Spark, or write a scaffold.
- **Downloads are inert.** The Spark asset lands in the engine store
  only: never installed, never executed automatically, checksum-
  verified or SHA-256-recorded, HTTPS GitHub hosts only.
- **Private profile only.** Loopback by default; a non-loopback
  bind already requires a bearer token for the whole API, and the
  public/tunnel profile excludes these routes entirely.
- **Clean room by default.** Deep mode requires `"mode": "deep"`
  plus `"deep_acknowledged": true` per job (see above).

## Caveats

- The sidecar is not bundled and was **not** exercised end-to-end in
  this round: real-sidecar, real-agent, and real-hardware runs are
  still untested. API-layer tests cover the endpoint, tool schema,
  attribution, auth/public-profile behaviour, and the confirm gate
  using the `status` action, which needs no sidecar.
- Android: unavailable (no sidecar execution path; the Spark APK is
  catalog-listed for manual installation only).
- The Spark download path is fixture-tested (fake fetcher); a real
  GitHub download and a real Spark binary probe on Stanley's hardware
  are still untested.
- No benchmark of build-task quality has been run; benchmarks run
  only on Stanley's order under the standing protocol.
- This integration is local and unreleased until Stanley approves a
  push/release.

## 3D assets via code-in-3D

`rebuild_start` accepts `"code3d": true` (or
`"asset3d": {"language": "keim-scene|threejs|babylon|openscad|cadquery|blender-python|spark-lua|spark-basic|gltf"}`),
which appends the KeimKern code-in-3D brief to the Craft request and
records `code3d` on the job. The brief directs Craft to make every
3D asset by model-written scene code executed through KeimKern
code-in-3D (`code3d` tool / `POST /v1/orion-synthexis/code3d`,
provider `auto`) with validated GLB/OBJ/STL exports and provenance —
never a fal.ai or hosted image-to-3D default (fal is optional legacy
only). See [code-in-3d.md](code-in-3d.md).
