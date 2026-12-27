# Craft Anything Harness integration

Synthexis KeimKern Studio now launches the actual Craft Anything `CraftApp` UI and workflow. It uses the vendored upstream source at `vendor/craft-anything` (commit `fa670de076be94b472661e4182478af18f7c7237`, v0.8.0, MIT OR Apache-2.0); it is not an imitation panel or a download-only CLI wrapper.

## What the app contains

The upstream Craft Anything shell provides its Home and Make flows, project handling, and workbench. KeimKern installs an extension inside that host with these pages:

- **Pseudo-AI:** local symbolic, deterministic, and probabilistic responders.
- **API:** local Orion-Synthexis API controls, including No-Auth and BYOK escalation options.
- **3D:** universal code-based asset creation and validated GLB, OBJ, and STL export. Provider choices include local Pseudo-AI and explicitly selected API endpoints; remote prompt submission requires a disclosure acknowledgement. See [Code-in-3D](code-in-3d.md).
- **Spark:** STANBEYOND Spark as an engine target in Craft's game workflow, with pinned asset discovery/download and starter-project creation. Downloads require an explicit action and are not automatically installed or executed.

Spark projects receive bounded `project.json` validation in Craft's build checks. The starter scaffold includes Lua and STANBEYOND Basic files. On Android, folder selection and file creation use the system document picker; exported GLB payloads are bounded.

## Legacy surface

The previous standalone sidecar imitation panel and the Orion-Synthexis `craft_anything` HTTP/tool routes have been removed. The active UI does not require an installed `craft-anything-cli`; the ordinary Orion-Synthexis API and Code-in-3D API remain separate supported interfaces.

## Verification status

The desktop library check passed after the host integration. Android cross-compilation remains unverified because the workspace ran out of free space; Spark play testing against a real engine binary also remains pending. No commit, push, or release has been made.
