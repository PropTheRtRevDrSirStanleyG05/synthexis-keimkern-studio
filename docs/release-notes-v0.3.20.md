# Synthexis KeimKern Studio v0.3.20

Code-in-3D asset generation replacing the fal.ai requirement/default.
Validation-only; not production-ready. No benchmark run for this
release; targeted test evidence below.

## Code-in-3D

Any local or BYOK cloud model can author 3D models as code:
Pseudo-AI templates, local GGUF, Tier 2 No-Auth/BYOK APIs, or any
OpenAI-compatible endpoint. Supported scene-code languages are the
scene DSL, Three.js, Babylon, OpenSCAD, CadQuery, Blender Python,
STANBEYOND Spark Lua/Basic, and embedded-buffer glTF, executed by
bounded Rust subset interpreters with no arbitrary code execution.
Optional allowlisted OpenSCAD/Blender external adapters are
confirm-gated and sandboxed.

Exports are GLB, OBJ+MTL, and STL with mesh validation,
bounds/face/material statistics, preview metadata, a repair loop,
face budgets, and provenance/credits. The GUI panel,
`GET`/`POST /v1/orion-synthexis/code3d`, the `code3d` tool, and a
Craft Anything rebuild brief (`code3d: true`) expose the surface.
fal.ai/Tripo remains optional legacy only: never required, default,
or auto-selected for 3D generation.

## Verification and caveats

Targeted suites: craft+code3d 36/36; `cargo check --all-targets`
exit 0. Output is clean editable low-poly/flat-PBR geometry, not
Tripo-style sculpted/textured/rigged hero meshes. Real GGUF/Tier 2/
endpoint authoring and hardware/GUI live runs remain untested.
The matching Craft Anything upstream code-3D change remains a local
branch and is not part of this release.
