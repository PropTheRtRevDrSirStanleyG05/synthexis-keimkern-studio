# Code-in-3D (KeimKern side)

Code-in-3D replaces any fal.ai requirement/default for 3D asset
generation in Synthexis KeimKern Studio. A model writes scene code;
KeimKern interprets that code in a deterministic Rust sandbox,
validates the resulting mesh, and exports GLB / OBJ+MTL / binary STL
with provenance and credits. Implementation: `src/code3d.rs`, wired
into the GUI (core lab panel), the Orion-Synthexis API/tool surface,
and Craft Anything briefs.

**fal.ai status:** optional legacy only. It is never required, never
the default, and never auto-selected. Explicitly requesting
`provider: "fal-legacy"` reports that the legacy path is not bundled
and makes **no network call and spends no credits**, so a stale
config fails loudly instead of silently billing. There is no fal key
handling in this module.

## Providers (who writes the code)

| Provider | Meaning |
|---|---|
| `auto` (default) | Capability-based: local GGUF → Tier 2 BYOK → Tier 2 No-Auth → OpenAI-compatible → Pseudo-AI templates. fal is never auto-selected. |
| `pseudo` | Tier 1 Pseudo-AI deterministic template composer. Always available offline. Keyword templates (chair, table, house, rocket, tree, car, robot, lamp, mug, sword, castle, …) plus a deterministic seeded sculpture for anything else. Honest low-poly templates, not a learned model. |
| `local-gguf` | Tier 3 local GGUF model writes the code. Offline/private. Requires a loaded/configured GGUF. |
| `tier2-noauth` | Tier 2 no-auth OpenAI-compatible endpoint. Outbound, only when Tier 2 escalation is explicitly enabled. |
| `tier2-byok` | Tier 2 BYOK OpenAI-compatible endpoint. Your key, read from the named env var, never stored. Outbound opt-in only. |
| `openai-compatible` | Any configured OpenAI-compatible endpoint, including a local server. Dedicated env config: `KEIMKERN_CODE3D_OPENAI_URL`, `KEIMKERN_CODE3D_OPENAI_MODEL`, `KEIMKERN_CODE3D_OPENAI_KEY_ENV` (name of the env var holding the key). Falls back to the first Tier 2 provider. |
| `fal-legacy` | Explicit legacy opt-in only; not bundled, no call made (see above). |

Auto deliberately differs from the chat escalation order: the Pseudo
composer is a template fallback, not a code model, so Auto prefers a
real code writer and only falls back to templates when no model is
available. Requesting `pseudo` explicitly always uses templates.
Tier 2 providers are never used while outbound escalation is off.

## Languages (what the model writes)

The default is `keim-scene`, the canonical JSON scene DSL — it has
the richest material/transform support and the least ambiguity for a
model to write. All languages lower to the same scene graph of
transformed primitives (box, sphere, cylinder, cone, torus, plane,
capsule) or raw meshes with PBR-ish materials (base colour,
metallic, roughness, emissive, opacity, double-sided).

| Language | Subset |
|---|---|
| `keim-scene` | JSON `{name, materials, nodes}`; nodes nest via `children`; position/rotation_deg/scale; named or inline materials. Y-up, metres. |
| `threejs` | `THREE.Box/Sphere/Cylinder/Cone/Torus/Plane/CapsuleGeometry`, `MeshStandardMaterial` (etc.), `new THREE.Mesh(geo, mat)`, `position/rotation/scale.set`, per-axis assignment, `scene.add`. No renderer/camera/DOM. Rotation radians. |
| `babylon` | `BABYLON.MeshBuilder.CreateBox/Sphere/Cylinder/Torus/Ground/Capsule/Plane`, `StandardMaterial` + `diffuseColor = new BABYLON.Color3(...)`, `Vector3` position/rotation. |
| `openscad` | `cube/sphere/cylinder` (+cone via `r2=0`), `translate/rotate/scale/color` wrappers, `union`, `$fn`, literal numbers. **No CSG** (`difference`/`intersection`/`hull`/`minkowski`) in the interpreter — that is a clear, repairable error pointing at the external adapter. Z-up converted to Y-up. |
| `cadquery` | `.box/.sphere/.cylinder(height, radius)/.cone`, `Solid.makeBox/makeSphere/makeCylinder/makeCone`, chained `.translate((x,y,z))`, `import cadquery` only. Z-up converted. |
| `blender-python` | `bpy.ops.mesh.primitive_*_add` only, `bpy.context.object.name/location/rotation_euler/scale`, `bpy.data.materials.new` + `diffuse_color` + `materials.append`. Imports: `bpy`, `math` only. Z-up converted. |
| `spark-lua` | STANBEYOND Spark scene script: `spark.box{name=..., size={...}, position={...}, rotation={...} (degrees), color="#rrggbb", roughness=..., metallic=...}` and sphere/cylinder/cone/torus/plane/capsule. |
| `spark-basic` | STANBEYOND Basic lines: `BOX name w h d AT x y z ROT rx ry rz COLOR #rrggbb`, `SPHERE/CYLINDER/CONE/TORUS/PLANE/CAPSULE` similarly. |
| `gltf` | glTF 2.0 JSON, triangle primitives, POSITION/NORMAL/TEXCOORD_0, PBR materials, node TRS/matrix. **Embedded data-URI buffers only** — external `uri` buffers are rejected (no filesystem/network). |

Spark caveat: the Spark Lua/Basic forms above are the scene-script
subset KeimKern interprets and emits; they are not verified against a
running STANBEYOND Spark engine build in this change.

## Sandbox and security

Model code is untrusted text. It is **never executed as arbitrary
JavaScript/Python/Lua** — each language is interpreted by a bounded
subset interpreter in Rust.

- Caps: code 256 KiB / 8,000 lines, prompt 4,000 chars, 512 nodes,
  256 materials, segments ≤ 256, face budget default 200,000
  triangles (max 2,000,000, checked before triangulation), export
  64 MiB, finite dimensions/coordinate bounds, zero-scale rejection.
- Malicious-pattern scan before parsing: network URLs, `fetch`,
  WebSocket/XHR, `eval`, dynamic `Function`/`import`/`require`,
  `process`/`child_process`, DOM (`document`/`window`), storage,
  prototype access, `os`/`sys`/`subprocess`/`socket`/`urllib`/
  `requests`, `exec`/`compile`/`getattr`, filesystem libraries,
  `open(`, path traversal, shell references, Blender operators other
  than `bpy.ops.mesh.primitive_*_add`, OpenSCAD `include`/`use`/
  `surface`/file `import`, Lua `os.execute`/`loadstring`/`dofile`.
- Import allowlist per language (`bpy`/`math`, `cadquery`, or the
  Three/Babylon engine name, which is never loaded).
- No shell anywhere. The only network use is a provider the caller
  selected (Tier 2 / OpenAI-compatible), under the existing
  escalation rules (https-or-loopback, BYOK key from env, no
  redirects, bounded response).

### Optional external-tool adapters

For full OpenSCAD CSG or a real Blender run, allowlisted external
adapters exist — they are never auto-run:

- `external_tool: "openscad"` with `language: "openscad"` → STL, or
  `external_tool: "blender"` with `language: "blender-python"` → GLB
  (KeimKern appends its own export call after the scanned code).
- Requires `confirm: true` **and** `confirm_external: true` at the
  API layer/core. Binary discovery: `KEIMKERN_CODE3D_OPENSCAD_BIN` /
  `KEIMKERN_CODE3D_BLENDER_BIN` env var (explicit-but-missing fails
  closed), else `PATH`. Argv-only (no shell), temp-dir confined,
  environment scrubbed (`PATH`/`HOME`/`TMPDIR` only, HOME/TMPDIR =
  temp dir), stdin closed, stdout/stderr to capped log files,
  timeout (default 60 s, max 300 s) with kill, output size cap,
  output re-parsed and re-validated like any other scene.
- Unavailable on Android; the Rust interpreters work everywhere,
  including Android.
- CadQuery has no external adapter (the Rust subset covers
  box/sphere/cylinder/cone); this is deliberate rather than running
  arbitrary Python.

## Validation, preview metadata, repair loop

Every built scene reports:

- **Stats:** nodes/meshes, vertices, triangles/faces vs budget,
  material count, bounds min/max/size, centre, surface area, signed
  volume, units (metres, Y-up).
- **Validation:** degenerate triangles, boundary edges, non-manifold
  edges, `watertight` flag, human-readable warnings (open surfaces
  are expected for planes/shells and are not watertight for
  printing). Unknown material references, empty scenes, non-finite
  vertices, and out-of-range indices are hard errors.
- **Preview metadata:** bounding sphere, suggested camera
  (position/look-at/FOV 45/near/far), lighting suggestion,
  background, turntable frame count, dominant material colours.
  Metadata only — KeimKern does not render a preview image in this
  path.
- **Repair loop:** `generate` feeds sandbox/validation errors back
  to the provider with the previous code for up to `repair_rounds`
  extra attempts (default 2, max 4), recording every attempt
  (round, ok, error, code hash). Overall timeout default 180 s.

## Exports and provenance

`formats` defaults to `["glb"]`; request any of `glb`, `obj`, `stl`.

- **GLB:** binary glTF 2.0, POSITION/NORMAL/TEXCOORD_0, PBR
  metallic-roughness materials, emissive, double-sided, alpha mode.
  Provenance is embedded in `asset.extras`.
- **OBJ:** text OBJ + MTL (`Kd`/`Ke`/`d`/`Ns`), provenance comment
  header.
- **STL:** binary STL with computed face normals.
- Each export carries filename, MIME type, byte count, SHA-256, and
  base64 (GLB/STL) or text (OBJ/MTL) in the JSON result.
- **Provenance/credits:** provider kind/name, model, language,
  prompt SHA-256, code SHA-256, creation time, `fal_used: false`, a
  credits line naming the model/provider and KeimKern code-in-3D,
  and a rights note (check the provider/model terms; KeimKern claims
  no rights in your asset).
- `output_dir` (absolute path, `confirm: true`) writes exports +
  scene code + `provenance.json`. Filenames are sanitised (no
  traversal), writes are atomic, and existing files are refused
  unless `replace: true`.

## API / tool / GUI / Craft

Private API profile only (bearer-token auth and limits inherited;
absent — 404 — on the public/tunnel profile):

```
GET  /v1/orion-synthexis/code3d            -> status
POST /v1/orion-synthexis/code3d            -> {"action": ..., "args": {...}}
POST /v1/orion-synthexis/tools/call        -> {"tool": "code3d", "arguments": {...}}
GET  /v1/orion-synthexis/tools             -> includes the code3d tool
GET  /v1/orion-synthexis/tiers             -> includes the code3d tier
```

Actions: `status`, `languages`, `providers`, `prompt` (build the
model prompt), `execute` (code → mesh), `validate` (code → stats
only), `generate` (prompt → code → mesh with repair loop),
`external_status`. Results carry `tier: "code3d"` and
`mechanism: "code3d-<action>"`. Confirm gate: `generate` always
requires `confirm: true`; `execute` requires it when `output_dir` or
`external_tool` is present (plus `confirm_external: true` for the
latter).

Example:

```sh
curl -s http://127.0.0.1:8765/v1/orion-synthexis/code3d \
  -H 'Content-Type: application/json' \
  -d '{"action":"generate","args":{"confirm":true,"prompt":"a wooden chair","provider":"auto","language":"keim-scene","formats":["glb","obj","stl"]}}'
```

GUI: core-lab “Code-in-3D” panel — language/provider selectors,
prompt, generate with Pseudo templates, execute/edit scene code,
optional output folder. (GUI generate is Pseudo-only; GGUF/Tier 2
providers resolve through the API/tool path.)

Craft Anything: `rebuild_start` with `"code3d": true` (or
`"asset3d": {"language": "threejs"}`) appends the code-in-3D brief
to the Craft request and records `code3d` on the job: 3D assets are
made by model-written scene code through KeimKern code-in-3D, never
by a fal.ai/hosted image-to-3D default.

## Quality caveats vs Tripo / fal image-to-3D

Code-in-3D is primitive composition. Be honest about the trade:

- **Good at:** hard-surface and low-poly/stylised props, furniture,
  buildings, vehicles-as-boxes-and-cylinders, game-ready assets with
  clean topology, exact dimensions, named materials, and fully
  editable source code. Deterministic, offline-capable, no credits,
  no upload of your images/prompts to a 3D service (unless you pick
  a Tier 2 provider).
- **Not a match for:** diffusion image-to-3D (Tripo/fal) on organic
  sculpted detail, photoreal textures reconstructed from a photo,
  character likeness, cloth/hair, or intricate surface detail.
  There are no baked textures here — flat PBR colours only — and
  quality depends heavily on the code-writing model: a strong local
  GGUF or BYOK model composes far better scenes than the Pseudo
  templates, which are deliberately simple keyword compositions.
- No CSG booleans in the Rust interpreters (use the external
  OpenSCAD adapter), no skeletal animation, no UV-unwrapped texture
  painting (primitive UVs only), Babylon left-handed mirroring is
  not corrected, Pseudo-composer rendering to OpenSCAD/CadQuery/
  Blender preserves dimensions/position/material but drops node
  rotation, and preview is metadata, not a rendered image.

Status: implemented and unit/API tested locally. Not yet validated
against a real GGUF model writing scene code end-to-end, a real
Tier 2 endpoint, installed OpenSCAD/Blender adapters, a running
Spark engine, or Stanley's hardware. Nothing pushed or released.
