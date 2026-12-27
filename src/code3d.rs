//! Code-in-3D (Synthexis KeimKern Studio): a model writes scene code,
//! KeimKern executes it in a deterministic Rust sandbox and exports a
//! validated mesh. This replaces any fal.ai requirement/default for
//! 3D generation: fal is kept only as an explicitly-selected, optional
//! legacy provider entry (never the default, never required, and no
//! fal call is made by this module — see [`ProviderKind3d::FalLegacy`]).
//!
//! Provider abstraction: any code-writing model can drive this —
//! Tier 1 Pseudo-AI (deterministic template composer), Tier 2 No-Auth
//! / BYOK / any OpenAI-compatible endpoint (via
//! [`crate::escalation::HttpProvider`]), or a local GGUF model
//! (Tier 3). The model only ever produces *text*; that text is never
//! run as arbitrary JavaScript/Python/Lua. Instead it is interpreted
//! by bounded subset interpreters in this file:
//!
//! * `keim-scene` — the canonical scene DSL (JSON), the default the
//!   model is asked to write; richest material/transform support.
//! * `threejs` / `babylon` — geometry/material/mesh/transform subset.
//! * `openscad` — cube/sphere/cylinder + translate/rotate/scale/color
//!   subset (no CSG booleans in the interpreter; the allowlisted
//!   external OpenSCAD adapter covers full CSG when installed).
//! * `cadquery` — box/sphere/cylinder/cone subset.
//! * `blender-python` — `bpy.ops.mesh.primitive_*_add` subset.
//! * `spark-lua` / `spark-basic` — STANBEYOND Spark scene-script subset.
//! * `gltf` — glTF 2.0 JSON with embedded (data-URI) buffers only.
//!
//! All subsets lower to one scene graph of transformed primitives /
//! raw meshes with PBR-ish materials, which is face-budget checked,
//! triangulated, validated (bounds, degenerate/non-manifold edges,
//! area/volume, material references), given preview metadata
//! (bounding sphere + suggested camera), and exported as GLB / OBJ+MTL
//! / binary STL with credits/provenance embedded. A repair loop feeds
//! interpreter/validation errors back to the provider for a bounded
//! number of rounds.
//!
//! Security: model code is untrusted. Size/line/node/segment/face/
//! output caps everywhere, finite-number and dimension bounds, a
//! malicious-pattern scan (network, filesystem, eval, imports beyond
//! the allowlisted `bpy`/`math`/`cadquery`, DOM, subprocess, URLs,
//! path traversal) before any parsing, no shell anywhere, and the
//! optional external-tool adapters (OpenSCAD/Blender) are allowlisted
//! binaries only, explicit-confirm gated, argv-only, temp-dir
//! confined, env-scrubbed, timeout- and output-capped. Nothing here
//! touches the network except a provider the caller selected.
//!
//! Honest quality caveat: code-in-3D composes primitives. It is good
//! at hard-surface / low-poly / stylised props, furniture, buildings,
//! vehicles-as-boxes-and-cylinders, and editable game-ready assets
//! with clean topology and exact dimensions. It does not match a
//! diffusion image-to-3D service (Tripo/fal) for organic sculpted
//! detail, textures from a photo, or character likeness. See
//! docs/code-in-3d.md.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

pub const MAX_CODE_BYTES: usize = 256 * 1024;
pub const MAX_CODE_LINES: usize = 8_000;
pub const MAX_PROMPT_CHARS: usize = 4_000;
pub const MAX_NODES: usize = 512;
pub const MAX_MATERIALS: usize = 256;
pub const MAX_SEGMENTS: u32 = 256;
pub const DEFAULT_FACE_BUDGET: usize = 200_000;
pub const MAX_FACE_BUDGET: usize = 2_000_000;
pub const MAX_EXPORT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_REPAIR_ROUNDS: usize = 4;
const MAX_DIM: f32 = 10_000.0;
const MAX_COORD: f32 = 100_000.0;

// ---------------------------------------------------------------------------
// Languages and providers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneLanguage {
    KeimScene,
    ThreeJs,
    Babylon,
    OpenScad,
    CadQuery,
    BlenderPython,
    SparkLua,
    SparkBasic,
    Gltf,
}

impl SceneLanguage {
    pub fn id(self) -> &'static str {
        match self {
            SceneLanguage::KeimScene => "keim-scene",
            SceneLanguage::ThreeJs => "threejs",
            SceneLanguage::Babylon => "babylon",
            SceneLanguage::OpenScad => "openscad",
            SceneLanguage::CadQuery => "cadquery",
            SceneLanguage::BlenderPython => "blender-python",
            SceneLanguage::SparkLua => "spark-lua",
            SceneLanguage::SparkBasic => "spark-basic",
            SceneLanguage::Gltf => "gltf",
        }
    }
    pub fn file_extension(self) -> &'static str {
        match self {
            SceneLanguage::KeimScene => "keimscene.json",
            SceneLanguage::ThreeJs | SceneLanguage::Babylon => "js",
            SceneLanguage::OpenScad => "scad",
            SceneLanguage::CadQuery | SceneLanguage::BlenderPython => "py",
            SceneLanguage::SparkLua => "lua",
            SceneLanguage::SparkBasic => "bas",
            SceneLanguage::Gltf => "gltf",
        }
    }
    /// Z-up source languages are rotated into glTF Y-up on import.
    fn z_up(self) -> bool {
        matches!(
            self,
            SceneLanguage::OpenScad | SceneLanguage::CadQuery | SceneLanguage::BlenderPython
        )
    }
    pub fn parse(raw: &str) -> Result<Self, String> {
        let key = raw.trim().to_ascii_lowercase().replace(['_', ' '], "-");
        Ok(match key.as_str() {
            "" | "keim-scene" | "keimscene" | "scene-dsl" | "dsl" | "json" => {
                SceneLanguage::KeimScene
            }
            "threejs" | "three-js" | "three" => SceneLanguage::ThreeJs,
            "babylon" | "babylonjs" | "babylon-js" => SceneLanguage::Babylon,
            "openscad" | "scad" => SceneLanguage::OpenScad,
            "cadquery" | "cad-query" | "cq" => SceneLanguage::CadQuery,
            "blender-python" | "blender" | "bpy" => SceneLanguage::BlenderPython,
            "spark-lua" | "lua" => SceneLanguage::SparkLua,
            "spark-basic" | "basic" | "stanbeyond-basic" => SceneLanguage::SparkBasic,
            "gltf" | "glb" => SceneLanguage::Gltf,
            other => {
                return Err(format!(
                    "unknown scene language {other:?}; expected keim-scene, threejs, \
                     babylon, openscad, cadquery, blender-python, spark-lua, \
                     spark-basic, or gltf"
                ))
            }
        })
    }
    pub const ALL: &'static [SceneLanguage] = &[
        SceneLanguage::KeimScene,
        SceneLanguage::ThreeJs,
        SceneLanguage::Babylon,
        SceneLanguage::OpenScad,
        SceneLanguage::CadQuery,
        SceneLanguage::BlenderPython,
        SceneLanguage::SparkLua,
        SceneLanguage::SparkBasic,
        SceneLanguage::Gltf,
    ];
}

/// Which model writes the scene code. `Auto` is resolved by
/// [`select_provider`] against what is actually available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderKind3d {
    Auto,
    /// Tier 1 Pseudo-AI deterministic template composer (always available).
    Pseudo,
    /// Tier 3 local GGUF (offline, private).
    LocalGguf,
    /// Tier 2 no-auth OpenAI-compatible endpoint (opt-in outbound).
    Tier2NoAuth,
    /// Tier 2 BYOK OpenAI-compatible endpoint (opt-in outbound).
    Tier2Byok,
    /// Any other OpenAI-compatible endpoint the caller configured
    /// (e.g. a local llama.cpp / LM Studio server).
    OpenAiCompatible,
    /// fal.ai — OPTIONAL LEGACY ONLY. Never the default, never
    /// required, never auto-selected. Selecting it explicitly still
    /// makes no network call from this module: it reports that the
    /// legacy path is not bundled and code-in-3D should be used, so a
    /// stale config fails loudly instead of silently spending credits.
    FalLegacy,
}

impl ProviderKind3d {
    pub fn id(self) -> &'static str {
        match self {
            ProviderKind3d::Auto => "auto",
            ProviderKind3d::Pseudo => "pseudo",
            ProviderKind3d::LocalGguf => "local-gguf",
            ProviderKind3d::Tier2NoAuth => "tier2-noauth",
            ProviderKind3d::Tier2Byok => "tier2-byok",
            ProviderKind3d::OpenAiCompatible => "openai-compatible",
            ProviderKind3d::FalLegacy => "fal-legacy",
        }
    }
    pub fn parse(raw: &str) -> Result<Self, String> {
        let key = raw.trim().to_ascii_lowercase().replace(['_', ' '], "-");
        Ok(match key.as_str() {
            "" | "auto" => ProviderKind3d::Auto,
            "pseudo" | "pseudo-ai" | "tier1" | "tier1-pseudo" => ProviderKind3d::Pseudo,
            "local-gguf" | "gguf" | "tier3" | "tier3-local-gguf" => ProviderKind3d::LocalGguf,
            "tier2-noauth" | "noauth" | "no-auth" => ProviderKind3d::Tier2NoAuth,
            "tier2-byok" | "byok" => ProviderKind3d::Tier2Byok,
            "openai-compatible" | "openai" | "tier2" => ProviderKind3d::OpenAiCompatible,
            "fal-legacy" | "fal" | "fal.ai" => ProviderKind3d::FalLegacy,
            other => {
                return Err(format!(
                    "unknown code3d provider {other:?}; expected auto, pseudo, \
                     local-gguf, tier2-noauth, tier2-byok, openai-compatible \
                     (fal-legacy exists only as an explicit legacy opt-in)"
                ))
            }
        })
    }
}

/// What the host can actually offer right now. The API/GUI layer fills
/// this from live state; tests fill it directly.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProviderAvailability {
    pub gguf_available: bool,
    pub tier2_enabled: bool,
    pub tier2_noauth_available: bool,
    pub tier2_byok_available: bool,
    pub openai_compatible_available: bool,
}

/// Resolve a requested provider against availability.
///
/// Auto order is capability-based, and deliberately differs from the
/// chat escalation order: the Pseudo-AI composer is a deterministic
/// template fallback, not a code model, so Auto prefers a real code
/// writer (local GGUF first for privacy/offline, then an enabled
/// Tier 2 / OpenAI-compatible endpoint) and only falls back to Pseudo
/// templates when no model is available. Explicitly requesting
/// `pseudo` always uses the templates. fal is never auto-selected.
pub fn select_provider(
    requested: ProviderKind3d,
    avail: &ProviderAvailability,
) -> Result<ProviderKind3d, String> {
    match requested {
        ProviderKind3d::Auto => Ok(if avail.gguf_available {
            ProviderKind3d::LocalGguf
        } else if avail.tier2_enabled && avail.tier2_byok_available {
            ProviderKind3d::Tier2Byok
        } else if avail.tier2_enabled && avail.tier2_noauth_available {
            ProviderKind3d::Tier2NoAuth
        } else if avail.openai_compatible_available {
            ProviderKind3d::OpenAiCompatible
        } else {
            ProviderKind3d::Pseudo
        }),
        ProviderKind3d::Pseudo => Ok(ProviderKind3d::Pseudo),
        ProviderKind3d::LocalGguf if avail.gguf_available => Ok(ProviderKind3d::LocalGguf),
        ProviderKind3d::LocalGguf => Err(
            "local-gguf requested but no GGUF model is loaded/configured; \
             load one, or use provider=auto/pseudo/tier2"
                .to_string(),
        ),
        ProviderKind3d::Tier2NoAuth if avail.tier2_enabled && avail.tier2_noauth_available => {
            Ok(ProviderKind3d::Tier2NoAuth)
        }
        ProviderKind3d::Tier2Byok if avail.tier2_enabled && avail.tier2_byok_available => {
            Ok(ProviderKind3d::Tier2Byok)
        }
        ProviderKind3d::OpenAiCompatible
            if avail.openai_compatible_available
                || (avail.tier2_enabled
                    && (avail.tier2_noauth_available || avail.tier2_byok_available)) =>
        {
            Ok(ProviderKind3d::OpenAiCompatible)
        }
        ProviderKind3d::Tier2NoAuth
        | ProviderKind3d::Tier2Byok
        | ProviderKind3d::OpenAiCompatible => Err(format!(
            "{} requested but Tier 2 outbound escalation is {} and no matching \
             provider is configured; enable Tier 2 explicitly or use \
             provider=auto/pseudo/local-gguf",
            requested.id(),
            if avail.tier2_enabled { "on" } else { "OFF (default)" }
        )),
        ProviderKind3d::FalLegacy => Err(
            "fal-legacy is an optional legacy provider and is not bundled, \
             not the default, and not required: code-in-3D (provider=auto, \
             pseudo, local-gguf, tier2-noauth, tier2-byok, or \
             openai-compatible) replaces it. No fal call was made and no \
             credits were spent."
                .to_string(),
        ),
    }
}

/// A code-writing model. Implementations only return text.
pub trait SceneCodeProvider {
    fn kind(&self) -> ProviderKind3d;
    fn provider_name(&self) -> &str;
    fn model_name(&self) -> &str;
    fn write_code(&self, prompt: &str) -> Result<String, String>;
}

/// Closure provider (tests, host wiring).
pub struct ClosureProvider<F: Fn(&str) -> Result<String, String>> {
    pub kind: ProviderKind3d,
    pub name: String,
    pub model: String,
    pub f: F,
}
impl<F: Fn(&str) -> Result<String, String>> SceneCodeProvider for ClosureProvider<F> {
    fn kind(&self) -> ProviderKind3d {
        self.kind
    }
    fn provider_name(&self) -> &str {
        &self.name
    }
    fn model_name(&self) -> &str {
        &self.model
    }
    fn write_code(&self, prompt: &str) -> Result<String, String> {
        (self.f)(prompt)
    }
}

/// Tier 2 / OpenAI-compatible provider over the existing escalation
/// HTTP provider (No-Auth or BYOK; key handling stays there).
pub struct HttpSceneProvider {
    pub inner: crate::escalation::HttpProvider,
    pub kind: ProviderKind3d,
}
impl SceneCodeProvider for HttpSceneProvider {
    fn kind(&self) -> ProviderKind3d {
        self.kind
    }
    fn provider_name(&self) -> &str {
        use crate::escalation::EscalationProvider as _;
        self.inner.name()
    }
    fn model_name(&self) -> &str {
        &self.inner.config.model
    }
    fn write_code(&self, prompt: &str) -> Result<String, String> {
        use crate::escalation::EscalationProvider as _;
        self.inner.complete(&crate::escalation::EscalationRequest {
            prompt: prompt.to_string(),
            context: None,
        })
    }
}

/// Local GGUF provider (desktop). Uses the plain generate path; the
/// scene-code prompt is self-contained.
#[cfg(not(target_os = "android"))]
pub struct GgufSceneProvider {
    pub runtime: std::sync::Arc<crate::gguf_runtime::GgufRuntime>,
    pub model_label: String,
}
#[cfg(not(target_os = "android"))]
impl SceneCodeProvider for GgufSceneProvider {
    fn kind(&self) -> ProviderKind3d {
        ProviderKind3d::LocalGguf
    }
    fn provider_name(&self) -> &str {
        "local-gguf"
    }
    fn model_name(&self) -> &str {
        &self.model_label
    }
    fn write_code(&self, prompt: &str) -> Result<String, String> {
        let messages = vec![
            crate::gguf_runtime::ChatMessage {
                role: "system".to_string(),
                content: "You write only scene code, no prose.".to_string(),
            },
            crate::gguf_runtime::ChatMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            },
        ];
        Ok(self.runtime.generate(&messages, 4096, 0.4, 0.9)?.text)
    }
}

// ---------------------------------------------------------------------------
// Scene graph
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub double_sided: bool,
}
impl Default for Material {
    fn default() -> Self {
        Material {
            name: "default".to_string(),
            color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.8,
            emissive: [0.0, 0.0, 0.0],
            double_sided: false,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Primitive {
    Box { size: [f32; 3] },
    Sphere { radius: f32, width_seg: u32, height_seg: u32 },
    Cylinder { radius_top: f32, radius_bottom: f32, height: f32, seg: u32 },
    Cone { radius: f32, height: f32, seg: u32 },
    Torus { radius: f32, tube: f32, radial_seg: u32, tubular_seg: u32 },
    Plane { size: [f32; 2] },
    Capsule { radius: f32, height: f32, seg: u32 },
}

impl Primitive {
    fn estimated_faces(&self) -> usize {
        match *self {
            Primitive::Box { .. } | Primitive::Plane { .. } => 12,
            Primitive::Sphere { width_seg, height_seg, .. } => {
                (width_seg as usize) * (height_seg as usize) * 2
            }
            Primitive::Cylinder { seg, .. } | Primitive::Cone { seg, .. } => {
                (seg as usize) * 4
            }
            Primitive::Torus { radial_seg, tubular_seg, .. } => {
                (radial_seg as usize) * (tubular_seg as usize) * 2
            }
            Primitive::Capsule { seg, .. } => (seg as usize) * 24,
        }
    }
    fn validate_dims(&self) -> Result<(), String> {
        let dims: &[f32] = match self {
            Primitive::Box { size } => size,
            Primitive::Plane { size } => size,
            Primitive::Sphere { radius, .. } => std::slice::from_ref(radius),
            Primitive::Cylinder { radius_top, radius_bottom, height, .. } => {
                // checked below via a temp vec path
                let _ = (radius_top, radius_bottom, height);
                &[]
            }
            Primitive::Cone { radius, height, .. } => {
                let _ = (radius, height);
                &[]
            }
            Primitive::Torus { radius, tube, .. } => {
                let _ = (radius, tube);
                &[]
            }
            Primitive::Capsule { radius, height, .. } => {
                let _ = (radius, height);
                &[]
            }
        };
        let mut all: Vec<f32> = dims.to_vec();
        match *self {
            Primitive::Cylinder { radius_top, radius_bottom, height, .. } => {
                all.extend([radius_top, radius_bottom, height])
            }
            Primitive::Cone { radius, height, .. } => all.extend([radius, height]),
            Primitive::Torus { radius, tube, .. } => all.extend([radius, tube]),
            Primitive::Capsule { radius, height, .. } => all.extend([radius, height]),
            _ => {}
        }
        for d in all {
            if !d.is_finite() || d <= 0.0 || d > MAX_DIM {
                return Err(format!(
                    "primitive dimension {d} out of range (must be finite, > 0, <= {MAX_DIM})"
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug)]
pub enum NodeKind {
    Primitive(Primitive),
    Raw(MeshData),
}

#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
}
impl Default for Transform {
    fn default() -> Self {
        Transform { position: [0.0; 3], rotation_deg: [0.0; 3], scale: [1.0; 3] }
    }
}

#[derive(Clone, Debug)]
pub struct SceneNode {
    pub name: String,
    pub kind: NodeKind,
    pub material: usize,
    pub transform: Transform,
    /// Explicit matrix (glTF import / parent composition); overrides
    /// `transform` when present.
    pub matrix: Option<[f32; 16]>,
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub name: String,
    pub materials: Vec<Material>,
    pub nodes: Vec<SceneNode>,
}
impl Scene {
    fn new(name: &str) -> Self {
        Scene {
            name: sanitize_name(name, "scene"),
            materials: vec![Material::default()],
            nodes: Vec::new(),
        }
    }
    fn material_index(&mut self, material: Material) -> usize {
        if let Some(i) = self.materials.iter().position(|m| m.name == material.name) {
            return i;
        }
        if self.materials.len() >= MAX_MATERIALS {
            return 0;
        }
        self.materials.push(material);
        self.materials.len() - 1
    }
    fn push(&mut self, node: SceneNode) -> Result<(), String> {
        if self.nodes.len() >= MAX_NODES {
            return Err(format!("scene exceeds {MAX_NODES} nodes"));
        }
        self.nodes.push(node);
        Ok(())
    }
}

pub fn sanitize_name(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ' '))
        .collect();
    let cleaned = cleaned.trim().replace(' ', "-");
    let cleaned: String = cleaned.chars().take(64).collect();
    if cleaned.is_empty() {
        fallback.to_string()
    } else {
        cleaned
    }
}

// --- small math -------------------------------------------------------------

type Mat4 = [f32; 16]; // column-major, glTF convention

fn mat_identity() -> Mat4 {
    let mut m = [0.0; 16];
    m[0] = 1.0;
    m[5] = 1.0;
    m[10] = 1.0;
    m[15] = 1.0;
    m
}
fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}
fn mat_from_transform(t: &Transform) -> Mat4 {
    let (rx, ry, rz) = (
        t.rotation_deg[0].to_radians(),
        t.rotation_deg[1].to_radians(),
        t.rotation_deg[2].to_radians(),
    );
    let rot_x = {
        let mut m = mat_identity();
        m[5] = rx.cos();
        m[6] = rx.sin();
        m[9] = -rx.sin();
        m[10] = rx.cos();
        m
    };
    let rot_y = {
        let mut m = mat_identity();
        m[0] = ry.cos();
        m[2] = -ry.sin();
        m[8] = ry.sin();
        m[10] = ry.cos();
        m
    };
    let rot_z = {
        let mut m = mat_identity();
        m[0] = rz.cos();
        m[1] = rz.sin();
        m[4] = -rz.sin();
        m[5] = rz.cos();
        m
    };
    let mut scale = mat_identity();
    scale[0] = t.scale[0];
    scale[5] = t.scale[1];
    scale[10] = t.scale[2];
    let mut m = mat_mul(&rot_y, &mat_mul(&rot_x, &rot_z));
    m = mat_mul(&m, &scale);
    m[12] = t.position[0];
    m[13] = t.position[1];
    m[14] = t.position[2];
    m
}
fn mat_apply(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}
fn mat_apply_dir(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    // Normal transform via inverse-transpose of the upper 3x3,
    // approximated by the cofactor matrix (exact up to scale).
    let (a, b, c) = (m[0], m[4], m[8]);
    let (d, e, f) = (m[1], m[5], m[9]);
    let (g, h, i) = (m[2], m[6], m[10]);
    let cof = [
        e * i - f * h,
        f * g - d * i,
        d * h - e * g,
        c * h - b * i,
        a * i - c * g,
        b * g - a * h,
        b * f - c * e,
        c * d - a * f,
        a * e - b * d,
    ];
    normalize([
        cof[0] * p[0] + cof[3] * p[1] + cof[6] * p[2],
        cof[1] * p[0] + cof[4] * p[1] + cof[7] * p[2],
        cof[2] * p[0] + cof[5] * p[1] + cof[8] * p[2],
    ])
}
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-12 || !len.is_finite() {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// ---------------------------------------------------------------------------
// Triangulation
// ---------------------------------------------------------------------------

fn clamp_seg(v: u32, min: u32) -> u32 {
    v.clamp(min, MAX_SEGMENTS)
}

fn triangulate(prim: &Primitive) -> MeshData {
    let mut mesh = MeshData::default();
    let push = |mesh: &mut MeshData, p: [f32; 3], n: [f32; 3], uv: [f32; 2]| -> u32 {
        mesh.positions.push(p);
        mesh.normals.push(normalize(n));
        mesh.uvs.push(uv);
        (mesh.positions.len() - 1) as u32
    };
    match *prim {
        Primitive::Box { size } => {
            let h = [size[0] / 2.0, size[1] / 2.0, size[2] / 2.0];
            // (normal, four corners CCW seen from outside)
            let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
                ([1.0, 0.0, 0.0], [[h[0], -h[1], h[2]], [h[0], -h[1], -h[2]], [h[0], h[1], -h[2]], [h[0], h[1], h[2]]]),
                ([-1.0, 0.0, 0.0], [[-h[0], -h[1], -h[2]], [-h[0], -h[1], h[2]], [-h[0], h[1], h[2]], [-h[0], h[1], -h[2]]]),
                ([0.0, 1.0, 0.0], [[-h[0], h[1], h[2]], [h[0], h[1], h[2]], [h[0], h[1], -h[2]], [-h[0], h[1], -h[2]]]),
                ([0.0, -1.0, 0.0], [[-h[0], -h[1], -h[2]], [h[0], -h[1], -h[2]], [h[0], -h[1], h[2]], [-h[0], -h[1], h[2]]]),
                ([0.0, 0.0, 1.0], [[-h[0], -h[1], h[2]], [h[0], -h[1], h[2]], [h[0], h[1], h[2]], [-h[0], h[1], h[2]]]),
                ([0.0, 0.0, -1.0], [[h[0], -h[1], -h[2]], [-h[0], -h[1], -h[2]], [-h[0], h[1], -h[2]], [h[0], h[1], -h[2]]]),
            ];
            for (normal, corners) in faces {
                let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                let mut idx = [0u32; 4];
                for (i, corner) in corners.iter().enumerate() {
                    idx[i] = push(&mut mesh, *corner, normal, uvs[i]);
                }
                mesh.indices.extend([idx[0], idx[1], idx[2], idx[0], idx[2], idx[3]]);
            }
        }
        Primitive::Plane { size } => {
            let (hw, hd) = (size[0] / 2.0, size[1] / 2.0);
            let corners = [
                [-hw, 0.0, hd],
                [hw, 0.0, hd],
                [hw, 0.0, -hd],
                [-hw, 0.0, -hd],
            ];
            let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
            let mut idx = [0u32; 4];
            for (i, corner) in corners.iter().enumerate() {
                idx[i] = push(&mut mesh, *corner, [0.0, 1.0, 0.0], uvs[i]);
            }
            mesh.indices.extend([idx[0], idx[1], idx[2], idx[0], idx[2], idx[3]]);
        }
        Primitive::Sphere { radius, width_seg, height_seg } => {
            let w = clamp_seg(width_seg, 3);
            let hseg = clamp_seg(height_seg, 2);
            for iy in 0..=hseg {
                let v = iy as f32 / hseg as f32;
                let phi = v * std::f32::consts::PI;
                for ix in 0..=w {
                    let u = ix as f32 / w as f32;
                    let theta = u * std::f32::consts::TAU;
                    let p = [
                        -radius * phi.sin() * theta.cos(),
                        radius * phi.cos(),
                        radius * phi.sin() * theta.sin(),
                    ];
                    push(&mut mesh, p, p, [u, 1.0 - v]);
                }
            }
            let stride = w + 1;
            for iy in 0..hseg {
                for ix in 0..w {
                    let a = iy * stride + ix;
                    let b = a + stride;
                    mesh.indices.extend([a, b, a + 1, b, b + 1, a + 1]);
                }
            }
        }
        Primitive::Cylinder { radius_top, radius_bottom, height, seg } => {
            cylinder_mesh(&mut mesh, radius_top, radius_bottom, height, clamp_seg(seg, 3), true);
        }
        Primitive::Cone { radius, height, seg } => {
            cylinder_mesh(&mut mesh, 0.0, radius, height, clamp_seg(seg, 3), true);
        }
        Primitive::Torus { radius, tube, radial_seg, tubular_seg } => {
            let radial = clamp_seg(radial_seg, 3);
            let tubular = clamp_seg(tubular_seg, 3);
            for j in 0..=radial {
                let v = j as f32 / radial as f32 * std::f32::consts::TAU;
                for i in 0..=tubular {
                    let u = i as f32 / tubular as f32 * std::f32::consts::TAU;
                    let center = [radius * u.cos(), 0.0, radius * u.sin()];
                    let p = [
                        (radius + tube * v.cos()) * u.cos(),
                        tube * v.sin(),
                        (radius + tube * v.cos()) * u.sin(),
                    ];
                    push(&mut mesh, p, sub(p, center), [
                        i as f32 / tubular as f32,
                        j as f32 / radial as f32,
                    ]);
                }
            }
            let stride = tubular + 1;
            for j in 0..radial {
                for i in 0..tubular {
                    let a = j * stride + i;
                    let b = a + stride;
                    mesh.indices.extend([a, b, a + 1, b, b + 1, a + 1]);
                }
            }
        }
        Primitive::Capsule { radius, height, seg } => {
            // Lathe profile: bottom hemisphere, cylinder, top hemisphere.
            // `height` is the cylindrical mid-section length.
            let seg = clamp_seg(seg, 3);
            let rings = 8u32;
            let mut profile: Vec<(f32, f32)> = Vec::new(); // (r, y)
            for i in 0..=rings {
                let phi = -std::f32::consts::FRAC_PI_2
                    + (i as f32 / rings as f32) * std::f32::consts::FRAC_PI_2;
                profile.push((radius * phi.cos(), -height / 2.0 + radius * phi.sin()));
            }
            for i in 0..=rings {
                let phi = (i as f32 / rings as f32) * std::f32::consts::FRAC_PI_2;
                profile.push((radius * phi.cos(), height / 2.0 + radius * phi.sin()));
            }
            for (ri, (r, y)) in profile.iter().enumerate() {
                for ix in 0..=seg {
                    let u = ix as f32 / seg as f32;
                    let theta = u * std::f32::consts::TAU;
                    let p = [r * theta.cos(), *y, r * theta.sin()];
                    let cy = y.clamp(-height / 2.0, height / 2.0);
                    push(&mut mesh, p, sub(p, [0.0, cy, 0.0]), [
                        u,
                        ri as f32 / (profile.len() - 1) as f32,
                    ]);
                }
            }
            let stride = seg + 1;
            for ri in 0..(profile.len() as u32 - 1) {
                for ix in 0..seg {
                    let a = ri * stride + ix;
                    let b = a + stride;
                    mesh.indices.extend([a, a + 1, b, b, a + 1, b + 1]);
                }
            }
        }
    }
    mesh
}

fn cylinder_mesh(
    mesh: &mut MeshData,
    radius_top: f32,
    radius_bottom: f32,
    height: f32,
    seg: u32,
    capped: bool,
) {
    let half = height / 2.0;
    let slope = (radius_bottom - radius_top) / height.max(1e-9);
    // Side (two rings, seam duplicated for UVs).
    let base = mesh.positions.len() as u32;
    for (ring, (radius, y)) in [(radius_bottom, -half), (radius_top, half)].iter().enumerate() {
        for ix in 0..=seg {
            let u = ix as f32 / seg as f32;
            let theta = u * std::f32::consts::TAU;
            let (sin, cos) = theta.sin_cos();
            mesh.positions.push([radius * sin, *y, radius * cos]);
            mesh.normals.push(normalize([sin, slope, cos]));
            mesh.uvs.push([u, ring as f32]);
        }
    }
    let stride = seg + 1;
    for ix in 0..seg {
        let a = base + ix;
        let b = a + stride;
        mesh.indices.extend([a, a + 1, b, b, a + 1, b + 1]);
    }
    if capped {
        for (radius, y, ny) in [(radius_bottom, -half, -1.0f32), (radius_top, half, 1.0f32)] {
            if radius <= 1e-9 {
                continue;
            }
            let center = mesh.positions.len() as u32;
            mesh.positions.push([0.0, y, 0.0]);
            mesh.normals.push([0.0, ny, 0.0]);
            mesh.uvs.push([0.5, 0.5]);
            let ring_start = mesh.positions.len() as u32;
            for ix in 0..=seg {
                let u = ix as f32 / seg as f32;
                let theta = u * std::f32::consts::TAU;
                let (sin, cos) = theta.sin_cos();
                mesh.positions.push([radius * sin, y, radius * cos]);
                mesh.normals.push([0.0, ny, 0.0]);
                mesh.uvs.push([0.5 + 0.5 * sin, 0.5 + 0.5 * cos]);
            }
            for ix in 0..seg {
                let a = ring_start + ix;
                if ny > 0.0 {
                    mesh.indices.extend([center, a, a + 1]);
                } else {
                    mesh.indices.extend([center, a + 1, a]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Build + validate + stats + preview
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BuiltNode {
    pub name: String,
    pub material: usize,
    pub mesh: MeshData, // world-space (transform baked)
}

#[derive(Clone, Debug)]
pub struct BuiltScene {
    pub name: String,
    pub materials: Vec<Material>,
    pub nodes: Vec<BuiltNode>,
    pub stats: Value,
    pub validation: Value,
    pub preview: Value,
}

pub fn build_scene(scene: &Scene, face_budget: usize, z_up: bool) -> Result<BuiltScene, String> {
    if scene.nodes.is_empty() {
        return Err(
            "scene has no meshes; add at least one primitive/mesh node".to_string(),
        );
    }
    if scene.nodes.len() > MAX_NODES {
        return Err(format!("scene exceeds {MAX_NODES} nodes"));
    }
    let budget = face_budget.clamp(12, MAX_FACE_BUDGET);
    let mut estimated = 0usize;
    for node in &scene.nodes {
        estimated = estimated.saturating_add(match &node.kind {
            NodeKind::Primitive(p) => {
                p.validate_dims()?;
                p.estimated_faces()
            }
            NodeKind::Raw(m) => m.indices.len() / 3,
        });
        if estimated > budget {
            return Err(format!(
                "face budget exceeded: scene needs about {estimated} triangles, \
                 budget is {budget}; reduce segments/node count or raise face_budget \
                 (max {MAX_FACE_BUDGET})"
            ));
        }
        for v in node.transform.position.iter().chain(node.transform.scale.iter()) {
            if !v.is_finite() || v.abs() > MAX_COORD {
                return Err(format!("transform value {v} out of range"));
            }
        }
        if node.transform.scale.iter().any(|s| *s == 0.0) {
            return Err(format!("node {:?} has a zero scale axis", node.name));
        }
    }
    let root: Mat4 = if z_up {
        // (x, y, z)_zup -> (x, z, -y)_yup
        let mut m = mat_identity();
        m[5] = 0.0;
        m[6] = -1.0;
        m[9] = 1.0;
        m[10] = 0.0;
        m
    } else {
        mat_identity()
    };
    let mut built_nodes = Vec::new();
    let mut total_vertices = 0usize;
    let mut total_faces = 0usize;
    let mut bounds_min = [f32::INFINITY; 3];
    let mut bounds_max = [f32::NEG_INFINITY; 3];
    let mut area = 0.0f64;
    let mut volume = 0.0f64;
    let mut degenerate = 0usize;
    // Edge manifold check on quantized world positions.
    let mut edge_counts: BTreeMap<(i64, i64, i64, i64, i64, i64), u32> = BTreeMap::new();
    let quantize = |p: [f32; 3]| -> (i64, i64, i64) {
        (
            (p[0] as f64 * 100_000.0).round() as i64,
            (p[1] as f64 * 100_000.0).round() as i64,
            (p[2] as f64 * 100_000.0).round() as i64,
        )
    };
    for node in &scene.nodes {
        let local = match &node.kind {
            NodeKind::Primitive(p) => triangulate(p),
            NodeKind::Raw(m) => m.clone(),
        };
        if local.indices.len() % 3 != 0 {
            return Err(format!("node {:?} index count is not a multiple of 3", node.name));
        }
        let node_mat = node.matrix.unwrap_or_else(|| mat_from_transform(&node.transform));
        let world = mat_mul(&root, &node_mat);
        let flip = {
            // Negative determinant (mirror / Z-up rotation is proper,
            // det +1) flips winding.
            let det = world[0] * (world[5] * world[10] - world[9] * world[6])
                - world[4] * (world[1] * world[10] - world[9] * world[2])
                + world[8] * (world[1] * world[6] - world[5] * world[2]);
            det < 0.0
        };
        let mut mesh = MeshData {
            positions: Vec::with_capacity(local.positions.len()),
            normals: Vec::with_capacity(local.positions.len()),
            uvs: Vec::with_capacity(local.positions.len()),
            indices: Vec::with_capacity(local.indices.len()),
        };
        for (i, p) in local.positions.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(format!("node {:?} has a non-finite vertex", node.name));
            }
            let wp = mat_apply(&world, *p);
            if !wp.iter().all(|v| v.is_finite() && v.abs() <= MAX_COORD) {
                return Err(format!(
                    "node {:?} vertex {wp:?} out of range after transform",
                    node.name
                ));
            }
            for axis in 0..3 {
                bounds_min[axis] = bounds_min[axis].min(wp[axis]);
                bounds_max[axis] = bounds_max[axis].max(wp[axis]);
            }
            mesh.positions.push(wp);
            let n = local.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
            mesh.normals.push(mat_apply_dir(&world, n));
            mesh.uvs.push(local.uvs.get(i).copied().unwrap_or([0.0, 0.0]));
        }
        for tri in local.indices.chunks_exact(3) {
            let (a, b, c) = if flip {
                (tri[0], tri[2], tri[1])
            } else {
                (tri[0], tri[1], tri[2])
            };
            for idx in [a, b, c] {
                if idx as usize >= mesh.positions.len() {
                    return Err(format!("node {:?} index {idx} out of range", node.name));
                }
            }
            mesh.indices.extend([a, b, c]);
            let (pa, pb, pc) = (
                mesh.positions[a as usize],
                mesh.positions[b as usize],
                mesh.positions[c as usize],
            );
            let tri_area = 0.5 * {
                let cr = cross(sub(pb, pa), sub(pc, pa));
                dot(cr, cr).sqrt()
            };
            if tri_area <= 1e-12 {
                degenerate += 1;
            }
            area += tri_area as f64;
            volume += dot(pa, cross(pb, pc)) as f64 / 6.0;
            for (p, q) in [(pa, pb), (pb, pc), (pc, pa)] {
                let (kp, kq) = (quantize(p), quantize(q));
                let key = if kp <= kq {
                    (kp.0, kp.1, kp.2, kq.0, kq.1, kq.2)
                } else {
                    (kq.0, kq.1, kq.2, kp.0, kp.1, kp.2)
                };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        total_vertices += mesh.positions.len();
        total_faces += mesh.indices.len() / 3;
        built_nodes.push(BuiltNode {
            name: node.name.clone(),
            material: node.material.min(scene.materials.len().saturating_sub(1)),
            mesh,
        });
    }
    if total_faces == 0 {
        return Err("scene produced zero triangles".to_string());
    }
    if total_faces > budget {
        return Err(format!(
            "face budget exceeded: {total_faces} triangles > budget {budget}"
        ));
    }
    let boundary_edges = edge_counts.values().filter(|c| **c == 1).count();
    let nonmanifold_edges = edge_counts.values().filter(|c| **c > 2).count();
    let size = [
        bounds_max[0] - bounds_min[0],
        bounds_max[1] - bounds_min[1],
        bounds_max[2] - bounds_min[2],
    ];
    let center = [
        (bounds_min[0] + bounds_max[0]) / 2.0,
        (bounds_min[1] + bounds_max[1]) / 2.0,
        (bounds_min[2] + bounds_max[2]) / 2.0,
    ];
    let radius = 0.5 * (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt();
    let mut warnings: Vec<String> = Vec::new();
    if degenerate > 0 {
        warnings.push(format!("{degenerate} degenerate (zero-area) triangles"));
    }
    if boundary_edges > 0 {
        warnings.push(format!(
            "{boundary_edges} boundary edges (open surface; expected for planes/shells, \
             not watertight for printing)"
        ));
    }
    if nonmanifold_edges > 0 {
        warnings.push(format!("{nonmanifold_edges} non-manifold edges"));
    }
    if volume.abs() <= 1e-9 {
        warnings.push("signed volume is ~0 (flat/open scene)".to_string());
    }
    let used_materials: Vec<Value> = {
        let mut seen: Vec<usize> = Vec::new();
        for n in &built_nodes {
            if !seen.contains(&n.material) {
                seen.push(n.material);
            }
        }
        seen.iter()
            .filter_map(|i| scene.materials.get(*i))
            .map(|m| {
                json!({
                    "name": m.name,
                    "color": m.color,
                    "metallic": m.metallic,
                    "roughness": m.roughness,
                    "emissive": m.emissive,
                    "double_sided": m.double_sided,
                })
            })
            .collect()
    };
    let stats = json!({
        "nodes": built_nodes.len(),
        "meshes": built_nodes.len(),
        "vertices": total_vertices,
        "triangles": total_faces,
        "faces": total_faces,
        "face_budget": budget,
        "materials": used_materials.len(),
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "bounds_size": size,
        "center": center,
        "surface_area": area,
        "signed_volume": volume,
        "units": "meters (scene units, Y-up)",
    });
    let validation = json!({
        "valid": true,
        "degenerate_triangles": degenerate,
        "boundary_edges": boundary_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "watertight": boundary_edges == 0 && nonmanifold_edges == 0,
        "warnings": warnings,
    });
    let cam_distance = if radius > 0.0 { radius / (22.5f32.to_radians()).tan() * 1.15 } else { 5.0 };
    let dir = normalize([1.0, 0.55, 1.0]);
    let preview = json!({
        "bounding_sphere": { "center": center, "radius": radius },
        "suggested_camera": {
            "position": [
                center[0] + dir[0] * cam_distance,
                center[1] + dir[1] * cam_distance,
                center[2] + dir[2] * cam_distance,
            ],
            "look_at": center,
            "fov_degrees": 45,
            "near": (cam_distance / 100.0).max(0.01),
            "far": cam_distance * 20.0 + radius * 4.0,
        },
        "suggested_lighting": "hemisphere + key directional from camera upper-right; no baked textures",
        "background": "#20242c",
        "turntable": { "frames": 24, "axis": "y", "note": "metadata only; KeimKern does not render a preview image in this path" },
        "dominant_material_colors": used_materials.iter()
            .filter_map(|m| m.get("color").cloned()).collect::<Vec<_>>(),
    });
    Ok(BuiltScene {
        name: scene.name.clone(),
        materials: scene.materials.clone(),
        nodes: built_nodes,
        stats,
        validation,
        preview,
    })
}

// ---------------------------------------------------------------------------
// Exporters (GLB / OBJ+MTL / binary STL) + base64
// ---------------------------------------------------------------------------

pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { TABLE[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[n as usize & 63] as char } else { '=' });
    }
    out
}

fn pad4(buf: &mut Vec<u8>, byte: u8) {
    while buf.len() % 4 != 0 {
        buf.push(byte);
    }
}

pub fn export_glb(built: &BuiltScene, provenance: &Value) -> Result<Vec<u8>, String> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut view = |bin: &mut Vec<u8>, bytes: &[u8], target: u32| -> usize {
        pad4(bin, 0);
        let offset = bin.len();
        bin.extend_from_slice(bytes);
        buffer_views.push(json!({
            "buffer": 0, "byteOffset": offset, "byteLength": bytes.len(), "target": target,
        }));
        buffer_views.len() - 1
    };
    for node in &built.nodes {
        let mesh = &node.mesh;
        let mut pos_bytes = Vec::with_capacity(mesh.positions.len() * 12);
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &mesh.positions {
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
                pos_bytes.extend_from_slice(&p[axis].to_le_bytes());
            }
        }
        let pos_view = view(&mut bin, &pos_bytes, 34962);
        accessors.push(json!({
            "bufferView": pos_view, "componentType": 5126, "count": mesh.positions.len(),
            "type": "VEC3", "min": min, "max": max,
        }));
        let pos_acc = accessors.len() - 1;
        let mut nrm_bytes = Vec::with_capacity(mesh.normals.len() * 12);
        for n in &mesh.normals {
            for v in n {
                nrm_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let nrm_view = view(&mut bin, &nrm_bytes, 34962);
        accessors.push(json!({
            "bufferView": nrm_view, "componentType": 5126, "count": mesh.normals.len(),
            "type": "VEC3",
        }));
        let nrm_acc = accessors.len() - 1;
        let mut uv_bytes = Vec::with_capacity(mesh.uvs.len() * 8);
        for uv in &mesh.uvs {
            for v in uv {
                uv_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let uv_view = view(&mut bin, &uv_bytes, 34962);
        accessors.push(json!({
            "bufferView": uv_view, "componentType": 5126, "count": mesh.uvs.len(),
            "type": "VEC2",
        }));
        let uv_acc = accessors.len() - 1;
        let mut idx_bytes = Vec::with_capacity(mesh.indices.len() * 4);
        for i in &mesh.indices {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }
        let idx_view = view(&mut bin, &idx_bytes, 34963);
        accessors.push(json!({
            "bufferView": idx_view, "componentType": 5125, "count": mesh.indices.len(),
            "type": "SCALAR",
        }));
        let idx_acc = accessors.len() - 1;
        meshes.push(json!({
            "name": node.name,
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": node.material,
                "mode": 4,
            }],
        }));
        nodes.push(json!({ "name": node.name, "mesh": meshes.len() - 1 }));
    }
    let materials: Vec<Value> = built
        .materials
        .iter()
        .map(|m| {
            json!({
                "name": m.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": m.color,
                    "metallicFactor": m.metallic.clamp(0.0, 1.0),
                    "roughnessFactor": m.roughness.clamp(0.0, 1.0),
                },
                "emissiveFactor": m.emissive,
                "doubleSided": m.double_sided,
                "alphaMode": if m.color[3] < 0.999 { "BLEND" } else { "OPAQUE" },
            })
        })
        .collect();
    pad4(&mut bin, 0);
    let gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": "Synthexis KeimKern Studio code-in-3D",
            "extras": provenance,
        },
        "scene": 0,
        "scenes": [{ "name": built.name, "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }],
    });
    let mut json_bytes = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    pad4(&mut json_bytes, b' ');
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    if total > MAX_EXPORT_BYTES {
        return Err(format!("GLB export exceeds {MAX_EXPORT_BYTES} byte cap"));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok(out)
}

pub fn export_obj(built: &BuiltScene, provenance: &Value) -> (String, String) {
    let mut mtl = String::new();
    mtl.push_str("# Synthexis KeimKern Studio code-in-3D materials\n");
    for m in &built.materials {
        mtl.push_str(&format!(
            "newmtl {}\nKd {:.6} {:.6} {:.6}\nKe {:.6} {:.6} {:.6}\nd {:.6}\nNs {:.1}\nillum 2\n\n",
            sanitize_name(&m.name, "material"),
            m.color[0], m.color[1], m.color[2],
            m.emissive[0], m.emissive[1], m.emissive[2],
            m.color[3],
            (1.0 - m.roughness.clamp(0.0, 1.0)) * 200.0,
        ));
    }
    let mut obj = String::new();
    obj.push_str("# Synthexis KeimKern Studio code-in-3D\n");
    obj.push_str(&format!(
        "# provenance: {}\n",
        serde_json::to_string(provenance).unwrap_or_default()
    ));
    obj.push_str(&format!("mtllib {}.mtl\n", sanitize_name(&built.name, "scene")));
    let mut offset = 1u32;
    for node in &built.nodes {
        obj.push_str(&format!("o {}\n", sanitize_name(&node.name, "node")));
        for p in &node.mesh.positions {
            obj.push_str(&format!("v {:.6} {:.6} {:.6}\n", p[0], p[1], p[2]));
        }
        for uv in &node.mesh.uvs {
            obj.push_str(&format!("vt {:.6} {:.6}\n", uv[0], uv[1]));
        }
        for n in &node.mesh.normals {
            obj.push_str(&format!("vn {:.6} {:.6} {:.6}\n", n[0], n[1], n[2]));
        }
        let mat_name = built
            .materials
            .get(node.material)
            .map(|m| sanitize_name(&m.name, "material"))
            .unwrap_or_else(|| "default".to_string());
        obj.push_str(&format!("usemtl {mat_name}\n"));
        for tri in node.mesh.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] + offset, tri[1] + offset, tri[2] + offset);
            obj.push_str(&format!("f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n"));
        }
        offset += node.mesh.positions.len() as u32;
    }
    (obj, mtl)
}

pub fn export_stl_binary(built: &BuiltScene) -> Result<Vec<u8>, String> {
    let faces: usize = built.nodes.iter().map(|n| n.mesh.indices.len() / 3).sum();
    let total = 84 + faces * 50;
    if total > MAX_EXPORT_BYTES {
        return Err(format!("STL export exceeds {MAX_EXPORT_BYTES} byte cap"));
    }
    let mut out = Vec::with_capacity(total);
    let mut header = b"Synthexis KeimKern Studio code-in-3D".to_vec();
    header.resize(80, 0);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(faces as u32).to_le_bytes());
    for node in &built.nodes {
        for tri in node.mesh.indices.chunks_exact(3) {
            let (pa, pb, pc) = (
                node.mesh.positions[tri[0] as usize],
                node.mesh.positions[tri[1] as usize],
                node.mesh.positions[tri[2] as usize],
            );
            let n = normalize(cross(sub(pb, pa), sub(pc, pa)));
            for v in n.iter().chain(pa.iter()).chain(pb.iter()).chain(pc.iter()) {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&0u16.to_le_bytes());
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Security scan + code extraction
// ---------------------------------------------------------------------------

/// Reject untrusted model code that tries to leave the scene sandbox.
/// This is defence-in-depth in front of interpreters that cannot
/// execute arbitrary code at all: even a parser bug should not turn
/// scene code into network/filesystem access, and the external-tool
/// adapters rely on this scan before handing code to a real program.
pub fn scan_code(code: &str, language: SceneLanguage) -> Result<(), String> {
    if code.len() > MAX_CODE_BYTES {
        return Err(format!("scene code exceeds {MAX_CODE_BYTES} byte cap"));
    }
    if code.lines().count() > MAX_CODE_LINES {
        return Err(format!("scene code exceeds {MAX_CODE_LINES} line cap"));
    }
    if code.contains('\0') {
        return Err("scene code contains NUL bytes".to_string());
    }
    // JSON languages cannot execute anything and their embedded
    // base64 buffers could randomly contain a forbidden substring;
    // the parsers reject external buffers/materials themselves.
    if matches!(language, SceneLanguage::KeimScene | SceneLanguage::Gltf) {
        return Ok(());
    }
    let lower = code.to_ascii_lowercase();
    const FORBIDDEN: &[(&str, &str)] = &[
        ("http://", "network URL"),
        ("https://", "network URL"),
        ("file://", "filesystem URL"),
        ("ftp://", "network URL"),
        ("fetch(", "network fetch"),
        ("xmlhttprequest", "network request"),
        ("websocket", "network socket"),
        ("eval(", "eval"),
        ("eval ", "eval"),
        ("function(", "dynamic function construction"),
        ("import(", "dynamic import"),
        ("require(", "module require"),
        ("process.", "process access"),
        ("child_process", "subprocess"),
        ("deno.", "runtime access"),
        ("bun.", "runtime access"),
        ("document.", "DOM access (scene code only, no renderer/canvas)"),
        ("window.", "DOM access (scene code only, no renderer/canvas)"),
        ("localstorage", "storage access"),
        ("sessionstorage", "storage access"),
        ("__proto__", "prototype pollution"),
        (".constructor", "constructor access"),
        ("prototype", "prototype access"),
        ("os.", "os module"),
        ("sys.", "sys module"),
        ("subprocess", "subprocess"),
        ("socket", "socket"),
        ("urllib", "network library"),
        ("requests.", "network library"),
        ("__import__", "dynamic import"),
        ("exec(", "exec"),
        ("compile(", "compile"),
        ("globals(", "globals access"),
        ("locals(", "locals access"),
        ("getattr(", "dynamic attribute access"),
        ("setattr(", "dynamic attribute access"),
        ("pathlib", "filesystem library"),
        ("shutil", "filesystem library"),
        ("open(", "file open"),
        ("io.", "io module"),
        ("../", "path traversal"),
        ("..\\", "path traversal"),
        ("/etc/", "filesystem path"),
        ("c:\\", "filesystem path"),
        ("bpy.ops.wm", "Blender file/window operators"),
        ("bpy.ops.export", "Blender export operators (KeimKern exports)"),
        ("bpy.ops.import", "Blender import operators"),
        ("bpy.ops.script", "Blender script operators"),
        ("bpy.ops.preferences", "Blender preference operators"),
        ("bpy.context.preferences", "Blender preference access"),
        ("include <", "OpenSCAD include"),
        ("use <", "OpenSCAD use"),
        ("surface(", "OpenSCAD surface file import"),
        ("import(", "file import"),
        ("os.execute", "Lua os.execute"),
        ("os.remove", "Lua os.remove"),
        ("os.rename", "Lua os.rename"),
        ("loadstring", "Lua loadstring"),
        ("loadfile", "Lua loadfile"),
        ("dofile", "Lua dofile"),
        ("debug.", "Lua debug library"),
        ("package.", "Lua package access"),
        ("shell", "shell access"),
        ("powershell", "shell access"),
        ("cmd.exe", "shell access"),
        ("/bin/", "shell path"),
    ];
    for (needle, what) in FORBIDDEN {
        // `import(` is listed twice via dynamic import; fine.
        if lower.contains(needle) {
            return Err(format!(
                "rejected scene code: {what} ({needle:?}) is not allowed in the \
                 code-in-3D sandbox; write scene geometry/materials only"
            ));
        }
    }
    // Import allowlist per language.
    for line in code.lines() {
        let t = line.trim();
        let tl = t.to_ascii_lowercase();
        if tl.starts_with("import ") || tl.starts_with("from ") {
            let allowed = match language {
                SceneLanguage::BlenderPython => {
                    tl == "import bpy" || tl == "import math" || tl.starts_with("from math import")
                }
                SceneLanguage::CadQuery => {
                    tl.starts_with("import cadquery")
                        || tl.starts_with("from cadquery import")
                        || tl == "import math"
                }
                SceneLanguage::ThreeJs | SceneLanguage::Babylon => {
                    // Importing the engine itself is fine; it is never loaded.
                    tl.contains("three") || tl.contains("babylon")
                }
                _ => false,
            };
            if !allowed {
                return Err(format!(
                    "rejected scene code: import not allowlisted for {}: {t:?}",
                    language.id()
                ));
            }
        }
        if language == SceneLanguage::BlenderPython
            && tl.contains("bpy.ops.")
            && !tl.contains("bpy.ops.mesh.primitive_")
        {
            return Err(format!(
                "rejected scene code: only bpy.ops.mesh.primitive_*_add is \
                 allowlisted, got: {t:?}"
            ));
        }
    }
    Ok(())
}

/// Strip markdown fences / surrounding prose a model may add.
pub fn extract_code(raw: &str, language: SceneLanguage) -> String {
    let text = raw.trim();
    if let Some(start) = text.find("```") {
        let after = &text[start + 3..];
        // Skip the fence info string line.
        let body = match after.find('\n') {
            Some(nl) => &after[nl + 1..],
            None => after,
        };
        if let Some(end) = body.find("```") {
            return body[..end].trim().to_string();
        }
        return body.trim().to_string();
    }
    if matches!(language, SceneLanguage::KeimScene | SceneLanguage::Gltf) {
        // Extract the first balanced JSON object.
        if let Some(start) = text.find('{') {
            let mut depth = 0i32;
            let mut in_str = false;
            let mut escaped = false;
            for (i, ch) in text[start..].char_indices() {
                if in_str {
                    if escaped {
                        escaped = false;
                    } else if ch == '\\' {
                        escaped = true;
                    } else if ch == '"' {
                        in_str = false;
                    }
                    continue;
                }
                match ch {
                    '"' => in_str = true,
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return text[start..start + i + 1].to_string();
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    text.to_string()
}

// --- parsing helpers --------------------------------------------------------

fn parse_f32(raw: &str) -> Option<f32> {
    let t = raw.trim().trim_end_matches(['f', 'F']);
    // Hex color literal 0xff8800 handled by callers; plain numbers here.
    t.parse::<f32>().ok().filter(|v| v.is_finite())
}

/// Split a call argument list at top-level commas.
fn split_top_level(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str: Option<char> = None;
    let mut cur = String::new();
    let mut chars = args.chars().peekable();
    while let Some(ch) = chars.next() {
        if let Some(q) = in_str {
            cur.push(ch);
            if ch == '\\' {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_str = Some(ch);
                cur.push(ch);
            }
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                out.push(cur.trim().to_string());
                cur = String::new();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() || !out.is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Given the index of an opening bracket, return (inner, index past close).
fn bracket_inner(code: &str, open_idx: usize) -> Option<(String, usize)> {
    let bytes = code.as_bytes();
    let open = *bytes.get(open_idx)? as char;
    let close = match open {
        '(' => ')',
        '[' => ']',
        '{' => '}',
        _ => return None,
    };
    let mut depth = 0i32;
    let mut in_str: Option<u8> = None;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => in_str = Some(b),
            _ if b as char == open => depth += 1,
            _ if b as char == close => {
                depth -= 1;
                if depth == 0 {
                    return Some((code[open_idx + 1..i].to_string(), i + 1));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// All occurrences of `needle` (byte indices), bounded.
fn find_all(code: &str, needle: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = code[from..].find(needle) {
        out.push(from + rel);
        from += rel + needle.len();
        if out.len() > MAX_NODES * 4 {
            break;
        }
    }
    out
}

/// Variable name assigned on the statement containing `pos`
/// (`const name = <pos>...`), if any.
fn assigned_var(code: &str, pos: usize) -> Option<String> {
    let before = &code[..pos];
    let stmt_start = before
        .rfind([';', '\n'])
        .map(|i| i + 1)
        .unwrap_or(0);
    let stmt = &before[stmt_start..];
    let eq = stmt.rfind('=')?;
    // Reject ==, <=, >=, !=
    let bytes = stmt.as_bytes();
    if eq + 1 < bytes.len() && bytes[eq + 1] == b'=' {
        return None;
    }
    if eq > 0 && matches!(bytes[eq - 1], b'=' | b'<' | b'>' | b'!') {
        return None;
    }
    let lhs = stmt[..eq].trim();
    let name = lhs
        .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.'))
        .next()?
        .trim();
    // `mesh.position = ...` is a property, not a new variable.
    if name.contains('.') || name.is_empty() {
        return None;
    }
    Some(name.to_string())
}

fn numbers_in(text: &str) -> Vec<f32> {
    split_top_level(text)
        .iter()
        .filter_map(|part| parse_f32(part))
        .collect()
}

fn vec3_from_value(v: Option<&Value>, default: [f32; 3]) -> [f32; 3] {
    match v {
        Some(Value::Array(items)) => {
            let get = |i: usize| {
                items
                    .get(i)
                    .and_then(Value::as_f64)
                    .map(|n| n as f32)
                    .unwrap_or(default[i])
            };
            [get(0), get(1), get(2)]
        }
        Some(Value::Object(map)) => {
            let get = |k: &str, d: f32| {
                map.get(k).and_then(Value::as_f64).map(|n| n as f32).unwrap_or(d)
            };
            [get("x", default[0]), get("y", default[1]), get("z", default[2])]
        }
        _ => default,
    }
}

fn parse_color_value(v: &Value) -> Option<[f32; 4]> {
    match v {
        Value::String(s) => parse_color_str(s),
        Value::Array(items) => {
            let get = |i: usize, d: f32| {
                items.get(i).and_then(Value::as_f64).map(|n| n as f32).unwrap_or(d)
            };
            Some([get(0, 0.8), get(1, 0.8), get(2, 0.8), get(3, 1.0)])
        }
        Value::Number(n) => {
            let hex = n.as_u64()?;
            Some([
                ((hex >> 16) & 0xff) as f32 / 255.0,
                ((hex >> 8) & 0xff) as f32 / 255.0,
                (hex & 0xff) as f32 / 255.0,
                1.0,
            ])
        }
        _ => None,
    }
}

fn parse_color_str(s: &str) -> Option<[f32; 4]> {
    let t = s.trim().to_ascii_lowercase();
    let named: &[(&str, [f32; 3])] = &[
        ("red", [0.85, 0.15, 0.15]),
        ("green", [0.15, 0.65, 0.25]),
        ("blue", [0.15, 0.3, 0.9]),
        ("yellow", [0.95, 0.85, 0.15]),
        ("orange", [0.95, 0.55, 0.1]),
        ("purple", [0.55, 0.25, 0.8]),
        ("pink", [0.95, 0.55, 0.75]),
        ("brown", [0.45, 0.3, 0.18]),
        ("black", [0.05, 0.05, 0.05]),
        ("white", [0.95, 0.95, 0.95]),
        ("gray", [0.5, 0.5, 0.5]),
        ("grey", [0.5, 0.5, 0.5]),
        ("silver", [0.75, 0.77, 0.8]),
        ("gold", [0.85, 0.68, 0.2]),
        ("wood", [0.6, 0.42, 0.25]),
        ("cyan", [0.1, 0.8, 0.85]),
        ("magenta", [0.85, 0.15, 0.75]),
    ];
    for (name, rgb) in named {
        if t == *name {
            return Some([rgb[0], rgb[1], rgb[2], 1.0]);
        }
    }
    let hex = t.strip_prefix('#').or_else(|| t.strip_prefix("0x"))?;
    if hex.len() == 6 || hex.len() == 8 {
        let v = u32::from_str_radix(hex, 16).ok()?;
        if hex.len() == 6 {
            return Some([
                ((v >> 16) & 0xff) as f32 / 255.0,
                ((v >> 8) & 0xff) as f32 / 255.0,
                (v & 0xff) as f32 / 255.0,
                1.0,
            ]);
        }
        return Some([
            ((v >> 24) & 0xff) as f32 / 255.0,
            ((v >> 16) & 0xff) as f32 / 255.0,
            ((v >> 8) & 0xff) as f32 / 255.0,
            (v & 0xff) as f32 / 255.0,
        ]);
    }
    None
}

fn material_from_json(name: &str, v: &Value) -> Material {
    let mut m = Material { name: sanitize_name(name, "material"), ..Material::default() };
    if let Some(color) = v.get("color").and_then(parse_color_value) {
        m.color = color;
    }
    if let Some(n) = v.get("metallic").or_else(|| v.get("metalness")).and_then(Value::as_f64) {
        m.metallic = (n as f32).clamp(0.0, 1.0);
    }
    if let Some(n) = v.get("roughness").and_then(Value::as_f64) {
        m.roughness = (n as f32).clamp(0.0, 1.0);
    }
    if let Some(e) = v.get("emissive").and_then(parse_color_value) {
        m.emissive = [e[0], e[1], e[2]];
    }
    if let Some(b) = v.get("double_sided").or_else(|| v.get("doubleSided")).and_then(Value::as_bool) {
        m.double_sided = b;
    }
    if let Some(a) = v.get("opacity").and_then(Value::as_f64) {
        m.color[3] = (a as f32).clamp(0.0, 1.0);
    }
    m
}

fn primitive_from_json(v: &Value) -> Result<Primitive, String> {
    let kind = v
        .get("primitive")
        .or_else(|| v.get("type"))
        .or_else(|| v.get("kind"))
        .and_then(Value::as_str)
        .unwrap_or("box")
        .to_ascii_lowercase();
    let num = |keys: &[&str], default: f32| -> f32 {
        for k in keys {
            if let Some(n) = v.get(k).and_then(Value::as_f64) {
                return n as f32;
            }
        }
        default
    };
    let seg = |keys: &[&str], default: u32| -> u32 {
        for k in keys {
            if let Some(n) = v.get(k).and_then(Value::as_u64) {
                return clamp_seg(n as u32, 3);
            }
        }
        default
    };
    Ok(match kind.as_str() {
        "box" | "cube" => {
            let size = vec3_from_value(v.get("size"), [1.0, 1.0, 1.0]);
            let size = if v.get("size").is_none() {
                [
                    num(&["width", "x"], size[0]),
                    num(&["height", "y"], size[1]),
                    num(&["depth", "z"], size[2]),
                ]
            } else {
                size
            };
            Primitive::Box { size }
        }
        "sphere" | "ball" => Primitive::Sphere {
            radius: num(&["radius", "r"], 0.5),
            width_seg: seg(&["width_segments", "segments", "seg"], 24),
            height_seg: seg(&["height_segments"], 16),
        },
        "cylinder" => {
            let r = num(&["radius", "r"], 0.5);
            Primitive::Cylinder {
                radius_top: num(&["radius_top", "top_radius"], r),
                radius_bottom: num(&["radius_bottom", "bottom_radius"], r),
                height: num(&["height", "h", "length"], 1.0),
                seg: seg(&["segments", "seg", "radial_segments"], 24),
            }
        }
        "cone" => Primitive::Cone {
            radius: num(&["radius", "r"], 0.5),
            height: num(&["height", "h"], 1.0),
            seg: seg(&["segments", "seg"], 24),
        },
        "torus" | "ring" | "donut" => Primitive::Torus {
            radius: num(&["radius", "r"], 0.5),
            tube: num(&["tube", "tube_radius"], 0.15),
            radial_seg: seg(&["radial_segments"], 16),
            tubular_seg: seg(&["tubular_segments", "segments", "seg"], 32),
        },
        "plane" | "ground" | "floor" => {
            let size = match v.get("size") {
                Some(Value::Array(items)) => [
                    items.first().and_then(Value::as_f64).unwrap_or(1.0) as f32,
                    items.get(1).and_then(Value::as_f64).unwrap_or(1.0) as f32,
                ],
                _ => [num(&["width"], 1.0), num(&["depth", "height"], 1.0)],
            };
            Primitive::Plane { size }
        }
        "capsule" => Primitive::Capsule {
            radius: num(&["radius", "r"], 0.3),
            height: num(&["height", "length", "h"], 0.8),
            seg: seg(&["segments", "seg"], 20),
        },
        other => {
            return Err(format!(
                "unknown primitive {other:?}; expected box, sphere, cylinder, \
                 cone, torus, plane, or capsule"
            ))
        }
    })
}

// ---------------------------------------------------------------------------
// keim-scene DSL (canonical JSON)
// ---------------------------------------------------------------------------

fn parse_keim_scene(code: &str) -> Result<Scene, String> {
    let root: Value = serde_json::from_str(code)
        .map_err(|e| format!("keim-scene JSON parse error: {e}"))?;
    let obj = root
        .as_object()
        .ok_or("keim-scene root must be a JSON object with materials/nodes")?;
    let mut scene = Scene::new(obj.get("name").and_then(Value::as_str).unwrap_or("scene"));
    if let Some(materials) = obj.get("materials") {
        match materials {
            Value::Object(map) => {
                for (name, def) in map {
                    scene.material_index(material_from_json(name, def));
                }
            }
            Value::Array(list) => {
                for def in list {
                    let name = def.get("name").and_then(Value::as_str).unwrap_or("material");
                    scene.material_index(material_from_json(name, def));
                }
            }
            _ => return Err("keim-scene materials must be an object or array".to_string()),
        }
    }
    let nodes = obj
        .get("nodes")
        .or_else(|| obj.get("objects"))
        .or_else(|| obj.get("meshes"))
        .and_then(Value::as_array)
        .ok_or("keim-scene needs a \"nodes\" array")?;
    fn walk(
        scene: &mut Scene,
        node: &Value,
        parent: &Mat4,
        depth: usize,
    ) -> Result<(), String> {
        if depth > 16 {
            return Err("keim-scene node nesting exceeds depth 16".to_string());
        }
        let name = node.get("name").and_then(Value::as_str).unwrap_or("node");
        let transform = Transform {
            position: vec3_from_value(
                node.get("position").or_else(|| node.get("translation")),
                [0.0; 3],
            ),
            rotation_deg: vec3_from_value(
                node.get("rotation_deg").or_else(|| node.get("rotation")),
                [0.0; 3],
            ),
            scale: vec3_from_value(node.get("scale"), [1.0; 3]),
        };
        let local = mat_from_transform(&transform);
        let world = mat_mul(parent, &local);
        let has_primitive = node.get("primitive").is_some()
            || node.get("type").is_some()
            || node.get("kind").is_some();
        if has_primitive {
            let material = match node.get("material") {
                Some(Value::String(name)) => scene
                    .materials
                    .iter()
                    .position(|m| m.name == sanitize_name(name, "material"))
                    .ok_or_else(|| {
                        format!(
                            "node {name:?} references unknown material {name:?}; \
                             define it under \"materials\""
                        )
                    })?,
                Some(def @ Value::Object(_)) => {
                    scene.material_index(material_from_json(name, def))
                }
                _ => match node.get("color").and_then(parse_color_value) {
                    Some(color) => scene.material_index(Material {
                        name: format!("{}-mat", sanitize_name(name, "node")),
                        color,
                        ..Material::default()
                    }),
                    None => 0,
                },
            };
            let primitive = primitive_from_json(node)?;
            if matches!(primitive, Primitive::Plane { .. }) {
                scene.materials[material].double_sided = true;
            }
            scene.push(SceneNode {
                name: sanitize_name(name, "node"),
                kind: NodeKind::Primitive(primitive),
                material,
                transform,
                matrix: Some(world),
            })?;
        }
        if let Some(children) = node.get("children").and_then(Value::as_array) {
            for child in children {
                walk(scene, child, &world, depth + 1)?;
            }
        }
        Ok(())
    }
    for node in nodes {
        walk(&mut scene, node, &mat_identity(), 0)?;
    }
    Ok(scene)
}

// ---------------------------------------------------------------------------
// glTF JSON / GLB import (embedded buffers only)
// ---------------------------------------------------------------------------

fn gltf_accessor_f32(
    gltf: &Value,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    components: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let accessor = gltf["accessors"]
        .get(accessor_idx)
        .ok_or_else(|| format!("glTF accessor {accessor_idx} missing"))?;
    if accessor["componentType"].as_u64() != Some(5126) {
        return Err("glTF attribute accessor must be float32 (5126)".to_string());
    }
    let count = accessor["count"].as_u64().unwrap_or(0) as usize;
    if count > 4_000_000 {
        return Err("glTF accessor count over cap".to_string());
    }
    let view_idx = accessor["bufferView"].as_u64().unwrap_or(0) as usize;
    let view = gltf["bufferViews"]
        .get(view_idx)
        .ok_or_else(|| format!("glTF bufferView {view_idx} missing"))?;
    let buffer = buffers
        .get(view["buffer"].as_u64().unwrap_or(0) as usize)
        .ok_or("glTF buffer missing (external buffers are rejected)")?;
    let view_offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
    let view_len = view["byteLength"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"].as_u64().map(|s| s as usize);
    let acc_offset = accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let elem_stride = stride.unwrap_or(components * 4);
        let start = view_offset + acc_offset + i * elem_stride;
        if start + components * 4 > view_offset + view_len || start + components * 4 > buffer.len() {
            return Err("glTF accessor reads past its buffer".to_string());
        }
        let mut vals = Vec::with_capacity(components);
        for c in 0..components {
            let at = start + c * 4;
            vals.push(f32::from_le_bytes([
                buffer[at], buffer[at + 1], buffer[at + 2], buffer[at + 3],
            ]));
        }
        out.push(vals);
    }
    Ok(out)
}

fn gltf_accessor_indices(
    gltf: &Value,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
) -> Result<Vec<u32>, String> {
    let accessor = gltf["accessors"]
        .get(accessor_idx)
        .ok_or_else(|| format!("glTF accessor {accessor_idx} missing"))?;
    let component = accessor["componentType"].as_u64().unwrap_or(0);
    let count = accessor["count"].as_u64().unwrap_or(0) as usize;
    if count > 12_000_000 {
        return Err("glTF index count over cap".to_string());
    }
    let view_idx = accessor["bufferView"].as_u64().unwrap_or(0) as usize;
    let view = gltf["bufferViews"]
        .get(view_idx)
        .ok_or_else(|| format!("glTF bufferView {view_idx} missing"))?;
    let buffer = buffers
        .get(view["buffer"].as_u64().unwrap_or(0) as usize)
        .ok_or("glTF buffer missing (external buffers are rejected)")?;
    let start0 = view["byteOffset"].as_u64().unwrap_or(0) as usize
        + accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let v = match component {
            5125 => {
                let at = start0 + i * 4;
                if at + 4 > buffer.len() {
                    return Err("glTF indices read past buffer".to_string());
                }
                u32::from_le_bytes([buffer[at], buffer[at + 1], buffer[at + 2], buffer[at + 3]])
            }
            5123 => {
                let at = start0 + i * 2;
                if at + 2 > buffer.len() {
                    return Err("glTF indices read past buffer".to_string());
                }
                u16::from_le_bytes([buffer[at], buffer[at + 1]]) as u32
            }
            5121 => {
                let at = start0 + i;
                if at >= buffer.len() {
                    return Err("glTF indices read past buffer".to_string());
                }
                buffer[at] as u32
            }
            other => return Err(format!("glTF index componentType {other} unsupported")),
        };
        out.push(v);
    }
    Ok(out)
}

fn parse_gltf_value(gltf: &Value, binary_chunk: Option<&[u8]>) -> Result<Scene, String> {
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    if let Some(list) = gltf["buffers"].as_array() {
        for (i, buf) in list.iter().enumerate() {
            match buf.get("uri").and_then(Value::as_str) {
                None => {
                    // GLB binary chunk is buffer 0.
                    if i == 0 {
                        if let Some(bin) = binary_chunk {
                            buffers.push(bin.to_vec());
                            continue;
                        }
                    }
                    return Err("glTF buffer without uri outside a GLB".to_string());
                }
                Some(uri) => {
                    let data = uri
                        .strip_prefix("data:")
                        .and_then(|rest| rest.split_once(";base64,"))
                        .map(|(_, b64)| b64)
                        .ok_or_else(|| {
                            format!(
                                "glTF external buffer {uri:?} rejected; embed buffers \
                                 as data URIs (no filesystem/network access)"
                            )
                        })?;
                    if data.len() > MAX_EXPORT_BYTES {
                        return Err("glTF embedded buffer over size cap".to_string());
                    }
                    buffers.push(crate::core_multimodal::base64_decode(data)?);
                }
            }
        }
    }
    let mut scene = Scene::new(
        gltf["scenes"][0]["name"].as_str().unwrap_or("gltf-scene"),
    );
    if let Some(materials) = gltf["materials"].as_array() {
        for (i, m) in materials.iter().enumerate() {
            let mut mat = Material {
                name: sanitize_name(
                    m["name"].as_str().unwrap_or(&format!("material-{i}")),
                    "material",
                ),
                ..Material::default()
            };
            if let Some(c) = m["pbrMetallicRoughness"]["baseColorFactor"]
                .as_array()
            {
                for axis in 0..4 {
                    if let Some(n) = c.get(axis).and_then(Value::as_f64) {
                        mat.color[axis] = n as f32;
                    }
                }
            }
            mat.metallic = m["pbrMetallicRoughness"]["metallicFactor"]
                .as_f64()
                .unwrap_or(0.0) as f32;
            mat.roughness = m["pbrMetallicRoughness"]["roughnessFactor"]
                .as_f64()
                .unwrap_or(0.8) as f32;
            if let Some(e) = m["emissiveFactor"].as_array() {
                for axis in 0..3 {
                    if let Some(n) = e.get(axis).and_then(Value::as_f64) {
                        mat.emissive[axis] = n as f32;
                    }
                }
            }
            mat.double_sided = m["doubleSided"].as_bool().unwrap_or(false);
            // Keep index alignment with the source: slot 0 of our scene
            // is the default material, so source material i lives at i+1
            // unless it is the first and replaces... simpler: push all.
            scene.materials.push(mat);
        }
    }
    let material_offset = 1usize; // scene.materials[0] is default
    let nodes = gltf["nodes"].as_array().cloned().unwrap_or_default();
    fn node_matrix(node: &Value) -> Mat4 {
        if let Some(m) = node["matrix"].as_array() {
            if m.len() == 16 {
                let mut out = [0.0f32; 16];
                for (i, v) in m.iter().enumerate() {
                    out[i] = v.as_f64().unwrap_or(0.0) as f32;
                }
                return out;
            }
        }
        let t = vec3_from_value(node.get("translation"), [0.0; 3]);
        let s = vec3_from_value(node.get("scale"), [1.0; 3]);
        // Quaternion rotation (x, y, z, w).
        let q = node["rotation"].as_array();
        let (x, y, z, w) = match q {
            Some(q) if q.len() == 4 => (
                q[0].as_f64().unwrap_or(0.0) as f32,
                q[1].as_f64().unwrap_or(0.0) as f32,
                q[2].as_f64().unwrap_or(0.0) as f32,
                q[3].as_f64().unwrap_or(1.0) as f32,
            ),
            _ => (0.0, 0.0, 0.0, 1.0),
        };
        let mut m = mat_identity();
        m[0] = 1.0 - 2.0 * (y * y + z * z);
        m[1] = 2.0 * (x * y + z * w);
        m[2] = 2.0 * (x * z - y * w);
        m[4] = 2.0 * (x * y - z * w);
        m[5] = 1.0 - 2.0 * (x * x + z * z);
        m[6] = 2.0 * (y * z + x * w);
        m[8] = 2.0 * (x * z + y * w);
        m[9] = 2.0 * (y * z - x * w);
        m[10] = 1.0 - 2.0 * (x * x + y * y);
        let mut scale = mat_identity();
        scale[0] = s[0];
        scale[5] = s[1];
        scale[10] = s[2];
        let mut out = mat_mul(&m, &scale);
        out[12] = t[0];
        out[13] = t[1];
        out[14] = t[2];
        out
    }
    fn walk(
        scene: &mut Scene,
        gltf: &Value,
        buffers: &[Vec<u8>],
        nodes: &[Value],
        idx: usize,
        parent: &Mat4,
        depth: usize,
        material_offset: usize,
    ) -> Result<(), String> {
        if depth > 32 {
            return Err("glTF node nesting exceeds depth 32".to_string());
        }
        let node = nodes.get(idx).ok_or_else(|| format!("glTF node {idx} missing"))?;
        let world = mat_mul(parent, &node_matrix(node));
        if let Some(mesh_idx) = node["mesh"].as_u64() {
            let mesh = gltf["meshes"]
                .get(mesh_idx as usize)
                .ok_or_else(|| format!("glTF mesh {mesh_idx} missing"))?;
            let prims = mesh["primitives"].as_array().cloned().unwrap_or_default();
            for (pi, prim) in prims.iter().enumerate() {
                if prim["mode"].as_u64().unwrap_or(4) != 4 {
                    return Err("glTF primitive mode must be TRIANGLES (4)".to_string());
                }
                let pos_acc = prim["attributes"]["POSITION"]
                    .as_u64()
                    .ok_or("glTF primitive missing POSITION")? as usize;
                let positions = gltf_accessor_f32(gltf, buffers, pos_acc, 3)?;
                let normals = match prim["attributes"]["NORMAL"].as_u64() {
                    Some(acc) => gltf_accessor_f32(gltf, buffers, acc as usize, 3)?,
                    None => vec![vec![0.0, 1.0, 0.0]; positions.len()],
                };
                let uvs = match prim["attributes"]["TEXCOORD_0"].as_u64() {
                    Some(acc) => gltf_accessor_f32(gltf, buffers, acc as usize, 2)?,
                    None => vec![vec![0.0, 0.0]; positions.len()],
                };
                let indices = match prim["indices"].as_u64() {
                    Some(acc) => gltf_accessor_indices(gltf, buffers, acc as usize)?,
                    None => (0..positions.len() as u32).collect(),
                };
                let material = prim["material"]
                    .as_u64()
                    .map(|m| m as usize + material_offset)
                    .unwrap_or(0);
                scene.push(SceneNode {
                    name: sanitize_name(
                        node["name"].as_str().unwrap_or(&format!("node-{idx}-{pi}")),
                        "node",
                    ),
                    kind: NodeKind::Raw(MeshData {
                        positions: positions.iter().map(|p| [p[0], p[1], p[2]]).collect(),
                        normals: normals.iter().map(|p| [p[0], p[1], p[2]]).collect(),
                        uvs: uvs.iter().map(|p| [p[0], p[1]]).collect(),
                        indices,
                    }),
                    material,
                    transform: Transform::default(),
                    matrix: Some(world),
                })?;
            }
        }
        if let Some(children) = node["children"].as_array() {
            for child in children {
                if let Some(ci) = child.as_u64() {
                    walk(scene, gltf, buffers, nodes, ci as usize, &world, depth + 1, material_offset)?;
                }
            }
        }
        Ok(())
    }
    let roots: Vec<usize> = gltf["scenes"][0]["nodes"]
        .as_array()
        .map(|list| list.iter().filter_map(Value::as_u64).map(|n| n as usize).collect())
        .unwrap_or_else(|| (0..nodes.len()).collect());
    for root in roots {
        walk(&mut scene, gltf, &buffers, &nodes, root, &mat_identity(), 0, material_offset)?;
    }
    Ok(scene)
}

fn parse_gltf_code(code: &str) -> Result<Scene, String> {
    let gltf: Value =
        serde_json::from_str(code).map_err(|e| format!("glTF JSON parse error: {e}"))?;
    parse_gltf_value(&gltf, None)
}

pub fn parse_glb(bytes: &[u8]) -> Result<Scene, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("not a GLB file (bad magic)".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("GLB version {version} unsupported (expected 2)"));
    }
    let total = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total > bytes.len() || total > MAX_EXPORT_BYTES {
        return Err("GLB length field out of range".to_string());
    }
    let mut offset = 12usize;
    let mut json_chunk: Option<Value> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while offset + 8 <= total {
        let len = u32::from_le_bytes([
            bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3],
        ]) as usize;
        let kind = &bytes[offset + 4..offset + 8];
        let start = offset + 8;
        if start + len > total {
            return Err("GLB chunk overruns file".to_string());
        }
        match kind {
            b"JSON" => {
                json_chunk = Some(
                    serde_json::from_slice(&bytes[start..start + len])
                        .map_err(|e| format!("GLB JSON chunk: {e}"))?,
                );
            }
            b"BIN\0" => bin_chunk = Some(&bytes[start..start + len]),
            _ => {}
        }
        offset = start + len;
    }
    let gltf = json_chunk.ok_or("GLB has no JSON chunk")?;
    parse_gltf_value(&gltf, bin_chunk)
}

/// Parse binary or ASCII STL (external OpenSCAD adapter output).
pub fn parse_stl(bytes: &[u8], name: &str) -> Result<Scene, String> {
    let mut scene = Scene::new(name);
    let mut mesh = MeshData::default();
    let is_ascii = bytes.starts_with(b"solid") && bytes.windows(5).any(|w| w == b"facet");
    if is_ascii {
        let text = String::from_utf8_lossy(bytes);
        let mut normal = [0.0f32, 1.0, 0.0];
        let mut tri: Vec<[f32; 3]> = Vec::new();
        for line in text.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts.first().copied() {
                Some("facet") if parts.len() >= 5 => {
                    normal = [
                        parts[2].parse().unwrap_or(0.0),
                        parts[3].parse().unwrap_or(1.0),
                        parts[4].parse().unwrap_or(0.0),
                    ];
                }
                Some("vertex") if parts.len() >= 4 => {
                    tri.push([
                        parts[1].parse().map_err(|_| "STL vertex parse".to_string())?,
                        parts[2].parse().map_err(|_| "STL vertex parse".to_string())?,
                        parts[3].parse().map_err(|_| "STL vertex parse".to_string())?,
                    ]);
                    if tri.len() == 3 {
                        for p in tri.drain(..) {
                            mesh.indices.push(mesh.positions.len() as u32);
                            mesh.positions.push(p);
                            mesh.normals.push(normal);
                            mesh.uvs.push([0.0, 0.0]);
                        }
                    }
                }
                _ => {}
            }
            if mesh.positions.len() > 6_000_000 {
                return Err("STL vertex count over cap".to_string());
            }
        }
    } else {
        if bytes.len() < 84 {
            return Err("STL file too small".to_string());
        }
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if 84 + count * 50 > bytes.len() {
            return Err("STL triangle count overruns file".to_string());
        }
        if count > 2_000_000 {
            return Err("STL triangle count over cap".to_string());
        }
        let read_f32 = |at: usize| -> f32 {
            f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        for i in 0..count {
            let base = 84 + i * 50;
            let normal = [read_f32(base), read_f32(base + 4), read_f32(base + 8)];
            for v in 0..3 {
                let at = base + 12 + v * 12;
                mesh.indices.push(mesh.positions.len() as u32);
                mesh.positions.push([read_f32(at), read_f32(at + 4), read_f32(at + 8)]);
                mesh.normals.push(normal);
                mesh.uvs.push([0.0, 0.0]);
            }
        }
    }
    if mesh.indices.is_empty() {
        return Err("STL contains no triangles".to_string());
    }
    scene.push(SceneNode {
        name: sanitize_name(name, "stl"),
        kind: NodeKind::Raw(mesh),
        material: 0,
        transform: Transform::default(),
        matrix: None,
    })?;
    Ok(scene)
}

// ---------------------------------------------------------------------------
// Three.js / Babylon subset
// ---------------------------------------------------------------------------

fn js_geometry(name: &str, args: &str) -> Option<Primitive> {
    let nums = numbers_in(args);
    let get = |i: usize, d: f32| nums.get(i).copied().unwrap_or(d);
    Some(match name {
        "BoxGeometry" | "BoxBufferGeometry" => Primitive::Box {
            size: [get(0, 1.0), get(1, 1.0), get(2, 1.0)],
        },
        "SphereGeometry" | "SphereBufferGeometry" => Primitive::Sphere {
            radius: get(0, 0.5),
            width_seg: clamp_seg(get(1, 24.0) as u32, 3),
            height_seg: clamp_seg(get(2, 16.0) as u32, 2),
        },
        "CylinderGeometry" | "CylinderBufferGeometry" => Primitive::Cylinder {
            radius_top: get(0, 0.5),
            radius_bottom: get(1, 0.5),
            height: get(2, 1.0),
            seg: clamp_seg(get(3, 24.0) as u32, 3),
        },
        "ConeGeometry" | "ConeBufferGeometry" => Primitive::Cone {
            radius: get(0, 0.5),
            height: get(1, 1.0),
            seg: clamp_seg(get(2, 24.0) as u32, 3),
        },
        "TorusGeometry" | "TorusBufferGeometry" => Primitive::Torus {
            radius: get(0, 0.5),
            tube: get(1, 0.15),
            radial_seg: clamp_seg(get(2, 16.0) as u32, 3),
            tubular_seg: clamp_seg(get(3, 32.0) as u32, 3),
        },
        "PlaneGeometry" | "PlaneBufferGeometry" => Primitive::Plane {
            size: [get(0, 1.0), get(1, 1.0)],
        },
        "CapsuleGeometry" => Primitive::Capsule {
            radius: get(0, 0.3),
            height: get(1, 0.8),
            seg: clamp_seg(get(3, 20.0) as u32, 3),
        },
        _ => return None,
    })
}

const JS_GEOMETRIES: &[&str] = &[
    "BoxGeometry", "SphereGeometry", "CylinderGeometry", "ConeGeometry",
    "TorusGeometry", "PlaneGeometry", "CapsuleGeometry",
    "BoxBufferGeometry", "SphereBufferGeometry", "CylinderBufferGeometry",
    "ConeBufferGeometry", "TorusBufferGeometry", "PlaneBufferGeometry",
];

fn js_material_from_object(obj: &str, fallback_name: &str) -> Material {
    let mut m = Material {
        name: sanitize_name(fallback_name, "material"),
        ..Material::default()
    };
    for part in split_top_level(obj.trim().trim_start_matches('{').trim_end_matches('}')) {
        let Some((key, value)) = part.split_once(':') else { continue };
        let key = key.trim().trim_matches(['"', '\'']);
        let value = value.trim();
        match key {
            "color" | "diffuseColor" => {
                if let Some(c) = parse_color_str(value.trim_matches(['"', '\'']))
                    .or_else(|| {
                        value
                            .strip_prefix("0x")
                            .and_then(|h| u32::from_str_radix(h, 16).ok())
                            .map(|hex| {
                                [
                                    ((hex >> 16) & 0xff) as f32 / 255.0,
                                    ((hex >> 8) & 0xff) as f32 / 255.0,
                                    (hex & 0xff) as f32 / 255.0,
                                    1.0,
                                ]
                            })
                    })
                {
                    m.color = c;
                }
            }
            "roughness" => m.roughness = parse_f32(value).unwrap_or(m.roughness).clamp(0.0, 1.0),
            "metalness" | "metallic" => {
                m.metallic = parse_f32(value).unwrap_or(m.metallic).clamp(0.0, 1.0)
            }
            "emissive" => {
                if let Some(c) = parse_color_str(value.trim_matches(['"', '\''])) {
                    m.emissive = [c[0], c[1], c[2]];
                }
            }
            "opacity" => m.color[3] = parse_f32(value).unwrap_or(1.0).clamp(0.0, 1.0),
            "side" => {
                if value.contains("DoubleSide") {
                    m.double_sided = true;
                }
            }
            _ => {}
        }
    }
    m
}

fn parse_js_scene(code: &str, babylon: bool) -> Result<Scene, String> {
    let mut scene = Scene::new(if babylon { "babylon-scene" } else { "threejs-scene" });
    let mut geometries: BTreeMap<String, Primitive> = BTreeMap::new();
    let mut materials: BTreeMap<String, usize> = BTreeMap::new();
    // Geometry variables.
    for geo_name in JS_GEOMETRIES {
        for pos in find_all(code, geo_name) {
            let after = pos + geo_name.len();
            let rest = code[after..].trim_start();
            if !rest.starts_with('(') {
                continue;
            }
            let open = code.len() - rest.len();
            let Some((args, _)) = bracket_inner(code, open) else { continue };
            if let (Some(var), Some(prim)) = (assigned_var(code, pos), js_geometry(geo_name, &args))
            {
                geometries.insert(var, prim);
            }
        }
    }
    // Material variables (Three + Babylon).
    for mat_name in [
        "MeshStandardMaterial", "MeshPhysicalMaterial", "MeshBasicMaterial",
        "MeshLambertMaterial", "MeshPhongMaterial", "StandardMaterial",
        "PBRMaterial",
    ] {
        for pos in find_all(code, mat_name) {
            let after = pos + mat_name.len();
            let rest = code[after..].trim_start();
            if !rest.starts_with('(') {
                continue;
            }
            let open = code.len() - rest.len();
            let Some((args, _)) = bracket_inner(code, open) else { continue };
            if let Some(var) = assigned_var(code, pos) {
                let idx = scene.material_index(js_material_from_object(&args, &var));
                materials.insert(var, idx);
            }
        }
    }
    // Babylon diffuseColor assignments: mat.diffuseColor = new BABYLON.Color3(r,g,b)
    for pos in find_all(code, ".diffuseColor") {
        let before = &code[..pos];
        let var = before
            .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
            .next()
            .unwrap_or("")
            .to_string();
        if let Some(&idx) = materials.get(&var) {
            if let Some(cpos) = code[pos..].find("Color3") {
                let rest = code[pos + cpos + 6..].trim_start();
                if rest.starts_with('(') {
                    let open = code.len() - rest.len();
                    if let Some((args, _)) = bracket_inner(code, open) {
                        let nums = numbers_in(&args);
                        if nums.len() >= 3 {
                            scene.materials[idx].color =
                                [nums[0], nums[1], nums[2], 1.0];
                        }
                    }
                }
            }
        }
    }

    // Meshes: Three `new THREE.Mesh(geo, mat)` / `new Mesh(...)`,
    // Babylon `BABYLON.MeshBuilder.CreateBox("name", {...}, scene)`.
    struct Pending {
        var: Option<String>,
        node_index: usize,
    }
    let mut pending: Vec<Pending> = Vec::new();
    let mut mesh_vars: BTreeMap<String, usize> = BTreeMap::new();

    let resolve_geometry = |arg: &str,
                            geometries: &BTreeMap<String, Primitive>|
     -> Option<Primitive> {
        let t = arg.trim();
        for geo_name in JS_GEOMETRIES {
            if let Some(pos) = t.find(geo_name) {
                let rest = t[pos + geo_name.len()..].trim_start();
                if rest.starts_with('(') {
                    let open = t.len() - rest.len();
                    if let Some((args, _)) = bracket_inner(t, open) {
                        return js_geometry(geo_name, &args);
                    }
                }
            }
        }
        geometries.get(t).cloned()
    };
    let resolve_material = |arg: &str,
                            scene: &mut Scene,
                            materials: &BTreeMap<String, usize>|
     -> usize {
        let t = arg.trim();
        if let Some(&idx) = materials.get(t) {
            return idx;
        }
        if t.contains("Material") {
            if let Some(open) = t.find('(') {
                if let Some((args, _)) = bracket_inner(t, open) {
                    return scene.material_index(js_material_from_object(&args, "mesh-mat"));
                }
            }
        }
        0
    };

    for pos in find_all(code, "Mesh(") {
        // Skip MeshStandardMaterial( etc: the char before Mesh( must not
        // be part of a longer identifier ending in Mesh...Material.
        let before = &code[..pos];
        if before.ends_with("MeshStandard")
            || before.ends_with("MeshPhysical")
            || before.ends_with("MeshBasic")
            || before.ends_with("MeshLambert")
            || before.ends_with("MeshPhong")
        {
            continue;
        }
        // Must be a constructor-ish use: `new ...Mesh(` or `Mesh(` at stmt.
        let open = pos + 4;
        let Some((args, _)) = bracket_inner(code, open) else { continue };
        let parts = split_top_level(&args);
        if parts.is_empty() {
            continue;
        }
        let Some(prim) = resolve_geometry(&parts[0], &geometries) else {
            continue;
        };
        let material = if parts.len() > 1 {
            resolve_material(&parts[1], &mut scene, &materials)
        } else {
            0
        };
        let var = assigned_var(code, pos);
        let name = var.clone().unwrap_or_else(|| format!("mesh-{}", scene.nodes.len() + 1));
        if matches!(prim, Primitive::Plane { .. }) {
            scene.materials[material].double_sided = true;
        }
        scene.push(SceneNode {
            name: sanitize_name(&name, "mesh"),
            kind: NodeKind::Primitive(prim),
            material,
            transform: Transform::default(),
            matrix: None,
        })?;
        let node_index = scene.nodes.len() - 1;
        if let Some(v) = &var {
            mesh_vars.insert(v.clone(), node_index);
        }
        pending.push(Pending { var, node_index });
    }

    // Babylon MeshBuilder.
    for (creator, kind) in [
        ("CreateBox", "box"),
        ("CreateSphere", "sphere"),
        ("CreateCylinder", "cylinder"),
        ("CreateTorus", "torus"),
        ("CreateGround", "plane"),
        ("CreateCapsule", "capsule"),
        ("CreatePlane", "plane"),
    ] {
        for pos in find_all(code, creator) {
            let after = pos + creator.len();
            let rest = code[after..].trim_start();
            if !rest.starts_with('(') {
                continue;
            }
            let open = code.len() - rest.len();
            let Some((args, _)) = bracket_inner(code, open) else { continue };
            let parts = split_top_level(&args);
            let name = parts
                .first()
                .map(|p| p.trim().trim_matches(['"', '\'']).to_string())
                .filter(|p| !p.is_empty())
                .unwrap_or_else(|| format!("mesh-{}", scene.nodes.len() + 1));
            let opts = parts.get(1).cloned().unwrap_or_default();
            let opt = |key: &str, default: f32| -> f32 {
                for part in split_top_level(opts.trim().trim_start_matches('{').trim_end_matches('}')) {
                    if let Some((k, v)) = part.split_once(':') {
                        if k.trim().trim_matches(['"', '\'']) == key {
                            return parse_f32(v).unwrap_or(default);
                        }
                    }
                }
                default
            };
            let prim = match kind {
                "box" => {
                    let s = opt("size", 1.0);
                    Primitive::Box {
                        size: [opt("width", s), opt("height", s), opt("depth", s)],
                    }
                }
                "sphere" => Primitive::Sphere {
                    radius: opt("diameter", 1.0) / 2.0,
                    width_seg: clamp_seg(opt("segments", 24.0) as u32, 3),
                    height_seg: 16,
                },
                "cylinder" => Primitive::Cylinder {
                    radius_top: opt("diameterTop", opt("diameter", 1.0)) / 2.0,
                    radius_bottom: opt("diameterBottom", opt("diameter", 1.0)) / 2.0,
                    height: opt("height", 1.0),
                    seg: clamp_seg(opt("tessellation", 24.0) as u32, 3),
                },
                "torus" => Primitive::Torus {
                    radius: opt("diameter", 1.0) / 2.0,
                    tube: opt("thickness", 0.3) / 2.0,
                    radial_seg: 16,
                    tubular_seg: clamp_seg(opt("tessellation", 32.0) as u32, 3),
                },
                "capsule" => Primitive::Capsule {
                    radius: opt("radius", 0.3),
                    height: opt("height", 1.0),
                    seg: clamp_seg(opt("tessellation", 20.0) as u32, 3),
                },
                _ => Primitive::Plane {
                    size: [opt("width", 1.0), opt("height", opt("depth", 1.0))],
                },
            };
            let var = assigned_var(code, pos);
            scene.push(SceneNode {
                name: sanitize_name(&name, "mesh"),
                kind: NodeKind::Primitive(prim),
                material: 0,
                transform: Transform::default(),
                matrix: None,
            })?;
            let node_index = scene.nodes.len() - 1;
            if let Some(v) = &var {
                mesh_vars.insert(v.clone(), node_index);
            }
            pending.push(Pending { var, node_index });
        }
    }

    if scene.nodes.is_empty() {
        return Err(format!(
            "no meshes found in {} subset; expected new THREE.Mesh(geometry, material) \
             or BABYLON.MeshBuilder.Create*(...) with Box/Sphere/Cylinder/Cone/Torus/\
             Plane/Capsule geometry (scene code only — no renderer, camera, or DOM)",
            if babylon { "babylon" } else { "threejs" }
        ));
    }

    // Transforms + material assignment per mesh variable.
    for item in &pending {
        let Some(var) = &item.var else { continue };
        let node = &mut scene.nodes[item.node_index];
        for (prop, apply) in [
            ("position", 0usize),
            ("rotation", 1usize),
            ("scale", 2usize),
        ] {
            // var.position.set(x, y, z)
            for pos in find_all(code, &format!("{var}.{prop}.set")) {
                let after = pos + var.len() + prop.len() + 5;
                let rest = code[after..].trim_start();
                if !rest.starts_with('(') {
                    continue;
                }
                let open = code.len() - rest.len();
                if let Some((args, _)) = bracket_inner(code, open) {
                    let nums = numbers_in(&args);
                    if nums.len() >= 3 {
                        let vals = [nums[0], nums[1], nums[2]];
                        match apply {
                            0 => node.transform.position = vals,
                            1 => {
                                node.transform.rotation_deg =
                                    vals.map(|r| r.to_degrees())
                            }
                            _ => node.transform.scale = vals,
                        }
                    }
                }
            }
            // var.position = new THREE.Vector3(x, y, z) / BABYLON.Vector3
            for pos in find_all(code, &format!("{var}.{prop}")) {
                let tail = &code[pos + var.len() + prop.len() + 1..];
                let tail = tail.trim_start();
                if !tail.starts_with('=') || tail.starts_with("==") {
                    continue;
                }
                if let Some(vpos) = tail.find("Vector3") {
                    let rest = tail[vpos + 7..].trim_start();
                    if rest.starts_with('(') {
                        let open = tail.len() - rest.len();
                        if let Some((args, _)) = bracket_inner(tail, open) {
                            let nums = numbers_in(&args);
                            if nums.len() >= 3 {
                                let vals = [nums[0], nums[1], nums[2]];
                                match apply {
                                    0 => node.transform.position = vals,
                                    1 => {
                                        node.transform.rotation_deg =
                                            vals.map(|r| r.to_degrees())
                                    }
                                    _ => node.transform.scale = vals,
                                }
                            }
                        }
                    }
                }
            }
            // var.position.x = 1 (and .y/.z)
            for (axis, letter) in [(0usize, 'x'), (1, 'y'), (2, 'z')] {
                for pos in find_all(code, &format!("{var}.{prop}.{letter}")) {
                    let tail = code[pos + var.len() + prop.len() + 3..].trim_start();
                    if let Some(rest) = tail.strip_prefix('=') {
                        if rest.starts_with('=') {
                            continue;
                        }
                        let token: String = rest
                            .trim_start()
                            .chars()
                            .take_while(|c| {
                                c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+')
                            })
                            .collect();
                        if let Some(v) = parse_f32(&token) {
                            match apply {
                                0 => node.transform.position[axis] = v,
                                1 => node.transform.rotation_deg[axis] = v.to_degrees(),
                                _ => node.transform.scale[axis] = v,
                            }
                        }
                    }
                }
            }
        }
        // var.material = matVar
        for pos in find_all(code, &format!("{var}.material")) {
            let tail = code[pos + var.len() + 9..].trim_start();
            if let Some(rest) = tail.strip_prefix('=') {
                let name: String = rest
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
                    .collect();
                if let Some(&idx) = materials.get(&name) {
                    scene.nodes[item.node_index].material = idx;
                }
            }
        }
        // var.name = "x"
        for pos in find_all(code, &format!("{var}.name")) {
            let tail = code[pos + var.len() + 5..].trim_start();
            if let Some(rest) = tail.strip_prefix('=') {
                let rest = rest.trim_start();
                if rest.starts_with(['"', '\'']) {
                    let quote = rest.chars().next().unwrap();
                    if let Some(end) = rest[1..].find(quote) {
                        scene.nodes[item.node_index].name =
                            sanitize_name(&rest[1..1 + end], "mesh");
                    }
                }
            }
        }
    }
    Ok(scene)
}

// ---------------------------------------------------------------------------
// OpenSCAD subset (recursive descent; no CSG in the interpreter)
// ---------------------------------------------------------------------------

struct ScadParser<'a> {
    tokens: Vec<String>,
    pos: usize,
    scene: &'a mut Scene,
    counter: usize,
}

fn scad_tokenize(code: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut chars = code.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            c if c.is_whitespace() => {}
            '/' if chars.peek() == Some(&'/') => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut prev = ' ';
                for c in chars.by_ref() {
                    if prev == '*' && c == '/' {
                        break;
                    }
                    prev = c;
                }
            }
            '"' => {
                let mut s = String::from("\"");
                for c in chars.by_ref() {
                    s.push(c);
                    if c == '"' {
                        break;
                    }
                }
                tokens.push(s);
            }
            c if c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.' => {
                let mut s = String::new();
                s.push(c);
                while let Some(&next) = chars.peek() {
                    if next.is_ascii_alphanumeric() || matches!(next, '_' | '$' | '.') {
                        s.push(next);
                        chars.next();
                    } else {
                        break;
                    }
                }
                tokens.push(s);
            }
            '-' => {
                // Negative number or minus sign; keep as part of number
                // when followed by a digit/dot.
                match chars.peek() {
                    Some(c) if c.is_ascii_digit() || *c == '.' => {
                        let mut s = String::from("-");
                        while let Some(&next) = chars.peek() {
                            if next.is_ascii_alphanumeric() || next == '.' {
                                s.push(next);
                                chars.next();
                            } else {
                                break;
                            }
                        }
                        tokens.push(s);
                    }
                    _ => tokens.push("-".to_string()),
                }
            }
            other => tokens.push(other.to_string()),
        }
        if tokens.len() > 200_000 {
            break;
        }
    }
    tokens
}

impl<'a> ScadParser<'a> {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.pos).map(String::as_str)
    }
    fn next(&mut self) -> Option<String> {
        let t = self.tokens.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, want: &str) -> Result<(), String> {
        match self.next().as_deref() {
            Some(got) if got == want => Ok(()),
            other => Err(format!("openscad: expected {want:?}, got {other:?}")),
        }
    }
    /// Parse `(...)` argument tokens, returning raw inner token list.
    fn paren_tokens(&mut self) -> Result<Vec<String>, String> {
        self.expect("(")?;
        let mut depth = 1i32;
        let mut out = Vec::new();
        while let Some(t) = self.next() {
            match t.as_str() {
                "(" | "[" | "{" => {
                    depth += 1;
                    out.push(t);
                }
                ")" | "]" | "}" => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(out);
                    }
                    out.push(t);
                }
                _ => out.push(t),
            }
        }
        Err("openscad: unbalanced parentheses".to_string())
    }
    fn parse_block(
        &mut self,
        transform: &Transform,
        material: usize,
    ) -> Result<(), String> {
        // Either `{ stmt* }` or a single statement.
        if self.peek() == Some("{") {
            self.next();
            while let Some(t) = self.peek() {
                if t == "}" {
                    self.next();
                    return Ok(());
                }
                self.parse_stmt(transform, material)?;
            }
            Err("openscad: unbalanced braces".to_string())
        } else {
            self.parse_stmt(transform, material)
        }
    }
    fn parse_stmt(&mut self, transform: &Transform, material: usize) -> Result<(), String> {
        let Some(head) = self.next() else { return Ok(()) };
        match head.as_str() {
            ";" => Ok(()),
            "union" | "group" => {
                let _ = self.paren_tokens()?;
                self.parse_block(transform, material)
            }
            "difference" | "intersection" | "hull" | "minkowski" => Err(format!(
                "openscad {head}() CSG is not in the Rust subset interpreter; \
                 compose with union/translate/rotate, or use the allowlisted \
                 external OpenSCAD adapter (external_tool=openscad, confirm) \
                 for full CSG"
            )),
            "translate" | "rotate" | "scale" | "color" => {
                let args = self.paren_tokens()?;
                let vec = scad_vector_arg(&args);
                let mut next_transform = *transform;
                let mut next_material = material;
                match head.as_str() {
                    "translate" => {
                        for axis in 0..3 {
                            next_transform.position[axis] += vec[axis];
                        }
                    }
                    "rotate" => {
                        // rotate([x,y,z]) degrees, or rotate(a, [axis]) —
                        // only the vector form is supported exactly.
                        if args.iter().any(|t| t == "[") && scad_named_number(&args, "").is_none() {
                            for axis in 0..3 {
                                next_transform.rotation_deg[axis] += vec[axis];
                            }
                        } else {
                            for axis in 0..3 {
                                next_transform.rotation_deg[axis] += vec[axis];
                            }
                        }
                    }
                    "scale" => {
                        for axis in 0..3 {
                            next_transform.scale[axis] *= vec[axis];
                        }
                    }
                    _ => {
                        // color([r,g,b]) / color("red") / color([r,g,b,a])
                        let color = if let Some(s) =
                            args.iter().find(|t| t.starts_with('"'))
                        {
                            parse_color_str(s.trim_matches('"'))
                        } else {
                            let nums = scad_numbers(&args);
                            if nums.len() >= 3 {
                                Some([nums[0], nums[1], nums[2], *nums.get(3).unwrap_or(&1.0)])
                            } else {
                                None
                            }
                        };
                        if let Some(color) = color {
                            self.counter += 1;
                            next_material = self.scene.material_index(Material {
                                name: format!("scad-color-{}", self.counter),
                                color,
                                ..Material::default()
                            });
                        }
                    }
                }
                self.parse_block(&next_transform, next_material)
            }
            "cube" | "sphere" | "cylinder" | "cone" => {
                let args = self.paren_tokens()?;
                if self.peek() == Some(";") {
                    self.next();
                }
                let center = scad_named_bool(&args, "center").unwrap_or(false);
                let fn_seg = scad_named_number(&args, "$fn")
                    .map(|n| clamp_seg(n as u32, 3))
                    .unwrap_or(32);
                let mut t = *transform;
                let prim = match head.as_str() {
                    "cube" => {
                        let size = if args.iter().any(|t| t == "[") {
                            scad_vector_arg(&args)
                        } else {
                            let s = scad_first_number(&args).unwrap_or(1.0);
                            [s, s, s]
                        };
                        if !center {
                            for axis in 0..3 {
                                t.position[axis] += size[axis] / 2.0;
                            }
                        }
                        Primitive::Box { size }
                    }
                    "sphere" => {
                        let r = scad_named_number(&args, "r")
                            .or_else(|| scad_named_number(&args, "d").map(|d| d / 2.0))
                            .or_else(|| scad_first_number(&args))
                            .unwrap_or(0.5);
                        Primitive::Sphere {
                            radius: r,
                            width_seg: fn_seg,
                            height_seg: (fn_seg / 2).max(4),
                        }
                    }
                    "cylinder" => {
                        let h = scad_named_number(&args, "h")
                            .or_else(|| scad_first_number(&args))
                            .unwrap_or(1.0);
                        let r = scad_named_number(&args, "r")
                            .or_else(|| scad_named_number(&args, "d").map(|d| d / 2.0));
                        let r1 = scad_named_number(&args, "r1")
                            .or_else(|| scad_named_number(&args, "d1").map(|d| d / 2.0))
                            .or(r)
                            .unwrap_or(0.5);
                        let r2 = scad_named_number(&args, "r2")
                            .or_else(|| scad_named_number(&args, "d2").map(|d| d / 2.0))
                            .or(r)
                            .unwrap_or(0.5);
                        if !center {
                            t.position[2] += h / 2.0;
                        }
                        // OpenSCAD cylinder axis is Z; our primitive is
                        // Y-axis, and the scene root converts Z-up to
                        // Y-up, so rotate the node X+90 in source space:
                        // source Y axis -> source Z. Emulate by rotating
                        // the primitive: rotation_deg is applied in
                        // source space before the root conversion.
                        t.rotation_deg[0] += 90.0;
                        Primitive::Cylinder {
                            radius_top: r2,
                            radius_bottom: r1,
                            height: h,
                            seg: fn_seg,
                        }
                    }
                    _ => {
                        let h = scad_named_number(&args, "h").unwrap_or(1.0);
                        let r = scad_named_number(&args, "r").unwrap_or(0.5);
                        if !center {
                            t.position[2] += h / 2.0;
                        }
                        t.rotation_deg[0] += 90.0;
                        Primitive::Cone { radius: r, height: h, seg: fn_seg }
                    }
                };
                self.counter += 1;
                self.scene.push(SceneNode {
                    name: format!("{head}-{}", self.counter),
                    kind: NodeKind::Primitive(prim),
                    material,
                    transform: t,
                    matrix: None,
                })
            }
            other if other.starts_with('$') => {
                // $fn = 32; style global assignments: skip to ';'.
                while let Some(t) = self.next() {
                    if t == ";" {
                        break;
                    }
                }
                Ok(())
            }
            other => {
                // Variable assignment `x = 1;` is skipped (values are not
                // evaluated; use literal numbers). Anything else errors.
                if self.peek() == Some("=") {
                    while let Some(t) = self.next() {
                        if t == ";" {
                            break;
                        }
                    }
                    Ok(())
                } else {
                    Err(format!(
                        "openscad: unsupported statement {other:?} in the subset \
                         interpreter (cube/sphere/cylinder, translate/rotate/\
                         scale/color, union; literal numbers only)"
                    ))
                }
            }
        }
    }
}

fn scad_numbers(tokens: &[String]) -> Vec<f32> {
    tokens.iter().filter_map(|t| parse_f32(t)).collect()
}
fn scad_first_number(tokens: &[String]) -> Option<f32> {
    // First number not preceded by a named-arg '='.
    for (i, t) in tokens.iter().enumerate() {
        if let Some(n) = parse_f32(t) {
            if i == 0 || tokens[i - 1] != "=" {
                return Some(n);
            }
        }
    }
    None
}
fn scad_named_number(tokens: &[String], name: &str) -> Option<f32> {
    if name.is_empty() {
        return None;
    }
    for i in 0..tokens.len().saturating_sub(2) {
        if tokens[i] == name && tokens[i + 1] == "=" {
            return parse_f32(&tokens[i + 2]);
        }
    }
    None
}
fn scad_named_bool(tokens: &[String], name: &str) -> Option<bool> {
    for i in 0..tokens.len().saturating_sub(2) {
        if tokens[i] == name && tokens[i + 1] == "=" {
            return match tokens[i + 2].as_str() {
                "true" => Some(true),
                "false" => Some(false),
                _ => None,
            };
        }
    }
    None
}
fn scad_vector_arg(tokens: &[String]) -> [f32; 3] {
    if let Some(start) = tokens.iter().position(|t| t == "[") {
        let nums: Vec<f32> = tokens[start + 1..]
            .iter()
            .take_while(|t| t.as_str() != "]")
            .filter_map(|t| parse_f32(t))
            .collect();
        return [
            nums.first().copied().unwrap_or(0.0),
            nums.get(1).copied().unwrap_or(0.0),
            nums.get(2).copied().unwrap_or(0.0),
        ];
    }
    let n = scad_first_number(tokens).unwrap_or(0.0);
    [n, n, n]
}

fn parse_openscad(code: &str) -> Result<Scene, String> {
    let mut scene = Scene::new("openscad-scene");
    let tokens = scad_tokenize(code);
    {
        let mut parser = ScadParser { tokens, pos: 0, scene: &mut scene, counter: 0 };
        while parser.peek().is_some() {
            parser.parse_stmt(&Transform::default(), 0)?;
        }
    }
    if scene.nodes.is_empty() {
        return Err("openscad: no cube/sphere/cylinder primitives found".to_string());
    }
    Ok(scene)
}

// ---------------------------------------------------------------------------
// CadQuery / Blender Python subsets
// ---------------------------------------------------------------------------

fn python_kwargs(args: &str) -> (Vec<f32>, BTreeMap<String, String>) {
    let mut positional = Vec::new();
    let mut kwargs = BTreeMap::new();
    for part in split_top_level(args) {
        if let Some((k, v)) = part.split_once('=') {
            let key = k.trim();
            if key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !key.is_empty() {
                kwargs.insert(key.to_string(), v.trim().to_string());
                continue;
            }
        }
        if let Some(n) = parse_f32(&part) {
            positional.push(n);
        }
    }
    (positional, kwargs)
}

fn tuple3(text: &str) -> Option<[f32; 3]> {
    let inner = text.trim().trim_start_matches('(').trim_end_matches(')');
    let nums = numbers_in(inner);
    if nums.len() >= 3 {
        Some([nums[0], nums[1], nums[2]])
    } else {
        None
    }
}

fn parse_cadquery(code: &str) -> Result<Scene, String> {
    let mut scene = Scene::new("cadquery-scene");
    let mut counter = 0usize;
    for (call, kind) in [
        (".box(", "box"),
        (".sphere(", "sphere"),
        (".cylinder(", "cylinder"),
        (".cone(", "cone"),
        ("makeBox(", "box"),
        ("makeSphere(", "sphere"),
        ("makeCylinder(", "cylinder"),
        ("makeCone(", "cone"),
    ] {
        for pos in find_all(code, call) {
            let open = pos + call.len() - 1;
            let Some((args, end)) = bracket_inner(code, open) else { continue };
            let (nums, kwargs) = python_kwargs(&args);
            let get = |i: usize, key: &str, d: f32| -> f32 {
                kwargs
                    .get(key)
                    .and_then(|v| parse_f32(v))
                    .or_else(|| nums.get(i).copied())
                    .unwrap_or(d)
            };
            let prim = match kind {
                "box" => Primitive::Box {
                    size: [
                        get(0, "length", 1.0),
                        get(1, "width", 1.0),
                        get(2, "height", 1.0),
                    ],
                },
                "sphere" => Primitive::Sphere {
                    radius: get(0, "radius", 0.5),
                    width_seg: 24,
                    height_seg: 16,
                },
                "cylinder" => {
                    // Workplane.cylinder(height, radius);
                    // Solid.makeCylinder(radius, height).
                    let (h, r) = if call.starts_with("make") {
                        (get(1, "height", 1.0), get(0, "radius", 0.5))
                    } else {
                        (get(0, "height", 1.0), get(1, "radius", 0.5))
                    };
                    Primitive::Cylinder {
                        radius_top: r,
                        radius_bottom: r,
                        height: h,
                        seg: 32,
                    }
                }
                _ => {
                    // makeCone(radius1, radius2, height)
                    let r1 = get(0, "radius1", 0.5);
                    let r2 = get(1, "radius2", 0.0);
                    let h = get(2, "height", 1.0);
                    if r2 <= 0.001 {
                        Primitive::Cone { radius: r1, height: h, seg: 32 }
                    } else {
                        Primitive::Cylinder {
                            radius_top: r2,
                            radius_bottom: r1,
                            height: h,
                            seg: 32,
                        }
                    }
                }
            };
            // Chained .translate((x,y,z)) in the same statement.
            let mut transform = Transform::default();
            // CadQuery is Z-up; cylinder/cone axis is Z in source.
            if matches!(prim, Primitive::Cylinder { .. } | Primitive::Cone { .. }) {
                transform.rotation_deg[0] = 90.0;
            }
            let stmt_end = code[end..]
                .find(['\n', ';'])
                .map(|i| end + i)
                .unwrap_or(code.len());
            let tail = &code[end..stmt_end];
            if let Some(tpos) = tail.find(".translate(") {
                let open = tpos + ".translate".len();
                if let Some((targs, _)) = bracket_inner(tail, open) {
                    if let Some(v) = tuple3(&targs) {
                        transform.position = v;
                    }
                }
            }
            counter += 1;
            scene.push(SceneNode {
                name: format!("{kind}-{counter}"),
                kind: NodeKind::Primitive(prim),
                material: 0,
                transform,
                matrix: None,
            })?;
        }
    }
    if scene.nodes.is_empty() {
        return Err(
            "cadquery: no .box/.sphere/.cylinder/.cone (or Solid.make*) calls \
             found in the subset interpreter"
                .to_string(),
        );
    }
    Ok(scene)
}

fn parse_blender(code: &str) -> Result<Scene, String> {
    let mut scene = Scene::new("blender-scene");
    let mut materials: BTreeMap<String, usize> = BTreeMap::new();
    // Material definitions: mat = bpy.data.materials.new(name="x")
    // followed by mat.diffuse_color = (r, g, b, a)
    for pos in find_all(code, "materials.new") {
        if let Some(var) = assigned_var(code, pos) {
            let idx = scene.material_index(Material {
                name: sanitize_name(&var, "material"),
                ..Material::default()
            });
            materials.insert(var, idx);
        }
    }
    for (var, &idx) in &materials.clone() {
        for pos in find_all(code, &format!("{var}.diffuse_color")) {
            let tail = &code[pos..];
            if let Some(eq) = tail.find('=') {
                let rest = tail[eq + 1..].trim_start();
                if rest.starts_with('(') {
                    if let Some((args, _)) = bracket_inner(rest, 0) {
                        let nums = numbers_in(&args);
                        if nums.len() >= 3 {
                            scene.materials[idx].color =
                                [nums[0], nums[1], nums[2], *nums.get(3).unwrap_or(&1.0)];
                        }
                    }
                }
            }
        }
    }
    // Primitive adds, in source order, with following
    // bpy.context.object.* assignments applied to the latest object.
    let mut events: Vec<(usize, String)> = Vec::new();
    for name in [
        "primitive_cube_add",
        "primitive_uv_sphere_add",
        "primitive_ico_sphere_add",
        "primitive_cylinder_add",
        "primitive_cone_add",
        "primitive_torus_add",
        "primitive_plane_add",
    ] {
        for pos in find_all(code, name) {
            events.push((pos, name.to_string()));
        }
    }
    events.sort();
    let mut counter = 0usize;
    for (idx, (pos, name)) in events.iter().enumerate() {
        let after = pos + name.len();
        let rest = code[after..].trim_start();
        if !rest.starts_with('(') {
            continue;
        }
        let open = code.len() - rest.len();
        let Some((args, _end)) = bracket_inner(code, open) else { continue };
        let (_nums, kwargs) = python_kwargs(&args);
        let kw = |key: &str, d: f32| -> f32 {
            kwargs.get(key).and_then(|v| parse_f32(v)).unwrap_or(d)
        };
        let location = kwargs
            .get("location")
            .and_then(|v| tuple3(v))
            .unwrap_or([0.0; 3]);
        let rotation = kwargs
            .get("rotation")
            .and_then(|v| tuple3(v))
            .unwrap_or([0.0; 3])
            .map(|r| r.to_degrees());
        let scale = kwargs
            .get("scale")
            .and_then(|v| tuple3(v))
            .unwrap_or([1.0; 3]);
        let prim = match name.as_str() {
            "primitive_cube_add" => {
                let s = kw("size", 2.0);
                Primitive::Box { size: [s, s, s] }
            }
            "primitive_uv_sphere_add" | "primitive_ico_sphere_add" => Primitive::Sphere {
                radius: kw("radius", 1.0),
                width_seg: clamp_seg(kw("segments", 32.0) as u32, 3),
                height_seg: clamp_seg(kw("ring_count", 16.0) as u32, 2),
            },
            "primitive_cylinder_add" => Primitive::Cylinder {
                radius_top: kw("radius", 1.0),
                radius_bottom: kw("radius", 1.0),
                height: kw("depth", 2.0),
                seg: clamp_seg(kw("vertices", 32.0) as u32, 3),
            },
            "primitive_cone_add" => {
                let r1 = kw("radius1", 1.0);
                let r2 = kw("radius2", 0.0);
                if r2 <= 0.001 {
                    Primitive::Cone {
                        radius: r1,
                        height: kw("depth", 2.0),
                        seg: clamp_seg(kw("vertices", 32.0) as u32, 3),
                    }
                } else {
                    Primitive::Cylinder {
                        radius_top: r2,
                        radius_bottom: r1,
                        height: kw("depth", 2.0),
                        seg: clamp_seg(kw("vertices", 32.0) as u32, 3),
                    }
                }
            }
            "primitive_torus_add" => Primitive::Torus {
                radius: kw("major_radius", 1.0),
                tube: kw("minor_radius", 0.25),
                radial_seg: clamp_seg(kw("minor_segments", 12.0) as u32, 3),
                tubular_seg: clamp_seg(kw("major_segments", 48.0) as u32, 3),
            },
            _ => {
                let s = kw("size", 2.0);
                Primitive::Plane { size: [s, s] }
            }
        };
        counter += 1;
        let mut transform = Transform { position: location, rotation_deg: rotation, scale };
        if matches!(prim, Primitive::Cylinder { .. } | Primitive::Cone { .. }) {
            transform.rotation_deg[0] += 90.0;
        }
        if matches!(prim, Primitive::Torus { .. }) {
            // Blender torus lies in XY plane (axis Z); ours is XZ (axis Y).
            transform.rotation_deg[0] += 90.0;
        }
        scene.push(SceneNode {
            name: format!("{}-{counter}", name.replace("primitive_", "").replace("_add", "")),
            kind: NodeKind::Primitive(prim),
            material: 0,
            transform,
            matrix: None,
        })?;
        let node_index = scene.nodes.len() - 1;
        // Segment of code until the next primitive: object assignments.
        let seg_start = *pos;
        let seg_end = events.get(idx + 1).map(|(p, _)| *p).unwrap_or(code.len());
        let segment = &code[seg_start..seg_end];
        for (prop, apply) in [("location", 0usize), ("rotation_euler", 1), ("scale", 2)] {
            for p in find_all(segment, &format!("bpy.context.object.{prop}")) {
                let tail = &segment[p..];
                if let Some(eq) = tail.find('=') {
                    let rest = tail[eq + 1..].trim_start();
                    if rest.starts_with('(') {
                        if let Some((targs, _)) = bracket_inner(rest, 0) {
                            if let Some(v) = tuple3(&targs) {
                                let node = &mut scene.nodes[node_index];
                                match apply {
                                    0 => node.transform.position = v,
                                    1 => {
                                        node.transform.rotation_deg =
                                            v.map(|r| r.to_degrees());
                                        if matches!(
                                            node.kind,
                                            NodeKind::Primitive(
                                                Primitive::Cylinder { .. }
                                                    | Primitive::Cone { .. }
                                                    | Primitive::Torus { .. }
                                            )
                                        ) {
                                            node.transform.rotation_deg[0] += 90.0;
                                        }
                                    }
                                    _ => node.transform.scale = v,
                                }
                            }
                        }
                    }
                }
            }
        }
        for p in find_all(segment, "bpy.context.object.name") {
            let tail = &segment[p..];
            if let Some(eq) = tail.find('=') {
                let rest = tail[eq + 1..].trim_start();
                if rest.starts_with(['"', '\'']) {
                    let quote = rest.chars().next().unwrap();
                    if let Some(end) = rest[1..].find(quote) {
                        scene.nodes[node_index].name =
                            sanitize_name(&rest[1..1 + end], "object");
                    }
                }
            }
        }
        // materials.append(mat)
        for p in find_all(segment, "materials.append(") {
            let open = p + "materials.append".len();
            if let Some((margs, _)) = bracket_inner(segment, open) {
                let var = margs.trim().to_string();
                if let Some(&midx) = materials.get(&var) {
                    scene.nodes[node_index].material = midx;
                }
            }
        }
    }
    if scene.nodes.is_empty() {
        return Err(
            "blender-python: no bpy.ops.mesh.primitive_*_add calls found in \
             the subset interpreter"
                .to_string(),
        );
    }
    Ok(scene)
}

// ---------------------------------------------------------------------------
// Spark Lua / Basic subsets
// ---------------------------------------------------------------------------

fn lua_table_fields(table: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for part in split_top_level(table) {
        if let Some((k, v)) = part.split_once('=') {
            out.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    out
}

fn spark_primitive(
    kind: &str,
    fields: &BTreeMap<String, String>,
) -> Result<Primitive, String> {
    let num = |keys: &[&str], d: f32| -> f32 {
        for k in keys {
            if let Some(v) = fields.get(*k).and_then(|s| parse_f32(s)) {
                return v;
            }
        }
        d
    };
    let vec = |key: &str| -> Option<[f32; 3]> {
        let raw = fields.get(key)?;
        let inner = raw.trim().trim_start_matches('{').trim_end_matches('}');
        let nums = numbers_in(inner);
        if nums.len() >= 3 {
            Some([nums[0], nums[1], nums[2]])
        } else if nums.len() == 1 {
            Some([nums[0]; 3])
        } else {
            None
        }
    };
    Ok(match kind {
        "box" | "cube" => Primitive::Box {
            size: vec("size").unwrap_or([
                num(&["width", "x"], 1.0),
                num(&["height", "y"], 1.0),
                num(&["depth", "z"], 1.0),
            ]),
        },
        "sphere" => Primitive::Sphere {
            radius: num(&["radius", "r"], 0.5),
            width_seg: clamp_seg(num(&["segments", "seg"], 24.0) as u32, 3),
            height_seg: 16,
        },
        "cylinder" => Primitive::Cylinder {
            radius_top: num(&["radius_top"], num(&["radius", "r"], 0.5)),
            radius_bottom: num(&["radius_bottom"], num(&["radius", "r"], 0.5)),
            height: num(&["height", "h"], 1.0),
            seg: clamp_seg(num(&["segments", "seg"], 24.0) as u32, 3),
        },
        "cone" => Primitive::Cone {
            radius: num(&["radius", "r"], 0.5),
            height: num(&["height", "h"], 1.0),
            seg: clamp_seg(num(&["segments", "seg"], 24.0) as u32, 3),
        },
        "torus" => Primitive::Torus {
            radius: num(&["radius", "r"], 0.5),
            tube: num(&["tube"], 0.15),
            radial_seg: 16,
            tubular_seg: clamp_seg(num(&["segments", "seg"], 32.0) as u32, 3),
        },
        "plane" => Primitive::Plane {
            size: vec("size")
                .map(|v| [v[0], v[2]])
                .unwrap_or([num(&["width"], 1.0), num(&["depth", "height"], 1.0)]),
        },
        "capsule" => Primitive::Capsule {
            radius: num(&["radius", "r"], 0.3),
            height: num(&["height", "h"], 0.8),
            seg: clamp_seg(num(&["segments", "seg"], 20.0) as u32, 3),
        },
        other => return Err(format!("spark: unknown primitive {other:?}")),
    })
}

fn parse_spark_lua(code: &str) -> Result<Scene, String> {
    let mut scene = Scene::new("spark-scene");
    let mut counter = 0usize;
    for kind in ["box", "cube", "sphere", "cylinder", "cone", "torus", "plane", "capsule"] {
        for needle in [format!("spark.{kind}"), format!("Spark.{kind}"), format!("scene.{kind}")] {
            for pos in find_all(code, &needle) {
                let after = pos + needle.len();
                let rest = code[after..].trim_start();
                let table = if let Some(stripped) = rest.strip_prefix('(') {
                    let stripped = stripped.trim_start();
                    if !stripped.starts_with('{') {
                        continue;
                    }
                    let open = code.len() - stripped.len();
                    match bracket_inner(code, open) {
                        Some((inner, _)) => inner,
                        None => continue,
                    }
                } else if rest.starts_with('{') {
                    let open = code.len() - rest.len();
                    match bracket_inner(code, open) {
                        Some((inner, _)) => inner,
                        None => continue,
                    }
                } else {
                    continue;
                };
                let fields = lua_table_fields(&table);
                let prim = spark_primitive(kind, &fields)?;
                let vec_field = |key: &str, default: [f32; 3]| -> [f32; 3] {
                    match fields.get(key) {
                        Some(raw) => {
                            let inner =
                                raw.trim().trim_start_matches('{').trim_end_matches('}');
                            let nums = numbers_in(inner);
                            if nums.len() >= 3 {
                                [nums[0], nums[1], nums[2]]
                            } else {
                                default
                            }
                        }
                        None => default,
                    }
                };
                let name = fields
                    .get("name")
                    .map(|s| s.trim_matches(['"', '\'']).to_string())
                    .unwrap_or_else(|| {
                        counter += 1;
                        format!("{kind}-{counter}")
                    });
                let material = match fields
                    .get("color")
                    .and_then(|s| parse_color_str(s.trim_matches(['"', '\''])))
                {
                    Some(color) => scene.material_index(Material {
                        name: format!("{}-mat", sanitize_name(&name, "node")),
                        color,
                        metallic: fields
                            .get("metallic")
                            .and_then(|s| parse_f32(s))
                            .unwrap_or(0.0)
                            .clamp(0.0, 1.0),
                        roughness: fields
                            .get("roughness")
                            .and_then(|s| parse_f32(s))
                            .unwrap_or(0.8)
                            .clamp(0.0, 1.0),
                        ..Material::default()
                    }),
                    None => 0,
                };
                scene.push(SceneNode {
                    name: sanitize_name(&name, "node"),
                    kind: NodeKind::Primitive(prim),
                    material,
                    transform: Transform {
                        position: vec_field("position", [0.0; 3]),
                        rotation_deg: vec_field("rotation", [0.0; 3]),
                        scale: vec_field("scale", [1.0; 3]),
                    },
                    matrix: None,
                })?;
            }
        }
    }
    if scene.nodes.is_empty() {
        return Err(
            "spark-lua: no spark.box/sphere/cylinder/cone/torus/plane/capsule \
             { ... } calls found in the subset interpreter"
                .to_string(),
        );
    }
    Ok(scene)
}

fn parse_spark_basic(code: &str) -> Result<Scene, String> {
    let mut scene = Scene::new("spark-basic-scene");
    let mut counter = 0usize;
    for line in code.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('\'') || line.to_ascii_uppercase().starts_with("REM") {
            continue;
        }
        // Strip a leading line number.
        let line = {
            let mut parts = line.splitn(2, char::is_whitespace);
            match (parts.next(), parts.next()) {
                (Some(first), Some(rest)) if first.chars().all(|c| c.is_ascii_digit()) => rest,
                _ => line,
            }
        };
        let upper = line.to_ascii_uppercase();
        let mut tokens: Vec<String> = Vec::new();
        {
            let mut cur = String::new();
            let mut in_str = false;
            for ch in line.chars() {
                if ch == '"' {
                    in_str = !in_str;
                    continue;
                }
                if ch.is_whitespace() && !in_str {
                    if !cur.is_empty() {
                        tokens.push(std::mem::take(&mut cur));
                    }
                } else {
                    cur.push(ch);
                }
            }
            if !cur.is_empty() {
                tokens.push(cur);
            }
        }
        if tokens.is_empty() {
            continue;
        }
        let head = tokens[0].to_ascii_uppercase();
        let kind = match head.as_str() {
            "BOX" | "CUBE" => "box",
            "SPHERE" => "sphere",
            "CYLINDER" => "cylinder",
            "CONE" => "cone",
            "TORUS" => "torus",
            "PLANE" => "plane",
            "CAPSULE" => "capsule",
            _ => {
                return Err(format!(
                    "spark-basic: unsupported statement {head:?}; expected \
                     BOX/SPHERE/CYLINDER/CONE/TORUS/PLANE/CAPSULE lines"
                ))
            }
        };
        let _ = upper;
        // Grammar: KIND [name] dims... [AT x y z] [ROT x y z] [SCALE x y z] [COLOR #rrggbb|name]
        let mut idx = 1usize;
        let mut name = None;
        if idx < tokens.len() && parse_f32(&tokens[idx]).is_none() {
            name = Some(tokens[idx].clone());
            idx += 1;
        }
        let mut dims: Vec<f32> = Vec::new();
        while idx < tokens.len() {
            if let Some(n) = parse_f32(&tokens[idx]) {
                dims.push(n);
                idx += 1;
            } else {
                break;
            }
        }
        let mut transform = Transform::default();
        let mut color: Option<[f32; 4]> = None;
        while idx < tokens.len() {
            let kw = tokens[idx].to_ascii_uppercase();
            idx += 1;
            match kw.as_str() {
                "AT" | "ROT" | "SCALE" => {
                    let mut vals = [0.0f32; 3];
                    for axis in 0..3 {
                        vals[axis] = tokens
                            .get(idx + axis)
                            .and_then(|t| parse_f32(t))
                            .unwrap_or(if kw == "SCALE" { 1.0 } else { 0.0 });
                    }
                    idx += 3;
                    match kw.as_str() {
                        "AT" => transform.position = vals,
                        "ROT" => transform.rotation_deg = vals,
                        _ => transform.scale = vals,
                    }
                }
                "COLOR" | "COLOUR" => {
                    if let Some(t) = tokens.get(idx) {
                        color = parse_color_str(t);
                    }
                    idx += 1;
                }
                other => {
                    return Err(format!("spark-basic: unknown keyword {other:?}"))
                }
            }
        }
        let d = |i: usize, default: f32| dims.get(i).copied().unwrap_or(default);
        let prim = match kind {
            "box" => Primitive::Box { size: [d(0, 1.0), d(1, 1.0), d(2, 1.0)] },
            "sphere" => Primitive::Sphere { radius: d(0, 0.5), width_seg: 24, height_seg: 16 },
            "cylinder" => Primitive::Cylinder {
                radius_top: d(0, 0.5),
                radius_bottom: d(0, 0.5),
                height: d(1, 1.0),
                seg: 24,
            },
            "cone" => Primitive::Cone { radius: d(0, 0.5), height: d(1, 1.0), seg: 24 },
            "torus" => Primitive::Torus {
                radius: d(0, 0.5),
                tube: d(1, 0.15),
                radial_seg: 16,
                tubular_seg: 32,
            },
            "plane" => Primitive::Plane { size: [d(0, 1.0), d(1, 1.0)] },
            _ => Primitive::Capsule { radius: d(0, 0.3), height: d(1, 0.8), seg: 20 },
        };
        counter += 1;
        let name = name.unwrap_or_else(|| format!("{kind}-{counter}"));
        let material = match color {
            Some(color) => scene.material_index(Material {
                name: format!("{}-mat", sanitize_name(&name, "node")),
                color,
                ..Material::default()
            }),
            None => 0,
        };
        scene.push(SceneNode {
            name: sanitize_name(&name, "node"),
            kind: NodeKind::Primitive(prim),
            material,
            transform,
            matrix: None,
        })?;
    }
    if scene.nodes.is_empty() {
        return Err("spark-basic: no primitive lines found".to_string());
    }
    Ok(scene)
}

// ---------------------------------------------------------------------------
// Execution entry point
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ExecuteOptions {
    pub face_budget: usize,
    pub name: Option<String>,
}
impl Default for ExecuteOptions {
    fn default() -> Self {
        ExecuteOptions { face_budget: DEFAULT_FACE_BUDGET, name: None }
    }
}

/// Interpret scene code in the sandbox and build a validated scene.
/// This never executes arbitrary code: every language lowers through
/// the bounded subset interpreters above.
pub fn execute_code(
    code: &str,
    language: SceneLanguage,
    options: &ExecuteOptions,
) -> Result<BuiltScene, String> {
    let extracted = extract_code(code, language);
    if extracted.trim().is_empty() {
        return Err("scene code is empty".to_string());
    }
    scan_code(&extracted, language)?;
    let mut scene = match language {
        SceneLanguage::KeimScene => parse_keim_scene(&extracted)?,
        SceneLanguage::ThreeJs => parse_js_scene(&extracted, false)?,
        SceneLanguage::Babylon => parse_js_scene(&extracted, true)?,
        SceneLanguage::OpenScad => parse_openscad(&extracted)?,
        SceneLanguage::CadQuery => parse_cadquery(&extracted)?,
        SceneLanguage::BlenderPython => parse_blender(&extracted)?,
        SceneLanguage::SparkLua => parse_spark_lua(&extracted)?,
        SceneLanguage::SparkBasic => parse_spark_basic(&extracted)?,
        SceneLanguage::Gltf => parse_gltf_code(&extracted)?,
    };
    if let Some(name) = &options.name {
        scene.name = sanitize_name(name, "scene");
    }
    build_scene(&scene, options.face_budget, language.z_up())
}

/// The instruction given to whichever model writes the scene code.
pub fn build_prompt(request: &str, language: SceneLanguage, face_budget: usize) -> String {
    let spec = match language {
        SceneLanguage::KeimScene => {
            "Return ONLY a JSON object (no prose, no markdown fence) of the form:\n\
             {\"name\":\"asset-name\",\"materials\":{\"wood\":{\"color\":\"#8a5a33\",\"roughness\":0.8,\"metallic\":0.0}},\"nodes\":[{\"name\":\"seat\",\"primitive\":\"box\",\"size\":[0.45,0.05,0.45],\"position\":[0,0.45,0],\"rotation_deg\":[0,0,0],\"scale\":[1,1,1],\"material\":\"wood\"}]}\n\
             Primitives: box(size), sphere(radius,segments), cylinder(radius,height,segments; radius_top/radius_bottom optional), cone(radius,height), torus(radius,tube), plane(size=[w,d]), capsule(radius,height). \
             Nodes may nest with \"children\". Y is up, units are meters, origin at ground center unless the asset floats."
        }
        SceneLanguage::ThreeJs => {
            "Return ONLY Three.js scene-construction code (no renderer/camera/DOM/imports). \
             Use const geo = new THREE.BoxGeometry(w,h,d) / SphereGeometry(r,24,16) / CylinderGeometry(rt,rb,h,24) / ConeGeometry(r,h,24) / TorusGeometry(r,tube,16,32) / PlaneGeometry(w,d) / CapsuleGeometry(r,length,4,16); \
             const mat = new THREE.MeshStandardMaterial({color:0x8a5a33, roughness:0.8, metalness:0.0}); \
             const mesh = new THREE.Mesh(geo, mat); mesh.position.set(x,y,z); mesh.rotation.set(rx,ry,rz) in radians; mesh.scale.set(sx,sy,sz); scene.add(mesh); Y is up, meters."
        }
        SceneLanguage::Babylon => {
            "Return ONLY Babylon.js scene-construction code (no engine/scene creation, no DOM). \
             Use const mesh = BABYLON.MeshBuilder.CreateBox(\"name\",{width:w,height:h,depth:d},scene) / CreateSphere(\"name\",{diameter:d,segments:24},scene) / CreateCylinder(\"name\",{height:h,diameterTop:dt,diameterBottom:db,tessellation:24},scene) / CreateTorus / CreateGround; \
             const mat = new BABYLON.StandardMaterial(\"mat\",scene); mat.diffuseColor = new BABYLON.Color3(r,g,b); mesh.material = mat; \
             mesh.position = new BABYLON.Vector3(x,y,z); mesh.rotation = new BABYLON.Vector3(rx,ry,rz) in radians. Y is up, meters."
        }
        SceneLanguage::OpenScad => {
            "Return ONLY OpenSCAD code using cube([x,y,z],center=true), sphere(r=.., $fn=32), cylinder(h=.., r1=.., r2=.., center=true, $fn=32), \
             translate([x,y,z]) rotate([x,y,z]) scale([x,y,z]) color([r,g,b]) wrappers and union(){...}. Literal numbers only, no variables/modules/CSG difference. Z is up, meters."
        }
        SceneLanguage::CadQuery => {
            "Return ONLY CadQuery code: import cadquery as cq, then result = cq.Workplane(\"XY\").box(l,w,h) and .union(cq.Workplane(\"XY\").sphere(r).translate((x,y,z))) style composition \
             with .box/.sphere/.cylinder(height,radius)/.cone and .translate((x,y,z)). Literal numbers only. Z is up, meters."
        }
        SceneLanguage::BlenderPython => {
            "Return ONLY Blender Python: import bpy, then bpy.ops.mesh.primitive_cube_add(size=.., location=(x,y,z)), primitive_uv_sphere_add(radius=.., location=..), \
             primitive_cylinder_add(radius=.., depth=.., location=..), primitive_cone_add(radius1=.., radius2=0, depth=.., location=..), primitive_torus_add(major_radius=.., minor_radius=.., location=..), primitive_plane_add(size=.., location=..); \
             after each add, bpy.context.object.name/scale/rotation_euler may be set; materials via mat = bpy.data.materials.new(name=\"m\"); mat.diffuse_color=(r,g,b,1); bpy.context.object.data.materials.append(mat). \
             No other bpy.ops, no imports besides bpy/math. Z is up, meters."
        }
        SceneLanguage::SparkLua => {
            "Return ONLY STANBEYOND Spark Lua scene code: spark.box{name=\"seat\", size={0.45,0.05,0.45}, position={0,0.45,0}, rotation={0,0,0}, color=\"#8a5a33\", roughness=0.8} and \
             spark.sphere/cylinder/cone/torus/plane/capsule with radius/height/tube fields as needed. Rotation in degrees, Y is up, meters."
        }
        SceneLanguage::SparkBasic => {
            "Return ONLY STANBEYOND Basic scene lines, one per part: BOX name w h d AT x y z ROT rx ry rz COLOR #rrggbb ; \
             SPHERE name r AT ... ; CYLINDER name r h AT ... ; CONE name r h AT ... ; TORUS name R tube AT ... ; PLANE name w d AT ... ; CAPSULE name r h AT ... . Rotation in degrees, Y is up, meters."
        }
        SceneLanguage::Gltf => {
            "Return ONLY a glTF 2.0 JSON object with embedded data-URI buffers (no external uri), triangle primitives with POSITION/NORMAL/TEXCOORD_0 and indices, PBR materials, Y-up meters."
        }
    };
    format!(
        "You are writing 3D scene code that a deterministic sandbox will interpret and export as a mesh. \
         Compose the asset from primitives with exact dimensions and named materials; aim for a recognisable, well-proportioned low-poly/hard-surface model. \
         Stay under {face_budget} triangles and {MAX_NODES} parts. No network, filesystem, eval, DOM, subprocess, or imports beyond what the spec allows.\n\n\
         LANGUAGE: {}\nSPEC: {spec}\n\nREQUEST: {request}\n",
        language.id()
    )
}

fn repair_prompt(
    request: &str,
    language: SceneLanguage,
    face_budget: usize,
    previous_code: &str,
    error: &str,
) -> String {
    let truncated: String = previous_code.chars().take(6_000).collect();
    format!(
        "{}\nYour previous attempt failed in the sandbox with this error:\n{error}\n\nPrevious code:\n{truncated}\n\nReturn corrected code only, fixing that error and keeping the design.",
        build_prompt(request, language, face_budget)
    )
}

// ---------------------------------------------------------------------------
// Pseudo-AI template composer (Tier 1 provider)
// ---------------------------------------------------------------------------

fn composer_add(
    scene: &mut Scene,
    name: &str,
    prim: Primitive,
    position: [f32; 3],
    rotation_deg: [f32; 3],
    color: [f32; 4],
    metallic: f32,
    roughness: f32,
) {
    let material = scene.material_index(Material {
        name: format!("{}-mat", sanitize_name(name, "part")),
        color,
        metallic,
        roughness,
        ..Material::default()
    });
    if matches!(prim, Primitive::Plane { .. }) {
        scene.materials[material].double_sided = true;
    }
    let _ = scene.push(SceneNode {
        name: sanitize_name(name, "part"),
        kind: NodeKind::Primitive(prim),
        material,
        transform: Transform { position, rotation_deg, scale: [1.0; 3] },
        matrix: None,
    });
}

const WOOD: [f32; 4] = [0.54, 0.35, 0.2, 1.0];
const DARK_WOOD: [f32; 4] = [0.36, 0.23, 0.13, 1.0];
const METAL: [f32; 4] = [0.62, 0.65, 0.7, 1.0];
const RED: [f32; 4] = [0.8, 0.16, 0.14, 1.0];
const WHITE: [f32; 4] = [0.93, 0.93, 0.95, 1.0];
const GREEN: [f32; 4] = [0.18, 0.5, 0.22, 1.0];
const BLUE: [f32; 4] = [0.16, 0.32, 0.85, 1.0];
const BLACK: [f32; 4] = [0.08, 0.08, 0.09, 1.0];

/// Deterministic template composition from prompt keywords. This is
/// the always-available Tier 1 fallback — honest low-poly templates,
/// not a learned model.
pub fn pseudo_compose(request: &str) -> Scene {
    let lower = request.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| lower.contains(w));
    let mut scene = Scene::new("pseudo-asset");
    if has(&["chair", "stool", "seat"]) {
        scene.name = "chair".to_string();
        composer_add(&mut scene, "seat", Primitive::Box { size: [0.45, 0.05, 0.45] }, [0.0, 0.45, 0.0], [0.0; 3], WOOD, 0.0, 0.8);
        for (x, z) in [(-0.19, -0.19), (0.19, -0.19), (-0.19, 0.19), (0.19, 0.19)] {
            composer_add(&mut scene, "leg", Primitive::Cylinder { radius_top: 0.025, radius_bottom: 0.025, height: 0.45, seg: 12 }, [x, 0.225, z], [0.0; 3], DARK_WOOD, 0.0, 0.8);
        }
        composer_add(&mut scene, "backrest", Primitive::Box { size: [0.45, 0.5, 0.04] }, [0.0, 0.75, -0.205], [0.0; 3], WOOD, 0.0, 0.8);
        composer_add(&mut scene, "backrest-rail", Primitive::Box { size: [0.45, 0.06, 0.05] }, [0.0, 1.0, -0.205], [0.0; 3], DARK_WOOD, 0.0, 0.8);
    } else if has(&["table", "desk"]) {
        scene.name = "table".to_string();
        composer_add(&mut scene, "top", Primitive::Box { size: [1.4, 0.06, 0.8] }, [0.0, 0.75, 0.0], [0.0; 3], WOOD, 0.0, 0.7);
        for (x, z) in [(-0.62, -0.32), (0.62, -0.32), (-0.62, 0.32), (0.62, 0.32)] {
            composer_add(&mut scene, "leg", Primitive::Box { size: [0.07, 0.72, 0.07] }, [x, 0.36, z], [0.0; 3], DARK_WOOD, 0.0, 0.8);
        }
    } else if has(&["house", "cabin", "building", "home"]) {
        scene.name = "house".to_string();
        composer_add(&mut scene, "walls", Primitive::Box { size: [4.0, 2.6, 3.4] }, [0.0, 1.3, 0.0], [0.0; 3], [0.9, 0.85, 0.75, 1.0], 0.0, 0.9);
        composer_add(&mut scene, "roof", Primitive::Cone { radius: 3.1, height: 1.6, seg: 4 }, [0.0, 3.4, 0.0], [0.0, 45.0, 0.0], RED, 0.0, 0.85);
        composer_add(&mut scene, "door", Primitive::Box { size: [0.9, 1.9, 0.08] }, [0.0, 0.95, 1.72], [0.0; 3], DARK_WOOD, 0.0, 0.8);
        for x in [-1.3, 1.3] {
            composer_add(&mut scene, "window", Primitive::Box { size: [0.8, 0.8, 0.06] }, [x, 1.6, 1.72], [0.0; 3], BLUE, 0.1, 0.25);
        }
        composer_add(&mut scene, "chimney", Primitive::Box { size: [0.45, 1.1, 0.45] }, [1.2, 3.6, -0.6], [0.0; 3], [0.55, 0.3, 0.25, 1.0], 0.0, 0.9);
        composer_add(&mut scene, "ground", Primitive::Plane { size: [8.0, 8.0] }, [0.0, 0.0, 0.0], [0.0; 3], GREEN, 0.0, 1.0);
    } else if has(&["rocket", "spaceship", "missile"]) {
        scene.name = "rocket".to_string();
        composer_add(&mut scene, "body", Primitive::Cylinder { radius_top: 0.45, radius_bottom: 0.5, height: 2.6, seg: 32 }, [0.0, 1.8, 0.0], [0.0; 3], WHITE, 0.35, 0.35);
        composer_add(&mut scene, "nose", Primitive::Cone { radius: 0.45, height: 1.0, seg: 32 }, [0.0, 3.6, 0.0], [0.0; 3], RED, 0.2, 0.4);
        composer_add(&mut scene, "window", Primitive::Sphere { radius: 0.18, width_seg: 20, height_seg: 14 }, [0.0, 2.5, 0.42], [0.0; 3], BLUE, 0.1, 0.15);
        for i in 0..3 {
            let angle = i as f32 * 120.0;
            let rad = angle.to_radians();
            composer_add(&mut scene, "fin", Primitive::Box { size: [0.06, 0.9, 0.55] }, [0.62 * rad.sin(), 0.75, 0.62 * rad.cos()], [0.0, angle, 0.0], RED, 0.2, 0.45);
        }
        composer_add(&mut scene, "nozzle", Primitive::Cylinder { radius_top: 0.22, radius_bottom: 0.38, height: 0.45, seg: 24 }, [0.0, 0.28, 0.0], [0.0; 3], METAL, 0.85, 0.35);
    } else if has(&["tree", "pine", "plant"]) {
        scene.name = "tree".to_string();
        composer_add(&mut scene, "trunk", Primitive::Cylinder { radius_top: 0.14, radius_bottom: 0.2, height: 1.4, seg: 12 }, [0.0, 0.7, 0.0], [0.0; 3], DARK_WOOD, 0.0, 0.95);
        composer_add(&mut scene, "canopy-low", Primitive::Cone { radius: 1.1, height: 1.8, seg: 20 }, [0.0, 2.1, 0.0], [0.0; 3], GREEN, 0.0, 0.95);
        composer_add(&mut scene, "canopy-mid", Primitive::Cone { radius: 0.85, height: 1.5, seg: 20 }, [0.0, 3.0, 0.0], [0.0; 3], [0.22, 0.58, 0.26, 1.0], 0.0, 0.95);
        composer_add(&mut scene, "canopy-top", Primitive::Cone { radius: 0.55, height: 1.2, seg: 20 }, [0.0, 3.85, 0.0], [0.0; 3], [0.28, 0.66, 0.3, 1.0], 0.0, 0.95);
    } else if has(&["car", "truck", "vehicle"]) {
        scene.name = "car".to_string();
        composer_add(&mut scene, "body", Primitive::Box { size: [4.2, 0.62, 1.8] }, [0.0, 0.62, 0.0], [0.0; 3], RED, 0.55, 0.3);
        composer_add(&mut scene, "cabin", Primitive::Box { size: [2.1, 0.58, 1.65] }, [-0.15, 1.2, 0.0], [0.0; 3], [0.12, 0.16, 0.22, 1.0], 0.3, 0.18);
        for (x, z) in [(-1.45, -0.9), (1.45, -0.9), (-1.45, 0.9), (1.45, 0.9)] {
            composer_add(&mut scene, "wheel", Primitive::Cylinder { radius_top: 0.36, radius_bottom: 0.36, height: 0.24, seg: 24 }, [x, 0.36, z], [90.0, 0.0, 0.0], BLACK, 0.0, 0.9);
            composer_add(&mut scene, "hubcap", Primitive::Cylinder { radius_top: 0.17, radius_bottom: 0.17, height: 0.26, seg: 16 }, [x, 0.36, z], [90.0, 0.0, 0.0], METAL, 0.85, 0.3);
        }
        for z in [-0.55, 0.55] {
            composer_add(&mut scene, "headlight", Primitive::Sphere { radius: 0.11, width_seg: 14, height_seg: 10 }, [2.1, 0.72, z], [0.0; 3], [1.0, 0.95, 0.7, 1.0], 0.1, 0.2);
        }
    } else if has(&["robot", "android", "mech"]) {
        scene.name = "robot".to_string();
        composer_add(&mut scene, "torso", Primitive::Box { size: [0.62, 0.78, 0.4] }, [0.0, 1.18, 0.0], [0.0; 3], METAL, 0.8, 0.35);
        composer_add(&mut scene, "head", Primitive::Box { size: [0.42, 0.38, 0.4] }, [0.0, 1.82, 0.0], [0.0; 3], [0.78, 0.8, 0.85, 1.0], 0.8, 0.3);
        for x in [-0.11, 0.11] {
            composer_add(&mut scene, "eye", Primitive::Sphere { radius: 0.045, width_seg: 12, height_seg: 8 }, [x, 1.86, 0.2], [0.0; 3], [0.2, 0.9, 1.0, 1.0], 0.0, 0.2);
        }
        composer_add(&mut scene, "antenna", Primitive::Cylinder { radius_top: 0.015, radius_bottom: 0.015, height: 0.34, seg: 8 }, [0.0, 2.18, 0.0], [0.0; 3], METAL, 0.9, 0.3);
        composer_add(&mut scene, "antenna-tip", Primitive::Sphere { radius: 0.05, width_seg: 12, height_seg: 8 }, [0.0, 2.38, 0.0], [0.0; 3], RED, 0.0, 0.4);
        for x in [-0.44, 0.44] {
            composer_add(&mut scene, "arm", Primitive::Capsule { radius: 0.09, height: 0.52, seg: 14 }, [x, 1.12, 0.0], [0.0; 3], METAL, 0.8, 0.4);
        }
        for x in [-0.18, 0.18] {
            composer_add(&mut scene, "leg", Primitive::Capsule { radius: 0.11, height: 0.5, seg: 14 }, [x, 0.42, 0.0], [0.0; 3], [0.45, 0.48, 0.55, 1.0], 0.8, 0.4);
            composer_add(&mut scene, "foot", Primitive::Box { size: [0.2, 0.09, 0.34] }, [x, 0.045, 0.05], [0.0; 3], BLACK, 0.3, 0.7);
        }
        composer_add(&mut scene, "chest-light", Primitive::Sphere { radius: 0.08, width_seg: 14, height_seg: 10 }, [0.0, 1.3, 0.21], [0.0; 3], [0.2, 0.9, 1.0, 1.0], 0.0, 0.2);
    } else if has(&["lamp", "lantern", "light"]) {
        scene.name = "lamp".to_string();
        composer_add(&mut scene, "base", Primitive::Cylinder { radius_top: 0.16, radius_bottom: 0.2, height: 0.05, seg: 24 }, [0.0, 0.025, 0.0], [0.0; 3], BLACK, 0.6, 0.4);
        composer_add(&mut scene, "stem", Primitive::Cylinder { radius_top: 0.025, radius_bottom: 0.025, height: 0.55, seg: 12 }, [0.0, 0.32, 0.0], [0.0; 3], METAL, 0.9, 0.3);
        composer_add(&mut scene, "shade", Primitive::Cylinder { radius_top: 0.16, radius_bottom: 0.24, height: 0.3, seg: 28 }, [0.0, 0.72, 0.0], [0.0; 3], [0.98, 0.9, 0.72, 1.0], 0.0, 0.9);
        composer_add(&mut scene, "bulb", Primitive::Sphere { radius: 0.07, width_seg: 16, height_seg: 12 }, [0.0, 0.62, 0.0], [0.0; 3], [1.0, 0.95, 0.75, 1.0], 0.0, 0.2);
    } else if has(&["mug", "cup"]) {
        scene.name = "mug".to_string();
        composer_add(&mut scene, "body", Primitive::Cylinder { radius_top: 0.055, radius_bottom: 0.048, height: 0.11, seg: 28 }, [0.0, 0.055, 0.0], [0.0; 3], BLUE, 0.05, 0.35);
        composer_add(&mut scene, "handle", Primitive::Torus { radius: 0.035, tube: 0.009, radial_seg: 10, tubular_seg: 24 }, [0.062, 0.055, 0.0], [0.0, 0.0, 90.0], BLUE, 0.05, 0.35);
        composer_add(&mut scene, "coffee", Primitive::Cylinder { radius_top: 0.05, radius_bottom: 0.05, height: 0.006, seg: 28 }, [0.0, 0.104, 0.0], [0.0; 3], [0.16, 0.09, 0.05, 1.0], 0.0, 0.25);
    } else if has(&["sword", "blade", "knife"]) {
        scene.name = "sword".to_string();
        composer_add(&mut scene, "blade", Primitive::Box { size: [0.055, 0.95, 0.012] }, [0.0, 0.78, 0.0], [0.0; 3], [0.85, 0.88, 0.92, 1.0], 0.95, 0.18);
        composer_add(&mut scene, "tip", Primitive::Cone { radius: 0.04, height: 0.16, seg: 4 }, [0.0, 1.33, 0.0], [0.0, 45.0, 0.0], [0.85, 0.88, 0.92, 1.0], 0.95, 0.18);
        composer_add(&mut scene, "guard", Primitive::Box { size: [0.24, 0.035, 0.05] }, [0.0, 0.29, 0.0], [0.0; 3], [0.85, 0.68, 0.2, 1.0], 0.9, 0.3);
        composer_add(&mut scene, "grip", Primitive::Cylinder { radius_top: 0.022, radius_bottom: 0.022, height: 0.2, seg: 14 }, [0.0, 0.17, 0.0], [0.0; 3], DARK_WOOD, 0.0, 0.85);
        composer_add(&mut scene, "pommel", Primitive::Sphere { radius: 0.04, width_seg: 16, height_seg: 12 }, [0.0, 0.04, 0.0], [0.0; 3], [0.85, 0.68, 0.2, 1.0], 0.9, 0.3);
    } else if has(&["castle", "tower", "fortress"]) {
        scene.name = "castle".to_string();
        composer_add(&mut scene, "keep", Primitive::Box { size: [3.2, 3.4, 3.2] }, [0.0, 1.7, 0.0], [0.0; 3], [0.62, 0.62, 0.66, 1.0], 0.0, 0.95);
        for (x, z) in [(-1.9, -1.9), (1.9, -1.9), (-1.9, 1.9), (1.9, 1.9)] {
            composer_add(&mut scene, "turret", Primitive::Cylinder { radius_top: 0.62, radius_bottom: 0.7, height: 4.6, seg: 20 }, [x, 2.3, z], [0.0; 3], [0.58, 0.58, 0.62, 1.0], 0.0, 0.95);
            composer_add(&mut scene, "turret-roof", Primitive::Cone { radius: 0.85, height: 1.3, seg: 20 }, [x, 5.25, z], [0.0; 3], BLUE, 0.0, 0.85);
        }
        composer_add(&mut scene, "gate", Primitive::Box { size: [1.1, 1.9, 0.12] }, [0.0, 0.95, 1.62], [0.0; 3], DARK_WOOD, 0.0, 0.85);
        composer_add(&mut scene, "flag-pole", Primitive::Cylinder { radius_top: 0.03, radius_bottom: 0.03, height: 1.4, seg: 8 }, [0.0, 4.1, 0.0], [0.0; 3], METAL, 0.8, 0.4);
        composer_add(&mut scene, "flag", Primitive::Box { size: [0.85, 0.45, 0.03] }, [0.45, 4.55, 0.0], [0.0; 3], RED, 0.0, 0.9);
    } else {
        // Generic deterministic sculpture seeded by the request text,
        // so any prompt yields a valid, inspectable asset offline.
        scene.name = "pseudo-sculpture".to_string();
        let mut hash: u64 = 0xcbf29ce484222325;
        for b in lower.bytes() {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        let palette = [RED, BLUE, GREEN, [0.95, 0.7, 0.15, 1.0], [0.6, 0.3, 0.85, 1.0], METAL];
        composer_add(&mut scene, "plinth", Primitive::Cylinder { radius_top: 0.55, radius_bottom: 0.65, height: 0.18, seg: 28 }, [0.0, 0.09, 0.0], [0.0; 3], [0.3, 0.3, 0.34, 1.0], 0.2, 0.7);
        let mut y = 0.18f32;
        for i in 0..5 {
            let pick = ((hash >> (i * 8)) & 0xff) as usize;
            let color = palette[pick % palette.len()];
            let size = 0.55 - i as f32 * 0.07;
            match pick % 4 {
                0 => composer_add(&mut scene, "block", Primitive::Box { size: [size, size * 0.8, size] }, [0.0, y + size * 0.4, 0.0], [0.0, (pick % 45) as f32, 0.0], color, 0.1, 0.6),
                1 => composer_add(&mut scene, "orb", Primitive::Sphere { radius: size * 0.5, width_seg: 24, height_seg: 16 }, [0.0, y + size * 0.5, 0.0], [0.0; 3], color, 0.2, 0.4),
                2 => composer_add(&mut scene, "column", Primitive::Cylinder { radius_top: size * 0.35, radius_bottom: size * 0.42, height: size * 0.9, seg: 20 }, [0.0, y + size * 0.45, 0.0], [0.0; 3], color, 0.3, 0.5),
                _ => composer_add(&mut scene, "spire", Primitive::Cone { radius: size * 0.5, height: size, seg: 20 }, [0.0, y + size * 0.5, 0.0], [0.0; 3], color, 0.1, 0.6),
            }
            y += size * 0.85;
        }
    }
    // Colour hints override the dominant material colour.
    for (word, color) in [
        ("red", RED), ("blue", BLUE), ("green", GREEN), ("black", BLACK),
        ("white", WHITE), ("gold", [0.85, 0.68, 0.2, 1.0]),
        ("purple", [0.6, 0.3, 0.85, 1.0]), ("pink", [0.95, 0.55, 0.75, 1.0]),
        ("orange", [0.95, 0.55, 0.1, 1.0]),
    ] {
        if lower.contains(word) {
            if let Some(first) = scene.nodes.first().map(|n| n.material) {
                scene.materials[first].color = color;
            }
            break;
        }
    }
    scene
}

/// Render a composed scene back to scene code in any supported
/// language (used by the Pseudo provider so it can honour the
/// requested language, and useful as a converter).
pub fn render_scene_code(scene: &Scene, language: SceneLanguage) -> String {
    let color_hex = |c: [f32; 4]| -> String {
        format!(
            "#{:02x}{:02x}{:02x}",
            (c[0].clamp(0.0, 1.0) * 255.0) as u8,
            (c[1].clamp(0.0, 1.0) * 255.0) as u8,
            (c[2].clamp(0.0, 1.0) * 255.0) as u8
        )
    };
    let mat_of = |node: &SceneNode| -> Material {
        scene.materials.get(node.material).cloned().unwrap_or_default()
    };
    match language {
        SceneLanguage::KeimScene => {
            let mut materials = serde_json::Map::new();
            for m in &scene.materials {
                materials.insert(
                    m.name.clone(),
                    json!({
                        "color": color_hex(m.color),
                        "metallic": m.metallic,
                        "roughness": m.roughness,
                    }),
                );
            }
            let nodes: Vec<Value> = scene
                .nodes
                .iter()
                .filter_map(|node| {
                    let prim = match &node.kind {
                        NodeKind::Primitive(p) => p,
                        NodeKind::Raw(_) => return None,
                    };
                    let mut v = json!({
                        "name": node.name,
                        "position": node.transform.position,
                        "rotation_deg": node.transform.rotation_deg,
                        "scale": node.transform.scale,
                        "material": mat_of(node).name,
                    });
                    match *prim {
                        Primitive::Box { size } => {
                            v["primitive"] = json!("box");
                            v["size"] = json!(size);
                        }
                        Primitive::Sphere { radius, width_seg, .. } => {
                            v["primitive"] = json!("sphere");
                            v["radius"] = json!(radius);
                            v["segments"] = json!(width_seg);
                        }
                        Primitive::Cylinder { radius_top, radius_bottom, height, seg } => {
                            v["primitive"] = json!("cylinder");
                            v["radius_top"] = json!(radius_top);
                            v["radius_bottom"] = json!(radius_bottom);
                            v["height"] = json!(height);
                            v["segments"] = json!(seg);
                        }
                        Primitive::Cone { radius, height, seg } => {
                            v["primitive"] = json!("cone");
                            v["radius"] = json!(radius);
                            v["height"] = json!(height);
                            v["segments"] = json!(seg);
                        }
                        Primitive::Torus { radius, tube, tubular_seg, .. } => {
                            v["primitive"] = json!("torus");
                            v["radius"] = json!(radius);
                            v["tube"] = json!(tube);
                            v["segments"] = json!(tubular_seg);
                        }
                        Primitive::Plane { size } => {
                            v["primitive"] = json!("plane");
                            v["size"] = json!(size);
                        }
                        Primitive::Capsule { radius, height, seg } => {
                            v["primitive"] = json!("capsule");
                            v["radius"] = json!(radius);
                            v["height"] = json!(height);
                            v["segments"] = json!(seg);
                        }
                    }
                    Some(v)
                })
                .collect();
            serde_json::to_string_pretty(&json!({
                "name": scene.name, "materials": materials, "nodes": nodes,
            }))
            .unwrap_or_default()
        }
        SceneLanguage::ThreeJs | SceneLanguage::Babylon => {
            let mut out = String::new();
            for (i, node) in scene.nodes.iter().enumerate() {
                let NodeKind::Primitive(prim) = &node.kind else { continue };
                let m = mat_of(node);
                let geo = match *prim {
                    Primitive::Box { size } => {
                        format!("new THREE.BoxGeometry({}, {}, {})", size[0], size[1], size[2])
                    }
                    Primitive::Sphere { radius, width_seg, height_seg } => format!(
                        "new THREE.SphereGeometry({radius}, {width_seg}, {height_seg})"
                    ),
                    Primitive::Cylinder { radius_top, radius_bottom, height, seg } => format!(
                        "new THREE.CylinderGeometry({radius_top}, {radius_bottom}, {height}, {seg})"
                    ),
                    Primitive::Cone { radius, height, seg } => {
                        format!("new THREE.ConeGeometry({radius}, {height}, {seg})")
                    }
                    Primitive::Torus { radius, tube, radial_seg, tubular_seg } => format!(
                        "new THREE.TorusGeometry({radius}, {tube}, {radial_seg}, {tubular_seg})"
                    ),
                    Primitive::Plane { size } => {
                        format!("new THREE.PlaneGeometry({}, {})", size[0], size[1])
                    }
                    Primitive::Capsule { radius, height, seg } => format!(
                        "new THREE.CapsuleGeometry({radius}, {height}, 4, {seg})"
                    ),
                };
                let rot = node.transform.rotation_deg.map(|d| d.to_radians());
                if language == SceneLanguage::ThreeJs {
                    out.push_str(&format!(
                        "const mesh{i} = new THREE.Mesh({geo}, new THREE.MeshStandardMaterial({{color: {}, roughness: {}, metalness: {}}}));\nmesh{i}.name = \"{}\";\nmesh{i}.position.set({}, {}, {});\nmesh{i}.rotation.set({}, {}, {});\nmesh{i}.scale.set({}, {}, {});\nscene.add(mesh{i});\n",
                        color_hex(m.color).replace('#', "0x"),
                        m.roughness, m.metallic, node.name,
                        node.transform.position[0], node.transform.position[1], node.transform.position[2],
                        rot[0], rot[1], rot[2],
                        node.transform.scale[0], node.transform.scale[1], node.transform.scale[2],
                    ));
                } else {
                    // Babylon rendering reuses the Three geometry names
                    // only as comments; emit MeshBuilder equivalents.
                    let create = match *prim {
                        Primitive::Box { size } => format!(
                            "BABYLON.MeshBuilder.CreateBox(\"{}\", {{width: {}, height: {}, depth: {}}}, scene)",
                            node.name, size[0], size[1], size[2]
                        ),
                        Primitive::Sphere { radius, width_seg, .. } => format!(
                            "BABYLON.MeshBuilder.CreateSphere(\"{}\", {{diameter: {}, segments: {width_seg}}}, scene)",
                            node.name,
                            radius * 2.0
                        ),
                        Primitive::Cylinder { radius_top, radius_bottom, height, seg } => format!(
                            "BABYLON.MeshBuilder.CreateCylinder(\"{}\", {{height: {height}, diameterTop: {}, diameterBottom: {}, tessellation: {seg}}}, scene)",
                            node.name,
                            radius_top * 2.0,
                            radius_bottom * 2.0
                        ),
                        Primitive::Cone { radius, height, seg } => format!(
                            "BABYLON.MeshBuilder.CreateCylinder(\"{}\", {{height: {height}, diameterTop: 0, diameterBottom: {}, tessellation: {seg}}}, scene)",
                            node.name,
                            radius * 2.0
                        ),
                        Primitive::Torus { radius, tube, tubular_seg, .. } => format!(
                            "BABYLON.MeshBuilder.CreateTorus(\"{}\", {{diameter: {}, thickness: {}, tessellation: {tubular_seg}}}, scene)",
                            node.name,
                            radius * 2.0,
                            tube * 2.0
                        ),
                        Primitive::Plane { size } => format!(
                            "BABYLON.MeshBuilder.CreateGround(\"{}\", {{width: {}, height: {}}}, scene)",
                            node.name, size[0], size[1]
                        ),
                        Primitive::Capsule { radius, height, seg } => format!(
                            "BABYLON.MeshBuilder.CreateCapsule(\"{}\", {{radius: {radius}, height: {}, tessellation: {seg}}}, scene)",
                            node.name,
                            height + radius * 2.0
                        ),
                    };
                    out.push_str(&format!(
                        "const mesh{i} = {create};\nconst mat{i} = new BABYLON.StandardMaterial(\"mat{i}\", scene);\nmat{i}.diffuseColor = new BABYLON.Color3({}, {}, {});\nmesh{i}.material = mat{i};\nmesh{i}.position = new BABYLON.Vector3({}, {}, {});\nmesh{i}.rotation = new BABYLON.Vector3({}, {}, {});\n",
                        m.color[0], m.color[1], m.color[2],
                        node.transform.position[0], node.transform.position[1], node.transform.position[2],
                        rot[0], rot[1], rot[2],
                    ));
                }
            }
            out
        }
        SceneLanguage::OpenScad => {
            // Source space is Z-up: (x, y, z)_yup -> (x, -z, y)_zup.
            let mut out = String::from("$fn = 32;\n");
            for node in &scene.nodes {
                let NodeKind::Primitive(prim) = &node.kind else { continue };
                let m = mat_of(node);
                let p = node.transform.position;
                let body = match *prim {
                    Primitive::Box { size } => format!(
                        "cube([{}, {}, {}], center=true);",
                        size[0], size[2], size[1]
                    ),
                    Primitive::Sphere { radius, width_seg, .. } => {
                        format!("sphere(r={radius}, $fn={width_seg});")
                    }
                    Primitive::Cylinder { radius_top, radius_bottom, height, seg } => format!(
                        "cylinder(h={height}, r1={radius_bottom}, r2={radius_top}, center=true, $fn={seg});"
                    ),
                    Primitive::Cone { radius, height, seg } => format!(
                        "cylinder(h={height}, r1={radius}, r2=0, center=true, $fn={seg});"
                    ),
                    Primitive::Torus { radius, tube, .. } => {
                        format!("sphere(r={}, $fn=24);", radius + tube)
                    }
                    Primitive::Plane { size } => format!(
                        "cube([{}, {}, 0.02], center=true);",
                        size[0], size[1]
                    ),
                    Primitive::Capsule { radius, height, seg } => format!(
                        "cylinder(h={}, r={radius}, center=true, $fn={seg});",
                        height + radius * 2.0
                    ),
                };
                out.push_str(&format!(
                    "color([{}, {}, {}]) translate([{}, {}, {}]) {body}\n",
                    m.color[0], m.color[1], m.color[2], p[0], -p[2], p[1]
                ));
            }
            out
        }
        SceneLanguage::CadQuery => {
            let mut out = String::from("import cadquery as cq\nresult = None\n");
            for node in &scene.nodes {
                let NodeKind::Primitive(prim) = &node.kind else { continue };
                let p = node.transform.position;
                let call = match *prim {
                    Primitive::Box { size } => {
                        format!(".box({}, {}, {})", size[0], size[2], size[1])
                    }
                    Primitive::Sphere { radius, .. } => format!(".sphere({radius})"),
                    Primitive::Cylinder { radius_bottom, height, .. } => {
                        format!(".cylinder({height}, {radius_bottom})")
                    }
                    Primitive::Cone { radius, height, .. } => {
                        format!(".cone({radius}, {height})")
                    }
                    Primitive::Torus { radius, tube, .. } => {
                        format!(".sphere({})", radius + tube)
                    }
                    Primitive::Plane { size } => {
                        format!(".box({}, {}, 0.02)", size[0], size[1])
                    }
                    Primitive::Capsule { radius, height, .. } => {
                        format!(".cylinder({}, {radius})", height + radius * 2.0)
                    }
                };
                out.push_str(&format!(
                    "part = cq.Workplane(\"XY\"){call}.translate(({}, {}, {}))\nresult = part if result is None else result.union(part)\n",
                    p[0], -p[2], p[1]
                ));
            }
            out
        }
        SceneLanguage::BlenderPython => {
            let mut out = String::from("import bpy\n");
            for (i, node) in scene.nodes.iter().enumerate() {
                let NodeKind::Primitive(prim) = &node.kind else { continue };
                let m = mat_of(node);
                let p = node.transform.position;
                let loc = format!("location=({}, {}, {})", p[0], -p[2], p[1]);
                let call = match *prim {
                    Primitive::Box { size } => format!(
                        "bpy.ops.mesh.primitive_cube_add(size=1.0, {loc})\nbpy.context.object.scale = ({}, {}, {})",
                        size[0] / 2.0, size[2] / 2.0, size[1] / 2.0
                    ),
                    Primitive::Sphere { radius, width_seg, height_seg } => format!(
                        "bpy.ops.mesh.primitive_uv_sphere_add(radius={radius}, segments={width_seg}, ring_count={height_seg}, {loc})"
                    ),
                    Primitive::Cylinder { radius_bottom, height, seg, .. } => format!(
                        "bpy.ops.mesh.primitive_cylinder_add(radius={radius_bottom}, depth={height}, vertices={seg}, {loc})"
                    ),
                    Primitive::Cone { radius, height, seg } => format!(
                        "bpy.ops.mesh.primitive_cone_add(radius1={radius}, radius2=0.0, depth={height}, vertices={seg}, {loc})"
                    ),
                    Primitive::Torus { radius, tube, radial_seg, tubular_seg } => format!(
                        "bpy.ops.mesh.primitive_torus_add(major_radius={radius}, minor_radius={tube}, major_segments={tubular_seg}, minor_segments={radial_seg}, {loc})"
                    ),
                    Primitive::Plane { size } => format!(
                        "bpy.ops.mesh.primitive_plane_add(size=1.0, {loc})\nbpy.context.object.scale = ({}, {}, 1.0)",
                        size[0] / 2.0, size[1] / 2.0
                    ),
                    Primitive::Capsule { radius, height, seg } => format!(
                        "bpy.ops.mesh.primitive_cylinder_add(radius={radius}, depth={}, vertices={seg}, {loc})",
                        height + radius * 2.0
                    ),
                };
                out.push_str(&format!(
                    "{call}\nbpy.context.object.name = \"{}\"\nmat{i} = bpy.data.materials.new(name=\"mat{i}\")\nmat{i}.diffuse_color = ({}, {}, {}, 1.0)\nbpy.context.object.data.materials.append(mat{i})\n",
                    node.name, m.color[0], m.color[1], m.color[2]
                ));
            }
            out
        }
        SceneLanguage::SparkLua => {
            let mut out = String::new();
            for node in &scene.nodes {
                let NodeKind::Primitive(prim) = &node.kind else { continue };
                let m = mat_of(node);
                let (kind, dims) = match *prim {
                    Primitive::Box { size } => (
                        "box",
                        format!("size={{{}, {}, {}}}", size[0], size[1], size[2]),
                    ),
                    Primitive::Sphere { radius, width_seg, .. } => (
                        "sphere",
                        format!("radius={radius}, segments={width_seg}"),
                    ),
                    Primitive::Cylinder { radius_bottom, height, seg, .. } => (
                        "cylinder",
                        format!("radius={radius_bottom}, height={height}, segments={seg}"),
                    ),
                    Primitive::Cone { radius, height, seg } => (
                        "cone",
                        format!("radius={radius}, height={height}, segments={seg}"),
                    ),
                    Primitive::Torus { radius, tube, tubular_seg, .. } => (
                        "torus",
                        format!("radius={radius}, tube={tube}, segments={tubular_seg}"),
                    ),
                    Primitive::Plane { size } => (
                        "plane",
                        format!("size={{{}, 0, {}}}", size[0], size[1]),
                    ),
                    Primitive::Capsule { radius, height, seg } => (
                        "capsule",
                        format!("radius={radius}, height={height}, segments={seg}"),
                    ),
                };
                out.push_str(&format!(
                    "spark.{kind}{{name=\"{}\", {dims}, position={{{}, {}, {}}}, rotation={{{}, {}, {}}}, color=\"{}\", roughness={}, metallic={}}}\n",
                    node.name,
                    node.transform.position[0], node.transform.position[1], node.transform.position[2],
                    node.transform.rotation_deg[0], node.transform.rotation_deg[1], node.transform.rotation_deg[2],
                    color_hex(m.color), m.roughness, m.metallic
                ));
            }
            out
        }
        SceneLanguage::SparkBasic => {
            let mut out = String::new();
            for node in &scene.nodes {
                let NodeKind::Primitive(prim) = &node.kind else { continue };
                let m = mat_of(node);
                let (kind, dims) = match *prim {
                    Primitive::Box { size } => {
                        ("BOX", format!("{} {} {}", size[0], size[1], size[2]))
                    }
                    Primitive::Sphere { radius, .. } => ("SPHERE", format!("{radius}")),
                    Primitive::Cylinder { radius_bottom, height, .. } => {
                        ("CYLINDER", format!("{radius_bottom} {height}"))
                    }
                    Primitive::Cone { radius, height, .. } => {
                        ("CONE", format!("{radius} {height}"))
                    }
                    Primitive::Torus { radius, tube, .. } => {
                        ("TORUS", format!("{radius} {tube}"))
                    }
                    Primitive::Plane { size } => {
                        ("PLANE", format!("{} {}", size[0], size[1]))
                    }
                    Primitive::Capsule { radius, height, .. } => {
                        ("CAPSULE", format!("{radius} {height}"))
                    }
                };
                out.push_str(&format!(
                    "{kind} {} {dims} AT {} {} {} ROT {} {} {} COLOR {}\n",
                    node.name,
                    node.transform.position[0], node.transform.position[1], node.transform.position[2],
                    node.transform.rotation_deg[0], node.transform.rotation_deg[1], node.transform.rotation_deg[2],
                    color_hex(m.color)
                ));
            }
            out
        }
        SceneLanguage::Gltf => {
            // Build then export GLB and re-embed as glTF JSON + data URI.
            match build_scene(scene, MAX_FACE_BUDGET, false)
                .and_then(|built| export_glb(&built, &json!({"generator": "code-in-3d"})))
                .and_then(|glb| {
                    // Extract JSON + BIN chunks and repackage.
                    let json_len =
                        u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
                    let mut gltf: Value = serde_json::from_slice(&glb[20..20 + json_len])
                        .map_err(|e| e.to_string())?;
                    let bin_start = 20 + json_len + 8;
                    let bin = &glb[bin_start..];
                    gltf["buffers"] = json!([{
                        "uri": format!(
                            "data:application/octet-stream;base64,{}",
                            base64_encode(bin)
                        ),
                        "byteLength": bin.len(),
                    }]);
                    serde_json::to_string_pretty(&gltf).map_err(|e| e.to_string())
                }) {
                Ok(text) => text,
                Err(e) => format!("{{\"error\": {e:?}}}"),
            }
        }
    }
}

/// Tier 1 Pseudo-AI provider: composes a template scene and renders
/// it in the requested language. The request is recovered from the
/// prompt's `REQUEST:` marker (repair prompts keep it too).
pub struct PseudoSceneProvider {
    pub language: SceneLanguage,
}
impl SceneCodeProvider for PseudoSceneProvider {
    fn kind(&self) -> ProviderKind3d {
        ProviderKind3d::Pseudo
    }
    fn provider_name(&self) -> &str {
        "pseudo-ai"
    }
    fn model_name(&self) -> &str {
        "pseudo-ai-template-composer"
    }
    fn write_code(&self, prompt: &str) -> Result<String, String> {
        let request = prompt
            .rsplit("REQUEST:")
            .next()
            .unwrap_or(prompt)
            .trim()
            .lines()
            .next()
            .unwrap_or("")
            .trim();
        let scene = pseudo_compose(request);
        Ok(render_scene_code(&scene, self.language))
    }
}

// ---------------------------------------------------------------------------
// Generate with repair loop + result packaging
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub prompt: String,
    pub language: SceneLanguage,
    pub face_budget: usize,
    pub repair_rounds: usize,
    pub name: Option<String>,
    pub timeout: Duration,
}
impl Default for GenerateRequest {
    fn default() -> Self {
        GenerateRequest {
            prompt: String::new(),
            language: SceneLanguage::KeimScene,
            face_budget: DEFAULT_FACE_BUDGET,
            repair_rounds: 2,
            name: None,
            timeout: Duration::from_secs(180),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerateOutcome {
    pub built: BuiltScene,
    pub code: String,
    pub attempts: Vec<Value>,
    pub provenance: Value,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn provenance_value(
    provider_kind: ProviderKind3d,
    provider_name: &str,
    model_name: &str,
    language: SceneLanguage,
    prompt: &str,
    code: &str,
) -> Value {
    json!({
        "generator": "Synthexis KeimKern Studio code-in-3D",
        "method": "model-written scene code, deterministic Rust sandbox interpreter, validated mesh export",
        "provider_kind": provider_kind.id(),
        "provider": provider_name,
        "model": model_name,
        "language": language.id(),
        "prompt_sha256": crate::update_channel::sha256_hex(prompt.as_bytes()),
        "code_sha256": crate::update_channel::sha256_hex(code.as_bytes()),
        "created_unix_ms": now_ms(),
        "fal_used": false,
        "credits": format!(
            "Scene code by {model_name} via {provider_name} ({}); executed, \
             validated and exported by Synthexis KeimKern Studio code-in-3D. \
             fal.ai was not used and is not required.",
            provider_kind.id()
        ),
        "rights_note": "Check the selected provider/model terms for rights in generated code and output; KeimKern claims no rights in your asset.",
    })
}

/// Ask a provider for scene code, execute it, and on failure feed the
/// sandbox error back for up to `repair_rounds` extra attempts.
pub fn generate_with_repair(
    provider: &dyn SceneCodeProvider,
    request: &GenerateRequest,
) -> Result<GenerateOutcome, String> {
    if request.prompt.trim().is_empty() {
        return Err("code3d generate requires a non-empty prompt".to_string());
    }
    if request.prompt.chars().count() > MAX_PROMPT_CHARS {
        return Err(format!("prompt exceeds {MAX_PROMPT_CHARS} characters"));
    }
    let rounds = request.repair_rounds.min(MAX_REPAIR_ROUNDS);
    let deadline = Instant::now() + request.timeout;
    let mut attempts: Vec<Value> = Vec::new();
    let mut prompt = build_prompt(&request.prompt, request.language, request.face_budget);
    let mut last_error = String::new();
    for round in 0..=rounds {
        if Instant::now() > deadline {
            return Err(format!(
                "code3d generation timed out after {:?} (last error: {last_error})",
                request.timeout
            ));
        }
        let raw = provider.write_code(&prompt).map_err(|e| {
            format!(
                "provider {} ({}) failed to write scene code: {e}",
                provider.provider_name(),
                provider.kind().id()
            )
        })?;
        let code = extract_code(&raw, request.language);
        let options = ExecuteOptions {
            face_budget: request.face_budget,
            name: request.name.clone(),
        };
        match execute_code(&code, request.language, &options) {
            Ok(built) => {
                attempts.push(json!({
                    "round": round,
                    "ok": true,
                    "code_chars": code.chars().count(),
                    "code_sha256": crate::update_channel::sha256_hex(code.as_bytes()),
                }));
                let provenance = provenance_value(
                    provider.kind(),
                    provider.provider_name(),
                    provider.model_name(),
                    request.language,
                    &request.prompt,
                    &code,
                );
                return Ok(GenerateOutcome { built, code, attempts, provenance });
            }
            Err(error) => {
                attempts.push(json!({
                    "round": round,
                    "ok": false,
                    "error": error,
                    "code_chars": code.chars().count(),
                    "code_sha256": crate::update_channel::sha256_hex(code.as_bytes()),
                }));
                last_error = error.clone();
                if round == rounds {
                    break;
                }
                prompt = repair_prompt(
                    &request.prompt,
                    request.language,
                    request.face_budget,
                    &code,
                    &error,
                );
            }
        }
    }
    Err(format!(
        "scene code did not validate after {} attempt(s); last sandbox error: {last_error}",
        rounds + 1
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    Glb,
    Obj,
    Stl,
}
impl ExportFormat {
    pub fn id(self) -> &'static str {
        match self {
            ExportFormat::Glb => "glb",
            ExportFormat::Obj => "obj",
            ExportFormat::Stl => "stl",
        }
    }
    pub fn parse_list(args: &Value) -> Result<Vec<ExportFormat>, String> {
        match args.get("formats").or_else(|| args.get("format")) {
            None | Some(Value::Null) => Ok(vec![ExportFormat::Glb]),
            Some(Value::String(s)) => Ok(vec![Self::parse_one(s)?]),
            Some(Value::Array(list)) => {
                let mut out = Vec::new();
                for item in list {
                    let s = item.as_str().ok_or("formats entries must be strings")?;
                    let f = Self::parse_one(s)?;
                    if !out.contains(&f) {
                        out.push(f);
                    }
                }
                if out.is_empty() {
                    return Err("formats must not be empty".to_string());
                }
                Ok(out)
            }
            _ => Err("formats must be a string or array of strings".to_string()),
        }
    }
    fn parse_one(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "glb" => Ok(ExportFormat::Glb),
            "obj" => Ok(ExportFormat::Obj),
            "stl" => Ok(ExportFormat::Stl),
            other => Err(format!(
                "unknown export format {other:?}; expected glb, obj, or stl"
            )),
        }
    }
}

/// Package a built scene as the JSON result shared by API/tool/GUI.
pub fn result_value(
    built: &BuiltScene,
    language: SceneLanguage,
    code: Option<&str>,
    provenance: &Value,
    formats: &[ExportFormat],
    attempts: Option<&[Value]>,
) -> Result<Value, String> {
    let base = sanitize_name(&built.name, "scene");
    let mut exports = serde_json::Map::new();
    for format in formats {
        match format {
            ExportFormat::Glb => {
                let bytes = export_glb(built, provenance)?;
                exports.insert(
                    "glb".to_string(),
                    json!({
                        "filename": format!("{base}.glb"),
                        "mime": "model/gltf-binary",
                        "bytes": bytes.len(),
                        "sha256": crate::update_channel::sha256_hex(&bytes),
                        "base64": base64_encode(&bytes),
                    }),
                );
            }
            ExportFormat::Obj => {
                let (obj, mtl) = export_obj(built, provenance);
                if obj.len() + mtl.len() > MAX_EXPORT_BYTES {
                    return Err("OBJ export exceeds size cap".to_string());
                }
                exports.insert(
                    "obj".to_string(),
                    json!({
                        "filename": format!("{base}.obj"),
                        "mime": "text/plain",
                        "bytes": obj.len(),
                        "sha256": crate::update_channel::sha256_hex(obj.as_bytes()),
                        "text": obj,
                        "mtl_filename": format!("{base}.mtl"),
                        "mtl_text": mtl,
                    }),
                );
            }
            ExportFormat::Stl => {
                let bytes = export_stl_binary(built)?;
                exports.insert(
                    "stl".to_string(),
                    json!({
                        "filename": format!("{base}.stl"),
                        "mime": "model/stl",
                        "bytes": bytes.len(),
                        "sha256": crate::update_channel::sha256_hex(&bytes),
                        "base64": base64_encode(&bytes),
                    }),
                );
            }
        }
    }
    Ok(json!({
        "name": built.name,
        "language": language.id(),
        "code": code,
        "code_filename": format!("{base}.{}", language.file_extension()),
        "stats": built.stats,
        "validation": built.validation,
        "preview": built.preview,
        "exports": exports,
        "provenance": provenance,
        "credits": provenance.get("credits").cloned().unwrap_or(Value::Null),
        "attempts": attempts.map(|a| json!(a)),
        "fal_used": false,
        "quality_note": "Code-in-3D primitive composition: clean topology, exact dimensions, editable; not a diffusion image-to-3D reconstruction (see docs/code-in-3d.md).",
    }))
}

/// Write exports + scene code + provenance.json into a directory.
/// Caller must have confirm-gated this; refuses overwrite unless
/// `replace` is true. Filenames are sanitized (no traversal).
pub fn write_exports(
    result: &Value,
    dir: &std::path::Path,
    replace: bool,
) -> Result<Vec<String>, String> {
    if !dir.is_absolute() {
        return Err("output_dir must be an absolute path".to_string());
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("output_dir: {e}"))?;
    let mut written: Vec<String> = Vec::new();
    if let Some(code) = result["code"].as_str() {
        let filename = result["code_filename"].as_str().unwrap_or("scene.txt");
        let path = dir.join(filename.replace(['/', '\\'], "-"));
        if path.exists() && !replace {
            return Err(format!(
                "{} already exists; pass replace=true to overwrite",
                path.display()
            ));
        }
        crate::atomic_file::write_atomic(&path, code.as_bytes())
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        written.push(path.display().to_string());
    }
    let mut write_one = |filename: &str, bytes: &[u8]| -> Result<(), String> {
        let base = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
        let (stem_raw, ext) = match base.rsplit_once('.') {
            Some((stem, ext))
                if !stem.is_empty()
                    && ext.chars().all(|c| c.is_ascii_alphanumeric())
                    && ext.len() <= 12 =>
            {
                (stem, ext)
            }
            _ => (base, "bin"),
        };
        let stem = sanitize_name(stem_raw, "scene");
        let path = dir.join(format!("{stem}.{ext}"));
        if path.exists() && !replace {
            return Err(format!(
                "{} already exists; pass replace=true to overwrite",
                path.display()
            ));
        }
        crate::atomic_file::write_atomic(&path, bytes)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        written.push(path.display().to_string());
        Ok(())
    };
    if let Some(exports) = result["exports"].as_object() {
        for (_format, export) in exports {
            let filename = export["filename"].as_str().unwrap_or("scene.bin");
            if let Some(b64) = export["base64"].as_str() {
                let bytes = crate::core_multimodal::base64_decode(b64)?;
                write_one(filename, &bytes)?;
            } else if let Some(text) = export["text"].as_str() {
                write_one(filename, text.as_bytes())?;
                if let (Some(mtl_name), Some(mtl)) = (
                    export["mtl_filename"].as_str(),
                    export["mtl_text"].as_str(),
                ) {
                    write_one(mtl_name, mtl.as_bytes())?;
                }
            }
        }
    }
    let provenance = serde_json::to_string_pretty(&json!({
        "provenance": result["provenance"],
        "stats": result["stats"],
        "validation": result["validation"],
        "preview": result["preview"],
    }))
    .unwrap_or_default();
    write_one("provenance.json", provenance.as_bytes())?;
    Ok(written)
}

// ---------------------------------------------------------------------------
// Optional allowlisted external-tool adapters (OpenSCAD / Blender)
// ---------------------------------------------------------------------------

pub const EXTERNAL_TOOLS: &[&str] = &["openscad", "blender"];

pub fn discover_external(tool: &str) -> Option<std::path::PathBuf> {
    if cfg!(target_os = "android") {
        return None;
    }
    let (env_var, binary) = match tool {
        "openscad" => ("KEIMKERN_CODE3D_OPENSCAD_BIN", "openscad"),
        "blender" => ("KEIMKERN_CODE3D_BLENDER_BIN", "blender"),
        _ => return None,
    };
    if let Ok(path) = std::env::var(env_var) {
        let path = std::path::PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
        return None; // explicitly configured but missing: fail closed
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{binary}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

pub fn external_status() -> Value {
    json!({
        "tools": EXTERNAL_TOOLS.iter().map(|tool| {
            let found = discover_external(tool);
            json!({
                "tool": tool,
                "installed": found.is_some(),
                "path": found.map(|p| p.display().to_string()),
                "env_var": if *tool == "openscad" {
                    "KEIMKERN_CODE3D_OPENSCAD_BIN"
                } else {
                    "KEIMKERN_CODE3D_BLENDER_BIN"
                },
                "requires": "external_tool + confirm=true + confirm_external=true; allowlisted argv, temp-dir confined, timeout/output capped; never auto-run",
                "purpose": if *tool == "openscad" {
                    "full OpenSCAD incl. CSG difference/intersection -> STL"
                } else {
                    "full Blender Python (scanned subset + KeimKern GLB export) -> GLB"
                },
            })
        }).collect::<Vec<_>>(),
        "android": "external adapters unavailable on Android; the Rust interpreters work everywhere",
    })
}

/// Run an allowlisted external tool on already-scanned code.
/// The caller must have explicit confirm; this function re-checks
/// tool/language pairing and confines everything to a temp dir.
pub fn run_external(
    tool: &str,
    code: &str,
    language: SceneLanguage,
    face_budget: usize,
    timeout: Duration,
) -> Result<BuiltScene, String> {
    if cfg!(target_os = "android") {
        return Err("external code3d adapters are unavailable on Android".to_string());
    }
    let extracted = extract_code(code, language);
    scan_code(&extracted, language)?;
    let (input_name, output_name) = match (tool, language) {
        ("openscad", SceneLanguage::OpenScad) => ("scene.scad", "scene.stl"),
        ("blender", SceneLanguage::BlenderPython) => ("scene.py", "scene.glb"),
        _ => {
            return Err(format!(
                "external_tool {tool:?} does not match language {}; expected \
                 openscad+openscad or blender+blender-python",
                language.id()
            ))
        }
    };
    let binary = discover_external(tool).ok_or_else(|| {
        format!(
            "external tool {tool} not found (install it or set its \
             KEIMKERN_CODE3D_*_BIN env var); the Rust subset interpreter \
             needs no external tool"
        )
    })?;
    let timeout = timeout.clamp(Duration::from_secs(1), Duration::from_secs(300));
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "keimkern-code3d-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).map_err(|e| format!("temp dir: {e}"))?;
    let cleanup = |dir: &std::path::Path| {
        let _ = std::fs::remove_dir_all(dir);
    };
    let input_path = dir.join(input_name);
    let output_path = dir.join(output_name);
    let script = if tool == "blender" {
        format!(
            "{extracted}\nimport bpy as _keim_bpy\n_keim_bpy.ops.export_scene.gltf(filepath={:?}, export_format='GLB')\n",
            output_path.display().to_string()
        )
    } else {
        extracted.clone()
    };
    if let Err(e) = std::fs::write(&input_path, script.as_bytes()) {
        cleanup(&dir);
        return Err(format!("write external input: {e}"));
    }
    let argv: Vec<String> = if tool == "openscad" {
        vec![
            "-o".to_string(),
            output_path.display().to_string(),
            input_path.display().to_string(),
        ]
    } else {
        vec![
            "--background".to_string(),
            "--factory-startup".to_string(),
            "--python".to_string(),
            input_path.display().to_string(),
        ]
    };
    let stdout_path = dir.join("stdout.log");
    let stderr_path = dir.join("stderr.log");
    let stdout_file = std::fs::File::create(&stdout_path)
        .map_err(|e| format!("external stdout: {e}"))?;
    let stderr_file = std::fs::File::create(&stderr_path)
        .map_err(|e| format!("external stderr: {e}"))?;
    let mut command = std::process::Command::new(&binary);
    command
        .args(&argv)
        .current_dir(&dir)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &dir)
        .env("TMPDIR", &dir)
        .stdin(std::process::Stdio::null())
        .stdout(stdout_file)
        .stderr(stderr_file);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            cleanup(&dir);
            return Err(format!("could not start {}: {e}", binary.display()));
        }
    };
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() > deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    cleanup(&dir);
                    return Err(format!(
                        "external tool {tool} timed out after {timeout:?} and was killed"
                    ));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                cleanup(&dir);
                return Err(format!("external tool {tool} wait: {e}"));
            }
        }
    };
    let log_excerpt = |path: &std::path::Path| -> String {
        let bytes = std::fs::read(path).unwrap_or_default();
        let capped = &bytes[..bytes.len().min(64 * 1024)];
        String::from_utf8_lossy(capped).chars().take(2000).collect()
    };
    if !status.success() {
        let excerpt = log_excerpt(&stderr_path);
        cleanup(&dir);
        return Err(format!(
            "external tool {tool} exited with {status}: {excerpt}"
        ));
    }
    let output_meta = match std::fs::metadata(&output_path) {
        Ok(m) => m,
        Err(e) => {
            let excerpt = log_excerpt(&stderr_path);
            cleanup(&dir);
            return Err(format!(
                "external tool {tool} produced no output ({e}): {excerpt}"
            ));
        }
    };
    if output_meta.len() as usize > MAX_EXPORT_BYTES {
        cleanup(&dir);
        return Err(format!("external tool {tool} output exceeds size cap"));
    }
    let bytes = std::fs::read(&output_path).map_err(|e| format!("read external output: {e}"))?;
    cleanup(&dir);
    let scene = if tool == "openscad" {
        parse_stl(&bytes, "openscad-scene")?
    } else {
        parse_glb(&bytes)?
    };
    // External output is Y-up for Blender GLB; OpenSCAD STL is Z-up.
    build_scene(&scene, face_budget, tool == "openscad")
}

// ---------------------------------------------------------------------------
// Status / tool definition / action dispatch
// ---------------------------------------------------------------------------

pub const ACTIONS: &[&str] = &[
    "status",
    "languages",
    "providers",
    "prompt",
    "execute",
    "validate",
    "generate",
    "external_status",
];

pub fn status_value(availability: &ProviderAvailability) -> Value {
    let auto = select_provider(ProviderKind3d::Auto, availability)
        .map(|p| p.id())
        .unwrap_or("pseudo");
    json!({
        "method": "code-in-3D: model writes scene code, deterministic Rust sandbox interprets it, validated GLB/OBJ/STL export",
        "default_provider": auto,
        "default_language": "keim-scene",
        "fal": {
            "required": false,
            "default": false,
            "status": "optional legacy only; explicit provider=fal-legacy reports not-bundled and makes no call; code-in-3D replaces it",
        },
        "languages": SceneLanguage::ALL.iter().map(|l| l.id()).collect::<Vec<_>>(),
        "providers": [
            {"id": "auto", "note": "local GGUF > Tier 2 BYOK > Tier 2 No-Auth > OpenAI-compatible > Pseudo templates; fal never auto-selected"},
            {"id": "pseudo", "available": true, "note": "Tier 1 deterministic template composer, always available offline"},
            {"id": "local-gguf", "available": availability.gguf_available, "note": "Tier 3 local GGUF writes the code, offline/private"},
            {"id": "tier2-noauth", "available": availability.tier2_enabled && availability.tier2_noauth_available, "note": "Tier 2 no-auth OpenAI-compatible, outbound opt-in only"},
            {"id": "tier2-byok", "available": availability.tier2_enabled && availability.tier2_byok_available, "note": "Tier 2 BYOK OpenAI-compatible, outbound opt-in only, your key from env"},
            {"id": "openai-compatible", "available": availability.openai_compatible_available, "note": "any configured OpenAI-compatible endpoint (incl. local servers)"},
            {"id": "fal-legacy", "available": false, "note": "optional legacy, not bundled, not default, not required"},
        ],
        "face_budget_default": DEFAULT_FACE_BUDGET,
        "face_budget_max": MAX_FACE_BUDGET,
        "exports": ["glb", "obj", "stl"],
        "external": external_status(),
        "actions": ACTIONS,
        "quality_note": "Primitive composition with clean topology and exact dimensions; not diffusion image-to-3D (Tripo/fal) quality for organic/textured reconstruction. See docs/code-in-3d.md.",
    })
}

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "code3d",
            "description": "Code-in-3D: a model (local GGUF, Tier 1 Pseudo-AI templates, Tier 2 No-Auth/BYOK, or any OpenAI-compatible endpoint) writes scene code and KeimKern interprets it in a deterministic Rust sandbox, validates the mesh (bounds/faces/materials/manifold), and exports GLB/OBJ/STL with provenance/credits. fal.ai is optional legacy only — never required, never the default. Actions: status, languages, providers, prompt, execute (code -> mesh), validate (code -> stats), generate (prompt -> code -> mesh with repair loop), external_status. Mutating calls (generate, execute with output_dir/external_tool) require confirm=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ACTIONS },
                    "prompt": { "type": "string", "description": "generate/prompt: what to make" },
                    "code": { "type": "string", "description": "execute/validate: scene code" },
                    "language": {
                        "type": "string",
                        "enum": SceneLanguage::ALL.iter().map(|l| l.id()).collect::<Vec<_>>(),
                        "default": "keim-scene",
                    },
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "pseudo", "local-gguf", "tier2-noauth", "tier2-byok", "openai-compatible", "fal-legacy"],
                        "default": "auto",
                        "description": "generate: who writes the code; fal-legacy is explicit-only and not bundled",
                    },
                    "formats": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["glb", "obj", "stl"] },
                        "default": ["glb"],
                    },
                    "face_budget": { "type": "integer", "minimum": 12, "maximum": MAX_FACE_BUDGET },
                    "repair_rounds": { "type": "integer", "minimum": 0, "maximum": MAX_REPAIR_ROUNDS },
                    "name": { "type": "string" },
                    "include_code": { "type": "boolean", "default": true },
                    "output_dir": { "type": "string", "description": "Absolute dir to write exports+code+provenance.json (confirm=true)" },
                    "replace": { "type": "boolean" },
                    "external_tool": { "type": "string", "enum": ["openscad", "blender"], "description": "Allowlisted external adapter instead of the Rust interpreter (confirm + confirm_external)" },
                    "confirm_external": { "type": "boolean" },
                    "confirm": { "type": "boolean", "description": "Must be true for generate and for execute with output_dir/external_tool" },
                    "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 600 },
                },
                "required": ["action"],
            },
        },
    })
}

fn arg_language(args: &Value) -> Result<SceneLanguage, String> {
    SceneLanguage::parse(args.get("language").and_then(Value::as_str).unwrap_or("keim-scene"))
}
fn arg_face_budget(args: &Value) -> Result<usize, String> {
    match args.get("face_budget") {
        None | Some(Value::Null) => Ok(DEFAULT_FACE_BUDGET),
        Some(v) => {
            let n = v.as_u64().ok_or("face_budget must be an integer")? as usize;
            if !(12..=MAX_FACE_BUDGET).contains(&n) {
                return Err(format!("face_budget must be 12..={MAX_FACE_BUDGET}"));
            }
            Ok(n)
        }
    }
}
fn arg_timeout(args: &Value, default_secs: u64) -> Result<Duration, String> {
    match args.get("timeout_secs") {
        None | Some(Value::Null) => Ok(Duration::from_secs(default_secs)),
        Some(v) => {
            let n = v.as_u64().ok_or("timeout_secs must be an integer")?;
            if !(1..=600).contains(&n) {
                return Err("timeout_secs must be 1..=600".to_string());
            }
            Ok(Duration::from_secs(n))
        }
    }
}

/// Dispatch one code3d action. `resolve_provider` is supplied by the
/// host (API/GUI) so this module stays free of server state: it maps
/// a resolved provider kind + language to a live provider.
pub fn handle_action(
    action: &str,
    args: &Value,
    availability: &ProviderAvailability,
    resolve_provider: &dyn Fn(
        ProviderKind3d,
        SceneLanguage,
    ) -> Result<Box<dyn SceneCodeProvider>, String>,
) -> Result<Value, String> {
    if !args.is_object() && !args.is_null() {
        return Err("code3d arguments must be a JSON object".to_string());
    }
    let args = if args.is_null() { json!({}) } else { args.clone() };
    let result = match action {
        "status" | "providers" => Ok(status_value(availability)),
        "languages" => Ok(json!({
            "languages": SceneLanguage::ALL.iter().map(|l| json!({
                "id": l.id(),
                "file_extension": l.file_extension(),
                "z_up_source": l.z_up(),
                "prompt_spec": build_prompt("<asset>", *l, DEFAULT_FACE_BUDGET),
            })).collect::<Vec<_>>(),
            "default": "keim-scene",
        })),
        "external_status" => Ok(external_status()),
        "prompt" => {
            let prompt = args
                .get("prompt")
                .and_then(Value::as_str)
                .filter(|p| !p.trim().is_empty())
                .ok_or("code3d prompt action requires a prompt")?;
            let language = arg_language(&args)?;
            Ok(json!({
                "language": language.id(),
                "prompt": build_prompt(prompt, language, arg_face_budget(&args)?),
            }))
        }
        "execute" | "validate" => {
            let code = args
                .get("code")
                .and_then(Value::as_str)
                .filter(|c| !c.trim().is_empty())
                .ok_or("code3d execute/validate requires scene code")?
                .to_string();
            let language = arg_language(&args)?;
            let face_budget = arg_face_budget(&args)?;
            let built = if let Some(tool) = args.get("external_tool").and_then(Value::as_str) {
                if args.get("confirm_external").and_then(Value::as_bool) != Some(true) {
                    return Err(
                        "external_tool requires confirm_external=true (allowlisted \
                         external program execution)"
                            .to_string(),
                    );
                }
                run_external(tool, &code, language, face_budget, arg_timeout(&args, 60)?)?
            } else {
                execute_code(
                    &code,
                    language,
                    &ExecuteOptions {
                        face_budget,
                        name: args.get("name").and_then(Value::as_str).map(String::from),
                    },
                )?
            };
            let provenance = provenance_value(
                ProviderKind3d::Pseudo,
                "caller-supplied code",
                "caller-supplied",
                language,
                "",
                &extract_code(&code, language),
            );
            if action == "validate" {
                Ok(json!({
                    "name": built.name,
                    "language": language.id(),
                    "stats": built.stats,
                    "validation": built.validation,
                    "preview": built.preview,
                    "fal_used": false,
                }))
            } else {
                let formats = ExportFormat::parse_list(&args)?;
                let include_code =
                    args.get("include_code").and_then(Value::as_bool).unwrap_or(true);
                let mut value = result_value(
                    &built,
                    language,
                    include_code.then(|| extract_code(&code, language)).as_deref(),
                    &provenance,
                    &formats,
                    None,
                )?;
                if let Some(dir) = args.get("output_dir").and_then(Value::as_str) {
                    let written = write_exports(
                        &value,
                        std::path::Path::new(dir),
                        args.get("replace").and_then(Value::as_bool).unwrap_or(false),
                    )?;
                    value["written_files"] = json!(written);
                }
                Ok(value)
            }
        }
        "generate" => {
            let prompt = args
                .get("prompt")
                .and_then(Value::as_str)
                .filter(|p| !p.trim().is_empty())
                .ok_or("code3d generate requires a prompt")?
                .to_string();
            let language = arg_language(&args)?;
            let requested = ProviderKind3d::parse(
                args.get("provider").and_then(Value::as_str).unwrap_or("auto"),
            )?;
            let resolved = select_provider(requested, availability)?;
            let provider = resolve_provider(resolved, language)?;
            let repair_rounds = match args.get("repair_rounds") {
                None | Some(Value::Null) => 2,
                Some(v) => {
                    let n = v.as_u64().ok_or("repair_rounds must be an integer")? as usize;
                    if n > MAX_REPAIR_ROUNDS {
                        return Err(format!("repair_rounds must be 0..={MAX_REPAIR_ROUNDS}"));
                    }
                    n
                }
            };
            let outcome = generate_with_repair(
                provider.as_ref(),
                &GenerateRequest {
                    prompt,
                    language,
                    face_budget: arg_face_budget(&args)?,
                    repair_rounds,
                    name: args.get("name").and_then(Value::as_str).map(String::from),
                    timeout: arg_timeout(&args, 180)?,
                },
            )?;
            let formats = ExportFormat::parse_list(&args)?;
            let include_code =
                args.get("include_code").and_then(Value::as_bool).unwrap_or(true);
            let mut value = result_value(
                &outcome.built,
                language,
                include_code.then_some(outcome.code.as_str()),
                &outcome.provenance,
                &formats,
                Some(&outcome.attempts),
            )?;
            value["provider_kind"] = json!(resolved.id());
            value["provider_requested"] = json!(requested.id());
            if let Some(dir) = args.get("output_dir").and_then(Value::as_str) {
                let written = write_exports(
                    &value,
                    std::path::Path::new(dir),
                    args.get("replace").and_then(Value::as_bool).unwrap_or(false),
                )?;
                value["written_files"] = json!(written);
            }
            Ok(value)
        }
        other => Err(format!(
            "unknown code3d action {other:?}; expected one of {}",
            ACTIONS.join(", ")
        )),
    };
    result.map(|mut value| {
        value["action"] = json!(action);
        value["ok"] = json!(true);
        value
    })
}

/// Brief appended to a Craft Anything rebuild request when the caller
/// asks for 3D assets (`code3d: true` on rebuild_start): assets are
/// made by code-in-3D, never by a fal.ai/Tripo-style service call.
pub fn craft_brief(language: SceneLanguage) -> String {
    format!(
        "\n\n[KeimKern code-in-3D brief]\n\
         For every 3D asset this project needs, write scene code ({}) and \
         execute it through KeimKern code-in-3D (code3d tool / \
         POST /v1/orion-synthexis/code3d, provider=auto: local GGUF, Tier 2 \
         No-Auth/BYOK, OpenAI-compatible, or Pseudo-AI templates) to export \
         validated GLB/OBJ/STL with provenance. Do NOT require or default to \
         fal.ai or any hosted image-to-3D service; fal is optional legacy \
         only and must not be called unless the person explicitly asks. \
         Keep assets under the face budget, name materials, and record the \
         provenance/credits beside each exported asset.",
        language.id()
    )
}

// ---------------------------------------------------------------------------
// GUI panel
// ---------------------------------------------------------------------------

#[cfg_attr(target_os = "android", allow(dead_code))]
struct PanelState {
    prompt: String,
    code: String,
    language: String,
    provider: String,
    output_dir: String,
    message: String,
    busy: bool,
}
impl Default for PanelState {
    fn default() -> Self {
        PanelState {
            prompt: "a wooden chair".to_string(),
            code: String::new(),
            language: "keim-scene".to_string(),
            provider: "pseudo".to_string(),
            output_dir: String::new(),
            message: String::new(),
            busy: false,
        }
    }
}
#[cfg_attr(target_os = "android", allow(dead_code))]
fn panel_state() -> &'static std::sync::Mutex<PanelState> {
    static STATE: std::sync::OnceLock<std::sync::Mutex<PanelState>> =
        std::sync::OnceLock::new();
    STATE.get_or_init(|| std::sync::Mutex::new(PanelState::default()))
}

pub fn code3d_panel(ui: &mut eframe::egui::Ui) {
    use eframe::egui;
    ui.heading("Code-in-3D · model writes scene code, KeimKern exports the mesh");
    ui.small(
        "No fal.ai required or default: Pseudo-AI templates here, or local GGUF / \
         Tier 2 No-Auth/BYOK / OpenAI-compatible via the API. Scene code is \
         interpreted in a deterministic Rust sandbox (never run as arbitrary \
         JS/Python), validated, and exported as GLB/OBJ/STL with provenance.",
    );
    let Ok(mut state) = panel_state().lock() else {
        ui.label("Code-in-3D panel state unavailable.");
        return;
    };
    ui.horizontal(|ui| {
        ui.label("Language:");
        egui::ComboBox::from_id_salt("code3d-language")
            .selected_text(state.language.clone())
            .show_ui(ui, |ui| {
                for language in SceneLanguage::ALL {
                    ui.selectable_value(
                        &mut state.language,
                        language.id().to_string(),
                        language.id(),
                    );
                }
            });
        ui.label("Provider:");
        egui::ComboBox::from_id_salt("code3d-provider")
            .selected_text(state.provider.clone())
            .show_ui(ui, |ui| {
                for provider in ["pseudo", "auto", "local-gguf", "tier2-noauth", "tier2-byok", "openai-compatible"] {
                    ui.selectable_value(
                        &mut state.provider,
                        provider.to_string(),
                        provider,
                    );
                }
            });
    });
    ui.label("Prompt:");
    ui.text_edit_singleline(&mut state.prompt);
    ui.label("Output folder (absolute, optional — exports + code + provenance.json):");
    ui.text_edit_singleline(&mut state.output_dir);
    ui.horizontal(|ui| {
        if ui
            .add_enabled(!state.busy, egui::Button::new("Generate (Pseudo templates)"))
            .clicked()
        {
            // GUI generate is Pseudo-only (no server state here); the
            // API/tool path resolves GGUF/Tier 2 providers.
            let language = SceneLanguage::parse(&state.language)
                .unwrap_or(SceneLanguage::KeimScene);
            let provider = PseudoSceneProvider { language };
            match generate_with_repair(
                &provider,
                &GenerateRequest {
                    prompt: state.prompt.clone(),
                    language,
                    ..GenerateRequest::default()
                },
            ) {
                Ok(outcome) => {
                    state.code = outcome.code.clone();
                    state.message = format!(
                        "{}: {} triangles, bounds {:?}..{:?}, watertight={}, warnings={:?}",
                        outcome.built.name,
                        outcome.built.stats["triangles"],
                        outcome.built.stats["bounds_min"],
                        outcome.built.stats["bounds_max"],
                        outcome.built.validation["watertight"],
                        outcome.built.validation["warnings"],
                    );
                    if !state.output_dir.trim().is_empty() {
                        match result_value(
                            &outcome.built,
                            language,
                            Some(&outcome.code),
                            &outcome.provenance,
                            &[ExportFormat::Glb, ExportFormat::Obj, ExportFormat::Stl],
                            Some(&outcome.attempts),
                        )
                        .and_then(|value| {
                            write_exports(
                                &value,
                                std::path::Path::new(state.output_dir.trim()),
                                true,
                            )
                        }) {
                            Ok(files) => {
                                state.message =
                                    format!("{}\nWrote: {}", state.message, files.join(", "));
                            }
                            Err(e) => {
                                state.message = format!("{}\nWrite failed: {e}", state.message);
                            }
                        }
                    }
                }
                Err(e) => state.message = format!("Generate failed: {e}"),
            }
        }
        if ui.button("Execute code below").clicked() {
            let language = SceneLanguage::parse(&state.language)
                .unwrap_or(SceneLanguage::KeimScene);
            match execute_code(&state.code, language, &ExecuteOptions::default()) {
                Ok(built) => {
                    state.message = format!(
                        "{}: {} triangles, {} vertices, bounds {:?}..{:?}, watertight={}, warnings={:?}",
                        built.name,
                        built.stats["triangles"],
                        built.stats["vertices"],
                        built.stats["bounds_min"],
                        built.stats["bounds_max"],
                        built.validation["watertight"],
                        built.validation["warnings"],
                    );
                }
                Err(e) => state.message = format!("Sandbox error (repair hint): {e}"),
            }
        }
        if ui.button("Status").clicked() {
            state.message = serde_json::to_string_pretty(&status_value(
                &ProviderAvailability::default(),
            ))
            .unwrap_or_default();
        }
    });
    ui.label("Scene code:");
    ui.add(
        egui::TextEdit::multiline(&mut state.code)
            .desired_rows(10)
            .code_editor(),
    );
    if !state.message.is_empty() {
        ui.separator();
        ui.monospace(state.message.clone());
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn fake_provider(code: &str) -> ClosureProvider<impl Fn(&str) -> Result<String, String>> {
        let code = code.to_string();
        ClosureProvider {
            kind: ProviderKind3d::OpenAiCompatible,
            name: "fake-model".to_string(),
            model: "fake-1".to_string(),
            f: move |_prompt: &str| Ok(code.clone()),
        }
    }

    #[test]
    fn fake_model_threejs_code_exports_valid_glb() {
        let code = r#"
const seatGeo = new THREE.BoxGeometry(0.45, 0.05, 0.45);
const wood = new THREE.MeshStandardMaterial({color: 0x8a5a33, roughness: 0.8});
const seat = new THREE.Mesh(seatGeo, wood);
seat.position.set(0, 0.45, 0);
scene.add(seat);
const legGeo = new THREE.CylinderGeometry(0.025, 0.025, 0.45, 12);
const leg = new THREE.Mesh(legGeo, wood);
leg.position.set(0.19, 0.225, 0.19);
scene.add(leg);
"#;
        let provider = fake_provider(code);
        let outcome = generate_with_repair(
            &provider,
            &GenerateRequest {
                prompt: "a chair seat".to_string(),
                language: SceneLanguage::ThreeJs,
                ..GenerateRequest::default()
            },
        )
        .unwrap();
        assert_eq!(outcome.built.nodes.len(), 2);
        let value = result_value(
            &outcome.built,
            SceneLanguage::ThreeJs,
            Some(&outcome.code),
            &outcome.provenance,
            &[ExportFormat::Glb, ExportFormat::Obj, ExportFormat::Stl],
            Some(&outcome.attempts),
        )
        .unwrap();
        assert_eq!(value["fal_used"], json!(false));
        assert!(value["credits"].as_str().unwrap().contains("fal.ai was not used"));
        // GLB round-trips through our own parser and revalidates.
        let glb_b64 = value["exports"]["glb"]["base64"].as_str().unwrap();
        let glb = crate::core_multimodal::base64_decode(glb_b64).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        let scene = parse_glb(&glb).unwrap();
        let rebuilt = build_scene(&scene, DEFAULT_FACE_BUDGET, false).unwrap();
        assert_eq!(
            rebuilt.stats["triangles"], outcome.built.stats["triangles"],
            "GLB round-trip must preserve triangle count"
        );
        assert!(value["exports"]["obj"]["text"].as_str().unwrap().contains("usemtl"));
        assert!(value["exports"]["stl"]["bytes"].as_u64().unwrap() > 84);
        assert_eq!(value["validation"]["valid"], json!(true));
        assert!(value["preview"]["suggested_camera"]["position"].is_array());
    }

    #[test]
    fn malicious_code_rejected_every_language() {
        let cases: &[(SceneLanguage, &str)] = &[
            (SceneLanguage::ThreeJs, "fetch('https://evil.example/x'); const m = new THREE.Mesh(new THREE.BoxGeometry(1,1,1), new THREE.MeshStandardMaterial({color:0xff0000}));"),
            (SceneLanguage::ThreeJs, "const fs = require('fs');"),
            (SceneLanguage::ThreeJs, "eval('1+1');"),
            (SceneLanguage::ThreeJs, "document.body.appendChild(x);"),
            (SceneLanguage::BlenderPython, "import os\nos.system('id')"),
            (SceneLanguage::BlenderPython, "import bpy\nbpy.ops.wm.open_mainfile(filepath='/etc/passwd')"),
            (SceneLanguage::CadQuery, "import subprocess\nsubprocess.run(['id'])"),
            (SceneLanguage::OpenScad, "include <../../etc/passwd.scad>\ncube([1,1,1]);"),
            (SceneLanguage::SparkLua, "os.execute('id')\nspark.box{size={1,1,1}}"),
            (SceneLanguage::KeimScene, "{\"name\":\"x\",\"nodes\":[{\"primitive\":\"box\",\"size\":[1,1,1],\"material\":\"https://evil.example\"}]}"),
        ];
        for (language, code) in cases {
            let err = execute_code(code, *language, &ExecuteOptions::default())
                .err()
                .unwrap_or_else(|| panic!("malicious {language:?} code was accepted: {code}"));
            assert!(
                err.contains("rejected") || err.contains("unknown material"),
                "{language:?}: {err}"
            );
        }
    }

    #[test]
    fn provider_selection_auto_and_fal_never_default() {
        let none = ProviderAvailability::default();
        assert_eq!(select_provider(ProviderKind3d::Auto, &none).unwrap(), ProviderKind3d::Pseudo);
        let gguf = ProviderAvailability { gguf_available: true, ..none };
        assert_eq!(
            select_provider(ProviderKind3d::Auto, &gguf).unwrap(),
            ProviderKind3d::LocalGguf
        );
        let tier2 = ProviderAvailability {
            tier2_enabled: true,
            tier2_noauth_available: true,
            tier2_byok_available: true,
            ..none
        };
        assert_eq!(
            select_provider(ProviderKind3d::Auto, &tier2).unwrap(),
            ProviderKind3d::Tier2Byok
        );
        // Tier 2 present but outbound OFF: never auto-selected.
        let tier2_off = ProviderAvailability { tier2_enabled: false, ..tier2 };
        assert_eq!(
            select_provider(ProviderKind3d::Auto, &tier2_off).unwrap(),
            ProviderKind3d::Pseudo
        );
        assert!(select_provider(ProviderKind3d::Tier2Byok, &tier2_off).is_err());
        assert!(select_provider(ProviderKind3d::LocalGguf, &none).is_err());
        // fal: explicit only, and even then no call / not bundled.
        let err = select_provider(ProviderKind3d::FalLegacy, &gguf).unwrap_err();
        assert!(err.contains("not the default") && err.contains("No fal call was made"));
        let status = status_value(&none);
        assert_eq!(status["fal"]["required"], json!(false));
        assert_eq!(status["fal"]["default"], json!(false));
        assert_eq!(status["default_provider"], json!("pseudo"));
    }

    #[test]
    fn repair_loop_feeds_error_back() {
        let calls = Cell::new(0usize);
        let provider = ClosureProvider {
            kind: ProviderKind3d::LocalGguf,
            name: "fake-gguf".to_string(),
            model: "fake.gguf".to_string(),
            f: |prompt: &str| {
                calls.set(calls.get() + 1);
                if prompt.contains("previous attempt failed") {
                    Ok(r##"{"name":"fixed","materials":{"m":{"color":"#3366ff"}},"nodes":[{"name":"b","primitive":"box","size":[1,1,1],"position":[0,0.5,0],"material":"m"}]}"##.to_string())
                } else {
                    Ok(r#"{"name":"broken","nodes":[{"name":"b","primitive":"box","size":[1,1,1],"material":"missing"}]}"#.to_string())
                }
            },
        };
        let outcome = generate_with_repair(
            &provider,
            &GenerateRequest {
                prompt: "a blue box".to_string(),
                repair_rounds: 2,
                ..GenerateRequest::default()
            },
        )
        .unwrap();
        assert_eq!(calls.get(), 2);
        assert_eq!(outcome.attempts.len(), 2);
        assert_eq!(outcome.attempts[0]["ok"], json!(false));
        assert_eq!(outcome.attempts[1]["ok"], json!(true));
        assert_eq!(outcome.built.name, "fixed");
    }

    #[test]
    fn all_languages_execute_pseudo_composition() {
        for language in SceneLanguage::ALL {
            let provider = PseudoSceneProvider { language: *language };
            let outcome = generate_with_repair(
                &provider,
                &GenerateRequest {
                    prompt: "a wooden chair".to_string(),
                    language: *language,
                    repair_rounds: 0,
                    ..GenerateRequest::default()
                },
            )
            .unwrap_or_else(|e| panic!("{language:?} pseudo composition failed: {e}"));
            assert!(
                outcome.built.stats["triangles"].as_u64().unwrap() > 0,
                "{language:?} produced no triangles"
            );
            // Chair height ~1.03m in every language (Z-up converted).
            let max_y = outcome.built.stats["bounds_max"][1].as_f64().unwrap();
            assert!(
                (0.7..1.4).contains(&max_y),
                "{language:?} chair bounds_max.y={max_y}"
            );
        }
    }

    #[test]
    fn hand_written_subsets() {
        // OpenSCAD with translate/color/union.
        let scad = "color([0.8,0.2,0.2]) translate([0,0,0.5]) cube([1,1,1], center=true); \
                    translate([0,0,1.5]) sphere(r=0.4, $fn=24);";
        let built = execute_code(scad, SceneLanguage::OpenScad, &ExecuteOptions::default()).unwrap();
        assert_eq!(built.nodes.len(), 2);
        assert!(built.stats["bounds_max"][1].as_f64().unwrap() > 1.8);
        // CSG difference is a clear, repairable error.
        let err = execute_code(
            "difference() { cube([2,2,2], center=true); sphere(r=1); }",
            SceneLanguage::OpenScad,
            &ExecuteOptions::default(),
        )
        .unwrap_err();
        assert!(err.contains("external OpenSCAD adapter"), "{err}");

        // Babylon.
        let babylon = r#"
const box = BABYLON.MeshBuilder.CreateBox("crate", {width: 1, height: 1, depth: 1}, scene);
const mat = new BABYLON.StandardMaterial("wood", scene);
mat.diffuseColor = new BABYLON.Color3(0.5, 0.35, 0.2);
box.material = mat;
box.position = new BABYLON.Vector3(0, 0.5, 0);
"#;
        let built = execute_code(babylon, SceneLanguage::Babylon, &ExecuteOptions::default()).unwrap();
        assert_eq!(built.nodes.len(), 1);
        assert_eq!(built.nodes[0].name, "crate");

        // CadQuery.
        let cq = "import cadquery as cq\nresult = cq.Workplane(\"XY\").box(1, 1, 0.5).translate((0, 0, 0.25))";
        let built = execute_code(cq, SceneLanguage::CadQuery, &ExecuteOptions::default()).unwrap();
        assert_eq!(built.nodes.len(), 1);

        // Blender Python.
        let bpy = "import bpy\nbpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))\nbpy.context.object.name = \"crate\"\n";
        let built = execute_code(bpy, SceneLanguage::BlenderPython, &ExecuteOptions::default()).unwrap();
        assert_eq!(built.nodes[0].name, "crate");
        assert!((built.stats["bounds_max"][1].as_f64().unwrap() - 1.0).abs() < 0.01);

        // Spark Lua + Basic.
        let lua = "spark.box{name=\"seat\", size={0.45,0.05,0.45}, position={0,0.45,0}, color=\"#8a5a33\"}";
        assert_eq!(
            execute_code(lua, SceneLanguage::SparkLua, &ExecuteOptions::default()).unwrap().nodes.len(),
            1
        );
        let basic = "BOX seat 0.45 0.05 0.45 AT 0 0.45 0 COLOR #8a5a33\nSPHERE knob 0.05 AT 0 0.6 0 COLOR red";
        assert_eq!(
            execute_code(basic, SceneLanguage::SparkBasic, &ExecuteOptions::default()).unwrap().nodes.len(),
            2
        );
    }

    #[test]
    fn face_budget_and_caps_enforced() {
        let code = r#"{"name":"dense","nodes":[{"name":"s","primitive":"sphere","radius":1,"segments":256,"height_segments":256}]}"#;
        let err = execute_code(
            code,
            SceneLanguage::KeimScene,
            &ExecuteOptions { face_budget: 1000, name: None },
        )
        .unwrap_err();
        assert!(err.contains("face budget"), "{err}");
        let huge = "x".repeat(MAX_CODE_BYTES + 1);
        assert!(execute_code(&huge, SceneLanguage::ThreeJs, &ExecuteOptions::default()).is_err());
        // Non-finite / absurd dimensions rejected.
        let bad = r#"{"name":"bad","nodes":[{"name":"b","primitive":"box","size":[1e30,1,1]}]}"#;
        assert!(execute_code(bad, SceneLanguage::KeimScene, &ExecuteOptions::default()).is_err());
    }

    #[test]
    fn gltf_external_buffer_rejected_embedded_ok() {
        let external = r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}],"scenes":[{"nodes":[]}],"nodes":[]}"#;
        let err = execute_code(external, SceneLanguage::Gltf, &ExecuteOptions::default())
            .unwrap_err();
        assert!(err.contains("external buffer"), "{err}");
    }

    #[test]
    fn handle_action_generate_execute_validate() {
        let availability = ProviderAvailability::default();
        let resolver = |kind: ProviderKind3d, language: SceneLanguage| {
            assert_eq!(kind, ProviderKind3d::Pseudo);
            Ok(Box::new(PseudoSceneProvider { language }) as Box<dyn SceneCodeProvider>)
        };
        let generated = handle_action(
            "generate",
            &json!({"prompt": "a red rocket", "formats": ["glb", "stl"]}),
            &availability,
            &resolver,
        )
        .unwrap();
        assert_eq!(generated["provider_kind"], json!("pseudo"));
        assert!(generated["exports"]["glb"]["base64"].is_string());
        assert!(generated["code"].as_str().unwrap().contains("rocket") || generated["name"] == json!("rocket"));
        let code = generated["code"].as_str().unwrap().to_string();
        let validated = handle_action(
            "validate",
            &json!({"code": code}),
            &availability,
            &resolver,
        )
        .unwrap();
        assert_eq!(validated["validation"]["valid"], json!(true));
        // fal explicit selection fails loudly, no silent fallback.
        let err = handle_action(
            "generate",
            &json!({"prompt": "x", "provider": "fal-legacy"}),
            &availability,
            &resolver,
        )
        .unwrap_err();
        assert!(err.contains("fal"), "{err}");
        // External tool without confirm_external is refused before spawn.
        let err = handle_action(
            "execute",
            &json!({"code": "cube([1,1,1], center=true);", "language": "openscad", "external_tool": "openscad"}),
            &availability,
            &resolver,
        )
        .unwrap_err();
        assert!(err.contains("confirm_external"), "{err}");
    }

    #[test]
    fn write_exports_sanitizes_and_refuses_overwrite() {
        let dir = std::env::temp_dir().join(format!(
            "keimkern-code3d-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let provider = PseudoSceneProvider { language: SceneLanguage::KeimScene };
        let outcome = generate_with_repair(
            &provider,
            &GenerateRequest {
                prompt: "a table".to_string(),
                ..GenerateRequest::default()
            },
        )
        .unwrap();
        let value = result_value(
            &outcome.built,
            SceneLanguage::KeimScene,
            Some(&outcome.code),
            &outcome.provenance,
            &[ExportFormat::Glb, ExportFormat::Obj],
            None,
        )
        .unwrap();
        let written = write_exports(&value, &dir, false).unwrap();
        assert!(written.iter().any(|f| f.ends_with(".glb")));
        assert!(written.iter().any(|f| f.ends_with("provenance.json")));
        assert!(write_exports(&value, &dir, false).is_err(), "overwrite must refuse");
        assert!(write_exports(&value, &dir, true).is_ok());
        assert!(write_exports(&value, std::path::Path::new("relative/dir"), true).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
