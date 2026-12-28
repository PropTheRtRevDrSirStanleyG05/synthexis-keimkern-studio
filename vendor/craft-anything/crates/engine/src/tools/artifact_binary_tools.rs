//! Bounded, project-scoped byte patching and ELF symbol inspection.
use super::{interaction_tools::approve_in, project_workflow_tools::open_listed};
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use crate::workspace::Workspace;
use craft_anything_evidence::ToolError;
use craft_anything_platform::{process::Process, which};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    time::Duration,
};

const MAX_FILE: u64 = 32 * 1024 * 1024;
const MAX_PATCHES: usize = 256;
const MAX_PATCH_BYTES: usize = 4096;
const MAX_OUTPUT: usize = 512 * 1024;
const TOOL_MANIFEST: &str = "artifact_byte_patch_manifest";
const TOOL_APPLY: &str = "artifact_byte_patch_apply";
const TOOL_REVERSE: &str = "artifact_byte_patch_reverse";
const TOOL_SYMBOLS: &str = "artifact_elf_symbols_compare";

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ManifestParams {
    pub project: PathBuf,
    pub input: PathBuf,
    pub manifest: PathBuf,
    /// List of {offset: integer, original_hex: string, replacement_hex: string}.
    pub patches: Vec<PatchInput>,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PatchInput {
    pub offset: u64,
    pub original_hex: String,
    pub replacement_hex: String,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransformParams {
    pub project: PathBuf,
    pub input: PathBuf,
    pub manifest: PathBuf,
    pub output: PathBuf,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompareParams {
    pub project: PathBuf,
    pub before: PathBuf,
    pub after: PathBuf,
}
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format_version: u32,
    input_sha256: String,
    output_sha256: String,
    input_size: u64,
    output_size: u64,
    patches: Vec<Patch>,
}
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Patch {
    offset: u64,
    original_hex: String,
    replacement_hex: String,
}

pub fn specs() -> Vec<ToolSpec> {
    vec![
        spec(
            TOOL_MANIFEST,
            "Create reversible byte-patch manifest",
            "Create a bounded project-local manifest bound to exact source and expected output SHA-256 hashes; does not modify the source.",
            schema_of::<ManifestParams>,
            manifest_create,
            Effects::WRITES_FILESYSTEM,
        ),
        spec(
            TOOL_APPLY,
            "Apply byte-patch manifest to new output",
            "Apply only when source hash and every original byte match; create a new file without overwrite.",
            schema_of::<TransformParams>,
            apply,
            Effects::WRITES_FILESYSTEM,
        ),
        spec(
            TOOL_REVERSE,
            "Reverse byte-patch to new output",
            "Reverse only when patched input hash and every replacement byte match; create a new file without overwrite.",
            schema_of::<TransformParams>,
            reverse,
            Effects::WRITES_FILESYSTEM,
        ),
        spec(
            TOOL_SYMBOLS,
            "Compare ELF ABI/export symbols",
            "Compare normalized dynamic ELF symbols using an installed fixed-argv readelf/nm, with explicit per-invocation approval for Agent/MCP callers. This is symbol evidence, not source or pseudocode.",
            schema_of::<CompareParams>,
            compare_symbols,
            Effects::LAUNCHES_PROCESS,
        ),
    ]
}
fn spec(id: &'static str, title: &'static str, summary: &'static str, input_schema: fn() -> Value, run: crate::tool::ToolFn, effects: Effects) -> ToolSpec {
    ToolSpec { id, title, summary, beginner: summary, toolset: Toolset::Projects, effects, requires: Requires::Ghidra, input_schema, run }
}
fn ws(ctx: &Ctx<'_>, p: &Path) -> Result<Workspace, ToolError> {
    open_listed(ctx, p)
}
fn safe(root: &Path, p: &Path, output: bool) -> Result<PathBuf, ToolError> {
    if p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_))) {
        return Err(ToolError::invalid("Paths must be project-relative and may not traverse directories."));
    }
    let full = root.join(p);
    let mut cur = root.to_path_buf();
    for c in p.components() {
        if let Component::Normal(n) = c {
            cur.push(n);
            match fs::symlink_metadata(&cur) {
                Ok(m) if m.file_type().is_symlink() => return Err(ToolError::invalid("Symlinks are not accepted.")),
                Ok(m) if cur != full && !m.is_dir() => return Err(ToolError::invalid("Parent path component is not a directory.")),
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && output => {}
                Err(e) => return Err(ToolError::io(cur.display(), e)),
            }
        }
    }
    if output {
        if full.exists() {
            return Err(ToolError::invalid("Output already exists; no-overwrite is enforced."));
        }
        let parent = full.parent().ok_or_else(|| ToolError::invalid("Invalid output path."))?;
        if !parent.exists() {
            return Err(ToolError::invalid("Output parent directory must already exist."));
        }
        if !parent.canonicalize().map_err(|e| ToolError::io(parent.display(), e))?.starts_with(root) {
            return Err(ToolError::invalid("Output must remain inside the project."));
        }
    }
    Ok(full)
}
fn bytes(path: &Path) -> Result<Vec<u8>, ToolError> {
    let m = fs::symlink_metadata(path).map_err(|e| ToolError::io(path.display(), e))?;
    if !m.is_file() || m.file_type().is_symlink() || m.len() > MAX_FILE {
        return Err(ToolError::invalid("Input must be a regular, non-symlink file no larger than 32 MiB."));
    }
    let mut file = fs::File::open(path).map_err(|e| ToolError::io(path.display(), e))?;
    let mut bytes = Vec::new();
    Read::by_ref(&mut file).take(MAX_FILE + 1).read_to_end(&mut bytes).map_err(|e| ToolError::io(path.display(), e))?;
    if bytes.len() as u64 > MAX_FILE {
        return Err(ToolError::invalid("Input grew beyond the 32 MiB limit."));
    }
    Ok(bytes)
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn decode(s: &str) -> Result<Vec<u8>, ToolError> {
    if !s.is_ascii() || s.len() % 2 != 0 || s.len() > MAX_PATCH_BYTES * 2 {
        return Err(ToolError::invalid("Hex byte strings must be even length and no longer than 4096 bytes."));
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| ToolError::invalid("Invalid hex bytes."))).collect()
}
fn checked_patches(p: &[Patch]) -> Result<(), ToolError> {
    if p.is_empty() || p.len() > MAX_PATCHES {
        return Err(ToolError::invalid("Patch count must be 1–256."));
    }
    let mut ranges = Vec::new();
    for x in p {
        let a = decode(&x.original_hex)?;
        let b = decode(&x.replacement_hex)?;
        if a.is_empty() || a.len() != b.len() {
            return Err(ToolError::invalid("Each patch must replace a non-empty byte range with an equal-sized range."));
        }
        let end = x.offset.checked_add(a.len() as u64).ok_or_else(|| ToolError::invalid("Patch offset overflow."))?;
        ranges.push((x.offset, end));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(ToolError::invalid("Overlapping patches are not accepted."));
    }
    Ok(())
}
fn manifest_create(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: ManifestParams = parse_params(v)?;
    let w = ws(ctx, &p.project)?;
    let input = safe(&w.root, &p.input, false)?;
    let mp = safe(&w.root, &p.manifest, true)?;
    let src = bytes(&input)?;
    if p.patches.is_empty() || p.patches.len() > MAX_PATCHES {
        return Err(ToolError::invalid("Patch count must be 1–256."));
    }
    let ps: Vec<Patch> = p.patches.into_iter().map(|x| Patch { offset: x.offset, original_hex: x.original_hex, replacement_hex: x.replacement_hex }).collect();
    checked_patches(&ps)?;
    let mut changed = src.clone();
    for x in &ps {
        let a = decode(&x.original_hex)?;
        let start = usize::try_from(x.offset).map_err(|_| ToolError::invalid("Offset out of range."))?;
        let end = start.checked_add(a.len()).ok_or_else(|| ToolError::invalid("Offset overflow."))?;
        if end > src.len() || src[start..end] != a {
            return Err(ToolError::invalid("Patch original bytes do not match the source."));
        }
        changed[start..end].copy_from_slice(&decode(&x.replacement_hex)?);
    }
    let m = Manifest {
        format_version: 1,
        input_sha256: hash(&src),
        output_sha256: hash(&changed),
        input_size: src.len() as u64,
        output_size: changed.len() as u64,
        patches: ps,
    };
    write_new(&mp, &serde_json::to_vec_pretty(&m).map_err(|e| ToolError::internal(e.to_string()))?)?;
    Ok(ToolOutput::Value(
        json!({"created":true,"manifest":p.manifest,"input_sha256":m.input_sha256,"expected_output_sha256":m.output_sha256,"patch_count":m.patches.len()}),
    ))
}
fn write_new(p: &Path, b: &[u8]) -> Result<(), ToolError> {
    let mut f = OpenOptions::new().write(true).create_new(true).open(p).map_err(|e| ToolError::io(p.display(), e))?;
    if let Err(e) = f.write_all(b).and_then(|_| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(p);
        return Err(ToolError::io(p.display(), e));
    }
    Ok(())
}
fn transform_bytes(src: &[u8], m: &Manifest, undo: bool) -> Result<Vec<u8>, ToolError> {
    checked_patches(&m.patches)?;
    if m.format_version != 1 || m.input_size != m.output_size || src.len() as u64 != m.input_size {
        return Err(ToolError::invalid("Manifest version or exact file size mismatch."));
    }
    let expected = if undo { &m.output_sha256 } else { &m.input_sha256 };
    if &hash(src) != expected {
        return Err(ToolError::invalid("Exact input SHA-256 mismatch; refusing transformation."));
    }
    let mut out = src.to_vec();
    for x in &m.patches {
        let (from, to) = if undo { (&x.replacement_hex, &x.original_hex) } else { (&x.original_hex, &x.replacement_hex) };
        let a = decode(from)?;
        let start = usize::try_from(x.offset).map_err(|_| ToolError::invalid("Offset out of range."))?;
        let end = start.checked_add(a.len()).ok_or_else(|| ToolError::invalid("Offset overflow."))?;
        if end > out.len() || out[start..end] != a {
            return Err(ToolError::invalid("Patch bytes do not exactly match manifest; refusing transformation."));
        }
        out[start..end].copy_from_slice(&decode(to)?);
    }
    let expected_out = if undo { &m.input_sha256 } else { &m.output_sha256 };
    if &hash(&out) != expected_out {
        return Err(ToolError::invalid("Exact output SHA-256 verification failed."));
    }
    Ok(out)
}
fn transform(ctx: &mut Ctx<'_>, v: Value, undo: bool) -> Result<ToolOutput, ToolError> {
    let p: TransformParams = parse_params(v)?;
    let w = ws(ctx, &p.project)?;
    let ip = safe(&w.root, &p.input, false)?;
    let mp = safe(&w.root, &p.manifest, false)?;
    let op = safe(&w.root, &p.output, true)?;
    let src = bytes(&ip)?;
    let mb = bytes(&mp)?;
    if mb.len() > 256 * 1024 {
        return Err(ToolError::invalid("Manifest exceeds 256 KiB."));
    }
    let m: Manifest = serde_json::from_slice(&mb).map_err(|e| ToolError::invalid(format!("Invalid manifest: {e}")))?;
    let out = transform_bytes(&src, &m, undo)?;
    write_new(&op, &out)?;
    Ok(ToolOutput::Value(json!({"created":true,"output":p.output,"sha256":hash(&out),"reversed":undo})))
}
fn apply(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    transform(ctx, v, false)
}
fn reverse(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    transform(ctx, v, true)
}

fn normalize_symbol(s: &str) -> String {
    s.trim().trim_start_matches('_').to_owned()
}
/// Keep the ELF symbol version and attributes that affect dynamic-link compatibility.
/// This remains a symbol-table approximation: it cannot infer C/C++ type layouts.
fn parse_symbols(text: &str) -> std::collections::BTreeMap<String, String> {
    text.lines()
        .filter_map(|l| {
            let l = l.trim();
            if l.is_empty() || l.contains(" UND ") || l.contains(" U ") {
                return None;
            }
            let fields: Vec<_> = l.split_whitespace().collect();
            // readelf --dyn-syms --wide: Num Value Size Type Bind Vis Ndx Name.
            if fields.len() >= 8 && fields[0].trim_end_matches(':').bytes().all(|b| b.is_ascii_digit()) {
                if !matches!(fields[4], "GLOBAL" | "WEAK" | "UNIQUE") || fields[6] == "UND" || fields[5] == "HIDDEN" {
                    return None;
                }
                let name = normalize_symbol(fields[7]);
                if name.is_empty() {
                    return None;
                }
                let signature = format!("{}|{}|{}|{}|{}", fields[2], fields[3], fields[4], fields[5], fields[6]);
                return Some((name, signature));
            }
            // nm fallback: retain versioned name and symbol class, rather than stripping ABI version.
            let name = fields.last()?;
            if name.bytes().any(|b| b.is_ascii_alphabetic() || b == b'_') {
                let class = fields.get(fields.len().saturating_sub(2)).copied().unwrap_or("?");
                Some((normalize_symbol(name), format!("nm:{class}")))
            } else {
                None
            }
        })
        .collect()
}
fn compare_symbols(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: CompareParams = parse_params(v)?;
    let w = ws(ctx, &p.project)?;
    let a = safe(&w.root, &p.before, false)?;
    let b = safe(&w.root, &p.after, false)?;
    for x in [&a, &b] {
        let data = bytes(x)?;
        if !data.starts_with(b"\x7fELF") {
            return Ok(ToolOutput::Value(json!({"status":"inconclusive","reason":"Both inputs must have an ELF magic header; no symbol command executed."})));
        }
    }
    let (program, args) = if let Some(x) = which("readelf") {
        (x, vec!["--dyn-syms", "--wide"])
    } else if let Some(x) = which("nm") {
        (x, vec!["-D", "--defined-only"])
    } else {
        return Ok(ToolOutput::Value(json!({"status":"inconclusive","reason":"Neither readelf nor nm is installed; no installation attempted."})));
    };
    let approval = json!({"action":"inspect ELF dynamic symbols","executable":program,"arguments":args,"files":[a,b]});
    if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
        match approve_in(ctx, "Compare ELF symbols", &approval, &w.app_dir())? {
            Ok(()) => {}
            Err(reason) => return Ok(ToolOutput::Value(json!({"status":"inconclusive","reason":reason,"executed":false}))),
        }
    }
    let run = |file: &Path| -> Result<Option<String>, String> {
        let cancel = ctx.cancel.clone();
        let o = Process::new(&program)
            .args(&args)
            .arg(file.as_os_str())
            .cwd(w.app_dir())
            .timeout(Duration::from_secs(15))
            .stdout_cap(MAX_OUTPUT)
            .stderr_cap(32 * 1024)
            .cancel_when(move || cancel.is_cancelled())
            .label("ELF symbol inspection")
            .run()
            .map_err(|e| e.to_string())?;
        if !o.success {
            return Ok(None);
        }
        Ok(Some(String::from_utf8_lossy(&o.stdout).into_owned()))
    };
    let (Some(x), Some(y)) = (run(&a).map_err(ToolError::internal)?, run(&b).map_err(ToolError::internal)?) else {
        return Ok(ToolOutput::Value(json!({"status":"inconclusive","reason":"Symbol command failed or exceeded its bounded output."})));
    };
    let sx = parse_symbols(&x);
    let sy = parse_symbols(&y);
    let removed: Vec<_> = sx.keys().filter(|k| !sy.contains_key(*k)).cloned().collect();
    let added: Vec<_> = sy.keys().filter(|k| !sx.contains_key(*k)).cloned().collect();
    let changed: Vec<_> = sx.iter().filter_map(|(k, a)| sy.get(k).filter(|b| *b != a).map(|b| json!({"symbol":k,"before":a,"after":b}))).collect();
    let mut dedicated_abi = json!({"status":"unavailable","equivalence_proven":false});
    if let Some(abidiff) = which("abidiff") {
        let approval = json!({"action":"compare ELF ABI with abidiff","executable":abidiff,"arguments":["--no-added-syms",a,b],"files":[a,b]});
        let permitted = if matches!(ctx.caller, crate::Caller::Agent | crate::Caller::Mcp) {
            match approve_in(ctx, "Compare ELF ABI", &approval, &w.app_dir())? {
                Ok(()) => true,
                Err(reason) => {
                    dedicated_abi = json!({"status":"not_run_approval_denied","reason":reason,"equivalence_proven":false});
                    false
                }
            }
        } else {
            true
        };
        if permitted {
            let cancel = ctx.cancel.clone();
            match Process::new(&abidiff)
                .args(["--no-added-syms", a.to_string_lossy().as_ref(), b.to_string_lossy().as_ref()])
                .cwd(w.app_dir())
                .timeout(Duration::from_secs(30))
                .stdout_cap(MAX_OUTPUT)
                .stderr_cap(32 * 1024)
                .cancel_when(move || cancel.is_cancelled())
                .label("ELF ABI comparison")
                .run()
            {
                Ok(o) if o.success => {
                    dedicated_abi = json!({"status":"no_incompatibilities_reported","exit_code":o.code,"stdout":o.stdout_text(),"stderr":o.stderr_text(),"equivalence_proven":false,"scope":"abidiff report only; not semantic behavior, cryptographic provenance, or signature verification"})
                }
                Ok(o) => {
                    dedicated_abi = json!({"status":"differences_or_tool_error","exit_code":o.code,"stdout":o.stdout_text(),"stderr":o.stderr_text(),"equivalence_proven":false})
                }
                Err(e) => dedicated_abi = json!({"status":"failed_or_cancelled","reason":e.message,"equivalence_proven":false}),
            }
        }
    }
    let symbols_preserved = removed.is_empty() && changed.is_empty();
    Ok(ToolOutput::Value(
        json!({"status":"compared","tool":program,"before_count":sx.len(),"after_count":sy.len(),"removed":removed,"added":added,"changed_attributes":changed,"symbol_preservation_check":symbols_preserved,"dedicated_abi_diff":dedicated_abi,"semantic_equivalence_proven":false,"signature_validity_proven":false,"interpretation":"Dynamic symbol version and symbol-table attribute comparison is not full ABI proof. abidiff output, when available, reports ABI surface differences only and does not prove semantic behavior or cryptographic provenance. No signature verification is performed."}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn symbol_normalization() {
        assert_eq!(normalize_symbol("_thing@@GLIBC_2.2"), "thing@@GLIBC_2.2");
    }
    #[test]
    fn symbol_sets_compare() {
        let a = parse_symbols(" 1: 0 0 FUNC GLOBAL DEFAULT 1 _foo@@V1\n 2: 0 0 FUNC GLOBAL DEFAULT 1 bar");
        let b = parse_symbols(" 1: 0 0 FUNC GLOBAL DEFAULT 1 foo\n");
        assert!(a.contains_key("foo@@V1"), "symbol version remains part of the ABI surface");
        assert!(!a.contains_key("foo"));
        assert!(!a.keys().all(|k| b.contains_key(k)));
    }
    #[test]
    fn readelf_exports_exclude_local_undefined_and_hidden_symbols() {
        let syms = parse_symbols(concat!(
            " 1: 0000 4 FUNC GLOBAL DEFAULT 1 exported\n",
            " 2: 0000 4 FUNC LOCAL DEFAULT 1 local_only\n",
            " 3: 0000 0 NOTYPE GLOBAL DEFAULT UND missing\n",
            " 4: 0000 4 FUNC GLOBAL HIDDEN 1 hidden\n",
        ));
        assert!(syms.contains_key("exported"));
        assert!(!syms.contains_key("local_only"));
        assert!(!syms.contains_key("missing"));
        assert!(!syms.contains_key("hidden"));
    }
    #[test]
    fn abi_comparison_catches_false_positive_same_name_export_changes() {
        let before = parse_symbols(" 1: 0000 8 FUNC GLOBAL DEFAULT 1 api@@LIB_1\n");
        let changed_size_callconv = parse_symbols(" 1: 0000 4 OBJECT GLOBAL DEFAULT 1 api@@LIB_1\n");
        let changed_version = parse_symbols(" 1: 0000 8 FUNC GLOBAL DEFAULT 1 api@@LIB_2\n");
        assert_ne!(before.get("api@@LIB_1"), changed_size_callconv.get("api@@LIB_1"));
        assert!(!changed_version.contains_key("api@@LIB_1"));
    }
    #[test]
    fn patch_overlap_and_bounds() {
        let a = Patch { offset: 0, original_hex: "aabb".into(), replacement_hex: "0000".into() };
        let b = Patch { offset: 1, original_hex: "bb".into(), replacement_hex: "cc".into() };
        assert!(checked_patches(&[a.clone(), b]).is_err());
        let bad = Patch { offset: u64::MAX, original_hex: "aa".into(), replacement_hex: "bb".into() };
        assert!(checked_patches(&[bad]).is_err());
        assert_eq!(decode("zz").is_err(), true);
    }
    #[test]
    fn reversible_exact_fixture() {
        let src = b"abc";
        let patch = Patch { offset: 1, original_hex: "62".into(), replacement_hex: "58".into() };
        let manifest =
            Manifest { format_version: 1, input_sha256: hash(src), output_sha256: hash(b"aXc"), input_size: 3, output_size: 3, patches: vec![patch] };
        let patched = transform_bytes(src, &manifest, false).unwrap();
        assert_eq!(patched, b"aXc");
        assert_eq!(transform_bytes(&patched, &manifest, true).unwrap(), src);
        assert!(transform_bytes(b"xbc", &manifest, false).is_err());
    }
    #[test]
    fn hex_decoder_rejects_non_ascii_without_panicking() {
        assert!(decode("a€").is_err());
    }
}
