//! Deterministic firmware rehosting lab with a narrow ARMv7-A A32 instruction subset.
use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_evidence::ToolError;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

const ROOT: &str = "inbox/firmware-rehosting";
const RECORD_MAX: u64 = 512 * 1024;
const TOTAL_MAX: u64 = 32 * 1024 * 1024;
const COUNT_MAX: usize = 2048;
const MODEL_MAX: usize = 64;
const OPS_MAX: usize = 256;
const REGIONS_MAX: usize = 64;
const REGION_MAX: u64 = 1024 * 1024;
const ARTIFACT_MAX: u64 = 16 * 1024 * 1024;

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CreateModel {
    pub project: PathBuf,
    pub model_id: String,
    /// Declared architecture/model; deliberately restricted to this supported list.
    pub architecture: String,
    pub cpu_model: String,
    pub registers: Vec<Register>,
    pub memory: Vec<MemoryRegion>,
    #[serde(default)]
    pub peripherals: Vec<Peripheral>,
    /// Optional existing project-relative target artifact whose SHA-256 is recorded as provenance.
    #[serde(default)]
    pub target_artifact: Option<PathBuf>,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Register {
    pub name: String,
    pub width: u8,
    pub reset: u64,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MemoryRegion {
    pub id: String,
    pub base: u64,
    pub size: u64,
    #[serde(default)]
    pub permissions: String,
    #[serde(default)]
    pub fill: u8,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Peripheral {
    pub id: String,
    pub base: u64,
    pub size: u64,
    pub registers: Vec<PeripheralRegister>,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PeripheralRegister {
    pub name: String,
    pub offset: u64,
    pub width: u8,
    pub reset: u64,
    pub read_mask: u64,
    pub write_mask: u64,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Operate {
    pub project: PathBuf,
    pub model_id: String,
    pub interaction_id: String,
    pub operation: String,
    pub target: String,
    pub address: u64,
    pub width: u8,
    #[serde(default)]
    pub value: u64,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Inspect {
    pub project: PathBuf,
    pub model_id: String,
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepInstruction {
    pub architecture: String,
    pub pc: u32,
    pub registers: Vec<u32>,
    pub instruction: u32,
    /// Current CPSR value. Only NZCV are modified by supported flag-setting instructions.
    #[serde(default)]
    pub cpsr: u32,
}

pub const CREATE_TOOL: &str = "firmware_rehosting_model_create";
pub const OPERATE_TOOL: &str = "firmware_rehosting_interaction";
pub const SUMMARY_TOOL: &str = "firmware_rehosting_summary";
pub const REPLAY_TOOL: &str = "firmware_rehosting_replay";
pub const STEP_TOOL: &str = "firmware_instruction_step";
pub fn specs() -> Vec<ToolSpec> {
    vec![
        spec(
            CREATE_TOOL,
            "Create rehosting target model",
            "Create an immutable bounded CPU/register, memory, and peripheral bus model. Optional target artifact provenance is SHA-256 verified. This models bus/register interactions only; it does not execute guest instructions or validate a boot chain.",
            schema_of::<CreateModel>,
            create,
            Effects::WRITES_FILESYSTEM,
        ),
        spec(
            OPERATE_TOOL,
            "Record rehosting bus interaction",
            "Apply one validated CPU register, memory, or peripheral register read/write to a model's deterministic state and append a provenance-bearing immutable result record.",
            schema_of::<Operate>,
            operate,
            Effects::WRITES_FILESYSTEM,
        ),
        spec(
            SUMMARY_TOOL,
            "Summarize rehosting model",
            "Summarize an immutable model and its ordered interactions without executing guest code.",
            schema_of::<Inspect>,
            summary,
            Effects::READ_ONLY,
        ),
        spec(
            REPLAY_TOOL,
            "Replay rehosting interactions",
            "Deterministically replay a model's recorded bus/register interactions and compare calculated results/effects with saved outcomes.",
            schema_of::<Inspect>,
            replay,
            Effects::READ_ONLY,
        ),
        spec(
            STEP_TOOL,
            "Step one supported firmware instruction",
            "Step only the documented ARMv7-A A32 subset (MOV/ADD/SUB immediate and unconditional B), preserving CPSR and returning register/PC state. Unsupported encodings fail closed; this is not a complete CPU emulator.",
            schema_of::<StepInstruction>,
            step_instruction,
            Effects::READ_ONLY,
        ),
    ]
}
fn spec(id: &'static str, title: &'static str, summary: &'static str, input_schema: fn() -> Value, run: crate::tool::ToolFn, effects: Effects) -> ToolSpec {
    ToolSpec { id, title, summary, beginner: summary, toolset: Toolset::Projects, effects, requires: Requires::Ghidra, input_schema, run }
}
fn step_instruction(_ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: StepInstruction = parse_params(v)?;
    let (registers, pc, cpsr) = execute_a32(&p.architecture, p.pc, &p.registers, p.cpsr, p.instruction)?;
    Ok(ToolOutput::Value(
        json!({"architecture":"armv7-a-a32-subset","pc":pc,"registers":registers,"cpsr":cpsr,"flags_nzcv":(cpsr >> 28) & 0xf,"instruction":p.instruction,"executed":true,"complete_cpu_emulation":false}),
    ))
}
fn execute_a32(architecture: &str, pc: u32, regs: &[u32], cpsr: u32, insn: u32) -> Result<(Vec<u32>, u32, u32), ToolError> {
    if architecture != "armv7-a" || regs.len() != 16 || pc & 3 != 0 {
        return Err(fail("Only ARMv7-A A32 with 16 32-bit registers and aligned PC is supported."));
    }
    if insn >> 28 != 0xe {
        return Err(fail("Only unconditional A32 instructions are supported."));
    }
    let mut r = regs.to_vec();
    let mut next = pc.checked_add(4).ok_or_else(|| fail("PC overflow."))?;
    let mut next_cpsr = cpsr;
    if insn & 0x0e00_0000 == 0x0a00_0000 {
        if insn & (1 << 24) != 0 {
            return Err(fail("Branch-with-link is unsupported because LR state is not modeled."));
        }
        let signed_offset = (((insn & 0x00ff_ffff) << 8) as i32) >> 6;
        next = pc.wrapping_add(8).wrapping_add(signed_offset as u32);
    } else if insn & 0x0e00_0000 == 0x0200_0000 {
        let op = (insn >> 21) & 15;
        let rn = ((insn >> 16) & 15) as usize;
        let rd = ((insn >> 12) & 15) as usize;
        let rotate = ((insn >> 8) & 15) * 2;
        let immediate = (insn & 255).rotate_right(rotate);
        if !matches!(op, 13 | 4 | 2) {
            return Err(fail("Unsupported A32 immediate opcode."));
        }
        if (op != 13 && rn == 15) || rd == 15 {
            return Err(fail("Reads from or writes to PC in data-processing instructions are unsupported."));
        }
        let lhs = r[rn];
        let (value, arithmetic_carry, arithmetic_overflow) = match op {
            13 => (immediate, false, false),
            4 => {
                let wide = u64::from(lhs) + u64::from(immediate);
                let value = wide as u32;
                let overflow = (!(lhs ^ immediate) & (lhs ^ value) & 0x8000_0000) != 0;
                (value, wide > u64::from(u32::MAX), overflow)
            }
            2 => {
                let value = lhs.wrapping_sub(immediate);
                let overflow = ((lhs ^ immediate) & (lhs ^ value) & 0x8000_0000) != 0;
                (value, lhs >= immediate, overflow)
            }
            _ => unreachable!(),
        };
        r[rd] = value;
        if insn & (1 << 20) != 0 {
            let n = value >> 31;
            let z = u32::from(value == 0);
            let old_v = (cpsr >> 28) & 1;
            let shifter_carry = if rotate == 0 { (cpsr >> 29) & 1 } else { value >> 31 };
            let c = if op == 13 { shifter_carry } else { u32::from(arithmetic_carry) };
            let v = if op == 13 { old_v } else { u32::from(arithmetic_overflow) };
            let nzcv = (n << 3) | (z << 2) | (c << 1) | v;
            next_cpsr = (cpsr & 0x0fff_ffff) | (nzcv << 28);
        }
    } else {
        return Err(fail("Unsupported A32 instruction encoding."));
    }
    r[15] = next;
    Ok((r, next, next_cpsr))
}
fn fail(s: impl Into<String>) -> ToolError {
    ToolError::invalid(s)
}
fn id_ok(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
fn safe_rel(p: &Path) -> bool {
    !p.as_os_str().is_empty() && p.components().all(|c| matches!(c, Component::Normal(_)))
}
fn store_dir(root: &Path, create: bool) -> Result<PathBuf, ToolError> {
    let root = root.canonicalize().map_err(|e| ToolError::io(root.display(), e))?;
    let inbox = root.join("inbox");
    let dir = root.join(ROOT);
    for p in [&inbox, &dir] {
        match fs::symlink_metadata(p) {
            Ok(m) if m.file_type().is_dir() && !m.file_type().is_symlink() => {}
            Ok(_) => return Err(fail("Rehosting storage path must be a real project-local directory.")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !create => return Err(fail("No rehosting model exists.")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => fs::create_dir(p).map_err(|x| ToolError::io(p.display(), x))?,
            Err(e) => return Err(ToolError::io(p.display(), e)),
        }
        if !p.canonicalize().map_err(|e| ToolError::io(p.display(), e))?.starts_with(&root) {
            return Err(fail("Rehosting storage escaped project root."));
        }
    }
    Ok(dir)
}
fn artifact(root: &Path, path: &Path) -> Result<Value, ToolError> {
    if !safe_rel(path) {
        return Err(fail("Target artifact must be a safe project-relative path."));
    }
    let mut p = root.to_path_buf();
    for c in path.components() {
        p.push(c.as_os_str());
        let m = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
        if m.file_type().is_symlink() {
            return Err(fail("Symlink target artifacts are not accepted."));
        }
    }
    let m = fs::metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
    if !m.is_file() || m.len() == 0 || m.len() > ARTIFACT_MAX {
        return Err(fail("Target artifact must be a non-empty regular project file no larger than 16 MiB."));
    }
    let mut f = fs::File::open(&p).map_err(|e| ToolError::io(p.display(), e))?;
    let mut h = Sha256::new();
    let mut b = [0u8; 65536];
    loop {
        let n = f.read(&mut b).map_err(|e| ToolError::io(p.display(), e))?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(json!({"path":path,"size":m.len(),"sha256":format!("{:x}",h.finalize())}))
}
fn write_new(dir: &Path, name: &str, v: &Value) -> Result<(), ToolError> {
    let bytes = serde_json::to_vec_pretty(v).map_err(|e| fail(e.to_string()))?;
    if bytes.len() > RECORD_MAX as usize {
        return Err(fail("Record exceeds 512 KiB."));
    }
    let mut count = 0;
    let mut total = 0u64;
    for e in fs::read_dir(dir).map_err(|e| ToolError::io(dir.display(), e))? {
        let p = e.map_err(|e| ToolError::io(dir.display(), e))?.path();
        let m = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
        if !m.is_file() || m.file_type().is_symlink() || m.len() > RECORD_MAX {
            return Err(fail("Storage contains an unbounded/non-regular record."));
        }
        count += 1;
        total = total.saturating_add(m.len());
    }
    if count >= COUNT_MAX || total.saturating_add(bytes.len() as u64) > TOTAL_MAX {
        return Err(fail("Rehosting storage limit exceeded (2048 records/32 MiB)."));
    }
    let p = dir.join(name);
    let mut f = fs::OpenOptions::new().write(true).create_new(true).open(&p).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists { fail("Immutable record already exists; refusing overwrite.") } else { ToolError::io(p.display(), e) }
    })?;
    f.write_all(&bytes).and_then(|_| f.sync_all()).map_err(|e| ToolError::io(p.display(), e))
}
fn read(dir: &Path, name: &str) -> Result<Value, ToolError> {
    let p = dir.join(name);
    let m = fs::symlink_metadata(&p).map_err(|e| ToolError::io(p.display(), e))?;
    if !m.is_file() || m.file_type().is_symlink() || m.len() > RECORD_MAX {
        return Err(fail("Invalid or oversized record."));
    }
    let b = fs::read(&p).map_err(|e| ToolError::io(p.display(), e))?;
    serde_json::from_slice(&b).map_err(|e| fail(format!("Invalid record JSON: {e}")))
}
fn create(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: CreateModel = parse_params(v)?;
    if !id_ok(&p.model_id)
        || !matches!(p.architecture.as_str(), "arm" | "arm64" | "mips" | "mipsel" | "riscv32" | "riscv64" | "x86" | "x86_64")
        || p.cpu_model.is_empty()
        || p.cpu_model.len() > 80
        || p.registers.is_empty()
        || p.registers.len() > 64
        || p.memory.is_empty()
        || p.memory.len() > REGIONS_MAX
        || p.peripherals.len() > 64
    {
        return Err(fail("Invalid model ID, declared CPU, or model count exceeds bounds."));
    }
    let ws = open_listed(ctx, &p.project)?;
    let dir = store_dir(&ws.root, true)?;
    let model_count = fs::read_dir(&dir)
        .map_err(|e| ToolError::io(dir.display(), e))?
        .filter_map(Result::ok)
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.starts_with("model-") && name.ends_with(".json")
        })
        .count();
    if model_count >= MODEL_MAX {
        return Err(fail("Rehosting model limit exceeded (64 immutable models per project)."));
    }
    let mut names = std::collections::HashSet::new();
    let mut regs = Vec::new();
    for r in p.registers {
        if !id_ok(&r.name) || !names.insert(r.name.clone()) || !matches!(r.width, 8 | 16 | 32 | 64) || r.reset > mask(r.width) {
            return Err(fail("CPU registers need unique IDs, width 8/16/32/64, and in-range reset."));
        }
        regs.push(json!({"name":r.name,"width":r.width,"reset":r.reset}));
    }
    let mut ranges = Vec::new();
    let mut memories = Vec::new();
    for m in p.memory {
        if !id_ok(&m.id)
            || m.size == 0
            || m.size > REGION_MAX
            || !matches!(m.permissions.as_str(), "r" | "rw" | "rx")
            || m.base.checked_add(m.size).is_none()
            || !ranges.insert_range(m.base, m.size)
        {
            return Err(fail("Invalid, overlapping, or oversized memory region (permissions r/rw/rx)."));
        }
        memories.push(json!({"id":m.id,"base":m.base,"size":m.size,"permissions":m.permissions,"fill":m.fill}));
    }
    let mut peris = Vec::new();
    for x in p.peripherals {
        if !id_ok(&x.id)
            || x.size == 0
            || x.size > REGION_MAX
            || x.base.checked_add(x.size).is_none()
            || !ranges.insert_range(x.base, x.size)
            || x.registers.is_empty()
            || x.registers.len() > 128
        {
            return Err(fail("Invalid or overlapping peripheral block."));
        }
        let mut seen = std::collections::HashSet::new();
        let mut rr = Vec::new();
        for r in x.registers {
            if !id_ok(&r.name)
                || !seen.insert(r.name.clone())
                || !matches!(r.width, 8 | 16 | 32 | 64)
                || r.offset.checked_add((r.width / 8) as u64).is_none_or(|e| e > x.size)
                || r.offset % (r.width as u64 / 8) != 0
                || r.reset > mask(r.width)
                || r.read_mask > mask(r.width)
                || r.write_mask > mask(r.width)
            {
                return Err(fail("Invalid peripheral register map, width, alignment, reset, or mask."));
            }
            rr.push(json!({"name":r.name,"offset":r.offset,"width":r.width,"reset":r.reset,"read_mask":r.read_mask,"write_mask":r.write_mask}));
        }
        peris.push(json!({"id":x.id,"base":x.base,"size":x.size,"registers":rr}));
    }
    let artifact = match p.target_artifact {
        Some(ref a) => artifact(&ws.root, a)?,
        None => Value::Null,
    };
    let model = json!({"format":"firmware-rehosting-target-v1","model_id":p.model_id,"architecture":p.architecture,"cpu_model":p.cpu_model,"registers":regs,"memory":memories,"peripherals":peris,"target_artifact":artifact,"scope":"declared bus/register model only; no guest instruction execution or boot-chain validation"});
    write_new(&dir, &format!("model-{}.json", p.model_id), &model)?;
    let state = json!({"format":"firmware-rehosting-initial-state-v1","model_id":p.model_id,"cpu":model["registers"].as_array().unwrap().iter().map(|r|(r["name"].as_str().unwrap().to_string(),r["reset"].clone())).collect::<serde_json::Map<_,_>>(),"memory":model["memory"],"peripherals":model["peripherals"]});
    write_new(&dir, &format!("state-{}-00000000.json", p.model_id), &state)?;
    Ok(ToolOutput::Value(json!({"created":true,"model":model,"initial_state":"state-00000000"})))
}
trait Ranges {
    fn insert_range(&mut self, b: u64, s: u64) -> bool;
}
impl Ranges for Vec<(u64, u64)> {
    fn insert_range(&mut self, b: u64, s: u64) -> bool {
        let e = match b.checked_add(s) {
            Some(x) => x,
            None => return false,
        };
        if self.iter().any(|(x, y)| b < *x + *y && *x < e) {
            return false;
        }
        self.push((b, s));
        true
    }
}
fn mask(w: u8) -> u64 {
    if w == 64 { u64::MAX } else { (1u64 << w) - 1 }
}
fn memory_read(bytes: &serde_json::Map<String, Value>, address: u64, width: u8, fill: u64) -> u64 {
    (0..(width / 8)).fold(0u64, |value, i| {
        let byte = bytes.get(&(address + i as u64).to_string()).and_then(Value::as_u64).unwrap_or(fill & 0xff);
        value | ((byte & 0xff) << (i * 8))
    })
}
fn memory_write(bytes: &mut serde_json::Map<String, Value>, address: u64, width: u8, value: u64) {
    for i in 0..(width / 8) {
        bytes.insert((address + i as u64).to_string(), json!((value >> (i * 8)) & 0xff));
    }
}
fn operate(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Operate = parse_params(v)?;
    if !id_ok(&p.model_id)
        || !id_ok(&p.interaction_id)
        || !matches!(p.operation.as_str(), "read" | "write")
        || !matches!(p.target.as_str(), "cpu" | "memory" | "peripheral")
        || !matches!(p.width, 8 | 16 | 32 | 64)
        || p.value > mask(p.width)
    {
        return Err(fail("Invalid operation, target, ID, width, or value."));
    }
    let ws = open_listed(ctx, &p.project)?;
    let dir = store_dir(&ws.root, false)?;
    let model = read(&dir, &format!("model-{}.json", p.model_id))?;
    let mut states: Vec<_> = fs::read_dir(&dir)
        .map_err(|e| ToolError::io(dir.display(), e))?
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(&format!("state-{}-", p.model_id)) && n.ends_with(".json"))
        .collect();
    states.sort();
    let last = states.last().ok_or_else(|| fail("Initial state missing."))?;
    let mut state = read(&dir, last)?;
    let seq = states.len();
    if seq > OPS_MAX {
        return Err(fail("Interaction limit exceeded."));
    }
    let (key, reset, read_mask, write_mask) = resolve(&model, &p)?;
    // Memory is stored as bytes, so overlapping accesses at different widths observe
    // the same deterministic little-endian byte sequence rather than separate cells.
    let old = if p.target == "cpu" {
        state["cpu"][&key].as_u64().unwrap_or(reset)
    } else if p.target == "memory" {
        memory_read(state["memory_bytes"].as_object().unwrap_or(&serde_json::Map::new()), p.address, p.width, reset)
    } else {
        state["values"][&key].as_u64().unwrap_or(reset)
    };
    let actual = if p.operation == "read" {
        old & read_mask
    } else {
        let n = (old & !write_mask) | (p.value & write_mask);
        if p.target == "cpu" {
            state["cpu"][&key] = json!(n)
        } else if p.target == "memory" {
            if state.get("memory_bytes").is_none() {
                state["memory_bytes"] = json!({});
            }
            memory_write(state["memory_bytes"].as_object_mut().unwrap(), p.address, p.width, n);
        } else {
            if state.get("values").is_none() {
                state["values"] = json!({});
            }
            state["values"][&key] = json!(n);
        }
        n
    };
    let effect = if p.operation == "write" { json!({"before":old,"after":actual,"changed":old!=actual}) } else { json!({"observed":actual}) };
    let rec = json!({"format":"firmware-rehosting-interaction-v1","model_id":p.model_id,"model_sha256":hash_value(&model),"sequence":seq,"interaction_id":p.interaction_id,"operation":p.operation,"target":p.target,"address":p.address,"width":p.width,"requested_value":p.value,"actual_value":actual,"effect":effect});
    let next = seq + 1;
    state["sequence"] = json!(next);
    write_new(&dir, &format!("interaction-{}-{:08}.json", p.model_id, seq), &rec)?;
    write_new(&dir, &format!("state-{}-{:08}.json", p.model_id, next), &state)?;
    Ok(ToolOutput::Value(rec))
}
fn hash_value(v: &Value) -> String {
    format!("{:x}", Sha256::digest(serde_json::to_vec(v).unwrap_or_default()))
}
fn resolve(m: &Value, p: &Operate) -> Result<(String, u64, u64, u64), ToolError> {
    let width = p.width;
    if !matches!(width, 8 | 16 | 32 | 64) {
        return Err(fail("Access width must be 8, 16, 32, or 64 bits."));
    }
    let bytes = (width / 8) as u64;
    if p.target != "cpu" && p.address % bytes != 0 {
        return Err(fail("Access address is misaligned for its width."));
    }
    match p.target.as_str() {
        "cpu" => {
            let a = m["registers"].as_array().unwrap();
            let index = usize::try_from(p.address).map_err(|_| fail("CPU register index is out of range."))?;
            let r = a.get(index);
            let r = r.ok_or_else(|| fail("CPU register target address must be its declared register index (0-based)."))?;
            if r["width"].as_u64() != Some(width as u64) {
                return Err(fail("CPU register width mismatch."));
            }
            Ok((r["name"].as_str().unwrap().into(), r["reset"].as_u64().unwrap(), mask(width), mask(width)))
        }
        "memory" => {
            for r in m["memory"].as_array().unwrap() {
                let b = r["base"].as_u64().unwrap();
                let s = r["size"].as_u64().unwrap();
                if p.address >= b && p.address.checked_add(bytes).is_some_and(|e| e <= b + s) {
                    if p.operation == "read" && !r["permissions"].as_str().unwrap().contains('r')
                        || p.operation == "write" && !r["permissions"].as_str().unwrap().contains('w')
                    {
                        return Err(fail("Memory access denied by region permissions."));
                    }
                    return Ok((format!("mem:{}:{}", p.address, width), r["fill"].as_u64().unwrap_or(0), mask(width), mask(width)));
                }
            }
            Err(fail("Memory access is outside declared ranges."))
        }
        _ => {
            for b in m["peripherals"].as_array().unwrap() {
                let base = b["base"].as_u64().unwrap();
                for r in b["registers"].as_array().unwrap() {
                    let a = base + r["offset"].as_u64().unwrap();
                    if a == p.address {
                        if r["width"].as_u64() != Some(width as u64) {
                            return Err(fail("Peripheral register width mismatch."));
                        }
                        return Ok((
                            format!("periph:{}:{}", b["id"].as_str().unwrap(), r["name"].as_str().unwrap()),
                            r["reset"].as_u64().unwrap(),
                            r["read_mask"].as_u64().unwrap(),
                            r["write_mask"].as_u64().unwrap(),
                        ));
                    }
                }
            }
            Err(fail("No declared peripheral register at address."))
        }
    }
}
fn summary(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Inspect = parse_params(v)?;
    if !id_ok(&p.model_id) {
        return Err(fail("Invalid model ID."));
    }
    let ws = open_listed(ctx, &p.project)?;
    let d = store_dir(&ws.root, false)?;
    let m = read(&d, &format!("model-{}.json", p.model_id))?;
    let n = fs::read_dir(&d)
        .map_err(|e| ToolError::io(d.display(), e))?
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with(&format!("interaction-{}-", p.model_id)))
        .count();
    Ok(ToolOutput::Value(
        json!({"model_id":p.model_id,"architecture":m["architecture"],"cpu_model":m["cpu_model"],"interactions":n,"model_sha256":hash_value(&m),"scope":m["scope"]}),
    ))
}
fn replay(ctx: &mut Ctx<'_>, v: Value) -> Result<ToolOutput, ToolError> {
    let p: Inspect = parse_params(v)?;
    if !id_ok(&p.model_id) {
        return Err(fail("Invalid model ID."));
    }
    let ws = open_listed(ctx, &p.project)?;
    let d = store_dir(&ws.root, false)?;
    let model = read(&d, &format!("model-{}.json", p.model_id))?;
    let mut files: Vec<_> = fs::read_dir(&d)
        .map_err(|e| ToolError::io(d.display(), e))?
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(&format!("interaction-{}-", p.model_id)))
        .collect();
    files.sort();
    if files.len() > OPS_MAX {
        return Err(fail("Replay interaction limit exceeded."));
    }
    let mut matches = true;
    let mut checked = 0;
    // Replay from the declared reset/fill state in strict sequence.  A filename
    // gap, duplicate sequence, malformed record, or missing provenance is not
    // silently skipped: the evidence chain is incomplete and replay fails closed.
    let mut values = std::collections::HashMap::<String, u64>::new();
    let mut memory_bytes = std::collections::HashMap::<u64, u8>::new();
    for (i, f) in files.iter().enumerate() {
        let r = read(&d, f)?;
        let mut op = Operate {
            project: p.project.clone(),
            model_id: p.model_id.clone(),
            interaction_id: r["interaction_id"].as_str().unwrap_or("").into(),
            operation: r["operation"].as_str().unwrap_or("").into(),
            target: r["target"].as_str().unwrap_or("").into(),
            address: r["address"].as_u64().unwrap_or(0),
            width: r["width"].as_u64().unwrap_or(0) as u8,
            value: r["requested_value"].as_u64().unwrap_or(0),
        };
        let (key, reset, rm, wm) = resolve(&model, &op)?;
        if r["format"] != "firmware-rehosting-interaction-v1"
            || r["sequence"].as_u64() != Some(i as u64)
            || r["model_sha256"].as_str() != Some(&hash_value(&model))
            || !id_ok(&op.interaction_id)
        {
            return Err(fail("Interaction sequence or provenance chain is invalid."));
        }
        let prior = if op.target == "cpu" || op.target == "peripheral" {
            *values.entry(key.clone()).or_insert(reset)
        } else {
            let mut n = 0u64;
            for b in 0..(op.width / 8) {
                n |= (*memory_bytes.entry(op.address + b as u64).or_insert((reset & 0xff) as u8) as u64) << (b * 8);
            }
            n
        };
        let actual = if op.operation == "read" { prior & rm } else { (prior & !wm) | (op.value & wm) };
        if op.operation == "write" {
            if op.target == "memory" {
                for b in 0..(op.width / 8) {
                    memory_bytes.insert(op.address + b as u64, ((actual >> (b * 8)) & 0xff) as u8);
                }
            } else {
                values.insert(key.clone(), actual);
            }
        }
        let ok = actual == r["actual_value"].as_u64().unwrap_or(u64::MAX)
            && r["effect"] == if op.operation == "read" { json!({"observed":actual}) } else { json!({"before":prior,"after":actual,"changed":prior!=actual}) };
        matches &= ok;
        checked += 1;
    }
    Ok(ToolOutput::Value(
        json!({"model_id":p.model_id,"checked":checked,"deterministic":matches,"comparison":"saved expected outcomes compared with deterministic replay calculation","scope":"bus/register interactions only; no guest instructions executed"}),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixtures_are_bounded_and_non_overlapping() {
        let mut r = vec![(0, 16)];
        assert!(!r.insert_range(8, 4));
        assert!(r.insert_range(16, 4));
        assert_eq!(mask(8), 255);
    }
    #[test]
    fn immutable_create_new_and_replay_hash_are_deterministic() {
        let d = tempfile::tempdir().unwrap();
        let v = json!({"model":"x"});
        write_new(d.path(), "model-x.json", &v).unwrap();
        assert!(write_new(d.path(), "model-x.json", &v).is_err());
        assert_eq!(hash_value(&v), hash_value(&v));
    }
    #[test]
    fn cpu_register_indices_resolve_to_declared_registers() {
        let model = json!({"registers":[{"name":"pc","width":64,"reset":4096},{"name":"r0","width":32,"reset":7}]});
        let op = Operate {
            project: PathBuf::new(),
            model_id: "fixture".into(),
            interaction_id: "pc-read".into(),
            operation: "read".into(),
            target: "cpu".into(),
            address: 0,
            width: 64,
            value: 0,
        };
        assert_eq!(resolve(&model, &op).unwrap(), ("pc".into(), 4096, u64::MAX, u64::MAX));
        let op = Operate { address: 1, width: 32, ..op };
        assert_eq!(resolve(&model, &op).unwrap().0, "r0");
        let op = Operate { address: 2, ..op };
        assert!(resolve(&model, &op).is_err());
    }
    #[test]
    fn unsupported_ranges_and_alignment_are_rejected() {
        let m = json!({"memory":[{"base":4096,"size":16,"permissions":"r","fill":0}],"peripherals":[],"registers":[]});
        let p = Operate {
            project: PathBuf::new(),
            model_id: "m".into(),
            interaction_id: "i".into(),
            operation: "read".into(),
            target: "memory".into(),
            address: 4097,
            width: 32,
            value: 0,
        };
        assert!(resolve(&m, &p).is_err());
        let p = Operate { address: 8192, ..p };
        assert!(resolve(&m, &p).is_err());
    }
    #[test]
    fn a32_vectors_and_fail_closed_boundaries() {
        let regs = vec![0u32; 16];
        let (r, pc, cpsr) = execute_a32("armv7-a", 0x1000, &regs, 0, 0xe3a00001).unwrap();
        assert_eq!((r[0], pc), (1, 0x1004));
        assert_eq!(r[15], pc);
        let (r, pc, cpsr) = execute_a32("armv7-a", pc, &r, cpsr, 0xe2801002).unwrap();
        assert_eq!((r[1], pc), (3, 0x1008));
        let (_, branch_pc, _) = execute_a32("armv7-a", pc, &r, cpsr, 0xea000000).unwrap();
        assert_eq!(branch_pc, 0x1010, "A32 branch uses the architecturally visible PC+8");
        let (_, back_pc, _) = execute_a32("armv7-a", pc, &r, cpsr, 0xeafffffe).unwrap();
        assert_eq!(back_pc, 0x1008, "negative branch offsets are sign-extended");
        assert!(execute_a32("arm64", 0, &regs, 0, 0xe3a00001).is_err());
        assert!(execute_a32("armv7-a", 0, &regs, 0, 0x13a00001).is_err());
        assert!(execute_a32("armv7-a", 0, &regs, 0, 0xeb000000).is_err(), "BL requires LR state");
        assert!(execute_a32("armv7-a", 0, &regs, 0, 0xffffffff).is_err());
    }
    #[test]
    fn a32_flag_setting_updates_carry_and_overflow_and_preserves_other_cpsr_bits() {
        let mut regs = vec![0u32; 16];
        regs[0] = 0x7fff_ffff;
        let (regs, pc, cpsr) = execute_a32("armv7-a", 0x1000, &regs, 0x0000_001f, 0xe2900001).unwrap();
        assert_eq!((regs[0], pc), (0x8000_0000, 0x1004));
        assert_eq!(cpsr, 0x9000_001f, "ADDS sets N and V, clears Z and C, and preserves CPSR control bits");
        let (regs, _, cpsr) = execute_a32("armv7-a", pc, &regs, cpsr, 0xe3b02000).unwrap();
        assert_eq!(regs[2], 0);
        assert_eq!(cpsr, 0x5000_001f, "MOVS updates N/Z, preserves V, and preserves carry for an unrotated immediate");
    }
    #[test]
    fn cross_width_memory_accesses_share_little_endian_bytes() {
        let mut bytes = serde_json::Map::new();
        memory_write(&mut bytes, 0x1000, 32, 0x1234abcd);
        assert_eq!(memory_read(&bytes, 0x1000, 16, 0), 0xabcd);
        assert_eq!(memory_read(&bytes, 0x1002, 16, 0), 0x1234);
        memory_write(&mut bytes, 0x1001, 8, 0xff);
        assert_eq!(memory_read(&bytes, 0x1000, 32, 0), 0x1234ffcd);
    }
}
