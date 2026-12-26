//! Teacher records: verified prompt/answer traces from escalation
//! tiers (Tier 2 No-Auth/BYOK APIs, Tier 3 local GGUF) distilled back
//! into Tier 1 Pseudo-AI memory/Titans. Seedified-teacher pipeline
//! removed 2026-12-25 with Seed AI (Stanley).

use serde::{Deserialize, Serialize};

// ------------------------------------------------------------- records/io
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherRecord {
    pub prompt: String,
    pub answer: String,
    /// Per generated token: top-k (piece, prob) in teacher vocab.
    #[serde(default)]
    pub topk: Vec<Vec<(String, f32)>>,
    #[serde(default)]
    pub teacher: String,
}

pub fn write_teacher_jsonl(path: &str, records: &[TeacherRecord]) -> Result<(), String> {
    let mut s = String::new();
    for r in records {
        s.push_str(&serde_json::to_string(r).map_err(|e| e.to_string())?);
        s.push('\n');
    }
    std::fs::write(path, s).map_err(|e| format!("write {path}: {e}"))
}

pub fn read_teacher_jsonl(path: &str) -> Result<Vec<TeacherRecord>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        out.push(serde_json::from_str(line).map_err(|e| format!("teacher jsonl: {e}"))?);
    }
    Ok(out)
}

