//! Seedified model library, harness router, and same-architecture weight
//! merging. Routing selects among seedified models for reconstruction /
//! export / distillation-source / fit-source roles. It does NOT claim
//! KeimKern natively runs arbitrary architectures: a seedified checkpoint
//! is a compressed weight artifact, not a runnable foreign model.

use crate::seedify::{reconstruct_tensor, SeedCheckpoint, Tensor};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LibraryEntry {
    pub id: String,
    pub name: String,
    pub source_model: String,
    pub family: String,
    pub params: usize,
    pub bits_per_weight: f64,
    pub license: String,
    /// Role tags: general / coding / reasoning / tool / multimodal.
    pub roles: Vec<String>,
    pub path: String,
    pub checkpoint_bytes: usize,
    pub recon_mse: f64,
    pub recon_cosine: f64,
    pub context_tokens: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Library {
    pub entries: Vec<LibraryEntry>,
}

impl Library {
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        serde_json::from_str(&text).map_err(|e| format!("parse {path}: {e}"))
    }
    pub fn save(&self, path: &str) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("write {path}: {e}"))
    }
    /// Insert or replace by id.
    pub fn upsert(&mut self, entry: LibraryEntry) {
        if let Some(slot) = self.entries.iter_mut().find(|e| e.id == entry.id) {
            *slot = entry;
        } else {
            self.entries.push(entry);
        }
    }
    pub fn get(&self, id: &str) -> Option<&LibraryEntry> {
        self.entries.iter().find(|e| e.id == id)
    }
}

#[derive(Clone, Debug)]
pub struct RouteRequest {
    pub role: String,
    /// Hard cap on checkpoint bytes that may be selected (0 = no cap).
    pub max_checkpoint_bytes: usize,
    pub min_context_tokens: usize,
}

/// Rule-based router: role-tag match first, then context fit, then size
/// fit, then reconstruction cosine, then larger params. Returns the
/// selected entry and a human-readable reason. Deterministic.
pub fn route<'a>(lib: &'a Library, req: &RouteRequest) -> Option<(&'a LibraryEntry, String)> {
    let mut scored: Vec<(i64, &LibraryEntry)> = lib
        .entries
        .iter()
        .filter(|e| req.max_checkpoint_bytes == 0 || e.checkpoint_bytes <= req.max_checkpoint_bytes)
        .filter(|e| e.context_tokens >= req.min_context_tokens)
        .map(|e| {
            let mut score: i64 = 0;
            if e.roles.iter().any(|r| r == &req.role) {
                score += 1_000_000;
            }
            if e.roles.iter().any(|r| r == "general") {
                score += 100_000;
            }
            score += (e.recon_cosine * 10_000.0) as i64;
            score += (e.params / 1_000_000) as i64;
            (score, e)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    scored.first().map(|(score, e)| {
        (
            *e,
            format!(
                "role={} match={} cosine={:.4} params={} bytes={} score={}",
                req.role,
                e.roles.iter().any(|r| r == &req.role),
                e.recon_cosine,
                e.params,
                e.checkpoint_bytes,
                score
            ),
        )
    })
}

// ------------------------------------------------------------ weight merging
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MergeMethod {
    /// Weighted linear average (weights normalized).
    Linear,
    /// TIES-style: trim each parent's delta from the first parent to its
    /// top-`density` magnitude fraction, elect sign per weight, average
    /// only sign-agreeing deltas.
    Ties { density: f32 },
    /// DARE-style: randomly drop delta entries with prob `drop`, rescale
    /// survivors by 1/(1-drop), then average. Deterministic given seed.
    Dare { drop: f32, seed: u64 },
}

#[derive(Clone, Debug)]
pub struct MergeReport {
    pub tensors: usize,
    pub weights: usize,
    /// (parent index, MSE merged-vs-parent, cosine merged-vs-parent)
    pub vs_parents: Vec<(usize, f64, f64)>,
}

fn validate_same_architecture(parents: &[Vec<Tensor>]) -> Result<(), String> {
    if parents.len() < 2 {
        return Err("weight merging needs at least two parents".into());
    }
    let first = &parents[0];
    for (pi, parent) in parents.iter().enumerate().skip(1) {
        if parent.len() != first.len() {
            return Err(format!(
                "architecture mismatch: parent {pi} has {} tensors, parent 0 has {} — refusing to merge",
                parent.len(),
                first.len()
            ));
        }
        for (a, b) in first.iter().zip(parent.iter()) {
            if a.name != b.name || a.shape != b.shape || a.data.len() != b.data.len() {
                return Err(format!(
                    "architecture mismatch: tensor '{}' {:?} vs '{}' {:?} — refusing to merge",
                    a.name, a.shape, b.name, b.shape
                ));
            }
        }
    }
    Ok(())
}

/// Merge same-architecture tensor sets. `weights` are per-parent mixing
/// weights (normalized for Linear; used as delta scales for Ties/Dare).
/// Mismatched architectures are refused fail-closed.
pub fn merge_tensors(
    parents: &[Vec<Tensor>],
    weights: &[f32],
    method: MergeMethod,
) -> Result<(Vec<Tensor>, MergeReport), String> {
    validate_same_architecture(parents)?;
    if weights.len() != parents.len() {
        return Err(format!(
            "{} weights for {} parents",
            weights.len(),
            parents.len()
        ));
    }
    let wsum: f32 = weights.iter().sum();
    if wsum <= 0.0 {
        return Err("merge weights must sum to a positive value".into());
    }
    let norm_w: Vec<f32> = weights.iter().map(|w| w / wsum).collect();
    let mut merged = Vec::with_capacity(parents[0].len());
    for ti in 0..parents[0].len() {
        let base = &parents[0][ti];
        let n = base.data.len();
        let mut out = vec![0.0f32; n];
        match method {
            MergeMethod::Linear => {
                for (pi, parent) in parents.iter().enumerate() {
                    for i in 0..n {
                        out[i] += norm_w[pi] * parent[ti].data[i];
                    }
                }
            }
            MergeMethod::Ties { density } => {
                // Deltas from parent 0 for parents 1..; parent 0 is the base.
                out.copy_from_slice(&base.data);
                let density = density.clamp(0.01, 1.0);
                let keep = ((n as f32 * density) as usize).max(1);
                let mut trimmed: Vec<Vec<f32>> = Vec::new();
                for parent in parents.iter().skip(1) {
                    let mut delta: Vec<f32> =
                        (0..n).map(|i| parent[ti].data[i] - base.data[i]).collect();
                    let mut mags: Vec<f32> = delta.iter().map(|v| v.abs()).collect();
                    mags.sort_by(|a, b| b.total_cmp(a));
                    let thresh = mags[keep.min(n - 1)];
                    for v in delta.iter_mut() {
                        if v.abs() < thresh {
                            *v = 0.0;
                        }
                    }
                    trimmed.push(delta);
                }
                for i in 0..n {
                    let sign_sum: f32 = trimmed.iter().map(|d| d[i].signum()).sum();
                    let elected = sign_sum.signum();
                    let mut acc = 0.0f32;
                    let mut cnt = 0usize;
                    for (di, d) in trimmed.iter().enumerate() {
                        if d[i] != 0.0 && d[i].signum() == elected {
                            acc += norm_w[di + 1] * d[i];
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        out[i] += acc / cnt as f32 * (parents.len() - 1) as f32;
                    }
                }
            }
            MergeMethod::Dare { drop, seed } => {
                out.copy_from_slice(&base.data);
                let drop = drop.clamp(0.0, 0.95);
                let scale = 1.0 / (1.0 - drop);
                for (pi, parent) in parents.iter().enumerate().skip(1) {
                    let mut rng = crate::keimkern::Rng::new(
                        seed ^ (pi as u64).wrapping_mul(0x9e37_79b9) ^ (ti as u64),
                    );
                    for i in 0..n {
                        let keep = (rng.next_u64() % 10_000) as f32 / 10_000.0 >= drop;
                        if keep {
                            out[i] += norm_w[pi] * scale * (parent[ti].data[i] - base.data[i]);
                        }
                    }
                }
            }
        }
        merged.push(Tensor {
            name: base.name.clone(),
            shape: base.shape.clone(),
            data: out,
        });
    }
    let mut vs_parents = Vec::new();
    let mut total_weights = 0usize;
    for (pi, parent) in parents.iter().enumerate() {
        let (mut se, mut dot, mut na, mut nb, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
        for (m, p) in merged.iter().zip(parent.iter()) {
            for i in 0..m.data.len() {
                let d = (m.data[i] - p.data[i]) as f64;
                se += d * d;
                dot += m.data[i] as f64 * p.data[i] as f64;
                na += (m.data[i] as f64).powi(2);
                nb += (p.data[i] as f64).powi(2);
                cnt += 1;
            }
        }
        total_weights = cnt;
        vs_parents.push((
            pi,
            se / cnt.max(1) as f64,
            dot / (na.sqrt() * nb.sqrt()).max(1e-12),
        ));
    }
    Ok((
        merged,
        MergeReport {
            tensors: parents[0].len(),
            weights: total_weights,
            vs_parents,
        },
    ))
}

/// Merge seedified checkpoints by reconstructing each parent, merging in
/// weight space, and returning merged tensors (caller may re-seedify).
pub fn merge_seed_checkpoints(
    parents: &[SeedCheckpoint],
    weights: &[f32],
    method: MergeMethod,
) -> Result<(Vec<Tensor>, MergeReport), String> {
    let tensor_sets: Vec<Vec<Tensor>> = parents
        .iter()
        .map(|ck| {
            (0..ck.tensors.len())
                .map(|i| reconstruct_tensor(ck, i))
                .collect()
        })
        .collect();
    merge_tensors(&tensor_sets, weights, method)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, roles: &[&str], bytes: usize, cos: f64, params: usize) -> LibraryEntry {
        LibraryEntry {
            id: id.into(),
            name: id.into(),
            source_model: id.into(),
            family: "test".into(),
            params,
            bits_per_weight: 3.0,
            license: "MIT".into(),
            roles: roles.iter().map(|s| s.to_string()).collect(),
            path: format!("{id}.keimseed"),
            checkpoint_bytes: bytes,
            recon_mse: 0.001,
            recon_cosine: cos,
            context_tokens: 8192,
        }
    }

    #[test]
    fn router_prefers_role_then_cosine_and_respects_cap() {
        let mut lib = Library::default();
        lib.upsert(entry("general-big", &["general"], 900, 0.99, 7_000_000_000));
        lib.upsert(entry("coder", &["coding"], 500, 0.95, 3_000_000_000));
        lib.upsert(entry(
            "coder-huge",
            &["coding"],
            5000,
            0.999,
            32_000_000_000,
        ));
        let (picked, _) = route(
            &lib,
            &RouteRequest {
                role: "coding".into(),
                max_checkpoint_bytes: 1000,
                min_context_tokens: 4096,
            },
        )
        .unwrap();
        assert_eq!(picked.id, "coder");
        let (picked2, _) = route(
            &lib,
            &RouteRequest {
                role: "reasoning".into(),
                max_checkpoint_bytes: 0,
                min_context_tokens: 0,
            },
        )
        .unwrap();
        assert_eq!(picked2.id, "general-big");
    }

    fn tensors(vals: &[(&str, Vec<f32>)]) -> Vec<Tensor> {
        vals.iter()
            .map(|(n, d)| Tensor {
                name: n.to_string(),
                shape: vec![d.len()],
                data: d.clone(),
            })
            .collect()
    }

    #[test]
    fn merge_linear_ties_dare_and_mismatch_refusal() {
        let a = tensors(&[("w", vec![1.0, 2.0, 3.0, 4.0])]);
        let b = tensors(&[("w", vec![3.0, 2.0, 1.0, 4.0])]);
        let (m, rep) =
            merge_tensors(&[a.clone(), b.clone()], &[1.0, 1.0], MergeMethod::Linear).unwrap();
        assert_eq!(m[0].data, vec![2.0, 2.0, 2.0, 4.0]);
        assert_eq!(rep.vs_parents.len(), 2);
        let (m2, _) = merge_tensors(
            &[a.clone(), b.clone()],
            &[1.0, 1.0],
            MergeMethod::Ties { density: 0.5 },
        )
        .unwrap();
        assert_eq!(m2[0].data.len(), 4);
        let (m3, _) = merge_tensors(
            &[a.clone(), b.clone()],
            &[1.0, 1.0],
            MergeMethod::Dare { drop: 0.5, seed: 7 },
        )
        .unwrap();
        assert_eq!(m3[0].data.len(), 4);
        let bad = tensors(&[("other", vec![1.0, 2.0])]);
        assert!(merge_tensors(&[a, bad], &[1.0, 1.0], MergeMethod::Linear).is_err());
    }

    #[test]
    fn library_roundtrip() {
        let mut lib = Library::default();
        lib.upsert(entry("x", &["general", "coding"], 123, 0.9, 1000));
        let path = crate::test_support::unique_temp_path("keimkern_library_test.json");
        lib.save(path.to_str().unwrap()).unwrap();
        let loaded = Library::load(path.to_str().unwrap()).unwrap();
        assert_eq!(loaded.entries, lib.entries);
    }
}
