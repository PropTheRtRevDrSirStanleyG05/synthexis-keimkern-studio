//! Combined-intelligence prototype: seedified models as a layer/expert
//! library, KeimKern core as conductor, budget-aware layer selection.
//!
//! Standalone module (serde/serde_json only + crate::seedify when built
//! in-crate). Registration in lib.rs is a one-line `pub mod combined;`
//! deferred while parallel rounds edit lib.rs; the example binary
//! `examples/combined_demo.rs` includes this file directly and exercises
//! registry extraction, selection, and the stitching spike.
//!
//! Honesty boundary: selection + accounting are real and measured.
//! Cross-family layer stitching is NOT claimed working — adapters must
//! be trained; see docs/combined-intelligence.md.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerEntry {
    pub model: String,
    pub family: String,
    pub layer: usize,
    /// Seed bytes for this layer's tensors (what must stream into VRAM
    /// to regenerate it; reconstructed f16 would be ~5.3x larger).
    pub seed_bytes: u64,
    pub weights: u64,
    pub tensor_count: usize,
    pub roles: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    pub family: String,
    pub roles: Vec<String>,
    pub seed_file: String,
    pub seed_bytes: u64,
    pub weights: u64,
    pub cosine: f64,
    /// Embedding + head seed bytes: the fixed entry cost of using this
    /// model as backbone (vocab-sized, often the largest single cost).
    pub embed_head_seed_bytes: u64,
    /// Embedding+head weight count (counts toward active params: the
    /// head matvec runs every token).
    #[serde(default)]
    pub embed_head_weights: u64,
    pub hidden_dim: usize,
    pub layers: Vec<LayerEntry>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LayerRegistry {
    pub models: Vec<ModelEntry>,
}

impl LayerRegistry {
    pub fn total_layers(&self) -> usize {
        self.models.iter().map(|m| m.layers.len()).sum()
    }
    pub fn total_seed_bytes(&self) -> u64 {
        self.models.iter().map(|m| m.seed_bytes).sum()
    }
}

/// Extract layer index from tensor names across naming conventions:
/// GGUF `blk.12.attn_q.weight`, HF `model.layers.12.self_attn...`,
/// `model.text_model.layers.3...`, vision `...encoder.layers.3...`.
pub fn layer_index_of(name: &str) -> Option<usize> {
    for marker in ["blk.", "layers."] {
        if let Some(pos) = name.find(marker) {
            let rest = &name[pos + marker.len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                return digits.parse().ok();
            }
        }
    }
    None
}

pub fn is_embed_or_head(name: &str) -> bool {
    name.contains("token_embd")
        || name.contains("embed_tokens")
        || name.contains("output.weight")
        || name.contains("lm_head")
}

/// Build a ModelEntry from tensor table (name, shape, seed byte_len)
/// plus manifest metadata. Pure function: testable without files.
pub fn model_entry_from_tensors(
    name: &str,
    family: &str,
    roles: Vec<String>,
    seed_file: &str,
    cosine: f64,
    tensors: &[(String, Vec<usize>, u64)],
) -> ModelEntry {
    let mut by_layer: BTreeMap<usize, LayerEntry> = BTreeMap::new();
    let mut embed_head = 0u64;
    let mut embed_head_weights = 0u64;
    let mut seed_bytes = 0u64;
    let mut weights = 0u64;
    let mut hidden_dim = 0usize;
    for (tname, shape, byte_len) in tensors {
        let numel: u64 = shape.iter().map(|d| *d as u64).product();
        seed_bytes += byte_len;
        weights += numel;
        if is_embed_or_head(tname) {
            embed_head += byte_len;
            embed_head_weights += numel;
            if shape.len() == 2 {
                // [vocab, hidden] or [hidden, vocab]: hidden is the
                // smaller dim for every model in the library.
                hidden_dim = hidden_dim.max(shape[0].min(shape[1]));
            }
            continue;
        }
        if let Some(layer) = layer_index_of(tname) {
            let e = by_layer.entry(layer).or_insert_with(|| LayerEntry {
                model: name.to_string(),
                family: family.to_string(),
                layer,
                seed_bytes: 0,
                weights: 0,
                tensor_count: 0,
                roles: roles.clone(),
            });
            e.seed_bytes += byte_len;
            e.weights += numel;
            e.tensor_count += 1;
        }
    }
    ModelEntry {
        name: name.to_string(),
        family: family.to_string(),
        roles,
        seed_file: seed_file.to_string(),
        seed_bytes,
        weights,
        cosine,
        embed_head_seed_bytes: embed_head,
        embed_head_weights,
        hidden_dim,
        layers: by_layer.into_values().collect(),
    }
}

// ------------------------------------------------------------ selection
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Selection {
    pub budget_bytes: u64,
    pub role: String,
    pub backbone: String,
    pub family: String,
    pub embed_head_seed_bytes: u64,
    /// Chimera conductor state + adapter allowance (fixed, counted).
    pub conductor_state_bytes: u64,
    pub selected_layers: Vec<LayerEntry>,
    /// Working set if selected layers' seeds are VRAM-resident.
    /// With tile regeneration only ONE layer's seeds + tiles need be
    /// resident at a time; see `peak_tile_bytes`.
    pub working_set_seed_bytes: u64,
    pub peak_tile_bytes: u64,
    /// What the same layers would cost reconstructed as f16 weights.
    pub f16_equivalent_bytes: u64,
    /// Active parameters per token: selected layer weights +
    /// embed/head weights. Stanley cap: 1-2B max out of the 122B+
    /// library, practically-no-RAM/VRAM goal (2026-12-12).
    #[serde(default)]
    pub active_params: u64,
    #[serde(default)]
    pub active_cap_params: u64,
    pub notes: Vec<String>,
}

/// Conductor allowance: scaled core checkpoint ~626KB + per-agent
/// Chimera state 123KB + adapter parameters allowance. Counted, not free.
pub const CONDUCTOR_STATE_BYTES: u64 = 626_279 + 122_944 + 262_144;

/// Budget-aware selector. Strategy (prototype, rule-based):
/// 1. Backbone = model with best role match whose embed+head +
///    conductor + at least 1 layer fits the budget; tie-break cosine,
///    then params. Same-family layers only in this prototype —
///    cross-family stitching needs trained adapters (design doc).
/// 2. Greedily add backbone layers in depth order (early layers first:
///    residual stream must be built before it can be refined) until
///    the budget fills. Depth-order is the honest default; learned
///    per-layer importance is future work.
/// Working set counts seed bytes, not reconstructed weights: layers
/// regenerate in-kernel from seeds, tiles discarded.
/// Default active-parameter cap (Stanley: 1B-2B max active).
pub const DEFAULT_ACTIVE_CAP_PARAMS: u64 = 2_000_000_000;
pub const MIN_ACTIVE_CAP_PARAMS: u64 = 250_000_000;

pub fn select(reg: &LayerRegistry, budget_bytes: u64, role: &str) -> Option<Selection> {
    select_capped(reg, budget_bytes, role, DEFAULT_ACTIVE_CAP_PARAMS)
}

/// Budget + active-parameter capped selector. Both caps bind:
/// working-set seed bytes <= budget AND active params (selected
/// layers + embed/head) <= cap. Fail-closed if embed/head + first
/// layer alone exceed either cap.
pub fn select_capped(
    reg: &LayerRegistry,
    budget_bytes: u64,
    role: &str,
    active_cap_params: u64,
) -> Option<Selection> {
    let mut candidates: Vec<&ModelEntry> = reg
        .models
        .iter()
        .filter(|m| !m.layers.is_empty())
        .filter(|m| {
            m.embed_head_seed_bytes + CONDUCTOR_STATE_BYTES + m.layers[0].seed_bytes <= budget_bytes
                && m.embed_head_weights + m.layers[0].weights <= active_cap_params
        })
        .collect();
    candidates.sort_by(|a, b| {
        let role_score = |m: &ModelEntry| {
            (m.roles.iter().any(|r| r == role) as i64) * 2
                + (m.roles.iter().any(|r| r == "general" || r == "edge") as i64)
        };
        role_score(b)
            .cmp(&role_score(a))
            .then_with(|| b.cosine.partial_cmp(&a.cosine).unwrap())
            .then_with(|| b.weights.cmp(&a.weights))
    });
    let backbone = candidates.first()?;
    let mut used = backbone.embed_head_seed_bytes + CONDUCTOR_STATE_BYTES;
    let mut active = backbone.embed_head_weights;
    let mut selected = Vec::new();
    for layer in &backbone.layers {
        if used + layer.seed_bytes > budget_bytes || active + layer.weights > active_cap_params {
            break;
        }
        used += layer.seed_bytes;
        active += layer.weights;
        selected.push(layer.clone());
    }
    let peak_tile = selected.iter().map(|l| l.seed_bytes).max().unwrap_or(0)
        + backbone.embed_head_seed_bytes
        + CONDUCTOR_STATE_BYTES;
    let f16_equiv: u64 = selected.iter().map(|l| l.weights * 2).sum::<u64>()
        + backbone.embed_head_seed_bytes * 16 / 3; // ~3bpw -> f16 ratio
    Some(Selection {
        budget_bytes,
        role: role.to_string(),
        backbone: backbone.name.clone(),
        family: backbone.family.clone(),
        embed_head_seed_bytes: backbone.embed_head_seed_bytes,
        conductor_state_bytes: CONDUCTOR_STATE_BYTES,
        working_set_seed_bytes: used,
        peak_tile_bytes: peak_tile,
        f16_equivalent_bytes: f16_equiv,
        active_params: active,
        active_cap_params,
        notes: vec![
            format!(
                "active {:.2}B / cap {:.2}B params per token",
                active as f64 / 1e9,
                active_cap_params as f64 / 1e9
            ),
            format!(
                "{}/{} backbone layers selected under budget",
                selected.len(),
                backbone.layers.len()
            ),
            "same-family layers only; cross-family needs trained adapters".into(),
            "working set counts seed bytes; weights regenerate in-kernel, tiles discarded".into(),
        ],
        selected_layers: selected,
    })
}

// ------------------------------------------------------------ adapters
/// Ridge-regression adapter fit: learn W (out x in) mapping source
/// hidden states X to target hidden states Y, W = Y X^T (X X^T + lI)^-1.
/// This is the procedural alpha/U/V adapter's dense prototype: at scale
/// W is parameterized as sum alpha_k B_k(seed) + U V^T instead of stored.
/// Returns (W row-major, cosine of W X vs Y averaged per sample).
pub fn fit_adapter_ridge(
    x: &[Vec<f32>],
    y: &[Vec<f32>],
    lambda: f32,
) -> Option<(Vec<f32>, usize, usize, f64)> {
    if x.is_empty() || x.len() != y.len() {
        return None;
    }
    let din = x[0].len();
    let dout = y[0].len();
    // A = X X^T + lambda I  (din x din), B = Y X^T (dout x din)
    let mut a = vec![0f32; din * din];
    let mut b = vec![0f32; dout * din];
    for (xs, ys) in x.iter().zip(y) {
        for i in 0..din {
            for j in 0..din {
                a[i * din + j] += xs[i] * xs[j];
            }
            for o in 0..dout {
                b[o * din + i] += ys[o] * xs[i];
            }
        }
    }
    for i in 0..din {
        a[i * din + i] += lambda;
    }
    // Solve W A = B via Gauss-Jordan on augmented [A^T | B^T] columns.
    // Small dims only (prototype); O(din^3).
    let mut aug = vec![0f32; din * (din + dout)];
    for i in 0..din {
        for j in 0..din {
            aug[i * (din + dout) + j] = a[j * din + i];
        }
        for o in 0..dout {
            aug[i * (din + dout) + din + o] = b[o * din + i];
        }
    }
    for col in 0..din {
        let piv = (col..din).max_by(|&r1, &r2| {
            aug[r1 * (din + dout) + col]
                .abs()
                .partial_cmp(&aug[r2 * (din + dout) + col].abs())
                .unwrap()
        })?;
        if aug[piv * (din + dout) + col].abs() < 1e-12 {
            return None;
        }
        if piv != col {
            for j in 0..(din + dout) {
                aug.swap(col * (din + dout) + j, piv * (din + dout) + j);
            }
        }
        let d = aug[col * (din + dout) + col];
        for j in 0..(din + dout) {
            aug[col * (din + dout) + j] /= d;
        }
        for r in 0..din {
            if r != col {
                let f = aug[r * (din + dout) + col];
                if f != 0.0 {
                    for j in 0..(din + dout) {
                        let v = aug[col * (din + dout) + j] * f;
                        aug[r * (din + dout) + j] -= v;
                    }
                }
            }
        }
    }
    // W[o][i] = aug[i][din+o]
    let mut w = vec![0f32; dout * din];
    for o in 0..dout {
        for i in 0..din {
            w[o * din + i] = aug[i * (din + dout) + din + o];
        }
    }
    let mut cos_sum = 0f64;
    for (xs, ys) in x.iter().zip(y) {
        let pred: Vec<f32> = (0..dout)
            .map(|o| (0..din).map(|i| w[o * din + i] * xs[i]).sum())
            .collect();
        cos_sum += cosine(&pred, ys);
    }
    Some((w, dout, din, cos_sum / x.len() as f64))
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

// ------------------------------------------------------------ agents
/// One agent sharing the seed layer library + procedural core.
/// Marginal cost per agent is tiny by design: role latent (alpha-
/// hypernetwork mixture coefficients) + own Chimera state (KBs) +
/// own layer selection (shared layers counted once across agents).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentEntry {
    pub id: String,
    pub role: String,
    /// Per-agent Chimera state bytes (scaled config: 122,944).
    pub state_bytes: u64,
    /// Role latent + alpha-mixture delta allowance.
    pub latent_bytes: u64,
    /// This agent's layer selection (backbone + layer indices).
    pub backbone: String,
    pub layer_indices: Vec<usize>,
    /// Delegation: parent agent id, scoped budget bytes (0 = root).
    pub parent: Option<String>,
    pub budget_scope_bytes: u64,
    /// Harness ledger: verified vs pending claims (counts).
    pub verified_claims: usize,
    pub pending_claims: usize,
}

pub const AGENT_STATE_BYTES: u64 = 122_944;
pub const AGENT_LATENT_BYTES: u64 = 4_096;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentBudgetReport {
    pub budget_bytes: u64,
    pub agents: usize,
    /// Shared: conductor + backbone embed/head + union of selected
    /// layer seeds (shared layers counted once).
    pub shared_bytes: u64,
    /// Sum of per-agent state+latent.
    pub per_agent_total_bytes: u64,
    pub total_bytes: u64,
    pub fits: bool,
    /// How many MORE agents of average marginal cost would fit.
    pub additional_agents_fit: usize,
}

/// Budget accounting for many agents on one library + core.
/// Shared layers are the key: N agents on the same backbone/layers
/// cost barely more than one; divergence (different backbones/layers)
/// is what consumes budget.
pub fn agent_budget_report(
    reg: &LayerRegistry,
    agents: &[AgentEntry],
    budget_bytes: u64,
) -> AgentBudgetReport {
    let mut shared = CONDUCTOR_STATE_BYTES;
    let mut counted_backbones = std::collections::HashSet::new();
    let mut counted_layers = std::collections::HashSet::new();
    for agent in agents {
        if let Some(model) = reg.models.iter().find(|m| m.name == agent.backbone) {
            if counted_backbones.insert(model.name.clone()) {
                shared += model.embed_head_seed_bytes;
            }
            for &li in &agent.layer_indices {
                if counted_layers.insert((model.name.clone(), li)) {
                    if let Some(layer) = model.layers.iter().find(|l| l.layer == li) {
                        shared += layer.seed_bytes;
                    }
                }
            }
        }
    }
    let per_agent_total: u64 = agents.iter().map(|a| a.state_bytes + a.latent_bytes).sum();
    let total = shared + per_agent_total;
    let marginal = AGENT_STATE_BYTES + AGENT_LATENT_BYTES;
    let additional = if total < budget_bytes {
        ((budget_bytes - total) / marginal) as usize
    } else {
        0
    };
    AgentBudgetReport {
        budget_bytes,
        agents: agents.len(),
        shared_bytes: shared,
        per_agent_total_bytes: per_agent_total,
        total_bytes: total,
        fits: total <= budget_bytes,
        additional_agents_fit: additional,
    }
}

/// Spawn a sub-agent entry: inherits parent backbone/layers by default,
/// scoped budget must not exceed parent's scope (fail closed).
pub fn delegate(
    parent: &AgentEntry,
    id: &str,
    role: &str,
    budget_scope_bytes: u64,
) -> Result<AgentEntry, String> {
    if parent.budget_scope_bytes > 0 && budget_scope_bytes > parent.budget_scope_bytes {
        return Err(format!(
            "sub-agent budget {budget_scope_bytes} exceeds parent scope {}",
            parent.budget_scope_bytes
        ));
    }
    Ok(AgentEntry {
        id: id.to_string(),
        role: role.to_string(),
        state_bytes: AGENT_STATE_BYTES,
        latent_bytes: AGENT_LATENT_BYTES,
        backbone: parent.backbone.clone(),
        layer_indices: parent.layer_indices.clone(),
        parent: Some(parent.id.clone()),
        budget_scope_bytes,
        verified_claims: 0,
        pending_claims: 0,
    })
}

// ------------------------------------------------------------ speed model
/// Seeded regeneration vs Direct-IO disk streaming, per token.
///
/// Per active weight, per token (batch=1 decode, the hard case):
/// - Seeded, seeds resident (hot cache): IO ~0 amortized. Compute =
///   basis regeneration (k ternary terms, add/sub) + matvec.
///   Fused in-kernel (gpu.rs) regeneration is not a separate pass:
///   each weight is generated once and consumed once.
/// - Seeded, seeds streamed: IO = bpw/8 bytes/weight from NVMe,
///   overlapped with compute by tile prefetch (pipeline: time =
///   max(IO, compute) + fill, not IO + compute).
/// - Direct-IO Q4/Q8 layer streaming: IO = 0.5625/1.0625 B/weight
///   (incl. scales) EVERY token unless cached in RAM/VRAM — caching
///   is exactly the RAM/VRAM the design refuses to spend. Compute =
///   dequant + matvec, cheaper per weight than regeneration.
/// Seeded wins on bytes moved (3bpw < Q4 4.5bpw < Q8) and on
/// residency (seed working set fits cache, Q4 of 2B = 1.1GB does
/// not fit "practically no RAM"); Direct-IO wins on raw compute
/// per weight when bandwidth is free. Crossover is bandwidth:
/// below ~seed_bytes/compute_time, IO-bound and seeded wins;
/// above it, compute-bound and dequant wins. See
/// docs/active-budget-speed.md for measured host numbers + tiers.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SpeedTier {
    pub name: &'static str,
    /// Sequential read bandwidth, GB/s (NVMe/UFS; host-measured
    /// tier is labeled separately in docs).
    pub io_gbps: f64,
    /// Effective sustained compute for regen+matvec / dequant+matvec
    /// mix, GFLOP/s. Estimates labeled in docs, not peak marketing.
    pub gflops: f64,
    /// Hot-cache capacity for resident seeds, bytes.
    pub cache_bytes: u64,
}

pub const TIER_CPU_NVME: SpeedTier = SpeedTier {
    name: "CPU (AVX-512 class) + NVMe Gen4",
    io_gbps: 5.0,
    gflops: 120.0,
    cache_bytes: 512_000_000,
};
pub const TIER_GPU_3070: SpeedTier = SpeedTier {
    name: "RTX 3070-class GPU + NVMe Gen4 (estimate)",
    io_gbps: 5.0,
    gflops: 6_000.0,
    cache_bytes: 2_000_000_000,
};
pub const TIER_PHONE: SpeedTier = SpeedTier {
    name: "Phone (UFS + mobile SoC, estimate)",
    io_gbps: 1.5,
    gflops: 60.0,
    cache_bytes: 256_000_000,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamMethod {
    /// Seeds resident in hot cache; regenerate+matvec fused.
    SeededResident,
    /// Seeds streamed from disk per token, prefetch-overlapped.
    SeededStreamed,
    /// Q4 weights Direct-IO streamed per token (no RAM cache).
    DirectIoQ4,
    /// Q8 weights Direct-IO streamed per token.
    DirectIoQ8,
}

impl StreamMethod {
    pub fn bytes_per_weight(&self) -> f64 {
        match self {
            Self::SeededResident => 0.0,
            Self::SeededStreamed => 3.0 / 8.0,
            Self::DirectIoQ4 => 4.5 / 8.0,
            Self::DirectIoQ8 => 8.5 / 8.0,
        }
    }
    /// FLOPs per weight per token. Matvec = 2. Regeneration adds
    /// ~k ternary add/sub (k=10 quality_3bpw_v2) but fused sign
    /// selection is cheaper than FMA; counted at 0.5 FLOP each.
    /// Dequant ~2 ops. Conductor/attention excluded (common).
    pub fn flops_per_weight(&self) -> f64 {
        match self {
            Self::SeededResident | Self::SeededStreamed => 2.0 + 10.0 * 0.5,
            Self::DirectIoQ4 | Self::DirectIoQ8 => 2.0 + 2.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SpeedEstimate {
    pub method: StreamMethod,
    pub active_params: u64,
    pub io_bytes_per_token: f64,
    pub io_ms: f64,
    pub compute_ms: f64,
    /// Pipelined: max(io, compute) with prefetch overlap; resident
    /// seeds also amortize initial load over `amortize_tokens`.
    pub total_ms: f64,
    pub tok_per_s: f64,
    pub bound: &'static str,
}

/// Estimate decode tok/s. `cache_hit_rate` = fraction of streamed
/// bytes served from hot cache (0 = pure streaming, the Direct-IO
/// premise; seeded resident is hit_rate 1 by construction when the
/// seed working set fits `tier.cache_bytes`).
pub fn estimate_speed(
    tier: &SpeedTier,
    method: StreamMethod,
    active_params: u64,
    cache_hit_rate: f64,
) -> SpeedEstimate {
    let w = active_params as f64;
    let io_bytes = w * method.bytes_per_weight() * (1.0 - cache_hit_rate.clamp(0.0, 1.0));
    let io_ms = io_bytes / (tier.io_gbps * 1e6); // GB/s -> bytes/ms = gbps*1e6
    let compute_ms = w * method.flops_per_weight() / (tier.gflops * 1e6);
    let total_ms = io_ms.max(compute_ms);
    SpeedEstimate {
        method,
        active_params,
        io_bytes_per_token: io_bytes,
        io_ms,
        compute_ms,
        total_ms,
        tok_per_s: if total_ms > 0.0 {
            1000.0 / total_ms
        } else {
            0.0
        },
        bound: if io_ms > compute_ms { "IO" } else { "compute" },
    }
}

/// Does the seed working set for `active_params` fit the hot cache?
/// 2B active @3bpw = 750MB seeds; Q4 equivalent = 1.125GB. This is
/// the residency asymmetry: seeded can be resident inside a
/// practically-no-RAM budget where Q4/Q8 cannot.
pub fn seed_working_set_bytes(active_params: u64) -> u64 {
    active_params * 3 / 8
}
pub fn q4_working_set_bytes(active_params: u64) -> u64 {
    active_params * 9 / 16
}

/// Hot-expert cache: LRU over layer/expert seed blobs with byte
/// capacity. Hit rate feeds `estimate_speed`. Deterministic.
#[derive(Clone, Debug, Default)]
pub struct HotCache {
    pub capacity_bytes: u64,
    pub used_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    order: std::collections::VecDeque<(String, u64)>,
}

impl HotCache {
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            ..Default::default()
        }
    }
    /// Access blob; returns true on hit. On miss, inserts (evicting
    /// LRU) if it fits capacity at all.
    pub fn access(&mut self, key: &str, bytes: u64) -> bool {
        if let Some(pos) = self.order.iter().position(|(k, _)| k == key) {
            let entry = self.order.remove(pos).unwrap();
            self.order.push_back(entry);
            self.hits += 1;
            return true;
        }
        self.misses += 1;
        if bytes > self.capacity_bytes {
            return false;
        }
        while self.used_bytes + bytes > self.capacity_bytes {
            match self.order.pop_front() {
                Some((_, b)) => self.used_bytes -= b,
                None => break,
            }
        }
        self.order.push_back((key.to_string(), bytes));
        self.used_bytes += bytes;
        false
    }
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

// ------------------------------------------------------------ GUI panel
/// GUI panel (egui): budget slider, role, selected layers, working set.
/// Wiring into the main app is one call once `pub mod combined;` lands
/// in lib.rs; kept here so the panel ships with the prototype.
pub fn combined_panel(
    ui: &mut eframe::egui::Ui,
    reg: &LayerRegistry,
    budget_gb: &mut f32,
    role: &mut String,
) {
    ui.heading("Combined intelligence (prototype)");
    ui.label("Seedified layer library + KeimKern conductor. Same-family selection; cross-family needs trained adapters.");
    ui.small("Mixing spike (docs/seeded-mixing-spike.md): ridge-adapter MLP mixing did not beat the single best expert at this scale/tier; whole-backbone selection is the shipped path until end-to-end adapter training proves net gain.");
    ui.add(
        eframe::egui::Slider::new(budget_gb, 0.25..=8.0)
            .text("VRAM budget (GB)")
            .logarithmic(true),
    );
    ui.horizontal(|ui| {
        ui.label("Role:");
        for r in ["general", "coding", "tool", "multimodal", "edge"] {
            if ui.selectable_label(role == r, r).clicked() {
                *role = r.to_string();
            }
        }
    });
    // Active-parameter cap slider (Stanley: 1-2B max active).
    // Stored in egui temp memory so panel signature stays stable.
    let cap_id = eframe::egui::Id::new("combined_active_cap_b");
    let mut cap_b: f32 = ui.data(|d| d.get_temp(cap_id)).unwrap_or(2.0);
    ui.add(
        eframe::egui::Slider::new(&mut cap_b, 0.25..=2.0)
            .text("Active params cap (B)")
            .logarithmic(true),
    );
    ui.data_mut(|d| d.insert_temp(cap_id, cap_b));
    let budget = (*budget_gb as f64 * 1e9) as u64;
    let cap = (cap_b as f64 * 1e9) as u64;
    match select_capped(reg, budget, role, cap) {
        Some(sel) => {
            ui.label(format!(
                "Backbone: {} ({}) — {}/{} layers",
                sel.backbone,
                sel.family,
                sel.selected_layers.len(),
                reg.models
                    .iter()
                    .find(|m| m.name == sel.backbone)
                    .map(|m| m.layers.len())
                    .unwrap_or(0)
            ));
            ui.label(format!(
                "Working set (seeds resident): {:.1} MB of {:.0} MB budget",
                sel.working_set_seed_bytes as f64 / 1e6,
                budget as f64 / 1e6
            ));
            ui.label(format!(
                "Peak tile working set: {:.1} MB · f16 equivalent: {:.1} MB",
                sel.peak_tile_bytes as f64 / 1e6,
                sel.f16_equivalent_bytes as f64 / 1e6
            ));
            ui.label(format!(
                "Active: {:.2}B / cap {:.2}B params · seed working set {:.0} MB (Q4 would be {:.0} MB)",
                sel.active_params as f64 / 1e9,
                sel.active_cap_params as f64 / 1e9,
                seed_working_set_bytes(sel.active_params) as f64 / 1e6,
                q4_working_set_bytes(sel.active_params) as f64 / 1e6
            ));
            for tier in [TIER_CPU_NVME, TIER_GPU_3070, TIER_PHONE] {
                let seeded =
                    estimate_speed(&tier, StreamMethod::SeededResident, sel.active_params, 1.0);
                let dio = estimate_speed(&tier, StreamMethod::DirectIoQ4, sel.active_params, 0.0);
                ui.small(format!(
                    "{}: seeded-resident ~{:.1} tok/s ({}) vs Direct-IO Q4 ~{:.1} tok/s ({}) [estimate]",
                    tier.name, seeded.tok_per_s, seeded.bound, dio.tok_per_s, dio.bound
                ));
            }
            for n in &sel.notes {
                ui.small(n);
            }
        }
        None => {
            ui.label("No backbone fits this budget (embed+head+conductor+1 layer).");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_registry() -> LayerRegistry {
        let tensors: Vec<(String, Vec<usize>, u64)> = {
            let mut v = vec![
                ("token_embd.weight".into(), vec![49152, 576], 10_600_000),
                ("output.weight".into(), vec![49152, 576], 10_600_000),
            ];
            for l in 0..30 {
                v.push((format!("blk.{l}.attn_q.weight"), vec![576, 576], 124_000));
                v.push((format!("blk.{l}.ffn_down.weight"), vec![576, 1536], 331_000));
            }
            v
        };
        LayerRegistry {
            models: vec![model_entry_from_tensors(
                "Fixture-135M",
                "SmolLM",
                vec!["edge".into()],
                "fixture.keimseed",
                0.915,
                &tensors,
            )],
        }
    }

    #[test]
    fn layer_index_conventions() {
        assert_eq!(layer_index_of("blk.12.attn_q.weight"), Some(12));
        assert_eq!(
            layer_index_of("model.layers.3.self_attn.q_proj.weight"),
            Some(3)
        );
        assert_eq!(layer_index_of("model.text_model.layers.7.mlp"), Some(7));
        assert_eq!(layer_index_of("token_embd.weight"), None);
    }

    #[test]
    fn registry_accounting() {
        let reg = fixture_registry();
        let m = &reg.models[0];
        assert_eq!(m.layers.len(), 30);
        assert_eq!(m.hidden_dim, 576);
        assert_eq!(m.embed_head_seed_bytes, 21_200_000);
        assert_eq!(m.layers[0].seed_bytes, 455_000);
    }

    #[test]
    fn selector_respects_budget() {
        let reg = fixture_registry();
        for budget in [512_000_000u64, 64_000_000, 32_000_000] {
            let sel = select(&reg, budget, "edge").expect("fits");
            assert!(sel.working_set_seed_bytes <= budget);
            assert!(sel.peak_tile_bytes <= sel.working_set_seed_bytes);
        }
        // Below embed+head+conductor+1 layer: no selection, fail closed.
        assert!(select(&reg, 10_000_000, "edge").is_none());
        // Full budget selects all layers.
        let sel = select(&reg, 8_000_000_000, "edge").unwrap();
        assert_eq!(sel.selected_layers.len(), 30);
    }

    #[test]
    fn active_cap_binds() {
        let reg = fixture_registry();
        // Fixture: embed/head 56.6M weights, layer ~1.2M each.
        let sel = select_capped(&reg, 8_000_000_000, "edge", 60_000_000).unwrap();
        assert!(sel.active_params <= 60_000_000, "{}", sel.active_params);
        assert!(sel.selected_layers.len() < 30);
        // Cap below embed/head+1 layer: fail closed.
        assert!(select_capped(&reg, 8_000_000_000, "edge", 10_000_000).is_none());
        // Default select uses 2B cap.
        let sel = select(&reg, 8_000_000_000, "edge").unwrap();
        assert_eq!(sel.active_cap_params, DEFAULT_ACTIVE_CAP_PARAMS);
        assert_eq!(sel.selected_layers.len(), 30);
    }

    #[test]
    fn speed_model_ordering() {
        // 2B active, CPU+NVMe: seeded resident beats Direct-IO Q4
        // (IO-bound); seeded streamed also moves fewer bytes.
        let seeded = estimate_speed(
            &TIER_CPU_NVME,
            StreamMethod::SeededResident,
            2_000_000_000,
            1.0,
        );
        let streamed = estimate_speed(
            &TIER_CPU_NVME,
            StreamMethod::SeededStreamed,
            2_000_000_000,
            0.0,
        );
        let q4 = estimate_speed(&TIER_CPU_NVME, StreamMethod::DirectIoQ4, 2_000_000_000, 0.0);
        let q8 = estimate_speed(&TIER_CPU_NVME, StreamMethod::DirectIoQ8, 2_000_000_000, 0.0);
        assert!(
            seeded.tok_per_s > q4.tok_per_s,
            "{} vs {}",
            seeded.tok_per_s,
            q4.tok_per_s
        );
        assert!(streamed.io_bytes_per_token < q4.io_bytes_per_token);
        assert!(q4.tok_per_s > q8.tok_per_s);
        assert_eq!(q4.bound, "IO");
        // Residency asymmetry at 2B: seeds 750MB < Q4 1.125GB.
        assert_eq!(seed_working_set_bytes(2_000_000_000), 750_000_000);
        assert!(seed_working_set_bytes(2_000_000_000) < q4_working_set_bytes(2_000_000_000));
        // Cache hit rate monotonically helps streamed.
        let cached = estimate_speed(
            &TIER_CPU_NVME,
            StreamMethod::SeededStreamed,
            2_000_000_000,
            0.9,
        );
        assert!(cached.tok_per_s >= streamed.tok_per_s);
    }

    #[test]
    fn hot_cache_lru() {
        let mut c = HotCache::new(100);
        assert!(!c.access("a", 60));
        assert!(!c.access("b", 60)); // evicts a
        assert!(c.access("b", 60));
        assert!(!c.access("a", 60)); // was evicted
        assert!(!c.access("huge", 200)); // never fits
        assert!(c.used_bytes <= 100);
        assert!(c.hit_rate() > 0.0 && c.hit_rate() < 1.0);
    }

    #[test]
    fn agent_budget_sharing_and_delegation() {
        let reg = fixture_registry();
        let root = AgentEntry {
            id: "root".into(),
            role: "coding".into(),
            state_bytes: AGENT_STATE_BYTES,
            latent_bytes: AGENT_LATENT_BYTES,
            backbone: "Fixture-135M".into(),
            layer_indices: (0..30).collect(),
            parent: None,
            budget_scope_bytes: 2_000_000_000,
            verified_claims: 0,
            pending_claims: 0,
        };
        // 100 agents sharing backbone+layers: shared counted once.
        let mut agents = vec![root.clone()];
        for i in 0..99 {
            agents.push(delegate(&root, &format!("sub{i}"), "tool", 100_000_000).unwrap());
        }
        let rep = agent_budget_report(&reg, &agents, 8_000_000_000);
        assert!(rep.fits);
        assert_eq!(
            rep.per_agent_total_bytes,
            100 * (AGENT_STATE_BYTES + AGENT_LATENT_BYTES)
        );
        // Marginal agent ~127KB: thousands more fit in 8GB.
        assert!(
            rep.additional_agents_fit > 10_000,
            "{}",
            rep.additional_agents_fit
        );
        // Delegation scope enforced fail-closed.
        assert!(delegate(&root, "x", "tool", 3_000_000_000).is_err());
    }

    #[test]
    fn adapter_ridge_recovers_linear_map() {
        // Y = 2*X rotated: adapter should fit near-perfectly.
        let x: Vec<Vec<f32>> = (0..64)
            .map(|i| vec![(i as f32).sin(), (i as f32).cos(), ((i * 7) as f32).sin()])
            .collect();
        let y: Vec<Vec<f32>> = x
            .iter()
            .map(|v| vec![2.0 * v[1], -v[0] + 0.5 * v[2]])
            .collect();
        let (_w, dout, din, cos) = fit_adapter_ridge(&x, &y, 1e-4).unwrap();
        assert_eq!((dout, din), (2, 3));
        assert!(cos > 0.999, "cos={cos}");
    }
}

/// GUI panel: agent registry + shared-budget accounting.
pub fn agent_panel(
    ui: &mut eframe::egui::Ui,
    reg: &LayerRegistry,
    agents: &[AgentEntry],
    budget_gb: f32,
) {
    ui.heading("Agents (shared library + core)");
    let budget = (budget_gb as f64 * 1e9) as u64;
    let rep = agent_budget_report(reg, agents, budget);
    ui.label(format!(
        "{} agents · shared {:.1} MB · per-agent total {:.1} MB · total {:.1} / {:.0} MB · fits={}",
        rep.agents,
        rep.shared_bytes as f64 / 1e6,
        rep.per_agent_total_bytes as f64 / 1e6,
        rep.total_bytes as f64 / 1e6,
        budget as f64 / 1e6,
        rep.fits
    ));
    ui.label(format!(
        "Marginal agent ~{} KB (state+latent); ~{} more agents fit this budget",
        (AGENT_STATE_BYTES + AGENT_LATENT_BYTES) / 1024,
        rep.additional_agents_fit
    ));
    for a in agents.iter().take(20) {
        ui.small(format!(
            "{} role={} backbone={} layers={} parent={} verified={} pending={}",
            a.id,
            a.role,
            a.backbone,
            a.layer_indices.len(),
            a.parent.as_deref().unwrap_or("-"),
            a.verified_claims,
            a.pending_claims
        ));
    }
}
